"""Matched flat-controller and hourly-price experiment with a piecewise electricity cost."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from .inference import paired
from .thermal_bilevel import (run, TZ, BAND, ROOT, checkpoint_identity, selected_config,
                              operational_market, meter_panel)

OUT = ROOT / "outputs/validation/thermal"
NAMES = ("posts", "hourly", "bills")
# Aug 19 and 20 include an exact balance of ambient and internal heat.
PILOT_START = 49
# The first Upgrade 12 worker used electrically heated homes throughout.
# Replay it with the corrected zero-electric-share tie rule as a regression.
UPGRADE_RECEIPT = "89d84b42be67a289760606a0934e933258aaf0ad34d4d34810e96623d89e378a"

# A host-only change to the citywide ledger verifier and CLI followed the
# last worker revision. scripts/validation_cloud.py compares the whole model
# prefix and the other five core files directly with the executed tarball.
FINAL_WORKER = "04bdeb4f96f790d776f4f11e480c71372c0c2c7c155cef415e18bf218d8dd210"
HOST_REPLAY = "3f64c1db417453a62c57f964c837c61b083fe7fba000bb19efb7ffef29a8813c"


def check_controller_source(current, recorded, scenario, pilot):
    """Allow only the current source or an explicitly matched historical pair."""
    if current == recorded:
        return
    if current == HOST_REPLAY and recorded == FINAL_WORKER:
        return
    if (current in (FINAL_WORKER, HOST_REPLAY) and recorded == UPGRADE_RECEIPT
            and scenario == "upgrade12" and not pilot):
        return
    raise ValueError("Controller code differs from the recorded run")


def score(hourly, bills):
    """Positive differences mean the later intervention cut that day's maximum."""
    index = hourly.pivot(index="timestamp_utc", columns="policy", values="load_kwh")
    dates = index.index.tz_convert(TZ).tz_localize(None).normalize()
    peak = index.groupby(dates).max()
    delta = pd.DataFrame(dict(control_kw=peak.flat_deadband - peak.flat_control,
                              price_kw=peak.flat_control - peak.joint_ramp,
                              total_kw=peak.flat_deadband - peak.joint_ramp,
                              joint_design_kw=peak.wet_only_intra_day - peak.joint_ramp))
    np.testing.assert_allclose(delta.control_kw + delta.price_kw, delta.total_kw, atol=1e-8)
    costs = hourly.pivot(index="timestamp_utc", columns="policy", values="wholesale_usd").groupby(dates).sum()
    delta["price_saving_usd"] = costs.flat_control - costs.joint_ramp
    delta["total_saving_usd"] = costs.flat_deadband - costs.joint_ramp
    delta["price_rebound_kw"] = (index.joint_ramp.diff()-index.flat_control.diff()).groupby(dates).max()
    rows = []
    for k, load in index.items():
        detail = hourly[hourly.policy == k]
        b = bills[bills.policy == k]
        rows.append(dict(policy=k, mean_peak_kw=peak[k].mean(), period_peak_kw=load.max(),
                         kwh=load.sum(), cost_usd=costs[k].sum(), hvac_kwh=detail.hvac_kwh.sum(),
                         worst_interior_c=detail.max_interior_c.max(), over_band_hours=(detail.max_interior_c>BAND+1e-8).sum(),
                         rebate_usd=b.monthly_rebates_usd.sum(), net_usd=b.gross_usd.sum()-b.monthly_rebates_usd.sum(),
                         seasonal_rebate_usd=b.seasonal_rebate_usd.sum()))
    return pd.DataFrame(rows), delta.rename_axis("date")


def independent(posts, hourly, bills, *, smoke=False):
    market = operational_market()
    if len(hourly) != (48 if smoke else 4417)*4 or len(bills) != 12854*4:
        raise ValueError("Incomplete thermal panel")
    if not ((posts.weather_released_utc < posts.purchase_locked_utc)
            & (posts.purchase_locked_utc < posts.da_released_utc)
            & (posts.da_released_utc < posts.posted_utc)
            & (posts.posted_utc < posts.timestamp_utc)).all():
        raise ValueError("An input crossed the release clock")
    joined = hourly.merge(posts, on=["policy", "timestamp_utc", "scenario"], validate="one_to_one")
    if len(joined) != len(hourly) or not joined.groupby("timestamp_utc").q_kwh.nunique().eq(1).all():
        raise ValueError("The purchase must stay fixed for all controls")
    b = bills.set_index(["policy", "household_id"]).sort_index()
    amounts = b.filter(regex="gross_2018_").to_numpy()
    ref = b.loc["flat_deadband"].filter(regex="gross_2018_").to_numpy()
    np.testing.assert_allclose(amounts.sum(1), b.gross_usd, atol=1e-7)
    rebates = np.maximum(amounts - 1.02*np.tile(ref, (4, 1)), 0.).sum(1)
    np.testing.assert_allclose(rebates, b.monthly_rebates_usd, atol=1e-7)
    flat = joined.loc[joined.policy=="flat_control", "rate"]
    if flat.nunique() != 1 or not joined.rate.between(.35*flat.iloc[0]-1e-10, 2.25*flat.iloc[0]+1e-10).all():
        raise ValueError("Unbounded post or nonflat control")
    for policy, d in joined.groupby("policy"):
        d = d.sort_values("timestamp_utc")
        m = market.loc[d.timestamp_utc]
        cost = (m.rt_usd_mwh.to_numpy()*d.load_kwh +
                (m.da_usd_mwh - m.rt_usd_mwh).to_numpy()*d.q_kwh)/1000
        np.testing.assert_allclose(cost, d.wholesale_usd, atol=1e-7, rtol=0)
        np.testing.assert_allclose((d.rate*d.load_kwh).sum(), b.loc[policy].gross_usd.sum(), atol=1e-6, rtol=0)
        for kind in ("air", "mass"):
            np.testing.assert_allclose(d[kind+"_end_sum"].to_numpy()[:-1],
                                       d[kind+"_start_sum"].to_numpy()[1:], atol=1e-6, rtol=0)
        if policy=="joint_ramp":
            np.testing.assert_allclose(d.target_usd,d.forecast_revenue_usd,atol=1e-6,rtol=0)


def capacity_stress(scenario, posted, out, device):
    """Replay identical price vectors at inferred ratings, allowing comfort violations."""
    panel = meter_panel(scenario)
    active = panel.thermal.query("equipped")
    fit = active.fitted_kw
    report = dict(equipped=len(fit), floor_binds=int(np.sum(active.P_rated > fit + 1e-10)),
                  zero_fitted_kw=int((fit == 0).sum()), fitted_median_kw=float(fit.median()),
                  design_median_kw=float(active.P_rated.median()))
    gross = pd.Series(panel.gross, index=pd.date_range("2018-01-01", "2019-01-01", freq="h", inclusive="left", tz=TZ))
    actual = gross[gross.index.month >= 7]
    report["resstock_mean_peak_kw"] = float(actual.groupby(actual.index.date).max().mean())
    report["annual_resstock_peak_kw"] = float(gross.max())
    report["test_resstock_peak_kw"] = float(actual.max())
    del panel
    _, h, b = run(scenario, device, posted=posted, matched=True, capacity="fitted")
    summary, _ = score(h, b)
    summary.to_csv(out / "fitted_stress.csv", index=False)
    h[["timestamp_utc", "policy", "load_kwh", "max_interior_c"]].to_parquet(out / "fitted_hours.parquet",
                                                                          index=False, compression="zstd")
    (out/"capacity.json").write_text(json.dumps(report, indent=2) + "\n")


def execute(scenario, out, device, pilot, check, stress):
    start = perf_counter()
    out = out/scenario
    if check:
        saved = [pd.read_parquet(out / (key+".parquet")) for key in NAMES]
        receipt = json.loads((out/"run.json").read_text())
        check_controller_source(checkpoint_identity(scenario)["source_sha256"],
                                receipt["source"], scenario, pilot)
        independent(*saved, smoke=pilot)
        summary, daily = score(*saved[1:])
        pd.testing.assert_frame_equal(summary, pd.read_csv(out/"summary.csv"), atol=1e-6, rtol=0)
        posts = saved[0].set_index(["policy", "timestamp_utc"]).sort_index()
        if stress:
            capacity_stress(scenario, posts, out, device)
            return
        replay = run(scenario, device, matched=True, posted=posts, smoke=pilot,
                     smoke_start=PILOT_START if pilot else 0)
        for actual, original in zip(replay, saved):
            pd.testing.assert_frame_equal(actual, original, check_exact=False, atol=1e-6, rtol=1e-10)
        print(scenario, "replayed all issued prices, trajectories and invoices.")
        return
    out.mkdir(parents=True, exist_ok=False)
    data = run(scenario, device, smoke=pilot, matched=True, smoke_start=PILOT_START if pilot else 0)
    independent(*data, smoke=pilot)
    elapsed = perf_counter() - start
    summary, daily = score(*data[1:])
    for key, table in zip(NAMES, data):
        table.to_parquet(out/(key+".parquet"), compression="zstd", index=False)
    summary.to_csv(out/"summary.csv", index=False)
    daily.to_csv(out/"daily.csv")
    if not pilot:
        paired(daily, scenario).to_csv(out/"paired.csv", index=False)
        daily.groupby(np.where(daily.index.month < 10, "Jul-Sep", "Oct-Dec")).mean().to_csv(
            out/"quarters.csv", index_label="period")
    meta = dict(scenario=scenario, pilot=pilot, days=len(daily), seconds=elapsed,
                method="piecewise-electricity-v2.1", source=checkpoint_identity(scenario)["source_sha256"],
                runner=sha256(Path(__file__).read_bytes()).hexdigest(),
                base_sha256=os.getenv("BASE_SHA256"), source_tar_sha256=os.getenv("REVISION_SHA256"),
                hardware=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu",
                torch=str(torch.__version__), numpy=np.__version__, pandas=pd.__version__,
                config=selected_config(), policies=summary.policy.tolist())
    (out/"run.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(summary.to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("pilot", "cooling", "upgrade12", "both"), required=True)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    p.add_argument("--check", action="store_true")
    p.add_argument("--capacity-stress", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.device=="cuda" and "A100" not in torch.cuda.get_device_name():
        raise RuntimeError("Expected an A100 worker")
    for scenario in (("cooling","upgrade12") if args.mode in {"pilot","both"} else [args.mode]):
        execute(scenario, args.output, torch.device(args.device), args.mode=="pilot",
                args.check or args.capacity_stress, args.capacity_stress)


if __name__ == "__main__":
    main()
