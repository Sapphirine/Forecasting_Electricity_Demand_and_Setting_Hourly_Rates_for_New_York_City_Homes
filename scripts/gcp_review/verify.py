"""Recalculate release and financial invariants from returned hourly records without using model code."""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

from tempfile import TemporaryDirectory
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2]
published = root / "outputs/gcp_review"

zone = "America/New_York"
forecast = published / "forecasts"
policy = published / "policy"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equal(a, b, tol=1e-6):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def verify_forecast():
    assert (
        checksum(published / "protocol.json")
        == (published / "protocol.sha256").read_text().split()[0]
    )
    meta = json.loads((forecast / "receipt.json").read_text())
    assert checksum(forecast / "ledger.parquet") == meta["ledger_sha256"]
    assert meta["train_steps"] == 200 and meta["device"] == "cuda"
    q = pd.read_parquet(forecast / "ledger.parquet")
    t = pd.date_range(
        "2018-01-01", "2026-12-01", inclusive="left", freq="h", tz=zone
    ).tz_convert("UTC")
    assert (q.index == t).all()
    d = t.tz_convert(zone).tz_localize(None).normalize()
    assert (
        q.decision_utc
        == (d - pd.Timedelta(hours=20)).tz_localize(zone).tz_convert("UTC")
    ).all()
    for k in [
        "last_observation_utc",
        "operator_available_utc",
        "fit_release_max_utc",
        "weather_available_utc",
    ]:
        assert (q[k] < q.decision_utc).all()
    assert (q.is_fresh == (d >= "2026-11-01")).all() and q.is_fresh.sum() == 721
    qa = pd.read_csv(forecast / "clock_qa.csv")
    for k in ["latest_retained_interval_end_utc", "latest_retained_release_utc"]:
        assert (
            pd.to_datetime(qa[k], utc=True) < pd.to_datetime(qa.decision_utc, utc=True)
        ).all()
    qa.groupby("period").agg(
        origins=("hours", "size"),
        masked_context_hours=("delayed_inputs", "sum"),
        origins_with_mask=("delayed_inputs", lambda x: (x > 0).sum()),
    ).to_csv(out / "timing.csv")
    equal(q.blend, 0.4 * q.corrected_operator + 0.3 * q.neural_local + 0.3 * q.chronos2)
    test = q[q.period == "test"]
    rows = []
    for span, frame in [
        ("historical_2022_2026_10", test[~test.is_fresh]),
        (
            "historical_2026_01_10",
            test[(test.index.tz_convert(zone).year == 2026) & ~test.is_fresh],
        ),
        ("fresh_2026_11", test[test.is_fresh]),
    ]:
        scores = pd.read_csv(forecast / "scores.csv")
        section = scores[scores.period == span]
        day = frame.index.tz_convert(zone).date
        for r in section.itertuples():
            pred, alt = frame[r.model], frame[r.reference]
            err = (pred - frame.zone_load_mw).abs()
            gain = (alt - frame.zone_load_mw).abs() - err
            saving = (pred - alt) * (frame.rt_usd_mwh - frame.da_usd_mwh)
            equal(r.saving_usd, saving.sum(), 1.0e-4)
            equal(r.mae_mw, err.mean())
            equal(r.gain_mw, gain.mean())
            equal(
                r.procurement_usd,
                (
                    frame.zone_load_mw * frame.rt_usd_mwh
                    + pred * (frame.da_usd_mwh - frame.rt_usd_mwh)
                ).sum(),
                1e-4,
            )
            if r.model != "blend":
                continue
            paired = (
                pd.DataFrame(dict(hours=1, gain=gain, save=saving)).groupby(day).sum()
            )
            rows.append(
                dict(
                    span=span,
                    reference=r.reference,
                    hours=len(pred),
                    days=len(paired),
                    mae_gain=gain.mean(),
                    days_mae_better=(paired.gain > 0).sum(),
                    days_cost_lower=(paired.save > 0).sum(),
                    saved=saving.sum(),
                    best_day=paired.save.idxmax(),
                    best_day_usd=paired.save.max(),
                    saved_without_best=saving.sum() - paired.save.max(),
                    worst_day=paired.save.idxmin(),
                    worst_day_usd=paired.save.min(),
                    saved_without_worst=saving.sum() - paired.save.min(),
                )
            )
    pd.DataFrame(rows).to_csv(out / "forecast_diagnostics.csv", index=False)
    print(
        "Forecast checks passed for",
        len(q),
        "hours including",
        q.is_fresh.sum(),
        "fresh hours",
    )
    return test


def verify_policies(test):
    assert len(test) == 43080
    orders = pd.read_parquet(policy / "orders.parquet")
    assert test.index.equals(orders.index)
    daily = pd.read_csv(policy / "daily.csv", parse_dates=["day"])
    report = pd.read_csv(policy / "summary.csv")
    dates = test.index.tz_convert(zone).tz_localize(None).normalize()
    spread = test.rt_usd_mwh - test.da_usd_mwh
    realized = test.zone_load_mw * test.rt_usd_mwh
    p7_cost = realized - test.operator_mw * spread
    diagnostics = []
    for (anchor, arm), df in daily.groupby(["anchor", "policy"]):
        df = df.set_index("day")
        delta = orders[anchor + "_" + arm] - test[anchor]
        assert delta.groupby(dates).sum().abs().max() < 1e-7
        assert (delta.abs() / test[anchor]).max() <= {
            "single5": 0.05,
            "graph5": 0.05,
            "graph15": 0.15,
            "flat": 0.0,
        }[arm] + 1e-8
        fees = delta.clip(lower=0).groupby(dates).sum()
        cost = (realized - orders[anchor + "_" + arm] * spread).groupby(
            dates
        ).sum() + fees
        net = (delta * spread).groupby(dates).sum() - fees
        equal(df.net_procurement, cost)
        equal(df.net_saving, net)
        equal(df.transaction_cost, fees)
        equal(df.total_saving_vs_p7, p7_cost.groupby(dates).sum() - cost)
        assert (df.index == cost.index).all()
        for r in report[
            (report.anchor == anchor) & (report.policy == arm)
        ].itertuples():
            ix = {
                "historical": net.index < "2026-11-01",
                "2026-Nov": net.index >= "2026-11-01",
                "2026-Jan-Oct": (net.index.year == 2026) & (net.index < "2026-11-01"),
            }.get(r.period, net.index.year.astype(str) == r.period)
            v = net[ix]
            equal(v.sum(), r.net_saving)
            equal(cost[ix].sum(), r.cost, 1e-4)
            equal(fees[ix].sum(), r.fee)
            n = len(v)
            for values, tail in [
                (-v, r.incremental_cvar95),
                (cost[ix], r.daily_cvar95),
            ]:
                s = values.sort_values(ascending=False).to_numpy()
                mass = np.clip(n * 0.05 - np.arange(n), 0, 1)
                equal(tail, np.average(s, weights=mass))
            if arm == "flat":
                continue
            diagnostics.append(
                dict(
                    anchor=anchor,
                    arm=arm,
                    period=r.period,
                    best=v.idxmax().date(),
                    best_usd=v.max(),
                    other_days_usd=v.sum() - v.max(),
                    worst=v.idxmin().date(),
                    worst_usd=v.min(),
                    without_worst_usd=v.sum() - v.min(),
                    breakeven_fee_per_mwh=r.gross / r.fee if r.fee else None,
                    max_abs_unbalanced_mwh=delta.groupby(dates).sum().abs().max(),
                )
            )
    pd.DataFrame(diagnostics).to_csv(out / "policy_diagnostics.csv", index=False)
    print(
        "Policy checks passed for",
        len(orders),
        "hours,",
        len(daily),
        "daily settlements and",
        len(report),
        "summaries",
    )


def verify_homes():
    components = pd.read_csv(published / "extras/peak_components.csv").set_index(
        ["scenario", "component"]
    )
    for name in ("cooling", "upgrade12"):
        daily = pd.read_csv(published / "extras" / f"{name}_daily.csv")
        assert len(daily) == 184
        for key, prior, after in [
            ("controller", "flat_deadband", "flat_mpc"),
            ("dynamic_both", "flat_mpc", "joint_ramp"),
            ("total", "flat_deadband", "joint_ramp"),
        ]:
            equal(
                (daily[prior + "_peak_kw"] - daily[after + "_peak_kw"]).mean(),
                components.loc[(name, key), "mean_peak_cut_kw"],
            )
        folder = published / "thermal" / name
        summary = pd.read_csv(folder / "summary.csv").set_index("policy")
        paired = pd.read_csv(folder / "paired.csv").set_index("metric")
        old = pd.read_parquet(
            root / "outputs/thermal_bilevel" / name / "hourly.parquet"
        )
        new = pd.read_parquet(folder / "hourly.parquet")
        frame = new.pivot(
            index="timestamp_utc", columns="policy", values="load_kwh"
        ).sort_index()
        frame["joint_ramp"] = (
            old.query("policy=='joint_ramp'").set_index("timestamp_utc").load_kwh
        )
        assert len(frame) == 4417 and frame.notna().all().all()
        dates = frame.index.tz_convert(zone).date
        peak = frame.flat_deadband.groupby(dates).idxmax()
        outside = abs(frame.index - pd.DatetimeIndex(peak.loc[dates])) > pd.Timedelta(
            hours=1
        )
        for arm in ("joint_ramp", "midnight"):
            jump = (frame[arm] - frame.flat_deadband).diff()
            rebound = jump.where(outside).groupby(dates).max()
            equal(rebound.mean(), summary.at[arm, "rebound_including_midnight_kw_h"])
            equal(
                frame[arm].groupby(dates).max().mean(),
                summary.at[arm, "mean_daily_peak_kw"],
            )
        measure = "rebound_including_midnight_kw_h"
        equal(
            summary.at["joint_ramp", measure] - summary.at["midnight", measure],
            paired.at[measure, "reduction_vs_joint_ramp"],
        )
        bills = pd.read_parquet(folder / "bills.parquet").query("policy=='midnight'")
        assert (
            len(bills) == 12854
            and (bills.net_usd <= 1.02 * bills.flat_usd + 1e-8).all()
        )
        equal(
            bills.net_usd.sum() - new.query("policy=='midnight'").wholesale_usd.sum(),
            summary.at["midnight", "margin_usd"],
        )
    print(
        "Matched thermostat effects, both all-hour rebound scores, seasonal caps and margins verified."
    )


def verify_sources():
    for name, digest in json.loads(
        (published / "checks/hashes.json").read_text()
    ).items():
        if checksum(root / name) != digest:
            raise ValueError(f"Changed archived result or source file: {name}")
    for source in json.loads((root / "data/gcp_review/sources.json").read_text()):
        assert (
            checksum(root / "data/gcp_review/november" / source["name"])
            == source["sha256"]
        )
    verify_returned_tables(published)


def verify_returned_tables(folder):
    """Recompute the comparisons behind the two historical status fields."""
    extras = folder / "extras"
    receipt = json.loads((extras / "verification.json").read_text())
    tables = receipt["tables"]
    expected = {
        "bill_ceiling", "cooling_daily", "upgrade12_daily", "demo_days",
        "matched_costs", "mfred_decomposition", "mfred_paired", "mfred_scores",
        "peak_components", "separate_thermostat_study", "thermal",
    }
    if receipt.get("status") != "passed" or set(tables) != expected:
        raise ValueError("Incomplete supplemental receipt")
    for name, record in tables.items():
        path = extras / (name + ".csv")
        if (checksum(path) != record["sha256"]
                or len(pd.read_csv(path)) != record["rows"]
                or not 0 <= record["max_abs_difference"] < 1.e-6):
            raise ValueError(f"Changed supplemental table or invalid bound: {name}")
    comparison = folder / "sensitivity"
    devices = pd.read_csv(comparison / "device_parity.csv")
    summary = pd.read_csv(comparison / "zone_dfl_sensitivity.csv")
    keys = ["run","year","rule"]
    joint = devices.merge(summary, on=keys, how="outer", validate="one_to_one",indicator=True)
    if (len(joint) != 18 or not joint._merge.eq("both").all()
            or set(joint.run) != {"original","archive_2017","archive_2015"}
            or not joint.rule.eq("dfl_zerosum_mod").all()):
        raise ValueError("Incomplete CPU-GPU comparison")
    equal(joint.net_saving_usd_gpu, joint.net_saving_usd, tol=1.e-8)
    diff = joint.net_saving_usd_gpu - joint.net_saving_usd_cpu
    equal(diff, joint.delta_usd, tol=1.e-8)
    for _, group in joint.groupby("run"):
        pooled = group.year.eq("2022_2026_pooled")
        if (pooled.sum() != 1 or set(group.loc[~pooled,"year"]) != set(map(str,range(2022,2027)))):
            raise ValueError("Missing annual or aggregate comparison")
        for col in ["net_saving_usd_cpu","net_saving_usd_gpu","hours","days"]:
            equal(group.loc[pooled,col].item(),group.loc[~pooled,col].sum())
    parity = json.loads((comparison / "parity.json").read_text())
    if not np.isfinite(diff).all() or diff.abs().max() >= .01 or parity["cpu_gpu_match_within_cent"] is not True:
        raise ValueError("Returned CPU and GPU settlement differs by at least one cent")
    equal(diff.abs().max(),parity["max_abs_difference_usd"],tol=1.e-8)
    print("Verified 11 supplemental hashes and recomputed 18 annual and pooled device comparisons.")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        out = Path(tmp)
        verify_sources()
        test = verify_forecast()
        verify_policies(test)
        verify_homes()
        for name in ("forecast_diagnostics.csv", "timing.csv", "policy_diagnostics.csv"):
            pd.testing.assert_frame_equal(
                pd.read_csv(out / name),
                pd.read_csv(published / "checks" / name),
                rtol=1e-11,
                atol=1e-6,
            )
