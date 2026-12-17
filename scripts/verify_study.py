"""Independently reconcile the portable study tables. Run from any directory."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed"
FORECAST = ROOT / "outputs/forecast"
POLICY = ROOT / "outputs/policy"
TZ = "America/New_York"
ARM = ["forecast", "policy", "response"]


def equal(observed, expected, label):
    np.testing.assert_allclose(observed, expected, atol=1e-7, rtol=1e-10, err_msg=label)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def main():
    h = pd.read_parquet(DATA / "households.parquet")
    c = pd.read_parquet(DATA / "context.parquet").set_index("timestamp_utc")
    portfolio = h.groupby("timestamp_utc").baseline_kwh.sum()
    expected = pd.date_range("2018-01-01", "2019-01-01", inclusive="left", freq="h", tz=TZ).tz_convert("UTC")
    require(c.index.equals(expected) and portfolio.index.equals(expected), "Incomplete UTC year")
    cohort = pd.read_csv(DATA / "cohort.csv")
    require(len(cohort) == cohort.household_id.nunique() == 100, "Unexpected reference cohort")
    require(set(h.household_id) == set(cohort.household_id), "Wrong household identifiers")
    require(len(h) == 876000 and not h.duplicated(["household_id", "timestamp_utc"]).any(), "Invalid panel keys")
    require(h.flexible_kwh.between(0, h.baseline_kwh + 1e-10).all(), "Excess flexible energy")
    counts = c.groupby("delivery_date").size()
    require(counts.loc["2018-03-11"] == 23 and counts.loc["2018-11-04"] == 25 and
            counts.eq(24).sum() == 363, "DST delivery-day coverage")
    params = json.loads((POLICY / "parameters.json").read_text())
    for relative, digest in params["sha256"].items():
        with (ROOT / relative).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == digest, f"Provenance mismatch in {relative}")

    p = pd.read_parquet(FORECAST / "predictions.parquet").set_index("timestamp_utc")
    test = expected[expected.tz_convert(TZ).month >= 7]
    require(p.index.equals(test) and len(p) == 4417, "Incomplete paired forecast horizons")
    equal(p.actual_kwh, portfolio.reindex(test), "Forecast target does not match original demand")
    require(np.isfinite(p[["weather_kwh", "no_weather_kwh"]]).all().all(), "Missing forecast comparison")
    cutoff = (test.tz_convert(TZ).tz_localize(None).normalize() - pd.Timedelta(days=1)
              + pd.Timedelta(hours=4)).tz_localize(TZ).tz_convert("UTC")
    require((p.decision_utc == cutoff).all(), "Historical decision time differs from the prior local 04:00")
    require(((p.cycle_utc <= p.assumed_available_utc) & (p.assumed_available_utc <= cutoff) &
             (p.fit_history_end_utc <= cutoff)).all(), "Forecast used unavailable information")
    require(((test - pd.Timedelta(hours=47)) <= cutoff).all(), "Lagged demand availability")
    metrics = pd.read_csv(FORECAST / "metrics.csv")
    family = json.loads((FORECAST / "run.json").read_text())["portfolio_kwh"]["chosen_family"]
    for arm in ["weather", "no_weather"]:
        row = metrics.query("target == 'portfolio_kwh' and family == @family and inputs == @arm").iloc[0]
        error = p[f"{arm}_kwh"] - p.actual_kwh
        equal([row.mae, row.rmse], [error.abs().mean(), np.sqrt((error**2).mean())], "Forecast scores")

    hourly = pd.read_parquet(POLICY / "hourly.parquet")
    keys = ARM + ["timestamp_utc"]
    require(not hourly.duplicated(keys).any(), "Duplicate scenario hour")
    for arm, part in hourly.groupby(ARM):
        require(pd.DatetimeIndex(part.timestamp_utc).equals(test), f"Missing or reordered hours in {arm}")
        if arm[0] in ["weather", "no_weather"]:
            equal(part.purchased_kwh, p[f"{arm[0]}_kwh"], "Mismatch between forecast and purchase")
    for label, part in hourly.query("forecast in ['weather','no_weather']").groupby(["policy", "response"]):
        require(part.groupby("timestamp_utc").forecast.nunique().eq(2).all(), f"Unmatched forecast arms in {label}")
    stamp = hourly.timestamp_utc
    equal(hourly.baseline_kwh, stamp.map(portfolio), "Simulation baseline differs from original demand")
    da_cost = hourly.purchased_kwh * stamp.map(c.da_usd_mwh) / 1000
    rt_cost = (hourly.actual_kwh - hourly.purchased_kwh) * stamp.map(c.rt_usd_mwh) / 1000
    equal(hourly.da_cost_usd, da_cost, "Day-ahead spending")
    equal(hourly.rt_deviation_usd, rt_cost, "Signed real-time spending")
    equal(hourly.cost_usd, da_cost + rt_cost, "Total purchasing expense")
    require(hourly.rate_usd_kwh.between(*params["bounds_usd_kwh"]).all(), "Retail price bound")
    flat = hourly[hourly.policy == "flat"]
    zero = hourly[hourly.response == "zero"]
    require(len(flat) > 0 and len(zero) > 0, "Missing flat-price or zero-response ablation")
    equal(flat.rate_usd_kwh, params["flat_rate_usd_kwh"], "Flat prices")
    for part in [flat, zero]:
        equal(part.actual_kwh, part.baseline_kwh, "Unchanged consumption")
        equal(part.shifted_kwh, 0., "Spurious shifting")

    hourly["month"] = stamp.dt.tz_convert(TZ).dt.strftime("%Y-%m")
    hourly["gross"] = hourly.rate_usd_kwh * hourly.actual_kwh
    totals = hourly.groupby(ARM + ["date"])
    daily = pd.read_csv(POLICY / "daily.csv").set_index(ARM + ["date"]).sort_index()
    require(totals.size().index.equals(daily.index), "Day-replay coverage")
    equal(totals.baseline_kwh.sum(), totals.actual_kwh.sum(), "Daily energy conservation")
    for values, target in [(totals.actual_kwh.sum(), daily.energy_kwh), (totals.actual_kwh.max(), daily.peak_kw),
                           (totals.cost_usd.sum(), daily.cost_usd), (totals.gross.sum(), daily.gross_usd)]:
        equal(values, target, target.name)
    bill = pd.read_parquet(POLICY / "household_monthly.parquet")
    h["month"] = h.timestamp_utc.dt.tz_convert(TZ).dt.strftime("%Y-%m")
    reference = h.groupby(["month", "household_id"]).baseline_kwh.sum() * params["flat_rate_usd_kwh"]
    key = pd.MultiIndex.from_frame(bill[["month", "household_id"]])
    equal(bill.reference_usd, reference.reindex(key), "Household reference energy charges")
    equal(bill.rebate_usd, np.maximum(0., bill.gross_usd - (1 + bill.allowance) * bill.reference_usd),
          "Monthly household protection")
    equal(bill.net_usd, bill.gross_usd - bill.rebate_usd, "Household net charge")
    mk = ARM + ["month", "allowance"]
    require(not bill.duplicated(mk + ["household_id"]).any(), "Duplicate household bills")
    bill_totals = bill.groupby(mk)
    require(bill_totals.size().eq(100).all(), "Incomplete monthly household ledger")
    pm = pd.read_csv(POLICY / "portfolio_monthly.csv").set_index(mk).sort_index()
    require(bill_totals.size().index.equals(pm.index), "Portfolio/household ledger coverage")
    equal(pm.gross_usd, bill_totals.gross_usd.sum(), "Portfolio gross")
    equal(pm.net_usd, bill_totals.net_usd.sum(), "Portfolio net")
    equal(pm.rebate_usd, bill_totals.rebate_usd.sum(), "Supplier-funded rebates")
    phys = hourly.groupby(ARM + ["month"])[["cost_usd", "gross"]].sum().reindex(pm.index.droplevel("allowance"))
    equal(pm.cost_usd, phys.cost_usd, "Portfolio procurement")
    equal(pm.gross_usd, phys.gross, "Tariff collections vs household ledger")
    equal(pm.margin_usd, phys.gross - pm.rebate_usd.to_numpy() - phys.cost_usd, "Supplier margin")

    fine = pd.read_csv(POLICY / "quarterly_settlement.csv").set_index(ARM).sort_index()
    equal(fine.official_hourly_cost_usd, hourly.groupby(ARM).cost_usd.sum(), "Subhourly comparison anchor")
    equal(fine.quarter_shape_cost_usd - fine.official_hourly_cost_usd, fine.difference_usd, "Subhourly sensitivity")
    print(f"Verified {len(h):,} household hours, {len(p):,} paired forecast hours, "
          f"{len(hourly):,} scenario hours and {len(bill):,} protected household-month records.")


if __name__ == "__main__":
    main()
