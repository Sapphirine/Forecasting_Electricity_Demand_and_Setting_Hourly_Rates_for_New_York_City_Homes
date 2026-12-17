"""Verify the released operator, wholesale purchase and residential tariff ledgers offline."""

if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import argparse
import csv
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/forecast_upgrade"
PURCHASE = ROOT / "outputs/purchase_contest"
TARIFF = ROOT / "outputs/tariff_contest"
TZ = "America/New_York"


def near(left, right):
    np.testing.assert_allclose(left, right, rtol=1e-10, atol=1e-7)


def civil_days(index):
    return index.tz_convert(TZ).tz_localize(None).normalize()


def operator_checks(ctx, op, raw):
    assert op.index.equals(ctx.index) and op.index.is_unique
    days = civil_days(op.index)
    # Do wall-clock arithmetic before localizing around the DST change.
    cutoff = (days - pd.Timedelta(hours=20)).tz_localize(TZ).tz_convert("UTC")
    assert (ctx.decision_utc == cutoff).all()
    for name, minimum in [("operator", 1), ("older", 2)]:
        assert op[name + "_mw"].gt(0).all()
        issued = pd.DatetimeIndex(op[name + "_file_date"])
        lead = (days - issued).days
        assert ((minimum <= lead) & (lead <= 5)).all()
        assert (op[name + "_available_utc"] < cutoff).all()
        assert op[name + "_file_date"].groupby(days).nunique().eq(1).all()
        if raw:
            samples = [
                "2014-01-01",
                "2018-03-11",
                "2021-12-31",
                "2025-11-02",
                "2026-03-08",
                "2026-10-31",
            ]
            samples.append(days[lead > minimum][0].strftime("%Y-%m-%d"))
            for date in samples:
                data = op[days == date]
                vintage = pd.Timestamp(data[name + "_file_date"].iloc[0])
                path = (
                    ROOT / "data/raw/operator" / vintage.strftime("%Y%m01isolf_csv.zip")
                )
                member = vintage.strftime("%Y%m%disolf.csv")
                with ZipFile(path) as archive:
                    with archive.open(member) as stream:
                        zone = [
                            float(row["N.Y.C."])
                            for row in csv.DictReader(
                                io.TextIOWrapper(stream, encoding="utf-8-sig")
                            )
                            if row["Time Stamp"].startswith(
                                pd.Timestamp(date).strftime("%m/%d/%Y ")
                            )
                        ]
                    timestamp = pd.Timestamp(
                        *archive.getinfo(member).date_time, tz="Etc/GMT+5"
                    )
                assert (
                    data[name + "_available_utc"]
                    .eq(timestamp + pd.Timedelta(hours=12))
                    .all()
                )
                near(data[name + "_mw"], zone)


def past_hour(values, day, window):
    local = values.index.tz_convert(TZ)
    dates = civil_days(values.index)
    keep = (dates >= day - pd.Timedelta(days=window + 1)) & (
        dates <= day - pd.Timedelta(days=2)
    )
    # Give each civil day one vote even when the same local hour occurs twice.
    sample = values[keep].groupby([dates[keep], local[keep].hour]).mean()
    group = sample.groupby(level=1)
    return group.mean().where(group.count() >= max(4, window // 3)).fillna(0)


def check_sampled_plans(ctx, op, plan, config):
    matches = re.fullmatch(
        r"(operator|older)_(raw|corrected)_([.0-9]+)", config["forecast"]
    )
    product, correction, weight = matches.groups()
    weight = float(weight)
    days = civil_days(plan.index)
    for date in [
        "2018-01-01",
        "2020-11-01",
        "2022-01-01",
        "2025-11-02",
        "2026-03-08",
        "2026-10-31",
    ]:
        day = pd.Timestamp(date)
        block = plan[days == day]
        hours = block.index.tz_convert(TZ).hour
        official = op.loc[block.index, product + "_mw"].to_numpy()
        bias = np.zeros(len(block))
        if correction == "corrected":
            historical = ctx.zone_load_mw - op[product + "_mw"]
            bias = np.clip(
                past_hour(historical, day, 28).loc[hours],
                -0.05 * official,
                0.05 * official,
            )
        mix = (1 - weight) * block.local_champion.to_numpy() + weight * (
            official + np.asarray(bias)
        )
        near(mix, block.combined)
        rule = config["purchase"]
        if rule in ("point", "spread_60d", "spread_365d"):
            direction = np.zeros(len(mix))
            if rule != "point":
                window = int(rule.split("_")[1][:-1])
                spread = (
                    past_hour(ctx.rt_usd_mwh - ctx.da_usd_mwh, day, window)
                    .loc[hours]
                    .to_numpy()
                )
                direction = spread - np.average(spread, weights=mix)
                if np.max(abs(direction)) > 1e-12:
                    direction /= np.max(abs(direction))
            near(
                mix * (1 + config["max_hourly_adjustment"] * direction),
                block.selected_purchase_mwh,
            )


def purchase_checks(ctx, op):
    plan = pd.read_parquet(PURCHASE / "predictions.parquet")
    config = json.loads((PURCHASE / "choices.json").read_text())
    assert plan.index.is_unique and plan.index.is_monotonic_increasing
    days = civil_days(plan.index)
    near(
        plan[["zone_load_mw", "da_usd_mwh", "rt_usd_mwh"]],
        ctx.loc[plan.index, ["zone_load_mw", "da_usd_mwh", "rt_usd_mwh"]],
    )
    near(plan.operator_only, op.operator_mw.loc[plan.index])
    near(plan.older_operator_only, op.older_mw.loc[plan.index])
    available = plan.period == "validation"
    assert (plan.index[available] + pd.Timedelta(hours=1)).max() <= plan.loc[
        ~available, "decision_utc"
    ].min()
    forecast_stats = pd.read_csv(PURCHASE / "forecast_selection.csv").sort_values(
        ["relative_mae", "bias_correction", "operator_weight", "candidate"]
    )
    assert forecast_stats.candidate.iloc[0] == config["forecast"]
    for year in config["validation_years"]:
        sub = plan[(days.year == year) & available]
        relative = (sub.combined - sub.zone_load_mw).abs().mean() / (
            sub.incumbent - sub.zone_load_mw
        ).abs().mean()
        near(relative, forecast_stats.iloc[0][f"ratio_{year}"])

    shape = plan.groupby(days).size()
    partial = shape.index[shape < 23].strftime("%Y-%m-%d").tolist()
    assert partial == config["excluded_partial_purchase_dates"]
    mask = plan.selected_purchase_mwh.notna()
    assert mask.equals(
        pd.Series(~days.strftime("%Y-%m-%d").isin(partial), index=plan.index)
    )
    assert available[~mask].all()
    accepted = plan[mask].copy()
    accepted_days = civil_days(accepted.index)
    for day, hours in accepted.groupby(accepted_days).size().items():
        start = day.tz_localize(TZ)
        end = (day + pd.Timedelta(days=1)).tz_localize(TZ)
        assert hours == int((end - start) / pd.Timedelta(hours=1))
    near(
        (accepted.selected_purchase_mwh - accepted.combined)
        .groupby(accepted_days)
        .sum(),
        0,
    )
    assert (
        (accepted.selected_purchase_mwh - accepted.combined).abs()
        <= config["max_hourly_adjustment"] * accepted.combined + 1e-8
    ).all()
    amount = accepted.selected_purchase_mwh
    spread = accepted.da_usd_mwh - accepted.rt_usd_mwh
    reference = accepted.zone_load_mw * accepted.rt_usd_mwh + accepted.combined * spread
    friction = (
        config["friction_usd_per_mwh_moved"] * (amount - accepted.combined).abs() / 2
    )
    cost = accepted.zone_load_mw * accepted.rt_usd_mwh + amount * spread + friction
    selection = pd.read_csv(PURCHASE / "purchase_selection.csv")
    ranked = selection[selection.eligible].sort_values(
        "mean_annual_saving_per_mwh", ascending=False
    )
    assert ranked.rule.iloc[0] == config["purchase"]
    for year in config["validation_years"]:
        sub = accepted_days.year == year
        near(
            (reference[sub] - cost[sub]).sum() / accepted.zone_load_mw[sub].sum(),
            ranked.iloc[0][f"usd_mwh_{year}"],
        )
    tested = pd.read_csv(PURCHASE / "purchase_scores.csv").query("selected")
    for row in tested.itertuples():
        sub = accepted_days.year == row.year
        near(reference[sub].sum(), row.base_net_procurement_usd)
        near(cost[sub].sum(), row.net_procurement_usd)
        near((reference[sub] - cost[sub]).sum(), row.net_saving_usd)
        near(friction[sub].sum(), row.friction_usd)
        near(len(accepted[sub]), row.hours)
    for row in pd.read_csv(PURCHASE / "forecast_scores.csv").itertuples():
        sub = plan[days.year == row.year]
        err = sub[row.model] - sub.zone_load_mw
        near(err.abs().mean(), row.mae_mw)
        near(np.sqrt((err**2).mean()), row.rmse_mw)
    check_sampled_plans(ctx, op, plan, config)
    print(
        f"Verified {len(tested)} test-year wholesale settlements and {len(partial)} embargo-truncated validation dates."
    )


def retail_checks():
    hourly = pd.read_parquet(TARIFF / "hourly.parquet")
    monthly = pd.read_parquet(TARIFF / "bills.parquet")
    config = json.loads((TARIFF / "choice.json").read_text())
    keys = ["period", "arm", "rule"]
    summary = pd.read_csv(TARIFF / "summary.csv").set_index(keys)
    selection = pd.read_csv(TARIFF / "validation.csv")
    eligible = (
        selection.margin_usd
        >= selection.query("rule == 'flat'").margin_usd.item()
        - config["validation_max_margin_loss_fraction"] * selection.reference
    )
    assert selection.eligible.equals(eligible)
    assert (
        selection[eligible].sort_values(["objective", "rule"]).rule.iloc[0]
        == config["selected"]
    )
    assert not monthly.duplicated(keys + ["household_id", "month"]).any()
    near(monthly.net, np.minimum(monthly.gross, 1.02 * monthly.reference))
    near(monthly.rebate, monthly.gross - monthly.net)
    bills_by_case = monthly.groupby(keys)[["gross", "net", "rebate"]].sum()

    measurements = pd.read_parquet(ROOT / "data/processed/households.parquet")
    original = measurements.groupby("timestamp_utc").baseline_kwh.sum()
    for key, data in hourly.groupby(keys):
        r = summary.loc[key]
        t = pd.DatetimeIndex(data.timestamp_utc)
        baseline = original.loc[t]
        days = civil_days(t)
        assert t.is_unique
        demand = pd.Series(data.demand_kwh.to_numpy(), index=t)
        near(demand.groupby(days).sum(), baseline.groupby(days).sum())
        near(
            (demand * data.rate_usd_kwh.to_numpy()).sum(),
            bills_by_case.loc[key, "gross"],
        )
        near((data.reference_rate.to_numpy() * baseline).sum(), r.reference)
        near(
            (
                data.demand_kwh * data.rt_usd_mwh
                + data.purchase_kwh * (data.da_usd_mwh - data.rt_usd_mwh)
            ).sum()
            / 1000,
            r.cost_usd,
        )
        near(r.margin_usd, r.net_receipts - r.cost_usd)
        near(r.net_receipts, bills_by_case.loc[key, "net"])
        near(r.rebate, bills_by_case.loc[key, "rebate"])
        peaks = demand.groupby(days).max()
        near(peaks.max(), r.peak_kw)
        near(r.cost_usd + config["peak_weight"] * peaks.sum(), r.objective)
    old_hours = (
        pd.read_parquet(ROOT / "outputs/policy/hourly.parquet")
        .query("forecast=='weather' and policy=='optimized' and response=='standard'")
        .set_index("timestamp_utc")
    )
    old_bills = pd.read_parquet(
        ROOT / "outputs/policy/household_monthly.parquet"
    ).query(
        "forecast=='weather' and policy=='optimized' and response=='standard' and allowance==0.02"
    )
    for arm in ["incumbent", "challenger"]:
        ref = (
            hourly.query("period=='test' and arm==@arm and rule=='flat'")
            .set_index("timestamp_utc")
            .sort_index()
        )
        row = summary.loc[("test", arm, "original_posted")]
        demand = old_hours.actual_kwh.reindex(ref.index)
        peaks = demand.groupby(civil_days(ref.index)).max()
        cost = (
            demand * ref.rt_usd_mwh
            + ref.purchase_kwh * (ref.da_usd_mwh - ref.rt_usd_mwh)
        ).sum() / 1000
        near(row.cost_usd, cost)
        near(row.objective, cost + config["peak_weight"] * peaks.sum())
        near(row.margin_usd, old_bills.net_usd.sum() - cost)
    print(
        f"Verified {len(summary)} retail comparisons and {len(monthly):,} protected household-month scenarios."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-raw",
        action="store_true",
        help="Also recover operator forecasts from original NYISO ZIP members",
    )
    args = parser.parse_args()
    ctx = pd.read_parquet(DATA / "context.parquet")
    op = pd.read_parquet(DATA / "operator.parquet")
    operator_checks(ctx, op, args.from_raw)
    purchase_checks(ctx, op)
    retail_checks()
