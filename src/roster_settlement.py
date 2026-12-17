"""Estimate citywide tariff outcomes from two fixed 100-home rosters and test against the census."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from . import residential_contest as contest
from .citywide_inputs import CUTOFF, INPUT, TEST
from .forecast import features, replay_model
from .housing_sampling import survey_rows
from .ingest import HOURS, ROOT, TZ
from .pricing import protected_bill, schedule, settlement
from .roster_settlement_inputs import HISTORY, ROSTER
from .simulate import load_scenarios
from .inference import block_means

OUT = ROOT / "outputs/roster_settlement"
CASES = {
    "weather_information": ("history", "weather"),
    "joint_tariff_change": ("weather", "revised"),
}
SAMPLES = ("original_100", "stratified_100")
BILL_COLUMNS = ["net_usd", "rebate_usd"]
TEST_HOURS = HOURS[HOURS >= TEST]


def check_values(a, b):
    np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-10)


def source_records():
    city = pd.read_parquet(ROOT / "outputs/citywide/hourly.parquet").query(
        "scope=='all' and method=='refitted'"
    )
    retail = pd.read_parquet(ROOT / "outputs/citywide_tariff_contest/hourly.parquet")
    primary_bills = pd.read_parquet(ROOT / "outputs/citywide/household_monthly.parquet")
    new_bills = pd.read_parquet(
        ROOT / "outputs/citywide_tariff_contest/household_monthly.parquet"
    )
    measures = [
        "baseline_kwh",
        "delivered_kwh",
        "purchased_kwh",
        "rate_usd_kwh",
        "cost_usd",
    ]
    panels = {
        "history": city.query("forecast=='no_weather'"),
        "weather": city.query("forecast=='weather'"),
        "revised": retail.query("purchase=='challenger' and policy=='selected'"),
    }
    bills = {
        "history": primary_bills.query("forecast=='no_weather'"),
        "weather": primary_bills.query("forecast=='weather'"),
        "revised": new_bills.query("price_schedule=='selected_challenger'"),
    }
    for arm in panels:
        h = panels[arm].set_index("timestamp_utc").sort_index()[measures]
        pd.testing.assert_index_equal(h.index, TEST_HOURS, check_names=False)
        panels[arm] = h
        bills[arm] = bills[arm].set_index(["household_id", "month"]).sort_index()
    # The weather-informed original schedule and purchase are common to both published studies.
    old = (
        retail.query("purchase=='incumbent' and policy=='original'")
        .set_index("timestamp_utc")
        .sort_index()
    )
    check_values(panels["weather"][measures], old[measures])
    return panels, bills


def members_and_loads():
    homes = pd.read_csv(INPUT / "cohort.csv").set_index("household_id")
    original = homes.index[homes.prior_use.eq("primary100")]
    stratified = pd.read_csv(ROSTER).set_index("household_id")
    weights = {
        "original_100": pd.Series(len(homes) / len(original), index=original),
        "stratified_100": stratified.expansion_weight,
    }
    ids = original.union(stratified.index).sort_values()
    base, flex = [np.zeros((len(ids), len(TEST_HOURS)), dtype=float) for _ in range(2)]
    found = []
    for path in sorted(INPUT.glob("households-*.npz")):
        with np.load(path, allow_pickle=False) as f:
            block = f["household_id"]
            selected = np.isin(block, ids)
            if selected.any():
                pos = ids.get_indexer(block[selected])
                base[pos] = f["baseline_wh"][selected] / 1000
                flex[pos] = f["flexible_wh"][selected] / 1000
                found.extend(block[selected])
    np.testing.assert_array_equal(sorted(found), ids)
    for w in weights.values():
        assert w.index.is_unique and len(w) == 100 and (w > 0).all()
        check_values(w.sum(), len(homes))
    return homes, weights, ids, base, flex


def expand_meter_kwh(weights, baseline):
    """Preserve equal meter totals for the histogram tree's split points.

    All input readings are integer Wh. Floating-point dot products can break
    exact ties differently on different BLAS libraries. Sum each weight class
    in Wh first, then scale once in a stable order before converting to kWh.
    """
    weights = np.asarray(weights, dtype=np.float64)
    wh = np.asarray(baseline, dtype=np.float64) * 1000
    if (
        wh.ndim != 2
        or wh.size == 0
        or weights.shape != (len(wh),)
        or not np.isfinite(weights).all()
        or np.any(weights <= 0)
        or not np.isfinite(wh).all()
        or np.any(wh < 0)
        or np.any(np.abs(wh - np.rint(wh)) > 1e-8)
    ):
        raise ValueError("Expected one positive weight per whole-Wh profile")
    meters = np.rint(wh).astype(np.int64)
    total = np.zeros(wh.shape[1], dtype=np.float64)
    for weight in np.unique(weights):
        total += weight * meters[weights == weight].sum(axis=0)
    return total / 1000


def purchases(annual, *, strict_cutoff=True):
    """Refit all three orders with a shared, explicit reading convention."""
    f = contest.inputs("citywide12854")
    f["actual"] = annual
    y = f.actual.to_numpy()
    p = {}
    for arm, variant in [("history", "no_weather"), ("weather", "weather")]:
        x = features(f, "actual", variant)
        result = replay_model(f, "actual", "ridge", 300, x)
        p[arm] = result.prediction
    x, anchor, valid = contest.design(f, paired=False, strict_cutoff=strict_cutoff)
    blend = []
    for cut, start, end in contest.boundaries(f, "citywide12854", "test"):
        train = np.asarray(valid & (f.index + pd.Timedelta(hours=1) <= cut))
        test = np.asarray(valid & (f.index >= start) & (f.index < end))
        assert (f.index[train].max() + pd.Timedelta(hours=1)) <= f.decision_utc[
            test
        ].min()
        blend.append(contest.predictions(x, y, anchor.to_numpy(), train, test)["blend"])
    p["revised"] = pd.concat(blend)
    pred = pd.DataFrame(p)
    pd.testing.assert_index_equal(pred.index, TEST_HOURS, check_names=False)
    return pred


def sample_deliveries(homes, weights, ids, base, flex, city, published_bills, prices):
    flat = json.loads((ROOT / "outputs/policy/parameters.json").read_text())[
        "flat_rate_usd_kwh"
    ]
    hist = (
        pd.read_parquet(HISTORY).set_index("timestamp_utc").stratified_wh_per_home
        * len(homes)
        / 1000
    )
    orig = (
        pd.read_parquet(INPUT / "annual_hourly.parquet")
        .set_index("timestamp_utc")
        .primary100_baseline_wh
    )
    before = HOURS < TEST
    days = pd.Series(np.arange(len(TEST_HOURS)), index=TEST_HOURS.tz_convert(TZ).date)
    months = pd.Index(TEST_HOURS.tz_convert(TZ).strftime("%Y-%m")).unique()
    hourly, receipts = [], []
    for name, weight in weights.items():
        selected = weight.index
        b, f = [a[ids.get_indexer(selected)] for a in (base, flex)]
        baseline = expand_meter_kwh(weight, b)
        pre = (
            orig[before] * (len(homes) / len(selected)) / 1000
            if name == "original_100"
            else hist
        )
        pd.testing.assert_index_equal(pre.index, HOURS[before], check_names=False)
        annual = pd.concat([pre, pd.Series(baseline, index=TEST_HOURS)])
        # These rates and full-roster reference use the earlier contest clock.
        # The independent strict comparison recomputes all three order series.
        q = purchases(annual, strict_cutoff=False)
        participate = load_scenarios(selected, np.zeros(len(selected), dtype=bool))[
            "standard"
        ][0]
        room = np.maximum(
            0.05,
            3
            * homes.loc[selected, "development_flexible_wh"].to_numpy()
            / 1000
            / (HOURS < CUTOFF).sum(),
        )
        for arm, h in city.items():
            rates = h.rate_usd_kwh.to_numpy()
            delivered = np.zeros_like(b)
            for _, group in days.groupby(level=0):
                s = slice(group.iloc[0], group.iloc[-1] + 1)
                delivered[:, s], _ = schedule(
                    b[:, s], f[:, s], rates[s], participate, room
                )
                check_values(b[:, s].sum(axis=1), delivered[:, s].sum(axis=1))
            d = weight.to_numpy() @ delivered
            hrec = pd.DataFrame(
                {"baseline_kwh": baseline, "purchased_kwh": q[arm], "delivered_kwh": d},
                index=TEST_HOURS,
            )
            hrec["cost_usd"] = settlement(
                q[arm], d, prices.da_usd_mwh / 1000, prices.rt_usd_mwh / 1000
            )
            hourly.append(hrec.assign(roster=name, arm=arm))
            for month in months:
                field = TEST_HOURS.tz_convert(TZ).strftime("%Y-%m") == month
                reference = b[:, field].sum(axis=1) * flat
                net, rebate = protected_bill(
                    delivered[:, field] @ rates[field], reference, 0.02
                )
                released = published_bills[arm].xs(month, level="month").loc[selected]
                check_values(net, released.net_usd)
                check_values(rebate, released.rebate_usd)
                receipts.append(
                    dict(
                        roster=name,
                        arm=arm,
                        month=month,
                        net_usd=weight @ net,
                        rebate_usd=weight @ rebate,
                    )
                )
    for arm, h in city.items():
        hourly.append(h.drop(columns="rate_usd_kwh").assign(roster="census", arm=arm))
        m = published_bills[arm].groupby("month")[BILL_COLUMNS].sum()
        receipts.extend(
            m.reset_index().assign(arm=arm, roster="census").to_dict("records")
        )
    return pd.concat(hourly).rename_axis("timestamp_utc").reset_index(), pd.DataFrame(
        receipts
    )


def outcomes(hourly, bills, prices):
    daily, summary = [], []
    spread = (prices.da_usd_mwh - prices.rt_usd_mwh) / 1000
    truth = (
        hourly.query("roster=='census' and arm=='weather'")
        .set_index("timestamp_utc")
        .baseline_kwh
    )
    for name, group in hourly.groupby("roster", sort=False):
        for contrast, (first, second) in CASES.items():
            a, b = [
                group.loc[group.arm.eq(key)].set_index("timestamp_utc")
                for key in (first, second)
            ]
            dates = a.index.tz_convert(TZ).date
            hour = pd.DataFrame(
                {
                    "saving_usd": a.cost_usd - b.cost_usd,
                    "purchase_saving_usd": (a.purchased_kwh - b.purchased_kwh) * spread,
                    "delivery_saving_usd": (a.delivered_kwh - b.delivered_kwh)
                    * prices.rt_usd_mwh
                    / 1000,
                }
            )
            check_values(
                hour.saving_usd, hour.purchase_saving_usd + hour.delivery_saving_usd
            )
            d = hour.groupby(dates).sum()
            d["daily_peak_reduction_kw"] = (
                a.delivered_kwh.groupby(dates).max()
                - b.delivered_kwh.groupby(dates).max()
            )
            daily.append(
                d.rename_axis("date")
                .reset_index()
                .assign(roster=name, contrast=contrast)
            )
            cash = bills.loc[bills.roster.eq(name)].groupby("arm")[BILL_COLUMNS].sum()
            # A second settlement evaluates the sample-informed buys against the known full population's delivery.
            actual_a, actual_b = [
                hourly.query("roster=='census' and arm==@key").set_index(
                    "timestamp_utc"
                )
                for key in (first, second)
            ]
            deployed = (
                hour.purchase_saving_usd.sum()
                + (
                    (actual_a.delivered_kwh - actual_b.delivered_kwh)
                    * prices.rt_usd_mwh
                    / 1000
                ).sum()
            )
            summary.append(
                dict(
                    roster=name,
                    contrast=contrast,
                    **hour.sum().to_dict(),
                    daily_peak_reduction_kw=d.daily_peak_reduction_kw.mean(),
                    saving_on_census_delivery_usd=deployed,
                    peak_of_period_reduction_kw=a.delivered_kwh.max()
                    - b.delivered_kwh.max(),
                    net_receipts_change_usd=cash.at[second, "net_usd"]
                    - cash.at[first, "net_usd"],
                    rebates_change_usd=cash.at[second, "rebate_usd"]
                    - cash.at[first, "rebate_usd"],
                    first_purchase_mae_vs_census_kwh=(a.purchased_kwh - truth)
                    .abs()
                    .mean(),
                    second_purchase_mae_vs_census_kwh=(b.purchased_kwh - truth)
                    .abs()
                    .mean(),
                )
            )
    return pd.DataFrame(summary), pd.concat(daily, ignore_index=True)


def sensitivity(daily):
    rows = []
    n = daily.date.nunique()
    calendar = pd.DatetimeIndex(sorted(pd.to_datetime(daily.date).unique()))
    if not calendar.equals(pd.date_range(calendar[0], periods=n, freq="D")):
        raise ValueError("Expected consecutive calendar days")
    for contrast, g in daily.groupby("contrast"):
        for metric in [
            "saving_usd",
            "purchase_saving_usd",
            "delivery_saving_usd",
            "daily_peak_reduction_kw",
        ]:
            series = g.pivot(index="date", columns="roster", values=metric).sort_index()
            bias = series[list(SAMPLES)].subtract(series.census, axis=0)
            # Compare absolute errors in the period estimate, preserving all three groups on each draw.
            factor = 1 if metric == "daily_peak_reduction_kw" else n
            errors = bias.mean().abs() * factor
            for length in (7, 14, 28):
                # Both columns use the same starts. Blocks never cross year-end.
                resampled = [np.abs(block_means(bias[col], length)) * factor for col in bias]
                lo, hi = np.quantile(resampled[0] - resampled[1], [0.025, 0.975])
                rows.append(
                    dict(
                        contrast=contrast,
                        metric=metric,
                        block_days=length,
                        original_absolute_error=errors.iloc[0],
                        stratified_absolute_error=errors.iloc[1],
                        error_reduction=errors.iloc[0] - errors.iloc[1],
                        reduction_lower95=lo,
                        reduction_upper95=hi,
                    )
                )
    return pd.DataFrame(rows)


def repeated_bills(homes, bills):
    keys, w = survey_rows(homes, draws=256)
    use = keys.homes.eq(100) & keys.design.isin(
        ["uniform", "borough_and_preperiod_quintile"]
    )
    w = w[use.to_numpy()] * len(homes)
    rows = []
    for contrast, (a, b) in CASES.items():
        diff = (
            (bills[b][BILL_COLUMNS] - bills[a][BILL_COLUMNS])
            .groupby("household_id")
            .sum()
            .loc[homes.index]
        )
        est = w @ diff.to_numpy()
        for j, metric in enumerate(BILL_COLUMNS):
            vals = keys.loc[use, ["draw", "design"]].copy()
            vals["absolute_error_usd"] = np.abs(est[:, j] - diff[metric].sum())
            rows.append(vals.assign(contrast=contrast, metric=metric))
    return pd.concat(rows, ignore_index=True)


def verify(out):
    hourly = pd.read_parquet(out / "hourly.parquet")
    bills = pd.read_csv(out / "bills.csv")
    prices = (
        pd.read_parquet(ROOT / "data/processed/context.parquet")
        .set_index("timestamp_utc")
        .loc[TEST_HOURS]
    )
    assert (
        len(hourly) == 9 * len(TEST_HOURS)
        and not hourly.duplicated(["timestamp_utc", "roster", "arm"]).any()
    )
    assert (
        len(bills) == 3 * 3 * 6
        and not bills.duplicated(["month", "arm", "roster"]).any()
    )
    for _, h in hourly.groupby(["roster", "arm"]):
        h = h.set_index("timestamp_utc").sort_index()
        pd.testing.assert_index_equal(h.index, TEST_HOURS, check_names=False)
        check_values(
            h.cost_usd,
            settlement(
                h.purchased_kwh,
                h.delivered_kwh,
                prices.da_usd_mwh / 1000,
                prices.rt_usd_mwh / 1000,
            ),
        )
    summary, daily = outcomes(hourly, bills, prices)
    pd.testing.assert_frame_equal(summary, pd.read_csv(out / "summary.csv"), atol=1e-6)
    pd.testing.assert_frame_equal(
        daily.assign(date=daily.date.astype(str)),
        pd.read_csv(out / "daily.csv"),
        atol=1e-6,
    )
    pd.testing.assert_frame_equal(
        sensitivity(daily), pd.read_csv(out / "uncertainty.csv"), atol=1e-6
    )
    baseline = (
        pd.read_csv(ROOT / "outputs/citywide/components.csv")
        .query("method=='refitted'")
        .iloc[0]
    )
    change = (
        pd.read_csv(ROOT / "outputs/citywide_tariff_contest/contrasts.csv")
        .query("comparison=='joint_change'")
        .iloc[0]
    )
    ref = summary.query("roster=='census'").set_index("contrast")
    check_values(
        ref.loc["weather_information", ["saving_usd", "purchase_saving_usd"]].astype(
            float
        ),
        [baseline.weather_saving_usd, baseline.purchase_component_usd],
    )
    check_values(
        ref.loc[
            "joint_tariff_change", ["saving_usd", "daily_peak_reduction_kw"]
        ].astype(float),
        [change.cost_saving_usd, change.daily_peak_reduction_kw],
    )
    estimates = pd.read_parquet(
        ROOT / "outputs/housing_sampling/representative_hourly.parquet"
    ).set_index("timestamp_utc")
    for name, col in [
        ("stratified_100", "representative_w_per_home"),
        ("original_100", "original_100_w_per_home"),
    ]:
        h = hourly.query("roster==@name and arm=='weather'").set_index("timestamp_utc")
        check_values(h.baseline_kwh, estimates[col] * 12854 / 1000)
    homes = pd.read_csv(INPUT / "cohort.csv").set_index("household_id")
    original = homes.index[homes.prior_use.eq("primary100")]
    weights = {
        "original_100": pd.Series(len(homes) / len(original), index=original),
        "stratified_100": pd.read_csv(ROSTER)
        .set_index("household_id")
        .expansion_weight,
    }
    original_hours = pd.read_parquet(ROOT / "outputs/policy/hourly.parquet").query(
        "policy=='optimized' and response=='standard'"
    )
    for arm, variant in [("weather", "weather"), ("history", "no_weather")]:
        q = hourly.query("roster=='original_100' and arm==@arm").set_index(
            "timestamp_utc"
        )
        reference = original_hours.query("forecast==@variant").set_index(
            "timestamp_utc"
        )
        check_values(
            q.purchased_kwh,
            reference.loc[q.index, "purchased_kwh"] * len(homes) / len(original),
        )
    _, published_bills = source_records()
    for name, weight in weights.items():
        for arm, ledger in published_bills.items():
            totals = (
                ledger[BILL_COLUMNS]
                .mul(weight, level="household_id", axis=0)
                .groupby("month")
                .sum()
            )
            actual = bills.query("roster==@name and arm==@arm").set_index("month")
            check_values(actual[BILL_COLUMNS], totals.loc[actual.index])
    pd.testing.assert_frame_equal(
        repeated_bills(homes, published_bills),
        pd.read_csv(out / "bill_draws.csv"),
        atol=1e-6,
    )
    print(
        f"Checked {len(hourly):,} estimates and reference hour records, 54 aggregated monthly bills, both census contrasts and 256 paired billing draws."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.check:
        verify(args.output)
        return
    homes, weights, ids, base, flex = members_and_loads()
    city, published_bills = source_records()
    prices = (
        pd.read_parquet(ROOT / "data/processed/context.parquet")
        .set_index("timestamp_utc")
        .loc[TEST_HOURS]
    )
    with threadpool_limits(limits=2):
        hourly, bills = sample_deliveries(
            homes, weights, ids, base, flex, city, published_bills, prices
        )
    summary, daily = outcomes(hourly, bills, prices)
    args.output.mkdir(parents=True, exist_ok=True)
    hourly.to_parquet(args.output / "hourly.parquet", index=False, compression="zstd")
    bills.to_csv(args.output / "bills.csv", index=False)
    summary.to_csv(args.output / "summary.csv", index=False)
    daily.to_csv(args.output / "daily.csv", index=False)
    sensitivity(daily).to_csv(args.output / "uncertainty.csv", index=False)
    repeated_bills(homes, published_bills).to_csv(
        args.output / "bill_draws.csv", index=False
    )
    verify(args.output)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
