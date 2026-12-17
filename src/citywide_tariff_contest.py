"""Replay the frozen 100-home retail experiment on all eligible NYC dwelling models."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .citywide import read_inputs
from .citywide_inputs import CUTOFF, TEST
from .ingest import HOURS, ROOT, TZ
from .pricing import STANDARD, protected_bill, schedule, settlement
from .simulate import SEED, load_scenarios

OUT = ROOT / "outputs/citywide_tariff_contest"
OUTPUTS = ROOT / "outputs"
ARMS = ("incumbent", "challenger")
CAP = 0.02


def check_close(left, right, atol=1e-7):
    np.testing.assert_allclose(left, right, rtol=1e-11, atol=atol)


def align(frame, times):
    frame = frame.set_index("timestamp_utc").sort_index()
    pd.testing.assert_index_equal(frame.index, times, check_names=False)
    if frame.empty or not frame.index.is_unique:
        raise ValueError("Expected one record per delivery hour")
    return frame


def plans(times):
    tariff = OUTPUTS / "tariff_contest"
    choice = json.loads((tariff / "choice.json").read_text())
    original = pd.read_parquet(OUTPUTS / "policy/hourly.parquet").query(
        "policy=='optimized' and forecast=='weather' and response=='standard'"
    )
    original = align(original, times)
    if not (original.tariff_posted_utc < times).all():
        raise ValueError("An original price was posted after delivery started")
    chosen_rates = pd.read_parquet(tariff / "hourly.parquet")
    chosen_rates = chosen_rates.loc[
        (chosen_rates.period == "test") & (chosen_rates.rule == choice["selected"])
    ]
    prices = {"original": original.rate_usd_kwh}
    for arm in ARMS:
        chosen = align(chosen_rates.loc[chosen_rates.arm == arm], times)
        check_close(chosen.reference_rate, choice["test_flat"])
        prices[f"selected_{arm}"] = chosen.rate_usd_kwh
    forecasts = pd.read_parquet(OUTPUTS / "residential_contest/predictions.parquet")
    city = align(forecasts.query("study=='citywide12854' and stage=='test'"), times)
    if not (
        (city.fit_last_label_end_utc <= city.decision_utc) & (city.decision_utc < times)
    ).all():
        raise ValueError("Citywide demand foresight check failed")
    matching = align(
        pd.read_parquet(OUTPUTS / "citywide/refitted_predictions.parquet"), times
    )
    check_close(city.incumbent, matching.weather)
    check_close(city.actual_kwh, matching.actual)
    market = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index(
        "timestamp_utc"
    )
    check_close(
        city[["da_usd_mwh", "rt_usd_mwh"]],
        market.loc[times, ["da_usd_mwh", "rt_usd_mwh"]],
    )
    forecasts = city[["incumbent", "selected_kwh"]].rename(
        columns={"selected_kwh": "challenger"}
    )
    prices = pd.DataFrame(prices)
    if not np.isfinite(prices).all().all() or not np.isfinite(forecasts).all().all():
        raise ValueError("Incomplete delivery prices or forecasts")
    return choice, prices, forecasts, city


def replay(homes, base, flex, prices, flat):
    times = prices.index
    civil = times.tz_convert(TZ)
    days = pd.Series(np.arange(len(times)), index=civil.date)
    months = pd.Index(civil.strftime("%Y-%m").unique())
    participants, _ = load_scenarios(homes.index, np.zeros(len(homes), bool))[
        "standard"
    ]
    room = np.maximum(
        0.05,
        3 * homes.development_flexible_wh.to_numpy() / 1000 / (HOURS < CUTOFF).sum(),
    )
    keys = list(prices.columns)
    hourly = {key: np.zeros((len(times), 3)) for key in keys}
    gross, outbound = [np.zeros((len(keys), len(months), len(homes))) for _ in range(2)]
    baseline = np.zeros((len(months), len(homes)))
    max_imbalance = 0.0
    for label, positions in days.groupby(level=0):
        s = slice(positions.iloc[0], positions.iloc[-1] + 1)
        month_pos = months.get_loc(label.strftime("%Y-%m"))
        b = base[:, s].astype(float) / 1000
        f = flex[:, s].astype(float) / 1000
        daily_kwh = b.sum(axis=1)
        baseline[month_pos] += daily_kwh
        max_out = STANDARD.eligible_share * participants[:, None] * f
        for j, key in enumerate(keys):
            rates = prices[key].to_numpy()[s]
            delivered, moved = schedule(b, f, rates, participants, room)
            balance = np.max(np.abs(delivered.sum(axis=1) - daily_kwh))
            max_imbalance = max(max_imbalance, float(balance))
            if (
                balance > 2e-10
                or np.any(delivered < -1e-10)
                or np.any(moved > max_out + 1e-10)
            ):
                raise ValueError(
                    f"Residential capacity, balance or nonnegativity check failed on {label}"
                )
            if np.any(delivered - b + moved > room[:, None] + 1e-10):
                raise ValueError("Receiving-hour headroom exceeded")
            gross[j, month_pos] += delivered @ rates
            outbound[j, month_pos] += moved.sum(axis=1)
            hourly[key][s] = np.column_stack(
                [b.sum(axis=0), delivered.sum(axis=0), moved.sum(axis=0)]
            )
    bills = []
    for j, key in enumerate(keys):
        for m, month in enumerate(months):
            ref = flat * baseline[m]
            net, rebate = protected_bill(gross[j, m], ref, CAP)
            if np.any(net > (1 + CAP) * ref + 1e-10):
                raise ValueError("Household bill cap exceeded")
            bills.append(
                pd.DataFrame(
                    dict(
                        household_id=homes.index,
                        month=month,
                        price_schedule=key,
                        county=homes.county.to_numpy(),
                        cohort=homes.prior_use.to_numpy(),
                        participant=participants,
                        baseline_kwh=baseline[m],
                        shifted_kwh=outbound[j, m],
                        gross_usd=gross[j, m],
                        reference_usd=ref,
                        net_usd=net,
                        rebate_usd=rebate,
                    )
                )
            )
    return hourly, pd.concat(bills, ignore_index=True), max_imbalance


def check_ledgers(bills, selected):
    keys = ["household_id", "month"]
    values = ["gross_usd", "net_usd", "reference_usd", "rebate_usd"]
    primary = (
        pd.read_parquet(OUTPUTS / "tariff_contest/bills.parquet")
        .query("period=='test' and rule==@selected")
        .rename(columns={v.removesuffix("_usd"): v for v in values})
    )
    prior_all = pd.read_parquet(OUTPUTS / "citywide/household_monthly.parquet").query(
        "forecast=='weather'"
    )
    for label, group in bills.groupby("price_schedule"):
        if label == "original":
            reference = prior_all
            cols = values + ["shifted_kwh"]
        else:
            arm = label.removeprefix("selected_")
            reference = primary.loc[primary.arm == arm]
            group = group.loc[group.cohort == "primary100"]
            cols = values
        actual = group.set_index(keys).sort_index()
        expected = reference.set_index(keys).sort_index()
        pd.testing.assert_index_equal(actual.index, expected.index)
        check_close(actual[cols], expected[cols])


def evaluate(prices, forecasts, city, hourly, bills, peak_weight):
    summaries, hour_records, day_records = [], [], []
    for arm in ARMS:
        for policy, key in [("original", "original"), ("selected", f"selected_{arm}")]:
            h = pd.DataFrame(
                hourly[key],
                index=prices.index,
                columns=["baseline_kwh", "delivered_kwh", "shifted_kwh"],
            )
            h.index.name = "timestamp_utc"
            h["purchased_kwh"] = forecasts[arm]
            h["rate_usd_kwh"] = prices[key]
            h["da_usd_mwh"], h["rt_usd_mwh"] = city.da_usd_mwh, city.rt_usd_mwh
            h["cost_usd"] = settlement(
                h.purchased_kwh,
                h.delivered_kwh,
                h.da_usd_mwh / 1000,
                h.rt_usd_mwh / 1000,
            )
            h["date"] = h.index.tz_convert(TZ).strftime("%Y-%m-%d")
            h["purchase"], h["policy"], h["price_schedule"] = arm, policy, key
            check_close(h.baseline_kwh, city.actual_kwh)
            daily = h.groupby("date").agg(
                peak_kw=("delivered_kwh", "max"),
                cost_usd=("cost_usd", "sum"),
                shifted_kwh=("shifted_kwh", "sum"),
                energy_kwh=("delivered_kwh", "sum"),
            )
            daily["purchase"], daily["policy"] = arm, policy
            b = bills[bills.price_schedule == key]
            ref = b.reference_usd.sum()
            cost = h.cost_usd.sum()
            receipts = b.net_usd.sum()
            check_close((h.delivered_kwh * prices[key]).sum(), b.gross_usd.sum())
            check_close(h.delivered_kwh.sum(), b.baseline_kwh.sum())
            check_close(h.shifted_kwh.sum(), b.shifted_kwh.sum())
            change = (
                100 * (b.net_usd - b.reference_usd) / b.reference_usd.replace(0, np.nan)
            )
            summaries.append(
                dict(
                    purchase=arm,
                    policy=policy,
                    price_schedule=key,
                    hours=len(h),
                    days=len(daily),
                    homes=b.household_id.nunique(),
                    hourly_forecast_mae_kwh=(h.purchased_kwh - h.baseline_kwh)
                    .abs()
                    .mean(),
                    peak_kw=daily.peak_kw.max(),
                    mean_daily_peak_kw=daily.peak_kw.mean(),
                    energy_kwh=daily.energy_kwh.sum(),
                    shifted_kwh=daily.shifted_kwh.sum(),
                    cost_usd=cost,
                    net_receipts_usd=receipts,
                    margin_usd=receipts - cost,
                    reference_usd=ref,
                    rebate_usd=b.rebate_usd.sum(),
                    rebated_homes=b.loc[b.rebate_usd > 1e-8, "household_id"].nunique(),
                    rebated_months=(b.rebate_usd > 1e-8).sum(),
                    mean_bill_change_pct=change.mean(),
                    p95_bill_change_pct=change.quantile(0.95),
                    maximum_bill_change_pct=change.max(),
                    objective_usd=cost + peak_weight * daily.peak_kw.sum(),
                )
            )
            hour_records.append(h.reset_index())
            day_records.append(daily.reset_index())
    return (
        pd.DataFrame(summaries),
        pd.concat(hour_records, ignore_index=True),
        pd.concat(day_records, ignore_index=True),
    )


def contrasts(h, daily):
    cases = [
        (
            "forecast_under_original",
            ("incumbent", "original"),
            ("challenger", "original"),
        ),
        (
            "tariff_under_incumbent",
            ("incumbent", "original"),
            ("incumbent", "selected"),
        ),
        (
            "tariff_under_challenger",
            ("challenger", "original"),
            ("challenger", "selected"),
        ),
        (
            "forecast_under_selected",
            ("incumbent", "selected"),
            ("challenger", "selected"),
        ),
        ("joint_change", ("incumbent", "original"), ("challenger", "selected")),
    ]
    hour = {
        k: v.set_index("timestamp_utc").sort_index()
        for k, v in h.groupby(["purchase", "policy"])
    }
    day = {
        k: v.set_index("date").sort_index()
        for k, v in daily.groupby(["purchase", "policy"])
    }
    results = []
    n = len(next(iter(day.values())))
    rng = np.random.default_rng(SEED)
    starts = rng.integers(0, n, size=(2000, int(np.ceil(n / 7))))
    draws = (starts[:, :, None] + np.arange(7)).reshape(2000, -1)[:, :n] % n
    for name, before, after in cases:
        a, b = hour[before], hour[after]
        purchase = (
            (a.purchased_kwh - b.purchased_kwh) * (a.da_usd_mwh - a.rt_usd_mwh) / 1000
        ).sum()
        demand = ((a.delivered_kwh - b.delivered_kwh) * a.rt_usd_mwh / 1000).sum()
        savings = a.cost_usd.sum() - b.cost_usd.sum()
        check_close(savings, purchase + demand)
        row = dict(
            comparison=name,
            cost_saving_usd=savings,
            purchase_component_usd=purchase,
            delivery_component_usd=demand,
        )
        for col, tag in [
            ("cost_usd", "daily_cost_saving_usd"),
            ("peak_kw", "daily_peak_reduction_kw"),
        ]:
            deltas = (day[before][col] - day[after][col]).to_numpy()
            low, high = np.quantile(deltas[draws].mean(axis=1), [0.025, 0.975])
            row.update({tag: deltas.mean(), tag + "_low95": low, tag + "_high95": high})
        results.append(row)
    return pd.DataFrame(results)


def run(out):
    homes, base, flex, _ = read_inputs()
    times = HOURS[HOURS >= TEST]
    choice, prices, forecasts, city = plans(times)
    hourly, bills, imbalance = replay(homes, base, flex, prices, choice["test_flat"])
    check_ledgers(bills, choice["selected"])
    summary, h, d = evaluate(
        prices, forecasts, city, hourly, bills, choice["peak_weight"]
    )
    comparisons = contrasts(h, d)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "summary.csv", index=False)
    comparisons.to_csv(out / "contrasts.csv", index=False)
    d.to_csv(out / "daily.csv", index=False)
    h.to_parquet(out / "hourly.parquet", compression="zstd", index=False)
    bills.to_parquet(out / "household_monthly.parquet", compression="zstd", index=False)
    borough = (
        bills.groupby(["price_schedule", "county"])
        .agg(
            homes=("household_id", "nunique"),
            household_months=("net_usd", "size"),
            net_usd=("net_usd", "sum"),
            reference_usd=("reference_usd", "sum"),
            rebate_usd=("rebate_usd", "sum"),
            shifted_kwh=("shifted_kwh", "sum"),
        )
        .reset_index()
    )
    borough["aggregate_bill_change_pct"] = 100 * (
        borough.net_usd / borough.reference_usd - 1
    )
    borough.to_csv(out / "borough_bills.csv", index=False)
    metadata = dict(
        selected_rule=choice["selected"],
        flat_usd_kwh=choice["test_flat"],
        monthly_bill_cap=CAP,
        participants=bills.loc[bills.participant, "household_id"].nunique(),
        homes=len(homes),
        source_homes=choice["household_count"],
        household_months=len(bills.drop_duplicates(["household_id", "month"])),
        schedules=list(prices),
        max_household_day_energy_error_kwh=imbalance,
        hours=len(times),
        source_schedule_sha256={
            k: hashlib.sha256(np.array(prices[k], dtype="<f8").tobytes()).hexdigest()
            for k in prices
        },
        citywide_selected_forecast=city.selected_model.unique().item(),
        cohort_counts=homes.prior_use.value_counts().to_dict(),
        first_delivery_utc=times[0].isoformat(),
        last_delivery_utc=times[-1].isoformat(),
        paired_interval="2000 circular 7-day blocks, paired across all four arms, seed 6893",
    )
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        summary[
            [
                "purchase",
                "policy",
                "hourly_forecast_mae_kwh",
                "mean_daily_peak_kw",
                "cost_usd",
                "margin_usd",
                "rebate_usd",
            ]
        ].to_string(index=False)
    )
    print(comparisons.to_string(index=False))


def verify_saved(out):
    times = HOURS[HOURS >= TEST]
    choice, prices, forecasts, city = plans(times)
    records = pd.read_parquet(out / "hourly.parquet")
    ledger = pd.read_parquet(out / "household_monthly.parquet")
    reported = pd.read_csv(out / "summary.csv").set_index(["purchase", "policy"])
    if len(reported) != 4 or len(records) != 4 * len(times):
        raise ValueError("Missing forecast and tariff combination")
    if (
        len(ledger) != 12854 * 6 * 3
        or ledger.duplicated(["household_id", "month", "price_schedule"]).any()
    ):
        raise ValueError("Missing or duplicated bills")
    check_ledgers(ledger, choice["selected"])
    check_close(ledger.reference_usd, ledger.baseline_kwh * choice["test_flat"])
    check_close(
        ledger.rebate_usd, np.maximum(0, ledger.gross_usd - 1.02 * ledger.reference_usd)
    )
    check_close(ledger.net_usd, ledger.gross_usd - ledger.rebate_usd)
    for (arm, policy), hours in records.groupby(["purchase", "policy"]):
        block = align(hours, times)
        key = "original" if policy == "original" else f"selected_{arm}"
        check_close(block.rate_usd_kwh, prices[key])
        check_close(block.purchased_kwh, forecasts[arm])
        check_close(block.baseline_kwh, city.actual_kwh)
        check_close(
            block.cost_usd,
            (
                (city.da_usd_mwh - city.rt_usd_mwh) * forecasts[arm]
                + city.rt_usd_mwh * block.delivered_kwh
            )
            / 1000,
        )
        daily = block.groupby("date").agg(
            {"baseline_kwh": "sum", "delivered_kwh": "sum"}
        )
        check_close(daily.delivered_kwh, daily.baseline_kwh)
        subtotal = ledger.loc[ledger.price_schedule == key]
        row = reported.loc[arm, policy]
        check_close(row.cost_usd, block.cost_usd.sum())
        check_close(row.margin_usd, subtotal.net_usd.sum() - block.cost_usd.sum())
        check_close(
            row.mean_daily_peak_kw, block.groupby("date").delivered_kwh.max().mean()
        )
        check_close(subtotal.shifted_kwh.sum(), block.shifted_kwh.sum())
    print(
        "Verified four hourly settlements, all three household bill ledgers and both 100-home transfers."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=OUT)
    p.add_argument(
        "--check",
        action="store_true",
        help="Independently reconcile the exported records",
    )
    args = p.parse_args()
    with threadpool_limits(limits=2):
        if args.check:
            verify_saved(args.output)
        else:
            run(args.output)
