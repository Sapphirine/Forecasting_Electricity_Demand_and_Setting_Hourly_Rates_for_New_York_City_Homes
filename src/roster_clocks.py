"""Matched availability test on three expanded rosters, with posted prices fixed.

Only the demand history in the blended order differs between the two runs.
Historical rates are supplied as decisions, not repriced counterfactuals.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .annual_panel import batches, sources
from .inference import paired, block_means
from .roster_settlement import (
    ROOT,
    HOURS,
    TZ,
    TEST,
    TEST_HOURS,
    SAMPLES,
    HISTORY,
    INPUT,
    OUT as EARLIER,
    members_and_loads,
    expand_meter_kwh,
    purchases,
)
from .residential_contest import inputs

OUT = ROOT / "outputs/validation/rosters"
TOL = dict(rtol=1.0e-11, atol=1.0e-7)


def order_inputs():
    """Verify both samples over all hours and retain the original input rounding."""
    homes, weights, ids, _, _ = members_and_loads()
    roster = sources().index.to_numpy()
    if len(roster) != len(homes):
        raise ValueError("Annual panel has the wrong roster")
    base = np.empty((len(ids), len(HOURS)))
    population = np.zeros(len(HOURS), dtype=np.int64)
    seen = np.zeros(len(ids), dtype=int)
    for group, values, _ in batches(roster, HOURS):
        take = np.isin(group, ids)
        target = ids.get_indexer(group[take])
        base[target] = values[take] / 1000
        seen[target] += 1
        population += values.sum(axis=0, dtype=np.int64)
    np.testing.assert_array_equal(seen, np.ones(len(ids)))
    full = inputs("citywide12854").actual
    np.testing.assert_array_equal(full.to_numpy(), population / 1000)
    before = HOURS < TEST
    archived = {
        "original_100": pd.read_parquet(INPUT / "annual_hourly.parquet")
        .set_index("timestamp_utc")
        .primary100_baseline_wh.loc[before]
        * (len(roster) / 100)
        / 1000,
        "stratified_100": pd.read_parquet(HISTORY)
        .set_index("timestamp_utc")
        .stratified_wh_per_home
        * len(roster)
        / 1000,
    }
    out = {}
    for name, w in weights.items():
        series = pd.Series(
            expand_meter_kwh(w, base[ids.get_indexer(w.index)]), index=HOURS
        )
        pd.testing.assert_series_equal(
            series.loc[before],
            archived[name],
            check_names=False,
            check_freq=False,
            **TOL,
        )
        # Use identical pre-period values at both gates so tree split ties
        # cannot masquerade as the effect of dropping a final reading.
        series.loc[before] = archived[name]
        out[name] = series
    return {**out, "census": full}


def refit():
    result = []
    ledger = pd.read_parquet(EARLIER / "hourly.parquet")
    with threadpool_limits(limits=2):
        for name, series in order_inputs().items():
            print("Replaying both reading clocks for", name, flush=True)
            earlier = purchases(series, strict_cutoff=False)
            strict = purchases(series, strict_cutoff=True)
            prior = ledger.loc[ledger.roster == name].pivot(
                index="timestamp_utc", columns="arm", values="purchased_kwh"
            )
            np.testing.assert_allclose(earlier, prior[earlier.columns], **TOL)
            np.testing.assert_allclose(
                earlier[["history", "weather"]], strict[["history", "weather"]], **TOL
            )
            result.append(
                pd.DataFrame(
                    dict(
                        roster=name,
                        weather=earlier.weather,
                        inclusive=earlier.revised,
                        strict=strict.revised,
                    )
                )
                .rename_axis("timestamp_utc")
                .reset_index()
            )
    return pd.concat(result, ignore_index=True)


def results(orders):
    context = (
        pd.read_parquet(ROOT / "data/processed/context.parquet")
        .set_index("timestamp_utc")
        .loc[TEST_HOURS]
    )
    ledger = pd.read_parquet(EARLIER / "hourly.parquet")
    if set(orders.roster) != {*SAMPLES, "census"}:
        raise ValueError("Expected both samples and the population")
    spread = (context.rt_usd_mwh - context.da_usd_mwh) / 1000
    dates = TEST_HOURS.tz_convert(TZ).tz_localize(None).normalize()
    earlier = (
        pd.read_csv(EARLIER / "summary.csv")
        .query("contrast=='joint_tariff_change'")
        .set_index("roster")
    )
    summary = []
    contrasts = {}
    by_day = {}
    for name, rows in orders.groupby("roster", sort=False):
        q = rows.set_index("timestamp_utc")[["weather", "inclusive", "strict"]]
        pd.testing.assert_index_equal(q.index, TEST_HOURS, check_names=False)
        if not np.isfinite(q.to_numpy()).all() or (q.to_numpy() < 0).any():
            raise ValueError("Invalid roster order")
        h = ledger.loc[ledger.roster == name]
        use = h.pivot(index="timestamp_utc", columns="arm", values="delivered_kwh")
        old = h.pivot(index="timestamp_utc", columns="arm", values="purchased_kwh")
        np.testing.assert_allclose(
            q[["weather", "inclusive"]], old[["weather", "revised"]], **TOL
        )
        delivery = (use.weather - use.revised) * context.rt_usd_mwh / 1000
        delta = (q.strict - q.inclusive) * spread
        contrasts[name] = delta.groupby(dates).sum()
        for clock in ("inclusive", "strict"):
            purchase = (q[clock] - q.weather) * spread
            saving = purchase + delivery

            # Independently settle both costs on their actual deliveries.
            def cost(orders, loads):
                return (
                    context.da_usd_mwh * orders + context.rt_usd_mwh * (loads - orders)
                ) / 1000

            np.testing.assert_allclose(
                saving,
                cost(q.weather, use.weather) - cost(q[clock], use.revised),
                **TOL,
            )
            if clock == "inclusive":
                np.testing.assert_allclose(
                    saving.sum(), earlier.at[name, "saving_usd"], **TOL
                )
            by_day[name, clock] = saving.groupby(dates).sum()
            summary.append(
                dict(
                    roster=name,
                    clock=clock,
                    hours=len(q),
                    order_saving_usd=purchase.sum(),
                    delivery_saving_usd=delivery.sum(),
                    total_saving_usd=saving.sum(),
                    change_vs_inclusive_usd=delta.sum() if clock == "strict" else 0.0,
                    orders_changed=int(((q[clock] - q.inclusive).abs() > 1.0e-7).sum()),
                )
            )
    scores = pd.DataFrame(summary)
    errors = []
    for clock in ["inclusive", "strict"]:
        truth = by_day["census", clock]
        first, second = [by_day[key, clock] - truth for key in SAMPLES]
        for length in [7, 14, 28]:
            gap = (
                np.abs(block_means(first, length)) - np.abs(block_means(second, length))
            ) * len(truth)
            lo, hi = np.quantile(gap, [0.025, 0.975])
            errors.append(
                dict(
                    clock=clock,
                    block_days=length,
                    original_error_usd=abs(first.sum()),
                    stratified_error_usd=abs(second.sum()),
                    improvement_usd=abs(first.sum()) - abs(second.sum()),
                    lo_usd=lo,
                    hi_usd=hi,
                )
            )
    return (
        scores,
        pd.DataFrame(errors),
        paired(pd.DataFrame(contrasts), "strict_less_inclusive"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--refit", action="store_true")
    parser.add_argument(
        "--write", action="store_true", help="Regenerate both clocks and summaries"
    )
    args = parser.parse_args()
    path = args.output / "orders.parquet"
    orders = refit() if args.write or args.refit else pd.read_parquet(path)
    scores, errors, intervals = results(orders)
    if args.write:
        args.output.mkdir(exist_ok=True, parents=True)
        orders.to_parquet(path, index=False, compression="zstd")
    elif args.refit:
        pd.testing.assert_frame_equal(orders, pd.read_parquet(path), **TOL)
    for name, table in zip(
        ["scores", "errors", "intervals"], [scores, errors, intervals], strict=True
    ):
        file = args.output / (name + ".csv")
        if args.write:
            table.to_csv(file, index=False)
        else:
            pd.testing.assert_frame_equal(table, pd.read_csv(file), **TOL)
    print(scores.to_string(index=False))
    print(
        "Compared 4,417 paired hours per roster with and without gate-ending readings."
    )


if __name__ == "__main__":
    main()
