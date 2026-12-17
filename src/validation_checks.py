"""Reconcile the published pricing evidence without fitting models or writing files."""

import numpy as np
import pandas as pd

from . import balanced_tariff, forecast, nested_retail, retail_validation
from .inference import paired
from .market_clock import OUT, ROOT, TZ
from .nested_orders import DEST, SIZES


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def compare(frame, path):
    dates = [
        k
        for k in ("date", "day")
        if k in frame and pd.api.types.is_datetime64_any_dtype(frame[k])
    ]
    saved = pd.read_csv(path, parse_dates=dates)
    pd.testing.assert_frame_equal(
        frame.reset_index(drop=True),
        saved,
        check_dtype=False,
        rtol=1e-11,
        atol=1e-7,
        obj=str(path),
    )


def tuning(folder):
    scores = pd.read_csv(folder / "tuning.csv")
    require(
        len(scores) == 30
        and (scores.validation_hours == 1440).all()
        and (scores.train_hours == 2687).all(),
        "Development rows changed",
    )
    for (fam, arm), g in scores.groupby(["family", "arm"]):
        require(
            sorted(g.parameter.tolist()) == forecast.GRID[fam]
            and np.isfinite(g.mae).all(),
            f"Changed tuning grid for {arm}",
        )
    for arms in (["weather", "no_weather"], ["past", "issued"]):
        g = scores[scores.arm.isin(arms)]
        winners = g.loc[g.groupby(["family", "arm"]).mae.idxmin()]
        best = winners.groupby("family").mae.mean().idxmin()
        require(
            set(winners[winners.family == best].index) == set(g[g.selected].index),
            "Selection disagrees with development scores",
        )
        if "past" in arms:
            common = g[g.family == best].groupby("parameter").mae.mean().idxmin()
            require(
                set(g[g.matched].index)
                == set(g[(g.family == best) & (g.parameter == common)].index),
                "Guidance controls do not use the same fitted complexity",
            )


def reconcile(market, h, b, q, mapping, number):
    n = len(q)
    require(
        n == 4417
        and q.index.is_unique
        and q.index.is_monotonic_increasing
        and not h.duplicated(["timestamp_utc", "policy"]).any()
        and h.groupby("policy").size().eq(n).all()
        and len(b) == number * 6 * h.policy.nunique()
        and not b.duplicated(["policy", "month", "household_id"]).any()
        and b.household_id.nunique() == number,
        "Unbalanced hourly or monthly panel",
    )
    times = h.timestamp_utc
    ref = market.loc[times]
    for col in ("da_usd_mwh", "rt_usd_mwh"):
        np.testing.assert_allclose(h[col], ref[col], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        h.baseline_kwh, q.loc[times, "actual_kwh"], atol=1e-7, rtol=0
    )
    for col, key in [("order", "q_kwh"), ("signal", "forecast_kwh")]:
        if key not in h:
            continue
        for letter, part in h.groupby(col):
            np.testing.assert_allclose(
                part[key], q.loc[part.timestamp_utc, mapping[letter]], atol=1e-8, rtol=0
            )
    if not (
        (h.rate_usd_kwh >= h.flat_usd_kwh * 0.35 - 1e-10)
        & (h.rate_usd_kwh <= h.flat_usd_kwh * 2.25 + 1e-10)
        & (h.load_kwh >= 0)
    ).all():
        raise ValueError("Price or energy outside feasible range")
    np.testing.assert_allclose(
        h.settlement_usd,
        (h.da_usd_mwh * h.q_kwh + h.rt_usd_mwh * (h.load_kwh - h.q_kwh)) / 1000,
        rtol=0,
        atol=1e-8,
    )
    np.testing.assert_allclose(
        h.gross_usd, h.rate_usd_kwh * h.load_kwh, rtol=0, atol=1e-7
    )
    np.testing.assert_allclose(
        b.net_usd, np.minimum(b.gross_usd, 1.02 * b.flat_usd), rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(b.rebate_usd, b.gross_usd - b.net_usd, rtol=0, atol=1e-8)
    days = times.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    pd.testing.assert_series_equal(days, h.date, check_names=False, check_dtype=False)
    g = h.groupby(["policy", days])
    np.testing.assert_allclose(
        g.load_kwh.sum(), g.baseline_kwh.sum(), rtol=0, atol=1e-6
    )
    require(g.fallback.nunique().max() == 1, "Changed screen within a day")
    m = h.assign(flat=h.baseline_kwh * h.flat_usd_kwh).groupby(
        ["policy", days.dt.strftime("%Y-%m")]
    )
    billed = b.groupby(["policy", "month"])
    np.testing.assert_allclose(
        m.gross_usd.sum(), billed.gross_usd.sum(), rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(m.flat.sum(), billed.flat_usd.sum(), rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        m.shifted_kwh.sum(), billed.shifted_kwh.sum(), rtol=0, atol=1e-6
    )


def retail(market, clocks):
    orders = pd.read_parquet(OUT / "orders.parquet")
    h = pd.read_parquet(OUT / "retail_hourly.parquet")
    b = pd.read_parquet(OUT / "retail_bills.parquet")
    require(h.policy.nunique() == 37, "Missing retail control")
    reconcile(market, h, b, orders, retail_validation.ORDERS, 100)
    days, months, summary = retail_validation.summarize(h, b, clocks)
    for name, frame in [
        ("daily", days),
        ("monthly", months.reset_index()),
        ("summary", summary.reset_index()),
        ("intervals", retail_validation.contrasts(days)),
        ("rounding", retail_validation.rounding(OUT)),
    ]:
        compare(frame, OUT / ("retail_" + name + ".csv"))
    parity = pd.read_csv(OUT / "lp_parity.csv")
    require(
        len(parity) == 552
        and parity.objective_gap.abs().max() < 1e-7
        and parity.homes.eq(100).all(),
        "LP objectives differ",
    )
    scores = []
    actual = orders.actual_kwh
    prices = market.loc[orders.index]
    for key in orders.columns[4:]:
        x = orders[key]
        cost = (
            prices.rt_usd_mwh * actual + (prices.da_usd_mwh - prices.rt_usd_mwh) * x
        ).sum() / 1000
        scores.append(
            dict(
                model=key,
                **forecast.score(actual, x),
                flat_cost_usd=cost,
                cost_per_mwh=1000 * cost / actual.sum(),
            )
        )
    compare(pd.DataFrame(scores), OUT / "order_scores.csv")
    print(
        "Checked 37 price and response controls, hourly settlements, credits, and 552 LP comparisons."
    )


def nested(market, clocks):
    increments = pd.read_csv(OUT / "bid_increments.csv").set_index(["homes", "pair"])
    for n in SIZES:
        folder = DEST / str(n)
        tuning(folder)
        orders = pd.read_parquet(folder / "orders.parquet").set_index("timestamp_utc")
        expected = clocks.loc[orders.index]
        require(
            (orders.decision_utc == expected.decision).all()
            and (orders.fit_history_end_utc < expected.decision).all()
            and (orders.assumed_available_utc < expected.decision).all(),
            "Information set includes a late observation or guidance cycle",
        )
        h = pd.read_parquet(folder / "hourly.parquet")
        b = pd.read_parquet(folder / "bills.parquet")
        reconcile(market, h, b, orders, nested_retail.COLUMNS, n)
        result = nested_retail.tables(n, h, b)
        for name, frame in result.items():
            compare(frame, folder / (name + ".csv"))
        for pair, label in [("HW", "original"), ("PF", "matched")]:
            np.testing.assert_allclose(
                result["effects"].set_index("pair").at[pair, "purchase_usd"],
                increments.at[(n, label), "fractional_usd"],
                atol=1e-7,
                rtol=0,
            )
        dest = folder / "balanced"
        tables = [
            pd.read_parquet(dest / (key + ".parquet"))
            for key in ("daily", "bills", "options", "hourly")
        ]
        posts = tables[-1].set_index("timestamp_utc")
        pd.testing.assert_index_equal(posts.index, orders.index)
        np.testing.assert_allclose(
            posts.order_kwh, orders.weather_kwh, atol=1e-7, rtol=0
        )
        price = market.loc[orders.index]
        quantities = posts.order_kwh
        fee = (
            quantities * price.da_usd_mwh
            + (posts.load_kwh - quantities) * price.rt_usd_mwh
        ) / 1000
        dates = posts.index.tz_convert(TZ).tz_localize(None).normalize()
        primary = tables[0].query("policy=='balanced_0.12'").set_index("date")
        np.testing.assert_allclose(
            fee.groupby(dates).sum(), primary.cost_usd, atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(
            (posts.rate * posts.load_kwh).groupby(dates).sum(),
            primary.gross_usd,
            atol=1e-7,
            rtol=0,
        )
        for name, frame in balanced_tariff.summarize(*tables).items():
            compare(frame, dest / (name + ".csv"))
        print(
            f"Reconciled {n:,} households, 4,417 hours, eight crossed policies and nine peak weights."
        )


def heat():
    from .thermal_validation import score, independent, NAMES

    for name in ("cooling", "upgrade12"):
        folder = OUT / "thermal" / name
        tables = [pd.read_parquet(folder / (key + ".parquet")) for key in NAMES]
        independent(*tables)
        summary, daily = score(*tables[1:])
        periods = np.where(daily.index.month < 10, "Jul-Sep", "Oct-Dec")
        groups = daily.groupby(periods).mean().rename_axis("period").reset_index()
        for key, data in (
            ("summary", summary),
            ("daily", daily.reset_index()),
            ("quarters", groups),
            ("paired", paired(daily, name)),
        ):
            compare(data, folder / (key + ".csv"))
        print(
            name,
            "thermal clocks, bills, outcomes, seasonal splits and paired comparisons agree.",
        )


def main():
    market = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index(
        "timestamp_utc"
    )
    clocks = pd.read_parquet(OUT / "market_hours.parquet")
    pd.testing.assert_index_equal(market.index, clocks.index)
    require(
        len(clocks) == 8760
        and (clocks.decision < clocks.da_release).all()
        and (clocks.da_release < clocks.post).all()
        and (clocks.post < clocks.rt_release).all(),
        "Late wholesale price or wrong gate",
    )
    retail(market, clocks)
    nested(market, clocks)
    heat()


if __name__ == "__main__":
    main()
