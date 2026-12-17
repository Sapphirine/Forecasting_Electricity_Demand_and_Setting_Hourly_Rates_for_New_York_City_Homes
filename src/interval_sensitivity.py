"""Value the 100-home orders at subhourly NYISO prices under explicit load shapes.

No per-account utility allocation factors or interval-level customer response
are observed. These are sensitivity calculations at fixed public prices.
"""

import argparse
import numpy as np
import pandas as pd

from .market_clock import ROOT, OUT, TZ
from .retail_outcomes import HOURS

DIAGNOSTIC = ROOT / "outputs/policy"


def segments(panel, price, zone):
    """Intersect three piecewise-constant partitions exactly in UTC seconds.

    The quarter-hour meter uses kWh over the interval. The price is per MWh
    and the zone series is in MW. Inputs have different change points.
    """
    if panel.empty or price.empty or zone.empty:
        raise ValueError("Expected nonempty panels and interval sources")
    origin = panel.index[0]
    span = len(panel) * 900
    if (
        not panel.index.equals(pd.date_range(origin, periods=len(panel), freq="15min"))
        or origin.tz is None
        or span % 3600
        or not np.isfinite(panel.to_numpy()).all()
    ):
        raise ValueError("Expected contiguous quarter-hour profiles")
    stops = np.arange(0, span + 1, 900, dtype=np.int64)
    streams = []
    for df, label in [(price, "rt_usd_mwh"), (zone, "zone_load_mw")]:
        starts = (df.timestamp_utc - origin).dt.total_seconds().to_numpy()
        ends = (df.interval_end_utc - origin).dt.total_seconds().to_numpy()
        values = df[label].to_numpy()
        if (
            starts[0] > 0
            or ends[-1] < span
            or np.any(ends <= starts)
            or not np.array_equal(ends[:-1], starts[1:])
            or not np.isfinite(values).all()
            or not np.array_equal(ends - starts, df.duration_seconds.to_numpy())
            or not np.array_equal(starts, starts.astype("int64"))
        ):
            raise ValueError(f"Incomplete or overlapping intervals in {label}")
        stops = np.union1d(stops, starts[(starts > 0) & (starts < span)]).astype(
            "int64"
        )
        streams.append((starts, values))
    q = stops[:-1] // 900
    hour = q // 4
    dur = np.diff(stops)
    rt, load = [
        values[np.searchsorted(starts, stops[:-1], side="right") - 1]
        for starts, values in streams
    ]
    if np.any(load <= 0):
        raise ValueError("Expected positive zone demand")
    np.testing.assert_array_equal(np.bincount(q, weights=dur), np.full(len(panel), 900))
    np.testing.assert_allclose(
        np.bincount(q, weights=rt * dur / 900), panel.rt_usd_mwh, rtol=0, atol=1e-6
    )
    return pd.DataFrame(
        dict(
            hour=hour,
            quarter=q,
            duration=dur,
            price=rt / 1000,
            flat_share=dur / 3600,
            zone_share=load * dur / np.bincount(hour, weights=load * dur)[hour],
        )
    )


def calculate():
    quarter = pd.read_parquet(DIAGNOSTIC / "quarterhour_inputs.parquet").set_index(
        "timestamp_utc"
    )
    ix = pd.date_range(HOURS[0], periods=4 * len(HOURS), freq="15min")
    quarter = quarter.loc[ix]
    price, zone = [
        pd.read_parquet(ROOT / "data/processed" / f"{file}_intervals.parquet")
        for file in ["realtime", "pal"]
    ]
    seg = segments(quarter, price, zone)
    covered = price.loc[
        (price.interval_end_utc > ix[0])
        & (price.timestamp_utc < ix[-1] + pd.Timedelta(minutes=15))
    ]
    h, q, price = seg.hour.to_numpy(), seg.quarter.to_numpy(), seg.price.to_numpy()
    public = seg.flat_share.to_numpy()

    def hourly(x):
        return np.bincount(h, weights=x)

    wet_q = quarter.flexible_kwh.to_numpy()
    base_q = quarter.baseline_kwh.to_numpy()
    if np.any(wet_q < 0) or np.any(wet_q > base_q + 1e-7):
        raise ValueError("Invalid wet load")
    wet = wet_q.reshape(-1, 4).sum(1)
    shares = np.divide(wet_q[q], wet[h], out=np.zeros_like(price), where=wet[h] > 0)
    lo, hi = np.full(len(HOURS), np.inf), np.full(len(HOURS), -np.inf)
    np.minimum.at(lo, h, price)
    np.maximum.at(hi, h, price)
    table = pd.read_parquet(OUT / "nested/100/hourly.parquet")
    records = {}
    arrival = {}
    data = {}
    for policy in ("flat", "HH", "HW", "WH", "WW"):
        f = table[table.policy == policy].set_index("timestamp_utc").sort_index()
        pd.testing.assert_index_equal(f.index, HOURS, check_names=False, exact=False)
        buy = f.q_kwh.to_numpy()
        forward = buy * f.da_usd_mwh.to_numpy() / 1000
        planned = buy[h] * public
        sent = f.shifted_kwh.to_numpy()
        delivered = f.load_kwh.to_numpy()
        entering = delivered - f.baseline_kwh.to_numpy() + sent
        if np.any(entering < -1e-8) or np.any(sent > wet + 1e-7):
            raise ValueError("Infeasible shifted energy")
        local = (base_q[q] - sent[h] * shares) * public * 4
        shaped = local + entering[h] * public
        arrival[policy] = entering

        def value(load):
            if load.min() < -1e-8:
                raise ValueError("Negative delivery")
            np.testing.assert_allclose(hourly(load), delivered, atol=1e-7, rtol=0)
            return forward + hourly((load - planned) * price)

        data[policy] = {
            "hourly": f.settlement_usd.to_numpy(),
            "uniform": value(delivered[h] * public),
            "zone_shape": value(delivered[h] * seg.zone_share.to_numpy()),
            "quarter_shape": value(shaped),
        }
        if policy == "flat":
            reference = 1.02 * f.flat_usd_kwh.to_numpy() @ f.baseline_kwh.to_numpy()
            dates = HOURS.tz_convert(TZ).tz_localize(None).normalize()
            day_min = (
                pd.Series(lo, index=dates).groupby(level=0).transform("min").to_numpy()
            )
            # Hold the non-wet quarter profile fixed and allow every kWh of wet
            # load to move to the cheapest RTD interval of the same local day.
            nonwet = (base_q[q] - wet_q[q]) * public * 4
            oracle = (
                forward + hourly((nonwet - planned) * price) + wet * day_min
            ).sum()
            official = f.rt_usd_mwh.to_numpy() / 1000
            integrated = hourly(price * public)
            # Published hourly prices round to cents.
            if abs(official - integrated).max() > 0.0000051:
                raise ValueError("Unexpected price integration gap")
    independent = pd.read_csv(DIAGNOSTIC / "quarterly_settlement.csv")
    for key, name in (("HH", "no_weather"), ("WW", "weather")):
        record = independent.query(
            "forecast==@name and policy=='optimized' and response=='standard'"
        ).iloc[0]
        np.testing.assert_allclose(
            [data[key][k].sum() for k in ("hourly", "uniform", "quarter_shape")],
            [
                record.official_hourly_cost_usd,
                record.uniform_dispatch_cost_usd,
                record.quarter_shape_cost_usd,
            ],
            atol=1e-6,
            rtol=0,
        )
    outcomes = pd.DataFrame(
        {(p, k): arr for p, row in data.items() for k, arr in row.items()}, index=HOURS
    )
    delta = arrival["HH"] - arrival["WW"]
    direct = outcomes["HH"] - outcomes["WW"]
    order = table.pivot(index="timestamp_utc", columns="policy", values="q_kwh")
    shift = (order.WW - order.HH).to_numpy()
    for name, x in direct.items():
        purchase = shift * (
            (official if name == "hourly" else integrated)
            - f.da_usd_mwh.to_numpy() / 1000
        )
        records[name] = dict(
            hours=len(HOURS),
            cost_HH_usd=outcomes["HH"][name].sum(),
            cost_WW_usd=outcomes["WW"][name].sum(),
            purchase_usd=purchase.sum(),
            demand_usd=(x.to_numpy() - purchase).sum(),
            combined_usd=x.sum(),
        )
    # Vary the common within-hour destination profile adversarially. Departures
    # still follow the simulated wet-load shares of their source hour.
    fixed = direct["quarter_shape"].to_numpy() - delta * integrated
    lower = (fixed + delta * np.where(delta >= 0, lo, hi)).sum()
    upper = (fixed + delta * np.where(delta >= 0, hi, lo)).sum()
    if (
        not lower <= records["quarter_shape"]["combined_usd"] <= upper
        or oracle > outcomes["flat"].quarter_shape.sum()
    ):
        raise ValueError("A feasible allocation violated the interval bounds")
    bounds = dict(
        hours=len(HOURS),
        quarters=len(ix),
        segments=len(h),
        price_intervals=len(covered),
        non_300s_intervals=int((covered.duration_seconds != 300).sum()),
        max_price_gap_usd_mwh=abs(official - integrated).max() * 1000,
        common_arrival_low_usd=lower,
        common_arrival_high_usd=upper,
        flat_weather_usd=outcomes["flat"].quarter_shape.sum(),
        best_dispatch_cost_usd=oracle,
        maximum_protected_usd=reference,
        best_dispatch_margin_usd=reference - oracle,
    )
    return (
        pd.DataFrame.from_dict(records, orient="index")
        .rename_axis("method")
        .reset_index(),
        pd.DataFrame([bounds]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for name, frame in zip(
        ["dispatch_sensitivity", "dispatch_bounds"], calculate(), strict=True
    ):
        filepath = OUT / f"{name}.csv"
        if args.write:
            frame.to_csv(filepath, index=False)
        pd.testing.assert_frame_equal(pd.read_csv(filepath), frame, atol=1e-7, rtol=0)
        print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
