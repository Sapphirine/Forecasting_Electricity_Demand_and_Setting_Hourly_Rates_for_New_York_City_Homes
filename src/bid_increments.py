"""Whole MW sensitivity of energy-only purchase changes at fixed delivery.

For a load forecast q in kWh over one hour, q/1000 is its average MW.
Under a nearest-MW rule an unaffected part of the book can change whether
the bid crosses a threshold. Integrate over every possible constant
fractional offset analytically. Neither uniformity nor constancy is
attributed to an actual supplier.
"""

import argparse

import numpy as np
import pandas as pd

from .market_clock import OUT, ROOT, TZ
from .nested_orders import DEST, SIZES


def schedule(a, b, spread):
    """Find exact intervals of constant spending as u runs from 0 to 1 MW."""
    a, b, spread = (np.asarray(x, float) for x in (a, b, spread))
    if (
        a.ndim != 1
        or not len(a)
        or a.shape != b.shape
        or a.shape != spread.shape
        or not np.isfinite([a, b, spread]).all()
        or min(a.min(), b.min()) < 0
    ):
        raise ValueError(
            "Expected aligned, finite forecasts and spreads, and nonnegative MW"
        )
    # Half-up rounding. An integer x = q+.5 contributes no new step on [0,1).
    delta = np.floor(b + 0.5) - np.floor(a + 0.5)
    steps = 1 - (np.r_[a, b] + 0.5) % 1
    jumps = np.r_[-spread, spread]
    edges, idx = np.unique(np.r_[0.0, steps, 1.0], return_inverse=True)
    flow = np.bincount(idx[1:-1], weights=jumps, minlength=len(edges))
    path = pd.DataFrame(
        dict(
            start_mw=edges[:-1],
            end_mw=edges[1:],
            probability=np.diff(edges),
            saving_usd=delta @ spread + np.cumsum(flow[:-1]),
        )
    )
    integral = path.saving_usd @ path.probability
    np.testing.assert_allclose(integral, (b - a) @ spread, atol=1e-7, rtol=0)
    return path


def summarize(frame, old, new):
    spread = (frame.rt_usd_mwh - frame.da_usd_mwh).to_numpy()
    a, b = (frame[k].to_numpy() / 1000 for k in (old, new))
    y = frame.actual_kwh.to_numpy() / 1000
    path = schedule(a, b, spread)
    first, second = np.floor(a + 0.5), np.floor(b + 0.5)
    switched = second - first
    usd = switched * spread
    days = frame.index.tz_convert(TZ).tz_localize(None).normalize()
    daily = pd.Series(usd, index=days).groupby(level=0).sum()
    realized = y @ frame.rt_usd_mwh.to_numpy()
    fractional = (b - a) @ spread
    level = (b - a).sum() * spread.mean()
    equal_load = (realized - first @ spread) - (realized - second @ spread)
    np.testing.assert_allclose(usd.sum(), equal_load, atol=1e-7, rtol=0)
    # Variance for independent hourly uniform offsets comes from the fractional
    # part of the signed shift. An integer shift yields zero variance.
    residual = (b - a) % 1
    row = dict(
        first=old,
        second=new,
        hours=len(frame),
        baseline_mwh=y.sum(),
        max_order_mw=max(a.max(), b.max()),
        switched_hours=(switched != 0).sum(),
        first_nonzero_hours=(first > 0).sum(),
        second_nonzero_hours=(second > 0).sum(),
        first_whole_cost_usd=realized - first @ spread,
        second_whole_cost_usd=realized - second @ spread,
        standalone_usd=usd.sum(),
        top5_whole_usd=daily.nlargest(5).sum(),
        fractional_usd=fractional,
        mean_position_usd=level,
        covariance_usd=(b - a - (b - a).mean()) @ (spread - spread.mean()),
        uniform_mean_usd=path.probability @ path.saving_usd,
        uniform_loss_share=path.loc[path.saving_usd < -1e-8, "probability"].sum(),
        uniform_no_change_share=path.loc[
            path.saving_usd.abs() <= 1e-8, "probability"
        ].sum(),
        min_usd=path.saving_usd.min(),
        max_usd=path.saving_usd.max(),
        independent_hour_sd_usd=np.sqrt(
            (residual * (1 - residual)) @ np.square(spread)
        ),
    )
    np.testing.assert_allclose(
        level + row["covariance_usd"], fractional, atol=1e-8, rtol=0
    )
    return row, path


def tables():
    data = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index(
        "timestamp_utc"
    )
    portfolios = []
    for n in SIZES:
        orders = pd.read_parquet(DEST / str(n) / "orders.parquet").set_index(
            "timestamp_utc"
        )
        joined = orders.join(data[["da_usd_mwh", "rt_usd_mwh"]], validate="one_to_one")
        portfolios.extend(
            [
                (n, "original", joined, "no_weather_kwh", "weather_kwh"),
                (n, "matched", joined, "same_past", "same_issued"),
            ]
        )
    meters = pd.read_parquet(OUT / "measured/direct.parquet").set_index("timestamp_utc")
    portfolios.extend(
        [
            (390, "selected", meters, "selected_past", "selected_issued"),
            (390, "matched", meters, "boost_31_past", "boost_31_issued"),
        ]
    )
    rows, paths = [], []
    for n, name, frame, old, new in portfolios:
        row, path = summarize(frame, old, new)
        fields = dict(source="MFRED" if n == 390 else "ResStock", homes=n, pair=name)
        if n in (100, 390) and (
            row["first_nonzero_hours"] or row["second_nonzero_hours"]
        ):
            raise ValueError("Check the sub-MW book again")
        rows.append(dict(**fields, **row))
        paths.append(path.assign(**fields))
    return pd.DataFrame(rows), pd.concat(paths, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    summary, paths = tables()
    a, b = OUT / "bid_increments.csv", OUT / "other_book.parquet"
    if args.write:
        summary.to_csv(a, index=False)
        paths.to_parquet(b, index=False, compression="zstd")
    pd.testing.assert_frame_equal(summary, pd.read_csv(a), atol=1e-7, rtol=0)
    pd.testing.assert_frame_equal(paths, pd.read_parquet(b), atol=1e-7, rtol=0)
    print(
        summary[
            [
                "homes",
                "pair",
                "switched_hours",
                "standalone_usd",
                "fractional_usd",
                "mean_position_usd",
                "covariance_usd",
                "uniform_loss_share",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
