"""Refit a household policy at three actual roster sizes. Separate two cost channels.

In the crossed labels the first letter is the order input, the second
the retail load signal. An order also enters the candidate margin screen.
Decompose the purchases and delivery changes using the exact settlement
identity, so changing the purchase cannot take credit for a changed post.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import pricing, simulate
from .annual_panel import batches, sources
from .inference import paired
from .market_clock import ROOT, OUT, TZ
from .nested_orders import DEST, SIZES
from .retail_validation import choices, summarize

COLUMNS = {
    "H": "no_weather_kwh",
    "W": "weather_kwh",
    "P": "same_past",
    "F": "same_issued",
}


def meters(n, hours):
    ids = sources().index.to_numpy()[:n]
    base, wet = [np.empty((n, len(hours)), dtype=np.uint32) for _ in range(2)]
    start = 0
    for group, b, f in batches(ids, hours):
        stop = start + len(group)
        base[start:stop], wet[start:stop] = b, f
        start = stop
    if start != n:
        raise ValueError("Missing eligible profiles")
    return ids, base, wet


def panel_inputs(n, directory):
    forecast = pd.read_parquet(directory / "orders.parquet").set_index("timestamp_utc")
    hourly = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index(
        "timestamp_utc"
    )
    clocks = pd.read_parquet(OUT / "market_hours.parquet")
    pd.testing.assert_index_equal(hourly.index, clocks.index)
    local = hourly.index.tz_convert(TZ)
    development = local < pd.Timestamp("2018-06-30", tz=TZ)
    test = local >= pd.Timestamp("2018-07-01", tz=TZ)
    pd.testing.assert_index_equal(forecast.index, hourly.index[test])
    if not (
        (forecast.fit_history_end_utc < forecast.decision_utc).all()
        and (forecast.assumed_available_utc < forecast.decision_utc).all()
        and (clocks.rt_release[development] < forecast.decision_utc.min()).all()
        and (clocks.da_release[test] < clocks.post[test]).all()
        and (clocks.post[test] < clocks.rt_release[test]).all()
        and (forecast.decision_utc == clocks.decision[test]).all()
    ):
        raise ValueError("Late selection input")
    ids, base, wet = meters(n, hourly.index)

    def dev(array):
        return pd.DataFrame(
            array[:, : development.sum()].T / 1000,
            columns=ids,
            index=hourly.index[development],
        )

    fit = simulate.fit_pricing(
        dev(base), dev(wet), hourly[development], local[development]
    )
    cfg, _, room, _, _, vulnerable = fit
    active = simulate.load_scenarios(ids, vulnerable)["standard"][0]
    return forecast, hourly, ids, base, wet, fit, active


def simulate_panel(n, directory):
    forecast, hourly, ids, base, wet, fit, active = panel_inputs(n, directory)
    cfg, _, room, _, _, _ = fit
    volumes = defaultdict(lambda: np.zeros((3, n)))
    ledger = []
    for j, (day, points) in enumerate(
        forecast.groupby(forecast.index.tz_convert(TZ).tz_localize(None).normalize())
    ):
        ix = points.index
        da = hourly.loc[ix, "da_usd_mwh"].to_numpy() / 1000
        quantities = {key: points[col].to_numpy() for key, col in COLUMNS.items()}
        posts = list(
            choices(
                quantities,
                ix.tz_convert(TZ).hour.to_numpy(),
                da,
                day.dayofweek >= 5,
                fit,
                active,
            )
        )
        take = hourly.index.get_indexer(ix)
        b, w = base[:, take] / 1000, wet[:, take] / 1000
        total = b.sum(axis=0)
        np.testing.assert_allclose(total, points.actual_kwh, atol=1e-7, rtol=0)
        rt = hourly.loc[ix, "rt_usd_mwh"].to_numpy() / 1000
        ref = b.sum(axis=1) * cfg["flat"]
        for name, purchase, signal, price, fallback, alpha, beta in posts:
            q = quantities[purchase]
            use, moved, early, _ = pricing.schedule(
                b, w, price, active, room, details=True
            )
            if (
                (abs(use.sum(1) - b.sum(1)) > 1e-8).any()
                or (np.abs(use[~active] - b[~active]) > 1e-8).any()
                or (use - b + moved > room[:, None] + 1e-8).any()
            ):
                raise ValueError("Invalid appliance transfer")
            delivered = use.sum(0)
            volumes[name, day.strftime("%Y-%m")] += np.vstack(
                (use @ price, ref, moved.sum(1))
            )
            ledger.append(
                pd.DataFrame(
                    dict(
                        timestamp_utc=ix,
                        date=day,
                        policy=name,
                        order=purchase,
                        signal=signal,
                        q_kwh=q,
                        baseline_kwh=total,
                        load_kwh=delivered,
                        da_usd_mwh=1000 * da,
                        rt_usd_mwh=1000 * rt,
                        rate_usd_kwh=price,
                        settlement_usd=q * da + (delivered - q) * rt,
                        gross_usd=delivered * price,
                        shifted_kwh=moved.sum(0),
                        early_daily_kwh=early,
                        fallback=fallback,
                        alpha=alpha,
                        beta=beta,
                        flat_usd_kwh=cfg["flat"],
                    )
                )
            )
        if j % 28 == 0:
            print(n, day.date(), "committed", j + 1, "of 184 days", flush=True)
    customers = []
    for (name, month), (gross, ref, moved) in volumes.items():
        net, credit = pricing.protected_bill(gross, ref, 0.02)
        customers.append(
            pd.DataFrame(
                dict(
                    policy=name,
                    month=month,
                    household_id=ids,
                    active=active,
                    flat_usd=ref,
                    gross_usd=gross,
                    rebate_usd=credit,
                    net_usd=net,
                    shifted_kwh=moved,
                )
            )
        )
    return pd.concat(ledger, ignore_index=True), pd.concat(customers, ignore_index=True)


def decomposition(h):
    load = h.pivot(index="timestamp_utc", columns="policy", values="load_kwh")
    q = h.pivot(index="timestamp_utc", columns="policy", values="q_kwh")
    rates = h.pivot(index="timestamp_utc", columns="policy", values="rate_usd_kwh")
    cost = h.pivot(index="timestamp_utc", columns="policy", values="settlement_usd")
    same = h[h.policy == "flat"].set_index("timestamp_utc").loc[load.index]
    days = load.index.tz_convert(TZ).tz_localize(None).normalize()
    rt = same.rt_usd_mwh / 1000
    da = same.da_usd_mwh / 1000
    daily, rows = [], []
    for first, second in (("H", "W"), ("P", "F")):
        aa, ba, ab, bb = first * 2, second + first, first + second, second * 2
        np.testing.assert_array_equal(q[aa], q[ab])
        np.testing.assert_array_equal(q[bb], q[ba])
        difference = pd.DataFrame(
            {
                "purchase_usd": (q[bb] - q[aa]) * (rt - da),
                "response_usd": (load[aa] - load[bb]) * rt,
                "screen_usd": (load[aa] - load[ba]) * rt,
                "signal_usd": (load[ba] - load[bb]) * rt,
                "signal_first_usd": (load[aa] - load[ab]) * rt,
                "screen_second_usd": (load[ab] - load[bb]) * rt,
                "combined_usd": cost[aa] - cost[bb],
            }
        )
        for a, b, target in [
            ("purchase", "response", "combined"),
            ("screen", "signal", "response"),
            ("signal_first", "screen_second", "response"),
        ]:
            np.testing.assert_allclose(
                difference[a + "_usd"] + difference[b + "_usd"],
                difference[target + "_usd"],
                atol=1e-9,
                rtol=0,
            )
        x = difference.groupby(days).sum()
        pair = first + second
        daily.append(x.add_prefix(pair + "_"))
        rows.append(
            dict(
                pair=pair,
                **x.sum().to_dict(),
                days=len(x),
                hours=len(load),
                mae_first_kwh=(q[aa] - same.baseline_kwh).abs().mean(),
                mae_second_kwh=(q[bb] - same.baseline_kwh).abs().mean(),
                changed_post_hours=((rates[aa] - rates[bb]).abs() > 1e-10).sum(),
                screen_post_hours=((rates[aa] - rates[ba]).abs() > 1e-10).sum(),
                reduced_cost_days=(x.combined_usd > 1e-9).sum(),
                top5_net_usd=x.combined_usd.nlargest(5).sum(),
                without_top5_usd=x.combined_usd.sum()
                - x.combined_usd.nlargest(5).sum(),
            )
        )
    return pd.DataFrame(rows), pd.concat(daily, axis=1).rename_axis("date")


def tables(n, h, b):
    if n not in SIZES or len(h) != 4417 * 12 or len(b) != n * 6 * 12:
        raise ValueError("Incomplete roster or policy ledger")
    if (
        h.duplicated(["policy", "timestamp_utc"]).any()
        or b.duplicated(["policy", "month", "household_id"]).any()
    ):
        raise ValueError("Duplicate meter or price")
    np.testing.assert_allclose(
        h.settlement_usd,
        (h.rt_usd_mwh * h.load_kwh + (h.da_usd_mwh - h.rt_usd_mwh) * h.q_kwh) / 1000,
        atol=1e-8,
        rtol=0,
    )
    np.testing.assert_allclose(
        b.net_usd, np.minimum(b.gross_usd, 1.02 * b.flat_usd), atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(b.net_usd + b.rebate_usd, b.gross_usd, atol=1e-8, rtol=0)
    days, months, summary = summarize(
        h, b, pd.read_parquet(OUT / "market_hours.parquet")
    )
    np.testing.assert_allclose(
        months.gross_usd,
        h.groupby(["policy", h.date.dt.strftime("%Y-%m")]).gross_usd.sum(),
        atol=1e-6,
        rtol=0,
    )
    effects, daily = decomposition(h)
    if n == 100:
        ref = pd.read_csv(OUT / "retail_summary.csv", index_col=0)
        same = summary.loc[
            ["flat", "wholesale", "tou", "HH", "WH", "HW", "WW", "no_peak"]
        ]
        pd.testing.assert_frame_equal(same, ref.loc[same.index], atol=1e-7, rtol=0)
    return {
        "effects": effects,
        "daily": daily.reset_index(),
        "policies": summary.reset_index(),
        "monthly": months.reset_index(),
        "intervals": paired(daily, f"nested_{n}"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--homes", nargs="+", type=int, choices=SIZES, default=list(SIZES))
    p.add_argument("--write", action="store_true")
    p.add_argument(
        "--refit",
        action="store_true",
        help="Reissue all candidate schedules and verify the stored ledgers",
    )
    p.add_argument("--output", type=Path, default=DEST)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for n in args.homes:
            folder = args.output / str(n)
            if args.write or args.refit:
                computed = simulate_panel(n, folder)
            data = []
            for i, name in enumerate(["hourly", "bills"]):
                path = folder / (name + ".parquet")
                if args.write:
                    computed[i].to_parquet(path, compression="zstd", index=False)
                data.append(pd.read_parquet(path))
                if args.write or args.refit:
                    pd.testing.assert_frame_equal(
                        computed[i], data[-1], atol=1e-8, rtol=0
                    )
            for name, frame in tables(n, *data).items():
                path = folder / (name + ".csv")
                if args.write:
                    frame.to_csv(path, index=False)
                pd.testing.assert_frame_equal(
                    frame,
                    pd.read_csv(
                        path, parse_dates=["date"] if name == "daily" else None
                    ),
                    atol=1e-7,
                    rtol=0,
                )
                if name == "effects":
                    print(n, frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
