"""Compare tariff shapes at a common projected daily revenue and fixed purchase.

Reprice simple controls with the same spread limit and protected-receipt
constraint as the peak-aware design. Settle monthly, profile incidence and
include the original control tariffs as separate comparators. Customer groups
refer to model participation and historical consumption, never demographics.
"""

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .balanced_tariff import balanced_shape, clear, DEFER, LIMIT, LAMBDA
from .inference import paired
from .market_clock import OUT, TZ
from .nested_orders import DEST, SIZES
from .nested_retail import panel_inputs
from .pricing import risk_signal, schedule
from .transport import transport


# In each case the supplier posts a rate optimized under the original
# headroom reservations. Only the household scheduling constraint changes.
SHARED = {
    "pooled": "peak",
    "pooled_cost": "cost",
    "pooled_tou": "tou_matched",
    "pooled_wholesale": "wholesale_matched",
}


def reprice(shape, forecast, eligible, active, room, cfg):
    delta, scale = balanced_shape(shape, cfg["flat"], cfg["bounds"])
    shifted, _ = schedule(forecast, eligible, delta, active, room, DEFER)
    post, _ = clear(delta, shifted, cfg["flat"])
    return post, scale


def simulate(n):
    folder = DEST / str(n)
    forecasts, market, ids, base, wet, fit, active = panel_inputs(n, folder)
    cfg, shares, room, spreads, _, exposed = fit
    flat = cfg["flat"]
    root = folder / "balanced"
    chosen = pd.read_parquet(root / "hourly.parquet").set_index("timestamp_utc")
    cost_only = (
        pd.read_parquet(root / "daily.parquet")
        .query("policy=='balanced_0'")
        .set_index("date")
    )
    options = pd.read_parquet(root / "options.parquet").set_index(["date", "candidate"])
    # Split at the median share of wet energy observed before the first order.
    dev = market.index.tz_convert(TZ) < pd.Timestamp("2018-06-30", tz=TZ)
    total = base[:, : dev.sum()].sum(axis=1)
    share = np.divide(
        wet[:, : dev.sum()].sum(axis=1), total, out=np.zeros(n), where=total > 0
    )
    ledger, screens = [], []
    receipts = defaultdict(lambda: np.zeros((4, n)))
    for day, rows in forecasts.groupby(
        forecasts.index.tz_convert(TZ).tz_localize(None).normalize()
    ):
        ix = rows.index
        hour = ix.tz_convert(TZ).hour.to_numpy()
        da = market.loc[ix, "da_usd_mwh"].to_numpy() / 1000
        q = rows.weather_kwh.to_numpy()
        slots = hour + int(day.dayofweek >= 5) * 24
        expected, potential = (
            np.column_stack([shares[k][j] for k in slots]) * q for j in (0, 1)
        )
        peak = 0.55 * flat * ((hour >= 16) & (hour < 21))
        wholesale = da - da.mean()
        prices = dict(
            flat=(np.full(len(ix), flat), 1.0, False),
            tou=(np.clip(cfg["tou_base"] + peak, *cfg["bounds"]), 1.0, False),
            wholesale=(
                np.clip(cfg["wholesale_base"] + wholesale, *cfg["bounds"]),
                1.0,
                False,
            ),
        )
        for name, shape in (("tou_matched", peak), ("wholesale_matched", wholesale)):
            rates, factor = reprice(shape, expected, potential, active, room, cfg)
            prices[name] = (rates, factor, True)
        for label, key in (
            ("cost", cost_only.at[day, "candidate"]),
            ("peak", chosen.loc[ix, "candidate"].iloc[0]),
        ):
            option = options.loc[day, key]
            shape = option.alpha * wholesale + option.beta * flat * risk_signal(q)
            rates = (shape - shape.min()) * option.scale + option.intercept
            prices[label] = (rates, option.scale, True)
        np.testing.assert_allclose(
            prices["peak"][0], chosen.loc[ix, "rate"], atol=1e-10, rtol=0
        )
        prices.update({key: prices[source] for key, source in SHARED.items()})
        for name, (rates, factor, match) in prices.items():
            prediction = schedule(expected, potential, rates, active, room, DEFER)[0]
            forecast_net = np.minimum(
                prediction @ rates, (1 + LIMIT) * flat * expected.sum(1)
            ).sum()
            gap = forecast_net - flat * expected.sum()
            if match and abs(gap) > 1e-7:
                raise ValueError("Missed projected receipts")
            screens.append(
                dict(
                    date=day,
                    policy=name,
                    scale=factor,
                    matched=match,
                    net_gap_usd=gap,
                    expected_gain_usd=(expected.sum(0) - prediction.sum(0))
                    @ (da + spreads[hour]),
                )
            )
        # From here on, the rates are fixed.
        take = market.index.get_indexer(ix)
        b, w = base[:, take] / 1000, wet[:, take] / 1000
        reference = b.sum(1) * flat
        baseline = b.sum(0)
        rt = market.loc[ix, "rt_usd_mwh"].to_numpy() / 1000
        for name, (rates, factor, match) in prices.items():
            if name in SHARED:
                shifted, sent, early, utility = transport(
                    b, w, rates, active, room, DEFER, pooled=True
                )
            else:
                shifted, sent, early, utility = schedule(
                    b, w, rates, active, room, DEFER, details=True
                )
            if (
                early > 1e-8
                or np.any(shifted < -1e-8)
                or np.max(np.cumsum(shifted - b, axis=1)) > 1e-8
            ):
                raise ValueError("Impossible time transfer")
            np.testing.assert_allclose(shifted.sum(1), b.sum(1), atol=1e-8, rtol=0)
            receipts[name, day.strftime("%Y-%m")] += np.vstack(
                (reference, shifted @ rates, b @ rates, sent.sum(1))
            )
            delivered = shifted.sum(0)
            if name == "peak":
                np.testing.assert_allclose(
                    delivered, chosen.loc[ix, "load_kwh"], atol=1e-7, rtol=0
                )
            ledger.append(
                pd.DataFrame(
                    dict(
                        timestamp_utc=ix,
                        policy=name,
                        baseline_kwh=baseline,
                        delivered_kwh=delivered,
                        rate=rates,
                        gross_usd=delivered * rates,
                        shifted_kwh=sent.sum(0),
                        cost_usd=q * da + (delivered - q) * rt,
                        utility_daily_usd=utility,
                    )
                )
            )
    bills = []
    for (name, month), (reference, gross, passive, moved) in receipts.items():
        bills.append(
            pd.DataFrame(
                dict(
                    policy=name,
                    month=month,
                    home=ids,
                    active=active,
                    prior_tou_exposure=exposed,
                    low_wet=share <= np.median(share),
                    ref=reference,
                    gross=gross,
                    no_shift=passive,
                    moved=moved,
                )
            )
        )
    return (
        pd.concat(ledger, ignore_index=True),
        pd.concat(bills, ignore_index=True),
        pd.DataFrame(screens),
    )


def incidence(bills, costs):
    for name, g in bills.groupby("policy"):
        for cap in (0.0, 0.02, 0.05, np.inf):
            net = np.minimum(g.gross, (1 + cap) * g.ref)
            passive = np.minimum(g.no_shift, (1 + cap) * g.ref)
            if (g.gross > g.no_shift + 1e-8).any():
                raise ValueError(
                    "A response raised the participant's gross energy charge"
                )
            delta = net - g.ref
            yield dict(
                policy=name,
                allowance=cap,
                months=len(g),
                net_usd=net.sum(),
                rebate_usd=(g.gross - net).sum(),
                margin_usd=net.sum() - costs[name],
                paying_more=(delta > 1e-8).sum(),
                paying_less=(delta < -1e-8).sum(),
                credited=(g.gross - net > 1e-8).sum(),
                median_usd=delta.median(),
                p95_usd=delta.quantile(0.95),
                max_increase_usd=delta.max(),
                savings_from_shift_usd=(passive - net).sum(),
            )


def groups(bills):
    for name, p in bills.groupby("policy"):
        for indicator in ["active", "prior_tou_exposure", "low_wet"]:
            for flag, g in p.groupby(indicator):
                delta = np.minimum(g.gross, (1 + LIMIT) * g.ref) - g.ref
                yield dict(
                    policy=name,
                    indicator=indicator,
                    flag=flag,
                    months=len(g),
                    total_usd=delta.sum(),
                    mean_usd=delta.mean(),
                    p95_usd=delta.quantile(0.95),
                    paying_more=(delta > 1e-8).sum(),
                    shifted_kwh=g.moved.sum(),
                )


def tables(n, h, b, tests):
    k = 7 + len(SHARED)
    if (
        len(h) != 4417 * k
        or len(b) != n * k * 6
        or len(tests) != 184 * k
        or h.duplicated(["policy", "timestamp_utc"]).any()
        or b.duplicated(["policy", "month", "home"]).any()
        or tests.duplicated(["policy", "date"]).any()
    ):
        raise ValueError("Incomplete matched rate comparison")
    if tests.loc[tests.matched, "net_gap_usd"].abs().max() > 1e-7:
        raise ValueError("Failed to match expected net revenue")
    folder = DEST / str(n)
    orders = pd.read_parquet(folder / "orders.parquet").set_index("timestamp_utc")
    controls = (
        pd.read_parquet(folder / "hourly.parquet")
        .query("policy=='flat'")
        .set_index("timestamp_utc")
    )
    np.testing.assert_allclose(
        h.baseline_kwh, orders.loc[h.timestamp_utc, "actual_kwh"], atol=1e-7, rtol=0
    )
    q = orders.loc[h.timestamp_utc, "weather_kwh"].to_numpy()
    refs = controls.loc[h.timestamp_utc]
    np.testing.assert_allclose(
        h.cost_usd,
        (
            q * refs.da_usd_mwh.to_numpy()
            + (h.delivered_kwh - q) * refs.rt_usd_mwh.to_numpy()
        )
        / 1000,
        atol=1e-7,
        rtol=0,
    )
    index = h.timestamp_utc.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    payments = h.groupby(["policy", index.dt.strftime("%Y-%m")]).gross_usd.sum()
    np.testing.assert_allclose(
        payments, b.groupby(["policy", "month"]).gross.sum(), atol=1e-6, rtol=0
    )
    g = h.groupby([index.rename("date"), "policy"])
    peaks = g.delivered_kwh.max().unstack()
    paid = g.cost_usd.sum().unstack()
    costs = paid.sum()
    caps = pd.DataFrame(incidence(b, costs))
    summary = caps[caps.allowance == LIMIT].set_index("policy").copy()
    summary["cost_usd"] = costs
    summary["saving_usd"] = costs["flat"] - costs
    summary["margin_delta_usd"] = summary.margin_usd - summary.at["flat", "margin_usd"]
    summary["average_cut_kw"] = peaks.rsub(peaks.flat, axis=0).mean()
    summary["peak_kw"] = peaks.max()
    summary["worse_days"] = peaks.sub(peaks.flat, axis=0).gt(1e-8).sum()
    summary["utility_usd"] = g.utility_daily_usd.first().unstack().sum()
    summary["shifted_kwh"] = h.groupby("policy").shifted_kwh.sum()
    summary["expected_saving_usd"] = tests.groupby("policy").expected_gain_usd.sum()
    annual = pd.read_parquet(OUT / "market_hours.parquet")
    diffs = h.assign(cut=h.baseline_kwh - h.delivered_kwh).pivot(
        index="timestamp_utc", columns="policy", values="cut"
    )
    for label, col in (("nyca", "nyca_mw"), ("nyc", "zone_j_mw")):
        summary[label + "_annual_kw"] = diffs.loc[annual[col].idxmax()]
        summary[label + "_top100_kw"] = diffs.loc[
            annual.loc[diffs.index, col].nlargest(100).index
        ].mean()
    original = pd.read_csv(folder / "balanced/summary.csv").set_index("policy")
    for name, source in (
        ("peak", f"balanced_{LAMBDA:g}"),
        ("cost", "balanced_0"),
        ("tou", "tou"),
        ("flat", "flat"),
        ("wholesale", "wholesale"),
    ):
        for col in (
            "cost_usd",
            "average_cut_kw",
            "net_usd",
            "rebate_usd",
            "paying_more",
            "shifted_kwh",
        ):
            np.testing.assert_allclose(
                summary.at[name, col], original.at[source, col], rtol=0, atol=1e-6
            )
    # Verify that sharing changes only allocation at the given prices.
    # Gross-bill gains less inconvenience cannot decline when capacity
    # constraints are relaxed. Procurement and peaks can change either way.
    physical = h.pivot(index="timestamp_utc", columns="policy", values="rate")
    utility = g.utility_daily_usd.first().unstack()
    for name, ref in SHARED.items():
        np.testing.assert_array_equal(physical[name], physical[ref])
        if (utility[name] < utility[ref] - 1e-7).any():
            raise ValueError(f"Shared-capacity welfare comparison failed for {name}")
    shared = {}
    for key in ("peak", "pooled_cost", "pooled_tou", "pooled_wholesale"):
        shared[key + "_saving_usd"] = paid[key] - paid.pooled
        shared[key + "_peak_cut_kw"] = peaks[key] - peaks.pooled
    contrasts = {}
    for key in ("flat", "cost", "tou", "wholesale", "tou_matched", "wholesale_matched"):
        contrasts[key + "_saving_usd"] = paid[key] - paid.peak
        contrasts[key + "_peak_cut_kw"] = peaks[key] - peaks.peak
    return dict(
        summary=summary.reset_index(),
        shared_intervals=paired(pd.DataFrame(shared), f"shared_rates_{n}"),
        groups=pd.DataFrame(groups(b)),
        caps=caps,
        intervals=paired(pd.DataFrame(contrasts), f"matched_rates_{n}"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--homes", type=int, choices=SIZES, nargs="+", default=list(SIZES))
    p.add_argument("--write", action="store_true")
    p.add_argument("--refit", action="store_true")
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for n in args.homes:
            dest = DEST / str(n) / "rates"
            if args.write:
                dest.mkdir(exist_ok=True)
            if args.write or args.refit:
                generated = simulate(n)
            data = []
            for i, name in enumerate(("hourly", "bills", "screens")):
                path = dest / (name + ".parquet")
                if args.write:
                    generated[i].to_parquet(path, index=False, compression="zstd")
                data.append(pd.read_parquet(path))
                if args.write or args.refit:
                    pd.testing.assert_frame_equal(
                        data[-1], generated[i], atol=1e-7, rtol=0
                    )
            for name, frame in tables(n, *data).items():
                path = dest / (name + ".csv")
                if args.write:
                    frame.to_csv(path, index=False)
                pd.testing.assert_frame_equal(
                    frame, pd.read_csv(path), atol=1e-7, rtol=0
                )
                if name == "summary":
                    print(
                        n,
                        frame[
                            [
                                "policy",
                                "average_cut_kw",
                                "worse_days",
                                "saving_usd",
                                "net_usd",
                                "margin_delta_usd",
                                "nyca_annual_kw",
                            ]
                        ].to_string(index=False),
                        flush=True,
                    )


if __name__ == "__main__":
    main()
