"""Post deferral-only rates targeting the flat plan's forecast net revenue.

Retrospective design test, not an approved price or a cost-recovery promise.
Hold the weather order fixed, settle on the same day-ahead and real-time
prices, and compare nine peak weights without selecting on the holdout.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from .inference import paired
from .market_clock import OUT, TZ
from .nested_orders import DEST, SIZES
from .nested_retail import panel_inputs
from .pricing import Behavior, CANDIDATES, risk_signal, schedule
from .simulate import LAMBDA, load_scenarios

WEIGHTS = (0.0, 0.01, 0.03, 0.06, 0.12, 0.25, 0.5, 1.0, 5.0)
DEFER = Behavior(delay_only=True)
LIMIT = 0.02


def balanced_shape(raw, flat, bounds):
    """Uniform scaling ensures a feasible intercept without clipping any hour."""
    lower, upper = bounds
    raw = np.asarray(raw, float)
    if (
        raw.ndim != 1
        or not len(raw)
        or not np.isfinite(raw).all()
        or not 0 < lower < flat < upper
    ):
        raise ValueError("Invalid tariff or bounds")
    width = min(flat - lower, upper - flat)
    scale = min(1.0, width / np.ptp(raw)) if np.ptp(raw) > 0 else 1.0
    return scale * (raw - raw.min()), scale


def clear(offset, delivered, flat, allowance=LIMIT):
    """Solve a monotone piecewise-linear protected revenue equation.

    Keeping the price differences fixed preserves every follower decision.
    At the left endpoint every rate is at most flat. At the right endpoint
    every rate is at least flat, and the cap exceeds the target.
    """
    offset = np.asarray(offset, float)
    delivered = np.asarray(delivered, float)
    if (
        delivered.ndim != 2
        or offset.shape != (delivered.shape[1],)
        or not np.isfinite(delivered).all()
        or not np.isfinite(offset).all()
        or np.any(delivered < 0)
        or not delivered.sum() > 0
        or not flat > 0
        or not 0 < allowance <= 1
    ):
        raise ValueError("Invalid protected-revenue problem")
    use = delivered.sum(1)
    target = flat * use.sum()
    intercept_free = delivered @ offset
    limit = (1 + allowance) * flat * use

    def gap(c):
        return np.minimum(intercept_free + c * use, limit).sum() - target

    left, right = flat - offset.max(), flat - offset.min()
    if abs(gap(left)) < 1e-10:
        c = left
    elif abs(gap(right)) < 1e-10:
        c = right
    else:
        c = brentq(gap, left, right, xtol=1e-15, rtol=1e-15)
    if abs(gap(c)) > 1e-7:
        raise ValueError("Expected net revenue failed to clear")
    return c + offset, c


def candidates(q, signal, da, hours, weekend, fit, active):
    """No access to real-time prices, realized meters or future weather."""
    cfg, shares, room, spreads, _, _ = fit
    flat = cfg["flat"]
    slot = hours + int(weekend) * 24
    b, w = (np.column_stack([shares[k][col] for k in slot]) * signal for col in (0, 1))
    expected = da + spreads[hours]
    predicted_flat_cost = (da * q + expected * (b.sum(0) - q)).sum()
    options = []
    for a, beta in CANDIDATES:
        offset, factor = balanced_shape(
            a * (da - da.mean()) + beta * flat * risk_signal(signal),
            flat,
            cfg["bounds"],
        )
        loads, _ = schedule(b, w, offset, active, room, DEFER)
        rates, intercept = clear(offset, loads, flat)
        if np.any(rates < cfg["bounds"][0] - 1e-12) or np.any(
            rates > cfg["bounds"][1] + 1e-12
        ):
            raise ValueError("Cleared tariff outside bounds")
        # Evaluate again at the prices residents would see, independently of
        # the shortcut used to solve for the common intercept.
        actual, _ = schedule(b, w, rates, active, room, DEFER)
        np.testing.assert_allclose(actual, loads, rtol=0, atol=1e-8)
        forecast_net = np.minimum(actual @ rates, (1 + LIMIT) * flat * b.sum(1)).sum()
        target = flat * b.sum()
        expected_cost = (da * q + expected * (actual.sum(0) - q)).sum()
        if abs(forecast_net - target) > 1e-7:
            raise ValueError("Net mismatch at issued prices")
        options.append(
            dict(
                alpha=a,
                beta=beta,
                scale=factor,
                intercept=intercept,
                price=rates,
                forecast_net=forecast_net,
                target=target,
                peak=actual.sum(0).max(),
                cost=expected_cost,
                flat_cost=predicted_flat_cost,
                feasible=expected_cost <= predicted_flat_cost + 1e-9,
            )
        )
    if not options[0]["feasible"] or not np.allclose(options[0]["price"], flat):
        raise ValueError("Lost flat option")
    return options


def choose(options, weight):
    if not np.isfinite(weight) or weight < 0:
        raise ValueError("Expected nonnegative peak weight")
    eligible = [
        (row["cost"] + weight * row["peak"], i)
        for i, row in enumerate(options)
        if row["feasible"]
    ]
    return min(eligible)[1]


def outcomes(n, directory):
    forecast, hourly, ids, base, wet, fit, active = panel_inputs(n, directory)
    cfg, _, room, _, _, vulnerable = fit
    flat = cfg["flat"]
    records, logs, day_plans = [], [], []
    charges = defaultdict(lambda: np.zeros((2, n)))
    standard = (active, DEFER)
    scenarios = load_scenarios(ids, vulnerable)
    for day, frame in forecast.groupby(
        forecast.index.tz_convert(TZ).tz_localize(None).normalize()
    ):
        ix = frame.index
        clock = ix.tz_convert(TZ).hour.to_numpy()
        da = hourly.loc[ix, "da_usd_mwh"].to_numpy() / 1000
        q = frame.weather_kwh.to_numpy()
        options = candidates(q, q, da, clock, day.dayofweek >= 5, fit, active)
        for i, o in enumerate(options):
            logs.append(
                dict(
                    date=day,
                    candidate=i,
                    **{k: v for k, v in o.items() if k != "price"},
                )
            )
        weights = {f"balanced_{k:g}": choose(options, k) for k in WEIGHTS}
        primary = weights[f"balanced_{LAMBDA:g}"]
        prices = {k: (options[i]["price"], standard) for k, i in weights.items()}
        prices["flat"] = (np.full(len(q), flat), standard)
        prices["tou"] = (
            np.clip(
                cfg["tou_base"] + 0.55 * flat * ((clock >= 16) & (clock < 21)),
                *cfg["bounds"],
            ),
            standard,
        )
        prices["wholesale"] = (
            np.clip(cfg["wholesale_base"] + da - da.mean(), *cfg["bounds"]),
            standard,
        )
        for name in [
            "lower_participation",
            "high_inconvenience",
            "lower_flexibility",
            "zero",
            "rebate_aware",
        ]:
            part, behavior = scenarios[name]
            prices[name] = (
                options[primary]["price"],
                (
                    part,
                    Behavior(
                        behavior.window,
                        behavior.inconvenience,
                        behavior.eligible_share,
                        True,
                    ),
                ),
            )
        # The issued hourly policy and the enrollment scenarios are fixed above.
        take = hourly.index.get_indexer(ix)
        b, w = base[:, take] / 1000, wet[:, take] / 1000
        total = b.sum(0)
        np.testing.assert_allclose(total, frame.actual_kwh, atol=1e-7, rtol=0)
        rt = hourly.loc[ix, "rt_usd_mwh"].to_numpy() / 1000
        reference = flat * b.sum(1)
        day_plans.append(
            pd.DataFrame(
                dict(
                    timestamp_utc=ix,
                    order_kwh=q,
                    rate=options[primary]["price"],
                    candidate=primary,
                    flat=flat,
                    baseline_kwh=total,
                )
            )
        )
        evaluated = {}
        for name, (rates, (part, behavior)) in prices.items():
            key = (rates.tobytes(), part.tobytes(), behavior)
            if key not in evaluated:
                schedule_kwh, moved = schedule(b, w, rates, part, room, behavior)
                balance = (schedule_kwh - b).cumsum(1)
                if np.max(balance) > 1e-8 or np.max(abs(balance[:, -1])) > 1e-8:
                    raise ValueError("Infeasible deferral")
                delivered = schedule_kwh.sum(0)
                evaluated[key] = (delivered, schedule_kwh @ rates, moved.sum())
            delivered, gross, moved = evaluated[key]
            charges[name, day.strftime("%Y-%m")] += np.vstack([gross, reference])
            if name == f"balanced_{LAMBDA:g}":
                day_plans[-1]["load_kwh"] = delivered
            records.append(
                dict(
                    date=day,
                    policy=name,
                    candidate=weights.get(name, -1),
                    homes=n,
                    peak_kw=delivered.max(),
                    peak_cut_kw=total.max() - delivered.max(),
                    shifted_kwh=moved,
                    net_kwh=delivered.sum(),
                    cost_usd=(da * q + rt * (delivered - q)).sum(),
                    gross_usd=gross.sum(),
                    price_min=rates.min(),
                    price_max=rates.max(),
                    active=part.sum(),
                )
            )
    bills = []
    for (name, month), (gross, ref) in charges.items():
        net = np.minimum(gross, (1 + LIMIT) * ref)
        delta = net - ref
        bills.append(
            dict(
                month=month,
                policy=name,
                flat_usd=ref.sum(),
                net_usd=net.sum(),
                gross_usd=gross.sum(),
                rebate_usd=(gross - net).sum(),
                paying_more=(delta > 1e-8).sum(),
                paying_less=(delta < -1e-8).sum(),
                credited=(gross - net > 1e-8).sum(),
                median_usd=np.median(delta),
                p95_usd=np.quantile(delta, 0.95),
                max_usd=delta.max(),
            )
        )
    return (
        pd.DataFrame(records),
        pd.DataFrame(bills),
        pd.DataFrame(logs),
        pd.concat(day_plans, ignore_index=True),
    )


def summarize(days, bills, candidates, posts):
    if (
        len(days) != 184 * 17
        or len(bills) != 6 * 17
        or len(candidates) != 184 * 9
        or len(posts) != 4417
    ):
        raise ValueError("Incomplete policy crossover")
    costs = days.pivot(index="date", columns="policy", values="cost_usd")
    peak = days.pivot(index="date", columns="policy", values="peak_kw")
    expected = candidates.pivot(index="date", columns="candidate", values="peak")
    predicted = candidates.pivot(index="date", columns="candidate", values="cost")
    ok = candidates.pivot(index="date", columns="candidate", values="feasible")
    optimum = []
    for w in WEIGHTS:
        chosen = days[days.policy == f"balanced_{w:g}"].set_index("date").candidate
        rank = (predicted + w * expected).where(ok).idxmin(axis=1)
        np.testing.assert_array_equal(chosen, rank)
        optimum.append(expected.to_numpy()[np.arange(len(chosen)), chosen])
    if np.max(np.diff(np.array(optimum), axis=0)) > 1e-7:
        raise ValueError("Higher weight increased the optimized forecast peak")
    np.testing.assert_allclose(peak.zero, peak.flat, atol=1e-7, rtol=0)
    np.testing.assert_allclose(costs.zero, costs.flat, atol=1e-7, rtol=0)
    monthly = days.groupby(["policy", days.date.dt.strftime("%Y-%m").rename("month")])[
        ["cost_usd", "gross_usd"]
    ].sum()
    bills = bills.set_index(["policy", "month"]).sort_index()
    np.testing.assert_allclose(bills.gross_usd, monthly.gross_usd, atol=1e-6, rtol=0)
    bills["cost_usd"] = monthly.cost_usd
    bills["margin_usd"] = bills.net_usd - bills.cost_usd
    bills["shortfall"] = bills.margin_usd < 0
    totals = bills.groupby("policy")[
        [
            "gross_usd",
            "flat_usd",
            "net_usd",
            "cost_usd",
            "rebate_usd",
            "paying_more",
            "paying_less",
            "credited",
            "shortfall",
            "margin_usd",
        ]
    ].sum()
    stats = days.groupby("policy").agg(
        average_cut_kw=("peak_cut_kw", "mean"),
        peak_kw=("peak_kw", "max"),
        worse_days=("peak_cut_kw", lambda x: (x < -1e-8).sum()),
        min_price=("price_min", "min"),
        max_price=("price_max", "max"),
        flat_days=(
            "price_min",
            lambda s: (days.loc[s.index, "price_max"] - s <= 1e-12).sum(),
        ),
        shifted_kwh=("shifted_kwh", "sum"),
        active=("active", "first"),
    )
    summary = totals.join(stats)
    summary["saving_usd"] = summary.at["flat", "cost_usd"] - summary.cost_usd
    summary["margin_change_usd"] = summary.margin_usd - summary.at["flat", "margin_usd"]
    main = f"balanced_{LAMBDA:g}"
    contrasts = {}
    for key in ["flat", "tou", "wholesale", "balanced_0", "lower_participation"]:
        contrasts[key + "_saving_usd"] = costs[key] - costs[main]
        contrasts[key + "_peak_cut_kw"] = peak[key] - peak[main]
    clocks = pd.read_parquet(OUT / "market_hours.parquet")
    reduction = posts.set_index("timestamp_utc").eval("baseline_kwh-load_kwh")
    likely = candidates[candidates.feasible].groupby("date").size()
    chosen = days[days.policy == main].set_index("date").candidate
    selected = candidates.set_index(["date", "candidate"]).loc[
        list(zip(chosen.index, chosen))
    ]
    if not selected.feasible.all():
        raise ValueError("Selected a schedule that lost forecast margin")
    annual = pd.DataFrame(
        [
            dict(
                nyca_cut_kw=reduction.loc[clocks.nyca_mw.idxmax()],
                zone_j_cut_kw=reduction.loc[clocks.zone_j_mw.idxmax()],
                mean_feasible=likely.mean(),
                only_flat=(likely == 1).sum(),
                max_expected_revenue_error_usd=(selected.forecast_net - selected.target)
                .abs()
                .max(),
                gross_forecast_flat_usd=selected.target.sum(),
                expected_saving_usd=(selected.flat_cost - selected.cost).sum(),
            )
        ]
    )
    return {
        "summary": summary.reset_index(),
        "monthly": bills.reset_index(),
        "post_checks": annual,
        "intervals": paired(pd.DataFrame(contrasts), "balanced"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--homes", type=int, choices=SIZES, nargs="+", default=list(SIZES))
    p.add_argument("--write", action="store_true")
    p.add_argument("--output", type=Path, default=DEST)
    args = p.parse_args()
    with threadpool_limits(limits=1):
        for n in args.homes:
            folder = args.output / str(n)
            dest = folder / "balanced"
            if args.write:
                dest.mkdir(exist_ok=True)
            data = outcomes(n, folder)
            tables = summarize(*data)
            for name, frame in [
                *zip(["daily", "bills", "options", "hourly"], data),
                *tables.items(),
            ]:
                if name in ("daily", "bills", "options", "hourly"):
                    path = dest / (name + ".parquet")
                    if args.write:
                        frame.to_parquet(path, index=False, compression="zstd")
                    recorded = pd.read_parquet(path)
                else:
                    path = dest / (name + ".csv")
                    if args.write:
                        frame.to_csv(path, index=False)
                    recorded = pd.read_csv(path)
                pd.testing.assert_frame_equal(frame, recorded, atol=1e-7, rtol=0)
            print(
                n,
                tables["summary"][
                    [
                        "policy",
                        "average_cut_kw",
                        "flat_days",
                        "saving_usd",
                        "margin_change_usd",
                        "shifted_kwh",
                        "rebate_usd",
                    ]
                ].to_string(index=False),
                flush=True,
            )


if __name__ == "__main__":
    main()
