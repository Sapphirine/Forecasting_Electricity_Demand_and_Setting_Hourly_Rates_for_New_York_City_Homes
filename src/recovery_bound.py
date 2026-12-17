"""Compute an optimistic upper bound on the margin of any wet-appliance tariff.

Fix the supplier's order. Drop the constraints on receiving capacity, household
inconvenience, and retail implementation. Give a central planner the realized RT
prices and all eligible requests. Each source independently chooses the cheapest
permitted physical hour, including staying put. A bill ceiling then bounds total
receipts even if the supplier can extract every permitted cent.
"""

import argparse

import numpy as np
import pandas as pd

from .market_clock import TZ
from .nested_orders import DEST, SIZES
from .nested_retail import panel_inputs
from .pricing import STANDARD
from .retail_validation import alternate_rate

SCOPE = ("enrolled_delay", "enrolled_both", "all_delay", "all_both", "any_hour")


def best_saving(wet, rt, window, delay):
    """Upper bound in dollars. Units are kWh and dollars per kWh."""
    wet, rt = np.asarray(wet, float), np.asarray(rt, float)
    if (
        wet.ndim != 1
        or wet.shape != rt.shape
        or not len(rt)
        or not np.isfinite([wet, rt]).all()
        or np.any(wet < 0)
        or not isinstance(window, (int, np.integer))
        or window < 0
    ):
        raise ValueError("Invalid duration, end-use total or price")
    h = np.arange(len(rt))
    travel = h[None, :] - h[:, None]
    permitted = (abs(travel) <= window) & ((travel >= 0) if delay else True)
    low = np.where(permitted, rt, np.inf).min(axis=1)
    maximum = wet @ (rt - low)
    if maximum < 0:
        raise ValueError("Staying put must be feasible")
    return maximum


def daily_bounds(forecasts, market, wet, active):
    totals = []
    for day, f in forecasts.groupby(
        forecasts.index.tz_convert(TZ).tz_localize(None).normalize()
    ):
        idx = market.index.get_indexer(f.index)
        p = market.iloc[idx]
        da = p.da_usd_mwh.to_numpy() / 1000
        rt = p.rt_usd_mwh.to_numpy() / 1000
        potential = wet[:, idx].astype(np.int64)
        all_wet = potential.sum(0) / 1000
        enrolled = potential[active].sum(0) * STANDARD.eligible_share / 1000
        baseline = f.actual_kwh.to_numpy()
        if (all_wet > baseline + 1e-8).any():
            raise ValueError("Eligible requests exceed the untreated load")
        window = STANDARD.window
        row = dict(
            date=day,
            hours=len(f),
            baseline_kwh=baseline.sum(),
            eligible_kwh=all_wet.sum(),
            enrolled_kwh=enrolled.sum(),
            enrolled_delay=best_saving(enrolled, rt, window, True),
            enrolled_both=best_saving(enrolled, rt, window, False),
            all_delay=best_saving(all_wet, rt, window, True),
            all_both=best_saving(all_wet, rt, window, False),
            any_hour=best_saving(all_wet, rt, len(f), False),
        )
        np.testing.assert_allclose(
            row["any_hour"],
            (all_wet @ rt) - all_wet.sum() * rt.min(),
            atol=1e-8,
            rtol=0,
        )
        if not (
            row["enrolled_delay"] <= row["enrolled_both"] <= row["all_both"] + 1e-8
            and row["all_delay"] <= row["all_both"] <= row["any_hour"] + 1e-8
        ):
            raise ValueError("Relaxing the shift constraints reduced the bound")
        for label, order in (
            ("W", f.weather_kwh),
            ("H", f.no_weather_kwh),
            ("W_whole", 1000 * np.floor(0.5 + f.weather_kwh / 1000)),
        ):
            row[label] = baseline @ rt + order.to_numpy() @ (da - rt)
        totals.append(row)
    return pd.DataFrame(totals)


def upper_bounds(days, flat_rate):
    prior_strip = alternate_rate()
    groups = list(days.groupby(days.date.dt.strftime("%Y-%m")))
    for month, frame in [("season", days), *groups]:
        total = frame.drop(columns="date").sum()
        for label in ["H", "W", "W_whole"]:
            for scenario in SCOPE:
                minimum = total[label] - total[scenario]
                for reference, rate in (
                    ("development", flat_rate),
                    ("prior_strip", prior_strip),
                ):
                    for limit in (0.0, 0.02, 0.05, 0.10):
                        ceiling = rate * (1 + limit) * total.baseline_kwh
                        yield dict(
                            period=month,
                            order=label,
                            scope=scenario,
                            reference=reference,
                            flat_rate=rate,
                            allowance=limit,
                            kwh=total.baseline_kwh,
                            flat_cost_usd=total[label],
                            max_saving_usd=total[scenario],
                            min_cost_usd=minimum,
                            max_receipts_usd=ceiling,
                            max_margin_usd=ceiling - minimum,
                            necessary_flat_usd_kwh=minimum
                            / (total.baseline_kwh * (1 + limit)),
                            necessary_allowance=minimum / (total.baseline_kwh * rate)
                            - 1,
                        )


def evaluate(n, folder):
    f, market, _, _, wet, fit, active = panel_inputs(n, folder)
    days = daily_bounds(f, market, wet, active)
    results = pd.DataFrame(upper_bounds(days, fit[0]["flat"]))
    if len(days) != 184 or days.hours.sum() != 4417 or len(results) != 840:
        raise ValueError("Incomplete wet-appliance margin analysis")
    plans = pd.read_csv(folder / "policies.csv").set_index("policy")
    np.testing.assert_allclose(
        plans.at["flat", "cost_usd"], days.W.sum(), atol=1e-7, rtol=0
    )
    for k in plans.index:
        if k[0] in ("F", "P"):
            continue
        q = days.H if k.startswith("H") else days.W
        if q.sum() - plans.at[k, "cost_usd"] > days.enrolled_both.sum() + 1e-6:
            raise ValueError("Delivered cost below the relaxed minimum")
    b = pd.read_parquet(folder / "balanced/daily.parquet")
    for plan, frame in b.groupby("policy"):
        frame = frame.set_index("date").loc[days.date]
        gain = days.W.to_numpy() - frame.cost_usd.to_numpy()
        if np.any(gain > days.enrolled_delay.to_numpy() + 1e-6):
            raise ValueError(f"Deferral exceeded its upper bound for {plan}")
    return days, results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--homes", nargs="+", type=int, choices=SIZES, default=list(SIZES))
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    for n in args.homes:
        folder = DEST / str(n)
        daily, report = evaluate(n, folder)
        for name, frame in [("opportunity", daily), ("recovery", report)]:
            path = folder / (name + ".csv")
            if args.write:
                frame.to_csv(path, index=False)
            recorded = pd.read_csv(
                path, parse_dates=["date"] if name == "opportunity" else None
            )
            pd.testing.assert_frame_equal(frame, recorded, rtol=0, atol=1e-7)
        view = report.query(
            "period=='season' and reference=='development' and allowance==0.02 and order=='W'"
        )
        print(
            n,
            view[
                [
                    "scope",
                    "max_saving_usd",
                    "max_margin_usd",
                    "necessary_flat_usd_kwh",
                    "necessary_allowance",
                ]
            ].to_string(index=False),
            flush=True,
        )


if __name__ == "__main__":
    main()
