"""What flat reference would fund the *same* appliance price differences?

This is an ex-post diagnostic. Keep each chosen shape, order, enrolled set and
schedule fixed. A common adder to every hour and the reference leaves every
daily feasible allocation's relative objective unchanged. This argument uses
energy conservation and households responding to posted gross rates before
credits. It does not apply to elastic load or enrollment, or to a new search
over tariff shapes.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .market_clock import TZ
from .nested_orders import DEST, SIZES
from .nested_retail import meters
from .panel_audit import reference
from .retail_validation import alternate_rate


def charges(gross, energy, flat, allowance, adder):
    bill = gross + adder * energy
    if np.isinf(allowance):
        return bill
    return np.minimum(bill, (1 + allowance) * (flat + adder) * energy)


def break_even(gross, energy, flat, allowance, cost):
    """Unique nonnegative common adder at given costs and posted spreads.

    With a cap, the slope lies between total kWh and (1 + allowance) times
    total kWh. Without a cap the slope equals total kWh.
    """
    g, u = np.asarray(gross, float), np.asarray(energy, float)
    if (
        g.ndim != 1
        or u.shape != g.shape
        or g.size == 0
        or not np.isfinite([g, u]).all()
        or np.any(g < 0)
        or np.any(u < 0)
        or u.sum() <= 0
        or np.any((u == 0) & (g != 0))
        or not np.isfinite([flat, cost]).all()
        or not flat > 0
        or not allowance >= 0
    ):
        raise ValueError("Invalid charge, metered energy or bill limit")

    def gap(x):
        return charges(g, u, flat, allowance, x).sum() - cost

    deficit = -gap(0.0)
    if deficit < -1e-7:
        raise ValueError("A surplus would require a separate rate-decrease analysis")
    if deficit <= 0:
        return 0.0
    upper = deficit / u.sum()
    lower = upper if np.isinf(allowance) else upper / (1 + allowance)
    x = brentq(gap, 0.0, upper + 1e-10, xtol=1e-15, rtol=1e-15)
    if not lower - 1e-12 <= x <= upper + 1e-12 or abs(gap(x)) > 1e-7:
        raise ValueError("Recovery price failed the slope or receipt bound")
    return x


def monthly_meters(n):
    hours = reference("citywide12854").index
    roster, base, wet = meters(n, hours)
    del wet
    local = hours.tz_convert(TZ)
    series = pd.DataFrame(
        {
            f"2018-{m:02d}": base[:, local.month == m].sum(axis=1, dtype=np.int64)
            / 1000
            for m in range(7, 13)
        },
        index=roster,
    )
    series.index.name = "home"
    series.columns.name = "month"
    return series.stack(future_stack=True).sort_index()


def analyze(n, folder, prior):
    """Validate per-dwelling usage and every posted receipt before repricing."""
    hourly = pd.read_parquet(folder / "hourly.parquet")
    bills = pd.read_parquet(folder / "bills.parquet")
    checks = pd.read_csv(folder / "caps.csv").set_index(
        ["policy", "allowance"], verify_integrity=True
    )
    (flat,) = hourly.loc[hourly.policy == "flat", "rate"].unique()
    usage = monthly_meters(n)
    u = usage.to_numpy()
    if len(usage) != n * 6 or np.any(u <= 0) or prior < flat:
        raise ValueError(
            "This study requires six positive monthly bills and a higher prior strip"
        )
    labels = usage.index.get_level_values("month")
    result, months = [], []
    for name, arm in bills.groupby("policy"):
        b = arm.set_index(["home", "month"], verify_integrity=True).sort_index()
        pd.testing.assert_index_equal(b.index, usage.index, exact=False)
        np.testing.assert_allclose(b.ref, flat * u, atol=1e-8, rtol=0.0)
        h = hourly[hourly.policy == name]
        if len(h) != 4417 or h.timestamp_utc.duplicated().any():
            raise ValueError("Expected every test delivery once")
        costs = h.groupby(
            h.timestamp_utc.dt.tz_convert(TZ).dt.strftime("%Y-%m")
        ).cost_usd.sum()
        cost = costs.sum()
        g = b.gross.to_numpy()
        np.testing.assert_allclose(
            [h.delivered_kwh.sum(), h.rate @ h.delivered_kwh],
            [u.sum(), g.sum()],
            atol=1e-7,
            rtol=0.0,
        )
        for cap in (0.0, 0.02, 0.05, np.inf):
            old = charges(g, u, flat, cap, 0.0)
            line = checks.loc[(name, cap)]
            np.testing.assert_allclose(
                [old.sum(), old.sum() - cost],
                [line.net_usd, line.margin_usd],
                atol=1e-7,
                rtol=0.0,
            )
            x = break_even(g, u, flat, cap, cost)
            target = flat + x
            reset = charges(g, u, flat, cap, x)
            raised = g + x * u
            if (
                (h.rate + x < 0.35 * target - 1e-10).any()
                or (h.rate + x > 2.25 * target + 1e-10).any()
                or np.any(reset > raised + 1e-8)
            ):
                raise ValueError("Repriced rates or bills are outside the contract")
            # Here the retail band shifts as above but the bill credit keeps the old
            # reference. Once a bill hits its ceiling any further adder is refunded.
            fixed = (
                raised if np.isinf(cap) else np.minimum(raised, (1 + cap) * flat * u)
            )
            gain = reset / (flat * u) - 1
            trial = charges(g, u, flat, cap, prior - flat)
            if (
                not np.isinf(cap)
                and (gain > (1 + cap) * target / flat - 1 + 1e-9).any()
            ):
                raise ValueError("Credit ceiling exceeded")
            if not np.isinf(cap) and np.any(fixed > reset + 1e-8):
                raise ValueError("The original ceiling cannot increase receipts")
            variants = {"actual": old, "reset": reset, "fixed": fixed, "prior": trial}
            deficits = 0
            for label, c in costs.items():
                select = labels == label
                margin = reset[select].sum() - c
                deficits += int(margin < -1e-8)
                months.append(
                    dict(
                        policy=name,
                        allowance=cap,
                        month=label,
                        cost_usd=c,
                        **{
                            key + "_margin_usd": payment[select].sum() - c
                            for key, payment in variants.items()
                        },
                        **{
                            key + "_above": int(
                                (payment[select] > 1.02 * flat * u[select] + 1e-8).sum()
                            )
                            for key, payment in variants.items()
                        },
                        reset_receipts_usd=reset[select].sum(),
                        old_ceiling_violations=int((gain[select] > 0.02 + 1e-10).sum()),
                    )
                )
            result.append(
                dict(
                    policy=name,
                    allowance=cap,
                    bills=len(u),
                    old_reference_cents=100 * flat,
                    adder_cents=x * 100,
                    funded_reference_cents=100 * target,
                    actual_margin_usd=old.sum() - cost,
                    raised_reference_margin_usd=reset.sum() - cost,
                    old_reference_margin_usd=fixed.sum() - cost,
                    prior_reference_cents=100 * prior,
                    prior_reference_margin_usd=trial.sum() - cost,
                    old_ceiling_violations=int((gain > 0.02 + 1e-10).sum()),
                    min_change_pct=100 * gain.min(),
                    median_change_pct=100 * np.median(gain),
                    max_change_pct=100 * gain.max(),
                    extra_payments_usd=(reset - old).sum(),
                    credits_usd=(raised - reset).sum(),
                    months_at_loss=deficits,
                )
            )
    totals = pd.DataFrame(result)
    monthly = pd.DataFrame(months)
    if len(totals) != 44 or len(monthly) != 6 * len(totals):
        raise ValueError("Missing tariff, limit or month")
    np.testing.assert_allclose(
        monthly.groupby(["policy", "allowance"]).reset_margin_usd.sum(),
        0.0,
        atol=1e-7,
        rtol=0,
    )
    np.testing.assert_allclose(
        totals.actual_margin_usd + totals.extra_payments_usd, 0.0, atol=1e-7, rtol=0
    )
    sums = monthly.groupby(["policy", "allowance"]).sum(numeric_only=True)
    prices = totals.set_index(["policy", "allowance"]).sort_index()
    for source, expected in [
        ("actual", "actual"),
        ("reset", "raised_reference"),
        ("fixed", "old_reference"),
        ("prior", "prior_reference"),
    ]:
        np.testing.assert_allclose(
            sums[source + "_margin_usd"],
            prices[expected + "_margin_usd"],
            atol=1e-7,
            rtol=0,
        )
    np.testing.assert_array_equal(sums.reset_above, prices.old_ceiling_violations)
    return {"recovery_prices": totals, "recovery_months": monthly}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--output", type=Path, default=DEST)
    parser.add_argument("--homes", type=int, choices=SIZES)
    args = parser.parse_args()
    prior = alternate_rate()
    for n in [args.homes] if args.homes else SIZES:
        folder = DEST / str(n) / "rates"
        for key, frame in analyze(n, folder, prior).items():
            path = args.output / str(n) / "rates" / (key + ".csv")
            if args.write:
                path.parent.mkdir(exist_ok=True, parents=True)
                frame.to_csv(path, index=False)
            pd.testing.assert_frame_equal(
                pd.read_csv(path), frame, atol=1e-8, rtol=1e-12
            )
            if key == "recovery_prices":
                print(
                    n,
                    frame.query('policy=="peak" and allowance==0.02').to_string(
                        index=False
                    ),
                )
    print(
        "Verified volume-price adjustments at fixed spreads, all bill limits and monthly settlements."
    )


if __name__ == "__main__":
    main()
