"""Appliance choices under a monthly cap, at fixed orders and hourly prices.

The original response minimizes gross charges plus inconvenience. Here a
household can instead compare that schedule with doing nothing, using either
its bill to date or a full month of prices and requests. Only the former uses
no future days. The latter bounds household utility, not wholesale savings.
"""

import argparse

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .balanced_tariff import DEFER
from .market_clock import TZ
from .nested_orders import DEST, SIZES
from .nested_retail import panel_inputs
from .pricing import schedule

ALLOWED = (0.0, 0.02, 0.05, np.inf)
RULES = ("gross", "to_date", "full_month")
POLICIES = ("peak", "cost", "tou_matched", "wholesale_matched")
TOL = 1e-10


def choices(passive, shifted, penalty, reference, allowance):
    """Return [rule, day, household] choices for one independent billing month.

    Minimizing min(g(x), L) + d(x) separates into two global branch
    minima. On the first branch use the gross optimizer, on the second
    minimize inconvenience by leaving the requests in place. The same
    argument works for a day with past gross charges already determined.
    At a tie with the cap do nothing. The daily rule estimates zero future
    gross excess over the future bill limit and uses its own prior choices.
    """
    p, g, d, r = (
        np.asarray(x, dtype=float) for x in (passive, shifted, penalty, reference)
    )
    if (
        p.ndim != 2
        or min(p.shape) < 1
        or any(
            x.shape != p.shape or not np.isfinite(x).all() or (x < 0).any()
            for x in (p, g, d, r)
        )
    ):
        raise ValueError("Expected one finite, nonnegative charge per day and home")
    if not allowance >= 0 or np.any(g + d > p + TOL):
        raise ValueError("Check allowance or gross optimum")
    result = np.ones((len(RULES), *g.shape), dtype=bool)
    if np.isinf(allowance):
        return result
    ceiling = (1 + allowance) * r
    balance = np.zeros(g.shape[1])
    for t in range(len(p)):
        adopt = balance + g[t] + d[t] < ceiling[t] - TOL
        result[1, t] = adopt
        balance += np.where(adopt, g[t], p[t]) - ceiling[t]
    result[2] = (g + d).sum(axis=0) < ceiling.sum(axis=0) - TOL
    return result


def delay_cost(change):
    """For one-way shifts the first moment in physical hours equals kWh-hours."""
    weights = np.arange(change.shape[1], dtype=float)
    if (
        not DEFER.delay_only
        or not np.isfinite(change).all()
        or (np.cumsum(change, axis=1) > 1e-9).any()
        or (np.abs(change.sum(axis=1)) > 1e-9).any()
    ):
        raise ValueError("Expected energy-conserving delays within one day")
    return DEFER.inconvenience * np.maximum(change @ weights, 0)


def accounts(p, g, d, r, moved, allowance):
    """Evaluate actual payments and delay costs even when the rule ignores them."""
    use = choices(p, g, d, r, allowance)
    gross = np.where(use, g, p).sum(axis=1)
    inconvenience = (use * d).sum(axis=1)
    limit = (1 + allowance) * r.sum(axis=0) if np.isfinite(allowance) else np.inf
    net = np.minimum(gross, limit)
    passive = np.minimum(p.sum(axis=0), limit)
    gain = passive - net - inconvenience
    optimal = passive - np.minimum((g + d).sum(axis=0), limit)
    np.testing.assert_allclose(gain[2], optimal, atol=1e-8, rtol=0)
    if (
        (gain > optimal + 1e-8).any()
        or (optimal < -1e-8).any()
        or (passive < net - 1e-8).any()
    ):
        raise ValueError("Invalid household branch or credit")
    return use, dict(
        gross_usd=gross,
        net_usd=net,
        credit_usd=gross - net,
        inconvenience_usd=inconvenience,
        net_gain_usd=gain,
        shifted_kwh=(use * moved).sum(axis=1),
    )


def monthly(policy, month, daily, original, ids, active, flat, room, base, wet, hours):
    """Reconstruct all gross solutions before applying each household rule."""
    dates, changes, panels, totals = [], [], [], []
    local = daily.index.tz_convert(TZ).tz_localize(None)
    for date, day in daily.groupby(local.normalize()):
        rates = day.rate.to_numpy()
        pos = hours.index.get_indexer(day.index)
        if np.any(pos < 0) or len(day) not in (24, 25):
            raise ValueError("Missing delivery hours")
        b, w = base[:, pos] / 1000, wet[:, pos] / 1000
        delivered, outbound, early, utility = schedule(
            b, w, rates, active, room, DEFER, details=True
        )
        delta = delivered - b
        charge, gross = b @ rates, delivered @ rates
        cost = delay_cost(delta)
        sent = outbound.sum(axis=1)
        if (
            early > 1e-9
            or np.any(sent[~active] > 1e-9)
            or np.any(cost > DEFER.window * DEFER.inconvenience * sent + 1e-9)
        ):
            raise ValueError("Invalid shift or disutility")
        np.testing.assert_allclose(
            (charge - gross - cost).sum(), utility, atol=1e-7, rtol=0
        )
        np.testing.assert_allclose(
            delivered.sum(0), day.delivered_kwh, atol=1e-7, rtol=0
        )
        dates.append(date)
        changes.append(delta)
        panels.append(
            (day.baseline_kwh.to_numpy(), hours.rt_usd_mwh.to_numpy()[pos] / 1000)
        )
        totals.append((charge, gross, cost, b.sum(1) * flat, sent))
    p, g, d, r, moved = np.asarray(totals).swapaxes(0, 1)
    for matrix, col in ((p, "no_shift"), (g, "gross"), (r, "ref"), (moved, "moved")):
        np.testing.assert_allclose(
            matrix.sum(axis=0), original.loc[ids, col], atol=1e-8, rtol=0
        )

    decisions, summaries, bills = [], [], []
    for a in ALLOWED:
        use, account = accounts(p, g, d, r, moved, a)
        decisions.append(use)
        for i, rule in enumerate(RULES):
            key = dict(policy=policy, allowance=a, rule=rule, month=month)
            fields = {col: x[i] for col, x in account.items()}
            acted = fields["shifted_kwh"] > 1e-8
            summaries.append(
                dict(
                    **key,
                    bills=len(ids),
                    with_shift=acted.sum(),
                    credited=(fields["credit_usd"] > 1e-8).sum(),
                    above_flat=(fields["net_usd"] > r.sum(0) + 1e-8).sum(),
                    worse_than_passive=(fields["net_gain_usd"] < -1e-8).sum(),
                    **{k: v.sum() for k, v in fields.items()},
                )
            )
            if len(ids) == 100:
                bills.append(
                    pd.DataFrame(
                        dict(
                            **key,
                            home=ids,
                            active=active,
                            reference_usd=r.sum(0),
                            passive_gross_usd=p.sum(0),
                            **fields,
                        )
                    )
                )
    actions = np.concatenate(decisions, axis=0)
    records = []
    for t, (date, change, (baseline, rt)) in enumerate(
        zip(dates, changes, panels, strict=True)
    ):
        use = actions[:, t].astype(float)
        delta = use @ change
        np.testing.assert_allclose(delta.sum(axis=1), 0, atol=1e-7, rtol=0)
        for key, kwh, cut, saving in zip(
            summaries,
            use @ moved[t],
            baseline.max() - (baseline + delta).max(axis=1),
            -delta @ rt,
            strict=True,
        ):
            records.append(
                dict(
                    policy=policy,
                    allowance=key["allowance"],
                    rule=key["rule"],
                    date=date,
                    shifted_kwh=kwh,
                    cut_kw=cut,
                    saving_usd=saving,
                )
            )
    return summaries, records, bills


def simulate(n):
    root = DEST / str(n)
    orders, market, ids, base, wet, fit, active = panel_inputs(n, root)
    cfg, _, room, *_ = fit
    rates = root / "rates"
    h = pd.read_parquet(rates / "hourly.parquet")
    b = (
        pd.read_parquet(rates / "bills.parquet")
        .set_index(["policy", "month", "home"])
        .sort_index()
    )
    prior = pd.read_csv(rates / "summary.csv", index_col="policy")
    caps = pd.read_csv(rates / "caps.csv").set_index(["policy", "allowance"])
    controls = h.loc[h.policy.eq("flat")].set_index("timestamp_utc")
    pd.testing.assert_index_equal(orders.index, controls.index)
    flat_cost = controls.cost_usd.sum()
    months, days, accounts_out = [], [], []
    for policy in POLICIES:
        posted = h.loc[h.policy.eq(policy)].set_index("timestamp_utc")
        pd.testing.assert_index_equal(orders.index, posted.index)
        for month, section in posted.groupby(
            posted.index.tz_convert(TZ).strftime("%Y-%m")
        ):
            m, t, acct = monthly(
                policy,
                month,
                section,
                b.loc[(policy, month)],
                ids,
                active,
                cfg["flat"],
                room,
                base,
                wet,
                market,
            )
            months.extend(m)
            days.extend(t)
            accounts_out.extend(acct)

    monthly_table = pd.DataFrame(months)
    daily_table = pd.DataFrame(days)
    keys = ["policy", "allowance", "rule"]
    k = len(POLICIES) * len(RULES) * len(ALLOWED)
    for table, time, count in ((monthly_table, "month", 6), (daily_table, "date", 184)):
        if len(table) != k * count or table.duplicated(keys + [time]).any():
            raise ValueError("Incomplete credit response ledger")
    score = monthly_table.drop(columns="month").groupby(keys).sum()
    results = daily_table.groupby(keys)
    np.testing.assert_allclose(
        score.shifted_kwh, results.shifted_kwh.sum(), rtol=0, atol=1e-7
    )
    score["average_cut_kw"] = results.cut_kw.mean()
    score["worse_days"] = results.cut_kw.apply(lambda x: (x < -1e-8).sum())
    score["saving_usd"] = results.saving_usd.sum()
    score["margin_usd"] = score.net_usd - (flat_cost - score.saving_usd)
    for key, row in score.iterrows():
        policy, a, rule = key
        if rule == "gross":
            for col in ("average_cut_kw", "worse_days", "saving_usd", "shifted_kwh"):
                np.testing.assert_allclose(
                    row[col], prior.loc[policy, col], rtol=0, atol=1e-7
                )
            for col, stored in (
                ("net_usd", "net_usd"),
                ("credit_usd", "rebate_usd"),
                ("credited", "credited"),
                ("above_flat", "paying_more"),
                ("margin_usd", "margin_usd"),
            ):
                np.testing.assert_allclose(
                    row[col], caps.loc[(policy, a), stored], rtol=0, atol=1e-7
                )
        if np.isinf(a):
            np.testing.assert_allclose(
                row, score.loc[(policy, a, "gross")], atol=1e-7, rtol=0
            )
        if (rule == "full_month" or np.isinf(a)) and row.worse_than_passive:
            raise ValueError("Zero-delay option was dominated")
    data = {
        "incentives.csv": score.reset_index(),
        "incentives_months.csv": monthly_table,
        "incentives_daily.parquet": daily_table,
    }
    if accounts_out:
        data["incentives_bills.parquet"] = pd.concat(accounts_out, ignore_index=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--homes", type=int, choices=SIZES, nargs="+", default=list(SIZES)
    )
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for n in args.homes:
            tables = simulate(n)
            for name, frame in tables.items():
                file = DEST / str(n) / "rates" / name
                if file.suffix == ".csv":
                    if args.write:
                        frame.to_csv(file, index=False)
                    saved = pd.read_csv(file)
                else:
                    if args.write:
                        frame.to_parquet(file, index=False, compression="zstd")
                    saved = pd.read_parquet(file)
                pd.testing.assert_frame_equal(frame, saved, rtol=0, atol=1e-7)
            print(
                f"Verified {n:,} homes, {len(tables['incentives.csv'])} cap/price/response cases and {len(tables['incentives_daily.parquet']):,} daily settlements.",
                flush=True,
            )


if __name__ == "__main__":
    main()
