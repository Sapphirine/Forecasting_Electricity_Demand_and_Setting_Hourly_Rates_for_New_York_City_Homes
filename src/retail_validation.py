"""Cross morning orders with afternoon tariffs, then stress the price and response rules.

All wholesale prices at the settlement boundary are converted to USD/kWh exactly
once. Control arms never condition the purchase on the later tariff or on realized
delivery. The LP stress changes delivery only, holding the selected tariff fixed.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import pricing as pr
from . import simulate as sim
from .inference import paired
from .market_clock import OUT, ROOT, TZ
from .transport import transport

ORDERS = {"H": "no_weather_kwh", "W": "weather_kwh", "P": "past", "F": "issued"}
DELAY = pr.Behavior(delay_only=True)


def alternate_rate():
    """A prior-season stress, not a synthetic forward curve or a city retail price."""
    p = pd.read_parquet(ROOT / "data/multizone_nyiso/nyiso_11zone_hourly.parquet",
                        columns=["timestamp_utc", "da_nyc", "da_file_available_utc"])
    d = p.timestamp_utc.dt.tz_convert(TZ)
    old = p[(d.dt.year == 2017) & (d.dt.month >= 7)]
    if len(old) != 4417 or not (old.da_file_available_utc < pd.Timestamp("2018-01-01", tz=TZ)).all():
        raise ValueError("Expected previous July-December strip before 2018")
    return 1.2 * old.da_nyc.astype(float).mean() / 1000


def choices(orders, hours, da, day_type, fit, active, risk="absolute", behavior=pr.STANDARD):
    """No realized household, real-time or zone-load argument crosses this boundary."""
    cfg, shares, room, spreads, _, _ = fit
    slot = 24 * int(day_type) + hours
    b, f = (np.column_stack([shares[k][j] for k in slot]) for j in range(2))
    point = orders["W"]
    for k in ("flat", "tou", "wholesale"):
        raw = {"flat": np.full_like(point, cfg["flat"]),
               "tou": cfg["tou_base"] + .55 * cfg["flat"] * ((hours >= 16) & (hours < 21)),
               "wholesale": cfg["wholesale_base"] + da - da.mean()}[k]
        yield k, "W", "W", np.clip(raw, *cfg["bounds"]), False, 0., 0.
    pairs = ("HH", "HW", "WH", "WW", "PP", "PF", "FP", "FF") if risk == "absolute" else ("HH", "WW")
    for a, t in pairs:
        q, estimate = orders[a], orders[t]
        candidate = pr.choose_tariffs(q, da, da + spreads[hours], b * estimate, f * estimate,
                                      active, room, cfg, sim.LAMBDA, estimate=estimate,
                                      screen=risk, behavior=behavior)
        for mode, (price, alpha, beta, fallback) in candidate.items():
            if mode == "no_peak" and a + t != "WW":
                continue
            yield (a + t if mode == "optimized" else mode), a, t, price, fallback, alpha, beta


def simulate(output):
    base, flex, ctx, original, labels, local = sim.read_inputs(ROOT)
    clocks = pd.read_parquet(output / "market_hours.parquet")
    predictions = pd.read_parquet(output / "orders.parquet")
    pd.testing.assert_index_equal(clocks.index, ctx.index)
    pd.testing.assert_index_equal(predictions.index, original.index)
    first = predictions.decision_utc.min()
    history = local < pd.Timestamp("2018-06-30", tz=TZ)
    if not (clocks.rt_release[history] < first).all():
        raise ValueError("Historical spread not available at first issue")
    fits = {"standard": sim.fit_pricing(base, flex, ctx, local),
            "prior": sim.fit_pricing(base, flex, ctx, local, flat_override=alternate_rate())}
    active, _ = sim.load_scenarios(base.columns, fits["standard"][-1])["standard"]
    volumes = defaultdict(lambda: np.zeros((4, len(labels))))
    ledger, parity = [], []
    for day, frame in predictions.groupby(predictions.index.tz_convert(TZ).tz_localize(None).normalize()):
        ix = frame.index
        dates = clocks.loc[ix]
        if (not dates.decision.eq(frame.decision_utc).all() or not (dates.post < ix[0]).all()
                or not (dates.da_release < dates.post).all() or not (dates.rt_release > dates.post).all()):
            raise ValueError(f"Order or posting clock on {day}")
        orders = {k: frame[v].to_numpy() for k, v in ORDERS.items()}
        prices = ctx.loc[ix]
        da = prices.da_usd_mwh.to_numpy() / 1000
        hour = ix.tz_convert(TZ).hour.to_numpy()
        # Fix all posts before reading realized quantities and RT prices for this day.
        posts = []
        for screen in ("absolute", "relative", "loss_limit", "none", "prior", "delay_design"):
            fit = fits["prior" if screen == "prior" else "standard"]
            rule = {"prior": "absolute", "delay_design": "absolute"}.get(screen, screen)
            behavior = DELAY if screen == "delay_design" else pr.STANDARD
            for key, purchase, estimate, rate, fallback, a, b in choices(
                    orders, hour, da, day.dayofweek >= 5, fit, active, rule, behavior):
                if screen != "absolute" and key not in ("HH", "WW", "no_peak") and not (
                        screen == "prior" and key == "flat"):
                    continue
                policy = key if screen == "absolute" else screen + "_" + key
                posts.append((policy, purchase, estimate, rate, fallback, a, b, fit, behavior, False))
                if screen == "absolute" and key in ("tou", "WW", "wholesale"):
                    posts.append(("pooled_" + key, purchase, estimate, rate, fallback, a, b, fit, behavior, True))
                    for prefix in ("delay_", "reserved_delay_"):
                        posts.append((prefix + key, purchase, estimate, rate, fallback, a, b, fit, DELAY, False))
        truth = base.loc[ix].to_numpy(dtype=float).T
        possible = flex.loc[ix].to_numpy(dtype=float).T
        rt = prices.rt_usd_mwh.to_numpy() / 1000
        for key, purchase, estimate, rate, fallback, a, b, fit, behavior, pooled in posts:
            cfg, _, room, _, _, _ = fit
            q = orders[purchase]
            args = (truth, possible, rate, active, room, behavior)
            if pooled:
                use, moved, early, benefit = transport(*args)
            else:
                use, moved, early, benefit = pr.schedule(*args, details=True, reserve_both=key.startswith("reserved_delay_"))
            if key in ("WW", "tou", "wholesale"):
                lp_use, lp_sent, lp_early, optimal = transport(*args, pooled=False)
                np.testing.assert_allclose(benefit, optimal, rtol=0., atol=1e-7)
                parity.append(dict(date=day, policy=key, homes=len(labels), objective_gap=benefit-optimal,
                                   max_schedule_gap_kwh=abs(lp_use-use).max(), early_gap=early-lp_early,
                                   shifted_gap=moved.sum()-lp_sent.sum()))
            np.testing.assert_allclose(use.sum(axis=1), truth.sum(axis=1), atol=1e-8, rtol=0.)
            np.testing.assert_allclose(use[~active], truth[~active], atol=1e-9, rtol=0.)
            if (np.any(use - truth + moved > room[:, None] + 1e-8) or
                    np.any(moved > possible * behavior.eligible_share * active[:, None] + 1e-8)
                    or (behavior.delay_only and early != 0)):
                raise ValueError("Unphysical appliance response")
            baseline, load = truth.sum(axis=0), use.sum(axis=0)
            da_cost, rt_cost = q * da, (load - q) * rt
            ref = truth.sum(axis=1) * cfg["flat"]
            volumes[key, day.strftime("%Y-%m")] += np.vstack((use @ rate, ref, moved.sum(axis=1),
                                                              truth.sum(axis=1)))
            ledger.append(pd.DataFrame(dict(timestamp_utc=ix, date=day, policy=key, order=purchase,
                signal=estimate, q_kwh=q, forecast_kwh=orders[estimate], baseline_kwh=baseline,
                load_kwh=load, da_usd_mwh=da*1000, rt_usd_mwh=rt*1000, rate_usd_kwh=rate,
                settlement_usd=da_cost+rt_cost, gross_usd=use.T.sum(axis=1)*rate,
                shifted_kwh=moved.sum(axis=0), early_daily_kwh=early, fallback=fallback,
                alpha=a, beta=b, flat_usd_kwh=cfg["flat"])))
    bills = []
    for (name, month), (gross, reference, shifted, energy) in volumes.items():
        net, rebate = pr.protected_bill(gross, reference, .02)
        bills.append(pd.DataFrame(dict(policy=name, month=month, household_id=base.columns, group=labels,
            gross_usd=gross, flat_usd=reference, rebate_usd=rebate, net_usd=net, energy_kwh=energy,
            shifted_kwh=shifted, net_change_pct=sim.bill_change(net, reference))))
    return pd.concat(ledger, ignore_index=True), pd.concat(bills, ignore_index=True), pd.DataFrame(parity)


def summarize(h, bills, clocks):
    nyca, zone = clocks.nyca_mw.idxmax(), clocks.zone_j_mw.idxmax()
    gaps = h.baseline_kwh - h.load_kwh
    h = h.assign(nyca_cut=gaps.where(h.timestamp_utc == nyca, 0),
                 zone_cut=gaps.where(h.timestamp_utc == zone, 0))
    days = h.groupby(["date", "policy"]).agg(
        cost_usd=("settlement_usd", "sum"), flat_load_kw=("baseline_kwh", "max"),
        peak_kw=("load_kwh", "max"), shifted_kwh=("shifted_kwh", "sum"), early_kwh=("early_daily_kwh", "first"),
        fallback=("fallback", "first"), gross_usd=("gross_usd", "sum"),
        nyca_kw=("nyca_cut", "sum"), zone_j_kw=("zone_cut", "sum"), rate=("flat_usd_kwh", "first")).reset_index()
    days["peak_cut_kw"] = days.flat_load_kw - days.peak_kw
    x = bills.groupby(["policy", "month"])[["flat_usd", "gross_usd", "net_usd", "rebate_usd"]].sum()
    x["cost_usd"] = days.groupby(["policy", days.date.dt.strftime("%Y-%m")]).cost_usd.sum()
    x["margin_usd"] = x.net_usd - x.cost_usd
    x["ceiling_margin_usd"] = 1.02 * x.flat_usd - x.cost_usd
    summary = days.groupby("policy").agg(
        fallback_days=("fallback", "sum"), flat_rate=("rate", "first"),
        avg_peak_cut_kw=("peak_cut_kw", "mean"), peak_kw=("peak_kw", "max"),
        worse_peak_days=("peak_cut_kw", lambda a: int((a < -1e-8).sum())),
        nyca_cut_kw=("nyca_kw", "sum"), zone_j_cut_kw=("zone_j_kw", "sum"),
        shifted_kwh=("shifted_kwh", "sum"), early_kwh=("early_kwh", "sum"))
    summary = summary.join(x.groupby("policy").sum())
    summary["loss_months"] = (x.margin_usd < 0).groupby("policy").sum()
    summary["rebated_months"] = bills.rebate_usd.gt(1e-8).groupby(bills.policy).sum()
    summary["saving_vs_weather_flat_usd"] = summary.loc["flat", "cost_usd"] - summary.cost_usd
    return days, x, summary


def contrasts(days):
    cost = days.pivot(index="date", columns="policy", values="cost_usd")
    peak = days.pivot(index="date", columns="policy", values="peak_kw")
    deltas = {}
    for a, b in (("H", "W"), ("P", "F")):
        m, n, p, q = (cost[k] for k in (a+a, b+a, a+b, b+b))
        for key, diff in {"purchase_first": m-n, "rate_second": n-q,
                          "rate_first": m-p, "purchase_second": p-q,
                          "interaction": m-n-p+q, "combined": m-q}.items():
            deltas[a+b+"_"+key] = diff
    grid = {}
    for key in ["WW", "no_peak", "tou", "wholesale", "relative_WW", "loss_limit_WW", "none_WW",
                "delay_WW", "reserved_delay_WW", "pooled_WW", "pooled_tou", "pooled_wholesale"]:
        grid[key+"_peak_cut_kw"] = peak.flat - peak[key]
        grid[key+"_saving_usd"] = cost.flat - cost[key]
    grid["penalty_cut_kw"] = peak.no_peak - peak.WW
    grid["penalty_cost_usd"] = cost.WW - cost.no_peak
    return pd.concat([paired(pd.DataFrame(deltas), "crossed"), paired(pd.DataFrame(grid), "response")])


def rounding(out):
    orders = pd.read_parquet(out / "orders.parquet")
    p = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index("timestamp_utc").loc[orders.index]
    spread = (p.rt_usd_mwh - p.da_usd_mwh).to_numpy()
    rows = []
    for a, b in (("H", "W"), ("P", "F")):
        old, new = (orders[ORDERS[k]].to_numpy() / 1000 for k in (a, b))
        for u in np.arange(1000)/1000:
            switches = np.floor(u+new+.5) - np.floor(u+old+.5)
            rows.append(dict(pair=a+b, other_book_fraction_mw=u, switched_hours=np.count_nonzero(switches),
                             saving_usd=switches @ spread, fractional_saving_usd=(new-old) @ spread,
                             expected_switches=abs(new-old).sum(), max_order_mw=max(old.max(), new.max())))
    return pd.DataFrame(rows)


def run(output):
    h, bills, parity = simulate(output)
    days, months, summary = summarize(h, bills, pd.read_parquet(output / "market_hours.parquet"))
    original = pd.read_csv(ROOT / "outputs/policy/summary.csv").query("response=='standard' and allowance==0.02")
    for arm, key, policy in [("weather", "WW", "optimized"), ("no_weather", "HH", "optimized"),
                             ("weather", "tou", "tou"), ("weather", "wholesale", "wholesale"),
                             ("weather", "no_peak", "no_peak"), ("weather", "flat", "flat")]:
        prior = original[(original.forecast == arm) & (original.policy == policy)].iloc[0]
        for col in ("cost_usd", "margin_usd", "rebate_usd", "fallback_days", "shifted_kwh"):
            np.testing.assert_allclose(summary.loc[key, col], prior[col], atol=1e-7, rtol=0.)
    h.to_parquet(output/"retail_hourly.parquet", compression="zstd", index=False)
    bills.to_parquet(output/"retail_bills.parquet", compression="zstd", index=False)
    parity.to_csv(output/"lp_parity.csv", index=False)
    days.to_csv(output/"retail_daily.csv", index=False)
    months.to_csv(output/"retail_monthly.csv")
    summary.to_csv(output/"retail_summary.csv")
    contrasts(days).to_csv(output/"retail_intervals.csv", index=False)
    rounding(output).to_csv(output/"retail_rounding.csv", index=False)
    print(summary[["cost_usd", "margin_usd", "avg_peak_cut_kw", "nyca_cut_kw", "zone_j_cut_kw", "fallback_days"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
