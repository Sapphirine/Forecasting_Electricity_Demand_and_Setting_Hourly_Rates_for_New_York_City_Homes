"""Cross frozen 2012 orders and tariff signals on the first 250 models in 2018."""

import numpy as np
import pandas as pd

from . import pricing, simulate
from .inference import paired
from .ingest import TZ
from .retail_validation import alternate_rate

REFERENCES = ("spring_2012", "strip_2017")
PAIRS = ("HH", "WH", "HW", "WW")
EFFECTS = ("order", "response", "combined", "screen", "signal")


def calibrations(projection, history):
    """Refit all nine candidate intercepts using 60 days of 2012 demand."""
    hours = pd.date_range("2012-05-01", "2012-06-30", freq="h", tz=TZ, inclusive="left")
    demand = history.loc[hours].to_numpy().reshape(60, 24)
    risk = (demand / demand.mean(axis=1, keepdims=True) - 1).clip(-1, 1).ravel()
    centered = projection["centered_da_usd_kwh"]
    np.testing.assert_allclose(centered.reshape(60, 24).mean(axis=1), 0, atol=1e-12)
    for label, flat in zip(REFERENCES, (float(projection["flat_2012"]), alternate_rate())):
        bounds = (0.35 * flat, 2.25 * flat)
        intercepts = {
            (a, b): pricing.calibrate(a * centered + b * flat * risk, demand.ravel(), flat, *bounds)
            for a, b in pricing.CANDIDATES
        }
        yield label, dict(flat=flat, bounds=bounds, base=intercepts)


def post(orders, hour, weekend, da, params, active, config):
    """Only the morning orders, day-ahead prices and development inputs enter here."""
    slot = hour + 24 * int(weekend)
    baseline, flexible = params["shares"][slot].transpose(1, 2, 0)
    expected_rt = da + params["spread_usd_kwh"][hour]
    result = {}
    for pair in PAIRS:
        order, signal = (orders[arm] for arm in pair)
        result[pair] = pricing.choose_tariffs(
            order,
            da,
            expected_rt,
            baseline * signal,
            flexible * signal,
            active,
            params["room_kwh"],
            config,
            simulate.LAMBDA,
            estimate=signal,
        )["optimized"]
    return result


def simulate_days(predictions, params, active, config):
    days = predictions.index.tz_convert(TZ).tz_localize(None).normalize()
    room = params["room_kwh"]
    for day, part in predictions.groupby(days):
        hour = part.index.tz_convert(TZ).hour.to_numpy()
        da = part.da_usd_mwh.to_numpy() / 1000
        orders = dict(H=part.history.to_numpy(), W=part.weather.to_numpy())
        postings = post(orders, hour, day.dayofweek >= 5, da, params, active, config)
        # Every non-appliance kWh stays at its original hour and is common to all four arms.
        wet = params["wet_kwh"][:, predictions.index.get_indexer(part.index)]
        actual = part.actual.to_numpy()
        fixed = actual - wet.sum(axis=0)
        rt = part.rt_usd_mwh.to_numpy() / 1000
        if (fixed < 0).any():
            raise ValueError("Appliance use exceeds portfolio load")
        record = dict(
            day=day,
            da_usd_mwh=da * 1000,
            rt_usd_mwh=rt * 1000,
            actual_kwh=actual,
            wet_kwh=wet.sum(axis=0),
            qH=orders["H"],
            qW=orders["W"],
        )
        for pair, (price, alpha, beta, fallback) in postings.items():
            q = orders[pair[0]]
            # The reserved-capacity scheduler depends only on eligible energy.
            use, moved = pricing.schedule(wet, wet, price, active, room)
            np.testing.assert_allclose(use.sum(axis=1), wet.sum(axis=1), atol=1e-9, rtol=0)
            np.testing.assert_array_equal(use[~active], wet[~active])
            if np.any(use - wet + moved > room[:, None] + 1e-9) or np.any(
                moved > wet * pricing.STANDARD.eligible_share + 1e-9
            ):
                raise ValueError("Invalid household scheduling constraint")
            load = fixed + use.sum(axis=0)
            cost = pricing.settlement(q, load, da, rt)
            np.testing.assert_allclose(cost, rt * load + (da - rt) * q, atol=1e-9, rtol=0)
            for field, value in dict(
                rate=price,
                kwh=load,
                shift=moved.sum(axis=0),
                cost=cost,
                fallback=fallback,
                alpha=alpha,
                beta=beta,
            ).items():
                record[f"{pair}_{field}"] = value
        h = pd.DataFrame(record, index=part.index)
        h["order"] = (h.qW - h.qH) * (rt - da)
        h["response"] = (h.HH_kwh - h.WW_kwh) * rt
        h["combined"] = h.HH_cost - h.WW_cost
        h["screen"] = (h.HH_kwh - h.WH_kwh) * rt
        h["signal"] = (h.WH_kwh - h.WW_kwh) * rt
        np.testing.assert_allclose(h.order + h.response, h.combined, atol=1e-9, rtol=0)
        np.testing.assert_allclose(h.screen + h.signal, h.response, atol=1e-9, rtol=0)
        yield h


def totals(label, flat, active, hourly):
    for tag, group in (
        ("all", hourly),
        ("winter_spring", hourly[hourly.day.dt.month < 7]),
        ("summer_fall", hourly[hourly.day.dt.month >= 7]),
    ):
        yield dict(
            reference=label,
            flat_usd_kwh=flat,
            period=tag,
            start=str(group.day.min().date()),
            end=str(group.day.max().date()),
            days=group.day.nunique(),
            hours=len(group),
            models=len(active),
            participating=active.sum(),
            baseline_kwh=group.actual_kwh.sum(),
            eligible_kwh=group.wet_kwh.sum(),
            mae_H_kwh=(group.actual_kwh - group.qH).abs().mean(),
            mae_W_kwh=(group.actual_kwh - group.qW).abs().mean(),
            **{f"{k}_usd": group[k].sum() for k in EFFECTS},
            fallback_HH=group.loc[group.HH_fallback, "day"].nunique(),
            fallback_WW=group.loc[group.WW_fallback, "day"].nunique(),
            changed_hours=((group.HH_rate - group.WW_rate).abs() > 1e-10).sum(),
            moved_HH_kwh=group.HH_shift.sum(),
            moved_WW_kwh=group.WW_shift.sum(),
        )


def retail(predictions, ids, history, params, output=None):
    np.testing.assert_array_equal(params["ids"], ids)
    shares = params["shares"]
    np.testing.assert_allclose(shares[:, 0, :].sum(axis=1), 1, atol=1e-12, rtol=0)
    if (
        shares.shape != (48, 2, len(ids))
        or (shares < 0).any()
        or (shares[:, 1] > shares[:, 0]).any()
        or params["wet_kwh"].shape != (len(ids), len(predictions))
        or (params["wet_kwh"] < 0).any()
        or any(not np.isfinite(a).all() for a in params.values())
    ):
        raise ValueError("Invalid appliance projection")
    # Vulnerability affects only the separate rebate-aware scenario.
    active, _ = simulate.load_scenarios(ids, np.zeros(len(ids), bool))["standard"]
    summary, daily, intervals = [], [], []
    for label, config in calibrations(params, history):
        hours = pd.concat(simulate_days(predictions, params, active, config))
        if output:
            hours.to_parquet(output / f"{label}_hours.parquet", compression="zstd")
        grouped = hours.groupby("day")[list(EFFECTS)].sum()
        summary.extend(totals(label, config["flat"], active, hours))
        daily.append(
            grouped.reset_index().assign(reference=label, day=grouped.index.strftime("%Y-%m-%d"))
        )
        bounds = paired(grouped, label)
        for source, name in (("mean", "total"), ("lo", "total_lo"), ("hi", "total_hi")):
            bounds[name + "_usd"] = bounds[source] * bounds.days
        intervals.append(bounds)
    np.testing.assert_array_equal(daily[0].order, daily[1].order)
    return dict(
        retail_summary=pd.DataFrame(summary),
        retail_daily=pd.concat(daily, ignore_index=True),
        retail_intervals=pd.concat(intervals, ignore_index=True),
    )
