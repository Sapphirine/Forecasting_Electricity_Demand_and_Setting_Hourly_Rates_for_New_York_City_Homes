"""Explore pre-clearing purchases, indexed bill protection and bounded household pre-cooling."""

import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .domain_inputs import (
    COOL_PATH,
    ROOT,
    TZ,
    WEATHER,
    cooling_forecast,
    extract_cooling,
    historical_price_paths,
    historical_prices,
    pre_cool,
)
from .pricing import (
    CANDIDATES,
    calibrate,
    choose_tariffs,
    protected_bill,
    schedule,
    settlement,
)
from .simulate import LAMBDA, fit_pricing, load_scenarios, read_inputs
from .tariff_contest import posted

OUT = ROOT / "outputs/domain_sensitivities"
CAP = 0.02
HVAC = {"hvac_05": 0.05, "hvac_10": 0.10, "hvac_15": 0.15}


def calibration_inputs(base, context, local):
    # Reuse the baseline May 1–June 29 calibration sample for all original policy intercepts.
    mask = (local >= pd.Timestamp("2018-05-01", tz=TZ)) & (
        local < pd.Timestamp("2018-06-30", tz=TZ)
    )
    load = base[mask]
    dates = local[mask].date
    da = context.da_usd_mwh[mask] / 1000
    centered = da - da.groupby(dates).transform("mean")
    risk = (load / load.groupby(dates).transform("mean") - 1).clip(-1, 1)
    return load.to_numpy(), centered.to_numpy(), risk.to_numpy()


def index_settings(flat, history):
    demand, da, risk = history
    bounds = (0.35 * flat, 2.25 * flat)
    intercepts = {
        (a, b): calibrate(a * da + b * flat * risk, demand, flat, *bounds)
        for a, b in CANDIDATES
    }
    return {"flat": flat, "bounds": bounds, "base": intercepts}


def record(
    day,
    name,
    series,
    homes,
    reference,
    fixed_ref,
    q,
    da,
    rt,
    moved,
    flat,
    rate,
    fallback=None,
    early=None,
    planned=None,
    useful=None,
):
    t = series.index
    n = len(t)
    zeros = np.zeros(n)
    delivered = homes.sum(axis=0)
    cost = settlement(q, delivered, da, rt)
    hourly = pd.DataFrame(
        {
            "date": day,
            "timestamp_utc": t,
            "scenario": name,
            "reference_rate_usd_kwh": flat,
            "retail_rate_usd_kwh": rate,
            "purchase_kwh": q,
            "delivered_kwh": delivered,
            "da_usd_kwh": da,
            "rt_usd_kwh": rt,
            "cost_usd": cost,
            "baseline_kwh": series,
            "wet_shift_kwh": moved.sum(axis=0),
            "early_cooling_kwh": early.sum(axis=0) if early is not None else zeros,
            "planned_displacement_kwh": planned.sum(axis=0)
            if planned is not None
            else zeros,
            "actual_displacement_kwh": useful.sum(axis=0)
            if useful is not None
            else zeros,
            "screen_fallback": fallback,
        }
    ).reset_index(drop=True)
    bills = pd.DataFrame(
        {
            "month": str(day)[:7],
            "scenario": name,
            "household_id": reference.index,
            "gross_usd": homes @ rate,
            "reference_usd": reference.values,
            "fixed_reference_usd": fixed_ref.values,
        }
    )
    return hourly, bills


def summarize(h, bills):
    daily = (
        h.assign(error_kwh=(h.purchase_kwh - h.delivered_kwh).abs())
        .groupby(["scenario", "date"])
        .agg(
            hours=("timestamp_utc", "size"),
            load_kwh=("delivered_kwh", "sum"),
            peak_kw=("delivered_kwh", "max"),
            cost_usd=("cost_usd", "sum"),
            sum_absolute_error=("error_kwh", "sum"),
            wet_shift_kwh=("wet_shift_kwh", "sum"),
            early_kwh=("early_cooling_kwh", "sum"),
            planned_kwh=("planned_displacement_kwh", "sum"),
            displaced_kwh=("actual_displacement_kwh", "sum"),
            fallback=("screen_fallback", "max"),
        )
        .reset_index()
    )
    rows = []
    monthly = []
    for name, ds in daily.groupby("scenario"):
        hs, customers = h[h.scenario == name], bills[bills.scenario == name]
        local = hs.timestamp_utc.dt.tz_convert(TZ)
        window = (
            (local.dt.month <= 9)
            & (local.dt.dayofweek < 5)
            & local.dt.hour.between(12, 19)
        )
        monthly_cost = ds.groupby(ds.date.str[:7]).cost_usd.sum()
        net = customers.groupby("month").net_usd.sum()
        cash = customers.groupby("month").agg(
            net_receipts_usd=("net_usd", "sum"),
            rebates_usd=("rebate_usd", "sum"),
            net_with_fixed_cap_usd=("net_with_fixed_cap_usd", "sum"),
        )
        cash["cost_usd"] = monthly_cost
        cash["margin_usd"] = cash.net_receipts_usd - cash.cost_usd
        cash["fixed_cap_margin_usd"] = cash.net_with_fixed_cap_usd - cash.cost_usd
        cash["fallback_days"] = ds.groupby(ds.date.str[:7]).fallback.sum(min_count=1)
        monthly.append(cash.assign(scenario=name).reset_index())
        shifted = ds.displaced_kwh.sum()
        rows.append(
            dict(
                scenario=name,
                hours=ds.hours.sum(),
                days=len(ds),
                peak_kw=ds.peak_kw.max(),
                mean_daily_peak_kw=ds.peak_kw.mean(),
                summer_window_kw=hs.loc[window, "delivered_kwh"].mean(),
                cost_usd=monthly_cost.sum(),
                receipts_usd=net.sum(),
                margin_usd=(net - monthly_cost).sum(),
                rebate_usd=customers.rebate_usd.sum(),
                native_reference_usd=customers.reference_usd.sum(),
                fixed_cap_margin_usd=customers.net_with_fixed_cap_usd.sum()
                - monthly_cost.sum(),
                months_with_deficit=int((net < monthly_cost).sum()),
                above_fixed_cap=int(
                    (
                        customers.net_usd > 1.02 * customers.fixed_reference_usd + 1e-7
                    ).sum()
                ),
                max_bill_change_vs_fixed_pct=100
                * (customers.net_usd / customers.fixed_reference_usd - 1).max(),
                base_min_cents=100 * hs.reference_rate_usd_kwh.min(),
                base_max_cents=100 * hs.reference_rate_usd_kwh.max(),
                purchase_mae_kwh=ds.sum_absolute_error.sum() / ds.hours.sum(),
                fallback_days=ds.fallback.sum()
                if ds.fallback.notna().any()
                else np.nan,
                wet_shift_kwh=ds.wet_shift_kwh.sum(),
                early_kwh=ds.early_kwh.sum(),
                displaced_kwh=shifted,
                thermal_loss_kwh=ds.early_kwh.sum() - ds.planned_kwh.sum(),
                unused_cooling_kwh=ds.planned_kwh.sum() - shifted,
                extra_energy_kwh=ds.early_kwh.sum() - shifted,
            )
        )
    return (
        daily,
        pd.DataFrame(rows).set_index("scenario"),
        pd.concat(monthly, ignore_index=True),
    )


def contrasts(daily):
    # Same dates in each draw. Seven-day circular blocks preserve within-week dependence.
    names = [
        ("indexed_flat", "fixed_flat"),
        ("indexed_peak", "fixed_peak"),
        ("indexed_peak", "indexed_flat"),
        ("aware_buy", "selected_point"),
        ("path_buy", "selected_point"),
        *((key, "selected_point") for key in HVAC),
    ]
    rows = []
    for new, old in names:
        a, b = (
            daily.query("scenario == @s").set_index("date").sort_index()
            for s in (new, old)
        )
        pd.testing.assert_index_equal(a.index, b.index)
        rng = np.random.default_rng(6893)
        n = len(a)
        starts = rng.integers(0, n, (4000, (n + 6) // 7))
        ix = ((starts[:, :, None] + np.arange(7)) % n).reshape(4000, -1)[:, :n]
        for label, delta in (
            ("daily_saving_usd", b.cost_usd - a.cost_usd),
            ("daily_peak_reduction_kw", b.peak_kw - a.peak_kw),
            ("extra_energy_kwh", a.load_kwh - b.load_kwh),
        ):
            lo, hi = np.quantile(delta.to_numpy()[ix].mean(axis=1), [0.025, 0.975])
            rows.append(
                dict(
                    candidate=new,
                    reference=old,
                    metric=label,
                    mean=delta.mean(),
                    lower95=lo,
                    upper95=hi,
                )
            )
    return pd.DataFrame(rows)


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    base, flex, ctx, incumbent, _, local = read_inputs(ROOT)
    fixed, means, room, spreads, _, vulnerable = fit_pricing(base, flex, ctx, local)
    participants, _ = load_scenarios(base.columns, vulnerable)["standard"]
    calibration = calibration_inputs(base.sum(axis=1), ctx, local)
    cool = pd.read_parquet(COOL_PATH)
    cool.columns = cool.columns.astype(int)
    cool = cool.loc[base.index, base.columns]
    weather = pd.read_parquet(WEATHER).set_index("timestamp_utc")
    portfolio_base = base.sum(axis=1)
    cooling_cap = (
        0.2 * cool[local < pd.Timestamp("2018-06-30", tz=TZ)].quantile(0.99).to_numpy()
    )
    selected = (
        pd.read_parquet(ROOT / "outputs/residential_contest/predictions.parquet")
        .query("study=='primary100' and stage=='test'")
        .set_index("timestamp_utc")
        .sort_index()
    )
    selected_rule = json.loads(
        (ROOT / "outputs/tariff_contest/choice.json").read_text()
    )["selected"]
    day_hours = []
    day_bills = []
    traces = []
    for day, preds in selected.groupby(selected.index.tz_convert(TZ).date):
        times = preds.index
        clock = times.tz_convert(TZ)
        hist_price, index_flat, hist_end = historical_prices(ctx, portfolio_base, times)
        decision = preds.decision_utc.iloc[0]
        if (
            not (hist_end <= decision < times[0])
            or not (preds.fit_last_label_end_utc <= decision).all()
        ):
            raise ValueError("Ineligible information at the purchase deadline")
        flat = fixed["flat"]
        house_base = base.loc[times]
        base_values = house_base.values.T
        eligible = flex.loc[times].values.T
        aggregate = house_base.sum(axis=1)
        source_total = house_base.sum(axis=0)
        da, rt = ctx.loc[times, ["da_usd_mwh", "rt_usd_mwh"]].to_numpy().T / 1000
        original = incumbent.loc[times, "weather_kwh"].to_numpy()
        q = preds.selected_kwh.to_numpy()
        slots = (clock[0].dayofweek >= 5) * 24 + clock.hour
        base_share, flex_share = (
            np.column_stack([means[k][j] for k in slots]) for j in (0, 1)
        )
        projected = base_share * q
        projected_flex = flex_share * q
        estimated = posted(
            selected_rule,
            q,
            hist_price,
            flat,
            projected,
            projected_flex,
            participants,
            room,
        )
        projected_load, _ = schedule(
            projected, projected_flex, estimated, participants, room
        )
        aware = projected_load.sum(axis=0)
        np.testing.assert_allclose(q.sum(), aware.sum(), atol=1e-8)
        # Averaging responses to historical price paths preserves nonlinear scheduling incentives.
        path_quantities = []
        for price_path in historical_price_paths(ctx, times, hist_price):
            path_rate = posted(
                selected_rule,
                q,
                price_path,
                flat,
                projected,
                projected_flex,
                participants,
                room,
            )
            path_load, _ = schedule(
                projected, projected_flex, path_rate, participants, room
            )
            path_quantities.append(path_load.sum(axis=0))
        path_buy = np.mean(path_quantities, axis=0)
        rate = posted(
            selected_rule, q, da, flat, projected, projected_flex, participants, room
        )
        delivered, shift = schedule(base_values, eligible, rate, participants, room)
        traces.append(
            pd.DataFrame(
                dict(
                    timestamp_utc=times,
                    decision_utc=decision,
                    history_end_utc=hist_end,
                    forecast_fit_last_utc=preds.fit_last_label_end_utc.array,
                    forecast_weather_available_utc=weather.loc[
                        times, "assumed_available_utc"
                    ].to_numpy(),
                    expected_da_usd_kwh=hist_price,
                    expected_rate_usd_kwh=estimated,
                    posted_rate_usd_kwh=rate,
                    baseline_purchase_kwh=q,
                    aware_purchase_kwh=aware,
                    path_purchase_kwh=path_buy,
                )
            )
        )

        def emit(name, homes, buy, moved, reference_rate, prices, **kw):
            a, b = record(
                str(day),
                name,
                aggregate,
                homes,
                source_total * reference_rate,
                source_total * flat,
                buy,
                da,
                rt,
                moved,
                reference_rate,
                prices,
                **kw,
            )
            day_hours.append(a)
            day_bills.append(b)

        emit("selected_point", delivered, q, shift, flat, rate)
        emit("aware_buy", delivered, aware, shift, flat, rate)
        emit("path_buy", delivered, path_buy, shift, flat, rate)
        for label, settings in [
            ("fixed", fixed),
            ("indexed", index_settings(index_flat, calibration)),
        ]:
            base_rate = settings["flat"]
            emit(
                label + "_flat",
                base_values,
                original,
                np.zeros_like(base_values),
                base_rate,
                np.full(len(times), base_rate),
            )
            prices, _, _, fallback = choose_tariffs(
                original,
                da,
                da + spreads[clock.hour],
                base_share * original,
                flex_share * original,
                participants,
                room,
                settings,
                LAMBDA,
            )["optimized"]
            peak_load, peak_shift = schedule(
                base_values, eligible, prices, participants, room
            )
            emit(
                label + "_peak",
                peak_load,
                original,
                peak_shift,
                base_rate,
                prices,
                fallback=fallback,
            )
        estimate = cooling_forecast(cool, weather, times)
        actual = cool.loc[times].values.T
        for label, share in HVAC.items():
            early, planned, useful = pre_cool(
                estimate, actual, rate, share, participants, cooling_cap
            )
            if (early > cooling_cap[:, None] + 1e-8).any() or (
                (early + useful)[~participants] > 0
            ).any():
                raise ValueError("HVAC participant or input-cap violation")
            if (useful > share * actual + 1e-10).any() or (
                planned > estimate * share + 1e-10
            ).any():
                raise ValueError("HVAC thermal displacement limit exceeded")
            homes = delivered + early - useful
            if homes.min() < -1e-8:
                raise ValueError("Negative delivered household demand")
            emit(
                label,
                homes,
                q,
                shift,
                flat,
                rate,
                early=early,
                planned=planned,
                useful=useful,
            )
    h = pd.concat(day_hours, ignore_index=True)
    bills = (
        pd.concat(day_bills, ignore_index=True)
        .groupby(["scenario", "month", "household_id"])
        .sum()
        .reset_index()
    )
    bills["net_usd"], bills["rebate_usd"] = protected_bill(
        bills.gross_usd, bills.reference_usd, CAP
    )
    bills["net_with_fixed_cap_usd"], _ = protected_bill(
        bills.gross_usd, bills.fixed_reference_usd, CAP
    )
    daily, summary, monthly = summarize(h, bills)
    h.to_parquet(OUT / "hourly.parquet", index=False, compression="zstd")
    bills.to_parquet(OUT / "bills.parquet", index=False, compression="zstd")
    pd.concat(traces, ignore_index=True).to_parquet(
        OUT / "purchase_inputs.parquet", index=False, compression="zstd"
    )
    daily.to_csv(OUT / "daily.csv", index=False)
    summary.to_csv(OUT / "summary.csv")
    monthly.to_csv(OUT / "monthly_finance.csv", index=False)
    contrasts(daily).to_csv(OUT / "contrasts.csv", index=False)
    print(
        summary[
            [
                "cost_usd",
                "margin_usd",
                "peak_kw",
                "mean_daily_peak_kw",
                "fallback_days",
                "extra_energy_kwh",
            ]
        ].round(3)
    )
    check()


def check():
    from .domain_verification import verify

    verify(OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the published experiments without retraining",
    )
    parser.add_argument(
        "--from-raw",
        action="store_true",
        help="refresh the compact cooling input from the existing ResStock cache",
    )
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.from_raw:
            extract_cooling()
        if args.check:
            check()
        else:
            run()
