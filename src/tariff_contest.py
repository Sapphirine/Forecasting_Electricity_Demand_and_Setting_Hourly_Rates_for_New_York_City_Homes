"""Validate preposted peak signals under the project's monthly household guarantee."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .forecast import model, features, TRAIN_END, VALID, REFIT_END
from .pricing import schedule, settlement, protected_bill, risk_signal
from .simulate import read_inputs, load_scenarios, fit_pricing, TZ, LAMBDA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/tariff_contest"
# (risk form, multiplier, wholesale pass-through), fixed before the holdout calculation
RULES = {
    "flat": ("flat", 0.0, 0.0),
    "top3_half": ("top", 0.5, 0.0),
    "top3_full": ("top", 1.0, 0.0),
    "risk1": ("risk", 1.0, 0.0),
    "risk2": ("risk", 2.0, 0.0),
    "risk1_price": ("risk", 1.0, 0.5),
    "risk2_price": ("risk", 2.0, 0.5),
}


def stats_for_period(base, eligible, local, last):
    mask = local < last
    mean_base = (
        base.iloc[mask]
        .groupby([(local[mask].weekday >= 5).astype(int), local[mask].hour])
        .mean()
    )
    mean_flex = (
        eligible.iloc[mask]
        .groupby([(local[mask].weekday >= 5).astype(int), local[mask].hour])
        .mean()
    )
    shares = mean_base.div(mean_base.sum(axis=1), axis=0)
    flex_share = mean_flex.div(mean_base.sum(axis=1), axis=0)
    room = np.maximum(0.05, 3 * eligible.iloc[mask].mean().to_numpy())
    return shares, flex_share, room


def posted(rule, q, da, flat, base_est, flex_est, participants, room):
    kind, risk_w, wholesale_w = RULES[rule]
    if kind == "flat":
        return np.full(len(q), flat)
    risk = risk_signal(q)
    if kind == "top":
        risk = np.zeros(len(q))
        risk[np.argsort(-q, kind="stable")[:3]] = 1
    off = flat * risk_w * risk + wholesale_w * (da - da.mean())
    low, high = 0.35 * flat, 2.25 * flat
    baseline = base_est.sum(axis=1) * flat
    target = baseline.sum()
    # A common intercept normally leaves marginal scheduling incentives unchanged.
    # Re-evaluate response after clipping at each iteration.
    a, b = low - off.max(), high - off.min()
    for _ in range(15):
        intercept = (a + b) / 2
        rates = np.clip(intercept + off, low, high)
        response, _ = schedule(base_est, flex_est, rates, participants, room)
        receipts = protected_bill(response @ rates, baseline, 0.02)[0].sum()
        if receipts < target:
            a = intercept
        else:
            b = intercept
    return np.clip((a + b) / 2 + off, low, high)


def evaluate(
    period, forecasts, base, flex, context, participants, cut, flat, rules, arm
):
    clock = forecasts.index.tz_convert(TZ)
    shares, flex_shares, room = stats_for_period(
        base, flex, base.index.tz_convert(TZ), cut
    )
    daily = []
    bills = []
    hourly = []
    for date, series in forecasts.groupby(clock.date):
        idx = series.index
        q = series.to_numpy()
        civil = idx.tz_convert(TZ)
        keys = pd.MultiIndex.from_arrays([(civil.weekday >= 5).astype(int), civil.hour])
        est = shares.loc[keys].values.T * q
        est_flex = flex_shares.loc[keys].values.T * q
        realized = base.loc[idx].values.T
        eligible = flex.loc[idx].values.T
        da = context.loc[idx, "da_usd_mwh"].values / 1000
        rt = context.loc[idx, "rt_usd_mwh"].values / 1000
        for name in rules:
            prices = posted(name, q, da, flat, est, est_flex, participants, room)
            moved, shift = schedule(realized, eligible, prices, participants, room)
            load = moved.sum(axis=0)
            np.testing.assert_allclose(
                moved.sum(axis=1), realized.sum(axis=1), atol=1e-9
            )
            cost = settlement(q, load, da, rt)
            tags = dict(period=period, arm=arm, rule=name)
            bills.append(
                pd.DataFrame(
                    dict(
                        household_id=base.columns,
                        month=date.strftime("%Y-%m"),
                        gross=moved @ prices,
                        reference=realized.sum(axis=1) * flat,
                        **tags,
                    )
                )
            )
            daily.append(
                dict(
                    date=str(date),
                    peak_kw=load.max(),
                    cost_usd=cost.sum(),
                    shifted_kwh=shift.sum(),
                    **tags,
                )
            )
            hourly.append(
                pd.DataFrame(
                    dict(
                        timestamp_utc=idx,
                        demand_kwh=load,
                        purchase_kwh=q,
                        rate_usd_kwh=prices,
                        da_usd_mwh=da * 1000,
                        rt_usd_mwh=rt * 1000,
                        reference_rate=flat,
                        **tags,
                    )
                )
            )
    monthly = (
        pd.concat(bills)
        .groupby(["period", "arm", "rule", "month", "household_id"])[
            ["gross", "reference"]
        ]
        .sum()
        .reset_index()
    )
    monthly["net"], monthly["rebate"] = protected_bill(
        monthly.gross, monthly.reference, 0.02
    )
    return pd.DataFrame(daily), monthly, pd.concat(hourly, ignore_index=True)


def summarize(d, b):
    keys = ["period", "arm", "rule"]
    result = (
        d.groupby(keys)
        .agg(
            days=("date", "size"),
            peak_kw=("peak_kw", "max"),
            mean_daily_peak_kw=("peak_kw", "mean"),
            cost_usd=("cost_usd", "sum"),
            shifted_kwh=("shifted_kwh", "sum"),
        )
        .join(
            b.groupby(keys).agg(
                net_receipts=("net", "sum"),
                rebate=("rebate", "sum"),
                reference=("reference", "sum"),
            )
        )
    )
    result["margin_usd"] = result.net_receipts - result.cost_usd
    result["objective"] = (
        result.cost_usd + LAMBDA * result.mean_daily_peak_kw * result.days
    )
    return result.reset_index()


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    base, flex, context, core, _, local = read_inputs(ROOT)
    participants, _ = load_scenarios(
        base.columns, np.zeros(len(base.columns), dtype=bool)
    )["standard"]
    ctx = context.join(
        pd.read_parquet(ROOT / "data/weather/day_ahead.parquet").set_index(
            "timestamp_utc"
        )
    )
    ctx["portfolio_kwh"] = base.sum(axis=1)
    x = features(ctx, "portfolio_kwh", "weather")
    train = (local < TRAIN_END) & x.notna().all(axis=1)
    val = (local >= VALID) & (local < REFIT_END)
    predictor = model("ridge", 300).fit(x[train], ctx.portfolio_kwh[train])
    qval = pd.Series(predictor.predict(x[val]).clip(0), index=x.index[val])
    train_price = context.loc[local < TRAIN_END, "da_usd_mwh"] / 1000
    provisional = max(
        0.01, 1.2 * np.average(train_price, weights=base.sum(axis=1)[local < TRAIN_END])
    )
    vd, vb, vh = evaluate(
        "validation",
        qval,
        base,
        flex,
        context,
        participants,
        TRAIN_END,
        provisional,
        RULES,
        "incumbent",
    )
    stat = summarize(vd, vb)
    flat = stat.set_index("rule").loc["flat"]
    stat["eligible"] = stat.margin_usd >= flat.margin_usd - 0.01 * flat.reference
    best = stat.loc[stat.eligible].sort_values(["objective", "rule"]).iloc[0].rule
    settings, _, _, _, _, _ = fit_pricing(base, flex, context, local)
    pieces = [(vd, vb, vh)]
    selected = (
        pd.read_parquet(ROOT / "outputs/residential_contest/predictions.parquet")
        .query("study=='primary100'")
        .set_index("timestamp_utc")
    )
    if not selected.index.is_unique:
        raise ValueError("Duplicated residential forecasts")
    for arm, pred in [
        ("incumbent", core.weather_kwh),
        ("challenger", selected.selected_kwh.reindex(core.index)),
    ]:
        if pred.isna().any():
            raise ValueError("Missing demand forecast in retail study")
        pieces.append(
            evaluate(
                "test",
                pred,
                base,
                flex,
                context,
                participants,
                REFIT_END,
                settings["flat"],
                sorted({"flat", best}),
                arm,
            )
        )
    d, b, h = [pd.concat(parts, ignore_index=True) for parts in zip(*pieces)]
    # Score the original posted prices on their actual delivered load with either new purchase.
    old = (
        pd.read_parquet(ROOT / "outputs/policy/hourly.parquet")
        .query("forecast=='weather' and policy=='optimized' and response=='standard'")
        .set_index("timestamp_utc")
    )
    old_b = pd.read_parquet(ROOT / "outputs/policy/household_monthly.parquet").query(
        "forecast=='weather' and policy=='optimized' and response=='standard' and allowance==0.02"
    )
    comparison = []
    summary = summarize(d, b)
    for arm, pred in [
        ("incumbent", core.weather_kwh),
        ("challenger", selected.selected_kwh.reindex(core.index)),
    ]:
        load = old.actual_kwh.reindex(pred.index)
        cost = settlement(
            pred,
            load,
            context.da_usd_mwh.reindex(pred.index) / 1000,
            context.rt_usd_mwh.reindex(pred.index) / 1000,
        )
        margin = old_b.net_usd.sum() - cost.sum()
        daily_peaks = load.groupby(load.index.tz_convert(TZ).date).max()
        comparison.append(
            dict(
                period="test",
                arm=arm,
                rule="original_posted",
                days=len(daily_peaks),
                peak_kw=load.max(),
                mean_daily_peak_kw=daily_peaks.mean(),
                cost_usd=cost.sum(),
                shifted_kwh=old.shifted_kwh.sum(),
                net_receipts=old_b.net_usd.sum(),
                rebate=old_b.rebate_usd.sum(),
                reference=old_b.reference_usd.sum(),
                margin_usd=margin,
                objective=cost.sum() + LAMBDA * daily_peaks.sum(),
            )
        )
    summary = pd.concat([summary, pd.DataFrame(comparison)], ignore_index=True)
    stat.to_csv(OUT / "validation.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    d.to_csv(OUT / "daily.csv", index=False)
    b.to_parquet(OUT / "bills.parquet", index=False)
    h.to_parquet(OUT / "hourly.parquet", index=False)
    (OUT / "choice.json").write_text(
        json.dumps(
            dict(
                selected=best,
                validation_flat=provisional,
                test_flat=settings["flat"],
                validation_max_margin_loss_fraction=0.01,
                peak_weight=LAMBDA,
                household_count=len(base.columns),
            ),
            indent=2,
        )
        + "\n"
    )
    print("Locked retail rule", best)
    print(summary.query("period=='test'").to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
