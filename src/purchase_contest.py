"""Select a forecast combination and bounded purchase rule on forward validation, then settle held-out loads."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import TZ
from .weather_forecast import cutoff_for_date

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/forecast_upgrade"
OUT = ROOT / "outputs/purchase_contest"
WEIGHTS = (0, 0.25, 0.5, 0.75, 1)
SIGNALS = ("point", "spread_60d", "spread_365d", "ridge_spread")
CAP = 0.05
FRICTION = 1.0


def hour_history(values, days, hours, window, delay=2):
    # Average a repeated physical hour within a civil date, keeping missing spring hours missing.
    grid = values.groupby([days, hours]).mean().unstack()
    grid = grid.reindex(pd.date_range(grid.index.min(), grid.index.max(), freq="D"))
    shifted = grid.shift(delay).rolling(window, min_periods=max(4, window // 3)).mean()
    key = pd.MultiIndex.from_arrays([days, hours])
    return pd.Series(shifted.stack().reindex(key).to_numpy(), index=values.index)


def signals(ctx):
    clock = ctx.index.tz_convert(TZ)
    days = clock.tz_localize(None).normalize()
    spread = ctx.rt_usd_mwh - ctx.da_usd_mwh
    src = pd.DataFrame(index=ctx.index)
    for n in (60, 365):
        src[f"spread_{n}d"] = hour_history(spread, days, clock.hour, n)
    # The latest historical price interval is on D−2, ending by D−1 midnight local.
    x = src.copy()
    x["temperature"] = ctx.forecast_temp_c
    x["cool"] = np.maximum(x.temperature - 18, 0)
    x["heat"] = np.maximum(15 - x.temperature, 0)
    x["weekend"] = (clock.weekday >= 5).astype(float)
    for order in (1, 2, 3):
        x[f"hoursin{order}"] = np.sin(order * 2 * np.pi * clock.hour / 24)
        x[f"hourcos{order}"] = np.cos(order * 2 * np.pi * clock.hour / 24)
    x["summer_peak"] = x.cool * (clock.hour >= 14) * (clock.hour <= 20)
    x["winter_peak"] = x.heat * ((clock.hour <= 9) | (clock.hour >= 17))
    # Explicit neutral fallback for a missing weather product or absent price history.
    x = x.fillna(0)
    src["ridge_spread"] = 0.0
    ends = ctx.index + pd.Timedelta(hours=1)
    for y in range(2018, 2023):
        cutoff = cutoff_for_date(pd.Timestamp(f"{y}-01-01").date())
        train = (ends <= cutoff) & spread.notna()
        target = clock.year == y if y < 2022 else clock.year >= 2022
        low, high = spread[train].quantile([0.02, 0.98])
        learner = make_pipeline(StandardScaler(), Ridge(alpha=100))
        learner.fit(x[train], spread[train].clip(low, high))
        src.loc[target, "ridge_spread"] = learner.predict(x[target])
    return src.fillna(0)


def forecast_mix(ctx, p, validation):
    clock = ctx.index.tz_convert(TZ)
    days = clock.tz_localize(None).normalize()
    operator = pd.read_parquet(DATA / "operator.parquet").reindex(ctx.index)
    choices = {}
    audit = []
    for product in ("operator", "older"):
        eligible = operator[product + "_mw"].notna()
        if not (
            operator.loc[eligible, product + "_available_utc"]
            <= ctx.loc[eligible, "decision_utc"]
        ).all():
            raise ValueError("Operator vintage crosses purchase deadline.")
        raw = operator[product + "_mw"]
        bias = (
            hour_history(ctx.zone_load_mw - raw, days, clock.hour, 28)
            .clip(-0.05 * raw, 0.05 * raw)
            .fillna(0)
        )
        for corrected in (False, True):
            name = product + ("_corrected" if corrected else "_raw")
            issued = (
                (raw + bias if corrected else raw).reindex(p.index).fillna(p.champion)
            )
            for w in WEIGHTS:
                key = f"{name}_{w:g}"
                result = (1 - w) * p.champion + w * issued
                error = (p.zone_load_mw - result).abs()[validation]
                scale = (p.zone_load_mw - p.baseline_weather).abs()[validation]
                by_year = (
                    error.groupby(error.index.tz_convert(TZ).year).mean()
                    / scale.groupby(scale.index.tz_convert(TZ).year).mean()
                )
                choices[key] = result
                audit.append(
                    dict(
                        candidate=key,
                        operator_weight=w,
                        product=product,
                        bias_correction=corrected,
                        relative_mae=by_year.mean(),
                        **{f"ratio_{y}": v for y, v in by_year.items()},
                    )
                )
    scores = pd.DataFrame(audit)
    # Prefer less input complexity for an exact tie (e.g. zero operator weight).
    best = scores.sort_values(
        ["relative_mae", "bias_correction", "operator_weight", "candidate"]
    ).iloc[0]
    comparison = pd.DataFrame(
        {
            "incumbent": p.baseline_weather,
            "local_champion": p.champion,
            "operator_only": choices["operator_raw_1"],
            "older_operator_only": choices["older_raw_1"],
            "combined": choices[best.candidate],
        },
        index=p.index,
    )
    return comparison, scores, best.candidate, operator.loc[p.index]


def adjust(point, predictor):
    clock = point.index.tz_convert(TZ)
    days = clock.tz_localize(None).normalize()
    weighted_center = (point * predictor).groupby(days).transform(
        "sum"
    ) / point.groupby(days).transform("sum")
    direction = predictor - weighted_center
    radius = direction.abs().groupby(days).transform("max")
    delta = CAP * point * direction.div(radius.where(radius > 1e-12)).fillna(0)
    if (delta.abs() > point * CAP + 1e-7).any() or delta.groupby(
        days
    ).sum().abs().max() > 1e-6:
        raise ValueError("Hourly cap or daily energy balance failed.")
    return delta


def daily_outcomes(p, q, da, rt):
    date = p.index.tz_convert(TZ).tz_localize(None).normalize()
    base = p.combined
    # A MWh moved is removed once and added once across hours in the same day.
    if not (base.index.equals(q.index) and base.index.equals(da.index) and base.index.equals(rt.index)):
        raise ValueError("Mismatched settlement hours")
    net = (q - base).groupby(date).sum()
    if not np.isfinite(q).all() or not np.isfinite(base).all() or net.abs().max() > 1e-6:
        raise ValueError("Half-turnover requires a daily energy-neutral order")
    moved = (q - base).abs() / 2
    return (
        pd.DataFrame(
            dict(
                hours=1,
                actual_mwh=p.zone_load_mw,
                error_mwh=(q - p.zone_load_mw).abs(),
                net_saving=(q - base) * (rt - da) - FRICTION * moved,
                gross_saving=(q - base) * (rt - da),
                transaction_cost=FRICTION * moved,
                shortfall_mwh=(p.zone_load_mw - q).clip(lower=0),
                surplus_mwh=(q - p.zone_load_mw).clip(lower=0),
                net_procurement=q * da + (p.zone_load_mw - q) * rt + FRICTION * moved,
            ),
            index=p.index,
        )
        .groupby(date)
        .sum()
    )


def full_local_days(index):
    dates = index.tz_convert(TZ).tz_localize(None).normalize()
    observed = pd.Series(1, index=dates).groupby(level=0).sum()
    midnight = observed.index
    duration = (midnight + pd.Timedelta(days=1)).tz_localize(TZ) - midnight.tz_localize(
        TZ
    )
    expected = duration / pd.Timedelta(hours=1)
    return dates.isin(observed.index[observed == expected])


def interval(v):
    rng = np.random.default_rng(6893)
    values = np.asarray(v)
    n = len(values)
    starts = rng.integers(0, n, size=(4000, (n + 6) // 7))
    ix = ((starts[:, :, None] + np.arange(7)) % n).reshape(4000, -1)[:, :n]
    return np.quantile(values[ix].mean(axis=1), [0.025, 0.975])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = pd.read_parquet(DATA / "context.parquet")

    def read(name):
        a = pd.read_parquet(ROOT / f"outputs/zone_contest/{name}.parquet")
        if "timestamp_utc" in a:
            a = a.set_index("timestamp_utc")
        return a[["zone_load_mw", "baseline_weather", "champion"]]

    v = read("validation_predictions")
    t = read("predictions")
    p = pd.concat([v, t]).sort_index()
    if (
        not p.index.is_unique
        or p.isna().any().any()
        or not (v.index.max() < t.index.min())
    ):
        raise ValueError("Scoring folds overlap or contain missing forecasts.")
    np.testing.assert_allclose(p.zone_load_mw, ctx.zone_load_mw.reindex(p.index))
    validation = p.index.isin(v.index)
    forecast, scores, choice, operator = forecast_mix(ctx, p, validation)
    scores.to_csv(OUT / "forecast_selection.csv", index=False)
    p["combined"] = forecast.combined
    price = ctx.loc[p.index, ["da_usd_mwh", "rt_usd_mwh"]]
    sig = signals(ctx).loc[p.index]
    # Fold embargoes leave four hours of Dec 31 for pointwise validation.
    # A purchase reallocates an entire civil day, including the two DST days.
    complete = full_local_days(p.index)
    if (~complete & ~validation).any():
        raise ValueError(
            "Held-out purchase settlement contains an incomplete civil day."
        )
    omitted = sorted(set(p.index[~complete].tz_convert(TZ).strftime("%Y-%m-%d")))
    purchasing = p.loc[complete]
    plan = {"point": purchasing.combined}
    for name in SIGNALS[1:]:
        plan[name] = purchasing.combined + adjust(
            purchasing.combined, sig.loc[complete, name]
        )
    results = {
        name: daily_outcomes(
            purchasing, q, price.da_usd_mwh[complete], price.rt_usd_mwh[complete]
        )
        for name, q in plan.items()
    }
    scores = []
    for name, days in results.items():
        valid = days.loc[days.index.year.isin([2018, 2019, 2020, 2021])]
        annual = valid.groupby(valid.index.year).sum()
        savings = annual.net_saving / annual.actual_mwh
        eligible = name == "point" or (savings.gt(0).sum() >= 3 and savings.mean() > 0)
        scores.append(
            dict(
                rule=name,
                eligible=eligible,
                mean_annual_saving_per_mwh=savings.mean(),
                **{f"usd_mwh_{y}": v for y, v in savings.items()},
            )
        )
    selection = pd.DataFrame(scores)
    selected = (
        selection.loc[selection.eligible]
        .sort_values("mean_annual_saving_per_mwh", ascending=False)
        .iloc[0]
        .rule
    )
    selection.to_csv(OUT / "purchase_selection.csv", index=False)
    rows = []
    for name, days in results.items():
        for year, d in days.loc[days.index.year >= 2022].groupby(lambda x: x.year):
            lo, hi = interval(d.net_saving)
            rows.append(
                dict(
                    year=year,
                    rule=name,
                    selected=name == selected,
                    days=len(d),
                    hours=d.hours.sum(),
                    gross_saving_usd=d.gross_saving.sum(),
                    friction_usd=d.transaction_cost.sum(),
                    net_saving_usd=d.net_saving.sum(),
                    net_saving_usd_per_mwh=d.net_saving.sum() / d.actual_mwh.sum(),
                    mean_daily_saving_ci_low=lo,
                    mean_daily_saving_ci_high=hi,
                    daily_incremental_worst5pct_usd=(-d.net_saving)
                    .nlargest(int(np.ceil(0.05 * len(d))))
                    .mean(),
                    shortfall_mwh=d.shortfall_mwh.sum(),
                    surplus_mwh=d.surplus_mwh.sum(),
                    base_net_procurement_usd=results["point"]
                    .loc[d.index, "net_procurement"]
                    .sum(),
                    net_procurement_usd=d.net_procurement.sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "purchase_scores.csv", index=False)
    audit = (
        forecast.join(p.zone_load_mw).join(price).join(operator).join(ctx.decision_utc)
    )
    audit["selected_purchase_mwh"] = plan[selected]
    audit["period"] = np.where(validation, "validation", "test")
    audit.to_parquet(OUT / "predictions.parquet", compression="zstd")
    model_results = []
    for year, d in audit.loc[~validation].groupby(
        audit.index[~validation].tz_convert(TZ).year
    ):
        day = d.index.tz_convert(TZ).date
        for model in forecast:
            err = d[model] - d.zone_load_mw
            saving = (d.incumbent - d[model]) * (d.da_usd_mwh - d.rt_usd_mwh)
            daily = (
                (d.incumbent.sub(d.zone_load_mw).abs() - err.abs()).groupby(day).mean()
            )
            lo, hi = interval(daily)
            model_results.append(
                dict(
                    year=year,
                    model=model,
                    hours=len(d),
                    mae_mw=err.abs().mean(),
                    rmse_mw=np.sqrt(np.mean(err**2)),
                    daily_peak_mae_mw=(
                        d[model].groupby(day).max() - d.zone_load_mw.groupby(day).max()
                    )
                    .abs()
                    .mean(),
                    saving_vs_incumbent_usd_per_mwh=saving.sum() / d.zone_load_mw.sum(),
                    mae_reduction_daily_ci_low=lo,
                    mae_reduction_daily_ci_high=hi,
                )
            )
    pd.DataFrame(model_results).to_csv(OUT / "forecast_scores.csv", index=False)
    (OUT / "choices.json").write_text(
        json.dumps(
            dict(
                forecast=choice,
                purchase=selected,
                max_hourly_adjustment=CAP,
                friction_usd_per_mwh_moved=FRICTION,
                validation_years=[2018, 2019, 2020, 2021],
                excluded_partial_purchase_dates=omitted,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Selected", choice, selected)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
