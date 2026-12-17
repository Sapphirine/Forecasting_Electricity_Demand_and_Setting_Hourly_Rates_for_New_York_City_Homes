"""Chronological demand backtest and training-only household segmentation."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .weather_forecast import ROOT, TZ, build_weather

SEED = 6893
OUT = ROOT / "outputs" / "forecast"
PROCESSED = ROOT / "data" / "processed"
GRID = {"ridge": [1, 30, 300], "boosted_trees": [7, 15, 31]}
VALID = pd.Timestamp("2018-05-01", tz=TZ)
TEST = pd.Timestamp("2018-07-01", tz=TZ)
# Fix models before the prior-day purchase cutoff for the first delivery day.
TRAIN_END = pd.Timestamp("2018-04-30", tz=TZ)
REFIT_END = pd.Timestamp("2018-06-30", tz=TZ)


def model(family, parameter):
    if family == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=parameter))
    return HistGradientBoostingRegressor(
        max_leaf_nodes=parameter, max_iter=120, learning_rate=0.06,
        min_samples_leaf=25, early_stopping=False, random_state=SEED,
    )


def features(frame, target, weather):
    """Lags and rolling windows count physical hours, including both fall folds.

    The separate weekly_naive comparator instead uses the same civil hour.
    """
    if weather not in {"no_weather", "perfect"} and {"assumed_available_utc", "decision_utc"} <= set(frame):
        if not (frame.assumed_available_utc < frame.decision_utc).all():
            raise ValueError("MOS release must precede the decision")
    t = frame.index.tz_convert(TZ)
    x = pd.DataFrame(index=frame.index)
    for h in range(24):
        x[f"hour_{h:02d}"] = (t.hour == h).astype(float)
    for day in range(7):
        x[f"weekday_{day}"] = (t.weekday == day).astype(float)
    for h in range(24):
        x[f"weekend_hour_{h:02d}"] = ((t.weekday >= 5) & (t.hour == h)).astype(float)
    angle = 2 * np.pi * (t.dayofyear - 1) / 365
    x["year_cos"] = np.cos(angle)
    x["year_sin"] = np.sin(angle)
    for days in [2, 3, 7]:
        x[f"lag_{days}d"] = frame[target].shift(24 * days)
    x["recent_mean"] = frame[target].shift(48).rolling(24).mean()
    x["recent_max"] = frame[target].shift(48).rolling(24).max()
    if weather == "no_weather":
        return x
    temp = frame["forecast_temp_c"]
    dewpoint = frame["forecast_dewpoint_c"]
    if weather == "perfect":
        temp, dewpoint = frame["temp_c"], frame["dewpoint_c"]
    if weather == "warm_bias":
        temp, dewpoint = temp + 3, dewpoint + 3
    heating = (15 - temp).clip(lower=0)
    cooling = (temp - 18).clip(lower=0)
    x["temperature"] = temp
    x["dewpoint"] = dewpoint
    x["heating"] = heating
    x["cooling"] = cooling
    x["previous_temp"] = frame["temp_c"].shift(48)
    x["previous_cooling"] = (x["previous_temp"] - 18).clip(lower=0)
    x["previous_heating"] = (15 - x["previous_temp"]).clip(lower=0)
    for period in range(4):
        in_period = t.hour // 6 == period
        x[f"heating_period_{period}"] = in_period * heating
        x[f"cooling_period_{period}"] = in_period * cooling
    return x


def weekly_naive(target):
    # Match New York wall-clock hour. Average the repeated fall source hour,
    # and use the elapsed-week lag for the single absent spring source hour.
    local = target.index.tz_convert(TZ).tz_localize(None)
    by_hour = target.groupby(local).mean()
    prior_local = local - pd.DateOffset(days=7)
    history = by_hour.reindex(prior_local).set_axis(target.index)
    return history.fillna(target.shift(168))


def score(actual, pred):
    day = actual.index.tz_convert(TZ).date
    errors = np.abs(actual - pred)
    peaks = actual.groupby(day).idxmax()
    estimated_peak = pd.Series(pred, index=actual.index).groupby(day).max()
    return {
        "n_hours": len(actual),
        "mae": float(errors.mean()),
        "rmse": float(np.sqrt(np.mean((actual - pred) ** 2))),
        "actual_peak_hour_mae": float(errors.loc[peaks].mean()),
        "daily_peak_magnitude_mae": float((actual.groupby(day).max() - estimated_peak).abs().mean()),
    }


def weekly_windows(index):
    first = TEST
    while first <= index[-1]:
        following = first + pd.DateOffset(days=7)
        # Freeze each Sunday batch using all complete days through Friday.
        history_end = first - pd.DateOffset(days=1)
        week = (index >= first) & (index < following)
        yield history_end, week
        first = following


def replay_model(frame, target, family, parameter, x, diagnostics=None):
    diagnostics = diagnostics or {}
    valid = x.notna().all(axis=1) & frame[target].notna()
    outputs = []
    for history_end, week in weekly_windows(frame.index):
        train = valid & (frame.index < history_end)
        if history_end >= frame.loc[week, "decision_utc"].min():
            raise ValueError("Weekly fit crosses the first decision cutoff.")
        estimator = model(family, parameter).fit(x[train], frame.loc[train, target])
        part = pd.DataFrame(index=frame.index[week])
        part["prediction"] = estimator.predict(x[week]).clip(min=0)
        part["fit_history_end_utc"] = history_end.tz_convert("UTC")
        for name, diagnostic in diagnostics.items():
            eligible = week & diagnostic.notna().all(axis=1)
            part.loc[eligible[week], name] = estimator.predict(diagnostic[eligible]).clip(min=0)
        outputs.append(part)
    return pd.concat(outputs)


def fit_target(frame, target):
    inputs = {v: features(frame, target, v) for v in ["no_weather", "weather", "perfect", "warm_bias"]}
    x_ref = inputs["weather"]
    operational_ok = x_ref.notna().all(axis=1) & frame[target].notna()
    masks = {
        "train": operational_ok & (frame.index < TRAIN_END),
        "validation": operational_ok & (frame.index >= VALID) & (frame.index < REFIT_END),
        "refit": operational_ok & (frame.index < REFIT_END),
        "test": frame.index >= TEST,
    }
    if not operational_ok[masks["test"]].all():
        raise ValueError("Missing inputs in held-out operational forecasts.")
    # Scores for all candidates use the same validation hours and normalized budget.
    tuning, best = [], {}
    for family, parameters in GRID.items():
        for variant in ["no_weather", "weather"]:
            x = inputs[variant]
            losses = []
            for parameter in parameters:
                estimator = model(family, parameter).fit(x[masks["train"]], frame.loc[masks["train"], target])
                val_pred = estimator.predict(x[masks["validation"]]).clip(min=0)
                loss = mean_absolute_error(frame.loc[masks["validation"], target], val_pred)
                losses.append(loss)
                tuning.append(dict(target=target, family=family, inputs=variant,
                                   parameter=parameter, validation_mae=loss))
            idx = int(np.argmin(losses))
            best[family, variant] = (parameters[idx], float(losses[idx]))
    chosen = min(GRID, key=lambda family: np.mean([best[family, v][1] for v in ["no_weather", "weather"]]))
    actual = frame.loc[masks["test"], target]
    predictions = pd.DataFrame({"actual": actual, "naive": weekly_naive(frame[target]).loc[actual.index]})
    scores = [dict(target=target, family="weekly_naive", inputs="no_weather", **score(actual, predictions.naive))]
    for family in GRID:
        for variant in ["no_weather", "weather"]:
            x = inputs[variant]
            param = best[family, variant][0]
            diagnostics = {d: inputs[d] for d in ["perfect", "warm_bias"]} if family == chosen and variant == "weather" else {}
            replay = replay_model(frame, target, family, param, x, diagnostics)
            output = replay.prediction
            scores.append(dict(target=target, family=family, inputs=variant, **score(actual, output)))
            predictions[f"{family}_{variant}"] = output
            if family == chosen:
                predictions[variant] = output
                predictions["fit_history_end_utc"] = replay.fit_history_end_utc
                fixed = model(family, param).fit(x[masks["refit"]], frame.loc[masks["refit"], target])
                fixed_output = fixed.predict(x.loc[actual.index]).clip(min=0)
                scores.append(dict(target=target, family=family, inputs=f"single_fit_{variant}",
                                   **score(actual, fixed_output)))
                for diagnostic in diagnostics:
                    diag_output = replay[diagnostic].dropna()
                    predictions[diagnostic] = diag_output
                    scores.append(dict(target=target, family=family, inputs=diagnostic,
                                       **score(actual.loc[diag_output.index], diag_output)))
    spec = {
        "weekly_refits": sum(1 for _ in weekly_windows(frame.index)),
        "chosen_family": chosen, "selection": "smallest mean of the best validation MAE for each arm",
        "frozen_parameter": {v: best[chosen, v][0] for v in ["no_weather", "weather"]},
        "hours": {key: int(mask.sum()) for key, mask in masks.items()},
    }
    return predictions, scores, tuning, spec


def station_comparison(frame, spec):
    # Equal-weight airport mean retains the same feature and parameter budget.
    jfk = build_weather(station="KJFK").set_index("timestamp_utc")
    local = frame.copy()
    for col in ["forecast_temp_c", "forecast_dewpoint_c"]:
        local[col] = (frame[col] + jfk[col]) / 2
    local["temp_c"] = (frame.temp_c + frame.temp_jfk_c) / 2
    x = features(local, "portfolio_kwh", "weather")
    test = frame.index >= TEST
    replay = replay_model(frame, "portfolio_kwh", spec["chosen_family"], spec["frozen_parameter"]["weather"], x)
    output = replay.prediction
    return dict(target="portfolio_kwh", family=spec["chosen_family"], inputs="two_station_mean",
                **score(frame.portfolio_kwh[test], output))


CITYWIDE_K = (1, 2, 4, 8)


def citywide_shape_features(homes, baseline_wh, flexible_wh, times, cutoff):
    """Normalized local-hour means, flexible fraction and evening fraction before cutoff."""
    if not times.is_monotonic_increasing or not times.is_unique or times.tz is None:
        raise ValueError("Expected an ordered physical-hour index.")
    stop = times.searchsorted(cutoff)
    if stop == 0 or times[stop - 1] + pd.Timedelta(hours=1) > cutoff:
        raise ValueError("The development meters must stop at a completed interval.")
    baseline, flexible = baseline_wh[:, :stop], flexible_wh[:, :stop]
    hours = times[:stop].tz_convert(TZ).hour.to_numpy()
    profile = np.column_stack([baseline[:, hours == h].mean(axis=1) for h in range(24)])
    profile /= profile.sum(axis=1, keepdims=True)
    out = pd.DataFrame(profile, index=homes.index, columns=[f"hour_{h:02d}" for h in range(24)])
    out["flex_share"] = flexible.sum(axis=1) / baseline.sum(axis=1)
    out["evening_share"] = profile[:, 17:22].sum(axis=1)
    if not np.isfinite(out).all().all():
        raise ValueError("Undefined development load shape.")
    return out


def citywide_clusters(features):
    """Seeded standardized K-means, ordered by group mean flexible share."""
    ordered = features.sort_index()
    x = StandardScaler().fit_transform(ordered)
    labels = pd.DataFrame(index=ordered.index)
    labels["k1"] = 0
    with threadpool_limits(limits=2):
        for k in CITYWIDE_K[1:]:
            raw = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(x)
            order = ordered.flex_share.groupby(raw).mean().sort_values().index
            labels[f"k{k}"] = np.argsort(order.to_numpy())[raw]
    return labels.reindex(features.index).astype("int8")


def citywide_group_tables(homes, baseline, flexible, times):
    spring = citywide_shape_features(homes, baseline, flexible, times, TRAIN_END)
    summer = citywide_shape_features(homes, baseline, flexible, times, REFIT_END)
    groups = citywide_clusters(summer).join(citywide_clusters(spring).add_prefix("validation_"))
    return groups, summer


def clusters(hh):
    source = hh.loc[hh.timestamp_utc < TRAIN_END].copy()
    source["hour"] = source.timestamp_utc.dt.tz_convert(TZ).dt.hour
    shape = source.pivot_table(index="household_id", columns="hour", values="baseline_kwh", aggfunc="mean")
    shape = shape.div(shape.sum(axis=1), axis=0)
    shape.columns = [f"hour_{h:02d}" for h in shape.columns]
    totals = source.groupby("household_id")[["baseline_kwh", "flexible_kwh"]].sum()
    shape["flex_share"] = totals.flexible_kwh / totals.baseline_kwh
    shape["evening_share"] = shape[[f"hour_{h:02d}" for h in range(17, 22)]].sum(axis=1)
    if shape.isna().any().any() or len(shape) < 5:
        raise ValueError("Five or more households with positive pre-test consumption are required.")
    x = StandardScaler().fit_transform(shape)
    candidates, labels = [], {}
    for k in [2, 3, 4]:
        result = KMeans(n_clusters=k, n_init=30, random_state=SEED).fit_predict(x)
        sizes = np.bincount(result)
        separation = silhouette_score(x, result)
        candidates.append(dict(k=k, silhouette=separation, smallest_group=int(sizes.min())))
        labels[k] = result
    eligible = [row for row in candidates if row["smallest_group"] >= max(2, np.ceil(0.05 * len(shape)))]
    best_k = max(eligible or candidates, key=lambda r: r["silhouette"])["k"]
    shape["raw_cluster"] = labels[best_k]
    by_flex = shape.groupby("raw_cluster").flex_share.mean().sort_values().index
    names = {2: ["Lower flex", "Higher flex"], 3: ["Lower flex", "Middle flex", "Higher flex"],
             4: ["Lowest flex", "Lower-middle flex", "Upper-middle flex", "Highest flex"]}[best_k]
    shape["cluster"] = shape.raw_cluster.map(dict(zip(by_flex, range(1, best_k + 1))))
    shape["group"] = shape.raw_cluster.map(dict(zip(by_flex, names)))
    shape.drop(columns="raw_cluster").to_csv(OUT / "household_groups.csv")
    summary = shape.groupby(["cluster", "group"]).agg(
        households=("group", "size"), mean_flex_share=("flex_share", "mean"),
        mean_evening_share=("evening_share", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "cluster_summary.csv", index=False)
    pd.DataFrame(candidates).assign(chosen=lambda f: f.k == best_k).to_csv(OUT / "cluster_selection.csv", index=False)
    return shape


def bootstrap(daily, reps=4000):
    # Paired moving blocks over consecutive local days, preserving both arms together.
    rng = np.random.default_rng(SEED)
    n, block = len(daily), 7
    starts = rng.integers(0, n, size=(reps, (n + block - 1) // block))
    indices = ((starts[:, :, None] + np.arange(block)) % n).reshape(reps, -1)[:, :n]
    means = daily.to_numpy()[indices].mean(axis=1)
    return {"daily_mean_weather_minus_no_weather": float(daily.mean()),
            "ci95": list(np.quantile(means, [0.025, 0.975])), "block_days": block, "replicates": reps}


def plot_results(predictions, groups):
    days = predictions.index.tz_convert(TZ).date
    daily = predictions[["actual", "weather", "no_weather"]].groupby(days).max()
    fig, axs = plt.subplots(2, 1, figsize=(8.0, 5.8), layout="constrained")
    for col, color, name in [("actual", "#152e44", "Baseline"), ("weather", "#007b70", "Weather"),
                             ("no_weather", "#b45225", "Calendar + history")]:
        axs[0].plot(pd.to_datetime(daily.index), daily[col].rolling(7, min_periods=1).mean(),
                    color=color, lw=1.5, label=name)
    axs[0].set_ylabel("Portfolio peak (kW)")
    axs[0].set_title("Held-out daily peaks, trailing seven-day mean", loc="left")
    axs[0].legend(ncol=3, frameon=False, fontsize=8)
    shape = groups.groupby("group")[[f"hour_{h:02d}" for h in range(24)]].mean()
    for name, values in shape.iterrows():
        axs[1].plot(range(24), values * 100, marker=".", label=name)
    axs[1].set(title="Training-period household load shapes", ylabel="Share of day (%)", xlabel="New York hour")
    axs[1].legend(ncol=4, frameon=False, fontsize=8)
    for ax in axs:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    fig.savefig(OUT / "forecast_and_clusters.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--citywide", action="store_true", help="Fit both pre-test NYC tariff segmentations")
    parser.add_argument("--cluster-output", type=Path, default=ROOT/"outputs/tariff_economics")
    args = parser.parse_args()
    if args.citywide:
        from .tariff_inputs import read_development
        groups, shape = citywide_group_tables(*read_development())
        args.cluster_output.mkdir(parents=True, exist_ok=True)
        groups.to_parquet(args.cluster_output/"household_clusters.parquet", compression="zstd")
        shape.to_parquet(args.cluster_output/"pretest_features.parquet", compression="zstd")
        print(f"Fitted K={CITYWIDE_K} for {len(groups):,} households.")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    hh = pd.read_parquet(PROCESSED / "households.parquet")
    context = pd.read_parquet(PROCESSED / "context.parquet").set_index("timestamp_utc").sort_index()
    weather = build_weather().set_index("timestamp_utc")
    frame = context.join(weather, validate="one_to_one")
    frame["portfolio_kwh"] = hh.groupby("timestamp_utc").baseline_kwh.sum()
    if not frame.index.equals(weather.index) or len(frame) != 8760:
        raise ValueError("Sources must match the full-year New York physical-hour index.")
    # Newest source interval used by any historical feature ends 47 hours before target start.
    if not ((frame.index - pd.Timedelta(hours=47)) <= frame.decision_utc).all():
        raise ValueError("History would be unavailable at procurement cutoff.")
    groups = clusters(hh)
    all_scores, all_tuning, metadata = [], [], {}
    for target in ["portfolio_kwh", "zone_load_mw"]:
        pred, scores, tuning, spec = fit_target(frame, target)
        all_scores.extend(scores)
        all_tuning.extend(tuning)
        metadata[target] = spec
        if target == "portfolio_kwh":
            all_scores.append(station_comparison(frame, spec))
            output = pred.rename(columns={"actual": "actual_kwh", "naive": "naive_kwh",
                                 "no_weather": "no_weather_kwh", "weather": "weather_kwh",
                                 "perfect": "perfect_weather_kwh", "warm_bias": "warm_bias_kwh"})
            for column in ["cycle_utc", "assumed_available_utc", "decision_utc", "forecast_temp_c",
                           "forecast_dewpoint_c", "temp_c", "dewpoint_c"]:
                output[column] = frame.loc[pred.index, column]
            output.reset_index().to_parquet(OUT / "predictions.parquet", index=False)
            days = pred.index.tz_convert(TZ).date
            daily_diff = ((pred.weather - pred.actual).abs() - (pred.no_weather - pred.actual).abs()).groupby(days).mean()
            metadata["paired_portfolio_mae_kwh"] = bootstrap(daily_diff)
            monthly = []
            for month, sub in pred.groupby(pred.index.tz_convert(TZ).month):
                for variant in ["naive", "weather", "no_weather"]:
                    monthly.append(dict(month=month, inputs=variant, **score(sub.actual, sub[variant])))
            pd.DataFrame(monthly).to_csv(OUT / "monthly_metrics.csv", index=False)
            plot_results(pred, groups)
        else:
            pred.reset_index().to_parquet(OUT / "regional_predictions.parquet", index=False)
    pd.DataFrame(all_scores).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(all_tuning).to_csv(OUT / "validation.csv", index=False)
    test = frame[frame.index >= TEST]
    metadata["test_weather_mae_c"] = float((test.forecast_temp_c - test.temp_c).abs().mean())
    metadata["seed"] = SEED
    (OUT / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
