"""Select NYC load forecasters on four forward validation years, then score the locked choice."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .forecast import TZ
from .weather_forecast import cutoff_for_date
from .zone_contest_features import OBS_COLS, WEATHER_COLS, prepare

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/forecast_upgrade"
OUT = ROOT / "outputs/zone_contest"
FOLDS = [2018, 2019, 2020, 2021]
FINAL_START = 2022
# Declared independently of 2022--2026 candidate scores. Equal year weight in the selection metric.
SPECS = {
    "baseline_weather": ("baseline", "ridge", 300),
    "history_hourly": ("history", "hourly", 50),
    "weather_hourly": ("single", "hourly", 50),
    "enriched_hourly": ("enriched", "hourly", 50),
    "boosted_history": ("history", "tree", 15),
    "boosted_weather": ("single", "tree", 15),
    "boosted_enriched": ("enriched", "tree", 15),
    "deeper_enriched": ("enriched", "tree", 31),
    "observed_hourly": ("observed", "hourly", 50),
    "boosted_observed": ("observed", "tree", 31),
}
BLENDS = {f"ensemble_{w}": w / 100 for w in (25, 50, 75)}
BASE_MODELS = ["weekly_naive", *SPECS, *BLENDS, "observed_ensemble"]
MODELS = [*BASE_MODELS, "ensemble_50_recent_bias", "observed_ensemble_recent_bias"]
REQUIRED = [
    "decision_utc",
    "cycle_utc",
    "jfk_cycle_utc",
    "zone_load_mw",
    *WEATHER_COLS,
    *OBS_COLS,
    "last_observation_utc",
]
MARKET = ["da_usd_mwh", "rt_usd_mwh"]


def read_path(path, observations):
    frame = pd.read_parquet(path)
    if "timestamp_utc" in frame:
        frame = frame.set_index("timestamp_utc")
    frame.index = pd.DatetimeIndex(frame.index).tz_convert("UTC")
    frame = frame.loc[frame.index.tz_convert(TZ).year >= 2014]
    if not set(OBS_COLS).issubset(frame):
        obs = pd.read_parquet(observations)
        if "timestamp_utc" in obs:
            obs = obs.set_index("timestamp_utc")
        frame = frame.join(
            obs[[*OBS_COLS, "last_observation_utc"]], validate="one_to_one"
        )
    used = frame[OBS_COLS].notna().any(axis=1)
    if not (
        frame.loc[used, "last_observation_utc"] <= frame.loc[used, "decision_utc"]
    ).all():
        raise ValueError("Airport observation later than purchase decision")
    if not set(REQUIRED).issubset(frame):
        raise ValueError(f"Missing model inputs: {set(REQUIRED) - set(frame)}")
    for cycle, cols in [
        (
            "cycle_utc",
            [
                "forecast_temp_c",
                "forecast_dewpoint_c",
                "lga_cloud_fraction",
                "lga_wind_kt",
            ],
        ),
        (
            "jfk_cycle_utc",
            ["jfk_temp_c", "jfk_dewpoint_c", "jfk_cloud_fraction", "jfk_wind_kt"],
        ),
    ]:
        used = frame[cols].notna().any(axis=1)
        if not (
            frame.loc[used, cycle] + pd.Timedelta(hours=6)
            <= frame.loc[used, "decision_utc"]
        ).all():
            raise ValueError(f"Weather vintage later than the purchase clock: {cycle}")
    return frame


def digest(frame):
    sub = frame.loc[frame.index.tz_convert(TZ).year < FINAL_START, REQUIRED]
    return hashlib.sha256(
        pd.util.hash_pandas_object(sub, index=True).values.tobytes()
    ).hexdigest()


def spec_digest():
    return hashlib.sha256(
        (
            Path(__file__).read_bytes()
            + Path(__file__).with_name("zone_contest_features.py").read_bytes()
        )
    ).hexdigest()


def model_predictions(designs, ctx, anchor, init, test, start_year, timings):
    # Tree and hourly ridge models estimate changes relative to a median of four prior weekly loads.
    # Standard weather ridge reproduces the prior primary covariates and target exactly.
    predictions = {}
    y = ctx.zone_load_mw
    hours = ctx.index.tz_convert(TZ).hour
    eligible = init & y.notna() & anchor.notna()
    for name, (features, family, parameter) in SPECS.items():
        started = time.perf_counter()
        x = designs[features]
        if family == "ridge":
            train = init & x.notna().all(axis=1) & y.notna()
            predict = test & x.notna().all(axis=1)
            estimator = make_pipeline(StandardScaler(), Ridge(alpha=parameter))
            estimator.fit(x.loc[train], y.loc[train])
            pred = pd.Series(np.nan, index=y[test].index)
            pred.loc[predict[predict].index] = estimator.predict(x.loc[predict])
            if pred.isna().any():
                raise ValueError(
                    "The old weather baseline lacks weather on scored hours"
                )
        elif family == "hourly":
            pred = pd.Series(np.nan, index=y[test].index)
            for hour in range(24):
                use = eligible & (hours == hour)
                score = test & (hours == hour)
                est = make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    StandardScaler(),
                    Ridge(alpha=parameter),
                )
                est.fit(x.loc[use], (y - anchor).loc[use])
                pred.loc[score[score].index] = (
                    est.predict(x.loc[score]) + anchor.loc[score]
                )
        else:
            bst = HistGradientBoostingRegressor(
                max_iter=180,
                max_leaf_nodes=parameter,
                min_samples_leaf=45,
                l2_regularization=2.0,
                learning_rate=0.065,
                random_state=6893,
                early_stopping=False,
                max_bins=127,
            )
            bst.fit(x.loc[eligible], (y - anchor).loc[eligible])
            pred = (
                pd.Series(bst.predict(x.loc[test]), index=y[test].index)
                + anchor.loc[test]
            )
        predictions[name] = pred.clip(lower=0)
        timings.append(
            dict(
                first_evaluation_year=start_year,
                model=name,
                features=x.shape[1],
                train_and_predict_seconds=time.perf_counter() - started,
                scored_hours=int(test.sum()),
            )
        )
    return pd.DataFrame(predictions)


def score_period(ctx, designs, anchor, naive, start_year, timings, last_cutoff=None):
    start = pd.Timestamp(f"{start_year}-01-01", tz=TZ)
    cutoff = cutoff_for_date(start.date())
    end = ctx.index + pd.Timedelta(hours=1)
    fit = end <= cutoff
    test = (
        (ctx.index >= start) & ctx.zone_load_mw.notna() & naive.notna() & anchor.notna()
    )
    if last_cutoff is not None:
        test &= end <= last_cutoff
    fields = ["zone_load_mw", "decision_utc", *MARKET]
    out = ctx.loc[test, fields].copy()
    out["test_year"] = out.index.tz_convert(TZ).year
    out["weekly_naive"] = naive[test]
    out = out.join(
        model_predictions(designs, ctx, anchor, fit, test, start_year, timings)
    )
    for name, w in BLENDS.items():
        out[name] = w * out.enriched_hourly + (1 - w) * out.deeper_enriched
    out["observed_ensemble"] = (out.observed_hourly + out.boosted_observed) / 2
    out["ensemble_50_recent_bias"] = calibrate_recent(out, "ensemble_50")
    out["observed_ensemble_recent_bias"] = calibrate_recent(out, "observed_ensemble")
    if out[MODELS].isna().any().any() or (out[MODELS] < 0).any().any():
        raise ValueError("Incomplete or negative challenge predictions")
    out["training_end_utc"] = end[fit & ctx.zone_load_mw.notna()].max()
    return out


def calibrate_recent(out, model):
    dates = out.index.tz_convert(TZ).tz_localize(None).normalize()
    bands = out.index.tz_convert(TZ).hour // 6
    dates_range = pd.date_range(dates.min(), dates.max(), freq="D")
    residual = out.zone_load_mw - out[model]
    grouped = residual.groupby([dates, bands]).mean().unstack().reindex(dates_range)
    lagged = (
        grouped.shift(2).rolling(14, min_periods=3).mean().fillna(0).clip(-400, 400)
    )
    ix = lagged.index.get_indexer(dates)
    adjustment = lagged.to_numpy()[ix, bands]
    return (out[model] + 0.5 * adjustment).clip(lower=0)


def year_metrics(pred, labels):
    rows = []
    for year, g in pred.groupby("test_year", sort=True):
        d = g.index.tz_convert(TZ).date
        y = g.zone_load_mw
        baseline = abs(y - g.baseline_weather).mean()
        for name in labels:
            err = g[name] - y
            peak_delta = g[name].groupby(d).max() - y.groupby(d).max()
            spend = y * g.rt_usd_mwh + g[name] * (g.da_usd_mwh - g.rt_usd_mwh)
            if spend.isna().any():
                raise ValueError("Prices are missing during scoring")
            rows.append(
                dict(
                    year=int(year),
                    model=name,
                    hours=len(g),
                    mae_mw=err.abs().mean(),
                    rmse_mw=np.sqrt((err**2).mean()),
                    daily_peak_mae_mw=peak_delta.abs().mean(),
                    bias_mw=err.mean(),
                    mae_skill_vs_prior_weather=1 - err.abs().mean() / baseline,
                    cost_usd_per_mwh=spend.sum() / y.sum(),
                )
            )
    return pd.DataFrame(rows)


def comparison(pred):
    daily = []
    for year, g in pred.groupby("test_year"):
        group = g.index.tz_convert(TZ).date
        diff = (
            pd.DataFrame(
                {
                    "ae_gain": (g.baseline_weather - g.zone_load_mw).abs()
                    - (g.champion - g.zone_load_mw).abs(),
                    "savings": (g.baseline_weather - g.champion)
                    * (g.da_usd_mwh - g.rt_usd_mwh),
                    "consumption": g.zone_load_mw,
                    "hours": 1,
                },
                index=g.index,
            )
            .groupby(group)
            .sum()
        )
        n = len(diff)
        rng = np.random.default_rng(23831)
        starts = rng.integers(n, size=(4000, (n + 6) // 7))
        ix = ((starts[:, :, None] + np.arange(7)) % n).reshape(len(starts), -1)[:, :n]

        def ratios(num, den):
            return diff[num].to_numpy()[ix].sum(axis=1) / diff[den].to_numpy()[ix].sum(
                axis=1
            )

        mae_ci = np.quantile(ratios("ae_gain", "hours"), [0.025, 0.975])
        cost_ci = np.quantile(ratios("savings", "consumption"), [0.025, 0.975])
        daily.append(
            dict(
                year=year,
                days=n,
                hours=len(g),
                mae_gain_mw=diff.ae_gain.sum() / len(g),
                mae_gain_lo=mae_ci[0],
                mae_gain_hi=mae_ci[1],
                cost_saving_usd_per_mwh=diff.savings.sum() / diff.consumption.sum(),
                saving_lo=cost_ci[0],
                saving_hi=cost_ci[1],
                total_saving_usd=diff.savings.sum(),
            )
        )
    return pd.DataFrame(daily)


def select(ctx, out):
    ctx = ctx.loc[ctx.index.tz_convert(TZ).year < FINAL_START]
    x, anchor, naive = prepare(ctx)
    scores = []
    timings = []
    for year in FOLDS:
        begin = time.perf_counter()
        # Purge outcomes from the remainder of December 31 that would be unavailable at the next fold's 04:00 cutoff.
        next_cutoff = cutoff_for_date(pd.Timestamp(f"{year + 1}-01-01").date())
        scores.append(score_period(ctx, x, anchor, naive, year, timings, next_cutoff))
        print(
            f"Scored validation {year} in {time.perf_counter() - begin:.1f}s.",
            flush=True,
        )
    pd.DataFrame(timings).to_csv(out / "validation_timings.csv", index=False)
    pred = pd.concat(scores)
    summary = year_metrics(pred, MODELS)
    ranking = (
        summary.groupby("model", as_index=False)
        .mae_mw.mean()
        .sort_values(["mae_mw", "model"])
    )
    winner = ranking.iloc[0].model
    pred["champion"] = pred[winner]
    pred.reset_index().to_parquet(
        out / "validation_predictions.parquet", index=False, compression="zstd"
    )
    summary.to_csv(out / "validation.csv", index=False)
    ranking.to_csv(out / "validation_ranking.csv", index=False)
    lock = dict(
        selection_rule="smallest arithmetic mean of the four calendar-year validation MAEs, with lexical ties",
        validation_years=FOLDS,
        models=MODELS,
        champion=winner,
        development_digest=digest(ctx),
        code_digest=spec_digest(),
        frozen_test_starts="2022-01-01",
        validation_hours=len(pred),
    )
    (out / "selection.json").write_text(json.dumps(lock, indent=2) + "\n")
    print("Frozen selection:", winner, flush=True)


def evaluate(ctx, out):
    lock = json.loads((out / "selection.json").read_text())
    if lock["code_digest"] != spec_digest() or lock["development_digest"] != digest(
        ctx
    ):
        raise ValueError(
            "Model code or pre-2022 data differ from validation lock. Rerun selection."
        )
    x, anchor, naive = prepare(ctx)
    timings = []
    pred = score_period(ctx, x, anchor, naive, FINAL_START, timings)
    pd.DataFrame(timings).to_csv(out / "timings.csv", index=False)
    pred["champion"] = pred[lock["champion"]]
    pred.reset_index().to_parquet(
        out / "predictions.parquet", index=False, compression="zstd"
    )
    results = year_metrics(pred, [*MODELS, "champion"])
    results.to_csv(out / "metrics.csv", index=False)
    ci = comparison(pred)
    ci.to_csv(out / "paired_intervals.csv", index=False)
    print(
        results.query("model in ['baseline_weather','champion']").to_string(
            index=False
        ),
        flush=True,
    )
    print(ci.to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["all", "select", "score"], default="all")
    p.add_argument("--context", "--external", type=Path)
    p.add_argument(
        "--observations", type=Path, default=DATA / "asof_observations.parquet"
    )
    p.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with threadpool_limits(2):
        if args.stage in ("all", "select"):
            select(
                read_path(
                    args.context or DATA / "development.parquet", args.observations
                ),
                args.output,
            )
        if args.stage in ("all", "score"):
            evaluate(
                read_path(args.context or DATA / "context.parquet", args.observations),
                args.output,
            )


if __name__ == "__main__":
    main()
