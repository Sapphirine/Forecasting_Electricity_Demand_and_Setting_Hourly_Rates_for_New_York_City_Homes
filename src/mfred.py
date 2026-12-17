"""Run the frozen Manhattan apartment energy forecast and matched two-settlement evaluation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .mfred_data import DATA, GROUPS, ROOT, TZ

OUT = ROOT / "outputs/mfred"
HOUR = pd.Timedelta(hours=1)
CANDIDATES = ["ridge_1", "ridge_100", "ridge_1000", "boost_15", "boost_31"]
ARMS = ("history", "weather")
MODELS = ("weekly", "history", "weather", "history_ridge", "weather_ridge")
MARKET = ROOT / "data/forecast_upgrade/context.parquet"


def load(data_root=ROOT):
    panel = pd.read_parquet(data_root / DATA.relative_to(ROOT) / "hourly.parquet")
    market = pd.read_parquet(data_root / MARKET.relative_to(ROOT)).reindex(panel.index)
    if not panel.index.equals(pd.date_range(panel.index.min(), panel.index.max(), freq="h")):
        raise ValueError("Physical hours must be continuous")
    dates = panel.index.tz_convert(TZ).tz_localize(None).normalize()
    decision = (dates - pd.Timedelta(days=1) + pd.Timedelta(hours=4)).tz_localize(TZ).tz_convert("UTC")
    if not market.decision_utc.array.equals(decision.array):
        raise ValueError("Unexpected decision clock")
    for field in ("cycle_utc", "jfk_cycle_utc"):
        if not (market[field] + pd.Timedelta(hours=6) <= market.decision_utc).all():
            raise ValueError(f"Missing or ineligible issued weather for {field}")
    return panel, market


def features(y, market, *, strict_cutoff=True):
    """Default to labels ending strictly before issue. Inclusive reproduces the older archive."""
    index = y.index
    local = index.tz_convert(TZ)
    hour = local.hour.to_numpy()
    dow = local.dayofweek.to_numpy()
    seasonal = (local.dayofyear.to_numpy()-1)/365.25*2*np.pi
    history = {f"hour_{h}": (hour == h).astype(float) for h in range(24)}
    history.update({f"weekend_hour_{h}": ((hour == h) & (dow >= 5)).astype(float) for h in range(24)})
    history.update({f"day_{n}": (dow == n).astype(float) for n in range(7)})
    history.update(season_sin=np.sin(seasonal), season_cos=np.cos(seasonal))
    for hours in (48, 168, 336):
        lag_end = index - (hours - 1) * HOUR
        known = lag_end < market.decision_utc if strict_cutoff else lag_end <= market.decision_utc
        if not known.all():
            raise ValueError("Demand lag ends after purchase")
        history[f"lag_{hours}"] = y.shift(hours)
    # Hourly rows are interval starts. Strict pre-04:00 use ends at 03:00.
    latest = pd.DatetimeIndex(market.decision_utc) - (2 if strict_cutoff else 1) * HOUR
    history["latest_hour"] = y.reindex(latest).to_numpy()
    history["latest_24h_mean"] = y.rolling(24, min_periods=24).mean().reindex(latest).to_numpy()
    basic = pd.DataFrame(history, index=index)
    met_cols = ["forecast_temp_c", "forecast_dewpoint_c", "lga_wind_kt", "lga_cloud_fraction",
                "jfk_temp_c", "jfk_dewpoint_c", "jfk_wind_kt", "jfk_cloud_fraction"]
    weather = market[met_cols].copy()
    t = (weather.forecast_temp_c + weather.jfk_temp_c) / 2
    dew = (weather.forecast_dewpoint_c + weather.jfk_dewpoint_c) / 2
    weather["heating_deg"] = (18 - t).clip(lower=0)
    weather["cooling_deg"] = (t - 18).clip(lower=0)
    weather["temp_x_dew"] = t * dew
    for h in range(24):
        weather[f"temp_hour_{h}"] = (hour == h) * t
    return {"history": basic, "weather": pd.concat([basic, weather], axis=1)}


def estimator(name):
    family, value = name.split("_")
    if family == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=float(value)))
    return HistGradientBoostingRegressor(max_leaf_nodes=int(value), max_iter=160, learning_rate=.06,
                                         l2_regularization=2, early_stopping=False, random_state=6893)


def fit_predict(x, y, candidate, train, evaluation):
    fitted = estimator(candidate).fit(x.loc[train], y.loc[train])
    return np.maximum(0, fitted.predict(x.loc[evaluation]))


def common_support(y, market, designs):
    return (designs["weather"].notna().all(axis=1) & y.notna()
            & market[["da_usd_mwh", "rt_usd_mwh"]].notna().all(axis=1))


def masks(y, market, common, evaluation_year, *, evaluation_labels_due=None):
    local_year = y.index.tz_convert(TZ).year
    next_cut = market.decision_utc.loc[local_year == evaluation_year].min()
    training = common & (local_year < evaluation_year) & (y.index + HOUR <= next_cut)
    evaluation = common & (local_year == evaluation_year)
    if evaluation_labels_due is not None:
        evaluation &= y.index + HOUR <= evaluation_labels_due
    return training, evaluation, next_cut


def selection(trials, arm, ridge_only=False):
    scores = trials[trials.arm.eq(arm)]
    if ridge_only:
        scores = scores[scores.candidate.str.startswith("ridge")]
    return scores.loc[scores.mae_kwh.idxmin(), "candidate"]


def decision_run(panel, market):
    y = panel.actual_kwh
    designs = features(y, market, strict_cutoff=False)
    common = common_support(y, market, designs)
    train, test, cutoff = masks(y, market, common, 2022)
    training, validation, validation_cut = masks(y, market, common, 2021, evaluation_labels_due=cutoff)
    rows = []
    for arm, x in designs.items():
        for candidate in CANDIDATES:
            p = fit_predict(x, y, candidate, training, validation)
            rows.append(dict(arm=arm, candidate=candidate, fit_hours=int(training.sum()),
                             validation_hours=int(validation.sum()),
                             last_label_end_utc=y[training].index[-1]+HOUR,
                             last_validation_label_end_utc=y[validation].index[-1]+HOUR,
                             selection_deadline_utc=cutoff,
                             first_purchase_utc=validation_cut, mae_kwh=np.abs(y[validation]-p).mean()))
    trials = pd.DataFrame(rows)
    published = pd.DataFrame(y.loc[test]).join(market[["da_usd_mwh", "rt_usd_mwh", "decision_utc",
                                                       "cycle_utc", "jfk_cycle_utc"]])
    published["weekly"] = designs["history"].loc[test, "lag_168"]
    choices = {}
    for arm in ARMS:
        choices[arm] = selection(trials, arm)
        choices[arm+"_ridge"] = selection(trials, arm, True)
        cache = {}
        for variant in (arm, arm+"_ridge"):
            model = choices[variant]
            if model not in cache:
                cache[model] = fit_predict(designs[arm], y, model, train, test)
            published[variant] = cache[model]
    info = dict(models=choices, design_sha256=hashlib.sha256((DATA/"design.json").read_bytes()).hexdigest(),
                validation_year=2021, evaluation_year=2022, fit_hours=int(train.sum()),
                validation_hours=int(validation.sum()), last_validation_label_end_utc=(y[validation].index[-1]+HOUR).isoformat(),
                last_label_end_utc=(y[train].index[-1]+HOUR).isoformat(), first_purchase_utc=cutoff.isoformat())
    coverage = []
    for year in range(2019,2023):
        iy = y.index.tz_convert(TZ).year == year
        coverage.append(dict(year=year, nominal_hours=int(iy.sum()), valid_register_hours=int(y[iy].notna().sum()),
                             common_target_and_predictor_hours=int((iy & common).sum())))
    return published, trials, info, pd.DataFrame(coverage)


def scores(p, models=MODELS, pairs=(("history", "weather"), ("history_ridge", "weather_ridge"), ("weekly", "weather"))):
    days = p.index.tz_convert(TZ).tz_localize(None).normalize()
    calendar_hours = pd.date_range("2022-01-01", "2023-01-01", tz=TZ, inclusive="left", freq="h")
    civil = calendar_hours.tz_localize(None).normalize()
    expected = pd.Series(1,index=civil).groupby(level=0).sum()
    covered = p.groupby(days).size().reindex(expected.index).fillna(0)
    dates = expected.index
    complete = covered.eq(expected)
    daily = pd.DataFrame(dict(expected_hours=expected, matched_hours=covered.astype(int), complete=complete))
    daily["actual_kwh"] = p.actual_kwh.groupby(days).sum().reindex(dates)
    actual_peak = p.actual_kwh.groupby(days).max().reindex(dates).where(complete)
    metrics = []
    for model in models:
        error = p[model] - p.actual_kwh
        cost = (p.da_usd_mwh*p[model] + p.rt_usd_mwh*(p.actual_kwh-p[model])) / 1000
        peak_error = p[model].groupby(days).max().reindex(dates).sub(actual_peak).abs()
        daily[model+"_abs_kwh"] = error.abs().groupby(days).sum().reindex(dates)
        daily[model+"_cost_usd"] = cost.groupby(days).sum().reindex(dates)
        daily[model+"_peak_err_kw"] = peak_error
        metrics.append(dict(model=model, matched_hours=len(p), complete_days=int(complete.sum()),
                            mae_kwh=error.abs().mean(), rmse_kwh=np.sqrt((error**2).mean()),
                            daily_peak_mae_kw=peak_error.mean(), cost_usd=cost.sum(),
                            matched_mwh=p.actual_kwh.sum()/1000))
    # Sample whole calendar blocks, retaining missing dates inside the sampled block.
    rng = np.random.default_rng(6893)
    n = len(dates)
    starts = rng.integers(n, size=(4000, (n+6)//7))
    draws = ((starts[:, :, None]+np.arange(7)) % n).reshape(4000,-1)[:, :n]
    comparisons = []
    for reference, candidate in pairs:
        for name, suffix, exposure in (("hourly_mae_gain_kwh", "abs_kwh", daily.matched_hours),
                                      ("daily_peak_mae_gain_kw", "peak_err_kw", daily.complete),
                                      ("procurement_saving_usd_per_mwh", "cost_usd", daily.actual_kwh / 1000)):
            num = (daily[reference+"_"+suffix] - daily[candidate+"_"+suffix]).fillna(0).to_numpy()
            den = exposure.fillna(0).to_numpy(dtype=float)
            resampled = num[draws].sum(axis=1) / den[draws].sum(axis=1)
            lo, hi = np.quantile(resampled,[.025,.975])
            comparisons.append(dict(reference=reference, candidate=candidate, metric=name, gain=num.sum()/den.sum(),
                                    lower95=lo, upper95=hi))
    daily.index.name = "local_date"
    return pd.DataFrame(metrics), pd.DataFrame(comparisons), daily


def check(out):
    panel, market = load()
    p = pd.read_parquet(out/"predictions.parquet")
    info = json.loads((out/"selection.json").read_text())
    trials = pd.read_csv(out/"validation.csv")
    if info["design_sha256"] != hashlib.sha256((DATA/"design.json").read_bytes()).hexdigest():
        raise ValueError("Frozen design checksum changed")
    if info["models"] != {variant: selection(trials, variant.split("_")[0], variant.endswith("ridge"))
                           for variant in ("history","weather","history_ridge","weather_ridge")}:
        raise ValueError("Stored choice differs from validation MAE")
    if not (pd.Timestamp(info["last_label_end_utc"]) <= pd.Timestamp(info["first_purchase_utc"]) <= p.decision_utc.min()):
        raise ValueError("Final fit includes data beyond purchase cutoff")
    y = panel.actual_kwh
    good = y.notna()
    np.testing.assert_allclose(panel.loc[good,[g+"_kwh" for g in GROUPS]].sum(axis=1), y[good], rtol=0, atol=.0781)
    if not good.equals(panel.valid_quarters.eq(4)):
        raise ValueError("Partial or invalid energy hour in targets")
    designs = features(y, market, strict_cutoff=False)
    common = common_support(y, market, designs)
    year_groups = panel.index.tz_convert(TZ).year
    coverage = pd.read_csv(out / "coverage.csv").set_index("year")
    raw_coverage = pd.read_csv(DATA / "coverage.csv").set_index("year")
    np.testing.assert_array_equal(coverage.index, sorted(set(year_groups)))
    np.testing.assert_array_equal(coverage.nominal_hours, good.groupby(year_groups).size())
    np.testing.assert_array_equal(coverage.valid_register_hours, good.groupby(year_groups).sum())
    np.testing.assert_array_equal(coverage.common_target_and_predictor_hours, common.groupby(year_groups).sum())
    np.testing.assert_array_equal(raw_coverage.valid_register_hours, coverage.valid_register_hours)
    np.testing.assert_array_equal(raw_coverage.valid_quarters, panel.valid_quarters.groupby(year_groups).sum())
    excluded = raw_coverage.filter(like="excluded_").sum(axis=1)
    np.testing.assert_array_equal(raw_coverage.nominal_quarters, raw_coverage.valid_quarters + excluded)
    if list(zip(trials.arm, trials.candidate)) != [(arm, model) for arm in ARMS for model in CANDIDATES]:
        raise ValueError("Validation ledger does not contain each predeclared candidate once")
    # Derive the first 2022 order independently from the calendar, for both fitting and model selection.
    selection_deadline = pd.Timestamp("2021-12-31 04:00", tz=TZ).tz_convert("UTC")
    for year in (2021,2022):
        train, eval_mask, cutoff = masks(y, market, common, year,
                                        evaluation_labels_due=selection_deadline if year == 2021 else None)
        if year==2021 and (not (trials.validation_hours==eval_mask.sum()).all() or not (trials.fit_hours==train.sum()).all()):
            raise ValueError("Validation rows do not match common input support")
        if year == 2021:
            if not (pd.to_datetime(trials.first_purchase_utc, utc=True) == cutoff).all():
                raise ValueError("Validation purchase cutoff mismatch")
            latest_label = y[train].index[-1] + HOUR
            if not (pd.to_datetime(trials.last_label_end_utc, utc=True) == latest_label).all():
                raise ValueError("Validation final label time mismatch")
            latest_validation = y[eval_mask].index[-1] + HOUR
            if not (pd.to_datetime(trials.last_validation_label_end_utc, utc=True) == latest_validation).all():
                raise ValueError("Model selection used an inconsistent final validation label")
            if (not (pd.to_datetime(trials.selection_deadline_utc, utc=True) == selection_deadline).all()
                    or latest_validation > selection_deadline
                    or pd.Timestamp(info["last_validation_label_end_utc"]) != latest_validation
                    or info["validation_hours"] != eval_mask.sum()):
                raise ValueError("Model selection used labels beyond its publication deadline")
        if year==2022:
            pd.testing.assert_index_equal(p.index, panel.index[eval_mask])
            if train.sum()!=info["fit_hours"] or cutoff!=pd.Timestamp(info["first_purchase_utc"]):
                raise ValueError("Final training cutoff or row count mismatch")
    np.testing.assert_array_equal(p.actual_kwh, y.loc[p.index])
    np.testing.assert_array_equal(p.weekly, y.shift(168).loc[p.index])
    for c in ("rt_usd_mwh","da_usd_mwh","decision_utc","cycle_utc","jfk_cycle_utc"):
        pd.testing.assert_series_equal(p[c], market.loc[p.index,c])
    # Mutating labels that finish after a purchase must leave all features at that origin identical.
    for date in ("2022-03-13","2022-07-06","2022-11-06"):
        selected = y.index.tz_convert(TZ).strftime("%Y-%m-%d") == date
        cutoff = market.decision_utc.loc[selected].iloc[0]
        altered = y.copy()
        altered.loc[y.index+HOUR > cutoff] = 1e7
        changed = features(altered, market, strict_cutoff=False)
        for arm in ARMS:
            pd.testing.assert_frame_equal(changed[arm].loc[selected],designs[arm].loc[selected])
    metrics, paired, daily = scores(p)
    for name, expected in (("metrics",metrics),("paired",paired),("daily",daily.reset_index())):
        disk = pd.read_csv(out/f"{name}.csv",parse_dates=["local_date"] if name=="daily" else None)
        pd.testing.assert_frame_equal(expected,disk,rtol=1e-10,atol=1e-8)
    for model in MODELS:
        # Settle as RT-only delivery plus the hedge spread, independently of the published cash-flow formula.
        rt_only = np.dot(p.actual_kwh,p.rt_usd_mwh)/1000
        independently_settled = rt_only + np.dot(p[model],p.da_usd_mwh-p.rt_usd_mwh)/1000
        np.testing.assert_allclose(metrics.set_index("model").at[model,"cost_usd"], independently_settled)
    print(f"Verified {len(panel):,} hourly slots, {len(p):,} paired 2022 hours, {int(daily.complete.sum())} full days, both forecast issue clocks and the settlement ledger.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if not args.check:
            panel, market = load()
            p, validation, info, coverage = decision_run(panel,market)
            metrics, paired, daily = scores(p)
            args.output.mkdir(parents=True, exist_ok=True)
            p.to_parquet(args.output/"predictions.parquet", compression="zstd")
            (args.output/"selection.json").write_text(json.dumps(info,indent=2)+"\n")
            for name, frame in (("validation",validation),("metrics",metrics),("paired",paired),
                                ("coverage",coverage),("daily",daily.reset_index())):
                frame.to_csv(args.output/f"{name}.csv",index=False)
            print(metrics.to_string(index=False))
        check(args.output)


if __name__ == "__main__":
    main()
