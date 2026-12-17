"""Causal two-airport forecast uncertainty, thermal memory and measured-load ablations.

Taylor and Buizza (2002) motivate integrating nonlinear load response over uncertain
weather. Here a Gaussian approximation uses past MOS verification and the issued LGA/JFK
temperature spread. The 24/72-hour temperature histories follow Wang, Liu and Hong (2016).
"""

import numpy as np
import pandas as pd
from scipy.special import ndtr

from . import mfred
from .mfred_hierarchy_weather_inputs import DEST

ARMS = ("point", "soft", "point_inertia", "soft_inertia")
HOUR = mfred.HOUR
OBS_FIELDS = ["lga_temp_c", "jfk_temp_c", "lga_report_utc", "jfk_report_utc"]
MEMORY = [
    "known_24h_degree_hours",
    "known_72h_degree_hours",
    "memory_24h_degree_hours",
    "memory_72h_degree_hours",
]


def expected_hinges(mean, sigma):
    """First and second positive-part moments in degrees C and degrees C squared."""
    mu, sd = np.broadcast_arrays(np.asarray(mean, dtype=float), np.asarray(sigma, dtype=float))
    if (sd < 0).any():
        raise ValueError("Temperature uncertainty must be nonnegative")

    def terms(threshold):
        delta = mu - threshold
        z = delta / np.where(sd == 0, 1.0, sd)
        return delta, ndtr(z), np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)

    d, cdf, pdf = terms(18.0)
    g, cdf2, pdf2 = terms(22.0)
    warm = np.where(sd == 0, np.maximum(d, 0.0), d * cdf + sd * pdf)
    hot = np.where(sd == 0, np.maximum(g, 0.0) ** 2, (g * g + sd * sd) * cdf2 + g * sd * pdf2)
    return np.maximum(warm, 0.0), np.maximum(hot, 0.0)


def weather_details(market, observations=None):
    """Return delivery-hour predictors and source clocks available at the 04:00 order."""
    obs = pd.read_parquet(DEST, columns=OBS_FIELDS) if observations is None else observations
    idx = market.index
    if not idx.is_unique or not idx.is_monotonic_increasing:
        raise ValueError("Expected ordered unique target hours")
    dates = idx.tz_convert(mfred.TZ).tz_localize(None).normalize()
    issue = (dates - pd.Timedelta(days=1) + 4 * HOUR).tz_localize(mfred.TZ).tz_convert("UTC")
    if not pd.DatetimeIndex(market.decision_utc).equals(issue):
        raise ValueError("Wrong 04:00 local decision clock")
    grid = pd.date_range(idx.min() - 65 * 24 * HOUR, idx.max(), freq="h", name="timestamp_utc")
    fields = ["forecast_temp_c", "jfk_temp_c", "cycle_utc", "jfk_cycle_utc"]
    archive = pd.read_parquet(mfred.MARKET, columns=fields)
    forecasts = archive.reindex(grid)
    forecasts.loc[idx, fields] = market.loc[idx, fields]
    forecast_t = forecasts[["forecast_temp_c", "jfk_temp_c"]].mean(axis=1, skipna=False)
    spread = (forecasts.forecast_temp_c - forecasts.jfk_temp_c).abs()
    releases = forecasts[["cycle_utc", "jfk_cycle_utc"]].max(axis=1) + 6 * HOUR
    if market[fields].isna().any().any() or not (releases.loc[idx] < issue).all():
        raise ValueError("MOS cycle unavailable before purchase")
    obs = obs.reindex(grid)
    for name in ("lga_report_utc", "jfk_report_utc"):
        reports = obs[name].dropna()
        if not (reports.dt.floor("h") == reports.index).all():
            raise ValueError("Observation assigned to an incorrect verification hour")
    verifying = obs[["lga_temp_c", "jfk_temp_c"]].mean(axis=1, skipna=False)
    error = verifying - forecast_t
    valid = error.notna() & spread.notna()
    if (valid & (releases.isna() | (releases >= grid))).any():
        raise ValueError("MOS verification requires a forecast issued before delivery")
    # Estimate E[(e-mean(e))^2 | spread] = a + b * spread^2 from the preceding
    # 60 days. Nonnegative least squares for two moments prevents negative variances.
    x = spread.pow(2).where(valid)
    e = error.where(valid)
    stats = pd.DataFrame(dict(e=e, e2=e * e, x=x, x2=x * x, xe=x * e, xe2=x * e * e))
    mean = stats.rolling(60 * 24, min_periods=7 * 24).mean()
    var = mean.e2 - mean.e.pow(2)
    cov = mean.xe2 - mean.x * mean.e2 - 2 * mean.e * (mean.xe - mean.x * mean.e)
    b = (cov / (mean.x2 - mean.x.pow(2)).clip(lower=1e-10)).clip(lower=0)
    # When the intercept constraint binds, refit the slope through the origin.
    no_intercept = (mean.xe2 - 2 * mean.e * mean.xe + mean.e.pow(2) * mean.x) / mean.x2.clip(
        lower=1e-10
    )
    b = b.where(var >= b * mean.x, no_intercept.clip(lower=0))
    a = (var - b * mean.x).clip(lower=0)
    end = issue - 2 * HOUR
    result = pd.DataFrame(index=idx)
    result["decision_utc"] = issue
    result["forecast_mean_c"] = forecast_t.reindex(idx)
    result["airport_spread_c"] = spread.reindex(idx)
    result["sigma_c"] = np.sqrt(
        np.maximum(
            0.25**2,
            a.reindex(end).to_numpy() + b.reindex(end).to_numpy() * result.airport_spread_c.pow(2),
        )
    )
    result["verification_count"] = valid.rolling(60 * 24, min_periods=1).sum().reindex(end).to_numpy()
    reports = obs[["lga_report_utc", "jfk_report_utc"]].max(axis=1).where(valid)
    result["last_observation_utc"] = reports.ffill().reindex(end).array
    result["mos_available_utc"] = releases.reindex(idx)
    # Last eligible report falls in the hour starting C-2h; assume one hour of
    # dissemination latency after the station report before using it.
    known = result.last_observation_utc.notna()
    if not (result.loc[known, "last_observation_utc"] + HOUR < result.loc[known, "decision_utc"]).all():
        raise ValueError("Unreleased METAR verification used in uncertainty fitting")

    # A trailing delivery-hour exposure includes measured temperatures up to the
    # purchase cutoff and already-issued forecasts for the remainder of the path.
    # 1-hour UTC grid preserves both hours of the autumn DST transition.
    forecast = forecast_t.to_numpy()
    observed = verifying.to_numpy()
    pos = grid.get_indexer(idx)
    last = grid.get_indexer(end)
    columns = pos[:, None] - np.arange(72)
    if columns.min() < 0 or last.min() < 0:
        raise ValueError("Missing 72-hour weather history")
    source_obs = (columns <= last[:, None]) & np.isfinite(observed[columns])
    issue_ns = issue.as_unit("ns").asi8
    release_ns = pd.DatetimeIndex(releases).as_unit("ns").asi8
    use_forecast = ~source_obs & np.isfinite(forecast[columns])
    if (use_forecast & (release_ns[columns] >= issue_ns[:, None])).any():
        raise ValueError("Later-issued weather in delivery trajectory")
    degree = np.maximum(0, np.where(source_obs, observed[columns], forecast[columns]) - 18)
    obs_degree = (verifying - 18).clip(lower=0)
    for hours in (24, 72):
        # Scale the observed average to degree-hours when occasional reports are absent.
        result[f"known_{hours}h_degree_hours"] = (
            hours * obs_degree.rolling(hours, min_periods=3 * hours // 4).mean().reindex(end).to_numpy()
        )
        result[f"memory_{hours}h_degree_hours"] = degree[:, :hours].sum(axis=1)
    return result


def prepare_weather(market, details=None):
    details = weather_details(market) if details is None else details
    fields = [
        "forecast_temp_c",
        "forecast_dewpoint_c",
        "lga_cloud_fraction",
        "lga_wind_kt",
        "jfk_temp_c",
        "jfk_dewpoint_c",
        "jfk_cloud_fraction",
        "jfk_wind_kt",
    ]
    common = market[fields].copy()
    mean = details.forecast_mean_c
    common["heating_deg"] = (18 - mean).clip(lower=0)
    common["temp_x_dew"] = mean * (common.forecast_dewpoint_c + common.jfk_dewpoint_c) / 2
    local = market.index.tz_convert(mfred.TZ)
    evening = np.asarray((local.hour >= 17) & (local.hour <= 21))
    for h in range(24):
        common[f"temp_hour_{h}"] = (local.hour == h) * mean
    moments = dict(
        point=((mean - 18).clip(lower=0), (mean - 22).clip(lower=0).pow(2)),
        soft=expected_hinges(mean, details.sigma_c),
    )
    designs = {}
    for name, (warm, hot) in moments.items():
        design = common.assign(
            cooling_deg=warm,
            hot22_squared=hot,
            evening_cooling=warm * evening,
            evening_hot22_squared=hot * evening,
        )
        designs[name] = design
        designs[name + "_inertia"] = design.join(details[MEMORY])
    for key, frame in designs.items():
        frame.attrs["weather_arm"] = key
    return {k: designs[k] for k in ARMS}


def check_weather_clock(market):
    from scipy.integrate import quad

    # Degenerate ensembles reproduce both deterministic hinges exactly.
    trial = np.array([2.0, 18.0, 22.0, 30.0])
    first, second = expected_hinges(trial, np.zeros_like(trial))
    np.testing.assert_array_equal(first, np.maximum(0.0, trial - 18.0))
    np.testing.assert_array_equal(second, np.maximum(0.0, trial - 22.0) ** 2)
    for mu, sd in [(16.0, 1.2), (20.0, 2.0), (26.0, 3.0)]:
        moments = expected_hinges(mu, sd)
        for estimate, threshold, order in zip(moments, (18.0, 22.0), (1, 2)):
            exact, _ = quad(
                lambda z: (mu + sd * z - threshold) ** order * np.exp(-z * z / 2) / np.sqrt(2 * np.pi),
                (threshold - mu) / sd,
                np.inf,
            )
            np.testing.assert_allclose(estimate, exact, rtol=1e-10, atol=1e-10)
    obs = pd.read_parquet(DEST)
    original = weather_details(market, obs)
    for date in ("2022-03-13", "2022-07-12", "2022-11-06"):
        take = market.index.tz_convert(mfred.TZ).strftime("%Y-%m-%d") == date
        cutoff = market.loc[take, "decision_utc"].iloc[0]
        changed = obs.copy()
        for station in ("lga", "jfk"):
            too_late = changed[station + "_report_utc"] + HOUR >= cutoff
            changed.loc[too_late, station + "_temp_c"] = 1e5
        altered = market.copy()
        future_mos = altered[["cycle_utc", "jfk_cycle_utc"]].max(axis=1) + 6 * HOUR >= cutoff
        altered.loc[future_mos, ["forecast_temp_c", "jfk_temp_c"]] = 1e5
        pd.testing.assert_frame_equal(weather_details(altered, changed).loc[take], original.loc[take])
        # Independently integrate 24/72 successive physical hours on a DST day.
        hour = market.index[take][-1]
        for window in (24, 72):
            times = pd.date_range(end=hour, periods=window, freq="h")
            temperatures = market.loc[times, ["forecast_temp_c", "jfk_temp_c"]].mean(axis=1)
            known = times <= cutoff - 2 * HOUR
            checked = obs.reindex(times[known])[["lga_temp_c", "jfk_temp_c"]].mean(axis=1, skipna=False)
            temperatures.loc[times[known]] = checked.combine_first(temperatures.loc[times[known]])
            np.testing.assert_allclose(
                original.at[hour, f"memory_{window}h_degree_hours"],
                (temperatures - 18.0).clip(lower=0).sum(),
                rtol=0,
                atol=1e-10,
            )


def describe_arm(study, recipe, stage, arm, choice, y, pred, market):
    local = y.index.tz_convert(mfred.TZ)
    date = local.tz_localize(None).normalize()
    day = pd.DatetimeIndex(date.unique())
    midnight = day.tz_localize(mfred.TZ)
    end = (day + pd.Timedelta(days=1)).tz_localize(mfred.TZ)
    hours = (end - midnight) / HOUR
    peak = pd.DataFrame(dict(actual=y, forecast=pred)).groupby(date).max()
    count = y.groupby(date).count()
    full = count == hours
    summer = np.isin(local.month, [6, 7, 8])
    evening = summer & (local.hour >= 17) & (local.hour <= 21)
    summer_y = y.loc[evening]
    summer_days = date[evening]
    peak_hours = summer_y.groupby(summer_days).idxmax().loc[summer_y.groupby(summer_days).size() == 5]
    err = pred - y
    da, rt = (market.loc[y.index, c] for c in ("da_usd_mwh", "rt_usd_mwh"))
    cost = (pred * da + (y - pred) * rt).sum(min_count=len(y)) / 1000
    return dict(
        study=study,
        recipe=recipe,
        stage=stage,
        year=int(local.year[0]),
        arm=arm,
        selected_on_validation=choice == arm,
        hours=len(y),
        complete_days=int(full.sum()),
        mae_kwh=err.abs().mean(),
        rmse_kwh=np.sqrt(err.pow(2).mean()),
        daily_peak_mae_kw=(peak.forecast[full] - peak.actual[full]).abs().mean(),
        summer_evening_hours=int(evening.sum()),
        summer_evening_bias_kw=err[evening].mean(),
        summer_evening_peak_days=len(peak_hours),
        summer_evening_peak_bias_kw=err.loc[peak_hours].mean(),
        procurement_cost_usd=cost,
    )


def select_weather(panel, market, designs, train_mask, validation_mask):
    """Choose the measured Manhattan aggregate weather recipe solely on 2021 measured aggregate MAE."""
    y = panel.actual_kwh
    known = mfred.features(y, market, strict_cutoff=True)["history"]
    validation = pd.DataFrame(index=y.index[validation_mask])
    for name in ARMS:
        x = known.join(designs[name])
        validation[name] = mfred.fit_predict(x, y, "ridge_100", train_mask, validation_mask)
    return validation.sub(y.loc[validation.index], axis=0).abs().mean().idxmin(), validation


def weather_study(panel, market, designs, train_mask, validation_mask, refit_mask, test_mask):
    from . import residential_contest as rc
    from threadpoolctl import threadpool_limits

    y = panel.actual_kwh
    history = mfred.features(y, market, strict_cutoff=True)["history"]
    diagnostics = weather_details(market).loc[test_mask].copy()
    diagnostics["actual_kwh"] = y[test_mask]
    rows = []
    with threadpool_limits(limits=2):
        for recipe, prefix in [("mfred_ridge", "mf"), ("residential_ridge", "residential")]:
            predictions = {}
            for phase, train, take in [
                ("validation", train_mask, validation_mask),
                ("test", refit_mask, test_mask),
            ]:
                pred = pd.DataFrame(index=y.index[take])
                for name in ARMS:
                    if recipe == "mfred_ridge":
                        x = history.join(designs[name])
                        q = mfred.fit_predict(x, y, "ridge_100", train, take)
                    else:
                        x = rc.uncertainty_design(history, designs[name])
                        _, q = rc.ridge_pred(x, train, take, y.to_numpy(), None)
                    pred[name] = q.clip(0)
                    if phase == "test":
                        diagnostics[prefix + "_" + name] = pred[name]
                predictions[phase] = pred
            val = predictions["validation"]
            choice = val.sub(y.loc[val.index], axis=0).abs().mean().idxmin()
            for phase, pred in predictions.items():
                for name in ARMS:
                    rows.append(
                        describe_arm(
                            "manhattan390",
                            recipe,
                            phase,
                            name,
                            choice,
                            y.loc[pred.index],
                            pred[name],
                            market,
                        )
                    )
    return pd.DataFrame(rows), diagnostics
