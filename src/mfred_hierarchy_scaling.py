"""Directly forecast nested MFRED portfolios and settle their purchases at Zone J prices."""

import numpy as np
import pandas as pd
from scipy.linalg import svd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import mfred
from .mfred_data import GCOUNT, GROUPS, HOMES, TZ


SIZES = (1, 2, 4, 8, 13, 26)
ALPHAS = (1., 100., 1000.)
SEED = 6893
DRAWS = 4000
ARMS = ("history", "weather")
METER_FEATURES = ["lag_48", "lag_168", "lag_336", "latest_hour", "latest_24h_mean"]


def rosters():
    """Rotate a seeded permutation. Every group appears equally often at each size."""
    ring = np.random.default_rng(SEED).permutation(GROUPS)
    rows = []
    for size in SIZES:
        count = 1 if size == len(ring) else len(ring)
        for start in range(count):
            names = np.roll(ring, -start)[:size]
            rows.append(dict(groups=size, apartments=size * GCOUNT, rotation=start,
                             portfolio_id=f"g{size:02}_r{start:02}", members=" ".join(names)))
    return pd.DataFrame(rows)


def stage_dates(market, common):
    years = market.index.tz_convert(TZ).year
    ends = market.index + mfred.HOUR
    val_cut = market.loc[years == 2021, "decision_utc"].min()
    test_cut = market.loc[years == 2022, "decision_utc"].min()
    masks = [common & (years <= 2020) & (ends < val_cut),
             common & (years == 2021) & (ends < test_cut),
             common & (years <= 2021) & (ends < test_cut),
             common & (years == 2022)]
    return tuple(np.flatnonzero(mask) for mask in masks), (val_cut, test_cut)


def ridge_predictions(x, y, fit, score, alphas, *, min_scale=None):
    """Share one thin SVD across penalties, including for redundant calendar columns."""
    alphas = np.asarray(alphas, dtype=float)
    if alphas.ndim != 1 or not len(alphas) or not np.isfinite(alphas).all() or np.any(alphas <= 0):
        raise ValueError("Expected a nonempty vector of positive penalties")
    scaler = StandardScaler()
    scaler.fit(x[fit])
    if min_scale is not None:
        floor = np.asarray(min_scale, float)
        if floor.shape != scaler.scale_.shape or not np.isfinite(floor).all() or (floor < 0).any():
            raise ValueError("Expected one nonnegative scale floor per feature")
        scaler.scale_ = np.maximum(scaler.scale_, floor)
    train = scaler.transform(x[fit])
    evaluate = scaler.transform(x[score])
    intercept = y[fit].mean()
    u, singular, vt = svd(train, full_matrices=False, check_finite=True)
    proj = u.T @ (y[fit] - intercept)
    betas = vt.T @ ((singular * proj)[:, None] / (singular[:, None] ** 2 + alphas))
    return np.maximum(0., evaluate @ betas + intercept)


def calendar_2022(index):
    calendar = pd.date_range("2022-01-01", "2023-01-01", freq="h", tz=TZ, inclusive="left")
    dates = calendar.tz_localize(None).normalize()
    expected = pd.Series(1, index=dates).groupby(level=0).sum()
    codes = expected.index.get_indexer(index.tz_convert(TZ).tz_localize(None).normalize())
    if (codes < 0).any():
        raise ValueError("Scaling evaluation must be within 2022 local dates.")
    matched = np.bincount(codes, minlength=len(expected))
    return expected, codes, matched


def daily_settlement(calendar, y, forecasts, prices, row):
    expected, codes, matched = calendar
    complete = matched == expected.to_numpy()
    days = pd.DataFrame(dict(local_date=expected.index, expected_hours=expected, matched_hours=matched,
                             complete_day=complete, groups=row.groups, portfolio_id=row.portfolio_id))
    def total(values):
        return np.bincount(codes, weights=values, minlength=len(expected))

    def peak(values):
        maximum = np.zeros(len(expected))
        np.maximum.at(maximum, codes, values)
        return np.where(complete, maximum, np.nan)

    days["actual_kwh"] = total(y)
    days["actual_daily_peak_kw"] = peak(y)
    da, rt = prices.T
    for arm, q in forecasts.items():
        error = q - y
        days[arm + "_abs_kwh"] = total(np.abs(error))
        days[arm + "_squared_kwh2"] = total(error ** 2)
        days[arm + "_peak_error_kw"] = np.abs(peak(q) - days.actual_daily_peak_kw)
        days[arm + "_cost_usd"] = total((da * q + rt * (y - q)) / 1000)
    # On fixed demand, the entire cost contrast is a spread times a purchase difference.
    alternative = total((forecasts["weather"] - forecasts["history"]) * (rt - da) / 1000)
    np.testing.assert_allclose(days.history_cost_usd - days.weather_cost_usd, alternative, atol=1e-8, rtol=0)
    return days.reset_index(drop=True)


def fit_portfolios(panel, market, common, point_weather):
    membership = rosters()
    (initial, validation, refit, test), (val_cut, test_cut) = stage_dates(market, common)
    if not point_weather.index.equals(panel.index):
        raise ValueError("Weather features and meters must have identical hourly indices.")
    history = mfred.features(panel.actual_kwh, market, strict_cutoff=True)["history"]
    # The purchase exists whenever the design is available at the bidding clock.
    # Restrict the settled ledger to complete meter deliveries only after issue.
    available = history.notna().all(axis=1) & point_weather.notna().all(axis=1)
    issue = np.flatnonzero(available & (panel.index.tz_convert(TZ).year == 2022))
    scored = np.searchsorted(issue, test)
    np.testing.assert_array_equal(issue[scored], test)
    shared = history.drop(columns=METER_FEATURES)
    if set(shared).intersection(point_weather) or set(METER_FEATURES).intersection(point_weather):
        raise ValueError("Expected exogenous-only point weather features.")
    shared = shared.to_numpy(dtype=float)
    weather = point_weather.to_numpy(dtype=float)
    # Each published group channel already represents 15 apartments.
    meters = panel[[label + "_kwh" for label in GROUPS] + ["actual_kwh"]].copy()
    meters.columns = GROUPS + ["total"]
    latest = pd.DatetimeIndex(market.decision_utc) - 2 * mfred.HOUR
    lagged = [meters.shift(hours).to_numpy() for hours in (48, 168, 336)]
    lagged.extend((meters.reindex(latest).to_numpy(),
                   meters.rolling(24).mean().reindex(latest).to_numpy()))
    np.testing.assert_allclose(np.column_stack([x[:, -1] for x in lagged]), history[METER_FEATURES], equal_nan=True)
    calendar = calendar_2022(panel.index[test])
    prices = market.iloc[test][["da_usd_mwh", "rt_usd_mwh"]].to_numpy()
    daily, tuning = [], []
    for row in membership.itertuples(index=False):
        # The 390-apartment reference uses its independently rounded published grand register.
        names = ["total"] if row.groups == len(GROUPS) else row.members.split()
        ix = meters.columns.get_indexer(names)
        y = meters.to_numpy()[:, ix].sum(axis=1)
        lags = np.column_stack([a[:, ix].sum(axis=1) for a in lagged])
        basic = np.column_stack((shared, lags))
        predictions = {}
        for arm in ARMS:
            x = basic if arm == "history" else np.column_stack((basic, weather))
            candidates = ridge_predictions(x, y, initial, validation, ALPHAS)
            maes = np.abs(candidates - y[validation, None]).mean(axis=0)
            selected = int(maes.argmin())
            for j, alpha in enumerate(ALPHAS):
                tuning.append(dict(portfolio_id=row.portfolio_id, groups=row.groups, arm=arm, alpha=alpha,
                                   validation_mae_kwh=maes[j], selected=j == selected, fit_hours=len(initial),
                                   validation_hours=len(validation), refit_hours=len(refit), issued_2022_hours=len(issue),
                                   first_validation_purchase_utc=val_cut, first_test_purchase_utc=test_cut,
                                   initial_last_label_end_utc=panel.index[initial[-1]] + mfred.HOUR,
                                   selection_last_label_end_utc=panel.index[validation[-1]] + mfred.HOUR,
                                   refit_last_label_end_utc=panel.index[refit[-1]] + mfred.HOUR))
            purchase = ridge_predictions(x, y, refit, issue, [ALPHAS[selected]])[:, 0]
            predictions[arm] = purchase[scored]
        daily.append(daily_settlement(calendar, y[test], predictions, prices, row))
    return membership, pd.DataFrame(tuning), pd.concat(daily, ignore_index=True)


def block_weights(n):
    starts = np.random.default_rng(SEED).integers(n, size=(DRAWS, (n + 6) // 7))
    dates = ((starts[:, :, None] + np.arange(7)) % n).reshape(DRAWS, -1)[:, :n]
    return np.vstack((np.ones(n), [np.bincount(draw, minlength=n) for draw in dates]))


def summarize(daily):
    weights = block_weights(365)
    summary, curves = [], []
    # Calendar-day values are averages across rosters. Every bootstrap replicate
    # draws the same full NY calendar for every portfolio size and both policies.
    for size in SIZES:
        sample = daily[daily.groups == size]
        days = sample.groupby("local_date").mean(numeric_only=True).fillna(0.)
        if len(days) != 365:
            raise ValueError("The full 2022 calendar must be present.")
        sums = pd.DataFrame(weights @ days.to_numpy(), columns=days.columns)
        mwh = sums.actual_kwh / 1000
        row = dict(groups=size, apartments=GCOUNT * size, portfolios=sample.portfolio_id.nunique(),
                   matched_hours=int(sums.matched_hours.iloc[0]), complete_days=int(sums.complete_day.iloc[0]),
                   mean_portfolio_matched_mwh=mwh.iloc[0], bootstrap_draws=DRAWS, block_days=7)
        stats = {}
        for arm in ARMS:
            avg_error = sums[arm + "_abs_kwh"] / sums.matched_hours
            rmse = np.sqrt(sums[arm + "_squared_kwh2"] / sums.matched_hours)
            stats[arm + "_hourly_nmae_pct"] = 100 * sums[arm + "_abs_kwh"] / sums.actual_kwh
            stats[arm + "_hourly_cvrmse_pct"] = 100 * rmse * sums.matched_hours / sums.actual_kwh
            stats[arm + "_peak_nmae_pct"] = 100 * sums[arm + "_peak_error_kw"] / sums.actual_daily_peak_kw
            row[arm + "_hourly_mae_kwh_per_apartment"] = avg_error.iloc[0] / row["apartments"]
            row[arm + "_peak_mae_kw_per_apartment"] = sums[arm + "_peak_error_kw"].iloc[0] / row["complete_days"] / row["apartments"]
            row[arm + "_mean_portfolio_cost_usd"] = sums[arm + "_cost_usd"].iloc[0]
            row[arm + "_cost_usd_per_mwh"] = (sums[arm + "_cost_usd"] / mwh).iloc[0]
        for metric in ("hourly_nmae", "peak_nmae"):
            stats["weather_" + metric + "_gain_pp"] = stats["history_" + metric + "_pct"] - stats["weather_" + metric + "_pct"]
        stats["weather_saving_usd_per_mwh"] = (sums.history_cost_usd - sums.weather_cost_usd) / mwh
        if size == 1:
            single_group_saving = stats["weather_saving_usd_per_mwh"]
        stats["weather_saving_vs_15_apartments_usd_per_mwh"] = stats["weather_saving_usd_per_mwh"] - single_group_saving
        for metric, trajectory in stats.items():
            row[metric] = trajectory.iloc[0]
            row[metric + "_lo95"], row[metric + "_hi95"] = np.quantile(trajectory.iloc[1:], [.025, .975])
        curves.append({k: v for k, v in stats.items() if k.endswith("_pct")})
        summary.append(row)
    # Descriptive power-law exponent E(N) proportional to N^-beta across these six sizes.
    x = np.log(np.asarray(SIZES) * GCOUNT)
    centered = x - x.mean()
    fits = []
    for metric in curves[0]:
        log_errors = np.log(np.column_stack([row[metric] for row in curves]))
        beta = -(log_errors @ centered) / (centered @ centered)
        lo, hi = np.quantile(beta[1:], [.025, .975])
        fits.append(dict(metric=metric, decay_exponent=beta[0], lower95=lo, upper95=hi,
                         sizes=len(SIZES), bootstrap_draws=DRAWS, block_days=7))
    return pd.DataFrame(summary), pd.DataFrame(fits)


def run_scaling(panel, market, common, out, point_weather=None):
    if point_weather is None:
        from .mfred_hierarchy_weather import prepare_weather
        point_weather = prepare_weather(market)["point"]
    with threadpool_limits(limits=2):
        membership, validation, daily = fit_portfolios(panel, market, common, point_weather)
        scores, exponents = summarize(daily)
    out.mkdir(parents=True, exist_ok=True)
    membership.to_csv(out / "scaling_members.csv", index=False)
    validation.to_csv(out / "scaling_validation.csv", index=False)
    daily.to_parquet(out / "scaling_daily.parquet", index=False, compression="zstd")
    scores.to_csv(out / "scaling.csv", index=False)
    exponents.to_csv(out / "scaling_fit.csv", index=False)
    return scores


def check_scaling(panel, market, common, out, point_weather=None):
    members = pd.read_csv(out / "scaling_members.csv")
    pd.testing.assert_frame_equal(members, rosters())
    for size, rows in members.groupby("groups"):
        group_counts = rows.members.str.split().explode().value_counts()
        assert set(group_counts.index) == set(GROUPS)
        assert (group_counts == (size if size < len(GROUPS) else 1)).all()
    t = pd.read_csv(out / "scaling_validation.csv")
    selected = t.loc[t.selected]
    assert len(selected) == 2 * len(members)
    minima = t.loc[t.groupby(["portfolio_id", "arm"], sort=False).validation_mae_kwh.idxmin()]
    np.testing.assert_array_equal(minima.index, selected.index)
    for left, right in (("initial_last_label_end_utc", "first_validation_purchase_utc"),
                        ("refit_last_label_end_utc", "first_test_purchase_utc"),
                        ("selection_last_label_end_utc", "first_test_purchase_utc")):
        assert (pd.to_datetime(t[left], utc=True) < pd.to_datetime(t[right], utc=True)).all()
    daily = pd.read_parquet(out / "scaling_daily.parquet")
    with threadpool_limits(limits=2):
        metrics, fit = summarize(daily)
    pd.testing.assert_frame_equal(metrics, pd.read_csv(out / "scaling.csv"), rtol=1e-11, atol=1e-9)
    pd.testing.assert_frame_equal(fit, pd.read_csv(out / "scaling_fit.csv"), rtol=1e-11, atol=1e-10)
    assert GCOUNT * len(GROUPS) == HOMES == 390
    test = stage_dates(market, common)[0][-1]
    energy = panel.iloc[test]
    days = energy.index.tz_convert(TZ).tz_localize(None).normalize()
    for row in members.itertuples(index=False):
        cols = [g + "_kwh" for g in row.members.split()]
        measured = energy.actual_kwh if row.groups == len(GROUPS) else energy[cols].sum(axis=1, min_count=len(cols))
        recorded = daily[daily.portfolio_id == row.portfolio_id].set_index("local_date")
        np.testing.assert_allclose(measured.groupby(days).sum().reindex(recorded.index, fill_value=0),
                                   recorded.actual_kwh, rtol=0, atol=1e-8)
        np.testing.assert_array_equal(measured.groupby(days).size().reindex(recorded.index, fill_value=0),
                                      recorded.matched_hours)
        peak = measured.groupby(days).max().reindex(recorded.index).where(recorded.complete_day)
        np.testing.assert_allclose(peak, recorded.actual_daily_peak_kw, rtol=0, atol=1e-10, equal_nan=True)
    # Independently refit the 390-apartment pair with sklearn and price the signed deviation.
    if point_weather is None:
        from .mfred_hierarchy_weather import prepare_weather
        point_weather = prepare_weather(market)["point"]
    with threadpool_limits(limits=2):
        _, rebuilt_trials, rebuilt_daily = fit_portfolios(panel, market, common, point_weather)
    dates = [col for col in rebuilt_trials if col.endswith("_utc")]
    stored_trials = t.copy()
    for col in dates:
        stored_trials[col] = pd.to_datetime(stored_trials[col], utc=True)
    pd.testing.assert_frame_equal(rebuilt_trials, stored_trials, rtol=1e-10, atol=1e-8)
    pd.testing.assert_frame_equal(rebuilt_daily, daily, rtol=1e-10, atol=1e-8)
    full = metrics.iloc[-1]
    y = panel.actual_kwh
    base = mfred.features(y, market, strict_cutoff=True)["history"]
    fit_rows, score_rows = stage_dates(market, common)[0][2:]
    for arm in ARMS:
        x = base if arm == "history" else pd.concat([base, point_weather], axis=1)
        alpha = selected.loc[(selected.groups == len(GROUPS)) & (selected.arm == arm), "alpha"].item()
        model = mfred.estimator(f"ridge_{int(alpha)}")
        with threadpool_limits(limits=2):
            model.fit(x.iloc[fit_rows], y.iloc[fit_rows])
            q = np.maximum(0., model.predict(x.iloc[score_rows]))
        E = y.iloc[score_rows].to_numpy()
        prices = market.iloc[score_rows]
        cost = (E @ prices.rt_usd_mwh + q @ (prices.da_usd_mwh - prices.rt_usd_mwh)) / 1000
        np.testing.assert_allclose(cost, full[arm + "_mean_portfolio_cost_usd"], rtol=0, atol=1e-6)
        np.testing.assert_allclose(100 * np.abs(E - q).sum() / E.sum(), full[arm + "_hourly_nmae_pct"], atol=1e-9)
    return metrics
