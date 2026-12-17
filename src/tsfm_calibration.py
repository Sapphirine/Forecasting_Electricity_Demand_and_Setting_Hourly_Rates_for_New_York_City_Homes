"""Validation-only forecast blends, delayed conformal intervals and signed NYISO settlement."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import eye, hstack

from .hedging import expected_shortfall

TARGET_ALPHA = 0.20
SETTLEMENT_DELAY = pd.Timedelta(hours=24)
HOUR = pd.Timedelta(hours=1)
ROLLING_SCORES = 56 * 24
# Per newly settled hourly miss. All forecasts sharing an order use the same state.
GAMMA = 0.001
KEYS = ["domain", "scale", "series_id", "unit"]
POINTS = ["baseline", "univariate", "weather", "adapted"]
PRICES = ["da_usd_mwh", "rt_usd_mwh"]
TABLES = ("validation_weights", "multiscale_crossover", "conformal_calibration")


def _utc_index(values):
    return pd.DatetimeIndex(pd.to_datetime(values, utc=True)).as_unit("ns")


def _verify_series(frame):
    if frame[KEYS + ["timezone"]].nunique(dropna=False).max() != 1:
        raise ValueError(
            "A forecast trace mixes distinct portfolios, units or timezones"
        )
    stamp = _utc_index(frame.timestamp_utc)
    cut = _utc_index(frame.cutoff_utc)
    zone = frame.timezone.iloc[0]
    expected = (
        (stamp.tz_convert(zone).tz_localize(None).normalize() - pd.Timedelta(hours=20))
        .tz_localize(zone)
        .tz_convert("UTC")
    )
    if (
        not stamp.is_unique
        or not stamp.is_monotonic_increasing
        or not (cut == expected).all()
    ):
        raise ValueError(
            "Forecasts require unique delivery hours and 04:00 on the preceding civil day"
        )
    if (
        "last_meter_end_utc" in frame
        and not (_utc_index(frame.last_meter_end_utc) < cut).all()
    ):
        raise ValueError("A load history crosses its order cutoff")
    if (
        "weather_available_utc" in frame
        and not (_utc_index(frame.weather_available_utc) <= cut).all()
    ):
        raise ValueError("Future weather covariates were issued too late")
    if set(frame.period.unique()) != {"validation", "test"}:
        raise ValueError(
            "Both the pre-test validation and holdout forecasts are required"
        )
    if (
        frame.loc[frame.period == "validation", "timestamp_utc"].max()
        >= frame.loc[frame.period == "test", "timestamp_utc"].min()
    ):
        raise ValueError("Validation and holdout overlap")
    if not np.isfinite(frame[["actual", "q10", "q90", *POINTS]].to_numpy()).all():
        raise ValueError(
            "Every method must be scored on the same finite loads and forecasts"
        )
    if (frame.q90 < frame.q10).any() or (frame.actual < 0).any():
        raise ValueError("Invalid quantiles or negative gross demand")
    if frame.unit.iloc[0] not in ("kWh", "MW"):
        raise ValueError("Hour-long loads must be measured in kWh or MW")
    price = frame[PRICES].to_numpy()
    if frame.domain.iloc[0] == "losalamos":
        if not np.isnan(price).all():
            raise ValueError("Los Alamos has no comparable wholesale price series")
    elif not np.isfinite(price).all():
        raise ValueError("Scored NYC hours require observed DA and RT prices")


def optimal_weight(y, physical, model):
    """Solve one-dimensional validation MAE exactly as a weighted median."""
    d = np.asarray(model, dtype=float) - np.asarray(physical, dtype=float)
    use = d != 0
    if not use.any():
        return 0.0
    ratio = (np.asarray(y)[use] - np.asarray(physical)[use]) / d[use]
    weights = np.abs(d[use])
    order = np.argsort(ratio, kind="stable")
    mass = weights[order].cumsum()
    # In a tie the smallest optimal weight keeps more of the physical forecast.
    return float(np.clip(ratio[order[mass.searchsorted(mass[-1] / 2)]], 0, 1))


def _select_weights(trace):
    test = trace[trace.period == "test"]
    first_cut = test.cutoff_utc.min()
    valid = trace[
        (trace.period == "validation") & (trace.timestamp_utc + HOUR < first_cut)
    ]
    if valid.empty:
        raise ValueError("The first order has no eligible validation labels")
    point = {name: test[name].to_numpy(dtype=float) for name in POINTS}
    records = []
    for model in POINTS[1:]:
        w = optimal_weight(valid.actual, valid.baseline, valid[model])
        name = f"physical_plus_{model}"
        fitted = (1 - w) * valid.baseline + w * valid[model]
        point[name] = (1 - w) * point["baseline"] + w * point[model]
        records.append(
            dict(
                model=name,
                physical_weight=1 - w,
                chronos_weight=w,
                validation_hours=len(valid),
                validation_mae=(fitted - valid.actual).abs().mean(),
                validation_physical_mae=(valid.baseline - valid.actual).abs().mean(),
                validation_chronos_mae=(valid[model] - valid.actual).abs().mean(),
                first_validation_label_utc=valid.timestamp_utc.min(),
                last_validation_label_end_utc=valid.timestamp_utc.max() + HOUR,
                first_test_order_utc=first_cut,
            )
        )
    return point, pd.DataFrame(records)


def _correction(scores, alpha):
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or not 0 < alpha < 1:
        raise ValueError("Expected nonempty finite calibration scores and alpha in (0, 1)")
    # The 'higher' interpolating percentile is a different rank for many sample sizes.
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha))) - 1
    if rank < 0 or rank >= len(scores):
        raise ValueError(
            "Too few eligible calibration scores for the requested finite interval"
        )
    return float(np.partition(scores, rank)[rank])


def _interval(lo, hi, correction):
    # Preserve nonempty intervals if a large negative CQR score shrinks through the midpoint.
    midpoint = (lo + hi) / 2
    return np.minimum(lo - correction, midpoint), np.maximum(hi + correction, midpoint)


def calibrate(trace):
    """Issue an entire civil-day batch, revealing earlier labels only after their embargo."""
    stamp = _utc_index(trace.timestamp_utc)
    cutoffs = _utc_index(trace.cutoff_utc)
    is_test = trace.period.eq("test").to_numpy()
    start = np.flatnonzero(is_test)[0]
    assert np.all(is_test[start:]) and not is_test[:start].any()
    lo, hi, y = (trace[c].to_numpy(dtype=float) for c in ("q10", "q90", "actual"))
    release = stamp + HOUR + SETTLEMENT_DELAY
    raw_score = np.maximum(lo - y, y - hi)
    test_cuts = cutoffs[start:]
    day_starts = np.r_[0, np.flatnonzero(test_cuts[1:] != test_cuts[:-1]) + 1]
    day_ends = np.r_[day_starts[1:], len(test_cuts)]
    seed_end = int(release.searchsorted(test_cuts[0], side="right"))
    if not 0 < seed_end <= start or 1/(seed_end + 1) > TARGET_ALPHA:
        raise ValueError("Insufficient released calibration examples for the requested level")
    frozen = _correction(raw_score[:seed_end], TARGET_ALPHA)
    fixed_lo, fixed_hi = _interval(lo[start:], hi[start:], frozen)
    result = dict(
        timestamp_utc=stamp[start:],
        cutoff_utc=test_cuts,
        actual=y[start:],
        raw_lower=lo[start:],
        raw_upper=hi[start:],
        split_cqr_lower=fixed_lo,
        split_cqr_upper=fixed_hi,
    )
    fields = (
        "rolling_cqr_lower",
        "rolling_cqr_upper",
        "aci_lower",
        "aci_upper",
        "aci_alpha",
        "aci_correction",
    )
    result.update({name: np.empty(len(test_cuts), dtype=float) for name in fields})
    counts = np.empty((len(test_cuts), 2), dtype=np.int64)
    last_end = np.empty(len(test_cuts), dtype=np.int64)
    miss = np.full(len(test_cuts), np.nan)
    alpha = TARGET_ALPHA
    feedback_until = start
    for a, b in zip(day_starts, day_ends, strict=True):
        eligible = int(release.searchsorted(test_cuts[a], side="right"))
        # Scores in the new release slice can only come from previously issued orders.
        if eligible > start + a:
            raise ValueError("An order would use an outcome from its own day")
        if eligible > feedback_until:
            newly_settled = miss[feedback_until - start : eligible - start]
            if not np.isfinite(newly_settled).all():
                raise ValueError(
                    "Adaptive state requires misses from the intervals originally issued"
                )
            # Apply delayed hourly feedback in settlement order. Projected ACI keeps
            # the empirical interval finite, even through a long run of misses.
            for outside in newly_settled:
                alpha = min(0.99, max(0.01, alpha + GAMMA * (TARGET_ALPHA - outside)))
            feedback_until = eligible
        scores = raw_score[max(0, eligible - ROLLING_SCORES) : eligible]
        # A finite-sample rank exists for these projected levels once n >= 99.
        alpha_used = max(alpha, 1 / (len(scores) + 1))
        fixed_rolling = _correction(scores, TARGET_ALPHA)
        adaptive = _correction(scores, alpha_used)
        local = slice(a, b)
        raw = slice(a + start, b + start)
        for method, correction in (("rolling_cqr", fixed_rolling), ("aci", adaptive)):
            result[method + "_lower"][local], result[method + "_upper"][local] = (
                _interval(lo[raw], hi[raw], correction)
            )
        result["aci_alpha"][local] = alpha_used
        result["aci_correction"][local] = adaptive
        miss[local] = (y[raw] < result["aci_lower"][local]) | (
            y[raw] > result["aci_upper"][local]
        )
        counts[local] = [len(scores), max(0, eligible - start)]
        last_end[local] = (stamp[eligible - 1] + HOUR).value
    result.update(
        split_cqr_scores=seed_end,
        split_cqr_correction=frozen,
        split_cqr_last_label_end_utc=stamp[seed_end - 1] + HOUR,
        rolling_calibration_hours=counts[:, 0],
        aci_feedback_hours=counts[:, 1],
        last_calibration_label_end_utc=pd.to_datetime(last_end, utc=True),
    )
    return pd.DataFrame(result)


def _days(stamps, zone):
    stamps = _utc_index(stamps)
    local = stamps.tz_convert(zone).tz_localize(None).normalize()
    days = pd.date_range(local.min(), local.max(), freq="D")
    day_number = days.get_indexer(local)
    boundaries = days.append(pd.DatetimeIndex([days[-1] + pd.Timedelta(days=1)]))
    expected = np.diff(boundaries.tz_localize(zone).as_unit("ns").asi8) // HOUR.value
    observed = np.bincount(day_number, minlength=len(days))
    return days, day_number, observed == expected


def _date_bootstrap(gain, counts):
    # Resample entire local calendar blocks, retaining missing-/partial-day denominators.
    rng = np.random.default_rng(6893)
    n = len(counts)
    means = []
    for _ in range(8):
        start = rng.integers(0, n, size=(125, (n + 6) // 7))
        draw = ((start[:, :, None] + np.arange(7)) % n).reshape(125, -1)[:, :n]
        den = counts[draw].sum(axis=1)
        use = den > 0
        means.append(gain[draw[use]].sum(axis=1) / den[use])
    return np.quantile(np.concatenate(means), [0.025, 0.975])


def _peak_errors(point, actual, day, complete):
    high = np.full(len(complete), -np.inf)
    actual_high = high.copy()
    np.maximum.at(high, day, point)
    np.maximum.at(actual_high, day, actual)
    return np.abs(high[complete] - actual_high[complete])


def _cost(q, test, day, complete):
    y, da, rt = (test[c].to_numpy(dtype=float) for c in ("actual", *PRICES))
    factor = 1 / 1000 if test.unit.iloc[0] == "kWh" else 1.0
    result = dict(
        procurement_cost_usd=np.nan,
        cost_usd_per_mwh=np.nan,
        daily_cvar95_usd=np.nan,
        priced_hours=0,
    )
    if np.isfinite(da).all():
        costs = (q * da + (y - q) * rt) * factor
        np.testing.assert_allclose(
            costs.sum(), factor * (y @ rt + q @ (da - rt)), rtol=1e-11, atol=1e-6
        )
        daily = np.bincount(day, weights=costs, minlength=len(complete))[complete]
        result.update(
            procurement_cost_usd=costs.sum(),
            cost_usd_per_mwh=costs.sum() / (y.sum() * factor),
            daily_cvar95_usd=expected_shortfall(daily) if len(daily) else np.nan,
            priced_hours=len(q),
        )
    return result


def _cvar_mix(base, change):
    """Minimize empirical upper-5% daily cost over a convex mix, including fractional tail days."""
    n = len(base)
    scale = max(1.0, np.max(np.abs(base)))
    lp = linprog(
        np.r_[0.0, 1.0, np.full(n, 1 / (0.05 * n))],
        A_ub=hstack([(change / scale)[:, None], -np.ones((n, 1)), -eye(n)]),
        b_ub=-base / scale,
        bounds=[(0, 1), (None, None)] + [(0, None)] * n,
        method="highs",
    )
    if not lp.success:
        raise RuntimeError(f"CVaR validation purchase failed: {lp.message}")
    # Include exact endpoint policies and prefer the smaller quantity adjustment on a tie.
    options = [0.0, 1.0, float(np.clip(lp.x[0], 0, 1))]
    pairs = [(float(expected_shortfall(base + w * change)), w) for w in options]
    return min(pairs)


def _validation_hedge(trace):
    """Use the first quarter of validation origins to initialize conformal forecasts."""
    test_cut = trace.loc[trace.period == "test", "cutoff_utc"].min()
    val = trace[
        (trace.period == "validation")
        & (trace.timestamp_utc + HOUR + SETTLEMENT_DELAY <= test_cut)
    ].copy()
    orders = pd.DatetimeIndex(val.cutoff_utc.unique())
    if len(orders) < 8:
        raise ValueError(
            "The risk study requires sufficient pre-test calibration and validation days"
        )
    boundary = orders[len(orders) // 4]
    val.loc[val.cutoff_utc >= boundary, "period"] = "test"
    conf = calibrate(val)
    scored = val[val.period == "test"]
    _, day, complete = _days(scored.timestamp_utc, scored.timezone.iloc[0])
    if not complete.any():
        raise ValueError(
            "At least one complete validation day is required for the cost tail"
        )
    f = 0.001 if scored.unit.iloc[0] == "kWh" else 1
    q, y, da, rt = (scored[c].to_numpy(float) for c in ("weather", "actual", *PRICES))

    def daily(hourly):
        return np.bincount(day, weights=hourly * f, minlength=len(complete))[complete]

    base = daily(q * da + (y - q) * rt)
    options = []
    for endpoint in ("lower", "upper"):
        bound = np.maximum(conf["aci_" + endpoint].to_numpy(), 0)
        cvar, w = _cvar_mix(base, daily((bound - q) * (da - rt)))
        options.append((cvar, w, endpoint))
    cvar, w, endpoint = min(options)
    return dict(
        validation_endpoint=endpoint,
        validation_endpoint_weight=w,
        validation_risk_complete_days=int(complete.sum()),
        risk_seed_hours=int((val.period == "validation").sum()),
        validation_daily_cvar95_usd=cvar,
        validation_median_daily_cvar95_usd=expected_shortfall(base),
        last_risk_label_end_utc=scored.timestamp_utc.max() + HOUR,
    )


def _score_inputs(trace):
    trace = trace.sort_values("timestamp_utc").reset_index(drop=True)
    # Network outputs are commonly float32. Use float64 for prices, MAE and the
    # optimization objective so the CSV and CPU re-settlement retain precision.
    numeric = ["actual", "q10", "q90", *POINTS, *PRICES]
    trace = trace.astype(dict.fromkeys(numeric, "float64"), copy=False)
    _verify_series(trace)
    test = trace[trace.period == "test"]
    days, day, complete = _days(test.timestamp_utc, test.timezone.iloc[0])
    y = test.actual.to_numpy(dtype=float)
    meta = trace[KEYS].iloc[0].to_dict()
    common = dict(
        hours=len(y),
        complete_days=complete.sum(),
        first_delivery=test.timestamp_utc.min(),
        last_delivery=test.timestamp_utc.max(),
        reordered_test_quantile_pairs=int(test.raw_quantiles_crossed.sum()),
        reordered_validation_quantile_pairs=int(
            trace.loc[trace.period == "validation", "raw_quantiles_crossed"].sum()
        ),
        mean_load_kw=y.mean() * (1000 if meta["unit"] == "MW" else 1),
    )
    return trace, test, meta, common, days, day, complete


def _score_intervals(trace, test, meta, common, day, complete):
    intervals = calibrate(trace)
    median = test.weather.to_numpy(dtype=float)
    y = test.actual.to_numpy(dtype=float)
    interval_rows = []
    median_cost = _cost(median, test, day, complete)
    for method in ("raw", "split_cqr", "rolling_cqr", "aci"):
        lower = intervals[method + "_lower"].to_numpy()
        upper = intervals[method + "_upper"].to_numpy()
        width = upper - lower
        under, over = y < lower, y > upper
        row = dict(
            **meta,
            **common,
            method=method,
            target_coverage=1 - TARGET_ALPHA,
            coverage=np.mean(~(under | over)),
            mean_width=width.mean(),
            winkler_score=(
                width
                + 2
                / TARGET_ALPHA
                * (np.maximum(lower - y, 0) + np.maximum(y - upper, 0))
            ).mean(),
            lower_miss_rate=under.mean(),
            upper_miss_rate=over.mean(),
            embargo_hours=SETTLEMENT_DELAY / HOUR if method != "raw" else np.nan,
            min_alpha=intervals.aci_alpha.min() if method == "aci" else np.nan,
            max_alpha=intervals.aci_alpha.max() if method == "aci" else np.nan,
            aci_hourly_gamma=GAMMA if method == "aci" else np.nan,
        )
        for rule, q in (
            ("median", median),
            ("upper", upper),
            ("lower", lower),
        ):
            # Day-ahead purchases cannot be negative. The conformity scores use
            # the original model quantiles on their reported scale.
            costs = (
                median_cost
                if rule == "median"
                else _cost(np.maximum(q, 0), test, day, complete)
            )
            for col in ("procurement_cost_usd", "daily_cvar95_usd"):
                row[rule + "_" + col] = costs[col]
        if method == "aci" and meta["domain"] != "losalamos":
            policy = _validation_hedge(trace)
            w = policy["validation_endpoint_weight"]
            endpoint = np.maximum(
                intervals["aci_" + policy["validation_endpoint"]].to_numpy(), 0
            )
            q = (1 - w) * median + w * endpoint
            intervals["validated_purchase"] = q
            costs = _cost(q, test, day, complete)
            row.update(
                policy,
                validated_procurement_cost_usd=costs["procurement_cost_usd"],
                validated_daily_cvar95_usd=costs["daily_cvar95_usd"],
            )
        interval_rows.append(row)
    if "validated_purchase" not in intervals:
        intervals["validated_purchase"] = np.nan
    return pd.DataFrame(interval_rows), intervals.assign(**meta)


def score_series(trace):
    trace, test, meta, common, days, day, complete = _score_inputs(trace)
    point, weights = _select_weights(trace)
    y = test.actual.to_numpy(dtype=float)
    counts = np.bincount(day, minlength=len(days))
    rows = []
    base = np.abs(point["baseline"] - y)
    for model, q in point.items():
        error = q - y
        diff = base - np.abs(error)
        daily_gain = np.bincount(day, weights=diff, minlength=len(days))
        ci = _date_bootstrap(daily_gain, counts)
        peak_errors = _peak_errors(q, y, day, complete)
        rows.append(
            dict(
                **meta,
                **common,
                model=model,
                mae=np.abs(error).mean(),
                rmse=np.sqrt(np.square(error).mean()),
                normalized_mae_pct=100 * np.abs(error).sum() / y.sum()
                if y.sum() > 0
                else np.nan,
                daily_peak_mae=peak_errors.mean() if len(peak_errors) else np.nan,
                gain_mae_vs_physical=diff.mean(),
                gain_mae_lo95=ci[0],
                gain_mae_hi95=ci[1],
                **_cost(q, test, day, complete),
            )
        )
    intervals, receipts = _score_intervals(trace, test, meta, common, day, complete)
    return weights.assign(**meta), pd.DataFrame(rows), intervals, receipts


def prediction_files(out):
    files = sorted((Path(out) / "multiscale_predictions").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"Missing Chronos validation/holdout ledgers in {out}/multiscale_predictions"
        )
    return files


def _normalize(frame):
    frame = frame.copy(deep=False)
    # A city-scale replay has millions of rows and only hundreds of series.
    # Reuse categorical keys across sorted validation/test slices and joins.
    frame["scale"] = frame.scale.astype("category").cat.rename_categories(str)
    if "raw_quantiles_crossed" not in frame:
        # Preserve the network ledger verbatim. A quantile pair can cross at a
        # near-zero smart-meter forecast; rearrange its two endpoints before
        # measuring interval width or computing a conformity score.
        low, high = frame.q10.to_numpy(), frame.q90.to_numpy()
        crossed = low > high
        frame["raw_quantiles_crossed"] = crossed
        if crossed.any():
            frame["q10"], frame["q90"] = np.minimum(low, high), np.maximum(low, high)
    for name in ("domain", "series_id", "unit", "timezone", "period"):
        frame[name] = frame[name].astype("category")
    for col in ("timestamp_utc", "cutoff_utc"):
        frame[col] = _utc_index(frame[col])
    return frame


def summarize(frame):
    frame = _normalize(frame)
    groups = [
        score_series(trace)
        for _, trace in frame.groupby(KEYS, sort=True, observed=True)
    ]
    return tuple(
        pd.concat(parts, ignore_index=True) for parts in zip(*groups, strict=True)
    )


def _joined(out, paths=None):
    paths = prediction_files(out) if paths is None else paths
    return _normalize(pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True))


def scale_summary(raw, weights, intervals):
    """Pool errors on common hours at each scale; keep every portfolio on each date draw."""
    wide_weights = weights.pivot(index=KEYS, columns="model", values="chronos_weight")
    test = (
        raw[raw.period == "test"]
        .merge(
            intervals[
                KEYS + ["timestamp_utc", "aci_lower", "aci_upper", "validated_purchase"]
            ],
            on=KEYS + ["timestamp_utc"],
            validate="one_to_one",
        )
        .join(wide_weights, on=KEYS, validate="many_to_one")
    )
    rows = []
    for (domain, scale, unit), group in test.groupby(
        ["domain", "scale", "unit"], sort=True
    ):
        members = sorted(group.series_id.unique())
        panel = {}

        def pivot(col):
            value = group.pivot(index="timestamp_utc", columns="series_id", values=col)
            return value.loc[:, members].sort_index()

        actual = pivot("actual")
        common = actual.index[actual.notna().all(axis=1)]
        for col in [
            "actual",
            *POINTS,
            "q10",
            "q90",
            "aci_lower",
            "aci_upper",
            "validated_purchase",
            *PRICES,
            *wide_weights.columns,
        ]:
            panel[col] = pivot(col).loc[common].to_numpy(dtype=float)
        for model in POINTS[1:]:
            name = f"physical_plus_{model}"
            panel[name] = (1 - panel[name]) * panel["baseline"] + panel[name] * panel[
                model
            ]
        zone = group.timezone.iloc[0]
        cuts = {"full_holdout": np.ones(len(common), dtype=bool)}
        if domain == "zonej":
            year = common.tz_convert(zone).year
            cuts.update(
                historical_2022_2025=(year < 2026), postrelease_2026=(year == 2026)
            )
        for period, use in cuts.items():
            if not use.any():
                continue
            dates, day, complete = _days(common[use], zone)
            observed = np.bincount(day, minlength=len(dates))
            y = panel["actual"][use]
            raw_cov = ((y >= panel["q10"][use]) & (y <= panel["q90"][use])).mean()
            aci_cov = (
                (y >= panel["aci_lower"][use]) & (y <= panel["aci_upper"][use])
            ).mean()
            baseline = np.abs(panel["baseline"][use] - y)
            factor = 1 / 1000 if unit == "kWh" else 1.0

            def cost(q):
                cost = (
                    q * panel["da_usd_mwh"][use] + (y - q) * panel["rt_usd_mwh"][use]
                ) * factor
                if not np.isfinite(cost).all():
                    return np.nan, np.nan
                tails = []
                for individual in cost.T:
                    daily = np.bincount(day, weights=individual, minlength=len(dates))[
                        complete
                    ]
                    if len(daily):
                        tails.append(expected_shortfall(daily))
                return cost.sum(axis=0).mean(), np.mean(tails) if tails else np.nan

            hedge_cost, hedge_tail = cost(panel["validated_purchase"][use])
            for model in POINTS + list(wide_weights.columns):
                q = panel[model][use]
                err = np.abs(q - y)
                per_member = err.mean(axis=0)
                gain_daily = np.bincount(
                    day, weights=(baseline - err).mean(axis=1), minlength=len(dates)
                )
                ci = _date_bootstrap(gain_daily, observed)
                total, tail = cost(q)
                peaks = [
                    _peak_errors(q[:, i], y[:, i], day, complete)
                    for i in range(len(members))
                ]
                rows.append(
                    dict(
                        domain=domain,
                        scale=scale,
                        unit=unit,
                        period=period,
                        model=model,
                        portfolios=len(members),
                        common_hours=len(y),
                        complete_days=complete.sum(),
                        portfolio_hours=y.size,
                        mean_portfolio_load_kw=y.mean() * (1000 if unit == "MW" else 1),
                        mean_portfolio_mae=err.mean(),
                        median_portfolio_mae=np.median(per_member),
                        mae_per_meter_or_apartment_or_home=err.mean() / int(scale)
                        if domain != "zonej"
                        else np.nan,
                        pooled_normalized_mae_pct=100 * err.sum() / y.sum()
                        if y.sum() > 0
                        else np.nan,
                        pooled_rmse=np.sqrt(np.square(err).mean()),
                        mean_daily_peak_mae=np.mean(peaks)
                        if complete.any()
                        else np.nan,
                        gain_mae_vs_physical=(baseline - err).mean(),
                        gain_mae_lo95=ci[0],
                        gain_mae_hi95=ci[1],
                        mean_portfolio_cost_usd=total,
                        mean_portfolio_daily_cvar95_usd=tail,
                        weather_raw_coverage=raw_cov,
                        weather_aci_coverage=aci_cov,
                        mean_portfolio_validated_hedge_cost_usd=hedge_cost,
                        mean_portfolio_validated_hedge_daily_cvar95_usd=hedge_tail,
                    )
                )
    summary = pd.DataFrame(rows)
    return summary.sort_values(
        ["domain", "scale", "period"],
        kind="stable",
        key=lambda col: pd.to_numeric(col, errors="coerce")
        if col.name == "scale"
        else col,
    ).reset_index(drop=True)


def has_archive_inputs():
    root = Path(__file__).resolve().parents[1]
    return all(
        (root / relative).is_file()
        for relative in (
            "outputs/tsfm/primary100_chronos2_predictions.parquet",
            "outputs/tsfm/primary100_chronos2.csv",
            "outputs/forecast/predictions.parquet",
        )
    )


def archive_calibration():
    """Recalibrate the original 77% primary-100 Chronos-2 export on matched hours."""
    root = Path(__file__).resolve().parents[1]
    archived = pd.read_parquet(
        root / "outputs/tsfm/primary100_chronos2_predictions.parquet"
    )
    truth = pd.read_parquet(
        root / "outputs/forecast/predictions.parquet",
        columns=["timestamp_utc", "actual_kwh", "decision_utc"],
    )
    trace = archived.merge(
        truth, on="timestamp_utc", how="left", validate="one_to_one"
    ).sort_values("timestamp_utc")
    trace = trace.rename(
        columns={
            "actual_kwh": "actual",
            "chronos2_q10": "q10",
            "chronos2_q90": "q90",
            "decision_utc": "cutoff_utc",
        }
    )
    orders = trace.cutoff_utc.drop_duplicates().sort_values()
    # This test-only archive lacks out-of-sample pre-July quantiles. Reserve its
    # first 28 delivery dates exclusively for calibration and evaluate the rest.
    first_order = orders.iloc[28]
    trace["period"] = np.where(trace.cutoff_utc < first_order, "validation", "test")
    raw_coverage = ((trace.actual >= trace.q10) & (trace.actual <= trace.q90)).mean()
    stored = pd.read_csv(root / "outputs/tsfm/primary100_chronos2.csv").set_index(
        "model"
    )
    np.testing.assert_allclose(
        raw_coverage,
        stored.loc["chronos2_weather_covariates", "coverage_80"],
        atol=1e-12,
    )
    conf = calibrate(trace)
    rows = []
    for method in ("raw", "split_cqr", "rolling_cqr", "aci"):
        lo, hi = conf[method + "_lower"], conf[method + "_upper"]
        coverage = ((conf.actual >= lo) & (conf.actual <= hi)).mean()
        rows.append(
            dict(
                archive_model="chronos2_weather_covariates",
                method=method,
                original_hours=len(trace),
                original_raw_coverage=raw_coverage,
                seed_days=28,
                reserved_hours=(trace.period == "validation").sum(),
                matched_evaluation_hours=len(conf),
                first_scored_delivery=conf.timestamp_utc.min(),
                last_scored_delivery=conf.timestamp_utc.max(),
                target_coverage=1 - TARGET_ALPHA,
                matched_coverage=coverage,
                matched_mean_width_kwh=(hi - lo).mean(),
                settlement_embargo_hours=SETTLEMENT_DELAY / HOUR,
            )
        )
    return pd.DataFrame(rows)


def publish(out, pred_paths=None):
    out = Path(out)
    raw = _joined(out, pred_paths)
    if pred_paths is None and has_archive_inputs():
        archive_calibration().to_csv(
            out / "archived_primary100_calibration.csv", index=False
        )
    weights, crossover, calibration, intervals = summarize(raw)
    scale_summary(raw, weights, intervals).to_csv(
        out / "multiscale_by_scale.csv", index=False
    )
    for name, df in zip(TABLES, (weights, crossover, calibration), strict=True):
        df.to_csv(out / f"{name}.csv", index=False)
    intervals.to_parquet(
        out / "conformal_intervals.parquet", index=False, compression="zstd"
    )
    if pred_paths is None:
        from .tsfm_figure import crossover_and_calibration

        crossover_and_calibration(out)
    from .tsfm_adapted_calibration import run_if_finetuned

    run_if_finetuned(out, pred_paths)


def _verify_embargo(trace, published):
    """Perturb all unsettled labels at a middle order and verify its complete issued interval."""
    if len(trace) < 2:
        raise ValueError("Expected validation and holdout predictions")
    trace = trace.sort_values("timestamp_utc").reset_index(drop=True)
    orders = trace.loc[trace.period == "test", "cutoff_utc"].unique()
    order = orders[len(orders) // 2]
    unknown = trace.timestamp_utc + HOUR + SETTLEMENT_DELAY > order
    changed = trace.copy()
    changed.loc[unknown, "actual"] = changed.loc[unknown, "actual"] * 1.5 + 200
    changed = changed[changed.cutoff_utc <= order]
    replay = calibrate(changed)
    pred_cols = [
        "aci_lower",
        "aci_upper",
        "rolling_cqr_lower",
        "rolling_cqr_upper",
        "aci_alpha",
    ]
    np.testing.assert_array_equal(
        replay.loc[replay.cutoff_utc == order, pred_cols].to_numpy(),
        published.loc[published.cutoff_utc == order, pred_cols].to_numpy(),
    )


def check(out, pred_paths=None):
    """Replay on CPU from frozen network outputs. Check chronology, rank, weights and dollars."""
    out = Path(out)
    raw = _joined(out, pred_paths)
    weights, cross, cal, intervals = summarize(raw)
    for name, df in zip(TABLES, (weights, cross, cal), strict=True):
        old = pd.read_csv(out / f"{name}.csv", dtype={"scale": str})
        for col in df:
            if isinstance(df[col].dtype, pd.DatetimeTZDtype):
                old[col] = _utc_index(old[col])
        pd.testing.assert_frame_equal(df, old, check_dtype=False, rtol=1e-9, atol=1e-7)
    by_scale = scale_summary(raw, weights, intervals)
    pd.testing.assert_frame_equal(
        by_scale,
        pd.read_csv(out / "multiscale_by_scale.csv", dtype={"scale": str}),
        check_dtype=False,
        rtol=1e-9,
        atol=1e-7,
    )
    saved = pd.read_parquet(out / "conformal_intervals.parquet")
    pd.testing.assert_frame_equal(saved, intervals, check_exact=True)
    assert (
        saved.last_calibration_label_end_utc + SETTLEMENT_DELAY <= saved.cutoff_utc
    ).all()
    assert (
        saved.split_cqr_last_label_end_utc + SETTLEMENT_DELAY <= saved.cutoff_utc
    ).all()
    assert (weights.last_validation_label_end_utc < weights.first_test_order_utc).all()
    assert (
        weights.validation_mae
        <= weights[["validation_physical_mae", "validation_chronos_mae"]].min(axis=1)
        + 1e-7
    ).all()
    assert np.allclose(weights.physical_weight + weights.chronos_weight, 1)
    assert weights.chronos_weight.between(0, 1).all()
    risk = (
        cal[cal["validation_endpoint_weight"].notna()]
        if "validation_endpoint_weight" in cal
        else pd.DataFrame()
    )
    if len(risk):
        assert risk.validation_endpoint_weight.between(0, 1).all()
        assert (
            risk.validation_daily_cvar95_usd
            <= risk.validation_median_daily_cvar95_usd + 1e-5
        ).all()
    for domain, domain_rows in raw.groupby("domain", observed=True):
        one = domain_rows.series_id.iloc[0]
        trace = domain_rows[domain_rows.series_id == one].copy()
        _verify_embargo(
            trace, saved[(saved.domain == domain) & (saved.series_id == one)]
        )
    if pred_paths is None and has_archive_inputs():
        comparison = archive_calibration()
        archived = pd.read_csv(
            out / "archived_primary100_calibration.csv",
            parse_dates=["first_scored_delivery", "last_scored_delivery"],
        )
        pd.testing.assert_frame_equal(
            comparison, archived, check_dtype=False, atol=1e-10
        )
    if pred_paths is None:
        assert (out / "crossover_and_calibration.png").is_file()
        assert set(raw.domain.unique()) == {
            "losalamos",
            "mfred",
            "residential",
            "zonej",
        }
        for domain, sizes in (
            ("losalamos", (1, 5, 15, 30, 60, 119)),
            ("mfred", (15, 30, 60, 120, 195, 390)),
            ("residential", (100, 12854)),
        ):
            assert set(raw.loc[raw.domain == domain, "scale"]) == set(map(str, sizes))
        la = raw[(raw.domain == "losalamos") & (raw.period == "test")]
        assert la.loc[la.scale == "1", "series_id"].nunique() == 119
        la_hours = la.groupby("scale", observed=True).timestamp_utc.apply(
            lambda x: set(x)
        )
        assert len(la_hours.iloc[0]) == 7008 and all(
            v == la_hours.iloc[0] for v in la_hours
        )
        mf = raw[(raw.domain == "mfred") & (raw.scale == "15")]
        assert set(mf.series_id.unique()) == {f"AG{i:02d}" for i in range(1, 27)}
        region = raw[(raw.domain == "zonej") & (raw.period == "test")]
        assert set(
            region.timestamp_utc.dt.tz_convert("America/New_York").dt.year
        ) == set(range(2022, 2027))
    from .tsfm_adapted_calibration import run_if_finetuned

    run_if_finetuned(out, pred_paths, check=True)
    print(
        f"Replayed {len(cross)} Chronos point comparisons, {len(cal)} interval summaries "
        f"and {len(intervals):,} held-out intervals on CPU."
    )
