"""Pre-gate controls for nonlinear temperature effects and elapsed versus civil lags.

Re-open neither the original model selection nor the retail test. These are
retrospective comparisons on the same dates with flat deliveries. All kWh
forecasts are allocations inside a supplier order. Cost is an hourly proxy.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from . import forecast as fc, measured_validation, mfred_hierarchy, order_controls
from .inference import paired
from .market_clock import OUT, TZ
from .mfred_hierarchy_scaling import ridge_predictions

HOUR = pd.Timedelta(hours=1)
PENALTIES = (1, 30, 300, 1000)
KNOTS = (-20, -10, 0, 8, 15, 18, 22, 27, 32, 40)
STUDIES = ("resstock", "manhattan")


def same_hour(y, gate, days):
    """Use a prior local hour. Average repeated source hours. Keep the physical
    lag if a civil clock label was skipped or if that reading is unavailable.
    """
    if (
        days < 2
        or not y.index.equals(gate.index)
        or not y.index.to_series().diff().dropna().eq(HOUR).all()
    ):
        raise ValueError("Expected a full physical hour index and at least two days")
    wall = y.index.tz_convert(TZ).tz_localize(None)
    want = wall - pd.Timedelta(days=days)
    clock = y.groupby(wall).mean().reindex(want)
    last_end = (
        pd.Series(y.index + HOUR, index=wall).groupby(level=0).max().reindex(want)
    )
    if (last_end.array >= gate.array).any() or (
        (y.index - (days * 24 - 1) * HOUR) >= gate
    ).any():
        raise ValueError("Lag overlaps the order clock")
    return clock.set_axis(y.index).fillna(y.shift(24 * days))


def categories(index):
    local = index.tz_convert(TZ)
    h = local.hour.to_numpy()
    m = local.month.to_numpy() - 1
    dow = local.dayofweek.to_numpy()
    hour = np.eye(24)[h]
    month = np.eye(12)[m]
    day_hour = np.eye(168)[24 * dow + h]
    days = (index - index[0]) / pd.Timedelta(days=1)
    return np.column_stack([days, hour, month, day_hour]), hour, month


def temperature_terms(temp, hour, month, shape):
    """Fixed Celsius bases. The transformation depends only on the issued record."""
    v = np.asarray(temp, dtype=float)
    if len(v) != len(hour) or len(v) != len(month):
        raise ValueError("Different temperature and calendar lengths")
    if shape == "cubic":
        powers = np.column_stack([((v - 15.0) / 10.0) ** i for i in (1, 2, 3)])
        return np.column_stack(
            [powers, *[z[:, None] * g for z in powers.T for g in (hour, month)]]
        )
    if shape == "spline":
        # The knots, boundaries, and extrapolation are specified before fitting.
        knots = np.asarray(KNOTS, dtype=float).reshape(-1, 1)
        basis = SplineTransformer(
            degree=3, knots=knots, include_bias=False, extrapolation="linear"
        )
        basis.fit(knots)
        result = np.full((len(v), basis.n_features_out_), np.nan)
        ok = np.isfinite(v)
        result[ok] = basis.transform(v[ok, None])
        return result
    raise ValueError(shape)


def prepare(name):
    if name == "resstock":
        market = order_controls.inputs()
        target = market[order_controls.TARGET]
        arms = order_controls.features(market)
        temp = market.forecast_temp_c
        lag_names = {f"lag_{d}d": d for d in (2, 3, 7)}
        split = dict(
            train=target.index < fc.TRAIN_END,
            validation=(target.index >= fc.VALID) & (target.index < fc.REFIT_END),
            test=target.index >= fc.TEST,
        )
        expected = 4417
    elif name == "manhattan":
        panel, market, w, _, split = mfred_hierarchy.prepare_inputs()
        target = panel.actual_kwh
        arms = measured_validation.covariates(target, market, w["point"])
        temp = (market.forecast_temp_c + market.jfk_temp_c) / 2
        lag_names = {f"lag_{d * 24}": d for d in (2, 7, 14)}
        expected = 7328
    else:
        raise ValueError(name)
    if not temp.index.equals(target.index):
        raise ValueError("Calendar/weather misalignment")
    mask = arms["issued"].notna().all(axis=1) & temp.notna() & target.notna()
    keep = {key: np.asarray(value & mask) for key, value in split.items()}
    if keep["test"].sum() != expected:
        raise ValueError("Changed the matched sample")
    gate = market.decision_utc
    if (target.index[keep["train"]].max() + HOUR >= gate[keep["validation"]].min()) or (
        target.index[keep["validation"]].max() + HOUR >= gate[keep["test"]].min()
    ):
        raise ValueError("Validation crosses a decision")
    wall = arms["issued"].copy()
    for key, days in lag_names.items():
        np.testing.assert_allclose(wall[key], target.shift(24 * days), equal_nan=True)
        wall[key] = same_hour(target, gate, days)
    return target, market, keep, arms["past"], arms["issued"], wall, temp


def designs(target, past, issued, wall, temp):
    cal, hour, month = categories(target.index)
    cubic = temperature_terms(temp, hour, month, "cubic")
    spline = temperature_terms(temp, hour, month, "spline")
    yield "calendar", cal
    yield "calendar_cubic", np.column_stack([cal, cubic])
    yield "past", past.to_numpy(dtype=float)
    yield "issued", issued.to_numpy(dtype=float)
    yield "wall", wall.to_numpy(dtype=float)
    # Avoid adding an extra hour indicator to the dynamic regression. Its
    # historical design already contains one for every hour.
    base = np.column_stack([past, cal[:, 0], cal[:, 25:]])
    yield "extended", base
    yield "extended_cubic", np.column_stack([base, cubic])
    design = np.column_stack([base, spline])
    yield "extended_spline", design
    yield "bounded_spline", design


def scale_floor(key, x):
    """Ablate an SD floor on *only* the bounded spline columns, in [0, 1] in support."""
    n_basis = len(KNOTS) + 1  # cubic basis without the redundant last column
    floor = np.zeros(x.shape[1])
    if key == "bounded_spline":
        floor[-n_basis:] = 0.20  # same scale floor as residential_contest.ridge_pred
    return floor


def max_basis_z(key, x, keep):
    if key not in ("extended_spline", "bounded_spline"):
        return np.nan
    z = x[:, -(len(KNOTS) + 1) :]
    train = z[keep["train"]]
    sd = train.std(axis=0)
    denom = np.maximum(np.where(sd > 0, sd, 1.0), scale_floor(key, z))
    return np.max(np.abs(z[keep["validation"]] - train.mean(axis=0)) / denom)


def folds(name, idx, keep):
    if name == "manhattan":
        yield keep["refit"], keep["test"]
    else:
        for last, week in fc.weekly_windows(idx):
            yield (idx < last) & keep["supported"], week & keep["test"]


def predictions(name, pilot=False):
    y, m, keep, past, issued, wall, temp = prepare(name)
    keep["supported"] = (
        issued.notna().all(axis=1) & y.notna() & temp.notna()
    ).to_numpy()
    index = y.index
    view = m.loc[keep["test"], ["decision_utc", "da_usd_mwh", "rt_usd_mwh"]].copy()
    view["actual_kwh"] = y.reindex(view.index)
    view["fit_end_utc"] = pd.NaT
    view["fit_end_utc"] = pd.to_datetime(view["fit_end_utc"], utc=True)
    training = []
    pairs = list(folds(name, index, keep))
    if pilot:
        pairs = pairs[:1]
        view = view.loc[index[pairs[0][1]][:168]].copy()
    for fit, test in pairs:
        end = index[fit].max() + HOUR
        if end >= m.loc[test, "decision_utc"].min() or np.logical_and(fit, test).any():
            raise ValueError("Fit sees a test label")
        view.loc[index[test].intersection(view.index), "fit_end_utc"] = end

    def candidates():
        if name == "resstock":
            for label, arm in (
                ("original", "no_weather"),
                ("original_weather", "weather"),
            ):
                yield (
                    label,
                    fc.features(m, order_controls.TARGET, arm).to_numpy(dtype=float),
                )
        yield from designs(y, past, issued, wall, temp)

    for key, x in candidates():
        pred = ridge_predictions(
            x,
            y.to_numpy(),
            keep["train"],
            keep["validation"],
            PENALTIES,
            min_scale=scale_floor(key, x),
        )
        peak_z = max_basis_z(key, x, keep)
        errors = abs(pred - y.to_numpy()[keep["validation"], None]).mean(axis=0)
        alpha = PENALTIES[errors.argmin()]
        for a, e in zip(PENALTIES, errors):
            training.append(
                dict(
                    study=name,
                    model=key,
                    alpha=a,
                    columns=x.shape[1],
                    train_hours=keep["train"].sum(),
                    validation_hours=keep["validation"].sum(),
                    validation_mae=e,
                    validation_basis_abs_max=peak_z,
                    train_max_c=temp[keep["train"]].max(),
                    validation_max_c=temp[keep["validation"]].max(),
                    selected=(alpha == a),
                )
            )
    scores = pd.DataFrame(training)
    common = int(scores.groupby("alpha").validation_mae.mean().idxmin())
    scores["shared"] = scores.alpha.eq(common)
    # Anchor comparisons at the published study's validation choice as well
    # as the wider grid. This reference is set before the new fits.
    frozen = {"resstock": 300, "manhattan": 1}[name]
    scores["published_penalty"] = scores.alpha.eq(frozen)
    chosen = scores[scores.selected].set_index("model").alpha
    for key, x in candidates():
        seen = {}
        for suffix, alpha in [
            ("", int(chosen.at[key])),
            ("_shared", common),
            ("_published_penalty", frozen),
        ]:
            if alpha in seen:
                view[key + suffix] = view[seen[alpha]]
                continue
            seen[alpha] = key + suffix
            for fit, test in pairs:
                evaluate = index[test].intersection(view.index)
                z = index.get_indexer(evaluate)
                if key == "bounded_spline":
                    scaler = StandardScaler().fit(x[fit])
                    scaler.scale_[-(len(KNOTS) + 1) :] = np.clip(
                        scaler.scale_[-(len(KNOTS) + 1) :], 0.20, None
                    )
                    model = Ridge(alpha=alpha).fit(
                        scaler.transform(x[fit]), y.to_numpy()[fit]
                    )
                    q = model.predict(scaler.transform(x[z])).clip(0)
                else:
                    model = fc.model("ridge", alpha).fit(x[fit], y.to_numpy()[fit])
                    q = model.predict(x[z]).clip(0)
                if pilot:
                    reference = ridge_predictions(
                        x, y.to_numpy(), fit, z, [alpha], min_scale=scale_floor(key, x)
                    )
                    np.testing.assert_allclose(
                        q, reference[:, 0], atol=1e-7, rtol=1e-10
                    )
                view.loc[evaluate, key + suffix] = q
    if view.isna().any().any() or not view.fit_end_utc.lt(view.decision_utc).all():
        raise ValueError("Missing or late result")
    return view, scores


def comparisons(q, tuning, name, rule):
    idx = q.index.tz_convert(TZ).tz_localize(None).normalize()
    calendar = pd.date_range(idx.min(), idx.max())
    rows = []
    price = q.rt_usd_mwh - q.da_usd_mwh
    models = tuning[tuning[rule]].set_index("model")
    if rule != "selected":
        q = q.drop(columns=models.index).rename(
            columns=lambda k: k.removesuffix("_" + rule)
        )
    # Pair only holdings revalued at the same observed deliveries and prices.
    costs = {}
    for model, choice in models.iterrows():
        day = q[model]
        cost = (q.da_usd_mwh * day + q.rt_usd_mwh * (q.actual_kwh - day)) / 1000
        costs[model] = cost
        rows.append(
            dict(
                study=name,
                model=model,
                alpha=int(choice.alpha),
                hours=len(q),
                days=len(calendar),
                mae_kwh=abs(day - q.actual_kwh).mean(),
                rmse_kwh=np.sqrt(np.mean((day - q.actual_kwh) ** 2)),
                cost_usd=cost.sum(),
                max_order_mw=day.max() / 1000,
                validation_mae_kwh=choice.validation_mae,
            )
        )
    daily = {}
    diffs = []
    contrasts = [
        ("calendar", "calendar_cubic"),
        ("past", "issued"),
        ("issued", "wall"),
        ("extended", "extended_cubic"),
        ("extended", "extended_spline"),
        ("issued", "extended_cubic"),
        ("issued", "extended_spline"),
        ("extended_cubic", "extended_spline"),
        ("extended_spline", "bounded_spline"),
        ("issued", "bounded_spline"),
    ]
    if name == "resstock":
        contrasts += [
            ("original", "original_weather"),
            ("original_weather", "calendar_cubic"),
            ("original_weather", "extended_cubic"),
            ("original_weather", "extended_spline"),
            ("original_weather", "bounded_spline"),
        ]
    for a, b in contrasts:
        buy = (q[b] - q[a]) * price / 1000
        err = abs(q[a] - q.actual_kwh) - abs(q[b] - q.actual_kwh)
        np.testing.assert_allclose(buy, costs[a] - costs[b], rtol=0, atol=1e-9)
        col = a + "_to_" + b
        daily[col + "_usd"] = buy.groupby(idx).sum().reindex(calendar, fill_value=0)
        daily[col + "_kwh"] = err.groupby(idx).sum().reindex(calendar, fill_value=0)
        diffs.append(
            dict(
                study=name,
                first=a,
                second=b,
                hours=len(q),
                mae_cut_kwh=err.mean(),
                purchase_usd=buy.sum(),
                higher_cost_hours=(buy < 0).sum(),
                top_five_usd=daily[col + "_usd"].nlargest(5).sum(),
            )
        )
    daily = pd.DataFrame(daily).rename_axis("day")
    intervals = paired(daily, name)
    intervals["estimated_total"] = intervals["mean"] * len(calendar)
    for key in ("lo", "hi"):
        intervals[key + "_total"] = intervals[key] * len(calendar)
    return pd.DataFrame(rows), pd.DataFrame(diffs), intervals


def study(pilot=False):
    tables = {k: [] for k in ("scores", "pairs", "intervals", "tuning")}
    estimates = {}
    for name in STUDIES:
        q, selection = predictions(name, pilot)
        estimates[name] = q.reset_index()
        if not pilot:
            for rule in ("selected", "shared", "published_penalty"):
                for key, table in zip(
                    ["scores", "pairs", "intervals"],
                    comparisons(q, selection, name, rule),
                    strict=True,
                ):
                    tables[key].append(table.assign(tuning=rule))
            tables["tuning"].append(selection)
        print("Verified", name, len(q), "paired forecast hours", flush=True)
    if pilot:
        return {}
    return {
        **{k + ".csv": pd.concat(v, ignore_index=True) for k, v in tables.items()},
        **{k + ".parquet": v for k, v in estimates.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "weather_models")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        outputs = study(args.pilot)
    if args.write:
        args.output.mkdir(exist_ok=True, parents=True)
    for name, table in outputs.items():
        path = args.output / name
        if args.write:
            if path.suffix == ".csv":
                table.to_csv(path, index=False)
            else:
                table.to_parquet(path, index=False)
        else:
            reference = (
                pd.read_csv(path) if path.suffix == ".csv" else pd.read_parquet(path)
            )
            pd.testing.assert_frame_equal(
                table, reference, atol=1e-7, rtol=1e-10, obj=name
            )
    if outputs:
        print(
            outputs["scores.csv"][["study", "model", "alpha", "mae_kwh", "cost_usd"]]
            .round(3)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
