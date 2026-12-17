"""Chronological residential forecast comparison with matched clocks and published weather vintages."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .forecast import features as incumbent_features, model as incumbent_model
from .multiyear import covariates as crossyear_incumbent

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs/residential_contest"
TZ = "America/New_York"
STUDIES = ["primary100", "citywide12854", "paired250", "new250"]
CANDIDATES = [
    "incumbent",
    "history",
    "snapshot",
    "thermal",
    "sky",
    "anchor",
    "boost",
    "hybrid",
    "blend",
]
# Confirmatory transfer uses a locked recipe selected on the other 250 dwellings in 2012.
DEPLOYABLE = [name for name in CANDIDATES if name != "history"]


def inputs(study):
    airport = pd.read_parquet(DATA / "forecast_upgrade/airports.parquet")
    if study in ("primary100", "citywide12854"):
        base = pd.read_parquet(DATA / "citywide/annual_hourly.parquet").set_index(
            "timestamp_utc"
        )
        available = [c for c in base if c.endswith("_baseline_wh")]
        demand = (
            base.primary100_baseline_wh
            if study == "primary100"
            else base[available].sum(axis=1)
        )
        demand = demand / 1000
    else:
        rel = (
            "multiyear/residential.parquet"
            if study == "paired250"
            else "residential_replication/hourly.parquet"
        )
        demand = pd.read_parquet(DATA / rel).set_index("timestamp_utc").residential_kwh
    f = airport.reindex(demand.index).copy()
    f["actual"] = demand
    context = pd.read_parquet(DATA / "multiyear/context.parquet")
    f[["da_usd_mwh", "rt_usd_mwh"]] = context[["da_usd_mwh", "rt_usd_mwh"]].reindex(
        f.index
    )
    if study in ("primary100", "citywide12854"):
        obs = pd.read_parquet(DATA / "processed/context.parquet").set_index(
            "timestamp_utc"
        )
        f["temp_c"] = obs.temp_c
    dates = f.index.tz_convert(TZ).tz_localize(None).normalize()
    cutoff = (
        (dates - pd.Timedelta(days=1) + pd.Timedelta(hours=4))
        .tz_localize(TZ)
        .tz_convert("UTC")
    )
    if (
        not np.array_equal(f.decision_utc.array, cutoff)
        or f[["cycle_utc", "jfk_cycle_utc"]].isna().any().any()
    ):
        raise ValueError("Missing forecast cycle or unexpected purchase cutoff.")
    for c in ["cycle_utc", "jfk_cycle_utc"]:
        if (f[c] + pd.Timedelta(hours=6) >= f.decision_utc).any():
            raise ValueError("Unavailable weather cycle.")
    return f


def build_period(f, paired, *, strict_cutoff=True):
    """Use readings ending strictly before the order, or the explicit legacy cutoff."""
    y = f.actual
    local = f.index.tz_convert(TZ)
    civil = local.hour.to_numpy()
    fixed = f.index.tz_convert("Etc/GMT+5")
    std = fixed.hour.to_numpy()
    angle = 2 * np.pi * (fixed.dayofyear.to_numpy() - 1) / 365.25
    day = local.normalize()
    clocks = {}
    for h in range(24):
        clocks[f"clock{h}"] = (civil == h).astype(float)
        clocks[f"standard{h}"] = (std == h).astype(float)
        clocks[f"weekend{h}"] = ((local.dayofweek >= 5) & (civil == h)).astype(float)
    for k in range(7):
        clocks[f"dow{k}"] = (local.dayofweek == k).astype(float)
    clocks["year_sin"], clocks["year_cos"] = np.sin(angle), np.cos(angle)
    # Approximate solar elevation from latitude, solar declination and local standard time.
    lat = np.deg2rad(40.75)
    declination = np.deg2rad(23.44) * np.sin(angle - 1.36)
    hour_angle = np.pi * (std + 0.5 + 1 / 15 - 12) / 12
    sun = np.maximum(
        0,
        np.sin(lat) * np.sin(declination)
        + np.cos(lat) * np.cos(declination) * np.cos(hour_angle),
    )
    clocks["solar_elevation_sine"] = sun
    calendar = pd.DataFrame(clocks, index=f.index)

    # Energy scale is fitted separately within each training fold for every population.
    anchor = sum(y.shift(24 * d) for d in (2, 3, 4, 5, 6, 7)) / 6
    lag = pd.DataFrame(
        {
            "same_hour_2d": y.shift(48),
            "same_hour_3d": y.shift(72),
            "same_hour_week": y.shift(168),
            "anchor": anchor,
        },
        index=f.index,
    )
    prior = pd.DatetimeIndex(f.decision_utc) - pd.Timedelta(hours=2 if strict_cutoff else 1)
    for window in (3, 12, 24, 72):
        lag[f"latest_{window}h"] = (
            y.rolling(window, min_periods=window).mean().reindex(prior).to_numpy()
        )
    lag = lag.add_prefix("load_")
    history = pd.concat([calendar, lag], axis=1)

    t, dew = f.forecast_temp_c, f.forecast_dewpoint_c

    def thermal_bases(temp, prefix):
        # Fixed physical scaling avoids amplifying heating/cooling knots rarely observed in winter.
        return {
            prefix + "temp": (temp - 16) / 10,
            prefix + "cold": (14 - temp).clip(lower=0) / 10,
            prefix + "warm": (temp - 18).clip(lower=0) / 10,
            prefix + "hot": (temp - 24).clip(lower=0) / 10,
        }

    snap = thermal_bases(t, "current_")
    snap["dew"] = (dew - 10) / 10
    snapshot = pd.concat([history, pd.DataFrame(snap, index=f.index)], axis=1)
    physical = {}
    for span in (6, 24, 72):
        physical.update(
            thermal_bases(t.ewm(span=span, adjust=False).mean(), f"ew{span}_")
        )
    for d in (2, 3, 7):
        physical.update(thermal_bases(t.shift(24 * d), f"lag{d}_"))
    for label, fun in [
        ("daily_min", "min"),
        ("daily_max", "max"),
        ("daily_avg", "mean"),
    ]:
        physical.update(thermal_bases(t.groupby(day).transform(fun), label))
    for name, degree in [
        ("heat", (14 - t).clip(lower=0) / 10),
        ("cool", (t - 18).clip(lower=0) / 10),
    ]:
        for k in [1, 2, 3]:
            ph = 2 * np.pi * k * (std + 0.5) / 24
            physical[name + f"_sin{k}"] = degree * np.sin(ph)
            physical[name + f"_cos{k}"] = degree * np.cos(ph)
    thermal = pd.concat([snapshot, pd.DataFrame(physical, index=f.index)], axis=1)
    cloud = (f.lga_cloud_fraction + f.jfk_cloud_fraction) / 2
    wind = (f.lga_wind_kt + f.jfk_wind_kt) / 20
    solar = sun * (1 - 0.75 * cloud)
    skyvars = dict(
        cloud=cloud,
        wind=wind,
        solar=solar,
        solar6=solar.ewm(span=6, adjust=False).mean(),
        solar24=solar.ewm(span=24, adjust=False).mean(),
        cloud_at_night=cloud * (sun == 0),
        cold_wind=wind * (14 - t).clip(lower=0) / 10,
        dew_warm=(dew - 16).clip(lower=0) / 10,
    )
    skyvars.update(thermal_bases(f.jfk_temp_c, "jfk_"))
    sky = pd.concat([thermal, pd.DataFrame(skyvars, index=f.index)], axis=1)

    trees = sky.drop(columns=calendar.columns).copy()
    trees["civil_hour"], trees["standard_hour"], trees["weekday"] = (
        civil,
        std,
        local.dayofweek,
    )
    trees["solar_geometry"], trees["season_sin"], trees["season_cos"] = (
        sun,
        np.sin(angle),
        np.cos(angle),
    )
    old = (
        crossyear_incumbent(f)["weather"]
        if paired
        else incumbent_features(f, "actual", "weather")
    )
    results = dict(
        incumbent=old,
        history=history,
        snapshot=snapshot,
        thermal=thermal,
        sky=sky,
        tree=trees,
    )
    return results, anchor


def design(f, paired, *, strict_cutoff=True):
    """Restart at archive gaps and require opt-in for legacy inclusive readings."""
    parts = []
    for _, g in f.groupby(
        f.index.to_series().diff().ne(pd.Timedelta(hours=1)).cumsum()
    ):
        parts.append(build_period(g, paired, strict_cutoff=strict_cutoff))
    matrices = {k: pd.concat([p[0][k] for p in parts]) for k in parts[0][0]}
    anchor = pd.concat([p[1] for p in parts])
    valid = anchor.notna()
    for x in matrices.values():
        valid &= np.isfinite(x).all(axis=1)
    return matrices, anchor, valid


def ridge_pred(x, train, test, y, anchor, anchored=False):
    # Physical variables already have fixed unit scales. Rescale power by training mean then
    # center all columns. A minimum fitted SD retains usable extrapolation for rare warm knots.
    tr = x[train].to_numpy(dtype=float, copy=True)
    te = x[test].to_numpy(dtype=float, copy=True)
    load = np.array(x.columns.str.startswith("load_"))
    scale = y[train].mean()
    tr[:, load] /= scale
    te[:, load] /= scale
    center = tr.mean(axis=0)
    denom = np.maximum(tr.std(axis=0), 0.20)
    tr = (tr - center) / denom
    te = (te - center) / denom
    signal = y - anchor if anchored else y
    reg = Ridge(alpha=40).fit(tr, signal[train] / scale)
    train_pred = reg.predict(tr) * scale
    test_pred = reg.predict(te) * scale
    if anchored:
        train_pred += anchor[train]
        test_pred += anchor[test]
    return train_pred, test_pred


def uncertainty_design(history, weather):
    """Use the contest's physical units, local demand harmonics and ridge normalization."""
    history = history.rename(
        columns={c: "load_" + c for c in history if c.startswith(("lag_", "latest_"))}
    )
    x = weather.copy()
    fixed = x.index.tz_convert("Etc/GMT+5")
    temp = (x.forecast_temp_c + x.jfk_temp_c) / 2
    # Mirror the residential thermal specification's daily Fourier interaction.
    for k in (1, 2, 3):
        phase = 2 * np.pi * k * (fixed.hour + 0.5) / 24
        for label, degree in [("heat", (14 - temp).clip(lower=0) / 10), ("cool", x.cooling_deg / 10)]:
            x[f"{label}_sin{k}"] = degree * np.sin(phase)
            x[f"{label}_cos{k}"] = degree * np.cos(phase)
    return pd.concat([history, x], axis=1)


def native_uncertainty_study():
    """Sensitivity on the two 2018 contest portfolios, with spring-only selection."""
    from .mfred_hierarchy_weather import ARMS, describe_arm, prepare_weather

    rows = []
    for study in ("primary100", "citywide12854"):
        f = inputs(study)
        # Only the history block is used. Strict mode removes the interval ending at 04:00.
        standard, _ = build_period(f, False, strict_cutoff=True)
        designs = {
            name: uncertainty_design(standard["history"], w) for name, w in prepare_weather(f).items()
        }
        ok = pd.concat([v.notna().all(axis=1) for v in designs.values()], axis=1).all(axis=1)
        records = {}
        for phase in ("validation", "test"):
            parts = []
            for cut, start, end in boundaries(f, study, phase):
                train = ok & (f.index + pd.Timedelta(hours=1) < cut)
                test = ok & (f.index >= start) & (f.index < end)
                if not test.any():
                    continue
                assert (f.index[train].max() + pd.Timedelta(hours=1)) < f.decision_utc[test].min()
                pred = pd.DataFrame(index=f.index[test])
                for name in ARMS:
                    _, q = ridge_pred(designs[name], train, test, f.actual.to_numpy(), None)
                    pred[name] = q.clip(0)
                parts.append(pred)
            records[phase] = pd.concat(parts)
        v = records["validation"]
        chosen = v.sub(f.actual.loc[v.index], axis=0).abs().mean().idxmin()
        for stage, predictions in records.items():
            for name in ARMS:
                rows.append(
                    describe_arm(
                        study,
                        "residential_ridge",
                        stage,
                        name,
                        chosen,
                        f.actual.loc[predictions.index],
                        predictions[name],
                        f,
                    )
                )
    return pd.DataFrame(rows)


def predictions(matrices, y, anchor, train, test):
    pred = {}
    if np.any(test & train) or not np.any(test):
        raise ValueError("Empty or overlapping evaluation interval.")
    old = matrices["incumbent"]
    incumbent = incumbent_model("ridge", 300).fit(old[train], y[train])
    pred["incumbent"] = incumbent.predict(old[test]).clip(0)
    for name in ["history", "snapshot", "thermal", "sky", "anchor"]:
        vals = matrices["sky"] if name == "anchor" else matrices[name]
        tr, te = ridge_pred(vals, train, test, y, anchor, anchored=name == "anchor")
        pred[name] = te.clip(0)
        if name == "sky":
            fitted_sky = tr
    x = matrices["tree"]
    args = dict(
        max_iter=100,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=3,
        learning_rate=0.06,
        early_stopping=False,
        random_state=6893,
    )
    # A fixed-structure tree and a second-stage residual corrector measure separate complexity costs.
    tree = HistGradientBoostingRegressor(**args).fit(x[train], y[train])
    pred["boost"] = tree.predict(x[test]).clip(0)
    corrector = HistGradientBoostingRegressor(**args).fit(
        x[train], y[train] - fitted_sky
    )
    pred["hybrid"] = (pred["sky"] + corrector.predict(x[test])).clip(0)
    pred["blend"] = (pred["sky"] + pred["boost"]) / 2
    return pd.DataFrame(pred, index=x.index[test])


def boundaries(f, study, phase):
    paired = study in ("new250", "paired250")
    if phase == "test" and paired:
        yield (
            pd.Timestamp("2013-01-01", tz=TZ),
            pd.Timestamp("2018-01-01", tz=TZ),
            pd.Timestamp("2019-01-01", tz=TZ),
        )
        return
    if phase == "validation" and paired:
        splits = pd.date_range("2012-05-01", "2013-01-01", freq="2MS", tz=TZ)
    else:
        a, b = (
            ("2018-04-01", "2018-06-30")
            if phase == "validation"
            else ("2018-07-01", "2019-01-01")
        )
        starts = pd.date_range(a, b, freq="7D", tz=TZ)
        splits = starts.union(pd.DatetimeIndex([pd.Timestamp(b, tz=TZ)]))
    for start, end in zip(splits, splits[1:]):
        yield start - pd.DateOffset(days=1), start, end


def evaluate(study, transfer_choice=None):
    paired = study in ("new250", "paired250")
    f = inputs(study)
    # Replay the earlier contest which credited intervals ending exactly at 04:00.
    x, anchor, valid = design(f, paired, strict_cutoff=False)
    y = f.actual.to_numpy()
    anchor = anchor.to_numpy()
    parts = []
    for phase in ("validation", "test"):
        if phase == "validation" and transfer_choice:
            choice = transfer_choice
            continue
        for cut, start, end in boundaries(f, study, phase):
            train = (valid & (f.index + pd.Timedelta(hours=1) <= cut)).to_numpy()
            test = (valid & (f.index >= start) & (f.index < end)).to_numpy()
            if not test.any():
                continue
            p = predictions(x, y, anchor, train, test)
            fit = f.index[train].max() + pd.Timedelta(hours=1)
            if fit > f.decision_utc[test].min():
                raise ValueError("Fitted labels exceed the first decision cutoff")
            p["fit_last_label_end_utc"] = fit
            p["actual_kwh"], p["decision_utc"] = y[test], f.decision_utc[test]
            p["da_usd_mwh"], p["rt_usd_mwh"] = f.da_usd_mwh[test], f.rt_usd_mwh[test]
            p["cycle_utc"], p["jfk_cycle_utc"] = (
                f.cycle_utc[test],
                f.jfk_cycle_utc[test],
            )
            p["stage"], p["fold_start"], p["study"] = (
                phase,
                start.date().isoformat(),
                study,
            )
            parts.append(p)
        if phase == "validation":
            v = pd.concat(parts)
            # All valid development hours get equal weight; ties follow the registered order.
            choice = v[DEPLOYABLE].sub(v.actual_kwh, axis=0).abs().mean().idxmin()
            print(
                study,
                "selected",
                choice,
                "validation",
                v[DEPLOYABLE].sub(v.actual_kwh, axis=0).abs().mean().round(3).to_dict(),
                flush=True,
            )
    result = pd.concat(parts)
    result["selected_model"] = choice
    result["selected_kwh"] = result[choice]
    result["incumbent_weather_kwh"] = result.incumbent
    return result, choice


def summarize(t):
    metrics = []
    intervals = []
    for (study, phase), g in t.groupby(["study", "stage"]):
        day = g.index.tz_convert(TZ).date
        for name in [*CANDIDATES, "selected_kwh"]:
            err = g[name] - g.actual_kwh
            gain = (g.incumbent - g.actual_kwh).abs() - err.abs()
            cost = (
                g[name] * g.da_usd_mwh + (g.actual_kwh - g[name]) * g.rt_usd_mwh
            ) / 1000
            metrics.append(
                dict(
                    study=study,
                    stage=phase,
                    model=name,
                    hours=len(g),
                    mae_kwh=err.abs().mean(),
                    rmse_kwh=np.sqrt((err**2).mean()),
                    daily_peak_mae_kwh=(
                        g[name].groupby(day).max() - g.actual_kwh.groupby(day).max()
                    )
                    .abs()
                    .mean(),
                    fixed_load_cost_usd=cost.sum(min_count=len(g)),
                    mae_gain_vs_incumbent_kwh=gain.mean(),
                )
            )
        if phase != "test":
            continue
        gain = (g.incumbent - g.actual_kwh).abs() - (
            g.selected_kwh - g.actual_kwh
        ).abs()
        gainprice = (
            (g.incumbent - g.selected_kwh) * (g.da_usd_mwh - g.rt_usd_mwh) / 1000
        )
        d = (
            pd.DataFrame(dict(gain=gain, saving=gainprice, n=1), index=g.index)
            .groupby(day)
            .sum()
        )
        n = len(d)
        starts = np.random.default_rng(6893).integers(n, size=(4000, (n + 6) // 7))
        ix = ((starts[:, :, None] + np.arange(7)) % n).reshape(4000, -1)[:, :n]
        improvements = d.gain.to_numpy()[ix].sum(axis=1) / d.n.to_numpy()[ix].sum(
            axis=1
        )
        savings = d.saving.to_numpy()[ix].mean(axis=1)
        intervals.append(
            dict(
                study=study,
                selected=g.selected_model.iloc[0],
                days=n,
                mae_gain_kwh=gain.mean(),
                mae_gain_p025=np.quantile(improvements, 0.025),
                mae_gain_p975=np.quantile(improvements, 0.975),
                procurement_saving_usd=gainprice.sum(),
                daily_saving_usd=gainprice.sum() / n,
                daily_saving_p025=np.quantile(savings, 0.025),
                daily_saving_p975=np.quantile(savings, 0.975),
            )
        )
    return pd.DataFrame(metrics), pd.DataFrame(intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--weather-uncertainty", action="store_true",
                        help="Evaluate point/soft hinges and 24/72h heat exposure on the 2018 portfolios")
    parser.add_argument("--check-weather-uncertainty", action="store_true",
                        help="Refit the 2018 weather sensitivity and compare every score")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.weather_uncertainty or args.check_weather_uncertainty:
        with threadpool_limits(limits=2):
            scores = native_uncertainty_study()
        path = args.output / "weather_uncertainty_ablation.csv"
        if args.check_weather_uncertainty:
            pd.testing.assert_frame_equal(scores, pd.read_csv(path), rtol=0, atol=1e-8)
        else:
            scores.to_csv(path, index=False)
        return
    all_rows = []
    parameters = {}
    with threadpool_limits(limits=2):
        for key in STUDIES:
            rows, choice = evaluate(
                key, parameters.get("paired250") if key == "new250" else None
            )
            all_rows.append(rows)
            parameters[key] = choice
    data = pd.concat(all_rows)
    metrics, intervals = summarize(data)
    for label, name in [
        ("test", "predictions"),
        ("validation", "validation_predictions"),
    ]:
        data[data.stage.eq(label)].reset_index().to_parquet(
            args.output / f"{name}.parquet", compression="zstd", index=False
        )
    metrics.to_csv(args.output / "metrics.csv", index=False)
    intervals.to_csv(args.output / "paired_intervals.csv", index=False)
    (args.output / "selection.json").write_text(json.dumps(parameters, indent=2) + "\n")
    print(intervals.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
