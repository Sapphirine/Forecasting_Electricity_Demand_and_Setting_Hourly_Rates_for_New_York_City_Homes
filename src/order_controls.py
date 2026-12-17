"""Strengthen the 100-home benchmark and isolate issued guidance from observed history."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import forecast as fc
from .inference import paired
from .market_clock import ROOT, OUT, TZ

TARGET = "portfolio_kwh"


def inputs():
    ctx = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index("timestamp_utc")
    wx = pd.read_parquet(ROOT / "data/weather/day_ahead.parquet").set_index("timestamp_utc")
    panel = pd.read_parquet(ROOT / "data/processed/households.parquet")
    frame = ctx.join(wx, validate="one_to_one")
    frame[TARGET] = panel.groupby("timestamp_utc").baseline_kwh.sum()
    if not frame.index.equals(wx.index) or not frame.index.equals(
            pd.date_range("2018-01-01", "2019-01-01", tz=TZ, freq="h", inclusive="left").tz_convert("UTC")):
        raise ValueError("Invalid source hours")
    return frame


def features(frame):
    """Nested H-cal, H+ and W+. At every origin, hold recently completed history fixed."""
    t = frame.index.tz_convert(TZ)
    gate = frame.decision_utc
    # Keep a full additional physical hour for late meter/observation delivery.
    sampling = pd.DatetimeIndex(gate) - pd.Timedelta(hours=2)
    source = frame.reindex(sampling)
    available = source.index >= frame.index[0]
    if (not (source.interval_end_utc.array[available] < gate.array[available]).all()
            or not (source.observed_at.array[available] < gate.array[available]).all()
            or not (frame.assumed_available_utc < gate).all()
            or not (frame.cycle_utc + pd.Timedelta(hours=6) == frame.assumed_available_utc).all()):
        raise ValueError("An input is unavailable at purchase")
    history = fc.features(frame, TARGET, "no_weather")
    # No future month statistics. Unseen months have all-zero training columns.
    month = pd.get_dummies(pd.Series(t.month * 100 + t.hour, index=frame.index),
                           prefix="month_hour", dtype=float)
    angle = 2 * np.pi * (t.dayofyear - 1) / 365
    seasonal = {f"{var}_{h}": (t.hour == h) * term for h in range(24)
                for var, term in (("sin", np.sin(angle)), ("cos", np.cos(angle)))}
    seasonal["recent_load"] = source[TARGET].to_numpy()
    seasonal["latest_mean"] = frame[TARGET].rolling(24).mean().reindex(sampling).to_numpy()
    cal = pd.concat([history, month, pd.DataFrame(seasonal, index=frame.index)], axis=1)
    obs = {}
    for col in ["temp_c", "dewpoint_c"]:
        obs["last_" + col] = source[col].to_numpy()
        for k in [24, 48]:
            obs[f"mean{k}_{col}"] = frame[col].rolling(k).mean().reindex(sampling).to_numpy()
    obs["previous_temp"] = frame.temp_c.shift(48)
    obs["previous_cooling"] = (obs["previous_temp"] - 18).clip(lower=0)
    obs["previous_heating"] = (15 - obs["previous_temp"]).clip(lower=0)
    past = cal.join(pd.DataFrame(obs, index=frame.index))
    wx = fc.features(frame, TARGET, "weather")
    issued = past.join(wx.loc[:, ~wx.columns.isin(past.columns)])
    return {"calendar": cal, "past": past, "issued": issued}


def fit(frame, predictions=None):
    variants = features(frame)
    y = frame[TARGET]
    common = variants["issued"].notna().all(axis=1) & y.notna()
    train = common & (frame.index < fc.TRAIN_END)
    valid = common & (frame.index >= fc.VALID) & (frame.index < fc.REFIT_END)
    if (frame.index[train].max() + pd.Timedelta(hours=1) >= frame.loc[valid, "decision_utc"].min()
            or frame.index[valid].max() + pd.Timedelta(hours=1) >= frame.loc[frame.index >= fc.TEST, "decision_utc"].min()):
        raise ValueError("Development data overlap decisions")
    choices = []
    for family, grid in fc.GRID.items():
        for variant, matrix in variants.items():
            for param in grid:
                model = fc.model(family, param).fit(matrix[train], y[train])
                forecast = model.predict(matrix[valid]).clip(0)
                choices.append(dict(family=family, arm=variant, parameter=param,
                                    train_hours=train.sum(), validation_hours=valid.sum(),
                                    mae=np.abs(y[valid] - forecast).mean()))
    scores = pd.DataFrame(choices)
    best = scores.loc[scores.groupby(["family", "arm"]).mae.idxmin()]
    selected = best[best.arm.isin(["past", "issued"])].groupby("family").mae.mean().idxmin()
    scores["selected"] = scores.index.isin(best.index) & scores.family.eq(selected)
    if predictions is None:
        predictions = pd.read_parquet(fc.OUT / "predictions.parquet").set_index("timestamp_utc")
    result = predictions[["actual_kwh", "decision_utc", "fit_history_end_utc", "assumed_available_utc",
                          "naive_kwh", "weather_kwh", "no_weather_kwh"]].copy()
    for r in best.itertuples():
        timed = fc.replay_model(frame, TARGET, r.family, r.parameter, variants[r.arm])
        if not timed.index.equals(result.index) or not timed.fit_history_end_utc.eq(result.fit_history_end_utc).all():
            raise ValueError("Mismatched weekly history")
        result[r.family + "_" + r.arm] = timed.prediction
        if r.family == selected:
            result[r.arm] = timed.prediction
    # Select one shared complexity on the average of both validation errors.
    # This contrast changes only access to guidance (same family and parameter).
    matched = scores[(scores.family == selected) & scores.arm.isin(["past", "issued"])]
    common_param = matched.groupby("parameter").mae.mean().idxmin()
    scores["matched"] = (scores.family == selected) & (scores.parameter == common_param) & scores.arm.isin(["past", "issued"])
    for arm in ["past", "issued"]:
        if common_param == scores[scores.selected & scores.arm.eq(arm)].parameter.item():
            result["same_" + arm] = result[arm]
        else:
            result["same_" + arm] = fc.replay_model(frame, TARGET, selected, int(common_param),
                                                    variants[arm]).prediction
    return result, scores


def run(output):
    frame = inputs()
    with threadpool_limits(limits=1):
        orders, validation = fit(frame)
    hours = frame.loc[orders.index]
    rows, daily = [], {}
    spread = (hours.rt_usd_mwh - hours.da_usd_mwh) / 1000
    actual = orders.actual_kwh
    days = orders.index.tz_convert(TZ).tz_localize(None).normalize()
    for k in orders.columns[4:]:
        q = orders[k]
        cost = (q * hours.da_usd_mwh + (actual - q) * hours.rt_usd_mwh) / 1000
        rows.append(dict(model=k, **fc.score(actual, q), flat_cost_usd=cost.sum(),
                         cost_per_mwh=cost.sum() * 1000 / actual.sum()))
    for name, old, new in (("original", "no_weather_kwh", "weather_kwh"),
                            ("issued", "past", "issued"), ("same", "same_past", "same_issued"), ("observed", "calendar", "past")):
        daily[name + "_mae_reduction_kwh"] = ((orders[old] - actual).abs() -
                                                (orders[new] - actual).abs()).groupby(days).mean()
        daily[name + "_saving_usd"] = ((orders[new] - orders[old]) * spread).groupby(days).sum()
    summary = pd.DataFrame(rows)
    output.mkdir(exist_ok=True, parents=True)
    validation.to_csv(output / "order_tuning.csv", index=False)
    orders.to_parquet(output / "orders.parquet", compression="zstd")
    summary.to_csv(output / "order_scores.csv", index=False)
    daily = pd.DataFrame(daily).rename_axis("date")
    daily.to_csv(output / "order_daily.csv")
    paired(daily, "orders").to_csv(output / "order_intervals.csv", index=False)
    print(validation[validation.selected].to_string(index=False))
    print(summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
