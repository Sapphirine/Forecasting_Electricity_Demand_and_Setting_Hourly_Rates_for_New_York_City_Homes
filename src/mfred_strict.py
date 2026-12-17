"""Matched MFRED sensitivity with meter intervals and weather vintages strictly before 04:00 D-1."""

from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src import mfred
from src.mfred_refits import windows

FILE = "mfred_strict_predictions.parquet"
FROZEN = "strict_frozen_weather"
WEEKLY = "strict_refit_weather"


def strict_weather_predictions(data_root=mfred.ROOT):
    panel, market = mfred.load(Path(data_root))
    y = panel.actual_kwh
    ends = y.index + mfred.HOUR
    weather_available = (
        market[["cycle_utc", "jfk_cycle_utc"]].max(axis=1) + 6 * mfred.HOUR
    )
    if (
        weather_available.isna().any()
        or not (weather_available < market.decision_utc).all()
    ):
        raise ValueError(
            "Archived KLGA/KJFK weather crosses the strict purchase cutoff"
        )
    x = mfred.features(y, market, strict_cutoff=True)["weather"]
    has_features = x.notna().all(axis=1)
    known = has_features & y.notna()
    years = y.index.tz_convert(mfred.TZ).year
    first_validation = market.decision_utc[years == 2021].min()
    first_test = market.decision_utc[years == 2022].min()
    train = known & (ends < first_validation)
    validation = known & (years == 2021) & (ends < first_test)
    test = has_features & (years == 2022)
    if market.loc[test, ["rt_usd_mwh", "da_usd_mwh"]].isna().any().any():
        raise ValueError("A scored meter hour lacks an archived ex-post price")

    # Preserve the original validation candidates, estimator settings and common
    # support. Settlement prices enter only after the schedules have been issued.
    with threadpool_limits(limits=2):
        errors = {}
        for candidate in mfred.CANDIDATES:
            q = mfred.fit_predict(x, y, candidate, train, validation)
            errors[candidate] = float(np.mean(np.abs(q - y[validation])))
        choice = min(errors, key=errors.get)
        frozen_train = known & (ends < first_test)
        result = market.loc[test, ["decision_utc", "da_usd_mwh", "rt_usd_mwh"]].copy()
        result["actual_kwh"] = y[test]
        result[FROZEN] = mfred.fit_predict(x, y, choice, frozen_train, test)
        result[WEEKLY] = np.nan
        result["frozen_last_label_end_utc"] = ends[frozen_train][-1]
        result["refit_last_label_end_utc"] = pd.Series(
            pd.NaT, index=result.index, dtype="datetime64[ns, UTC]"
        )
        result["refit_cutoff_utc"] = result.refit_last_label_end_utc.copy()
        for _, cutoff, mask in windows(market, result):
            hours = result.index[mask]
            fit = known & (ends < cutoff)
            if len(hours):
                result.loc[hours, WEEKLY] = (
                    result.loc[hours, FROZEN]
                    if cutoff == first_test
                    else mfred.fit_predict(x, y, choice, fit, hours)
                )
                result.loc[hours, "refit_cutoff_utc"] = cutoff
                result.loc[hours, "refit_last_label_end_utc"] = ends[fit][-1]
    # Issue on feature availability alone; align the evaluation only after the
    # frozen and weekly schedules have been computed.
    result = result.loc[result.actual_kwh.notna()].copy()
    result["latest_meter_end_utc"] = result.decision_utc - mfred.HOUR
    result["weather_available_utc"] = weather_available.loc[result.index]
    result["selected_model"] = choice
    result.attrs = {
        "validation_fit_last_label_end_utc": ends[train][-1].isoformat(),
        "first_validation_purchase_utc": first_validation.isoformat(),
        "selection_last_label_end_utc": ends[validation][-1].isoformat(),
        "selection_deadline_utc": first_test.isoformat(),
        "validation_mae_kwh": errors,
    }
    if (
        result.isna().any().any()
        or not (
            (result.frozen_last_label_end_utc < first_test)
            & (result.refit_last_label_end_utc < result.refit_cutoff_utc)
            & (result.refit_cutoff_utc <= result.decision_utc)
            & (result.latest_meter_end_utc < result.decision_utc)
            & (result.weather_available_utc < result.decision_utc)
        ).all()
    ):
        raise ValueError("Strict MFRED forecast has missing rows or late inputs")
    # Mutating pending readings, including the one ending at 04:00, must leave
    # every weather-tree input unchanged on both DST transitions.
    for day in ("2022-03-13", "2022-11-06"):
        target = y.index.tz_convert(mfred.TZ).strftime("%Y-%m-%d") == day
        cutoff = market.decision_utc[target].iloc[0]
        changed = mfred.features(
            y.mask(ends >= cutoff, 1e8), market, strict_cutoff=True
        )["weather"]
        pd.testing.assert_frame_equal(x[target], changed[target], check_exact=True)
    return result
