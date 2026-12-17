"""Verify weekly origins, source-cycle eligibility, perturbations and DST."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.forecast import OUT, TZ, features, weekly_naive
from src.order_controls import inputs, features as extended, TARGET
from src.weather_forecast import WEATHER, select_cycle

HOUR = pd.Timedelta(hours=1)


def source_runs():
    raw = pd.read_csv(WEATHER / "klga_gfs_mos.csv.gz", usecols=["runtime", "ftime", "tmp", "dpt"])
    for key in ("runtime", "ftime"):
        raw[key] = pd.to_datetime(raw[key], utc=True)
    return {r: block.set_index("ftime")[["tmp", "dpt"]].sort_index()
            for r, block in raw.drop_duplicates().groupby("runtime")}


def perturb(frame, runs, date, count):
    mask = frame.index.tz_convert(TZ).strftime("%Y-%m-%d") == date
    if mask.sum() != count:
        raise ValueError(f"Incorrect civil day length on {date}")
    idx = frame.index[mask]
    gate = frame.loc[mask, "decision_utc"].iloc[0]
    chosen, selected = select_cycle(runs, idx, gate)
    if not frame.loc[idx, "cycle_utc"].eq(chosen).all():
        raise ValueError(f"Wrong eligible archived cycle on {date}")
    np.testing.assert_allclose((selected - 32) * 5 / 9,
                               frame.loc[idx, ["forecast_temp_c", "forecast_dewpoint_c"]], atol=1e-12, rtol=0.)
    # Include an adversarial release at equality. It brackets the whole target day.
    changed_runs = {r: v if r + 6*HOUR < gate else v + 1000 for r, v in runs.items() if r < gate + 36*HOUR}
    changed_runs[gate - 6*HOUR] = selected + 2000
    r, after = select_cycle(changed_runs, idx, gate)
    if chosen != r:
        raise ValueError("A late MOS cycle was selected")
    pd.testing.assert_frame_equal(selected, after, check_exact=True)
    # Change every observation after the latest admissible interval. Moving
    # further back through gate - 47 h would overwrite *eligible* 48 h lags.
    measured = [TARGET, "temp_c", "dewpoint_c"]
    modified = frame.copy()
    modified.loc[frame.index > idx[-1] - 48*HOUR, measured] += 1000
    late = modified.assumed_available_utc >= gate
    modified.loc[late, ["forecast_temp_c", "forecast_dewpoint_c"]] -= 1000
    for variant in ("weather", "no_weather"):
        expected = features(frame, TARGET, variant).loc[idx]
        pd.testing.assert_frame_equal(expected, features(modified, TARGET, variant).loc[idx], check_exact=True)
        # Positive control at the boundary catches dropped or mis-indexed lags.
        positive = frame.copy()
        positive.loc[idx[-1] - 48*HOUR, TARGET] += 100
        if features(positive, TARGET, variant).at[idx[-1], "lag_2d"] == expected.at[idx[-1], "lag_2d"]:
            raise ValueError("Eligible history had no effect")
    changed = frame.copy()
    changed.loc[changed.index >= gate - HOUR, measured] += 1000
    changed.loc[late, ["forecast_temp_c", "forecast_dewpoint_c"]] -= 1000
    before, after = extended(frame), extended(changed)
    for arm in before:
        pd.testing.assert_frame_equal(before[arm].loc[idx], after[arm].loc[idx], check_exact=True)
    np.testing.assert_array_equal(before["issued"].loc[idx, "recent_load"], frame.at[gate - 2*HOUR, TARGET])


def check():
    pred = pd.read_parquet(OUT / "predictions.parquet").set_index("timestamp_utc")
    frame = inputs()
    np.testing.assert_allclose(frame.portfolio_kwh.loc[pred.index], pred.actual_kwh)
    if not ((pred.assumed_available_utc < pred.decision_utc)
            & (pred.fit_history_end_utc < pred.decision_utc)).all():
        raise ValueError("A fit or weather cycle crossed a purchase cutoff")
    if pred.fit_history_end_utc.nunique() != 27 or len(pred) != 4417 or pred.index.has_duplicates:
        raise ValueError("Incomplete held-out forecasts or weekly refit schedule")
    runs = source_runs()
    for date, count in [("2018-03-11", 23), ("2018-07-01", 24), ("2018-11-04", 25)]:
        perturb(frame, runs, date, count)
    np.testing.assert_allclose(weekly_naive(frame.portfolio_kwh).loc[pred.index], pred.naive_kwh)
    print("Verified weekly origins, actual MOS cycles, cutoff perturbations and both DST days.")


if __name__ == "__main__":
    check()
