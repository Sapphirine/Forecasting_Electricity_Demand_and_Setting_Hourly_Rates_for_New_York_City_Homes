"""Compare expanding and frozen Manhattan forecasts on the identical 2022 metered hours."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import mfred

OUT = mfred.ROOT / "outputs/mfred_refits"
ARMS = {"history": "history", "weather_ridge": "weather", "weather": "weather"}
MODELS = [f"{schedule}_{name}" for schedule in ("frozen", "refit") for name in ARMS]
PAIRS = [(f"frozen_{name}", f"refit_{name}") for name in ARMS] + [
    (f"{schedule}_{baseline}", f"{schedule}_weather")
    for schedule in ("frozen", "refit") for baseline in ("history", "weather_ridge")
]


def inputs():
    panel, market = mfred.load()
    y = panel.actual_kwh
    x = mfred.features(y, market, strict_cutoff=False)
    support = mfred.common_support(y, market, x)
    frozen = pd.read_parquet(mfred.OUT/"predictions.parquet")
    choices = json.loads((mfred.OUT/"selection.json").read_text())["models"]
    return y, market, x, support, frozen, choices


def windows(market, frozen):
    start = pd.Timestamp("2022-01-01")
    end = pd.Timestamp("2023-01-01")
    dates = frozen.index.tz_convert(mfred.TZ).tz_localize(None).normalize()
    for day in pd.date_range(start, end, freq="7D", inclusive="left"):
        first_hour = day.tz_localize(mfred.TZ)
        cutoff = market.at[first_hour, "decision_utc"]
        mask = (dates >= day) & (dates < min(end, day + pd.Timedelta(days=7)))
        yield day, cutoff, mask


def run(out):
    y, market, x, support, frozen, choices = inputs()
    prediction = frozen[["actual_kwh", "decision_utc", "da_usd_mwh", "rt_usd_mwh"]].copy()
    for name in ARMS:
        prediction[f"frozen_{name}"] = frozen[name]
        prediction[f"refit_{name}"] = np.nan
    fits = []
    for day, cutoff, mask in windows(market, frozen):
        train = support & (y.index + mfred.HOUR <= cutoff)
        test_hours = frozen.index[mask]
        fits.append(dict(first_delivery_date=day.date(), cutoff_utc=cutoff,
                         last_label_end_utc=y.index[train][-1] + mfred.HOUR,
                         fit_hours=int(train.sum()), test_hours=len(test_hours)))
        if len(test_hours):
            for name, arm in ARMS.items():
                prediction.loc[test_hours, f"refit_{name}"] = mfred.fit_predict(
                    x[arm], y, choices[name], train, test_hours)
    out.mkdir(parents=True, exist_ok=True)
    prediction.to_parquet(out/"predictions.parquet", compression="zstd")
    pd.DataFrame(fits).to_csv(out/"origins.csv", index=False)
    metrics, paired, _ = mfred.scores(prediction, MODELS, PAIRS)
    metrics.to_csv(out/"metrics.csv", index=False)
    paired.to_csv(out/"paired.csv", index=False)


def check(out):
    y, market, _, support, frozen, _ = inputs()
    p = pd.read_parquet(out/"predictions.parquet")
    origins = pd.read_csv(out/"origins.csv", parse_dates=["cutoff_utc", "last_label_end_utc"])
    pd.testing.assert_index_equal(p.index, frozen.index)
    assert np.isfinite(p[MODELS]).all().all()
    assert len(origins) == 53 and origins.test_hours.sum() == len(frozen)
    for key in ["actual_kwh", "decision_utc", "da_usd_mwh", "rt_usd_mwh"]:
        pd.testing.assert_series_equal(p[key], frozen[key])
    for name in ARMS:
        np.testing.assert_array_equal(p[f"frozen_{name}"], frozen[name])
    windows_expected = list(windows(market, frozen))
    for row, (day, cutoff, mask) in zip(origins.itertuples(), windows_expected, strict=True):
        eligible = support & (y.index + mfred.HOUR <= cutoff)
        assert row.first_delivery_date == str(day.date()) and row.cutoff_utc == cutoff
        assert row.last_label_end_utc == y.index[eligible][-1] + mfred.HOUR <= cutoff
        assert row.fit_hours == eligible.sum() and row.test_hours == mask.sum()
        assert (p.loc[mask, "decision_utc"] >= cutoff).all()
    first = windows_expected[0][2]
    for name in ARMS:
        np.testing.assert_allclose(p.loc[first, f"refit_{name}"], frozen.loc[first, name], atol=1e-7)
    metrics, paired, _ = mfred.scores(p, MODELS, PAIRS)
    for file, frame in [("metrics.csv", metrics), ("paired.csv", paired)]:
        pd.testing.assert_frame_equal(frame, pd.read_csv(out/file), rtol=1e-9)
    for row in metrics.itertuples():
        settled = (p.actual_kwh @ p.rt_usd_mwh + p[row.model] @ (p.da_usd_mwh-p.rt_usd_mwh)) / 1000
        np.testing.assert_allclose(row.cost_usd, settled)
    print(f"Verified {len(origins)} expanding windows and {len(frozen):,} matched delivery hours.")
    print(metrics[["model", "mae_kwh", "daily_peak_mae_kw", "cost_usd"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if not args.check:
            run(args.output)
        check(args.output)
