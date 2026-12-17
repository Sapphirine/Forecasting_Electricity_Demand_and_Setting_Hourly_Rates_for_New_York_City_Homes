"""Recompute context-specific rankings, delay sensitivity and segmentation controls."""

import argparse
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from .spark_household_groups import reference
from .inference import block_means
from .market_clock import OUT, ROOT
from .tsfm_calibration import (
    _normalize,
    _correction,
    calibrate,
    TARGET_ALPHA,
    HOUR,
    SETTLEMENT_DELAY,
)

BASE = ROOT / "outputs/tsfm"
CHOICES = {
    "residential": {"100", "12854"},
    "mfred": {"390"},
    "zonej": {"region"},
    "losalamos": {"119"},
}


def clusters():
    x, original = reference()
    comparison = pd.read_csv(
        ROOT / "outputs/partition_benchmark/mllib_groups.csv", index_col="household_id"
    )
    spark = comparison.loc[x.index, "mllib_group"].to_numpy()
    np.testing.assert_allclose(
        comparison.loc[x.index, x.columns], x, atol=1e-12, rtol=0
    )
    contrasts = {}
    fits = []
    for ddof in (0, 1):
        scaled = (x - x.mean()) / x.std(ddof=ddof)
        for n_init in (1, 30):
            km = KMeans(n_clusters=2, n_init=n_init, random_state=6893).fit(scaled)
            means = x.groupby(km.labels_).flex_share.mean()
            labels = np.where(km.labels_ == means.idxmin(), "Lower flex", "Higher flex")
            contrasts[ddof, n_init] = labels
            fits.append(
                dict(
                    ddof=ddof,
                    n_init=n_init,
                    changed_vs_original=(labels != original).sum(),
                    changed_vs_spark=(labels != spark).sum(),
                    ari_vs_spark=adjusted_rand_score(spark, labels),
                    inertia=km.inertia_,
                )
            )
    for n_init in (1, 30):
        np.testing.assert_array_equal(contrasts[0, n_init], contrasts[1, n_init])
    np.testing.assert_array_equal(contrasts[0, 30], original.to_numpy())
    return pd.DataFrame(fits)


def losalamos(folder, identity, context):
    data = _normalize(
        pd.read_parquet(folder / "multiscale_predictions/losalamos.parquet")
    )
    by_scale = pd.read_csv(folder / "multiscale_by_scale.csv")
    bench = by_scale[
        (by_scale.domain == "losalamos") & (by_scale.period == "full_holdout")
    ]
    bench = bench.pivot(
        index="scale", columns="model", values="mae_per_meter_or_apartment_or_home"
    )
    rows = []
    for scale, part in data[data.period == "test"].groupby("scale", observed=True):
        n = int(scale)
        days = (
            part.timestamp_utc.dt.tz_convert(part.timezone.iloc[0])
            .dt.tz_localize(None)
            .dt.normalize()
        )
        errors = (
            part[["baseline", "univariate", "weather", "adapted"]].astype(float)
            .sub(part.actual, axis=0)
            .abs()
            / n
        )
        # All meter compositions are correlated. Resample the calendar once per draw.
        calendar = pd.date_range(days.min(), days.max())
        counts = part.groupby(days).size().reindex(calendar, fill_value=0)
        if part.duplicated(["series_id", "timestamp_utc"]).any():
            raise ValueError("Duplicate portfolio hour")
        row = dict(
            context=context,
            device=identity["gpu"],
            adaptation=identity["adaptation"],
            meters=n,
            series=part.series_id.nunique(),
            days=len(calendar),
            hours=part.timestamp_utc.nunique(),
        )
        for model, series in errors.items():
            value = series.mean()
            np.testing.assert_allclose(
                value, bench.loc[str(scale), model], atol=1e-9, rtol=0
            )
            row[model] = value
        gain = (
            (errors.baseline - errors.univariate)
            .groupby(days)
            .sum()
            .reindex(calendar, fill_value=0)
        )
        row["gain"] = gain.sum() / counts.sum()
        for b in (7, 28):
            row[f"lo{b}"], row[f"hi{b}"] = np.quantile(
                block_means(gain, b) / block_means(counts, b), [0.025, 0.975]
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values("meters")


def per_hour(trace, step):
    """Update 24 quantile corrections in native units, using only released misses.

    One initialization per hour from eligible validation scores. Choose the
    scale from validation interval widths. At each gate finish all released
    feedback before issuing any interval for the next civil day.
    """
    if not 0 < step <= 1:
        raise ValueError("Invalid step")
    times = pd.DatetimeIndex(trace.timestamp_utc)
    hour = times.tz_convert(trace.timezone.iloc[0]).hour.to_numpy()
    if not times.is_monotonic_increasing or not times.is_unique:
        raise ValueError("Need sorted distinct physical hours")
    cut = pd.DatetimeIndex(trace.cutoff_utc)
    release = times + HOUR + SETTLEMENT_DELAY
    val = trace.period.eq("validation").to_numpy()
    start = val.sum()
    if not val[:start].all() or start == len(times) or not cut.is_monotonic_increasing:
        raise ValueError("Expected validation followed by chronological tests")
    lo, hi, y = [trace[key].to_numpy(float) for key in ("q10", "q90", "actual")]
    scores = np.maximum(lo - y, y - hi)
    initial = val & (release <= cut[start])
    correction = np.array(
        [_correction(scores[initial & (hour == h)], TARGET_ALPHA) for h in range(24)]
    )
    rate = step * np.median(hi[initial] - lo[initial])
    if not rate > 0:
        raise ValueError("Need positive validation width")
    out = np.empty((len(times), 2))
    miss = np.full(len(times), np.nan)
    pointer = start
    for index in range(start, len(times)):
        while pointer < index and release[pointer] <= cut[index]:
            correction[hour[pointer]] += rate * (miss[pointer] - TARGET_ALPHA)
            pointer += 1
        if pointer < index and release[pointer] <= cut[index]:
            raise ValueError("Unprocessed feedback")
        k = correction[hour[index]]
        mid = (lo[index] + hi[index]) / 2
        left, right = min(lo[index] - k, mid), max(hi[index] + k, mid)
        miss[index] = float(y[index] < left or y[index] > right)
        out[index] = (left, right)
    return out[start:]


def calibration(folder, domain, context):
    f = _normalize(pd.read_parquet(folder / f"multiscale_predictions/{domain}.parquet"))
    for scale in sorted(CHOICES[domain]):
        trace = f[f.scale == scale].sort_values("timestamp_utc").reset_index(drop=True)
        if (
            trace.series_id.nunique() != 1
            or not (trace.last_meter_end_utc < trace.cutoff_utc).all()
            or not (trace.weather_available_utc < trace.cutoff_utc).all()
        ):
            raise ValueError(f"Invalid archive eligibility {domain} {scale}")
        logged = calibrate(trace)
        actual = logged.actual.to_numpy()
        ranges = {
            method: logged[[method + "_lower", method + "_upper"]].to_numpy()
            for method in ("raw", "split_cqr", "rolling_cqr", "aci")
        }
        for eta in (0.01, 0.05):
            ranges[f"hour_{eta:g}"] = per_hour(trace, eta)
        for method, interval in ranges.items():
            lo, hi = interval.T
            miss = (actual < lo) | (actual > hi)
            if np.any(lo > hi) or not np.isfinite(interval).all():
                raise ValueError("Invalid endpoints")
            delay = (
                pd.DatetimeIndex(logged.timestamp_utc)
                + HOUR
                + SETTLEMENT_DELAY
                - pd.DatetimeIndex(logged.cutoff_utc)
            ) / HOUR
            yield dict(
                domain=domain,
                scale=scale,
                context=context,
                method=method,
                unit=trace.unit.iloc[0],
                hours=len(logged),
                delay_min=delay.min(),
                delay_max=delay.max(),
                coverage=1 - miss.mean(),
                width=np.mean(hi - lo),
                interval_score=np.mean(
                    hi
                    - lo
                    + 2
                    / TARGET_ALPHA
                    * (np.maximum(lo - actual, 0) + np.maximum(actual - hi, 0))
                ),
                bound_hours=int(
                    ((logged.aci_alpha <= 0.01) | (logged.aci_alpha >= 0.99)).sum()
                )
                if method == "aci"
                else 0,
            )


def tables():
    yield "group_sensitivity.csv", clusters()
    crossings, intervals = [], []
    for folder, context in [(BASE, 192), (BASE / "l4_auto", 512)]:
        for domain in CHOICES:
            receipt = json.loads((folder / f"{domain}_chronos2_run.json").read_text())
            if receipt["context_length"] != context or ("L4" in receipt["gpu"]) != (
                context == 512
            ):
                raise ValueError("Context or hardware changed")
            if domain == "losalamos":
                crossings.append(losalamos(folder, receipt, context))
            intervals.extend(calibration(folder, domain, context))
    yield "contexts.csv", pd.concat(crossings, ignore_index=True)
    yield "delayed_intervals.csv", pd.DataFrame(intervals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name, table in tables():
            path = OUT / name
            if args.write:
                OUT.mkdir(parents=True, exist_ok=True)
                table.to_csv(path, index=False)
            pd.testing.assert_frame_equal(
                table, pd.read_csv(path), atol=1e-7, rtol=1e-9
            )
            print(name, len(table), "controls verified")


if __name__ == "__main__":
    main()
