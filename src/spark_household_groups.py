"""Independently recover pretest load-shape features and fit the two-group Spark MLlib model."""

import argparse
from hashlib import sha256
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .panel_audit import OUT, PANEL, ROOT, TZ


def reference():
    frame = pd.read_csv(ROOT / "outputs/forecast/household_groups.csv").set_index(
        "household_id"
    )
    return frame.drop(columns=["cluster", "group"]), frame.group.rename(
        "original_group"
    )


def fit():
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.feature import StandardScaler, VectorAssembler
    from pyspark.sql import functions as f
    from .partition_benchmark import session

    expected, labels = reference()
    spark = session(2)
    try:
        stop = pd.Timestamp("2018-04-30", tz=TZ).value
        panel = spark.read.parquet(str(PANEL)).filter(
            (f.col("month") <= 4) & (f.col("timestamp_utc") < stop)
        )
        per_hour = panel.groupBy("household_id", "local_hour").agg(
            f.avg("baseline_kwh").alias("shape"),
            f.sum("baseline_kwh").alias("kwh"),
            f.sum("flexible_kwh").alias("flex"),
        )
        shape = (
            per_hour.groupBy("household_id")
            .pivot("local_hour", list(range(24)))
            .agg(f.first("shape"))
        )
        totals = per_hour.groupBy("household_id").agg(
            f.sum("shape").alias("scale"),
            (f.sum("flex") / f.sum("kwh")).alias("flex_share"),
        )
        hours = [f"hour_{h:02d}" for h in range(24)]
        features = shape.join(totals, "household_id").select(
            "household_id",
            *[
                (f.col(str(h)) / f.col("scale")).alias(key)
                for h, key in enumerate(hours)
            ],
            "flex_share",
        )
        features = features.withColumn(
            "evening_share",
            reduce(lambda a, b: a + b, [f.col(k) for k in hours[17:22]]),
        )
        # The final 100 feature rows have a deterministic input order for seeded initialization.
        features = features.orderBy("household_id").coalesce(1).cache()
        computed = features.toPandas().set_index("household_id").sort_index()
        expected = expected.sort_index()
        pd.testing.assert_index_equal(computed.index, expected.index, check_names=False)
        np.testing.assert_allclose(
            computed[expected.columns], expected, atol=1e-12, rtol=1e-10
        )
        assembled = VectorAssembler(
            inputCols=list(expected.columns), outputCol="raw"
        ).transform(features)
        scaled = (
            StandardScaler(
                inputCol="raw", outputCol="features", withMean=True, withStd=True
            )
            .fit(assembled)
            .transform(assembled)
        )
        clustering = KMeans(k=2, seed=6893, initMode="k-means||", maxIter=100, tol=1e-6)
        assignments = (
            clustering.fit(scaled)
            .transform(scaled)
            .select("household_id", "prediction", "flex_share")
            .toPandas()
        )
        groups = assignments.groupby("prediction").flex_share.mean().sort_values().index
        assignments["mllib_group"] = assignments.prediction.map(
            dict(zip(groups, ["Lower flex", "Higher flex"]))
        )
        result = computed.join(assignments.set_index("household_id").mllib_group).join(
            labels
        )
        return result
    finally:
        spark.stop()


def check(stored, *, published=False):
    features, labels = reference()
    expected = features.sort_index()
    pd.testing.assert_index_equal(stored.index, expected.index)
    np.testing.assert_allclose(
        stored[expected.columns], expected, atol=1e-12, rtol=1e-10
    )
    pd.testing.assert_series_equal(stored.original_group, labels.sort_index())
    if set(stored.mllib_group) != {"Higher flex", "Lower flex"}:
        raise ValueError("Expected two MLlib household groups")
    # This is the hash of the sorted ID-to-group mapping, independent of float
    # formatting. It detects swaps within a class that an agreement count misses.
    digest = sha256(stored.mllib_group.to_csv(lineterminator="\n").encode()).hexdigest()
    if published and digest != "1d38ccba72c6a2169c3b45fbc9b49fde7f2fc0823888fb5342da3ffb99557a08":
        raise ValueError("Published MLlib assignment changed")
    agreements = int((stored.mllib_group == stored.original_group).sum())
    print(
        f"{len(features.columns)} features matched across {len(stored)} homes. "
        f"{agreements} same labels after alignment by flexible share, "
        f"adjusted Rand index {adjusted_rand_score(stored.original_group, stored.mllib_group):.3f}."
    )


def citywide_mllib():
    """Refit all four citywide segments with the independent Spark MLlib implementation."""
    from pyspark.ml.clustering import KMeans
    from pyspark.ml.feature import StandardScaler, VectorAssembler
    from .forecast import CITYWIDE_K, REFIT_END, SEED, citywide_clusters, citywide_shape_features
    from .partition_benchmark import session
    from .tariff_inputs import read_development

    homes, base, flex, times = read_development()
    features = citywide_shape_features(homes, base, flex, times, REFIT_END).sort_index()
    reference_labels = citywide_clusters(features)
    spark = session(2)
    try:
        frame = spark.createDataFrame(features.reset_index()).orderBy("household_id").coalesce(1)
        vectors = VectorAssembler(inputCols=list(features), outputCol="raw").transform(frame)
        scaled = StandardScaler(inputCol="raw", outputCol="features", withMean=True,
                                withStd=True).fit(vectors).transform(vectors).cache()
        records = []
        for k in CITYWIDE_K:
            if k == 1:
                labels = pd.Series(0, index=features.index)
            else:
                fitted = KMeans(k=k, seed=SEED, maxIter=100, tol=1e-6).fit(scaled)
                raw = fitted.transform(scaled).select("household_id", "prediction").toPandas()
                raw = raw.set_index("household_id").prediction.reindex(features.index)
                order = features.flex_share.groupby(raw).mean().sort_values().index
                labels = raw.map(dict(zip(order, range(k))))
            counts = labels.value_counts()
            if counts.size != k or counts.sum() != len(homes):
                raise ValueError("Missing households or empty Spark segment.")
            records.append(dict(k=k, homes=len(homes), smallest_group=int(counts.min()),
                                largest_group=int(counts.max()),
                                adjusted_rand=adjusted_rand_score(reference_labels[f"k{k}"], labels)))
        return pd.DataFrame(records)
    finally:
        spark.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--citywide", action="store_true", help="Fit K=1,2,4,8 across NYC")
    parser.add_argument("--refit", action="store_true", help="Repeat the primary Spark fit during --check")
    parser.add_argument("--output", type=Path, default=OUT, help="Directory for the measured group assignments.")
    args = parser.parse_args()
    if args.refit and (not args.check or args.citywide):
        parser.error("Use --refit with --check on the 100-home roster")
    if args.citywide:
        path = args.output / "citywide_mllib.csv"
        frame = citywide_mllib()
        if args.check:
            pd.testing.assert_frame_equal(pd.read_csv(path), frame, rtol=0, atol=1e-10)
        else:
            args.output.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False)
        print(frame.to_string(index=False))
        return
    path = args.output / "mllib_groups.csv"
    if args.check:
        stored = pd.read_csv(path, index_col="household_id").sort_index()
        check(stored, published=True)
        if args.refit:
            fitted = fit().sort_index()
            pd.testing.assert_frame_equal(stored, fitted, atol=1e-12, rtol=1e-10)
            print("Reproduced the 100-home Spark MLlib fit from pretest meter rows.")
    else:
        result = fit()
        check(result)
        args.output.mkdir(parents=True, exist_ok=True)
        result.to_csv(path)


if __name__ == "__main__":
    main()
