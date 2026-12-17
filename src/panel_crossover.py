"""Bracket the warm annual aggregation crossover using nested portfolios with the same Parquet layout."""

import argparse
from pathlib import Path
import tempfile
from time import perf_counter

import pandas as pd
import pyarrow.parquet as pq

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .panel_audit import OUT, TZ, arrow_hourly, reference
from .partition_benchmark import session, spark_query, stage_city


SIZES = (256, 1024, 3072, 6144, 9216, 12854)


def stage_prefixes(directory, annual):
    """A month is stored home-major. Retain the first n complete dwelling histories in each file."""
    full = directory / str(SIZES[-1])
    info = stage_city(full, annual)
    for source in sorted(full.rglob("*.parquet")):
        parquet = pq.ParquetFile(source)
        per_home, remainder = divmod(parquet.metadata.num_rows, SIZES[-1])
        if remainder or not per_home:
            raise ValueError("Unexpected incomplete source month")
        writers = {}
        try:
            for n in SIZES[:-1]:
                file = directory / str(n) / source.relative_to(full)
                file.parent.mkdir(parents=True, exist_ok=True)
                writers[n] = pq.ParquetWriter(
                    file, parquet.schema_arrow, compression="zstd"
                )
            offset = 0
            for i in range(parquet.num_row_groups):
                if offset >= SIZES[-2] * per_home:
                    break
                table = parquet.read_row_group(i)
                for n, writer in writers.items():
                    keep = min(n * per_home - offset, len(table))
                    if keep > 0:
                        writer.write_table(table.slice(0, keep))
                offset += len(table)
        finally:
            for writer in writers.values():
                writer.close()
    return info


def run(directory, measurements, annual, repeats):
    info = stage_prefixes(directory, annual)
    refs = {}
    for n in SIZES:
        frame = arrow_hourly(directory / str(n))
        if len(frame) != info["city_hours"] or not (frame.homes == n).all():
            raise ValueError(f"Incomplete hourly cohort of {n}")
        refs[n] = frame
    source = reference("citywide12854")
    if not annual:
        source = source[source.index.tz_convert(TZ).month >= 7]
    pd.testing.assert_frame_equal(
        source, refs[SIZES[-1]], check_freq=False, check_dtype=False
    )

    spark = session(8)
    rows = []
    try:
        for trial in range(repeats + 1):
            engines = (
                ("pandas_arrow", "spark8")
                if trial % 2 == 0
                else ("spark8", "pandas_arrow")
            )
            sizes = SIZES if trial % 2 == 0 else reversed(SIZES)
            for n in sizes:
                path = directory / str(n)
                for engine in engines:
                    start = perf_counter()
                    if engine == "spark8":
                        actual, scan = spark_query(spark, path, "all_months")
                    else:
                        actual = arrow_hourly(path)
                    elapsed = perf_counter() - start
                    if (
                        engine == "spark8"
                        and scan["numFiles"] != info["city_partitions"]
                    ):
                        raise ValueError(f"Missing files for {n}")
                    pd.testing.assert_frame_equal(
                        actual, refs[n], check_freq=False, check_dtype=False
                    )
                    rows.append(
                        dict(
                            homes=n,
                            hours=len(actual),
                            household_hours=n * len(actual),
                            engine=engine,
                            trial=trial,
                            seconds=elapsed,
                        )
                    )
    finally:
        spark.stop()
    measurements.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(measurements, index=False)


def check(file):
    rows = pd.read_csv(file)
    keys = ["homes", "engine", "trial"]
    full = pd.MultiIndex.from_product(
        [SIZES, ("pandas_arrow", "spark8"), range(rows.trial.max() + 1)], names=keys
    )
    if not rows.set_index(keys).index.sort_values().equals(full.sort_values()):
        raise ValueError("Incomplete or duplicated cohort/engine trials")
    if (
        rows.trial.max() < 1
        or rows.hours.nunique() != 1
        or rows.hours.iloc[0] not in (4417, 8760)
        or not (rows.household_hours == rows.homes * rows.hours).all()
        or not (rows.seconds > 0).all()
    ):
        raise ValueError("Invalid cohort scope or elapsed time")
    medians = (
        rows.loc[rows.trial.gt(0)]
        .groupby(["homes", "engine"])
        .seconds.median()
        .unstack()
    )
    print(medians.round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--annual-cache",
        action="store_true",
        help="Requires the full local annual hourly cache.",
    )
    p.add_argument("--output", type=Path, default=OUT / "crossover.csv")
    p.add_argument(
        "--check",
        action="store_true",
        help="Read stored results without launching Spark.",
    )
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("--repeats must be positive")
    if not args.check:
        with tempfile.TemporaryDirectory() as directory:
            run(Path(directory), args.output, args.annual_cache, args.repeats)
    check(args.output)


if __name__ == "__main__":
    main()
