"""Compare scientific outputs from two replays, allowing floating-point roundoff."""

import argparse
from pathlib import Path

import pandas as pd


def read(path):
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="Reference project root")
    parser.add_argument("candidate", type=Path, help="Replayed project root")
    args = parser.parse_args()
    tables = {
        "forecast": ["predictions.parquet", "regional_predictions.parquet", "metrics.csv",
                     "validation.csv", "household_groups.csv", "monthly_metrics.csv"],
        "policy": ["hourly.parquet", "daily.csv", "household_monthly.parquet", "portfolio_monthly.csv",
                   "summary.csv", "paired_daily_ci.csv", "quarterly_settlement.csv"],
    }
    count = 0
    for group, files in tables.items():
        for name in files:
            path = Path("outputs", group, name)
            reference = read(args.reference / path)
            candidate = read(args.candidate / path)
            pd.testing.assert_frame_equal(reference, candidate, obj=str(path),
                                          check_exact=False, atol=1e-7, rtol=1e-9)
            count += 1
    print(f"Matched all columns in {count} forecast, household-bill and settlement tables.")


if __name__ == "__main__":
    main()
