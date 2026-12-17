"""Backtest frozen seasonal forecasts of reported NYC residential electricity per account."""

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/registry"
OUT = ROOT / "outputs/registry"
CROSSWALK = (
    "https://raw.githubusercontent.com/nychealth/coronavirus-data/"
    "e3bbdaa1130efc9a931a2e7083aa8fa17a94407c/Geography-resources/ZCTA-to-MODZCTA.csv"
)
PANELS = ("tzb9-c2c6", "g2x3-izm4")
TRAIN = [2016, 2017, 2018]
VALID = 2019
TEST = [2024, 2025]


def acquire():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = []

    def read(url, params=None):
        resp = requests.get(url, params=params, timeout=90)
        resp.raise_for_status()
        manifest.append(
            dict(
                url=resp.url,
                sha256=hashlib.sha256(resp.content).hexdigest(),
                bytes=len(resp.content),
            )
        )
        return pd.read_csv(io.BytesIO(resp.content))

    zips = read(CROSSWALK).ZCTA
    parts = []
    for id_ in PANELS:
        params = {
            "$select": "year,month,zip_code,value,number_of_accounts"
            + (",unit" if id_ == PANELS[1] else ""),
            "$where": "utility_display_name='Consolidated Edison' AND data_class='electricity' AND data_field='1_nat_consumption' AND year <= '2025'",
            "$order": "year,month,zip_code,value,number_of_accounts",
            "$limit": 100000,
        }
        frame = read("https://data.ny.gov/resource/" + id_ + ".csv", params)
        if len(frame) >= params["$limit"]:
            raise ValueError("The source query requires pagination.")
        if "unit" in frame and set(frame.unit.str.lower()) != {"mwh"}:
            raise ValueError("Unexpected unit of consumption.")
        frame = frame[frame.zip_code.isin(zips)].copy()
        frame["dataset"] = id_
        parts.append(frame.drop(columns="unit", errors="ignore"))
    raw = pd.concat(parts, ignore_index=True).rename(
        columns={"value": "mwh", "number_of_accounts": "accounts"}
    )
    raw.to_parquet(DATA / "reported.parquet", index=False)
    (DATA / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


def clean(raw):
    frame = raw[(raw.mwh >= 0) & (raw.accounts > 0)].copy()
    keys = ["year", "month", "zip_code"]
    if frame.duplicated(keys).any():
        raise ValueError("Multiple valid source values for a ZIP and month.")
    frame["date"] = pd.to_datetime(dict(year=frame.year, month=frame.month, day=1))
    frame["days"] = frame.date.dt.days_in_month
    frame["kwh_per_account"] = 1000 * frame.mwh / frame.accounts
    frame["daily_kwh"] = frame.kwh_per_account / frame.days
    return frame


def templates(history, latest):
    # The eligibility set is fixed at development time. Equal ZIP-month weights in tuning.
    counts = history.groupby("zip_code").date.nunique()
    eligible = counts[counts == 12 * history.year.nunique()].index
    h = history[history.zip_code.isin(eligible)]
    own = h.groupby(["zip_code", "month"]).daily_kwh.mean().rename("local")
    zip_mean = own.groupby(level=0).mean()
    # Pool per-account daily use, accounting for calendar month lengths and leap years.
    weighted_days = (h.accounts * h.days).groupby(h.month).sum()
    city_shape = h.groupby("month").mwh.sum() * 1000 / weighted_days
    seasonal = own.rename("daily").reset_index()
    seasonal["pooled"] = seasonal.zip_code.map(zip_mean) * seasonal.month.map(
        city_shape / city_shape.mean()
    )
    recent = h[h.year == latest].set_index(["zip_code", "month"]).daily_kwh
    return seasonal.set_index(["zip_code", "month"]).assign(naive=recent).reset_index()


def score(rows, col):
    e = (rows[col] - rows.kwh_per_account).abs()
    return {
        "zip_months": len(e),
        "zips": int(rows.zip_code.nunique()),
        "mae_kwh_account": float(e.mean()),
        "account_weighted_mae": float(np.average(e, weights=rows.accounts)),
    }


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(DATA / "reported.parquet")
    data = clean(raw)

    def joined(target_years, history_years):
        history = data[data.year.isin(history_years)]
        return data[data.year.isin(target_years)].merge(
            templates(history, max(history_years)),
            on=["zip_code", "month"],
            validate="many_to_one",
        )

    val = joined([VALID], TRAIN)
    tuning = []
    for weight in [0, 0.25, 0.5, 0.75, 1]:
        val["prediction"] = val.days * (weight * val.daily + (1 - weight) * val.pooled)
        tuning.append(dict(zip_shape_weight=weight, **score(val, "prediction")))
    tuning = pd.DataFrame(tuning)
    tuning.to_csv(OUT / "validation.csv", index=False)
    w = tuning.loc[tuning.mae_kwh_account.idxmin(), "zip_shape_weight"]
    test = joined(TEST, TRAIN + [VALID])
    test["seasonal_prediction"] = test.days * (w * test.daily + (1 - w) * test.pooled)
    test["latest_year_naive"] = test.days * test.naive
    test = test[
        [
            "date",
            "year",
            "month",
            "zip_code",
            "mwh",
            "accounts",
            "kwh_per_account",
            "seasonal_prediction",
            "latest_year_naive",
        ]
    ]
    test.to_parquet(OUT / "predictions.parquet", index=False)
    scores = []
    for yr, g in [("combined", test), *list(test.groupby("year"))]:
        for col in ["latest_year_naive", "seasonal_prediction"]:
            scores.append(dict(year=yr, model=col, **score(g, col)))
    pd.DataFrame(scores).to_csv(OUT / "metrics.csv", index=False)
    reported = (
        data.groupby(["year", "month"])
        .agg(
            reported_zips=("zip_code", "size"),
            accounts=("accounts", "sum"),
            mwh=("mwh", "sum"),
        )
        .reset_index()
    )
    reported["kwh_per_account"] = 1000 * reported.mwh / reported.accounts
    reported.to_csv(OUT / "coverage.csv", index=False)
    # Compare the exact same 2018 local months without downscaling monthly billing data.
    households = pd.read_parquet(
        ROOT / "data/processed/households.parquet",
        columns=["timestamp_utc", "baseline_kwh", "household_id"],
    )
    sim = (
        households.groupby(
            households.timestamp_utc.dt.tz_convert("America/New_York").dt.month
        ).baseline_kwh.sum()
        / households.household_id.nunique()
    )
    comparison = reported[reported.year.eq(2018)].copy()
    comparison["simulated_kwh_per_dwelling"] = comparison.month.map(sim)
    comparison.to_csv(OUT / "resstock_2018.csv", index=False)
    metadata = dict(
        train=TRAIN,
        validate=VALID,
        refit=TRAIN + [VALID],
        test=TEST,
        chosen_zip_shape_weight=float(w),
        raw_rows=len(raw),
        withheld_or_invalid_rows=len(raw) - len(data),
        valid_zip_months=len(data),
        available_years=sorted(data.year.unique().tolist()),
        unique_test_months=int(test.date.nunique()),
        median_monthly_scored_accounts=float(
            test.groupby("date").accounts.sum().median()
        ),
        test_scored_zip_months=len(test),
        test_valid_source_zip_months=int(data.year.isin(TEST).sum()),
        observed_2018_sum_of_monthly_means=float(comparison.kwh_per_account.sum()),
        simulated_2018_per_dwelling_kwh=float(sim.sum()),
    )
    (OUT / "design.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(pd.DataFrame(scores).to_string(index=False))
    print(json.dumps(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Refresh the two official public data queries and ZIP crosswalk.",
    )
    args = parser.parse_args()
    if args.fetch:
        acquire()
    run()
