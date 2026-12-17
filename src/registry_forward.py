"""Replay six new measured Con Edison months under the original locked model."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import requests

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from . import registry_contest as previous
from .residential_registry import CROSSWALK, clean, score

ROOT = previous.ROOT
DATA = ROOT / "data/registry_2026"
OUT = ROOT / "outputs/registry_2026"
SOURCE = "https://data.ny.gov/resource/g2x3-izm4.csv"
QUERY = {
    "$select": "year,month,zip_code,value,number_of_accounts,unit",
    "$where": "utility_display_name='Consolidated Edison' AND data_class='electricity' "
    "AND data_field='1_nat_consumption' AND year='2026' AND month <= 6",
    "$order": "year,month,zip_code,value,number_of_accounts",
    "$limit": 50000,
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def acquire():
    """Retain source bytes and their hashes so the packaged benchmark runs offline."""
    dest = {}
    sources = []
    for file, url, params in [
        ("nyc_crosswalk.csv", CROSSWALK, None),
        ("reported.csv", SOURCE, QUERY),
    ]:
        answer = requests.get(url, params=params, timeout=90)
        answer.raise_for_status()
        dest[file] = answer.content
        sources.append(
            dict(
                file=file,
                url=answer.url,
                bytes=len(answer.content),
                sha256=hashlib.sha256(answer.content).hexdigest(),
            )
        )
    manifest = DATA / "sources.json"
    if manifest.exists() and sources != json.loads(manifest.read_text()):
        raise ValueError(
            "Publisher source changed since the scored release. Keep the frozen snapshots."
        )
    for name, content in dest.items():
        (DATA / name).write_bytes(content)
    (DATA / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    print("Two source snapshots acquired.")


def lock():
    design = json.loads((DATA / "design.json").read_text())
    selector = previous.OUT / "selection.json"
    if (
        design["selector_sha256"] != digest(selector)
        or json.loads(selector.read_text())["selected"] != design["selected_model"]
    ):
        raise ValueError("The previous model selection has changed")
    return design


def forecast(design):
    zips = pd.read_parquet(previous.OUT / "predictions.parquet", columns=["zip_code"])
    zips = zips.zip_code.unique()
    if len(zips) != 173:
        raise ValueError("Historical ZIP cohort changed")
    history = clean(pd.read_parquet(previous.DATA, filters=[("year", "<=", 2019)]))
    months = pd.period_range(
        design["first_test_month"], design["last_test_month"], freq="M"
    )
    models = [*design["comparators"], design["selected_model"]]
    pieces = []
    for month in months:
        cutoff = month.start_time.tz_localize(previous.TZ).tz_convert("UTC")
        wx = previous.month_weather(as_of=cutoff)
        one = previous.predict(history, pd.PeriodIndex([month]), wx)
        if set(one.zip_code) != set(zips):
            raise ValueError(
                "Training-only ZIP eligibility differs from the locked historical cohort"
            )
        block = one[["date", "zip_code", *models]].copy()
        block["issue_utc"] = cutoff
        block["first_day_available_utc"] = wx[3].loc[month, "first_day_available_utc"]
        if (
            len(block) != len(zips)
            or not (block.first_day_available_utc <= cutoff).all()
        ):
            raise ValueError(f"Missing or late weather forecast for {month}")
        pieces.append(block)
    return pd.concat(pieces, ignore_index=True).sort_values(
        ["date", "zip_code"], ignore_index=True
    )


def outcomes(guesses):
    for source in json.loads((DATA / "sources.json").read_text()):
        if digest(DATA / source["file"]) != source["sha256"]:
            raise ValueError(f"Source hash mismatch for {source['file']}")
    raw = pd.read_csv(DATA / "reported.csv")
    if len(raw) >= QUERY["$limit"] or set(raw.unit.str.upper()) != {"MWH"}:
        raise ValueError("Check source pagination or consumption units")
    nyc = raw[raw.zip_code.isin(pd.read_csv(DATA / "nyc_crosswalk.csv").ZCTA)]
    usable = clean(
        nyc.rename(columns={"value": "mwh", "number_of_accounts": "accounts"})
    )
    cols = ["date", "zip_code", "mwh", "accounts", "kwh_per_account"]
    paired = guesses.merge(
        usable[cols], on=["date", "zip_code"], how="left", validate="one_to_one"
    )
    if paired.isna().any().any() or len(paired) != 6 * 173:
        raise ValueError("Expected six observed monthly outcomes for every locked ZIP")
    coverage = dict(
        source_rows=len(raw),
        nyc_rows=len(nyc),
        usable_nyc_rows=len(usable),
        matched_zip_months=len(paired),
        months=paired.date.nunique(),
        zips=paired.zip_code.nunique(),
    )
    return paired, coverage


def tables(paired, design):
    models = [*design["comparators"], design["selected_model"]]
    errors = paired[models].sub(paired.kwh_per_account, axis=0)
    metrics = pd.DataFrame(
        [
            dict(
                model=model,
                **score(paired, model),
                mean_signed_error_kwh_account=errors[model].mean(),
            )
            for model in models
        ]
    )
    gains = (
        errors[design["comparators"]]
        .abs()
        .sub(errors[design["selected_model"]].abs(), axis=0)
    )
    gains.columns = ["gain_vs_" + col for col in gains]
    detail = pd.concat([paired[["zip_code", "date"]], gains], axis=1)
    monthly = detail.groupby("date")[list(gains)].mean()
    by_zip = detail.groupby("zip_code")[list(gains)].mean()
    sensitivity = []
    for col in gains:
        series = monthly[col]
        leave_one = (series.sum() - series) / (len(series) - 1)
        sensitivity.append(
            dict(
                comparator=col.removeprefix("gain_vs_"),
                mean_gain_kwh_account=series.mean(),
                months_improved=int((series > 0).sum()),
                zips_improved=int((by_zip[col] > 0).sum()),
                leave_one_month_min=leave_one.min(),
                leave_one_month_max=leave_one.max(),
            )
        )
    return {
        "metrics": metrics,
        "monthly": monthly.reset_index(),
        "by_zip": by_zip.reset_index(),
        "sensitivity": pd.DataFrame(sensitivity),
    }


def run(out, verify):
    design = lock()
    guesses = forecast(design)
    out.mkdir(parents=True, exist_ok=True)
    forecasts_file = out / "forecasts.parquet"
    if verify:
        pd.testing.assert_frame_equal(guesses, pd.read_parquet(forecasts_file))
    else:
        guesses.to_parquet(forecasts_file, compression="zstd", index=False)
    paired, coverage = outcomes(guesses)
    result = tables(paired, design)
    receipt = {
        **coverage,
        "selector_sha256": design["selector_sha256"],
        "design_sha256": digest(DATA / "design.json"),
        "training_end": design["training_end"],
        "selected_model": design["selected_model"],
    }
    for name, table in result.items():
        file = out / (name + ".csv")
        if verify:
            saved = pd.read_csv(
                file, parse_dates=["date"] if name == "monthly" else None
            )
            pd.testing.assert_frame_equal(table, saved, rtol=1e-11, atol=1e-11)
        else:
            table.to_csv(file, index=False)
    file = out / "predictions.parquet"
    audit_file = out / "coverage.json"
    if verify:
        pd.testing.assert_frame_equal(paired, pd.read_parquet(file))
        if json.loads(audit_file.read_text()) != receipt:
            raise ValueError("Coverage differs from raw records")
        print(
            "Six clipped weather archives reproduced all 1,038 forward predictions and their scores."
        )
    else:
        paired.to_parquet(file, compression="zstd", index=False)
        audit_file.write_text(json.dumps(receipt, indent=2) + "\n")
        print(
            result["metrics"].to_string(index=False),
            result["sensitivity"].to_string(index=False),
            sep="\n",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--acquire", action="store_true")
    actions.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.acquire:
        acquire()
    else:
        run(args.output, args.check)
