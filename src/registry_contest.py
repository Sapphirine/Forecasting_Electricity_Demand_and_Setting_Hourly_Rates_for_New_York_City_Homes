"""Select a measured ZIP-month demand forecast using embargoed historical years."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .residential_registry import clean, score, templates

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/registry_contest"
DATA = ROOT / "data/registry/reported.parquet"
AIR = ROOT / "data/forecast_upgrade/airports.parquet"
TZ = "America/New_York"
FEATURES = ["cool", "heat", "weekend"]
MODELS = [
    "latest",
    "seasonal",
    "recent_blend",
    "zip_shrink",
    "calendar",
    "weather",
    "weather_lag",
    "weather_local",
    "weather_recent",
]


def month_weather(as_of=None):
    hourly = pd.read_parquet(
        AIR, columns=["forecast_temp_c", "jfk_temp_c", "cycle_utc", "jfk_cycle_utc"]
    )
    local = hourly.index.tz_convert(TZ)
    hourly = hourly.loc[local.year >= 2014].copy()
    available = hourly[["cycle_utc", "jfk_cycle_utc"]].max(axis=1) + pd.Timedelta(
        hours=6
    )
    if as_of is not None:
        # Audit an archive physically truncated at the historical decision.
        covers = hourly.index.tz_convert(TZ).date <= as_of.tz_convert(TZ).date()
        hourly = hourly.loc[covers & (available <= as_of)]
        available = available.loc[hourly.index]
    days = hourly.index.tz_convert(TZ).tz_localize(None).normalize()
    mean = hourly[["forecast_temp_c", "jfk_temp_c"]].mean(axis=1)
    # The measured weather proxy is the archived day-ahead forecast for each past hour.
    daily = (
        pd.DataFrame(
            {
                "cool": (mean - 18).clip(lower=0),
                "heat": (16 - mean).clip(lower=0),
                "last_issue": available,
            }
        )
        .groupby(days)
        .agg({"cool": "mean", "heat": "mean", "last_issue": "max"})
    )
    month = daily.index.to_period("M")
    actual = daily.groupby(month)[["cool", "heat"]].mean()
    starts = actual.index.to_timestamp().to_numpy(dtype="datetime64[D]")
    ends = (actual.index + 1).to_timestamp().to_numpy(dtype="datetime64[D]")
    actual["weekend"] = (
        actual.index.days_in_month - np.busday_count(starts, ends)
    ) / actual.index.days_in_month
    first = daily.groupby(month).first()
    issue = actual.index.to_timestamp().tz_localize(TZ).tz_convert("UTC")
    assert (first.last_issue.array <= issue).all()
    last_past_issue = daily.groupby(month).last_issue.max().shift(1)
    assert (last_past_issue.dropna().array <= issue[1:]).all()
    # Build expected target month entirely from earlier same-calendar months,
    # the first day's archived weather and the published civil calendar.
    clim = actual.groupby(actual.index.month)[["cool", "heat"]].transform(
        lambda s: s.expanding().mean().shift(1)
    )
    expected = 0.85 * clim + 0.15 * first[["cool", "heat"]]
    expected["weekend"] = actual.weekend  # determined only by calendar
    date = pd.DataFrame(
        {"issue_utc": issue, "first_day_available_utc": first.last_issue},
        index=actual.index,
    )
    tail = actual.shift(1)
    return actual, expected, tail, date


def inputs(months, wx, version, forecast):
    actual, expected, previous, _ = wx
    now = expected if forecast else actual
    a = now.loc[months, FEATURES].to_numpy().copy()
    if version != "current":
        a[:, :2] = (a[:, :2] + previous.loc[months, FEATURES[:2]].to_numpy()) / 2
    if not np.isfinite(a).all():
        raise ValueError("Missing weather estimate at a forecast origin")
    return a


def sensitivity(x, targets):
    # Normalize ZIPs before pooling. Nonnegative heating/cooling sensitivity
    # and mild quadratic shrinkage stabilize the 12- or 24-month validation fits.
    level = targets.mean(axis=0)
    y = targets / level
    intercept = np.ones(len(x))
    A = np.column_stack([intercept, x])
    penalty = np.diag([0, 1.5, 1.5, 1.5])
    design = np.vstack([A, penalty])
    city_coefs = lsq_linear(
        design,
        np.r_[y.mean(axis=1), np.zeros(4)],
        bounds=([-np.inf, 0, 0, -0.5], [np.inf, 1, 1, 0.5]),
    ).x
    # Estimate a ZIP deviation around the pooled response with a ridge prior;
    # weather-local uses 50% of this local deviation in its forecast.
    local = np.linalg.solve(
        A.T @ A + np.diag([1, 12, 12, 12]), A.T @ (y - (A @ city_coefs)[:, None])
    )
    local = city_coefs[:, None] + 0.5 * local
    local[1:3] = np.clip(local[1:3], 0, 1)
    local[3] = np.clip(local[3], -0.5, 0.5)
    return city_coefs[1:, None] * level, local[1:] * level


def predict(history, months, wx):
    if history.year.max() > 2019 or history.date.max() >= pd.Timestamp(
        f"{months.year.min() - 1}-01-01"
    ):
        raise ValueError("Training set enters the full-calendar-year release embargo")
    seasonal = templates(history, history.year.max()).set_index(["zip_code", "month"])
    zips = seasonal.index.get_level_values(0).unique().sort_values()
    h = history[history.zip_code.isin(zips)]
    targets = (
        h.pivot(index="date", columns="zip_code", values="daily_kwh")
        .reindex(columns=zips)
        .sort_index()
    )
    assert not targets.isna().any().any()
    train = targets.index.to_period("M")
    frames = []
    for dt in months:
        t = seasonal.xs(dt.month, level="month").reindex(zips)
        frames.append(
            pd.DataFrame(
                {
                    "latest": t.naive,
                    "seasonal": t.daily,
                    "recent_blend": 0.5 * (t.naive + t.daily),
                    "zip_shrink": 0.75 * t.daily + 0.25 * t.pooled,
                },
                index=zips,
            )
        )
    for version, sizes in [
        ("current", ["calendar", "weather"]),
        ("with_previous", ["weather_lag", "weather_local", "weather_recent"]),
    ]:
        x = inputs(train, wx, version, False)
        future = inputs(months, wx, version, True)
        pooled, local = sensitivity(x, targets.to_numpy())
        for i, dt in enumerate(months):
            observed = x[train.month == dt.month]
            for name in sizes:
                if name == "weather_recent":
                    # Equal weight on the latest year and historical mean in both the anchor and normalization.
                    ref = (observed[-1] + observed.mean(axis=0)) / 2
                    anchor = frames[i].recent_blend
                else:
                    ref = observed.mean(axis=0)
                    anchor = frames[i].seasonal
                delta = future[i] - ref
                if name == "calendar":
                    delta[:2] = 0
                coef = local if name == "weather_local" else pooled
                frames[i][name] = anchor + delta @ coef
    result = pd.concat(
        [block.clip(lower=0) * dt.days_in_month for block, dt in zip(frames, months)],
        keys=months.to_timestamp(),
        names=["date", "zip_code"],
    ).reset_index()
    return result


def main(select_only):
    OUT.mkdir(exist_ok=True, parents=True)
    history = clean(pd.read_parquet(DATA, filters=[("year", "<=", 2019)]))
    wx = month_weather()
    rows = []
    for year in [2018, 2019]:
        training = history[history.year <= year - 2]
        months = pd.period_range(f"{year}-01", periods=12, freq="M")
        guesses = predict(training, months, wx)
        valid = guesses.merge(
            history[history.year == year],
            on=["date", "zip_code"],
            validate="one_to_one",
        )
        for name in MODELS:
            rows.append(
                dict(
                    validation_year=year,
                    latest_training_year=int(training.year.max()),
                    model=name,
                    **score(valid, name),
                )
            )
    folds = pd.DataFrame(rows)
    folds.to_csv(OUT / "validation.csv", index=False)
    ranking = folds.groupby("model").mae_kwh_account.mean().reindex(MODELS)
    selected = str(ranking.idxmin())
    choice = dict(
        selected=selected,
        candidates=MODELS,
        validation_years=[2018, 2019],
        validation_embargo="one entire intervening calendar year",
        utility_training_end="2019-12-31",
        criterion="mean of two annual, equally ZIP-month-weighted MAEs, prespecified order breaks ties",
    )
    (OUT / "selection.json").write_text(json.dumps(choice, indent=2) + "\n")
    print(ranking.sort_values().to_string(), "\nSelected", selected, flush=True)
    if select_only:
        return
    guesses = predict(history, pd.period_range("2024-01", periods=24, freq="M"), wx)
    # All forecasts, including the ZIP selection, are already defined before loading labels.
    original = pd.read_parquet(ROOT / "outputs/registry/predictions.parquet")
    test = guesses.merge(
        original, on=["date", "zip_code"], validate="one_to_one"
    ).sort_values(["date", "zip_code"])
    assert len(test) == len(original) == 4146 and test.zip_code.nunique() == 173
    np.testing.assert_allclose(test.latest, test.latest_year_naive)
    np.testing.assert_allclose(test.seasonal, test.seasonal_prediction)
    dates = pd.PeriodIndex(test.date, freq="M")
    for name in wx[3]:
        test[name] = wx[3].loc[dates, name].array
    assert (test.first_day_available_utc <= test.issue_utc).all()
    test["selected"] = test[selected]
    test.to_parquet(OUT / "predictions.parquet", index=False, compression="zstd")
    metrics = []
    for year, data in [("combined", test), *list(test.groupby("year"))]:
        for name in ["latest", "seasonal", "selected"]:
            metrics.append(dict(year=year, model=name, **score(data, name)))
    table = pd.DataFrame(metrics)
    table.to_csv(OUT / "metrics.csv", index=False)
    monthly = (
        test.assign(
            gain=(test.latest - test.kwh_per_account).abs()
            - (test.selected - test.kwh_per_account).abs()
        )
        .groupby("date")
        .gain.mean()
    )
    monthly.rename("mae_reduction_vs_latest").to_csv(OUT / "monthly.csv")
    print(table.to_string(index=False))


def check():
    history = clean(pd.read_parquet(DATA, filters=[("year", "<=", 2019)]))
    saved = pd.read_parquet(OUT / "predictions.parquet")
    for date, group in saved.groupby("date"):
        cutoff = date.tz_localize(TZ).tz_convert("UTC")
        month = pd.PeriodIndex([date], freq="M")
        forecasts = predict(history, month, month_weather(as_of=cutoff)).set_index(
            "zip_code"
        )
        np.testing.assert_allclose(
            group[MODELS], forecasts.loc[group.zip_code, MODELS], rtol=0, atol=1e-9
        )
    print(
        "All nine forecasts reproduced at all 24 origins using only eligible raw weather vintages."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--select-only", action="store_true")
    actions.add_argument("--check", action="store_true")
    options = parser.parse_args()
    if options.check:
        check()
    else:
        main(options.select_only)
