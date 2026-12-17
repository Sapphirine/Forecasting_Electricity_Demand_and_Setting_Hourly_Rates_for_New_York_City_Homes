"""Test prior-day issued weather added to nested portfolios of Los Alamos smart meters."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .losalamos import LAGS, TEST_ORIGIN, block_indices, calendar_features, read_panel
from .losalamos_weather_inputs import CLOCKS, HOUR, INPUT, validate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/losalamos_weather"
SIZES = (1, 5, 15, 50, 118, 119)
ARMS = ("history", "weather", "history_all_years")
SCOPES = ("available", "same_119")
EXAMPLE = pd.Timestamp("2018-01-15")
KEYS = ["clock", "scope", "size", "day"]


def prep_weather(w):
    t, dp = w.temp_c.to_numpy(), w.dewpoint_c.to_numpy()
    heat, cool = np.maximum(18 - t, 0), np.maximum(t - 18, 0)
    angle = w.index.hour.to_numpy() * (2 * np.pi / 24)
    hour = np.column_stack([f(n * angle) for n in (1, 2) for f in (np.sin, np.cos)])
    return np.column_stack(
        [
            t,
            dp,
            heat,
            cool,
            np.maximum(t - 24, 0),
            hour * heat[:, None],
            hour * cool[:, None],
        ]
    )


def stage(panel, w, year):
    clock = panel.index
    cutoff = pd.Timestamp(year, 1, 1) - pd.Timedelta(hours=20)
    training = clock + HOUR <= cutoff
    until = TEST_ORIGIN if year == 2017 else clock[-1] + HOUR
    delivery = (clock >= pd.Timestamp(year, 1, 1)) & (clock + HOUR <= until)
    # Keep full calendar days in the tensor. The last embargoed 2017 day is unavailable for scoring.
    period = clock.year == 2017 if year == 2017 else clock.year >= 2018
    p = np.full((period.sum(), panel.shape[1], 4), np.nan)
    p[:, :, 0] = panel.to_numpy()[period]
    p[~delivery[period], :, 0] = np.nan
    weather = prep_weather(w.reindex(clock))
    issued = np.isfinite(weather).all(axis=1)
    calendar = calendar_features(clock)
    audit = []
    for i, (meter, target) in enumerate(panel.items()):
        lags = np.column_stack(
            [target.shift(lag).to_numpy(dtype=float) for lag in LAGS]
        )
        known = np.isfinite(lags).all(axis=1)
        history = np.column_stack([lags, calendar])
        full = training & known & target.notna().to_numpy()
        matched = full & issued
        use = period & known & issued
        for a, arm in enumerate(ARMS):
            features = (
                np.column_stack([history, weather]) if arm == "weather" else history
            )
            fit = full if arm == "history_all_years" else matched
            scale = StandardScaler().fit(features[fit])
            model = Ridge(alpha=100.0, solver="cholesky").fit(
                scale.transform(features[fit]), target[fit]
            )
            if use.any():
                p[use[period], i, 1 + a] = np.maximum(
                    0.0, model.predict(scale.transform(features[use]))
                )
        audit.append(
            dict(
                meter_id=meter,
                stage=year,
                full_fit_hours=full.sum(),
                fit_hours=matched.sum(),
                last_fit_label_end=clock[matched][-1] + HOUR,
                cutoff=cutoff,
            )
        )
    days = clock[period][::24]
    return days, p.reshape(len(days), 24, panel.shape[1], 4), pd.DataFrame(audit)


def group_sums(ordered, size):
    # Slots × ordered meters × (actual, history, weather, full-history).
    if size == 1:
        return ordered
    if size == ordered.shape[1]:
        return ordered.sum(axis=1, keepdims=True)
    extended = np.concatenate((ordered, ordered[:, : size - 1, :]), axis=1)
    zero = np.zeros((24, 1, 4))
    total = np.concatenate((zero, np.nancumsum(extended, axis=1)), axis=1)
    missing = np.concatenate((zero, np.cumsum(~np.isfinite(extended), axis=1)), axis=1)
    return np.where(
        missing[:, size:] == missing[:, :-size],
        total[:, size:] - total[:, :-size],
        np.nan,
    )


def score_groups(day, arr, clock_name, scope, size):
    actual = arr[:, :, :1]
    error = arr[:, :, 1:] - actual
    valid = np.isfinite(actual[:, :, 0])
    complete = valid.all(axis=0)
    peak_err = np.abs(
        arr[:, complete, 1:].max(axis=0) - arr[:, complete, :1].max(axis=0)
    )
    row = dict(
        day=day,
        clock=clock_name,
        scope=scope,
        size=size,
        portfolio_hours=int(valid.sum()),
        unique_hours=int(valid.any(axis=1).sum()),
        portfolio_days=int(complete.sum()),
        windows=valid.shape[1],
    )
    for j, arm in enumerate(ARMS):
        row[f"{arm}_abs"] = np.nansum(np.abs(error[:, :, j]))
        row[f"{arm}_sq"] = np.nansum(error[:, :, j] ** 2)
        row[f"{arm}_peak"] = peak_err[:, j].sum()
    return row


def day_rows(day, forecasts, clock_name):
    # Portfolio membership depends only on forecastable inputs at the cutoff.
    eligible = np.isfinite(forecasts[:, :, 1:]).all(axis=(0, 2))
    roster = forecasts[:, eligible]
    rows = []
    for scope in SCOPES:
        if scope == "same_119":
            if roster.shape[1] < 119:
                continue
            panel = roster[:, :119].copy()
            # Require the same observed target hours across all sizes in this comparison.
            panel[~np.isfinite(panel[:, :, 0]).all(axis=1), :, 0] = np.nan
        else:
            panel = roster
        for n in SIZES:
            if panel.shape[1] >= n:
                rows.append(
                    score_groups(day, group_sums(panel, n), clock_name, scope, n)
                )
    return rows


def summarize(daily):
    rows = []
    for name, start, end in (
        ("validation_2017", "2017-01-01", "2017-12-31"),
        ("test_2018", "2018-01-01", "2018-12-31"),
        ("test_2019", "2019-01-01", "2019-12-31"),
        ("test_pooled", "2018-01-01", "2019-12-31"),
    ):
        dates = pd.date_range(start, end, freq="D")
        draws = block_indices(len(dates))
        subset = daily[daily.day.between(start, end)]
        for (clock, scope, size), data in subset.groupby(["clock", "scope", "size"]):
            d = data.set_index("day").reindex(dates, fill_value=0)
            n, days = d.portfolio_hours.sum(), d.portfolio_days.sum()
            if not n:
                continue
            row = dict(
                period=name,
                clock=clock,
                scope=scope,
                size=size,
                unique_hours=d.unique_hours.sum(),
                unique_days=d.portfolio_hours.gt(0).sum(),
                portfolio_hours=n,
                complete_portfolio_days=days,
            )
            for arm in ARMS:
                row[arm + "_mae_kwh_per_meter"] = d[arm + "_abs"].sum() / (size * n)
                row[arm + "_rmse_kwh_per_meter"] = (
                    np.sqrt(d[arm + "_sq"].sum() / n) / size
                )
                row[arm + "_peak_mae_kw"] = (
                    d[arm + "_peak"].sum() / days if days else np.nan
                )
            gain = d.history_abs - d.weather_abs
            row["gain_kwh_per_meter"] = gain.sum() / (n * size)
            denominator = d.portfolio_hours.to_numpy()[draws].sum(axis=1) * size
            has = denominator > 0
            bootstrap = gain.to_numpy()[draws].sum(axis=1)[has] / denominator[has]
            row["gain_lower95"], row["gain_upper95"] = np.quantile(
                bootstrap, [0.025, 0.975]
            )
            row["gain_pct"] = (
                100 * row["gain_kwh_per_meter"] / row["history_mae_kwh_per_meter"]
            )
            rows.append(row)
    return pd.DataFrame(rows)


def plot_gain(metrics, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = metrics.query(
        "period == 'test_2018' and scope == 'same_119' and clock == 'mountain' and size != 118"
    ).sort_values("size")
    gain = data.gain_kwh_per_meter.to_numpy() * 1000
    lo, hi = data.gain_lower95.to_numpy() * 1000, data.gain_upper95.to_numpy() * 1000
    fig, ax = plt.subplots(figsize=(6.4, 3.0), layout="constrained")
    y = np.arange(len(gain))
    ax.axvline(0, color="#849199", linewidth=1.0)
    ax.errorbar(
        gain,
        y,
        xerr=[gain - lo, hi - gain],
        fmt="o",
        color="#11786d",
        ecolor="#11786d",
        capsize=3.2,
        markersize=6,
        linewidth=1.7,
    )
    ax.set_yticks(y, [f"{n} meter" if n == 1 else f"{n} meters" for n in data["size"]])
    ax.invert_yaxis()
    ax.set_xlabel(
        "Reduction in hourly MAE per meter (Wh)  →  lower error with weather",
        fontsize=9,
    )
    ax.set_title(
        "Issued weather gains grew with portfolio size",
        loc="left",
        fontweight="bold",
        fontsize=13,
    )
    ax.grid(axis="x", color="#d8e0df", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.savefig(output / "aggregation.png", dpi=180)
    plt.close(fig)


def run(output):
    panel = read_panel()
    audit, daily, examples = [], [], []
    for clock_name in CLOCKS:
        w = pd.read_parquet(INPUT / f"{clock_name}.parquet")
        validate(w, clock_name)
        for year in (2017, 2018):
            days, data, fits = stage(panel, w, year)
            audit.append(fits.assign(clock=clock_name))
            for day, arr in zip(days, data):
                daily.extend(day_rows(day, arr, clock_name))
                if day == EXAMPLE:
                    examples.append(
                        pd.DataFrame(
                            dict(
                                hour=np.repeat(np.arange(24), panel.shape[1]),
                                meter_id=np.tile(panel.columns, 24),
                                clock=clock_name,
                                actual=arr[:, :, 0].ravel(),
                                **{
                                    arm: arr[:, :, i + 1].ravel()
                                    for i, arm in enumerate(ARMS)
                                },
                            )
                        )
                    )
            print(
                f"{clock_name}: finished forecasts and portfolio scoring for stage {year}",
                flush=True,
            )
    output.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(daily).sort_values(KEYS).reset_index(drop=True)
    d.to_parquet(output / "daily.parquet", index=False, compression="zstd")
    metrics = summarize(d)
    metrics.to_csv(output / "metrics.csv", index=False)
    plot_gain(metrics, output)
    pd.concat(audit).to_parquet(
        output / "fit_audit.parquet", index=False, compression="zstd"
    )
    pd.concat(examples).to_parquet(
        output / "example.parquet", index=False, compression="zstd"
    )


def check(output):
    coverage = json.loads((INPUT / "coverage.json").read_text())
    for key in CLOCKS:
        path = INPUT / f"{key}.parquet"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == coverage[key]["sha256"]
        w = pd.read_parquet(path)
        validate(w, key)
        assert len(w) == coverage[key]["hours"]
    d = pd.read_parquet(output / "daily.parquet")
    assert not d.duplicated(KEYS).any()
    metrics = pd.read_csv(output / "metrics.csv")
    pd.testing.assert_frame_equal(
        summarize(d), metrics, check_exact=False, rtol=1e-10, atol=1e-10
    )
    fit = pd.read_parquet(output / "fit_audit.parquet")
    assert (
        len(fit) == 2 * 2 * 120
        and (fit.last_fit_label_end <= fit.cutoff).all()
        and (fit.fit_hours <= fit.full_fit_hours).all()
    )
    common = metrics.loc[
        (metrics.period == "test_pooled") & (metrics.scope == "same_119")
    ]
    assert (
        set(common["size"]) == set(SIZES)
        and common.groupby("clock").unique_hours.nunique().eq(1).all()
    )
    assert metrics.query("period=='test_2019' and size==119").empty
    sample = pd.read_parquet(output / "example.parquet")
    for clock_name, frame in sample.groupby("clock"):
        arr = frame[["actual", *ARMS]].to_numpy().reshape(24, 120, 4)
        selected = arr[:, np.isfinite(arr[:, :, 1:]).all(axis=(0, 2))]
        for n in SIZES:
            if selected.shape[1] < n:
                continue
            # Explicit meter slices independently verify the rolling prefix-sum calculation.
            groups = [
                selected[:, (np.arange(n) + j) % selected.shape[1]].sum(axis=1)
                for j in range(1 if n == selected.shape[1] else selected.shape[1])
            ]
            expected = score_groups(
                EXAMPLE, np.stack(groups, axis=1), clock_name, "available", n
            )
            actual = d.set_index(KEYS).loc[(clock_name, "available", n, EXAMPLE)]
            for column in actual.index:
                np.testing.assert_allclose(
                    actual[column], expected[column], rtol=1e-9, atol=1e-8
                )
    print(
        f"Verified both forecast clocks, {len(fit)} training masks, {len(metrics)} metric rows, sampled portfolios and common-date support."
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--output", type=Path, default=OUT)
    a = p.parse_args()
    with threadpool_limits(limits=1):
        if not a.check:
            run(a.output)
        check(a.output)


if __name__ == "__main__":
    main()
