"""Fail fast if the replays drift from the figures or from the manuscript's key claims."""

if not __debug__:
    raise RuntimeError(
        "This command needs assertion checks. Disable Python optimization."
    )

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile
from unittest.mock import patch
from aggregation import OUT, ROOT, np, pd
from src import weather_forecast, forecast, ingest


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


def check():
    # Reconstruct Table VI from archived repeated timings. Do not time a different host.
    archive = ROOT / "outputs/partition_benchmark"
    raw = pd.read_csv(archive / "trials.csv")
    agg = raw.query("trial > 0").groupby(["study", "engine", "query"]).seconds
    assert (agg.size() == 3).all()
    timing = agg.median().sort_index()
    pd.testing.assert_series_equal(
        timing,
        pd.read_csv(archive / "summary.csv", index_col=[0, 1, 2])[
            "median"
        ].sort_index(),
        check_names=False,
    )
    pd.testing.assert_series_equal(
        timing,
        read("timings").set_index(["study", "engine", "query"])["seconds"].sort_index(),
        check_names=False,
    )
    for engine, expected in zip(
        ("pandas_arrow", "spark2", "spark4", "spark8"),
        [
            [0.057, 3.592, 0.359, 0.347],
            [0.260, 6.382, 1.336, 0.692],
            [0.214, 3.762, 0.829, 0.483],
            [0.181, 2.399, 0.802, 0.419],
        ],
    ):
        line = [timing.loc["primary100", engine, "all_months"]] + [
            timing.loc["citywide12854", engine, k]
            for k in ("all_months", "july_timestamp", "july_partition")
        ]
        np.testing.assert_allclose(np.round(line, 3), expected)
    s = read("scales").query("rule=='selected'")
    assert list(s.query("method=='direct'")["size"]) == [15, 30, 60, 120, 195, 390]
    np.testing.assert_allclose(s.query("method=='sum'").value_change, 0, atol=1e-12)
    t = read("controls")
    cols = ["gain", "value", "dual"]
    for (rule, year), df in t.groupby(["rule", "year"]):
        x = df.set_index("contrast")[cols]
        np.testing.assert_allclose(
            x.loc["direct"] - x.loc["groups"], x.loc["change"], atol=1e-12
        )
        np.testing.assert_allclose(
            x.loc["pooling"] + x.loc["refitting"], x.loc["change"], atol=1e-12
        )
        np.testing.assert_allclose(x.at["pooling", "value"], 0, atol=1e-12)
    core = t.query("rule=='selected'").set_index("contrast")
    rows = ["pooling", "refitting", "change"]
    for name, target in {
        "gain": [[1.653, 1.168, 2.158], [-0.049, -0.404, 0.316], [1.604, 1.047, 2.197]],
        "value": [[0, 0, 0], [-0.011, -0.125, 0.078], [-0.011, -0.125, 0.078]],
        "dual": [
            [0.321, 0.165, 0.531],
            [-0.190, -0.423, -0.032],
            [0.130, -0.056, 0.303],
        ],
    }.items():
        np.testing.assert_allclose(
            core.loc[rows, [name, name + "_lo", name + "_hi"]].round(3), target
        )
    bids = pd.read_parquet(OUT / "hourly_2022_selected.parquet")[
        ["history", "weather", "sum_history", "sum_weather"]
    ]
    assert len(bids) == 7712 and bids.ge(0).all().all() and not bids.ge(500).any().any()
    assert round(bids.max().max() / 1000, 3) == 0.334
    control = t.query("year==2022").set_index(["rule", "contrast"])
    diagnostics = read("calendar_tests")
    assert len(diagnostics) == 63 and set(diagnostics.block) == {7, 14, 28}
    assert not diagnostics.duplicated(["block", "rule", "contrast", "metric"]).any()
    metric = {"accuracy_pp": "gain", "order_usd_mwh": "value", "stress_usd_mwh": "dual"}
    from src.inference import holm, block_means
    from aggregation import weights

    for length, frame in diagnostics.groupby("block"):
        assert len(frame) == 21 and frame.days.eq(365).all()
        np.testing.assert_allclose(holm(frame.p), frame.p_holm, atol=1e-12)
        for row in frame.itertuples():
            np.testing.assert_allclose(
                row.estimate,
                control.at[(row.rule, row.contrast), metric[row.metric]],
                atol=1e-9,
            )
        # Nonperiodic probe catches resampling the winter/summer boundary.
        for n in (184, 365, 366):
            probe = np.cos(np.arange(n) * 0.71)
            np.testing.assert_allclose(
                weights(n, length)[1:] @ probe / n,
                block_means(probe, length),
                rtol=0,
                atol=1e-12,
            )
    days = read("daily")
    peak = days.saving_usd.idxmax()
    assert days.loc[peak, "date"] == "2022-12-24"
    np.testing.assert_allclose(
        [weights(len(days), k)[1:, peak].mean().round(2) for k in (7, 28)], [1.01, 0.31]
    )
    recent = diagnostics.query(
        "rule=='seasonal_recent' and contrast=='pooling' and block==28"
    ).set_index("metric")
    np.testing.assert_allclose(
        recent.loc[["accuracy_pp", "stress_usd_mwh"], "p_holm"].round(3), [0.125, 1.0]
    )
    np.testing.assert_allclose(
        control.loc[
            [("matched", "pooling"), ("seasonal_recent", "pooling")], ["gain", "dual"]
        ].round(3),
        [[1.525, 0.287], [1.139, 0.157]],
    )
    for method, arm in [
        ("separate", "groups"),
        ("direct", "direct"),
        ("pooled", "pooled"),
    ]:
        z = read("levels").set_index("method").loc[method]
        np.testing.assert_allclose(
            [z.err_h - z.err_w, z.one_h - z.one_w, z.two_h - z.two_w],
            core.loc[arm, cols].values.astype(float),
            atol=1e-9,
        )
    assert (t.query("rule=='matched' or rule=='recent'").hours == 7328).all()
    totals = read("spikes").query("method=='direct'").set_index("subset")
    assert totals.loc["extreme", "count"] == 78
    ratio = (
        totals.drop(columns="method").loc["extreme"]
        / totals.drop(columns="method").loc["all"]
    )
    np.testing.assert_allclose(
        (100 * ratio[["dollars", "error_reduction_kwh"]]).round(2), [74.13, 0.93]
    )
    np.testing.assert_allclose(
        read("daily")[["gain_mwh", "saving_usd"]].sum(),
        [totals.loc["all", "error_reduction_kwh"] / 1000, totals.loc["all", "dollars"]],
    )
    expected = read("timing").iloc[0]
    assert np.isclose(expected["volume"] + expected["timing"], expected["total"])
    assert round(expected["timing"] / expected["total"] * 100) == 41
    gaps = read("replay_gaps")
    assert len(gaps) == 262 and gaps.max_validation_mae_kwh_gap.max() < 1e-10
    assert (
        gaps[["max_daily_error_kwh_gap", "max_daily_cost_usd_gap"]].to_numpy().max()
        < 1e-8
    )
    # Reconstruct LaGuardia guidance in temporary storage to leave the original intact.
    weather = ROOT / "data/weather"
    with TemporaryDirectory() as tmp:
        cache = "klga_gfs_mos.csv.gz"
        copyfile(weather / cache, Path(tmp) / cache)
        with patch.object(weather_forecast, "WEATHER", Path(tmp)):
            guidance = weather_forecast.build_weather()
        pd.testing.assert_frame_equal(
            guidance, pd.read_parquet(weather / "day_ahead.parquet")
        )
    market = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index(
        "timestamp_utc"
    )
    observed, info = ingest.observed_weather(ROOT / "data/raw", ingest.STATIONS["lga"])
    np.testing.assert_allclose(observed.temp_c, market.temp_c)
    assert info["carry_forward_hours"] == 20
    days = guidance.set_index("timestamp_utc")
    assert (days.assumed_available_utc < days.decision_utc).all()
    assert (days.index - pd.Timedelta(hours=47) < days.decision_utc).all()
    windows = list(forecast.weekly_windows(days.index))
    assert len(windows) == 27
    assert all(end < days.loc[week, "decision_utc"].min() for end, week in windows)
    print(
        "Retail temperature, model cycles, meter lags and 27 weekly training cutoffs verified."
    )
    crossed = read("crossed").set_index("policy")
    np.testing.assert_allclose(
        crossed.loc[["HH", "HW", "WH", "WW"], "cost"].round(3),
        [14378.441, 14378.835, 14253.082, 14253.083],
    )
    assert (crossed.loc[["tou_screen", "wholesale_screen"], "fallback"] == 109).all()
    stream = json.loads((OUT / "stream/evidence.json").read_text())
    assert [
        stream[k] for k in ("hourly_settlements", "household_bills", "monthly_ledgers")
    ] == [8834, 3600, 36]
    assert stream["maximum_abs_monthly_margin_error_usd"] < 1e-8
    print(
        "Passed timing, scale, decomposition, interval, price-tail, retail and ledger checks."
    )


if __name__ == "__main__":
    check()
