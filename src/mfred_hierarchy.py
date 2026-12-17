"""Measured Manhattan group forecasts, coherent reconciliation and Zone J settlement."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from . import mfred
from .mfred_data import GCOUNT, GROUPS, HOMES, PORTFOLIO, ROOT, TZ
from .mfred_hierarchy_models import METHODS

OUT = ROOT / "outputs/mfred_hierarchy"
NODES = [PORTFOLIO, *GROUPS]


def observed_nodes(panel):
    return panel[["actual_kwh", *[g + "_kwh" for g in GROUPS]]].set_axis(
        NODES, axis="columns"
    )


def prepare_inputs():
    from .mfred_hierarchy_weather import prepare_weather

    panel, market = mfred.load()
    observed = observed_nodes(panel)
    assert observed.notna().all(axis=1).equals(panel.valid_quarters.eq(4))
    assert observed.notna().eq(panel.actual_kwh.notna(), axis=0).all().all()
    np.testing.assert_allclose(
        observed[GROUPS].sum(axis=1, min_count=26),
        panel.actual_kwh,
        atol=0.0781,
        rtol=0,
        equal_nan=True,
    )
    weather = prepare_weather(market)
    history = mfred.features(panel.actual_kwh, market, strict_cutoff=True)["history"]
    # Eligibility for scoring is fixed across all methods. Prices and current
    # meter readings are needed for scoring, never passed as predictor columns.
    common = observed.notna().all(axis=1) & history.notna().all(axis=1)
    complete_weather = pd.concat(
        [x.notna().all(axis=1) for x in weather.values()], axis=1
    )
    assert complete_weather.index.equals(panel.index)
    common &= complete_weather.all(axis=1) & market[
        ["da_usd_mwh", "rt_usd_mwh"]
    ].notna().all(axis=1)
    year = panel.index.tz_convert(TZ).year
    ends = panel.index + mfred.HOUR
    first_val = market.decision_utc[year == 2021].min()
    first_test = market.decision_utc[year == 2022].min()
    split = dict(
        train=common & (year < 2021) & (ends < first_val),
        validation=common & (year == 2021) & (ends < first_test),
        refit=common & (year < 2022) & (ends < first_test),
        test=common & (year == 2022),
    )
    for cycle in ["cycle_utc", "jfk_cycle_utc"]:
        assert (market[cycle] + 6 * mfred.HOUR < market.decision_utc).all()
    assert not market.loc[split["test"], "rt_price_from_dispatch"].any()
    assert set(year) == {2019, 2020, 2021, 2022}
    return panel, market, weather, common, split


def node_scores(panel, market, predictions, embedding_scores):
    """Use one physical clock for errors, complete-day maxima, and signed procurement."""
    index = predictions["direct_top_down"].index
    actual = observed_nodes(panel).loc[index]
    local = index.tz_convert(TZ).tz_localize(None).normalize()
    calendar = pd.date_range(
        "2022-01-01", "2023-01-01", inclusive="left", freq="h", tz=TZ
    )
    day = calendar.tz_localize(None).normalize()
    nominal = pd.Series(1, index=day).groupby(level=0).sum()
    matched = (
        pd.Series(1, index=local)
        .groupby(level=0)
        .sum()
        .reindex(nominal.index, fill_value=0)
    )
    full = nominal.index[nominal == matched]
    actual_peak = actual.groupby(local).max().loc[full]
    da, rt = (market.loc[index, c] / 1000 for c in ["da_usd_mwh", "rt_usd_mwh"])
    direct = predictions["direct_top_down"][PORTFOLIO]
    top_rows, groups = [], []
    top_daily = {}
    for method in METHODS:
        q = predictions[method]
        pd.testing.assert_index_equal(index, q.index)
        assert q.columns.tolist() == NODES and np.isfinite(q.to_numpy()).all()
        coherence = (q[GROUPS].sum(axis=1) - q[PORTFOLIO]).abs().max()
        assert coherence < 1e-8
        err = q - actual
        peak_err = q.groupby(local).max().loc[full] - actual_peak
        cost = q.mul(da, axis=0) + (actual - q).mul(rt, axis=0)
        np.testing.assert_allclose(
            cost.sum(),
            (q.mul(da - rt, axis=0) + actual.mul(rt, axis=0)).sum(),
            atol=1e-7,
            rtol=0,
        )
        energy = actual.sum()
        for node in NODES:
            count = HOMES if node == PORTFOLIO else GCOUNT
            mae = err[node].abs().mean()
            peak_mae = peak_err[node].abs().mean()
            row = dict(
                method=method,
                node=node,
                apartments=count,
                matched_hours=len(q),
                complete_days=len(full),
                matched_mwh=energy[node] / 1000,
                mean_kw_per_apartment=actual[node].mean() / count,
                hourly_mae_kwh=mae,
                hourly_mae_kwh_per_apartment=mae / count,
                normalized_hourly_mae_pct=100 * mae / actual[node].mean(),
                hourly_rmse_kwh=np.sqrt(err[node].pow(2).mean()),
                peak_mae_kw=peak_mae,
                normalized_peak_mae_pct=100 * peak_mae / actual_peak[node].mean(),
                signed_bias_kwh=err[node].mean(),
                procurement_cost_usd=cost[node].sum(),
                procurement_cost_usd_per_mwh=1000 * cost[node].sum() / energy[node],
            )
            if node == PORTFOLIO:
                row["maximum_incoherence_kwh"] = coherence
                top_rows.append(row)
            else:
                groups.append(row)
        # mfred.scores resamples the full civil calendar, gaps and DST included.
        # Build the same-price, same-delivery paired contrasts against the direct forecast.
        frame = pd.DataFrame(
            dict(
                actual_kwh=actual[PORTFOLIO],
                reference=direct,
                candidate=q[PORTFOLIO],
                da_usd_mwh=da * 1000,
                rt_usd_mwh=rt * 1000,
            )
        )
        _, pairs, _ = mfred.scores(
            frame, models=["reference", "candidate"], pairs=[("reference", "candidate")]
        )
        top_daily[method] = pairs.set_index("metric")
    top = pd.DataFrame(top_rows).set_index("method")
    for method, paired in top_daily.items():
        for kind in [
            "hourly_mae_gain_kwh",
            "daily_peak_mae_gain_kw",
            "procurement_saving_usd_per_mwh",
        ]:
            for source, label in [
                ("gain", ""),
                ("lower95", "_lo95"),
                ("upper95", "_hi95"),
            ]:
                top.at[method, kind + "_vs_direct" + label] = paired.loc[kind, source]
    characteristics = pd.read_csv(ROOT / "data/mfred/group_characteristics.csv").rename(
        columns={"group": "node"}
    )
    detail = pd.DataFrame(groups).merge(
        characteristics, on="node", how="left", validate="many_to_one"
    )
    sensitivity = embedding_scores[
        [
            "node",
            "global_direct_mae_kwh",
            "mean_embedding_mae_kwh",
            "mean_abs_identity_effect_kwh",
        ]
    ]
    detail = detail.merge(sensitivity, on="node", how="left", validate="many_to_one")
    assert len(detail) == len(METHODS) * len(GROUPS) and detail.notna().all().all()
    return top.reset_index(), detail


def evening_bias(diagnostics, panel):
    """Peak-magnitude and coincident-at-actual-peak biases on complete 17:00–21:59 windows."""
    local = diagnostics.index.tz_convert(TZ)
    summer = diagnostics[
        (local.month >= 6)
        & (local.month <= 8)
        & (local.hour >= 17)
        & (local.hour <= 21)
    ]
    dates = summer.index.tz_convert(TZ).strftime("%Y-%m-%d")
    summer = summer.loc[
        pd.Series(dates, index=summer.index).groupby(dates).transform("size").eq(5)
    ]
    keys = summer.index.tz_convert(TZ).strftime("%Y-%m-%d")
    history = panel.index.tz_convert(TZ)
    pretest = panel.loc[
        (history.year == 2021)
        & history.month.isin([6, 7, 8])
        & history.hour.isin(range(17, 22)),
        "actual_kwh",
    ]
    past = pretest.groupby(pretest.index.tz_convert(TZ).date).agg(["count", "max"])
    threshold = past.loc[past["count"] == 5, "max"].quantile(0.9)
    high_demand = summer.actual_kwh.groupby(keys).transform("max").ge(threshold)
    rows = []
    for label, data in [
        ("summer_2022", summer),
        ("above_2021_summer_p90", summer.loc[high_demand]),
        ("2022-07-12", summer.loc[keys == "2022-07-12"]),
    ]:
        if data.empty:
            raise ValueError(f"Missing complete evening observations for {label}")
        day = data.index.tz_convert(TZ).date
        actual = data.actual_kwh
        peaks = actual.groupby(day).idxmax()
        high = actual.groupby(day).max()
        for prefix in ["mf_", "residential_"]:
            for design in ("point", "soft", "point_inertia", "soft_inertia"):
                q = data[prefix + design]
                qhigh = q.groupby(day).max()
                hours_err = (
                    pd.DatetimeIndex(q.groupby(day).idxmax()) - pd.DatetimeIndex(peaks)
                ).total_seconds() / 3600
                rows.append(
                    dict(
                        period=label,
                        design=design,
                        formulation=prefix.rstrip("_"),
                        evenings=len(high),
                        hours=len(q),
                        mean_actual_peak_kw=high.mean(),
                        mean_predicted_peak_kw=qhigh.mean(),
                        signed_peak_bias_kw=(qhigh - high).mean(),
                        peak_mae_kw=(qhigh - high).abs().mean(),
                        pretest_evening_p90_kw=threshold,
                        mean_actual_peak_local_hour=np.mean(
                            pd.DatetimeIndex(peaks).tz_convert(TZ).hour
                        ),
                        mean_predicted_peak_local_hour=np.mean(
                            pd.DatetimeIndex(q.groupby(day).idxmax())
                            .tz_convert(TZ)
                            .hour
                        ),
                        mean_error_at_actual_peak_kw=(
                            q.loc[peaks] - actual.loc[peaks]
                        ).mean(),
                        mean_hourly_bias_kw=(q - actual).mean(),
                        mean_peak_timing_error_hours=np.mean(hours_err),
                    )
                )
    return pd.DataFrame(rows)


def write_summary(out, panel, market, forecasts):
    top, groups = node_scores(
        panel, market, forecasts, pd.read_csv(out / "group_embeddings.csv")
    )
    for name, frame in [("reconciliation", top), ("groups", groups)]:
        frame.to_csv(out / f"{name}.csv", index=False)
    if (out / "weather_predictions.parquet").exists():
        evening_bias(
            pd.read_parquet(out / "weather_predictions.parquet"), panel
        ).to_csv(out / "evening_bias.csv", index=False)


def coverage(panel, market, split):
    obs = observed_nodes(panel)
    year = panel.index.tz_convert(TZ).year
    rows = []
    for y in range(2019, 2023):
        take = year == y
        good = obs.loc[take, GROUPS].notna().all(axis=1)
        row = dict(
            year=y,
            physical_hours=int(take.sum()),
            valid_register_hours=int(good.sum()),
            valid_group_hours=int(len(GROUPS) * good.sum()),
            first_purchase_utc=market.decision_utc[take].min().isoformat(),
        )
        row.update(
            {key + "_hours": int((mask & take).sum()) for key, mask in split.items()}
        )
        rows.append(row)
    return pd.DataFrame(rows)


def plot_results(out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scaling = pd.read_csv(out / "scaling.csv")
    pred = pd.read_parquet(out / "weather_predictions.parquet")
    local = pred.index.tz_convert(TZ)
    july = pred[local.strftime("%Y-%m-%d") == "2022-07-12"]
    h = july.index.tz_convert(TZ).hour
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), layout="constrained")
    x = scaling.apartments.to_numpy()
    ink, teal, rust = "#243444", "#007c78", "#b34c2b"
    for arm, label, color in [
        ("history", "Meter history", ink),
        ("weather", "Issued NYC weather", teal),
    ]:
        axes[0].plot(
            x, scaling[arm + "_hourly_nmae_pct"], ".-", color=color, label=label, ms=8
        )
    axes[0].set(
        title="Forecast error by portfolio size", ylabel="Hourly normalized MAE (%)"
    )
    axes[0].legend(frameon=False, fontsize=8)
    v = scaling.weather_saving_usd_per_mwh
    axes[1].errorbar(
        x,
        v,
        yerr=[
            v - scaling.weather_saving_usd_per_mwh_lo95,
            scaling.weather_saving_usd_per_mwh_hi95 - v,
        ],
        fmt="o",
        capsize=4,
        color=teal,
    )
    axes[1].axhline(0, color=ink, lw=0.7)
    axes[1].set(
        title="Weather savings and 95% intervals", ylabel="Procurement savings ($/MWh)"
    )
    for ax in axes[:2]:
        ax.set_xscale("log")
        ax.set_xticks(x, x)
        ax.set_xlabel("Apartments")
        ax.minorticks_off()
    axes[2].axvspan(17, 21, color="#e2e7ea", alpha=0.7)
    for name, label, color in [
        ("actual_kwh", "Measured", ink),
        ("mf_point", "Point weather", rust),
        ("mf_soft_inertia", "Soft hinges + inertia", teal),
    ]:
        axes[2].plot(h, july[name], color=color, label=label, lw=1.8)
    axes[2].set(
        title="July 12, 2022 · all 390 apartments",
        xlabel="Local hour, New York",
        ylabel="Hourly demand (kW)",
        xticks=[0, 6, 12, 18, 23],
    )
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(axis="y", alpha=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / "manhattan_scaling_and_peak.png", dpi=180)
    plt.close(fig)


def weather_outputs(panel, market, designs, split):
    from .mfred_hierarchy_weather import weather_study

    return weather_study(
        panel,
        market,
        designs,
        split["train"],
        split["validation"],
        split["refit"],
        split["test"],
    )


def compare_table(path, expected):
    published = pd.read_csv(path)
    pd.testing.assert_frame_equal(
        published,
        expected.reset_index(drop=True),
        atol=1e-7,
        rtol=1e-10,
        check_dtype=False,
        obj=path.name,
    )


def check(out, prepared=None):
    from .mfred_hierarchy_models import check_models, load_models
    from .mfred_hierarchy_scaling import check_scaling
    from .mfred_hierarchy_weather import select_weather, check_weather_clock

    panel, market, designs, common, split = prepared or prepare_inputs()
    key, _ = select_weather(panel, market, designs, split["train"], split["validation"])
    check_weather_clock(market)
    chosen = designs[key].copy()
    chosen.attrs["weather_arm"] = key
    check_models(out, panel, market, common, chosen)
    check_scaling(panel, market, common, out, designs["point"])
    forecasts = load_models(out)
    for frame in forecasts.values():
        pd.testing.assert_index_equal(frame.index, panel.index[split["test"]])
    top, groups = node_scores(
        panel, market, forecasts, pd.read_csv(out / "group_embeddings.csv")
    )
    compare_table(out / "reconciliation.csv", top)
    compare_table(out / "groups.csv", groups)
    compare_table(out / "coverage.csv", coverage(panel, market, split))
    weather, pred = weather_outputs(panel, market, designs, split)
    compare_table(out / "weather_uncertainty_ablation.csv", weather)
    pd.testing.assert_frame_equal(
        pd.read_parquet(out / "weather_predictions.parquet"),
        pred,
        atol=1e-7,
        rtol=1e-10,
        check_freq=False,
    )
    pd.testing.assert_index_equal(pred.index, panel.index[split["test"]])
    np.testing.assert_array_equal(pred.actual_kwh, panel.loc[pred.index, "actual_kwh"])
    compare_table(out / "evening_bias.csv", evening_bias(pred, panel))
    summary = json.loads((out / "run.json").read_text())
    assert summary["selected_weather"] == key and summary["matched_hours"] == int(
        split["test"].sum()
    )
    assert summary["inputs_sha256"] == input_hashes()
    assert top.complete_days.nunique() == 1 and top.matched_hours.nunique() == 1
    assert top.matched_hours.iat[0] == int(split["test"].sum())
    print(
        f"Verified {int(split['test'].sum()):,} common 2022 hours, {int(top.complete_days.iat[0])} complete "
        f"days, six portfolio sizes, {len(METHODS)} coherent methods and the independent weather replay."
    )


def input_hashes():
    paths = (
        "data/mfred/hourly.parquet",
        "data/mfred/group_characteristics.csv",
        "data/mfred/observed_temperature.parquet",
        "data/forecast_upgrade/context.parquet",
    )
    result = {}
    for name in paths:
        with (ROOT / name).open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def finish(out, prepared):
    from .mfred_hierarchy_models import load_models

    panel, market, designs, common, split = prepared
    coverage(panel, market, split).to_csv(out / "coverage.csv", index=False)
    forecasts = load_models(out)
    write_summary(out, panel, market, forecasts)
    plot_results(out)
    info = json.loads((out / "model_fit.json").read_text())
    metadata = dict(
        device=info["device"],
        device_name=info["device_name"],
        selected_weather=info["weather_arm"],
        cutoff="04:00 America/New_York on D-1, strictly before issuance",
        matched_hours=int(split["test"].sum()),
        training_years=[2019, 2020],
        validation_year=2021,
        holdout_year=2022,
        inputs_sha256=input_hashes(),
    )
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


def reconcile_chronos(ledger, hierarchy, out, *, check=False):
    """Fit covariance and blend weights before the first 2022 order; replay on CPU."""
    from .mfred_hierarchy_models import load_models, mint, shrink_covariance

    cols = [
        "period",
        "series_id",
        "scale",
        "timestamp_utc",
        "cutoff_utc",
        "last_meter_end_utc",
        "weather_available_utc",
        "adapted",
    ]
    rows = pd.read_parquet(ledger, columns=cols)
    (top,) = rows.loc[rows.scale.astype(str) == "390", "series_id"].unique()
    rows = rows[rows.series_id.isin([top, *GROUPS])].copy()
    rows.loc[rows.series_id == top, "series_id"] = PORTFOLIO
    panel, market = mfred.load()
    assert (rows.last_meter_end_utc < rows.cutoff_utc).all()
    assert (rows.weather_available_utc < rows.cutoff_utc).all()
    np.testing.assert_array_equal(
        rows.cutoff_utc, market.loc[rows.timestamp_utc, "decision_utc"]
    )
    predictions = {
        p: part.pivot(index="timestamp_utc", columns="series_id", values="adapted")
        .loc[:, NODES]
        .astype(np.float64)
        for p, part in rows.groupby("period")
    }
    cv, ct = predictions["validation"], predictions["test"]
    assert np.isfinite(cv).all().all() and np.isfinite(ct).all().all()
    first_order = rows.loc[rows.period == "test", "cutoff_utc"].min()
    assert (
        cv.index.tz_convert(TZ).year == 2021
    ).all() and cv.index.max() + mfred.HOUR < first_order
    assert (ct.index.tz_convert(TZ).year == 2022).all()

    base = pd.read_parquet(hierarchy / "validation_base.parquet")
    prior = load_models(hierarchy)
    pd.testing.assert_index_equal(cv.index, base.index, check_names=False)
    pd.testing.assert_index_equal(
        ct.index, prior["mint_shrinkage"].index, check_names=False
    )
    nv = base[["independent_" + PORTFOLIO, *["global_" + g for g in GROUPS]]].to_numpy()
    nt = np.column_stack(
        [prior["direct_top_down"][PORTFOLIO], prior["global_panel_bottom_up"][GROUPS]]
    )
    yv = observed_nodes(panel.loc[cv.index]).to_numpy()
    cv, ct_values = cv.to_numpy(), ct.to_numpy()
    # Learn validation projections on H1 and score candidate weights on H2, with
    # the same settlement embargo at the midyear boundary as at the holdout.
    order = market.loc[
        base.index[base.index.tz_convert(TZ).month >= 7], "decision_utc"
    ].min()
    early = base.index + mfred.HOUR < order
    late = base.index.tz_convert(TZ).month >= 7
    hc, _ = shrink_covariance((yv - cv)[early])
    hn, _ = shrink_covariance((yv - nv)[early])
    c_half, n_half = mint(cv[late], hc), mint(nv[late], hn)
    weights = np.linspace(0.0, 1.0, 21)
    loss = [
        np.abs(yv[late, 0] - (w * c_half[:, 0] + (1 - w) * n_half[:, 0])).mean()
        for w in weights
    ]
    weight = weights[np.argmin(loss)]
    cov_c, shrink = shrink_covariance(yv - cv)
    cov_n, _ = shrink_covariance(yv - nv)
    chronos, neural = mint(ct_values, cov_c), mint(nt, cov_n)
    np.testing.assert_allclose(neural, prior["mint_shrinkage"], atol=1e-8, rtol=0)
    forecasts = {
        "chronos2_mint_shrink": chronos,
        "neural_chronos2_mint_blend": weight * chronos + (1 - weight) * neural,
    }
    frames, scores = [], []
    yt = observed_nodes(panel.loc[ct.index]).to_numpy()
    for name, arr in forecasts.items():
        np.testing.assert_allclose(arr[:, 0], arr[:, 1:].sum(axis=1), atol=1e-9, rtol=0)
        frames.append(
            pd.DataFrame(arr, columns=NODES, index=ct.index).assign(method=name)
        )
        scores.append(
            dict(
                method=name,
                hours=len(arr),
                top_mae_kwh=np.abs(yt[:, 0] - arr[:, 0]).mean(),
                group_mae_kwh=np.abs(yt[:, 1:] - arr[:, 1:]).mean(),
                chronos_weight=weight if name.endswith("blend") else 1.0,
            )
        )
    out.mkdir(exist_ok=True, parents=True)
    tables = {
        "scores": pd.DataFrame(scores),
        "validation": pd.DataFrame(
            {"chronos_weight": weights, "second_half_2021_top_mae_kwh": loss}
        ),
        "covariance": pd.DataFrame(cov_c, columns=NODES),
    }
    trace = pd.concat(frames).reset_index()
    path = out / "forecasts.parquet"
    with Path(ledger).open("rb") as stream:
        meta = dict(
            prediction_sha256=hashlib.file_digest(stream, "sha256").hexdigest(),
            first_test_order=str(first_order),
            last_validation_end=str(base.index.max() + mfred.HOUR),
            first_second_half_order=str(order),
            early_hours=int(early.sum()),
            late_hours=int(late.sum()),
            shrinkage=shrink,
            validation_hours=len(yv),
            selected_chronos_weight=weight,
        )
    if check:
        saved = json.loads((out / "selection.json").read_text())
        # Ledoit-Wolf can vary by a few ulps with BLAS thread counts.
        np.testing.assert_allclose(
            meta.pop("shrinkage"), saved.pop("shrinkage"), rtol=1e-12, atol=1e-15
        )
        assert meta == saved
        pd.testing.assert_frame_equal(pd.read_parquet(path), trace)
        for name, df in tables.items():
            compare_table(out / f"{name}.csv", df)
    else:
        trace.to_parquet(path, index=False, compression="zstd")
        for name, df in tables.items():
            df.to_csv(out / f"{name}.csv", index=False)
        (out / "selection.json").write_text(json.dumps(meta, indent=2) + "\n")
    return tables["scores"]


def main():
    from .mfred_hierarchy_models import run_models
    from .mfred_hierarchy_scaling import run_scaling
    from .mfred_hierarchy_weather import select_weather

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", choices=("cpu", "cuda", "auto"))
    parser.add_argument("--output", default=OUT, type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--chronos-ledger",
        type=Path,
        help="Reconcile validation and test Manhattan forecasts",
    )
    parser.add_argument(
        "--base-hierarchy",
        type=Path,
        default=OUT,
        help="Published independent and neural hierarchy",
    )
    args = parser.parse_args()
    if args.chronos_ledger:
        with threadpool_limits(limits=2):
            print(
                reconcile_chronos(
                    args.chronos_ledger,
                    args.base_hierarchy,
                    args.output / "chronos2_mint",
                    check=args.check,
                ).to_string(index=False)
            )
        return
    out = args.output
    with threadpool_limits(limits=2):
        prepared = prepare_inputs()
        if args.check:
            check(out, prepared)
            return
        out.mkdir(parents=True, exist_ok=True)
        panel, market, designs, common, split = prepared
        weather, pred = weather_outputs(panel, market, designs, split)
        weather.to_csv(out / "weather_uncertainty_ablation.csv", index=False)
        pred.to_parquet(out / "weather_predictions.parquet", compression="zstd")
        key, _ = select_weather(
            panel, market, designs, split["train"], split["validation"]
        )
        chosen = designs[key].copy()
        chosen.attrs["weather_arm"] = key
        run_scaling(panel, market, common, out, designs["point"])
        run_models(out, panel, market, chosen, common, args.device)
        finish(out, prepared)
        check(out, prepared)


if __name__ == "__main__":
    main()
