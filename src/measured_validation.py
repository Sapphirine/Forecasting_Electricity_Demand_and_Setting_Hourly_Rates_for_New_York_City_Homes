"""Measure forecast and purchase transfers on MFRED. Never infer resident bills.

Use one nested information set with the same 2022 register hours in each
comparison. Reconcile the archived 27 forecasts with alternative covariance
estimates fitted to 2021 residuals only. The meter availability lag is assumed.
"""

import argparse
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import mfred, mfred_hierarchy as tree
from .mfred_hierarchy_models import load_models, mint, shrink_covariance, NODES
from .inference import paired, block_means
from .market_clock import ROOT, OUT, TZ

DEST = OUT / "measured"


def offdiagonal(errors, *, center=True):
    """Schäfer–Strimmer intensity on standardized cross-products.

    z has mean squared value one. For i != j, estimate the variance of
    R_ij = mean(z_i z_j) as var(z_i z_j, ddof=1) / n. Diagonal products
    never enter either sum. With center=False use raw second moments.
    """
    x = np.asarray(errors, dtype=float)
    if x.ndim != 2 or min(x.shape) < 2 or not np.isfinite(x).all():
        raise ValueError("Incomplete covariance sample")
    n, p = x.shape
    if center:
        x = x - x.mean(axis=0)
    s = np.sqrt(np.mean(x**2, axis=0))
    if (s <= 0).any():
        raise ValueError("Degenerate validation series")
    z = x / s
    r = z.T @ z / n
    squares = z**2
    variance = np.maximum((squares.T @ squares / n - r**2) / (n - 1), 0)
    off = np.triu_indices(p, 1)
    denominator = (r[off] ** 2).sum()
    weight = min(1.0, variance[off].sum() / denominator) if denominator else 1.0
    cov = ((1 - weight) * r + weight * np.eye(p)) * np.outer(s, s)
    np.linalg.cholesky(cov)
    return cov, float(weight)


def reconcile(panel, split):
    actual = tree.observed_nodes(panel)
    validation = pd.read_parquet(tree.OUT / "validation_base.parquet")
    pd.testing.assert_index_equal(validation.index, actual.index[split["validation"]])
    forecasts = load_models(tree.OUT)
    direct = forecasts["direct_top_down"].iloc[:, 0]
    bottom = forecasts["global_panel_bottom_up"].iloc[:, 1:]
    pd.testing.assert_index_equal(direct.index, actual.index[split["test"]])
    pd.testing.assert_index_equal(bottom.index, direct.index)
    base = np.column_stack([direct, bottom])
    v = validation[
        ["independent_" + NODES[0], *["global_" + name for name in NODES[1:]]]
    ]
    errors = actual.loc[validation.index].to_numpy() - v.to_numpy()
    vh = v.index.tz_convert(TZ).hour
    th = direct.index.tz_convert(TZ).hour
    outputs = {"direct": direct.values, "bottom_up": bottom.sum(axis=1).values}
    diagnostics = []
    summing = np.vstack([np.ones(len(NODES) - 1), np.eye(len(NODES) - 1)])
    for method in (
        "ledoit_wolf",
        "off_diagonal",
        "uncentered",
        "by_hour",
        "by_hour_bias_adjusted",
    ):
        result = np.zeros_like(base)
        for hour in range(24) if method.startswith("by_hour") else [-1]:
            residual = errors[vh == hour] if hour != -1 else errors
            which = th == hour if hour != -1 else np.ones(len(th), dtype=bool)
            if method == "ledoit_wolf":
                cov, weight = shrink_covariance(residual)
            else:
                cov, weight = offdiagonal(residual, center=method != "uncentered")
            values = base[which]
            if method == "by_hour_bias_adjusted":
                values = values + residual.mean(axis=0)
            result[which] = mint(values, cov)
            # Independent GLS calculation via whitened least squares.
            L = np.linalg.cholesky(cov)
            fit = np.linalg.lstsq(
                np.linalg.solve(L, summing), np.linalg.solve(L, values.T), rcond=None
            )[0]
            np.testing.assert_allclose(
                result[which], (summing @ fit).T, atol=1e-8, rtol=0
            )
            diagnostics.append(
                dict(
                    method=method,
                    hour=hour,
                    calibration_hours=len(residual),
                    intensity=weight,
                    mean_top_residual=residual[:, 0].mean(),
                    negative_node_hours=(result[which] < 0).sum(),
                    minimum_kwh=result[which].min(),
                )
            )
        np.testing.assert_allclose(
            result[:, 0], result[:, 1:].sum(axis=1), atol=1e-8, rtol=0
        )
        if method == "ledoit_wolf":
            np.testing.assert_allclose(
                result, forecasts["mint_shrinkage"], atol=1e-8, rtol=0
            )
        outputs[method] = result[:, 0]
    return pd.DataFrame(outputs, index=direct.index), pd.DataFrame(diagnostics)


def covariates(y, market, point):
    # 1, 24 and 72 hours of completed airport reports and an aligned 48-hour lag.
    reports = pd.read_parquet(ROOT / "data/mfred/observed_temperature.parquet")
    temp = reports[["lga_temp_c", "jfk_temp_c"]].mean(axis=1, skipna=False).asfreq("h")
    lag = pd.DatetimeIndex(market.decision_utc) - 2 * mfred.HOUR
    for airport in ("lga", "jfk"):
        t = reports[airport + "_report_utc"]
        if not (t.dropna().dt.floor("h") == t.dropna().index).all():
            raise ValueError("Observation timestamp outside its report hour")
        most_recent = t.reindex(lag)
        ok = most_recent.notna().values
        if not (
            most_recent.array[ok] + mfred.HOUR < market.decision_utc.array[ok]
        ).all():
            raise ValueError("Airport report too recent")
    if not (y.index - 46 * mfred.HOUR < market.decision_utc).all():
        raise ValueError("Weather lag after issue")
    basic = mfred.features(y, market)["history"]
    phase = (y.index.tz_convert(TZ).dayofyear.to_numpy() - 1) * 2 * np.pi / 365.25
    season = {
        f"season_{j}_{label}_{h}": basic[f"hour_{h}"] * fn(j * phase)
        for j in (1, 2)
        for label, fn in [("sin", np.sin), ("cos", np.cos)]
        for h in range(24)
    }
    past = {
        f"past_{t}": temp.rolling(t).mean().reindex(lag).to_numpy() for t in (1, 24, 72)
    }
    past["aligned_lag"] = temp.reindex(y.index - 48 * mfred.HOUR).to_numpy()
    history = basic.join(pd.DataFrame(season))
    recent = history.join(pd.DataFrame(past, index=y.index))
    return {
        "history": basic,
        "seasonal": history,
        "past": recent,
        "issued": recent.join(point),
    }


def direct_controls(y, market, point, split):
    inputs = covariates(y, market, point)
    supported = inputs["issued"].notna().all(axis=1)
    masks = {name: mask & supported for name, mask in split.items()}
    test = masks["test"]
    issue = supported & (y.index.tz_convert(TZ).year == 2022)
    estimates = pd.DataFrame({"weekly": y.shift(168)[issue]})
    scores = []
    for arm, x in inputs.items():
        for candidate in mfred.CANDIDATES:
            q = mfred.fit_predict(x, y, candidate, masks["train"], masks["validation"])
            scores.append(
                dict(
                    arm=arm,
                    model=candidate,
                    val_mae_kwh=np.abs(q - y[masks["validation"]]).mean(),
                    n_train=masks["train"].sum(),
                    n_validate=masks["validation"].sum(),
                    n_refit=masks["refit"].sum(),
                    n_issued=issue.sum(),
                    n_test=test.sum(),
                )
            )
    scores = pd.DataFrame(scores)
    scores["selected"] = scores.index.isin(scores.groupby("arm").val_mae_kwh.idxmin())
    for row in scores[scores.selected | scores.model.eq("boost_31")].itertuples():
        q = mfred.fit_predict(inputs[row.arm], y, row.model, masks["refit"], issue)
        if row.selected:
            estimates["selected_" + row.arm] = q
        if row.model == "boost_31":
            estimates["boost_31_" + row.arm] = q
    return estimates.loc[y.index[test]], scores


def evaluate(family, estimates, panel, market, pairs):
    index = estimates.index
    local = index.tz_convert(TZ).tz_localize(None).normalize()
    dates = pd.date_range("2022-01-01", "2022-12-31")
    actual = panel.loc[index, "actual_kwh"]
    if (
        estimates.isna().any().any()
        or actual.isna().any()
        or (estimates < 0).any().any()
    ):
        raise ValueError("Missing or negative purchases")
    prices = market.loc[index]
    da = prices.da_usd_mwh / 1000
    rt = prices.rt_usd_mwh / 1000
    errors = estimates.sub(actual, axis=0)
    costs = estimates.mul(da, axis=0) - errors.mul(rt, axis=0)
    counts = actual.groupby(local).size().reindex(dates, fill_value=0)
    summary = []
    for col in estimates:
        summary.append(
            dict(
                family=family,
                model=col,
                hours=len(index),
                supported_days=(counts > 0).sum(),
                mean_kwh=actual.mean(),
                mae_kwh=errors[col].abs().mean(),
                bias_kwh=errors[col].mean(),
                cost_usd=costs[col].sum(),
                kwh=actual.sum(),
                cost_usd_mwh=1000 * costs[col].sum() / actual.sum(),
            )
        )
    daily = pd.DataFrame(index=dates)
    mae_differences = {}
    for first, second in pairs:
        label = first + "_minus_" + second
        cost = costs[first] - costs[second]
        np.testing.assert_allclose(
            cost, (estimates[second] - estimates[first]) * (rt - da), atol=1e-11, rtol=0
        )
        daily[label] = cost.groupby(local).sum().reindex(dates, fill_value=0)
        loss = errors[first].abs() - errors[second].abs()
        mae_differences[label] = loss.groupby(local).sum().reindex(dates, fill_value=0)
    intervals = paired(daily, family)
    for i, row in intervals.iterrows():
        b = row.block_days
        numerator = mae_differences[row.contrast]
        sims = block_means(numerator, b) / block_means(counts, b)
        intervals.loc[i, ["mae_gain", "mae_lo", "mae_hi"]] = [
            numerator.sum() / len(index),
            *np.quantile(sims, [0.025, 0.975]),
        ]
    # Unpriced missing hours contribute zero to both ledgers. Only compare
    # the dollars saved on the matched meter hours. No annual extrapolation.
    for col in ("mean", "lo", "hi", "hac_se"):
        intervals["total_usd_" + col] = len(dates) * intervals.pop(col)
    hours = estimates.assign(
        actual_kwh=actual, da_usd_mwh=da * 1000, rt_usd_mwh=rt * 1000
    )
    return (
        pd.DataFrame(summary),
        intervals,
        hours.rename_axis("timestamp_utc").reset_index(),
    )


def generate():
    panel, market, weather, common, split = tree.prepare_inputs()
    if int(split["test"].sum()) != 7712:
        raise ValueError("MFRED scoring support has changed")
    control, selections = direct_controls(
        panel.actual_kwh, market, weather["point"], split
    )
    q, weights = reconcile(panel, split)
    a, b, direct = evaluate(
        "direct",
        control,
        panel,
        market,
        [
            ("selected_history", "selected_issued"),
            ("selected_past", "selected_issued"),
            ("boost_31_past", "boost_31_issued"),
            ("weekly", "selected_history"),
        ],
    )
    c, d, hierarchy = evaluate(
        "hierarchy",
        q,
        panel,
        market,
        [
            ("direct", "ledoit_wolf"),
            ("direct", "off_diagonal"),
            ("ledoit_wolf", "off_diagonal"),
            ("off_diagonal", "by_hour"),
            ("off_diagonal", "uncentered"),
            ("by_hour", "by_hour_bias_adjusted"),
        ],
    )
    yield "direct.parquet", direct
    yield "reconciliation.parquet", hierarchy
    yield "tuning.csv", selections
    yield "shrinkage.csv", weights
    yield "scores.csv", pd.concat([a, c], ignore_index=True)
    yield "intervals.csv", pd.concat([b, d], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write:
        DEST.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for key, frame in generate():
            path = DEST / key
            if path.suffix == ".parquet":
                if args.write:
                    frame.to_parquet(path, index=False, compression="zstd")
                saved = pd.read_parquet(path)
            else:
                if args.write:
                    frame.to_csv(path, index=False)
                saved = pd.read_csv(path)
            pd.testing.assert_frame_equal(frame, saved, rtol=1e-10, atol=1e-8)
            if key == "scores.csv":
                print(
                    frame[
                        ["family", "model", "hours", "mae_kwh", "cost_usd"]
                    ].to_string(index=False)
                )


if __name__ == "__main__":
    main()
