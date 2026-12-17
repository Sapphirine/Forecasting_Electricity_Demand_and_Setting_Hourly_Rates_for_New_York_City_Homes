"""Point forecast reconciliation for the 26 public MFRED group registers and their total.

Independent node forecasts follow the optimal-combination setup of Hyndman et al.
(2011). MinT uses the covariance of out-of-sample base forecast errors, following
Wickramasuriya et al. (2019). Ben Taieb, Taylor & Hyndman (2020) motivate the smart
meter hierarchy. Group embeddings identify meter streams, without building labels.
"""
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits
from torch import nn

from . import mfred

TOP = "AGs01To26"
NODES = (TOP, *mfred.GROUPS)
BASE_METHODS = ("direct_top_down", "independent_bottom_up", "global_panel_bottom_up", "mint_shrinkage")
METHODS = (*BASE_METHODS, "pooled_ridge_bottom_up", "pooled_gbdt_bottom_up")
METERS = ("lag_48", "lag_168", "lag_336", "latest_hour", "latest_24h_mean")
CANDIDATES = ("ridge_1", "ridge_100", "boost_31")
EPOCHS = (8, 16)
SEED = 6893
EMBEDDING_DIM = 6


def node_targets(panel):
    names = ["actual_kwh", *[g + "_kwh" for g in mfred.GROUPS]]
    return panel[names].set_axis(NODES, axis=1)


def time_masks(market, common):
    index = market.index
    year = index.tz_convert(mfred.TZ).year
    ends = index + mfred.HOUR
    validation_issue = market.decision_utc[year == 2021].min()
    test_issue = market.decision_utc[year == 2022].min()
    valid = np.asarray(common, dtype=bool)
    return {
        "train": valid & np.isin(year, (2019, 2020)) & (ends < validation_issue),
        "validation": valid & (year == 2021) & (ends < test_issue),
        "refit": valid & (year < 2022) & (ends < test_issue),
        "test": valid & (year == 2022),
    }


def model_features(panel, market, weather):
    """Read completed meter intervals strictly before D-1 04:00, including DST."""
    targets = node_targets(panel)
    basic = mfred.features(targets[TOP], market, strict_cutoff=True)["history"]
    pd.testing.assert_index_equal(weather.index, basic.index)
    time = pd.concat((basic.drop(columns=list(METERS)), weather), axis=1)
    if time.columns.duplicated().any():
        raise ValueError("Weather design must contain meteorological features only.")
    latest = pd.DatetimeIndex(market.decision_utc) - 2 * mfred.HOUR
    lags = [targets.shift(lag) for lag in (48, 168, 336)]
    lags += [targets.reindex(latest), targets.rolling(24, min_periods=24).mean().reindex(latest)]
    own = np.stack([x.to_numpy(dtype=np.float64) for x in lags], axis=-1)
    np.testing.assert_allclose(own[:, 0], basic[list(METERS)], rtol=0, atol=1e-10, equal_nan=True)
    return time, own, targets


def independent_models(time, own, targets, masks, issue):
    """Each register selects its own ridge penalty or boosted trees by 2021 MAE."""
    n = len(NODES)
    validation = np.empty((masks["validation"].sum(), n))
    forecasts = np.empty((issue.sum(), n))
    rows = []
    for i, node in enumerate(NODES):
        x = np.column_stack((time, own[:, i]))
        y = targets[node].to_numpy()
        scores, candidates = [], []
        for name in CANDIDATES:
            model = mfred.estimator(name).fit(x[masks["train"]], y[masks["train"]])
            p = np.maximum(0, model.predict(x[masks["validation"]]))
            candidates.append(p)
            scores.append(float(np.mean(abs(p - y[masks["validation"]]))))
        best = int(np.argmin(scores))
        for j, name in enumerate(CANDIDATES):
            rows.append(dict(family="independent", node=node, candidate=name,
                             criterion="MAE_kWh", score=scores[j], selected=j == best))
        validation[:, i] = candidates[best]
        model = mfred.estimator(CANDIDATES[best]).fit(x[masks["refit"]], y[masks["refit"]])
        forecasts[:, i] = np.maximum(0, model.predict(x[issue]))
    return validation, forecasts, rows


class GlobalPanel(nn.Module):
    """Share weather features and nonlinear weights, with a learned vector per register."""
    def __init__(self, num_time):
        super().__init__()
        width = 64
        self.embedding = nn.Embedding(len(NODES), EMBEDDING_DIM)
        self.context = nn.Sequential(nn.Linear(num_time, width), nn.SiLU(), nn.Linear(width, width))
        self.local = nn.Linear(len(METERS) + EMBEDDING_DIM, width)
        self.head = nn.Sequential(nn.SiLU(), nn.Linear(width, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, time, own):
        vectors = self.embedding.weight.unsqueeze(0).expand(len(time), -1, -1)
        local = self.local(torch.cat((own, vectors), dim=-1))
        return self.head(self.context(time)[:, None] + local).squeeze(-1) + own[:, :, 1]


def normalize(time, own, y, train):
    # All moments come from the fitting block. Center and scale each meter's history
    # with its load moments, so the residual skip connection represents last week.
    return dict(time_mean=time[train].mean(axis=0), time_scale=time[train].std(axis=0).clip(.01),
                load_mean=y[train].mean(axis=0), load_scale=y[train].std(axis=0).clip(.01))


def panel_arrays(time, own, normalizers, device):
    n = normalizers
    xs = (time - n["time_mean"]) / n["time_scale"]
    hs = (own - n["load_mean"][None, :, None]) / n["load_scale"][None, :, None]
    return tuple(torch.as_tensor(x, dtype=torch.float32, device=device) for x in (xs, hs))


def infer(net, time, own, rows, normalizers):
    net.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(rows), 256):
            t = rows[start:start + 256]
            outputs.append(net(time[t], own[t]).cpu().numpy())
    return np.maximum(0, np.concatenate(outputs) * normalizers["load_scale"] + normalizers["load_mean"])


def global_model(time, own, y, train, evaluation, epochs, device):
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = GlobalPanel(time.shape[1]).to(device)
    normalizers = normalize(time, own, y, train)
    ts, hs = panel_arrays(time, own, normalizers, device)
    # Training tensors contain labels from the fitting block only.
    rows = np.flatnonzero(train)
    ys = (y[rows] - normalizers["load_mean"]) / normalizers["load_scale"]
    truth = torch.as_tensor(ys, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.001)
    rng = np.random.default_rng(SEED)
    saved = {}
    evaluation = np.flatnonzero(evaluation)
    for epoch in range(1, max(epochs) + 1):
        net.train()
        permutation = rng.permutation(len(rows))
        for start in range(0, len(rows), 128):
            batch = permutation[start:start + 128]
            t = rows[batch]
            p = net(ts[t], hs[t])
            loss = torch.nn.functional.smooth_l1_loss(p, truth[batch], beta=.5)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
        if epoch in epochs:
            saved[epoch] = infer(net, ts, hs, evaluation, normalizers)
    return saved, net, normalizers



def embedding_summary(net, tensors, test_rows, normalizers, observed):
    """Replace each identity with the mean bottom-level embedding at prediction only."""
    vectors = net.embedding.weight.detach().clone()
    active = infer(net, *tensors, test_rows, normalizers)
    with torch.no_grad():
        net.embedding.weight.copy_(vectors[1:].mean(0).expand_as(vectors))
    neutral = infer(net, *tensors, test_rows, normalizers)
    with torch.no_grad():
        net.embedding.weight.copy_(vectors)
    frame = pd.DataFrame(vectors.cpu().numpy(), index=NODES,
                         columns=[f"embedding_{i+1}" for i in range(EMBEDDING_DIM)])
    frame["global_direct_mae_kwh"] = np.abs(active - observed).mean(0)
    frame["mean_embedding_mae_kwh"] = np.abs(neutral - observed).mean(0)
    frame["mean_abs_identity_effect_kwh"] = np.abs(active - neutral).mean(0)
    return frame.rename_axis("node")

def shrink_covariance(errors):
    # Ledoit-Wolf on correlations shrinks towards diagonal variances in physical
    # units. Shrinking unscaled kWh would instead pull 15- and 390-home variances together.
    centered = errors - np.mean(errors, axis=0)
    sd = centered.std(axis=0)
    if np.any(sd <= 0):
        raise ValueError("Degenerate validation error covariance")
    lw = LedoitWolf(assume_centered=True).fit(centered / sd)
    cov = lw.covariance_ * np.outer(sd, sd)
    np.linalg.cholesky(cov)
    return cov, float(lw.shrinkage_)


def mint(base, cov):
    # GLS projection with the single summing constraint A=[1,-1,...,-1].
    a = np.r_[1., -np.ones(len(NODES) - 1)]
    wa = cov @ a
    return base - np.outer(base @ a, wa / (a @ wa))


def bottom_up(bottom):
    return np.column_stack((bottom.sum(axis=1), bottom))


def load_models(out):
    table = pd.read_parquet(Path(out)/"hierarchy_forecasts.parquet")
    return {key: sub.set_index("timestamp_utc")[list(NODES)] for key, sub in table.groupby("method", sort=False)}


def run_models(out, panel, market, weather_design, common, device="auto"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if str(device) == "auto" else device)
    masks = time_masks(market, common)
    time, own, targets = model_features(panel, market, weather_design)
    known = time.notna().all(axis=1).to_numpy() & np.isfinite(own).all(axis=(1, 2))
    assert (known[np.asarray(common)] & targets.notna().all(axis=1).to_numpy()[np.asarray(common)]).all()
    # Issue predictions on predictor support alone; only then align to the scoring support.
    issue = known & (panel.index.tz_convert(mfred.TZ).year == 2022)
    test_rows = masks["test"][issue]
    val = masks["validation"]
    y = targets.to_numpy()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        independent_v, independent_t, rows = independent_models(time.to_numpy(), own, targets, masks, issue)
        variants, _, validation_norm = global_model(time.to_numpy(), own, y, masks["train"], val, EPOCHS, device)
        # Equally weight normalized errors of individual groups and the published top.
        scores = {e: float(np.mean(abs(p - y[val]) / validation_norm["load_mean"])) for e, p in variants.items()}
        best = min(scores, key=scores.get)
        rows.extend(dict(family="global", node="all", candidate=f"epoch_{e}", criterion="mean_node_NMAE",
                         score=v, selected=e == best) for e, v in scores.items())
        net_v = variants[best]
        test_variants, net, normalizers = global_model(time.to_numpy(), own, y, masks["refit"], issue, (best,), device)

    vn = pd.DataFrame(np.column_stack((independent_v, net_v)), index=targets.index[val],
                      columns=[p + n for p in ("independent_", "global_") for n in NODES])
    vn.to_parquet(out/"validation_base.parquet", compression="zstd")
    # Final period direct and global forecasts have the exact same causal information set.
    independent_t = independent_t[test_rows]
    net_t = test_variants[best][test_rows]
    base_v = np.column_stack((independent_v[:, 0], net_v[:, 1:]))
    cov, shr = shrink_covariance(y[val] - base_v)
    base_t = np.column_stack((independent_t[:, 0], net_t[:, 1:]))
    train_energy = y[masks["refit"], 1:].sum(axis=0)
    shares = train_energy / train_energy.sum()
    td = np.column_stack((independent_t[:, 0], independent_t[:, :1] * shares))
    predictions = dict(zip(BASE_METHODS, (td, bottom_up(independent_t[:, 1:]), bottom_up(net_t[:, 1:]), mint(base_t, cov))))
    ix = targets.index[masks["test"]]
    pd.concat([pd.DataFrame(predictions[k], index=ix, columns=NODES).assign(method=k)
               for k in BASE_METHODS]).rename_axis("timestamp_utc").reset_index().to_parquet(
                   out/"hierarchy_forecasts.parquet", index=False, compression="zstd")
    pd.DataFrame(rows).to_csv(out/"model_validation.csv", index=False)
    pd.DataFrame(cov, index=NODES, columns=NODES).rename_axis("node").to_csv(out/"mint_covariance.csv")
    tensors = panel_arrays(time.to_numpy(), own, normalizers, device)
    embedding_summary(net, tensors, np.flatnonzero(masks["test"]), normalizers,
                      y[masks["test"]]).to_csv(out/"group_embeddings.csv")
    np.savez_compressed(out/"panel_weights.npz", **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
                        **normalizers)
    fit = {
        "device": str(device), "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "seed": SEED, "network_epochs": best, "embedding_dim": EMBEDDING_DIM, "nodes": list(NODES),
        "training_loss": "Smooth L1 on standardized node loads; equal weight to every node",
        "weather_arm": weather_design.attrs.get("weather_arm"),
        "weather_columns": weather_design.columns.to_list(), "time_columns": time.columns.to_list(),
        "shrinkage": shr, "covariance_estimator": "Ledoit-Wolf on 2021 residual correlations, rescaled to kWh^2",
        "base_for_mint": "independent top and global panel group forecasts",
        "train_group_hours": int(masks["train"].sum() * len(mfred.GROUPS)),
        "refit_group_hours": int(masks["refit"].sum() * len(mfred.GROUPS)), "issued_2022_hours": int(issue.sum()),
        "rows": {k: int(mask.sum()) for k, mask in masks.items()},
        "last_training_interval_end_utc": (targets.index[masks["train"]][-1] + mfred.HOUR).isoformat(),
        "last_validation_interval_end_utc": (targets.index[val][-1] + mfred.HOUR).isoformat(),
        "last_refit_interval_end_utc": (targets.index[masks["refit"]][-1] + mfred.HOUR).isoformat(),
        "first_2022_order_utc": market.decision_utc[panel.index.tz_convert(mfred.TZ).year == 2022].min().isoformat(),
        "minimum_reconciled_kwh": float(predictions["mint_shrinkage"].min()),
    }
    (out/"model_fit.json").write_text(json.dumps(fit, indent=2) + "\n")
    from .mfred_hierarchy_pooled import run_pooled
    run_pooled(out, time, own, targets, masks, issue, device)
    return load_models(out)


def check_models(out, panel, market, common, weather_design=None):
    """Rebuild MinT using its 2021 errors and replay the neural net on CPU from frozen weights."""
    out = Path(out)
    info = json.loads((out/"model_fit.json").read_text())
    masks = time_masks(market, common)
    assert info["rows"] == {k: int(mask.sum()) for k, mask in masks.items()}
    index = panel.index
    years = index.tz_convert(mfred.TZ).year
    cut = market.decision_utc[years == 2022].min()
    assert pd.Timestamp(info["first_2022_order_utc"]) == cut
    for field, key, deadline in (("training", "train", market.decision_utc[years == 2021].min()),
                                 ("validation", "validation", cut), ("refit", "refit", cut)):
        end = index[masks[key]][-1] + mfred.HOUR
        assert end == pd.Timestamp(info[f"last_{field}_interval_end_utc"]) and end < deadline
    if weather_design is None:
        from .mfred_hierarchy_weather import prepare_weather
        designs = prepare_weather(market)
        weather_design = designs[info["weather_arm"]]
    time, own, targets = model_features(panel, market, weather_design)
    assert info["time_columns"] == list(time)
    y = targets.to_numpy()
    forecasts = load_models(out)
    assert tuple(forecasts) == METHODS
    for name, frame in forecasts.items():
        pd.testing.assert_index_equal(frame.index, index[masks["test"]], check_names=False)
        assert np.isfinite(frame).all().all(), name
        np.testing.assert_allclose(frame[TOP], frame[list(mfred.GROUPS)].sum(axis=1), rtol=0, atol=1e-9)

    validation = pd.read_parquet(out/"validation_base.parquet")
    expected = targets[masks["validation"]]
    pd.testing.assert_index_equal(expected.index, validation.index)
    table = pd.read_csv(out/"model_validation.csv")
    for (family, node), trials in table[table.family.isin(["global", "independent"])].groupby(["family", "node"]):
        selected, = trials.loc[trials.selected].itertuples(index=False)
        assert selected.score == trials.score.min()
        if family == "independent":
            assert set(trials.candidate) == set(CANDIDATES)
            score = (validation["independent_" + node] - expected[node]).abs().mean()
        else:
            assert node == "all" and set(trials.candidate) == {f"epoch_{e}" for e in EPOCHS}
            assert selected.candidate == f"epoch_{info['network_epochs']}"
            predicted = validation[["global_" + n for n in NODES]].to_numpy()
            score = np.mean(abs(predicted - expected.to_numpy()) / y[masks["train"]].mean(axis=0))
        np.testing.assert_allclose(selected.score, score, rtol=0, atol=1e-10)
    assert set(table.loc[table.family == "independent", "node"]) == set(NODES)

    # Refit the published per-node winners from pre-issue data and verify the actual
    # purchases; a top-down shares check alone would miss a corrupted direct forecast.
    direct_bottom = forecasts["independent_bottom_up"]
    choices = table.query("family == 'independent' and selected").set_index("node").candidate
    with threadpool_limits(limits=2):
        for i, node in enumerate(NODES):
            x = np.column_stack((time, own[:, i]))
            estimator = mfred.estimator(choices[node]).fit(x[masks["refit"]], y[masks["refit"], i])
            prediction = np.maximum(0, estimator.predict(x[masks["test"]]))
            stored = forecasts["direct_top_down"][node] if i == 0 else direct_bottom[node]
            np.testing.assert_allclose(prediction, stored, atol=1e-8, rtol=0)
    val_base = validation[["independent_" + TOP, *["global_" + g for g in mfred.GROUPS]]].to_numpy()
    cov, shrinkage = shrink_covariance(expected.to_numpy() - val_base)
    np.testing.assert_allclose(cov, pd.read_csv(out/"mint_covariance.csv", index_col="node").loc[list(NODES), list(NODES)],
                               rtol=0, atol=1e-10)
    np.testing.assert_allclose(shrinkage, info["shrinkage"], rtol=0, atol=1e-10)
    top_down = forecasts["direct_top_down"]
    pre = y[masks["refit"], 1:].sum(axis=0)
    np.testing.assert_allclose(top_down[list(mfred.GROUPS)], top_down[[TOP]].to_numpy() * (pre / pre.sum()),
                               rtol=0, atol=1e-9)
    # Cross-check the one-constraint form against the general summing-matrix GLS.
    base = np.column_stack((top_down[TOP], forecasts["global_panel_bottom_up"].iloc[:, 1:]))
    s = np.vstack((np.ones(len(mfred.GROUPS)), np.eye(len(mfred.GROUPS))))
    winv_s = np.linalg.solve(cov, s)
    projection = s @ np.linalg.solve(s.T @ winv_s, winv_s.T)
    np.testing.assert_allclose(base @ projection.T, forecasts["mint_shrinkage"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(projection @ s, s, atol=1e-10, rtol=0)

    torch.set_num_threads(2)
    net = GlobalPanel(time.shape[1])
    with np.load(out/"panel_weights.npz", allow_pickle=False) as weights:
        stats = normalize(time.to_numpy(), own, y, masks["refit"])
        for key, value in stats.items():
            np.testing.assert_allclose(value, weights[key], rtol=0, atol=1e-10)
        net.load_state_dict({k: torch.from_numpy(weights[k].copy()) for k in net.state_dict()})
        tensors = panel_arrays(time.to_numpy(), own, stats, torch.device("cpu"))
    embedding = pd.read_csv(out/"group_embeddings.csv", index_col="node").loc[list(NODES)]
    sensitivity = embedding_summary(net, tensors, np.flatnonzero(masks["test"]), stats, y[masks["test"]])
    pd.testing.assert_frame_equal(embedding, sensitivity, atol=1e-4, rtol=0, check_dtype=False)
    global_result = infer(net, *tensors, np.flatnonzero(masks["test"]), stats)
    np.testing.assert_allclose(global_result[:, 1:], forecasts["global_panel_bottom_up"].iloc[:, 1:],
                               atol=1e-4, rtol=0)
    from .mfred_hierarchy_pooled import check_pooled
    check_pooled(out, time.to_numpy(), own, targets, masks, forecasts, validation, table)
    print(f"Verified 27-node hierarchy over {len(base):,} hours, covariance from {len(expected):,} "
          f"hourly validation residual vectors and CPU replay of the frozen embedding network.", flush=True)
