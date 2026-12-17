"""Shared linear and histogram-tree forecasts for all 27 MFRED meter nodes."""
import json

import numpy as np
import pandas as pd
import torch
import xgboost as xgb

from .mfred_hierarchy_models import NODES, SEED, bottom_up, normalize

RIDGE = "pooled_ridge_bottom_up"
GBDT = "pooled_gbdt_bottom_up"
ALPHAS = (1., 1000.)
DEPTHS = (3, 6)
ROUNDS = 120


def matrix(time, own, mask, norm):
    """Pool all registers. Meter levels/scales and node IDs are known before delivery."""
    n = len(NODES)
    shared = ((time[mask] - norm["time_mean"]) / norm["time_scale"]).astype("float32")
    lags = ((own[mask] - norm["load_mean"][None, :, None]) /
            norm["load_scale"][None, :, None]).astype("float32")
    d = shared.shape[1]
    width = d + lags.shape[-1]
    block = np.empty((len(shared), n, width + n + 1), dtype="float32")
    block[:, :, :d] = shared[:, None]
    block[:, :, d:width] = lags
    block[:, :, width:-1] = np.eye(n, dtype="float32")
    block[:, :, -1] = 1.0
    return block.reshape(len(shared)*n, -1)


def ridge_moments(x, y, device):
    # Accumulate normal equations in float64. Only one block of panel rows is
    # resident on the GPU at a time, including for the full 2019–2021 refit.
    gram = torch.zeros((x.shape[1], x.shape[1]), dtype=torch.float64, device=device)
    xy = torch.zeros(x.shape[1], dtype=torch.float64, device=device)
    for start in range(0, len(x), 8192):
        sl = slice(start, start + 8192)
        b = torch.as_tensor(x[sl], dtype=torch.float64, device=device)
        truth = torch.as_tensor(y[sl], dtype=torch.float64, device=device)
        gram.add_(b.T @ b)
        xy.add_(b.T @ truth)
    return gram, xy


def ridge_predict(x, coef, device):
    out = []
    for start in range(0, len(x), 8192):
        b = torch.as_tensor(x[start:start + 8192], dtype=torch.float64, device=device)
        out.append((b @ coef).cpu().numpy())
    return np.concatenate(out)


def physical(prediction, norm):
    p = prediction.reshape(-1, len(NODES))
    return np.maximum(0., p * norm["load_scale"] + norm["load_mean"])


def pooled_fold(time, own, y, fit, evaluate, alphas, depths, device):
    norm = normalize(time, own, y, fit)
    x, xe = (matrix(time, own, rows, norm) for rows in (fit, evaluate))
    train_y = ((y[fit] - norm["load_mean"]) / norm["load_scale"]).reshape(-1)
    gram, xy = ridge_moments(x, train_y, device)
    penalty = torch.eye(gram.shape[0], dtype=torch.float64, device=device)
    penalty[-1, -1] = 0
    predictions, coefs, trees = {}, {}, {}
    for alpha in alphas:
        coef = torch.linalg.solve(gram + alpha * penalty, xy)
        key = f"ridge_{alpha:g}"
        predictions[key] = physical(ridge_predict(xe, coef, device), norm)
        coefs[key] = coef.cpu().numpy()

    # Quantize the training block once. The evaluation matrix uses those exact
    # bin cuts, without consulting the evaluation target or future feature rows.
    dtrain = xgb.QuantileDMatrix(x, label=train_y, max_bin=128, nthread=2)
    deval = xgb.QuantileDMatrix(xe, ref=dtrain, max_bin=128, nthread=2)
    for depth in depths:
        params = dict(max_depth=depth, eta=.075, max_bin=128, nthread=2, seed=SEED,
                      objective="reg:squarederror", device=device.type, tree_method="hist")
        tree = xgb.train(params, dtrain, num_boost_round=ROUNDS)
        backend = json.loads(tree.save_config())["learner"]["generic_param"]["device"]
        if not backend.startswith(device.type):
            raise RuntimeError(f"XGBoost requested {device.type} but used {backend}")
        key = f"depth_{depth}"
        predictions[key] = physical(tree.predict(deval), norm)
        trees[key] = tree
    return predictions, coefs, trees, norm


def run_pooled(out, time, own, targets, masks, issue, device):
    """Select on the same 2021 residuals, refit, and append the two shared baselines."""
    out_data = out/"hierarchy_forecasts.parquet"
    vdata = out/"validation_base.parquet"
    v = masks["validation"]
    y = targets.to_numpy()
    xv = time.to_numpy()
    valid, _, _, val_norm = pooled_fold(xv, own, y, masks["train"], v, ALPHAS, DEPTHS, device)
    options = {RIDGE: [f"ridge_{a:g}" for a in ALPHAS], GBDT: [f"depth_{d}" for d in DEPTHS]}
    choices, rows = {}, []
    for family, names in options.items():
        scores = {key: float(np.mean(abs(valid[key] - y[v]) / val_norm["load_mean"])) for key in names}
        choices[family] = min(names, key=scores.get)
        rows.extend(dict(family=family, node="all", candidate=key, criterion="mean_node_NMAE", score=value,
                         selected=key == choices[family]) for key, value in scores.items())
    alpha = float(choices[RIDGE].split("_")[-1])
    depth = int(choices[GBDT].split("_")[-1])
    issued, coefs, trees, _ = pooled_fold(xv, own, y, masks["refit"], issue, (alpha,), (depth,), device)

    scores_file = out/"model_validation.csv"
    table = pd.read_csv(scores_file)
    keep = table.loc[~table.family.isin(options)]
    pd.concat([keep, pd.DataFrame(rows)], ignore_index=True).to_csv(scores_file, index=False)
    val = pd.read_parquet(vdata)
    forecasts = pd.read_parquet(out_data)
    forecasts = forecasts.loc[~forecasts.method.isin(options)]
    components = [forecasts]
    ix = targets.index[masks["test"]]
    for method, key in choices.items():
        for i, node in enumerate(NODES):
            val[method + "_" + node] = valid[key][:, i]
        scored_bottom = issued[key][masks["test"][issue], 1:]
        components.append(pd.DataFrame(bottom_up(scored_bottom), index=ix, columns=NODES)
                          .assign(method=method).rename_axis("timestamp_utc").reset_index())
    val.to_parquet(vdata, compression="zstd")
    pd.concat(components, ignore_index=True).to_parquet(out_data, index=False, compression="zstd")

    np.save(out/"pooled_ridge_coefficients.npy", coefs[choices[RIDGE]], allow_pickle=False)
    tree = trees[choices[GBDT]]
    tree.save_model(out/"pooled_tree.ubj")
    info_path = out/"model_fit.json"
    info = json.loads(info_path.read_text())
    info["pooled"] = dict(selected=choices, ridge_solve="float64 regularized normal equations",
                          xgboost_version=xgb.__version__, rounds=ROUNDS,
                          training_device=json.loads(tree.save_config())["learner"]["generic_param"]["device"],
                          train_nodes=len(NODES), future_labels_used=False)
    info_path.write_text(json.dumps(info, indent=2) + "\n")


def check_pooled(out, x, own, targets, masks, forecasts, validation, trials):
    info = json.loads((out/"model_fit.json").read_text())["pooled"]
    assert info["train_nodes"] == len(NODES)
    y = targets.to_numpy()
    val_norm = normalize(x, own, y, masks["train"])
    norm = normalize(x, own, y, masks["refit"])
    xe = matrix(x, own, masks["test"], norm)
    tree = xgb.Booster()
    tree.load_model(out/"pooled_tree.ubj")
    tree.set_param({"device":"cpu", "nthread":2})
    coef = np.load(out/"pooled_ridge_coefficients.npy", allow_pickle=False)
    # Use the raw float32 features for tree placement. QuantileDMatrix's
    # reference bin edges coincide with the learned histogram splits.
    forecasts_cpu = {RIDGE: ridge_predict(xe, torch.from_numpy(coef), torch.device("cpu")),
                     GBDT: tree.predict(xgb.DMatrix(xe, nthread=2))}
    for method, p in forecasts_cpu.items():
        prediction = physical(p, norm)
        chosen = trials.loc[trials.family.eq(method)]
        assert len(chosen) == 2 and chosen.loc[chosen.selected, "candidate"].item() == info["selected"][method]
        assert chosen.loc[chosen.selected, "score"].item() == chosen.score.min()
        selected_val = validation[[method + "_" + n for n in NODES]].to_numpy()
        score = np.mean(np.abs(selected_val-y[masks["validation"]])/val_norm["load_mean"])
        np.testing.assert_allclose(score, chosen.score.min(), atol=1e-10, rtol=0)
        np.testing.assert_allclose(forecasts[method].to_numpy(), bottom_up(prediction[:, 1:]), atol=1e-4, rtol=0)
