"""Decision-focused learning (DFL) and spike-aware two-settlement procurement across NYC residential and Zone J markets."""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from src import mfred
from src.forecast import REFIT_END, TRAIN_END, TZ, VALID, features as primary_features, model as ridge_builder
from src.hedging import purchase_plan
from src.purchase_contest import CAP as ZONE_CAP, FRICTION as ZONE_FRICTION, daily_outcomes, full_local_days, hour_history, interval as zone_interval
from src.weather_forecast import cutoff_for_date

ROOT = Path(__file__).resolve().parents[1]
SEED = 6893


def expected_shortfall(values, tail=0.05):
    losses = np.sort(np.asarray(values, dtype=float))[::-1]
    mass = len(losses) * tail
    count = int(np.floor(mass))
    if count >= len(losses):
        return float(losses.mean())
    return float((losses[:count].sum() + (mass - count) * losses[count]) / mass)


def block_ci(delta, draws=4000, seed=SEED):
    v = np.asarray(delta, dtype=float)
    n = len(v)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(draws, (n + 6) // 7))
    ix = ((starts[:, :, None] + np.arange(7)) % n).reshape(draws, -1)[:, :n]
    return [float(x) for x in np.quantile(v[ix].mean(axis=1), [0.025, 0.975])]


def trailing_hour_stat(series, days, hours, window, q=None, delay=2):
    """Strictly causal trailing statistic by local hour, ending on D-delay (<= D-2 < 04:00 D-1 cutoff)."""
    grid = series.groupby([days, hours]).mean().unstack()
    full_days = pd.date_range(grid.index.min(), grid.index.max(), freq="D")
    shifted = grid.reindex(full_days).shift(delay)
    min_p = max(5, window // 3)
    rolled = shifted.rolling(window, min_periods=min_p).mean() if q is None else shifted.rolling(window, min_periods=min_p).quantile(q)
    key = pd.MultiIndex.from_arrays([days, hours])
    return pd.Series(rolled.stack().reindex(key).to_numpy(), index=series.index)


def build_spread_features(index, da_mwh, rt_mwh, temp_c, dew_c, base_pred, decision_utc):
    """Build strictly pre-cutoff features capturing spike probability and expected spread asymmetry."""
    local = index.tz_convert(TZ)
    days = local.tz_localize(None).normalize()
    hours = local.hour
    d2_end_local = (days - pd.Timedelta(days=1)).tz_localize(TZ, ambiguous="NaT", nonexistent="shift_forward")
    valid_chk = d2_end_local.notna()
    if not (d2_end_local[valid_chk].tz_convert("UTC") <= decision_utc[valid_chk]).all():
        raise ValueError("Trailing D-2 window crosses decision_utc cutoff")

    spread = pd.Series(rt_mwh - da_mwh, index=index)
    spike = (spread > 25.0).astype(float)

    f = pd.DataFrame(index=index)
    f["spread_mean_28d"] = trailing_hour_stat(spread, days, hours, 28, q=None, delay=2)
    f["spread_mean_84d"] = trailing_hour_stat(spread, days, hours, 84, q=None, delay=2)
    f["spread_q90_28d"] = trailing_hour_stat(spread, days, hours, 28, q=0.90, delay=2)
    f["spike_freq_56d"] = trailing_hour_stat(spike, days, hours, 56, q=None, delay=2)

    d_mean_spread = spread.groupby(days).mean()
    d_max_rt = pd.Series(rt_mwh, index=index).groupby(days).max()
    f["d2_mean_spread"] = d_mean_spread.reindex(days - pd.Timedelta(days=2)).to_numpy()
    f["d2_max_rt"] = np.log1p(np.maximum(0.0, d_max_rt.reindex(days - pd.Timedelta(days=2)).to_numpy()))

    t = np.asarray(temp_c, dtype=float)
    dp = np.asarray(dew_c, dtype=float)
    cool = np.maximum(t - 18.0, 0.0)
    hot24 = np.maximum(t - 24.0, 0.0)
    heat = np.maximum(15.0 - t, 0.0)
    humid_heat = cool * np.maximum(dp - 13.0, 0.0) / 10.0

    f["temp_c"] = t
    f["cool_deg"] = cool
    f["hot24_deg"] = hot24
    f["heat_deg"] = heat
    f["humid_heat"] = humid_heat
    f["day_max_temp"] = pd.Series(t, index=index).groupby(days).transform("max").to_numpy()
    f["peak_window_cool"] = cool * ((hours >= 14) & (hours <= 20)).astype(float)
    f["winter_morning_heat"] = heat * ((hours >= 6) & (hours <= 10)).astype(float)

    bp = np.asarray(base_pred, dtype=float)
    day_mean_bp = pd.Series(bp, index=index).groupby(days).transform("mean").to_numpy()
    f["rel_load"] = bp / np.maximum(day_mean_bp, 1e-6) - 1.0
    f["weekend"] = (local.weekday >= 5).astype(float)
    for k in (1, 2):
        ang = 2 * np.pi * k * hours / 24.0
        f[f"hsin_{k}"] = np.sin(ang)
        f[f"hcos_{k}"] = np.cos(ang)
    return f.fillna(0.0)


class BoundedHedgerNet(nn.Module):
    """Decision-focused multiplicative hedger: Q_h = E_hat_h * (1 + bound * tanh(g_theta(x_h)))."""

    def __init__(self, in_dim, hidden=32, bound=0.15):
        super().__init__()
        self.bound = bound
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.tau = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return self.bound * torch.tanh(self.net(x).squeeze(-1))


def fit_hedger_dfl(
    x_train, base_train, actual_train, da_train, rt_train, day_ids_train,
    bound=0.15, cvar_weight=0.25, l2_reg=0.5, surplus_pen=0.0, epochs=60, lr=0.004, hidden=32, device=torch.device("cpu")
):
    torch.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(SEED)
    scaler = StandardScaler().fit(x_train)
    xt = torch.tensor(scaler.transform(x_train).clip(-8, 8), dtype=torch.float32, device=device)
    bt = torch.tensor(base_train, dtype=torch.float32, device=device)
    yt = torch.tensor(actual_train, dtype=torch.float32, device=device)
    dat = torch.tensor(da_train, dtype=torch.float32, device=device)
    rtt = torch.tensor(rt_train, dtype=torch.float32, device=device)

    uniq, inv = np.unique(day_ids_train, return_inverse=True)
    day_idx = torch.tensor(inv, dtype=torch.long, device=device)
    n_days = len(uniq)

    model = BoundedHedgerNet(x_train.shape[1], hidden=hidden, bound=bound).to(device)
    with torch.no_grad():
        point_hr = bt * dat + (yt - bt) * rtt
        point_day = torch.zeros(n_days, dtype=torch.float32, device=device).scatter_add_(0, day_idx, point_hr)
        scale_cost = float(point_day.std().clamp(min=1e-3).item())
        model.tau.copy_(torch.quantile(point_day / scale_cost, 0.95))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    softplus = nn.Softplus(beta=5.0)

    for _ in range(epochs):
        frac = model(xt)
        q = bt * (1.0 + frac)
        hr_cost = q * dat + (yt - q) * rtt
        day_cost = torch.zeros(n_days, dtype=torch.float32, device=device).scatter_add_(0, day_idx, hr_cost) / scale_cost
        mean_cost = day_cost.mean()
        cvar_95 = model.tau + softplus(day_cost - model.tau).mean() / 0.05
        surplus_term = torch.relu(q - bt).mean() / bt.mean().clamp(min=1e-6)
        reg_term = (frac ** 2).mean()
        loss = mean_cost + cvar_weight * cvar_95 + l2_reg * reg_term + surplus_pen * surplus_term
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    return model, scaler


def predict_hedger(model, scaler, x_eval, base_eval, device=torch.device("cpu")):
    with torch.inference_mode():
        xe = torch.tensor(scaler.transform(x_eval).clip(-8, 8), dtype=torch.float32, device=device)
        frac = model(xe).cpu().numpy()
    return base_eval * (1.0 + frac), frac


class ZeroSumAllocatorNet(nn.Module):
    """Differentiable energy-neutral day-ahead allocator with smooth shrinkage under friction."""

    def __init__(self, in_dim, cap=0.05, hidden=32):
        super().__init__()
        self.cap = cap
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.tau = nn.Parameter(torch.tensor(0.0))


def score_primary_100(q_dfl, device_label="cpu", elapsed=0.0):
    ctx = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index("timestamp_utc")
    hh = pd.read_parquet(ROOT / "data/processed/households.parquet")
    actual = hh.groupby("timestamp_utc").baseline_kwh.sum().reindex(ctx.index)
    test_pred_df = pd.read_parquet(ROOT / "outputs/forecast/predictions.parquet").set_index("timestamp_utc")
    plans_169 = purchase_plan(test_pred_df.weather_kwh, test_pred_df.actual_kwh, test_pred_df.decision_utc, "weather")
    q90_169 = plans_169[plans_169.rule == "q90"].set_index("timestamp_utc").purchase_kwh
    idx_169 = q90_169.index
    test_idx = test_pred_df.index

    summaries = []
    for scope_name, eval_idx, extra_rules in [
        ("169_hedging_days", idx_169, {"q90": q90_169}),
        ("184_full_test_days", test_idx, {}),
    ]:
        da_e = ctx.loc[eval_idx, "da_usd_mwh"] / 1000.0
        rt_e = ctx.loc[eval_idx, "rt_usd_mwh"] / 1000.0
        y_e = actual.loc[eval_idx]
        pt_e = test_pred_df.loc[eval_idx, "weather_kwh"]
        d_e = eval_idx.tz_convert(TZ).strftime("%Y-%m-%d")
        pt_daily = (pt_e * da_e + (y_e - pt_e) * rt_e).groupby(d_e).sum()

        rules = {"point": pt_e, **extra_rules, "dfl_selected": q_dfl.loc[eval_idx]}
        for rname, q_ser in rules.items():
            hr_c = q_ser * da_e + (y_e - q_ser) * rt_e
            dy_c = hr_c.groupby(d_e).sum()
            diff = dy_c - pt_daily
            lo, hi = block_ci(diff, draws=2000) if rname != "point" else (0.0, 0.0)
            summaries.append(dict(
                study="primary_100_nyc",
                scope=scope_name,
                rule=rname,
                days=len(dy_c),
                hours=len(eval_idx),
                cost_usd=float(dy_c.sum()),
                saving_vs_point_usd=float(pt_daily.sum() - dy_c.sum()),
                daily_cvar95_usd=expected_shortfall(dy_c),
                worst_day_usd=float(dy_c.max()),
                delta_daily_ci95_lo=lo,
                delta_daily_ci95_hi=hi,
                shortfall_mwh=float((y_e - q_ser).clip(lower=0).sum() / 1000.0),
                surplus_mwh=float((q_ser - y_e).clip(lower=0).sum() / 1000.0),
                device=device_label,
                seconds=elapsed,
            ))
    return pd.DataFrame(summaries)


def run_primary_100(device):
    t0 = time.perf_counter()
    ctx = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index("timestamp_utc")
    wx = pd.read_parquet(ROOT / "data/weather/day_ahead.parquet").set_index("timestamp_utc")
    hh = pd.read_parquet(ROOT / "data/processed/households.parquet")
    actual = hh.groupby("timestamp_utc").baseline_kwh.sum().reindex(ctx.index)

    panel = ctx.join(wx)
    panel["portfolio_kwh"] = actual
    x_load = primary_features(panel, "portfolio_kwh", "weather")
    local = panel.index.tz_convert(TZ)

    train_init = (local < TRAIN_END) & x_load.notna().all(axis=1)
    val_mask = (local >= VALID) & (local < REFIT_END) & x_load.notna().all(axis=1)
    m_init = ridge_builder("ridge", 300).fit(x_load[train_init], actual[train_init])
    val_pred = pd.Series(np.maximum(0.0, m_init.predict(x_load[val_mask])), index=panel.index[val_mask])

    test_pred_df = pd.read_parquet(ROOT / "outputs/forecast/predictions.parquet").set_index("timestamp_utc")
    base_pred = pd.concat([val_pred, test_pred_df.weather_kwh]).sort_index()

    sub_idx = base_pred.index
    feat = build_spread_features(
        sub_idx,
        ctx.loc[sub_idx, "da_usd_mwh"].to_numpy(),
        ctx.loc[sub_idx, "rt_usd_mwh"].to_numpy(),
        wx.loc[sub_idx, "forecast_temp_c"].to_numpy(),
        wx.loc[sub_idx, "forecast_dewpoint_c"].to_numpy(),
        base_pred.to_numpy(),
        wx.loc[sub_idx, "decision_utc"],
    )

    sub_local = sub_idx.tz_convert(TZ)
    sub_days = sub_local.tz_localize(None).normalize()
    dfl_val = (sub_local >= pd.Timestamp("2018-06-01", tz=TZ)) & (sub_local < REFIT_END)
    jun1_cut = wx.loc[sub_idx[dfl_val], "decision_utc"].min()
    dfl_fit = (sub_local < pd.Timestamp("2018-06-01", tz=TZ)) & ((sub_idx + pd.Timedelta(hours=1)) <= jun1_cut)

    da_kwh = ctx.loc[sub_idx, "da_usd_mwh"].to_numpy() / 1000.0
    rt_kwh = ctx.loc[sub_idx, "rt_usd_mwh"].to_numpy() / 1000.0
    y_kwh = actual.loc[sub_idx].to_numpy()
    b_kwh = base_pred.to_numpy()
    day_str = sub_days.strftime("%Y-%m-%d").to_numpy()

    candidates = [
        ("dfl_cost_balanced", 0.25, 0.50, 0.02),
        ("dfl_cvar_focused", 1.00, 0.30, 0.01),
        ("dfl_conservative", 0.50, 2.00, 0.05),
    ]
    val_records = []
    for name, cw, reg, sp in candidates:
        mod, sc = fit_hedger_dfl(
            feat.loc[dfl_fit].to_numpy(), b_kwh[dfl_fit], y_kwh[dfl_fit],
            da_kwh[dfl_fit], rt_kwh[dfl_fit], day_str[dfl_fit],
            bound=0.15, cvar_weight=cw, l2_reg=reg, surplus_pen=sp, device=device
        )
        qv, _ = predict_hedger(mod, sc, feat.loc[dfl_val].to_numpy(), b_kwh[dfl_val], device=device)
        c_val = pd.Series(qv * da_kwh[dfl_val] + (y_kwh[dfl_val] - qv) * rt_kwh[dfl_val]).groupby(day_str[dfl_val]).sum()
        c_pt = pd.Series(b_kwh[dfl_val] * da_kwh[dfl_val] + (y_kwh[dfl_val] - b_kwh[dfl_val]) * rt_kwh[dfl_val]).groupby(day_str[dfl_val]).sum()
        val_records.append(dict(
            candidate=name, cvar_weight=cw, l2_reg=reg, surplus_pen=sp,
            val_cost_usd=float(c_val.sum()), point_val_cost_usd=float(c_pt.sum()),
            val_cvar95_usd=expected_shortfall(c_val),
            val_objective=float(c_val.mean() + 0.25 * expected_shortfall(c_val)),
        ))
    val_df = pd.DataFrame(val_records).sort_values("val_objective")
    best = val_df.iloc[0]

    test_mask = sub_idx.isin(test_pred_df.index)
    test_idx = sub_idx[test_mask]
    q_dfl = pd.Series(np.nan, index=test_idx)
    test_dates = pd.DatetimeIndex(sorted(sub_days[test_mask].unique()))
    for start_i in range(0, len(test_dates), 7):
        wk_days = test_dates[start_i:start_i + 7]
        wk_mask = test_mask & sub_days.isin(wk_days)
        wk_cutoff = wx.loc[sub_idx[wk_mask], "decision_utc"].min()
        tr_mask = (sub_idx + pd.Timedelta(hours=1)) <= wk_cutoff
        if not (sub_idx[tr_mask].max() + pd.Timedelta(hours=1)) <= wk_cutoff:
            raise AssertionError("Primary DFL training window crosses cutoff")
        mod, sc = fit_hedger_dfl(
            feat.loc[tr_mask].to_numpy(), b_kwh[tr_mask], y_kwh[tr_mask],
            da_kwh[tr_mask], rt_kwh[tr_mask], day_str[tr_mask],
            bound=0.15, cvar_weight=float(best.cvar_weight), l2_reg=float(best.l2_reg),
            surplus_pen=float(best.surplus_pen), device=device
        )
        qw, _ = predict_hedger(mod, sc, feat.loc[wk_mask].to_numpy(), b_kwh[wk_mask], device=device)
        q_dfl.loc[sub_idx[wk_mask]] = qw

    elapsed = time.perf_counter() - t0
    return score_primary_100(q_dfl, str(device), elapsed), val_df, q_dfl


def score_mfred_390(p22, device_label="cpu", elapsed=0.0):
    pub_2022 = pd.read_parquet(ROOT / "outputs/mfred/predictions.parquet")
    merged = pub_2022.copy()
    merged["dfl_weather"] = p22["dfl_weather"].reindex(pub_2022.index)
    days_22 = merged.index.tz_convert(mfred.TZ).tz_localize(None).normalize()
    cal_dates = pd.date_range("2022-01-01", "2022-12-31", freq="D")
    rng = np.random.default_rng(SEED)
    n = len(cal_dates)
    starts = rng.integers(n, size=(4000, (n + 6) // 7))
    draws = ((starts[:, :, None] + np.arange(7)) % n).reshape(4000, -1)[:, :n]
    mwh_day = (merged.actual_kwh.groupby(days_22).sum() / 1000.0).reindex(cal_dates, fill_value=0.0).to_numpy()

    pt_cost_day = ((merged.weather * merged.da_usd_mwh + (merged.actual_kwh - merged.weather) * merged.rt_usd_mwh) / 1000.0).groupby(days_22).sum().reindex(cal_dates, fill_value=0.0)
    hist_cost_day = ((merged.history * merged.da_usd_mwh + (merged.actual_kwh - merged.history) * merged.rt_usd_mwh) / 1000.0).groupby(days_22).sum().reindex(cal_dates, fill_value=0.0)

    rows = []
    for rname in ("history", "weather_ridge", "weather", "dfl_weather"):
        c_hr = (merged[rname] * merged.da_usd_mwh + (merged.actual_kwh - merged[rname]) * merged.rt_usd_mwh) / 1000.0
        c_dy = c_hr.groupby(days_22).sum().reindex(cal_dates, fill_value=0.0)
        sav_vs_hist = (hist_cost_day - c_dy).to_numpy()
        sav_vs_pt = (pt_cost_day - c_dy).to_numpy()
        res_h = sav_vs_hist[draws].sum(axis=1) / mwh_day[draws].sum(axis=1)
        res_p = sav_vs_pt[draws].sum(axis=1) / mwh_day[draws].sum(axis=1)
        present_days = c_dy[mwh_day > 0]
        rows.append(dict(
            study="mfred_390_manhattan_2022",
            rule=rname,
            hours=len(merged),
            cost_usd=float(c_dy.sum()),
            saving_vs_history_usd=float(sav_vs_hist.sum()),
            saving_vs_history_per_mwh=float(sav_vs_hist.sum() / mwh_day.sum()),
            saving_vs_history_ci_lo=float(np.quantile(res_h, 0.025)),
            saving_vs_history_ci_hi=float(np.quantile(res_h, 0.975)),
            saving_vs_weather_point_usd=float(sav_vs_pt.sum()),
            saving_vs_point_per_mwh=float(sav_vs_pt.sum() / mwh_day.sum()),
            saving_vs_point_ci_lo=float(np.quantile(res_p, 0.025)),
            saving_vs_point_ci_hi=float(np.quantile(res_p, 0.975)),
            daily_cvar95_usd=expected_shortfall(present_days),
            shortfall_mwh=float((merged.actual_kwh - merged[rname]).clip(lower=0).sum() / 1000.0),
            surplus_mwh=float((merged[rname] - merged.actual_kwh).clip(lower=0).sum() / 1000.0),
            device=device_label,
            seconds=elapsed,
        ))
    return pd.DataFrame(rows)


def run_mfred_390(device):
    t0 = time.perf_counter()
    panel, market = mfred.load()
    y = panel.actual_kwh
    designs = mfred.features(y, market, strict_cutoff=False)
    common = mfred.common_support(y, market, designs)

    selection_deadline = pd.Timestamp("2021-12-31 04:00", tz=mfred.TZ).tz_convert("UTC")
    tr_2020, val_2020, _ = mfred.masks(y, market, common, 2020)
    tr_2021, val_2021, _ = mfred.masks(y, market, common, 2021, evaluation_labels_due=selection_deadline)
    _, _, test_cut = mfred.masks(y, market, common, 2022)

    choices = json.loads((ROOT / "outputs/mfred/selection.json").read_text())["models"]
    base_pred = pd.Series(np.nan, index=y.index)
    base_pred.loc[val_2020] = mfred.fit_predict(designs["weather"], y, choices["weather"], tr_2020, val_2020)
    base_pred.loc[val_2021] = mfred.fit_predict(designs["weather"], y, choices["weather"], tr_2021, val_2021)
    pub_2022 = pd.read_parquet(ROOT / "outputs/mfred/predictions.parquet")
    base_pred.loc[pub_2022.index] = pub_2022["weather"]

    valid_base = base_pred.notna() & common
    sub_idx = y.index[valid_base]
    feat = build_spread_features(
        sub_idx,
        market.loc[sub_idx, "da_usd_mwh"].to_numpy(),
        market.loc[sub_idx, "rt_usd_mwh"].to_numpy(),
        market.loc[sub_idx, "forecast_temp_c"].to_numpy(),
        market.loc[sub_idx, "forecast_dewpoint_c"].to_numpy(),
        base_pred.loc[sub_idx].to_numpy(),
        market.loc[sub_idx, "decision_utc"],
    )

    local_yr = sub_idx.tz_convert(mfred.TZ).year
    fit_2020 = (local_yr == 2020) & ((sub_idx + pd.Timedelta(hours=1)) <= market.loc[sub_idx[local_yr == 2021], "decision_utc"].min())
    sel_2021 = (local_yr == 2021) & ((sub_idx + pd.Timedelta(hours=1)) <= selection_deadline)
    fit_2020_21 = (local_yr <= 2021) & ((sub_idx + pd.Timedelta(hours=1)) <= test_cut)
    eval_2022 = sub_idx.isin(pub_2022.index)

    da_kwh = market.loc[sub_idx, "da_usd_mwh"].to_numpy() / 1000.0
    rt_kwh = market.loc[sub_idx, "rt_usd_mwh"].to_numpy() / 1000.0
    y_kwh = y.loc[sub_idx].to_numpy()
    b_kwh = base_pred.loc[sub_idx].to_numpy()
    day_str = sub_idx.tz_convert(mfred.TZ).strftime("%Y-%m-%d").to_numpy()

    candidates = [
        ("dfl_cost_balanced", 0.25, 0.50, 0.02),
        ("dfl_cvar_focused", 1.00, 0.30, 0.01),
        ("dfl_conservative", 0.50, 2.00, 0.05),
    ]
    val_rows = []
    for name, cw, reg, sp in candidates:
        mod, sc = fit_hedger_dfl(
            feat.loc[fit_2020].to_numpy(), b_kwh[fit_2020], y_kwh[fit_2020],
            da_kwh[fit_2020], rt_kwh[fit_2020], day_str[fit_2020],
            bound=0.15, cvar_weight=cw, l2_reg=reg, surplus_pen=sp, device=device
        )
        qv, _ = predict_hedger(mod, sc, feat.loc[sel_2021].to_numpy(), b_kwh[sel_2021], device=device)
        c_val = pd.Series(qv * da_kwh[sel_2021] + (y_kwh[sel_2021] - qv) * rt_kwh[sel_2021]).groupby(day_str[sel_2021]).sum()
        c_pt = pd.Series(b_kwh[sel_2021] * da_kwh[sel_2021] + (y_kwh[sel_2021] - b_kwh[sel_2021]) * rt_kwh[sel_2021]).groupby(day_str[sel_2021]).sum()
        val_rows.append(dict(
            candidate=name, cvar_weight=cw, l2_reg=reg, surplus_pen=sp,
            val_cost_usd=float(c_val.sum()), point_val_cost_usd=float(c_pt.sum()),
            val_cvar95_usd=expected_shortfall(c_val),
            val_objective=float(c_val.mean() + 0.25 * expected_shortfall(c_val)),
        ))
    val_df = pd.DataFrame(val_rows).sort_values("val_objective")
    best = val_df.iloc[0]

    if not (sub_idx[fit_2020_21].max() + pd.Timedelta(hours=1)) <= test_cut:
        raise AssertionError("MFRED DFL training window crosses 2022 cutoff")
    mod_f, sc_f = fit_hedger_dfl(
        feat.loc[fit_2020_21].to_numpy(), b_kwh[fit_2020_21], y_kwh[fit_2020_21],
        da_kwh[fit_2020_21], rt_kwh[fit_2020_21], day_str[fit_2020_21],
        bound=0.15, cvar_weight=float(best.cvar_weight), l2_reg=float(best.l2_reg),
        surplus_pen=float(best.surplus_pen), device=device
    )
    q_2022, _ = predict_hedger(mod_f, sc_f, feat.loc[eval_2022].to_numpy(), b_kwh[eval_2022], device=device)
    elapsed = time.perf_counter() - t0

    p22 = pub_2022[["actual_kwh", "history", "weather"]].copy()
    p22["dfl_weather"] = q_2022
    return score_mfred_390(p22, str(device), elapsed), val_df, p22


def score_zone_j(plans_df, device_label="cpu", elapsed=0.0):
    pc = pd.read_parquet(ROOT / "outputs/purchase_contest/predictions.parquet")
    if "timestamp_utc" in pc:
        pc = pc.set_index("timestamp_utc")
    pc_complete = pc.loc[full_local_days(pc.index)].copy()

    val_scores = []
    daily_map = {}
    for name in ["dfl_zerosum_mod", "dfl_zerosum_strict", "point", "spread_60d"]:
        q_ser = plans_df[name].reindex(pc_complete.index)
        d_out = daily_outcomes(pc_complete, q_ser, pc_complete.da_usd_mwh, pc_complete.rt_usd_mwh)
        daily_map[name] = d_out
        valid = d_out.loc[d_out.index.year.isin([2018, 2019, 2020, 2021])]
        ann = valid.groupby(valid.index.year).sum()
        sav = ann.net_saving / ann.actual_mwh
        elig = name == "point" or (sav.gt(0).sum() >= 3 and sav.mean() > 0)
        val_scores.append(dict(
            rule=name, eligible=bool(elig), mean_annual_saving_per_mwh=float(sav.mean()),
            **{f"usd_mwh_{yr}": float(v) for yr, v in sav.items()},
        ))
    val_df = pd.DataFrame(val_scores).sort_values("mean_annual_saving_per_mwh", ascending=False).reset_index(drop=True)

    test_rows = []
    for name, d_out in daily_map.items():
        t_all = d_out.loc[d_out.index.year >= 2022]
        lo_all, hi_all = zone_interval(t_all.net_saving)
        test_rows.append(dict(
            year="2022_2026_pooled",
            rule=name,
            days=len(t_all),
            hours=int(t_all.hours.sum()),
            net_saving_usd=float(t_all.net_saving.sum()),
            friction_usd=float(t_all.transaction_cost.sum()),
            net_saving_usd_per_mwh=float(t_all.net_saving.sum() / t_all.actual_mwh.sum()),
            mean_daily_saving_ci_low=float(lo_all),
            mean_daily_saving_ci_high=float(hi_all),
            daily_incremental_worst5pct_usd=float((-t_all.net_saving).nlargest(int(np.ceil(0.05 * len(t_all)))).mean()),
            device=device_label,
            seconds=elapsed,
        ))
        for yr, d_yr in t_all.groupby(lambda x: x.year):
            lo, hi = zone_interval(d_yr.net_saving)
            test_rows.append(dict(
                year=str(yr),
                rule=name,
                days=len(d_yr),
                hours=int(d_yr.hours.sum()),
                net_saving_usd=float(d_yr.net_saving.sum()),
                friction_usd=float(d_yr.transaction_cost.sum()),
                net_saving_usd_per_mwh=float(d_yr.net_saving.sum() / d_yr.actual_mwh.sum()),
                mean_daily_saving_ci_low=float(lo),
                mean_daily_saving_ci_high=float(hi),
                daily_incremental_worst5pct_usd=float((-d_yr.net_saving).nlargest(int(np.ceil(0.05 * len(d_yr)))).mean()),
                device=device_label,
                seconds=elapsed,
            ))
    return pd.DataFrame(test_rows), val_df


def run_zone_j_zerosum(device):
    t0 = time.perf_counter()
    ctx = pd.read_parquet(ROOT / "data/forecast_upgrade/context.parquet")
    if "timestamp_utc" in ctx:
        ctx = ctx.set_index("timestamp_utc")
    pc = pd.read_parquet(ROOT / "outputs/purchase_contest/predictions.parquet")
    if "timestamp_utc" in pc:
        pc = pc.set_index("timestamp_utc")

    local_all = ctx.index.tz_convert(TZ)
    sub_all = ctx.loc[local_all.year >= 2015].copy()
    days_all = sub_all.index.tz_convert(TZ).tz_localize(None).normalize()
    hrs_all = sub_all.index.tz_convert(TZ).hour
    base_proxy = hour_history(sub_all.zone_load_mw, days_all, hrs_all, 28, delay=2).bfill()
    base_proxy.loc[pc.index] = pc["combined"]

    feat_all = build_spread_features(
        sub_all.index,
        sub_all.da_usd_mwh.to_numpy(),
        sub_all.rt_usd_mwh.to_numpy(),
        sub_all.forecast_temp_c.fillna(15.0).to_numpy(),
        sub_all.forecast_dewpoint_c.fillna(8.0).to_numpy(),
        base_proxy.to_numpy(),
        sub_all.decision_utc,
    )

    complete_mask = full_local_days(sub_all.index)
    sub_c = sub_all.loc[complete_mask]
    feat_c = feat_all.loc[complete_mask]
    base_c = base_proxy.loc[complete_mask]
    days_c = sub_c.index.tz_convert(TZ).tz_localize(None).normalize()

    # Float64 keeps the pooled multi-million-dollar ledger reproducible across devices.
    def train_zerosum(train_mask, reg_weight=2.0, cvar_weight=0.2, epochs=45):
        torch.manual_seed(SEED)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(SEED)
        x_tr = feat_c.loc[train_mask].to_numpy()
        scaler = StandardScaler().fit(x_tr)
        xt = torch.tensor(scaler.transform(x_tr).clip(-8, 8), dtype=torch.float64, device=device)
        bt = torch.tensor(base_c.loc[train_mask].to_numpy(), dtype=torch.float64, device=device)
        dat = torch.tensor(sub_c.loc[train_mask, "da_usd_mwh"].to_numpy(), dtype=torch.float64, device=device)
        rtt = torch.tensor(sub_c.loc[train_mask, "rt_usd_mwh"].to_numpy(), dtype=torch.float64, device=device)
        d_codes = pd.Categorical(days_c[train_mask]).codes
        _, counts = np.unique(d_codes, return_counts=True)
        starts = np.concatenate([[0], np.cumsum(counts[:-1])])
        groups = {}
        for st, ln in zip(starts, counts):
            groups.setdefault(int(ln), []).append(slice(int(st), int(st + ln)))
        packed = {ln: torch.tensor(np.stack([np.arange(s.start, s.stop) for s in sls]), dtype=torch.long, device=device)
                  for ln, sls in groups.items()}

        model = ZeroSumAllocatorNet(x_tr.shape[1], cap=ZONE_CAP, hidden=32).to(device=device, dtype=torch.float64)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-3)
        softplus = nn.Softplus(beta=5.0)
        for _ in range(epochs):
            raw = model.net(xt).squeeze(-1)
            u = model.cap * torch.tanh(raw)
            day_losses = []
            for idx_mat in packed.values():
                b_g = bt[idx_mat]
                u_g = u[idx_mat]
                da_g = dat[idx_mat]
                rt_g = rtt[idx_mat]
                delta = b_g * u_g
                cap_g = model.cap * b_g
                for _ in range(4):
                    delta = delta - b_g * (delta.sum(dim=1, keepdim=True) / b_g.sum(dim=1, keepdim=True).clamp(min=1e-6))
                    delta = torch.clamp(delta, -cap_g, cap_g)
                delta = delta - b_g * (delta.sum(dim=1, keepdim=True) / b_g.sum(dim=1, keepdim=True).clamp(min=1e-6))
                moved = delta.abs().sum(dim=1) * 0.5
                net_extra_cost = ((delta * (da_g - rt_g)).sum(dim=1) + ZONE_FRICTION * moved) / 10000.0
                day_losses.append(net_extra_cost)
            all_day_extra = torch.cat(day_losses, dim=0)
            cvar_term = model.tau + softplus(all_day_extra - model.tau).mean() / 0.05
            loss = all_day_extra.mean() + cvar_weight * cvar_term + reg_weight * (u ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        return model, scaler

    def infer_zerosum(model, scaler, eval_mask):
        x_ev = feat_c.loc[eval_mask].to_numpy()
        b_ev = base_c.loc[eval_mask]
        d_ev = days_c[eval_mask]
        with torch.inference_mode():
            xe = torch.tensor(scaler.transform(x_ev).clip(-8, 8), dtype=torch.float64, device=device)
            raw = model.net(xe).squeeze(-1).cpu().numpy()
        u = ZONE_CAP * np.tanh(raw)
        out_delta = np.zeros(len(b_ev), dtype=float)
        b_np = b_ev.to_numpy()
        for _, idx_grp in pd.Series(np.arange(len(b_ev)), index=d_ev).groupby(level=0):
            ix = idx_grp.to_numpy()
            bg = b_np[ix]
            dl = bg * u[ix]
            cg = ZONE_CAP * bg
            for _ in range(6):
                dl = dl - bg * (dl.sum() / max(bg.sum(), 1e-6))
                dl = np.clip(dl, -cg, cg)
            dl = dl - bg * (dl.sum() / max(bg.sum(), 1e-6))
            out_delta[ix] = dl
        if not np.all(np.abs(out_delta) <= ZONE_CAP * b_np + 1e-6):
            raise AssertionError("Hourly +/-5% cap violated")
        return pd.Series(b_np + out_delta, index=b_ev.index)

    pc_complete = pc.loc[full_local_days(pc.index)].copy()
    ends = sub_c.index + pd.Timedelta(hours=1)
    yr_c = sub_c.index.tz_convert(TZ).year

    dfl_configs = [
        ("dfl_zerosum_mod", 1.5, 0.15),
        ("dfl_zerosum_strict", 5.0, 0.25),
    ]
    plans = {name: pd.Series(np.nan, index=pc_complete.index) for name, _, _ in dfl_configs}
    for y in [2018, 2019, 2020, 2021, 2022]:
        cutoff = cutoff_for_date(pd.Timestamp(f"{y}-01-01").date())
        tr_m = (ends <= cutoff) & sub_c.da_usd_mwh.notna() & sub_c.rt_usd_mwh.notna()
        ev_m = sub_c.index.isin(pc_complete.index) & (yr_c == y if y < 2022 else yr_c >= 2022)
        if not ends[tr_m].max() <= sub_c.loc[ev_m, "decision_utc"].min():
            raise AssertionError("Zone J DFL training window crosses cutoff")
        for name, rw, cw in dfl_configs:
            mod, sc = train_zerosum(tr_m, reg_weight=rw, cvar_weight=cw)
            q_pred = infer_zerosum(mod, sc, ev_m)
            plans[name].loc[q_pred.index] = q_pred

    elapsed = time.perf_counter() - t0
    plans["point"] = pc_complete["combined"]
    plans["spread_60d"] = pc_complete["selected_purchase_mwh"]
    plans_df = pd.DataFrame(plans, index=pc_complete.index)
    test_df, val_df = score_zone_j(plans_df, str(device), elapsed)
    return test_df, val_df, plans_df


def check(out_dir):
    p100_q = pd.read_parquet(out_dir / "primary100_purchases.parquet")["dfl_purchase_kwh"]
    test_pred_df = pd.read_parquet(ROOT / "outputs/forecast/predictions.parquet").set_index("timestamp_utc")
    rel_100 = (p100_q - test_pred_df.weather_kwh).abs() / test_pred_df.weather_kwh.clip(lower=1e-9)
    assert float(rel_100.max()) <= 0.15 + 1e-5, "Primary 100 DFL purchase exceeded +-15% bound"
    re_100 = score_primary_100(p100_q)
    saved_100 = pd.read_csv(out_dir / "primary100_summary.csv")
    pd.testing.assert_frame_equal(
        re_100.drop(columns=["device", "seconds"]),
        saved_100.drop(columns=["device", "seconds"]),
        check_exact=False, rtol=1e-7, atol=1e-6,
    )

    mf_p = pd.read_parquet(out_dir / "mfred_purchases.parquet")
    rel_mf = (mf_p.dfl_weather - mf_p.weather).abs() / mf_p.weather.clip(lower=1e-9)
    assert float(rel_mf.max()) <= 0.15 + 1e-5, "MFRED DFL purchase exceeded +-15% bound"
    re_mf = score_mfred_390(mf_p)
    saved_mf = pd.read_csv(out_dir / "mfred_summary.csv")
    pd.testing.assert_frame_equal(
        re_mf.drop(columns=["device", "seconds"]),
        saved_mf.drop(columns=["device", "seconds"]),
        check_exact=False, rtol=1e-7, atol=1e-6,
    )

    zj_p = pd.read_parquet(out_dir / "zonej_purchases.parquet")
    days_zj = zj_p.index.tz_convert(TZ).tz_localize(None).normalize()
    for col in ("dfl_zerosum_mod", "dfl_zerosum_strict"):
        delta = zj_p[col] - zj_p["point"]
        assert float((delta.abs() - ZONE_CAP * zj_p["point"]).max()) <= 1e-4, f"{col} exceeded +-5% cap"
        day_sum = delta.groupby(days_zj).sum().abs().max()
        assert float(day_sum) <= 1e-3, f"{col} violated daily energy neutrality: {day_sum}"
    re_zj, re_zj_val = score_zone_j(zj_p)
    saved_zj = pd.read_csv(out_dir / "zonej_summary.csv")
    saved_zj_val = pd.read_csv(out_dir / "zonej_validation.csv")
    pd.testing.assert_frame_equal(
        re_zj.drop(columns=["device", "seconds"]),
        saved_zj.drop(columns=["device", "seconds"]),
        check_exact=False, rtol=1e-7, atol=1e-5,
    )
    pd.testing.assert_frame_equal(re_zj_val, saved_zj_val, check_exact=False, rtol=1e-7, atol=1e-6)
    z26 = saved_zj.query("year == '2026' and rule == 'dfl_zerosum_mod'").iloc[0]
    print(f"Verified DFL procurement across 3 markets (2026 Zone J net saving: ${z26.net_saving_usd:,.2f}, 95% CI [${z26.mean_daily_saving_ci_low:,.2f}, ${z26.mean_daily_saving_ci_high:,.2f}]/day).")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/dfl")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.check:
        check(args.output)
        return

    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(2)
    dev = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=2):
        p100_res, p100_val, p100_q = run_primary_100(dev)
        p100_res.to_csv(args.output / "primary100_summary.csv", index=False)
        p100_val.to_csv(args.output / "primary100_validation.csv", index=False)
        p100_q.to_frame("dfl_purchase_kwh").to_parquet(args.output / "primary100_purchases.parquet", compression="zstd")

        mf_res, mf_val, mf_p = run_mfred_390(dev)
        mf_res.to_csv(args.output / "mfred_summary.csv", index=False)
        mf_val.to_csv(args.output / "mfred_validation.csv", index=False)
        mf_p.to_parquet(args.output / "mfred_purchases.parquet", compression="zstd")

        zj_res, zj_val, zj_p = run_zone_j_zerosum(dev)
        zj_res.to_csv(args.output / "zonej_summary.csv", index=False)
        zj_val.to_csv(args.output / "zonej_validation.csv", index=False)
        zj_p.to_parquet(args.output / "zonej_purchases.parquet", compression="zstd")
    check(args.output)


if __name__ == "__main__":
    main()
