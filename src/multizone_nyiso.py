"""Forward validation of day-ahead Zone J hedges, using the 04:00 New York purchase clock."""

import argparse
import os
from dataclasses import dataclass, replace
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr, ndtri
from torch import nn
from torch.nn import functional as F

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from src.multizone_archive import PANEL, ROOT, SLUGS, ZONES
from src.purchase_contest import CAP, FRICTION, daily_outcomes, interval
from src.quanto_decomposition import check_decomposition, write_decomposition
from src.weather_forecast import TZ, cutoff_for_date

SEEDS = (6893, 6894, 6895)
MODELS = (
    "single_zone_gaussian",
    "single_zone_johnsons_su",
    "stgat_gaussian",
    "stgat_johnsons_su_quanto_aci",
)
RISK_GRID = (0.25, 1.0, 4.0)
TARGET_ALPHA = 0.2
HISTORY = 168
ZONE_J = ZONES.index("N.Y.C.")
DFL_MODEL = "stgat_dfl_johnsons_su_cvar"
PARAMETERS = ["location", "scale", "skew", "tail", "load_bias", "load_sd", "rho"]
INTERFACES = [
    (0, 1),
    (1, 2),
    (2, 3),
    (2, 4),
    (3, 4),
    (4, 5),
    (4, 6),
    (5, 6),
    (6, 7),
    (7, 8),
    (8, 9),
    (8, 10),
    (9, 10),
]
HOUR = pd.Timedelta(hours=1)


def wall_clock(index, days_back, hour):
    date = index.tz_convert(TZ).tz_localize(None).normalize() - pd.Timedelta(
        days=days_back
    )
    return (date + hour * HOUR).tz_localize(TZ).tz_convert("UTC")


def before_cutoff(feature, available, cutoff):
    available = pd.DatetimeIndex(available)
    invalid = available.isna() | ~(available < cutoff)
    if invalid.any():
        i = np.flatnonzero(invalid)[0]
        raise ValueError(
            f"{feature} available {available[i]} crosses strict cutoff {cutoff[i]}"
        )


def previous_civil_day(index):
    # The previous civil-day DA market includes 23 or 25 delivery hours at DST.
    # Use the corresponding wall hour; for an absent spring hour the 03:00 slot
    # belongs to the same posted curve. Prefer standard time for an ambiguous slot.
    wall = index.tz_convert(TZ).tz_localize(None) - pd.Timedelta(days=1)
    return wall.tz_localize(
        TZ, ambiguous=False, nonexistent="shift_forward"
    ).tz_convert("UTC")


def market_features(panel, idx, cutoff):
    da_source = previous_civil_day(idx)
    da_available = wall_clock(da_source, 1, 11)
    rt_source = idx - 48 * HOUR
    before_cutoff("DA LMP and DA MCC", da_available, cutoff)
    before_cutoff("RT LMP, spread and RT MCC", rt_source + HOUR, cutoff)
    da_rows = panel.reindex(da_source)
    rt_rows = panel.reindex(rt_source)
    # Month-end ZIPs may hold corrected versions. A scheduled market release
    # alone cannot establish that a revised price was visible at the cutoff.
    da_release = pd.DatetimeIndex(da_rows.da_file_available_utc)
    rt_release = pd.DatetimeIndex(rt_rows.rt_file_available_utc)
    spread_release = pd.DatetimeIndex(
        rt_rows[["da_file_available_utc", "rt_file_available_utc"]].max(axis=1)
    )
    market = []
    for family, rows, release in (
        ("da", da_rows, da_release),
        ("da_mcc", da_rows, da_release),
        ("sp", rt_rows, spread_release),
        ("rt_mcc", rt_rows, rt_release),
    ):
        eligible = release.notna() & (release < cutoff)
        before_cutoff(family + " archive vintage", release[eligible], cutoff[eligible])
        values = rows[[family + "_" + z for z in SLUGS]].to_numpy().copy()
        values[~eligible, :] = np.nan
        # Fixed, sign-preserving transform. Missing published hours are marked
        # explicitly. No imputation from future hours or deleted-row shifting.
        market.append(np.arcsinh(np.nan_to_num(values) / 20.0))
        if family in ("da", "sp"):
            market.append(np.isfinite(values).astype(float))
    return np.stack(market, axis=-1)


@dataclass
class Inputs:
    market: np.ndarray
    shared: np.ndarray
    ledger: pd.DataFrame
    cutoff: pd.DatetimeIndex


def load_inputs():
    panel = pd.read_parquet(PANEL).set_index("timestamp_utc").sort_index()
    idx = panel.index
    if not np.all(np.diff(idx.as_unit("ns").asi8) == HOUR.value):
        raise ValueError("Market features require the uninterrupted physical-hour grid")
    cutoff = wall_clock(idx, 1, 4)
    local = idx.tz_convert(TZ)
    ctx = pd.read_parquet(ROOT / "data/forecast_upgrade/context.parquet").loc[idx]
    op = pd.read_parquet(ROOT / "data/forecast_upgrade/operator.parquet").loc[idx]
    pc = pd.read_parquet(ROOT / "outputs/purchase_contest/predictions.parquet").reindex(
        idx
    )
    if not np.array_equal(pd.DatetimeIndex(ctx.decision_utc), cutoff):
        raise ValueError("Archived weather cutoff differs from 04:00 D-1")
    before_cutoff("forecast_temp_c/dewpoint", ctx.cycle_utc + 6 * HOUR, cutoff)
    before_cutoff("operator load forecast", op.operator_available_utc, cutoff)
    # Calendar variables are known before all market opens. Every historical row
    # is checked against its own cutoff; these cutoffs are non-decreasing across
    # the entire convolutional window, including both DST transitions.
    if not cutoff.is_monotonic_increasing:
        raise ValueError("Non-monotone sequence of market cutoffs")
    market = market_features(panel, idx, cutoff)
    shared = np.column_stack(
        [
            ctx.forecast_temp_c / 20,
            ctx.forecast_dewpoint_c / 20,
            op.operator_mw / 6000 - 1,
            np.sin(2 * np.pi * local.hour / 24),
            np.cos(2 * np.pi * local.hour / 24),
            local.weekday >= 5,
        ]
    )
    # A single as-issued P-7 forecast anchors every fold, including the pre-2018
    # fitting history. The blend selected using 2018-21 data is an archived
    # comparator only and never enters a learned feature, label, or hedge.
    ledger = ctx[["zone_load_mw", "da_usd_mwh", "rt_usd_mwh"]].copy()
    ledger["operator_mw"] = op.operator_mw
    ledger["combined"] = op.operator_mw  # base schedule expected by daily_outcomes
    ledger["archived_combined"] = pc.combined
    ledger["selected_purchase_mwh"] = pc.selected_purchase_mwh
    if not np.isfinite(ledger.iloc[:, :5]).all().all() or not np.isfinite(shared).all():
        raise ValueError("Missing zonal target or decision input")
    ledger["spread_label_available_utc"] = panel.spread_label_available_utc
    ledger["load_file_available_utc"] = panel.load_file_available_utc
    return Inputs(market, shared, ledger, cutoff)


class JohnsonsSUSTGAT(nn.Module):
    """Seven contiguous hourly taps followed by 24 dilation-seven taps cover 168 hours."""

    def __init__(self, n_features, n_shared, model, hidden=8):
        super().__init__()
        self.spatial = model.startswith("stgat")
        self.heavy = "johnsons" in model
        self.joint = model in (MODELS[-1], DFL_MODEL)
        self.heads = 4 if model == DFL_MODEL else 1
        self.hourly = nn.Conv1d(n_features, hidden, kernel_size=7)
        self.weekly = nn.Conv1d(hidden, hidden, kernel_size=24, dilation=7)
        if self.spatial:
            adjacency = torch.eye(len(ZONES), dtype=torch.bool)
            for i, j in INTERFACES:
                adjacency[i, j] = adjacency[j, i] = True
            self.register_buffer("adjacency", adjacency)
            self.qkv = nn.Linear(hidden, 3 * hidden)
        context = hidden * (2 if self.spatial else 1) + n_shared
        self.head = nn.Sequential(
            nn.Linear(context, 16),
            nn.SiLU(),
            nn.Linear(16, (4 if self.heavy else 2) + (3 if self.joint else 0)),
        )

    def forward(self, market, shared):
        # One contiguous UTC block, including 167 warm-up hours. Valid
        # convolutions emit only right-edge outputs and cannot see the future.
        if not self.spatial:
            market = market[:, ZONE_J : ZONE_J + 1]
        h = F.silu(self.hourly(market.permute(1, 2, 0).contiguous()))
        h = F.silu(self.weekly(h)).permute(2, 0, 1)
        if self.spatial:
            q, k, v = self.qkv(h).chunk(3, dim=-1)
            if self.heads > 1:

                def split_heads(values):
                    return values.reshape(*values.shape[:2], self.heads, -1).transpose(
                        1, 2
                    )

                q, k, v = map(split_heads, (q, k, v))
            logits = (q @ k.transpose(-1, -2)) / np.sqrt(q.shape[-1])
            attention = logits.masked_fill(~self.adjacency, -torch.inf).softmax(-1)
            update = attention @ v
            if self.heads > 1:
                update = update.transpose(1, 2).reshape_as(h)
            h = h + update
            context = torch.cat([h[:, ZONE_J], h.mean(1), shared], dim=-1)
        else:
            context = torch.cat([h[:, 0], shared], dim=-1)
        p = self.head(context)
        xi, scale = 15 * p[:, 0], 1 + 20 * F.softplus(p[:, 1])
        gamma, delta = torch.zeros_like(xi), torch.ones_like(xi)
        bias, sigma, rho = (
            torch.zeros_like(xi),
            torch.ones_like(xi),
            torch.zeros_like(xi),
        )
        if self.heavy:
            gamma, delta = 2 * torch.tanh(p[:, 2]), 0.8 + F.softplus(p[:, 3])
        if self.joint:
            bias = 0.1 * p[:, 4]
            sigma = 0.003 + 0.08 * F.softplus(p[:, 5])
            rho = 0.95 * torch.tanh(p[:, 6])
        return torch.stack([xi, scale, gamma, delta, bias, sigma, rho], -1)


def training_loss(parameters, y, error, model):
    xi, scale, gamma, delta, bias, sigma, rho = parameters.T
    residual = (y - xi) / scale
    log_scale = scale.log()
    if model.heavy:
        z = gamma + delta * torch.asinh(residual)
        log_scale = log_scale - delta.log() + 0.5 * torch.log1p(residual.square())
    else:
        z = residual
    loss = log_scale + 0.5 * z.square()
    if model.joint:
        # Gaussian copula: E[load error | latent price z] = bias + sigma*rho*z.
        cond_sd = sigma * torch.sqrt(1 - rho.square())
        loss = (
            loss
            + cond_sd.log()
            + 0.5 * ((error - bias - sigma * rho * z) / cond_sd).square()
        )
    return loss.mean()


def fit_fold(data, tensors, model_name, seed, year, smoke):
    market, shared, spread, load_error = tensors
    idx = data.ledger.index
    start = np.flatnonzero(idx.tz_convert(TZ).year == year)[0]
    # Reserve a separate calibration block. Training labels must have ended
    # strictly before its first purchase cutoff.
    cal_start = start - 56 * 24
    fit_end = idx.searchsorted(data.cutoff[cal_start] - HOUR, side="left")
    fit_start = max(HISTORY + 48, fit_end - (364 if not smoke else 28) * 24)
    fit_cut = data.cutoff[cal_start]
    before_cutoff(
        "model fit labels",
        idx[fit_start:fit_end] + HOUR,
        pd.DatetimeIndex([fit_cut] * (fit_end - fit_start)),
    )
    eval_end = (
        len(idx)
        if year == 2022
        else idx.searchsorted(pd.Timestamp(f"{year + 1}-01-01", tz=TZ))
    )
    if smoke:
        eval_end = min(eval_end, start + 7 * 24)
    torch.manual_seed(seed)
    model = (
        JohnsonsSUSTGAT(market.shape[-1], shared.shape[-1], model_name)
        .double()
        .to(market.device)
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.001)
    rng = np.random.default_rng(seed)
    available = data.ledger.spread_label_available_utc < fit_cut
    if model.joint:
        available &= data.ledger.load_file_available_utc < fit_cut
    label_mask = torch.as_tensor(available.to_numpy(), device=market.device)
    model.train()
    block = 336
    for _ in range(1 if smoke else 5):
        for a in rng.permutation(np.arange(fit_start, fit_end, block)):
            b = min(a + block, fit_end)
            pred = model(market[a - HISTORY + 1 : b], shared[a:b])
            valid = label_mask[a:b]
            if not available.iloc[a:b].any():
                continue
            loss = training_loss(
                pred[valid], spread[a:b][valid], load_error[a:b][valid], model
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
    model.eval()
    parts = []
    with torch.inference_mode():
        for a in range(cal_start, eval_end, 672):
            b = min(a + 672, eval_end)
            parts.append(model(market[a - HISTORY + 1 : b], shared[a:b]).cpu().numpy())
    return pd.DataFrame(
        np.vstack(parts), index=idx[cal_start:eval_end], columns=PARAMETERS
    )


def price_scores(y, parameters, heavy):
    xi, scale, gamma, delta = parameters[PARAMETERS[:4]].to_numpy().T
    v = (y - xi) / scale
    z = gamma + delta * np.arcsinh(v) if heavy else v
    nll = np.log(scale) + 0.5 * (np.log(2 * np.pi) + z * z)
    if heavy:
        nll += 0.5 * np.log1p(v * v) - np.log(delta)
    return z, nll


def day_groups(index):
    dates = index.tz_convert(TZ).tz_localize(None).normalize().as_unit("ns").asi8
    starts = np.r_[0, np.flatnonzero(np.diff(dates)) + 1]
    counts = np.diff(np.r_[starts, len(index)])
    return starts, np.repeat(np.arange(len(starts)), counts)


def online_radius(index, z, cutoff, adaptive, available):
    default_radius = ndtri(1 - TARGET_ALPHA / 2)
    radius = np.full(len(z), default_radius)
    if not adaptive:
        return radius
    ends = index + HOUR
    release = pd.DatetimeIndex(available)
    if release.isna().any() or (release < ends).any():
        raise ValueError("A spread outcome lacks an eligible settled vintage")
    order = np.argsort(release.as_unit("ns").asi8, kind="stable")
    ordered_release = release[order]
    starts, _ = day_groups(index)
    absolute = np.abs(z)
    alpha, consumed = TARGET_ALPHA, 0
    for a, b in zip(starts, np.r_[starts[1:], len(z)]):
        # Delayed feedback: a score or a miss at equality cannot change today's
        # interval. The whole day's intervals are fixed at a common D-1 cutoff.
        past = ends.searchsorted(cutoff[a], side="left")
        seen = ordered_release.searchsorted(cutoff[a], side="left")
        if seen > consumed:
            new = order[consumed:seen]
            misses = (absolute[new] > radius[new]).mean()
            alpha = np.clip(alpha + 0.02 * (TARGET_ALPHA - misses), 0.02, 0.75)
            consumed = seen
        window = slice(max(0, past - 56 * 24), past)
        history = absolute[window][release[window] < cutoff[a]]
        if len(history) >= 24:
            k = min(
                len(history) - 1, int(np.ceil((len(history) + 1) * (1 - alpha))) - 1
            )
            radius[a:b] = np.partition(history, k)[k]
    return radius


def sizing(p, base, operator, radius, model_name, risk):
    """Minimize mean plus risk/2 times variance of C=S*(L-x) per baseline MWh.

    The unconstrained optimum adds E[S]/(risk Var(S)) to Cov(S,SL)/Var(S).
    L=(E-base)/base. Evaluate the covariance analytically under the fitted
    Gaussian copula; a predictable scale adjustment carries ACI into sizing.
    """
    xi, lam, gamma, delta, bias, sd, rho = p[PARAMETERS].to_numpy().T
    joint = model_name == MODELS[-1]
    heavy = "johnsons" in model_name
    if heavy:
        a, b = -gamma / delta, 1 / delta
        m = np.exp(0.5 * b * b) * np.sinh(a)  # E[sinh(a+bZ)] for standard-normal Z
        mean = xi + lam * m
        if joint:
            inflation = np.clip(radius / ndtri(1 - TARGET_ALPHA / 2), 0.25, 4)
            xi, lam = mean + inflation * (xi - mean), inflation * lam
        variance = lam**2 * ((np.exp(2 * b * b) * np.cosh(2 * a) - 1) / 2 - m * m)
    else:
        mean, variance = xi, lam * lam
    # Price-only arms set unhedged load risk to zero by design.
    risk_hedge = np.zeros(len(mean))
    if joint:
        # E[S Z], E[S² Z]; Z drives the spread and the conditional load mean.
        esz = lam * b * np.exp(0.5 * b * b) * np.cosh(a)
        es2z = 2 * xi * esz + lam**2 * b * np.exp(2 * b * b) * np.sinh(2 * a)
        frac = operator / base
        mean_l = frac * (1 + bias) - 1
        cov_s_sl = mean_l * variance + frac * sd * rho * (es2z - mean * esz)
        risk_hedge = cov_s_sl / variance
    # Each shifted MWh pays half the move fee at each end of the transfer.
    direction = (
        np.sign(mean) * np.maximum(np.abs(mean) - FRICTION / 2, 0) / (risk * variance)
    )
    return risk_hedge + direction


def project_daily(index, base, fraction, cap=CAP):
    starts, groups = day_groups(index)
    # Weighted box projection with a Lagrange multiplier for each civil day.
    lo = np.minimum.reduceat(fraction, starts) - cap
    hi = np.maximum.reduceat(fraction, starts) + cap
    for _ in range(50):
        mid = (lo + hi) / 2
        change = base * np.clip(fraction - mid[groups], -cap, cap)
        positive = np.add.reduceat(change, starts) > 0
        lo, hi = np.where(positive, mid, lo), np.where(positive, hi, mid)
    return base + base * np.clip(fraction - (0.5 * (lo + hi))[groups], -cap, cap)


def evaluate(data, params, model, year, risks):
    index = params.index
    ledger = data.ledger.loc[index]
    spread = (ledger.rt_usd_mwh - ledger.da_usd_mwh).to_numpy()
    heavy = "johnsons" in model
    z, nll = price_scores(spread, params, heavy)
    cutoffs = data.cutoff[data.ledger.index.get_indexer(index)]
    radius = online_radius(
        index, z, cutoffs, model == MODELS[-1], ledger.spread_label_available_utc
    )
    test = index.tz_convert(TZ).year >= year
    if year < 2022:
        # Exclude feedback unavailable when the following year's purchasing begins.
        last_cutoff = cutoff_for_date(pd.Timestamp(f"{year + 1}-01-01").date())
        last_day = wall_clock(index, -1, 0)
        releases = ledger[
            ["spread_label_available_utc", "load_file_available_utc"]
        ].max(axis=1)
        day_release = releases.groupby(last_day).transform("max")
        test &= (last_day < last_cutoff) & (day_release < last_cutoff).to_numpy()
    index, p = index[test], params[test]
    ledger = ledger.loc[index]
    nll, z, radius, spread = (x[test] for x in (nll, z, radius, spread))
    base, operator = ledger.combined.to_numpy(), ledger.operator_mw.to_numpy()
    xi, lam, gamma, delta = p[PARAMETERS[:4]].to_numpy().T
    if heavy:
        upper = xi + lam * np.sinh((radius - gamma) / delta)
        lower = xi + lam * np.sinh((-radius - gamma) / delta)
        spike = ndtr(-(gamma + delta * np.arcsinh((100 - xi) / lam)))
    else:
        upper, lower = xi + lam * radius, xi - lam * radius
        spike = ndtr(-(100 - xi) / lam)
    width = upper - lower
    outputs = []
    forecasts = pd.DataFrame(
        {
            "purchase_cutoff_utc": cutoffs[test],
            "point_purchase_mwh": base,
            "spike_prob_gt100": spike,
            "spread_interval_low_usd_mwh": lower,
            "spread_interval_high_usd_mwh": upper,
        },
        index=index,
    )
    starts, _ = day_groups(index)
    for risk in risks:
        fraction = sizing(p, base, operator, radius, model, risk)
        purchase = project_daily(index, base, fraction)
        delta_mwh = purchase - base
        if (
            np.max(np.abs(np.add.reduceat(delta_mwh, starts))) > 1e-6
            or (np.abs(delta_mwh) > CAP * base + 1e-7).any()
        ):
            raise ValueError("Issued purchase violates the hourly cap or daily balance")
        saving = (delta_mwh * spread - FRICTION * np.abs(delta_mwh) / 2).sum()
        outputs.append(
            dict(
                model=model,
                risk_aversion=risk,
                days=len(starts),
                hours=len(index),
                net_saving_usd_per_mwh=saving / ledger.zone_load_mw.sum(),
                coverage=float((np.abs(z) <= radius).mean()),
                spread_nll=nll.mean(),
                mean_interval_width_usd_mwh=width.mean(),
            )
        )
        forecasts[risk] = purchase
    return outputs, forecasts


def summarize_settlement(data, predictions):
    sub = data.ledger.loc[predictions.index]
    ref = pd.read_parquet(ROOT / "outputs/dfl/zonej_purchases.parquet").loc[sub.index]
    rules = dict(
        point=sub.combined,
        spread_60d=sub.selected_purchase_mwh,
        single_zone_dfl=ref.dfl_zerosum_mod,
        multizone_stgat_johnsons_su=predictions.multizone_stgat_mwh,
    )
    rows = []
    for rule, purchase in rules.items():
        if purchase.isna().any():
            raise ValueError(f"Incomplete {rule} settlement")
        archived = rule in ("single_zone_dfl", "spread_60d")
        baseline = "archived_combined" if archived else "as_issued_p7"
        scoring = sub.assign(combined=sub.archived_combined) if archived else sub
        daily = daily_outcomes(scoring, purchase, sub.da_usd_mwh, sub.rt_usd_mwh)
        for period, group in [
            ("2022_2026_pooled", daily),
            *daily.groupby(daily.index.year),
        ]:
            lo, hi = interval(group.net_saving)
            rows.append(
                dict(
                    period=str(period),
                    rule=rule,
                    reference_purchase=baseline,
                    days=len(group),
                    net_saving_usd=group.net_saving.sum(),
                    net_saving_usd_per_mwh=group.net_saving.sum()
                    / group.actual_mwh.sum(),
                    friction_usd=group.transaction_cost.sum(),
                    daily_ci95_low=lo,
                    daily_ci95_high=hi,
                )
            )
    return pd.DataFrame(rows)


def score_experiment(data, parameters, smoke=False):
    validation, ablation, nll = [], [], []
    folds = (2018, 2022) if smoke else tuple(range(2018, 2023))
    seeds = SEEDS[:1] if smoke else SEEDS
    expected = {
        (y, model, seed)
        for y in folds
        for model in MODELS
        for seed in (seeds if y == 2022 else seeds[:1])
    }
    grouping = parameters.groupby(["fold", "model", "seed"], sort=True, observed=True)
    if set(grouping.groups) != expected:
        raise ValueError("Missing or extra validation, ablation, or seed groups")
    for year in folds:
        for model in MODELS:
            if year == 2022:
                valid = pd.DataFrame(validation)
                scores = (
                    valid[valid.model == model]
                    .groupby("risk_aversion")
                    .net_saving_usd_per_mwh.mean()
                )
                risks = [scores.idxmax()]
            else:
                risks = RISK_GRID
            for seed in seeds if year == 2022 else seeds[:1]:
                group = grouping.get_group((year, model, seed))
                start = np.flatnonzero(data.ledger.index.tz_convert(TZ).year == year)[0]
                end = (
                    len(data.ledger)
                    if year == 2022
                    else data.ledger.index.searchsorted(
                        pd.Timestamp(f"{year + 1}-01-01", tz=TZ)
                    )
                )
                if smoke:
                    end = min(end, start + 7 * 24)
                if not group.index.equals(data.ledger.index[start - 56 * 24 : end]):
                    raise ValueError("Missing, unordered, or extra hourly forecasts")
                rows, forecast = evaluate(data, group, model, year, risks)
                for row in rows:
                    row.update(fold_year=year, seed=seed)
                (ablation if year == 2022 else validation).extend(rows)
                if model == MODELS[-1] and seed == SEEDS[0]:
                    nll.append(
                        dict(
                            fold_year=year,
                            eval_hours=rows[0]["hours"],
                            johnsons_su_nll=rows[0]["spread_nll"],
                        )
                    )
                    if year == 2022:
                        final = forecast.rename(
                            columns={risks[0]: "multizone_stgat_mwh"}
                        )
    return {
        "validation.csv": pd.DataFrame(validation),
        "ablation.csv": pd.DataFrame(ablation),
        "johnsons_su_distributional_nll.csv": pd.DataFrame(nll),
        "multizone_stgat_settlement.csv": summarize_settlement(data, final),
    }, final


def run_training(device, out_dir, smoke=False):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    data = load_inputs()
    ledger = data.ledger
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    tensors = [
        torch.tensor(np.asarray(x), dtype=torch.float64, device=device)
        for x in (
            data.market,
            data.shared,
            ledger.rt_usd_mwh - ledger.da_usd_mwh,
            ledger.zone_load_mw / ledger.operator_mw - 1,
        )
    ]
    records = []
    for year in (2018, 2022) if smoke else range(2018, 2023):
        for name in MODELS:
            for seed in SEEDS if year == 2022 and not smoke else SEEDS[:1]:
                frame = fit_fold(data, tensors, name, seed, year, smoke)
                frame["fold"], frame["model"], frame["seed"] = year, name, seed
                records.append(frame)
        print(f"Fitted {year} forward fold on {device}", flush=True)
    parameters = pd.concat(records)
    parameters.attrs["training_device"] = device
    parameters.attrs["hardware"] = (
        torch.cuda.get_device_name() if device == "cuda" else "CPU"
    )
    parameters.attrs["torch_version"] = str(torch.__version__)
    tables, final = score_experiment(data, parameters, smoke)
    out_dir.mkdir(parents=True, exist_ok=True)
    parameters.to_parquet(
        out_dir / "distribution_parameters.parquet", compression="zstd"
    )
    for name, frame in tables.items():
        frame.to_csv(out_dir / name, index=False)
    final.reset_index().to_parquet(
        out_dir / "multizone_stgat_predictions.parquet", compression="zstd", index=False
    )
    write_decomposition(out_dir)
    print(tables["ablation.csv"].to_string(index=False), flush=True)


def verify_boundary_cases(data, parameters):
    # Spring and autumn transitions disprove "previous row/day equals 24 rows".
    # Overwrite every unavailable DA and RT value, including the boundary hour.
    panel = pd.read_parquet(PANEL).set_index("timestamp_utc")
    for day, count in (("2022-03-13", 23), ("2022-11-06", 25)):
        start = pd.Timestamp(day, tz=TZ)
        target = pd.date_range(
            start, start + pd.DateOffset(days=1), freq="h", inclusive="left"
        )
        target = target.tz_convert("UTC")
        cutoffs = wall_clock(target, 1, 4)
        if len(target) != count:
            raise AssertionError("Incorrect DST delivery-day length")
        # Include the complete 168-hour warm-up when contaminating the archive.
        history = pd.date_range(target[0] - (HISTORY - 1) * HOUR, target[-1], freq="h")
        cutoff = wall_clock(history, 1, 4)
        recent = panel.loc[history[0] - 50 * HOUR : target[-1]].copy()
        expected = market_features(recent, history, cutoff)
        wall = wall_clock(recent.index, 1, 11)
        recent.loc[
            wall >= cutoffs[0],
            recent.columns.isin(
                ["da_" + z for z in SLUGS] + ["da_mcc_" + z for z in SLUGS]
            ),
        ] = 1e8
        recent.loc[
            recent.index + HOUR >= cutoffs[0],
            recent.columns.isin(
                ["sp_" + z for z in SLUGS] + ["rt_mcc_" + z for z in SLUGS]
            ),
        ] = -1e8
        np.testing.assert_array_equal(
            market_features(recent, history, cutoff), expected
        )
        late = panel.loc[history[0] - 50 * HOUR : target[-1]].copy()
        late.loc[previous_civil_day(target), "da_file_available_utc"] = cutoffs[0]
        late.loc[target - 48 * HOUR, "rt_file_available_utc"] = cutoffs[0] + HOUR
        np.testing.assert_array_equal(market_features(late, target, cutoffs), 0)
        # Exercise the exception path independently of the conservative lag.
        for timestamps in (cutoffs, cutoffs + HOUR, wall_clock(target, 1, 11)):
            try:
                before_cutoff("forbidden probe", timestamps, cutoffs)
            except ValueError:
                pass
            else:
                raise AssertionError("Accepted an at-cutoff or post-cutoff feature")
    # Alter all pending outcomes in a real held-out fold. The next schedule that
    # has already been issued must be identical, including its conformal size.
    joint = parameters[
        (parameters.fold == 2022)
        & (parameters.model == MODELS[-1])
        & (parameters.seed == SEEDS[0])
    ]
    decision_day = pd.Timestamp("2022-01-06", tz=TZ)
    index = joint.index[joint.index < decision_day + pd.DateOffset(days=1)]
    p = joint.loc[index]
    last_cutoff = wall_clock(index[-1:], 1, 4)[0]
    contaminated = data.ledger.copy()
    pending_spread = contaminated.spread_label_available_utc >= last_cutoff
    pending_load = contaminated.load_file_available_utc >= last_cutoff
    contaminated.loc[pending_spread, "rt_usd_mwh"] += 1e6
    contaminated.loc[pending_load, "zone_load_mw"] += 1e6
    current = evaluate(data, p, MODELS[-1], 2022, [RISK_GRID[1]])
    perturbed = evaluate(
        replace(data, ledger=contaminated), p, MODELS[-1], 2022, [RISK_GRID[1]]
    )
    pd.testing.assert_frame_equal(current[1], perturbed[1], check_exact=True)
    if (
        current[0][0]["mean_interval_width_usd_mwh"]
        != perturbed[0][0]["mean_interval_width_usd_mwh"]
    ):
        raise AssertionError(
            "Pending outcomes changed previously issued interval widths"
        )


def check(out_dir, smoke=False):
    data = load_inputs()
    parameters = pd.read_parquet(out_dir / "distribution_parameters.parquet")
    if not np.isfinite(parameters[PARAMETERS]).all().all():
        raise ValueError("Nonfinite distribution parameters")
    verify_boundary_cases(data, parameters)
    tables, final = score_experiment(data, parameters, smoke)
    for name, expected in tables.items():
        actual = pd.read_csv(out_dir / name)
        pd.testing.assert_frame_equal(
            expected, actual, check_exact=False, atol=1e-7, rtol=1e-13
        )
    actual = pd.read_parquet(out_dir / "multizone_stgat_predictions.parquet").set_index(
        "timestamp_utc"
    )
    pd.testing.assert_frame_equal(final, actual, check_exact=False, atol=1e-9, rtol=0)
    check_decomposition(out_dir)
    print(
        "Verified purchase clock, fold coverage, delayed calibration, hedges, ablation and settlement."
    )


def main(default_output=ROOT / "outputs/multizone_nyiso"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--decision-focused",
        action="store_true",
        help="Train or replay the four-head CVaR arm in its own output directory.",
    )
    args = parser.parse_args()
    out = args.output or (
        default_output.with_name(default_output.name + "_smoke")
        if args.smoke
        else default_output
    )
    if args.decision_focused:
        from src.multizone_cvar import check_cvar, train_cvar

        if args.output is None:
            out = out / DFL_MODEL
        if args.check:
            check_cvar(out, args.smoke)
        else:
            train_cvar(args.device, out, args.smoke)
        return
    if args.check:
        check(out, args.smoke)
    else:
        run_training(args.device, out, args.smoke)


if __name__ == "__main__":
    main()
