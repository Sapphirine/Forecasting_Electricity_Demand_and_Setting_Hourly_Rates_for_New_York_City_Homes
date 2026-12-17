"""Decision-focused 11-zone forward folds with daily CVaR and an issued P-7 anchor."""

import copy
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.multizone_nyiso import (
    CAP,
    DFL_MODEL,
    FRICTION,
    HISTORY,
    PARAMETERS,
    ROOT,
    SEEDS,
    TZ,
    JohnsonsSUSTGAT,
    day_groups,
    load_inputs,
    project_daily,
    training_loss,
)
from src.purchase_contest import daily_outcomes, full_local_days, interval

ACTION_CAP = 0.15
CVAR_WEIGHT = 0.25
TAIL = 0.05
PATIENCE = 5
FEATURE_SCALES = (20, 20, 1, 1, 0.1, 0.1, 1)


class DecisionModel(JohnsonsSUSTGAT):
    def __init__(self, n_features, n_shared):
        super().__init__(n_features, n_shared, DFL_MODEL, hidden=32)
        self.policy = nn.Sequential(nn.Linear(7, 16), nn.SiLU(), nn.Linear(16, 1))
        self.register_buffer("scales", torch.tensor(FEATURE_SCALES))
        self.tau = nn.Parameter(torch.tensor(1.0))

    def predict(self, market, shared):
        distribution = self(market, shared)
        fraction = 2 * ACTION_CAP * torch.tanh(self.policy(distribution / self.scales))
        return distribution, fraction.flatten()


def projected_delta(base, fraction, mask, cap=ACTION_CAP):
    """Weighted box projection. Implicit differentiation on free coordinates."""
    if (not 0 < cap <= 1 or base.ndim != 2 or base.shape != mask.shape or fraction.shape != base.shape
            or not base.numel() or mask.dtype != torch.bool
            or not torch.isfinite(base).all() or not torch.isfinite(fraction).all() or (base < 0).any()):
        raise ValueError("Expected finite actions and nonnegative purchases on a common day grid")
    base, fraction = base.double() * mask, fraction.double()
    if (base.sum(1) <= 0).any():
        raise ValueError("Cannot allocate a zero-energy day")
    with torch.no_grad():
        lo = fraction.amin(1, keepdim=True) - cap
        hi = fraction.amax(1, keepdim=True) + cap
        for _ in range(58):
            mid = (lo + hi) * 0.5
            positive = (base * (fraction - mid).clamp(-cap, cap)).sum(
                1, keepdim=True
            ) > 0
            lo, hi = torch.where(positive, mid, lo), torch.where(positive, hi, mid)
        root = (lo + hi) * 0.5
        free = ((fraction - root).abs() < cap) & mask
    # Equality implies d(lambda)/df_j = base_j / sum_free(base) on the free set.
    weight = base * free
    free_mean = (weight * fraction).sum(1, keepdim=True) / weight.sum(
        1, keepdim=True
    ).clamp_min(torch.finfo(base.dtype).tiny)
    multiplier = root + (free_mean - free_mean.detach())
    delta = base * (fraction - multiplier).clamp(-cap, cap)
    if delta.sum(1).abs().max() > 1e-6:
        raise ValueError("Projection lost energy neutrality")
    # The true derivative is zero on a fully saturated face. Do not silently
    # insert a straight-through surrogate for a different optimization problem.
    if fraction.requires_grad and ((delta.abs() >= cap * base - 1e-10) | ~mask).all(1).any():
        import warnings
        warnings.warn("Fully saturated projection has no free derivative", RuntimeWarning, stacklevel=2)
    return delta


def local_days(data):
    idx = data.ledger.index
    starts, _ = day_groups(idx)
    ends = np.r_[starts[1:], len(idx)]
    release = data.ledger[["spread_label_available_utc", "load_file_available_utc"]]
    if release.isna().any().any() or not full_local_days(idx).all():
        raise ValueError(
            "Daily training requires complete release clocks and civil days"
        )
    releases = np.maximum.reduceat(release.max(axis=1).array.as_unit("ns").asi8, starts)
    return pd.DataFrame(
        dict(start=starts, end=ends, release=pd.to_datetime(releases, utc=True)),
        index=idx[starts].tz_convert(TZ).normalize(),
    )


def fold_days(data, days, year, smoke):
    test_start = pd.Timestamp(f"{year}-01-01", tz=TZ)
    cal_start = test_start - pd.DateOffset(days=56)
    fit_cut = data.cutoff[days.at[cal_start, "start"]]
    select_cut = data.cutoff[days.at[test_start, "start"]]
    fit = days[
        (days.index < cal_start)
        & (days.start >= HISTORY - 1)
        & (days.release < fit_cut)
    ].tail(28 if smoke else 1095)
    cal = days[
        (days.index >= cal_start)
        & (days.index < test_start)
        & (days.release < select_cut)
    ]
    stop = (
        test_start + pd.DateOffset(days=7)
        if smoke
        else (
            pd.Timestamp("2027-01-01", tz=TZ)
            if year == 2022
            else test_start + pd.DateOffset(years=1)
        )
    )
    test = days[(days.index >= test_start) & (days.index < stop)]
    if fit.empty or cal.empty or test.empty:
        raise ValueError("Empty fit, calibration or test set")
    return fit, cal, test, fit_cut, select_cut


def make_blocks(days, device):
    blocks = []
    # Gaps from the release mask are excluded as full days; the temporal
    # encoder still reads chronological physical hours through those gaps.
    for a in range(0, len(days), 28):
        part = days.iloc[a : a + 28]
        first, last = int(part.start.iloc[0]), int(part.end.iloc[-1])
        lengths = (part.end - part.start).to_numpy()
        offsets = np.arange(lengths.max())[None, :]
        valid = offsets < lengths[:, None]
        positions = np.where(valid, part.start.to_numpy()[:, None] - first + offsets, 0)
        blocks.append(
            (
                first,
                last,
                torch.tensor(positions, device=device),
                torch.tensor(valid, device=device),
            )
        )
    return blocks


def objective(model, block, tensors, normalization):
    market, shared, spread, error, base, da, rt, load = tensors
    a, b, pos, mask = block
    p, raw = model.predict(market[a - HISTORY + 1 : b], shared[a:b])
    eligible = pos[mask]
    nll = training_loss(p[eligible], spread[a:b][eligible], error[a:b][eligible], model)
    delta = projected_delta(base[a:b][pos], raw[pos], mask)
    # Equivalent to q*DA+(load-q)*RT+fees with q=base+delta.
    baseline_cost = (
        base[a:b][pos] * da[a:b][pos] + (load[a:b][pos] - base[a:b][pos]) * rt[a:b][pos]
    )
    cost = (
        baseline_cost * mask - delta * spread[a:b][pos] + FRICTION * delta.abs() / 2
    ).sum(1)
    daily = cost / normalization
    cvar = model.tau + (daily - model.tau).relu().mean() / TAIL
    return nll + daily.mean() + CVAR_WEIGHT * cvar


def train_fold(data, days, tensors, year, out, smoke):
    fit, cal, test, fit_cut, select_cut = fold_days(data, days, year, smoke)
    market, shared = tensors[:2]
    device = market.device
    torch.manual_seed(SEEDS[0])
    model = DecisionModel(market.shape[-1], shared.shape[-1]).to(device)
    # Fixed dollars-per-day scale and initial RU threshold estimated only on
    # eligible training days. This preserves an equally weighted daily tail.
    l = data.ledger
    baseline = (
        l.operator_mw * l.da_usd_mwh + (l.zone_load_mw - l.operator_mw) * l.rt_usd_mwh
    )
    daily_baseline = np.array(
        [baseline.iloc[a:b].sum() for a, b in zip(fit.start, fit.end)]
    )
    normalization = max(1.0, np.median(np.abs(daily_baseline)))
    with torch.no_grad():
        model.tau.fill_(np.quantile(daily_baseline / normalization, 0.95))
    train = make_blocks(fit, device)
    validation = make_blocks(cal, device)
    rng = np.random.default_rng(SEEDS[0])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    best, best_epoch, best_state = np.inf, 0, None
    rows = []
    for epoch in range(1, 1 + (1 if smoke else 25)):
        model.train()
        for i in rng.permutation(len(train)):
            loss = objective(model, train[i], tensors, normalization)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            value = sum(
                float(objective(model, block, tensors, normalization)) * len(block[2])
                for block in validation
            ) / len(cal)
        if not np.isfinite(value):
            raise ValueError("Nonfinite validation objective")
        rows.append(
            dict(
                fold=year,
                epoch=epoch,
                validation_objective=value,
                fit_days=len(fit),
                validation_days=len(cal),
                fit_cut=str(fit_cut),
                selection_cut=str(select_cut),
                max_fit_release=str(fit.release.max()),
                max_validation_release=str(cal.release.max()),
            )
        )
        if value < best:
            best, best_epoch, best_state = (
                value,
                epoch,
                copy.deepcopy(model.state_dict()),
            )
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    torch.save({k: v.cpu() for k, v in best_state.items()}, out / f"weights_{year}.pt")
    forecasts = predict_fold(model, market, shared, test, l.index)
    print(
        f"{year} fit {len(fit)} days, selected epoch {best_epoch}/{epoch} on {len(cal)} days",
        flush=True,
    )
    return forecasts, rows


def predict_fold(model, market, shared, test, index):
    first, last = int(test.start.iloc[0]), int(test.end.iloc[-1])
    rows = []
    with torch.no_grad():
        for a in range(first, last, 672):
            b = min(a + 672, last)
            p, fraction = model.predict(market[a - HISTORY + 1 : b], shared[a:b])
            rows.append(torch.column_stack((p, fraction)).cpu().numpy())
    return pd.DataFrame(
        np.concatenate(rows),
        index=index[first:last],
        columns=PARAMETERS + ["raw_fraction"],
    )


def settlements(data, forecasts):
    idx = forecasts.index
    if not full_local_days(idx).all():
        raise ValueError("Incomplete settlement days")
    outcomes, paired, purchases = [], [], []
    for benchmark in ("as_issued_p7", "archived_combined"):
        l = data.ledger.loc[idx]
        if benchmark == "archived_combined":
            l = l[l.index.tz_convert(TZ).year >= 2022]
        base = l.operator_mw if benchmark == "as_issued_p7" else l.archived_combined
        l = l.assign(combined=base)
        if not np.isfinite(base).all() or (base <= 0).any():
            raise ValueError("Missing or invalid baseline")
        starts, _ = day_groups(l.index)
        daily_dfl = None
        if benchmark == "archived_combined":
            single = pd.read_parquet(ROOT / "outputs/dfl/zonej_purchases.parquet").loc[
                l.index
            ]
            np.testing.assert_allclose(single.point, base)
            daily_dfl = daily_outcomes(
                l, single.dfl_zerosum_mod, l.da_usd_mwh, l.rt_usd_mwh
            )
        for cap in [ACTION_CAP] if daily_dfl is None else [ACTION_CAP, CAP]:
            q = project_daily(
                l.index,
                base.to_numpy(),
                forecasts.loc[l.index, "raw_fraction"].to_numpy(dtype=float),
                cap,
            )
            delta = q - base.to_numpy()
            np.testing.assert_allclose(np.add.reduceat(delta, starts), 0, atol=1e-6)
            if np.any(abs(delta) > cap * base + 1e-7):
                raise ValueError("Projected schedule violates cap")
            purchases.append(
                pd.DataFrame(
                    dict(
                        timestamp_utc=l.index,
                        reference_purchase=benchmark,
                        cap=cap,
                        purchase_mwh=q,
                        baseline_mwh=base.to_numpy(),
                    )
                )
            )
            d = daily_outcomes(
                l, pd.Series(q, index=l.index), l.da_usd_mwh, l.rt_usd_mwh
            )
            bounds = [
                (f"{d.index.year.min()}_{d.index.year.max()}_pooled", d),
                *d.groupby(d.index.year),
            ]
            for period, g in bounds:
                low, high = interval(g.net_saving)
                outcomes.append(
                    dict(
                        reference_purchase=benchmark,
                        cap=cap,
                        period=str(period),
                        days=len(g),
                        net_saving_usd=g.net_saving.sum(),
                        daily_ci95_low=low,
                        daily_ci95_high=high,
                        friction_usd=g.transaction_cost.sum(),
                        total_procurement_usd=g.net_procurement.sum(),
                    )
                )
                if daily_dfl is not None:
                    diff = g.net_saving - daily_dfl.loc[g.index, "net_saving"]
                    dl, dh = interval(diff)
                    paired.append(
                        dict(
                            reference_purchase=benchmark,
                            cap=cap,
                            comparator_cap=CAP,
                            period=str(period),
                            days=len(g),
                            advantage_vs_single_zone_dfl_usd=diff.sum(),
                            daily_ci95_low=dl,
                            daily_ci95_high=dh,
                        )
                    )
    return (
        pd.DataFrame(outcomes),
        pd.DataFrame(paired),
        pd.concat(purchases, ignore_index=True),
    )


def train_cvar(device, out, smoke=False):
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    out.mkdir(parents=True, exist_ok=True)
    data = load_inputs()
    days = local_days(data)
    l = data.ledger
    device = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    torch.set_num_threads(2)
    tensors = tuple(
        torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
        for x in (
            data.market,
            data.shared,
            l.rt_usd_mwh - l.da_usd_mwh,
            l.zone_load_mw / l.operator_mw - 1,
            l.operator_mw,
            l.da_usd_mwh,
            l.rt_usd_mwh,
            l.zone_load_mw,
        )
    )
    runs = [
        train_fold(data, days, tensors, y, out, smoke)
        for y in ((2018, 2022) if smoke else range(2018, 2023))
    ]
    forecasts = pd.concat([r[0] for r in runs])
    forecasts.to_parquet(out / "issued_parameters.parquet", compression="zstd")
    traj = pd.DataFrame([row for _, rows in runs for row in rows])
    traj.to_csv(out / "training.csv", index=False)
    scores, paired, purchases = settlements(data, forecasts)
    for name, table in (("settlement", scores), ("paired_dfl", paired)):
        table.to_csv(out / f"{name}.csv", index=False)
    purchases.to_parquet(out / "purchases.parquet", compression="zstd", index=False)
    (out / "runtime.json").write_text(
        json.dumps(
            dict(
                device=device,
                hardware=torch.cuda.get_device_name() if device == "cuda" else "CPU",
                torch_version=str(torch.__version__),
                seed=SEEDS[0],
            ),
            indent=2,
        )
        + "\n"
    )


def check_projection():
    # Cover both DST day lengths and a saturated and a free coordinate on
    # each day. The gradient test also checks zero influence of padded hours.
    dates = ("2022-03-13", "2022-11-06")
    indices = [
        pd.date_range(
            pd.Timestamp(date, tz=TZ),
            pd.Timestamp(date, tz=TZ) + pd.DateOffset(days=1),
            freq="h",
            inclusive="left",
        )
        for date in dates
    ]
    rng = np.random.default_rng(6893)
    base = torch.tensor(rng.uniform(4000, 8000, size=(2, 25)))
    fraction = torch.tensor(rng.uniform(-0.28, 0.28, size=(2, 25)), requires_grad=True)
    mask = (
        torch.arange(25)[None, :]
        < torch.tensor([len(index) for index in indices])[:, None]
    )
    projected = projected_delta(base, fraction, mask)
    for row, index in enumerate(indices):
        n = len(index)
        base_np = base[row, :n].numpy()
        expected = project_daily(
            index, base_np, fraction[row, :n].detach().numpy(), ACTION_CAP
        )
        np.testing.assert_allclose(
            projected[row, :n].detach().numpy(), expected - base_np, atol=1e-7
        )
    torch.autograd.gradcheck(
        lambda f: projected_delta(base, f, mask),
        (fraction,),
        eps=1e-5,
        atol=4e-4,
        rtol=1e-5,
        fast_mode=True,
    )


def check_cvar(out, smoke=False):
    check_projection()
    torch.set_num_threads(2)
    data = load_inputs()
    days = local_days(data)
    f = pd.read_parquet(out / "issued_parameters.parquet")
    hist = pd.read_csv(out / "training.csv")
    replay = []
    market, shared = (
        torch.tensor(x, dtype=torch.float32) for x in (data.market, data.shared)
    )
    for year in (2018, 2022) if smoke else range(2018, 2023):
        fit, cal, test, fc, sc = fold_days(data, days, year, smoke)
        h = hist[hist.fold == year]
        assert (
            len(h) > 0
            and len(h) <= 25
            and h.fit_days.eq(len(fit)).all()
            and h.validation_days.eq(len(cal)).all()
        )
        assert h.epoch.tolist() == list(range(1, len(h) + 1))
        assert h.fit_cut.eq(str(fc)).all() and h.selection_cut.eq(str(sc)).all()
        assert fit.release.max() < fc and cal.release.max() < sc
        assert (
            h.max_fit_release.eq(str(fit.release.max())).all()
            and h.max_validation_release.eq(str(cal.release.max())).all()
        )
        model = DecisionModel(market.shape[-1], shared.shape[-1])
        model.load_state_dict(
            torch.load(
                out / f"weights_{year}.pt", weights_only=True, map_location="cpu"
            )
        )
        replay.append(
            predict_fold(model.eval(), market, shared, test, data.ledger.index)
        )
    replay = pd.concat(replay)
    pd.testing.assert_index_equal(f.index, replay.index)
    np.testing.assert_allclose(f, replay, atol=5e-4, rtol=1e-4)
    scores, paired, purchases = settlements(data, f)
    for name, expected in (("settlement", scores), ("paired_dfl", paired)):
        actual = pd.read_csv(out / f"{name}.csv")
        if name == "paired_dfl":
            # This column sums thousands of differences against an independently
            # fitted CPU/GPU comparison. Allow 0.001 cent on the full sum only.
            key = "advantage_vs_single_zone_dfl_usd"
            np.testing.assert_allclose(actual.pop(key), expected.pop(key), atol=1e-5, rtol=0)
        pd.testing.assert_frame_equal(actual, expected, atol=1e-6, rtol=1e-12)
    recorded = pd.read_parquet(out / "purchases.parquet")
    # The combined baseline may be independently refit on another BLAS build.
    # The issued operator series, caps, indices and other fields remain exact.
    keys = ["purchase_mwh", "baseline_mwh"]
    pd.testing.assert_frame_equal(recorded.drop(columns=keys), purchases.drop(columns=keys), check_exact=True)
    issued = purchases.reference_purchase.eq("as_issued_p7")
    pd.testing.assert_frame_equal(recorded.loc[issued, keys], purchases.loc[issued, keys], check_exact=True)
    np.testing.assert_allclose(recorded.loc[~issued, keys], purchases.loc[~issued, keys], atol=1e-9, rtol=0)
    print(
        "Verified CVaR fold clocks, CPU network replay, daily projections and paired settlement.",
        flush=True,
    )
