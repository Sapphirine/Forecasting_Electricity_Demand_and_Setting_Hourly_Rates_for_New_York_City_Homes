"""Two-stage electricity procurement and retail Stackelberg pricing on NYC meters.

The retailer chooses prices anticipating a household best response, following
Zugno, Morales, Pinson & Madsen (2013), doi:10.1016/j.eneco.2012.12.010.
The quantity ledger closes at 04:00 New York time on D-1. The retailer posts
tariffs at 16:00 using that immutable ledger and the published DA price.
The leader differentiates through a relaxed, capacity-reserved version of
the household transport LP. Settlement always uses the exact LP.
"""
import argparse
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from src.citywide import read_inputs
from src.citywide_inputs import CUTOFF, TEST
from src.forecast import TRAIN_END, VALID, features, model
from src.ingest import HOURS, ROOT, TZ
from src.pricing import STANDARD, geometry, protected_bill, schedule, settlement
from src.simulate import LAMBDA, load_scenarios
from src.tariff_followers import reservation_plan, exact_schedule
from src.tariff_inputs import read_development

OUT = ROOT / 'outputs/citywide_bilevel'
SEED = 6893
STOCH = "citywide_neutral_bilevel_stochastic"
RIDGE = "citywide_neutral_bilevel_ridge"
CONFIGS = [
    dict(steps=16, lr=0.06, cvar_weight=0.15, peak_weight=LAMBDA),
    dict(steps=32, lr=0.045, cvar_weight=0.35, peak_weight=LAMBDA),
]
torch.set_num_threads(2)


def block_ci(delta, draws=2000, seed=SEED):
    v = np.asarray(delta, dtype=float)
    n = len(v)
    starts = np.random.default_rng(seed).integers(0, n, size=(draws, (n + 6) // 7))
    ix = ((starts[:, :, None] + np.arange(7)) % n).reshape(draws, -1)[:, :n]
    return np.quantile(v[ix].mean(axis=1), [0.025, 0.975])


@lru_cache(maxsize=1)
def weather_context():
    ctx = pd.read_parquet(ROOT / 'data/processed/context.parquet').set_index('timestamp_utc')
    w = pd.read_parquet(ROOT / 'data/weather/day_ahead.parquet').set_index('timestamp_utc')
    assert w.index.equals(HOURS)
    assert (w.assumed_available_utc < w.decision_utc).all()
    return ctx[['temp_c', 'dewpoint_c']].join(w)


@lru_cache(maxsize=1)
def market():
    cols = ['timestamp_utc', 'da_file_available_utc', 'spread_label_available_utc', 'da_nyc', 'rt_nyc']
    m = pd.read_parquet(ROOT / 'data/multizone_nyiso/nyiso_11zone_hourly.parquet',
                        columns=cols).set_index('timestamp_utc').loc[HOURS]
    ctx = pd.read_parquet(ROOT / 'data/processed/context.parquet').set_index('timestamp_utc')
    # Both files contain the same NYISO zonal settlements. One preserves
    # decimal prices and the other carries the archived daily-file vintages.
    np.testing.assert_allclose(m[['da_nyc', 'rt_nyc']], ctx[['da_usd_mwh', 'rt_usd_mwh']],
                               rtol=0, atol=5e-5)
    return m.drop(columns=['da_nyc', 'rt_nyc']).join(
        ctx[['da_usd_mwh', 'rt_usd_mwh']].div(1000).set_axis(['da', 'rt'], axis=1))


def released_prices(fit_end):
    """Return only completed historical intervals with publicly released settlement labels."""
    tape = market()
    return tape.loc[(tape.index < fit_end) & (tape.spread_label_available_utc < fit_end)]


def ridge_point(frame, x, fit_end, targets):
    # Every hour's demand is observed at its interval END.
    mask = (frame.index < fit_end) & x.notna().all(axis=1)
    fitted = model('ridge', 300).fit(x.loc[mask], frame.loc[mask, 'load'])
    return np.maximum(0.001, fitted.predict(x.loc[targets]))


def stage_one(annual_kwh, period='test'):
    """Freeze purchases. Only historical *released* training prices enter this stage.

    The Quanto increment is the minimum-variance hedge coefficient of the
    volume-price product S*e on S, with S = RT-DA and e = fractional forecast
    error. Errors are genuinely out of sample at each historical forecast date.
    """
    if period not in ('test', 'validation'):
        raise ValueError(period)
    fit_end = CUTOFF if period == 'test' else TRAIN_END
    first = TEST if period == 'test' else VALID
    end = HOURS[-1] + pd.Timedelta(hours=1) if period == 'test' else CUTOFF
    frame = weather_context().assign(load=pd.Series(annual_kwh, index=HOURS))
    if frame.load.isna().any():
        raise ValueError('Expected complete annual hourly load in kWh')
    x = features(frame, 'load', 'weather')
    idx = HOURS[(HOURS >= first) & (HOURS < end)]
    train_market = released_prices(fit_end)
    with threadpool_limits(limits=2):
        predictions = ridge_point(frame, x, fit_end, idx)
        backtest = []
        for start in pd.date_range(pd.Timestamp('2018-03-01', tz=TZ), fit_end, freq='MS'):
            end_month = min(start + pd.offsets.MonthBegin(), fit_end)
            sample = train_market.index[(train_market.index >= start) & (train_market.index < end_month)]
            if len(sample):
                q = ridge_point(frame, x, start - pd.DateOffset(days=1), sample)
                backtest.append(pd.Series((frame.load.loc[sample] - q) / q, index=sample))
    history = train_market.join(pd.concat(backtest).rename('error'), how='inner')
    history['spread'] = history.rt - history.da
    by_hour = history.index.tz_convert(TZ).hour
    hour = idx.tz_convert(TZ).hour
    # Seven pseudo-observations at zero adjustment stabilize sparse hourly fits.
    s = history.spread
    se = s * history.error
    demean_s = s - s.groupby(by_hour).transform('mean')
    covariance = (demean_s * (se - se.groupby(by_hour).transform('mean'))).groupby(by_hour).sum()
    variance = (demean_s ** 2).groupby(by_hour).sum()
    denominator = variance + 7 * np.mean(demean_s ** 2)
    adjustment = covariance.div(denominator.where(denominator > 0)).fillna(0).clip(-0.12, 0.12)
    ledger = pd.DataFrame(dict(ridge_weather_kwh=predictions,
                               quanto_purchase_kwh=predictions * (1 + adjustment.loc[hour].to_numpy()),
                               quanto_fraction=adjustment.loc[hour].to_numpy(),
                               purchase_issue_utc=frame.loc[idx, 'decision_utc'],
                               weather_available_utc=frame.loc[idx, 'assumed_available_utc'],
                               fit_end_exclusive_utc=fit_end.tz_convert('UTC'),
                               history_label_available_utc=history.spread_label_available_utc.max()),
                          index=idx)
    assert (ledger.fit_end_exclusive_utc <= ledger.purchase_issue_utc).all()
    assert (ledger.history_label_available_utc < ledger.purchase_issue_utc).all()
    assert (ledger.purchase_issue_utc.dt.tz_convert(TZ).dt.hour == 4).all()
    return ledger, history


def scenario_days(history):
    """Retain coupled 24h residual/spread trajectories; project by wall hour on DST days."""
    local = history.index.tz_convert(TZ)
    frames = [history[name].groupby([local.date, local.hour]).mean().unstack()
              for name in ('spread', 'error')]
    complete = frames[0].notna().all(axis=1) & frames[1].notna().all(axis=1)
    if not complete.any():
        raise ValueError('No complete pre-issue joint daily scenarios')
    return [f.loc[complete].to_numpy() for f in frames]


def profiles(dev_base_wh, dev_flex_wh, dev_times, period):
    fit_end = CUTOFF if period == 'test' else TRAIN_END
    hist = dev_times < fit_end
    local = dev_times.tz_convert(TZ)
    arrays = []
    for a in (dev_base_wh, dev_flex_wh):
        # Home shares retain actual pre-test heterogeneity in both load and flexibility.
        means = np.stack([np.asarray(a[:, hist & ((local.weekday >= 5) == weekend) &
                                       (local.hour == hour)]).mean(axis=1)
                          for weekend in (False, True) for hour in range(24)], axis=1)
        arrays.append(means)
    room = np.maximum(0.05, 3 * dev_flex_wh[:, hist].mean(axis=1) / 1000)
    norm = arrays[0].sum(axis=0).clip(1)
    return arrays[0] / norm, arrays[1] / norm, room


def curve_grid(hours):
    """Smallest grid representing all prefix sums, including short fixture days."""
    from math import lcm

    _, valid, divisor = geometry(hours, STANDARD.window)
    denominator = lcm(*(int(n) for n in divisor))
    limit = int((valid * (denominator // divisor)).sum(axis=1).max())
    if limit > 10000:
        raise ValueError("Reservation grid too large for the curve solver")
    return denominator, max(limit, 1)


def response_curves(b, f, room, participants, groups, k):
    """F_g,h(s) = sum_i min(flexible_i,h, room_i*s), including all members.

    A reservation to j has size room_i/divisor_j. Thus F(s+a)-F(s)
    gives the group energy on that arc after honoring earlier reservations s.
    Sorted breakpoints give the full cumulative curve without household
    aggregation bias. A 1/60 grid contains every exact reserved-capacity sum
    for 23–25 hour days and a three-hour window (divisors 3,4,5,6).
    """
    denom, end = curve_grid(b.shape[1])
    grid = torch.arange(end + 1, dtype=b.dtype, device=b.device) / denom
    b, f = b.clamp_min(0), f.clamp_min(0)
    curves, baseline = [], []
    for label in range(k):
        members = groups == label
        baseline.append(b[members].sum(0))
        rem = (torch.minimum(b[members], f[members]) * STANDARD.eligible_share *
               participants[members, None]).T.contiguous()
        cap = room[members]
        ratio, order = (rem / cap.clamp_min(torch.finfo(b.dtype).tiny)).sort(dim=1)
        ix = torch.searchsorted(ratio, grid.expand(len(rem), -1).contiguous(), right=True)
        prefix_load = torch.nn.functional.pad(rem.gather(1, order).cumsum(1), (1, 0))
        prefix_cap = torch.nn.functional.pad(cap[order].cumsum(1), (1, 0))
        curves.append(prefix_load.gather(1, ix) + (cap.sum() - prefix_cap.gather(1, ix)) * grid)
    return torch.stack(baseline), torch.stack(curves)


def wet_responses(base, curves):
    """Soft and exact aggregate wet-appliance responses on the same reservation curves."""
    k, h = base.shape
    device = base.device
    hours = torch.arange(h, device=device)
    width = min(h - 1, STANDARD.window)
    steps = torch.tensor([*range(-width, 0), *range(1, width + 1)], dtype=torch.long, device=device)
    denom, limit = curve_grid(h)
    if curves.shape[:2] != base.shape or curves.shape[2] <= limit:
        raise ValueError("Incomplete reservation grid")
    dest = hours[:, None] + steps
    valid = (dest >= 0) & (dest < h)
    dest = dest.clamp(0, h - 1)
    _, _, divisor = geometry(h, STANDARD.window)
    reserve = valid / torch.as_tensor(divisor, dtype=base.dtype, device=device)[dest]
    incidence = torch.nn.functional.one_hot(dest.flatten(), h).to(torch.float64)

    def cumulative(s):
        pos = (s * denom).clamp(0, limit)
        a = pos.long().clamp_max(limit - 1)
        return curves.gather(2, a) + (pos - a) * (curves.gather(2, a + 1) - curves.gather(2, a))

    def delivered(flow):
        return base + flow.reshape(k, -1) @ incidence - flow.sum(-1)

    def soft_response(r, tau):
        # Smooth the amount available on each arc, keeping stable destination
        # priority. Each prefix ends where the next starts, even at exact ties.
        # This is piecewise differentiable, not a derivative of the discrete LP.
        if tau <= 0:
            raise ValueError("Expected positive temperature")
        gain = r[:, :, None] - r[:, dest] - STANDARD.inconvenience * steps.abs().to(r.dtype)
        order = torch.argsort(torch.where(valid, -gain, torch.inf), dim=-1, stable=True)
        capacity = reserve * torch.sigmoid(gain / tau)
        capacity = torch.where(gain.abs() <= 1e-12, 0., capacity)
        ordered = capacity.gather(-1, order)
        end = ordered.cumsum(-1)
        flow = (cumulative(end) - cumulative(end - ordered)).clamp_min(0)
        return delivered(flow.gather(-1, torch.argsort(order, dim=-1)))

    def exact_response(rates):
        # Each prefix capacity is an integer multiple of one grid step of household
        # headroom. This evaluates the exact aggregate of the individual LPs.
        prior, capacity, _, _ = reservation_plan(rates, STANDARD.window, STANDARD.inconvenience)
        after = ((prior + capacity) * denom).round().long()
        before = (prior * denom).round().long()
        return delivered(curves.gather(2, after) - curves.gather(2, before))

    return soft_response, exact_response


@torch.no_grad()
def clear_exact_tariff(raw, target, low, high, exact_response, tol=1e-7):
    """Choose the widest tested shape with verified revenue after translation.

    Profitability thresholds can create jumps. No monotonicity in scale or
    clipping offset is required. The flat rate is an exact feasible backstop
    for a target set to flat-rate revenue; it is checked like any other trial.
    """
    direction = raw - raw.mean(1, keepdim=True)
    pending = torch.ones_like(target, dtype=torch.bool)
    answer = torch.zeros_like(raw)
    for tick in range(64, -1, -1):
        centered = direction * (tick / 64.)
        use = exact_response(centered)
        total = use.sum(1)
        intercept = (target - (centered * use).sum(1)) / total.clamp_min(1e-15)
        trial = centered + torch.where(total > 0, intercept, (high + low) / 2)[:, None]
        inside = (trial.amin(1) >= low - 1e-13) & (trial.amax(1) <= high + 1e-13)
        trial = trial.clamp(low, high)
        # Near the 1e-12 arc threshold, even adding a common intercept can
        # change an FP64 decision. Re-evaluate at the prices customers see.
        residual = ((trial * exact_response(trial)).sum(1) - target).abs()
        take = pending & inside & (residual <= tol)
        answer = torch.where(take[:, None], trial, answer)
        pending &= ~take
        if not pending.any():
            return answer
    raise ValueError("No bounded tariff passed the final exact revenue check")


def optimize_group_tariffs(purchase_kwh, da_usd_kwh, spreads, errors, base_hat, flex_hat,
                           participants, headroom, groups, flat_rate, config, device):
    """Simultaneously optimize all group tariffs against a common portfolio objective."""
    def tensor(x, dtype=torch.float64):
        return torch.as_tensor(x, dtype=dtype, device=device)

    k = int(np.max(groups)) + 1
    b, f, part, room, label = (tensor(base_hat), tensor(flex_hat), tensor(participants, torch.bool),
                               tensor(headroom), tensor(groups, torch.long))
    base, curves = response_curves(b, f, room, part, label, k)
    h = b.shape[1]
    soft_response, exact_response = wet_responses(base, curves)
    q, da, sp, err = map(tensor, (purchase_kwh, da_usd_kwh, spreads, errors))
    rt = da[None] + sp
    flat = float(flat_rate)
    low, high = 0.35 * flat, 2.25 * flat
    midpoint, radius = (high + low) / 2, (high - low) / 2
    shape = base / base.mean(dim=1, keepdim=True).clamp_min(1e-8) - 1
    initial = flat * (1 + shape) + (da - da.mean())
    initial_latent = ((initial - midpoint) / radius).clamp(-.99, .99).atanh()
    theta = initial_latent.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=float(config['lr']))
    target = base.sum(1) * flat
    group_id = torch.arange(k, device=device)

    def calibrated(raw, weights):
        # For given weights, bounded tariff revenue is piecewise linear in
        # its intercept. Find its exact segment with an analytic derivative.
        knots = torch.cat((low - raw, high - raw), dim=1).sort(dim=1).values
        gross = ((raw[:, None] + knots[:, :, None]).clamp(low, high) * weights[:, None]).sum(2)
        upper = (gross < target[:, None]).sum(dim=1).clamp(1, 2 * h - 1)
        a, b = knots[group_id, upper - 1], knots[group_id, upper]
        y0, y1 = gross[group_id, upper - 1], gross[group_id, upper]
        offset = a + (b - a) * (target - y0) / (y1 - y0).clamp_min(1e-12)
        return (raw + offset[:, None]).clamp(low, high)

    def objective(step):
        raw = midpoint + radius * theta.tanh()
        tau = 0.0025 * (0.35 ** (step / max(1, int(config['steps']) - 1)))
        pilot = soft_response(calibrated(raw, base), tau)
        rates = calibrated(raw, pilot)
        shifted = soft_response(rates, tau)
        load = shifted.sum(0)
        costs = (q * da + rt * ((load[None] + err).clamp_min(0) - q)).sum(1)
        ordered = costs.sort(descending=True).values
        mass = len(costs) * 0.05
        count = int(mass)
        cvar = (ordered[:count].sum() + (mass - count) * ordered[count]) / mass
        residual = (rates * shifted).sum(1) - target
        penalty = (residual.square() / target.clamp_min(1e-12)).sum()
        if config.get('ramp_weight', 0):
            penalty = penalty + config['ramp_weight'] * load.diff().relu().square().sum()
        return costs.mean() + config['cvar_weight'] * cvar + config['peak_weight'] * load.max() + penalty

    for step in range(int(config['steps'])):
        opt.zero_grad(set_to_none=True)
        objective(step).backward()
        opt.step()
    with torch.no_grad():
        raw = (midpoint + radius * theta.tanh()).round(decimals=9)
        rates = clear_exact_tariff(raw, target, low, high, exact_response)
        shifted, _ = exact_schedule(b, f, rates, part, room, groups=label)
        pred = torch.stack([shifted[label == g].sum(0) for g in range(k)])
        torch.testing.assert_close((rates * pred).sum(1), target, rtol=0, atol=1e-6)
        assert (rates >= low - 1e-12).all() and (rates <= high + 1e-12).all()
    return rates.cpu().numpy(), pred.cpu().numpy()


def plan_days(annual_kwh, homes, dev_base_wh, dev_flex_wh, dev_times, groups, config, device,
              *, period='test', procurement='quanto', flat_rate=None):
    """Yield posted group tariffs. Realized prices are returned for subsequent settlement."""
    if procurement not in ('quanto', 'ridge_weather'):
        raise ValueError(procurement)
    if not np.array_equal(np.unique(groups), np.arange(max(groups) + 1)):
        raise ValueError('Group labels must be consecutive from zero.')
    if flat_rate is None:
        flat_rate = json.loads((ROOT / 'outputs/tariff_contest/choice.json').read_text())[period + '_flat']
    ledger, history = stage_one(annual_kwh, period)
    spread_days, residual_days = scenario_days(history)
    base_share, flex_share, room = profiles(dev_base_wh, dev_flex_wh, dev_times, period)
    part, _ = load_scenarios(homes.index, np.zeros(len(homes), dtype=bool))['standard']
    m = market()
    idx = ledger.index
    for date, rows in ledger.groupby(idx.tz_convert(TZ).date, sort=True):
        times = rows.index
        local = times.tz_convert(TZ)
        hour = local.hour.to_numpy()
        cols = 24 * int(local[0].weekday() >= 5) + hour
        point = rows.ridge_weather_kwh.to_numpy()
        q = rows.quanto_purchase_kwh.to_numpy() if procurement == 'quanto' else point
        da_release = m.loc[times, 'da_file_available_utc']
        post = rows.purchase_issue_utc.iloc[0] + pd.Timedelta(hours=12)
        assert post.tz_convert(TZ).hour == 16
        assert ((da_release > rows.purchase_issue_utc) & (da_release <= post)).all()
        da = m.loc[times, 'da'].to_numpy()
        # Draw 128 paired historical days, retaining within-day price and volume dependence.
        ids = np.random.default_rng(SEED + date.toordinal()).integers(0, len(spread_days), 128)
        spreads = spread_days[ids][:, hour]
        errors = residual_days[ids][:, hour] * point[None]
        base_hat, flex_hat = base_share[:, cols] * point, flex_share[:, cols] * point
        rates, predicted = optimize_group_tariffs(q, da, spreads, errors, base_hat, flex_hat,
                                                  part, room, groups, flat_rate, config, device)
        targets = np.bincount(groups, weights=base_hat.sum(axis=1) * flat_rate)
        yield dict(times=times, rates=rates, purchase=q, point=point, ledger=rows,
                   base_hat=base_hat, flex_hat=flex_hat, predicted_load=predicted,
                   participants=part, headroom=room, flat_rate=flat_rate, target_usd=targets,
                   da=da, rt=m.loc[times, 'rt'].to_numpy(), tariff_post_utc=post,
                   da_available_utc=da_release.to_numpy())


def as_scheduled(base, flex, rates, participants, room, device):
    if device is None:
        return schedule(base, flex, rates, participants, room)
    tensors = [torch.as_tensor(x, device=device) for x in (base, flex, rates, participants, room)]
    return tuple(x.cpu().numpy() for x in exact_schedule(*tensors))


def selected_config(out_dir=OUT):
    table = pd.read_csv(Path(out_dir) / 'validation.csv')
    chosen = table.loc[table.selected]
    assert len(chosen) == 1 and chosen.iloc[0].objective == table.objective.min()
    row = chosen.iloc[0]
    return {key: (int(row[key]) if key == 'steps' else float(row[key])) for key in CONFIGS[0]}


def upper_tail_cost(costs):
    ordered = np.sort(costs)[::-1]
    mass = len(ordered) * 0.05
    cut = int(mass)
    return (ordered[:cut].sum() + (mass - cut) * ordered[cut]) / mass


def validate(annual, homes, b, f, times, groups, dev, out_dir, smoke=False):
    rows = []
    label_file = market().spread_label_available_utc
    issue = pd.Timestamp('2018-06-30 04:00', tz=TZ)
    for config in CONFIGS:
        scores, dates = [], []
        for day in plan_days(annual, homes, b, f, times, groups, config, dev, period='validation'):
            idx = day['times']
            if label_file.loc[idx].max() >= issue:
                continue
            pos = times.get_indexer(idx)
            assert (pos >= 0).all()
            base = b[:, pos].astype(float) / 1000
            flex = f[:, pos].astype(float) / 1000
            moved, _ = as_scheduled(base, flex, day['rates'][0], day['participants'], day['headroom'], dev)
            load = moved.sum(axis=0)
            cost = settlement(day['purchase'], load, day['da'], day['rt']).sum()
            scores.append((cost, load.max()))
            dates.append(idx[0].tz_convert(TZ).date())
            if smoke:
                break
        costs, peaks = np.asarray(scores).T
        # Fixed, common selection loss. Candidate-specific weights only affect training.
        tail = upper_tail_cost(costs)
        objective = costs.mean() + 0.25 * tail + LAMBDA * peaks.mean()
        rows.append(dict(**config, days=len(costs), first_date=str(dates[0]), last_date=str(dates[-1]),
                         scenario_days=128, households=len(homes), mean_cost_usd=costs.mean(),
                         cvar95_usd=tail, mean_peak_kw=peaks.mean(), objective=objective))
    table = pd.DataFrame(rows)
    table['selected'] = False
    table.loc[table.objective.idxmin(), 'selected'] = True
    table.to_csv(out_dir / 'validation.csv', index=False)
    return selected_config(out_dir)


def replay_from_hourly_schedules(homes, base_wh, flex_wh, hourly_bilevel, elapsed=0.0, device=None):
    test_times = HOURS[HOURS >= TEST]
    ctx = pd.read_parquet(ROOT / "data/processed/context.parquet").set_index("timestamp_utc")
    home_room = np.maximum(0.05, 3.0 * homes.development_flexible_wh.to_numpy() / 1000.0 / (HOURS < CUTOFF).sum())
    participants, _ = load_scenarios(homes.index, np.zeros(len(homes), dtype=bool))["standard"]

    choice = json.loads((ROOT / "outputs/tariff_contest/choice.json").read_text())
    flat_rate = float(choice["test_flat"])
    orig_rates = pd.read_parquet(ROOT / "outputs/policy/hourly.parquet").query(
        "policy == 'optimized' and forecast == 'weather' and response == 'standard'"
    ).set_index("timestamp_utc").sort_index().rate_usd_kwh
    chosen_rates = pd.read_parquet(ROOT / "outputs/tariff_contest/hourly.parquet")
    r_heur = chosen_rates.loc[
        (chosen_rates.period == "test") & (chosen_rates.rule == choice["selected"]) & (chosen_rates.arm == "challenger")
    ].set_index("timestamp_utc").sort_index().rate_usd_kwh
    hb = hourly_bilevel.set_index("timestamp_utc").sort_index()
    pd.testing.assert_index_equal(hb.index, test_times, check_names=False)

    clock_test = test_times.tz_convert(TZ)
    day_groups = list(pd.Series(np.arange(len(test_times)), index=test_times).groupby(clock_test.date))
    daily_rows = []
    bill_acc = {pol: {} for pol in ("flat", "original_tariff", "transferred_heuristic", STOCH, RIDGE)}

    for date, pos_ser in day_groups:
        pos = pos_ser.to_numpy()
        idx = test_times[pos]
        n_h = len(pos)
        b_day = base_wh[:, pos].astype(np.float64) / 1000.0
        f_day = flex_wh[:, pos].astype(np.float64) / 1000.0
        da_d = ctx.loc[idx, "da_usd_mwh"].to_numpy() / 1000.0
        rt_d = ctx.loc[idx, "rt_usd_mwh"].to_numpy() / 1000.0
        q_d = hb.loc[idx, "ridge_weather_kwh"].to_numpy()
        ro_d = orig_rates.loc[idx].to_numpy()
        rh_d = r_heur.loc[idx].to_numpy()
        r_bil = hb.loc[idx, "bilevel_rate_usd_kwh"].to_numpy()
        q_stoch = hb.loc[idx, "stochastic_purchase_kwh"].to_numpy()

        ym = date.strftime("%Y-%m")
        ref_bill = b_day.sum(axis=1) * flat_rate
        for pol, r_vec, q_vec in [
            ("flat", np.full(n_h, flat_rate), q_d),
            ("original_tariff", ro_d, q_d),
            ("transferred_heuristic", rh_d, q_d),
            (STOCH, r_bil, q_stoch),
            (RIDGE, hb.loc[idx, "ridge_rate_usd_kwh"].to_numpy(), q_d),
        ]:
            if pol == "flat":
                moved, sh_kwh = b_day, 0.0
            else:
                moved, out_mat = as_scheduled(b_day, f_day, r_vec, participants, home_room, device)
                sh_kwh = float(out_mat.sum())
            port_ld = moved.sum(axis=0)
            cost = float(settlement(q_vec, port_ld, da_d, rt_d).sum())
            # Pair purchases on identical deliveries to isolate the Stage 1 hedge.
            hedge_saving = float(((q_vec - q_d) * (rt_d - da_d)).sum())
            daily_rows.append(dict(policy=pol, date=str(date), peak_kw=float(port_ld.max()),
                                   hedge_saving_usd=hedge_saving, cost_usd=cost, shifted_kwh=sh_kwh))
            gross = moved @ r_vec
            prev_g, prev_r = bill_acc[pol].get(ym, (np.zeros(len(homes)), np.zeros(len(homes))))
            bill_acc[pol][ym] = (prev_g + gross, prev_r + ref_bill)

    ddf = pd.DataFrame(daily_rows)
    flat_pk = ddf[ddf.policy == "flat"].set_index("date").peak_kw
    orig_pk = ddf[ddf.policy == "original_tariff"].set_index("date").peak_kw
    orig_net = sum(float(protected_bill(gr, rf, 0.02)[0].sum()) for gr, rf in bill_acc["original_tariff"].values())

    out_rows = []
    for pol, g in ddf.groupby("policy", sort=False):
        net_tot, reb_tot, ref_tot = 0.0, 0.0, 0.0
        hh_months, reb_months = 0, 0
        for ym, (gr, rf) in bill_acc[pol].items():
            net, reb = protected_bill(gr, rf, 0.02)
            assert np.all(net <= 1.02 * rf + 1e-8)
            net_tot += float(net.sum())
            reb_tot += float(reb.sum())
            ref_tot += float(rf.sum())
            hh_months += len(gr)
            reb_months += int((reb > 1e-9).sum())
        pk_cut_vs_flat = (flat_pk - g.set_index("date").peak_kw).to_numpy()
        pk_cut_vs_orig = (orig_pk - g.set_index("date").peak_kw).to_numpy()
        lo, hi = block_ci(pk_cut_vs_flat) if pol != "flat" else (0.0, 0.0)
        hedge_ci = block_ci(g.hedge_saving_usd) * len(g)
        out_rows.append(dict(
            homes=len(homes), policy=pol, purchase_rule='quanto' if pol == STOCH else 'ridge_weather', days=len(g), household_months=hh_months,
            rebated_months=reb_months,
            max_peak_kw=float(g.peak_kw.max()),
            mean_daily_peak_kw=float(g.peak_kw.mean()),
            daily_peak_cut_vs_flat_kw=float(pk_cut_vs_flat.mean()),
            daily_peak_cut_vs_orig_kw=float(pk_cut_vs_orig.mean()),
            peak_cut_ci95_lo=lo, peak_cut_ci95_hi=hi,
            shifted_kwh=float(g.shifted_kwh.sum()),
            wholesale_cost_usd=float(g.cost_usd.sum()),
            cvar95_daily_wholesale_cost_usd=upper_tail_cost(g.cost_usd),
            fixed_schedule_hedge_saving_vs_ridge_usd=float(g.hedge_saving_usd.sum()),
            hedge_saving_ci95_lo_usd=hedge_ci[0], hedge_saving_ci95_hi_usd=hedge_ci[1],
            net_customer_payments_usd=net_tot,
            extra_customer_charges_vs_flat_usd=net_tot - ref_tot,
            extra_customer_charges_vs_orig_usd=net_tot - orig_net,
            rebate_usd=reb_tot,
            supplier_margin_usd=net_tot - float(g.cost_usd.sum()),
            seconds=elapsed,
        ))
    return pd.DataFrame(out_rows)


def run_optimization(device, out_dir, smoke=False):
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    homes, b, f, dev_times = read_development()
    annual = pd.read_parquet(ROOT / 'data/citywide/annual_hourly.parquet').set_index('timestamp_utc')
    annual = annual.filter(like='_baseline_wh').sum(axis=1) / 1000
    groups = np.zeros(len(homes), dtype=int)
    args = (annual, homes, b, f, dev_times, groups)
    cfg = validate(*args, device, out_dir, smoke=smoke)
    hourly = []
    risk = plan_days(*args, cfg, device)
    point = plan_days(*args, cfg, device, procurement='ridge_weather')
    for d, p in zip(risk, point, strict=True):
        rows = d['ledger'].copy()
        rows['tariff_post_utc'] = d['tariff_post_utc']
        rows['da_available_utc'] = d['da_available_utc']
        rows['stochastic_purchase_kwh'] = d['purchase']
        rows['ridge_rate_usd_kwh'] = p['rates'][0]
        rows['bilevel_rate_usd_kwh'] = d['rates'][0]
        rows['quanto_shifted_prediction_kwh'] = d['predicted_load'][0]
        rows['ridge_shifted_prediction_kwh'] = p['predicted_load'][0]
        hourly.append(rows)
        if smoke:
            break
    hb = pd.concat(hourly).reset_index()
    hb.to_parquet(out_dir / 'citywide_bilevel_hourly.parquet', index=False, compression='zstd')
    if smoke:
        return
    del args, risk, point, b, f
    homes, base, flex, _ = read_inputs()
    with threadpool_limits(limits=2):
        summary = replay_from_hourly_schedules(homes, base, flex, hb, device=device)
    summary['seconds'] = time.perf_counter() - t0
    summary.to_csv(out_dir / 'citywide_12854_bilevel_summary.csv', index=False)
    print(summary[['policy', 'mean_daily_peak_kw', 'wholesale_cost_usd', 'net_customer_payments_usd',
                   'rebated_months']].to_string(index=False))


def check_issue_invariance(annual, reference):
    """Replace every unavailable meter, weather and price at a decision with sentinels."""
    from unittest.mock import patch

    weather = weather_context()
    prices = market()
    for day in ('2018-07-01', '2018-11-04'):
        start = pd.Timestamp(day, tz=TZ)
        forecast_day = reference.index[(reference.index >= start) &
                                       (reference.index < start + pd.DateOffset(days=1))]
        issue = reference.loc[forecast_day, 'purchase_issue_utc'].iloc[0]
        altered = annual.copy()
        # Meter values are released at the end of their delivery hour.
        late_meter = HOURS + pd.Timedelta(hours=1) > issue
        altered.loc[late_meter] += 1e5
        w = weather.copy()
        w.loc[late_meter, ['temp_c', 'dewpoint_c']] = -200
        w.loc[w.assumed_available_utc > issue, ['forecast_temp_c', 'forecast_dewpoint_c']] = 200
        tape = prices.copy()
        tape.loc[tape.da_file_available_utc > issue, 'da'] = 1e4
        tape.loc[tape.spread_label_available_utc > issue, 'rt'] = -1e4
        assert (tape.loc[forecast_day, 'da'] == 1e4).all()
        with patch.object(sys.modules[__name__], 'weather_context', return_value=w), \
                patch.object(sys.modules[__name__], 'market', return_value=tape):
            replay, _ = stage_one(altered)
        for key in ('ridge_weather_kwh', 'quanto_purchase_kwh'):
            np.testing.assert_array_equal(replay.loc[forecast_day, key], reference.loc[forecast_day, key])


def check_purchase_ledger(saved, refit):
    """Require exact order reuse within the ledger and verify the independent fit."""
    if not saved.index.is_unique or not refit.index.is_unique or refit.empty:
        raise ValueError("Expected one purchase per physical hour")
    for frame in (saved, refit):
        if not np.isfinite(frame.quanto_purchase_kwh).all():
            raise ValueError("Non-finite purchase quantity")
    # These values were written in the same run. A one-ULP edit must fail.
    pd.testing.assert_series_equal(
        saved.stochastic_purchase_kwh, saved.quanto_purchase_kwh,
        check_names=False, check_exact=True,
    )
    # A refit with another BLAS backend can vary in the last bits. Keep the
    # original bound on the *whole* fitted frame, including the purchase.
    refit = refit.astype({key: saved[key].dtype for key in refit.select_dtypes(include=['datetimetz'])})
    pd.testing.assert_frame_equal(saved[refit.columns], refit, check_freq=False, rtol=0, atol=1e-9)
    return float((saved.quanto_purchase_kwh - refit.quanto_purchase_kwh).abs().max())


def check(out_dir, device, *, optimizer=None):
    engine = sys.modules[__name__] if optimizer is None else optimizer
    homes, base_wh, flex_wh, annual = read_inputs()
    hb = pd.read_parquet(out_dir / 'citywide_bilevel_hourly.parquet').set_index('timestamp_utc')
    saved = pd.read_csv(out_dir / 'citywide_12854_bilevel_summary.csv')
    actual = annual.filter(like='_baseline_wh').sum(axis=1) / 1000
    q, _ = engine.stage_one(actual)
    engine.check_issue_invariance(actual, q)
    discrepancy = check_purchase_ledger(hb, q)
    print(f'Exact reuse of {len(q):,} saved orders. Maximum refit difference {discrepancy:.4g} kWh.')
    assert (hb.purchase_issue_utc < hb.da_available_utc).all()
    assert (hb.da_available_utc <= hb.tariff_post_utc).all()
    assert ((hb.tariff_post_utc - hb.purchase_issue_utc) == pd.Timedelta(hours=12)).all()
    assert (hb.purchase_issue_utc.dt.tz_convert(TZ).dt.hour == 4).all()
    assert (hb.tariff_post_utc.dt.tz_convert(TZ).dt.hour == 16).all()
    flat = json.loads((ROOT / 'outputs/tariff_contest/choice.json').read_text())['test_flat']
    day = hb.index.tz_convert(TZ).date
    for prefix, rate in [('quanto','bilevel_rate_usd_kwh'), ('ridge','ridge_rate_usd_kwh')]:
        assert hb[rate].between(0.35 * flat, 2.25 * flat).all()
        payments = hb[rate] * hb[prefix + '_shifted_prediction_kwh']
        np.testing.assert_allclose(payments.groupby(day).sum(), (flat*q.ridge_weather_kwh).groupby(day).sum(),
                                   rtol=0, atol=1e-6)
    with threadpool_limits(limits=2):
        repl = engine.replay_from_hourly_schedules(homes, base_wh, flex_wh, hb.reset_index(),
                                                   elapsed=float(saved.seconds.iloc[0]))
    pd.testing.assert_frame_equal(repl, saved, check_exact=False, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(repl.rebated_months, saved.rebated_months)
    assert (saved.household_months == 77124).all() and (saved.homes == 12854).all()
    validation = pd.read_csv(out_dir / 'validation.csv')
    assert (validation.days == 60).all() and (validation.last_date == '2018-06-29').all()
    assert (validation.first_date == '2018-05-01').all()
    assert (validation.scenario_days == 128).all() and (validation.households == len(homes)).all()
    pd.testing.assert_frame_equal(validation[list(engine.CONFIGS[0])], pd.DataFrame(engine.CONFIGS))
    np.testing.assert_allclose(validation.objective,
                               validation.mean_cost_usd + 0.25 * validation.cvar95_usd +
                               LAMBDA * validation.mean_peak_kw, rtol=0, atol=1e-7)
    config = engine.selected_config(out_dir)
    development = read_development()
    groups = np.zeros(len(homes), dtype=int)
    # Independently reissue the first day, including both selection and exact
    # shifted-load calibration, before validating the full household ledger.
    for procurement, col in [('quanto', 'bilevel_rate_usd_kwh'), ('ridge_weather', 'ridge_rate_usd_kwh')]:
        plan = next(engine.plan_days(actual, *development, groups, config, device, procurement=procurement))
        np.testing.assert_allclose(hb.loc[plan['times'], col], plan['rates'][0], rtol=0, atol=1e-8)
    del development
    # Verify GPU household-hour outputs with the independent CPU LP, including
    # the repeated hour on the fall DST transition and every published test day.
    room = np.maximum(.05, 3 * homes.development_flexible_wh.to_numpy() / 1000 / (HOURS < CUTOFF).sum())
    part = load_scenarios(homes.index, np.zeros(len(homes), dtype=bool))['standard'][0]
    for _, pos in pd.Series(np.arange(len(hb)), index=day).groupby(level=0):
        ii = pos.to_numpy()
        b, f = base_wh[:, ii].astype(float)/1000, flex_wh[:, ii].astype(float)/1000
        for rates in (hb.bilevel_rate_usd_kwh.iloc[ii].to_numpy(), hb.ridge_rate_usd_kwh.iloc[ii].to_numpy()):
            exact = engine.as_scheduled(b, f, rates, part, room, device)
            for result, oracle in zip(exact, schedule(b, f, rates, part, room)):
                np.testing.assert_allclose(result, oracle, rtol=0, atol=1e-6)
    print('Verified both purchase clocks, 184 daily shifted-payment constraints, '
          '77,124 household-months and exact household-hour LP settlements.')


def reference_name(version):
    """Both reference runs used CPUs. Their PyTorch distributions differ."""
    return "citywide_cu132" if version.endswith("+cu132") else "citywide"


def destination(check_only, optimizer, version):
    if optimizer is not None:
        return optimizer.OUT
    if check_only:
        return ROOT / "outputs/validation" / reference_name(version)
    return ROOT / "build" / reference_name(version)


def main(default_output=None, *, optimizer=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='auto', choices=('auto', 'cpu', 'cuda'))
    parser.add_argument('--output', type=Path, default=default_output)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.output is None:
        args.output = destination(args.check, optimizer, torch.__version__)
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available()
                          else 'cpu' if args.device == 'auto' else args.device)
    if args.check:
        check(args.output, device, optimizer=optimizer)
    else:
        out = args.output / 'smoke' if args.smoke else args.output
        engine = sys.modules[__name__] if optimizer is None else optimizer
        engine.run_optimization(device, out, args.smoke)


if __name__ == '__main__':
    main()
