"""Group retail tariffs, coincident off-peak ramps and household bill protection in NYC."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .citywide import read_inputs
from .forecast import CITYWIDE_K, REFIT_END, SEED, citywide_group_tables
from .ingest import HOURS, ROOT, TZ
from .pricing import schedule, settlement
from .simulate import load_scenarios
from .tariff_followers import exact_schedule
from .tariff_inputs import read_development

OUT = ROOT / 'outputs/tariff_economics'
BILEVEL = ROOT / 'outputs/citywide_bilevel'
DRAWS = 400
METRICS = {
    'mean_daily_max_kw': ('peak_kw', 'mean'),
    'absolute_peak_kw': ('peak_kw', 'max'),
    'mean_offpeak_ramp_kw_per_h': ('offpeak_ramp_kw_per_h', 'mean'),
    'mean_secondary_rebound_ramp_kw_per_h': ('secondary_rebound_ramp_kw_per_h', 'mean'),
    'max_secondary_rebound_ramp_kw_per_h': ('secondary_rebound_ramp_kw_per_h', 'max'),
    'procurement_cost_usd': ('cost_usd', 'sum'),
    'gross_customer_bills_usd': ('gross_usd', 'sum'),
}


def daily_posts(plan, group_count, period):
    times = pd.DatetimeIndex(plan['times'])
    prices = np.asarray(plan['rates'])
    shifted = np.asarray(plan['predicted_load'])
    targets = np.asarray(plan['target_usd'])
    flat = float(plan['flat_rate'])
    assert prices.shape == shifted.shape == (group_count, len(times))
    assert ((prices >= .35 * flat - 1e-10) & (prices <= 2.25 * flat + 1e-10)).all()
    np.testing.assert_allclose((prices * shifted).sum(axis=1), targets, atol=1e-6, rtol=0)
    return pd.DataFrame(dict(period=period, timestamp_utc=np.tile(times, group_count),
                             purchase_issue_utc=plan['ledger'].purchase_issue_utc.iloc[0],
                             da_available_utc=np.tile(plan['da_available_utc'], group_count),
                             post_utc=plan['tariff_post_utc'],
                             k=group_count, cluster=np.repeat(np.arange(group_count), len(times)),
                             rate_usd_kwh=prices.ravel(), predicted_shifted_kwh=shifted.ravel(),
                             target_daily_usd=np.repeat(targets, len(times)), flat_usd_kwh=flat,
                             purchase_kwh=np.tile(plan['purchase'], group_count)))


def realize(base, flex, plan, groups, device):
    tensor = lambda x: torch.as_tensor(x, device=device)
    rates = tensor(plan['rates'])
    labels = tensor(groups.astype(np.int64))
    b = tensor(base.astype(np.float64) / 1000)
    f = tensor(flex.astype(np.float64) / 1000)
    delivered, _ = exact_schedule(b, f, rates, tensor(plan['participants']),
                                  tensor(plan['headroom']), groups=labels)
    torch.testing.assert_close(delivered.sum(1), b.sum(1), atol=1e-8, rtol=0)
    moved = delivered.sum(0).cpu().numpy()
    dates = pd.DatetimeIndex(plan['times'])
    return pd.DataFrame(dict(timestamp_utc=dates, k=rates.shape[0],
                             baseline_kwh=b.sum(0).cpu().numpy(), delivered_kwh=moved,
                             cost_usd=settlement(plan['purchase'], moved, plan['da'], plan['rt']),
                             gross_usd=(delivered * rates[labels]).sum(0).cpu().numpy()))


def construct_panels(development, groups, device, selection_dir):
    from .citywide_bilevel import plan_days, selected_config

    homes, base, flex, annual = read_inputs()
    pd.testing.assert_index_equal(homes.index, groups.index)
    annual_kwh = annual.filter(like='_baseline_wh').sum(axis=1) / 1000
    test_times = HOURS[HOURS >= pd.Timestamp('2018-07-01', tz=TZ)]
    config = selected_config(selection_dir)
    posts, physical = [], []
    for period in ('validation', 'test'):
        for k in CITYWIDE_K:
            label = 'validation_k' if period == 'validation' else 'k'
            members = groups[f'{label}{k}'].to_numpy()
            for plan in plan_days(annual_kwh, *development, members, config, device,
                                  period=period, procurement='quanto'):
                times = pd.DatetimeIndex(plan['times'])
                if period == 'validation' and times[-1] >= REFIT_END:
                    continue
                posts.append(daily_posts(plan, k, period))
                if period == 'test':
                    first = test_times.get_loc(times[0])
                    sl = slice(first, first + len(times))
                    assert test_times[sl].equals(times)
                    physical.append(realize(base[:, sl], flex[:, sl], plan, members, device))
            print(f'Posted {period} tariffs for K={k}.', flush=True)
    return pd.concat(posts, ignore_index=True), pd.concat(physical, ignore_index=True)


def portfolio_days(physical):
    days = []
    for k, frame in physical.groupby('k'):
        hourly = frame.set_index('timestamp_utc').sort_index()
        civil = hourly.index.tz_convert(TZ)
        # Positive one-physical-hour ramps ending outside 07:00-21:59 local time.
        # Subtract the same unshifted ramp to isolate the increment caused by shifting.
        offpeak = (civil.hour < 7) | (civil.hour >= 22)
        ramp = hourly.delivered_kwh.diff()
        hourly['offpeak_ramp_kw_per_h'] = ramp.clip(lower=0).where(offpeak, 0)
        hourly['secondary_rebound_ramp_kw_per_h'] = (
            (ramp - hourly.baseline_kwh.diff()).clip(lower=0).where(offpeak, 0))
        result = hourly.groupby(civil.strftime('%Y-%m-%d')).agg(
            peak_kw=('delivered_kwh', 'max'), baseline_peak_kw=('baseline_kwh', 'max'),
            offpeak_ramp_kw_per_h=('offpeak_ramp_kw_per_h', 'max'),
            secondary_rebound_ramp_kw_per_h=('secondary_rebound_ramp_kw_per_h', 'max'),
            cost_usd=('cost_usd', 'sum'), gross_usd=('gross_usd', 'sum'))
        result['k'] = k
        days.append(result.rename_axis('day').reset_index())
    return pd.concat(days, ignore_index=True)


def cluster_summary(days, groups):
    by_k = {k: g.set_index('day').sort_index() for k, g in days.groupby('k')}
    n = len(by_k[1])
    rng = np.random.default_rng(SEED)
    starts = rng.integers(n, size=(DRAWS, (n + 6) // 7))
    blocks = ((starts[:, :, None] + np.arange(7)) % n).reshape(DRAWS, -1)[:, :n]
    rows = []
    for k, frame in by_k.items():
        pd.testing.assert_index_equal(frame.index, by_k[1].index)
        counts = groups[f'k{k}'].value_counts()
        r = dict(k=k, households=len(groups), smallest_cluster=int(counts.min()),
                 largest_cluster=int(counts.max()), days=n)
        for name, (col, stat) in METRICS.items():
            v, uniform = (data[col].to_numpy() for data in (frame, by_k[1]))
            reduce = getattr(np, stat)
            sample = reduce(v[blocks], axis=1)
            contrast = sample - reduce(uniform[blocks], axis=1)
            r[name] = reduce(v)
            r[name+'_lo95'], r[name+'_hi95'] = np.quantile(sample, [.025, .975])
            r[name+'_vs_uniform'] = reduce(v) - reduce(uniform)
            r[name+'_vs_uniform_lo95'], r[name+'_vs_uniform_hi95'] = np.quantile(contrast, [.025, .975])
        rows.append(r)
    return pd.DataFrame(rows)


def verify_posts(posts, group_counts=CITYWIDE_K):
    assert posts.notna().all().all()
    assert (posts.purchase_issue_utc < posts.da_available_utc).all()
    assert (posts.da_available_utc <= posts.post_utc).all()
    assert (posts.purchase_issue_utc.dt.tz_convert(TZ).dt.hour == 4).all()
    assert (posts.post_utc.dt.tz_convert(TZ).dt.hour == 16).all()
    prior_day = posts.timestamp_utc.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize() - pd.Timedelta(days=1)
    assert (posts.post_utc.dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize() == prior_day).all()
    for period, rates in posts.groupby('period'):
        keys = ['k', 'cluster', 'timestamp_utc']
        assert not rates.duplicated(keys).any()
        assert set(rates.k) == set(group_counts)
        times = pd.DatetimeIndex(rates.timestamp_utc.unique()).sort_values()
        expected = HOURS[(HOURS >= pd.Timestamp('2018-05-01', tz=TZ)) & (HOURS < REFIT_END)
                         ] if period == 'validation' else HOURS[HOURS >= pd.Timestamp('2018-07-01', tz=TZ)]
        assert times.equals(expected)
        assert len(rates) == sum(group_counts) * len(times)
        assert rates.groupby('timestamp_utc').purchase_kwh.nunique().max() == 1
        by_day = rates.assign(date=rates.timestamp_utc.dt.tz_convert(TZ).dt.date,
                              payment=rates.rate_usd_kwh * rates.predicted_shifted_kwh)
        agg = by_day.groupby(['k', 'cluster', 'date']).agg(
            payment=('payment', 'sum'), target=('target_daily_usd', 'first'))
        np.testing.assert_allclose(agg.payment, agg.target, atol=1e-6, rtol=0)
        assert rates.rate_usd_kwh.between(.35*rates.flat_usd_kwh-1e-10, 2.25*rates.flat_usd_kwh+1e-10).all()


def verify_meter_schedules(groups, posts, physical, validation_physical=None):
    """Rebuild predicted group payments and test deliveries with the independent CPU LP."""
    from .citywide_bilevel import profiles, stage_one

    homes, development, dev_flex, dev_times = read_development()
    _, baseline, flexible, annual = read_inputs()
    annual_kwh = annual.filter(like='_baseline_wh').sum(axis=1) / 1000
    context = pd.read_parquet(ROOT/'data/processed/context.parquet').set_index('timestamp_utc')
    participants = load_scenarios(homes.index, np.zeros(len(homes), bool))['standard'][0]
    for period, quotes in posts.groupby('period'):
        ledger, _ = stage_one(annual_kwh, period)
        shares, flex_shares, room = profiles(development, dev_flex, dev_times, period)
        for k, arm in quotes.groupby('k'):
            labels = groups[('validation_k' if period == 'validation' else 'k') + str(k)]
            rates = arm.pivot(index='timestamp_utc', columns='cluster', values='rate_usd_kwh')
            projected = arm.pivot(index='timestamp_utc', columns='cluster', values='predicted_shifted_kwh')
            targets = arm.pivot(index='timestamp_utc', columns='cluster', values='target_daily_usd')
            flat = arm.flat_usd_kwh.unique().item()
            np.testing.assert_allclose(arm.loc[arm.cluster == 0].set_index('timestamp_utc').purchase_kwh,
                                       ledger.quanto_purchase_kwh, atol=1e-7, rtol=0)
            members = [np.flatnonzero(labels == i) for i in range(k)]
            metered = physical if period == 'test' else validation_physical
            realized_base, realized_flex = (baseline, flexible) if period == 'test' else (development, dev_flex)
            if metered is not None:
                actual = metered.loc[metered.k == k].set_index('timestamp_utc').sort_index()
                meter_times = HOURS[HOURS >= pd.Timestamp('2018-07-01', tz=TZ)] if period == 'test' else dev_times
            for _, day in rates.groupby(rates.index.tz_convert(TZ).date):
                idx = day.index
                wall = idx.tz_convert(TZ)
                cell = wall.hour.to_numpy() + 24 * int(wall[0].weekday() >= 5)
                point = ledger.ridge_weather_kwh.loc[idx].to_numpy()
                expected = projected.loc[idx].to_numpy()
                target = targets.loc[idx].iloc[0].to_numpy()
                load = np.zeros(len(idx))
                gross = np.zeros(len(idx))
                if metered is not None:
                    start = meter_times.get_loc(idx[0])
                    sl = slice(start, start + len(idx))
                for j, ix in enumerate(members):
                    price = day[j].to_numpy()
                    b = shares[np.ix_(ix, cell)] * point
                    f = flex_shares[np.ix_(ix, cell)] * point
                    moved, _ = schedule(b, f, price, participants[ix], room[ix])
                    np.testing.assert_allclose(moved.sum(axis=0), expected[:, j], atol=1e-6, rtol=0)
                    np.testing.assert_allclose(b.sum() * flat, target[j], atol=1e-6, rtol=0)
                    if metered is not None:
                        real, _ = schedule(realized_base[ix, sl].astype(float) / 1000,
                                           realized_flex[ix, sl].astype(float) / 1000, price,
                                           participants[ix], room[ix])
                        group_load = real.sum(axis=0)
                        load += group_load
                        gross += group_load * price
                if metered is not None:
                    np.testing.assert_allclose(load, actual.delivered_kwh.loc[idx], atol=1e-6, rtol=0)
                    np.testing.assert_allclose(gross, actual.gross_usd.loc[idx], atol=1e-6, rtol=0)
                    np.testing.assert_allclose(actual.baseline_kwh.loc[idx], annual_kwh.loc[idx], atol=1e-6, rtol=0)
                    cost = settlement(ledger.quanto_purchase_kwh.loc[idx], load,
                                      context.da_usd_mwh.loc[idx]/1000, context.rt_usd_mwh.loc[idx]/1000)
                    np.testing.assert_allclose(actual.cost_usd.loc[idx], cost, atol=1e-6, rtol=0)


def check(out, selection_dir, replay=False, device="cpu"):
    from .tariff_contracts import check_contracts
    groups, shape = citywide_group_tables(*read_development())
    pd.testing.assert_frame_equal(groups, pd.read_parquet(out/'household_clusters.parquet'))
    pd.testing.assert_frame_equal(shape, pd.read_parquet(out/'pretest_features.parquet'))
    posts = pd.read_parquet(out/'posted_group_rates.parquet')
    verify_posts(posts)
    physical = pd.read_parquet(out/'portfolio_hourly.parquet')
    assert len(physical) == 4417 * len(CITYWIDE_K)
    days = portfolio_days(physical)
    pd.testing.assert_frame_equal(days, pd.read_csv(out/'daily.csv'), atol=1e-8, rtol=0)
    numbers = cluster_summary(days, groups)
    pd.testing.assert_frame_equal(numbers, pd.read_csv(out/'cluster_tariffs.csv'), atol=1e-7, rtol=0)
    ledger = pd.read_parquet(out/'household_months.parquet')
    contracts, equity = (pd.read_csv(out/f) for f in ('protection_contracts.csv', 'borough_equity.csv'))
    check_contracts(contracts, equity, ledger)
    universe = contracts.query("cohort == 'citywide' and enrollment == 'opt_out_universal' and contract == 'unprotected'").sort_values('k')
    np.testing.assert_allclose(universe.net_receipts_usd, numbers.gross_customer_bills_usd, atol=.001, rtol=0)
    np.testing.assert_allclose(universe.procurement_cost_usd, numbers.procurement_cost_usd, atol=.001, rtol=0)
    uniform_hours = pd.read_parquet(selection_dir/'citywide_bilevel_hourly.parquet').set_index('timestamp_utc')
    issued = posts.query("period == 'test' and k == 1").set_index('timestamp_utc')
    pd.testing.assert_index_equal(issued.index, uniform_hours.index)
    np.testing.assert_allclose(issued.rate_usd_kwh, uniform_hours.bilevel_rate_usd_kwh, atol=1e-7, rtol=0)
    np.testing.assert_allclose(issued.purchase_kwh, uniform_hours.stochastic_purchase_kwh, atol=1e-7, rtol=0)
    uniform = pd.read_csv(selection_dir/'citywide_12854_bilevel_summary.csv').set_index('policy').loc[
        'citywide_neutral_bilevel_stochastic']
    np.testing.assert_allclose(uniform.mean_daily_peak_kw, numbers.iloc[0].mean_daily_max_kw, rtol=0, atol=.001)
    if replay:
        from .tariff_contracts import run_contracts
        verify_meter_schedules(groups, posts, physical)
        rebuilt = run_contracts(posts, groups, issued.flat_usd_kwh.unique().item(), device=device, draws=DRAWS)
        for fresh, published in zip(rebuilt, (contracts, equity, ledger), strict=True):
            pd.testing.assert_frame_equal(fresh, published, check_dtype=False, atol=1e-6, rtol=0)
    print('Verified assignments, clocks, group payment targets, uniform replay, block intervals and household contracts.')


def ramp_trial(period, weight, data, groups, device, config):
    from .citywide_bilevel import plan_days, market

    development, base, flex, annual = data
    labels = groups['validation_k8' if period == 'validation' else 'k8'].to_numpy()
    valid = period == 'validation'
    meters = development[1:3] if valid else (base, flex)
    times = development[-1] if valid else HOURS[HOURS >= pd.Timestamp('2018-07-01', tz=TZ)]
    cutoff = pd.Timestamp('2018-06-30 04:00', tz=TZ)
    quotes, physical, released = [], [], []
    label_clocks = market().spread_label_available_utc if valid else None
    for plan in plan_days(annual, *development, labels, dict(config, steps=160, ramp_weight=weight),
                          device, period=period):
        idx = plan['times']
        positions = times.get_indexer(idx)
        assert (positions >= 0).all()
        quotes.append(daily_posts(plan, 8, period))
        physical.append(realize(meters[0][:, positions], meters[1][:, positions], plan, labels, device))
        if valid and label_clocks.loc[idx].max() < cutoff:
            released.extend(idx)
    panel = pd.concat(physical, ignore_index=True)
    scores = portfolio_days(panel.loc[panel.timestamp_utc.isin(released)]) if valid else portfolio_days(panel)
    return pd.concat(quotes, ignore_index=True), panel, scores


def check_ramp(out, reference_dir):
    from .citywide_bilevel import market
    groups = citywide_group_tables(*read_development())[0]
    quotes = pd.read_parquet(out/'posted_group_rates.parquet')
    physical = pd.read_parquet(out/'portfolio_hourly.parquet')
    val = pd.read_csv(out/'validation.csv')
    dev = pd.read_parquet(out/'validation_hourly.parquet')
    cut = pd.Timestamp('2018-06-30 04:00', tz=TZ)
    label_clocks = market().spread_label_available_utc
    for row in val.itertuples():
        frame = dev[dev.ramp_weight == row.ramp_weight].copy()
        wall = frame.timestamp_utc.dt.tz_convert(TZ).dt.date
        labels = frame.timestamp_utc.map(label_clocks)
        daily = portfolio_days(frame[labels.groupby(wall).transform('max') < cut])
        np.testing.assert_allclose(row.mean_rebound_kw_h, daily.secondary_rebound_ramp_kw_per_h.mean())
        assert row.days == len(daily)
    assert val.selected.sum() == 1 and val.selected.idxmax() == val.mean_rebound_kw_h.idxmin()
    verify_posts(quotes, group_counts=(8,))
    assert len(physical) == 4417 and not physical.timestamp_utc.duplicated().any()
    chosen = val.loc[val.selected, 'ramp_weight'].item()
    verify_meter_schedules(groups, quotes, physical, dev[dev.ramp_weight == chosen])
    expected = pd.read_csv(out/'comparison.csv')
    actual = ramp_summary(physical, groups, reference_dir)
    pd.testing.assert_index_equal(actual.columns, expected.columns)
    # The scratch run independently optimizes the historical uniform and K=8
    # reference tariffs. Their six-month gross bill totals and bootstrap
    # contrasts can differ below the reporting precision of one cent.
    gross = [c for c in actual if c.startswith('gross_customer_bills_usd')]
    pd.testing.assert_frame_equal(actual[gross], expected[gross], atol=0.005, rtol=0)
    pd.testing.assert_frame_equal(actual.drop(columns=gross), expected.drop(columns=gross),
                                  atol=1e-7, rtol=1e-10)


def ramp_summary(physical, groups, reference_dir):
    refs = pd.read_parquet(reference_dir/'portfolio_hourly.parquet')
    uniform = refs[refs.k == 1]
    rows = []
    for arm, panel in [('unregularized', refs[refs.k == 8]), ('ramp_regularized', physical)]:
        both = pd.concat([uniform, panel], ignore_index=True)
        rows.append(cluster_summary(portfolio_days(both), groups).query('k == 8').assign(arm=arm))
    return pd.concat(rows, ignore_index=True)


def run_ramp(args):
    from .citywide_bilevel import selected_config
    out = args.output
    if args.check:
        if args.device == 'cuda':
            raise ValueError("The ramp ledger check uses the CPU. Omit --device or choose cpu.")
        return check_ramp(out, args.reference_dir)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    out.mkdir(parents=True, exist_ok=True)
    development = read_development()
    groups = citywide_group_tables(*development)[0]
    homes, base, flex, annual = read_inputs()
    pd.testing.assert_index_equal(homes.index, groups.index)
    data = (development, base, flex, annual.filter(like='_baseline_wh').sum(axis=1) / 1000)
    config = selected_config(args.selection_dir)
    # Positive ramp weights in dollars per squared hourly kW. Minimize mean realized
    # off-peak rebound on released validation days, ascending weight breaks ties.
    rows, trials = [], {}
    for weight in (0.00001, 0.0001):
        posted, hourly, days = ramp_trial('validation', weight, data, groups, device, config)
        trials[weight] = (posted, hourly.assign(ramp_weight=weight))
        rows.append(dict(ramp_weight=weight, days=len(days),
                         mean_rebound_kw_h=days.secondary_rebound_ramp_kw_per_h.mean()))
    table = pd.DataFrame(rows)
    table['selected'] = table.index == table.mean_rebound_kw_h.idxmin()
    table.to_csv(out/'validation.csv', index=False)
    chosen = table.loc[table.selected, 'ramp_weight'].item()
    posts, physical, _ = ramp_trial('test', chosen, data, groups, device, config)
    pd.concat([trials[chosen][0], posts]).to_parquet(out/'posted_group_rates.parquet', index=False)
    pd.concat([t[1] for t in trials.values()]).to_parquet(out/'validation_hourly.parquet', index=False)
    physical.to_parquet(out/'portfolio_hourly.parquet', index=False)
    ramp_summary(physical, groups, args.reference_dir).to_csv(out/'comparison.csv', index=False)
    (out/'run.json').write_text(json.dumps(dict(device=device, steps=160, dtype='float64',
        gpu=torch.cuda.get_device_name() if device == 'cuda' else None,
        selection='minimum released validation mean secondary rebound ramp', **{'ramp_weight':chosen}), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--ramp-regularized', action='store_true')
    parser.add_argument('--reference-dir', type=Path, default=OUT)
    parser.add_argument('--selection-dir', type=Path, default=BILEVEL)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        if args.ramp_regularized:
            if args.output == args.reference_dir:
                args.output = args.output/'ramp_regularized'
            return run_ramp(args)
        if args.check:
            # Ledger checks are CPU only. An explicit device controls the full
            # household contract replay, including eligibility and payments.
            device = 'cpu' if args.device == 'auto' else args.device
            if device == 'cuda' and not torch.cuda.is_available():
                raise ValueError("CUDA requested for contract replay but unavailable")
            check(args.output, args.selection_dir, replay=True, device=device)
            return
        run(args)


def run(args):
    from .tariff_contracts import run_contracts
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    torch.set_num_threads(2)
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    development = read_development()
    groups, shape = citywide_group_tables(*development)
    posts, physical = construct_panels(development, groups, device, args.selection_dir)
    verify_posts(posts)
    for name, frame in [('posted_group_rates', posts), ('portfolio_hourly', physical),
                        ('household_clusters', groups), ('pretest_features', shape)]:
        frame.to_parquet(out/f'{name}.parquet', compression='zstd')
    days = portfolio_days(physical)
    days.to_csv(out/'daily.csv', index=False)
    cluster_summary(days, groups).to_csv(out/'cluster_tariffs.csv', index=False)
    flat = posts.loc[posts.period == 'test', 'flat_usd_kwh'].unique().item()
    del development
    contracts, equity, ledger = run_contracts(posts, groups, flat, device=device, draws=DRAWS)
    contracts.to_csv(out/'protection_contracts.csv', index=False)
    equity.to_csv(out/'borough_equity.csv', index=False)
    ledger.to_parquet(out/'household_months.parquet', index=False, compression='zstd')
    metadata = dict(device=device, device_name=torch.cuda.get_device_name() if device == 'cuda' else 'cpu',
                    seed=SEED, bootstrap_draws=DRAWS, block_days=7, cluster_counts=list(CITYWIDE_K),
                    households=len(groups), procurement='quanto', test_hours=int(posts.query(
                        "period == 'test' and k == 1").shape[0]), fit_end_exclusive=str(REFIT_END),
                    bootstrap_portfolio='circular seven-day blocks across the test period',
                    bootstrap_contracts='circular seven-day blocks within each billing month')
    (out/'run.json').write_text(json.dumps(metadata, indent=2) + '\n')
    check(out, args.selection_dir)


if __name__ == '__main__':
    main()
