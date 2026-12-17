"""Run the matched-day pricing experiment. Execute from the repository root."""
import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .pricing import (Behavior, CANDIDATES, STANDARD, calibrate, choose_tariffs,
                      protected_bill, risk_signal, schedule, settlement, verify_schedule_lp)

TZ = 'America/New_York'
ALLOWANCES = (0.0, 0.02, 0.05)
KEY = ['forecast', 'policy', 'response']
SEED = 6893
LAMBDA = 0.12  # $ / kW of maximum hourly-average demand per day
POLICIES = ('flat', 'tou', 'wholesale', 'optimized', 'no_peak')


def read_inputs(root):
    folder = root / 'data/processed'
    hh = pd.read_parquet(folder / 'households.parquet')
    base = hh.pivot(index='timestamp_utc', columns='household_id', values='baseline_kwh').sort_index()
    flex = hh.pivot(index='timestamp_utc', columns='household_id', values='flexible_kwh').reindex_like(base)
    context = pd.read_parquet(folder / 'context.parquet').set_index('timestamp_utc').reindex(base.index)
    forecasts = root / 'outputs/forecast'
    pred = pd.read_parquet(forecasts / 'predictions.parquet').set_index('timestamp_utc')
    labels = pd.read_csv(forecasts / 'household_groups.csv').set_index('household_id')
    assert not base.isna().any().any() and not flex.isna().any().any()
    assert (base.to_numpy() >= -1e-7).all() and (flex.to_numpy() >= -1e-7).all()
    assert (flex.to_numpy() <= base.to_numpy() + 1e-6).all()
    assert base.columns.isin(labels.index).all()
    local = base.index.tz_convert(TZ)
    # Quantities indexed by real successive UTC hours, calendar in local civil time.
    assert (base.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    test = (local.year == 2018) & (local.month >= 7)
    assert base.index[test].isin(pred.index).all()
    required = ['da_usd_mwh', 'rt_usd_mwh', 'zone_load_mw', 'temp_c']
    assert not context.loc[:, required].isna().any().any(), 'Context must have a complete common hourly panel'
    return base, flex, context, pred, labels.loc[base.columns, 'group'].to_numpy(), local


def fit_pricing(base, flex, context, local, *, flat_override=None, spread_ready=None):
    # All fitted quantities must predate the first July 1 purchase on June 30.
    dev = local < pd.Timestamp('2018-06-30', tz=TZ)
    cal = (local.month >= 5) & dev
    demand = base.to_numpy()[cal].sum(axis=1)
    da = context.da_usd_mwh.to_numpy()[cal] / 1000
    daily = pd.DataFrame({'date': local[cal].date, 'da': da, 'load': demand})
    centered = da - daily.groupby('date').da.transform('mean').to_numpy()
    risk = np.clip(demand / daily.groupby('date').load.transform('mean').to_numpy() - 1, -1, 1)
    flat = max(0.01, 1.20 * np.average(da, weights=demand))
    if flat_override is not None:
        flat = float(flat_override)
    lower, upper = 0.35 * flat, 2.25 * flat
    def calibration(offset):
        return calibrate(offset, demand, flat, lower, upper)

    peak = (local[cal].hour >= 16) & (local[cal].hour < 21)
    settings = {
        'flat': flat, 'bounds': [lower, upper], 'tou_base': calibration(0.55 * flat * peak),
        'wholesale_base': calibration(centered),
        'base': {(a, b): calibration(a * centered + b * flat * risk) for a, b in CANDIDATES},
    }
    historical = base.to_numpy()[dev]
    eligible = flex.to_numpy()[dev]
    means = {}
    slots = (local[dev].dayofweek >= 5) * 24 + local[dev].hour
    for slot in range(48):
        usage = historical[slots == slot].mean(axis=0)
        possible = eligible[slots == slot].mean(axis=0)
        means[slot] = (usage / usage.sum(), possible / usage.sum())
    # Fixed customer additions allowed per receiving hour, derived before July.
    room = np.maximum(0.05, 3 * eligible.mean(axis=0))
    released = dev if spread_ready is None else dev & np.asarray(spread_ready)
    spread = ((context.rt_usd_mwh - context.da_usd_mwh).to_numpy() / 1000)[released]
    spreads = np.array([np.median(spread[local[released].hour == h]) for h in range(24)])
    zone_threshold = np.quantile(context.zone_load_mw.to_numpy()[dev], 0.9)
    rates_dev = np.clip(settings['tou_base'] + 0.55 * flat * peak, lower, upper)
    # Development-period TOU exposure approximates which customers anticipate rebates.
    vulnerable = (base.to_numpy()[cal].T @ rates_dev) > flat * base.to_numpy()[cal].sum(axis=0)
    return settings, means, room, spreads, zone_threshold, vulnerable


def load_scenarios(ids, vulnerable):
    # Hash the ID so participation is deterministic and nested at all sample sizes.
    draws = np.array([int.from_bytes(hashlib.sha256(f'{SEED}|{i}'.encode()).digest()[:8], 'big')
                      / 2**64 for i in ids])
    return {
        'standard': (draws < 0.65, STANDARD),
        'lower_participation': (draws < 0.30, STANDARD),
        'lower_flexibility': (draws < 0.65, Behavior(eligible_share=0.30)),
        'high_inconvenience': (draws < 0.65, Behavior(inconvenience=0.01)),
        'narrow_window': (draws < 0.65, Behavior(window=1)),
        'zero': (draws < 0.0, STANDARD),
        'rebate_aware': (draws < np.where(vulnerable, 0.30, 0.65), STANDARD),
    }


def bill_change(net, reference):
    """A zero reference and zero charge have no change. Other zero-base ratios are undefined."""
    net, reference = np.broadcast_arrays(net, reference)
    result = np.where(net == 0, 1., np.nan)
    return 100 * (np.divide(net, reference, out=result, where=reference > 0) - 1)


def paired_intervals(daily):
    rng = np.random.default_rng(SEED)
    rows = []
    for policy, segment in daily.query("response == 'standard'").groupby('policy'):
        for metric in ['cost_usd', 'peak_kw', 'gross_usd']:
            pair = segment.pivot(index='date', columns='forecast', values=metric)[['weather', 'no_weather']]
            diffs = (pair.weather - pair.no_weather).dropna().to_numpy()
            if not len(diffs):
                continue
            # Moving-block bootstrap, 7-day blocks with replacement; truncate to n.
            n = len(diffs)
            b = min(7, n)
            starts = rng.integers(0, n-b+1, size=(2000, int(np.ceil(n/b))))
            samples = (starts[:, :, None] + np.arange(b)).reshape(len(starts), -1)[:, :n]
            low, high = np.quantile(diffs[samples].mean(axis=1), [0.025, 0.975])
            rows.append((policy, metric, n, diffs.mean(), low, high))
    return pd.DataFrame(rows, columns=['policy','metric','days','mean_weather_minus_no_weather',
                                       'lower_95','upper_95'])


def run(root, out):
    started = time.perf_counter()
    verify_schedule_lp()
    base, flex, ctx, predictions, groups, local = read_inputs(root)
    settings, means, room, spreads, threshold, vulnerable = fit_pricing(base, flex, ctx, local)
    scenarios = load_scenarios(base.columns, vulnerable)
    config = {
        'flat_rate_usd_kwh': settings['flat'], 'bounds_usd_kwh': settings['bounds'],
        'tou_base_usd_kwh': settings['tou_base'], 'wholesale_base_usd_kwh': settings['wholesale_base'],
        'candidate_intercepts_usd_kwh': {f'{a},{b}': x for (a,b),x in settings['base'].items()},
        'peak_weight_usd_per_kw_day': LAMBDA, 'seed': SEED,
        'region_high_load_threshold_mw': threshold, 'allowances': ALLOWANCES,
        'participants': {k: int(v[0].sum()) for k,v in scenarios.items()},
        'development_end_exclusive_local': '2018-06-30 00:00',
        'customers': len(base.columns), 'predicted_rebate_risk_customers': int(vulnerable.sum()),
        'capacity_rule': 'max(0.05 kWh, 3 times mean pre-July eligible hourly energy) additional per receiving hour, equally reserved among origin hours within window',
        'hot_daily_mean_c_gte': 22., 'cold_daily_mean_c_lt': 10.,
        'posting_hour_local_previous_day': 16, 'candidate_design_allowance': 0.,
    }
    work = ctx.copy()
    work['date'] = local.strftime('%Y-%m-%d')
    work['month'] = local.strftime('%Y-%m')
    flat_rate = settings['flat']
    participants, _ = scenarios['standard']
    hourly, group_hours, daily, records = [], [], [], []
    monthly = {}
    # Only the feedback sensitivity uses state from previous realized schedules.
    feedback_history = {}
    names = {'weather': 'weather_kwh', 'no_weather': 'no_weather_kwh'}
    optional = {'perfect_weather': 'perfect_weather_kwh', 'warm_bias': 'warm_bias_kwh'}
    names.update({n: col for n,col in optional.items() if col in predictions.columns})
    names['response_feedback'] = 'weather_kwh'
    for date, context in work[local.month >= 7].groupby('date', sort=True):
        utc = context.index
        hours = utc.tz_convert(TZ).hour.to_numpy()
        previous_date = pd.Timestamp(date) - pd.Timedelta(days=1)
        posted = (previous_date + pd.Timedelta(hours=16)).tz_localize(TZ).tz_convert('UTC')
        purchase_cutoff = predictions.loc[utc,'decision_utc']
        assert purchase_cutoff.nunique() == 1 and purchase_cutoff.iloc[0] < posted < utc[0]
        baseline = base.loc[utc].to_numpy(dtype=float).T
        possible = flex.loc[utc].to_numpy(dtype=float).T
        total = baseline.sum(axis=0)
        np.testing.assert_allclose(total, predictions.loc[utc,'actual_kwh'], rtol=2e-5, atol=1e-4)
        da = context.da_usd_mwh.to_numpy() / 1000
        rt = context.rt_usd_mwh.to_numpy() / 1000
        high = context.zone_load_mw.to_numpy() >= threshold
        temp = context.temp_c.mean()
        category = 'hot' if temp >= 22 else 'cold' if temp < 10 else 'mild'
        slot = (utc[0].tz_convert(TZ).dayofweek >= 5) * 24 + hours
        base_frac, flex_frac = (np.column_stack([means[k][i] for k in slot]) for i in range(2))
        month = date[:7]
        for forecast, col in names.items():
            q = predictions.loc[utc,col].to_numpy(dtype=float).copy()
            if forecast == 'response_feedback':
                # Proxy for untreated-load unavailability: append last week's
                # forecast-policy-specific delivered-minus-baseline residual.
                q += np.array([feedback_history.get(t - pd.Timedelta(days=7), 0.) for t in utc])
            q = np.maximum(q, 0.)
            candidates = choose_tariffs(q, da, da+spreads[hours], base_frac*q, flex_frac*q,
                                        participants, room, settings, LAMBDA)
            standard = {
                'flat': (np.full(len(utc), flat_rate), np.nan, np.nan, False),
                'tou': (np.clip(settings['tou_base'] + 0.55*flat_rate*((hours>=16)&(hours<21)),
                                *settings['bounds']), np.nan, np.nan, False),
                'wholesale': (np.clip(settings['wholesale_base']+da-da.mean(), *settings['bounds']),
                              np.nan, np.nan, False), **candidates,
            }
            for policy in (POLICIES if forecast in ('weather','no_weather') else ('optimized',)):
                rates, alpha, beta, fallback = standard[policy]
                modes = (tuple(scenarios) if policy == 'optimized' and forecast in ('weather','no_weather')
                         else ('standard',))
                for response in modes:
                    active, behavior = scenarios[response]
                    delivered, moved = schedule(baseline, possible, rates, active, room, behavior)
                    load = delivered.sum(axis=0)
                    shifted = moved.sum(axis=0)
                    if forecast == 'response_feedback':
                        feedback_history.update(zip(utc, load - total))
                    np.testing.assert_allclose(delivered.sum(axis=1), baseline.sum(axis=1), atol=1e-7)
                    assert (delivered >= baseline - possible - 1e-8).all()
                    assert (moved <= possible * behavior.eligible_share * active[:,None] + 1e-8).all()
                    assert (delivered - baseline + moved <= room[:,None]+1e-8).all()
                    assert rates.min() >= settings['bounds'][0]-1e-8 and rates.max() <= settings['bounds'][1]+1e-8
                    cost = settlement(q, load, da, rt)
                    # Independent equivalent representation, including negative prices.
                    np.testing.assert_allclose(cost, rt*load+(da-rt)*q, atol=1e-9)
                    gross = delivered @ rates
                    ref = baseline.sum(axis=1)*flat_rate
                    key = (forecast, policy, response)
                    cols = dict(zip(KEY, key))
                    hourly.append(pd.DataFrame(dict(
                        timestamp_utc=utc, date=date, weather_class=category, **cols,
                        purchase_cutoff_utc=purchase_cutoff.iloc[0], tariff_posted_utc=posted, baseline_kwh=total,
                        actual_kwh=load, purchased_kwh=q, rate_usd_kwh=rates, cost_usd=cost,
                        shifted_kwh=shifted, da_cost_usd=da*q, rt_deviation_usd=rt*(load-q))))
                    for group in np.unique(groups):
                        mask = groups == group
                        group_hours.append(pd.DataFrame(dict(timestamp_utc=utc, date=date, **cols,
                            group=group, baseline_kwh=baseline[mask].sum(axis=0),
                            actual_kwh=delivered[mask].sum(axis=0),shifted_kwh=moved[mask].sum(axis=0))))
                    daily.append(dict(date=date, weather_class=category, **cols, daily_mean_temp_c=temp,
                        hours=len(utc), energy_kwh=load.sum(), cost_usd=cost.sum(), peak_kw=load.max(),
                        base_peak_kw=total.max(), shift_kwh=shifted.sum(), gross_usd=gross.sum(),
                        high_zone_hours=int(high.sum()), high_zone_kwh=load[high].sum(),
                        alpha=alpha, beta=beta, fallback=bool(fallback)))
                    mkey = (*key, month)
                    if mkey not in monthly:
                        monthly[mkey] = np.zeros((3,len(groups)), dtype=float)
                    monthly[mkey] += np.vstack((gross,ref,moved.sum(axis=1)))
    for (forecast, policy, response, month), (gross, ref, shifted) in monthly.items():
        for allowance in ALLOWANCES:
            net, rebate = protected_bill(gross, ref, allowance)
            assert (net <= (1+allowance)*ref + 1e-8).all()
            # Round tiny differences before classifying recipients.
            records.append(pd.DataFrame(dict(month=month,forecast=forecast,policy=policy,response=response,
                allowance=allowance, household_id=base.columns, group=groups, gross_usd=gross,
                reference_usd=ref, shifted_kwh=shifted, net_usd=net, rebate_usd=rebate,
                bill_change_pct=bill_change(net, ref), recipient=(rebate>1e-8))))
    out.mkdir(exist_ok=True,parents=True)
    pd.concat(hourly,ignore_index=True).to_parquet(out/'hourly.parquet',index=False,compression='zstd')
    del hourly
    pd.concat(group_hours,ignore_index=True).to_parquet(out/'group_hourly.parquet',index=False,compression='zstd')
    del group_hours
    daily = pd.DataFrame(daily)
    daily.to_csv(out/'daily.csv',index=False)
    bills = pd.concat(records,ignore_index=True)
    bills.to_parquet(out/'household_monthly.parquet',index=False,compression='zstd')
    group_keys = KEY+['allowance','month','group']
    group_month = bills.groupby(group_keys).agg(customers=('household_id','size'), gross_usd=('gross_usd','sum'),
        net_usd=('net_usd','sum'), reference_usd=('reference_usd','sum'),rebate_usd=('rebate_usd','sum'),
        recipients=('recipient','sum'),shifted_kwh=('shifted_kwh','sum'),mean_change_pct=('bill_change_pct','mean'),
        median_change_pct=('bill_change_pct','median'), p95_change_pct=('bill_change_pct',lambda x:x.quantile(.95)),
        max_change_pct=('bill_change_pct','max')).reset_index()
    group_month.to_csv(out/'group_monthly.csv',index=False)
    cohort = pd.read_csv(root/'data/processed/cohort.csv')
    panels = bills.merge(cohort[['household_id','dwelling_type','heating_fuel']],on='household_id',
                         validate='many_to_one')
    for field in ('dwelling_type','heating_fuel'):
        stratified = panels.groupby(KEY+['allowance',field],dropna=False).agg(
            customers=('household_id','nunique'), household_months=('household_id','size'),
            mean_change_pct=('bill_change_pct','mean'), p95_change_pct=('bill_change_pct',lambda x:x.quantile(.95)),
            rebate_usd=('rebate_usd','sum'), recipient_months=('recipient','sum'),
            shifted_kwh=('shifted_kwh','sum')).reset_index()
        stratified.to_csv(out/f'by_{field}.csv',index=False)
    portfolio_month = group_month.groupby(KEY+['allowance','month'])[
        ['net_usd','reference_usd','gross_usd','rebate_usd','recipients','shifted_kwh']].sum()
    daily['month'] = daily.date.str[:7]
    month_cost = daily.groupby(KEY+['month']).cost_usd.sum()
    pm = portfolio_month.reset_index().merge(month_cost.reset_index(), on=KEY+['month'],validate='many_to_one')
    pm['margin_usd'] = pm.net_usd - pm.cost_usd
    np.testing.assert_allclose(pm.margin_usd,pm.gross_usd-pm.rebate_usd-pm.cost_usd,atol=1e-8)
    pm.to_csv(out/'portfolio_monthly.csv',index=False)
    level = pm.groupby(KEY+['allowance']).agg(cost_usd=('cost_usd','sum'), margin_usd=('margin_usd','sum'),
        gross_usd=('gross_usd','sum'),rebate_usd=('rebate_usd','sum'), recipient_months=('recipients','sum'),
        shortfall_months=('margin_usd',lambda x:int((x<0).sum()))).reset_index()
    count = bills[bills.recipient].groupby(KEY+['allowance']).household_id.nunique().rename('unique_recipients')
    level = level.merge(count.reset_index(), how='left',on=KEY+['allowance'])
    level['unique_recipients'] = level.unique_recipients.fillna(0).astype(int)
    period = daily.groupby(KEY).agg(hours=('hours','sum'), energy_kwh=('energy_kwh','sum'),
        peak_kw=('peak_kw','max'), average_daily_peak_kw=('peak_kw','mean'),shifted_kwh=('shift_kwh','sum'),
        high_zone_kwh=('high_zone_kwh','sum'),high_zone_hours=('high_zone_hours','sum'),fallback_days=('fallback','sum'))
    summary = level.merge(period.reset_index(),on=KEY)
    summary['peak_to_average'] = summary.peak_kw * summary.hours / summary.energy_kwh
    summary['cost_usd_kwh'] = summary.cost_usd/summary.energy_kwh
    summary['mean_kw_in_high_zone_hours'] = summary.high_zone_kwh/summary.high_zone_hours.replace(0,np.nan)
    summary.to_csv(out/'summary.csv',index=False)
    paired_intervals(daily).to_csv(out/'paired_daily_ci.csv',index=False)
    weather = daily.groupby(KEY+['weather_class']).agg(days=('date','nunique'), mean_daily_cost_usd=('cost_usd','mean'),
        mean_daily_peak_kw=('peak_kw','mean'),mean_daily_shift_kwh=('shift_kwh','mean')).reset_index()
    weather.to_csv(out/'by_weather.csv',index=False)
    inputs_and_code = [
        'data/processed/context.parquet', 'data/processed/households.parquet', 'data/processed/cohort.csv',
        'outputs/forecast/predictions.parquet', 'outputs/forecast/household_groups.csv',
        'src/pricing.py', 'src/simulate.py',
    ]
    config['sha256'] = {f: hashlib.sha256((root/f).read_bytes()).hexdigest() for f in inputs_and_code}
    config['elapsed_seconds'] = round(time.perf_counter()-started,2)
    (out/'parameters.json').write_text(json.dumps(config,indent=2)+'\n')
    from .policy_figures import render
    render(out)
    print(summary.query("policy=='optimized' and response=='standard' and allowance==0.02")
          [['forecast','peak_kw','cost_usd','rebate_usd','margin_usd']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    args=parser.parse_args()
    run(args.root,args.root/'outputs/policy')
