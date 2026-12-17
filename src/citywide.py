"""Refit the demand model on every eligible NYC dwelling and replay individual bills."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .citywide_inputs import CUTOFF, INPUT, TEST
from .cohort_transfer import summarize_uncertainty
from .forecast import fit_target
from .ingest import DATA, HOURS, ROOT, TZ
from .pricing import protected_bill, schedule, settlement
from .simulate import load_scenarios

OUT = ROOT/'outputs/citywide'
ARMS = ['no_weather', 'weather']


def read_inputs():
    homes = pd.read_csv(INPUT/'cohort.csv').set_index('household_id')
    manifest = json.loads((INPUT/'manifest.json').read_text())
    if len(homes) != manifest['eligible'] or not homes.index.is_unique:
        raise ValueError('Citywide household identities do not reconcile.')
    test = HOURS[HOURS >= TEST]
    base, flex = [np.empty((len(homes),len(test)),dtype='uint32') for _ in range(2)]
    start = 0
    for path in sorted(INPUT.glob('households-*.npz')):
        with np.load(path, allow_pickle=False) as block:
            n = len(block['household_id'])
            sl = slice(start,start+n)
            np.testing.assert_array_equal(block['household_id'], homes.index[sl])
            base[sl], flex[sl] = block['baseline_wh'], block['flexible_wh']
            if np.any(flex[sl] > base[sl]):
                raise ValueError(f'Flexible load exceeds baseline in {path}.')
            start += n
    if start != len(homes):
        raise ValueError(f'Missing citywide profiles, found {start}.')
    annual = pd.read_parquet(INPUT/'annual_hourly.parquet').set_index('timestamp_utc')
    assert annual.index.equals(HOURS)
    np.testing.assert_array_equal(base.sum(axis=0),annual.filter(like='_baseline_wh').sum(axis=1).loc[test])
    np.testing.assert_array_equal(flex.sum(axis=0),annual.filter(like='_flexible_wh').sum(axis=1).loc[test])
    return homes, base, flex, annual


def retrain(annual, context, out):
    weather = pd.read_parquet(DATA/'weather/day_ahead.parquet').set_index('timestamp_utc')
    frame = context.join(weather,validate='one_to_one')
    frame['portfolio_kwh'] = annual.filter(like='_baseline_wh').sum(axis=1)/1000
    pred,scores,tuning,spec = fit_target(frame,'portfolio_kwh')
    pred['decision_utc'] = frame.loc[pred.index,'decision_utc']
    assert (pred.fit_history_end_utc <= pred.decision_utc).all()
    pred.reset_index().to_parquet(out/'refitted_predictions.parquet',index=False,compression='zstd')
    pd.DataFrame(scores).to_csv(out/'forecast_scores.csv',index=False)
    pd.DataFrame(tuning).to_csv(out/'validation.csv',index=False)
    return pred,spec


def deliveries(homes, base, flex, plans, flat):
    dates = HOURS[HOURS >= TEST]
    days = pd.Series(np.arange(len(dates)),index=dates.tz_convert(TZ).date)
    months = sorted(set(dates.tz_convert(TZ).strftime('%Y-%m')))
    monthly_base = np.zeros((len(months),len(homes)))
    months_by_hour = dates.tz_convert(TZ).strftime('%Y-%m')
    for j, month in enumerate(months):
        monthly_base[j] = base[:,months_by_hour==month].sum(axis=1)/1000
    participants = load_scenarios(homes.index,np.zeros(len(homes),dtype=bool))['standard'][0]
    room = np.maximum(.05,3*homes.development_flexible_wh.to_numpy()/1000/(HOURS<CUTOFF).sum())
    mask = {g:(homes.prior_use==g).to_numpy() for g in ['primary100','prior900','new']}
    counts = {g:int(selected.sum()) for g,selected in mask.items()}
    counts['all'] = len(homes)
    posted = []
    bills = []
    for arm in ARMS:
        rates = plans[arm].rate_usd_kwh.to_numpy()
        gross = np.zeros_like(monthly_base)
        shifted = np.zeros_like(monthly_base)
        hourly = {g:np.zeros((len(dates),3)) for g in mask}
        for day, idx in days.groupby(level=0):
            period = slice(idx.iloc[0],idx.iloc[-1]+1)
            b = base[:,period].astype(float)/1000
            f = flex[:,period].astype(float)/1000
            rate = rates[period]
            delivered,moved = schedule(b,f,rate,participants,room)
            np.testing.assert_allclose(delivered.sum(axis=1),b.sum(axis=1),rtol=0,atol=2e-12)
            j = months.index(day.strftime('%Y-%m'))
            gross[j] += delivered @ rate
            shifted[j] += moved.sum(axis=1)
            for g,selected in mask.items():
                hourly[g][period] = np.stack([v[selected].sum(axis=0) for v in [b,delivered,moved]],axis=1)
        hourly['all'] = sum(hourly.values())
        for scope,h in hourly.items():
            posted.append(pd.DataFrame(dict(timestamp_utc=dates,forecast=arm,scope=scope,
                         baseline_kwh=h[:,0],delivered_kwh=h[:,1],shifted_kwh=h[:,2],rate_usd_kwh=rates)))
        for j,month in enumerate(months):
            reference = monthly_base[j]*flat
            net, rebate = protected_bill(gross[j],reference,.02)
            bills.append(pd.DataFrame(dict(household_id=homes.index,month=month,forecast=arm,
                        scope=homes.prior_use,county=homes.county,dwelling_type=homes.dwelling_type,
                        participant=participants,baseline_kwh=monthly_base[j],shifted_kwh=shifted[j],
                        gross_usd=gross[j],reference_usd=reference,rebate_usd=rebate,net_usd=net)))
    return pd.concat(posted,ignore_index=True),pd.concat(bills,ignore_index=True),counts


def compare(posted,bills,homes,plans,pred,context,counts,out):
    dates = pred.index
    labels = dates.tz_convert(TZ).strftime('%Y-%m-%d')
    da, rt = (context.loc[dates,c].to_numpy()/1000 for c in ['da_usd_mwh','rt_usd_mwh'])
    dev = homes.groupby('prior_use').development_baseline_wh.sum()
    dev.loc['all'] = dev.sum()
    multipliers = (dev/dev.primary100).to_dict()
    rows, daily, stats, components, intervals = [], [], [], [], []
    for scope,n in counts.items():
        selected_bills = bills if scope=='all' else bills[bills.scope==scope]
        for method in (['scaled','refitted'] if scope=='all' else ['scaled']):
            arms = {}
            for arm in ARMS:
                h = posted.loc[(posted.scope==scope)&(posted.forecast==arm)].set_index('timestamp_utc').loc[dates].copy()
                h['purchased_kwh'] = (pred[arm].to_numpy() if method=='refitted'
                                     else plans[arm].purchased_kwh.to_numpy()*multipliers[scope])
                h['cost_usd'] = settlement(h.purchased_kwh,h.delivered_kwh,da,rt)
                h['method'] = method
                h['day'] = labels
                rows.append(h.reset_index())
                error = h.purchased_kwh-h.baseline_kwh
                d = h.assign(absolute_error=error.abs()).groupby('day').agg(
                    mae_kwh=('absolute_error','mean'),peak_kw=('delivered_kwh','max'),cost_usd=('cost_usd','sum'),
                    shifted_kwh=('shifted_kwh','sum'),energy_kwh=('delivered_kwh','sum')).rename_axis('date').reset_index()
                d['scope'],d['method'],d['forecast'] = scope,method,arm
                daily.append(d)
                ledger = selected_bills.loc[selected_bills.forecast==arm]
                bill_change = (ledger.net_usd-ledger.reference_usd)/ledger.reference_usd.mask(ledger.reference_usd==0)
                stats.append(dict(scope=scope,homes=n,method=method,forecast=arm,mae_kwh=error.abs().mean(),
                    rmse_kwh=np.sqrt(np.mean(error**2)),mae_kwh_per_home=error.abs().mean()/n,
                    cost_usd=h.cost_usd.sum(),maximum_kw=h.delivered_kwh.max(),
                    total_test_kwh=h.delivered_kwh.sum(),shifted_kwh=h.shifted_kwh.sum(),
                    mean_bill_change_pct=100*bill_change.mean(),p95_bill_change_pct=100*bill_change.quantile(.95),
                    maximum_bill_change_pct=100*bill_change.max(),rebate_usd=ledger.rebate_usd.sum(),
                    recipients=ledger.loc[ledger.rebate_usd>1e-8,'household_id'].nunique(),
                    net_revenue_usd=ledger.net_usd.sum(),margin_usd=ledger.net_usd.sum()-h.cost_usd.sum()))
                arms[arm] = h
            a,z = arms['weather'],arms['no_weather']
            purchase = np.sum((da-rt)*(z.purchased_kwh-a.purchased_kwh))
            delivery = np.sum(rt*(z.delivered_kwh-a.delivered_kwh))
            saving = z.cost_usd.sum()-a.cost_usd.sum()
            np.testing.assert_allclose(saving,purchase+delivery,atol=1e-7,rtol=0)
            components.append(dict(scope=scope,homes=n,method=method,purchase_multiplier=multipliers[scope] if method=='scaled' else None,
                     weather_saving_usd=saving,purchase_component_usd=purchase,delivery_component_usd=delivery))
            ci = summarize_uncertainty(pd.concat(daily[-2:],ignore_index=True),n)
            ci['scope'],ci['method'] = scope,method
            intervals.append(ci)
    pd.concat(rows,ignore_index=True).to_parquet(out/'hourly.parquet',index=False,compression='zstd')
    pd.concat(daily,ignore_index=True).to_csv(out/'daily.csv',index=False)
    pd.concat(intervals,ignore_index=True).to_csv(out/'paired_daily_ci.csv',index=False)
    pd.DataFrame(components).to_csv(out/'components.csv',index=False)
    result = pd.DataFrame(stats)
    result.to_csv(out/'summary.csv',index=False)
    return result


def run(out):
    out.mkdir(parents=True,exist_ok=True)
    homes,base,flex,annual = read_inputs()
    context = pd.read_parquet(DATA/'processed/context.parquet').set_index('timestamp_utc')
    pred,spec = retrain(annual,context,out)
    policy = pd.read_parquet(ROOT/'outputs/policy/hourly.parquet').query("policy=='optimized' and response=='standard'")
    plans = {arm:policy.loc[policy.forecast==arm].set_index('timestamp_utc').loc[pred.index] for arm in ARMS}
    flat = json.loads((ROOT/'outputs/policy/parameters.json').read_text())['flat_rate_usd_kwh']
    posted,bills,counts = deliveries(homes,base,flex,plans,flat)
    bills.to_parquet(out/'household_monthly.parquet',index=False,compression='zstd')
    result = compare(posted,bills,homes,plans,pred,context,counts,out)
    (out/'run.json').write_text(json.dumps(dict(cohorts=counts, selection=spec, bill_cap=.02,
              development_cutoff=str(CUTOFF),test_start=str(TEST),test_hours=len(pred),
              flat_usd_kwh=flat,unit_weight=1,total_source_quarter_hours=len(homes)*35040,
              unique_household_months=bills[['household_id','month']].drop_duplicates().shape[0]),indent=2)+'\n')
    b = bills.assign(rebate_recipient=bills.rebate_usd>1e-8)
    borough = b.groupby(['county','forecast'],as_index=False).agg(homes=('household_id','nunique'),
        household_months=('net_usd','size'),shifted_kwh=('shifted_kwh','sum'),
        pct_months_rebated=('rebate_recipient',lambda s:100*s.mean()),rebate_usd=('rebate_usd','sum'),
        gross_usd=('gross_usd','sum'),net_usd=('net_usd','sum'),reference_usd=('reference_usd','sum'))
    borough['net_change_pct']=100*(borough.net_usd/borough.reference_usd-1)
    borough.to_csv(out/'borough_bills.csv',index=False)
    print(result[['scope','method','forecast','mae_kwh','cost_usd','maximum_kw','margin_usd']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.output)
