"""Evaluate the original decisions on the disjoint 900-home reference cohort."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import HOURS, hourly_household
from .pricing import STANDARD, protected_bill, schedule, settlement
from .simulate import SEED, TZ, load_scenarios

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/transfer'
CUT=pd.Timestamp('2018-06-30',tz=TZ)
START=pd.Timestamp('2018-07-01',tz=TZ)


def assemble():
    main=pd.read_csv(ROOT/'data/processed/cohort.csv').household_id
    larger=pd.read_csv(ROOT/'data/scaling/cohort.csv').household_id
    out_ids=larger[~larger.isin(main)].to_numpy()
    assert len(main)==100 and len(larger)==1000 and larger.is_unique
    assert len(out_ids)==900 and len(set(main)&set(out_ids))==0
    before=HOURS<CUT;testing=HOURS>=START
    baseline,eligible=(np.empty((len(out_ids),sum(testing)),dtype=np.uint16) for _ in range(2))
    room=np.empty(len(out_ids));dev_sum=np.empty(len(out_ids))
    for i,customer in enumerate(out_ids):
        path=ROOT/f'data/raw/resstock/profiles/{customer}-0.parquet'
        f,_=hourly_household(path,int(customer))
        for field,arr in [('baseline_kwh',baseline),('flexible_kwh',eligible)]:
            q=f.loc[testing,field].to_numpy()*1000
            assert q.max()<=65535 and q.min()>=0
            np.testing.assert_allclose(q,np.round(q),atol=1e-7,rtol=0)
            arr[i]=q.round().astype(np.uint16)
        room[i]=max(.05,3*f.loc[before,'flexible_kwh'].mean())
        dev_sum[i]=f.loc[before,'baseline_kwh'].sum()
    main_hours=pd.read_parquet(ROOT/'data/processed/households.parquet',columns=['timestamp_utc','baseline_kwh'])
    dev_primary=main_hours.loc[main_hours.timestamp_utc<CUT,'baseline_kwh'].sum()
    np.savez_compressed(OUT/'test_inputs.npz',household_ids=out_ids,hour_utc_seconds=HOURS[testing].as_unit('s').asi8,
                        baseline_wh=baseline,eligible_wh=eligible,receiving_headroom_kwh=room,
                        dev_kwh_by_customer=dev_sum,dev_original_portfolio_kwh=np.array(dev_primary))
    return len(out_ids)


def summarize_uncertainty(daily,n):
    tests=[('daily_cost_usd_per_home','cost_usd',n),('daily_mae_kwh_per_home','mae_kwh',n),
           ('daily_coincident_peak_kw_per_home','peak_kw',n),('daily_shift_kwh_per_home','shifted_kwh',n)]
    rng=np.random.default_rng(SEED);index=daily.date.unique()
    starts=rng.integers(0,len(index)-7+1,size=(2000,int(np.ceil(len(index)/7))))
    draws=(starts[:,:,None]+np.arange(7)).reshape(2000,-1)[:,:len(index)]
    out=[]
    for name,col,denom in tests:
        p=daily.pivot(index='date',columns='forecast',values=col)
        delta=(p.weather-p.no_weather).to_numpy()/denom
        low,high=np.quantile(delta[draws].mean(axis=1),[.025,.975])
        out.append(dict(metric=name,weather_minus_no_weather=delta.mean(),lower_95=low,upper_95=high,
                        paired_days=len(delta)))
    return pd.DataFrame(out)


def evaluate():
    with np.load(OUT/'test_inputs.npz',allow_pickle=False) as f:
        ids=f['household_ids']
        original=pd.read_csv(ROOT/'data/processed/cohort.csv').household_id.to_numpy()
        scope=pd.read_csv(ROOT/'data/scaling/cohort.csv').household_id.to_numpy()
        assert not np.intersect1d(ids,original).size and set(scope)==set(ids)|set(original)
        n=len(ids)
        dates=pd.to_datetime(f['hour_utc_seconds'],unit='s',utc=True)
        base,flex=(f[k].astype(float)/1000 for k in ['baseline_wh','eligible_wh'])
        room=f['receiving_headroom_kwh']
        devnew=f['dev_kwh_by_customer'].sum();devold=f['dev_original_portfolio_kwh'].item()
    factor=devnew/devold
    price_file=ROOT/'outputs/policy/hourly.parquet'
    plans=pd.read_parquet(price_file).query("policy=='optimized' and response=='standard' and forecast in ['weather','no_weather']")
    ctx=pd.read_parquet(ROOT/'data/processed/context.parquet').set_index('timestamp_utc').loc[dates]
    flat=json.loads((ROOT/'outputs/policy/parameters.json').read_text())['flat_rate_usd_kwh']
    all_active=load_scenarios(ids,np.zeros(n,dtype=bool))['standard'][0]
    day_keys=dates.tz_convert(TZ).strftime('%Y-%m-%d').to_numpy()
    output=[];daily=[];bills=[];balance=[]
    for arm,group in plans.groupby('forecast'):
        plan=group.set_index('timestamp_utc').loc[dates]
        gross=np.zeros(n);ref=np.zeros(n);monthly_shift=np.zeros(n);month_cost=0.
        unique=np.unique(day_keys)
        for j,day in enumerate(unique):
            i=np.where(day_keys==day)[0];period=slice(i[0],i[-1]+1)
            month=day[:7];q=plan.purchased_kwh.to_numpy()[period]*factor
            rate=plan.rate_usd_kwh.to_numpy()[period]
            b=base[:,period];delivered,moved=schedule(b,flex[:,period],rate,all_active,room,STANDARD)
            np.testing.assert_allclose(delivered.sum(axis=1),b.sum(axis=1),atol=1e-8)
            actual=delivered.sum(axis=0);baseline=b.sum(axis=0)
            cost=settlement(q,actual,ctx.da_usd_mwh.to_numpy()[period]/1000,ctx.rt_usd_mwh.to_numpy()[period]/1000)
            gross+=delivered@rate;ref+=flat*b.sum(axis=1);monthly_shift+=moved.sum(axis=1);month_cost+=cost.sum()
            daily.append(dict(date=day,forecast=arm,mae_kwh=np.abs(q-baseline).mean(),peak_kw=actual.max(),
                              cost_usd=cost.sum(),shifted_kwh=moved.sum(),energy_kwh=actual.sum()))
            output.append(pd.DataFrame(dict(timestamp_utc=dates[period],forecast=arm,actual_baseline_kwh=baseline,
                delivered_kwh=actual,purchased_kwh=q,posted_usd_kwh=rate,shifted_kwh=moved.sum(axis=0),cost_usd=cost)))
            if j==len(unique)-1 or unique[j+1][:7]!=month:
                for cap in (0.,.02,.05):
                    net,rebate=protected_bill(gross,ref,cap)
                    assert np.all(net<=(1+cap)*ref+1e-8)
                    bills.append(pd.DataFrame(dict(customer=ids,month=month,forecast=arm,allowance=cap,
                        gross_usd=gross.copy(),reference_usd=ref.copy(),rebate_usd=rebate,net_usd=net,
                        bill_change_pct=100*(net/ref-1),shifted_kwh=monthly_shift.copy())))
                    balance.append(dict(month=month,forecast=arm,allowance=cap,cost_usd=month_cost,
                        net_usd=net.sum(),rebate_usd=rebate.sum(),margin_usd=net.sum()-month_cost))
                gross.fill(0.);ref.fill(0.);monthly_shift.fill(0.);month_cost=0.
    h=pd.concat(output,ignore_index=True);d=pd.DataFrame(daily);b=pd.concat(bills,ignore_index=True);m=pd.DataFrame(balance)
    h.to_parquet(OUT/'hourly.parquet',index=False,compression='zstd')
    b.to_parquet(OUT/'household_monthly.parquet',index=False,compression='zstd')
    d.to_csv(OUT/'daily.csv',index=False);m.to_csv(OUT/'monthly.csv',index=False)
    ci=summarize_uncertainty(d,n);ci.to_csv(OUT/'paired_daily_ci.csv',index=False)
    stats=[]
    for arm,g in h.groupby('forecast'):
        protected=b.query("forecast==@arm and allowance==.02")
        ledger=m.query("forecast==@arm and allowance==.02")
        err=g.actual_baseline_kwh-g.purchased_kwh
        summary=dict(forecast=arm,mae_kwh=err.abs().mean(),mae_kwh_per_home=err.abs().mean()/n,
            rmse_kwh=np.sqrt(np.mean(err**2)),cost_usd=g.cost_usd.sum(),cost_usd_per_home=g.cost_usd.sum()/n,
            max_coincident_kw=g.delivered_kwh.max(),max_coincident_kw_per_home=g.delivered_kwh.max()/n,
            shifted_kwh_per_home=g.shifted_kwh.sum()/n,mean_monthly_net_bill_usd=protected.net_usd.mean(),
            mean_monthly_bill_change_pct=protected.bill_change_pct.mean(),p95_monthly_bill_change_pct=protected.bill_change_pct.quantile(.95),
            max_monthly_bill_change_pct=protected.bill_change_pct.max(),rebates_usd=ledger.rebate_usd.sum(),
            rebate_recipients=int(protected.loc[protected.rebate_usd>1e-8,'customer'].nunique()),margin_usd=ledger.margin_usd.sum(),
            shortfall_months=int((ledger.margin_usd<0).sum()))
        stats.append(summary)
        np.testing.assert_allclose(ledger.cost_usd.sum(),g.cost_usd.sum(),atol=1e-7)
    s=pd.DataFrame(stats).set_index('forecast')
    sc=s.loc['no_weather'].cost_usd-s.loc['weather'].cost_usd
    # With identical market days and a single purchasing multiplier, the
    # purchase-only component is inherited mechanically from the original policy.
    a=h[h.forecast=='weather'].set_index('timestamp_utc').sort_index()
    z=h[h.forecast=='no_weather'].set_index('timestamp_utc').sort_index()
    purchase_saving=((ctx.da_usd_mwh-ctx.rt_usd_mwh)*(z.purchased_kwh-a.purchased_kwh)/1000).sum()
    delivery_saving=(ctx.rt_usd_mwh*(z.delivered_kwh-a.delivered_kwh)/1000).sum()
    np.testing.assert_allclose(sc,purchase_saving+delivery_saving,rtol=0,atol=1e-7)
    result=dict(primary_homes=len(original),transfer_homes=n,overlap_homes=0,eligible_appliance_participants=int(all_active.sum()),
        calibration_end_exclusive=str(CUT),original_development_kwh=devold,transfer_development_kwh=devnew,
        purchase_multiplier=factor,test_hours=len(dates),test_days=len(np.unique(day_keys)),flat_reference_usd_kwh=flat,
        test_reference_bytes=(OUT/'test_inputs.npz').stat().st_size,
        purchase_quantity_component_usd=purchase_saving,realized_delivery_component_usd=delivery_saving,
        weather_procurement_saving_usd=sc,weather_procurement_saving_usd_per_home=sc/n,
        rate_source_sha256=hashlib.sha256(price_file.read_bytes()).hexdigest(),
        input_sha256=hashlib.sha256((OUT/'test_inputs.npz').read_bytes()).hexdigest(),arms=s.T.to_dict())
    (OUT/'evidence.json').write_text(json.dumps(result,indent=2)+'\n')
    s.to_csv(OUT/'summary.csv')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--rebuild-inputs',action='store_true')
    args=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if args.rebuild_inputs or not (OUT/'test_inputs.npz').exists(): assemble()
    evaluate()
