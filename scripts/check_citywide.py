"""Independently reconcile the complete NYC ResStock expansion with both prior cohorts."""
if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT/'data/citywide'


def similar(left, right, atol=1e-7):
    np.testing.assert_allclose(left, right, atol=atol, rtol=1e-10)


def check(folder):
    manifest = json.loads((INPUT/'manifest.json').read_text())
    for name,digest in manifest['hashes'].items():
        with (INPUT/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError(f'Portable input checksum mismatch for {name}.')
    homes = pd.read_csv(INPUT/'cohort.csv').set_index('household_id')
    source = pd.read_parquet(INPUT/'source_manifest.parquet').set_index('household_id')
    assert source.index.equals(homes.index) and homes.index.is_unique
    assert len(homes)==manifest['eligible']==12854 and homes.county.nunique()==5
    assert manifest['source_quarter_hours']==12854*35040
    prior = pd.read_csv(ROOT/'data/scaling/cohort.csv')
    np.testing.assert_array_equal(homes.index[:1000],prior.household_id)
    assert set(homes[homes.prior_use=='new'].index).isdisjoint(set(prior.household_id))
    assert (homes.occupancy=='Occupied').all()
    annual = pd.read_parquet(INPUT/'annual_hourly.parquet').set_index('timestamp_utc')
    assert len(annual)==8760 and not annual.index.has_duplicates
    test = annual.index[annual.index>=pd.Timestamp('2018-07-01',tz='America/New_York')]
    pre = annual.index<pd.Timestamp('2018-06-30',tz='America/New_York')
    for group,block in homes.groupby('prior_use'):
        assert block.development_baseline_wh.sum()==annual.loc[pre,group+'_baseline_wh'].sum()
        assert block.development_flexible_wh.sum()==annual.loc[pre,group+'_flexible_wh'].sum()
    run = json.loads((folder/'run.json').read_text())
    h = pd.read_parquet(folder/'hourly.parquet')
    b = pd.read_parquet(folder/'household_monthly.parquet')
    s = pd.read_csv(folder/'summary.csv').set_index(['scope','method','forecast'])
    city = h[h.scope=='all']
    months = b.month.nunique()
    assert months==6 and len(b)==12854*months*2
    assert not b.duplicated(['household_id','month','forecast']).any()
    similar(b.rebate_usd,np.maximum(0,b.gross_usd-1.02*b.reference_usd))
    similar(b.net_usd,b.gross_usd-b.rebate_usd)
    assert (b.net_usd<=1.02*b.reference_usd+1e-9).all()
    similar(b.baseline_kwh*run['flat_usd_kwh'],b.reference_usd)
    price = pd.read_parquet(ROOT/'data/processed/context.parquet').set_index('timestamp_utc').loc[test]
    da,rt = price.da_usd_mwh/1000,price.rt_usd_mwh/1000
    for (scope,method,arm),block in h.groupby(['scope','method','forecast']):
        block=block.set_index('timestamp_utc')
        assert block.index.equals(test)
        expected=(annual.filter(like='_baseline_wh').sum(axis=1) if scope=='all' else annual[scope+'_baseline_wh'])
        similar(block.baseline_kwh,expected.loc[test]/1000)
        cost=da*block.purchased_kwh+rt*(block.delivered_kwh-block.purchased_kwh)
        similar(cost,block.cost_usd)
        row=s.loc[scope,method,arm]
        similar(row.cost_usd,cost.sum())
        similar(row.mae_kwh,(block.purchased_kwh-block.baseline_kwh).abs().mean())
        similar(row.maximum_kw,block.delivered_kwh.max())
        bill=b[(b.forecast==arm) & (True if scope=='all' else b.scope==scope)]
        similar(row.margin_usd,bill.net_usd.sum()-cost.sum())
        similar(bill.gross_usd.sum(),(block.rate_usd_kwh*block.delivered_kwh).sum())
        similar(bill.baseline_kwh.sum(),block.baseline_kwh.sum())
        similar(block.groupby('day').delivered_kwh.sum(),block.groupby('day').baseline_kwh.sum())
        similar(bill.shifted_kwh.sum(),block.shifted_kwh.sum())
    for arm in ['weather','no_weather']:
        all_hours=city[(city.forecast==arm) & (city.method=='scaled')].set_index('timestamp_utc')
        aggregate=h[(h.scope!='all') & (h.forecast==arm)].groupby('timestamp_utc').sum(numeric_only=True)
        for k in ['purchased_kwh','cost_usd','baseline_kwh','delivered_kwh','shifted_kwh']:
            similar(all_hours[k],aggregate[k])
    old100 = pd.read_parquet(ROOT/'outputs/policy/household_monthly.parquet').query(
        "policy=='optimized' and response=='standard' and allowance==.02 and forecast in ['weather','no_weather']")
    old900 = pd.read_parquet(ROOT/'outputs/transfer/household_monthly.parquet').query('allowance==.02').rename(columns={'customer':'household_id'})
    keys=['household_id','month','forecast']
    cols=['gross_usd','net_usd','reference_usd','rebate_usd','shifted_kwh']
    for scope,old in [('primary100',old100),('prior900',old900)]:
        a,before=b[b.scope==scope].set_index(keys).sort_index(),old.set_index(keys).sort_index()
        assert a.index.equals(before.index)
        similar(a[cols],before[cols])
    pred = pd.read_parquet(folder/'refitted_predictions.parquet').set_index('timestamp_utc')
    assert (pred.fit_history_end_utc<=pred.decision_utc).all() and pred.fit_history_end_utc.nunique()==27
    for arm in ['weather','no_weather']:
        ref=city[(city.forecast==arm)&(city.method=='refitted')].set_index('timestamp_utc')
        similar(ref.purchased_kwh,pred[arm])
        similar(ref.baseline_kwh,pred.actual)
    print(f'Citywide audit passed for {len(homes):,} occupied model dwellings, {len(test):,} hours, '
          f'{len(b):,} protected monthly bills and all 1,000 previously evaluated IDs.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/citywide')
    check(p.parse_args().output)
