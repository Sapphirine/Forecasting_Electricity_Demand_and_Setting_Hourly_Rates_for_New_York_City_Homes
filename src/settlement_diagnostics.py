"""Check hourly settlement against 15-minute loads and actual dispatch prices."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import ENERGY_COLS, HOURS


def build_quarters(root, out):
    profiles = root/'data/raw/resstock/profiles'
    buildings = pd.read_csv(root/'data/processed/cohort.csv')
    quarters = pd.date_range(HOURS[0], periods=len(HOURS)*4, freq='15min')
    total = np.zeros(len(quarters))
    flexible = np.zeros(len(quarters))
    for customer in buildings.household_id:
        frame = pd.read_parquet(profiles/f'{customer}-0.parquet', columns=['timestamp', *ENERGY_COLS])
        actual_start = pd.DatetimeIndex(frame.timestamp).tz_localize('Etc/GMT+5').tz_convert('UTC')-pd.Timedelta(minutes=15)
        assert actual_start.equals(quarters)
        e = frame[ENERGY_COLS].to_numpy()
        total += e[:,0]
        flexible += np.minimum(e[:,0],e[:,1:].sum(axis=1))
    rt = pd.read_parquet(root/'data/processed/realtime_intervals.parquet')
    ends = pd.DatetimeIndex(rt.interval_end_utc)
    starts = pd.DatetimeIndex(rt.timestamp_utc)
    assert starts[0] == quarters[0] and np.array_equal(starts[1:].values,ends[:-1].values)
    assert ends[-1] == quarters[-1] + pd.Timedelta(minutes=15)
    x = (starts.append(ends[-1:])-quarters[0]).total_seconds().to_numpy()
    cumulative = np.r_[0., np.cumsum(rt.rt_usd_mwh.to_numpy()*rt.duration_seconds.to_numpy())]
    integrated = np.interp(np.arange(len(quarters)+1)*900.,x,cumulative)
    quarter = pd.DataFrame(dict(timestamp_utc=quarters,baseline_kwh=total, flexible_kwh=flexible,
                                rt_usd_mwh=np.diff(integrated)/900.))
    quarter.to_parquet(out/'quarterhour_inputs.parquet',compression='zstd',index=False)
    return quarter


def evaluate(root, out, rebuild=False):
    path = out/'quarterhour_inputs.parquet'
    quarter = (build_quarters(root,out) if rebuild or not path.exists() else pd.read_parquet(path))
    quarter = quarter.set_index('timestamp_utc')
    results=[]
    hourly = pd.read_parquet(out/'hourly.parquet')
    ctx = pd.read_parquet(root/'data/processed/context.parquet').set_index('timestamp_utc')
    for key, batch in hourly.groupby(['forecast','policy','response']):
        h = batch.sort_values('timestamp_utc').set_index('timestamp_utc')
        qidx = pd.date_range(h.index[0],end=h.index[-1]+pd.Timedelta(minutes=45),freq='15min')
        q = quarter.loc[qidx]
        baseline = q.baseline_kwh.to_numpy().reshape(-1,4)
        flexible = q.flexible_kwh.to_numpy().reshape(-1,4)
        np.testing.assert_allclose(baseline.sum(axis=1),h.baseline_kwh,atol=1e-6)
        eligible = flexible.sum(axis=1)
        share = np.divide(flexible,eligible[:,None],out=np.zeros_like(flexible),where=eligible[:,None]>0)
        leaving = h.shifted_kwh.to_numpy()[:,None]*share
        arriving = (h.actual_kwh-h.baseline_kwh+h.shifted_kwh).to_numpy()[:,None]/4
        load = baseline-leaving+arriving
        assert np.min(load) >= -1e-9
        np.testing.assert_allclose(load.sum(axis=1),h.actual_kwh,atol=1e-7)
        planned = h.purchased_kwh.to_numpy()[:,None]/4
        rt = q.rt_usd_mwh.to_numpy().reshape(-1,4)/1000
        cost = h.da_cost_usd.sum() + (rt*(load-planned)).sum()
        # Changing only settlement interval prices while preserving a flat within-hour
        # load separates interval pricing from the actual 15-minute load shape.
        uniform = h.da_cost_usd.sum() + (rt*((h.actual_kwh.to_numpy()[:,None]/4)-planned)).sum()
        results.append((*key,h.cost_usd.sum(),uniform,cost,cost-h.cost_usd.sum(),len(qidx)))
    columns = ['forecast','policy','response','official_hourly_cost_usd','uniform_dispatch_cost_usd',
               'quarter_shape_cost_usd','difference_usd','quarter_hours']
    pd.DataFrame(results,columns=columns).to_csv(out/'quarterly_settlement.csv',index=False)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    parser.add_argument('--rebuild-quarter-inputs',action='store_true')
    args=parser.parse_args()
    evaluate(args.root,args.root/'outputs/policy',args.rebuild_quarter_inputs)
