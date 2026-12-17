"""Benchmark household scheduling at nested real cohort sizes on a fixed tariff."""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import HOURS, TZ, hourly_household
from .pricing import schedule
from .simulate import load_scenarios


def run(root):
    out = root/'outputs/policy'
    ids = pd.read_csv(root/'data/scaling/cohort.csv').household_id.to_numpy()
    local = HOURS.tz_convert(TZ)
    dev = local < pd.Timestamp('2018-06-30', tz=TZ)
    july = local.month == 7
    base, flex = (np.empty((len(ids), july.sum())) for _ in range(2))
    room = np.empty(len(ids))
    start_read = time.perf_counter()
    for i, customer in enumerate(ids):
        path = root/f'data/raw/resstock/profiles/{customer}-0.parquet'
        frame, _ = hourly_household(path,customer)
        base[i] = frame.baseline_kwh[july]
        flex[i] = frame.flexible_kwh[july]
        room[i] = max(0.05,3*frame.flexible_kwh[dev].mean())
    read_seconds=time.perf_counter()-start_read
    hourly = pd.read_parquet(out/'hourly.parquet')
    panel = hourly.query("policy=='wholesale' and forecast=='weather' and response=='standard'").set_index('timestamp_utc')
    rates = panel.loc[HOURS[july]].rate_usd_kwh.to_numpy()
    rows=[]
    for n in [10,100,1000]:
        if n>len(ids):
            continue
        active, behavior=load_scenarios(ids[:n],np.zeros(n,dtype=bool))['standard']
        timings=[]
        for case in range(6):  # warm up once, report median of five measured executions
            started = time.perf_counter()
            shifted = 0.0
            for day in range(0,len(rates),24):
                h=slice(day,day+24)
                delivered,moved=schedule(base[:n,h],flex[:n,h],rates[h],active,room[:n],behavior)
                shifted+=moved.sum()
                np.testing.assert_allclose(delivered.sum(axis=1),base[:n,h].sum(axis=1),atol=1e-8)
            if case:
                timings.append(time.perf_counter()-started)
        rows.append(dict(profiles=n,days=len(rates)//24,profile_hours=n*len(rates),
                         repeats=len(timings),median_compute_seconds=np.median(timings),
                         min_compute_seconds=min(timings),payload_mib=2*n*len(rates)*8/2**20,
                         shifted_kwh=shifted,all_profiles_source_read_seconds=read_seconds))
    pd.DataFrame(rows).to_csv(out/'response_scaling.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('.'))
    args=parser.parse_args()
    run(args.root)
