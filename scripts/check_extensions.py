"""Check portable transfer inputs, ledger corrections, and the saved SPARQL evidence."""
if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdflib import Graph

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.stream_graph import verify_details


def main():
    stream=ROOT/'outputs/stream'
    evidence=json.loads((stream/'evidence.json').read_text())
    linked=verify_details(stream)
    pd.testing.assert_frame_equal(linked,pd.read_csv(stream/'revision_summary.csv'),atol=1e-8,rtol=0)
    if evidence["customer_versions"] != 4500 or evidence["posting_versions"] != 45:
        raise ValueError("Incomplete protected-bill revision history")
    assert evidence['checkpoint_next_offset_after_crash']<=evidence['crash_inside_microbatch_at_offset']
    assert evidence['rolled_back_processed_events']==8 and evidence['accepted_after_watermark']==2
    post=pd.read_csv(stream/'postings.csv').query("month=='2018-07' and arm=='weather'")
    assert post.version.tolist()==[1,2,3] and np.ptp(post.cost)>.01
    g=Graph().parse(data=gzip.decompress((stream/'provenance.ttl.gz').read_bytes()),format='turtle')
    for file,count in [('decision_lineage.rq',368),('ledger_reconciliation.rq',12)]:
        rows=list(g.query((ROOT/'src/stream_queries'/file).read_text()))
        assert len(rows)==count
    a=pd.read_csv(stream/'monthly.csv')
    b=pd.read_csv(ROOT/'outputs/policy/portfolio_monthly.csv').query(
        "policy=='optimized' and response=='standard' and forecast in ['weather','no_weather']")
    both=a.merge(b,left_on=['month','arm','allowance'],right_on=['month','forecast','allowance'],validate='one_to_one')
    assert len(both)==36
    np.testing.assert_allclose(both.margin,both.margin_usd,rtol=0,atol=1e-8)
    transfer=ROOT/'outputs/transfer'
    e=json.loads((transfer/'evidence.json').read_text())
    with np.load(transfer/'test_inputs.npz',allow_pickle=False) as data:
        assert data['baseline_wh'].shape==(900,4417)
        assert (data['eligible_wh']<=data['baseline_wh']).all()
        assert len(np.intersect1d(data['household_ids'],pd.read_csv(ROOT/'data/processed/cohort.csv').household_id))==0
        np.testing.assert_allclose(e['purchase_multiplier'],data['dev_kwh_by_customer'].sum()/data['dev_original_portfolio_kwh'])
    forecast=pd.read_parquet(ROOT/'outputs/forecast/predictions.parquet').set_index('timestamp_utc')
    original=pd.read_parquet(ROOT/'outputs/policy/hourly.parquet').query("policy=='optimized' and response=='standard'")
    transfer_hours=pd.read_parquet(transfer/'hourly.parquet')
    for arm,data in transfer_hours.groupby('forecast'):
        h=data.set_index('timestamp_utc').sort_index()
        orig=original[original.forecast==arm].set_index('timestamp_utc').loc[h.index]
        np.testing.assert_allclose(h.posted_usd_kwh,orig.rate_usd_kwh,atol=0,rtol=0)
        np.testing.assert_allclose(h.purchased_kwh,forecast.loc[h.index,arm+'_kwh']*e['purchase_multiplier'],rtol=0,atol=1e-10)
    np.testing.assert_allclose(e['weather_procurement_saving_usd'],e['purchase_quantity_component_usd']+
                               e['realized_delivery_component_usd'],rtol=0,atol=1e-7)
    print('Verified stream recovery, three July postings, SPARQL lineage and balances, and disjoint-cohort transfer decisions.')


if __name__=='__main__':
    main()
