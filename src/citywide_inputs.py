"""Recover all occupied NYC 2018 profiles with projected, version-checked S3 reads."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import re
from pathlib import Path
import tempfile
import threading
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .ingest import DATA, ENERGY_COLS, HOURS, METADATA, RELEASE, cohort, profile_sources

RAW = DATA / 'raw' / 'resstock'
CACHE = RAW / 'citywide-hourly'
INPUT = DATA / 'citywide'
TAIL_BYTES = 131072
COLUMNS = ['timestamp', 'bldg_id', *ENERGY_COLS]
EXPECTED_END = (HOURS.tz_convert('Etc/GMT+5').tz_localize(None)[0]
                + pd.to_timedelta(np.arange(1, 35041) * 15, unit='min')).to_numpy('datetime64[ns]')
CUTOFF = pd.Timestamp('2018-06-30', tz='America/New_York')
TEST = pd.Timestamp('2018-07-01', tz='America/New_York')
STATE = threading.local()


def offsets(meta, customer):
    if meta.num_row_groups != 1 or meta.num_rows != len(EXPECTED_END):
        raise ValueError(f'Unexpected row groups or row count for {customer}.')
    group = meta.row_group(0)
    columns = {group.column(i).path_in_schema: group.column(i) for i in range(group.num_columns)}
    result = {}
    for name in COLUMNS:
        c = columns[name]
        start = c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset
        result[name] = (start, start + c.total_compressed_size)
    return result


def request_range(url, header, etag=None):
    if not hasattr(STATE, 'session'):
        STATE.session = requests.Session()
    headers = {'Range': header}
    if etag:
        headers['If-Match'] = etag
    for attempt in range(6):
        try:
            r = STATE.session.get(url, headers=headers, timeout=(15, 90))
            r.raise_for_status()
            m = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', r.headers.get('Content-Range', ''))
            if r.status_code != 206 or not m:
                raise ValueError(f'Source did not honor range at {url}.')
            start, end, size = map(int, m.groups())
            b = r.content
            if len(b) != end - start + 1 or not r.headers.get('ETag'):
                raise ValueError(f'Incomplete or unversioned byte range at {url}.')
            return start, end+1, size, b, r.headers['ETag']
        except requests.RequestException:
            if attempt == 5:
                raise
            time.sleep(min(8, 2**attempt))


def projected_source(url, customer):
    tail_start, end, size, tail, etag = request_range(url, f'bytes=-{TAIL_BYTES}')
    if end != size or tail[-4:] != b'PAR1':
        raise ValueError('Invalid parquet suffix.')
    footer_length = int.from_bytes(tail[-8:-4], 'little') + 8
    if len(tail) < footer_length:
        tail_start, _, _, tail, _ = request_range(url, f'bytes=-{footer_length}', etag)
    ranges = offsets(pq.read_metadata(io.BytesIO(b'PAR1' + tail[-footer_length:])), customer)
    front_end = max(end for start, end in ranges.values() if start < tail_start)
    start, end, size_check, front, tag_check = request_range(url, f'bytes=0-{front_end-1}', etag)
    if (start, end, size_check, tag_check) != (0, front_end, size, etag) or front[:4] != b'PAR1':
        raise ValueError(f'Source changed while reading {url}.')
    file = io.BytesIO()
    file.write(front)
    file.seek(tail_start)
    file.write(tail)
    file.seek(0)
    return file, (size, len(front)+len(tail), etag, front_end, tail_start,
                  hashlib.sha256(front).hexdigest(), hashlib.sha256(tail).hexdigest())


def encode(source, customer):
    table = pq.ParquetFile(source).read(columns=COLUMNS, use_threads=False)
    np.testing.assert_array_equal(table['timestamp'].to_numpy(), EXPECTED_END)
    ids = table['bldg_id'].to_numpy()
    if not np.all(ids == customer):
        raise ValueError(f'Building ID mismatch for {customer}.')
    # The source reports each kWh column to three decimals. Work in integer Wh.
    wh = []
    for name in ENERGY_COLS:
        value = table[name].to_numpy() * 1000.
        rounded = np.rint(value)
        if not (np.isfinite(value).all() and (rounded >= 0).all()
                and np.max(abs(rounded-value)) < 0.0001):
            raise ValueError(f'Energy resolution or sign changed for {customer}, {name}.')
        wh.append(rounded.astype('int32'))
    eligible = np.sum(wh[1:], axis=0)
    if (eligible > wh[0] + 2).any():
        raise ValueError(f'Flexible energy exceeds total for {customer}.')
    hourly = np.stack([wh[0], np.minimum(wh[0], eligible)]).reshape(2, 8760, 4).sum(axis=-1)
    return hourly.astype('uint32' if hourly.max()>np.iinfo('uint16').max else 'uint16')


def cache_one(task):
    customer, url, original, offline = task
    cache = CACHE / f'{customer}.npz'
    if cache.exists():
        return
    if original.is_file():
        values = encode(original, customer)
        with original.open('rb') as f:
            digest = hashlib.file_digest(f, 'sha256').hexdigest()
        provenance = [original.stat().st_size, 0, '', 0, 0, '', '', digest]
    elif offline:
        raise FileNotFoundError(original)
    else:
        src, info = projected_source(url, customer)
        values = encode(src, customer)
        provenance = [*info, '']
    with tempfile.NamedTemporaryFile(dir=CACHE, delete=False) as f:
        temp = Path(f.name)
        try:
            np.savez(f, values=values, provenance=json.dumps(provenance))
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    temp.replace(cache)


def assemble(selected, staging):
    before = HOURS < CUTOFF
    test = HOURS >= TEST
    primary = pd.read_csv(DATA / 'processed/cohort.csv').household_id.to_numpy()
    used = pd.read_csv(DATA / 'scaling/cohort.csv').household_id.to_numpy()
    ids = selected.household_id.to_numpy()
    np.testing.assert_array_equal(ids[:len(used)], used)
    np.testing.assert_array_equal(ids[:len(primary)], primary)
    selected = selected.copy()
    selected['prior_use'] = np.where(np.isin(ids, primary), 'primary100',
                                     np.where(np.isin(ids, used), 'prior900', 'new'))
    bins = ['primary100', 'prior900', 'new']
    totals = np.zeros((len(bins), 2, len(HOURS)), dtype='int64')
    before_base, before_flex, manifest = [], [], []
    golden_file = INPUT/'source_manifest.parquet'
    golden = pd.read_parquet(golden_file).set_index('household_id') if golden_file.is_file() else None
    for start in range(0, len(ids), 500):
        block = ids[start:start+500]
        panel = np.empty((len(block), 2, test.sum()), dtype='uint32')
        for j, customer in enumerate(block):
            with np.load(CACHE / f'{customer}.npz', allow_pickle=False) as f:
                values = f['values']
                provenance = json.loads(f['provenance'].item())
            panel[j] = values[:, test]
            before_base.append(values[0, before].sum())
            before_flex.append(values[1, before].sum())
            totals[bins.index(selected.prior_use.iloc[start+j])] += values
            digest = hashlib.sha256(values.astype('<u4').tobytes()).hexdigest()
            if golden is not None and digest!=golden.loc[customer,'hourly_wh_sha256']:
                raise ValueError(f'Source energy changed for building {customer}.')
            manifest.append((customer, *provenance, digest))
        dest = staging / f'households-{start:05d}.npz'
        if panel.max() <= np.iinfo('uint16').max:
            panel = panel.astype('uint16')
        np.savez_compressed(dest, household_id=block, baseline_wh=panel[:, 0], flexible_wh=panel[:, 1])
    selected['development_baseline_wh'] = before_base
    selected['development_flexible_wh'] = before_flex
    selected.to_csv(staging/'cohort.csv', index=False)
    yearly = pd.DataFrame({'timestamp_utc': HOURS})
    for i, name in enumerate(bins):
        yearly[f'{name}_baseline_wh'] = totals[i, 0]
        yearly[f'{name}_flexible_wh'] = totals[i, 1]
    yearly.to_parquet(staging/'annual_hourly.parquet', compression='zstd', index=False)
    mf = pd.DataFrame(manifest,columns=['household_id','object_bytes','network_bytes','etag','prefix_bytes',
                                       'suffix_start','prefix_sha256','suffix_sha256','full_sha256','hourly_wh_sha256'])
    mf.to_parquet(staging/'source_manifest.parquet', compression='zstd', index=False)
    artifacts = {}
    for p in sorted(staging.glob('*')):
        if p.suffix in ['.csv','.npz','.parquet']:
            with p.open('rb') as f:
                artifacts[p.name] = hashlib.file_digest(f, 'sha256').hexdigest()
    meta = dict(eligible=len(ids), source_quarter_hours=len(ids)*35040, development_hours=int(before.sum()),
                test_hours=int(test.sum()), raw_object_bytes=int(mf.object_bytes.sum()),
                source_url=f'{RELEASE}/timeseries_individual_buildings/by_state/upgrade=0/state=NY/{{household_id}}-0.parquet',
                original_cache=int((mf.network_bytes==0).sum()), projected_bytes=int(mf.network_bytes.sum()),
                metadata_url=f'{RELEASE}/metadata_and_annual_results/by_state/state=NY/parquet/{METADATA}',
                metadata_sha256=hashlib.sha256((RAW/METADATA).read_bytes()).hexdigest(), hashes=artifacts)
    (staging/'manifest.json').write_text(json.dumps(meta, indent=2)+'\n')
    for filename in [*artifacts,'manifest.json']:
        (staging/filename).replace(INPUT/filename)
    print(f"Packaged {len(ids)} homes for {test.sum()} test hours; {meta['projected_bytes']:,} projected bytes.",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=32)
    p.add_argument('--offline', action='store_true')
    args = p.parse_args()
    from .ingest import source
    fetched = source(f'{RELEASE}/metadata_and_annual_results/by_state/state=NY/parquet/{METADATA}', RAW/METADATA, args.offline)
    pinned = pd.read_csv(DATA/'processed/source_manifest.csv').set_index('path')
    if fetched['sha256'] != pinned.loc[fetched['path'],'sha256']:
        raise ValueError('The state metadata differs from the original release.')
    _, count = cohort(RAW/METADATA, 1)
    selected, _ = cohort(RAW/METADATA, count)
    CACHE.mkdir(parents=True, exist_ok=True)
    INPUT.mkdir(parents=True, exist_ok=True)
    tasks = [(int(i),u,path,args.offline) for i,(u,path) in zip(selected.household_id,profile_sources(DATA/'raw',selected))]
    with ThreadPoolExecutor(args.workers) as executor:
        for n, _ in enumerate(executor.map(cache_one, tasks), 1):
            if n % 500 == 0:
                print(f'Cached {n:,}/{count:,} validated profiles',flush=True)
    with tempfile.TemporaryDirectory(dir=RAW) as staging:
        assemble(selected,Path(staging))


if __name__ == '__main__':
    main()
