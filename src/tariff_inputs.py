"""Frozen household meters for validation, clustering, baseline hedges and enrollment."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package
    __package__ = direct_script_package()

from .citywide_inputs import CACHE, CUTOFF, HOURS, INPUT

DEVELOPMENT = INPUT / 'development'


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_development():
    """Freeze the pre-test prefix of every authenticated annual ResStock meter."""
    source = json.loads((INPUT / 'manifest.json').read_text())
    for name in ('source_manifest.parquet', 'cohort.csv'):
        assert sha256(INPUT / name) == source['hashes'][name], name
    packed = pd.read_parquet(INPUT / 'source_manifest.parquet').set_index('household_id')
    homes = pd.read_csv(INPUT / 'cohort.csv').set_index('household_id')
    times = HOURS[HOURS < CUTOFF]
    assert len(times) == source['development_hours']
    DEVELOPMENT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=DEVELOPMENT) as tmp:
        staging = Path(tmp)
        files = {}
        for start in range(0, len(homes), 500):
            ids = homes.index[start:start + 500].to_numpy()
            panel = np.empty((len(ids), 2, len(times)), dtype=np.uint32)
            for i, customer in enumerate(ids):
                with np.load(CACHE / f'{customer}.npz', allow_pickle=False) as cache:
                    annual = cache['values']
                digest = hashlib.sha256(annual.astype('<u4').tobytes()).hexdigest()
                if digest != packed.at[customer, 'hourly_wh_sha256']:
                    raise ValueError(f'Source meter checksum mismatch for {customer}')
                panel[i] = annual[:, :len(times)]
            if panel.max() <= np.iinfo('uint16').max:
                panel = panel.astype('uint16')
            name = f'households-{start:05d}.npz'
            np.savez_compressed(staging / name, household_id=ids,
                                baseline_wh=panel[:, 0], flexible_wh=panel[:, 1])
            files[name] = sha256(staging / name)
        manifest = dict(source_url=source['source_url'],
                        source_manifest_sha256=source['hashes']['source_manifest.parquet'],
                        homes=len(homes), hours=len(times), unit='Wh',
                        first_interval_utc=times[0].isoformat(),
                        end_exclusive_utc=CUTOFF.tz_convert('UTC').isoformat(), hashes=files)
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        for name in [*files, 'manifest.json']:
            (staging / name).replace(DEVELOPMENT / name)


def read_development():
    """Return citywide cohort, baseline Wh, flexible Wh and UTC interval starts."""
    homes = pd.read_csv(INPUT / 'cohort.csv').set_index('household_id')
    times = HOURS[HOURS < CUTOFF]
    manifest = json.loads((DEVELOPMENT / 'manifest.json').read_text())
    if (not homes.index.is_unique or manifest['homes'] != len(homes)
            or manifest['hours'] != len(times) or manifest['unit'] != 'Wh'
            or times[0] != pd.Timestamp(manifest['first_interval_utc'])
            or CUTOFF != pd.Timestamp(manifest['end_exclusive_utc'])
            or sha256(INPUT / 'source_manifest.parquet') != manifest['source_manifest_sha256']):
        raise ValueError('Development source, roster or hourly cutoff changed.')
    base, flex = [np.empty((len(homes), len(times)), dtype=np.uint32) for _ in range(2)]
    start = 0
    for name, digest in sorted(manifest['hashes'].items()):
        path = DEVELOPMENT / name
        if sha256(path) != digest:
            raise ValueError(f'Development block checksum mismatch: {path}')
        with np.load(path, allow_pickle=False) as f:
            ids = f['household_id']
            block = slice(start, start + len(ids))
            np.testing.assert_array_equal(ids, homes.index[block])
            base[block], flex[block] = f['baseline_wh'], f['flexible_wh']
            if np.any(flex[block] > base[block]):
                raise ValueError(f'Flexible load exceeds baseline in {path}')
            start += len(ids)
    if start != len(homes):
        raise ValueError('Incomplete development roster.')
    annual = pd.read_parquet(INPUT / 'annual_hourly.parquet').set_index('timestamp_utc')
    assert annual.index.equals(HOURS)
    for load, kind in ((base, 'baseline'), (flex, 'flexible')):
        np.testing.assert_array_equal(load.sum(axis=0),
                                      annual.filter(like=f'_{kind}_wh').loc[times].sum(axis=1))
        np.testing.assert_array_equal(load.sum(axis=1), homes[f'development_{kind}_wh'])
    return homes, base, flex, times


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', action='store_true', help='stage from the local annual meter cache')
    parser.add_argument('--check', action='store_true', help='verify the staged pre-test meters')
    args = parser.parse_args()
    if args.build:
        build_development()
    homes, _, _, times = read_development()
    print(f'Verified {len(homes):,} development meters across {len(times):,} hourly intervals.')
