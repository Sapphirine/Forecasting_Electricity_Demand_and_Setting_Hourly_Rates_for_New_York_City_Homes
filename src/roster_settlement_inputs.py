"""Rebuild the compact pre-July, design-weighted baseline used in the settlement comparison."""

import hashlib

import numpy as np
import pandas as pd

if not __package__:
    from _entrypoint import direct_script_package

    __package__ = direct_script_package()

from .citywide_inputs import CACHE, INPUT, TEST
from .ingest import HOURS, ROOT

HISTORY = INPUT / "stratified_100_history.parquet"
ROSTER = ROOT / "outputs/housing_sampling/representative_100.csv"


def main():
    members = pd.read_csv(ROSTER).set_index("household_id")
    manifest = pd.read_parquet(INPUT / "source_manifest.parquet").set_index(
        "household_id"
    )
    profiles = []
    for i in members.index:
        with np.load(CACHE / f"{i}.npz", allow_pickle=False) as archive:
            values = archive["values"]
            digest = hashlib.sha256(values.astype("<u4").tobytes()).hexdigest()
            if digest != manifest.at[i, "hourly_wh_sha256"] or values.shape != (
                2,
                len(HOURS),
            ):
                raise ValueError(
                    f"Annual hourly source differs from the citywide manifest for {i}"
                )
            profiles.append(values[0])
    per_home_wh = np.average(profiles, axis=0, weights=members.expansion_weight)
    test = HOURS >= TEST
    released = pd.read_parquet(
        ROOT / "outputs/housing_sampling/representative_hourly.parquet"
    )
    pd.testing.assert_index_equal(
        HOURS[test], pd.DatetimeIndex(released.timestamp_utc), check_names=False
    )
    np.testing.assert_allclose(
        per_home_wh[test], released.representative_w_per_home, rtol=0, atol=1e-8
    )
    history = pd.DataFrame(
        {"timestamp_utc": HOURS[~test], "stratified_wh_per_home": per_home_wh[~test]}
    )
    history.to_parquet(HISTORY, index=False, compression="zstd")
    print(
        f"Verified {len(members)} full-year source hashes and saved {len(history)} pre-test hours."
    )


if __name__ == "__main__":
    main()
