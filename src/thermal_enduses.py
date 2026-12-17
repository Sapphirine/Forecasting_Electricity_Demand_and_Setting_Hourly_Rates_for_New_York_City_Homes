"""Stage ResStock upgrade-12 heating for settlement and May thermal output for calibration."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .citywide_inputs import EXPECTED_END, TAIL_BYTES, request_range
from .ingest import DATA, HOURS, RELEASE

OUT = DATA / "thermal"
HVAC = ("heating", "heating_hp_bkup", "heating_fans_pumps", "heating_hp_bkup_fa", "cooling", "cooling_fans_pumps")
ELECTRIC = {k: f"out.electricity.{k}.energy_consumption" for k in ("total", *HVAC)}
HEAT_TH = "out.load.heating.energy_delivered.kbtu"
COOL_TH = "out.load.cooling.energy_delivered.kbtu"
MAY = (HOURS.tz_convert("America/New_York").month == 5)
KBTU_TO_KWH = 0.29307107


def upgrade_profile(home, *, wet_appliances=False):
    url = f"{RELEASE}/timeseries_individual_buildings/by_state/upgrade=12/state=NY/{home}-12.parquet"
    start, _, size, tail, etag = request_range(url, f"bytes=-{TAIL_BYTES}")
    footer_length = int.from_bytes(tail[-8:-4], "little") + 8
    if footer_length > len(tail) or tail[-4:] != b"PAR1":
        raise ValueError(f"Unexpected footer for {home}")
    meta = pq.read_metadata(io.BytesIO(b"PAR1" + tail[-footer_length:]))
    if meta.num_row_groups != 1 or meta.num_rows != len(EXPECTED_END):
        raise ValueError(f"Unexpected shape for {home}")
    wet = [f"out.electricity.{use}.energy_consumption" for use in
           ("dishwasher", "clothes_washer", "clothes_dryer")] if wet_appliances else []
    names = ["timestamp", "bldg_id", *ELECTRIC.values(), HEAT_TH, *wet]
    columns = [meta.row_group(0).column(meta.schema.names.index(n)) for n in names]
    ranges = [(c.dictionary_page_offset if c.has_dictionary_page else c.data_page_offset, c.total_compressed_size)
              for c in columns]
    front_end = max(begin + length for begin, length in ranges if begin < start)
    begin, end, size2, front, tag2 = request_range(url, f"bytes=0-{front_end-1}", etag)
    if (begin, end, size2, tag2) != (0, front_end, size, etag):
        raise ValueError(f"Changed source for {home}")
    stream = io.BytesIO()
    stream.write(front)
    stream.seek(start)
    stream.write(tail)
    table = pq.ParquetFile(stream).read(columns=names)
    electric, heat = decode_profile(table, home, HEAT_TH)
    if wet_appliances:
        wet_wh = np.zeros(len(HOURS), dtype=np.int32)
        for col in wet:
            quarter = table[col].to_numpy() * 1000
            whole = np.rint(quarter)
            if np.any(whole < 0) or not np.allclose(quarter, whole, rtol=0, atol=1e-5):
                raise ValueError(f"Invalid appliance electricity for {home}, {col}")
            wet_wh += whole.astype(np.int32).reshape(-1, 4).sum(axis=1)
        electric["wet_wh"] = wet_wh
        return electric, heat, etag
    return electric, heat


def decode_profile(table, home, thermal_column):
    np.testing.assert_array_equal(table["timestamp"].to_numpy(), EXPECTED_END)
    if not (table["bldg_id"].to_numpy() == home).all():
        raise ValueError(f"Household ID mismatch at {home}")
    # Source electric end uses are rounded to Wh for each quarter hour.
    electric = {}
    for key, column in ELECTRIC.items():
        values = table[column].to_numpy() * 1000.
        wh = np.rint(values)
        if (wh < 0).any() or not np.allclose(values, wh, rtol=0, atol=1e-5):
            raise ValueError(f"Unexpected electricity data for {home}, {column}")
        electric[key] = wh.astype("int32").reshape(-1, 4).sum(axis=1)
    output = table[thermal_column].to_numpy().reshape(-1, 4).sum(axis=1) * KBTU_TO_KWH
    return electric, output


def main():
    homes = pd.read_csv(DATA / "processed/cohort.csv").household_id.to_numpy()
    metadata = pd.read_parquet(OUT / "dwelling_metadata.parquet")
    equipped = metadata.loc[homes, "in.hvac_cooling_type"].ne("None").to_numpy(dtype=bool)
    sources = {"baseline": [], "upgrade12": []}
    for home in homes:
        raw = DATA / f"raw/resstock/profiles/{home}-0.parquet"
        table = pq.ParquetFile(raw).read(columns=["timestamp", "bldg_id", *ELECTRIC.values(), COOL_TH])
        sources["baseline"].append(decode_profile(table, home, COOL_TH))
    with ThreadPoolExecutor(12) as pool:
        sources["upgrade12"] = list(pool.map(upgrade_profile, homes))
    measured = pd.read_parquet(DATA / "electrification/upgrade12_portfolio_hourly.parquet").set_index("timestamp_utc")
    baseline = pd.read_parquet(DATA / "citywide/annual_hourly.parquet").set_index("timestamp_utc")
    pd.testing.assert_index_equal(measured.index, HOURS, check_names=False)
    pd.testing.assert_index_equal(baseline.index, HOURS, check_names=False)
    index = HOURS.rename("timestamp_utc")
    meter = pd.DataFrame(index=index)
    frames = {}
    for prefix, profiles in sources.items():
        label = "cooling" if prefix == "baseline" else "heating"
        frames[f"may_{label}_thermal_kwh"] = pd.DataFrame(
            np.column_stack([r[1][MAY] for r in profiles]), index=index[MAY], columns=homes)
        active = equipped if prefix == "baseline" else np.ones(len(homes), dtype=bool)
        gross = sum(r[0]["total"] for r in profiles)
        loads = {}
        for enduse in HVAC:
            loads[enduse] = sum(r[0][enduse] for on, r in zip(active, profiles) if on)
            meter[f"{prefix}_{enduse}_kwh"] = loads[enduse] / 1000.
        background = gross - sum(loads.values())
        if (background < 0).any():
            raise ValueError(f"Negative background in {prefix}")
        meter[f"{prefix}_gross_kwh"] = gross / 1000.
        meter[f"{prefix}_background_kwh"] = background / 1000.
        if prefix == "baseline":
            np.testing.assert_array_equal(gross, baseline.primary100_baseline_wh)
        else:
            np.testing.assert_allclose(gross / 1000., measured.total_kwh, rtol=0, atol=1e-7)
            meter["upgrade12_delivered_heating_kwhth"] = sum(r[1] for r in profiles)
            # Archived heating includes compressor and resistance backup. Reconcile
            # all upgraded dwelling heating columns against the independent portfolio.
            heating = np.column_stack([r[0]["heating"] + r[0]["heating_hp_bkup"] for r in profiles]) / 1000.
            elec = pd.DataFrame(heating, index=index, columns=homes)
            np.testing.assert_allclose(elec.sum(axis=1), measured.heating_kwh, rtol=0, atol=1e-7)
            np.testing.assert_allclose(loads["cooling"] / 1000., measured.cooling_kwh, rtol=0, atol=1e-7)
            frames["upgrade12_household_heating"] = elec
    frames["primary_hvac_meter"] = meter
    OUT.mkdir(exist_ok=True, parents=True)
    for name, frame in frames.items():
        path = OUT / f"{name}.parquet"
        temp = path.with_suffix(".parquet.tmp")
        frame.to_parquet(temp, compression="zstd")
        temp.replace(path)
        print(name, frame.shape, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
