"""Verify a repeat hardware run against published scientific results and record its scope."""
if not __debug__:
    raise RuntimeError("This command needs assertion checks. Disable Python optimization.")

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"


def read(path):
    return json.loads(path.read_text())


def check_columns(ref, repeat, names):
    pd.testing.assert_frame_equal(pd.read_csv(ref)[names], pd.read_csv(repeat)[names],
                                  check_exact=False, atol=1e-6, rtol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path, help="Repeat run folder (layout in docs/reproduction.md)")
    parser.add_argument("--ingest", type=Path, help="Optional repeat checkout containing regenerated data/processed")
    parser.add_argument("--receipt", type=Path, default=OUTPUTS/"reproducibility/hardware-replay.json")
    args = parser.parse_args()
    trial = args.trial
    raw = ["repeat", "engine", "households", "raw_intervals", "total_kwh", "total_da_value_usd"]
    check_columns(OUTPUTS/"forecast/scaling.csv", trial/"outputs/forecast/scaling.csv", raw)
    check_columns(OUTPUTS/"policy/response_scaling.csv", trial/"outputs/policy/response_scaling.csv",
                  ["profiles", "days", "profile_hours", "shifted_kwh"])
    for name in ["citywide_settlement.csv", "mllib_groups.csv"]:
        path = OUTPUTS/"partition_benchmark"/name
        check_columns(path, trial/"partition"/name, pd.read_csv(path, nrows=0).columns.tolist())
    summary = pd.read_csv(trial/"partition/summary.csv")
    full = summary.query("study == 'citywide12854' and query == 'all_months'")
    assert set(full.household_hours) == {112601040}
    x = pd.read_csv(trial/"partition/crossover.csv")
    assert x.homes.nunique() == 6 and set(x.engine) == {"pandas_arrow", "spark8"}
    ref = pd.read_csv(OUTPUTS/"zone_neural/metrics.csv")
    cuda = pd.read_csv(trial/"zone-neural/metrics.csv")
    keys = ["stage", "year", "model", "hours"]
    pd.testing.assert_frame_equal(ref[keys], cuda[keys])
    diff = (ref.mae_mw-cuda.mae_mw).abs().max()
    np.testing.assert_allclose(diff, 0, atol=0.001)
    parity = read(trial/"temporal/device_parity.json")
    assert {r["device"] for r in parity} == {"cpu", "cuda"}
    assert all(r["rows"] == 4417 and r["same_weight_max_abs_diff_kwh"] < 0.001 for r in parity)
    gate = {dev: read(trial/f"qa/{dev}.json") for dev in ["cpu", "cuda"]}
    assert all(s["matching_reference"] == len(s["records"]) == 16 for s in gate.values())
    receipt = dict(
        scope="Independent repeated system measurements on the project laptop. Other jobs ran concurrently. "
              "Use the original controlled measurements for speed comparisons.",
        hardware=read(trial/"zone-neural/timings.json")["hardware"],
        raw_scale_households=[10, 100, 1000], raw_sql_valuations_and_response_totals_matched=True,
        annual_partition_rows=int(full.household_hours.iloc[0]), crossover_sizes=sorted(map(int, x.homes.unique())),
        full_city_settlement_matches=True, spark_mllib_table_matches=True,
        temporal_devices=parity, zonal_mae_rows=len(ref), maximum_cpu_cuda_zonal_mae_difference_mw=float(diff),
        gate_warm_checks={dev: dict(matching=s["matching_reference"], trials=len(s["records"]),
                                    median_seconds=s["median_seconds"]) for dev, s in gate.items()})
    if args.ingest:
        root = ROOT / "data/processed"
        files = sorted(path for path in root.rglob("*") if path.is_file())
        hashes = {}
        for path in files:
            rel = path.relative_to(root)
            with path.open("rb") as original, (args.ingest / "data/processed" / rel).open("rb") as repeat:
                digest = hashlib.file_digest(repeat, "sha256").hexdigest()
                if digest != hashlib.file_digest(original, "sha256").hexdigest():
                    raise ValueError(f"Raw ingestion did not reproduce {rel}")
            hashes[rel.as_posix()] = digest
        receipt["raw_ingest_files_reproduced_byte_for_byte"] = hashes
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=2)+"\n")
    print("Checked raw-profile valuations, annual Spark settlement and grouping, CPU/CUDA numerical results, and Qwen probe.")


if __name__ == "__main__":
    main()
