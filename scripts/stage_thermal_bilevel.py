"""Stage the source and offline inputs for both Columbia Spot thermal experiments."""
import argparse
import hashlib
from pathlib import Path
import sys
import tarfile
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gcp_project import BUCKET, gcloud, verify_project

ROOT = Path(__file__).resolve().parents[1]
MODULES = ("__init__", "citywide", "citywide_bilevel", "citywide_inputs", "cohort_transfer",
           "electrification_study", "forecast", "ingest", "physical_thermal_mpc", "policy_figures",
           "pricing", "simulate", "tariff_contest", "tariff_followers", "tariff_inputs",
           "thermal_bilevel", "thermal_bilevel_inputs", "thermal_citywide_enduses",
           "thermal_enduses", "thermal_parameters", "weather_forecast")
CONTENTS = (*(f"src/{module}.py" for module in MODULES), "data/citywide", "data/thermal", "data/processed/cohort.csv",
            "data/processed/context.parquet", "data/weather/day_ahead.parquet",
            "data/multizone_nyiso/nyiso_11zone_hourly.parquet",
            "outputs/tariff_contest/choice.json", "outputs/citywide_bilevel/validation.csv")


def pack(path):
    with tarfile.open(path, "w") as archive:
        for name in CONTENTS:
            entry = ROOT / name
            files = sorted(entry.rglob("*")) if entry.is_dir() else [entry]
            for source in files:
                if not source.is_file() or "__pycache__" in source.parts or source.suffix == ".pyc":
                    continue
                member = tarfile.TarInfo(source.relative_to(ROOT).as_posix())
                member.size = source.stat().st_size
                with source.open("rb") as stream:
                    archive.addfile(member, stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-only", type=Path, metavar="ARCHIVE")
    args = parser.parse_args()
    if args.local_only:
        pack(args.local_only)
        return
    verify_project()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "thermal.tar"
        pack(path)
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        gcloud("storage", "cp", "--no-clobber", str(path), f"gs://{BUCKET}/inputs/thermal-{digest}.tar")
        print(digest)


if __name__ == "__main__":
    main()
