"""Recover and verify the December 13 Vertex source bytes, separately from edited launchers."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
SAVED = ROOT / "outputs/gcp_review"
ARCHIVE = SAVED / "executed-source.zip"
RECORD = SAVED / "executed-source.json"
PREFIX = "gs://REPLACE_GCP_PROJECT-e6893-us-central1/review-20261213/"
THERMAL = ("thermal_bilevel", "thermal_parameters", "physical_thermal_mpc",
           "citywide_bilevel", "tariff_followers", "tariff_inputs")
STAGED = {
    "forecast": ("forecasts/run.py",),
    "mid-cooling": ("thermal/midnight.py",),
    "mid-upgrade12": ("thermal/midnight.py",),
    "policy": ("policy/run.py",),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def recover(folder):
    files, objects = {}, []
    for group, paths in STAGED.items():
        name = f"e6893-{group}-v1.tar"
        path = folder / name
        with tarfile.open(path) as job:
            sources = list(paths)
            if group == "forecast":
                # These are the six module bytes in the checkpoint identity, in digest order.
                sources += [f"src/{key}.py" for key in THERMAL]
            for key in sources:
                payload = job.extractfile(key).read()
                if files.setdefault(key, payload) != payload:
                    raise ValueError(f"Inconsistent archived source {key}")
            objects.append(dict(url=PREFIX + name, sha256=sha(path.read_bytes()), members=sources))
    with ZipFile(ARCHIVE, "w") as target:
        for key in sorted(files):
            target.writestr(ZipInfo(key), files[key], compress_type=ZIP_DEFLATED)
    record = dict(objects=objects, archive_sha256=sha(ARCHIVE.read_bytes()),
                  files={k: sha(v) for k, v in sorted(files.items())})
    RECORD.write_text(json.dumps(record, indent=2) + "\n")


def check():
    record = json.loads(RECORD.read_text())
    if sha(ARCHIVE.read_bytes()) != record["archive_sha256"]:
        raise ValueError("Historical worker source container has changed")
    with ZipFile(ARCHIVE) as z:
        if sorted(z.namelist()) != sorted(record["files"]):
            raise ValueError("Unexpected worker source membership")
        originals = {k: z.read(k) for k in z.namelist()}
    if record["files"] != {k: sha(v) for k, v in originals.items()}:
        raise ValueError("Worker files differ from the recovery record")
    run = json.loads((SAVED / "forecasts/receipt.json").read_text())
    if sha(originals["forecasts/run.py"]) != run["script_sha256"]:
        raise ValueError("Forecast script differs from Vertex receipt")
    if sha((SAVED / "forecasts/ledger.parquet").read_bytes()) != run["ledger_sha256"]:
        raise ValueError("Forecast ledger differs from Vertex receipt")
    modules = sha(b"".join(originals[f"src/{n}.py"] for n in THERMAL))
    for scenario in ("cooling", "upgrade12"):
        run = json.loads((SAVED / f"thermal/{scenario}/run.json").read_text())
        if (run["scenario"] != scenario or run["project_source_sha256"] != modules
                or run["source_sha256"] != sha(originals["thermal/midnight.py"])):
            raise ValueError(f"Thermal source differs from {scenario} receipt")
    print("Historical forecast worker, ledger, both midnight workers and six-module digests match Vertex receipts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recover", type=Path, help="Directory with four original worker TARs")
    args = parser.parse_args()
    if args.recover:
        recover(args.recover)
    check()
