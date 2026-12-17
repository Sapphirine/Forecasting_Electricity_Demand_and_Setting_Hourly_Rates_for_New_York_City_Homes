"""Verify the exact revision packages and outputs of the December 16 Vertex jobs.

No cloud calls. --collect consumes the downloaded jobs/ and results/ objects,
all under one local folder, with a separate subdirectory per result.
"""

import argparse
import csv
from tempfile import TemporaryDirectory
from datetime import datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import shlex
import shutil
import tarfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

if __package__:
    from .release_manifest import local_file, permitted
else:
    from release_manifest import local_file, permitted

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/validation"
HERE = OUT / "cloud"
BASE = "53a8df647caf6bb6d670ab3c54ae862762ba978c0817f60dab4d60549b171b78"
BUCKET = "REPLACE_GCP_PROJECT-e6893-us-central1"
# Keep superseded runs addressable. New experiments must use a different path.
RUNS = {
    "thermal-pilot-1216145703": ("pilot", "cloud/july-pilot"),
    "cooling-1216150323": ("cooling", "cloud/initial"),
    "upgrade12-1216150324": ("upgrade12", "thermal"),
    "pilot-1216151558": ("pilot", "cloud/august-pilot"),
    "cooling-1216152116": ("cooling", "thermal"),
    "bench-pilot-1216151900": ("bench-pilot", "matched/pilot"),
    "bench-full-1216152305": ("bench-full", "matched/full"),
}
CORE = (
    "thermal_bilevel",
    "thermal_parameters",
    "physical_thermal_mpc",
    "citywide_bilevel",
    "tariff_followers",
    "tariff_inputs",
)
ARCHIVE = HERE / "workers.zip"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


class HashWriter:
    """Tar stream sink for checking the base without making another 733 MiB copy."""

    def __init__(self, output=None):
        self.hash = sha256()
        self.output = output

    def write(self, data):
        self.hash.update(data)
        return len(data) if self.output is None else self.output.write(data)


def write_base(output=None, *, folder=HERE, root=ROOT, expected=BASE):
    """Reconstruct the original stage_thermal_bilevel output in manifest order."""
    writer = HashWriter(output)
    with (folder / "base-members.csv").open(encoding="utf-8") as manifest:
        rows = list(csv.DictReader(manifest))
    names = [permitted(row["path"]).as_posix() for row in rows]
    require(len(set(names)) == len(names), "Repeated base file")
    sources = [path for path in names if path.startswith("src/")]
    with (
        ZipFile(folder / "base-source.zip") as z,
        tarfile.open(mode="w|", fileobj=writer) as tar,
    ):
        require(z.namelist() == sources, "Unexpected archived base sources")
        for row, name in zip(rows, names, strict=True):
            archived = name in sources
            require(
                archived or name.startswith(("data/", "outputs/")),
                "Unexpected base path",
            )
            data = z.read(name) if archived else local_file(name, root).read_bytes()
            require(
                len(data) == int(row["bytes"]) and digest(data) == row["sha256"],
                f"Changed base file {name}",
            )
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, BytesIO(data))
    require(writer.hash.hexdigest() == expected, "Different input tarball")
    return len(names)


def verify_base(destination=None):
    if destination is None:
        count = write_base()
    else:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Choose a fresh destination for {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as scratch:
            tmp = Path(scratch) / "cloud-input.tar"
            with tmp.open("xb") as stream:
                count = write_base(stream)
            destination.hardlink_to(tmp)
    print(f"Verified {count} base members and the exact worker input tarball {BASE}.")


def collect(folder):
    with ZipFile(ARCHIVE.with_suffix(".tmp"), "w") as z:
        for suffix, (mode, target) in RUNS.items():
            name = "e6893-nyc-" + suffix
            source = folder / name
            destination = OUT / target
            if mode == "pilot":
                shutil.copytree(source, destination, dirs_exist_ok=True)
            for filename in (name + ".tar", name + ".sh", name + "/SHA256SUMS"):
                z.writestr(
                    ZipInfo(filename),
                    (folder / filename).read_bytes(),
                    compress_type=ZIP_DEFLATED,
                    compresslevel=9,
                )
    ARCHIVE.with_suffix(".tmp").replace(ARCHIVE)


def contents(raw):
    with tarfile.open(fileobj=BytesIO(raw)) as archive:
        require(all(file.isfile() for file in archive), "Unexpected source type")
        files = {file.name: archive.extractfile(file).read() for file in archive}
        require(len(files) == len(archive.getmembers()), "Duplicate source")
    return files


def verify_job(z, name, mode, target):
    receipt = json.loads((HERE / (name + ".json")).read_text())
    require(
        receipt["displayName"] == name
        and receipt["state"] == "JOB_STATE_SUCCEEDED"
        and receipt["labels"]["course"] == "eecs6893"
        and receipt["labels"]["run"] == name
        and receipt["labels"]["workload"] == mode
        and "/locations/us-central1/" in receipt["name"],
        "Incomplete Vertex job receipt",
    )
    schedule = receipt["jobSpec"]["scheduling"]
    (pool,) = receipt["jobSpec"]["workerPoolSpecs"]
    require(
        schedule["strategy"] == "SPOT"
        and 0 < int(schedule["timeout"][:-1]) <= 2700
        and pool["machineSpec"]["acceleratorType"] == "NVIDIA_TESLA_A100"
        and pool["machineSpec"]["acceleratorCount"] == 1,
        "Unexpected worker",
    )
    raw, shell = z.read(name + ".tar"), z.read(name + ".sh")
    require(
        shlex.split(pool["containerSpec"]["args"][0])
        == [
            "bash",
            f"/gcs/{BUCKET}/jobs/{name}.sh",
            "revision",
            name,
            mode,
            digest(raw),
        ]
        and BASE.encode() in shell
        and b"sha256sum --check" in shell,
        f"Source revision mismatch for {name}",
    )
    code = contents(raw)
    benchmark = mode.startswith("bench-")
    scenarios = (
        [""] if benchmark else ["cooling", "upgrade12"] if mode == "pilot" else [mode]
    )
    root = OUT / target
    ledger = z.read(name + "/SHA256SUMS").decode().splitlines()
    checked = set()
    for line in ledger:
        expected, member = line.split("  ./")
        path = (root / member).resolve()
        require(
            path.is_relative_to(root)
            and path not in checked
            and digest(path.read_bytes()) == expected,
            f"Output checksum mismatch {member}",
        )
        checked.add(path)
    for scenario in scenarios:
        path = root / scenario / "run.json"
        run = json.loads(path.read_text())
        require(
            path in checked
            and run["base_sha256"] == BASE
            and run["source_tar_sha256"] == digest(raw)
            and "A100" in run["hardware"],
            f"Receipt mismatch for {name}",
        )
        if benchmark:
            require(
                run["worker_sha256"] == digest(code["src/matched_benchmark.py"])
                and run["mode"] == mode,
                "Wrong benchmark worker",
            )
        else:
            require(
                run["scenario"] == scenario
                and run["pilot"] == (mode == "pilot")
                and run["days"] == (2 if mode == "pilot" else 184)
                and run["runner"] == digest(code["src/thermal_validation.py"])
                and run["source"]
                == digest(b"".join(code[f"src/{module}.py"] for module in CORE)),
                "Incomplete thermal code or receipt",
            )
    require(
        len(checked) == (5 if benchmark else 12 if mode == "pilot" else 8),
        f"Missing result in {name}",
    )
    print(name, len(checked), "files", digest(raw)[:12])
    return {
        key: datetime.fromisoformat(receipt[key]) for key in ("startTime", "endTime")
    }


def compare_controller(code, root=ROOT):
    """Bind the local model and optimizer to the archived cooling worker."""
    for module in CORE:
        name = f"src/{module}.py"
        original = code[name]
        local = local_file(name, root).read_bytes()
        if module == "citywide_bilevel":
            # Only the ledger check and command dispatch changed. Compare every
            # byte preceding them, including the optimizer and schedule builder.
            original, before, _ = original.partition(b"\ndef check(out_dir, device):")
            local, after, _ = local.partition(
                b"\ndef check_purchase_ledger(saved, refit):"
            )
            require(before and after, "Missing citywide verifier boundary")
        require(
            local == original, f"Controller differs from the executed worker in {name}"
        )


def check():
    with ZipFile(ARCHIVE) as z:
        times = [
            verify_job(z, "e6893-nyc-" + suffix, mode, target)
            for suffix, (mode, target) in RUNS.items()
        ]
        require(len(z.namelist()) == len(times) * 3, "Unexpected files")
        compare_controller(contents(z.read("e6893-nyc-cooling-1216152116.tar")))
    for pilot, full in [(0, 1), (0, 2), (3, 4), (5, 6)]:
        require(
            times[pilot]["endTime"] < times[full]["startTime"],
            "Pilot must finish first",
        )
    print(
        "Verified seven terminal jobs, three pilots, exact tar revisions and result checksums."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path)
    parser.add_argument(
        "--restore-base",
        type=Path,
        help="Also save the byte-identical historical thermal input tarball to a new file",
    )
    args = parser.parse_args()
    if args.collect:
        collect(args.collect)
    check()
    verify_base(args.restore_base)
