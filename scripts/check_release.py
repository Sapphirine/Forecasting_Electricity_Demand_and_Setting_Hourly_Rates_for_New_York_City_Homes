"""Verify a trusted local distribution and run its checks outside the working tree."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

if __package__:
    from .package_project import DIRECTORY, ROOT, TARGET, files
    from .package_source import TARGET as SOURCE_ZIP
    from .release_manifest import digest, local_file, verify
else:
    from package_project import DIRECTORY, ROOT, TARGET, files
    from package_source import TARGET as SOURCE_ZIP
    from release_manifest import digest, local_file, verify


def scan(root, entries):
    return {str(name): digest(local_file(name, root)) for name in entries}


def recheck(root, baseline):
    current = scan(root, baseline)
    changed = [k for k, v in current.items() if v != baseline[k]]
    if changed:
        raise ValueError(f"Checked release members were modified: {changed}")
    return len(current)


def extract(path, destination):
    # Compare uncompressed bytes and metadata against the reviewed local files
    # before executing any unpacked code. The manifest inside the ZIP alone
    # cannot establish equivalence with the tree that invoked this checker.
    inputs = {p.relative_to(ROOT): p for p in files()}
    names = {DIRECTORY + "/" + n.as_posix(): f for n, f in inputs.items()}
    with path.open("rb") as stream:
        archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        count = verify(stream, names)
        stream.seek(0)
        with ZipFile(stream) as archive:
            archive.extractall(destination)
    root = destination / DIRECTORY
    baseline = scan(root, inputs)
    if count != len(baseline) or any(
        baseline[str(n)] != digest(p) for n, p in inputs.items()
    ):
        raise ValueError("The extracted release differs from the checked source")
    print(f"Extracted and matched {count} project members.", flush=True)
    return root, baseline, archive_hash


def companion_digests(root, original=ROOT):
    """Reconstructed companion ZIPs should match any supplied alongside the project."""
    result = {}
    for name in (SOURCE_ZIP.relative_to(ROOT), Path("build/nyc-grid-website.zip")):
        rebuilt = digest(local_file(name, root))
        supplied = (original / name).exists()
        if supplied and rebuilt != digest(local_file(name, original)):
            raise ValueError(
                f"Stale local companion {name}. Rebuild all releases with make package."
            )
        result[name.as_posix()] = dict(sha256=rebuilt, matched_local=supplied)
    return result


def verify_rebuild(root, baseline, archive_hash):
    """Check regenerated files before comparing the enclosing ZIP serialization."""
    recheck(root, baseline)
    actual = digest(local_file(TARGET.relative_to(ROOT), root))
    if actual != archive_hash:
        raise ValueError(
            "Regenerated project members agree, but ZIP bytes differ. "
            "Compare compression libraries and ZIP metadata."
        )
    print("Matched the rebuilt project ZIP byte for byte.", flush=True)
    return actual


def run_checks(path, parent, browser, full, rebuild=False):
    started = datetime.now(timezone.utc).isoformat()
    timings = {}
    with TemporaryDirectory(dir=parent, prefix="eecs6893-release-") as temporary:
        work = Path(temporary).resolve()
        root, baseline, archive_hash = extract(path, work)
        env = os.environ.copy()
        for var in (
            "PYTHONPATH",
            "PYTHONHOME",
            "MAKEFLAGS",
            "MFLAGS",
            "MAKELEVEL",
            "MAKEOVERRIDES",
            "PYTHONOPTIMIZE",
        ):
            env.pop(var, None)
        env.update(
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="",
            SPARK_LOCAL_IP="127.0.0.1",
            MPLCONFIGDIR=str(work / "mpl"),
            PYSPARK_PYTHON=sys.executable,
            PYSPARK_DRIVER_PYTHON=sys.executable,
        )
        if browser:
            env["REPLAY_CHROMIUM"] = str(Path(browser).resolve())

        def call(label, *cmd):
            print(f"Checking {label}", flush=True)
            before = perf_counter()
            subprocess.run(cmd, cwd=root, env=env, check=True)
            timings[label] = round(perf_counter() - before, 3)

        def make(*targets):
            call(" ".join(targets), "make", "PYTHON=" + sys.executable, *targets)

        call(
            "extracted SHA-256 list",
            sys.executable,
            "scripts/package_project.py",
            "--check",
        )
        make(
            "links-release",
            "materials-check",
            "unit-test",
            "verify",
            "pricing-check",
            "gcp-check",
            "supplement-check",
        )
        call(
            "equipment sensitivity",
            sys.executable,
            "-B",
            "investigations/thermal_capacity/verify.py",
        )
        reconstructed = None
        if rebuild:
            # The extracted checkout never contains its own project ZIP.
            # This command also recompiles the PDF and both slide formats.
            make("package")
            reconstructed = verify_rebuild(root, baseline, archive_hash)
        else:
            call("website inventory", sys.executable, "scripts/package_site.py")
            make("source-package")
        make("website-check")
        companions = companion_digests(root)
        recheck(root, baseline)
        cpu = compact = None
        if full:
            # This includes source-replay and the refits of the 100-home tariffs.
            make("source-package-check")
            compact = json.loads((root / "build/source-check.json").read_text())
            if compact["archive_sha256"] != digest(root / SOURCE_ZIP.relative_to(ROOT)):
                raise ValueError("Unmatched source replay receipt")
            make("validation-replay")
            make(
                "advanced-check",
                "challenge-check",
                "mfred-hierarchy-check",
                "gpu-system-benchmark-check",
            )
            make("gcp-replay")
            make("supplement-replay")
            recheck(root, baseline)
            scratch = work / "replay"
            scratch.mkdir()
            call(
                "CPU replay",
                sys.executable,
                "scripts/replay_cpu.py",
                "--parent",
                scratch,
                "--check-browser",
            )
            receipts = list(scratch.glob("*/replay-receipt.json"))
            if len(receipts) != 1:
                raise ValueError("Expected one completed CPU replay")
            cpu = json.loads(receipts[0].read_text(encoding="utf-8"))
            if cpu["primary_tables_checked"] != 13 or len(cpu["browser_tests"]) != 5:
                raise ValueError("Incomplete CPU or browser comparison")
        count = recheck(root, baseline)
        if digest(path) != archive_hash or companion_digests(root) != companions:
            raise ValueError("A release archive changed during verification")
        receipt = dict(
            archive=path.name,
            archive_sha256=archive_hash,
            rebuilt_archive_sha256=reconstructed,
            extracted_members=count,
            unchanged_members=count,
            started_utc=started,
            finished_utc=datetime.now(timezone.utc).isoformat(),
            python=sys.version.split()[0],
            steps_seconds=timings,
            full=full,
            cpu_replay=cpu,
            compact_replay=compact,
            companions=companions,
        )
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=TARGET)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--full",
        action="store_true",
        help="Also regenerate the study, historical CPU extensions, cloud ledger controls and supplement in scratch",
    )
    mode.add_argument(
        "--rebuild",
        action="store_true",
        help="Recompile the materials in scratch and require the same project ZIP bytes",
    )
    parser.add_argument("--browser", default=os.environ.get("REPLAY_CHROMIUM"))
    parser.add_argument(
        "--parent", type=Path, help="Parent directory for temporary files"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Remove Python optimization when verifying the release")
    result = run_checks(
        args.archive, args.parent, args.browser, args.full, args.rebuild
    )
    name = "release-full.json" if args.full else "release-check.json"
    out = ROOT / "build" / ("rebuild-check.json" if args.rebuild else name)
    if out.resolve() != out:
        raise ValueError("Refusing a linked receipt path")
    out.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        staged = Path(folder) / out.name
        staged.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        staged.replace(out)
    print(
        f"Verified {result['unchanged_members']} unchanged extracted files. Receipt in {out.relative_to(ROOT)}."
    )


if __name__ == "__main__":
    main()
