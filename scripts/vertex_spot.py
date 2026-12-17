"""Run one bounded Vertex AI Spot A100 training job for the Columbia project."""
import argparse
import hashlib
import tempfile
import tarfile
from contextlib import contextmanager
import json
from pathlib import Path
import re
import signal
import shlex
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.gcp_project import BUCKET, PROJECT, REGION, gcloud, session

IMAGE = "us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310:latest"
URL = f"https://{REGION}-aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/{REGION}/customJobs"
TERMINAL = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}


def request(client, method, url, **kwargs):
    response = client.request(method, url, timeout=60, **kwargs)
    if not response.ok:
        raise RuntimeError(f"Vertex AI {response.status_code}: {response.text}")
    return response.json()


def interrupted(signum, frame):
    raise SystemExit(128 + signum)


@contextmanager
def job(client, spec):
    task = request(client, "POST", URL, json=spec)
    status_url = f"https://{REGION}-aiplatform.googleapis.com/v1/{task['name']}"
    try:
        yield task, status_url
    finally:
        state = request(client, "GET", status_url)["state"]
        if state not in TERMINAL:
            request(client, "POST", status_url + ":cancel", json={})
            print(f"Cancelled {task['name']}", flush=True)
            for _ in range(60):
                if request(client, "GET", status_url)["state"] in TERMINAL:
                    break
                time.sleep(5)
            else:
                raise RuntimeError(f"Cancellation not confirmed for {task['name']}")


def stage_revision(name, experiment):
    """Only source, overlaid onto the existing byte-pinned thermal dataset."""
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "revision.tar"
        with tarfile.open(path, "w") as archive:
            from stage_thermal_bilevel import MODULES
            modules = set(MODULES) | {"inference", "thermal_validation", "matched_benchmark",
                                      "gpu_tariff_benchmark", "gpu_system_engines", "panel_audit",
                                      "partition_benchmark"}
            for source in sorted((root / "src").glob("*.py")):
                if source.stem not in modules:
                    continue
                info = tarfile.TarInfo(source.relative_to(root).as_posix())
                info.size = source.stat().st_size
                with source.open("rb") as stream:
                    archive.addfile(info, stream)
            if experiment.startswith("bench-"):
                for relative in ("outputs/citywide/refitted_predictions.parquet",
                                 "outputs/policy/parameters.json",
                                 "outputs/gpu_benchmark/gcp_cloud/tile_manifest.json"):
                    info = tarfile.TarInfo(relative)
                    info.size = (root / relative).stat().st_size
                    with (root / relative).open("rb") as stream:
                        archive.addfile(info, stream)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        gcloud("storage", "cp", "--no-clobber", str(path), f"gs://{BUCKET}/jobs/{name}.tar")
        return digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--worker-minutes", type=int, choices=range(1, 121), default=50)
    parser.add_argument("--wait-minutes", type=int, choices=range(1, 181), default=70)
    parser.add_argument("--thermal-scenario", choices=("cooling", "upgrade12"))
    parser.add_argument("--bundle-sha256", help="Content digest from stage_thermal_bilevel.py")
    parser.add_argument("--validation", choices=["pilot", "cooling", "upgrade12", "bench-pilot", "bench-full"],
                        help="Bounded revised treatment or systems experiment on the existing annual panel")
    args = parser.parse_args()
    if args.validation and (args.thermal_scenario or args.bundle_sha256 or not args.name.startswith("e6893-")):
        parser.error("Use a new e6893- job name with --validation and no legacy input flags")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", args.name):
        parser.error("Choose a job name of up to 63 lowercase letters, digits and hyphens")
    if bool(args.thermal_scenario) != bool(args.bundle_sha256):
        parser.error("A thermal run needs both --thermal-scenario and --bundle-sha256")
    if args.bundle_sha256 and not re.fullmatch("[a-f0-9]{64}", args.bundle_sha256):
        parser.error("Invalid bundle digest")
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, interrupted)
    with session() as client:
        script_uri = f"gs://{BUCKET}/jobs/{args.name}.sh"
        worker = Path(__file__).with_name("vertex_worker.sh")
        if args.validation:
            if args.receipt.exists():
                raise FileExistsError("Choose a new name and receipt for a new validation run")
            existing = gcloud("storage", "ls", f"gs://{BUCKET}/jobs/")
            if any(f"/{args.name}." in obj for obj in existing.splitlines()):
                raise FileExistsError("Choose a unique remote job name")
        gcloud("storage", "cp", "--no-clobber", str(worker), script_uri)
        command = f"bash {shlex.quote(f'/gcs/{BUCKET}/jobs/{args.name}.sh')}"
        if args.thermal_scenario:
            command += f" {args.thermal_scenario} {args.bundle_sha256} {args.name}"
        if args.validation:
            command += f" revision {args.name} {args.validation} {stage_revision(args.name, args.validation)}"
        spec = {
            "displayName": args.name,
            "labels": {"course": "eecs6893", "workload": args.validation or "legacy", "run": args.name},
            "jobSpec": {
                "scheduling": {"strategy": "SPOT", "timeout": f"{60 * args.worker_minutes}s",
                               "restartJobOnWorkerRestart": False, "disableRetries": True},
                "workerPoolSpecs": [{
                    "replicaCount": "1",
                    "machineSpec": {"machineType": "a2-highgpu-1g",
                                    "acceleratorType": "NVIDIA_TESLA_A100", "acceleratorCount": 1},
                    "diskSpec": {"bootDiskType": "pd-ssd", "bootDiskSizeGb": 100},
                    "containerSpec": {"imageUri": IMAGE, "command": ["bash", "-lc"],
                                      "args": [command]},
                }],
            },
        }
        expires = time.monotonic() + args.wait_minutes * 60
        with job(client, spec) as (task, status_url):
            last = None
            while True:
                args.receipt.parent.mkdir(parents=True, exist_ok=True)
                args.receipt.write_text(json.dumps(task, indent=2) + "\n")
                if task["state"] != last:
                    print(task["name"], task["state"], task.get("error", ""), flush=True)
                    last = task["state"]
                if last in TERMINAL:
                    if last != "JOB_STATE_SUCCEEDED":
                        raise RuntimeError(f"Vertex job ended in {last}")
                    return
                if time.monotonic() >= expires:
                    raise TimeoutError("Vertex job exceeded the controller deadline.")
                time.sleep(12)
                task = request(client, "GET", status_url)


if __name__ == "__main__":
    main()
