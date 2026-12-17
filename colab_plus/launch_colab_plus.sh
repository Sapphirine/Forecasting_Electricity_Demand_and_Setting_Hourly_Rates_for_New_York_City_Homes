#!/usr/bin/env bash
# Provision a Colab Plus GPU (requested accelerator and memory shape), upload bundle, run Wave-2 GPU experiments, download results, and always stop the VM.
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
COLAB_BIN="${COLAB_BIN:-colab}"
PYTHON="${PYTHON:-python3}"
SESSION_NAME="${SESSION_NAME:-e6893-plus-$(date -u +%m%d%H%M%S)}"
PREFERRED_GPU="${1:-A100}"
CHRONOS_FULL_FINETUNE="${CHRONOS_FULL_FINETUNE:-1}"
MODE="${2:-all}"   # "all", "smoke", or space/comma-separated subset e.g. "A,B,C,D,E"

case "$CHRONOS_FULL_FINETUNE" in
  0|1) ;;
  *) echo "Set CHRONOS_FULL_FINETUNE to 0 or 1." >&2; exit 2 ;;
esac

mkdir -p "$ROOT_DIR/build"
RUN_DIR="$(mktemp -d "$ROOT_DIR/build/e6893-colab-XXXXXXXX")"
BUNDLE="$RUN_DIR/e6893_colab_plus_bundle.tar.gz"
echo "[1/6] Packing current experiment code and data..."
pack_args=(--output "$BUNDLE")
if [[ "$MODE" == all || "$MODE" == *F* ]]; then
  pack_args+=(--systems)
  if [[ -n "${PARTITION_DIR:-}" ]]; then pack_args+=(--partition-dir "$PARTITION_DIR"); fi
fi
"$PYTHON" "$ROOT_DIR/colab_plus/pack_bundle.py" "${pack_args[@]}"

cleanup() {
  echo "[Cleanup] Stopping Colab Plus session '$SESSION_NAME' so compute units are preserved..."
  "$COLAB_BIN" --auth=adc stop -s "$SESSION_NAME" || true
}
echo "[2/6] Checking balance and allocating $PREFERRED_GPU..."
"$COLAB_BIN" --auth=adc usage
active_sessions=$("$COLAB_BIN" --auth=adc sessions)
if grep -Fq "[$SESSION_NAME]" <<< "$active_sessions"; then
  echo "Session $SESSION_NAME is already active. Set SESSION_NAME to a fresh name." >&2
  exit 1
fi
if ! "$COLAB_BIN" --auth=adc new -s "$SESSION_NAME" --gpu "$PREFERRED_GPU" --high-mem; then
  "$COLAB_BIN" --auth=adc new -s "$SESSION_NAME" --gpu "$PREFERRED_GPU"
fi
trap cleanup EXIT
echo "[3/6] Uploading bundle ($BUNDLE) to Colab Plus VM..."
"$PYTHON" "$ROOT_DIR/colab_plus/upload_bundle.py" "$COLAB_BIN" "$SESSION_NAME" "$BUNDLE"

SETUP_PY="$(mktemp --suffix=.py)"
cat > "$SETUP_PY" <<'PY'
import subprocess, tarfile, pathlib, torch
print("Provisioned GPU:", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GiB")
root = pathlib.Path("/content/eecs6893")
root.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/e6893_colab_plus_bundle.tar.gz", "r:gz") as tf:
    tf.extractall(root, filter="data")
subprocess.run(["sha256sum", "--quiet", "-c", "bundle-sha256.txt"], cwd=root, check=True)
subprocess.run(["pip", "install", "-q", "-r", str(root / "requirements/chronos2.txt")], check=True)
print("Remote workspace ready at", root)
PY
echo "[4/6] Extracting workspace and installing GPU packages..."
"$COLAB_BIN" --auth=adc exec -s "$SESSION_NAME" --timeout 300 -f "$SETUP_PY"
rm -f "$SETUP_PY"

SMOKE_FLAG=""
if [[ "$MODE" == "smoke" ]]; then
  SMOKE_FLAG="--smoke"
  TARGETS="A B C D E"
elif [[ "$MODE" == "all" ]]; then
  TARGETS="A B C D E F"
else
  TARGETS="${MODE//,/ }"
fi

echo "[5/6] Executing GPU experiments ($TARGETS) $SMOKE_FLAG..."
for EXP in $TARGETS; do
  case "$EXP" in
    A) SCRIPT="expA_chronos2_covariates.py" ;;
    B) SCRIPT="expB_multizone_stgat.py" ;;
    C) SCRIPT="expC_physical_2r2c_mpc.py" ;;
    D) SCRIPT="expD_citywide_12854_bilevel.py" ;;
    F) SCRIPT="expF_gpu_system_scaling.py" ;;
    E) SCRIPT="expE_bge_qwen7b_verifier.py" ;;
    *) echo "Unknown experiment '$EXP' (use A through F)"; exit 1 ;;
  esac
  RUNNER_PY="$(mktemp --suffix=.py)"
  cat > "$RUNNER_PY" <<PY
import subprocess, sys
cmd = [sys.executable, "/content/eecs6893/colab_plus/$SCRIPT", "--device", "cuda"] + (["--smoke"] if "$SMOKE_FLAG" else [])
if "$EXP" == "A" and "$CHRONOS_FULL_FINETUNE" == "1":
    cmd += ["--adaptation", "full", "--finetune-mode", "auto", "--context-length", "512",
            "--fit-steps", "1500", "--fit-batch-size", "64", "--early-stopping-patience", "5"]
if "$EXP" == "B" and not "$SMOKE_FLAG":
    cmd += ["--decision-focused"]
if "$EXP" == "D" and not "$SMOKE_FLAG":
    cmd += ["--ramp-regularized"]
if "$EXP" == "E":
    cmd += ["--qwen-model", "${QWEN_MODEL:-Qwen/Qwen2.5-7B-Instruct}"]
if "$EXP" == "F":
    import torch
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyspark==4.2.0"], check=True)
    cmd = cmd[:2]
    if "A100" in torch.cuda.get_device_name():
        cmd += ["--tiled-homes", "250000", "--household-batch", "12854"]
res = subprocess.run(cmd, cwd="/content/eecs6893")
if res.returncode != 0:
    raise SystemExit(res.returncode)
PY
  "$COLAB_BIN" --auth=adc exec -s "$SESSION_NAME" --timeout "${EXPERIMENT_TIMEOUT_SECONDS:-5400}" -f "$RUNNER_PY"
  rm -f "$RUNNER_PY"
done

PACK_REMOTE="$(mktemp --suffix=.py)"
cat > "$PACK_REMOTE" <<'PY'
import tarfile, pathlib
out = pathlib.Path("/content/colab_plus_results.tar.gz")
with tarfile.open(out, "w:gz") as tf:
    tf.add("/content/eecs6893/outputs/colab_plus", arcname="outputs/colab_plus")
print("Packed remote results:", round(out.stat().st_size / 1024**2, 3), "MiB")
PY
"$COLAB_BIN" --auth=adc exec -s "$SESSION_NAME" --timeout 120 -f "$PACK_REMOTE"
rm -f "$PACK_REMOTE"

echo "[6/6] Downloading results to $RUN_DIR..."
"$COLAB_BIN" --auth=adc download -s "$SESSION_NAME" /content/colab_plus_results.tar.gz "$RUN_DIR/colab_plus_results.tar.gz"
"$PYTHON" - "$RUN_DIR" <<'PY'
import pathlib, sys, tarfile
folder = pathlib.Path(sys.argv[1])
with tarfile.open(folder / "colab_plus_results.tar.gz", "r:gz") as tf:
    for member in tf:
        path = pathlib.PurePosixPath(member.name)
        if not (member.isfile() or member.isdir()) or ".." in path.parts or not path.is_relative_to("outputs/colab_plus"):
            raise ValueError("Unexpected Colab result member")
    tf.extractall(folder, filter="data")
PY
echo "Results extracted to $RUN_DIR/outputs/colab_plus/"
