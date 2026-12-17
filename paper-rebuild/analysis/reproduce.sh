#!/usr/bin/env bash
# Use the project from which the originals were built. Never invokes the old pipelines in place.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin="${PYTHON:-.venv-lab/bin/python}"
if ! test -x "$python_bin"; then python_bin="${PYTHON:-python3}"; fi
"$python_bin" -c 'import sys; sys.exit("Run Python with assertions enabled") if not __debug__ else None'
scripts=paper-rebuild/analysis
if [[ "${1:-}" == "--verify-public-inputs" ]]; then "$python_bin" -B "$scripts/raw_check.py"; fi
for job in aggregation controls rounding calendar_check prices transfer coverage crossed figures verify tables intervals; do
    echo "Running $job"
    "$python_bin" -B "$scripts/$job.py"
done
bash paper-rebuild/manuscript/build.sh
