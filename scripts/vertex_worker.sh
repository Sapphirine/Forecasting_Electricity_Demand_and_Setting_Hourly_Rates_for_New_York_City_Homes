#!/usr/bin/env bash
# Worker payloads run in the Columbia Vertex custom job's mounted staging bucket.
set -euo pipefail
bucket=/gcs/REPLACE_GCP_PROJECT-e6893-us-central1
mode=${1:-systems}
work=$(mktemp -d)
cd "$work"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p results
destination="$bucket/results/$mode"
if [[ "$mode" == revision ]]; then
  run=${2:?}
  experiment=${3:?}
  digest=${4:?}
  destination="$bucket/results/$run"
elif [[ "$mode" != systems ]]; then
  [[ "$mode" == cooling || "$mode" == upgrade12 ]]
  digest=${2:?Thermal input SHA-256 required}
  destination="$bucket/results/${3:?Thermal run name required}"
fi
upload() {
  mkdir -p "$destination"
  cp -r results/. "$destination/"
}
trap upload EXIT
if [[ "$mode" == revision ]]; then
  base=53a8df647caf6bb6d670ab3c54ae862762ba978c0817f60dab4d60549b171b78
  cp "$bucket/inputs/thermal-$base.tar" base.tar
  cp "$bucket/jobs/$run.tar" source.tar
  echo "$base  base.tar" | sha256sum --check
  echo "$digest  source.tar" | sha256sum --check
  tar -xf base.tar
  tar -xf source.tar
  export REVISION_SHA256="$digest" BASE_SHA256="$base"
elif [[ "$mode" == systems ]]; then
  tar -xf "$bucket/inputs/$mode-code.tar.gz"
else
  cp "$bucket/inputs/thermal-$digest.tar" thermal.tar
  echo "$digest  thermal.tar" | sha256sum --check
  tar -xf thermal.tar
fi
python -m pip install 'numpy<2' 'pandas==2.3.3' 'pyarrow==21.0.0' 'scikit-learn==1.7.2' psutil
if [[ "$mode" == revision ]]; then
  if [[ "$experiment" == bench-* ]]; then
    python -m src.matched_benchmark --annual "$bucket/inputs/annual" --mode "$experiment" --output results
  else
    python -m src.thermal_validation --mode "$experiment" --output results --device cuda
  fi
  (cd results && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
  exit
fi
if [[ "$mode" != systems ]]; then
  python -m src.thermal_bilevel --scenario "$mode" --output results \
    --checkpoint-dir "$bucket/checkpoints/$digest/$mode"
  exit
fi
cp -r "$bucket/inputs/annual" annual
python -m src.gpu_system_benchmark --cuda-panel-only --staged annual --tiled-homes 250000 --household-batch 12854 \
  --warm-repeats 3 --output results/full
upload
python -m src.gpu_system_benchmark --cuda-panel-only --staged annual --tiled-homes 100000 --household-batch 1536 \
  --warm-repeats 3 --output results/matched100k
