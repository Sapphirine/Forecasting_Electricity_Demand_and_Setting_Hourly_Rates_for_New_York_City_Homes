#!/usr/bin/env bash
# One run per cluster. Reuse staged data and verify the pilot before the full application.
set -euo pipefail
project=REPLACE_GCP_PROJECT
region=us-central1
bucket=REPLACE_GCP_PROJECT-e6893-us-central1
run=${1:-e6893-nyc-spark-$(date -u +%m%d%H%M%S)}
if [[ ! "$run" =~ ^e6893-nyc-spark-[a-z0-9-]{4,28}$ ]]; then
  echo 'Use a unique e6893-nyc-spark- name.' >&2
  exit 2
fi
repo=$(cd "$(dirname "$0")/.." && pwd)
cd "$repo"
folder=${2:-build/$run}
mkdir -p "$(dirname "$folder")"
mkdir "$folder"
sdk=${GCLOUD_BIN:-gcloud}
course_gcloud() { "$sdk" --account=REPLACE_GCP_ACCOUNT --project="$project" --quiet "$@"; }
python3 -c 'from src.gcp_project import verify_project; verify_project()'
uri="gs://$bucket/results/$run"
worker="gs://$bucket/jobs/$run.py"
course_gcloud storage ls "gs://$bucket/inputs/tiled/_SUCCESS"
jobs=$(course_gcloud storage ls "gs://$bucket/jobs/")
[[ "$jobs" != *"$worker"* ]]
[[ -z "$(course_gcloud dataproc clusters list --region="$region" --filter="clusterName=$run" --format='value(clusterName)')" ]]
course_gcloud storage cp --no-clobber scripts/dataproc_spark_worker.py "$worker"
sha256sum scripts/dataproc_spark_worker.py > "$folder/worker.sha256"
echo "$run" > "$folder/name.txt"
created=false
cleanup() {
  if [[ "$created" == true ]]; then
    # Never delete a cluster with a different UUID, even if a name was reused.
    uuid=$(course_gcloud dataproc clusters describe "$run" --region="$region" --format='value(clusterUuid)')
    if [[ -n "$uuid" && "$uuid" == "$(cat "$folder/uuid.txt")" ]]; then
      course_gcloud dataproc clusters delete "$run" --region="$region"
    fi
    remaining=$(course_gcloud dataproc clusters list --region="$region" --filter="clusterName=$run" --format='value(clusterUuid)')
    if [[ -z "$remaining" ]]; then
      printf 'No cluster named %s after shutdown at %s\n' "$run" "$(date -u +%FT%TZ)" | tee "$folder/stopped.txt"
    else
      echo "Cluster remains. Check the UUID and managed timeout." >&2
      exit 4
    fi
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
course_gcloud dataproc clusters create "$run" --region="$region" --image-version=2.2-debian12 \
  --labels="course=eecs6893,run=$run,workload=settlement" \
  --bucket="$bucket" --temp-bucket="$bucket" --num-workers=3 \
  --master-machine-type=n2-standard-4 --master-boot-disk-type=pd-balanced --master-boot-disk-size=100GB \
  --worker-machine-type=n2-standard-8 --worker-boot-disk-type=pd-balanced --worker-boot-disk-size=130GB \
  --delete-max-idle=10m --delete-max-age=45m --no-address --format='value(clusterUuid)' > "$folder/uuid.txt"
created=true
test -s "$folder/uuid.txt"
course_gcloud dataproc clusters describe "$run" --region="$region" \
  --format='json(clusterName,clusterUuid,config.softwareConfig.imageVersion,config.lifecycleConfig,config.masterConfig.machineTypeUri,config.workerConfig.machineTypeUri,config.workerConfig.numInstances,labels,status)' > "$folder/cluster.json"
for mode in pilot full; do
  course_gcloud dataproc jobs submit pyspark "$worker" --cluster="$run" --region="$region" \
    --labels="course=eecs6893,run=$run,workload=$mode" \
    --format='json(reference,placement,labels,status,statusHistory)' -- "$uri" "$mode" > "$folder/$mode-job.json"
  course_gcloud storage cp "$uri/$mode.json" "$folder/"
  if [[ "$mode" == pilot ]]; then
    python3 -m src.systems_validation --spark "$folder" --pilot
  else
    python3 -m src.systems_validation --spark "$folder" --write
  fi
done
