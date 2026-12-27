#!/usr/bin/env bash
# Entrypoint wrapper for standalone TerraRoute Wave-1 Vertex AI custom jobs.
# Expects sharded Zarr/Parquet datasets under gs://av-terraroute-wave1-data (never loose .nc floods).
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: vertex/run_job.sh <command> [args...]" >&2
  exit 2
fi

export PYTHONNOUSERSITE=1
export MPLBACKEND=Agg
export TERRAROUTE_WAVE1_BUCKET="${TERRAROUTE_WAVE1_BUCKET:-gs://av-terraroute-wave1-data}"

cd /app
echo "Starting TerraRoute Wave-1 job at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "Bucket: ${TERRAROUTE_WAVE1_BUCKET}"
echo "Command: $*"

if [[ "${TERRAROUTE_GPU:-0}" == "1" ]]; then
  exec pixi run --frozen --no-install "$@"
fi
exec pixi run --locked "$@"
