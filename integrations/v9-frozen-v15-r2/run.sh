#!/usr/bin/env bash
set -euo pipefail
LOCAL="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$(dirname "$LOCAL")")"
STAGE="${1:-check}"
OUT="${2:-$ROOT/outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase26/light_tracking_curvature_v15_r2}"
SOURCE="$ROOT/outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase46/cutin551_white_edge_v1"
PY="$ROOT/code/HUGSIM/.pixi/envs/default/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$SOURCE/native_runtime/lib"
case "$STAGE" in
 prepare|check|inspect|render) ;;
 full)
  "$PY" -B -c 'import torch;assert torch.cuda.is_available(),"CUDA unavailable; B not started"'
  exec 9<"$ROOT/outputs/gpu_test_service/worker.lock"
  flock -n -x 9 || { echo 'GPU worker lock busy; B not started' >&2;exit 1; }
  "$PY" -B -c 'import sys;sys.path.insert(0,sys.argv[1]);from runtime_environment import gpu_idle;gpu_idle()' "$SOURCE"
  test ! -e "$ROOT/outputs/gpu_test_service/STOP" || { echo 'STOP present; B not started' >&2;exit 1; };;
 *) echo 'Stages: prepare check full inspect render [OUTPUT]' >&2;exit 2;;
esac
exec "$PY" -u -B "$LOCAL/pipeline.py" "$STAGE" --output "$OUT"
