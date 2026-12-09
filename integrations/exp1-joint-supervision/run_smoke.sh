#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export HUGSIM_ROOT="$ROOT"
: "${HUGSIM_EXTERNAL_ROOT:?Set HUGSIM_EXTERNAL_ROOT to the directory containing adscenegraph}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/hugsim-exp1-mpl}"
export LD_LIBRARY_PATH="$ROOT/outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase46/cutin551_white_edge_v1/native_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec "$ROOT/code/HUGSIM/.pixi/envs/default/bin/python" -u -B "$ROOT/integrations/exp1-joint-supervision/reuse_smoke.py" "$@"
