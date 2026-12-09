#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export HUGSIM_ROOT="$ROOT"
: "${HUGSIM_EXTERNAL_ROOT:?Set HUGSIM_EXTERNAL_ROOT to the directory containing adscenegraph}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/hugsim-exp1-mpl}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export LD_LIBRARY_PATH="$ROOT/outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase46/cutin551_white_edge_v1/native_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PY="$ROOT/code/HUGSIM/.pixi/envs/default/bin/python"
exec "$PY" -u -B "$ROOT/integrations/sensor-render-smoke/gpu_alignment_probe.py" "$@"
