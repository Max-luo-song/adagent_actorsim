#!/usr/bin/env bash
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
export HUGSIM_ROOT="$ROOT"
: "${HUGSIM_EXTERNAL_ROOT:?Set HUGSIM_EXTERNAL_ROOT to the external asset root}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/hugsim-paper-mpl}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$ROOT/outputs/paper_ablation_suite/cache/huggingface"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
mkdir -p "$TRANSFORMERS_CACHE"
export LD_LIBRARY_PATH="$ROOT/outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase46/cutin551_white_edge_v1/native_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PY="$ROOT/code/HUGSIM/.pixi/envs/default/bin/python"
