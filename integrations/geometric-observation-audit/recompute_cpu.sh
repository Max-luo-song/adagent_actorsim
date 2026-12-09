#!/usr/bin/env bash
set -euo pipefail
D="$(cd "$(dirname "$0")" && pwd)"
NATIVE="${HUGSIM_NATIVE_ROOT:-/inspire/hdd/project/intelligent-driving-agent/guoluosong-253108120129/workspace/lch/HUGSIM}"
PY="${GEOMETRIC_AUDIT_PYTHON:-$NATIVE/.pixi/envs/default/bin/python}"
if [[ ! -x "$PY" ]]; then PY="$(command -v python3)"; fi
export CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1
exec "$PY" -B "$D/run.py" --skip-export --cpu-only "$@"
