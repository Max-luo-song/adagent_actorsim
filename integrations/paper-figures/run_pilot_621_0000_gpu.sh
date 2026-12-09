#!/usr/bin/env bash
# Two-scene native-renderer pilot. Never starts the 28-scene campaign.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$ROOT"
source integrations/_shared/env.sh
R="$ROOT/outputs/paper_part1_2_runs"
PY="$R/envs/lidargs/bin/python"
GPU=0
ACCEPT=0
DRY=0
while (($#)); do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --accept-shared-data-baseline) ACCEPT=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --help|-h) echo 'Usage: bash run_pilot_621_0000_gpu.sh [--gpu 0] [--dry-run] [--accept-shared-data-baseline]'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
export PYTHONPATH="$ROOT/integrations/paper-figures${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TORCH_EXTENSIONS_DIR="$R/extension_cache"
export MPLCONFIGDIR="$R/matplotlib_cache"
export MPLBACKEND=Agg
export TORCH_HOME="$R/torch_cache"
export CUDA_CACHE_PATH="$R/cuda_driver_cache"
export TMPDIR="$R/tmp"
SITE="$ROOT/code/HUGSIM/.pixi/envs/default/lib/python3.11/site-packages"
GL="$ROOT/outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase46/cutin551_white_edge_v1/native_runtime/lib"
export LD_LIBRARY_PATH="$SITE/nvidia/cuda_nvrtc/lib:$SITE/nvidia/cuda_runtime/lib:$GL${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$R/logs" "$R/gpu_locks" "$MPLCONFIGDIR" "$TMPDIR" "$TORCH_HOME" "$CUDA_CACHE_PATH"
[[ -x "$PY" ]] || { echo "Missing isolated environment: $PY" >&2; exit 2; }
if ((DRY)); then
  "$PY" -B -m part12.preflight
  echo 'DRY RUN: no GPU query, model training or rerender executed.'
  echo 'Planned: surfel GPU smoke -> native HUGSIM 621/0000 (30k ground + 30k scene) -> independent LiDAR-GS 621/0000 (10k) -> fresh metrics and figures'
  exit 0
fi
if ((!ACCEPT)); then
  echo 'Strict author-preprocessing reproduction is not yet available.' >&2
  echo 'This prepared run uses native HUGSIM SH architecture + TRAIN-only measured-LiDAR seeds + coarse road/sky priors, semantic CE disabled.' >&2
  echo 'Results are labeled controlled shared-data SH baseline, not original InverseForm/UniDepth reproduction.' >&2
  echo 'Review PILOT_ADAPTER_REPORT.md; explicitly pass --accept-shared-data-baseline to execute this variant.' >&2
  exit 2
fi
UUID=$(nvidia-smi -i "$GPU" --query-gpu=uuid --format=csv,noheader)
exec 9>"$R/gpu_locks/$UUID.lock"
flock -n 9 || { echo "Paper GPU lock busy: $UUID" >&2; exit 3; }
BUSY=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader,nounits | awk '/^[[:space:]]*[0-9]+[[:space:]]*$/ {print $1}')
[[ -z "$BUSY" ]] || { echo 'Selected GPU has existing compute processes; no process will be stopped.' >&2; exit 3; }
export CUDA_VISIBLE_DEVICES="$UUID"
"$PY" -B -m part12.preflight
"$PY" -B "$ROOT/integrations/paper-figures/probe_part12_extensions.py" --require-gpu 2>&1 | tee "$R/logs/pilot_gpu_smoke.log"
for MODULE in hugsim lidar; do
  "$PY" -u -B -m part12.gpu_model_smoke --module "$MODULE" 2>&1 | tee "$R/logs/pilot_${MODULE}_native_smoke.log"
done
for SCENE in 621 scene-0000; do
  "$PY" -u -B -m part12.train_hugsim --scene "$SCENE" --accept-shared-data-baseline 2>&1 | tee -a "$R/logs/pilot_hugsim_${SCENE}.log"
done
for SCENE in 621 scene-0000; do
  "$PY" -u -B -m part12.train_lidar --scene "$SCENE" --iterations 10000 2>&1 | tee -a "$R/logs/pilot_lidar_${SCENE}.log"
done
"$PY" -u -B -m part12.evaluate --device cuda 2>&1 | tee -a "$R/logs/pilot_evaluation.log"
echo "Pilot finished. Measured figures/tables: $ROOT/paper_assets_export/part1_2_reconstruction"
