#!/usr/bin/env bash
# Forward-only experiment. No training, controller, or process termination.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/../_shared/env.sh"
cd "$HUGSIM_ROOT"
export CUDA_VISIBLE_DEVICES="${1:-0}"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/section43_mpl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
DEST="$HUGSIM_ROOT/paper_assets_export/section_4_3_editing"
export TORCH_EXTENSIONS_DIR="$DEST/extensions/gpu_${CUDA_VISIBLE_DEVICES}"
NVRTC_DIR="$($HUGSIM_PYTHON -B -c 'import importlib.util,pathlib; s=importlib.util.find_spec("nvidia.cuda_nvrtc"); print(pathlib.Path(s.origin).parent / "lib")')"
LEGACY_RUNTIME="$HUGSIM_ROOT/outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase46/cutin551_white_edge_v1/native_runtime/lib"
export LD_LIBRARY_PATH="$NVRTC_DIR:$LEGACY_RUNTIME${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -d /usr/local/cuda-12.4 ]]; then
    export CUDA_HOME=/usr/local/cuda-12.4
    export PATH="$CUDA_HOME/bin:$PATH"
fi
mkdir -p "$DEST/logs"
exec 9>"$DEST/gpu_${CUDA_VISIBLE_DEVICES}.lock"
flock -n 9 || { echo "This experiment already owns the selected GPU lock" >&2; exit 2; }
"$HUGSIM_PYTHON" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name())'
"$HUGSIM_PYTHON" -u -B "$SCRIPT_DIR/build_section43.py" audit
"$HUGSIM_PYTHON" -u -B "$SCRIPT_DIR/build_section43.py" check
"$HUGSIM_PYTHON" -u -B "$SCRIPT_DIR/build_section43.py" parameter-probe --scene 621 --frame 24
for SCENE_ID in 551 552 621 31; do
    SMOKE="$DEST/smoke_scene${SCENE_ID}"
    if [[ ! -f "$SMOKE/scene${SCENE_ID}/completion.json" ]]; then
        "$HUGSIM_PYTHON" -u -B "$SCRIPT_DIR/build_section43.py" audit --output "$SMOKE" > "$DEST/logs/smoke_${SCENE_ID}_audit.log" 2>&1
        "$HUGSIM_PYTHON" -u -B "$SCRIPT_DIR/build_section43.py" render --scene "$SCENE_ID" --limit 1 --output "$SMOKE" > "$DEST/logs/smoke_${SCENE_ID}.log" 2>&1
    fi
    if [[ ! -f "$DEST/scene${SCENE_ID}/completion.json" ]]; then
        "$HUGSIM_PYTHON" -u -B "$SCRIPT_DIR/build_section43.py" render --scene "$SCENE_ID" > "$DEST/logs/render_${SCENE_ID}.log" 2>&1
    fi
done
"$HUGSIM_PYTHON" -u -B "$SCRIPT_DIR/build_section43.py" build
echo "Results: $DEST"
