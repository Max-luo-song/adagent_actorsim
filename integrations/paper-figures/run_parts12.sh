#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../_shared/env.sh"
cd "$HUGSIM_ROOT"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/parts12_mpl}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
RUNTIME="$HUGSIM_ROOT/outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase46/cutin551_white_edge_v1/native_runtime/lib"
export LD_LIBRARY_PATH="$RUNTIME${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
DEST="$HUGSIM_ROOT/paper_assets_export/part1_2_reconstruction"
PYFILE="$HERE/build_parts12.py"
if [[ ! -f "$DEST/scan_inventory.json" ]]; then "$HUGSIM_PYTHON" -u -B "$PYFILE" scan; fi
if [[ ! -f "$DEST/environment_audit.json" ]]; then "$HUGSIM_PYTHON" -u -B "$PYFILE" environments; fi
"$HUGSIM_PYTHON" -u -B "$PYFILE" build
if [[ ! -f "$DEST/checkpoint_metadata.json" ]]; then "$HUGSIM_PYTHON" -u -B "$PYFILE" checkpoints; fi
echo "Export: $DEST"
