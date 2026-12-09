#!/usr/bin/env bash
# Build only inside the new paper experiment tree; never install into .pixi.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
source "$ROOT/integrations/_shared/env.sh"
OUT="$ROOT/outputs/paper_part1_2_runs"
cd "$ROOT"
mkdir -p "$OUT/logs"
exec 9>"$OUT/logs/extension_build.lock"
flock -n 9 || { echo 'Another paper extension build is running' >&2; exit 3; }
export CUDA_HOME="${PART12_CUDA_HOME:-/usr/local/cuda-12.4}"
# Host image exports a broad architecture list that omits sm_89. Override it
# for this isolated 4090 build rather than compiling ten unrelated targets.
export TORCH_CUDA_ARCH_LIST="${PART12_CUDA_ARCH_LIST:-8.9}"
export MAX_JOBS="${MAX_JOBS:-2}"
export TORCH_EXTENSIONS_DIR="$OUT/extension_cache"
export PIP_CACHE_DIR="$OUT/pip_cache"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$OUT/logs" "$OUT/wheels" "$OUT/sources" "$OUT/tmp"
export TMPDIR="$OUT/tmp"
ENV="$OUT/envs/lidargs"
if [[ ! -x "$ENV/bin/python" ]]; then
  "$HUGSIM_PYTHON" -m venv --system-site-packages "$ENV"
fi
"$ENV/bin/python" -c 'import wheel' || { echo 'Install wheel in the isolated env first' >&2; exit 2; }
SRC="$OUT/sources/build_sm89/surfel"
CHAMFER="$OUT/sources/build_sm89/chamfer"
"$ENV/bin/python" - <<'PY'
from pathlib import Path
import shutil
out=Path('outputs/paper_part1_2_runs/sources')
for source,target in [(out/'LiDAR-GS/submodules/diff_lidargs_surfel_rasterization',out/'build_sm89/surfel'),
                      (Path('code/scene_reconstruction/third_party/chamfer3D'),out/'build_sm89/chamfer')]:
    if not target.exists():
        shutil.copytree(source,target,ignore=shutil.ignore_patterns('build','*.egg-info','__pycache__','*.so','.git'))
PY
WHEELS="$OUT/wheels/sm89"
mkdir -p "$WHEELS"
for name in surfel chamfer; do
  if [[ "$name" == surfel ]]; then path="$SRC"; else path="$CHAMFER"; fi
  "$ENV/bin/python" -m pip wheel --no-deps --no-build-isolation "$path" -w "$WHEELS" 2>&1 | tee "$OUT/logs/build_${name}_sm89.log"
done
"$ENV/bin/python" -m pip install --force-reinstall --no-deps --no-index --find-links "$WHEELS" diff_lidargs_surfel_rasterization chamfer_3D
"$ENV/bin/python" - <<'PY'
import json, torch
import diff_lidargs_surfel_rasterization as surfel
import chamfer_3D
from pathlib import Path
out=Path('outputs/paper_part1_2_runs/bootstrap/extension_import.json')
result=dict(torch=torch.__version__, cuda_available=torch.cuda.is_available(),
            surfel=surfel.__file__, chamfer=chamfer_3D.__file__,
            gpu_forward_executed=False)
out.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
PY
