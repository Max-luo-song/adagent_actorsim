#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
exec "$PY" -u -B "$ROOT/integrations/paper-ablation-suite/clean_ab.py" "$@"
