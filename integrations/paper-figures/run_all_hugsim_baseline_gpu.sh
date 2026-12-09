#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
source "$ROOT/integrations/_shared/env.sh"
cd "$ROOT"
exec "$HUGSIM_PYTHON" -B integrations/paper-figures/part12_campaign.py --module hugsim "$@"
