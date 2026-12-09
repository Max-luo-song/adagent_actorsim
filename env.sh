#!/usr/bin/env bash
# Source this file; no process or GPU task is started.
export HUGSIM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HUGSIM_CHAIN_CODE_ROOT="$HUGSIM_ROOT/integrations/chain-repair"
export HUGSIM_OUTPUT_ROOT="${ACTORSIM_OUTPUT_ROOT:-$HUGSIM_ROOT/outputs}"
export HUGSIM_EXTERNAL_ROOT="${ACTORSIM_EXTERNAL_ROOT:-$HUGSIM_ROOT/assets/external}"
source "$HUGSIM_ROOT/integrations/_shared/env.sh"
