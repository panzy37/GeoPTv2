#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FUSION_LAYERS="4,6" SAVE_SUFFIX="l46" bash "${SCRIPT_DIR}/run_one_aircraft_patchspectral_fusion.sh"
