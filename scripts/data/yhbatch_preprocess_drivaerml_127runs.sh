#!/bin/bash
set -euo pipefail

# Submit with:
#   yhbatch -p hx -G 1 scripts/data/yhbatch_preprocess_drivaerml_127runs.sh
#   REPO_ROOT=/path/to/GeoPT yhbatch -p hx -G 1 scripts/data/yhbatch_preprocess_drivaerml_127runs.sh
#
# Optional quick test:
#   RUN_IDS=1 REPO_ROOT=/path/to/GeoPT yhbatch -p hx -G 1 scripts/data/yhbatch_preprocess_drivaerml_127runs.sh

find_repo_root() {
  local candidates=(
    "${REPO_ROOT:-}"
    "${SLURM_SUBMIT_DIR:-}"
    "${YH_SUBMIT_DIR:-}"
    "${PBS_O_WORKDIR:-}"
    "${LS_SUBCWD:-}"
    "${PWD:-}"
    "/XYAIFS00/HDD_POOL/nsccgz_ywang/nsccgz_ywang_ywj2/pzy/GeoPT"
    "/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/GeoPT"
  )

  local candidate
  for candidate in "${candidates[@]}"; do
    if [[ -n "${candidate}" && -f "${candidate}/data_preprocess/DrivAerML_raw_process.py" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done

  return 1
}

REPO_ROOT="$(find_repo_root || true)"
if [[ -z "${REPO_ROOT}" ]]; then
  echo "Cannot find GeoPT repo root."
  echo "Please submit with:"
  echo "  REPO_ROOT=/absolute/path/to/GeoPT yhbatch -p hx -G 1 scripts/data/yhbatch_preprocess_drivaerml_127runs.sh"
  exit 1
fi

cd "${REPO_ROOT}"

export DATA_ROOT="${DATA_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data}"
export RAW_ROOT="${RAW_ROOT:-${DATA_ROOT}}"
export OUTDIR="${OUTDIR:-${DATA_ROOT}/drivAerml_npys}"
export LOG_DIR="${LOG_DIR:-${DATA_ROOT}/logs}"

export MODE="${MODE:-loader}"
export SURF_STEP="${SURF_STEP:-10}"
export VOL_STEP="${VOL_STEP:-8}"
export MAX_VOLUME_CELLS="${MAX_VOLUME_CELLS:-0}"
export KEEP_POINTS="${KEEP_POINTS:-70000}"
export DTYPE="${DTYPE:-float32}"

PYTHON_BIN="${PYTHON_BIN:-/XYAIFS00/HDD_POOL/nsccgz_ywang/nsccgz_ywang_ywj2/pzy/env/bin/python}"

mkdir -p "${LOG_DIR}" "${OUTDIR}"
LOG_FILE="${LOG_DIR}/yhbatch_preprocess_drivaerml_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "repo      : $(pwd)"
echo "python    : ${PYTHON_BIN}"
echo "DATA_ROOT : ${DATA_ROOT}"
echo "RUN_IDS   : ${RUN_IDS:-}"
echo "log_file  : ${LOG_FILE}"
echo

ARGS=(
  data_preprocess/DrivAerML_raw_process.py
  --raw_root "${RAW_ROOT}"
  --output_dir "${OUTDIR}"
  --mode "${MODE}"
  --surf_step "${SURF_STEP}"
  --vol_step "${VOL_STEP}"
  --max_volume_cells "${MAX_VOLUME_CELLS}"
  --keep_points "${KEEP_POINTS}"
  --dtype "${DTYPE}"
)

if [[ -n "${RUN_IDS:-}" ]]; then
  ARGS+=(--run_ids "${RUN_IDS}")
fi

PYTHONUNBUFFERED=1 "${PYTHON_BIN}" "${ARGS[@]}"
