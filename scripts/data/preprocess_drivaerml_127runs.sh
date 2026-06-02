#!/usr/bin/env bash
set -euo pipefail

# Preprocess the 127 DrivAerML runs downloaded by MODE=loader.
#
# Default input:
#   /HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data/run_i/
#
# Default output:
#   /HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data/drivAerml_npys/x_i.npy
#   /HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data/drivAerml_npys/y_i.npy
#
# Usage:
#   bash scripts/data/preprocess_drivaerml_127runs.sh
#
# Useful overrides:
#   RUN_IDS=1                         Only preprocess run_1 first.
#   VOL_STEP=16                       Use fewer volume cells if memory is tight.
#   MAX_VOLUME_CELLS=2000000          Hard cap sampled volume cells before cropping.
#   OVERWRITE=1                       Reprocess existing x_i/y_i files.
#   KEEP_JOINED_VOLUME=1              Keep temporary volume_i.vtu files.

DATA_ROOT="${DATA_ROOT:-/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data}"
RAW_ROOT="${RAW_ROOT:-${DATA_ROOT}}"
OUTDIR="${OUTDIR:-${DATA_ROOT}/drivAerml_npys}"
LOG_DIR="${LOG_DIR:-${DATA_ROOT}/logs}"

MODE="${MODE:-loader}"
SURF_STEP="${SURF_STEP:-10}"
VOL_STEP="${VOL_STEP:-8}"
MAX_VOLUME_CELLS="${MAX_VOLUME_CELLS:-0}"
KEEP_POINTS="${KEEP_POINTS:-70000}"
DTYPE="${DTYPE:-float32}"
OVERWRITE="${OVERWRITE:-0}"
KEEP_JOINED_VOLUME="${KEEP_JOINED_VOLUME:-0}"

mkdir -p "${OUTDIR}" "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/preprocess_drivaerml_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "${LOG_FILE}") 2>&1

echo "raw_root         : ${RAW_ROOT}"
echo "output_dir       : ${OUTDIR}"
echo "log_file         : ${LOG_FILE}"
echo "mode             : ${MODE}"
echo "run_ids override : ${RUN_IDS:-}"
echo "surf_step        : ${SURF_STEP}"
echo "vol_step         : ${VOL_STEP}"
echo "max_volume_cells : ${MAX_VOLUME_CELLS}"
echo "keep_points      : ${KEEP_POINTS}"
echo "dtype            : ${DTYPE}"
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

if [[ "${OVERWRITE}" == "1" ]]; then
  ARGS+=(--overwrite)
fi

if [[ "${KEEP_JOINED_VOLUME}" == "1" ]]; then
  ARGS+=(--keep_joined_volume)
fi

PYTHONUNBUFFERED=1 python "${ARGS[@]}"
