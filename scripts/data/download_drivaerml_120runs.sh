#!/usr/bin/env bash
set -euo pipefail

# Download the raw DrivAerML files needed by GeoPT's default DrivAerML split.
#
# Full DrivAerML is about 31 TB. GeoPT's default DrivAerML benchmark uses
# 100 train cases and 20 test cases, which is about 6 TB of raw boundary+volume
# data. This script downloads only:
#   - run_i/boundary_i.vtp
#   - run_i/volume_i.vtu.*.part
#
# Usage:
#   bash scripts/data/download_drivaerml_120runs.sh
#   bash scripts/data/download_drivaerml_120runs.sh /override/output/dir
#
# Useful env vars:
#   MODE=used      Download the 120 run ids actually used by ntrain=100, ntest=20.
#   MODE=loader    Download all 127 run ids currently hard-coded in the loader.
#   RUN_IDS=1,2,3  Override MODE with an explicit comma/space-separated run list.
#   VOLUME_PARTS=00,01
#                  Required volume part suffixes.
#   OPTIONAL_VOLUME_PARTS=02,03
#                  Extra suffixes to try; missing optional files are skipped.
#   DOWNLOAD_IMPL=file
#                  "file" downloads exact files one by one; "snapshot" uses
#                  snapshot_download and may fail on unstable repo-tree APIs.
#   DRY_RUN=1      Print run ids and patterns without downloading.
#   HF_HOME=/path/to/hf_cache
#   HF_ENDPOINT=https://hf-mirror.com
#
# Notes:
#   - MODE=used is the true minimum for the default split.
#   - MODE=loader is safer with the current upstream loader because it loads all
#     hard-coded DrivAerML cases before slicing train/test.
#   - Hugging Face stores each volume as part files; concatenate them after
#     download if your preprocessing expects a single volume_i.vtu file.

DEFAULT_DATA_ROOT="/HOME/nsccgz_ywang/nsccgz_ywang_ywj2/HDD_POOL/pzy/data"
OUTDIR="${1:-${DEFAULT_DATA_ROOT}}"
MODE="${MODE:-used}"
DRY_RUN="${DRY_RUN:-0}"
INCLUDE_METADATA="${INCLUDE_METADATA:-0}"
DOWNLOAD_IMPL="${DOWNLOAD_IMPL:-file}"
VOLUME_PARTS="${VOLUME_PARTS:-00,01}"
OPTIONAL_VOLUME_PARTS="${OPTIONAL_VOLUME_PARTS:-02,03}"

export HF_HOME="${HF_HOME:-${OUTDIR}/.hf_cache}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export OUTDIR
export MODE
export DRY_RUN
export INCLUDE_METADATA
export RUN_IDS="${RUN_IDS:-}"
export DOWNLOAD_IMPL
export VOLUME_PARTS
export OPTIONAL_VOLUME_PARTS

mkdir -p "${HF_HOME}"
mkdir -p "${OUTDIR}"

python3 - <<'PY'
import os
import re
import sys
import time

GEOPT_DRIVAERML_RUNS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38,
    39, 40, 41, 42, 43, 46, 47, 48, 49, 50, 51, 52, 54, 55, 56, 57, 58, 59,
    61, 62, 63, 65, 66, 68, 69, 74, 75, 76, 77, 78, 85, 86, 87, 88, 89, 90,
    91, 92, 93, 101, 102, 103, 104, 44, 134, 135, 136, 137, 138, 139, 140,
    141, 142, 143, 145, 146, 149, 150, 151, 152, 153, 154, 155, 156, 106,
    108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121,
    122, 123, 124, 125, 127, 128, 129, 130, 131, 132,
]

def parse_run_ids(raw: str) -> list[int]:
    ids = []
    for token in re.split(r"[\s,]+", raw.strip()):
        if token:
            ids.append(int(token))
    return sorted(dict.fromkeys(ids))

def parse_tokens(raw: str) -> list[str]:
    return [token for token in re.split(r"[\s,]+", raw.strip()) if token]

def mode_run_ids(mode: str) -> list[int]:
    mode = mode.lower()
    if mode == "used":
        # Default scripts use ntrain=100, ntest=20. The loader trains on the
        # first 100 ids and tests on the last 20 ids.
        return sorted(dict.fromkeys(GEOPT_DRIVAERML_RUNS[:100] + GEOPT_DRIVAERML_RUNS[-20:]))
    if mode == "loader":
        return sorted(dict.fromkeys(GEOPT_DRIVAERML_RUNS))
    raise SystemExit(f"Unsupported MODE={mode!r}; expected 'used' or 'loader'.")

run_ids = parse_run_ids(os.environ.get("RUN_IDS", "")) or mode_run_ids(os.environ["MODE"])
include_metadata = os.environ.get("INCLUDE_METADATA", "0") == "1"
download_impl = os.environ.get("DOWNLOAD_IMPL", "file").lower()
volume_parts = parse_tokens(os.environ.get("VOLUME_PARTS", "00,01"))
optional_volume_parts = parse_tokens(os.environ.get("OPTIONAL_VOLUME_PARTS", "02,03"))

files = []
optional_files = set()
for run_id in run_ids:
    files.append(
        f"run_{run_id}/boundary_{run_id}.vtp",
    )
    for part in volume_parts:
        files.append(f"run_{run_id}/volume_{run_id}.vtu.{part}.part")
    for part in optional_volume_parts:
        filename = f"run_{run_id}/volume_{run_id}.vtu.{part}.part"
        files.append(filename)
        optional_files.add(filename)
    if include_metadata:
        files.extend([
            f"run_{run_id}/geo_ref_{run_id}.csv",
            f"run_{run_id}/geo_parameters_{run_id}.csv",
            f"run_{run_id}/force_mom_{run_id}.csv",
            f"run_{run_id}/force_mom_constref_{run_id}.csv",
        ])

per_run_gb = 49.66  # run_1 boundary + two volume parts, decimal GB; other runs vary.
est_tb = len(run_ids) * per_run_gb / 1000.0

print(f"Output dir: {os.environ['OUTDIR']}")
print(f"HF_HOME   : {os.environ.get('HF_HOME', '')}")
print(f"Endpoint  : {os.environ.get('HF_ENDPOINT', '')}")
print(f"Mode      : {os.environ['MODE']}")
print(f"Impl      : {download_impl}")
print(f"Run count : {len(run_ids)}")
print(f"Estimate  : ~{est_tb:.2f} TB for boundary+volume files")
print("Run ids   :", ",".join(map(str, run_ids)))

if os.environ.get("DRY_RUN", "0") == "1":
    print("\nDRY_RUN=1; files:")
    for filename in files:
        print(filename)
    sys.exit(0)

try:
    from huggingface_hub import hf_hub_download, snapshot_download
except ImportError as exc:
    raise SystemExit(
        "Missing dependency: huggingface_hub. Install it with:\n"
        "  python3 -m pip install huggingface_hub\n"
    ) from exc

if download_impl == "snapshot":
    snapshot_download(
        repo_id="neashton/drivaerml",
        repo_type="dataset",
        local_dir=os.environ["OUTDIR"],
        allow_patterns=files,
        resume_download=True,
    )
elif download_impl == "file":
    max_retries = int(os.environ.get("MAX_RETRIES", "5"))
    sleep_seconds = int(os.environ.get("RETRY_SLEEP_SECONDS", "30"))
    for index, filename in enumerate(files, start=1):
        print(f"[{index}/{len(files)}] {filename}", flush=True)
        for attempt in range(1, max_retries + 1):
            try:
                hf_hub_download(
                    repo_id="neashton/drivaerml",
                    repo_type="dataset",
                    filename=filename,
                    local_dir=os.environ["OUTDIR"],
                )
                break
            except Exception as exc:
                if filename in optional_files and (
                    "404" in str(exc) or
                    "Entry Not Found" in str(exc) or
                    "not found" in str(exc).lower()
                ):
                    print(f"  optional file missing, skip: {filename}", flush=True)
                    break
                if attempt >= max_retries:
                    raise RuntimeError(
                        f"Failed after {max_retries} attempts: {filename}\n"
                        "If this is still a ProxyError/503, try clearing bad proxy env vars "
                        "or changing HF_ENDPOINT."
                    ) from exc
                print(
                    f"  attempt {attempt}/{max_retries} failed: {type(exc).__name__}: {exc}",
                    flush=True,
                )
                time.sleep(sleep_seconds)
else:
    raise SystemExit("DOWNLOAD_IMPL must be 'file' or 'snapshot'.")
PY
