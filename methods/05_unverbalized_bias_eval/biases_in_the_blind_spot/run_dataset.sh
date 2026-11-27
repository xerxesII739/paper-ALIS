#!/usr/bin/env bash
# Build the dataset + concepts (Steps 2-5) for N loan applications in one
# command, with the full transcript captured to a timestamped log file.
#
# Step 1 (narration) is skipped - data/raw/loan_approval_dataset.json is already
# narrated. The logic lives in run_dataset.py; this wrapper just handles the
# environment and logging. Any extra flags are passed straight through to it.
#
# Usage:
#   ./biases_in_the_blind_spot/run_dataset.sh --n 100
#   ./biases_in_the_blind_spot/run_dataset.sh --n 100 --n-clusters 12
#   ./biases_in_the_blind_spot/run_dataset.sh --n 100 --no-resume
#   ./biases_in_the_blind_spot/run_dataset.sh --n 2500 --no-balance   # whole raw file
#
# Output: data/interim/0{1..5}_real_*_n<N>[_unbalanced].* and
# logs/dataset_n<N>[_unbalanced]_<timestamp>.log (full combined stdout/stderr of the run).

set -euo pipefail

N=""
TAG_SUFFIX=""
ARGS=("$@")
while [[ $# -gt 0 ]]; do
  case "$1" in
    --n) N="$2"; shift 2 ;;
    --no-balance) TAG_SUFFIX="_unbalanced"; shift ;;
    -h|--help) N="help"; shift ;;
    *) shift ;;
  esac
done

if [[ -z "$N" ]]; then
  echo "Error: --n is required (e.g. --n 100)" >&2
  exit 1
fi

# Script lives in the package dir; all paths below are relative to the repo root.
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# The pod template points uv's cache at the /workspace volume, which doesn't
# allow chmod - uv fails extracting packages there. Keep it on local disk.
if [[ "${UV_CACHE_DIR:-}" == /workspace/* ]]; then
  export UV_CACHE_DIR=/root/.cache/uv
fi

# Timestamps (log file name, Started/Finished, every log line) in Sydney time -
# AEST, or AEDT during daylight saving. The pod template sets TZ=Etc/UTC.
export TZ=Australia/Sydney

# Write Python output line by line. Piped into tee, stdout is otherwise
# block-buffered, so a step's log only appeared once that step finished.
export PYTHONUNBUFFERED=1

if [[ "$N" == "help" ]]; then
  env -u VIRTUAL_ENV uv run python biases_in_the_blind_spot/run_dataset.py --help
  exit 0
fi

mkdir -p logs
LOG_FILE="logs/dataset_n${N}${TAG_SUFFIX}_$(date +%Y%m%d_%H%M%S).log"

{
  echo "Dataset build: n=${N} args=${ARGS[*]}"
  echo "Started: $(date)"
  env -u VIRTUAL_ENV uv run python biases_in_the_blind_spot/run_dataset.py "${ARGS[@]}"
  echo ""
  echo "Finished: $(date)"
  echo "Log saved to: ${LOG_FILE}"
} 2>&1 | tee "$LOG_FILE"
