#!/usr/bin/env bash
set -euo pipefail
umask 077
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  check|local) exec "${PYTHON:-python}" "$root/scripts/local_files.py" "$@" ;;
  ""|-h|--help)
    echo 'Local files: bash run_all.sh check [--paths FILE] or bash run_all.sh local --out DIR [--paths FILE]'
    echo 'See bash run_all.sh local --help for modes and options.'
    ;;
esac
exec "${PYTHON:-python}" "$root/scripts/run_all.py" "$@"
