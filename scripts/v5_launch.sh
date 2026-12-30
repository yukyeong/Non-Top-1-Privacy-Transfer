#!/usr/bin/env bash
# Run from the project root. A completed cell is never re-queried.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
base=work/non-top-1-privacy-transfer-v5
if [[ ! -f work/sealed-v1/protocol/prepared.json ]]; then
    echo "Run python scripts/prepare_inputs.py before launching the study." >&2
    exit 2
fi
sha256sum --quiet -c work/sealed-v1/protocol/files.sha256
mkdir -p "$base/logs"
exec 9>"$base/supervisor.lock"
flock -n 9 || { echo 'Non-Top-1-Privacy-Transfer V5 supervisor already active'; exit 2; }
echo "Progress log: $base/logs/supervisor.log"
exec >> "$base/logs/supervisor.log" 2>&1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${PYTHON:-python}"
echo $$ > "$base/supervisor.pid"
echo "$(date -Is) Started V5 supervisor PID $$"
update_state() {
    printf '%s %s\n' "$(date -Is)" "$1" > "$base/STATE.tmp"
    mv "$base/STATE.tmp" "$base/STATE.txt"
}
finalize() {
    rc=$?
    if [[ -n "${monitor:-}" ]]; then
        kill "$monitor" 2>/dev/null || true
        wait "$monitor" 2>/dev/null || true
    fi
    "$py" scripts/v5_summary.py >> "$base/logs/report.log" 2>&1 || echo "Summary refresh error"
    if [[ $rc == 0 && -f "$base/complete.json" ]]; then
        update_state COMPLETE
    else
        update_state "STOPPED exit=$rc; inspect logs"
    fi
    echo "$(date -Is) exit=$rc"
}
trap finalize EXIT
"$py" scripts/v5_summary.py --watch 45 >> "$base/logs/report.log" 2>&1 &
monitor=$!
update_state PREFLIGHT
if [[ ! -f "$base/preflight/summary.json" ]]; then
    "$py" scripts/v5_run.py >> "$base/logs/preflight.log" 2>&1
fi
"$py" -c 'import json,sys;sys.exit(0 if json.load(open("work/non-top-1-privacy-transfer-v5/preflight/summary.json"))["passed"] else 4)'
update_state CALIBRATION_THEN_TEST
for attempt in 1 2 3; do
    echo "$(date -Is) pipeline attempt=$attempt"
    logfile="$base/logs/pipeline-$attempt-$(date +%Y%m%d-%H%M%S).log"
    ln -sfn "$(basename "$logfile")" "$base/logs/active.log"
    if "$py" scripts/v5_pipeline.py >>"$logfile" 2>&1; then
        test -f "$base/complete.json"
        break
    else
        rc=$?
        if (( attempt == 3 )) || ! grep -Eq "OutOfMemoryError|CUDA out of memory|CUDA error: out of memory" "$logfile"; then
            tail -25 "$logfile"; exit "$rc"
        fi
        echo "$(date -Is) Memory pressure. Retrying from the last verified cell."
        sleep 90
    fi
done
