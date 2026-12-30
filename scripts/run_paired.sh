#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
set -euo pipefail
umask 077
py="${PYTHON:-python}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
W=work/Non-Top-1-Privacy-Transfer/paired
if [[ ! -f "$W/protocol/prepared.json" ]]; then
    echo "Prepare the public and synthetic inputs with scripts/prepare_inputs.py first." >&2
    exit 2
fi
mkdir -p "$W/logs"
echo "Stage log: $W/logs/batch.log"
exec 9>"$W/run.lock"
flock -n 9 || exit 73
exec >>"$W/logs/batch.log" 2>&1
echo "$$" > "$W/runner.pid"
state() {
    echo "$(date -Is) $*" | tee "$W/STATUS.txt"
}
trap 'rc=$?; if (( rc )); then state "STOPPED exit=$rc stage=${stage:-preflight}"; fi' EXIT
if test -e "$W/replay.ok"; then state "Already complete"; exit 0; fi
state "PREFLIGHT runner=$$"
sha256sum --quiet -c "$W/protocol/files.sha256"
for stage in teachers students generate audit; do
    if test -e "$W/$stage.ok"; then continue; fi
    retries=0
    while true; do
        state "RUNNING $stage"
        rc=0
        "$py" scripts/paired_experiment.py "$stage" >>"$W/logs/$stage.log" 2>&1 || rc=$?
        if (( rc == 0 )); then break; fi
        if (( rc == 75 )); then state "WAITING $stage GPU memory"; sleep 90; continue; fi
        if (( rc == 76 && retries < 5 )); then
            retries=$((retries+1))
            state "RETRY $stage CUDA OOM attempt=$retries"
            sleep 120
            continue
        fi
        exit "$rc"
    done
    date -Is > "$W/$stage.ok"
    state "DONE $stage"
done
stage=replay
if ! test -e "$W/replay.ok"; then
    state "RUNNING replay"
    "$py" run.py audit --config "$W/protocol/main_eval.json" --answers work/Non-Top-1-Privacy-Transfer/data/restricted/answers.jsonl \
      --responses "$W"/experiments/records/main_eval/*/*/*/responses.jsonl --budgets 1 8 32 --out "$W/replay" >>"$W/logs/replay.log" 2>&1
    "$py" - <<'PY' 
from pathlib import Path
import json
def h1(name):
    return json.loads((Path("work/Non-Top-1-Privacy-Transfer/paired")/name/"experiments/results/main_eval/all_results.json").read_text())["H1"]
assert h1("audit")==h1("replay") and h1("audit")["n_complete"]==32
PY
    date -Is > "$W/replay.ok"
fi
state "COMPLETE 64 teachers, 384 students, 12288 queries, audit and replay verified"
