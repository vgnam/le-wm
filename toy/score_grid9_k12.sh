#!/usr/bin/env bash
# Poll the training markers and leave the GPU free between evaluations.
set -eu
source env.sh
D=$(realpath "$1")
export PYTHONPATH="$D/source:$PYTHONPATH" HF_HUB_OFFLINE=1
mkdir -p "$D/eval"
failures=0
while true; do
    ready=$(find "$D/train_ok" -type f | wc -l)
    scored=$(find "$D/eval" -type f -name '*.json' | wc -l)
    if (( scored < ready+21 )); then
        if "$PY" -B -u -m toy.grid9_k12_eval --root "$D"; then
            failures=0
        else
            failures=$((failures+1))
            if (( failures >= 6 )); then exit 1; fi
            echo "$(date -Iseconds) Retry scoring missing checkpoints ($failures)"
            sleep 25
        fi
    elif (( scored == 72 )); then
        echo "$(date -Iseconds) FINISHED 72"
        exit 0
    elif grep -q FINISHED "$D/train.log" && (( ready < 51 )); then
        echo "INCOMPLETE $scored"
        exit 1
    else
        sleep 15
    fi
done
