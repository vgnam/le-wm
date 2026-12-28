#!/usr/bin/env bash
# Run from nano/ with the experiment's source tree in $1/source.
set -eo pipefail
source ./env.sh
d=${1:?experiment directory}
export HF_HUB_OFFLINE=1 PYTHONPATH="$d/source:$PYTHONPATH"
mkdir -p "$d/runs"
failed=0
for seed in 1 2 3; do
    for level in l0 l1 l2 l3 l4 l5; do
        name="${level}_s${seed}"
        folder="$d/runs/$name"
        if test -s "$folder/planning.json"; then continue; fi
        extra=()
        if test -s "$folder/epoch30.pt"; then extra+=(--plan-only); fi
        echo "$(date -Is) $name starting"
        if "$PY" -B -u -m toy.grid9_spread --level "$level" --seed "$seed" --root "$d/runs" \
            "${extra[@]}" >> "$folder.log" 2>&1 && test -s "$folder/planning.json"; then
            echo "$(date -Is) $name completed"
        else
            echo "$(date -Is) $name failed"
            tail -10 "$folder.log"
            if [ "$name" = l0_s1 ]; then exit 1; fi
            failed=1
        fi
    done
done
test "$failed" = 0
echo "$(date -Is) evaluation completed"
