#!/usr/bin/env bash
# Run from the NanoJEPA workspace. The three source directories and bank are
# the same snapshots used for the original pilot evaluation.
set -eo pipefail
source ./env.sh
d=${1:?provide the experiment directory}
src=${2:?provide the pilot source directory}
physical=${3:?provide the physical benchmark source directory}
abcd=${4:?provide the ABCD source directory}
bank=${5:?provide the archived simulator results directory}
batch=${6:-1024}
case "$batch" in
    256) arms=ACE ;;
    1024) arms=ACEF ;;
    *) echo "Expected batch 256 or 1024" >&2; exit 2 ;;
esac
export PYTHONPATH="$src:$physical:$abcd:$PYTHONPATH"
while ! grep -q 'training completed$' "$d/queue.log"; do
    if grep -q 'failed$' "$d/queue.log"; then
        echo "Training failure in $d/queue.log" >&2
        exit 1
    fi
    sleep 10
done
echo "$(date -Is) evaluating epoch 30"
sed -e "s/\"ABCDEF\"/\"$arms\"/" -e "s/\"batch_size\"\] != 1024/\"batch_size\"] != $batch/" \
    "$src/toy/eval_pusht_spread.py" > "$d/validate.py"
"$PY" -u "$d/pusht_spread_physical.py" --root "$d/runs" --bank "$bank" \
    --out "$d/results" --arms "$arms" --epochs 30 --batch-size "$batch"
"$PY" -u "$d/validate.py" "$d/runs"
echo "$(date -Is) evaluation completed"
