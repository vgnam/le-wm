#!/usr/bin/env bash
# Run from the NanoJEPA workspace with the spread pilot source as the second argument.
set -eo pipefail
source ./env.sh
d=${1:?provide a new experiment directory}
src=${2:?provide the pilot source directory}
batch=${3:-1024}
case "$batch" in 256|1024) ;; *) echo "Expected batch 256 or 1024" >&2; exit 2 ;; esac
export PYTHONPATH="$src:$PYTHONPATH"
mkdir "$d/runs"
failed=0
run() {
    local arm=$1 objective=$2
    shift 2
    echo "$(date -Is) $arm starting"
    if "$PY" -u -m toy.pusht_curvature --batch-size "$batch" --epochs 30 --diagnostics \
        --objective "$objective" --out "$d/runs/$arm" "$@" > "$d/runs/$arm.log" 2>&1 &&
        test -s "$d/runs/$arm/epoch30.pt"; then
        echo "$(date -Is) $arm completed"
    else
        echo "$(date -Is) $arm failed"
        failed=1
    fi
}
run A sigreg --flat
run C logdet --flat
run E spread
if [ "$batch" = 1024 ]; then
    run F spread --balanced
fi
test "$failed" = 0
echo "$(date -Is) training completed"
