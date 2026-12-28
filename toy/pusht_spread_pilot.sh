#!/usr/bin/env bash
# Run from the NanoJEPA workspace containing env.sh, with this checkout on PYTHONPATH.
set -eo pipefail
source ./env.sh
src=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$src:$PYTHONPATH"
out=${1:?provide a new output directory}
mkdir "$out"
run() {
    local arm=$1 objective=$2
    shift 2
    echo "$(date -Is) $arm starting"
    "$PY" -u -m toy.pusht_curvature --batch-size 1024 --epochs 3 --diagnostics \
        --objective "$objective" --out "$out/$arm" "$@" > "$out/$arm.log" 2>&1
    test -s "$out/$arm/epoch3.pt"
    echo "$(date -Is) $arm completed"
}
run E spread
run D logdet
run F spread --balanced
run C logdet --flat
run B sigreg
run A sigreg --flat
echo "$(date -Is) all completed"
