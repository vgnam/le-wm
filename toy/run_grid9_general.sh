#!/usr/bin/env bash
# Run from the GX10 nano directory. Pass the repo containing toy/ as $1.
set -euo pipefail
source env.sh
src=$(realpath "${1:?Expected MixedWM source tree as first argument}")
export PYTHONPATH="$src:$PYTHONPATH" HF_HUB_OFFLINE=1
dir=$(mktemp -d "$PWD/generalL3.XXXXXXXX")
echo "$dir"
for k in 1 2 4 8 16; do
    "$PY" -B -u -m toy.grid9_general --root "$dir/runs" --blocks "$k" --seed 1 | tee "$dir/train$k.log"
    "$PY" -B -u -m toy.eval_general_l3 --root "$dir/runs" --blocks "$k" --seed 1 | tee "$dir/eval$k.log"
    "$PY" -B -u -m toy.eval_general_scale --root "$dir/runs" --blocks "$k" --seed 1 | tee "$dir/scale$k.log"
done
"$PY" -B -u -m toy.eval_general_discrete --root "$dir/runs" --out "$dir/discrete" --seed 1 | tee "$dir/discrete.log"
"$PY" -B -u -m small_wm.train --level l3 --seed 1 --epochs 30 --batch-size 256 \
    --latent 32 --enc-hidden 128 --pred-hidden 256 --out "$dir/nano32"
"$PY" -B -u -m small_wm.evaluate --ckpt "$dir/nano32/model.pt" --out "$dir/nano32/planning.json"
"$PY" -B -u -m toy.eval_nano32 --root "$dir"
