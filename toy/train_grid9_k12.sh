#!/usr/bin/env bash
# From the GX10 nano directory, give the job its own empty output root.
set -eu
source env.sh
D=$(realpath "$1")
export PYTHONPATH="$D/source:$PYTHONPATH" HF_HUB_OFFLINE=1
mkdir -p "$D/logs" "$D/train_ok" "$D/runs"
for seed in 1 2 3; do
  for level in l2 l3 l5 l4 l1 l0; do
    name="${level}_s${seed}"
    for model in k1 k2 nano32; do
      job="${model}_${name}"
      if [[ "$name" == l3_s1 ]] || [[ -f "$D/train_ok/$job" ]]; then continue; fi
      out="$D/runs/$model/$name"
      log="$D/logs/$job.log"
      echo "$(date -Iseconds) START $job"
      if [[ "$model" == nano32 ]]; then
        cmd=("$PY" -B -u -m small_wm.train --level "$level" --seed "$seed" --latent 32 --enc-hidden 128 --pred-hidden 256 --batch-size 256 --epochs 30 --out "$out")
      else
        cmd=("$PY" -B -u -m toy.grid9_general --level "$level" --seed "$seed" --root "$D/runs" --blocks "${model#k}")
      fi
      if [[ -e "$out" ]]; then
        echo "$(date -Iseconds) INCOMPLETE $job"
      elif "${cmd[@]}" >"$log" 2>&1; then
        touch "$D/train_ok/$job"
        echo "$(date -Iseconds) DONE $job"
      else
        echo "$(date -Iseconds) FAILED $job"
      fi
    done
  done
done
echo "$(date -Iseconds) FINISHED"
