"""MixedWM at the size of NanoJEPA (4.0M parameters) on Push-T.

    python -m small_wm.pusht prepare --h5 pusht_expert_train.h5 --out PREPARED        # once, NanoJEPA's own script
    python toy/pusht.py --prepared PREPARED --h5 pusht_expert_train.h5 --seed 1 --runs RUNS --results RESULTS

As in toy/grid9.py, everything but the regulariser is NanoJEPA's: network, frames (64 x 64), frameskip 5, optimiser,
epochs, planner and the 50 test tasks. Results: goal<offset>/pusht_s<seed>_<whiten|shape>.json; the shape arm is
skipped when no circle was read. A finished training or evaluation is not repeated.
"""

import argparse
import json
from functools import partial
from pathlib import Path

import cleanjepa
import small_wm.evaluate_pusht as nano_eval
import small_wm.train as nano_train
import torch
from small_wm.pusht import load_pusht

from grid9 import NanoMixedWM, NoSIGReg, PlannerView, calibrate_and_read


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared", required=True)
    p.add_argument("--h5", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--latent", type=int, default=64)
    p.add_argument("--enc-hidden", type=int, default=512)
    p.add_argument("--pred-hidden", type=int, default=1024)
    p.add_argument("--running", type=float, default=None, metavar="MOMENTUM",
                   help="whiten by running statistics with this momentum instead of each batch's own")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--goal-offsets", type=int, nargs="+", default=[25, 50, 100])
    p.add_argument("--num-tasks", type=int, default=nano_eval.NUM_TASKS)
    p.add_argument("--runs", required=True)
    p.add_argument("--results", required=True)
    a = p.parse_args()
    name = f"pusht_s{a.seed}"
    run, results = Path(a.runs) / name, Path(a.results)
    results.mkdir(parents=True, exist_ok=True)

    whiten = None if a.running is None else dict(running=True, momentum=a.running)
    nano_train.SmallWorldModel = partial(NanoMixedWM, whiten=whiten)
    nano_eval.SmallWorldModel = NanoMixedWM  # evaluation uses the stored statistics in both cases
    nano_eval.PlannerView = PlannerView
    cleanjepa.SIGReg = NoSIGReg
    if not (run / "model.pt").exists():
        nano_train.main(["--level", "pusht", "--data", a.prepared, "--seed", str(a.seed), "--out", str(run),
                         "--epochs", str(a.epochs), "--latent", str(a.latent), "--enc-hidden", str(a.enc_hidden),
                         "--pred-hidden", str(a.pred_hidden), "--sigreg-weight", "0"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run / "model.pt", map_location=device, weights_only=False)
    args = ckpt["args"]
    model = NanoMixedWM(args["latent"], args["enc_hidden"], args["pred_hidden"], action_dim=args["action_dim"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    shape, n_states = calibrate_and_read(model, load_pusht(a.prepared, device))
    report = dict(n_circles=shape.n_circles, circles=shape.circles, scores=shape.scores[:16], distinct_latents=n_states)
    (results / f"{name}_read.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)

    for arm, n_circles in (("whiten", 0), ("shape", shape.n_circles)):
        if arm == "shape" and n_circles == 0:
            print("Skipping Shape: Read found no accepted circles. Shape equals Whiten.", flush=True)
            break
        model.set_shape(shape.basis, n_circles)
        torch.save({**ckpt, "model": model.state_dict()}, run / f"{arm}.pt")
        for offset in a.goal_offsets:
            out = results / f"goal{offset}" / f"{name}_{arm}.json"
            if not out.exists():
                print(f"{arm}, goal {offset} steps ahead", flush=True)
                nano_eval.main(["--ckpt", str(run / f"{arm}.pt"), "--data", a.h5, "--goal-offset", str(offset),
                                "--num-tasks", str(a.num_tasks), "--out", str(out)])


if __name__ == "__main__":
    main()
