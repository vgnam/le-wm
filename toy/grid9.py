"""MixedWM at the size of NanoJEPA (4.0M parameters) on the Grid9 levels.

    python toy/grid9.py --level l1 --seed 1 --runs RUNS --results RESULTS

Network, data, optimiser, epochs, planner and test tasks are NanoJEPA's (github.com/pratik-ingle/nanoJEPA), used
unchanged; only SIGReg is replaced by whitening. Needs this repository, nanoJEPA and CleanJepa on PYTHONPATH.
Two results are written per run: <level>_s<seed>_whiten.json, and <level>_s<seed>_shape.json with the circles that
were read (none found: the shape is the identity and the second evaluation is skipped).
"""

import argparse
import json
from pathlib import Path

import cleanjepa
import small_wm.evaluate as nano_eval
import small_wm.train as nano_train
import torch
from small_wm.data import LEVELS, load_level
from small_wm.model import SmallWorldModel

from mixedwm import MixedWM, Whiten
from shape import read_shape


class NanoMixedWM(SmallWorldModel):
    set_shape, _split, project, distance = MixedWM.set_shape, MixedWM._split, MixedWM.project, MixedWM.distance

    def __init__(self, latent=64, *args, whiten=None, **kwargs):
        super().__init__(latent, *args, **kwargs)
        self.whiten = Whiten(latent, **(whiten or {}))
        self.register_buffer("basis", torch.eye(latent))
        self.register_buffer("n_circles", torch.tensor(0))

    def encode(self, frames):
        return self.project(self.whiten(super().encode(frames)))

    def predict(self, z, action):
        return self.project(super().predict(z, action))


class PlannerView(nano_eval.PlannerView):
    def goal_cost(self, pred_emb, goal_emb):
        return self.model.distance(pred_emb[:, :, -1], goal_emb)


class NoSIGReg(torch.nn.Module):
    """Whitening replaces SIGReg; its weight is 0, so do not spend a third of the step computing it."""

    def __init__(self, **_):
        super().__init__()

    def forward(self, z):
        return z.new_zeros(())


@torch.no_grad()
def calibrate_and_read(model, data, batch=2048):
    """Whitening statistics and shape, from the training transitions only."""
    raw = []
    grab = model.whiten.register_forward_pre_hook(lambda _, args: raw.append(args[0].float()))
    for rows in data.train_rows.split(batch):
        model.encode(data.pair(rows)[0])
    grab.remove()
    model.whiten.calibrate(torch.cat(raw))
    y, residual = [], []
    for rows in data.train_rows.split(batch):
        x0, x1, action = data.pair(rows)
        z = model.encode(x0)
        y.append(z)
        residual.append(model.encode(x1) - model.predict(z, action))
    y, residual = torch.cat(y), torch.cat(residual)
    shape = read_shape(y, residual)
    return shape, len(torch.unique(y.round(decimals=2), dim=0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--level", choices=sorted(LEVELS), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--latent", type=int, default=64)
    p.add_argument("--enc-hidden", type=int, default=512)
    p.add_argument("--pred-hidden", type=int, default=1024)
    p.add_argument("--runs", required=True)
    p.add_argument("--results", required=True)
    a = p.parse_args()
    name = f"{a.level}_s{a.seed}"
    run, results = Path(a.runs) / name, Path(a.results)
    results.mkdir(parents=True, exist_ok=True)

    nano_train.SmallWorldModel = nano_eval.SmallWorldModel = NanoMixedWM
    nano_eval.PlannerView = PlannerView
    cleanjepa.SIGReg = NoSIGReg
    nano_train.main(["--level", a.level, "--seed", str(a.seed), "--out", str(run),
                     "--latent", str(a.latent), "--enc-hidden", str(a.enc_hidden), "--pred-hidden", str(a.pred_hidden),
                     "--sigreg-weight", "0"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(run / "model.pt", map_location=device, weights_only=False)
    args = ckpt["args"]
    model = NanoMixedWM(args["latent"], args["enc_hidden"], args["pred_hidden"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    shape, n_states = calibrate_and_read(model, load_level(LEVELS[a.level], device))
    report = dict(n_circles=shape.n_circles, circles=shape.circles, scores=shape.scores[:16], distinct_latents=n_states)
    (results / f"{name}_read.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))

    for arm, n_circles in (("whiten", 0), ("shape", shape.n_circles)):
        if arm == "shape" and n_circles == 0:
            print("Skipping Shape: Read found no accepted circles. Shape equals Whiten.", flush=True)
            break
        model.set_shape(shape.basis, n_circles)
        torch.save({**ckpt, "model": model.state_dict()}, run / f"{arm}.pt")
        nano_eval.main(["--ckpt", str(run / f"{arm}.pt"), "--out", str(results / f"{name}_{arm}.json")])


if __name__ == "__main__":
    main()
