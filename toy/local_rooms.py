"""Paired open-loop test of local PCA on frozen room representations.

Run from the repository root: python -m toy.local_rooms --device cuda
Only the probe for evaluation sees coordinates. The correction uses frozen
training embeddings and one-step prediction targets, with no angle labels.
"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from mixedwm import MixedWM, Whiten
from shape import read_shape
from toy import rooms


class LocalPCA(nn.Module):
    """Piecewise affine projection. Queries select their nearest sampled anchor."""

    @torch.no_grad()
    def __init__(self, reference, anchors=512, neighbors=64, variance=0.95, seed=0):
        super().__init__()
        if reference.ndim != 2 or not 0 < variance <= 1:
            raise ValueError("Expected a reference matrix and variance in (0, 1]")
        n, d = reference.shape
        if not (0 < anchors <= n and d < neighbors <= n):
            raise ValueError("Require 1 <= anchors <= N and D < neighbors <= N")
        rng = torch.Generator().manual_seed(seed)
        ids = torch.randperm(n, generator=rng)[:anchors].to(reference.device)
        self.register_buffer("anchors", reference[ids])
        idx = torch.cat([torch.cdist(a, reference).topk(neighbors, largest=False).indices
                         for a in self.anchors.split(128)])
        patches = reference[idx]
        self.register_buffer("center", patches.mean(1))
        x = patches - self.center[:, None]
        values, vectors = torch.linalg.eigh(x.mT @ x)
        energy = values.flip(-1).clamp_min(0)
        total = energy.sum(-1, keepdim=True)
        rank = (energy.cumsum(-1) < variance * total).sum(-1) + 1
        # No measurable variation gives no evidence for a constraint.
        rank = torch.where(total.squeeze(-1) > 0, rank.clamp_max(d), d)
        self.register_buffer("rank", rank)
        normal = torch.arange(d, device=x.device)[None] < (d - rank[:, None])
        self.register_buffer("normal", (vectors * normal[:, None]) @ vectors.mT)

    def displacement(self, y):
        x = y.reshape(-1, y.shape[-1])
        i = torch.cdist(x, self.anchors).argmin(-1)
        return torch.bmm(self.normal[i], (x - self.center[i]).unsqueeze(-1)).reshape_as(y)

    @torch.no_grad()
    def strength(self, pred, target):
        """Optimal global shrinkage on a separate calibration set, clipped to [0,1]."""
        u = self.displacement(pred)
        return float((((pred - target) * u).sum() / u.square().sum().clamp_min(1e-12)).clamp(0, 1))

    def forward(self, y, alpha=1.0):
        return y - alpha * self.displacement(y)


@torch.no_grad()
def compare(model, room, seed, device):
    gen = torch.Generator(device).manual_seed(999)
    x, a = rooms.windows(room, 50_000, 1, gen)
    raw = torch.stack([rooms.raw_latents(model, rooms.render(room, x[:, t])) for t in (0, 1)], 1)
    model.whiten.calibrate(raw[:40_000])
    y = model.whiten(raw)
    pred = model.predict(y[:, :1], a)[:, 0]
    local = LocalPCA(y[:40_000, 0])
    alpha = local.strength(pred[40_000:], y[40_000:, 1])
    probe = rooms.fit(y[:40_000, 0], rooms.coords(room, x[:40_000, 0]))
    shape = read_shape(y[:40_000, 0], y[:40_000, 1] - pred[:40_000], restarts=96)

    def evaluate(correction=None):
        return rooms.rollout_errors(model, room, probe, torch.Generator(device).manual_seed(7),
                                    correction=correction)

    errors = {"whiten": evaluate(), "local": evaluate(local),
              "calibrated": evaluate(lambda z: local(z, alpha))}
    model.set_shape(shape.basis, shape.n_circles)
    errors["circle"] = evaluate() if shape.n_circles else errors["whiten"]
    return dict(room=room, seed=seed, circles=shape.n_circles, alpha=alpha,
                mean_rank=float(local.rank.float().mean()),
                mse={k: {h: float(v.mean()) for h, v in values.items()} for k, values in errors.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--checkpoints", type=Path, help="Optional folder containing frozen <room>-<seed>.pt weights")
    args = parser.parse_args()
    for seed in args.seeds:
        for room in rooms.PERIODIC:
            if args.checkpoints:
                model = MixedWM(rooms.Encoder(8), rooms.Predictor(8), nn.Identity(), whiten=Whiten(8))
                path = args.checkpoints / f"{room}-{seed}.pt"
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                model = model.eval().to(args.device)
            else:
                model = rooms.train(room, seed, args.steps, 8, args.device)
            print(json.dumps(compare(model, room, seed, args.device)), flush=True)
