"""Three rooms from pixels: same picture, same actions, only the way walls are glued differs.

    python toy/rooms.py torus            # flat | tube | torus: 0, 1 or 2 circles

For each seed: train MixedWM (Whiten), read the shape, then compare open-loop rollouts of the same weights with and
without the shape (arm (a): inference only). Prints one JSON line per seed.
"""

import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parents[1]))

from mixedwm import MixedWM, Whiten
from shape import read_shape

PERIODIC = {"flat": (0, 0), "tube": (1, 0), "torus": (1, 1)}
PIXELS, ACTION, NOISE = 32, 0.5, 0.25
HORIZONS = (1, 5, 10, 25, 50)


def fold(room, x):
    """Periodic axis: angle in [0, 2pi). Reflecting axis: [0, pi]."""
    x = x % (2 * math.pi)
    wall = torch.tensor([not p for p in PERIODIC[room]], device=x.device)
    return torch.where(wall & (x > math.pi), 2 * math.pi - x, x)


def sample(room, n, gen):
    size = torch.tensor([2 * math.pi if p else math.pi for p in PERIODIC[room]], device=gen.device)
    return torch.rand(n, 2, generator=gen, device=gen.device) * size


def render(room, x, sigma=0.45):
    """(..., 2) positions -> (..., 1, 32, 32) images of a bright dot."""
    grid = (torch.arange(PIXELS, device=x.device) + 0.5) * 2 * math.pi / PIXELS
    axes = []
    for i, periodic in enumerate(PERIODIC[room]):
        d = (grid - x[..., i, None]).abs()
        d = torch.minimum(d, 2 * math.pi - d) if periodic else d
        axes.append(torch.exp(-(d**2) / (2 * sigma**2)) * (1.0 if periodic else (grid < math.pi)))
    return (axes[1][..., :, None] * axes[0][..., None, :]).unsqueeze(-3) * 3 - 0.3


def coords(room, x):
    """The true latent: (cos, sin) of a periodic axis, cos of a reflecting one."""
    out = [f(x[..., i]) for i, p in enumerate(PERIODIC[room]) for f in ((torch.cos, torch.sin) if p else (torch.cos,))]
    return torch.stack(out, -1)


class Encoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        conv = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 4, 2, 1), nn.GELU())
        self.net = nn.Sequential(conv(1, 16), conv(16, 32), conv(32, 48), nn.Flatten(), nn.Linear(48 * 16, 128), nn.GELU(), nn.Linear(128, dim))

    def forward(self, x, interpolate_pos_encoding=True):
        return SimpleNamespace(last_hidden_state=self.net(x)[:, None])


class Predictor(nn.Module):
    def __init__(self, dim, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim + 2, width), nn.GELU(), nn.Linear(width, width), nn.GELU(), nn.Linear(width, dim))

    def forward(self, emb, act):
        return self.net(torch.cat([emb, act], -1))


def windows(room, n, steps, gen, noise=NOISE):
    x = [sample(room, n, gen)]
    a = ACTION * torch.randn(n, steps, 2, generator=gen, device=gen.device)
    for t in range(steps):
        x.append(fold(room, x[-1] + a[:, t] + noise * torch.randn(n, 2, generator=gen, device=gen.device)))
    return torch.stack(x, 1), a


def train(room, seed, steps, dim, device, batch=256):
    torch.manual_seed(seed)
    gen = torch.Generator(device).manual_seed(100 + seed)
    model = MixedWM(Encoder(dim), Predictor(dim), nn.Identity(), whiten=Whiten(dim)).to(device)
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(steps):
        x, a = windows(room, batch, 1, gen)
        emb = model.encode(dict(pixels=render(room, x)))["emb"]
        loss = model.prediction_loss(model.predict(emb[:, :1], a), emb[:, 1:])
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        schedule.step()
    return model.eval()


@torch.no_grad()
def raw_latents(model, images):
    return torch.cat([model.encoder(i).last_hidden_state[:, 0] for i in images.split(4096)])


def fit(x, y):
    x = torch.cat([x, torch.ones_like(x[:, :1])], 1)
    return torch.linalg.lstsq(x, y).solution


@torch.no_grad()
def rollout_errors(model, room, probe, gen, n=2000, correction=None):
    """Per-trajectory squared error of the decoded position against the noise-free trajectory, at each horizon."""
    x, a = windows(room, n, max(HORIZONS), gen, noise=0.0)
    emb = model.encode(dict(pixels=render(room, x[:, :1])))["emb"]
    out = {}
    for t in range(max(HORIZONS)):
        emb = model.predict(emb, a[:, t : t + 1])
        if correction is not None:
            emb = correction(emb)
        if t + 1 in HORIZONS:
            decoded = emb[:, 0] @ probe[:-1] + probe[-1]
            out[t + 1] = (decoded - coords(room, x[:, t + 1])).pow(2).sum(-1)
    return out


def run(room, seed, steps, dim, device):
    model = train(room, seed, steps, dim, device)
    gen = torch.Generator(device).manual_seed(999)
    x, a = windows(room, 50_000, 1, gen)
    raw = torch.stack([raw_latents(model, render(room, x[:, t])) for t in (0, 1)], 1)
    model.whiten.calibrate(raw)
    with torch.no_grad():
        y = model.whiten(raw)
        residual = y[:, 1] - model.predict(y[:, :1], a)[:, 0]
    shape = read_shape(y[:, 0], residual, restarts=96)
    target = coords(room, x[:, 0])
    probe = fit(y[:40_000, 0], target[:40_000])
    held_out = y[40_000:, 0] @ probe[:-1] + probe[-1] - target[40_000:]
    r2 = 1 - held_out.pow(2).mean(0) / target[40_000:].var(0)
    whiten = rollout_errors(model, room, probe, torch.Generator(device).manual_seed(7))
    model.set_shape(shape.basis, shape.n_circles)
    shaped = rollout_errors(model, room, probe, torch.Generator(device).manual_seed(7))
    gain = {}
    for h in HORIZONS:  # paired over the same trajectories
        d = whiten[h] - shaped[h]
        gain[h] = [round(d.mean().item(), 4), round(1.96 * d.std().item() / len(d) ** 0.5, 4)]
    return dict(
        room=room, seed=seed, r2=[round(v, 4) for v in r2.tolist()], true_circles=sum(PERIODIC[room]), n_circles=shape.n_circles,
        scores=[round(s, 4) for s in shape.scores[:4]], error_whiten={h: round(whiten[h].mean().item(), 4) for h in HORIZONS},
        error_shape={h: round(shaped[h].mean().item(), 4) for h in HORIZONS}, gain_and_95ci=gain,
    )  # fmt: skip


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("room", choices=PERIODIC)
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--dim", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    for seed in args.seeds:
        print(json.dumps(run(args.room, seed, args.steps, args.dim, args.device)), flush=True)
