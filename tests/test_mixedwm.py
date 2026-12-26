"""python -m pytest tests  (CPU, needs torch, einops, pytest)"""

import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parents[1]))

from jepa import JEPA
from mixedwm import MixedWM, Whiten, moments, unit
from module import MLP, ARPredictor, Embedder
from shape import count_by_gap, read_shape

DIM, EYE = 8, torch.eye(8)


class Encoder(nn.Module):
    def __init__(self, dim=16):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, dim))

    def forward(self, x, interpolate_pos_encoding=True):
        return SimpleNamespace(last_hidden_state=self.net(x)[:, None])


def parts(dim=DIM):
    bn = nn.BatchNorm1d
    return dict(
        encoder=Encoder(),
        predictor=ARPredictor(num_frames=3, depth=1, heads=2, mlp_dim=32, input_dim=dim, hidden_dim=16, output_dim=dim, dim_head=8),
        action_encoder=Embedder(input_dim=2, emb_dim=dim),
        projector=MLP(16, 32, dim, norm_fn=bn),
        pred_proj=MLP(dim, 32, dim, norm_fn=bn),
    )


def make(n_circles=0, seed=0):
    torch.manual_seed(seed)
    model = MixedWM(**parts(), whiten=Whiten(DIM))
    model.set_shape(torch.linalg.qr(torch.randn(DIM, DIM))[0], n_circles)
    return model


def batch(b=32, t=4):
    return dict(pixels=torch.randn(b, t, 3, 8, 8), action=torch.randn(b, t, 2))


# ---------------------------------------------------------------- whiten


def test_whiten_gives_identity_covariance_at_any_scale():
    z = torch.randn(4096, DIM, generator=torch.Generator().manual_seed(0)) * torch.linspace(0.2, 2, DIM) + 5
    y = Whiten(DIM)(z)
    assert (moments(y)[1] - EYE).abs().max() < 1e-2
    for scale in (1e-3, 1e3):  # the ridge is relative, so shrinking the latent changes nothing
        assert torch.allclose(Whiten(DIM)(scale * z), y, atol=1e-2)


def test_whiten_eval_matches_train_after_calibration():
    w = Whiten(DIM)
    z = torch.randn(2048, DIM) @ torch.randn(DIM, DIM) + 5
    y = w(z)
    w.calibrate(z)
    assert torch.allclose(w.eval()(z), y, atol=1e-3)


def test_running_whitening_is_steadier_and_does_not_reward_shrinking():
    g = torch.Generator().manual_seed(0)
    mix = torch.randn(DIM, DIM, generator=g) + 2 * EYE
    batches = [torch.randn(8 * DIM, DIM, generator=g) @ mix for _ in range(300)]
    steady, plain = Whiten(DIM, running=True), Whiten(DIM)
    for z in batches:
        steady(z), plain(z)
    exact = Whiten(DIM)
    exact.calibrate(torch.cat(batches))
    exact.eval()
    error = lambda w: sum((w(z) - exact(z)).pow(2).mean() for z in batches[-20:])
    assert error(steady) < 0.2 * error(plain)
    y = steady(batches[0])  # the value is the one of the stored statistics
    assert torch.allclose(y, steady.eval()(batches[0]), atol=1e-3)
    steady.train()
    # a loss that shrinking would lower has no gradient along the scale, also when the statistics lag behind
    for lag in (1.0, 0.3, 3.0):
        scale = torch.ones((), requires_grad=True)
        steady(scale * lag * torch.cat(batches)).var(0).mean().backward()
        assert scale.grad.abs() < 1e-2


def test_whiten_refuses_small_batches_and_leaves_autocast():
    with pytest.raises(ValueError):
        Whiten(192)(torch.randn(512, 192))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert Whiten(DIM)(torch.randn(64, DIM).bfloat16()).dtype == torch.float32


# ---------------------------------------------------------------- shape operations


def test_without_circles_everything_is_lewm():
    model = make(0)
    a, b = torch.randn(5, DIM), torch.randn(5, DIM)
    assert model.project(a) is a
    assert torch.allclose(model.prediction_loss(a, b), JEPA.prediction_loss(model, a, b))
    info = dict(predicted_emb=torch.randn(1, 7, 6, DIM), goal_emb=torch.randn(1, 1, DIM))
    assert torch.allclose(model.criterion(info), JEPA.criterion(model, info))


def test_project_fixes_radius_and_nothing_else():
    model = make(2)
    y = torch.randn(100, DIM)
    p = model.project(y)
    (c, f), (c0, f0) = model._split(p), model._split(y)
    assert torch.allclose(c.norm(dim=-1), torch.full((100, 2), 2**0.5), atol=1e-5)
    assert torch.allclose(unit(c), unit(c0), atol=1e-4) and torch.allclose(f, f0, atol=1e-5)
    assert torch.allclose(model.project(p), p, atol=1e-5)
    assert torch.allclose(model.distance(p, y), torch.zeros(100), atol=1e-4)


def test_distance_is_arc_length_and_wraps():
    model = make(1)
    point = lambda t: torch.cat([2**0.5 * torch.tensor([math.cos(t), math.sin(t)]), torch.zeros(DIM - 2)]) @ model.basis.T
    for a, b, arc in ((0.0, 1.0, 1.0), (0.0, 3.0, 3.0), (3.0, -3.0, 2 * math.pi - 6)):
        assert model.distance(point(a), point(b)).item() == pytest.approx(2 * arc**2, rel=1e-4)
    # small steps agree with the Euclidean distance, so losses of the two arms are on the same scale
    assert model.distance(point(0.0), point(0.01)).item() == pytest.approx((point(0.0) - point(0.01)).pow(2).sum().item(), rel=1e-2)


def test_gradients_are_finite_at_the_centre_of_a_circle():
    model = make(4)
    x = torch.zeros(3, DIM, requires_grad=True)
    (model.distance(model.project(x), torch.randn(3, DIM)).sum() + model.project(x).sum()).backward()
    assert x.grad.isfinite().all()


def test_projection_removes_n_over_d_of_isotropic_noise():
    """Proposition 6: four circles on eight dims remove half of a small random error."""
    model = make(4)
    z = model.project(torch.randn(200_000, DIM))
    noise = 1e-2 * torch.randn_like(z)
    kept = (model.project(z + noise) - z).pow(2).sum() / noise.pow(2).sum()
    assert kept.item() == pytest.approx(0.5, abs=0.01)


# ---------------------------------------------------------------- the model


@pytest.mark.parametrize("n_circles", [0, 2])
def test_training_step_reaches_every_parameter(n_circles):
    model = make(n_circles)
    out = model.encode(batch())
    loss = model.prediction_loss(model.predict(out["emb"][:, :3], out["act_emb"][:, :3]), out["emb"][:, 1:])
    loss.backward()
    # AdaLN-zero: some parameters have a zero gradient at the first step, none may be missing or infinite
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert model.encoder.net[1].weight.grad.abs().sum() > 0
    if n_circles == 0:
        assert (moments(out["emb"].reshape(-1, DIM))[1] - EYE).abs().max() < 2e-2


@pytest.mark.parametrize("n_circles", [0, 2])
def test_planning_keeps_the_shape_at_every_step(n_circles):
    model = make(n_circles).eval()
    for name, p in model.named_parameters():  # AdaLN-zero: an untrained predictor ignores the action
        if "adaLN" in name:
            torch.nn.init.normal_(p, std=0.1)
    s, info = 5, batch(1, 1)
    info = {k: v.unsqueeze(1).expand(1, s, *v.shape[1:]) for k, v in info.items()}
    info["goal"] = torch.randn(1, s, 1, 3, 8, 8)
    with torch.no_grad():
        cost = model.get_cost(info, torch.randn(1, s, 6, 2))
    assert cost.shape == (1, s) and (cost >= 0).all()
    assert cost.std() > 1e-3 * cost.mean()  # the cost depends on the action, beyond rounding
    emb = info["predicted_emb"]
    assert emb.shape == (1, s, 7, DIM)
    circles, _ = model._split(emb)
    assert torch.allclose(circles.norm(dim=-1), torch.full(circles.shape[:-1], 2**0.5), atol=1e-4)


def test_shape_travels_with_the_state_dict():
    a, b = make(3, seed=0), make(0, seed=1)
    b.load_state_dict(a.state_dict())
    y = torch.randn(4, DIM)
    assert b.n_circles == 3 and torch.equal(a.project(y), b.project(y))


def test_set_shape_rejects_bad_input():
    model = make()
    for basis, n in ((2 * EYE, 1), (EYE, 5), (torch.eye(4), 1)):
        with pytest.raises(ValueError):
            model.set_shape(basis, n)


# ---------------------------------------------------------------- read


@torch.no_grad()
def test_read_under_calibration_no_grad():
    a = torch.arange(128) * (2 * math.pi / 128)
    y = 2**0.5 * torch.stack([a.cos(), a.sin()], 1)
    shape = read_shape(y, torch.zeros_like(y), restarts=2, steps=3, n_fit=64, n_score=64)
    assert shape.n_circles == 1
    assert not torch.is_grad_enabled()


def test_count_by_gap():
    assert count_by_gap([0.001, 0.002, 0.3]) == 2
    assert count_by_gap([0.001, 0.02]) == 1
    assert count_by_gap([0.008, 0.02, 0.5]) == 0  # low, but no gap: chance in a wide latent
    assert count_by_gap([0.02, 0.5]) == 0
    assert count_by_gap([]) == 0


def world(kind, n=30_000, seed=0):
    """Whitened latents of known shape, randomly rotated, with a residual that makes harmonics harder to predict."""
    g = torch.Generator().manual_seed(seed)
    t = 2 * math.pi * torch.rand(n, 2, generator=g)
    wave = lambda a: 2**0.5 * torch.stack([a.cos(), a.sin()], 1)
    flat = lambda k: torch.randn(n, k, generator=g)
    blocks, err = {
        "flat": ([flat(8)], [0.1] * 8),
        "tube": ([wave(t[:, 0]), wave(2 * t[:, 0]), flat(4)], [0.05] * 2 + [0.2] * 2 + [0.1] * 4),
        "torus": ([wave(t[:, 0]), wave(t[:, 1]), wave(t[:, 0] + t[:, 1]), flat(2)], [0.05] * 4 + [0.1] * 2 + [0.3] * 2),
    }[kind]
    q = torch.linalg.qr(torch.randn(8, 8, generator=g))[0]
    z = torch.cat(blocks, 1)
    residual = torch.randn(n, 8, generator=g) * torch.tensor(err).sqrt()
    return z @ q.T, residual @ q.T, q


@pytest.mark.parametrize("kind,n_circles", [("flat", 0), ("tube", 1), ("torus", 2)])
def test_read_finds_the_circles_and_drops_their_harmonics(kind, n_circles):
    y, residual, q = world(kind)
    shape = read_shape(y, residual, restarts=48, steps=250)
    assert shape.n_circles == n_circles
    assert torch.allclose(shape.basis.T @ shape.basis, EYE, atol=1e-5)
    k = 2 * n_circles  # the planes found span exactly the planes of the base angles
    found, true = shape.basis[:, :k], q[:, :k]
    assert (found @ found.T - true @ true.T).abs().max() < 0.05 if k else True
