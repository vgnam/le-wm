import math

import pytest
import torch

from toy.curvature import ProductGeometry
from toy.goal_gap import flat_loss_floor, gap_terms, goal_gap_loss, image_costs


def test_regret_and_offsets():
    rng = torch.Generator().manual_seed(70)
    c, scores = torch.randn(2, 6, 11, 4, generator=rng, dtype=torch.double)
    chosen = scores.argmin(dim=-2, keepdim=True)
    regret = c.gather(-2, chosen).squeeze(-2) - c.amin(-2)
    worst, dense = gap_terms(scores, c)
    assert regret.square().mean() <= worst
    assert 0 < dense <= worst / 4
    shift = scores.mean(-2, keepdim=True)
    torch.testing.assert_close(gap_terms(scores + shift, c), (worst, dense))
    assert sum(gap_terms(c + shift, c)) < 1e-28
    assert sum(gap_terms(torch.zeros_like(c), c)) > 0
    with pytest.raises(ValueError):
        gap_terms(scores[:, :1], c[:, :1])


def test_image_costs_and_gradients():
    rng = torch.Generator().manual_seed(9)
    frames = torch.randn(8, 3, 5, 5, generator=rng, requires_grad=True)
    costs = image_costs(frames)
    torch.testing.assert_close(costs, (frames[:, None] - frames).square().mean((2, 3, 4)))
    geom = ProductGeometry(dim=6, blocks=3).double()
    u, v, w = torch.randn(3, 8, 6, dtype=torch.double, generator=rng, requires_grad=True).unbind()
    pred = geom.advance(geom.encode(u), w)
    loss = goal_gap_loss(geom, pred, geom.encode(v), costs)
    gradients = torch.autograd.grad(loss, (u, v, w, geom.raw))
    assert not costs.requires_grad
    assert all(torch.isfinite(g).all() and g.abs().max() > 0 for g in gradients)


def test_flat_floor_and_exact_fit():
    rng = torch.Generator().manual_seed(4)
    geom = ProductGeometry(dim=4, blocks=1, flat=True).double()
    x = torch.randn(3, 11, 4, generator=rng, dtype=torch.double)
    y = torch.randn(3, 9, 4, generator=rng, dtype=torch.double)
    exact = torch.cdist(x, y).square() / 4
    assert flat_loss_floor(exact, 4) < 1e-28
    assert goal_gap_loss(geom, x, y, exact) < 1e-28
    costs = torch.rand(exact.shape, generator=rng)
    assert 0 < flat_loss_floor(costs, 4) <= goal_gap_loss(geom, x, y, costs)


@pytest.mark.parametrize("balanced", [False, True])
def test_strict_separation(balanced):
    n, dim = 67, 64
    idx = torch.arange(n, dtype=torch.double)
    diff = (idx[:, None] - idx).abs()
    costs = torch.minimum(diff, n - diff).square() / dim
    geom = ProductGeometry(dim, balanced=balanced).double()
    radius = n / (2 * math.pi)
    k = torch.zeros_like(geom.raw)
    k[0] = 1 / radius**2
    if balanced:
        k[1] = -k[0]
    with torch.no_grad():
        geom.raw.copy_(torch.atanh(k * (2 if balanced else 1) / geom.bound))
    u = idx.new_zeros(n, dim)
    u[:, :2] = (math.pi * radius / 2) * torch.stack(((idx/radius).cos(), (idx/radius).sin()), dim=-1)
    z = geom.encode(u)
    assert goal_gap_loss(geom, z, z, costs) < 1e-22
    assert flat_loss_floor(costs, dim) > 1e-7
