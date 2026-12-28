import math

import pytest
import torch
import torch.nn.functional as F

from toy.curvature import ProductGeometry
from toy.transition_loss import pair_logit, transition_losses


def test_pair_odds_and_swap():
    geometry = ProductGeometry(dim=2, blocks=1, flat=True)
    x = torch.tensor([[0., 0.], [3., 4.]])
    logits = pair_logit(geometry, x, x, scale=2)
    torch.testing.assert_close(logits, torch.tensor([2 * math.log1p(25/4)]))
    torch.testing.assert_close(pair_logit(geometry, x, x.flip(0), 2), -logits)
    for scale in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            pair_logit(geometry, x, x, scale)
    with pytest.raises(ValueError):
        pair_logit(geometry, x[:1], x[:1])


def test_constant_code_is_chance_and_both_losses_backpropagate():
    geometry = ProductGeometry(dim=6, blocks=3).double()
    zero = torch.zeros(8, 6, dtype=torch.double)
    for loss in transition_losses(geometry, zero, zero, zero):
        assert loss.item() == pytest.approx(math.log(2))
    rng = torch.Generator().manual_seed(123)
    u, v, action = torch.randn(3, 8, 6, generator=rng, dtype=torch.double)
    u.requires_grad_()
    v.requires_grad_()
    action.requires_grad_()
    x, y = geometry.encode(u), geometry.encode(v)
    pred, anchor = transition_losses(geometry, x, geometry.advance(x, action), y)
    for loss, params in [(pred, (u, v, action, geometry.raw)), (anchor, (u, v, geometry.raw))]:
        grads = torch.autograd.grad(loss, params, retain_graph=True)
        assert all(torch.isfinite(g).all() and g.abs().max() > 0 for g in grads)


def test_population_risk_recovers_mixed_curvatures_with_fixed_tangent_codes():
    # Sum over all pairs of transitions. No sampling noise or state labels in the loss.
    geometry = ProductGeometry(dim=6, blocks=3, bound=0.5).double()
    u = torch.randn(7, 6, generator=torch.Generator().manual_seed(16), dtype=torch.double)
    truth = torch.tensor([0.23, -0.32, 0.0], dtype=torch.double)
    i, j, s, t = torch.cartesian_prod(*([torch.arange(len(u))] * 4)).T

    def costs():
        x = geometry.encode(u)
        return torch.log1p(geometry.distance2(x[:, None], x[None, :]))

    with torch.no_grad():
        geometry.raw.copy_(torch.atanh(truth / geometry.bound))
        c = costs()
        # Nonuniform source and target biases cancel from the pairing odds.
        p = (-c + 0.2*u[:, :1] - 0.3*u[:, 1]).flatten().softmax(0).reshape_as(c)
        weights = p[i, j] * p[s, t]
        expected = (p[i,j].log() + p[s,t].log() - p[i,t].log() - p[s,j].log())
        x = geometry.encode(u)
        torch.testing.assert_close(pair_logit(geometry, x[torch.cat((i,s))], x[torch.cat((j,t))]), expected)
        geometry.raw.zero_()
    optimizer = torch.optim.LBFGS([geometry.raw], line_search_fn="strong_wolfe", max_iter=60,
                                  tolerance_grad=1e-11, tolerance_change=1e-15)

    def closure():
        optimizer.zero_grad()
        c = costs()
        logits = c[i,t] + c[s,j] - c[i,j] - c[s,t]
        risk = (weights * F.softplus(-logits)).sum()
        risk.backward()
        return risk

    optimizer.step(closure)
    torch.testing.assert_close(geometry.curvature, truth, atol=1e-4, rtol=0)


@pytest.mark.parametrize("balanced", [False, True])
@torch.no_grad()
def test_predictive_separation_at_64_dimensions(balanced):
    # See PREDICTIVE_GEOMETRY.md. The target specifies only transition odds.
    n, dim = 67, 64
    idx = torch.arange(n, dtype=torch.double)
    gap = (idx[:, None] - idx).abs()
    target = 1 + torch.minimum(gap, n - gap).square()
    assert torch.linalg.matrix_rank(target).item() == n > dim + 2

    geometry = ProductGeometry(dim=dim, blocks=8, balanced=balanced).double()
    radius = n / (2 * math.pi)
    k = geometry.raw.new_zeros(8)
    k[0] = radius**-2
    if balanced:
        k[1] = -k[0]
    geometry.raw.copy_(torch.atanh(k * (2 if balanced else 1) / geometry.bound))
    tangent = idx.new_zeros(n, dim)
    angles = idx / radius
    tangent[:, :2] = (math.pi * radius / 2) * torch.stack((angles.cos(), angles.sin()), dim=1)
    z = geometry.encode(tangent)
    predicted = geometry.advance(z, torch.zeros_like(z))
    actual = 1 + geometry.distance2(predicted[:, None], z[None, :])
    torch.testing.assert_close(actual, target, rtol=1e-11, atol=1e-11)
