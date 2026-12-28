import math

import pytest
import torch

from toy.curvature import ProductGeometry, block_dist2
from toy.static_spread import block_defects, logdet_penalty, static_regularizer, validation_metrics


def sample():
    rng = torch.Generator().manual_seed(314)
    geometry = ProductGeometry(dim=12, blocks=3).double()
    u = torch.randn(21, 12, dtype=torch.float64, generator=rng, requires_grad=True)
    return geometry, u


def test_all_pairs_and_gradients_match_direct_distances():
    g, u = sample()
    z, step = g.encode_with_step(u)
    total, psi, gap = static_regularizer(g, z, step)
    zb = z.view(len(z), 3, 4)
    ub = step.view(len(step), 3, 4)
    d2 = block_dist2(zb[:, None], zb[None, :], g.curvature[:, None])
    euclidean = (ub[:, None] - ub[None, :]).square().sum(-1)
    defects = (d2 - euclidean).mean((0, 1))
    assert defects[0] > 0 and defects[1] == 0 and defects[2] < 0
    torch.testing.assert_close(block_defects(g, z, step), defects)
    cov = torch.cov(step.T, correction=0)
    h = (torch.linalg.eigvalsh(cov) + 0.001) / 1.001
    ref_psi = (h - 1 - h.log()).mean()
    ref_gap = (d2.sum(-1).mean() - 2 * cov.trace()).abs() / g.dim
    assert ref_gap < defects.abs().sum() / g.dim
    torch.testing.assert_close(psi, ref_psi)
    torch.testing.assert_close(gap, ref_gap)
    actual = torch.autograd.grad(total, (u, g.raw), retain_graph=True)
    reference = torch.autograd.grad(0.025 * ref_psi + ref_gap, (u, g.raw))
    for grad, expected in zip(actual, reference):
        assert grad.norm() > 0
        torch.testing.assert_close(grad, expected, atol=1e-10, rtol=1e-8)


def test_permutation_invariance_and_logdet_control():
    g, u = sample()
    z, step = g.encode_with_step(u)
    order = torch.randperm(len(u))
    torch.testing.assert_close(static_regularizer(g, z, step),
                               static_regularizer(g, z[order], step[order]))
    total, psi, gap = static_regularizer(g, z, step, spread=False, weight=0.13)
    assert gap == 0
    torch.testing.assert_close(total, 0.13 * psi)


def test_flat_isotropic_non_gaussian_and_missing_dimensions():
    g = ProductGeometry(dim=6, blocks=2, flat=True).double()
    axes = math.sqrt(g.dim) * torch.eye(g.dim, dtype=torch.double)
    u = torch.cat([axes, -axes])
    total, psi, gap = static_regularizer(g, *g.encode_with_step(u))
    assert gap == 0 and abs(total) < 1e-14 and abs(psi) < 1e-14
    u[:, :2] = 0
    ratio = 0.001 / 1.001
    expected = 2 * (ratio - 1 - math.log(ratio)) / g.dim
    assert logdet_penalty(u).item() == pytest.approx(expected)


def test_clipping_and_collapse_are_finite():
    g = ProductGeometry(dim=8, blocks=2)
    for magnitude in (0.0, 100.0):
        u = torch.full((16, 8), magnitude, requires_grad=True)
        z, step = g.encode_with_step(u)
        if magnitude:
            assert step.norm() < u.norm()
        loss, psi, gap = static_regularizer(g, z, step)
        assert torch.isfinite(loss) and psi > 0 and gap < 1e-5
        for grad in torch.autograd.grad(loss, (u, g.raw)):
            assert torch.isfinite(grad).all()


def test_diagnostics_use_full_target_spectrum_without_changing_rng():
    g, u = sample()
    z, step = g.encode_with_step(u)
    state = torch.random.get_rng_state()
    metrics = validation_metrics(g, z, step, u.new_tensor(1), u.new_tensor(2), batch_size=8)
    assert torch.equal(state, torch.random.get_rng_state())
    assert 1 < metrics["val_effective_rank"] <= g.dim
    assert metrics["val_mse_over_copy"] == 0.5
    assert metrics["val_variance"] == pytest.approx(u.var(0, correction=0).mean().item())
    assert metrics["val_spread"] <= metrics["val_total_deformation"]
    assert len(metrics["val_block_defects"]) == g.blocks
    assert len(metrics["val_eigenvalues"]) == g.dim


def test_invalid_arguments():
    g, u = sample()
    z, step = g.encode_with_step(u)
    for bad in (0, -1, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            static_regularizer(g, z, step, weight=bad)
        with pytest.raises(ValueError):
            logdet_penalty(step, ridge=bad)
    with pytest.raises(ValueError):
        block_defects(g, z, step[:-1])
    with pytest.raises(ValueError):
        logdet_penalty(step[:1])
