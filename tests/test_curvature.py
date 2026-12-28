import pytest
import torch

from toy.curvature import ProductGeometry, block_dist2, exp0, exp_at


def samples():
    g = torch.Generator().manual_seed(45)
    x, y = torch.randn(2, 11, 3, 8, generator=g, dtype=torch.float64)
    k = torch.tensor([[-0.08], [0.], [0.08]], dtype=torch.float64)
    return x, y, k


def test_exp_distance_and_inverse():
    u, v, k = samples()
    x = exp0(u, k)
    y = exp_at(x, v, k)
    torch.testing.assert_close(exp_at(x, -u, k), torch.zeros_like(x))
    torch.testing.assert_close(block_dist2(x, y, k), v.square().sum(-1))
    torch.testing.assert_close(block_dist2(x, y, k), block_dist2(y, x, k))
    torch.testing.assert_close(block_dist2(torch.zeros_like(x), x, k), u.square().sum(-1))


def test_geodesic_against_ambient_law_of_cosines():
    u, v, k = samples()
    actual = block_dist2(exp0(u, k), exp0(v, k), k)
    direction = torch.nn.functional.cosine_similarity(u, v, dim=-1)
    a = u.norm(dim=-1) * 0.08**0.5
    b = v.norm(dim=-1) * 0.08**0.5
    hyper = torch.acosh(a.cosh()*b.cosh() - direction*a.sinh()*b.sinh()).square() / 0.08
    sphere = torch.acos(a.cos()*b.cos() + direction*a.sin()*b.sin()).square() / 0.08
    torch.testing.assert_close(actual[:, 0], hyper[:, 0])
    torch.testing.assert_close(actual[:, 2], sphere[:, 2])


def test_flat_product_is_residual_predictor():
    g = ProductGeometry(flat=True)
    assert not g.raw.requires_grad
    x, v = torch.randn(2, 9, 64)
    torch.testing.assert_close(g.encode(x), x)
    torch.testing.assert_close(g.advance(x, v), x + v)
    torch.testing.assert_close(g.distance2(x, v), (x-v).square().sum(-1))


def test_gradients_across_zero_curvature():
    x, y, k = samples()
    inputs = [a.requires_grad_() for a in (x[:1], y[:1], k)]
    def loss(u, v, curvature):
        p = exp_at(exp0(u, curvature), v, curvature)
        return block_dist2(p, exp0(v, curvature), curvature)
    assert torch.autograd.gradcheck(loss, inputs)
    assert torch.autograd.grad(loss(*inputs).sum(), k)[0].abs().min() > 1e-6


def test_product_including_zero_and_extreme_steps_is_finite():
    geometry = ProductGeometry()
    x = torch.zeros(4, 64, requires_grad=True)
    v = torch.full_like(x, 100.0, requires_grad=True)
    z = geometry.encode(x)
    for _ in range(3):
        z = geometry.advance(z, v)
    loss = geometry.distance2(z, x).mean() + geometry.distance2(x, x).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in (x, v, geometry.raw))


def test_invalid_factor_dimensions():
    with pytest.raises(ValueError):
        ProductGeometry(dim=63)
    with pytest.raises(ValueError):
        ProductGeometry(dim=8, blocks=8)


def test_balanced_matches_initial_curvatures_and_can_change_sign():
    g = ProductGeometry(balanced=True)
    torch.testing.assert_close(g.curvature, ProductGeometry().curvature)
    with torch.no_grad():
        g.raw[0] = 8
    assert g.curvature[0] > 0 and g.curvature.min() < 0
    assert abs(g.curvature.sum().item()) < 1e-7
    assert g.curvature.abs().max() < g.bound
