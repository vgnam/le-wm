import pytest
import torch

from toy.curvature import ProductGeometry
from toy.relative_prediction import covariance_penalty, relative_losses, relative_prediction


@pytest.mark.parametrize("balanced", [True, False])
def test_fixed_and_copy_predictors_cannot_beat_one(balanced):
    g = ProductGeometry(dim=12, blocks=3, balanced=balanced).double()
    generator = torch.Generator().manual_seed(802)
    current, target = g.encode(torch.randn(2, 19, 12, generator=generator, dtype=torch.double))
    for prediction in (current, current[:1].expand_as(current), torch.zeros_like(current)):
        ratio, error, copy, floor = relative_prediction(g, current, prediction, target)
        assert ratio >= 1
        assert error >= torch.minimum(copy, floor)
    zero = torch.zeros_like(current)
    encoded = torch.cat([zero, zero])
    ratio, cov = relative_losses(g, encoded, zero, encoded)
    assert ratio.item() == 1 and cov.item() == 1


def test_discrete_full_rank_codes_and_nontrivial_dynamics():
    # Uniform on signed coordinate axes. These data have no Gaussian density.
    dim = 6
    g = ProductGeometry(dim=dim, blocks=3).double()
    axes = torch.eye(dim, dtype=torch.double) * dim**0.5
    u = torch.cat((axes, -axes))
    z, steps = g.encode_with_step(torch.cat((u, -u)))
    current, target = z.chunk(2)
    prediction = g.advance(current, -2 * u)
    torch.testing.assert_close(prediction, target)
    ratio, cov = relative_losses(g, z, prediction, steps)
    assert cov < 1e-28 and ratio < 1e-5
    # Dropping two coordinates gives exactly the rank lower bound.
    u[:, :2] = 0
    assert covariance_penalty(u).item() == pytest.approx(2 / dim)


def test_step_matches_encoder_and_clips_before_covariance():
    g = ProductGeometry(dim=6, blocks=3).double()
    u = torch.full((8, 6), 100., dtype=torch.double)
    z, step = g.encode_with_step(u)
    torch.testing.assert_close(z, g.encode(u))
    torch.testing.assert_close(g.encode(step), z)
    assert (step[:, :2] < u[:, :2]).all() and (step[:, 4:] < u[:, 4:]).all()
    torch.testing.assert_close(step[:, 2:4], u[:, 2:4])


def test_end_to_end_gradient_and_relative_bound():
    g = ProductGeometry(dim=6, blocks=3).double()
    rng = torch.Generator().manual_seed(3)
    u = torch.randn(16, 6, generator=rng, dtype=torch.double, requires_grad=True)
    v = torch.randn(8, 6, generator=rng, dtype=torch.double, requires_grad=True)
    z, steps = g.encode_with_step(u)
    x, y = z.chunk(2)
    pred = g.advance(x, v)
    ratio, cov = relative_losses(g, z, pred, steps)
    grads = torch.autograd.grad(ratio + cov, (u, v, g.raw))
    assert all(torch.isfinite(a).all() and a.abs().min() > 0 for a in grads)
    ratio, error, copy, floor = relative_prediction(g, x, y * 0.9, y)
    assert ratio < 1
    assert error <= ratio / (2 - ratio) * torch.minimum(copy, floor)


def test_reject_uninformative_batches():
    g = ProductGeometry(dim=2, blocks=1)
    single = torch.zeros(1, 2)
    with pytest.raises(ValueError):
        relative_prediction(g, single, single, single)
    with pytest.raises(ValueError):
        covariance_penalty(single)
