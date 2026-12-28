import pytest
import torch

from toy.general_product import FactorGeometry, GoalMetric, SharedDynamics, make_geometry
from toy.general_planning import alternatives, image_ids, pair_loss


@pytest.mark.parametrize('blocks', [1, 2, 4, 8, 16])
def test_latent_width_capacity_and_rollout_gradients(blocks):
    torch.manual_seed(3)
    geometry = FactorGeometry(32, blocks)
    predictor = SharedDynamics()
    assert sum(p.numel() for p in predictor.parameters()) == 83313
    start = geometry.encode(torch.randn(6, 32))
    actions = torch.randn(8, 6, 2, requires_grad=True)
    z = start
    for action in actions:
        velocity, gate = predictor(z, action, geometry, return_gate=True)
        assert gate.shape == (6, blocks) and gate.min() >= 0 and gate.max() <= 1
        z = geometry.advance(z, velocity)
    assert z.shape == (6, 32)
    errors = geometry.distances(z, start)
    torch.testing.assert_close(errors.sum(-1), geometry.distance2(z, start))
    errors.mean().backward()
    for param in [geometry.raw, actions, *predictor.parameters()]:
        assert param.grad is not None and param.grad.isfinite().all()
    assert actions.grad[0].abs().sum() > 0


def test_shared_state_dict_multiple_factorizations():
    torch.manual_seed(4)
    model = SharedDynamics()
    x, action = torch.randn(4, 32), torch.randn(4, 2)
    for k in [1, 16, 8, 4, 2]:
        geometry = FactorGeometry(32, k)
        torch.testing.assert_close(geometry.lift(geometry._blocks(x)).sum(1), x)
        z = geometry.encode(x)
        velocity = model(z, action, geometry)
        torch.testing.assert_close(velocity[0], model(z[:1], action[:1], geometry)[0])
    with pytest.raises(ValueError):
        FactorGeometry(32, 32)


@pytest.mark.parametrize('blocks', [1, 2, 4, 8, 16])
def test_planner_query_is_independent_of_candidate_order_and_count(blocks):
    torch.manual_seed(5)
    g = FactorGeometry(32, blocks)
    m = GoalMetric(32, blocks)
    x, goal = g.encode(torch.randn(2, 3, 32))
    y = g.encode(torch.randn(3, 9, 32))
    cost = m(x, goal, y, g)
    weights = m.weights(m.features(x, goal, g))
    torch.testing.assert_close(weights.sum(-1), torch.ones(3))
    torch.testing.assert_close(m(x, goal, y[:, [3, 0, 8]], g), cost[:, [3, 0, 8]])
    if blocks == 1:
        torch.testing.assert_close(cost, g.distance2(y, goal[:, None]), rtol=0, atol=0)
    else:
        assert not torch.equal(weights, m.weights(m.features(x, goal.flip(0), g)))
        cost.mean().backward()
        assert m.score[0].weight.grad.abs().sum() > 0


def test_train_pairs_same_start_and_mask_all_identical_endpoints():
    frames = torch.tensor([[1, 2], [8, 2], [1, 2], [8, 2], [3, 3]], dtype=torch.uint8)
    source = image_ids(frames, torch.arange(5))
    target = torch.tensor([3, 1, 9, 1, 2])
    ids, valid = alternatives(source, target, torch.Generator().manual_seed(42))
    assert (source[ids] == source[:, None]).all()
    assert torch.equal(valid, target[ids] != target[:, None])
    assert valid[0].any() and not valid[[1, 3, 4]].any()
    weights = torch.full((5, 2), .5)
    margins = torch.ones(5, 16, 2)
    assert pair_loss(weights, margins, valid) < pair_loss(weights, -margins, valid)
    assert pair_loss(weights, margins, torch.zeros_like(valid)) == 0


@pytest.mark.parametrize('widths', [(8, 8, 16), (2, 30), (11, 11, 10)])
def test_padded_manifold_agrees_with_independent_factors(widths):
    from toy.curvature import exp0, exp_at
    from toy.static_spread import static_regularizer

    torch.manual_seed(19)
    g = make_geometry(32, len(widths), None if widths == (11, 11, 10) else widths)
    assert g.widths == widths
    model = SharedDynamics()
    m = GoalMetric(32, len(widths))
    u = torch.randn(12, 32, requires_grad=True)
    z, step = g.encode_with_step(u)
    torch.testing.assert_close(z, torch.cat([exp0(x, k) for x, k in zip(u.split(widths, -1), g.curvature)], -1))
    v = model(z, torch.randn(12, 2), g)
    pred = g.advance(z, v)
    reference = [exp_at(x, d, k) for x, d, k in zip(z.split(widths, -1), v.split(widths, -1), g.curvature)]
    torch.testing.assert_close(pred, torch.cat(reference, -1))
    penalty, _, _ = static_regularizer(g, z, step)
    (penalty + m(z, z.flip(0), pred[:, None], g).mean()).backward()
    assert g.raw.grad.isfinite().all() and u.grad.isfinite().all()
    assert model.field[0].weight.grad.abs().sum() > 0
