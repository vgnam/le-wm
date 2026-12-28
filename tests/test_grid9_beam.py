from itertools import product
from types import SimpleNamespace

import pytest
import torch

from toy.curvature import ProductGeometry
from toy.grid9_beam import GridBeam, GridCategorical, distances, reliability


MOVES = torch.tensor([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])


class View:
    def __init__(self):
        self.model = SimpleNamespace(geometry=ProductGeometry(4, blocks=2))
        self.calls = 0

    def predict(self, z, action):
        self.calls += len(action)
        return z + torch.cat([action, action.flip(-1)], dim=-1)

    def rollout(self, z, actions):
        frames = [z]
        for a in actions.split(1, dim=1):
            z = self.predict(z, a)
            frames.append(z)
        return torch.cat(frames, 1)


def make(**kw):
    return GridBeam(View(), MOVES, torch.zeros(2), torch.ones(2), **kw)


def test_beam_matches_exhaustive_cost_per_first_move():
    planner = make(horizon=3, width=5)
    z = torch.zeros(2, 4)
    g = torch.tensor([[2., 1., 0., 2.], [1., -1., -2., 2.]])
    w = torch.tensor([[1., 0.5], [0.2, 1.]])
    score, first = planner.search(z, g, w)
    assert planner.view.calls == 2 * planner.expansions == 2 * (5 + 25 + 125)
    assert make().expansions == 5780
    seq = torch.tensor(list(product(range(5), repeat=3)))
    pos = MOVES[seq].float().sum(1)
    end = torch.cat([pos, pos.flip(-1)], dim=1)
    reference = (distances(planner.geometry, end, g[:, None]) * w[:, None]).sum(-1)
    torch.testing.assert_close(score, reference.reshape(2, 5, 25).amin(-1))
    torch.testing.assert_close(first[1, :, :2], MOVES.float())


def test_normalized_actions_and_geometry():
    p = GridBeam(View(), MOVES, torch.tensor([0.1, -0.1]), torch.tensor([0.5, 0.2]))
    torch.testing.assert_close(p.actions * torch.tensor([0.5, 0.2]) + torch.tensor([0.1, -0.1]),
                               MOVES.float())
    a, b = torch.randn(2, 10, 4), torch.randn(2, 1, 4)
    torch.testing.assert_close(distances(p.geometry, a, b).sum(-1), p.geometry.distance2(a, b))


def test_active_episode_indices_feedback_and_reset():
    p = make(horizon=1)
    p.reset(3)
    z = torch.zeros(3, 4)
    goal = torch.tensor([[1., 0., 0., 1.]]).repeat(3, 1)
    assert p.choose(torch.arange(3), z, goal).tolist() == [2, 2, 2]
    assert not p.error.any()
    # Row 2 failed to move, row 1 saw a partial prediction, row 0 finished.
    z[1, 0] = 1.
    rows = torch.tensor([2, 1])
    move = p.choose(rows, z[rows], goal[rows])
    assert move[0] != 2
    assert not p.error[0].any()
    assert p.error[1, 0] == 0 and p.error[1, 1] > 0
    assert (p.error[2] > 0).all()
    w = reliability(p.motion, p.error)
    assert w[1, 0] > w[1, 1]
    torch.testing.assert_close(w.mean(1), torch.ones(3))
    p.reset(3)
    assert not p.history and not p.seen.any() and not p.error.any()
    assert p.choose(rows[:1], z[2:], goal[2:]).item() == 2


def test_repeated_state_explores_all_actions_before_retry():
    p = make(horizon=1, adaptive=False)
    p.reset(1)
    z = torch.zeros(1, 4)
    moves = [p.choose(torch.tensor([0]), z, z).item() for _ in range(6)]
    assert set(moves[:5]) == set(range(5)) and moves[0] == moves[5] == 0


def test_invalid_configuration_and_bad_scores():
    with pytest.raises(ValueError):
        make(width=0)
    p = make(horizon=1)
    p.reset(1)
    with pytest.raises(FloatingPointError):
        p.choose(torch.tensor([0]), torch.zeros(1, 4), torch.full((1, 4), float("nan")))


def test_categorical_feedback_matches_execution_and_budget():
    torch.manual_seed(4)
    p = GridCategorical(View(), MOVES, torch.zeros(2), torch.ones(2), horizon=1)
    p.reset(2)
    z = torch.zeros(2, 4)
    goal = torch.tensor([[1., 0., 0., 1.], [0., -1., -1., 0.]])
    rows = torch.arange(2)
    assert p.choose(rows, z, goal).tolist() == [2, 3]
    assert p.view.calls == 2 * p.expansions == 2000
    torch.testing.assert_close(p.predicted, goal)
    seen = [p.choose(rows, z, goal) for _ in range(4)]
    for index, best in enumerate((2, 3)):
        assert set(torch.stack(seen)[:, index].tolist()) == set(range(5)) - {best}
