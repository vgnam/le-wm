from types import SimpleNamespace

import numpy as np
import pytest
import torch

from toy.pusht_mahalanobis import calibration_starts, residual_moment, whitening_factor


def test_calibration_excludes_crossings_missing_train_rows_and_eval():
    episodes = np.repeat([10, 11, 12, 13], 7)
    train = np.delete(np.arange(len(episodes)), 10)
    # Two possible windows per episode. Episode 11 has a missing middle
    # transition and episode 12 is used by the planner.
    starts = calibration_starts(train, episodes, [12], count=4)
    assert sorted(starts) == [0, 1, 21, 22]
    with pytest.raises(ValueError):
        calibration_starts(train, episodes, [12], count=5)


def test_terminal_residual_includes_bias_and_all_five_actions():
    frames = torch.arange(9, dtype=torch.uint8).view(9, 1, 1, 1)
    actions = torch.arange(9, dtype=torch.float32).view(9, 1)
    data = SimpleNamespace(frames=frames, actions=actions)
    view = SimpleNamespace(amp=False, model=SimpleNamespace(encode=lambda x: x.flatten(1)),
                           rollout=lambda z, a: z + a.cumsum(1))
    moment = residual_moment(view, data, np.array([0, 2]))
    residuals = torch.tensor([10, 20], dtype=torch.float64) - 5 / 127.5
    torch.testing.assert_close(moment.squeeze(), residuals.square().mean())


@pytest.mark.parametrize("ratio", [0.01, 0.1, 1.0])
def test_mahalanobis_matches_solve_for_singular_moment(ratio):
    g = torch.Generator().manual_seed(17)
    e = torch.randn(3, 7, generator=g, dtype=torch.float64)
    moment = e.T @ e / len(e)
    delta = torch.randn(5, 32, 7, generator=g, dtype=torch.float64)
    factor = whitening_factor(moment, ratio)
    regularized = moment + ratio * moment.diagonal().mean() * torch.eye(7, dtype=moment.dtype)
    solution = torch.linalg.solve(regularized, delta.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close((delta @ factor).square().sum(-1), (delta * solution).sum(-1))
