import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from toy.pusht_physical import N_DIR, SIGMAS, archived_branches, branches, windows
from toy.pusht_physical_metrics import bootstrap_weights, compare, effects, errors


def test_full_windows_one_per_episode():
    episodes = np.repeat([10, 20, 30], 6)
    valid = np.delete(np.arange(18), 8)
    starts = windows(valid, episodes, 5, 42)
    assert sorted(starts) == [0, 12]


def test_pose_distance_wraps_at_pi():
    y = np.zeros((1, 1, 5))
    p = np.array([[[3., 4., 5., 12., np.radians(359)]]])
    metrics = errors(p, y)
    np.testing.assert_allclose(metrics["angle_deg"], 1)
    np.testing.assert_allclose(metrics["block_px"], 13)
    np.testing.assert_allclose(metrics["agent_px"], 5)


def test_effect_ignores_common_position_bias_and_zero_block_motion():
    true = np.zeros((2, 2, 5))
    true[:, 1, 0] = 20
    pred = true + np.array([10, -8, 5, 7, 0])
    v = effects(pred, true, [1], [0])
    np.testing.assert_allclose(v["effect_mse"], 0, atol=1e-12)
    np.testing.assert_allclose(v["cosine"], 1)
    assert np.isnan(v["block_cosine"]).all()
    other = effects(-true, true, [1], [0])
    np.testing.assert_allclose(other["cosine"], -1)
    np.testing.assert_allclose(other["effect_mse"], 4)


def test_paired_bootstrap_keeps_entire_episodes_together():
    a = np.array([[2., 5.], [1., 2.]])
    b = a + np.array([[0., 4.], [1., 3.]])
    result = compare({"x": a}, {"x": b}, bootstrap_weights(2, 32))["x"]
    np.testing.assert_allclose(result["ci95_delta"], [2., 2.])


def test_archived_actions_and_mismatched_initial_frame(tmp_path):
    data = SimpleNamespace(actions=torch.randn(10, 10), action_mean=torch.tensor([0.03, 0.007]),
                           action_std=torch.tensor([0.2, 0.21]))
    pools = {k: torch.randn(2, 16, 5, 10) for k in (1, 10, 30)}
    actions, groups = branches(data.actions.view(2, 5, 10), [pools, pools])
    raw = (actions.reshape(2, -1, 25, 2)*data.action_std + data.action_mean).numpy()
    info = dict(groups=groups, checkpoints={}, expert_rows=[], expert_episodes=[], sim_rows=[0, 5],
                sim_episodes=[1, 2], sigmas=SIGMAS, directions=N_DIR)
    (tmp_path/"metadata.json").write_text(json.dumps(info))
    first = np.zeros((2, 3, 64, 64), dtype=np.uint8)
    np.savez(tmp_path/"inputs.npz", actions=raw, initial=first)
    idx = torch.tensor([0, 5])
    replay, layout, archived = archived_branches(tmp_path, info, data, idx, first)
    assert groups == layout
    np.testing.assert_array_equal(archived, raw)
    torch.testing.assert_close(replay, actions)
    torch.testing.assert_close(replay[:, -40:], actions[:, -40:], atol=0, rtol=0)
    with pytest.raises(AssertionError):
        archived_branches(tmp_path, info, data, idx, first+1)
