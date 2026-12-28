"""Replay first-plan Push-T candidates in the simulator, independently of ABCD.

Run from GX10's nano directory with the ABCD sources on PYTHONPATH:
python /path/to/toy/pusht_cem_diagnostic.py --summary abcd.XXXXXXXX/summary.json --out new.json
"""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch

from toy.pusht_abcd import MODELS, fit_local, load_model, reference_rows, view_for

H5 = "pusht_data/pusht_expert_train.h5"
PREPARED = Path("pusht_data/pusht64")
SAMPLES = 32


def init_worker():
    import cv2
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401
    global sim
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    sim = gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped
    sim.reset(seed=0)


def replay(reset_states, goal, plans):
    """Open-loop endpoints at steps 5 and 25, even if an intermediate state succeeds."""
    import cv2
    frames, states = [], []
    sim._set_goal_state(goal)
    for i, plan in enumerate(plans):
        sim._setup()
        # reset() already advanced Pymunk twice before the dataset state was set.
        # Preserve those contacts and residual block velocities for this task.
        for state in reset_states:
            sim._set_state(state)
        if i == 0:
            first = sim.render()
        for step, action in enumerate(plan, 1):
            obs = sim.step(action)[0]
            if step in (5, 25):
                frames.append(cv2.resize(sim.render().astype(np.float32), (64, 64)))
        states.append(obs["state"])
    return first, np.stack(frames), np.stack(states)


def capture(view, ckpt, tasks):
    """Observe the original solver without changing its draws, cost, or updates."""
    from cleanjepa.planners import CEMSolver, MPCPolicy, cem
    from cleanjepa.worlds import SwmPlanningWorld
    from cleanjepa.worlds.swm import SwmPolicyAdapter
    from stable_worldmodel.envs.pusht.env import PushT

    world = SwmPlanningWorld("pusht", H5, 50, 25, 5, 5, 224, 42)
    assert world.protocol["tasks"] == tasks
    record = {}
    score = cem.rollout_costs
    set_env = SwmPolicyAdapter.set_env
    set_state = PushT._set_state
    history = {}

    def remember(env, state):
        history.setdefault(id(env), []).append(np.array(state, copy=True))
        set_state(env, state)

    def attach(adapter, env):
        record["env"] = env
        set_env(adapter, env)

    def observe(model, init, past, candidates, goal, *args):
        record["round"] += 1
        k = record["round"]
        if k in (1, 10, 30):
            record[k] = candidates[:, :SAMPLES].clone()
        return score(model, init, past, candidates, goal, *args)

    class Planner(CEMSolver):
        def plan(self, init_pixels, goal_pixels, action_dim, **kw):
            if "plan" in record:
                return super().plan(init_pixels, goal_pixels, action_dim, **kw)
            record.update(init=init_pixels, goal=goal_pixels, round=0)
            with patch.object(cem, "rollout_costs", observe):
                record["plan"] = super().plan(init_pixels, goal_pixels, action_dim, **kw)
            return record["plan"]

    class Policy(MPCPolicy):
        step = 0

        def act(self, frames, active):
            if self.step == 0:
                record["first"] = frames.numpy().copy()
                live = [env.unwrapped for env in record["env"].envs]
                record["reset_states"] = [history[id(env)][-3:] for env in live]
                record["render"] = np.stack([env.render() for env in live])
            if self.step == 25:
                record["active"] = active.numpy().copy()
                record["actual"] = np.stack([env.unwrapped._get_obs() for env in record["env"].envs])
            self.step += 1
            return super().act(frames, active)

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    planner = Planner(view, horizon=5, num_samples=300, topk=30, n_steps=30)
    policy = Policy(planner, ckpt["action_mean"], ckpt["action_std"], 64, "cuda", history_size=1,
                    action_block=5, receding_horizon=5, rest_action=world.rest_action, goal_steps=5)
    with patch.object(SwmPolicyAdapter, "set_env", attach), patch.object(PushT, "_set_state", remember):
        world.rollout(policy, 50)
    del record["env"]
    assert record["round"] == 30 and len(record["init"]) == 50
    return record


def ranking(cost, target):
    """Average within-task Spearman rho, including midranks and skipping constant rows."""
    from scipy.stats import rankdata
    def centered(x):
        r = rankdata(x, axis=1)
        return r - r.mean(1, keepdims=True)
    a, b = centered(cost), centered(target)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    keep = denom > 0
    rho = (a * b).sum(1)[keep] / denom[keep]
    return dict(rho=float(rho.mean()) if len(rho) else None, valid=int(keep.sum()))


def measure(raw, corrected, local, z0, zg, actions, targets, states, goals, scale):
    b, n = actions.shape[:2]
    x, u = z0.repeat_interleave(n, 0), actions.flatten(0, 1)
    p = raw.rollout(x, u)[:, [1, 5]]
    q = corrected.rollout(x, u)[:, [1, 5]]
    y = targets.reshape(b * n, 2, -1)
    # For each baseline prediction, use the same fitted plane for both terms.
    i = torch.cdist(p.flatten(0, 1), local.anchors).argmin(-1)
    def normal(v):
        return torch.bmm(local.normal[i], v.flatten(0, 1).unsqueeze(-1)).reshape_as(v)
    def energy(v):
        return v.square().sum(-1) / scale
    error = energy(p - y)
    removed = energy(normal(p - y))
    bias = energy(normal(y - local.center[i].reshape_as(y)))
    once = energy(local(p) - y)
    torch.testing.assert_close(error - once, removed - bias, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(once[:, 0], energy(q - y)[:, 0], atol=2e-5, rtol=1e-4)
    result = {key: v.mean(0).tolist() for key, v in dict(
        raw=error, recursive=energy(q - y), project_once=once, normal_error=removed,
        plane_error=bias, improved_once=(once < error).float()).items()}
    task_delta = (energy(q - y) - error).reshape(b, n, 2).mean(1)
    result["tasks_improved_recursive"] = (task_delta < 0).sum(0).tolist()
    if n > 1:
        def cost(z):
            return (z[:, -1].reshape(b, n, -1) - zg).square().sum(-1).cpu().numpy()
        latent = cost(y)
        diff = states[:, :, :5] - goals[:, None, :5]
        angle = np.arctan2(np.sin(diff[..., 4]), np.cos(diff[..., 4]))
        state = (diff[..., :4] ** 2).sum(-1) / 400 + (angle / (np.pi / 9)) ** 2
        result["ranking"] = {name: dict(latent=ranking(cost(z), latent), state=ranking(cost(z), state))
                             for name, z in (("raw", p), ("recursive", q))}
    return result


@torch.no_grad()
def run(summary, out, workers):
    import h5py
    import hdf5plugin  # noqa: F401
    from cleanjepa.accel import gpu_normalize_pixels
    from small_wm.pusht import load_pusht
    tasks = json.loads(summary.read_text())["tasks"]
    starts = np.array(tasks["rows"])
    with h5py.File(H5) as f:
        initial, goals = f["state"][starts], f["state"][starts + 25]
        expert = np.stack([f["action"][r:r+25] for r in starts])
    assert np.isfinite(expert).all()
    data = load_pusht(str(PREPARED), torch.device("cuda"))
    episodes = np.load(PREPARED / "episode.npy")
    rows = reference_rows(data, episodes, tasks["episodes"])
    assert not np.isin(episodes[rows], tasks["episodes"]).any()
    report = dict(tasks=tasks, candidates=SAMPLES, horizons=[1, 5], models={})
    with mp.get_context("spawn").Pool(workers, init_worker) as pool:
        for arm in MODELS:
            model, ck = load_model(MODELS[arm], arm == "C", torch.device("cuda"))
            assert ck["args"]["seed"] == 1
            local = fit_local(model, ck["amp"], data, rows)
            raw, corrected = [view_for(model, ck["amp"], x) for x in (None, local)]
            a, b = [capture(view, ck, tasks) for view in (raw, corrected)]
            for record in (a, b):
                np.testing.assert_array_equal(np.stack([x[-1] for x in record["reset_states"]]), initial)
            for key in ("init", "goal", 1):
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            mean, std = ck["action_mean"], ck["action_std"]
            z0, zg = raw.encode_pixels(a["init"]), raw.encode_pixels(a["goal"])
            scale = z0[:, 0].var(0).sum()
            groups = dict(expert=((torch.as_tensor(expert, device="cuda").float() - mean) / std).view(50, 1, 5, 10),
                          plan_raw=a["plan"][:, None], plan_pca=b["plan"][:, None],
                          round1=a[1], raw10=a[10], pca10=b[10], raw30=a[30], pca30=b[30])
            result = dict(scale=float(scale), mean_rank=float(local.rank.float().mean()), groups={})
            report["models"][arm] = result
            for name, candidates in groups.items():
                print(arm, name, flush=True)
                n = candidates.size(1)
                plans = (candidates.reshape(50, n, 25, 2) * std + mean).cpu().numpy()
                source = b if name in ("plan_pca", "pca10", "pca30") else a
                sims = pool.starmap(replay, zip(source["reset_states"], goals, plans), chunksize=1)
                first, frames, states = map(np.stack, zip(*sims))
                if name in ("plan_raw", "plan_pca"):
                    active = source["active"]
                    err = np.linalg.norm((states[:, 0, :4] - source["actual"][:, :4])[active], axis=1)
                    diff = np.abs(first.astype(int) - source["render"])
                    dataset_diff = np.abs(source["render"].astype(int) - source["first"].transpose(0, 2, 3, 1))
                    result[name + "_replay"] = dict(n=len(err), median_px=float(np.median(err)), max_px=float(err.max()),
                                                    max_render_diff=int(diff.max()), dataset_render_mae=float(dataset_diff.mean()))
                pixels = torch.from_numpy(frames).flatten(0, 1).permute(0, 3, 1, 2).cuda() / 255
                y = torch.cat([raw.encode_pixels(gpu_normalize_pixels(chunk[:, None])) for chunk in pixels.split(512)])
                metrics = measure(raw, corrected, local, z0, zg, candidates, y, states, goals, scale)
                result["groups"][name] = metrics
                out.write_text(json.dumps(report, indent=2, allow_nan=False))
            print(arm, {k:v for k,v in result.items() if k != "groups"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output file")
    run(args.summary, args.out, args.workers)
