"""Which part of planning loses on Push-T? Same trained model, same 50 tasks; one part of the planner changed at a time.

    python toy/pusht_planner.py --ckpt RUNS/pusht_s1/whiten.pt --prepared PREPARED --h5 pusht_expert_train.h5 \
        --out OUT --arms base samples linear mlp

base     the published planner (300 samples, 30 kept, 30 rounds, squared latent distance)
samples  1000 samples instead of 300
linear   distance between states read from the latent by a linear probe
mlp      the same with an MLP probe
realenv  the real environment in place of the predictor; the latent distance stays
ceiling  the real environment and the true state: the planner alone, no model (the checkpoint is not used)

The probes are fitted to true states of training episodes, and realenv/ceiling see the simulator: diagnosis only,
never a result of the method. State distances use the units of the success test (20 pixels, pi / 9).
"""

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import numpy as np
import torch

ENV, FRAME, SIM = "swm/PushT-v1", 64, None


def features(state):
    """(..., >= 5) agent xy, block xy, angle -> in units of the success test."""
    a = state[..., 4:5]
    return torch.cat([state[..., :4] / 20, torch.cat([a.cos(), a.sin()], -1) / (math.pi / 9)], -1)


# The real environment, in worker processes ------------------------------------------------------------------------

def start_worker():
    global SIM
    import cv2
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401  (registers the environment)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    SIM = gym.make(ENV, render_mode="rgb_array").unwrapped
    SIM.reset(seed=0)


def snapshot(env):
    a, b = env.agent, env.block
    return (*a.position, *a.velocity, *b.position, b.angle, *b.velocity, b.angular_velocity)


def simulate(snap, plans, want_frames):
    """Run raw action sequences (n, steps, 2) from one state; the last frame of each (uint8, 64 x 64) or last state."""
    import cv2
    from pymunk.vec2d import Vec2d
    env, out = SIM, []
    n_steps = int(1 / (env.dt * env.control_hz))
    for plan in plans:
        env._setup()  # a fresh space: no contacts left over from the previous candidate
        a, b = env.agent, env.block
        a.position, a.velocity = snap[0:2], snap[2:4]
        b.angle = snap[6]  # first: it turns the block about its centre of mass, which moves its position
        b.position, b.velocity, b.angular_velocity = snap[4:6], snap[7:9], snap[9]
        env.space.reindex_shapes_for_body(a)
        env.space.reindex_shapes_for_body(b)
        for dx, dy in plan.tolist():
            tx, ty = a.position.x + dx * env.action_scale, a.position.y + dy * env.action_scale
            for _ in range(n_steps):
                p, v = a.position, a.velocity
                a.velocity = Vec2d(v.x + (env.k_p * (tx - p.x) - env.k_v * v.x) * env.dt,
                                   v.y + (env.k_p * (ty - p.y) - env.k_v * v.y) * env.dt)
                env.space.step(env.dt)
        if want_frames:
            img = cv2.resize(env.render().astype(np.float32), (FRAME, FRAME), interpolation=cv2.INTER_LINEAR)
            out.append(np.rint(img).astype(np.uint8))
        else:
            out.append(np.array([*a.position, *b.position, b.angle % (2 * math.pi)], dtype=np.float32))
    return np.stack(out)


# Probes -----------------------------------------------------------------------------------------------------------

def fit_probes(model, prepared, h5, device, n=100_000, steps=4000):
    import h5py
    import hdf5plugin  # noqa: F401
    from small_wm.pusht import load_pusht
    data = load_pusht(prepared, device)
    with h5py.File(h5) as f:
        state = torch.tensor(f["state"][:][f["step_idx"][:] % 5 == 0], device=device).float()
    assert len(state) == len(data.frames)
    g = torch.Generator().manual_seed(0)
    pick = lambda rows, k: rows[torch.randperm(len(rows), generator=g)[:k].to(rows.device)]

    def encode(rows):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.cat([model.encode(data.frames[r].float().div(127.5).sub(1)) for r in rows.split(2048)]).float()

    tr, va = pick(data.train_rows, n), pick(data.val_rows, 10_000)
    X, Xv, Y, Yv = encode(tr), encode(va), features(state[tr]), features(state[va])
    del data
    m, s, my, sy = X.mean(0), X.std(0) + 1e-6, Y.mean(0), Y.std(0)
    X, Xv, T = (X - m) / s, (Xv - m) / s, (Y - my) / sy
    W = torch.linalg.lstsq(X.double(), T.double()).solution.float()
    torch.manual_seed(0)
    d = X.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(d, 512), torch.nn.GELU(), torch.nn.Linear(512, 512), torch.nn.GELU(),
                              torch.nn.Linear(512, 6)).to(device)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with torch.enable_grad():
        for _ in range(steps):
            i = torch.randint(len(X), (2048,), device=device)
            loss = (net(X[i]) - T[i]).pow(2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    net.requires_grad_(False)
    probes = {"linear": lambda z: ((z - m) / s) @ W * sy + my, "mlp": lambda z: net((z - m) / s) * sy + my}
    report = {}
    for name, f in (("linear", lambda x: x @ W), ("mlp", net)):
        P = f(Xv) * sy + my
        r2 = 1 - (P - Yv).pow(2).mean(0) / Yv.var(0)
        report[name] = dict(R2=dict(zip(("agent x", "agent y", "block x", "block y", "cos", "sin"), [round(v, 3) for v in r2.tolist()])),
                            agent_px=round(float((P - Yv)[:, :2].norm(dim=1).median()) * 20, 1),
                            block_px=round(float((P - Yv)[:, 2:4].norm(dim=1).median()) * 20, 1))
    return probes, report


# One evaluation ---------------------------------------------------------------------------------------------------

def evaluate(arm, model, view_class, ckpt, probes, h5, pool, num_tasks, device):
    from cleanjepa.planners import CEMSolver, MPCPolicy
    from cleanjepa.planners._common import rollout_costs
    from cleanjepa.worlds import SwmPlanningWorld
    from small_wm import evaluate_pusht as E

    offset = 25
    world = SwmPlanningWorld("pusht", h5, num_tasks, offset, E.BLOCK, E.BLOCK, E.RENDER, E.SEED)
    real = arm in ("realenv", "ceiling")
    mean, std = ckpt["action_mean"].to(device), ckpt["action_std"].to(device)
    log = dict(final_cost=[], frame_diff=[], state_error_px=[])
    envs = lambda: policy.adapter_env.envs

    def run(plans, want_frames):
        """Normalised plans (B, S, 5, 10) from the present state of each task being planned."""
        B, S = plans.shape[:2]
        raw = (plans.reshape(B, S, -1, world.action_dim) * std + mean).cpu().numpy()
        jobs = [(snapshot(envs()[i].unwrapped), raw[b, s:s + 10], want_frames)
                for b, i in enumerate(policy.need) for s in range(0, S, 10)]
        return torch.from_numpy(np.concatenate(pool.starmap(simulate, jobs, chunksize=1))).to(device)

    def encode_frames(frames):
        x = frames.permute(0, 3, 1, 2).float().div(127.5).sub(1)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ckpt["amp"]):
            return torch.cat([model.encode(c.contiguous(memory_format=torch.channels_last)) for c in x.split(4096)]).float()

    class View(view_class):
        def rollout(self, init_emb, action_seq):
            if not real:
                return super().rollout(init_emb, action_seq)
            B = len(policy.need)
            out = run(action_seq.reshape(B, -1, *action_seq.shape[1:]), arm == "realenv")
            return (encode_frames(out) if arm == "realenv" else features(out))[:, None]

        def goal_cost(self, pred, goal):
            if arm in probes:
                return (probes[arm](pred[:, :, -1]) - probes[arm](goal)).pow(2).sum(-1)
            if arm == "ceiling":
                g = torch.tensor(np.stack([np.asarray(envs()[i].unwrapped.goal_state)[:5] for i in policy.need]), device=device)
                return (pred[:, :, -1] - features(g.float())[:, None]).pow(2).sum(-1)
            return super().goal_cost(pred, goal)

    class Planner(CEMSolver):
        expected = {}

        def plan(self, init_pixels, goal_pixels, action_dim, past_actions=None):
            if real:  # is the simulated copy the environment? its frame now, and where the last plan should have ended
                now = np.stack([np.array(snapshot(envs()[i].unwrapped))[[0, 1, 4, 5]] for i in policy.need])
                log["state_error_px"] += [float(np.linalg.norm(now[k] - self.expected[i])) for k, i in enumerate(policy.need) if i in self.expected]
                if arm == "realenv":
                    from cleanjepa.accel import IMAGENET_MEAN as M, IMAGENET_STD as D
                    seen = init_pixels[:, -1] * torch.tensor(D, device=device).view(3, 1, 1) + torch.tensor(M, device=device).view(3, 1, 1)
                    jobs = [(snapshot(envs()[i].unwrapped), np.zeros((1, 0, 2)), True) for i in policy.need]
                    copy = torch.from_numpy(np.concatenate(pool.starmap(simulate, jobs))).to(device).permute(0, 3, 1, 2)
                    log["frame_diff"].append(float((seen * 255 - copy).abs().max()))
            best = super().plan(init_pixels, goal_pixels, action_dim, past_actions)
            z0, zg = self.model.encode_pixels(init_pixels), self.model.encode_pixels(goal_pixels)[:, -1:]
            cost = rollout_costs(self.model, z0, best.new_zeros(len(best), 0, action_dim), best[:, None], zg)
            log["final_cost"].append(round(float(cost.mean()), 4))
            if real:
                end = run(best[:, None], False).cpu().numpy()
                self.expected.update({i: end[k, :4] for k, i in enumerate(policy.need)})
            print(f"  {arm}: planned {len(best)} tasks, final cost {log['final_cost'][-1]}", flush=True)
            return best

    class Policy(MPCPolicy):
        adapter_env = need = None

        def act(self, frames, active):
            on = active.to(self.device, torch.bool)
            self.need = (on if self.frames is None else on & (self.used == self.filled)).nonzero().squeeze(1).tolist()
            return super().act(frames, active)

    import cleanjepa.worlds.swm as W
    if not hasattr(W.SwmPolicyAdapter, "plain_set_env"):
        W.SwmPolicyAdapter.plain_set_env = W.SwmPolicyAdapter.set_env

    def set_env(self, env):
        self.policy.adapter_env = env
        self.plain_set_env(env)
    W.SwmPolicyAdapter.set_env = set_env

    torch.manual_seed(E.SEED)
    planner = Planner(View(model, ckpt["amp"]), horizon=E.HORIZON, num_samples=1000 if arm == "samples" else E.SAMPLES,
                      topk=E.TOPK, n_steps=E.ROUNDS)
    policy = Policy(planner, ckpt["action_mean"], ckpt["action_std"], E.FRAME, device, history_size=1,
                    action_block=world.action_block, receding_horizon=world.receding_horizon,
                    rest_action=world.rest_action, goal_steps=world.goal_steps)
    ok = world.rollout(policy, 2 * offset)["success"].tolist()
    err = log.pop("state_error_px")
    return dict(arm=arm, success_rate=sum(ok) / len(ok), episode_successes=ok, **log,
                state_error_px=dict(n=len(err), median=float(np.median(err)), max=max(err)) if err else None)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prepared", required=True)
    p.add_argument("--h5", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--arms", nargs="+", required=True, choices=["base", "samples", "linear", "mlp", "realenv", "ceiling"])
    p.add_argument("--num-tasks", type=int, default=50)
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()

    from grid9 import NanoMixedWM
    from grid9 import PlannerView as MixedView
    from small_wm.evaluate import PlannerView
    from small_wm.model import SmallWorldModel
    device = torch.device("cuda")
    ckpt = torch.load(a.ckpt, map_location=device, weights_only=False)
    args, mixed = ckpt["args"], "basis" in ckpt["model"]
    model = (NanoMixedWM if mixed else SmallWorldModel)(args["latent"], args["enc_hidden"], args["pred_hidden"], action_dim=args["action_dim"])
    model = model.to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(ckpt["model"])
    model.eval().requires_grad_(False)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    probes = {}
    if {"linear", "mlp"} & set(a.arms):
        probes, report = fit_probes(model, a.prepared, a.h5, device)
        (out / "probes.json").write_text(json.dumps(report, indent=1))
        print(json.dumps(report), flush=True)
    pool = mp.get_context("spawn").Pool(a.workers, start_worker) if {"realenv", "ceiling"} & set(a.arms) else None
    for arm in a.arms:
        r = evaluate(arm, model, MixedView if mixed else PlannerView, ckpt, probes, a.h5, pool, a.num_tasks, device)
        (out / f"{arm}.json").write_text(json.dumps(r))
        print(json.dumps({k: v for k, v in r.items() if k != "episode_successes"}), flush=True)
    if pool:
        pool.terminate()


if __name__ == "__main__":
    main()
