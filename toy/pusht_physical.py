"""Collect paired Push-T rollouts and decoded states on GX10.

Run in nano/ with le-wm, nanoJEPA and CleanJepa on PYTHONPATH.
python /path/to/toy/pusht_physical.py --out NEW_DIR
"""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch import nn

from toy.pusht_abcd import MODELS, load_model, view_for

PREPARED = Path("pusht_data/pusht64")
H5 = "pusht_data/pusht_expert_train.h5"
HORIZONS = [1, 2, 5, 10, 20]
SIGMAS = [0.01, 0.03, 0.1, 0.3, 1.0]
N_DIR = 8


def windows(valid, ep, h, seed):
    """One uniformly sampled full window per eligible held-out episode."""
    keep = np.zeros(len(ep), dtype=bool)
    keep[valid] = True
    starts = valid[valid + h < len(ep)]
    for i in range(h):
        starts = starts[keep[starts+i] & (ep[starts] == ep[starts+i+1])]
    rng = np.random.default_rng(seed)
    starts = rng.permutation(starts)
    _, indices = np.unique(ep[starts], return_index=True)
    return rng.permutation(starts[indices])


def init_sim():
    import cv2
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401
    global env
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    env = gym.make("swm/PushT-v1", render_mode="rgb_array").unwrapped
    env.reset(seed=0)


def reset_sim(start):
    env._setup()
    env._set_state(start)
    env._set_goal_state(start)


def pixels():
    import cv2
    return cv2.resize(env.render().astype(np.float32), (64, 64)).round().astype(np.uint8).transpose(2, 0, 1)


def initial(start):
    reset_sim(start)
    return pixels(), env._get_obs()


def simulate(start, frame, plans):
    """All branches share the same physical reset, including the expert control."""
    states, images, contacts = [], [], []
    for plan in plans:
        reset_sim(start)
        if not np.array_equal(pixels(), frame):
            raise RuntimeError("Mismatched simulator start")
        count = 0
        for action in plan:
            obs, _, _, _, info = env.step(action)
            count += info["n_contacts"] > 0
        states.append(obs["state"][:5])
        images.append(pixels())
        contacts.append(count)
    return np.stack(states), np.stack(images), np.array(contacts)


def encode(view, frames):
    def batch(x):
        x = x.to("cuda").float().div_(127.5).sub_(1).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=view.amp):
            return view.model.encode(x).float()
    return torch.cat([batch(x) for x in frames.split(1024)])


def fit_probes(z, states):
    """Fit on actual encoded train frames only. The target angle uses a unit circle."""
    angle = states[:, 4:5]
    y = torch.cat([states[:, :4], angle.cos(), angle.sin()], -1)
    mu, sd = z.mean(0), z.std(0).clamp_min(1e-6)
    center, scale = y.mean(0), y.std(0)
    x, target = (z - mu) / sd, (y - center) / scale
    w = torch.linalg.lstsq(x.double(), target.double()).solution.float()
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU(), nn.Linear(512, 6)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 4000)
    with torch.enable_grad():
        for _ in range(4000):
            idx = torch.randint(len(x), (2048,), device=x.device)
            loss = (net(x[idx]) - target[idx]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            schedule.step()
    net.eval().requires_grad_(False)

    def decode(emb):
        x = (emb - mu) / sd
        estimates = []
        for p in (net(x), x @ w):
            y = p * scale + center
            estimates.append(torch.cat([y[..., :4], torch.atan2(y[..., 5:6], y[..., 4:5])], -1))
        return torch.stack(estimates).cpu().numpy()
    return decode


def cem_samples(view, start, goal):
    """Sample first-plan candidates before elite selection, using CleanJepa unchanged."""
    from cleanjepa.accel import gpu_normalize_pixels
    from cleanjepa.planners import cem
    planner = cem.CEMSolver(view, horizon=5, num_samples=300, topk=30, n_steps=30)
    original = cem.rollout_costs
    groups = {1: [], 10: [], 30: []}

    def tap(model, init, past, candidates, *args):
        nonlocal step
        step += 1
        if step in groups:
            groups[step].append(candidates[:, :16].clone())
        return original(model, init, past, candidates, *args)

    torch.manual_seed(42)
    with patch.object(cem, "rollout_costs", tap):
        for x, g in zip(start.split(32), goal.split(32)):
            step = 0
            planner.plan(gpu_normalize_pixels(x[:, None]), gpu_normalize_pixels(g[:, None]), 10)
            assert step == 30
    return {k: torch.cat(v) for k, v in groups.items()}


def branches(expert, pools):
    a, b = pools
    torch.testing.assert_close(a[1], b[1], rtol=0, atol=0)
    rng = torch.Generator(device=expert.device).manual_seed(345)
    noise = torch.randn(len(expert), N_DIR, 5, 10, device=expert.device, generator=rng)
    groups = {"expert": expert[:, None], "random": a[1]}
    for k in (10, 30):
        groups[f"cem{k}_nano"] = a[k][:, :8]
        groups[f"cem{k}_mixed"] = b[k][:, :8]
    for sigma in SIGMAS:
        groups[f"perturb_{sigma:g}"] = expert[:, None] + sigma * noise
    return torch.cat(list(groups.values()), dim=1), {k: v.size(1) for k, v in groups.items()}


def physical_model(key, curved, device):
    if key == "C" and curved is not None:
        from toy.pusht_curvature import load_curved
        from toy.grid9 import PlannerView
        model, ck = load_curved(curved, device)
        # For newly generated CEM candidates use the same metric as in training.
        return PlannerView(model, ck["amp"]).eval(), ck, str(curved)
    model, ck = load_model(MODELS[key], key == "C", device)
    return view_for(model, ck["amp"]), ck, MODELS[key]


def archived_branches(bank, info, data, idx, first):
    """Replay previously saved physical actions, independent of the current planners."""
    meta = json.loads((bank / "metadata.json").read_text())
    for field in ("expert_rows", "expert_episodes", "sim_rows", "sim_episodes", "sigmas", "directions"):
        if info[field] != meta[field]:
            raise ValueError(f"Benchmark changed: {field}")
    with np.load(bank / "inputs.npz") as archive:
        np.testing.assert_array_equal(first, archive["initial"])
        raw = archive["actions"]
    mean, std = data.action_mean.to(idx.device), data.action_std.to(idx.device)
    acts = ((torch.as_tensor(raw, device=idx.device) - mean) / std).reshape(len(idx), -1, 5, 10)
    # Recover the original normalized actions exactly for the sensitivity test.
    expert = data.actions[idx[:, None] + torch.arange(5, device=idx.device)]
    noise = torch.randn(len(idx), N_DIR, 5, 10, device=idx.device,
                        generator=torch.Generator(device=idx.device).manual_seed(345))
    acts[:, 0] = expert
    acts[:, -N_DIR*len(SIGMAS):] = torch.cat([expert[:, None] + sigma * noise for sigma in SIGMAS], 1)
    roundtrip = (acts.reshape(raw.shape) * std + mean).cpu().numpy()
    np.testing.assert_array_equal(roundtrip[:, 0], raw[:, 0])
    np.testing.assert_array_equal(roundtrip[:, -N_DIR*len(SIGMAS):], raw[:, -N_DIR*len(SIGMAS):])
    np.testing.assert_allclose(roundtrip, raw, rtol=0, atol=5e-7)
    info["action_bank"] = str(bank)
    info["action_sources"] = meta["checkpoints"]
    return acts, meta["groups"], raw


@torch.no_grad()
def run(out, workers, curved=None, bank=None, precision=False):
    import h5py
    import hdf5plugin  # noqa: F401
    from small_wm.pusht import load_pusht
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    data = load_pusht(str(PREPARED), device)
    ep = np.load(PREPARED / "episode.npy")
    steps = np.load(PREPARED / "step.npy")
    with h5py.File(H5) as f:
        step = f["step_idx"][:]
        kept = step % 5 == 0
        np.testing.assert_array_equal(step[kept], steps)
        np.testing.assert_array_equal(f["episode_idx"][:][kept], ep)
        state = f["state"][:][kept]
    assert len(state) == len(data.frames) and state.shape[1] == 7
    train = data.train_rows.cpu().numpy()
    valid = data.val_rows.cpu().numpy()
    assert not np.intersect1d(ep[train], ep[valid]).size
    probe = np.random.default_rng(0).choice(train, 100000, replace=False)
    long = windows(valid, ep, 20, 42)
    short = windows(valid, ep, 5, 142)[:256]
    assert len(short) == 256 and len(long) > 0
    print("Held-out episodes, expert and simulator:", len(long), len(short), flush=True)
    info = dict(horizons=HORIZONS, sigmas=SIGMAS, directions=N_DIR, probes=["mlp", "linear"],
                n_train=len(probe), probe_steps=4000, training_seed=1, checkpoints={}, gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__), expert_episodes=ep[long].tolist(), sim_episodes=ep[short].tolist(),
                expert_rows=long.tolist(), sim_rows=short.tolist())
    ids = torch.as_tensor(long, device=device)
    hs = torch.tensor(HORIZONS, device=device)
    future = ids[:, None] + hs
    series = data.actions[ids[:, None] + torch.arange(20, device=device)]
    expert_out = dict(truth=state[future.cpu().numpy(), :5])
    models = {}
    for name, key in (("nano", "A"), ("mixed", "C")):
        view, ck, path = physical_model(key, curved, device)
        assert ck["args"]["seed"] == 1
        for field in ("action_mean", "action_std"):
            torch.testing.assert_close(ck[field].cpu(), getattr(data, field).cpu(), rtol=0, atol=0)
        info["checkpoints"][name] = dict(path=path, amp=ck["amp"])
        if "geometry" in ck:
            info["checkpoints"][name].update(geometry=ck["geometry"], epoch=ck["epoch"],
                                            curvature=view.model.geometry.curvature.tolist())
        print("Fitting frozen-encoder probes", name, flush=True)
        z = torch.cat([encode(view, data.frames[r]) for r in torch.as_tensor(probe, device=device).split(1024)])
        decode = fit_probes(z, torch.as_tensor(state[probe], device=device).float())
        models[name] = (view, decode)
        z0 = encode(view, data.frames[ids])
        pred = view.rollout(z0[:, None], series)[:, hs]
        actual = encode(view, data.frames[future.flatten()]).reshape_as(pred)
        expert_out[name] = decode(pred)
        expert_out[name + "_real"] = decode(actual)
        print("Decoded expert", name, flush=True)
    np.savez_compressed(out / "expert.npz", **expert_out)
    (out / "metadata.json").write_text(json.dumps(info, indent=2))
    with mp.get_context("spawn").Pool(workers, init_sim) as pool:
        first, reset_states = map(np.stack, zip(*pool.map(initial, state[short])))
        start = torch.from_numpy(first).cuda()
        idx = torch.as_tensor(short, device=device)
        if bank is None:
            pools = [cem_samples(view, start, data.frames[idx + 5]) for view, _ in models.values()]
            acts, groups = branches(data.actions[idx[:, None] + torch.arange(5, device=device)], pools)
            raw = (acts.view(len(idx), -1, 25, 2) * data.action_std.cuda() + data.action_mean.cuda()).cpu().numpy()
        else:
            acts, groups, raw = archived_branches(bank, info, data, idx, first)
        info["groups"] = groups
        assert np.isfinite(raw).all()
        np.savez_compressed(out / "inputs.npz", actions=raw, reset_states=reset_states, initial=first)
        print("Simulating", raw.shape, groups, flush=True)
        sims = []
        for i in range(0, len(idx), 32):
            sl = slice(i, i+32)
            sims.extend(pool.starmap(simulate, zip(state[short[sl]], first[sl], raw[sl]), chunksize=1))
            print("Replayed starts", len(sims), flush=True)
        truth, frames, contacts = map(np.stack, zip(*sims))
    if bank is not None:
        with np.load(bank / "sim.npz") as saved:
            np.testing.assert_array_equal(saved["truth"], truth)
            np.testing.assert_array_equal(saved["contacts"], contacts)
        np.testing.assert_array_equal(np.load(bank / "expert.npz")["truth"], expert_out["truth"])
        info["verified_replay"] = True
    sim_out = dict(truth=truth, contacts=contacts, start=reset_states[:, :5])
    cols = np.r_[0, np.arange(acts.size(1) - len(SIGMAS)*N_DIR, acts.size(1))]
    prec = dict(columns=cols)
    for name, (view, decode) in models.items():
        x = encode(view, start).repeat_interleave(acts.size(1), dim=0)
        pred = torch.cat([view.rollout(z[:, None], a)[:, -1] for z, a in
                          zip(x.split(4096), acts.flatten(0, 1).split(4096))])
        actual = encode(view, torch.from_numpy(frames).flatten(0, 1))
        sim_out[name] = decode(pred.reshape(len(idx), -1, 64))
        sim_out[name + "_real"] = decode(actual.reshape(len(idx), -1, 64))
        if precision:
            full = view_for(view.model, False)
            fp = torch.cat([full.rollout(z[:, None], a)[:, -1] for z, a in
                            zip(x.split(4096), acts.flatten(0, 1).split(4096))])
            prec[name+"_amp"] = sim_out[name][:, :, cols]
            prec[name+"_fp32"] = decode(fp.reshape(len(idx), -1, 64))[:, :, cols]
    if precision:
        np.savez_compressed(out / "precision.npz", **prec)
    assert all(np.isfinite(x).all() for x in [*sim_out.values(), *expert_out.values()])
    np.savez_compressed(out / "sim.npz", **sim_out)
    (out / "metadata.json").write_text(json.dumps(info, indent=2))
    print("Done", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--curved", type=Path, help="Compare to a trained CurvedNano instead of Running D64")
    parser.add_argument("--bank", type=Path, help="Replay an existing results directory with inputs.npz")
    parser.add_argument("--precision", action="store_true", help="Also evaluate the same predictor in FP32")
    args = parser.parse_args()
    run(args.out, args.workers, args.curved, args.bank, args.precision)
