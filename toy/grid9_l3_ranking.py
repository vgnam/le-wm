"""Frozen first-plan ranking diagnostic for Grid9 L3. Run from the NanoJEPA workspace."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import torch
from cleanjepa.accel import gpu_normalize_pixels
from cleanjepa.data import resolve_data
from cleanjepa.planners import cem
from cleanjepa.worlds import Grid9PlanningWorld
from cleanjepa.worlds.grid9 import ACTIONS, Grid9World, to_discrete
from small_wm.data import LEVELS, load_level
from small_wm.evaluate import PlannerView
from small_wm.model import SmallWorldModel
from toy.grid9_spread import GridEView
from toy.pusht_curvature import load_curved


def pixels(frames):
    return gpu_normalize_pixels(frames.cuda()[:, None], img_size=72)


def encode(view, frames):
    return torch.cat([view.encode_pixels(pixels(x))[:, 0] for x in frames.split(1024)])


def state_key(agent, block):
    return (agent[..., 0]*9 + agent[..., 1])*81 + block[..., 0]*9 + block[..., 1]


def probe_data(data, world):
    path, source = resolve_data(LEVELS["l3"])
    assert source == data.source
    with h5py.File(path) as f:
        states = torch.from_numpy(f["state"][:, :4]).long()
        episode = f["ep_idx"][:]
    tr, val = data.train_rows.cpu(), data.val_rows.cpu()
    assert not np.intersect1d(episode[tr], episode[val]).size
    # L3 is deterministic and the same image can occur in many episodes.
    keys = state_key(states[:, :2], states[:, 2:])
    sample = torch.arange(0, len(states), 113)
    check = Grid9World("l3", len(sample))
    check.agent, check.block = states[sample, :2], states[sample, 2:]
    assert torch.equal(check.render(), data.frames[sample].cpu())
    # Recover the complete goal state from each goal image without using it as a label.
    goal = world.goal_frames()
    mask = (goal.permute(0, 2, 3, 1) == torch.tensor([38, 110, 235])).all(-1)
    agent = mask.reshape(len(goal), 9, 8, 9, 8).sum((2, 4)).flatten(1).argmax(1)
    goal_agent = torch.stack([agent // 9, agent % 9], 1)
    visual = Grid9World("l3", len(goal))
    visual.agent, visual.block = goal_agent, world.goal_cell
    assert torch.equal(visual.render(), goal)
    held = torch.cat([state_key(world.start.agent, world.start.block),
                      state_key(goal_agent, world.goal_cell)])
    tr = tr[~torch.isin(keys[tr], held)]
    assert len(tr) > 0 and not torch.isin(keys[tr], held).any()
    return tr, val, states[:, 2:], goal_agent


def fit(view, data, rows, val, block):
    z = encode(view, data.frames[rows]).double()
    mu, std = z.mean(0), z.std(0).clamp_min(1e-8)
    y = block[rows].cuda().double()
    center = y.mean(0)
    weight = torch.linalg.lstsq((z-mu)/std, y-center).solution

    def decode(x):
        return ((x.double()-mu)/std) @ weight + center

    error = decode(encode(view, data.frames[val])) - block[val].cuda()
    return decode, float(error.abs().sum(-1).mean()), dict(mu=mu, std=std, weight=weight, center=center)


def candidate_bank(view, start, goal):
    """Record pre-elite pools without changing CEM's updates."""
    original = cem.rollout_costs
    records = []

    def capture(model, z, past, actions, target, max_batch):
        scores = original(model, z, past, actions, target, max_batch)
        records.append((actions, scores))
        return scores

    torch.manual_seed(0)
    with patch.object(cem, "rollout_costs", capture):
        solver = cem.CEMSolver(view, horizon=8, num_samples=200, topk=20, n_steps=5)
        solver.plan(start, goal, action_dim=2)
    assert len(records) == 5
    return records[0], records[-1]


def simulate(world, actions, mean, std):
    n, width, horizon, _ = actions.shape
    moves = to_discrete((actions*std + mean).clamp(-1, 1).cpu())
    batch = Grid9World("l3", n*width)
    batch.agent = world.start.agent.repeat_interleave(width, 0)
    batch.block = world.start.block.repeat_interleave(width, 0)
    for move in moves.reshape(n*width, horizon).T:
        batch.step(move)
    block = batch.block.reshape(n, width, 2)
    truth = (block-world.goal_cell[:, None]).abs().sum(-1)
    discrete = (ACTIONS[moves].cuda().float() - mean) / std
    return batch, truth, discrete, moves


def endpoint(view, z, actions):
    n, width, horizon, _ = actions.shape
    x = z.repeat_interleave(width, dim=0)
    return view.rollout(x, actions.reshape(n*width, horizon, 2))[:, -1].reshape(n, width, -1)


def real_latent(view, batch, n):
    # Only render distinct endpoints. Neither predictions nor probe fitting use these states.
    ids, inverse = state_key(batch.agent, batch.block).unique(return_inverse=True)
    unique = Grid9World("l3", len(ids))
    unique.agent = torch.stack([ids//729, (ids//81) % 9], 1)
    unique.block = torch.stack([(ids//9) % 9, ids % 9], 1)
    return encode(view, unique.render())[inverse].reshape(n, -1, view.model.latent_dim)


@torch.no_grad()
def run(root, out):
    out.mkdir(parents=True, exist_ok=False)
    data = load_level(LEVELS["l3"], torch.device("cuda"))
    world = Grid9PlanningWorld("l3", 50, 12, None, 0)
    world.reset()
    start, goal = pixels(world.render()), pixels(world.goal_frames())
    train, val, block, goal_agent = probe_data(data, world)
    np.savez_compressed(out/"tasks.npz", agent=world.start.agent, block=world.start.block,
                        goal_agent=goal_agent, goal_block=world.goal_cell, probe_train=train, probe_val=val)
    meta = dict(source=data.source, n_train=len(train), n_val=len(val), n_tasks=50,
                horizon=8, samples=200, topk=20, rounds=5, task_seed=0, cem_seed=0,
                methods=["nano", "euclidean", "geodesic", "probe"], seeds={})
    mean, std = data.action_mean.cuda(), data.action_std.cuda()
    for seed in (1, 2, 3):
        name = f"l3_s{seed}"
        nano_path = Path("runs") / name / "model.pt"
        e_path = root / name / "epoch30.pt"
        ck = torch.load(nano_path, map_location="cpu", weights_only=False)
        net = SmallWorldModel(64, 512, 1024, 2)
        net.load_state_dict(ck["model"])
        nano = PlannerView(net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last), True).eval()
        curved, eck = load_curved(e_path, torch.device("cuda"))
        e = GridEView(curved, True).eval()
        for model, latent in ((ck, 64), (eck, 32)):
            args = model["args"]
            assert [args[k] for k in ("level", "seed", "epochs", "latent", "batch_size")] == ["l3", seed, 30, latent, 256]
            assert model["amp"] and model["data_source"] == data.source
            for k in ("action_mean", "action_std"):
                torch.testing.assert_close(model[k].cpu(), getattr(data, k).cpu(), rtol=0, atol=0)
        assert eck["epoch"] == 30 and eck["objective"]["name"] == "spread"
        decode, val_err, weights = fit(e, data, train, val, block)
        zn, gn = nano.encode_pixels(start), nano.encode_pixels(goal)
        ze, ge = e.encode_pixels(start), e.encode_pixels(goal)
        dg = decode(ge)
        goal_error = (dg[:, 0] - world.goal_cell.cuda()).abs().sum(-1).mean()
        meta["seeds"][seed] = dict(nano=str(nano_path), E=str(e_path), val_block_l1=val_err,
                                   goal_block_l1=float(goal_error))
        print(name, meta["seeds"][seed], flush=True)
        np.savez(out/f"probe{seed}.npz", **{k: v.cpu().numpy() for k, v in weights.items()})
        first_n, last_n = candidate_bank(nano, start, goal)
        first_e, last_e = candidate_bank(e, start, goal)
        assert torch.equal(first_n[0], first_e[0])
        for pool, (actions, reference) in zip(("random", "nano", "E"), (first_n, last_n, last_e)):
            batch, truth, discrete, moves = simulate(world, actions, mean, std)
            arrays = dict(actions=actions.cpu(), moves=moves, truth=truth, agent=batch.agent.view(50, 200, 2),
                          block=batch.block.view(50, 200, 2))
            for mode, inputs in (("planner", actions), ("discrete", discrete), ("real", None)):
                if mode == "real":
                    pn, pe = real_latent(nano, batch, 50), real_latent(e, batch, 50)
                else:
                    pn, pe = endpoint(nano, zn, inputs), endpoint(e, ze, inputs)
                scores = torch.stack([nano.goal_cost(pn[:, :, None], gn), (pe-ge).square().sum(-1),
                                      e.goal_cost(pe[:, :, None], ge), (decode(pe)-dg).abs().sum(-1)], 0)
                assert torch.isfinite(scores).all()
                if mode == "planner":
                    torch.testing.assert_close(scores[2 if pool == "E" else 0].float(), reference)
                    if pool == "random":
                        torch.testing.assert_close(scores[2].float(), first_e[1])
                arrays[mode] = scores.cpu()
            np.savez_compressed(out/f"{name}_{pool}.npz", **arrays)
            print(pool, "tasks with varied distances", int((truth.max(1).values > truth.min(1).values).sum()), flush=True)
    (out/"metadata.json").write_text(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.root, args.out)
