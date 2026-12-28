"""Push-T Goal 25 with a frozen, horizon-matched residual Mahalanobis cost.

Run from the GX10 nano directory with le-wm, CleanJepa and nanoJEPA on PYTHONPATH:
python /path/to/toy/pusht_mahalanobis.py --out NEW_DIR --reference abcd.XXXXXXXX/summary.json
"""

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from toy.pusht_abcd import MODELS, load_model, paired, view_for

H5 = "pusht_data/pusht_expert_train.h5"
PREPARED = Path("pusht_data/pusht64")
HORIZON = 5
RIDGES = (0.1, 0.01, 1.0)  # primary first, then sensitivity checks


def calibration_starts(train_rows, episodes, excluded, count=40000):
    """Keep all five transitions on valid train rows in one non-evaluation episode."""
    valid = np.zeros(len(episodes), dtype=bool)
    valid[train_rows] = True
    starts = np.flatnonzero(valid & ~np.isin(episodes, excluded))
    starts = starts[starts + HORIZON < len(episodes)]
    for k in range(HORIZON):
        starts = starts[valid[starts + k] & (episodes[starts + k + 1] == episodes[starts])]
    if len(starts) < count:
        raise ValueError(f"Insufficient calibration windows: {len(starts)}")
    return np.random.default_rng(0).choice(starts, count, replace=False)


def residual_moment(view, data, starts):
    """Uncentered E[ee^T], including systematic errors, for the terminal prediction."""
    def encode(rows):
        x = data.frames[rows].float().div_(127.5).sub_(1).contiguous(memory_format=torch.channels_last)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=view.amp):
            return view.model.encode(x).float()

    errors = []
    offsets = torch.arange(HORIZON, device=data.frames.device)
    for rows in torch.as_tensor(starts, device=data.frames.device).split(1024):
        actions = data.actions[rows[:, None] + offsets]
        pred = view.rollout(encode(rows)[:, None], actions)[:, -1]
        errors.append(pred - encode(rows + HORIZON))
    e = torch.cat(errors).double()
    return e.T @ e / len(e)


def whitening_factor(moment, ratio):
    """For row vectors x return W such that ||x W||² = x (moment + ridge I)^-1 x^T."""
    scale = moment.diagonal().mean()
    if ratio <= 0 or not torch.isfinite(moment).all() or scale <= 0:
        raise ValueError("Expected a finite, nonzero moment and positive ridge")
    eye = torch.eye(len(moment), dtype=moment.dtype, device=moment.device)
    chol = torch.linalg.cholesky(moment + ratio * scale * eye)
    return torch.linalg.solve_triangular(chol, eye, upper=False).T.contiguous()


def metric_view(model, amp, factor):
    from small_wm.evaluate import PlannerView

    class MetricView(PlannerView):
        def goal_cost(self, pred_emb, goal_emb):
            delta = pred_emb[:, :, -1] - goal_emb
            return (delta @ self.factor).square().sum(-1)

    view = MetricView(model, amp)
    view.register_buffer("factor", factor.float())
    return view.eval()


def evaluate(view, ckpt, world_args, tasks):
    from cleanjepa.planners import CEMSolver, MPCPolicy
    from cleanjepa.worlds import SwmPlanningWorld
    from small_wm import evaluate_pusht as E

    world = SwmPlanningWorld(*world_args)
    if world.protocol["tasks"] != tasks:
        raise RuntimeError("Evaluation tasks changed")
    seed = world_args[-1]
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    planner = CEMSolver(view, horizon=HORIZON, num_samples=300, topk=30, n_steps=30)
    policy = MPCPolicy(planner, ckpt["action_mean"], ckpt["action_std"], E.FRAME, "cuda", history_size=1,
                       action_block=world.action_block, receding_horizon=world.receding_horizon,
                       rest_action=world.rest_action, goal_steps=world.goal_steps)
    t = time.monotonic()
    ok = world.rollout(policy, 50)["success"].bool().cpu().tolist()
    if len(ok) != 50 or not policy.plan_seconds:
        raise RuntimeError("Incomplete rollout")
    return dict(successes=sum(ok), success_pct=100 * sum(ok) / len(ok), episode_successes=ok,
                seconds=time.monotonic() - t, plan_ms=1000 * float(np.mean(policy.plan_seconds)),
                plan_seconds=policy.plan_seconds)


def validation_tasks(original, world_args, count):
    """Choose seeds by episode disjointness alone, before observing outcomes."""
    from cleanjepa.worlds import SwmPlanningWorld

    used = set(original["episodes"])
    batches = {}
    for seed in range(43, 1043):
        tasks = SwmPlanningWorld(*world_args[:-1], seed).protocol["tasks"]
        ids = set(tasks["episodes"])
        if len(ids) != 50 or ids & used:
            continue
        batches[seed] = tasks
        used.update(ids)
        if len(batches) == count:
            return batches
    raise ValueError("Could not find disjoint task batches")


@torch.no_grad()
def run(out, reference, validation=False):
    from cleanjepa.worlds import SwmPlanningWorld
    from small_wm import evaluate_pusht as E
    from small_wm.pusht import load_pusht

    assert (E.SEED, E.NUM_TASKS, E.SAMPLES, E.TOPK, E.ROUNDS, E.HORIZON, E.BLOCK) == (42, 50, 300, 30, 30, 5, 5)
    out.mkdir(exist_ok=False, parents=True)
    device = torch.device("cuda")
    world_args = ("pusht", H5, 50, 25, 5, 5, E.RENDER, 42)
    tasks = SwmPlanningWorld(*world_args).protocol["tasks"]
    if reference and json.loads(reference.read_text())["tasks"] != tasks:
        raise RuntimeError("Tasks differ from reference run")
    batches = validation_tasks(tasks, world_args, 4) if validation else {42: tasks}
    excluded = set(tasks["episodes"])
    for batch in batches.values():
        excluded.update(batch["episodes"])
    print("Evaluation seeds", list(batches), "excluded episodes", len(excluded), flush=True)
    data = load_pusht(str(PREPARED), device)
    episodes = np.load(PREPARED / "episode.npy")
    starts = calibration_starts(data.train_rows.cpu().numpy(), episodes, sorted(excluded))
    assert not np.isin(episodes[starts], sorted(excluded)).any()
    np.save(out / "starts.npy", starts)
    report = dict(batches=batches, training_seed=1, offset=25, budget=50, horizon=HORIZON,
                  action_block=5, samples=300, topk=30, rounds=30, primary_ratio=RIDGES[0],
                  calibration=dict(windows=len(starts), episodes=len(np.unique(episodes[starts])),
                                   seed=0, excluded_eval_episodes=True, source="train", centered=False),
                  torch=str(torch.__version__), gpu=torch.cuda.get_device_name(), models={})
    models = [("C", "running")] if validation else [("C", "running"), ("A", "nano")]
    for key, name in models:
        model, ck = load_model(MODELS[key], key == "C", device)
        assert ck["args"]["seed"] == 1
        for field in ("action_mean", "action_std"):
            torch.testing.assert_close(ck[field].cpu(), getattr(data, field).cpu())
        baseline = view_for(model, ck["amp"])
        moment = residual_moment(baseline, data, starts)
        np.save(out / f"{name}-moment.npy", moment.cpu().numpy())
        eig = torch.linalg.eigvalsh(moment)
        scale = float(moment.diagonal().mean())
        report["models"][name] = dict(checkpoint=MODELS[key], amp=ck["amp"], scale=scale,
                                      spectrum=eig.tolist(), runs={})
        print(name, "mean squared error/dim", scale, flush=True)
        for seed, batch in batches.items():
            arms = {}
            report["models"][name]["runs"][seed] = arms
            for ratio in (None, *RIDGES):
                label = "euclidean" if ratio is None else f"ridge_{ratio:g}"
                view = baseline if ratio is None else metric_view(model, ck["amp"], whitening_factor(moment, ratio))
                r = evaluate(view, ck, (*world_args[:-1], seed), batch)
                if ratio is not None:
                    r.update(ratio=ratio, ridge=ratio * scale, paired=paired(arms["euclidean"]["episode_successes"],
                                                                            r["episode_successes"]))
                arms[label] = r
                print(name, seed, label, r["success_pct"], r["plan_ms"], r.get("paired"), flush=True)
                (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--validation", action="store_true", help="Mixed Running only, four new disjoint batches")
    args = parser.parse_args()
    run(args.out, args.reference, args.validation)
