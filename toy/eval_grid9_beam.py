"""Run paired Grid9 planning evaluations in the NanoJEPA/CleanJepa environment."""

import argparse
import json
from pathlib import Path

import torch
from cleanjepa.planners import CEMSolver, MPCPolicy
from cleanjepa.worlds import Grid9PlanningWorld
from cleanjepa.worlds.grid9 import ACTIONS, to_discrete
from toy.grid9_beam import GridBeam, GridCategorical
from toy.grid9_spread import GridEView
from toy.pusht_curvature import load_curved


class DiscretePolicy(MPCPolicy):
    """CleanJepa MPC with one observation and one move per replan."""

    def set_goal(self, goal_frames):
        super().set_goal(goal_frames)
        self.planner.reset(len(goal_frames))
        self.goal_z = self.planner.view.encode_pixels(self.goal_px)[:, 0]

    def act(self, frames, active):
        from cleanjepa.accel import synchronize
        from time import perf_counter

        rows = active.to(self.device).nonzero().flatten()
        result = torch.full((len(frames), 2), torch.nan)
        if len(rows):
            pixels = self._normalize_frames(frames)[rows]
            synchronize(self.device)
            t = perf_counter()
            z = self.planner.view.encode_pixels(pixels)[:, 0]
            move = self.planner.choose(rows, z, self.goal_z[rows])
            synchronize(self.device)
            self.plan_seconds.append(perf_counter() - t)
            result[rows.cpu()] = ACTIONS[move.cpu()].float()
        return result


@torch.inference_mode()
def run(args):
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        path = args.root / f"{args.level}_s{seed}" / "epoch30.pt"
        model, ck = load_curved(path, device)
        cfg = ck["args"]
        if (cfg["level"], cfg["seed"], cfg["latent"], ck["epoch"], ck["objective"]["name"]) != (
                args.level, seed, 32, 30, "spread"):
            raise ValueError(f"Expected an E D32 checkpoint for this level and seed at {path}")
        view = GridEView(model, device.type == "cuda" and ck["amp"]).eval()
        mean, std = ck["action_mean"].to(device), ck["action_std"].to(device)
        for task_seed in args.tasks:
            world = Grid9PlanningWorld(args.level, 50, 12, None, task_seed)
            for variant in args.variants:
                tag = f"{args.level}_s{seed}_t{task_seed}_{variant}"
                target = args.out / (tag + ".json")
                if target.exists():
                    raise FileExistsError(target)
                torch.manual_seed(task_seed)
                if variant == "cem":
                    solver = CEMSolver(view, horizon=8, num_samples=200, topk=20, n_steps=5)
                    policy = MPCPolicy(solver, mean, std, 72, device)
                    params = dict(samples=200, rounds=5, topk=20, expansions=8000)
                else:
                    cls = GridCategorical if variant.startswith("cat") else GridBeam
                    mode = variant.removeprefix("cat_")
                    solver = cls(view, ACTIONS, mean, std, width=args.width,
                                 memory=mode in ("memory", "both"),
                                 adaptive=mode in ("adaptive", "both"))
                    raw = solver.actions * std + mean
                    assert torch.equal(to_discrete(raw.cpu()), torch.arange(5))
                    policy = DiscretePolicy(solver, mean, std, 72, device)
                    params = dict(adaptive=solver.adaptive, memory=solver.memory, expansions=solver.expansions)
                    if cls is GridBeam:
                        params["width"] = args.width
                    else:
                        params.update(samples=solver.samples, rounds=solver.rounds,
                                      topk=solver.elites, exploration=0.1)
                result = world.rollout(policy, 25)
                hits = result["success"]
                assert hits.shape == (50,)
                metrics = dict(solved=int(hits.sum()), final_l1=float(result["final_l1"].float().mean()),
                               plan_ms=1000 * sum(policy.plan_seconds) / max(len(policy.plan_seconds), 1))
                report = dict(checkpoint=str(path), seed=seed, task_seed=task_seed, variant=variant,
                              protocol=world.protocol, budget=25, horizon=8, planner=params,
                              device=str(device), amp=view.amp, metrics=metrics,
                              episode_successes=hits.tolist(), final_l1=result["final_l1"].tolist())
                target.write_text(json.dumps(report, indent=2, allow_nan=False))
                print(tag, metrics, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--level", default="l3")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--tasks", nargs="+", type=int, default=[0])
    p.add_argument("--width", type=int, default=50)
    p.add_argument("--variants", nargs="+",
                   choices=["cem", "beam", "adaptive", "memory", "both",
                            "cat", "cat_adaptive", "cat_memory", "cat_both"],
                   default=["cem", "cat", "cat_memory", "cat_both"])
    run(p.parse_args())
