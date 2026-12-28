"""Score the same seed-42 Mixed Euclidean candidates with both checkpoints and all costs.

Run alongside pusht_mahalanobis.py and pusht_cem_diagnostic.py on GX10.
Pass the original seed-42 result directory containing the fitted moment matrices.
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from pusht_cem_diagnostic import H5, capture, init_worker, ranking, replay
from pusht_mahalanobis import MODELS, RIDGES, load_model, metric_view, view_for, whitening_factor


def metrics(cost, state):
    # Use three of the 32 sampled candidates as the elite set (~10%).
    top = np.argsort(cost, axis=1)[:, :3]
    actual = np.argsort(state, axis=1)[:, :3]
    recall = (top[:, :, None] == actual[:, None, :]).any(2).mean()
    regret = state[np.arange(len(state)), top[:, 0]] - state.min(1)
    return dict(**ranking(cost, state), recall3=float(recall), mean_regret=float(regret.mean()),
                median_regret=float(np.median(regret)))


@torch.no_grad()
def run(folder, out):
    import h5py
    import hdf5plugin  # noqa: F401

    report = json.loads((folder / "summary.json").read_text())
    tasks = report["tasks"] if "tasks" in report else report["batches"]["42"]
    with h5py.File(H5) as f:
        goals = f["state"][np.asarray(tasks["rows"]) + 25]
    models = {}
    for name, key in (("running", "C"), ("nano", "A")):
        model, ck = load_model(MODELS[key], key == "C", torch.device("cuda"))
        moment = torch.from_numpy(np.load(folder / f"{name}-moment.npy")).cuda()
        views = {"euclidean": view_for(model, ck["amp"])}
        for r in RIDGES:
            views[f"ridge_{r:g}"] = metric_view(model, ck["amp"], whitening_factor(moment, r))
        if key == "C":
            source = capture(views["euclidean"], ck, tasks)
            stats = [ck[k] for k in ("action_mean", "action_std")]
        else:
            for value, k in zip(stats, ("action_mean", "action_std")):
                torch.testing.assert_close(value, ck[k], atol=0, rtol=0)
        models[name] = views

    results = dict(source="running euclidean", seed=42, tasks=tasks, rounds={})
    with mp.get_context("spawn").Pool(6, init_worker) as pool:
        for k in (1, 10, 30):
            actions = source[k]
            b, n = actions.shape[:2]
            assert (b, n) == (50, 32)
            raw = (actions.reshape(b, n, 25, 2) * stats[1] + stats[0]).cpu().numpy()
            sims = pool.starmap(replay, zip(source["reset_states"], goals, raw), chunksize=1)
            first, _, states = map(np.stack, zip(*sims))
            np.testing.assert_array_equal(first, source["render"])
            diff = states[:, :, :5] - goals[:, None, :5]
            angle = np.arctan2(np.sin(diff[..., 4]), np.cos(diff[..., 4]))
            target = (diff[..., :4] ** 2).sum(-1) / 400 + (angle / (np.pi / 9)) ** 2
            results["rounds"][k] = {}
            for name, views in models.items():
                base = views["euclidean"]
                z0 = base.encode_pixels(source["init"]).repeat_interleave(n, 0)
                zg = base.encode_pixels(source["goal"])
                pred = base.rollout(z0, actions.flatten(0, 1))[:, -1].reshape(b, n, 1, -1)
                scores = {key: metrics(view.goal_cost(pred, zg).cpu().numpy(), target)
                          for key, view in views.items()}
                results["rounds"][k][name] = scores
                print(k, name, [round(x["rho"], 3) for x in scores.values()], flush=True)
    with out.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.folder, args.out)
