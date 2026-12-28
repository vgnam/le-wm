"""Reload the six Push-T pilot checkpoints and compare one-step predictions.

Run on GX10 with the same working directory and PYTHONPATH as the trainer.
The episode bootstrap describes validation sampling, conditional on the six
fitted models. It does not capture uncertainty from training seeds.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from small_wm.pusht import load_pusht
from toy.pusht_curvature import load_curved


@torch.no_grad()
def errors(model, data, shuffled_actions):
    """Return per-transition raw errors for prediction, copying and shuffled actions."""
    chunks, logs, clipped = [], [], []
    g = model.geometry
    for rows, shuffled in zip(data.val_rows.split(2048), shuffled_actions.split(2048)):
        x, y, action = data.pair(rows)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            current, step0 = g.encode_with_step(model.encode_tangent(x))
            predicted = model.predict(current, action)
            wrong = model.predict(current, shuffled)
            raw = model.encode_tangent(y)
            target, step1 = g.encode_with_step(raw)
        logs.append(step1)
        clipped.append((raw != step1).unflatten(-1, (g.blocks, -1)).any(-1))
        d2 = [model.distance(code, target) for code in (predicted, current, wrong)]
        chunks.append(torch.stack([*d2, (step1 - step0).square().sum(1)], dim=1))
    tangent = torch.cat(logs).unflatten(-1, (g.blocks, -1))
    stats = dict(target_clipped_fraction_by_block=torch.cat(clipped).float().mean(0).tolist(),
                 target_mean_norm_by_block=tangent.mean(0).norm(dim=-1).tolist(),
                 target_rms_radius_by_block=tangent.square().sum(-1).mean(0).sqrt().tolist())
    return torch.cat(chunks).cpu().double().numpy() / model.latent_dim, stats


def check_run(root, arm, data, shuffled):
    folder = root / arm
    cfg = json.loads((folder / "config.json").read_text())
    last = json.loads((folder / "metrics.jsonl").read_text().splitlines()[-1])
    epoch = cfg["args"]["epochs"]
    if cfg["args"]["batch_size"] != 1024 or last["epoch"] != epoch:
        raise ValueError(f"Unexpected batch size or incomplete run for {arm}")
    model, ck = load_curved(folder / f"epoch{epoch}.pt", torch.device("cuda"))
    if ck["epoch"] != epoch or ck["objective"] != cfg["objective"]:
        raise ValueError(f"Unexpected checkpoint for {arm}")
    torch.testing.assert_close(model.geometry.curvature.cpu(), torch.tensor(last["curvature"]))
    err, stats = errors(model, data, shuffled)
    pred, copy, wrong, tangent_copy = err.mean(0)
    np.testing.assert_allclose([pred, copy], [last["val_geodesic_mse"], last["val_copy_mse"]],
                               rtol=0.002, atol=1e-7)
    return err, dict(prediction=pred, copy=copy, shuffled=wrong, prediction_over_copy=pred/copy,
                     shuffled_over_prediction=wrong/pred, tangent_copy=tangent_copy,
                     copy_over_tangent_copy=copy/tangent_copy, **stats)


def paired_bootstrap(by_episode, seed, samples=2000):
    """Resample whole episodes together across all arms, preserving transition weights."""
    names = sorted(by_episode)
    totals = np.stack([by_episode[arm] for arm in names], axis=1)
    rng = np.random.default_rng(seed)
    ratios = []
    for start in range(0, samples, 100):
        ids = rng.integers(len(totals), size=(min(100, samples-start), len(totals)))
        sums = totals[ids].sum(1)
        ratios.append(sums[:, :, 0] / sums[:, :, 1])
    ratios = np.concatenate(ratios)
    return {f"E_minus_{arm}": np.quantile(ratios[:, names.index("E")] - ratios[:, i],
                                          [0.025, 0.975]).tolist()
            for i, arm in enumerate(names) if arm != "E"}


def main(root):
    device = torch.device("cuda")
    data = load_pusht("pusht_data/pusht64", device)
    episodes = np.load("pusht_data/pusht64/episode.npy")[data.val_rows.cpu().numpy()]
    _, groups = np.unique(episodes, return_inverse=True)
    seed = 2026
    order = torch.randperm(len(episodes), generator=torch.Generator().manual_seed(seed))
    # One cycle avoids fixed points. All models use exactly the same action permutation.
    permutation = torch.empty_like(order)
    permutation[order] = order.roll(1)
    shuffled = data.actions[data.val_rows[permutation.to(device)]]
    results, by_episode = {}, {}
    for arm in "ABCDEF":
        err, results[arm] = check_run(root, arm, data, shuffled)
        print(arm, results[arm], flush=True)
        by_episode[arm] = np.stack([np.bincount(groups, weights=column)
                                    for column in err[:, :2].T], axis=1)
    report = dict(val_rows=len(episodes), val_episodes=len(by_episode["A"]), seed=seed,
                  results=results, paired_ratio_difference_95=paired_bootstrap(by_episode, seed))
    with (root / "validation.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
