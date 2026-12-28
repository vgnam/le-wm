"""Recompute paired Grid9 L3 ranking scores from frozen rollouts."""

import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
MODES = ("planner", "discrete", "real")


def inclusion(cost, k):
    """Probability of membership if ties at the cutoff are broken uniformly."""
    cutoff = np.partition(cost, k-1, axis=-1)[..., k-1:k]
    better, tied = cost < cutoff, cost == cutoff
    w = better + tied*((k-better.sum(-1, keepdims=True))/tied.sum(-1, keepdims=True))
    np.testing.assert_allclose(w.sum(-1), k)
    return w


def unit_ranks(x):
    r = rankdata(x, method="average", axis=-1)
    r -= r.mean(-1, keepdims=True)
    scale = np.linalg.norm(r, axis=-1, keepdims=True)
    if (scale == 0).any():
        raise ValueError("Spearman correlation undefined for a constant row")
    return r / scale


def metrics(scores, truth, k=20):
    # Dimensions are method, seed, task, candidate. Truth has no method axis.
    top = inclusion(scores, k)
    target = inclusion(truth, k)
    pick = inclusion(scores, 1)
    return dict(spearman=(unit_ranks(scores)*unit_ranks(truth)).sum(-1),
                recall20=(top*target).sum(-1)/k,
                regret=(pick*(truth-truth.min(-1, keepdims=True))).sum(-1),
                best_rate=(pick*(truth == truth.min(-1, keepdims=True))).sum(-1),
                goal_rate=(pick*(truth == 0)).sum(-1),
                mean_elite_l1=(top*truth).sum(-1)/k)


def summary(values, names, weights):
    # Resample tasks, retaining their three seeds and all methods as one cluster.
    result = {}
    for key, data in values.items():
        means = data.mean(axis=1)
        stats = dict(mean=dict(zip(names, means.mean(-1).tolist())),
                     seeds=dict(zip(names, data.mean(-1).tolist())), paired={})
        for i, j in [(1, 0), (2, 0), (3, 0), (2, 1), (3, 2)]:
            delta = means[i]-means[j]
            stats["paired"][names[i]+"_minus_"+names[j]] = {
                "delta": float(delta.mean()),
                "ci95": np.quantile(weights @ delta, [.025, .975]).tolist()}
        result[key] = stats
    return result


def verify_endpoints(tasks, run):
    """Independently replay deterministic L3 moves against the stored endpoints."""
    deltas = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    agent = np.broadcast_to(tasks["agent"][:, None], run["agent"].shape).copy()
    block = np.broadcast_to(tasks["block"][:, None], run["block"].shape).copy()
    for t in range(8):
        step = deltas[run["moves"][:, :, t]]
        new = agent + step
        hit = (new == block).all(-1)
        test = new + hit[..., None] * step
        ok = ((test >= 0) & (test < 9)).all(-1)
        agent[ok] = new[ok]
        block[hit & ok] = test[hit & ok]
    np.testing.assert_array_equal(agent, run["agent"])
    np.testing.assert_array_equal(block, run["block"])


def main():
    meta = json.loads((RAW/"metadata.json").read_text())
    tasks = dict(np.load(RAW/"tasks.npz"))
    assert len(np.intersect1d(tasks["probe_train"], tasks["probe_val"])) == 0
    rng = np.random.default_rng(2026)
    weights = rng.multinomial(50, np.full(50, 1/50), size=10000) / 50
    report = {"metadata": meta, "bootstrap": {"tasks": 50, "samples": 10000, "seed": 2026}}
    groups = {}
    for src in ("random", "nano", "E"):
        runs = [dict(np.load(RAW / f"l3_s{s}_{src}.npz")) for s in (1, 2, 3)]
        for run in runs:
            verify_endpoints(tasks, run)
            np.testing.assert_array_equal(abs(run["block"]-tasks["goal_block"][:, None]).sum(-1),
                                          run["truth"])
            assert run["actions"].shape == (50, 200, 8, 2)
            if src == "random":
                np.testing.assert_array_equal(run["actions"], runs[0]["actions"])
                np.testing.assert_array_equal(run["truth"], runs[0]["truth"])
        groups[src] = {key: np.stack([r[key] for r in runs], axis=-3)
                       for key in ("truth", *MODES)}
    groups["pooled"] = {k: np.concatenate([groups[s][k] for s in ("nano", "E")], axis=-1)
                        for k in groups["nano"]}
    for name, data in groups.items():
        truth = data["truth"]
        assert truth.shape[:2] == (3, 50)
        target = inclusion(truth, 20)
        stats = report[name] = dict(width=truth.shape[-1], chance_recall20=20/truth.shape[-1],
                                    oracle_recall20=float((target*target).sum(-1).mean()/20),
                                    random_regret=float((truth.mean(-1)-truth.min(-1)).mean()),
                                    oracle_l1=float(truth.min(-1).mean()),
                                    includes_goal=float((truth.min(-1) == 0).mean()))
        baseline = metrics(data["planner"], truth)
        stats["versus_planner"] = {}
        for mode in MODES:
            scores = data[mode]
            assert scores.shape == (4, *truth.shape) and np.isfinite(scores).all()
            measurements = metrics(scores, truth)
            stats[mode] = summary(measurements, meta["methods"], weights)
            if mode != "planner":
                changes = stats["versus_planner"][mode] = {}
                for metric, values in measurements.items():
                    diff = (values-baseline[metric]).mean(1)
                    limits = np.quantile(weights @ diff.T, [.025, .975], axis=0)
                    changes[metric] = {m: dict(delta=float(diff[j].mean()), ci95=limits[:, j].tolist())
                                       for j, m in enumerate(meta["methods"])}
            rank_agree = (unit_ranks(scores[1])*unit_ranks(scores[2])).sum(-1)
            stats[mode]["euclidean_geodesic"] = {
                "rank_correlation": float(rank_agree.mean()),
                "same_min_index": float((scores[1].argmin(-1) == scores[2].argmin(-1)).mean())}
    (ROOT/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
