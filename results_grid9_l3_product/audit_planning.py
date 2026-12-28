"""Check three L3 design hypotheses using the archived arrays. Requires NumPy only.

This is a diagnostic. State IDs come from validation coordinates in extract.py.
Do not use these IDs, action counts, or candidate sets for training.
"""

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def choices(runs):
    """Expected top-1 hits under uniform tie breaking, restricted to possible hits."""
    truth = np.vstack([r['truth'] for r in runs])
    ok = truth == 0
    eligible = ok.any(axis=1)
    stats = dict(pools=len(ok), eligible=int(eligible.sum()))
    for mode in ('planner', 'discrete', 'real'):
        score = np.vstack([r[mode] for r in runs])
        assert np.isfinite(score).all() and score.shape == ok.shape
        minima = score == score.min(axis=1, keepdims=True)
        hits = (minima & ok).sum(axis=1) / minima.sum(axis=1)
        stats[mode] = float(hits[eligible].sum())
    return stats


def inverse_check(index, moves, labels):
    """Deduplicate overlapping windows before learning opposite action pairs."""
    triples = np.stack((index[:, :-1], index[:, 1:], moves), axis=-1)
    src, dst, act = np.unique(triples.reshape(-1, 3), axis=0).T
    successor = {(u, a): v for u, v, a in zip(src, dst, act)}
    assert len(successor) == len(src), 'State/action has multiple observed outcomes'
    actions = np.unique(act)
    opposite = {}
    for a in actions:
        edges = (act == a) & (src != dst)
        counts = np.array([sum(successor.get((v, b)) == u
                               for u, v in zip(src[edges], dst[edges])) for b in actions])
        if counts.max() and (counts == counts.max()).sum() == 1:
            opposite[a] = actions[counts.argmax()]
    back = np.array([successor.get((v, opposite.get(a)), -1) for v, a in zip(dst, act)])
    moving = src != dst
    # Only the audit below inspects the block coordinates to check the proxy.
    push = np.any(labels[src, 2:] != labels[dst, 2:], axis=1)
    groups = dict(unchanged=~moving, returns=moving & (back == src),
                  changes=moving & (back >= 0) & (back != src), unknown=moving & (back < 0))
    assert (sum(g.astype(int) for g in groups.values()) == 1).all()
    return {name: dict(edges=int(g.sum()), pushes=int(push[g].sum())) for name, g in groups.items()}


def mean_dist2(z, k, p, q):
    """Squared geodesics of toy/curvature.py, evaluated in float64."""
    x, y = (z[ids].astype(float).reshape(len(ids), len(k), -1) for ids in (p, q))
    def factor(v):
        return np.maximum(1 + k * (v**2).sum(-1) / 4, 1e-6)
    chord2 = ((x - y)**2).sum(-1) / (factor(x) * factor(y))
    t = k * chord2 / 4
    r = np.sqrt(np.maximum(np.abs(t), 1e-8))
    exact = np.where(t > 0, np.arcsin(np.minimum(r, 1 - 1e-7)), np.arcsinh(r)) / r
    scale = np.where(np.abs(t) < 1e-3, 1 + t*(1/6 + t*(3/40 + t*5/112)), exact)
    return (chord2 * scale**2).mean(axis=0)


def main():
    with np.load(ROOT.parent / 'results_grid9_l3_latents/data/samples.npz') as sample:
        labels = sample['labels']
        audit = inverse_check(sample['index'], sample['moves'], labels)
    # Matched snapshots, not necessarily valid single-step transitions.
    p, q = np.triu_indices(len(labels), 1)
    da = np.abs(labels[p, :2] - labels[q, :2]).sum(axis=1)
    db = np.abs(labels[p, 2:] - labels[q, 2:]).sum(axis=1)
    agent = (da == 1) & (db == 0)
    block = (da == 0) & (db == 1)
    result = dict(top1={}, reverse_action=audit, agent_pairs=int(agent.sum()),
                  block_pairs=int(block.sum()), block_to_agent_dist2={})
    reference = None
    for key in ('mixed', 'product', 'nano'):
        runs = []
        ratios = []
        for seed in (1, 2, 3):
            with np.load(ROOT / 'eval' / f'{key}{seed}.npz') as data:
                runs.append({k: data[k] for k in ('truth', 'planner', 'discrete', 'real')})
                if key != 'nano':
                    z, k = data['z'], data['k'].astype(float)
                    assert z.shape == (len(labels), 32) and k.shape == (8,)
                    db2 = mean_dist2(z, k, p[block], q[block])
                    da2 = mean_dist2(z, k, p[agent], q[agent])
                    ratios.append((db2 / da2).round(3).tolist())
        truth = np.vstack([run['truth'] for run in runs])
        if reference is None:
            reference = truth
        np.testing.assert_array_equal(reference, truth)
        result['top1'][key] = choices(runs)
        if ratios:
            result['block_to_agent_dist2'][key] = ratios
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
