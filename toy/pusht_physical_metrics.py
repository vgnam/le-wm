"""Summarize paired GX10 rollouts with episode-level paired bootstrap intervals."""

import argparse
import json
from pathlib import Path

import numpy as np


def norm(x):
    return np.linalg.norm(x, axis=-1)


def features(s):
    # Units of the Push-T success thresholds. Angular distance is chordal.
    angle = s[..., 4:5]
    return np.concatenate((s[..., :4] / 20, np.cos(angle) / (np.pi / 9),
                           np.sin(angle) / (np.pi / 9)), axis=-1)


def errors(p, y):
    diff = p - y
    angle = np.arctan2(np.sin(diff[..., 4]), np.cos(diff[..., 4]))
    return dict(agent_px=norm(diff[..., :2]), block_px=norm(diff[..., 2:4]),
                angle_deg=np.degrees(np.abs(angle)))


def cosine(p, y):
    denom = norm(p) * norm(y)
    # A constant prediction scores zero for a nonzero true response.
    value = np.divide((p * y).sum(-1), denom, out=np.zeros_like(denom), where=denom > 0)
    return np.where(norm(y) > 1e-9, value, np.nan)


def effects(pred, truth, left, right):
    def delta(s):
        phi = features(s)
        return phi[:, left] - phi[:, right]
    p, y = delta(pred), delta(truth)
    return dict(effect_mse=norm(p-y)**2, cosine=cosine(p, y),
                block_cosine=cosine(p[..., 2:], y[..., 2:]),
                block_effect_px=20 * norm((p-y)[..., 2:4]),
                agent_effect_px=20 * norm((p-y)[..., :2]),
                pred_energy=norm(p)**2, true_energy=norm(y)**2,
                block_pred_energy=norm(p[..., 2:])**2, block_true_energy=norm(y[..., 2:])**2)


def bootstrap_weights(n, repeats=2000):
    return np.random.default_rng(2026).multinomial(n, np.full(n, 1/n), size=repeats)


def compare(a, b, weights, mask=None, names=("nano", "mixed")):
    """Each row is an episode. Resample whole rows, keeping the two models paired."""
    result = {}
    for k, x in a.items():
        y = b[k]
        valid = np.isfinite(x) & np.isfinite(y)
        if mask is not None:
            valid &= mask
        count = valid.sum(1)
        if not count.sum():
            continue
        diff = np.where(valid, y - x, 0).sum(1)
        r = {"n": int(count.sum()), names[0]: float(x[valid].mean()), names[1]: float(y[valid].mean()),
             "delta": float(diff.sum()/count.sum())}
        if weights is not None:
            totals = weights @ count
            boot = (weights @ diff)[totals > 0] / totals[totals > 0]
            r["ci95_delta"] = np.quantile(boot, [0.025, 0.975]).tolist()
        result[k] = r
    for prefix in ("", "block_"):
        if prefix+"true_energy" in result:
            ratio = {m: float(np.sqrt(result[prefix+"pred_energy"][m] / result[prefix+"true_energy"][m]))
                     for m in names}
            result[prefix+"rms_ratio"] = ratio
    return result


def pose_comparison(pair, real, y, w, mask=None):
    return dict(rollout=compare(*(errors(p, y) for p in pair), w, mask),
                reconstruction=compare(*(errors(p, y) for p in real), w, mask),
                rollout_vs_reconstruction=compare(*(errors(p, r) for p, r in zip(pair, real)), w, mask))


def in_bounds(state):
    return ((state[..., :4] >= 0) & (state[..., :4] <= 512)).all(-1)


def summarize(folder):
    meta = json.loads((folder / "metadata.json").read_text())
    expert, sim = [{k: x.astype(np.float64) for k, x in np.load(folder/f"{name}.npz").items()}
                   for name in ("expert", "sim")]
    for group in (expert, sim):
        assert all(np.isfinite(x).all() for x in group.values())
        assert all(group[m].shape == (2, *group["truth"].shape) for m in ("nano", "mixed"))
    n, s = len(expert["truth"]), len(sim["truth"])
    assert n == len(set(meta["expert_episodes"])) and s == len(set(meta["sim_episodes"]))
    ew, sw = bootstrap_weights(n), bootstrap_weights(s)
    bounds = in_bounds(sim["truth"]) & in_bounds(sim["start"])[:, None]
    contact = sim["contacts"][:, 0] >= 5
    report = dict(expert_episodes=n, simulator_episodes=s, paths=int(bounds.size),
                  endpoints_outside=int((~in_bounds(sim["truth"])).sum()),
                  starts_outside=int((~in_bounds(sim["start"])).sum()),
                  contact_episodes=int(contact.sum()), bootstrap_repeats=len(sw))
    ix, i = {}, 0
    for name, size in meta["groups"].items():
        ix[name] = np.arange(i, i+size)
        i += size
    assert i == sim["truth"].shape[1]
    for k in (10, 30):
        ix[f"cem{k}"] = np.r_[ix[f"cem{k}_nano"], ix[f"cem{k}_mixed"]]

    for j, probe in enumerate(meta["probes"]):
        stats = report[probe] = dict(expert={}, simulator={}, counterfactual={}, sensitivity={})
        for col, h in enumerate(meta["horizons"]):
            def get(suffix):
                return [expert[m+suffix][j, :, col:col+1] for m in ("nano", "mixed")]
            stats["expert"][str(h)] = pose_comparison(get(""), get("_real"), expert["truth"][:, col:col+1], ew)

        pred = [sim[m][j] for m in ("nano", "mixed")]
        real = [sim[m+"_real"][j] for m in ("nano", "mixed")]
        truth = sim["truth"]
        for name, ids in ix.items():
            stats["simulator"][name] = pose_comparison([p[:, ids] for p in pred], [p[:, ids] for p in real],
                                                       truth[:, ids], sw)
            if name == "expert":
                continue
            if name.startswith("perturb_"):
                left, right = ids, np.repeat(ix["expert"], len(ids))
                section = stats["sensitivity"]
            else:
                # Pool within-source pairs equally. Avoid comparing across solver populations.
                batches = np.split(ids, 2) if name in ("cem10", "cem30") else [ids]
                a, b = np.triu_indices(len(batches[0]), 1)
                left, right = [np.concatenate([batch[idx] for batch in batches]) for idx in (a, b)]
                section = stats["counterfactual"]
            values = [effects(p, truth, left, right) for p in pred]
            visible = bounds[:, left] & bounds[:, right]
            section[name] = dict(all=compare(*values, sw), in_bounds=compare(*values, None, visible),
                                 contact=compare(*values, None, contact[:, None]),
                                 reconstruction=compare(*(effects(p, truth, left, right) for p in real), None))
    if (folder / "precision.npz").exists():
        precision = dict(np.load(folder / "precision.npz"))
        cols = precision["columns"]
        assert np.array_equal(cols, np.concatenate([ix["expert"]] + [ix[f"perturb_{v:g}"] for v in meta["sigmas"]]))
        y = sim["truth"][:, cols]
        report["precision_mlp"] = {}
        for name in ("nano", "mixed"):
            pairs = [precision[name + suffix][0].astype(np.float64) for suffix in ("_amp", "_fp32")]
            assert all(np.isfinite(x).all() and x.shape == y.shape for x in pairs)
            result = {}
            for i, sigma in enumerate(meta["sigmas"]):
                left = 1 + i * meta["directions"] + np.arange(meta["directions"])
                result[str(sigma)] = compare(*(effects(p, y, left, [0]) for p in pairs), sw,
                                             names=("amp", "fp32"))
            report["precision_mlp"][name] = result
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    summarize(args.folder)
