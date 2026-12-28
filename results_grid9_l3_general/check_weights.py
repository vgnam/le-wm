"""Recompute per-task goal weights and inspect gates without simulator access."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from toy.general_product import GoalMetric, SharedDynamics, make_geometry


@torch.inference_mode()
def audit(k, sample):
    folder = ROOT/f'k{k}'
    path = folder/'epoch30.pt'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    bundle = torch.load(folder/'metric.pt', map_location='cpu', weights_only=False)
    assert bundle['model_sha'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert ck['geometry']['blocks'] == k == bundle['blocks']
    geom = make_geometry(32, k, ck['geometry'].get('widths'))
    predictor = SharedDynamics()
    metric = GoalMetric(32, k)
    for name, obj in [('geometry.', geom), ('predictor.', predictor)]:
        obj.load_state_dict({key[len(name):]: x for key,x in ck['model'].items() if key.startswith(name)}, strict=True)
    metric.load_state_dict(bundle['head'], strict=True)
    with np.load(folder/'eval.npz') as f:
        z = torch.from_numpy(f['z'])
        torch.testing.assert_close(geom.curvature, torch.from_numpy(f['k']))
        query = torch.from_numpy(f['weights'])
    # Use the actual B=50 planner inputs. Other BF16 encoder batch sizes can
    # produce slightly different latent coordinates even for the same image.
    with np.load(folder/'queries.npz') as tasks:
        x0, goal = torch.from_numpy(tasks['start']), torch.from_numpy(tasks['goal'])
    assert x0.shape == goal.shape == (50, 32)
    again = metric.weights(metric.features(x0, goal, geom))
    torch.testing.assert_close(again, query, rtol=1e-4, atol=1e-5)
    ix = sample['index']
    start, end = z[ix[:, 0]], z[ix[:, 1]]
    moves = torch.tensor([[0,0],[-1,0],[1,0],[0,-1],[0,1]], dtype=torch.float)
    actions = (moves[sample['moves'][:,0]] - ck['action_mean']) / ck['action_std']
    v, gates = predictor(start, actions, geom, return_gate=True)
    predicted = geom.advance(start, v)
    assert predicted.isfinite().all() and gates.shape == (5200, k)
    assert (metric.scale2 > 0).all()
    weights = metric.weights(metric.features(start[:64], end[:64], geom))
    assert torch.allclose(weights.sum(1), torch.ones(64))
    assert torch.allclose(metric(start[:64], end[:64], end[:64,None], geom), torch.zeros(64, 1))
    return dict(checked_queries=len(again), zero_gate_fraction=float((gates == 0).float().mean()),
                mean_gate=float(gates.mean()), scale2=metric.scale2.tolist(),
                avg_query_max=float(query.max(1).values.mean()),
                task_weight_std=float(query.std(0, unbiased=False).mean()),
                curvature=geom.curvature.tolist())


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--blocks', nargs='+', type=int, default=[1,2,4,8,16])
    args = p.parse_args()
    torch.set_num_threads(2)
    with np.load(ROOT.parent/'results_grid9_l3_latents/data/samples.npz') as data:
        result = {f'k{k}':audit(k, data) for k in args.blocks}
    print(result)
    if len(result) == 5:
        (ROOT/'checks.json').write_text(json.dumps(result, indent=2, allow_nan=False))
