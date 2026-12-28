"""Control for scale normalization and export the exact planner query latents."""
import argparse
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from cleanjepa.planners import cem
from cleanjepa.worlds import Grid9PlanningWorld
from small_wm import evaluate
from toy.eval_general_discrete import restore
from toy.general_planning import conditional_costs
from toy.grid9_general import GeneralGrid
from toy.grid9_l3_ranking import pixels
from toy.grid9_spread import GridEView


@torch.no_grad()
def run(root, k, seed):
    key = f'k{k}'
    folder = root/key/f'l3_s{seed}'
    view, ck, head, digest = restore(root, key, seed)
    world = Grid9PlanningWorld('l3', 50, 12, None, 0)
    world.reset()
    x = view.encode_pixels(pixels(world.render()))[:, 0]
    goal = view.encode_pixels(pixels(world.goal_frames()))[:, 0]
    g = view.model.geometry
    weights = head.weights(head.features(x, goal, g))
    with np.load(folder/'eval.npz') as data:
        np.testing.assert_allclose(weights.cpu().numpy(), data['weights'], atol=1e-6, rtol=1e-5)
    np.savez_compressed(folder/'queries.npz', start=x.cpu().numpy(), goal=goal.cpu().numpy())
    # Zero the logits of this in-memory copy only. Keep scale and checkpoint.
    head.score[-1].weight.zero_()
    torch.testing.assert_close(head.weights(head.features(x, goal, g)), torch.ones_like(weights)/k)
    target = folder/'normalized.json'
    kwargs = dict(blocks=k)
    if 'widths' in ck['geometry']:
        kwargs['widths'] = ck['geometry']['widths']
    with patch.object(evaluate, 'SmallWorldModel', partial(GeneralGrid, **kwargs)), \
            patch.object(evaluate, 'PlannerView', GridEView), \
            patch.object(cem, 'rollout_costs', conditional_costs(head)):
        evaluate.main(['--ckpt', str(folder/'epoch30.pt'), '--out', str(target)])
    report = json.loads(target.read_text())
    report['config']['model'].update(name='grid9_shared', blocks=k, cost='uniform_normalized', sha256=digest)
    target.write_text(json.dumps(report, indent=2, allow_nan=False))
    print('SCALE', k, sum(report['episode_successes']), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--blocks', type=int, required=True)
    p.add_argument('--seed', type=int, default=1)
    args = p.parse_args()
    run(args.root, args.blocks, args.seed)
