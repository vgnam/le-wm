"""Score all seven frozen models with the same categorical CEM on L3."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from cleanjepa.worlds import Grid9PlanningWorld
from cleanjepa.worlds.grid9 import ACTIONS, to_discrete
from small_wm.evaluate import PlannerView
from small_wm.model import SmallWorldModel
from toy.curvature import ProductGeometry
from toy.eval_grid9_beam import DiscretePolicy
from toy.general_product import GoalMetric
from toy.grid9_beam import GridCategorical
from toy.grid9_general import GeneralGrid
from toy.pusht_curvature import load_curved


class ConditionalCategorical(GridCategorical):
    head = None

    def search(self, start, goal, weights, allowed):
        if self.head is not None:
            features = self.head.features(start, goal, self.geometry)
            weights = self.head.weights(features) / self.head.scale2
        return super().search(start, goal, weights, allowed)


def restore(root, key, seed):
    name = f'l3_s{seed}'
    head = None
    if key == 'mixed':
        path = Path('grid9E32.YsqaIwTS/runs')/name/'epoch30.pt'
        net, ck = load_curved(path, torch.device('cuda'))
    else:
        path = Path('runs')/name/'model.pt' if key == 'nano' else root/key/name/'epoch30.pt'
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if key == 'nano':
            net = SmallWorldModel(64, 512, 1024, 2)
        else:
            k = ck['geometry']['blocks']
            assert ck['epoch'] == 30 and key == f'k{k}'
            net = GeneralGrid(blocks=k, widths=ck['geometry']['widths']) if 'widths' in ck['geometry'] else GeneralGrid(blocks=k)
            calibrated = torch.load(path.parent/'metric.pt', map_location='cpu', weights_only=False)
            assert calibrated['model_sha'] == hashlib.sha256(path.read_bytes()).hexdigest()
            head = GoalMetric(32, k)
            head.load_state_dict(calibrated['head'], strict=True)
            head = head.eval().requires_grad_(False).cuda()
        net.load_state_dict(ck['model'], strict=True)
        if key == 'nano':
            # Only the categorical solver reads this flat scoring adapter.
            net.geometry = ProductGeometry(64, blocks=1, flat=True)
        net = net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
    assert ck['amp'] and [ck['args'][k] for k in ('seed','level','epochs','batch_size')] == [seed,'l3',30,256]
    return PlannerView(net, True).eval(), ck, head, hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def run(root, out, keys, seed):
    out.mkdir(exist_ok=True, parents=True)
    for key in keys:
        view, ck, head, digest = restore(root, key, seed)
        mean, std = ck['action_mean'].cuda(), ck['action_std'].cuda()
        reports = {}
        variants = [('main',head)]
        if head is not None and view.model.geometry.blocks > 1:
            variants.append(('equal',None))
        for mode, scoring in variants:
            torch.manual_seed(0)
            world = Grid9PlanningWorld('l3', 50, 12, None, 0)
            solver = ConditionalCategorical(view, ACTIONS, mean, std, memory=False, adaptive=False)
            solver.head = scoring
            assert solver.expansions == 8000
            assert torch.equal(to_discrete((solver.actions*std+mean).cpu()), torch.arange(5))
            policy = DiscretePolicy(solver, mean, std, 72, torch.device('cuda'))
            result = world.rollout(policy, 25)
            hits = result['success']
            assert len(hits) == 50
            reports[mode] = dict(solved=int(hits.sum()), episode_successes=hits.tolist(),
                                 final_l1=float(result['final_l1'].float().mean()))
            print(key, mode, int(hits.sum()), reports[mode]['final_l1'], flush=True)
        report = dict(model=key, seed=seed, task_seed=0, sha256=digest, protocol=world.protocol, horizon=8,
                      budget=25, samples=200, elites=20, rounds=5, memory=False, results=reports)
        (out/f'{key}.json').write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--models', nargs='+', default=['mixed','nano','k1','k2','k4','k8','k16'])
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    run(args.root, args.out, args.models, args.seed)
