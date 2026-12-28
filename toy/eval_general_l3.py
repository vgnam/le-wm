"""Paired CEM planning and offline diagnostics for a frozen L3 factorization."""
import argparse
import hashlib
import json
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from cleanjepa.planners import cem
from cleanjepa.worlds import Grid9PlanningWorld
from small_wm import evaluate
from small_wm.data import LEVELS, load_level
from small_wm.model import count_parameters

from toy.eval_product_l3 import forecast
from toy.general_planning import calibrate, conditional_costs
from toy.grid9_general import GeneralGrid
from toy.grid9_l3_ranking import endpoint, fit, pixels, probe_data, real_latent, simulate
from toy.grid9_spread import GridEView


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(folder, blocks, head, widths=None):
    factory = partial(GeneralGrid, blocks=blocks, widths=widths)
    ctx = patch.object(cem, 'rollout_costs', conditional_costs(head)) if head is not None else nullcontext()
    target = folder / ('planning.json' if head is not None else 'equal.json')
    with patch.object(evaluate, 'SmallWorldModel', factory), patch.object(evaluate, 'PlannerView', GridEView), ctx:
        evaluate.main(['--ckpt', str(folder/'epoch30.pt'), '--out', str(target)])
    result = json.loads(target.read_text())
    assert len(result['episode_successes']) == 50
    result['config']['model'].update(name='grid9_shared', blocks=blocks,
                                     cost='conditioned' if head is not None else 'sum')
    write(target, result)
    return result['episode_successes']


@torch.no_grad()
def ranking(view, head, data, world, args):
    start = view.encode_pixels(pixels(world.render()))
    goal = view.encode_pixels(pixels(world.goal_frames()))
    geom = view.model.geometry
    weights = head.weights(head.features(start[:, 0], goal[:, 0], geom))
    groups = []
    for src in ('nano', 'E'):
        with np.load(args.bank/f'l3_s{args.seed}_{src}.npz') as bank:
            actions = torch.from_numpy(bank['actions']).cuda()
            batch, true, discrete, moves = simulate(world, actions, data.action_mean.cuda(), data.action_std.cuda())
            np.testing.assert_array_equal(true.numpy(), bank['truth'])
            np.testing.assert_array_equal(moves.numpy(), bank['moves'])
        scores = {'truth': true}
        for mode, inputs in [('planner', actions), ('discrete', discrete), ('real', None)]:
            pred = real_latent(view, batch, 50) if inputs is None else endpoint(view, start, inputs)
            scores[mode] = head(start[:, 0], goal[:, 0], pred, geom)
            scores['equal_'+mode] = view.goal_cost(pred[:, :, None], goal)
            if geom.blocks == 1:
                torch.testing.assert_close(scores[mode], scores['equal_'+mode], rtol=0, atol=0)
        groups.append(scores)
    return dict(weights=weights, **{k: torch.cat([g[k] for g in groups], 1) for k in groups[0]})


@torch.no_grad()
def diagnostics(view, head, data, args):
    world = Grid9PlanningWorld('l3', 50, 12, None, 0)
    world.reset()
    tr, val, block, _ = probe_data(data, world)
    with np.load(args.bank/'tasks.npz') as bank:
        np.testing.assert_array_equal(bank['probe_train'], tr.numpy())
        np.testing.assert_array_equal(bank['probe_val'], val.numpy())
    with np.load(args.latents/'samples.npz') as f:
        sample = dict(f)
    assert len(sample['index']) == 5200
    assert np.isin(sample['start'][:, None]+np.arange(8), val.numpy()).all()
    decode, probe, _ = fit(view, data, tr, val, block)
    result = forecast(view, 'shared', data, sample, decode)
    result.update(ranking(view, head, data, world, args))
    arrays = {k: t.cpu().numpy() for k, t in result.items()}
    assert all(np.isfinite(a).all() for a in arrays.values())
    return arrays, probe


def main(args):
    folder = args.root/f'k{args.blocks}'/f'l3_s{args.seed}'
    path = folder/'epoch30.pt'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert ck['epoch'] == 30 and ck['geometry']['blocks'] == args.blocks and ck['amp']
    assert [ck['args'][k] for k in ('seed','level','epochs','batch_size','latent')] == [args.seed,'l3',30,256,32]
    assert ck['predictor']['name'] == 'shared'
    data = load_level(LEVELS['l3'], torch.device('cuda'))
    assert ck['data_source'] == data.source
    for key in ('action_mean', 'action_std'):
        torch.testing.assert_close(ck[key].cpu(), getattr(data,key).cpu(), rtol=0, atol=0)
    widths = ck['geometry'].get('widths')
    net = GeneralGrid(blocks=args.blocks, widths=widths)
    params = count_parameters(net)
    net.load_state_dict(ck['model'], strict=True)
    net = net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
    view = GridEView(net, True).eval()
    head, info = calibrate(view, data, args.seed)
    print('Calibration', info, flush=True)
    torch.save(dict(head=head.state_dict(), config=info, blocks=args.blocks, model_sha=sha(path)), folder/'metric.pt')
    write(folder/'calibration.json', info)
    arrays, probe = diagnostics(view, head, data, args)
    np.savez_compressed(folder/'eval.npz', **arrays)
    solve = plan(folder, args.blocks, head, widths)
    plain = plan(folder, args.blocks, None, widths)
    if args.blocks == 1:
        assert solve == plain
    meta = dict(sha256=sha(path), metric_sha256=sha(folder/'metric.pt'), params=params,
                metric_params=info['params'], val_probe_l1=probe, solved=int(sum(solve)), equal=int(sum(plain)),
                h8=float(np.sqrt(arrays['err'][:, -1].sum()/arrays['copy'][:, -1].sum())))
    write(folder/'eval.json', meta)
    print('FINISHED', args.blocks, meta, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--blocks', type=int, required=True)
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--bank', type=Path, default=Path('rankingL3.jINp3tXz/results'))
    p.add_argument('--latents', type=Path, default=Path('latentL3.2budQcUw/data'))
    main(p.parse_args())
