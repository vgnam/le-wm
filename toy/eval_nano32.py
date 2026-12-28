"""Evaluate a size-matched, unmodified NanoJEPA with the same L3 diagnostics."""
import argparse
from pathlib import Path

import numpy as np
import torch
from cleanjepa.worlds import Grid9PlanningWorld
from cleanjepa.worlds.grid9 import ACTIONS
from small_wm.data import LEVELS, load_level
from small_wm.evaluate import PlannerView
from small_wm.model import SmallWorldModel, count_parameters
from toy.eval_general_l3 import ranking, sha, write
from toy.eval_grid9_beam import DiscretePolicy
from toy.eval_product_l3 import forecast
from toy.general_product import FactorGeometry, GoalMetric
from toy.grid9_beam import GridCategorical
from toy.grid9_l3_ranking import fit, probe_data


@torch.inference_mode()
def run(args):
    folder = args.root/'nano32'
    path = folder/'model.pt'
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck['args']
    assert [cfg[k] for k in ('level','seed','epochs','batch_size','latent','enc_hidden','pred_hidden',
                              'sigreg_weight','sigreg_projections')] == ['l3',1,30,256,32,128,256,.025,1024]
    net = SmallWorldModel(32,128,256,2)
    net.load_state_dict(ck['model'], strict=True)
    params = count_parameters(net)
    assert params == 1302784
    # A single flat factor lets the same scoring routines evaluate Euclidean distance.
    net.geometry = FactorGeometry(32, 1)
    net = net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
    view = PlannerView(net, True).eval()
    data = load_level(LEVELS['l3'], torch.device('cuda'))
    assert ck['data_source'] == data.source and ck['amp']
    mean, std = ck['action_mean'].cuda(), ck['action_std'].cuda()
    for key in ['action_mean','action_std']:
        torch.testing.assert_close(ck[key].cpu(),getattr(data,key).cpu(),rtol=0,atol=0)
    world = Grid9PlanningWorld('l3', 50, 12, None, 0)
    world.reset()
    tr, val, block, _ = probe_data(data, world)
    with np.load(args.bank/'tasks.npz') as bank:
        np.testing.assert_array_equal(bank['probe_train'], tr.numpy())
        np.testing.assert_array_equal(bank['probe_val'], val.numpy())
    with np.load(args.latents/'samples.npz') as f:
        sample = dict(f)
    decode, probe, _ = fit(view, data, tr, val, block)
    arrays = forecast(view, 'nano', data, sample, decode)
    arrays.update(ranking(view, GoalMetric(32,1).cuda(), data, world, args))
    arrays = {k:v.cpu().numpy() for k,v in arrays.items()}
    assert all(np.isfinite(a).all() for a in arrays.values())
    np.savez_compressed(folder/'eval.npz', **arrays)
    meta = dict(sha256=sha(path), params=params, val_probe_l1=probe)
    write(folder/'eval.json', meta)
    torch.manual_seed(0)
    solver = GridCategorical(view, ACTIONS, mean, std, memory=False, adaptive=False)
    assert solver.expansions == 8000
    policy = DiscretePolicy(solver, mean, std, 72, torch.device('cuda'))
    result = world.rollout(policy, 25)
    hits = result['success']
    report = dict(model='nano32', seed=1, task_seed=0, sha256=meta['sha256'], protocol=world.protocol,
                  horizon=8, budget=25, samples=200, elites=20, rounds=5, memory=False,
                  results=dict(main=dict(solved=int(hits.sum()), episode_successes=hits.tolist(),
                                         final_l1=float(result['final_l1'].float().mean()))))
    write(args.root/'discrete/nano32.json', report)
    print('FINISHED nano32',meta, 'categorical', int(hits.sum()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--bank', type=Path, default=Path('rankingL3.jINp3tXz/results'))
    p.add_argument('--latents', type=Path, default=Path('latentL3.2budQcUw/data'))
    p.add_argument('--seed', type=int, choices=[1], default=1)
    run(p.parse_args())
