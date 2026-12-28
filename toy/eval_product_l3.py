"""Compare three predictors on the same held-out windows and fixed CEM banks."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from cleanjepa.worlds import Grid9PlanningWorld
from cleanjepa.worlds.grid9 import ACTIONS
from small_wm.data import load_level, LEVELS
from small_wm.evaluate import PlannerView
from small_wm.model import SmallWorldModel, count_parameters
from toy.curvature import ProductGeometry
from toy.grid9_product import GridProduct
from toy.grid9_spread import GridEView
from toy.grid9_l3_ranking import encode, endpoint, fit, pixels, probe_data, real_latent, simulate
from toy.pusht_curvature import load_curved

H = [1, 2, 4, 8]


def load_view(kind, seed, args, data):
    if kind == 'product':
        path = args.root/f'l3_s{seed}'/f'epoch{args.epoch}.pt'
    else:
        old = json.loads((args.latents/'meta.json').read_text())['models'][kind+str(seed)]
        path = Path(old['path'])
        assert hashlib.sha256(path.read_bytes()).hexdigest() == old['sha256']
    if kind == 'mixed':
        net, ck = load_curved(path, torch.device('cuda'))
    else:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        net = GridProduct() if kind == 'product' else SmallWorldModel(64,512,1024,2)
        net.load_state_dict(ck['model'],strict=True)
        net = net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
    view = (PlannerView if kind=='nano' else GridEView)(net,True).eval()
    assert ck['amp'] and ck['data_source']==data.source
    for k in ('action_mean','action_std'):
        torch.testing.assert_close(ck[k].cpu(),getattr(data,k).cpu(),rtol=0,atol=0)
    assert [ck['args'][k] for k in ('seed','level','epochs','batch_size')]==[seed,'l3',30,256]
    if kind == 'product':
        assert ck['epoch']==args.epoch and ck['predictor']['name']=='product'
    return view,dict(path=str(path),params=count_parameters(net),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def controls(net, kind, start, actions, truth, original):
    # Change only the update, then also mask curvature features in the new velocity network.
    # In both interventions keep the true encoder and the scoring metric frozen.
    result = {}
    flat = ProductGeometry(32,flat=True).cuda()
    for mode in (['add','flat_features'] if kind=='product' else ['add']):
        x = start
        states = []
        for t,a in enumerate(actions.unbind(1),1):
            with torch.autocast('cuda',dtype=torch.bfloat16):
                if kind == 'mixed':
                    v = net.predictor(torch.cat([x,a],-1)).float()
                else:
                    v = net.predictor(x,a,flat if mode=='flat_features' else net.geometry)
                x = x + v
            if t in H:
                states.append(x)
        y = torch.stack(states,1)
        result[mode] = net.distance(y, truth)
        result[mode+'_change'] = net.distance(y, original)
    return result


def forecast(view, kind, data, sample, decode):
    net = view.model
    z = torch.cat([view.encode_pixels(pixels(data.frames[b]))[:,0]
                   for b in np.array_split(sample['row'],10)])
    ix = sample['index']
    actions = data.actions[sample['start'][:,None]+np.arange(8)]
    torch.testing.assert_close(actions.cpu()*data.action_std + data.action_mean,
                               ACTIONS[sample['moves']].float(),atol=1e-5,rtol=0)
    start = z[ix[:,0]]
    y = view.rollout(start[:,None],actions)[:,H]
    truth = z[ix[:,H]]
    metric = (lambda a,b: (a-b).square().sum(-1)) if kind=='nano' else net.distance
    block = torch.as_tensor(sample['labels'][ix[:,H],2:], device=z.device)
    values = dict(z=z, err=metric(y,truth), copy=metric(start[:,None],truth),
                  motion=metric(y,start[:,None]),
                  probe_error=(decode(y)-block).abs().sum(-1),
                  probe_true=(decode(truth)-block).abs().sum(-1))
    if kind!='nano':
        values.update(controls(net,kind,start,actions,truth,y))
        values['k'] = net.geometry.curvature
    return values


def rank(view, kind, seed, data, world, args):
    z = view.encode_pixels(pixels(world.render()))
    goal = view.encode_pixels(pixels(world.goal_frames()))
    groups = []
    for src in ('nano','E'):
        with np.load(args.bank/f'l3_s{seed}_{src}.npz') as bank:
            actions = torch.from_numpy(bank['actions']).cuda()
            batch,true,discrete,moves = simulate(world,actions,data.action_mean.cuda(),data.action_std.cuda())
            np.testing.assert_array_equal(true.numpy(),bank['truth'])
            np.testing.assert_array_equal(moves.numpy(),bank['moves'])
            scores = {}
            for mode,inputs in [('planner',actions),('discrete',discrete),('real',None)]:
                pred = real_latent(view,batch,50) if inputs is None else endpoint(view,z,inputs)
                cost = view.goal_cost(pred[:,:,None],goal)
                if kind!='product':
                    old = bank[mode][0 if kind=='nano' else 2]
                    np.testing.assert_allclose(cost.cpu().numpy(),old,rtol=1e-4,atol=1e-5)
                scores[mode] = cost
            scores['truth'] = true
            groups.append(scores)
    return {k:torch.cat([g[k] for g in groups],1) for k in groups[0]}


@torch.no_grad()
def evaluate(args):
    args.out.mkdir(exist_ok=True,parents=True)
    data = load_level(LEVELS['l3'],torch.device('cuda'))
    world = Grid9PlanningWorld('l3',50,12,None,0)
    world.reset()
    tr, val, block, _ = probe_data(data,world)
    with np.load(args.bank/'tasks.npz') as bank:
        np.testing.assert_array_equal(bank['probe_train'],tr.numpy())
        np.testing.assert_array_equal(bank['probe_val'],val.numpy())
    sample = dict(np.load(args.latents/'samples.npz'))
    assert len(sample['index']) == 5200
    assert np.isin(sample['start'][:,None]+np.arange(8),val.numpy()).all()
    for seed in args.seeds:
        for kind in args.models:
            key = kind+str(seed)
            view,meta = load_view(kind,seed,args,data)
            decode,meta['val_probe_l1'],_ = fit(view,data,tr,val,block)
            results = forecast(view,kind,data,sample,decode)
            if kind!='product':
                with np.load(args.latents/f'{key}.npz') as ref:
                    for k in ['err','copy','z']:
                        np.testing.assert_allclose(results[k].cpu().numpy(),ref[k],rtol=1e-4,atol=1e-5)
            results.update(rank(view,kind,seed,data,world,args))
            arrays = {k:t.cpu().numpy() for k,t in results.items()}
            assert all(np.isfinite(a).all() for a in arrays.values())
            np.savez_compressed(args.out/f'{key}.npz',**arrays)
            (args.out/f'{key}.json').write_text(json.dumps(meta,indent=2,allow_nan=False))
            print(key,meta['val_probe_l1'],np.sqrt(arrays['err'].sum(0)/arrays['copy'].sum(0)),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bank',type=Path,default=Path('rankingL3.jINp3tXz/results'))
    p.add_argument('--latents',type=Path,default=Path('latentL3.2budQcUw/data'))
    p.add_argument('--seeds',nargs='+',type=int,default=[1,2,3])
    p.add_argument('--models',nargs='+',choices=['mixed','nano','product'],default=['mixed','nano','product'])
    p.add_argument('--epoch',type=int,default=30)
    evaluate(p.parse_args())
