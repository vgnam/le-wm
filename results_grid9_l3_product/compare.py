"""Rebuild paired comparisons from the original and new L3 output files."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from results_grid9_l3_ranking.summarize import metrics
from results_grid9_l3_latents.project import metric

E_ROOT = ROOT.parent/'results_grid9_e32'
LATENTS = ROOT.parent/'results_grid9_l3_latents'/'data'
RANK = ROOT.parent/'results_grid9_l3_ranking'/'raw'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def plan(key, seed):
    name = f'l3_s{seed}'
    if key == 'nano':
        return read(E_ROOT/'references.json')['nano'][name]
    return read((ROOT if key=='product' else E_ROOT)/name/'planning.json')


def summaries(keys, seeds):
    with np.load(LATENTS/'samples.npz') as sample:
        tracks = sample['labels'][sample['index']]
        labels = sample['labels']
        episodes = sample['episode']
    assert len(tracks)==5200 and len(labels)==1703
    push = (np.diff(tracks[:,:,2:],axis=1)!=0).any(-1).cumsum(1)[:,[0,1,3,7]] > 0
    assert push.sum(0).tolist()==[345,596,1036,1708]
    truth = []
    for s in seeds:
        banks = [np.load(RANK/f'l3_s{s}_{model}.npz')['truth'] for model in ('nano','E')]
        truth.append(np.concatenate(banks,axis=1))
    truth = np.stack(truth)
    report = dict(seeds=seeds, horizons=[1,2,4,8], windows=len(tracks),
                  pushes=push.sum(0).tolist(),models={},paired={})
    plan_scores = {}
    episode_rms = {}
    ref = plan('mixed',1)
    for key in keys:
        arrays = []
        per_seed = []
        for s in seeds:
            metadata = read(ROOT/'eval'/f'{key}{s}.json')
            if key == 'product':
                ck = ROOT/f'l3_s{s}'/'epoch30.pt'
                assert hashlib.sha256(ck.read_bytes()).hexdigest() == metadata['sha256']
                log = [json.loads(line) for line in (ck.parent/'metrics.jsonl').read_text().splitlines()]
                assert [r['epoch'] for r in log] == list(range(1,31))
                assert read(ck.parent/'config.json')['steps_per_epoch']==207
            else:
                assert metadata['sha256']==read(LATENTS/'meta.json')['models'][key+str(s)]['sha256']
            with np.load(ROOT/'eval'/f'{key}{s}.npz') as data:
                arrays.append(dict(data))
            run = plan(key,s)
            for field in ('env','planner','num_eval','horizon','budget','num_samples','n_steps',
                          'topk','seed','level','walk','min_dist'):
                assert run['config'][field] == ref['config'][field]
            assert run['config']['train']['data_source']==ref['config']['train']['data_source']
            model_cfg = run['config']['model']
            assert [model_cfg[field] for field in ('seed','epochs','batch_size','latent')] == [
                s,30,256,64 if key=='nano' else 32]
            assert len(run['episode_successes'])==50
            assert abs(np.mean(run['episode_successes'])-run['metrics']['success_rate']) < 1e-6
            for field in ('random/success_rate','goal_distance'):
                assert abs(run['metrics'][field]-ref['metrics'][field]) < 1e-6
            z = arrays[-1]['z']
            d = metric(z,arrays[-1]['k']) if key!='nano' else cdist(z,z)
            np.fill_diagonal(d,np.inf)
            ix = np.argpartition(d,9,axis=1)[:,:10]
            same = (labels[ix,2:]==labels[:,None,2:]).all(-1).mean()
            per_seed.append(dict(seed=s,solved=int(sum(run['episode_successes'])),**run['metrics'],
                                 nn_same_block=float(same),**metadata))
        arrays = {k:np.stack([a[k] for a in arrays]) for k in arrays[0]}
        np.testing.assert_array_equal(arrays['truth'],truth)
        rollout = {}
        for group,mask in [('all',np.ones_like(push)),('push',push),('other',~push)]:
            den = (arrays['copy']*mask).sum(1,dtype=float)
            out = {}
            for name in ('err','add','flat_features'):
                if name in arrays:
                    out[name] = np.sqrt((arrays[name]*mask).sum(1,dtype=float)/den).tolist()
            for name in ('probe_true','probe_error'):
                out[name] = ((arrays[name]*mask).sum(1)/mask.sum(0)).tolist()
            # On a real push, is the forecast closer to the encoded end frame
            # than to the encoded starting frame? This uses no fitted probe.
            if group=='push':
                closer = arrays['err'] < arrays['motion']
                out['nearer_end'] = ((closer*mask).sum(1)/mask.sum(0)).tolist()
            rollout[group] = out
        rank = {}
        plan_scores[key] = {'success':np.array([plan(key,s)['episode_successes'] for s in seeds],float)}
        for mode in ('planner','discrete','real'):
            scores = metrics(arrays[mode][None],truth)
            rank[mode] = {k:v[0].mean(1).tolist() for k,v in scores.items()}
            for k,v in scores.items():
                plan_scores[key][mode+'_'+k] = v[0]
        ep,ind = np.unique(episodes,return_inverse=True)
        assert len(ep)==100
        episode_rms[key] = {k:np.stack([np.bincount(ind.ravel(),weights=row[:,-1]) for row in arrays[k]])
                            for k in ['err','copy']}
        report['models'][key]=dict(checkpoints=per_seed,rollout=rollout,ranking=rank)
        print(key,'solved', [r['solved'] for r in per_seed], 'probe',np.mean([r['val_probe_l1'] for r in per_seed]),
              'nn',np.mean([r['nn_same_block'] for r in per_seed]))
        for group,roll in rollout.items():
            print(group,{k:np.round(np.mean(v,axis=0),4).tolist() for k,v in roll.items()})
        for mode,rr in rank.items():
            print(mode,{k:round(float(np.mean(v)),5) for k,v in rr.items()})
    if 'product' in keys:
        rng = np.random.default_rng(2026)
        task_w = rng.multinomial(50,np.full(50,.02),size=10000)/50
        episode_w = rng.multinomial(100,np.full(100,.01),size=10000)
        def rms(name, weights):
            v = episode_rms[name]
            return np.sqrt((weights @ v['err'].T)/(weights @ v['copy'].T)).mean(-1)
        for base in ('mixed','nano'):
            diffs = {}
            for k,values in plan_scores['product'].items():
                delta=(values-plan_scores[base][k]).mean(0)
                diffs[k]=dict(delta=float(delta.mean()),ci95=np.quantile(task_w@delta,[.025,.975]).tolist())
            diff = rms('product',episode_w)-rms(base,episode_w)
            diffs['h8'] = dict(delta=float(rms('product',np.ones(100))-rms(base,np.ones(100))),
                               ci95=np.quantile(diff,[.025,.975]).tolist())
            report['paired']['product_minus_'+base]=diffs
            print('vs',base,diffs['success'],diffs['h8'])
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seeds',type=int,nargs='+',default=[1,2,3])
    p.add_argument('--references-only',action='store_true')
    args=p.parse_args()
    keys=['mixed','nano'] if args.references_only else ['mixed','nano','product']
    report=summaries(keys,args.seeds)
    if not args.references_only and args.seeds==[1,2,3]:
        (ROOT/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))
