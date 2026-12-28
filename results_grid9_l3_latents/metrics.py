"""Measure neighborhood structure and drift before any projection."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from project import metric

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
samples = np.load(DATA/'samples.npz')
labels = samples['labels']
tracks = labels[samples['index']]
push = (np.diff(tracks[...,2:],axis=1)!=0).any(-1).cumsum(1)[:,[0,1,3,7]]>0
agent, block = (cdist(y,y,metric='cityblock') for y in np.split(labels,2,axis=1))


def mean_rows(values):
    return np.mean(np.asarray(values,dtype=float),axis=0).tolist()


def neighbors(d):
    np.fill_diagonal(d,np.inf)
    return np.argpartition(d,9,axis=1)[:,:10]


def describe(ix):
    def report(x):
        return dict(man_hops=float(x.mean()), exact=float((x==0).mean()))
    return {name:report(np.take_along_axis(matrix,ix,axis=1)) for name,matrix in
            [('agent',agent),('block',block)]}


def score(key,seed):
    a = np.load(DATA/f'{key}{seed}.npz')
    x,k = a['z'],a['k']
    dist = metric(x,k)
    ix = neighbors(dist)
    result = dict(nn=describe(ix), ratios={}, rms={})
    for name,mask in [('all',np.ones_like(push)),('push',push),('no_push',~push)]:
        err = (a['err'].astype(float)*mask).sum(0)
        result['ratios'][name] = np.sqrt(err/(a['copy'].astype(float)*mask).sum(0)).tolist()
        result['rms'][name] = np.sqrt(err/mask.sum(0)).tolist()
    if key=='mixed':
        flat = neighbors(cdist(x,x))
        result['overlap'] = float((flat[:,:,None]==ix[:,None,:]).any(2).mean())
        result['blocks'] = [dict(k=float(ki), **describe(neighbors(metric(b,[ki]))))
                            for b,ki in zip(np.split(x,8,axis=1),k)]
    # Cross-check the stereographic formula against the saved torch errors.
    y = x[samples['index'][samples['display']][:,[1,2,4,8]]]
    for j in range(4):
        p = np.concatenate([y[:,j],a['pred'][:,j]])
        err = metric(p,k)[:len(y),len(y):].diagonal()**2
        np.testing.assert_allclose(err,a['err'][samples['display'],j],rtol=3e-5,atol=2e-6)
    return result


if __name__ == '__main__':
    base = {name:float(d.sum()/(len(d)*(len(d)-1))) for name,d in [('agent',agent),('block',block)]}
    result=dict(random_hops=base, n_push=push.sum(0).tolist(), n_display_push=push[samples['display']].sum(0).tolist())
    for key in ['nano','mixed']:
        stats = [score(key,s) for s in (1,2,3)]
        mean = dict(ratios={name:mean_rows([r['ratios'][name] for r in stats]) for name in stats[0]['ratios']},
                    nn={name:{m:mean_rows([r['nn'][name][m] for r in stats]) for m in ['exact','man_hops']}
                        for name in ['agent','block']})
        if key=='mixed':
            mean['overlap']=mean_rows([r['overlap'] for r in stats])
            mean['blocks']={name:mean_rows([[b[name]['man_hops'] for b in r['blocks']] for r in stats])
                            for name in ['agent','block']}
        result[key]=dict(mean=mean,seeds=stats)
        print(key,mean)
    (ROOT/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False))
