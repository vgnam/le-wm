"""Fit all projections on GX10. Input data from extract.py."""
from pathlib import Path
import json
import time
import warnings

import numpy as np
import scipy
from scipy.spatial.distance import cdist
import sklearn
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = Path(__file__).resolve().parent / 'data'
FIXED = 42


def metric(x, ks):
    # Same stereographic convention as toy.curvature.block_dist2, using
    # double precision and actual lengths, not squared costs, for both reducers.
    total = np.zeros((len(x), len(x)), dtype=np.float64)
    for b,k in zip(np.split(x.astype(np.float64),len(ks),axis=1),ks):
        scale = np.maximum(1 + float(k)/4 * (b*b).sum(1), 1e-6)
        d = cdist(b,b) / np.sqrt(scale[:,None]*scale[None,:])
        f = np.sqrt(abs(float(k))) / 2
        if k > 0:
            d = np.arcsin(np.minimum(f*d, 1-1e-7)) / f
        elif k < 0:
            d = np.arcsinh(f*d) / f
        total += d*d
    return np.sqrt(total).astype(np.float32)


def fit(name, x, ks, out, stats, compare=False):
    import umap
    start = time.time()
    # One copy of a given latent per fit, including repeat visits during rollout.
    u, inverse = np.unique(x.reshape(-1,x.shape[-1]),axis=0,return_inverse=True)
    ix = inverse.reshape(x.shape[:-1])
    pca = PCA(n_components=2, svd_solver='full')
    xy = pca.fit_transform(u)
    out[name+'_pca'] = xy[ix]
    stats[name] = dict(unique=len(u), explained=pca.explained_variance_ratio_.tolist())
    d = metric(u,ks)
    assert np.isfinite(d).all() and np.max(np.diag(d)) == 0
    init = (xy / xy[:,0].std() * 1e-4).astype('float32')
    for suffix,dist in [('',d)] + ([('_euclid',metric(u,[0]))] if compare else []):
        if suffix:
            out[name+suffix+'_pca'] = xy[ix]
        coords = TSNE(n_components=2, metric='precomputed', init=init.copy(),
                      perplexity=30, max_iter=1000, random_state=FIXED, n_jobs=1,
                      learning_rate='auto').fit_transform(dist.copy())
        out[name+suffix+'_tsne'] = coords[ix]
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore',message='using precomputed metric.*')
            coords = umap.UMAP(n_components=2, metric='precomputed', n_neighbors=15,
                         min_dist=0.1, random_state=FIXED, n_jobs=1,
                         init='spectral').fit_transform(dist.copy())
        out[name+suffix+'_umap'] = coords[ix]
    print(name, len(u), round(time.time()-start,1), 's',flush=True)


def run(seed):
    import umap
    sample = np.load(ROOT/'samples.npz')
    ix, display = sample['sample'], sample['display']
    stats = dict(versions=dict(sklearn=sklearn.__version__,numpy=np.__version__,
                               scipy=scipy.__version__,umap=umap.__version__))
    out = {}
    for key in ['nano','mixed']:
        with np.load(ROOT/f'{key}{seed}.npz') as f:
            z, k, p = f['z'], f['k'], f['pred']
        fit(key,z[ix],k,out,stats,compare=key=='mixed')
        truth = z[sample['index'][display][:,[1,2,4,8]]]
        fit(key+'_roll',np.stack([truth,p]),k,out,stats)
        if key == 'mixed':
            for i,b in enumerate(np.split(z[ix],8,axis=1)):
                fit('b'+str(i), b, [k[i]],out,stats)
    assert all(np.isfinite(arr).all() for arr in out.values())
    np.savez_compressed(ROOT/f'coords{seed}.npz', **out)
    (ROOT/f'fit{seed}.json').write_text(json.dumps(stats,indent=2))
    print('Finished',seed,flush=True)


if __name__ == '__main__':
    import sys
    for s in sys.argv[1:] or [1,2,3]:
        run(int(s))
