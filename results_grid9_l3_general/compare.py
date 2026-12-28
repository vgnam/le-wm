"""Rebuild the L3 K sweep and matched seed-1 controls. No GPU required."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from results_grid9_l3_product.compare import plan, read, LATENTS, RANK
from results_grid9_l3_ranking.summarize import metrics

REFERENCE = ROOT.parent / 'results_grid9_l3_product/eval'
KS = (1, 2, 4, 8, 16)


def verify_plan(run, reference, dim):
    cfg = run['config']
    for key in ('env', 'planner', 'num_eval', 'horizon', 'budget', 'num_samples', 'n_steps',
                'topk', 'seed', 'level', 'walk', 'min_dist'):
        assert cfg[key] == reference['config'][key]
    assert cfg['train']['data_source'] == reference['config']['train']['data_source']
    for key in ('random/success_rate', 'goal_distance'):
        assert abs(run['metrics'][key] - reference['metrics'][key]) < 1e-6
    assert [cfg['model'][k] for k in ('seed','epochs','batch_size','latent')] == [1,30,256,dim]
    success = np.array(run['episode_successes'], dtype=float)
    assert success.shape == (50,) and abs(success.mean() - run['metrics']['success_rate']) < 1e-6
    return success


def load(key):
    if key in ('mixed', 'nano'):
        run = plan(key, 1)
        meta = read(REFERENCE/f'{key}1.json')
        assert meta['sha256'] == read(LATENTS/'meta.json')['models'][key+'1']['sha256']
        return run, None, meta, dict(np.load(REFERENCE/f'{key}1.npz'))
    folder = ROOT / key
    if key == 'nano32':
        meta = read(folder/'eval.json')
        assert hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest() == meta['sha256']
        records = [json.loads(s) for s in (folder/'metrics.jsonl').read_text().splitlines()]
        assert [r['epoch'] for r in records] == list(range(1,31))
        assert meta['params'] == 1302784
        return read(folder/'planning.json'), None, meta, dict(np.load(folder/'eval.npz'))
    k = int(key[1:])
    meta = read(folder/'eval.json')
    for field, fname in [('sha256','epoch30.pt'), ('metric_sha256','metric.pt')]:
        assert hashlib.sha256((folder/fname).read_bytes()).hexdigest() == meta[field]
    records = [json.loads(s) for s in (folder/'metrics.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in records] == list(range(1,31))
    cfg = read(folder/'config.json')
    assert cfg['steps_per_epoch'] == 207 and cfg['valid'] == [53100,52200,50400,46800]
    assert cfg['parameters'] == meta['params'] == 1302609 + k
    assert cfg['geometry']['blocks'] == k
    assert cfg['predictor']['params'] == 83313
    calibration = read(folder/'calibration.json')
    assert calibration['epochs'] == (0 if k == 1 else 30)
    if k > 1:
        assert calibration['train_windows'] == 46800 and len(calibration['history']) == 30
    run, plain = read(folder/'planning.json'), read(folder/'equal.json')
    info = dict(np.load(folder/'eval.npz'))
    assert all(np.isfinite(v).all() for v in info.values())
    assert info['weights'].shape == (50, k)
    np.testing.assert_allclose(info['weights'].sum(1), 1, atol=1e-6)
    np.testing.assert_allclose(records[-1]['curvature'], info['k'], atol=1e-7)
    if k == 1:
        assert run['episode_successes'] == plain['episode_successes']
        for field in ('planner', 'discrete', 'real'):
            np.testing.assert_array_equal(info[field], info['equal_'+field])
    meta['seconds_train'] = sum(r['seconds'] for r in records)
    meta['rank'] = records[-1]['val_effective_rank']
    return run, plain, meta, info


def categorical(key, digest):
    report = read(ROOT/'discrete'/f'{key}.json')
    assert report['model'] == key and report['sha256'] == digest
    assert [report[k] for k in ['seed','task_seed','horizon','budget','samples','elites','rounds','memory']] == [
        1,0,8,25,200,20,5,False]
    plans = report['results']
    for variant in plans.values():
        assert len(variant['episode_successes']) == 50
        assert sum(variant['episode_successes']) == variant['solved']
    if key == 'mixed':
        old = read(ROOT.parent/'results_grid9_l3_discrete/l3_s1_t0_cat.json')
        assert old['episode_successes'] == plans['main']['episode_successes']
    return plans


def compare(ks, partial=False):
    with np.load(LATENTS/'samples.npz') as sample:
        tracks = sample['labels'][sample['index']]
        _, epi = np.unique(sample['episode'], return_inverse=True)
    pushing = np.any(np.diff(tracks[:, :, 2:], axis=1) != 0, axis=-1).cumsum(1)[:, [0,1,3,7]] > 0
    assert pushing.sum(0).tolist() == [345,596,1036,1708]
    truth = np.concatenate([np.load(RANK/f'l3_s1_{src}.npz')['truth'] for src in ('nano','E')], axis=1)
    eligible = int((truth.min(1) == 0).sum())
    rng = np.random.default_rng(2026)
    weights = rng.multinomial(50, np.full(50,.02), size=10000)/50
    ep_weights = rng.multinomial(100, np.full(100,.01), size=10000)
    ref = plan('mixed', 1)
    runs, by_task, by_episode = {}, {}, {}
    keys = ['mixed', 'nano']
    if not partial or (ROOT/'nano32/eval.json').exists():
        keys.append('nano32')
    for key in keys + [f'k{k}' for k in ks]:
        run, equal, meta, a = load(key)
        np.testing.assert_array_equal(a['truth'], truth)
        solved = verify_plan(run, ref, 64 if key == 'nano' else 32)
        by_task[key] = solved
        r = runs[key] = dict(solved=int(solved.sum()), success=float(solved.mean()),
                             final_l1=run['metrics']['final_l1'], metadata=meta)
        if not partial or (ROOT/'discrete'/f'{key}.json').exists():
            r['categorical'] = categorical(key, meta['sha256'])
            print(key, 'categorical', {v:s['solved'] for v,s in r['categorical'].items()})
        if equal is not None:
            s = verify_plan(equal, ref, 32)
            assert meta['solved'] == solved.sum() and meta['equal'] == s.sum()
            by_task[key+'_equal'] = s
            normalized = ROOT/key/'normalized.json'
            if not partial or normalized.exists():
                control = read(normalized)
                assert control['config']['model']['sha256'] == meta['sha256']
                by_task[key+'_normalized'] = verify_plan(control, ref, 32)
                r['normalized_solved'] = int(by_task[key+'_normalized'].sum())
            w = a['weights']
            r.update(equal_solved=int(s.sum()), equal_final_l1=equal['metrics']['final_l1'],
                     effective_k=float((1/(w*w).sum(1)).mean()), mean_weights=w.mean(0).tolist(),
                     weight_std=w.std(0).tolist(), curvature=a['k'].tolist())
        for label, mask in [('all',np.ones_like(pushing)), ('push',pushing), ('no_push',~pushing)]:
            r[label] = dict(relative_rmse=np.sqrt((a['err']*mask).sum(0,dtype=float)/
                                                   (a['copy']*mask).sum(0,dtype=float)).tolist(),
                            predicted_probe=((a['probe_error']*mask).sum(0)/mask.sum(0)).tolist(),
                            closer_to_end=(((a['err']<a['motion'])*mask).sum(0)/mask.sum(0)).tolist())
        by_episode[key] = np.stack([np.bincount(epi.ravel(), weights=a[m][:,-1]) for m in ('err','copy')])
        for mode in ('planner','discrete','real','equal_planner','equal_discrete','equal_real'):
            if mode not in a:
                continue
            values = metrics(a[mode][None,None], truth[None])
            r[mode] = {name:float(v.mean()) for name,v in values.items()}
            r[mode]['eligible_top1'] = float(values['goal_rate'].sum()/eligible)
        print(key, 'solved', r['solved'], 'equal', r.get('equal_solved'), 'probe', round(meta['val_probe_l1'],3),
              'H8', round(r['all']['relative_rmse'][-1],4), 'push1', round(r['push']['relative_rmse'][0],4),
              'rho', round(r['planner']['spearman'],4), 'regret', round(r['planner']['regret'],3))
    for k in ks:
        name = f'k{k}'
        paired = runs[name]['paired'] = {}
        for other in ('mixed','nano','nano32',name+'_equal',name+'_normalized'):
            if other not in by_task:
                continue
            delta = by_task[name] - by_task[other]
            contrast = paired[other] = dict(success_delta=float(delta.mean()),
                success_ci95=np.quantile(weights @ delta, [.025,.975]).tolist(),
                gains=int((delta>0).sum()), losses=int((delta<0).sum()))
            if other in by_episode:
                def h8(model):
                    err, copy = by_episode[model]
                    return np.sqrt((ep_weights @ err)/(ep_weights @ copy))
                contrast['h8_ci95'] = np.quantile(h8(name)-h8(other), [.025,.975]).tolist()
        if 'categorical' in runs[name]:
            me = runs[name]['categorical']
            variants = {model: runs[model]['categorical']['main'] for model in keys if 'categorical' in runs[model]}
            if 'equal' in me:
                variants['equal'] = me['equal']
            table = runs[name]['paired_discrete'] = {}
            for label, baseline in variants.items():
                delta = np.array(me['main']['episode_successes'],float) - baseline['episode_successes']
                table[label] = dict(success_delta=float(delta.mean()), gains=int((delta>0).sum()),
                                    losses=int((delta<0).sum()), success_ci95=np.quantile(weights@delta,[.025,.975]).tolist())
    result = dict(seed=1, task_seed=0, tasks=50, episodes=100, windows=5200, eligible=eligible,
                  horizons=[1,2,4,8], bootstrap=10000, models=runs)
    if 8 in ks:
        old = verify_plan(plan('product', 1), ref, 32)
        delta = by_task['k8_equal'] - old
        old_info = read(REFERENCE/'product1.json')
        assert hashlib.sha256((REFERENCE.parent/'l3_s1/epoch30.pt').read_bytes()).hexdigest() == old_info['sha256']
        with np.load(REFERENCE/'product1.npz') as prior:
            old_h8 = float(np.sqrt(prior['err'][:,-1].sum()/prior['copy'][:,-1].sum()))
        result['k8_vs_previous_predictor'] = dict(old_solved=int(old.sum()), old_h8=old_h8,
            new_solved=runs['k8']['equal_solved'], new_h8=runs['k8']['all']['relative_rmse'][-1],
            gains=int((delta>0).sum()), losses=int((delta<0).sum()), delta=float(delta.mean()),
            success_ci95=np.quantile(weights@delta,[.025,.975]).tolist())
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--partial', action='store_true')
    args = p.parse_args()
    ks = [k for k in KS if (ROOT/f'k{k}/eval.json').exists()] if args.partial else KS
    output = ROOT/('partial.json' if args.partial else 'summary.json')
    output.write_text(json.dumps(compare(ks, args.partial), indent=2, allow_nan=False), encoding='utf8')
