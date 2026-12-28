"""Rebuild a paired comparison of Grid9 checkpoints. Requires NumPy only."""
import argparse
from pathlib import Path
import csv
import hashlib
import json

import numpy as np


ROOT = Path(__file__).resolve().parent
MODELS = ['k1', 'k2', 'nano32', 'nano64']
NAMES = ['L0 Empty','L1 Maze','L2 Distractor','L3 Push','L4 Stochastic','L5 Wind']
SEEDS = [1,2,3]
EXPECTED = dict(k1=1302610, k2=1302611, nano32=1302784, nano64=4007488)
PLANNER = dict(name='categorical_cem', samples=200, elites=20, rounds=5, horizon=8,
               weights='equal', exploration=.1, memory=False, adaptive=False)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate(r, model, level, seed, local=None):
    assert (r['model'],r['level'],r['seed']) == (model,level,seed)
    assert r['parameters'] == EXPECTED[model] and r['dims'] == (
        [64,512,1024] if model == 'nano64' else [32,128,256])
    assert [r[x] for x in ('epochs','batch_size','updates','trials','budget','task_seed','dynamics_seed')] == [
        30,256,6210,50,25,0,1]
    assert r['protocol'] == dict(level=level,walk=12,min_dist=2 if level=='l3' else 4)
    assert r['planner'] == PLANNER
    assert len(r['sha256']) == len(r['tasks_sha256']) == len(r['log_sha256']) == 64
    assert len(r['steps']) == len(r['episode_successes']) == len(r['final_l1']) == 50
    success = np.array(r['episode_successes'])
    assert success.dtype == bool and success.sum() == r['solved']
    assert np.array_equal(success, np.array(r['final_l1']) == 0)
    assert np.all(np.array(r['steps'])[~success] == 25)
    assert r['rollout']['horizons'] == [1,2,4,8] and r['rollout']['windows'] == 5200
    rmse = np.sqrt(np.array(r['rollout']['sum_error']) / r['rollout']['sum_copy'])
    assert np.isfinite(rmse).all()
    np.testing.assert_allclose(rmse, r['rollout']['relative_rmse'])
    if level == 'l3' and seed == 1:
        assert r['previous_differences'] == 0
    if local is not None:
        assert digest(local/'metrics.jsonl') == r['log_sha256']
        log = [json.loads(row) for row in (local/'metrics.jsonl').read_text().splitlines()]
        assert [v['epoch'] for v in log] == list(range(1,31))
        if model != 'nano64':
            assert digest(local/('model.pt' if model=='nano32' else 'epoch30.pt')) == r['sha256']


def paired(a, b, draws):
    # Keep each task's three training seeds together. Resample within each
    # level independently, with the same number of tasks for each level.
    diff = a.astype(float) - b
    samples = np.einsum('lbt,lt->lb', draws, diff.mean(1))
    def stats(d, resampled):
        return dict(delta=float(d.mean()), ci95=np.quantile(resampled, [.025,.975]).tolist(),
                    gains=int((d>0).sum()), losses=int((d<0).sum()))
    result = {f'l{i}':stats(diff[i], samples[i]) for i in range(6)}
    result['all'] = stats(diff, samples.mean(0))
    result['except_l3'] = stats(np.delete(diff,3,0),np.delete(samples,3,0).mean(0))
    return result


def compare(folder=ROOT, verify_files=False):
    tasks, sources, digests = {}, {}, set()
    arrays, rows, report = {}, [], {}
    for model in MODELS:
        success = np.zeros((6,3,50),bool)
        steps = np.zeros_like(success,float)
        final = np.zeros_like(success,float)
        rmse = np.zeros((6,3,4))
        for i in range(6):
            level = f'l{i}'
            for j,seed in enumerate(SEEDS):
                name = f'{level}_s{seed}'
                r = json.loads((folder/'eval'/f'{model}_{name}.json').read_text())
                validate(r, model, level, seed, folder/'runs'/model/name if verify_files else None)
                assert tasks.setdefault(level, r['tasks_sha256']) == r['tasks_sha256']
                assert sources.setdefault(level, r['data_source']) == r['data_source']
                assert r['sha256'] not in digests
                digests.add(r['sha256'])
                success[i,j] = r['episode_successes']
                steps[i,j], final[i,j] = r['steps'], r['final_l1']
                rmse[i,j] = r['rollout']['relative_rmse']
                rows.append(dict(model=model, level=level, seed=seed, parameters=r['parameters'],
                                 solved=r['solved'], trials=50, success=r['solved']/50,
                                 final_l1=final[i,j].mean(), steps=steps[i,j].mean(),
                                 **{f'h{h}':v for h,v in zip((1,2,4,8),rmse[i,j])},
                                 curvature=json.dumps(r['curvature']), reused=r['reused'],
                                 checkpoint=r['checkpoint'], sha256=r['sha256']))
        arrays[model] = success
        report[model] = dict(parameters=EXPECTED[model], solved=int(success.sum()),
            success=float(success.mean()), per_seed=success.mean((0,2)).tolist(),
            solved_by_level_seed=success.sum(2).tolist(), by_level=success.mean((1,2)).tolist(),
            except_l3=float(np.delete(success,3,axis=0).mean()),
            final_l1=final.mean((1,2)).tolist(), steps=steps.mean((1,2)).tolist(),
            rmse_by_level=rmse.mean(1).tolist(), mean_rmse=rmse.mean((0,1)).tolist())
    assert len(digests)==72 and len(set(tasks.values()))==6
    assert sum(r['reused'] for r in rows)==21
    draws = np.random.default_rng(2026).multinomial(50, np.full(50,.02), size=(6,10000))/50
    pairs = {f'{m}_minus_{b}':paired(arrays[m],arrays[b],draws)
             for m,b in [('k2','k1'),('k1','nano32'),('k2','nano32'),('k1','nano64'),('k2','nano64')]}
    return dict(models=report,paired=pairs,tasks=tasks,sources=sources,planner=PLANNER,
                train_seeds=SEEDS,task_seed=0,total_tasks=300,trials_per_model=900,bootstrap=10000), rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--archive-verified', action='store_true',
                   help='On GX10, use after collect.py checks files at the original locations.')
    args = p.parse_args()
    result, rows = compare(args.root,verify_files=not args.archive_verified)
    (args.root/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    with (args.root/'runs.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    for name,m in result['models'].items():
        print(name, m['solved'], 'by level', np.round(np.array(m['by_level'])*100,1), 'by seed',m['per_seed'])
    for name, pair in result['paired'].items():
        print(name, pair['all'])
