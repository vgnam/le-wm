"""Compare the 36 shared-predictor and 36 NanoJEPA checkpoints on identical Grid9 tasks."""
import argparse
import hashlib
import json
from pathlib import Path
import traceback

import torch
from cleanjepa.worlds import Grid9PlanningWorld
from cleanjepa.worlds.grid9 import ACTIONS, to_discrete
from small_wm.data import LEVELS, load_level
from small_wm.evaluate import PlannerView
from small_wm.model import SmallWorldModel, count_parameters
from toy.curvature import ProductGeometry
from toy.eval_grid9_beam import DiscretePolicy
from toy.grid9_beam import GridCategorical
from toy.grid9_general import GeneralGrid
from toy.product_predictor import windows


MODELS = ('k1', 'k2', 'nano32', 'nano64')
PREVIOUS = Path('generalL3.8H0iBjV4')


def location(root, model, name):
    if model == 'nano64':
        return Path('runs')/name/'model.pt'
    if name == 'l3_s1':
        if model == 'nano32':
            return PREVIOUS/'nano32/model.pt'
        return PREVIOUS/'runs'/model/name/'epoch30.pt'
    filename = 'model.pt' if model == 'nano32' else 'epoch30.pt'
    return root/'runs'/model/name/filename


def check_and_load(path, model, level, seed):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = ck['args']
    dims = (64,512,1024) if model == 'nano64' else (32,128,256)
    assert tuple(cfg[f] for f in ('latent','enc_hidden','pred_hidden')) == dims
    fields = ('level','seed','epochs','batch_size','lr','weight_decay','warmup_epochs','action_dim')
    assert [cfg[f] for f in fields] == [level,seed,30,256,.001,.05,1,2] and ck['amp']
    rows = [json.loads(s) for s in (path.parent/'metrics.jsonl').read_text().splitlines()]
    assert [r['epoch'] for r in rows] == list(range(1,31))
    if model.startswith('k'):
        k = int(model[1:])
        assert ck['geometry']['blocks'] == k and ck['epoch'] == 30
        assert ck['predictor']['name'] == 'shared' and ck['predictor']['params'] == 83313
        assert ck['objective']['name'] == 'spread' and ck['objective']['weighting'] == 'inverse_horizon'
        assert tuple(ck['objective']['horizons']) == (1,2,4,8)
        assert ck['steps_per_epoch'] == 207 and ck['train_rows'] == 53100
        assert ck['geometry'].get('widths', [32//k]*k) == [32//k]*k
        net = GeneralGrid(blocks=k)
    else:
        assert cfg['sigreg_weight'] == .025 and cfg['sigreg_projections'] == 1024
        net = SmallWorldModel(*dims, 2)
    net.load_state_dict(ck['model'], strict=True)
    params = count_parameters(net)
    assert params == dict(k1=1302610,k2=1302611,nano32=1302784,nano64=4007488)[model]
    if model.startswith('nano'):
        # The flat one-factor adapter gives exactly the squared Euclidean cost.
        # It is read by the planner only. No model parameters are changed.
        net.geometry = ProductGeometry(dims[0], blocks=1, flat=True)
    net = net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
    meta = dict(model=model, level=level, seed=seed, parameters=params, dims=dims, epochs=len(rows),
                data_source=ck['data_source'], batch_size=cfg['batch_size'], updates=30*207,
                checkpoint=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                log_sha256=hashlib.sha256((path.parent/'metrics.jsonl').read_bytes()).hexdigest(),
                reused=model=='nano64' or (level=='l3' and seed==1),
                curvature=net.geometry.curvature.tolist(), device=torch.cuda.get_device_name())
    return PlannerView(net, True).eval(), ck, meta


def prediction(view, data):
    """Relative RMSE on valid 8-step validation windows, with the model's own metric."""
    frames, actions, valid = windows(data.val_rows, len(data.frames))
    frames, actions = frames[valid[:, -1]], actions[valid[:, -1]]
    assert len(frames) == 5200 and torch.isin(actions, data.val_rows).all()
    geometry = view.model.geometry
    rows, ids = frames.unique(return_inverse=True)
    embeddings = []
    for part in rows.split(512):
        x = data.frames[part].contiguous(memory_format=torch.channels_last).float().div_(127.5).sub_(1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            embeddings.append(view.model.encode(x).float())
    z = torch.cat(embeddings)[ids]
    pred = view.rollout(z[:, :1], data.actions[actions])[:, [1,2,4,8]]
    error = geometry.distance2(pred, z[:, 1:]).sum(0, dtype=torch.float64)
    copy = geometry.distance2(z[:, :1], z[:, 1:]).sum(0, dtype=torch.float64)
    assert (copy > 0).all() and error.isfinite().all()
    return dict(windows=len(frames), horizons=[1,2,4,8], relative_rmse=(error/copy).sqrt().tolist(),
                sum_error=error.tolist(), sum_copy=copy.tolist())


@torch.inference_mode()
def evaluate(root, model, level, seed, data):
    name = f'{level}_s{seed}'
    path = location(root, model, name)
    view, ck, report = check_and_load(path, model, level, seed)
    assert data.source == ck['data_source'] and len(data.train_rows) == 53100
    for key in ('action_mean','action_std'):
        torch.testing.assert_close(ck[key].cpu(), getattr(data, key).cpu(), rtol=0, atol=0)
    mean, std = ck['action_mean'].cuda(), ck['action_std'].cuda()
    torch.manual_seed(0)
    world = Grid9PlanningWorld(level, 50, 12, None, 0)
    world.reset()
    task_hash = hashlib.sha256()
    for arr in (world.render(), world.goal_frames(), world.goal_cell):
        task_hash.update(arr.contiguous().cpu().numpy().tobytes())
    solver = GridCategorical(view, ACTIONS, mean, std, horizon=8, memory=False, adaptive=False)
    assert solver.expansions == 8000 and (solver.samples,solver.elites,solver.rounds) == (200,20,5)
    assert torch.equal(to_discrete((solver.actions*std+mean).cpu()), torch.arange(5))
    policy = DiscretePolicy(solver, mean, std, 72, torch.device('cuda'))
    result = world.rollout(policy, 25)
    hits = result['success']
    assert len(hits) == 50
    report.update(protocol=world.protocol, tasks_sha256=task_hash.hexdigest(), task_seed=0,
                  dynamics_seed=world.dynamics_seed, budget=25, trials=len(hits),
                  planner=dict(name='categorical_cem', samples=200, elites=20, rounds=5, horizon=8,
                               weights='equal', exploration=.1, memory=False, adaptive=False),
                  solved=int(hits.sum()), episode_successes=hits.tolist(), steps=result['steps'].tolist(),
                  final_l1=result['final_l1'].tolist(), rollout=prediction(view, data))
    if name == 'l3_s1':
        old_name = 'nano' if model=='nano64' else model
        old = json.loads((PREVIOUS/'discrete'/f'{old_name}.json').read_text())
        assert report['sha256'] == old['sha256']
        previous = old['results']['equal' if model=='k2' else 'main']['episode_successes']
        report['previous_differences'] = sum(a != b for a,b in zip(report['episode_successes'],previous))
    return report


def main(root):
    out = root/'eval'
    out.mkdir(parents=True, exist_ok=True)
    errors = []
    for level in ('l3','l2','l5','l4','l1','l0'):
        data = None
        for seed in (1,2,3):
            for model in MODELS:
                name = f'{level}_s{seed}'
                job = f'{model}_{name}'
                target = out/f'{job}.json'
                if target.exists():
                    continue
                if model != 'nano64' and name != 'l3_s1' and not (root/'train_ok'/job).is_file():
                    continue
                print('EVAL', job, flush=True)
                try:
                    if data is None:
                        data = load_level(LEVELS[level], torch.device('cuda'))
                    report = evaluate(root, model, level, seed, data)
                    tmp = target.with_suffix('.tmp')
                    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
                    tmp.replace(target)
                    print('SCORED', job, report['solved'], report.get('previous_differences'), flush=True)
                except Exception:
                    traceback.print_exc()
                    errors.append(job)
    if errors:
        raise RuntimeError(f'Could not score {errors}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    main(parser.parse_args().root)
