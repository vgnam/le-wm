"""Mixed E encoder with a product-space predictor and multi-step Grid9 supervision."""
import argparse
import json
import random
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from small_wm import evaluate, train
from small_wm.data import LEVELS, load_level
from small_wm.model import count_parameters
from toy.grid9_spread import GridE, GridEView
from toy.product_predictor import HORIZONS, ProductPredictor, windows
from toy.pusht_curvature import validate
from toy.static_spread import static_regularizer


class GridProduct(GridE):
    def __init__(self, latent=32, enc_hidden=128, pred_hidden=256):
        if (latent, enc_hidden, pred_hidden) != (32, 128, 256):
            raise ValueError("Only the Grid9 E D32 backbone is supported")
        super().__init__(latent, enc_hidden, pred_hidden)
        original = count_parameters(self.predictor)
        self.predictor = ProductPredictor()
        assert count_parameters(self.predictor) == original == 83488
        assert count_parameters(self) == 1302792

    def predict(self, z, action):
        return self.geometry.advance(z.float(), self.predictor(z, action, self.geometry))


def objective(model, data, table, ids):
    frames, actions, valid = (arr[ids] for arr in table)
    a = data.actions[actions]
    images = data.frames[frames.T.flatten()].contiguous(memory_format=torch.channels_last)
    images = images.float().div_(127.5).sub_(1)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        raw = model.encode_tangent(images)
        z, u = model.geometry.encode_with_step(raw)
        start, *targets = z.chunk(5)
        pred, errors = start, []
        for t in range(8):
            pred = model.predict(pred, a[:,t])
            if t+1 in HORIZONS:
                i = len(errors)
                err = model.distance(pred, targets[i]) / model.latent_dim
                errors.append((err * valid[:,i]).sum() / valid[:,i].sum().clamp_min(1))
    # Keep E's static regularizers on the input / immediate successor marginals.
    terms = [static_regularizer(model.geometry, point, tangent, weight=.025, ridge=.001, spread=True)
             for point, tangent in zip([start, targets[0]], u.chunk(5))]
    regularizer, logdet, spread = [(p+q)/2 for p,q in zip(*terms)]
    prediction = sum(loss/h for loss,h in zip(errors,HORIZONS)) / sum(1/h for h in HORIZONS)
    loss = prediction + regularizer
    return loss, torch.stack([loss, *errors, logdet, spread]).detach()


def fit(folder, seed, reference, graph, *, factory=GridProduct, level='l3'):
    ref = torch.load(reference, map_location='cpu', weights_only=False)
    cfg = ref['args'].copy()
    assert [cfg[k] for k in ('level','seed','batch_size','epochs','latent','action_dim')] == [
        level, seed, 256, 30, 32, 2]
    assert ref['objective']['name']=='spread' and ref['epoch']==30
    cfg['out'] = str(folder)
    args = argparse.Namespace(**cfg)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = True
    data = load_level(LEVELS[level], torch.device('cuda'))
    assert data.source == ref['data_source']
    for key in ('action_mean','action_std'):
        torch.testing.assert_close(getattr(data,key), ref[key],rtol=0,atol=0)
    model = factory()
    excluded = ('predictor.',) if factory is GridProduct else ('predictor.', 'geometry.')
    assert {k:v.shape for k,v in model.state_dict().items() if not k.startswith(excluded)} == {
        k:v.shape for k,v in ref['model'].items() if not k.startswith(excluded)}
    model = model.cuda().to(memory_format=torch.channels_last)
    n, batch = len(data.train_rows), args.batch_size
    steps = n // batch
    table = windows(data.train_rows, len(data.frames))
    valid = table[2].sum(0).tolist()
    assert valid == [53100,52200,50400,46800] and steps == 207
    info = dict(args=cfg, amp=True, data_source=data.source, torch=str(torch.__version__),
                device=torch.cuda.get_device_name(), parameters=count_parameters(model),
                predictor=dict(name='product', heads=4, width=64, expert_hidden=112, params=83488),
                objective={**ref['objective'], 'horizons':HORIZONS, 'weighting':'inverse_horizon'},
                geometry=ref['geometry'], train_rows=n, steps_per_epoch=steps, valid=valid, graph=graph)
    if factory is not GridProduct:
        info['geometry'] = {**info['geometry'], 'blocks': model.geometry.blocks,
                            'initial': model.geometry.curvature.tolist(),
                            'widths': getattr(model.geometry, 'widths', [model.geometry.width]*model.geometry.blocks)}
        info['predictor'] = dict(name='shared', heads=4, width=64, hidden=[224,184],
                                 params=count_parameters(model.predictor))
    assert model.geometry.curvature.tolist() == info['geometry']['initial']
    folder.mkdir(exist_ok=False, parents=True)
    (folder/'config.json').write_text(json.dumps(info,indent=2))
    print(info,flush=True)
    opt = torch.optim.AdamW([
        {'params':[p for p in model.parameters() if p.ndim>1], 'weight_decay':args.weight_decay},
        {'params':[p for p in model.parameters() if p.ndim<=1], 'weight_decay':0.}],
        lr=args.lr, betas=(.9,.999), fused=True)
    generator = torch.Generator(device='cuda').manual_seed(seed)
    ids = torch.empty(batch,device='cuda',dtype=torch.long)
    def backward():
        opt.zero_grad(set_to_none=True)
        loss, row = objective(model,data,table,ids)
        loss.backward()
        return row
    capture = None
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), (folder/'metrics.jsonl').open('x') as log:
        for epoch in range(1,31):
            perm = torch.randperm(n,device='cuda',generator=generator)
            sums = torch.zeros(7,device='cuda')
            t0 = time.perf_counter()
            for b in range(steps):
                step = (epoch-1)*steps + b
                ids.copy_(perm[b*batch:(b+1)*batch])
                lr = train.lr_at(step,30*steps,args.warmup_epochs*steps,args.lr)
                for group in opt.param_groups:
                    group['lr'] = lr
                if graph and step == 6:
                    capture = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(capture,stream=stream):
                        captured = backward()
                if capture is None:
                    values = backward()
                else:
                    capture.replay()
                    values = captured
                opt.step()
                sums += values
                if b % 50 == 0 and not torch.isfinite(sums).all():
                    raise FloatingPointError(f'Non-finite loss at step {step}')
                if step in (0, 7, 49):
                    print('Warmup',step,values.tolist(),time.perf_counter()-t0,flush=True)
            stream.synchronize()
            stats = dict(zip(('loss','h1','h2','h4','h8','logdet','spread'),(sums/steps).tolist()))
            row = dict(epoch=epoch,seconds=time.perf_counter()-t0,**stats,
                       curvature=model.geometry.curvature.tolist(),
                       **validate(model,data,True,diagnostics_batch=256))
            print(json.dumps(row,allow_nan=False),file=log,flush=True)
            print(seed,epoch,round(row['seconds'],2),stats,'val',row['val_mse_over_copy'],flush=True)
            if epoch%5==0:
                torch.save(dict(**info,epoch=epoch,model=model.state_dict(),
                                action_mean=data.action_mean,action_std=data.action_std),folder/f'epoch{epoch}.pt')
    stream.synchronize()


def plan(folder):
    path = folder/'epoch30.pt'
    ck = torch.load(path,map_location='cpu',weights_only=False)
    assert ck['predictor']['name']=='product' and ck['epoch']==30
    with patch.object(evaluate,'SmallWorldModel',GridProduct), patch.object(evaluate,'PlannerView',GridEView):
        evaluate.main(['--ckpt',str(path),'--out',str(folder/'cleanjepa.json')])
    result = json.loads((folder/'cleanjepa.json').read_text())
    assert len(result['episode_successes'])==50
    result['config']['model'].update(name='grid9_product',predictor=ck['predictor'],
                                    objective=ck['objective'],parameters=ck['parameters'],goal_cost='squared_geodesic')
    (folder/'planning.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--seed',type=int,choices=(1,2,3),required=True)
    p.add_argument('--reference',type=Path,default=Path('grid9E32.YsqaIwTS/runs'))
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--eager',action='store_true')
    args=p.parse_args()
    name=f'l3_s{args.seed}'
    folder=args.root/name
    if not args.plan_only:
        fit(folder,args.seed,args.reference/name/'epoch30.pt',not args.eager)
        torch.cuda.empty_cache()
    plan(folder)
