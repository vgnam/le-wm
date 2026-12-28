"""Collect real validation states and paired, open-loop forecasts on GX10."""
from pathlib import Path
import hashlib
import json

import h5py
import numpy as np
import torch
from cleanjepa.accel import gpu_normalize_pixels
from cleanjepa.data import resolve_data
from cleanjepa.worlds.grid9 import ACTIONS, Grid9World, to_discrete
from small_wm.data import LEVELS, load_level
from small_wm.evaluate import PlannerView
from small_wm.model import SmallWorldModel
from toy.pusht_curvature import load_curved
from toy.grid9_spread import GridEView

OUT = Path(__file__).resolve().parent / 'data'
H = [1, 2, 4, 8]


def checkpoint(seed, key, data):
    if key == 'mixed':
        path = Path(f'grid9E32.YsqaIwTS/runs/l3_s{seed}/epoch30.pt')
        net, ck = load_curved(path, torch.device('cuda'))
        assert ck['epoch'] == 30 and ck['objective']['name'] == 'spread'
        assert net.geometry.blocks == 8
        view = GridEView(net, True)
    else:
        path = Path(f'runs/l3_s{seed}/model.pt')
        ck = torch.load(path, map_location='cpu', weights_only=False)
        net = SmallWorldModel(64, 512, 1024, 2)
        net.load_state_dict(ck['model'])
        net = net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
        view = PlannerView(net, True)
    assert [ck['args'][k] for k in ('level','seed','epochs','latent','batch_size')] == [
        'l3', seed, 30, 32 if key == 'mixed' else 64, 256]
    assert ck['amp'] and ck['data_source'] == data.source
    for k in ('action_mean','action_std'):
        torch.testing.assert_close(ck[k].cpu(), getattr(data, k).cpu(), rtol=0, atol=0)
    return view.eval(), dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             params=sum(x.numel() for x in net.parameters()))


@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True)
    data = load_level(LEVELS['l3'], torch.device('cuda'))
    path, source = resolve_data(LEVELS['l3'])
    assert source == data.source
    with h5py.File(path) as f:
        states = f['state'][:, :4].astype('int64')
        episode, step = f['ep_idx'][:].ravel(), f['step_idx'][:].ravel()
    rows = data.val_rows.cpu().numpy()
    assert not np.intersect1d(episode[rows], episode[data.train_rows.cpu().numpy()]).size
    start = rows[np.isin(rows + 7, rows) & (episode[rows] == episode[np.minimum(rows+8,len(states)-1)])]
    ids = start[:, None] + np.arange(9)
    assert np.all(episode[ids] == episode[start, None]) and np.all(np.diff(step[ids]) == 1)
    assert len(start) == 5200
    frames = np.unique(ids)
    labels, first, inverse = np.unique(states[frames], axis=0, return_index=True, return_inverse=True)
    inverse = inverse.ravel()
    index = inverse[np.searchsorted(frames, ids)]
    # Check that the four coordinates uniquely reconstruct EVERY validation frame.
    for chunk in np.array_split(frames, 30):
        world = Grid9World('l3', len(chunk))
        world.agent, world.block = torch.from_numpy(states[chunk]).split(2, 1)
        assert torch.equal(world.render(), data.frames[chunk].cpu())
    action = data.actions[ids[:, :-1]]
    raw = action.cpu() * data.action_std + data.action_mean
    move = to_discrete(raw)
    torch.testing.assert_close(ACTIONS[move].float(), raw, rtol=0, atol=1e-5)
    world = Grid9World('l3', len(start))
    world.agent, world.block = torch.from_numpy(states[start]).split(2, 1)
    for t in range(8):
        world.step(move[:,t])
        assert np.array_equal(torch.cat([world.agent,world.block],1).numpy(), states[start+t+1])
    rng = np.random.default_rng(42)
    sample = rng.choice(len(labels), min(1000, len(labels)), replace=False)
    display = rng.choice(len(start), 160, replace=False)
    meta = dict(source=source, torch=str(torch.__version__), device=torch.cuda.get_device_name(),
                episodes=len(np.unique(episode[rows])), frames=len(frames), unique=len(labels),
                sample=len(sample), windows=len(start), display=len(display), horizons=H, models={})
    print(meta, flush=True)
    np.savez_compressed(OUT/'samples.npz', labels=labels, index=index, sample=sample, display=display,
                        start=start, episode=episode[start], moves=move.numpy(), row=frames[first])
    for seed in [1, 2, 3]:
        for key in ['mixed','nano']:
            view, info = checkpoint(seed, key, data)
            name = f'{key}{seed}'
            z = torch.cat([view.encode_pixels(gpu_normalize_pixels(data.frames[batch][:, None],
                                    img_size=72))[:,0] for batch in np.array_split(frames[first], 10)])
            y = view.rollout(z[index[:,0]][:,None], action)
            assert y.shape == (len(start),9,z.shape[-1])
            torch.testing.assert_close(y[:,0],z[index[:,0]])
            assert torch.isfinite(y).all() and torch.isfinite(z).all()
            k = view.model.geometry.curvature.cpu().numpy() if key == 'mixed' else np.zeros(1)
            if key == 'mixed':
                assert k.min() < 0 < k.max()
            truth = z[index[:,H]]
            metric = view.model.distance if key == 'mixed' else lambda a,b: (a-b).square().sum(-1)
            err = metric(y[:,H],truth)
            copy = metric(y[:,0:1],truth)
            np.savez_compressed(OUT/(name+'.npz'), z=z.cpu().numpy(), k=k,
                        pred=y[display][:,H].cpu().numpy(), err=err.cpu().numpy(), copy=copy.cpu().numpy())
            info['curvature'] = k.tolist()
            meta['models'][name] = info
            print(name, info, 'relative RMSE', (err.mean(0)/copy.mean(0)).sqrt().tolist(),flush=True)
    (OUT/'meta.json').write_text(json.dumps(meta,indent=2))


if __name__ == '__main__':
    main()
