"""Repeat the sensitivity test with identical probes and FP32 predictor arithmetic."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pusht_physical import (H5, MODELS, N_DIR, PREPARED, SIGMAS, encode,
                            fit_probes, load_model, view_for)


@torch.no_grad()
def run(folder, out):
    import h5py
    import hdf5plugin  # noqa: F401
    from small_wm.pusht import load_pusht

    meta = json.loads((folder / "metadata.json").read_text())
    device = torch.device("cuda")
    data = load_pusht(str(PREPARED), device)
    rows = np.random.default_rng(0).choice(data.train_rows.cpu().numpy(), meta["n_train"], replace=False)
    with h5py.File(H5) as f:
        labels = f["state"][:][f["step_idx"][:] % 5 == 0][rows]
    initial = torch.from_numpy(np.load(folder / "inputs.npz")["initial"]).cuda()
    idx = torch.tensor(meta["sim_rows"], device=device)
    expert = data.actions[idx[:, None] + torch.arange(5, device=device)]
    noise = torch.randn(len(idx), N_DIR, 5, 10, device=device, generator=torch.Generator(device=device).manual_seed(345))
    acts = torch.cat([expert[:, None]] + [expert[:, None] + sigma * noise for sigma in SIGMAS], 1)
    raw = acts.reshape(len(idx), -1, 25, 2) * data.action_std.cuda() + data.action_mean.cuda()
    saved = np.load(folder / "inputs.npz")["actions"]
    cols = np.r_[0, np.arange(saved.shape[1] - len(SIGMAS)*N_DIR, saved.shape[1])]
    np.testing.assert_array_equal(raw.cpu().numpy(), saved[:, cols])
    result = dict(columns=cols)
    for name, key in (("nano", "A"), ("mixed", "C")):
        model, ck = load_model(MODELS[key], key == "C", device)
        assert ck["amp"]
        view = view_for(model, True)
        z = torch.cat([encode(view, data.frames[r]) for r in torch.as_tensor(rows, device=device).split(1024)])
        decode = fit_probes(z, torch.as_tensor(labels, device=device).float())
        x = encode(view, initial).repeat_interleave(acts.size(1), dim=0)
        for amp in (True, False):
            predictor = view_for(model, amp)
            pred = torch.cat([predictor.rollout(z[:, None], a)[:, -1] for z, a in
                              zip(x.split(4096), acts.flatten(0, 1).split(4096))])
            result[name + ("_amp" if amp else "_fp32")] = decode(pred.reshape(len(idx), -1, 64))
        print("Completed", name, flush=True)
    with out.open("xb") as f:
        np.savez_compressed(f, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.folder, args.out)
