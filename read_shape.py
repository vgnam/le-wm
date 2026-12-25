"""Calibrate the whitening of a trained MixedWM, read its shape and store both in new checkpoints.

    python read_shape.py policy=mixedwm/weights_epoch_10.pt data=pusht

`policy` is relative to $STABLEWM_HOME/checkpoints, as in eval.py. Two folders are written next to it:
<run>-whiten (calibrated, no shape) and <run>-shape (same weights, circles kept in rollouts). Evaluate both with
eval.py; to train on with the shape, pass the second one to `train.py --config-name=mixedwm init_from=<path>`.
"""

import json
import os
from pathlib import Path

import hydra
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf

from shape import read_shape
from utils import get_column_normalizer, get_img_preprocessor


@torch.no_grad()
def collect(model, loader, ctx, device):
    """Un-whitened latents (N, T, D) and embedded actions of every window."""
    raw, act = [], []
    grab = model.whiten.register_forward_pre_hook(lambda _, args: raw.append(args[0].float().cpu()))
    for batch in loader:
        info = {k: batch[k].to(device) for k in ("pixels", "action")}
        info["action"] = torch.nan_to_num(info["action"], 0.0)
        act.append(model.encode(info)["act_emb"][:, :ctx].float().cpu())
    grab.remove()
    return torch.cat(raw), torch.cat(act)


@torch.no_grad()
def calibrate_and_read(model, raw, act, ctx, device, batch_size=1024):
    model.set_shape(torch.eye(raw.shape[-1]), 0)
    model.whiten.calibrate(raw.to(device))
    y = torch.cat([model.whiten(z.to(device)) for z in raw.split(batch_size)])
    pred = torch.cat([model.predict(e[:, :ctx], a.to(device))[:, -1] for e, a in zip(y.split(batch_size), act.split(batch_size))])
    return read_shape(y[:, ctx - 1], y[:, ctx] - pred)


@hydra.main(version_base=None, config_path="./config/train", config_name="mixedwm")
def run(cfg):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = cfg.history_size
    model = swm.wm.utils.load_pretrained(cfg.policy).to(device).eval()

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset = swm.data.load_dataset(
        dataset_cfg.pop("name"), transform=None, cache_dir=os.environ.get("LOCAL_DATASET_DIR", None), **dataset_cfg
    )
    dataset.transform = spt.data.transforms.Compose(
        get_img_preprocessor("pixels", "pixels", cfg.img_size), get_column_normalizer(dataset, "action", "action")
    )
    # same split as train.py: only training windows are used
    train_set, _ = spt.data.random_split(
        dataset, lengths=[cfg.train_split, 1 - cfg.train_split], generator=torch.Generator().manual_seed(cfg.seed)
    )
    windows = cfg.windows
    pick = torch.randperm(len(train_set), generator=torch.Generator().manual_seed(cfg.seed))[:windows].tolist()
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(train_set, pick), batch_size=128, num_workers=cfg.num_workers)

    raw, act = collect(model, loader, ctx, device)
    shape = calibrate_and_read(model, raw, act, ctx, device)

    root = Path(swm.data.utils.get_cache_dir(sub_folder="checkpoints"))
    source = root / cfg.policy
    source = source.parent if source.suffix == ".pt" else source
    config = json.loads((source / "config.json").read_text())
    save = swm.wm.utils.save_pretrained
    save(model, run_name=f"{source.relative_to(root)}-whiten", config=config)
    model.set_shape(shape.basis, shape.n_circles)
    save(model, run_name=f"{source.relative_to(root)}-shape", config=config)

    report = dict(windows=len(raw), n_circles=shape.n_circles, circles=shape.circles, scores=shape.scores[:16])
    (root / f"{source.relative_to(root)}-shape" / "shape.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
