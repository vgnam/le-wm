"""Train arm E on Grid9 with the D32 backbone, then run CleanJepa's Grid9 protocol."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from small_wm import evaluate
from small_wm.data import LEVELS
from toy.pusht_curvature import CurvedNano, run


class GridE(CurvedNano):
    def __init__(self, latent, enc_hidden, pred_hidden):
        super().__init__(latent, enc_hidden, pred_hidden, action_dim=2)


class GridEView(evaluate.PlannerView):
    def goal_cost(self, pred_emb, goal_emb):
        return self.model.distance(pred_emb[:, :, -1], goal_emb)


def plan(folder, level, seed):
    path = folder / "epoch30.pt"
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["args"]
    actual = tuple(cfg[k] for k in ("level", "seed", "epochs", "batch_size", "latent",
                                   "enc_hidden", "pred_hidden", "action_dim"))
    if (actual != (level, seed, 30, 256, 32, 128, 256, 2) or ck["epoch"] != 30
            or ck["objective"]["name"] != "spread" or ck["geometry"]["balanced"]
            or ck["geometry"]["flat"] or ck["geometry"]["blocks"] != 8):
        raise ValueError(f"Invalid arm E checkpoint at {path}")
    target = folder / "planning.json"
    if target.exists():
        raise FileExistsError(target)
    raw = folder / "cleanjepa.json"
    with patch.object(evaluate, "SmallWorldModel", GridE), patch.object(evaluate, "PlannerView", GridEView):
        evaluate.main(["--ckpt", str(path), "--out", str(raw)])
    report = json.loads(raw.read_text())
    report["config"]["model"].update(name="grid9_E", objective=ck["objective"],
                                     parameters=ck["parameters"], goal_cost="squared_geodesic")
    if len(report["episode_successes"]) != 50:
        raise ValueError("Expected all 50 planning tasks")
    target.write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=sorted(LEVELS), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path("medium/d32/runs_mixed"))
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    name = f"{args.level}_s{args.seed}"
    folder = args.root / name
    if not args.plan_only:
        run(folder, False, 30, objective="spread", diagnostics=True, batch_size=256,
            grid_reference=(args.level, args.seed, args.reference / name / "model.pt"))
        torch.cuda.empty_cache()
    plan(folder, args.level, args.seed)
