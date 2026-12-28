"""Compare two existing Push-T checkpoints with and without local projection.

From the le-wm checkout: python toy/pusht_abcd.py --gx10
Or run in the GX10 nano folder after sourcing env.sh: python /path/to/toy/pusht_abcd.py
"""

import argparse
import io
import json
import math
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODELS = {"A": "runs_pusht_nano/pusht_s1/model.pt", "C": "runs_pusht_running/pusht_s1/whiten.pt"}


def launch(host, out):
    """Send only evaluation source. Keep data, checkpoints and detailed outputs on GX10."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in ("mixedwm.py", "jepa.py", "shape.py", "toy/grid9.py", "toy/local_rooms.py",
                     "toy/rooms.py", "toy/pusht_abcd.py"):
            tar.add(ROOT / name, arcname=name, recursive=False)
    command = """set -eo pipefail
cd "$HOME/projects/mixedwm/nano"
. ./env.sh
cd "$HOME/projects/mixedwm/nano"
dest=$(mktemp -d "$PWD/abcd.XXXXXXXX")
echo "GX10 output: $dest"
mkdir "$dest/source"
tar -xzf - -C "$dest/source"
export PYTHONPATH="$dest/source:$PWD/nanoJEPA:$PWD/CleanJepa:${PYTHONPATH:-}"
"$PY" -u "$dest/source/toy/pusht_abcd.py" --out "$dest" 2>&1 | tee "$dest/run.log"
"""
    cmd = ["ssh", "-T", "-o", "ConnectTimeout=8", "-o", "StrictHostKeyChecking=yes",
           "--", host, "bash -c " + shlex.quote(command)]
    destination = None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            proc.stdin.write(buf.getvalue())
            proc.stdin.close()
        except BrokenPipeError:
            pass
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").rstrip()
            if line.startswith("ABCD_RESULT "):
                result = json.loads(line[len("ABCD_RESULT "):])
                if set(result["results"]) != set("ABCD"):
                    raise ValueError("Incomplete result")
                out.mkdir(parents=True, exist_ok=True)
                destination = out / f"summary-{time.time_ns()}.json"
                destination.write_text(json.dumps(result, indent=2))
                print("Local summary:", destination.resolve(), flush=True)
            else:
                print(line, flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    if destination is None:
        sys.exit("No complete result received. Check the GX10 output folder.")


def paired(before, after):
    if not before or len(before) != len(after):
        raise ValueError("Paired outcomes must be nonempty and aligned")
    wins = sum(bool(b) and not a for a, b in zip(before, after))
    losses = sum(bool(a) and not b for a, b in zip(before, after))
    n = wins + losses
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n)
    return dict(wins=wins, losses=losses, delta_pp=100 * (wins - losses) / len(before), mcnemar_exact=p)


def view_for(model, amp, projection=None):
    from small_wm.evaluate import PlannerView

    class View(PlannerView):
        def predict(self, emb, act):
            pred = super().predict(emb, act)
            return pred if projection is None else projection(pred)

    return View(model, amp).eval()


def reference_rows(data, episodes, excluded, count=40000):
    import numpy as np
    rows = data.train_rows.cpu().numpy()
    pool = rows[~np.isin(episodes[rows], excluded)]
    if len(pool) < count:
        raise ValueError(f"Only {len(pool)} non-evaluation training rows")
    return np.random.default_rng(0).choice(pool, count, replace=False)


def fit_local(model, amp, data, rows):
    import torch
    from toy.local_rooms import LocalPCA
    reps = []
    for part in torch.as_tensor(rows, device=data.frames.device).split(1024):
        frames = data.frames[part].float().div_(127.5).sub_(1).contiguous(memory_format=torch.channels_last)
        with torch.autocast(frames.device.type, dtype=torch.bfloat16, enabled=amp):
            reps.append(model.encode(frames).float())
    return LocalPCA(torch.cat(reps), anchors=512, neighbors=128, variance=0.95, seed=0)


def load_model(path, mixed, device):
    import torch
    from small_wm.model import SmallWorldModel
    from toy.grid9 import NanoMixedWM
    # Local checkpoints from the user's own training runs.
    ck = torch.load(path, map_location=device, weights_only=False)
    args = ck["args"]
    if ("basis" in ck["model"]) != mixed or args["latent"] != 64 or args["action_dim"] != 10:
        raise ValueError(f"Unexpected model type or size in {path}")
    cls = NanoMixedWM if mixed else SmallWorldModel
    m = cls(64, args["enc_hidden"], args["pred_hidden"], action_dim=10)
    m.to(device).to(memory_format=torch.channels_last)
    m.load_state_dict(ck["model"], strict=True)
    if mixed and int(m.n_circles) != 0:
        raise ValueError("Running D64 must be the Whiten checkpoint")
    return m.eval().requires_grad_(False), ck


def run(out):
    import numpy as np
    import torch
    from cleanjepa.planners import CEMSolver, MPCPolicy
    from cleanjepa.worlds import SwmPlanningWorld
    from small_wm import evaluate_pusht as E
    from small_wm.pusht import load_pusht

    assert (E.SEED, E.NUM_TASKS, E.SAMPLES, E.TOPK, E.ROUNDS, E.HORIZON, E.BLOCK) == (42, 50, 300, 30, 30, 5, 5)
    h5 = "pusht_data/pusht_expert_train.h5"
    prepared = Path("pusht_data/pusht64")
    for path in [*MODELS.values(), h5, prepared / "frames.npy"]:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f"{arm}.json").exists() for arm in "ABCD"):
        raise FileExistsError("Choose a fresh --out directory")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_pusht(str(prepared), device)
    episodes = np.load(prepared / "episode.npy")
    world_args = ("pusht", h5, 50, 25, 5, 5, E.RENDER, 42)
    first = SwmPlanningWorld(*world_args)
    tasks = first.protocol["tasks"]
    rows = reference_rows(data, episodes, tasks["episodes"])
    results = {}
    summary = dict(seed=42, offset=25, budget=50, tasks=tasks, samples=300, topk=30, rounds=30,
                   horizon=5, anchors=512, neighbors=128, variance=0.95, reference=len(rows),
                   torch=str(torch.__version__), device=str(device), results=results)
    for base, corrected in (("A", "B"), ("C", "D")):
        model, ckpt = load_model(MODELS[base], base == "C", device)
        amp = device.type == "cuda" and ckpt["amp"]
        for arm in (base, corrected):
            local = fit_local(model, amp, data, rows) if arm == corrected else None
            world = SwmPlanningWorld(*world_args)
            if world.protocol["tasks"] != tasks:
                raise RuntimeError("Task identities changed")
            torch.manual_seed(42)
            np.random.seed(42)
            random.seed(42)
            planner = CEMSolver(view_for(model, amp, local), horizon=5, num_samples=300, topk=30, n_steps=30)
            policy = MPCPolicy(planner, ckpt["action_mean"], ckpt["action_std"], E.FRAME, device, history_size=1,
                               action_block=world.action_block, receding_horizon=world.receding_horizon,
                               rest_action=world.rest_action, goal_steps=world.goal_steps)
            print(f"Starting {arm} checkpoint={MODELS[base]} PCA={local is not None}", flush=True)
            start = time.monotonic()
            trial = world.rollout(policy, 50)
            ok = trial["success"].bool().cpu().tolist()
            if len(ok) != 50:
                raise RuntimeError("Incomplete evaluation")
            r = dict(checkpoint=MODELS[base], pca=local is not None, successes=sum(ok), success_pct=100 * sum(ok)/len(ok),
                     episode_successes=ok, seconds=time.monotonic()-start,
                     plan_ms=1000 * sum(policy.plan_seconds) / max(1, len(policy.plan_seconds)))
            if local is not None:
                r["mean_rank"] = float(local.rank.float().mean())
                r["paired"] = paired(results[base]["episode_successes"], ok)
            results[arm] = r
            print(arm, json.dumps({k:v for k,v in r.items() if k != "episode_successes"}), flush=True)
            (out / f"{arm}.json").write_text(json.dumps(dict(tasks=tasks, **r), indent=2))
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("Summary:", out / "summary.json", flush=True)
    print("ABCD_RESULT " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gx10", action="store_true", help="Launch on GX10 from this checkout via SSH")
    parser.add_argument("--host", default="gx10@100.104.163.47")
    parser.add_argument("--out", type=Path, default=Path("results_pusht_abcd"))
    args = parser.parse_args()
    if args.gx10:
        try:
            launch(args.host, args.out)
        except subprocess.CalledProcessError as exc:
            sys.exit(f"GX10 execution failed (exit {exc.returncode}). Check the SSH or evaluation message above.")
    else:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import torch
        with torch.no_grad():
            run(args.out)
