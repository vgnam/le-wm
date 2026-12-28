"""Evaluate frozen spread checkpoints on the archived Push-T action bank."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from toy.pusht_curvature import load_curved
from toy.pusht_physical import H5, PREPARED, archived_branches, encode, fit_probes, view_for, windows
from toy.pusht_physical_metrics import bootstrap_weights, compare, effects, errors


def evaluate_metrics(meta, expert, sim, targets, pairs=None):
    """Compare frozen models on exactly the same episodes and candidate pairs."""
    truth, physical = targets
    ew, sw = bootstrap_weights(len(truth)), bootstrap_weights(len(physical))
    ids = {}
    pos = 0
    for group, width in meta["groups"].items():
        ids[group] = np.arange(pos, pos + width)
        pos += width
    assert pos == physical.shape[1]
    report = {}
    if pairs is None:
        pairs = [(base, arm) for base in ("A", "C") for arm in expert if arm != base]
        if "E" in expert and "F" in expert:
            pairs.append(("E", "F"))

    def summarize(per_arm, weights):
        return {base + "_" + arm: compare(per_arm[base], per_arm[arm], weights, names=(base, arm))
                for base, arm in pairs if base in per_arm and arm in per_arm}

    for j, probe in enumerate(meta["probes"]):
        by_probe = report[probe] = {}
        for col, horizon in enumerate(meta["horizons"]):
            for key in ("rollout", "reconstruction"):
                scores = {arm: errors(values[key][j, :, col:col+1].astype(float), truth[:, col:col+1])
                          for arm, values in expert.items()}
                by_probe[f"{key}_{horizon}"] = summarize(scores, ew)
        for group in ("random", "cem10", "cem30", *[k for k in ids if k.startswith("perturb_")]):
            if group.startswith("perturb_"):
                left, right = ids[group], ids["expert"]
            else:
                chunks = ([ids[group]] if group == "random" else
                          [ids[group + "_nano"], ids[group + "_mixed"]])
                a, b = np.triu_indices(len(chunks[0]), 1)
                left, right = [np.concatenate([chunk[i] for chunk in chunks]) for i in (a, b)]
            for mode in ("amp", "fp32") if group.startswith("perturb_") else ("amp",):
                scores = {arm: effects(values[mode][j].astype(float), physical, left, right)
                          for arm, values in sim.items() if mode in values}
                by_probe[group + "_" + mode] = summarize(scores, sw)
    return report


def compare_archives(current, previous, bank):
    """Pair each batch-256 arm with NanoJEPA and its own batch-1024 run."""
    meta = json.loads((bank / "metadata.json").read_text())
    refs = {}
    expert, sim = {}, {}
    for folder, batch in ((current, 256), (previous, 1024)):
        ref = json.loads((folder / "physical.json").read_text())
        if (Path(ref["bank"]).resolve() != bank.resolve() or ref["epochs"] != 30
                or not set("ACE").issubset(ref["arms"])):
            raise ValueError(f"Incompatible episode bank or checkpoint set in {folder}")
        for arm in "ACE":
            cfg = json.loads((Path(ref["source"]) / arm / "config.json").read_text())
            check_checkpoint(dict(cfg, epoch=30), arm, 30, batch)
            name = arm if batch == 256 else arm + "1024"
            with np.load(folder / f"{arm}.npz") as data:
                expert[name] = {k: data[k] for k in ("rollout", "reconstruction")}
                sim[name] = {k: data[k] for k in ("amp", "fp32")}
            refs[name] = (ref, arm)
    with np.load(bank / "expert.npz") as ex, np.load(bank / "sim.npz") as plans:
        expert["nano"] = dict(rollout=ex["nano"], reconstruction=ex["nano_real"])
        # The original bank has no matching FP32 pass for all candidates.
        sim["nano"] = dict(amp=plans["nano"])
        targets = (ex["truth"].astype(float), plans["truth"].astype(float))
    pairs = [(base, arm) for arm in "ACE" for base in ("nano", arm + "1024")]
    metrics = evaluate_metrics(meta, expert, sim, targets, pairs=pairs)
    for probe, tasks in metrics.items():
        for key, comparisons in tasks.items():
            for scores in comparisons.values():
                for metric, result in scores.items():
                    for name in refs.keys() & result.keys():
                        ref, arm = refs[name]
                        pair = "A_C" if arm == "A" else "A_" + arm
                        expected = ref[probe][key][pair][metric][arm]
                        np.testing.assert_allclose(result[name], expected, rtol=1e-9, atol=1e-10)
    report = dict(current=str(current), previous=str(previous), bank=str(bank),
                  nano=meta["checkpoints"]["nano"], epochs=30, batch_size=256, **metrics)
    with (current / "paired.json").open("x") as f:
        json.dump(report, f, allow_nan=False)


def check_checkpoint(ck, arm, epochs, batch_size=1024):
    args, geom = ck["args"], ck["geometry"]
    objective = {"A": "sigreg", "B": "sigreg", "C": "logdet", "D": "logdet",
                 "E": "spread", "F": "spread"}[arm]
    if not (ck["epoch"] == args["epochs"] == epochs and args["batch_size"] == batch_size
            and args["seed"] == 1 and args["latent"] == 64 and ck["amp"]
            and ck["train_rows"] == 410006 and ck["steps_per_epoch"] == 410006 // batch_size
            and ck["objective"]["name"] == objective
            and geom["flat"] == (arm in "AC") and geom["balanced"] == (arm == "F")):
        raise ValueError(f"Unexpected training configuration for arm {arm} at epoch {epochs}")


@torch.no_grad()
def run(root, bank, out, arms="ABCDEF", epochs=3, batch_size=1024):
    import h5py
    import hdf5plugin  # noqa: F401
    from small_wm.pusht import load_pusht

    out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda")
    data = load_pusht(str(PREPARED), device)
    meta = json.loads((bank / "metadata.json").read_text())
    train, val = data.train_rows.cpu().numpy(), data.val_rows.cpu().numpy()
    ep = np.load(PREPARED / "episode.npy")
    assert not np.intersect1d(ep[train], ep[val]).size
    long, short = windows(val, ep, 20, 42), windows(val, ep, 5, 142)[:256]
    np.testing.assert_array_equal(long, meta["expert_rows"])
    np.testing.assert_array_equal(short, meta["sim_rows"])
    assert meta["probes"] == ["mlp", "linear"] and meta["probe_steps"] == 4000
    with h5py.File(H5) as f:
        keep = f["step_idx"][:] % 5 == 0
        np.testing.assert_array_equal(f["episode_idx"][:][keep], ep)
        states = f["state"][:][keep]
    ids = torch.as_tensor(long, device=device)
    hs = torch.tensor(meta["horizons"], device=device)
    future = ids[:, None] + hs
    series = data.actions[ids[:, None] + torch.arange(20, device=device)]
    truth = states[future.cpu().numpy(), :5]
    np.testing.assert_array_equal(truth, np.load(bank / "expert.npz")["truth"])
    first = np.load(bank / "inputs.npz")["initial"]
    actions, _, _ = archived_branches(bank, meta.copy(), data, torch.as_tensor(short, device=device), first)
    physical = np.load(bank / "sim.npz")["truth"]
    assert physical.shape[:2] == actions.shape[:2]
    rows = np.random.default_rng(0).choice(train, meta["n_train"], replace=False)
    inputs = torch.as_tensor(rows, device=device).split(1024)
    labels = torch.as_tensor(states[rows], device=device).float()
    expert, sim = {}, {}
    for arm in arms:
        model, ck = load_curved(root / arm / f"epoch{epochs}.pt", device)
        check_checkpoint(ck, arm, epochs, batch_size)
        for field in ("action_mean", "action_std"):
            torch.testing.assert_close(ck[field].cpu(), getattr(data, field).cpu(), rtol=0, atol=0)
        view = view_for(model, True)
        z = torch.cat([encode(view, data.frames[r]) for r in inputs])
        decode = fit_probes(z, labels)
        pred = view.rollout(encode(view, data.frames[ids])[:, None], series)[:, hs]
        actual = encode(view, data.frames[future.flatten()]).reshape_as(pred)
        expert[arm] = dict(rollout=decode(pred), reconstruction=decode(actual))
        x = encode(view, torch.from_numpy(first).cuda()).repeat_interleave(actions.size(1), dim=0)
        sim[arm] = {}
        for mode, predictor in (("amp", view), ("fp32", view_for(model, False))):
            p = torch.cat([predictor.rollout(z[:, None], a)[:, -1] for z, a in
                           zip(x.split(4096), actions.flatten(0, 1).split(4096))])
            sim[arm][mode] = decode(p.reshape(len(first), -1, 64))
        arrays = {**expert[arm], **sim[arm]}
        assert all(np.isfinite(v).all() for v in arrays.values())
        np.savez_compressed(out / f"{arm}.npz", **arrays)
        print(arm, ck["objective"]["name"], "completed", flush=True)
    metrics = evaluate_metrics(meta, expert, sim, (truth.astype(float), physical.astype(float)))
    report = dict(source=str(root), bank=str(bank), arms=arms, epochs=epochs, batch_size=batch_size,
                  expert_episodes=len(long), simulator_episodes=len(short),
                  paths=int(np.prod(physical.shape[:2])), **metrics)
    (out / "physical.json").write_text(json.dumps(report, allow_nan=False))
    print("Done", out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "bank", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--arms", choices=("ABCDEF", "ACEF", "ACE"), default="ABCDEF")
    parser.add_argument("--batch-size", type=int, choices=(256, 1024), default=1024)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--previous", type=Path, help="Prior batch-1024 results for paired comparisons")
    args = parser.parse_args()
    if args.previous and (args.batch_size != 256 or args.epochs != 30 or args.arms != "ACE"):
        parser.error("--previous requires --batch-size 256 --epochs 30 --arms ACE")
    run(args.root, args.bank, args.out, args.arms, args.epochs, args.batch_size)
    if args.previous:
        compare_archives(args.out, args.previous, args.bank)
