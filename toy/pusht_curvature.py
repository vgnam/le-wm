"""NanoJEPA Push-T with product geometry and a choice of training objectives.

From GX10 nano/ with env.sh sourced, run with the repo root on PYTHONPATH:
python /path/to/toy/pusht_curvature.py --out NEW_DIR
"""

import argparse
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from small_wm import train
from small_wm.model import SmallWorldModel, count_parameters
from small_wm.pusht import load_pusht

from toy.curvature import ProductGeometry
from toy.goal_gap import goal_gap_loss, image_costs
from toy.relative_prediction import covariance_penalty, relative_losses, relative_prediction
from toy.static_spread import static_regularizer, validation_metrics
from toy.transition_loss import transition_losses


class CurvedNano(SmallWorldModel):
    def __init__(self, latent=64, enc_hidden=512, pred_hidden=1024, action_dim=10, *, flat=False, balanced=False):
        super().__init__(latent, enc_hidden, pred_hidden, action_dim)
        self.geometry = ProductGeometry(latent, flat=flat, balanced=balanced)

    def encode_tangent(self, frames):
        return super().encode(frames).float()

    def encode(self, frames):
        return self.geometry.encode(self.encode_tangent(frames))

    def predict(self, z, action):
        velocity = super().predict(z, action).float()
        return self.geometry.advance(z.float(), velocity)

    def distance(self, x, y):
        return self.geometry.distance2(x.float(), y.float())


def load_curved(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["args"]
    model = CurvedNano(cfg["latent"], cfg["enc_hidden"], cfg["pred_hidden"], cfg["action_dim"],
                       flat=ck["geometry"]["flat"], balanced=ck["geometry"].get("balanced", False))
    model = model.to(device).to(memory_format=torch.channels_last)
    model.load_state_dict(ck["model"], strict=True)
    return model.eval().requires_grad_(False), ck


@torch.no_grad()
def validate(model, data, amp, gap_batch=None, relative=False, diagnostics_batch=None):
    model.eval()
    errs, latents, gaps, targets, tangents, copies = [], [], [], [], [], []
    val_rows = data.val_rows
    if relative:
        relative_rows = []
    if gap_batch or relative:
        generator = torch.Generator(device=val_rows.device).manual_seed(2026)
        val_rows = val_rows[torch.randperm(len(val_rows), device=val_rows.device, generator=generator)]
    for rows in val_rows.split(gap_batch or 2048):
        x0, x1, action = data.pair(rows)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            if relative:
                current, current_step = model.geometry.encode_with_step(model.encode_tangent(x0))
            else:
                current = model.encode(x0)
            pred = model.predict(current, action)
            u = model.encode_tangent(x1)
        if relative or diagnostics_batch:
            target, target_step = model.geometry.encode_with_step(u)
            if relative:
                relative_rows.append((current, pred, target, current_step, target_step))
            if diagnostics_batch:
                targets.append(target)
                tangents.append(target_step)
                copies.append(model.distance(current, target))
        else:
            target = model.geometry.encode(u)
        errs.append(model.distance(pred, target))
        if gap_batch and len(rows) == gap_batch:
            gaps.append(goal_gap_loss(model.geometry, pred, target, image_costs(x1)))
        latents.append(u)
    model.train()
    u = torch.cat(latents)
    mse = torch.cat(errs).mean() / model.latent_dim
    blocks = model.geometry._blocks(u)
    metrics = dict(val_geodesic_mse=float(mse),
                   tangent_std=float(u.std(0).mean()), max_norm=float(blocks.norm(dim=-1).max()))
    if diagnostics_batch:
        metrics.update(validation_metrics(model.geometry, torch.cat(targets), torch.cat(tangents),
                                          mse, torch.cat(copies).mean() / model.latent_dim,
                                          batch_size=diagnostics_batch))
    if gaps:
        metrics["val_gap_loss"] = float(torch.stack(gaps).mean())
    if relative:
        cur, pred, nxt, u0, u1 = (torch.cat(parts) for parts in zip(*relative_rows))
        ratio, _, copy, floor = relative_prediction(model.geometry, cur, pred, nxt)
        cov = (covariance_penalty(u0) + covariance_penalty(u1)) / 2
        metrics.update(val_relative=float(ratio), val_persistence=float(copy),
                       val_constant_floor=float(floor), val_covariance=float(cov))
    return metrics


def run(out, flat, epochs, balanced=False, *, objective="sigreg", scale=1.0, pred_scale=1.0,
        anchor_weight=1.0, batch_size=None, diagnostics=False, spectral_weight=0.025, ridge=1e-3,
        grid_reference=None):
    if objective not in ("sigreg", "paired", "gap", "relative", "logdet", "spread"):
        raise ValueError("Unknown training objective")
    if epochs < 1 or (batch_size is not None and batch_size < 2):
        raise ValueError("Need positive epochs and a batch size of at least two")
    static = objective in ("logdet", "spread")
    if static and not all(math.isfinite(v) and v > 0 for v in (spectral_weight, ridge)):
        raise ValueError("Static regularization requires positive finite weight and ridge")
    paired = objective == "paired"
    gap = objective == "gap"
    relative = objective == "relative"
    if paired and not all(math.isfinite(v) and v > 0 for v in (scale, pred_scale, anchor_weight)):
        raise ValueError("Paired training requires positive finite scales and anchor weight")
    # Check the canonical recipe first, then apply any explicit batch size override.
    if grid_reference is None:
        recipe = ["--level", "pusht", "--data", "pusht_data/pusht64", "--seed", "1"]
        reference = "runs_pusht_nano/pusht_s1/model.pt"
    else:
        level, seed, reference = grid_reference
        recipe = ["--level", level, "--seed", str(seed), "--latent", "32", "--enc-hidden", "128",
                  "--pred-hidden", "256", "--sigreg-weight", "0"]
    args = train.parse_args(recipe + ["--epochs", str(epochs), "--out", str(out)])
    device = torch.device("cuda")
    baseline = torch.load(reference, map_location="cpu", weights_only=False)
    for k in ("level", "seed", "batch_size", "lr", "weight_decay", "warmup_epochs", "sigreg_weight",
              "sigreg_projections", "latent", "enc_hidden", "pred_hidden", "no_amp"):
        if getattr(args, k) != baseline["args"][k]:
            raise ValueError(f"Baseline mismatch for {k}")
    assert baseline["args"]["epochs"] == 30 and baseline["amp"]
    if batch_size is not None:
        args.batch_size = batch_size
    out.mkdir(parents=True, exist_ok=False)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    if grid_reference is None:
        data = load_pusht(args.data, device)
    else:
        from small_wm.data import LEVELS, load_level
        data = load_level(LEVELS[args.level], device)
        if data.source != baseline["data_source"]:
            raise ValueError(f"Grid9 data revision mismatch for {args.level}")
    args.action_dim = int(data.actions.shape[1])
    model = CurvedNano(args.latent, args.enc_hidden, args.pred_hidden, args.action_dim, flat=flat, balanced=balanced)
    backbone = {k: v.shape for k, v in model.state_dict().items() if not k.startswith("geometry.")}
    assert backbone == {k: v.shape for k, v in baseline["model"].items()
                        if k.startswith(("conv.", "head.", "predictor."))}
    for k in ("action_mean", "action_std"):
        torch.testing.assert_close(getattr(data, k), baseline[k], rtol=0, atol=0)
    model = model.to(device).to(memory_format=torch.channels_last)
    if objective == "sigreg":
        from cleanjepa import SIGReg
        sigreg = SIGReg(num_proj=args.sigreg_projections).to(device)
    opt = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": args.weight_decay},
        {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.999))
    n, batch = len(data.train_rows), args.batch_size
    steps = n // batch
    if not steps:
        raise ValueError("The batch exceeds the size of the training split")
    order = torch.Generator(device=device).manual_seed(args.seed)
    geometry = dict(blocks=model.geometry.blocks, bound=model.geometry.bound, flat=flat, balanced=balanced,
                    initial=model.geometry.curvature.detach().tolist())
    info = dict(args=vars(args), geometry=geometry, amp=True, torch=str(torch.__version__),
                device=torch.cuda.get_device_name(), data_source=data.source, parameters=count_parameters(model),
                train_rows=n, steps_per_epoch=steps)
    info["objective"] = dict(name=objective)
    info["diagnostics"] = diagnostics
    if static:
        info["objective"].update(spectral_weight=spectral_weight, ridge=ridge,
                                 spread_weight=float(objective == "spread"))
    if paired:
        info["objective"].update(scale=scale, pred_scale=pred_scale, anchor_weight=anchor_weight)
    if gap:
        info["objective"].update(cost="input_pixel_mse", candidates="shuffled_transitions", goals="next_frames")
    if relative:
        info["objective"].update(covariance_weight=1.0, eps=1e-6, reference="persistence_and_constant")
    print(json.dumps(info), flush=True)
    (out/"config.json").write_text(json.dumps(info, indent=2))
    with (out/"metrics.jsonl").open("x") as log:
        for epoch in range(1, epochs+1):
            perm = torch.randperm(n, device=device, generator=order)
            sums = torch.zeros(5, device=device)
            t0 = time.perf_counter()
            for b in range(steps):
                step = (epoch-1)*steps + b
                lr = train.lr_at(step, epochs*steps, args.warmup_epochs*steps, args.lr)
                for group in opt.param_groups:
                    group["lr"] = lr
                x0, x1, a = data.pair(data.train_rows[perm[b*batch:(b+1)*batch]])
                x = torch.cat([x0, x1]).contiguous(memory_format=torch.channels_last)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    u = model.encode_tangent(x)
                    if relative or static:
                        z, steps_encoded = model.geometry.encode_with_step(u)
                    else:
                        z = model.geometry.encode(u)
                    pred = model.predict(z[:batch], a)
                if static:
                    loss_pred = model.distance(pred, z[batch:]).mean() / model.latent_dim
                    # One unordered batch per marginal, abs after summing the blocks.
                    terms = [static_regularizer(model.geometry, points, tangent, weight=spectral_weight,
                                                ridge=ridge, spread=objective == "spread")
                             for points, tangent in zip(z.chunk(2), steps_encoded.chunk(2))]
                    loss_reg, psi, imbalance = [(a + b) / 2 for a, b in zip(*terms)]
                    loss = loss_pred + loss_reg
                    sums[2:4] += torch.stack([psi.detach(), imbalance.detach()])
                elif relative:
                    loss_pred, loss_reg = relative_losses(model.geometry, z, pred, steps_encoded)
                    loss = loss_pred + loss_reg
                elif gap:
                    loss = goal_gap_loss(model.geometry, pred, z[batch:], image_costs(x1))
                    loss_pred, loss_reg = loss, loss.new_zeros(())
                elif paired:
                    loss_pred, loss_reg = transition_losses(
                        model.geometry, z[:batch], pred, z[batch:], scale=scale, pred_scale=pred_scale)
                    loss = loss_pred + anchor_weight * loss_reg
                else:
                    loss_pred = model.distance(pred, z[batch:]).mean() / model.latent_dim
                    loss_reg = sigreg(torch.stack([u[:batch], u[batch:]], dim=1))
                    loss = loss_pred + args.sigreg_weight * loss_reg
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if diagnostics and model.geometry.raw.grad is not None:
                    sums[4] += model.geometry.raw.grad.detach().norm()
                opt.step()
                sums[:2] += torch.stack([loss_pred.detach(), loss_reg.detach()])
                if b % 200 == 0 and not torch.isfinite(sums).all():
                    raise FloatingPointError(f"Non-finite loss at update {step}")
            torch.cuda.synchronize()
            row = dict(epoch=epoch, pred_loss=float(sums[0]/steps),
                       seconds=time.perf_counter()-t0, curvature=model.geometry.curvature.detach().tolist(),
                       **validate(model, data, True, batch if gap else None, relative=relative,
                                  diagnostics_batch=batch if diagnostics else None))
            if diagnostics:
                row["curvature_raw_grad_norm"] = float(sums[4]/steps)
            if static:
                row.update(regularizer=float(sums[1]/steps), logdet_penalty=float(sums[2]/steps),
                           spread=float(sums[3]/steps))
            elif relative:
                row["covariance"] = float(sums[1]/steps)
            elif not gap:
                row["anchor_loss" if paired else "sigreg"] = float(sums[1]/steps)
            line = json.dumps(row, allow_nan=False)
            print(line, file=log, flush=True)
            print(json.dumps({k: v for k, v in row.items() if k != "val_eigenvalues"}), flush=True)
            if epoch % 5 == 0 or epoch == epochs:
                torch.save(dict(**info, model=model.state_dict(), epoch=epoch,
                                action_mean=data.action_mean, action_std=data.action_std), out/f"epoch{epoch}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--flat", action="store_true", help="Fix curvature to zero for a residual control")
    mode.add_argument("--balanced", action="store_true", help="Learn curvatures with zero sum")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, help="Override the canonical NanoJEPA batch size")
    parser.add_argument("--diagnostics", action="store_true", help="Log spectrum, spread, copy error and gradients")
    parser.add_argument("--objective", choices=("sigreg", "paired", "gap", "relative", "logdet", "spread"),
                        default="sigreg")
    parser.add_argument("--spectral-weight", type=float, default=0.025)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--scale", type=float, default=1.0, help="Fixed geometry distance scale")
    parser.add_argument("--pred-scale", type=float, default=1.0, help="Fixed prediction distance scale")
    parser.add_argument("--anchor-weight", type=float, default=1.0)
    args = parser.parse_args()
    run(args.out, args.flat, args.epochs, args.balanced, objective=args.objective,
        scale=args.scale, pred_scale=args.pred_scale, anchor_weight=args.anchor_weight,
        batch_size=args.batch_size, diagnostics=args.diagnostics,
        spectral_weight=args.spectral_weight, ridge=args.ridge)
