"""Static regularizers for one unordered batch of product-manifold codes.

See STATIC_SPREAD.md. Pass the actual tangent returned by encode_with_step,
which can differ from the raw encoder output near the chart boundary.
"""

import math

import torch

from toy.curvature import _asinc


def covariance(step):
    if step.ndim != 2 or step.size(0) < 2 or not step.size(1):
        raise ValueError("Expected [batch >= 2, dimension >= 1] tangent vectors")
    centered = step - step.mean(0)
    return centered.T @ centered / len(step)


def logdet_penalty(step, ridge=1e-3):
    """Mean of h - 1 - log(h) over the eigenvalues of (C + ridge I)/(1 + ridge)."""
    if not math.isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be positive and finite")
    cov = covariance(step)
    eye = torch.eye(len(cov), dtype=cov.dtype, device=cov.device)
    h = (cov + ridge * eye) / (1 + ridge)
    # CUDA graph capture cannot synchronize the host to read a solver status.
    if h.is_cuda and torch.cuda.is_current_stream_capturing():
        chol, info = torch.linalg.cholesky_ex(h)
        chol = torch.where(info == 0, chol, torch.full_like(chol, torch.nan))
    else:
        chol = torch.linalg.cholesky(h)
    return (h.diagonal() - 1 - 2 * chol.diagonal().log()).mean()


def _pair_sq(x, norm2):
    # Keep [blocks, batch, batch] instead of [batch, batch, blocks, width].
    return torch.baddbmm(norm2 + norm2.mT, x, x.mT, alpha=-2).clamp_min(0)


def block_defects(geometry, point, step):
    """Signed mean geodesic minus tangent squared distance per block, before /D.

    All B^2 pairs, including self-pairs. Use matching Gram calculations on
    both sides to cancel exactly in flat space. Run outside AMP.
    """
    if (point.ndim != 2 or point.shape != step.shape or len(point) < 2
            or point.size(1) != geometry.dim):
        raise ValueError("Expected matching [batch >= 2, geometry.dim] points and steps")
    z = geometry._blocks(point).transpose(0, 1)
    u = geometry._blocks(step).transpose(0, 1)
    k4 = geometry.curvature[:, None, None] / 4
    z2 = z.square().sum(-1, keepdim=True)
    factor = (1 + k4 * z2).clamp_min(1e-6)
    chord = _pair_sq(z, z2) / (factor * factor.mT)
    intrinsic = chord * _asinc(k4 * chord).square()
    tangent = _pair_sq(u, u.square().sum(-1, keepdim=True))
    diff = intrinsic - tangent
    # Remove any roundoff on the diagonal, keeping the denominator B^2.
    return (diff.sum((-1, -2)) - diff.diagonal(dim1=-2, dim2=-1).sum(-1)) / len(step)**2


def static_regularizer(geometry, point, step, *, weight=0.025, ridge=1e-3, spread=True):
    """Return weighted total, unweighted spectral penalty, and absolute imbalance."""
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("weight must be positive and finite")
    with torch.autocast(device_type=step.device.type, enabled=False):
        dtype = torch.float64 if step.dtype == torch.float64 else torch.float32
        step = step.to(dtype)
        psi = logdet_penalty(step, ridge)
        imbalance = step.new_zeros(())
        if spread:
            defects = block_defects(geometry, point.to(dtype), step)
            imbalance = defects.sum().abs() / geometry.dim
        return weight * psi + imbalance, psi, imbalance


@torch.no_grad()
def validation_metrics(geometry, point, step, prediction_mse, copy_mse, *, batch_size=1024):
    """Full target spectrum and spread on four fixed shuffled target batches."""
    eig = torch.linalg.eigvalsh(covariance(step).double()).clamp_min(0)
    mass = eig.sum()
    p = eig / mass.clamp_min(1e-30)
    rank = torch.exp(-torch.special.xlogy(p, p).sum()) if mass > 0 else mass
    batch = min(batch_size, len(step))
    rng = torch.Generator(device=step.device).manual_seed(3017)
    idx = torch.randperm(len(step), device=step.device, generator=rng)
    groups = idx[:min(4, len(step)//batch)*batch].view(-1, batch)
    defects = torch.stack([block_defects(geometry, point[i], step[i]) for i in groups]) / geometry.dim
    return dict(val_effective_rank=float(rank), val_eigenvalues=eig.tolist(),
                val_variance=float(eig.mean()), val_copy_mse=float(copy_mse),
                val_mse_over_copy=float(prediction_mse / copy_mse.clamp_min(1e-12)),
                val_mse_over_variance=float(prediction_mse / eig.mean().clamp_min(1e-12)),
                val_block_defects=defects.mean(0).tolist(),
                val_spread=float(defects.sum(1).abs().mean()),
                val_total_deformation=float(defects.abs().sum(1).mean()))
