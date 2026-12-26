"""Read the shape of a whitened latent: which planes carry a circle (S^1 factor).

Order: directions are sorted by how much of their variance the predictor leaves unexplained.
Pursuit: gradient search for planes M minimising score(M) = Var(|M^T y|^2) / 4, which is 0 on a circle and 1 on a
Gaussian. Counting eigenvalues of quadratic forms is not enough on real latents, hence the search.
"""

import itertools
import math
from dataclasses import dataclass, field

import torch

# Wide latents reach scores of 0.01-0.1 by chance, so a circle needs a low score AND a clear gap to the next one.
MAX_SCORE = 0.01
MIN_GAP = 5.0


@dataclass
class Shape:
    basis: torch.Tensor  # (D, D) orthonormal; columns 2i, 2i+1 span circle i
    n_circles: int
    circles: list = field(default_factory=list)  # dicts with score, error (unexplained variance), most predictable first
    scores: list = field(default_factory=list)  # scores of all distinct planes found, ascending


def order(y, residual, eps=1e-4):
    """Whitened directions sorted by unexplained variance: returns (unexplained, V) with coordinates y @ V."""
    n = len(y)
    y, residual = y - y.mean(0), residual - residual.mean(0)
    w, u = torch.linalg.eigh(y.T @ y / n)
    keep = w > eps * w.max()
    white = u[:, keep] / w[keep].sqrt()
    unexplained, v = torch.linalg.eigh(white.T @ (residual.T @ residual / n) @ white)
    return unexplained, white @ v


def plane_scores(p, q):
    """p: (N, K) whitened points, q: (R, K, 2) orthonormal planes -> (R,) scores."""
    return torch.einsum("nk,rki->rni", p, q).pow(2).sum(-1).var(1) / 4


@torch.enable_grad()
def pursue(p, restarts=128, steps=400, n_fit=6000, n_score=20000, seed=0):
    """Planes with the most constant radius, best first. The score is measured on points not used for the fit."""
    # Calibration runs under no_grad. Only the search variables need gradients.
    p = p.detach()
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(p), generator=gen).to(p.device)
    fit, held_out = p[perm[:n_fit]], p[perm[n_fit : n_fit + n_score]]
    if len(held_out) < n_fit:
        raise ValueError(f"need at least {2 * n_fit} latents to read the shape, got {len(p)}")
    m = torch.randn(restarts, p.shape[1], 2, generator=gen).to(p.device).requires_grad_()
    opt = torch.optim.Adam([m], 5e-2)
    for _ in range(steps):
        loss = plane_scores(fit, torch.linalg.qr(m)[0]).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        q = torch.linalg.qr(m)[0]
        scores = plane_scores(held_out, q)
    rank = scores.argsort()
    return scores[rank], q[rank]


def overlap(a, b):
    """1 = same plane, 0 = orthogonal planes."""
    return float((a.T @ b).pow(2).sum() / 2)


def distinct(scores, planes, tol=0.9):
    kept = []
    for s, q in zip(scores.tolist(), planes):
        if all(overlap(q, other) < tol for _, other in kept):
            kept.append((s, q))
    return kept


def count_by_gap(scores, max_score=MAX_SCORE, min_gap=MIN_GAP):
    """How many of the ascending `scores` are below max_score and separated from the next one by min_gap."""
    for m in range(len(scores), 0, -1):
        gap = scores[m] / max(scores[m - 1], 1e-12) if m < len(scores) else math.inf
        if scores[m - 1] < max_score and gap >= min_gap:
            return m
    return 0


def explained_by(angle, angles, order=3):
    """R^2 of (cos, sin)(angle) from trigonometric features of `angles`: high for harmonics and combinations."""
    waves = [torch.ones_like(angle)]
    ks = [k for k in range(-order, order + 1) if k]
    for a in angles:
        for k in ks:
            waves += [torch.cos(k * a), torch.sin(k * a)]
    for a, b in itertools.combinations(angles, 2):
        for k, l in itertools.product(ks, ks):
            waves += [torch.cos(k * a + l * b), torch.sin(k * a + l * b)]
    x, t = torch.stack(waves, 1).double(), torch.stack([angle.cos(), angle.sin()], 1).double()
    n = len(x) * 4 // 5
    gram = x[:n].T @ x[:n]  # k and -k are collinear: a small ridge handles it
    w = torch.linalg.solve(gram + 1e-6 * n * torch.eye(len(gram), dtype=x.dtype, device=x.device), x[:n].T @ t[:n])
    return float(1 - ((x[n:] @ w - t[n:]) ** 2).sum() / ((t[n:] - t[n:].mean(0)) ** 2).sum())


def read_shape(y, residual, keep=64, **pursuit):
    """y: (N, D) whitened latents, residual: (N, D) one-step prediction residuals in the same coordinates."""
    dim = y.shape[1]
    y, residual = y.float(), residual.float()
    unexplained, v = order(y, residual)
    unexplained, v = unexplained[:keep], v[:, :keep]
    p = (y - y.mean(0)) @ v
    planes = distinct(*pursue(p, **pursuit))
    scores = [s for s, _ in planes]
    candidates = []
    for s, q in planes[: count_by_gap(scores)]:
        z = p @ q
        error = float(torch.einsum("ki,k,ki->", q, unexplained, q) / 2)
        candidates.append(dict(score=s, error=error, plane=v @ q, angle=torch.atan2(z[:, 1], z[:, 0])))

    circles = []
    for c in sorted(candidates, key=lambda c: c["error"]):
        c["plane"] = torch.linalg.qr(c["plane"])[0]
        if circles and explained_by(c["angle"], [f["angle"] for f in circles]) > 0.5:
            continue  # e.g. the doubled angle, which is a perfect circle too
        if any(overlap(c["plane"], f["plane"]) > 0.1 for f in circles):
            continue  # cannot be an independent block
        circles.append(c)

    basis = torch.eye(dim, device=y.device)
    if circles:
        u, _, vh = torch.linalg.svd(torch.cat([c["plane"] for c in circles], 1), full_matrices=True)
        k = len(vh)
        basis = torch.cat([u[:, :k] @ vh, u[:, k:]], 1)  # closest orthonormal frame, then its complement
    report = [{k: c[k] for k in ("score", "error")} for c in circles]
    return Shape(basis.cpu(), len(circles), report, scores)
