"""Product of constant-curvature spaces, with stereographic coordinates scaled by 2.

For curvature k the metric is (1 + k |x|²/4)^-2 I. Tangent vectors are
represented in the local orthonormal frame, so their lengths are Euclidean.
All formulas have a differentiable Euclidean limit, including gradients in k.
"""

import torch
from torch import nn


def _tanc(t):
    """tan(sqrt(t))/sqrt(t), analytically continued to negative t."""
    u = t.abs().clamp_min(1e-8).sqrt()
    exact = torch.where(t > 0, torch.tan(u), torch.tanh(u)) / u
    return torch.where(t.abs() < 1e-3, 1 + t * (1/3 + t * (2/15 + t * (17/315))), exact)


def _asinc(t):
    """asin(sqrt(t))/sqrt(t), with a safeguard at the spherical cut locus."""
    u = t.abs().clamp_min(1e-8).sqrt()
    exact = torch.where(t > 0, torch.asin(u.clamp_max(1 - 1e-7)), torch.asinh(u)) / u
    return torch.where(t.abs() < 1e-3, 1 + t * (1/6 + t * (3/40 + t * (5/112))), exact)


def _exp0_and_step(v, k):
    # Limit step length before reaching the stereographic pole or ball boundary.
    t = (k / 4) * v.square().sum(-1, keepdim=True)
    limit = torch.where(t > 0, 1.5**2, 4.0**2)
    scale = (limit / t.abs().clamp_min(1e-8)).clamp_max(1).sqrt()
    step = v * scale
    return step * _tanc(t * scale.square()), step


def exp0(v, k):
    return _exp0_and_step(v, k)[0]


def exp_at(x, v, k):
    """Möbius addition x (+)_k exp0(v); v is in orthonormal frame coordinates."""
    y = exp0(v, k)
    c = k / 4
    xx = x.square().sum(-1, keepdim=True)
    yy = y.square().sum(-1, keepdim=True)
    xy = (x * y).sum(-1, keepdim=True)
    num = (1 - 2*c*xy - c*yy)*x + (1 + c*xx)*y
    den = 1 - 2*c*xy + c.square()*xx*yy
    z = num / den.clamp_min(1e-7)
    # Only affects hyperbolic points within 1e-5 (relative squared radius) of the boundary.
    frac = -c * z.square().sum(-1, keepdim=True)
    return z * ((1 - 1e-5) / frac.clamp_min(1 - 1e-5)).sqrt()


def block_dist2(x, y, k):
    """Squared geodesic length, per block. The chordal form avoids acos near 1."""
    def factor(z):
        return (1 + (k/4) * z.square().sum(-1, keepdim=True)).clamp_min(1e-6)
    chord2 = (x-y).square().sum(-1, keepdim=True) / (factor(x) * factor(y))
    return (chord2 * _asinc((k/4) * chord2).square()).squeeze(-1)


class ProductGeometry(nn.Module):
    def __init__(self, dim=64, blocks=8, bound=0.1, flat=False, balanced=False):
        super().__init__()
        if blocks < 1 or dim % blocks or dim // blocks < 2 or bound <= 0:
            raise ValueError("Need equal blocks of at least two dimensions and a positive curvature bound")
        if balanced and (flat or blocks < 2):
            raise ValueError("Balanced geometry needs at least two trainable factors")
        self.blocks, self.dim, self.bound, self.balanced = blocks, dim, bound, balanced
        init = torch.linspace(-0.3, 0.3, blocks) if not flat else torch.zeros(blocks)
        if balanced:
            init = 2 * init  # identical initial curvatures for both experiments
        self.raw = nn.Parameter(init.atanh(), requires_grad=not flat)

    @property
    def curvature(self):
        t = self.raw.tanh()
        # Optional zero-sum control. The sign of any individual factor is free.
        return self.bound * ((t - t.mean()) * 0.5 if self.balanced else t)

    def _blocks(self, z):
        return z.unflatten(-1, (self.blocks, self.dim // self.blocks))

    def encode(self, u):
        return exp0(self._blocks(u), self.curvature[:, None]).flatten(-2)

    def encode_with_step(self, u):
        """Return the point and its origin tangent after the numerical step limit."""
        point, step = _exp0_and_step(self._blocks(u), self.curvature[:, None])
        return point.flatten(-2), step.flatten(-2)

    def advance(self, x, velocity):
        return exp_at(self._blocks(x), self._blocks(velocity), self.curvature[:, None]).flatten(-2)

    def distance2(self, x, y):
        return block_dist2(self._blocks(x), self._blocks(y), self.curvature[:, None]).sum(-1)
