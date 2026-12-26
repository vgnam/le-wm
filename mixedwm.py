"""MixedWM: a JEPA world model that whitens its latent, reads its shape, then uses that shape.

Whiten: SIGReg is replaced by a layer that makes the batch covariance of the latent exactly I (`Whiten`).
Read:   circles (S^1 factors) are found in the frozen whitened latent (`shape.py`).
Shape:  the circle blocks are kept at radius sqrt(2) at every predicted step and compared by arc length;
        the remaining (flat) directions are compared by squared error, as in LeWM.

A model whose shape has not been read (`n_circles == 0`) is the Whiten-only arm: every shape operation is the
identity and all distances are the ones of LeWM.
"""

import torch
from torch import nn

from jepa import JEPA


class Whiten(nn.Module):
    """Hard whitening of the last dimension. No loss term is attached to it.

    train(): batch statistics (gradient flows through them); a running estimate is tracked.
    eval():  stored statistics, so planning is deterministic. Call `calibrate` before evaluating.

    With `running`, train() returns the latent whitened by the running estimate, so the coordinates do not jump from
    batch to batch (batch renormalisation, for a full covariance): the batch-whitened latent is moved to the running
    coordinates by a map without gradient. The gradient is that of batch whitening, so shrinking the latent still
    gains nothing; the batch covariance is I only on average.
    """

    def __init__(self, dim, eps=1e-4, momentum=0.01, running=False):
        super().__init__()
        self.running, self.seen = running, 0
        self.eps = eps
        self.momentum = momentum
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("cov", torch.eye(dim))

    def _cholesky(self, cov):
        # eps is RELATIVE to the latent scale: an absolute eps lets the encoder shrink and collapse.
        ridge = self.eps * cov.diagonal().mean()
        return torch.linalg.cholesky(cov + ridge * torch.eye(len(cov), device=cov.device, dtype=cov.dtype))

    def forward(self, z):
        dim = z.shape[-1]
        with torch.autocast(device_type=z.device.type, enabled=False):  # Cholesky is unsafe in bf16
            y = z.reshape(-1, dim).float()
            if self.training:
                if len(y) < 4 * dim:
                    raise ValueError(
                        f"{len(y)} latents cannot whiten {dim} dims: need at least 4x, better 8x "
                        "(lower embed_dim or raise loader.batch_size)"
                    )
                mean, cov = moments(y)
                with torch.no_grad():
                    self.seen += 1
                    # the running mode averages all batches so far until 1 / momentum of them were seen
                    m = max(self.momentum, 1 / self.seen) if self.running else self.momentum
                    self.mean.lerp_(mean, m)
                    self.cov.lerp_(cov, m)
            else:
                mean, cov = self.mean, self.cov
            chol = self._cholesky(cov)
            out = torch.linalg.solve_triangular(chol, (y - mean).T, upper=False).T
            if self.training and self.running:
                with torch.no_grad():
                    to_running = torch.linalg.solve_triangular(
                        self._cholesky(self.cov), torch.cat([chol, (mean - self.mean)[:, None]], 1), upper=False
                    )
                out = out @ to_running[:, :-1].T + to_running[:, -1]
        return out.reshape(z.shape)

    @torch.no_grad()
    def calibrate(self, z):
        """Replace the running statistics by those of `z` (un-whitened latents, at least 50k)."""
        mean, cov = moments(z.reshape(-1, z.shape[-1]).float())
        self.mean.copy_(mean)
        self.cov.copy_(cov)


def moments(y):
    mean = y.mean(0)
    centered = y - mean
    return mean, centered.T @ centered / len(y)


def unit(x, eps=1e-6):
    """x / |x|, with a fixed direction and zero gradient at the origin, where the map is undefined."""
    norm = x.norm(dim=-1, keepdim=True)
    ok = norm > eps
    fallback = torch.zeros_like(x)
    fallback[..., 0] = 1.0
    return torch.where(ok, x / torch.where(ok, norm, torch.ones_like(norm)), fallback)


class MixedWM(JEPA):
    def __init__(self, *args, whiten, **kwargs):
        super().__init__(*args, **kwargs)
        self.whiten = whiten
        dim = len(whiten.mean)
        # Shape = an orthonormal basis (columns) of the whitened latent. Its first 2 * n_circles columns are the
        # planes of the circles, two by two. Buffers, so the shape travels with the weights.
        self.register_buffer("basis", torch.eye(dim))
        self.register_buffer("n_circles", torch.tensor(0))

    @torch.no_grad()
    def set_shape(self, basis, n_circles):
        basis = torch.as_tensor(basis, dtype=self.basis.dtype, device=self.basis.device)
        dim = len(self.basis)
        if basis.shape != (dim, dim) or not 0 <= 2 * n_circles <= dim:
            raise ValueError(f"shape does not fit a latent of {dim} dims")
        if (basis.T @ basis - torch.eye(dim, device=basis.device)).abs().max() > 1e-4:
            raise ValueError("basis is not orthonormal")
        self.basis.copy_(basis)
        self.n_circles.fill_(n_circles)

    def _split(self, y):
        """Coordinates of y on the circles (..., n, 2) and on the flat part (..., D - 2n)."""
        y = y.float() @ self.basis
        n = int(self.n_circles)
        return y[..., : 2 * n].unflatten(-1, (n, 2)), y[..., 2 * n :]

    def project(self, y):
        """Put the circle blocks back on their circles; leave the flat part untouched."""
        if self.n_circles == 0:
            return y
        with torch.autocast(device_type=y.device.type, enabled=False):
            circles, flat = self._split(y)
            circles = 2**0.5 * unit(circles)
            return torch.cat([circles.flatten(-2), flat], -1) @ self.basis.T

    def distance(self, a, b):
        """Squared distance: arc length on each circle of radius sqrt(2), Euclidean on the flat part."""
        if self.n_circles == 0:
            return (a - b).pow(2).sum(-1)
        with torch.autocast(device_type=a.device.type, enabled=False):
            (ca, fa), (cb, fb) = self._split(a), self._split(b)
            ca, cb = unit(ca), unit(cb)
            sin = ca[..., 0] * cb[..., 1] - ca[..., 1] * cb[..., 0]
            angle = torch.atan2(sin, (ca * cb).sum(-1))
            return 2 * angle.pow(2).sum(-1) + (fa - fb).pow(2).sum(-1)

    def encode(self, info):
        info = super().encode(info)
        info["emb"] = self.project(self.whiten(info["emb"]))
        return info

    def predict(self, emb, act_emb):
        # `rollout` goes through here, so the shape is restored after every single step.
        return self.project(super().predict(emb, act_emb))

    def prediction_loss(self, pred, target):
        return self.distance(pred, target).mean() / pred.size(-1)

    def criterion(self, info_dict):
        pred = info_dict["predicted_emb"][..., -1, :]  # (B, S, D)
        goal = info_dict["goal_emb"][..., -1, :].detach()  # (B, D) or (B, S, D)
        if goal.ndim < pred.ndim:
            goal = goal.unsqueeze(1)
        return self.distance(pred, goal)  # (B, S)
