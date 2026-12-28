"""Self-supervised next-latent prediction on a product manifold."""

import math

import torch


def covariance_penalty(steps):
    """Mean squared eigenvalue error of the centered tangent covariance."""
    if steps.ndim != 2 or steps.shape[0] < 2 or not steps.shape[1]:
        raise ValueError("Expected [batch >= 2, dimension >= 1] tangent vectors")
    x = steps - steps.mean(0, keepdim=True)
    cov = (x.T @ x) / x.size(0)
    eye = torch.eye(x.size(1), dtype=x.dtype, device=x.device)
    return (cov - eye).square().sum() / x.size(1)


def relative_prediction(geometry, current, predicted, target, *, eps=1e-6):
    """Compare next-state error to persistence and a lower bound for fixed codes.

    Use a shuffled batch. The cyclic shift is a permutation, so this bound
    costs O(batch * dim) and needs no all-pairs distance matrix.
    """
    if current.ndim != 2 or current.shape != target.shape or predicted.shape != target.shape:
        raise ValueError("Expected three equally sized [batch, dimension] code matrices")
    if current.size(0) < 2 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("Need at least two transitions and positive finite eps")

    def error(x):
        return geometry.distance2(x, target).mean() / target.size(1)

    prediction = error(predicted)
    persistence = error(current)
    constant_floor = 0.25 * error(target.roll(1, dims=0))
    reference = torch.minimum(persistence, constant_floor)
    # Keep the reference differentiable. Scaling every distance toward zero
    # moves the ratio toward chance (1), never toward perfect prediction (0).
    relative = (2 * prediction + eps) / (prediction + reference + eps)
    return relative, prediction, persistence, constant_floor


def relative_losses(geometry, encoded, predicted, steps):
    """Inputs concatenate both times in [all current, all next] order."""
    if encoded.shape != steps.shape or encoded.size(0) != 2 * predicted.size(0):
        raise ValueError("Need one current and one next code and tangent per prediction")
    current, target = encoded.chunk(2)
    relative, _, _, _ = relative_prediction(geometry, current, predicted, target)
    u, v = steps.chunk(2)
    regularizer = (covariance_penalty(u) + covariance_penalty(v)) / 2
    return relative, regularizer
