"""Paired transition classification using only intrinsic distances."""

import math

import torch
import torch.nn.functional as F


def pair_logit(geometry, source, target, scale=1.0):
    """Log odds for the observed matching versus swapping the two targets.

    The first and second halves of an iid batch form independent pairs.
    Features have shape [batch, dim]. Scale is a fixed distance, not a variance.
    """
    if source.ndim != 2 or source.shape != target.shape or not len(source) or len(source) % 2:
        raise ValueError("Expected matching [batch, dim] tensors with a positive even batch size")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Distance scale must be finite and positive")
    y1, y2 = target.chunk(2)
    swapped = torch.cat((y2, y1))
    true_cost = torch.log1p(geometry.distance2(source, target) / scale**2)
    swap_cost = torch.log1p(geometry.distance2(source, swapped) / scale**2)
    first, second = (swap_cost - true_cost).chunk(2)
    return first + second


def transition_losses(geometry, current, predicted, target, *, scale=1.0, pred_scale=1.0):
    """Return prediction and geometry risks. Both update the shared encoder."""
    prediction = pair_logit(geometry, predicted, target, pred_scale)
    anchor = pair_logit(geometry, current, target, scale)
    return F.softplus(-prediction).mean(), F.softplus(-anchor).mean()
