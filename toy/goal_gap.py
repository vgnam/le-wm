"""Goal cost differences and finite-candidate regret. See GOAL_GAP.md."""

import torch


def gap_terms(scores, costs):
    """Mean squared residual range and mean residual variance over candidates.

    Both inputs have shape [..., candidates, goals]. Leading axes can index
    independent planning tasks. Costs are fixed external observations.
    """
    if scores.shape != costs.shape or scores.ndim < 2 or scores.size(-2) < 2 or scores.numel() == 0:
        raise ValueError("Expected matching nonempty [..., candidates >= 2, goals] arrays")
    error = scores - costs.detach()
    span = error.amax(dim=-2) - error.amin(dim=-2)
    dense = error - error.mean(dim=-2, keepdim=True)
    return span.square().mean(), dense.square().mean()


def goal_gap_loss(geometry, predicted, goals, costs):
    """Listwise loss for predicted endpoints and goal codes in the same chart."""
    if predicted.ndim < 2 or predicted.ndim != goals.ndim or predicted.shape[-1] != goals.shape[-1]:
        raise ValueError("Expected endpoint and goal code matrices with the same feature dimension")
    scores = geometry.distance2(predicted.unsqueeze(-2), goals.unsqueeze(-3)) / predicted.size(-1)
    worst, dense = gap_terms(scores, costs)
    return worst + dense


@torch.no_grad()
def image_costs(frames):
    """All-pairs pixel MSE in the input frame units. No trainable targets."""
    if frames.ndim < 2 or frames.size(0) < 2:
        raise ValueError("Need at least two frames")
    x = frames.flatten(1).float()
    # Subtract shared background before the Gram product. No [B,B,pixels] tensor.
    x = x - x.mean(0, keepdim=True)
    norm = x.square().mean(1, keepdim=True)
    costs = torch.addmm(norm + norm.T, x, x.T, alpha=-2 / x.size(1))
    return costs.clamp_min_(0).fill_diagonal_(0)


@torch.no_grad()
def flat_loss_floor(costs, dim):
    """Lower bound for all squared Euclidean scores of latent dimension dim."""
    if dim < 1 or costs.ndim < 2 or costs.size(-2) < 2 or costs.numel() == 0:
        raise ValueError("Need positive dimension and nonempty candidate/goal matrices")
    c = costs.double()
    c = c - c.mean(dim=-2, keepdim=True)
    c = c - c.mean(dim=-1, keepdim=True)
    tail = torch.linalg.svdvals(c)[..., dim:]
    return 5 * tail.square().sum(-1).mean() / (c.size(-1) * c.size(-2))
