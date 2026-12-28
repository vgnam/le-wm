"""Action-conditioned velocity fields on eight stereographic factors."""
import math

import torch
from torch import nn
from torch.nn import functional as F

HORIZONS = (1, 2, 4, 8)


def log_origin(x, k):
    """Inverse of toy.curvature.exp0 within the chart, smooth at zero curvature."""
    t = k * x.square().sum(-1, keepdim=True) / 4
    r = t.abs().clamp_min(1e-8).sqrt()
    ratio = torch.where(t > 0, torch.atan(r), torch.atanh(r.clamp_max(1-1e-6))) / r
    return x * torch.where(t.abs() < 1e-3, 1 + t * (-1/3 + t * (1/5 - t/7)), ratio)


class ProductPredictor(nn.Module):
    """Project local features to common tokens, then use independent block MLPs."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(12, 64, bias=False)
        self.identity = nn.Parameter(torch.randn(8, 64) * 0.02)
        self.norm = nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 3 * 64)
        self.out = nn.Linear(64, 64)
        # Leading dimension indexes 8 independent experts. Last output is a logit.
        self.up = nn.Parameter(torch.empty(8, 68, 112))
        self.down = nn.Parameter(torch.empty(8, 112, 5))
        self.bias = nn.Parameter(torch.zeros(8, 4))
        nn.init.uniform_(self.up, -1/math.sqrt(68), 1/math.sqrt(68))
        nn.init.uniform_(self.down, -1/math.sqrt(112), 1/math.sqrt(112))

    def forward(self, z, action, geometry):
        # Work at the origin within each factor. Different factors communicate
        # only after a learned projection into a common feature space.
        x = z.float().reshape(-1, 8, 4)
        k = geometry.curvature[:, None]
        u = log_origin(x, k)
        scale = (1 + k * x.square().sum(-1, keepdim=True) / 4).clamp_min(1e-6).reciprocal()
        features = torch.cat([u, x, action.float()[:, None].expand(-1, 8, -1),
                              (k / geometry.bound).expand_as(scale), scale], -1)
        tokens = self.embed(features) + self.identity
        qkv = self.qkv(self.norm(tokens)).view(-1, 8, 3, 4, 16)
        q, key, val = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(q, key, val)
        tokens = tokens + self.out(context.transpose(1, 2).reshape(-1, 8, 64))
        local = torch.cat([tokens, u], -1).transpose(0, 1)
        hidden = F.silu(torch.bmm(local, self.up))
        raw = torch.bmm(hidden, self.down).transpose(0, 1).float()
        gate = 2 * raw[..., 4:].sigmoid()
        velocity = (raw[..., :4] + self.bias) * gate
        return velocity.flatten(1)


def windows(train_rows, num_frames):
    """Precompute valid prefixes. A missing outgoing edge terminates a window."""
    valid = torch.zeros(num_frames+8, dtype=torch.bool, device=train_rows.device)
    valid[train_rows] = True
    starts = train_rows[:, None]
    edges = starts + torch.arange(8, device=train_rows.device)
    length = valid[edges].int().cumprod(1).sum(1, keepdim=True)
    steps = torch.tensor(HORIZONS, device=train_rows.device)[None]
    # Pad with the episode's own last frame and last valid action. Later
    # predictions are masked. Attention and LayerNorm never mix batch rows.
    targets = starts + torch.minimum(steps, length)
    actions = torch.minimum(edges, starts + length - 1)
    return torch.cat([starts, targets], 1), actions, steps <= length
