"""Shared action dynamics and a conditional goal metric for product manifolds."""
import torch
from torch import nn
from torch.nn import functional as F

from toy.curvature import ProductGeometry, _exp0_and_step, block_dist2, exp_at
from toy.product_predictor import log_origin


class FactorGeometry(ProductGeometry):
    """Equal-width factors, with no special case in the model for a given K."""

    def __init__(self, dim, blocks):
        super().__init__(dim, blocks)
        # A single factor has no partner of opposite sign. Start it at zero.
        if blocks == 1:
            nn.init.zeros_(self.raw)
        self.width = dim // blocks
        index = torch.arange(dim) // self.width
        self.register_buffer('mask', F.one_hot(index, blocks).T.float(), persistent=False)

    def distances(self, x, y):
        return block_dist2(self._blocks(x.float()), self._blocks(y.float()), self.curvature[:, None])

    def lift(self, x):
        # Fixed-size tokens in the original coordinate order. Every input and
        # output column remains in use for every K, including K=1.
        return x.flatten(-2).unsqueeze(-2) * self.mask

    def width_feature(self, like):
        return torch.full_like(like, self.width / self.dim)


class UnequalGeometry(FactorGeometry):
    """Compact D-dimensional state with zero padding only inside manifold ops."""

    def __init__(self, widths):
        widths = tuple(widths)
        if not widths or any(not isinstance(d, int) or d < 2 for d in widths):
            raise ValueError("Each factor needs at least two coordinates")
        super().__init__(max(widths)*len(widths), len(widths))
        self.dim = sum(widths)
        self.widths = widths
        index = torch.arange(self.blocks).repeat_interleave(torch.tensor(widths))
        self.mask = F.one_hot(index, self.blocks).T.float()
        valid = torch.arange(self.width)[None] < torch.tensor(widths)[:, None]
        self.register_buffer('packed', valid.flatten().nonzero().flatten(), persistent=False)
        self.register_buffer('sizes', torch.tensor(widths).float()[:, None]/self.dim, persistent=False)

    def _blocks(self, z):
        padded = z.new_zeros(*z.shape[:-1], self.blocks*self.width)
        return padded.index_copy(-1, self.packed, z).unflatten(-1, (self.blocks, self.width))

    def compact(self, x):
        return x.flatten(-2).index_select(-1, self.packed)

    def lift(self, x):
        return self.compact(x).unsqueeze(-2) * self.mask

    def width_feature(self, like):
        return self.sizes.expand_as(like)

    def encode_with_step(self, u):
        point, step = _exp0_and_step(self._blocks(u), self.curvature[:, None])
        return self.compact(point), self.compact(step)

    def encode(self, u):
        return self.encode_with_step(u)[0]

    def advance(self, x, velocity):
        return self.compact(exp_at(self._blocks(x), self._blocks(velocity), self.curvature[:, None]))


def make_geometry(dim, blocks, widths=None):
    if blocks < 1 or dim < 2*blocks:
        raise ValueError("Need 1 <= K <= D/2")
    if widths is None:
        d, extra = divmod(dim, blocks)
        widths = [d + (i < extra) for i in range(blocks)]
    if len(widths) != blocks or sum(widths) != dim:
        raise ValueError("Expected K widths summing to D")
    if len(set(widths)) == 1:
        return FactorGeometry(dim, blocks)
    return UnequalGeometry(widths)


class SharedDynamics(nn.Module):
    """One set of projections, attention and gated velocities for all factors."""

    def __init__(self, dim=32, action_dim=2):
        super().__init__()
        self.embed = nn.Linear(2*dim + action_dim + 3, 64)
        self.norm = nn.LayerNorm(64)
        self.qkv = nn.Linear(64, 192)
        self.out = nn.Linear(64, 64)
        self.field = nn.Sequential(nn.Linear(64, 224), nn.SiLU(),
                                   nn.Linear(224, 184), nn.SiLU(), nn.Linear(184, dim+1))

    def forward(self, z, action, geometry, return_gate=False):
        x = geometry._blocks(z.float())
        k = geometry.curvature[:, None]
        u = log_origin(x, k)
        scale = (1 + k * x.square().sum(-1, keepdim=True) / 4).clamp_min(1e-6).reciprocal()
        features = torch.cat([geometry.lift(u), geometry.lift(x),
                              action.float()[:, None].expand(-1, geometry.blocks, -1),
                              (k / geometry.bound).expand_as(scale), scale,
                              geometry.width_feature(scale)], -1)
        h = self.embed(features)
        qkv = self.qkv(self.norm(h)).view(len(z), geometry.blocks, 3, 4, 16)
        q, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        context = F.scaled_dot_product_attention(q, key, value)
        raw = self.field(h + self.out(context.transpose(1, 2).reshape_as(h))).float()
        # Stretched sigmoid permits exact copies without forcing a fixed top-k.
        gate = (1.2 * raw[..., -1:].sigmoid() - 0.1).clamp(0, 1)
        velocity = (raw[..., :-1] * geometry.mask * gate).sum(-2)
        return (velocity, gate.squeeze(-1)) if return_gate else velocity


class GoalMetric(nn.Module):
    """A single weight vector for all candidates of a (start, goal) pair."""

    def __init__(self, dim, blocks):
        super().__init__()
        self.register_buffer('scale2', torch.ones(blocks))
        self.score = nn.Sequential(nn.Linear(2*dim+4, 32), nn.SiLU(),
                                   nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 1, bias=False))

    def features(self, start, goal, geometry):
        k = geometry.curvature[:, None]
        u = log_origin(geometry._blocks(start.float()), k)
        v = log_origin(geometry._blocks(goal.float()), k)
        delta = geometry.distances(start, goal) / self.scale2
        extra = torch.stack([delta.log1p(), geometry.curvature.expand_as(delta) / geometry.bound,
                             u.square().mean(-1), v.square().mean(-1)], -1)
        return torch.cat([geometry.lift(u), geometry.lift(v), extra], -1)

    def weights(self, features):
        return self.score(features).squeeze(-1).softmax(-1)

    def forward(self, start, goal, endpoints, geometry):
        # start and goal [B,D], endpoints [B,S,D]
        weights = self.weights(self.features(start, goal, geometry))
        cost = geometry.distances(endpoints, goal[:, None]) / self.scale2
        return (cost * weights[:, None]).sum(-1)
