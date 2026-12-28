"""Discrete, closed-loop beam search for a frozen Grid9 product-space model."""

import torch

from toy.curvature import block_dist2


def distances(geometry, x, y):
    if hasattr(geometry, 'distances'):
        return geometry.distances(x, y)
    shape = (geometry.blocks, geometry.dim // geometry.blocks)
    return block_dist2(x.unflatten(-1, shape), y.unflatten(-1, shape),
                       geometry.curvature[:, None])


def reliability(motion, error):
    """Compare one-step prediction with copying the previous observation.

    One pseudo-observation shared across blocks shrinks the estimate towards
    equal weighting when little motion or history is available.
    """
    total = motion + error
    prior = total.mean(-1, keepdim=True).clamp_min(1e-8)
    w = (motion + prior) / (total + 2 * prior)
    return w / w.mean(-1, keepdim=True)


class DiscreteMPC:
    """Common observation feedback for search over executable moves.

    The caller supplies stable episode indices, including when a batch shrinks.
    Reset once per set of goals. No state labels, rewards or simulator queries.
    """

    def __init__(self, view, moves, mean, std, *, horizon=8, width=50,
                 adaptive=True, memory=True):
        if horizon < 1 or width < 1:
            raise ValueError("Expected positive horizon and beam width")
        if moves.shape != (5, 2) or mean.shape != (2,) or std.shape != (2,) or not (std > 0).all():
            raise ValueError("Expected five Grid9 moves and two valid action scales")
        self.view = view
        self.geometry = view.model.geometry
        self.actions = (moves.to(mean) - mean) / std
        self.horizon, self.width = horizon, width
        self.adaptive, self.memory = adaptive, memory

    def reset(self, batch):
        self.previous = self.actions.new_zeros(batch, self.geometry.dim)
        self.predicted = torch.zeros_like(self.previous)
        self.motion = self.actions.new_zeros(batch, self.geometry.blocks)
        self.error = torch.zeros_like(self.motion)
        self.seen = torch.zeros(batch, dtype=torch.bool, device=self.actions.device)
        self.history = []

    def _expand(self, z):
        # Expand one depth in one batched call to the frozen predictor.
        x = z.unsqueeze(-2).expand(*z.shape[:-1], 5, z.shape[-1])
        a = self.actions.expand(*z.shape[:-1], 5, 2)
        return self.view.predict(x.reshape(-1, 1, z.shape[-1]),
                                 a.reshape(-1, 1, 2)).reshape(x.shape)

    def _counts(self, rows, z):
        # Each entry stores one tried action per episode (-1 for inactive).
        states = torch.stack([s for s, _ in self.history], dim=1)[rows]
        tried = torch.stack([a for _, a in self.history], dim=1)[rows]
        match = (states - z[:, None]).abs().amax(-1) < 1e-5
        counts = tried.new_zeros(len(rows), 5)
        return counts.scatter_add_(1, tried.clamp_min(0), (match & (tried >= 0)).long())

    @torch.no_grad()
    def choose(self, rows, z, goal):
        """Return move indices for active rows after seeing their real frames."""
        if self.adaptive:
            mask = self.seen[rows, None]
            motion = distances(self.geometry, z, self.previous[rows])
            error = distances(self.geometry, z, self.predicted[rows])
            self.motion[rows] = 0.8 * self.motion[rows] + mask * motion
            self.error[rows] = 0.8 * self.error[rows] + mask * error
            weights = reliability(self.motion[rows], self.error[rows])
        else:
            weights = z.new_ones(len(z), self.geometry.blocks)
        allowed = torch.ones(len(rows), 5, device=z.device, dtype=torch.bool)
        if self.memory and self.history:
            counts = self._counts(rows, z)
            allowed = counts == counts.amin(1, keepdim=True)
        score, first = self.search(z, goal, weights, allowed)
        if not torch.isfinite(score).all():
            raise FloatingPointError("Non-finite planner score")
        move = score.masked_fill(~allowed, torch.inf).argmin(-1)
        self.previous[rows] = z
        self.predicted[rows] = first[torch.arange(len(rows), device=z.device), move]
        self.seen[rows] = True
        if self.memory:
            choices = rows.new_full((len(self.previous),), -1)
            choices[rows] = move
            self.history.append((self.previous.clone(), choices))
        return move


class GridBeam(DiscreteMPC):
    """Keep a separate beam per first action. Only that action is executed."""

    @property
    def expansions(self):
        return 5 + sum(25 * min(5 ** i, self.width) for i in range(self.horizon - 1))

    def search(self, start, goal, weights, allowed=None):
        first = self._expand(start)
        beam = first.unsqueeze(2)
        target, w = goal[:, None, None], weights[:, None, None]
        for depth in range(1, self.horizon + 1):
            if depth > 1:
                beam = self._expand(beam).flatten(2, 3)
            if depth != self.horizon and beam.shape[2] <= self.width:
                continue
            score = (distances(self.geometry, beam, target) * w).sum(-1)
            if depth == self.horizon:
                return score.amin(-1), first
            keep = score.topk(self.width, dim=2, largest=False).indices
            beam = beam.gather(2, keep[..., None].expand(-1, -1, -1, beam.shape[-1]))


class GridCategorical(DiscreteMPC):
    """CEM on move identities with a uniform exploration component."""

    samples, rounds, elites = 200, 5, 20

    @property
    def expansions(self):
        return self.rounds * self.samples * self.horizon

    def search(self, start, goal, weights, allowed):
        n, h, s = len(start), self.horizon, self.samples
        prior = start.new_full((n, h, 5), 0.2)
        prior[:, 0] = allowed.float() / allowed.sum(-1, keepdim=True)
        probs = prior
        # Reuse the first transition of the last sampled population for feedback.
        initial = start[:, None].expand(n, s, -1).reshape(n*s, 1, -1)
        for _ in range(self.rounds):
            ids = torch.multinomial(probs.flatten(0, 1), s, replacement=True)
            ids = ids.view(n, h, s).transpose(1, 2)
            moves = self.actions[ids].reshape(n*s, h, 2)
            # CleanJepa prepends the observed state to its predictions.
            states = self.view.rollout(initial, moves)[:, 1:].reshape(n, s, h, start.shape[-1])
            cost = (distances(self.geometry, states[:, :, -1], goal[:, None])
                    * weights[:, None]).sum(-1)
            top = cost.topk(self.elites, largest=False).indices
            elite = ids.gather(1, top[..., None].expand(n, self.elites, h))
            votes = torch.zeros_like(prior)
            votes.scatter_add_(2, elite.transpose(1, 2), start.new_ones(n, h, self.elites))
            probs = 0.9 * votes / self.elites + 0.1 * prior
        if not torch.isfinite(cost).all():
            raise FloatingPointError("Non-finite categorical cost")
        # All sampled sequences with the same first move share its prediction.
        # An unsampled move has zero elite votes and can never be selected.
        match = ids[:, :, :1] == torch.arange(5, device=start.device)
        index = match.long().argmax(1)
        first = states[:, :, 0].gather(1, index[..., None].expand(-1, -1, start.shape[-1]))
        return -votes[:, 0], first
