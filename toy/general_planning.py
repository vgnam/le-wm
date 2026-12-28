"""Fit a start/goal-conditioned metric on train-only action alternatives."""
import torch
from torch.nn import functional as F

from toy.general_product import GoalMetric
from toy.product_predictor import windows


def image_ids(frames, rows):
    """Group by exact pixel equality. No simulator, rewards, or state metadata."""
    groups = {}
    ids = []
    for part in rows.split(1024):
        for image in frames[part].cpu().numpy():
            ids.append(groups.setdefault(image.tobytes(), len(groups)))
    return torch.tensor(ids, device=frames.device)


def alternatives(start_ids, goal_ids, generator, samples=16):
    """Sample alternatives from each identical start. Mask duplicate positives."""
    sorted_ids, order = start_ids.sort(stable=True)
    lower = torch.searchsorted(sorted_ids, start_ids)
    upper = torch.searchsorted(sorted_ids, start_ids, right=True)
    u = torch.rand(len(order), samples, device=order.device, generator=generator)
    indices = order[lower[:, None] + (u * (upper - lower)[:, None]).long()]
    return indices, goal_ids[indices] != goal_ids[:, None]


@torch.no_grad()
def make_examples(view, data, metric, generator):
    geom = view.model.geometry
    frames, actions, valid = windows(data.train_rows, len(data.frames))
    mask = valid[:, -1]
    starts, goals = frames[mask, 0], frames[mask, -1]
    steps = actions[mask]
    assert len(starts) == 46800 and not torch.isin(steps, data.val_rows).any()
    rows, inv = torch.cat([starts, goals]).unique(return_inverse=True)
    identities = image_ids(data.frames, rows)
    source, target = identities[inv].chunk(2)
    indices, negative = alternatives(source, target, generator)
    assert (source[indices] == source[:, None]).all()
    from toy.grid9_l3_ranking import encode
    z = encode(view, data.frames[rows])
    x, goal = z[inv].chunk(2)
    pred = torch.cat([view.rollout(x[b, None], data.actions[steps[b]])[:, -1]
                      for b in torch.arange(len(x), device=x.device).split(1024)])
    # Estimate a unit of squared distance per factor from the train marginal.
    perm = torch.randperm(len(x), generator=generator, device=x.device)
    metric.scale2.copy_(geom.distances(x, x[perm]).mean(0).clamp_min(1e-6))
    features = metric.features(x, goal, geom)
    correct = geom.distances(pred, goal)
    delta = torch.cat([geom.distances(pred[indices[b]], goal[b, None]) - correct[b, None]
                       for b in torch.arange(len(x), device=x.device).split(1024)])
    keep = negative.any(1)
    info = dict(train_windows=len(x), distinct_starts=source.unique().numel(),
                queries=int(keep.sum()), valid_pairs=int(negative.sum()), alternatives=indices.shape[1])
    return features[keep], delta[keep] / metric.scale2, negative[keep], info


def pair_loss(weights, delta, valid, temperature=0.05):
    # Negative cost minus positive cost. All candidates share the query weights.
    margins = (weights[:, None] * delta).sum(-1) / temperature
    return ((F.softplus(-margins) * valid).sum(-1) / valid.sum(-1).clamp_min(1)).mean()


def calibrate(view, data, seed, epochs=30, batch=256):
    geom = view.model.geometry
    device = geom.raw.device
    torch.manual_seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    head = GoalMetric(geom.dim, geom.blocks).to(device)
    if geom.blocks == 1:
        # A one-component softmax is identically one. Preserve original scores.
        return head.eval().requires_grad_(False), dict(epochs=0, reason='single factor', params=0)
    x, diff, valid, info = make_examples(view, data, head, generator)
    assert len(x) >= batch and not any(t.requires_grad for t in (x, diff))
    opt = torch.optim.AdamW(head.parameters(), lr=.001, weight_decay=.05, fused=True)
    info.update(epochs=epochs, batch=batch, lr=.001, temperature=.05,
                params=sum(p.numel() for p in head.parameters()), history=[])
    for epoch in range(epochs):
        ids = torch.randperm(len(x), device=device, generator=generator)
        running = x.new_zeros(())
        for b in ids.split(batch):
            opt.zero_grad(set_to_none=True)
            loss = pair_loss(head.weights(x[b]), diff[b], valid[b])
            loss.backward()
            opt.step()
            running += loss.detach() * len(b)
        if not running.isfinite():
            raise FloatingPointError('Non-finite metric loss')
        info['history'].append(float(running / len(x)))
    return head.eval().requires_grad_(False), info


def conditional_costs(head):
    """CleanJepa CEM passes only final states to goal_cost. Bind the actual context
    here, outside the sample axis, while keeping the original rollout code."""
    from cleanjepa.planners._common import rollout_costs

    def score(view, init_emb, past_actions, candidates, goal_emb, max_batch):
        class Context:
            rollout = view.rollout

            def goal_cost(self, final, goal):
                return head(init_emb[:, -1], goal[:, -1], final[:, :, -1], view.model.geometry)

        return rollout_costs(Context(), init_emb, past_actions, candidates, goal_emb, max_batch)
    return score
