# Learning differences in goal cost on product manifolds

[Gu et al., ICLR 2019, §3.1, Eq. 2](https://openreview.net/references/pdf?id=rkrSsNcFm#page=4)
fit squared distance ratios to graph distances. [Wang et al., Action-Consequence
Alignment](https://arxiv.org/abs/2610.04539) penalize local alternatives that
outscore a factual action for its recorded goal. Here we fit **differences in
external goal costs** across a list of observed outcomes. The construction
below is a proposal for this repo. No priority claim is implied.

## Definition

For one start, let $u_i$ be $n\ge2$ candidate action sequences with measured
endpoints $y_i$. Let $g_j$ be $m$ goals. Let $p_i$ be the result of rolling
out the predictor under $u_i$, independent of which goal is used to score it.
Define

$$
C_{ij}=c(y_i,g_j),\qquad
S_{ij}=\frac{1}{D}\sum_{b=1}^K d_{\kappa_b}^2(p_{i,b},E_b(g_j)),
\qquad e_{ij}=S_{ij}-C_{ij}.
$$

The cost $c$ is fixed outside the learned representation. The loss is

$$
L=\frac{1}{m}\sum_j
\left[
(\max_i e_{ij}-\min_i e_{ij})^2+
\frac1n\sum_i(e_{ij}-\bar e_j)^2
\right].
$$

The range is the largest absolute error in a pairwise cost difference for
one goal. The variance is half the mean squared error of those differences
over all ordered pairs, including the diagonal. It supplies gradients to
intermediate candidates. Both are invariant to adding a constant per goal.
Both can be computed in $O(nm)$ once the scores are available.
The range term is sensitive to noisy outliers.

## 1. Finite candidate regret

For each goal let $i^*$ minimize true cost and choose $\hat i$ within
$\delta_j$ of the minimum predicted score. Direct substitution yields

$$
0\le C_{\hat i j}-C_{i^* j}
= S_{\hat i j}-S_{i^* j}+e_{i^*j}-e_{\hat i j}
\le \delta_j+\max_i e_{ij}-\min_i e_{ij}.
$$

For exact selection, mean squared regret over goals is at most $L$.
Mean regret is at most $\sqrt L$. For approximate selection add mean
$\delta_j$ to the latter bound. If the true gap to the runner-up exceeds
the range plus $\delta_j$, the best candidate is recovered. A constant
score over candidates incurs positive loss whenever any goal has varying
target costs. This does not exclude stationary collapsed parameters.

These are deterministic statements on the evaluated lists. For stochastic
transitions, use expected costs to bound expected-cost planning regret.
Single observed outcomes only certify realized costs. If a surrogate cost
differs uniformly from the task cost by $\epsilon$, task regret is at most
surrogate regret plus $2\epsilon$, by applying the error bound to the chosen
and optimal candidates. No such pixel-to-physics bound is assumed here.

## 2. A computable lower bound for every flat model

Let $H_k=I-\mathbf1\mathbf1^\top/k$ and let $\sigma_l$ be the decreasing
singular values of $H_n C H_m$. For any $D$-dimensional squared Euclidean
score, including arbitrary predicted endpoints and goal vectors,

$$
\boxed{L_{\rm flat}\ge \frac{5}{nm}\sum_{l>D}\sigma_l^2.}
$$

**Proof.** The variance of a column is no larger than its mean squared
deviation from the midpoint of its range, which is at most the squared
range divided by four. Hence $L\ge 5\|H_n e\|_F^2/(nm)$. Right centering
is an orthogonal projection. Expanding Euclidean squared distances leaves
$H_n S H_m=-2(H_n P)(H_m Z)^\top/D$, where $P,Z$ stack endpoints and
goals. This has rank at most $D$. For any rank-$D$ approximation, projecting
onto its column space captures at most the sum of the first $D$ squared
singular values of the target. Indeed the weights on left singular vectors
are squared projection lengths in $[0,1]$ summing to at most $D$. The
remaining energy lower-bounds squared error, as claimed.

This gives a test on a common, fixed table. A curved loss below the bound
certifies an advantage on **that loss** over all such flat scores. A zero
bound is inconclusive. A positive bound alone cannot establish an advantage
in regret. Even inaccurate scores can rank the best candidate correctly.
Goal-conditioned predicted endpoints, nonlinear score heads and lists with
$\min(n,m)\le D+1$ invalidate or trivialize this comparison.

## 3. Strict separation and a negative diagnostic

For $D=64$ take 67 circularly indexed outcomes and goals with cost
$C_{ij}=\min(|i-j|,67-|i-j|)^2/64$. The great-circle construction in
[the prediction note](PREDICTIVE_GEOMETRY.md) realizes these scores exactly
in a single positive factor. It uses curvature $(2\pi/67)^2$ and constant
coordinates elsewhere. Balanced can use the opposite curvature in an
inactive factor. The Fourier argument in that note gives 66 nonzero modes
after centering. The computed flat lower bound is $3.3579\,10^{-7}$.
[Tests](tests/test_goal_gap.py) verify both curved constructions below
$10^{-22}$. These are constructed parameters, not learned checkpoints.

For a separate diagnostic on archived Push-T outcomes, take each of the
256 starts in [sim.npz](results_pusht_physical/sim.npz), use its 89 endpoints
as both candidates and goals, and compute the squared position and wrapped
angle cost from [the ranking experiment](toy/pusht_metric_ranking.py).
The mean flat lower bound was about $1.6\,10^{-30}$ in float64, effectively
zero. This gives no evidence of a necessary curvature advantage here.
The data check uses physical states only for diagnosis.

~~~python
import math
import numpy as np
import torch
from toy.goal_gap import flat_loss_floor

x = torch.tensor(np.load("results_pusht_physical/sim.npz")["truth"], dtype=torch.double)
d = x[:, :, None] - x[:, None, :]
a = d[..., 4]
C = d[..., :4].square().sum(-1)/400 + (torch.atan2(a.sin(), a.cos())/(math.pi/9)).square()
print(flat_loss_floor(C, 64).item())
~~~

## 4. Training and evaluation

[The loss](toy/goal_gap.py) accepts scores from arbitrary rollout lengths
and fixed candidate-by-goal cost tables. [The optional trainer](toy/pusht_curvature.py)
uses one-step shuffled transitions, the future frames as goals, and pixel
MSE on the loader's input scale. It needs no Gaussian target or state labels.
In the [GX10 environment](MIXED_CURVATURE.md), use a fresh output directory.

~~~bash
"$PY" -m toy.pusht_curvature --objective gap --out "$d/gap_free"
"$PY" -m toy.pusht_curvature --objective gap --flat --out "$d/gap_flat"
"$PY" -m toy.pusht_curvature --objective gap --balanced --out "$d/gap_balanced"
~~~

The shuffled examples have different starts. Validation reports the mean
over full fixed-shuffle batches. This is a proxy for matching costs, **not**
a same-start planning guarantee. Keep list sizes fixed when comparing runs.
For direct planning evaluation, collect held-out branches from each common
start and score their predicted endpoints against the same goals. Report
the measured physical regret, the bound, and closed-loop success separately.
Do not train on the archived evaluation branches.
