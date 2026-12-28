# When does curvature improve prediction at fixed dimension?

The target here is held-out prediction of an observed transition. States
need no underlying Riemannian metric. The model uses the score in
[the paired transition loss](toy/transition_loss.py). For a source $i$,
action $a$ and candidate future $j$ define

$$
A_{ij}=1+d_\kappa(p_{i,a},z_j)^2/s^2,\qquad
P_\theta(j\mid i,a)=\frac{1/A_{ij}}{\sum_l 1/A_{il}} .
$$

The code fits pairings with score $-\log A_{ij}$. The normalized probability
above gives a separate, directly observable finite-state log-loss metric.
Candidate states are fixed across models. Use the same link, dimension and
predictor family in every comparison.

## A strict separation

For every $D\ge2$, choose odd $n>D+2$ and states $0,\ldots,n-1$ with a
single action. Write $r_{ij}=\min(|i-j|,n-|i-j|)$. Specify the transition
table directly by

$$
B_{ij}=1+r_{ij}^2,\qquad P_*(j\mid i)\propto 1/B_{ij}.
$$

Sample sources uniformly. The encoder may represent any finite table and
the predictor can output its input. Suppose at least one factor has dimension
at least two and admits $\kappa=(2\pi/(ns))^2$. Then

$$
\inf_{\rm curved} L_{\rm pred} < \inf_{\rm flat} L_{\rm pred}
$$

for both conditional negative log likelihood and the prediction term of
the paired loss. The same strict inequality holds for the two-term paired
objective with any positive anchor weight. This is an existence result
for a fixed distance-based scoring rule. The flat lower bound allows
arbitrary prediction centers, even ones with no relation to the encoder.

**Construction.** Put the $n$ codes equally spaced along a great circle of
radius $R=ns/(2\pi)$ in the positive factor. Keep every other coordinate
constant and use zero predicted velocity. The shorter arc between codes has
length $s r_{ij}$, so $A=B$. This attains the true conditional distribution
and both Bayes pairing logits. The data specified only transition frequencies.

**Obstruction for flat codes.** For arbitrary $p_i,z_j\in\mathbb R^D$,

$$
A_{ij}=(1+\|p_i\|^2/s^2)+\|z_j\|^2/s^2-2p_i^\top z_j/s^2.
$$

The two additive matrices have rank at most one each and the inner-product
matrix has rank at most $D$. Therefore $\operatorname{rank} A\le D+2$.
The entrywise reciprocal of the predicted probability table is a positive
row scaling of $A$ and obeys the same bound.

**Full rank of the target.** Let $m=(n-1)/2$ and $b_l=B_{0l}$ with cyclic
indices. The second difference $b_{l-1}-2b_l+b_{l+1}$ equals $2$ except at
$l=\pm m$, where it equals $2-n$. On the Fourier mode $j=1,\ldots,n-1$
this gives

$$
-4\sin^2(\pi j/n)\widehat b_j
=-2n\cos(2\pi jm/n)=-2n(-1)^j\cos(\pi j/n)\ne0 .
$$

The zero mode is a positive sum. The circulant matrix $B$ thus has all
$n$ eigenvalues nonzero.

**Why the gap is strict even for an infimum.** For log loss, approaching
the Bayes risk forces every conditional probability to converge to its
positive true value by strict propriety on a finite alphabet. The entrywise
reciprocal tables would converge to a row scaling of $B$. This contradicts
closedness of rank at most $D+2$ (all larger minors vanish).

For paired loss, approaching Bayes risk forces convergence of every pairing
logit by strict convexity of conditional logistic risk and full support.
Consider specifically the two observed pairs $(i,j),(0,0)$. Exponentiating
the negative logit gives

$$
\frac{A_{ij}A_{00}}{A_{i0}A_{0j}}
\ \longrightarrow\ \frac{B_{ij}B_{00}}{B_{i0}B_{0j}}.
$$

Both sides are invertible row and column scalings of their original
matrices. The same rank contradiction applies. The curved construction
simultaneously attains the two Bayes risks, so adding the anchor preserves
strict separation.

## Consequences for the experiment

- For $D=64$, $K=8$, $n=67$ and $s=1$, the curvature needed is approximately
  $0.00879448$. The free and balanced models can both realize the example.
  The latter can put the opposite curvature in an unused factor. This
  shows why predicting well need not identify the sign of every factor.
- The example establishes an advantage of the score family at fixed
  dimension. It gives no strict ordering between free and balanced.
  A general learned pairwise classifier could bypass the rank obstruction.
  The result concerns distributions over futures, not deterministic MSE,
  closed-loop planning, finite-sample generalization or optimizer convergence.
- For Push-T compare flat residual, free and balanced with the same paired
  objective and training budget. Evaluate action-conditioned prediction
  alone on the same held-out pairs, plus physical rollout error and planning
  success. An improvement in the auxiliary anchor alone is insufficient.
