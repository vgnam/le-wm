# Next-latent prediction relative to two baselines

This [optional objective](toy/relative_prediction.py) uses a shuffled batch
of observed triples $(x_i,a_i,y_i)$ with $y_i=x_{i,t+1}$. Both frame batches
use the same encoder. Only the current code and action enter the predictor.
The future frame supplies a training target.

[LeJEPA, p. 12](https://arxiv.org/pdf/2511.08544#page=12) uses multiple
views per image. [LeWM, Fig. 1 and Eq. 3](https://arxiv.org/pdf/2603.19312)
uses temporal prediction and SIGReg. This experiment changes the prediction
normalization and uses a second-moment penalty related to
[VICReg](https://arxiv.org/abs/2105.04906). No claim of novelty is intended.

## Loss

Let $X_i=E(x_i)$, $Y_i=E(y_i)$, $P_i=F(X_i,a_i)$ and $d$ be product
geodesic distance. Write $A(U)=\sum_i d(U_i,Y_i)^2/(BD)$ for batch size $B$
and latent dimension $D$. Define

$$
R=A(P),\qquad C=A(X),\qquad
V=\frac1{4BD}\sum_i d(Y_i,Y_{\pi(i)})^2,\qquad M=\min(C,V)
$$

where $\pi$ cyclically shifts the shuffled batch by one. For each time
separately, form the centered covariance $\Sigma$ with divisor $B$ of the
origin tangent vectors **after** applying the numerical step cap. Let
$W(\Sigma)=\|\Sigma-I\|_F^2/D$. The training loss is

$$
L=\underbrace{\frac{2R+\epsilon}{R+M+\epsilon}}_{q}
   +\frac{W(\Sigma_X)+W(\Sigma_Y)}{2},\qquad \epsilon=10^{-6}.
$$

Both sides of the ratio receive gradients. Holding codes and geometry
fixed, the derivative of $q$ in $R$ is $(2M+\epsilon)/(R+M+\epsilon)^2>0$.
The preferred predictor therefore still minimizes squared geodesic error.
If all distances rescale by the same positive number, the version with
zero epsilon is unchanged whenever defined. Changing curvature can alter
relative distances, so it can still change the score.

## Batch guarantees

For every fixed prediction $p$, the triangle inequality implies

$$
d(Y_i,Y_{\pi(i)})^2
\le 2d(Y_i,p)^2+2d(Y_{\pi(i)},p)^2.
$$

Summing and using the permutation gives $V\le A((p,\ldots,p))$.
Consequently $q<1$ certifies strictly smaller error than copying the
current code and than **every** constant code on this batch. More generally,
$q\le a<1$ implies $R\le aM/(2-a)$ by rearranging and dropping the
nonpositive term $(a-1)\epsilon/(2-a)$. Failure to clear this threshold
is inconclusive because $V$ can be a loose lower bound. If all codes are
identical at both times with a perfect constant predictor, $q=1$ and $L=2$.

If a tangent covariance has rank $r$, then $W\ge (D-r)/D$ because each
missing eigenvalue contributes one to the squared Frobenius norm. Unit
covariance is possible for the discrete uniform law on the signed axes
$\{\pm\sqrt D\,e_j\}$ (with inactive clipping). See [the tests](tests/test_relative_prediction.py).
The penalty has no Gaussian target. Batch size must exceed $D$ to allow
full rank. Covariance is measured in the chosen origin chart.

## Limits and use

The statements assume exact metric distances. Numerical safeguards can
perturb the bound near chart limits. They concern the learned coordinates
and the evaluated batch. They do not guarantee action use, preservation
of all physical state, avoidance of stationary collapse, or improvement
in an external metric. Predictable nuisance features can satisfy them.
The reference can reward exaggerating temporal changes. For an ablation,
keep raw geodesic prediction and change only the regularizer.

In the [NanoJEPA environment](MIXED_CURVATURE.md), use a new output directory.

~~~bash
"$PY" -m toy.pusht_curvature --objective relative --out "$d/relative"
~~~

Training reports the mean batch ratio as `pred_loss` and the averaged
penalty as `covariance`. Validation computes one ratio over a fixed
shuffle of the held-out transitions. Read `val_relative` against one,
along with `val_geodesic_mse`, `val_persistence`, `val_constant_floor` and
`val_covariance`. The original trainer default stays unchanged.
