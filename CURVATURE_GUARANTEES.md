# What does balancing curvature guarantee?

This note analyzes [ProductGeometry](toy/curvature.py) and the one-step
[Push-T objective](toy/pusht_curvature.py). All identities use real arithmetic.
The example below uses the Taylor branches implemented near zero. The results
do not assume convergence of AdamW or any particular distribution of training data.

## 1. Geometry of an arbitrary number of factors

Let $K\ge 2$ and equip the latent space with the Riemannian product metric

$$
\mathcal M=\prod_{i=1}^K M_i^{d_i}(k_i),\qquad
g=\bigoplus_i g_i,\qquad D=\sum_i d_i.
$$

Each factor has constant sectional curvature $k_i$ and $d_i\ge 2$.
An extra one-dimensional factor is intrinsically flat and can be included
with fixed curvature zero. The implementation currently uses $d_i=D/K$
and the Push-T experiment uses $K=8$, $D=64$. The formulas below allow
unequal dimensions unless specified.

**Theorem.** For any orthonormal pair $X,Y$ in the product tangent space,

$$
\operatorname{sec}(X,Y)=\sum_i k_i
\left(\|X_i\|^2\|Y_i\|^2-\langle X_i,Y_i\rangle^2\right),
\qquad
\operatorname{Scal}(\mathcal M)=\sum_i d_i(d_i-1)k_i.
$$

**Proof.** In product coordinates the metric is block diagonal and each
block depends only on its own coordinates. The Christoffel formula thus
has no mixed terms. The curvature tensor splits by factors. Contracting
it with $X,Y,Y,X$ gives the first identity by constant sectional curvature
in each factor. In an adapted orthonormal basis each ordered pair of
different basis vectors within factor $i$ contributes $k_i$ to the scalar
curvature. Pairs in distinct factors contribute zero. Counting gives the
second identity.

The coefficients of $k_i$ in the first formula are nonnegative and sum
to at most $\sum_i\|X_i\|^2\|Y_i\|^2\le 1$. The sharp sectional curvature
bounds are therefore $\min(0,\min_i k_i)$ and $\max(0,\max_i k_i)$.
Planes inside a factor attain $k_i$, and mixed planes spanned by a vector
in each of two distinct factors attain zero. Flatness requires every $k_i=0$.
Even if free learning gives $k_i=B$ for all $i$, the product has mixed
planes of zero curvature.

For equal dimensions $d$, balancing $\sum_i k_i=0$ is equivalent to zero
scalar curvature. For unequal dimensions, take $d_1=2,d_2=3$ and
$(k_1,k_2)=(a,-a)$. Their sum is zero while scalar curvature is $-4a$.
To enforce zero scalar curvature set $w_i=d_i(d_i-1)$ and use

$$
k_i=\frac B2\left(t_i-\frac{\sum_j w_jt_j}{\sum_j w_j}\right).
$$

Multiplying by $w_i$ and summing proves the constraint. This weighted
variant differs from the current implementation for unequal dimensions.
The remaining sections analyze the original unweighted parameterization.

## 2. Exact feasible set and a sharp bound

Write $B>0$, $t_i=\tanh r_i$, and $P=I-\mathbf1\mathbf1^\top/K$.
For finite real parameters, free curvature is $k=Bt$ and balanced curvature
is $k=(B/2)Pt$. Their feasible sets are exactly

$$
\mathcal F=(-B,B)^K,\qquad
\mathcal B=\{k:\ \mathbf1^\top k=0,\quad \max_i k_i-\min_i k_i<B\}.
$$

**Proof.** The free case follows from the range of tanh. Centering preserves
pairwise differences, giving both necessary conditions for the balanced case.
Conversely, set $t_i=(2k_i-\max_j k_j-\min_j k_j)/B$. The range condition
gives $|t_i|<1$ and centering gives $Pt=2k/B$. Take $r_i=\operatorname{atanh}t_i$.

Thus a nonzero balanced vector has both signs. It can have one positive and
$K-1$ negative entries. Its sharp individual bound is
$|k_i|<B(K-1)/K$, since $k_i=K^{-1}\sum_j(k_i-k_j)$.
The sharp mean square bound in the closure is

$$
\frac1K\sum_i k_i^2=\frac{B^2}{4}
\left(\frac1K\sum_i t_i^2-\bar t^2\right)
\le B^2\frac{\lfloor K^2/4\rfloor}{K^2}.
$$

**Proof.** The variance is strictly convex in each individual $t_i$ for
$K>1$, so every maximizer on the closed cube is a vertex. With $p$ entries
equal to $+1$ the mean square of $k$ is $B^2 p(K-p)/K^2$. This is largest
when $p$ is a nearest integer to $K/2$. For odd $K$ the two groups differ
in size by one and have different magnitudes. For $K=8$ and $B=0.1$ the
maximum requires four entries of each sign, with $k_i=\pm0.05$. A single
entry can approach $0.0875$ in another configuration. Finite parameters
can approach these limits. Floating-point tanh can round to an endpoint.

## 3. Which learning signal survives?

Let $L(\theta,k)$ be any differentiable loss with network weights $\theta$
fixed. Let $g_i=\partial L/\partial k_i$ include all paths through encoding,
the joint predictor, the update and the metric. By the chain rule,

$$
\frac{\partial L}{\partial r_i}=
\begin{cases}
B(1-t_i^2)g_i & \text{free},\\
\frac B2(1-t_i^2)(g_i-\bar g) & \text{balanced}.
\end{cases}
$$

Balanced removes a common additive component of the curvature gradient
exactly. At finite raw parameters, stationarity in those parameters is
equivalent to equal $g_i$ for balanced, and to all $g_i=0$ for free.
Near saturation the raw gradients can be tiny in either model.

For any $0<\rho<B$, the minimum of the linearized change $g^\top k$ over
$k=(\rho/2)Pt$, $|t_i|\le1$, is $-(\rho/2)\sum_i|g_i-\bar g|$.
Indeed, $P$ is symmetric and each $t_i$ can minimize its own term by taking
the opposite sign to $g_i-\bar g$. For free $k=\rho t$ the minimum is
$-\rho\sum_i|g_i|$. At a flat geometry, equal negative gradients give
free a descent direction toward all positive curvatures while every balanced
direction has zero first derivative.

Since $0\in\mathcal B\subset\mathcal F$, the infima of the **same training
objective**, with identical choices of network weights available, satisfy

$$
\inf_{\theta,k\in\mathcal F} L(\theta,k)
\le \inf_{\theta,k\in\mathcal B} L(\theta,k)
\le \inf_\theta L(\theta,0).
$$

The last model is the flat residual control. Standard NanoJEPA uses a
different predictor. This ordering concerns objective values alone.

## 4. Identical tangent data can favor opposite signs

Consider a valid special case of the one-step computation. The predictor
returns zero velocity, so the predicted point is the encoded current point.
In every block take current and target tangent vectors $u=e_1$, $v=e_2$.
Hold them fixed. SIGReg acts on these tangent vectors and is constant in $k$.
Define $f(k)=d_k^2(\operatorname{Exp}_0 u,\operatorname{Exp}_0 v)$.

**Claim.** Near zero,

$$
f(k)=2-\frac{k}{3}-\frac{2k^2}{45}+O(k^3).
$$

**Proof.** In the coordinates of the code both points are scaled by
$a=1+k/12+k^2/120+O(k^3)$. Orthogonality gives

$$
q=\frac{2a^2}{(1+ka^2/4)^2}=2-\frac{2k}{3}+\frac{4k^2}{45}+O(k^3).
$$

Squaring the series for the inverse sine factor gives
$f=q+kq^2/12+k^2q^3/90+O(k^3)$. Substitution proves the claim.
All numerical guards are inactive in this neighborhood.

For any $K$ factors with these tangent data the mean squared distance per block is

$$
\frac1K\sum_i f(k_i)
=2-\frac{\bar k}{3}-\frac{2}{45K}\|k\|_2^2+O(\|k\|_2^3).
$$

Normalizing the sum by $D$ multiplies this mean by $K/D$. Free can
decrease the loss at first order by increasing every curvature. Balanced
cancels that term, yet **flat is a strict local maximum on the balanced
subspace** in this example. Every sufficiently small nonzero feasible
perturbation decreases the loss. In a small balanced box the quadratic
term favors the largest variance, attained at the vertices described in
Section 2. This local expansion gives no guarantee of optimizer convergence.

A finite check with four values $+0.049$ and four $-0.049$ gives a mean of
$1.99989329946$ instead of $2$, with unchanged tangent vectors and zero
velocity. Conversely, if the current and target tangent vectors coincide
and velocity is zero, prediction error vanishes for every curvature in
the regular region. Hence strict improvement and unique identification
are both impossible to guarantee in general.

The observed sign split alone cannot establish that the data contain
different intrinsic geometries. For a diagnostic, freeze the same weights,
compare $k=0$, learned $k$, and permutations of $k$ using a common external
physical metric. Permutations preserve the histogram and test the assignment
of curvature to blocks. Separately trained flat residual controls and multiple
seeds address the effect of learning with curvature.
