# Identifying product curvature from paired transitions

For an unrestricted deterministic predictor, a constant encoder with zero velocity
has zero prediction error for every curvature. Even an injective encoder can
change coordinates and conjugate exact dynamics. Predictability alone leaves
the metric unspecified. In the original trainer SIGReg targets a Gaussian law
for the tangent codes. It provides no calibration of geodesic distance.

The alternative below specifies a relationship between transition probabilities
and distance. It places no Gaussian target on the distribution of codes. The
relationship is an assumption about the data that must be tested separately.

## Loss

Draw two independent transitions $(x_i,a_i,y_i)$ and write $z_i=E(x_i)$,
$v_i=E(y_i)$, $p_i=F(z_i,a_i)$. Fix a distance scale $s>0$. Define

$$
c_s(u,v)=\log(1+d_\kappa(u,v)^2/s^2),
\quad
\Delta_s(u,v)=c_s(u_1,v_2)+c_s(u_2,v_1)-c_s(u_1,v_1)-c_s(u_2,v_2).
$$

Use the logistic risk $\ell_s(u,v)=\log(1+\exp(-\Delta_s(u,v)))$ and minimize

$$
L=\mathbb E[\ell_{s_p}(p,v)]+\lambda\,\mathbb E[\ell_s(z,v)],\qquad \lambda>0.
$$

The first term fits action-conditioned prediction. The second compares
current and future codes directly. A flexible predictor cannot undo the
geometry in this term. The second term uses the joint law of consecutive
frames **after marginalizing actions**. No negative bank, state label,
Gaussian marginal penalty or learned temperature is needed.

## Population theorem

Let the true states belong to a connected open patch of a product of $K$
constant-curvature factors with dimensions $d_i\ge 2$. Let $D=\sum_i d_i$.
Treat observations as invertible on the patch and absorb the observation
map into $E$. Assume the following.

1. The pooled transition density $q(x,y)$ is continuous and strictly
   positive on the patch squared. With respect to a common full-support
   reference measure, for some positive functions $b,h$ it satisfies

   $$
   q(x,y)=\frac{b(x)h(y)}{1+d_*(x,y)^2/s^2}.
   $$

   Here $d_*$ is true distance. The scale $s$ is fixed in the correct units.
   On bounded patches the functions can absorb normalization. The key
   observable restriction is the cross ratio below.
2. The encoder is smooth and the learned product has dimension $D$. The
   model contains a true isometric realization with the stated curvature
   range. Distances are exact locally. For the global classification risk
   assume the scores are realizable on the entire sampled support.
3. The two Bayes pairing logits are simultaneously realizable. For example,
   at the same realization the conditional density of the future given
   $(x,a)$ is proportional to
   $h_p(y)/(1+d_\kappa(F(E(x),a),E(y))^2/s_p^2)$ with a common positive
   $h_p$. Only the corresponding log odds are needed. The pooled law in
   assumption 1 does not follow automatically from this conditional law.
   If fitting the geometry term alone, assumption 3 is unnecessary.

**Conclusion.** Every global population minimizer preserves the true metric.
It recovers each nonzero curvature and its factor dimension up to permutation.
Only the combined dimension of the flat part is intrinsic. The curvature
of a named block requires a separate correspondence between blocks and factors.

### Proof

**Pairing odds.** Randomly swap the two observed targets with probability
$1/2$ and ask which ordering is correct. Swapping negates $\Delta$, so the
expected binary cross entropy equals the implemented unswapped risk.
Conditional on the two sources and ordered targets, the Bayes logit is

$$
\log\frac{q(x_1,y_1)q(x_2,y_2)}{q(x_1,y_2)q(x_2,y_1)}.
$$

The row and column functions cancel. Conditional logistic risk has derivative
$\sigma(l)-P(\text{correct}\mid\text{inputs})$ and positive second derivative
at finite $l$. Thus the Bayes logit is unique. By joint attainability and
positive weights, both risk terms at a global minimum attain their own Bayes
values. Continuity and full support extend the pooled logit equality from
almost everywhere to every quadruple.

**Distances.** Set $(x_1,x_2,y_1,y_2)=(x,y,x,y)$. Symmetry and zero
self-distance give

$$
2\log(1+d_\kappa(E(x),E(y))^2/s^2)
=\log\frac{q(x,x)q(y,y)}{q(x,y)q(y,x)}
=2\log(1+d_*(x,y)^2/s^2).
$$

Invert the strictly increasing link. Taking infinitesimal lengths along
curves gives $\|dE_x v\|=\|v\|$. Polarization gives equality of inner
products. Equal dimensions make $E$ a local isometry.

**Factors.** A local isometry preserves the Levi-Civita connection by
uniqueness of the metric-compatible torsion-free connection, hence also
the curvature tensor. At a point consider all endomorphisms $R(X,Y)$.
For an orthonormal pair in one factor $i$ the endomorphism is an elementary
plane rotation generator times $\kappa_i$, acting as zero outside that
factor. The common kernel is precisely the flat subspace. In its orthogonal
complement the minimal nonzero subspaces invariant under all these operators
are exactly the curved factors. Indeed, from a vector with nonzero component
in factor $i$, rotations supported there generate its perpendicular directions
in that factor. Applying the generators again gives the entire factor,
including the original component. This works also for $d_i=2$ and repeated
curvatures. The differential of $E$ intertwines the operators, so it maps
these subspaces bijectively and preserves sectional curvature on each. This
proves the claim.

### Scope and failure modes

- A collapsed encoder gives $\log 2$ for each term. Nonconstant pooled odds
  yield a strictly lower attainable population risk under the hypotheses.
  Collapse can still be stationary. The theorem makes no claim about SGD.
- Fixing a temperature selects units. If the true scale is $s_*$ but the
  model uses $s$, the inferred distances scale by $s/s_*$ and curvature by
  $(s_*/s)^2$. Signs survive. Absolute magnitudes require a calibrated scale.
- Imposing balanced curvature excludes true products whose curvature vector
  violates the [feasible set](CURVATURE_GUARANTEES.md). Free curvature is
  the default for this experiment. A 64-dimensional code on lower-dimensional
  state data need not identify the ambient curvature.
- Deterministic transitions, partial observations, a strongly directional
  policy or an incorrect distance link can violate the assumptions. The
  paired loss can then fit policy statistics or increase distances to
  separate pairs. A held-out pairing score alone does not validate geometry.
  If the action model is misspecified, fitting the pooled loss first and
  freezing the encoder and geometry before fitting the predictor isolates
  that source of bias. This is a separate training protocol.
- The numerical example in [the tests](tests/test_transition_loss.py) fits
  three curvatures with fixed tangent codes and exact finite population
  weights under the assumed kernel. It checks implementation and calibration.
  It does not establish recovery from pixels or from Push-T.

## Running the optional Push-T experiment

From the GX10 nano directory with the same environment and checkout setup
as [the original experiment](MIXED_CURVATURE.md), choose a fresh output path.

~~~bash
"$PY" -m toy.pusht_curvature --out "$d/paired" --objective paired \
    --scale 1 --pred-scale 1 --anchor-weight 1
~~~

These scales are experimental choices. The trainer uses shuffled, even-sized
batches and pairs the two halves. It reports prediction and anchor risks.
The retained validation geodesic MSE is a diagnostic in the learned metric.
Evaluate physical rollout error across separate runs using a common benchmark.
