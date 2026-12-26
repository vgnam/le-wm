# Local projection in MixedWM

The default model still uses Whiten, Read and optional circle projection.
The local PCA experiment is a separate inference-only comparison on frozen encoders.
It changes neither training nor the planner cost.

## What still follows from the Lean results?

| Result | Scope after replacing Read and Shape |
| --- | --- |
| Theorem 2, GaussianTarget | A lower bound for affine reconstruction of centered, fixed-radius factors from an exactly Gaussian code. It remains a counterexample motivating whitening. A finite SIGReg loss does not imply this law. The bound says nothing about arbitrary manifolds, nonlinear decoders or planning. |
| Theorem 3, Whitening | The alignment optimum recovers the selected spectral coordinates up to an orthogonal transform under the noise basis, spectral gap, coordinate identification and population whitening assumptions. It does not show that arbitrary observed coordinates are those modes. |
| Theorem 7, Whitening | The action-conditioned prediction result also requires that pre-noise dynamics push the state-action law to the whitening law and the predictor attain the specified loss bound. The separate attainability result uses a state decoder. Neither result proves recovery by SGD or a local PCA estimator. |
| Theorem 4, ReadShape | The constant-radius score and Gaussian reference remain useful for circular controls. The factor identification argument uses constant quadratic forms on the full product of spheres and flat factors. It cannot identify tangent dimension on a general point cloud. |
| Proposition 5, Slices | Equal-radius distributions can agree after averaging over random directions. The deviation bound has additional centering and covariance assumptions. It does not assert that all individual slices agree or that variable-radius data are indistinguishable. |
| Proposition 6, Retraction | The derivative of radial projection and its linearized isotropic error result still apply to spheres. The following affine calculation extends the error analysis. It is a separate derivation, outside the existing Lean proofs. |

Theorems 3 and 7 concern the original objective before any geometry-dependent
fine-tuning. Ridge regularization, minibatch statistics and running whitening
approximate population whitening. The sufficient gap condition in
`gap_of_threshold` depends on a specific factor spectrum.

## Exact criterion for an estimated local plane

Let $y$ be a target, $p=y+e$ a prediction, $c$ the selected local mean,
$P$ an orthogonal projector onto the estimated tangent space and $N=I-P$.
The plane may depend on $p$. Set $u=N(p-c)$ and $p_\alpha=p-\alpha u$.

For full projection, $p_1-y=Pe-N(y-c)$. Orthogonality gives

$$
\|e\|^2-\|p_1-y\|^2
=\|Ne\|^2-\|N(y-c)\|^2.
$$

The projection helps exactly when the removed normal error exceeds the squared
distance of the true target to the fitted plane. This identity allows biased,
anisotropic prediction errors and an incorrect choice of patch. A perfect
prediction can get worse if the target lies off that plane.

For a fixed rank-$m$ tangent projector in $D$ dimensions, if the target lies
on the plane and the error second moment conditional on the plane is
$\sigma^2 I$, the removed energy is $\sigma^2(D-m)$ by the trace identity.
The removed fraction is $(D-m)/D$. For $k$ independent circle constraints
$m=D-k$, recovering $k/D$. Global isotropy alone is insufficient when the
predicted point selects its own plane.

For a partial correction the gain is
$2\alpha e^\top u-\alpha^2\|u\|^2$. A single coefficient minimizing
calibration MSE over $[0,1]$ is

$$
\hat\alpha = \operatorname{clip}_{[0,1]}
\frac{\sum_i (p_i-y_i)^\top u_i}{\sum_i\|u_i\|^2}.
$$

Use zero when the denominator vanishes. Zero is feasible, so the optimum
cannot worsen the calibration objective. That guarantee ends at the calibration
sample and objective. The same predictor can drift during recursive rollouts.
The update can jump between neighboring charts. Neither geodesic recovery nor
better action ranking follows from this argument.

## Reproduction

Run `python -m toy.local_rooms --device cuda` or use `--device cpu`.
The default runs three seeds on flat, tube and torus with 2,000 updates per model.
The rooms have two physical coordinates. The encoder outputs eight dimensions.
The method does not receive the number of periodic axes or the physical coordinates.

* Fit whitening, the linear evaluation probe and the local reference bank on
  40,000 windows generated independently of optimization. The circle reader
  uses the same pool with its own fitting and scoring split.
* Sample 512 anchors, take 64 neighbors per anchor and retain at least 95% of
  local variance. Use the nearest anchor to select a plane at each predicted step.
* Fit the global coefficient on 10,000 separate noisy one-step transitions.
* Compare Whiten, circle, full local projection and calibrated local projection
  on the same 2,000 noise-free action trajectories for each seed. The circle
  arm equals Whiten when no circle is detected.
* Report mean squared Euclidean error summed over decoded coordinate features
  per trajectory. Each periodic axis contributes sine and cosine. Each reflecting
  axis contributes cosine. Compare methods within a room. This is an open-loop
  probe metric, not a task success rate.

An extension to Push-T would need held-out episodes for fitting the strength,
a check of action ranking under equal planning budgets, and profiling the
nearest-anchor cost. Branches, sparse regions and contact transitions can
invalidate a local affine approximation.

## Toy results

Three training seeds (0, 1, 2) per room on a Quadro T2000, PyTorch 2.11.0+cu130.
Values are mean decoded squared errors at 50 steps. The last column compares
full local projection with circle projection using the ratio of the seed means.

| Room | Whiten | Circle | Local PCA | Calibrated PCA | Reduction vs Circle |
| --- | ---: | ---: | ---: | ---: | ---: |
| flat | 0.0847 | 0.0847 | 0.0622 | 0.0663 | 26.5% |
| tube | 0.3578 | 0.1661 | 0.0793 | 0.1134 | 52.2% |
| torus | 0.4899 | 0.2266 | 0.0863 | 0.1254 | 61.9% |

Full projection improved on Circle at 50 steps in all nine model runs. The reader
found 0, 1 and 2 circles on flat, tube and torus respectively in each seed.
Mean local rank was two in every run. Full projection beat Circle in only two
of nine runs at one step, then in all nine runs at horizons 5, 10, 25 and 50.
The one-step calibration objective
favored weaker corrections and did worse on average than full projection at
50 steps in each room. The rooms share a renderer and a two-dimensional state.
These results cannot establish transfer to contact dynamics or planning.

See [per-seed measurements](toy/local_rooms_results.jsonl) for all horizons.
