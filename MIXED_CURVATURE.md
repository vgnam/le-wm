# Learnable product geometry for NanoJEPA

The Push-T experiment uses the original NanoJEPA convolutional encoder, 512-unit encoder head and two 1,024-unit predictor layers. Its 64 output coordinates form eight 8-dimensional factors. Eight scalar parameters control curvature. The backbone weights start from the same initialization recipe as NanoJEPA. The new models train from scratch. No decoder or state labels enter world model training.

## Coordinates and dynamics

Each factor uses a stereographic chart scaled so the metric at the origin is the identity. For curvature $k$, define $A(x)=1+k\|x\|^2/4$. The metric is $g_x=A(x)^{-2}I$. A negative-curvature chart is restricted to $A(x)>0$. A positive-curvature chart omits the pole. For $k=0$ the chart is Euclidean.

Let $T(t)=\tan(\sqrt t)/\sqrt t$ for positive $t$, $T(0)=1$, and $T(t)=\tanh(\sqrt{-t})/\sqrt{-t}$ for negative $t$. The network produces tangent coordinates $u$ and a local velocity $v$ expressed in an orthonormal frame. In each block,

$$
x=\operatorname{Exp}_0(u)=uT(k\|u\|^2/4),\qquad
\hat x'=x\oplus_k\operatorname{Exp}_0(v).
$$

The predictor sees the entire joint state and action, so the velocity for each block can depend on the other seven. The second expression implements the exponential at $x$ using Möbius addition. In chart coordinates the tangent vector is $A(x)v$. When curvature is zero the update reduces to $x+v$.

For $q=\|x-y\|^2/(A(x)A(y))$, the squared geodesic distance is $q S(kq/4)^2$, with $S(t)=\arcsin(\sqrt t)/\sqrt t$ for positive $t$ and the analogous inverse hyperbolic sine for negative $t$. The implementation uses power series around zero for both functions, including the derivative with respect to curvature. Numerical guards cap the exponential step near the chart boundary, protect the denominator of Möbius addition, and bound inverse sine near the spherical cut locus. See [geometry implementation](toy/curvature.py) and [tests](tests/test_curvature.py).

The loss sums the eight squared geodesic distances, divides by 64 and averages over the batch. The original CleanJepa SIGReg is applied to $u$ at both time steps with weight 0.025. There is no stop-gradient, whitening, circle detection or local PCA. Geometry uses float32, with BF16 autocast for the CNN and MLP as in NanoJEPA.

## Controls

- The default model uses $k_i=0.1\tanh(r_i)$. Every sign can change. A single learned sign across all blocks is a possible outcome.
- The optional `--balanced` control uses $k_i=0.05(t_i-\bar t)$ with $t_i=\tanh(r_i)$. This fixes the sum at zero and changes the effective range of each factor. Unless all factors are flat, positive and negative curvatures must coexist. The signs of particular blocks remain trainable. Both variants start at the same eight curvatures spaced from −0.03 to +0.03.
- The `--flat` option fixes all curvatures at zero and retains the residual predictor. The original NanoJEPA baseline directly predicts the next vector. Comparing against the original alone cannot isolate curvature from the residual update.

The loss itself depends on curvature. Different curvatures can change the metric scale of an error even when the underlying tangent features are held constant. Learned signs need to be interpreted with this limitation. In particular, the intrinsic training loss is unsuitable for ranking models that use different metrics.

## Running the experiments

From the GX10 nano directory, set `REPO` to a checkout containing these scripts. The trainer checks the original seed-1 NanoJEPA checkpoint, hyperparameters, backbone tensor shapes, and action normalization before training. It saves a checkpoint every five epochs. All output directories below are new.

```bash
cd ~/projects/mixedwm/nano
source ./env.sh
export PYTHONPATH="$REPO:$PYTHONPATH"
d=$(mktemp -d "$PWD/curvature.XXXXXXXX")
"$PY" -m toy.pusht_curvature --out "$d/train"
"$PY" -m toy.pusht_curvature --out "$d/balanced" --balanced
for arm in train balanced; do
    "$PY" -m toy.pusht_physical --curved "$d/$arm/epoch30.pt" \
        --bank "$PWD/physical.afkpB3EC/results" --out "$d/eval_$arm" --precision
    "$PY" -m toy.pusht_physical_metrics "$d/eval_$arm"
done
```

The archived benchmark fixes the 1,389 expert windows and the 22,784 simulator trajectories used by the previous comparison. The simulator receives the archived raw actions. The two predictors receive the same normalized inputs. Expert and perturbed actions are regenerated from the original RNG and verified exactly. The other normalized inputs are recovered from stored physical actions with a round-trip tolerance of 5e−7. The benchmark checks initial pixels, final physical states, contact counts and expert targets. The CEM proposals in this bank came from NanoJEPA and the earlier Running D64. The `mixed` label in the *action source* names still refers to that earlier planner, while the `mixed` entries in the *scores* refer to the newly loaded checkpoint. Omitting `--bank` generates new proposals using NanoJEPA and the curved model with its intrinsic goal cost.

The [metric code](toy/pusht_physical_metrics.py) uses 2,000 paired bootstrap resamples at the episode level. Intervals describe variation across evaluation episodes conditional on the trained weights and probes. The optional precision control reuses the same initial embeddings and fitted probes, and disables autocast only for the predictor. None of these measurements evaluates closed-loop planning success.
