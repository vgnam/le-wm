import MixedWM.Cost
import MixedWM.Gaussian
import MixedWM.GaussianTarget
import MixedWM.Spectral
import MixedWM.Whitening
import MixedWM.ReadShape
import MixedWM.Slices
import MixedWM.Retraction

/-! Every main theorem must rest on Lean's three standard axioms only (no `sorryAx`). -/

-- Theorem 2
#print axioms MixedWM.integral_norm
#print axioms MixedWM.cost_tendsto
#print axioms MixedWM.cost_two_le
#print axioms MixedWM.gaussian_target_cost
#print axioms MixedWM.truth_product_law
#print axioms MixedWM.gaussian_target_attained
-- Theorems 3 and 7
#print axioms MixedWM.gap_of_threshold
#print axioms MixedWM.theorem3
#print axioms MixedWM.theorem7
#print axioms MixedWM.optimum_reached_with_actions
-- Theorem 4
#print axioms MixedWM.score_eq_zero_iff
#print axioms MixedWM.score_gaussian
#print axioms MixedWM.finrank_constForms
#print axioms MixedWM.zero_score_plane
-- Proposition 5
#print axioms MixedWM.unit_slices_indistinguishable
#print axioms MixedWM.pooled_slice
#print axioms MixedWM.slice_deviation
-- Proposition 6
#print axioms MixedWM.hasFDerivAt_retraction
#print axioms MixedWM.removed_fraction
#print axioms MixedWM.circles_error
