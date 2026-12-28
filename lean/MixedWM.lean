import MixedWM.Cost
import MixedWM.Gaussian
import MixedWM.GaussianTarget
import MixedWM.Spectral
import MixedWM.Whitening
import MixedWM.SoftSpectrum
import MixedWM.Motion
import MixedWM.StaticSpread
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
-- Soft covariance penalty for action-conditioned prediction
#print axioms MixedWM.spectralFloor_le
#print axioms MixedWM.weighted_of_prefix
#print axioms MixedWM.mode_prefix
#print axioms MixedWM.soft_prediction_lower_bound
-- Motion moment regularization
#print axioms MixedWM.motion_bonus_le
#print axioms MixedWM.copy_le_four_constant
#print axioms MixedWM.motion_beats_baselines
#print axioms MixedWM.motion_trace_floor
#print axioms MixedWM.flat_motion_lower_bound
-- Static pairwise spread and covariance spectrum
#print axioms MixedWM.penalty_nonneg
#print axioms MixedWM.spread_missing_directions
#print axioms MixedWM.spread_both_signs
#print axioms MixedWM.spread_spherical_floor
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
