import MixedWM.SoftSpectrum

/-!
Spectral penalty and matched pairwise spread for an unordered sample.
Inputs are covariance eigenvalues and signed pairwise distance defects.
The geometry and conditional sampling assumptions behind these scalars
are explained in STATIC_SPREAD.md.
-/

open Finset

namespace MixedWM

variable {n : ℕ} {δ w : ℝ}

/-- Total (unnormalized) cost. The common division by dimension is omitted.
The defect is the mean difference of squared intrinsic and tangent distances. -/
noncomputable def spreadCost (δ w : ℝ) (v : Fin n → ℝ) (defect : ℝ) : ℝ :=
  w * (∑ j, spectralPenalty δ (v j)) + |defect|

theorem penalty_nonneg (hd : 0 < δ) {x : ℝ} (hx : 0 ≤ x) :
    0 ≤ spectralPenalty δ x := by
  unfold spectralPenalty
  exact sub_nonneg.mpr (Real.log_le_sub_one_of_pos (by positivity))

/-- Each missing eigenvalue pays the full zero-variance penalty. -/
theorem spread_missing_directions (hd : 0 < δ) (hw : 0 ≤ w)
    {v : Fin n → ℝ} (hv : ∀ j, 0 ≤ v j) (defect : ℝ)
    (S : Finset (Fin n)) (hz : ∀ j ∈ S, v j = 0) :
    w * (S.card * spectralPenalty δ 0) ≤ spreadCost δ w v defect := by
  have h : ∑ j ∈ S, spectralPenalty δ (v j) = S.card * spectralPenalty δ 0 := by
    rw [sum_congr rfl (g := fun _ => spectralPenalty δ 0)
      (fun j hj => by rw [hz j hj]), sum_const, nsmul_eq_mul]
  rw [← h]
  exact le_add_of_le_of_nonneg (mul_le_mul_of_nonneg_left
    (sum_le_sum_of_subset_of_nonneg (subset_univ S) (fun i _ _ => penalty_nonneg hd (hv i)))
    hw) (abs_nonneg _)

/-- A zero total defect with a nonzero summand needs both signs. -/
theorem spread_both_signs {ι : Type*} [Fintype ι] (b : ι → ℝ)
    (hz : ∑ i, b i = 0) (ha : ∃ i, b i ≠ 0) :
    (∃ i, b i < 0) ∧ (∃ i, 0 < b i) := by
  obtain ⟨i, hi⟩ := ha
  constructor
  · by_contra! hn
    exact hi ((sum_eq_zero_iff_of_nonneg (fun j _ => hn j)).mp hz i (mem_univ _))
  · by_contra! hn
    have hneg : ∑ j, -b j = 0 := by rw [sum_neg_distrib, hz, neg_zero]
    have h := (sum_eq_zero_iff_of_nonneg (fun j _ => neg_nonneg.mpr (hn j))).mp
      hneg i (mem_univ _)
    exact hi (neg_eq_zero.mp h)

/-- A density-ratio bound controls how much positive curvature can lower
the prediction error. p is the independent pair law, q the conditional pair
law averaged over contexts, d the tangent minus intrinsic squared distance.
The factor 2 is offset by the 1/2 in the pairwise variance identity. -/
theorem spread_spherical_floor {ι : Type*} [Fintype ι]
    (p q d : ι → ℝ) (hd : ∀ i, 0 ≤ d i) (hdom : ∀ i, q i ≤ 2 * p i)
    {flat pred floor : ℝ} {v : Fin n → ℝ}
    (hpair : flat ≤ pred + (∑ i, q i * d i) / 2)
    (hflat : floor ≤ flat + w * ∑ j, spectralPenalty δ (v j)) :
    floor ≤ pred + spreadCost δ w v (-(∑ i, p i * d i)) := by
  have h : ∑ i, q i * d i ≤ 2 * ∑ i, p i * d i := by
    rw [mul_sum]
    exact sum_le_sum fun i _ => by
      rw [← mul_assoc]
      exact mul_le_mul_of_nonneg_right (hdom i) (hd i)
  unfold spreadCost
  rw [abs_neg]
  linarith [le_abs_self (∑ i, p i * d i)]

end MixedWM
