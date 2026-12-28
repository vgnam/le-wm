import MixedWM.Whitening

/-!
# Action prediction with unequal coordinate variances

In the noise model of Theorem 7, allow a centered code with orthogonal
coordinates of different lengths. We write it in its covariance eigenbasis
as a diagonal rescaling of a whitened family. The predictor is arbitrary.
The squared lengths are decreasing and the selected noise multipliers are
decreasing. Ties are allowed, including at the selection boundary.

This is a scalar-coordinate result. No claim about a manifold logarithm,
metric contraction, or a neural network optimizer is assumed to follow.
-/

open MeasureTheory ProbabilityTheory Finset
open scoped RealInnerProductSpace

namespace MixedWM

variable {n : ℕ}

/-- One summand of the ridge-stabilized covariance penalty. -/
noncomputable def spectralPenalty (δ v : ℝ) : ℝ :=
  (v + δ) / (1 + δ) - 1 - Real.log ((v + δ) / (1 + δ))

/-- The two branches of the scalar envelope, including zero variance. -/
noncomputable def spectralFloor (δ w c : ℝ) : ℝ :=
  if c < w / (δ * (1 + δ)) then w * Real.log (1 + (1 + δ) * c / w) - δ * c
  else w * spectralPenalty δ 0

theorem spectralFloor_le {δ w c v : ℝ} (hd : 0 < δ) (hw : 0 < w)
    (hc : 0 ≤ c) (hv : 0 ≤ v) :
    spectralFloor δ w c ≤ c * v + w * spectralPenalty δ v := by
  have ha : 0 < (v + δ) / (1 + δ) := by positivity
  have hb : 0 < 1 + (1 + δ) * c / w := by positivity
  have h := Real.log_le_sub_one_of_pos (mul_pos ha hb)
  rw [Real.log_mul ha.ne' hb.ne'] at h
  have e : w * ((v + δ) / (1 + δ) * (1 + (1 + δ) * c / w) - 1) =
      w * ((v + δ) / (1 + δ) - 1) + c * (v + δ) := by
    have h1 : 0 < 1 + δ := by positivity
    field_simp
    ring
  unfold spectralFloor spectralPenalty
  split
  · linarith [mul_le_mul_of_nonneg_left h hw.le]
  · rename_i hbig
    have h1 : 0 < 1 + δ := by positivity
    have h2 : 0 < δ / (1 + δ) := by positivity
    have hz := Real.log_le_sub_one_of_pos (div_pos ha h2)
    rw [Real.log_div ha.ne' h2.ne'] at hz
    have he : w * ((v + δ) / (1 + δ) / (δ / (1 + δ)) - 1) =
        w / (δ * (1 + δ)) * v + w * ((v + δ) / (1 + δ) - δ / (1 + δ)) := by
      field_simp
      ring
    rw [zero_add]
    linarith [mul_le_mul_of_nonneg_left hz hw.le,
      mul_le_mul_of_nonneg_right (le_of_not_gt hbig) hv]

section Weighted

/-- Summation by parts on a decreasing variance profile. -/
private lemma prefix_weights (v x : Fin n → ℝ) :
    ∑ j, v j * x j =
      ∑ k ∈ range n, ((if hk : k < n then v ⟨k, hk⟩ else 0) -
        (if hk : k + 1 < n then v ⟨k + 1, hk⟩ else 0)) *
        ∑ j ∈ univ.filter (fun j : Fin n => j.val ≤ k), x j := by
  let f : ℕ → ℝ := fun i => if hi : i < n then v ⟨i, hi⟩ else 0
  change _ = ∑ k ∈ range n, (f k - f (k + 1)) *
    ∑ j ∈ univ.filter (fun j : Fin n => j.val ≤ k), x j
  simp_rw [sum_filter, mul_sum, mul_ite, mul_zero]
  rw [sum_comm (s := range n)]
  refine sum_congr rfl fun j _ => ?_
  rw [← sum_filter, ← sum_mul]
  have he : (range n).filter (fun k => j.val ≤ k) = Ico j.val n := by
    ext k
    simp [and_comm]
  rw [he]
  have hs := sum_Ico_sub f j.isLt.le
  have hf : f n = 0 := by simp [f]
  have hj : f j.val = v j := by simp [f, j.isLt]
  rw [hf, hj, sum_sub_distrib] at hs
  rw [sum_sub_distrib]
  exact congrArg (fun r : ℝ => r * x j) (by linarith : v j = _)

theorem weighted_of_prefix {v x y : Fin n → ℝ} (hv : ∀ j, 0 ≤ v j) (hdec : Antitone v)
    (hp : ∀ k : ℕ, k < n →
      ∑ j ∈ univ.filter (fun j : Fin n => j.val ≤ k), x j ≤
      ∑ j ∈ univ.filter (fun j : Fin n => j.val ≤ k), y j) :
    ∑ j, v j * x j ≤ ∑ j, v j * y j := by
  rw [prefix_weights, prefix_weights v y]
  refine sum_le_sum fun k hk => ?_
  have hkn := mem_range.mp hk
  refine mul_le_mul_of_nonneg_left (hp k hkn) (sub_nonneg.mpr ?_)
  rw [dif_pos hkn]
  split
  · exact hdec (show (⟨k, hkn⟩ : Fin n) ≤ _ from Nat.le_succ k)
  · exact hv _

end Weighted

variable {Z A ι : Type*} [MeasurableSpace Z] [MeasurableSpace A]
  {μ : Measure Z} [IsProbabilityMeasure μ] {K : Kernel Z Z} [IsMarkovKernel K]
  {ρ : Measure (Z × A)} [IsProbabilityMeasure ρ] {φ : Z × A → Z}
  {h : Fin n → Lp ℝ 2 μ} {s : Fin n ↪ ι}

/-- The Ky Fan estimate of the original proof applied to every prefix.
The first k+1 selected modes need only dominate the unselected modes. -/
theorem mode_prefix (N : NoiseModel μ K ι) (w : Whitened h)
    (horder : Antitone (fun j => N.l (s j) ^ 2))
    (htop : ∀ i, i ≠ N.o → (∀ j, i ≠ s j) → ∀ j, N.l i ^ 2 ≤ N.l (s j) ^ 2)
    (k : ℕ) (hk : k < n) :
    ∑ j ∈ univ.filter (fun j : Fin n => j.val ≤ k), ‖N.P (h j)‖ ^ 2 ≤
    ∑ j ∈ univ.filter (fun j : Fin n => j.val ≤ k), N.l (s j) ^ 2 := by
  classical
  let S := univ.filter (fun j : Fin n => j.val ≤ k)
  let e := (Fintype.equivFin ↥S).symm
  let u : Fin (Fintype.card ↥S) ↪ Fin n :=
    ⟨fun i => (e i).val, fun _ _ he => e.injective (Subtype.ext he)⟩
  let a := N.l (s ⟨k, hk⟩) ^ 2
  have hu : ∀ i, (u i).val ≤ k := fun i => (mem_filter.mp (e i).property).2
  have hi : ∀ i, a ≤ N.l ((u.trans s) i) ^ 2 := fun i =>
    horder (show u i ≤ ⟨k, hk⟩ from hu i)
  have ho : ∀ i, i ≠ N.o → (∀ j, i ≠ (u.trans s) j) → N.l i ^ 2 ≤ a := by
    intro i hio his
    by_cases hex : ∃ j, i = s j
    · obtain ⟨j, rfl⟩ := hex
      by_cases hj : j.val ≤ k
      · have hj' : j ∈ S := mem_filter.mpr ⟨mem_univ _, hj⟩
        obtain ⟨l, hl⟩ := e.surjective ⟨j, hj'⟩
        exact (his l (congrArg s (congrArg Subtype.val hl).symm)).elim
      · exact horder (show (⟨k, hk⟩ : Fin n) ≤ j from (not_le.mp hj).le)
    · exact htop i hio (fun j he => hex ⟨j, he⟩) _
  have bound := ky_fan N.b (h := h ∘ u) (o := N.o) (s := u.trans s)
    (l := fun i => N.l i ^ 2) (w.orthonormal.comp u u.injective)
    (fun j => N.inner_const w (u j)) (le_refl a) hi ho N.hasSum_norm_P
  have reindex (f : Fin n → ℝ) : ∑ i, f (u i) = ∑ j ∈ S, f j := by
    rw [← sum_coe_sort S f]
    exact Fintype.sum_equiv e (fun i => f (u i)) (fun j => f j.val) (fun i => rfl)
  rw [← reindex (fun j => ‖N.P (h j)‖ ^ 2), ← reindex (fun j => N.l (s j) ^ 2)]
  simpa only [sub_self, zero_mul, sub_zero, Function.comp_apply,
    Function.Embedding.trans_apply] using bound

/-- A soft counterpart to Theorem 7's lower bound. In covariance coordinates
the j-th code is scale j times a whitened function. No normalization or
rescaling is imposed on the predictor. Both sides are sums, before division
by the number of coordinates. -/
theorem soft_prediction_lower_bound (N : NoiseModel μ K ι) (wh : Whitened h)
    (horder : Antitone (fun j => N.l (s j) ^ 2))
    (htop : ∀ i, i ≠ N.o → (∀ j, i ≠ s j) → ∀ j, N.l i ^ 2 ≤ N.l (s j) ^ 2)
    (hunit : ∀ j, N.l (s j) ^ 2 ≤ 1)
    (scale : Fin n → ℝ) (hvar : Antitone (fun j => scale j ^ 2))
    (hφ : Measurable φ) (hρ : ρ.map φ = μ) (F : Fin n → Z × A → ℝ)
    (hF : ∀ j, Integrable (fun p : (Z × A) × Z =>
      (F j p.1 - (scale j • h j) p.2) ^ 2) (transition ρ K hφ))
    {δ w : ℝ} (hd : 0 < δ) (hw : 0 < w) :
    ∑ j, spectralFloor δ w (1 - N.l (s j) ^ 2) ≤
      predLoss ρ K hφ (fun j => scale j • h j) F +
        w * ∑ j, spectralPenalty δ (scale j ^ 2) := by
  have hspec := weighted_of_prefix (v := fun j => scale j ^ 2)
    (x := fun j => ‖N.P (h j)‖ ^ 2) (y := fun j => N.l (s j) ^ 2)
    (fun j => sq_nonneg _) hvar (mode_prefix N wh horder htop)
  have hpred : ∑ j, (scale j ^ 2 - scale j ^ 2 * ‖N.P (h j)‖ ^ 2) ≤
      predLoss ρ K hφ (fun j => scale j • h j) F := by
    unfold predLoss
    refine sum_le_sum fun j _ => ?_
    rw [loss_decomposition N hφ hρ (scale j • h j) (F j) (hF j)]
    refine le_trans ?_ (le_add_of_nonneg_left (integral_nonneg fun _ => sq_nonneg _))
    simp only [map_smul, norm_smul, wh.orthonormal.1 j, Real.norm_eq_abs, mul_pow,
      sq_abs, mul_one, one_pow, le_refl]
  calc
    _ ≤ ∑ j, ((scale j ^ 2 - scale j ^ 2 * N.l (s j) ^ 2) +
        w * spectralPenalty δ (scale j ^ 2)) := by
      refine sum_le_sum fun j _ => ?_
      linarith [spectralFloor_le hd hw (sub_nonneg.mpr (hunit j)) (sq_nonneg (scale j))]
    _ ≤ _ := by
      rw [sum_add_distrib, sum_sub_distrib, ← mul_sum]
      rw [sum_sub_distrib] at hpred
      exact add_le_add ((sub_le_sub_left hspec _).trans hpred) (le_refl _)

end MixedWM
