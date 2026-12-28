import MixedWM.Whitening

/-!
Scalar and spectral certificates for next-state prediction with an intrinsic
motion second moment. All quantities are sums, before division by D. The
metric assumptions connecting the spectrum to distances are stated in
MOTION_WORLD_MODEL.md. In particular the nonnegative-curvature floor
requires a specific transition law or a separate bound on the motion trace.
-/

open MeasureTheory ProbabilityTheory Finset

namespace MixedWM

variable {n : ℕ} {w P V B : ℝ} {g : Fin n → ℝ}

noncomputable def motionBonus (w : ℝ) (g : Fin n → ℝ) : ℝ :=
  ∑ j, w * Real.log (1 + g j / (4 * w))

noncomputable def motionLoss (w P V : ℝ) (g : Fin n → ℝ) : ℝ :=
  P + w * V - motionBonus w g

theorem motion_bonus_le (hw : 0 < w) (hg : ∀ j, 0 ≤ g j) :
    motionBonus w g ≤ (∑ j, g j) / 4 := by
  unfold motionBonus
  rw [Finset.sum_div]
  refine sum_le_sum fun j _ => ?_
  have hp : 0 < 1 + g j / (4 * w) := by have := hg j; positivity
  refine (mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos hp) hw.le).trans_eq ?_
  field_simp
  ring

/-- The finite weighted constant-prediction certificate only needs
matching marginal second moments about the chosen constant c. -/
theorem copy_le_four_constant {X ι : Type*} [PseudoMetricSpace X] [Fintype ι]
    (x y : ι → X) (p : ι → ℝ) (hp : ∀ i, 0 ≤ p i) (c : X)
    (hs : ∑ i, p i * dist (x i) c ^ 2 = ∑ i, p i * dist (y i) c ^ 2) :
    ∑ i, p i * dist (x i) (y i) ^ 2 ≤ 4 * ∑ i, p i * dist (y i) c ^ 2 := by
  calc
    _ ≤ ∑ i, (2 * (p i * dist (x i) c ^ 2) + 2 * (p i * dist (y i) c ^ 2)) := by
      refine sum_le_sum fun i _ => ?_
      have ht := dist_triangle (x i) c (y i)
      rw [dist_comm c (y i)] at ht
      have ht2 := pow_le_pow_left₀ dist_nonneg ht 2
      have hb : dist (x i) (y i) ^ 2 ≤
          2 * dist (x i) c ^ 2 + 2 * dist (y i) c ^ 2 := by
        nlinarith [sq_nonneg (dist (x i) c - dist (y i) c)]
      linarith [mul_le_mul_of_nonneg_left hb (hp i)]
    _ = _ := by rw [sum_add_distrib, ← mul_sum, ← mul_sum, hs]; ring

/-- P beats a quarter of the copy error. If the copy error is at most
four times a baseline B, it also beats B. -/
theorem motion_beats_baselines (hw : 0 < w) (hV : 0 ≤ V) (hg : ∀ j, 0 ≤ g j)
    (href : ∑ j, g j ≤ 4 * B) (hneg : motionLoss w P V g < 0) :
    P < (∑ j, g j) / 4 ∧ P < B := by
  unfold motionLoss at hneg
  have h : P < (∑ j, g j) / 4 := by
    linarith [motion_bonus_le hw hg, mul_nonneg hw.le hV]
  exact ⟨h, by linarith⟩

/-- Tangent line to the log bonus at g = 2(1-2w). -/
private theorem motion_tangent (hw : 0 < w) {x : ℝ} (hx : 0 ≤ x) :
    w * Real.log (1 + x / (4 * w)) ≤
      w * (x / 2) - w * (1 - 2*w - Real.log (1 / (2*w))) := by
  have ha : 0 < 1 + x / (4*w) := by positivity
  have hb : 0 < 1 / (2*w) := by positivity
  have h := Real.log_le_sub_one_of_pos (div_pos ha hb)
  rw [Real.log_div ha.ne' hb.ne'] at h
  have he : (1 + x / (4*w)) / (1 / (2*w)) = 2*w + x/2 := by
    field_simp
    ring
  rw [he] at h
  linarith [mul_le_mul_of_nonneg_left h hw.le]

theorem motion_trace_floor (hw : 0 < w) (hP : 0 ≤ P) (hg : ∀ j, 0 ≤ g j)
    (htrace : ∑ j, g j ≤ 2 * V) :
    (n : ℝ) * (w * (1 - 2*w - Real.log (1 / (2*w)))) ≤ motionLoss w P V g := by
  have hb : motionBonus w g ≤
      ∑ j, (w * (g j / 2) - w * (1 - 2*w - Real.log (1 / (2*w)))) :=
    sum_le_sum fun j _ => motion_tangent hw (hg j)
  rw [sum_sub_distrib, ← mul_sum, ← Finset.sum_div, sum_const, card_univ,
      Fintype.card_fin, nsmul_eq_mul] at hb
  unfold motionLoss
  linarith [mul_le_mul_of_nonneg_left htrace hw.le]

/-- The old action-conditioned decomposition gives the irreducible term
for any flat code. Neither whitening nor a spectral gap is required. -/
theorem flat_motion_lower_bound {Z A ι : Type*} [MeasurableSpace Z] [MeasurableSpace A]
    {μ : Measure Z} [IsProbabilityMeasure μ] {K : Kernel Z Z} [IsMarkovKernel K]
    {ρ : Measure (Z × A)} [IsProbabilityMeasure ρ] {φ : Z × A → Z}
    (N : NoiseModel μ K ι) (hφ : Measurable φ) (hρ : ρ.map φ = μ)
    (h : Fin n → Lp ℝ 2 μ) (F : Fin n → Z × A → ℝ)
    (hF : ∀ j, Integrable (fun p : (Z × A) × Z =>
      (F j p.1 - h j p.2) ^ 2) (transition ρ K hφ)) (w : ℝ) (g : Fin n → ℝ) :
    (∑ j, ((1 + w) * ‖h j‖ ^ 2 - ‖N.P (h j)‖ ^ 2)) - motionBonus w g ≤
      motionLoss w (predLoss ρ K hφ h F) (∑ j, ‖h j‖ ^ 2) g := by
  unfold motionLoss predLoss
  refine sub_le_sub ?_ (le_refl _)
  rw [mul_sum, ← sum_add_distrib]
  refine sum_le_sum fun j _ => ?_
  rw [loss_decomposition N hφ hρ (h j) (F j) (hF j)]
  linarith [show 0 ≤ ∫ q, (F j q - N.P (h j) (φ q)) ^ 2 ∂ρ from
    integral_nonneg fun _ => sq_nonneg _]

end MixedWM
