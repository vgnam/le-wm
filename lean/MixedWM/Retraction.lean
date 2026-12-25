import Mathlib

/-!
# Proposition 6: putting the latent back on its shape removes `n / d` of a small random error

* To first order, renormalising a block to its radius removes the radial component of the error and nothing
  else (`hasFDerivAt_retraction`).
* For an error with covariance `σ² I` on `n` spheres and a flat part, `d` dims in total, the expected squared
  error goes from `σ² d` to `σ² (d - n)` (`retraction_error`). On products of circles, half of it goes.

The statement is about random isotropic errors. It says nothing about a systematic error of the predictor.
-/

open MeasureTheory Module
open scoped RealInnerProductSpace

namespace MixedWM

section Derivative

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- Radial projection on the sphere of radius `r`. -/
noncomputable def retraction (r : ℝ) (x : E) : E := (r / ‖x‖) • x

/-- Removal of the component along `u`. -/
noncomputable def tangent (u : E) : E →L[ℝ] E :=
  ContinuousLinearMap.id ℝ E - (innerSL ℝ u).smulRight u

lemma tangent_apply (u v : E) : tangent u v = v - ⟪u, v⟫ • u := by simp [tangent]

theorem retraction_fixed {r : ℝ} {x : E} (hr : 0 < r) (hx : ‖x‖ = r) : retraction r x = x := by
  rw [retraction, hx, div_self hr.ne', one_smul]

/-- At a point of the sphere, the derivative of the radial projection removes the radial component. -/
theorem hasFDerivAt_retraction {r : ℝ} {x : E} (hr : 0 < r) (hx : ‖x‖ = r) :
    HasFDerivAt (retraction r) (tangent (r⁻¹ • x)) x := by
  have hx0 : x ≠ 0 := norm_pos_iff.1 (hx ▸ hr)
  -- `‖y‖ = √⟪y, y⟫`
  have hsq : HasFDerivAt (fun y : E => ‖y‖ ^ 2) (2 • innerSL ℝ x) x :=
    (hasStrictFDerivAt_norm_sq x).hasFDerivAt
  have hnorm : HasFDerivAt (fun y : E => ‖y‖) ((1 / (2 * √(‖x‖ ^ 2))) • (2 • innerSL ℝ x)) x := by
    have := hsq.sqrt (by rw [hx]; positivity)
    simpa [Real.sqrt_sq (norm_nonneg _)] using this
  have hinv := (hasDerivAt_inv (by rw [hx]; exact hr.ne' : ‖x‖ ≠ 0)).comp_hasFDerivAt x hnorm
  have hfac := hinv.const_mul r
  have := hfac.smul (hasFDerivAt_id x)
  refine this.congr_fderiv ?_
  ext v
  have hs : √(‖x‖ ^ 2) = r := by rw [Real.sqrt_sq (norm_nonneg _), hx]
  simp only [ContinuousLinearMap.add_apply, ContinuousLinearMap.smul_apply,
    ContinuousLinearMap.smulRight_apply, ContinuousLinearMap.id_apply, tangent_apply, innerSL_apply,
    Function.comp_apply, id, inner_smul_left, hs, hx, smul_eq_mul, nsmul_eq_mul, conj_trivial]
  rw [mul_inv_cancel₀ hr.ne', one_smul, smul_smul, sub_eq_add_neg, ← neg_smul]
  congr 2
  field_simp
  ring

end Derivative

section Energy

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω}

/-- An error with second-moment matrix `σ² I`. -/
structure Isotropic {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (P : Measure Ω)
    (σ : ℝ) (ε : Ω → E) : Prop where
  integrable : ∀ v, Integrable (fun ω => ⟪v, ε ω⟫ ^ 2) P
  second_moment : ∀ v, ∫ ω, ⟪v, ε ω⟫ ^ 2 ∂P = σ ^ 2 * ‖v‖ ^ 2

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] {σ : ℝ}
  {ε : Ω → E}

lemma Isotropic.integrable_norm (h : Isotropic P σ ε) : Integrable (fun ω => ‖ε ω‖ ^ 2) P := by
  have e := stdOrthonormalBasis ℝ E
  have : (fun ω => ‖ε ω‖ ^ 2) = fun ω => ∑ i, ⟪stdOrthonormalBasis ℝ E i, ε ω⟫ ^ 2 := by
    funext ω
    simpa using ((stdOrthonormalBasis ℝ E).sum_sq_norm_inner (ε ω)).symm
  rw [this]
  exact integrable_finset_sum _ fun i _ => h.integrable _

lemma Isotropic.energy (h : Isotropic P σ ε) : ∫ ω, ‖ε ω‖ ^ 2 ∂P = σ ^ 2 * finrank ℝ E := by
  have : (fun ω => ‖ε ω‖ ^ 2) = fun ω => ∑ i, ⟪stdOrthonormalBasis ℝ E i, ε ω⟫ ^ 2 := by
    funext ω
    simpa using ((stdOrthonormalBasis ℝ E).sum_sq_norm_inner (ε ω)).symm
  rw [this, integral_finset_sum _ fun i _ => h.integrable _]
  simp [h.second_moment, (stdOrthonormalBasis ℝ E).orthonormal.1, mul_comm]

/-- One sphere: exactly one dimension of noise is removed. -/
lemma Isotropic.energy_tangent (h : Isotropic P σ ε) {u : E} (hu : ‖u‖ = 1) :
    ∫ ω, ‖tangent u (ε ω)‖ ^ 2 ∂P = σ ^ 2 * (finrank ℝ E - 1) := by
  have pt : ∀ v : E, ‖tangent u v‖ ^ 2 = ‖v‖ ^ 2 - ⟪u, v⟫ ^ 2 := by
    intro v
    rw [tangent_apply, norm_sub_sq_real, inner_smul_right, norm_smul, hu, real_inner_comm u v,
      Real.norm_eq_abs, mul_one, sq_abs]
    ring
  simp_rw [pt]
  rw [integral_sub h.integrable_norm (h.integrable u), h.energy, h.second_moment, hu]
  ring

variable {ι : Type*} [Fintype ι] {S : ι → Type*} [∀ i, NormedAddCommGroup (S i)]
  [∀ i, InnerProductSpace ℝ (S i)] [∀ i, FiniteDimensional ℝ (S i)]
  {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]

/-- **Proposition 6.** `n` spheres and a flat part `F`, `d` dims in total: the error left is `σ² (d - n)`. -/
theorem retraction_error {ε : ∀ i, Ω → S i} {η : Ω → F} (hε : ∀ i, Isotropic P σ (ε i))
    (hη : Isotropic P σ η) {u : ∀ i, S i} (hu : ∀ i, ‖u i‖ = 1) :
    ∑ i, ∫ ω, ‖tangent (u i) (ε i ω)‖ ^ 2 ∂P + ∫ ω, ‖η ω‖ ^ 2 ∂P
      = σ ^ 2 * ((∑ i, (finrank ℝ (S i) : ℝ) + finrank ℝ F) - Fintype.card ι) := by
  simp_rw [fun i => (hε i).energy_tangent (hu i), hη.energy, ← Finset.mul_sum, Finset.sum_sub_distrib]
  simp
  ring

/-- **Proposition 6, as a fraction.** The part of the error that is removed is `n / d`. -/
theorem removed_fraction {ε : ∀ i, Ω → S i} {η : Ω → F} (hε : ∀ i, Isotropic P σ (ε i))
    (hη : Isotropic P σ η) {u : ∀ i, S i} (hu : ∀ i, ‖u i‖ = 1) (hσ : σ ≠ 0)
    (hd : 0 < ∑ i, (finrank ℝ (S i) : ℝ) + finrank ℝ F) :
    1 - (∑ i, ∫ ω, ‖tangent (u i) (ε i ω)‖ ^ 2 ∂P + ∫ ω, ‖η ω‖ ^ 2 ∂P)
        / (∑ i, ∫ ω, ‖ε i ω‖ ^ 2 ∂P + ∫ ω, ‖η ω‖ ^ 2 ∂P)
      = Fintype.card ι / (∑ i, (finrank ℝ (S i) : ℝ) + finrank ℝ F) := by
  rw [retraction_error hε hη hu]
  simp_rw [fun i => (hε i).energy, hη.energy, ← Finset.mul_sum, ← mul_add]
  have h1 := hd.ne'
  field_simp
  ring

/-- On `n ≥ 1` circles, exactly half of the error is left. -/
theorem circles_error [Nonempty ι] {ε : ∀ i, Ω → S i} (hε : ∀ i, Isotropic P σ (ε i))
    (hS : ∀ i, finrank ℝ (S i) = 2) {u : ∀ i, S i} (hu : ∀ i, ‖u i‖ = 1) :
    ∑ i, ∫ ω, ‖tangent (u i) (ε i ω)‖ ^ 2 ∂P = 1 / 2 * ∑ i, ∫ ω, ‖ε i ω‖ ^ 2 ∂P := by
  simp_rw [fun i => (hε i).energy_tangent (hu i), fun i => (hε i).energy, hS]
  simp
  ring

end Energy

end MixedWM
