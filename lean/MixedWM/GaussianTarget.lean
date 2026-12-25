import MixedWM.Gaussian

/-!
# Theorem 2: the exact price of a Gaussian target

The true latent has components `z i` on spheres of radius `√(D i)` in `E i` (`D i = dim (E i)`) and a
flat part `w`. The learned latent `h` is exactly `N(0, I)` on some Euclidean space `V`. Whatever the
joint law of `(z, w, h)`, i.e. whatever the encoder, and whatever the linear read-out, the mean
squared error is at least `∑ i, cost (D i)`. The bound is attained by `z i = √(D i) g_i / ‖g_i‖`.
-/

open Real MeasureTheory Module
open scoped RealInnerProductSpace

namespace MixedWM

variable {V W : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V]
  [MeasurableSpace V] [BorelSpace V]
  [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
  [MeasurableSpace W] [BorelSpace W]

section Diagonal

variable {n : ℕ} (e : OrthonormalBasis (Fin n) ℝ W)

/-- By symmetry, `E[⟪e i, g⟫² φ(‖g‖)]` does not depend on `i`. -/
lemma integral_coord_symm (φ : ℝ → ℝ) (i j : Fin n) :
    ∫ x, ⟪e i, x⟫ ^ 2 * φ ‖x‖ ∂(stdG W) = ∫ x, ⟪e j, x⟫ ^ 2 * φ ‖x‖ ∂(stdG W) := by
  have ho : Orthonormal ℝ e.toBasis := by simpa using e.orthonormal
  let U : W ≃ₗᵢ[ℝ] W := ho.equiv ho (Equiv.swap i j)
  have hU : U (e i) = e j := by
    have := ho.equiv_apply ho (Equiv.swap i j) i
    simpa [U] using this
  rw [← integral_stdG_isometry U (fun x => ⟪e j, x⟫ ^ 2 * φ ‖x‖)]
  refine integral_congr_ae (.of_forall fun x => ?_)
  simp only [← hU, U.inner_map_map, U.norm_map]

lemma sum_coord_sq (x : W) : ∑ i, ⟪e i, x⟫ ^ 2 = ‖x‖ ^ 2 := by
  have := e.sum_sq_norm_inner x
  simpa using this

lemma integrable_coord {φ : ℝ → ℝ} (hφ : Measurable φ)
    (h : Integrable (fun x : W => ‖x‖ ^ 2 * φ ‖x‖) (stdG W)) (i : Fin n) :
    Integrable (fun x => ⟪e i, x⟫ ^ 2 * φ ‖x‖) (stdG W) := by
  refine h.mono (Measurable.aestronglyMeasurable (by fun_prop)) (.of_forall fun x => ?_)
  rw [norm_mul, norm_mul]
  gcongr
  rw [norm_of_nonneg (by positivity), norm_of_nonneg (by positivity), ← sum_coord_sq e x]
  exact Finset.single_le_sum (f := fun i => ⟪e i, x⟫ ^ 2) (fun _ _ => sq_nonneg _)
    (Finset.mem_univ i)

lemma integral_coord {φ : ℝ → ℝ} (hφ : Measurable φ)
    (h : Integrable (fun x : W => ‖x‖ ^ 2 * φ ‖x‖) (stdG W)) (i : Fin n) :
    n * ∫ x, ⟪e i, x⟫ ^ 2 * φ ‖x‖ ∂(stdG W) = ∫ x, ‖x‖ ^ 2 * φ ‖x‖ ∂(stdG W) := by
  have : ∫ x, ‖x‖ ^ 2 * φ ‖x‖ ∂(stdG W) = ∑ j, ∫ x, ⟪e j, x⟫ ^ 2 * φ ‖x‖ ∂(stdG W) := by
    rw [← integral_finset_sum _ fun j _ => integrable_coord e hφ h j]
    refine integral_congr_ae (.of_forall fun x => ?_)
    simp only [← sum_coord_sq e x, Finset.sum_mul]
  rw [this, Finset.sum_congr rfl fun j _ => integral_coord_symm e φ j i]
  simp

/-- The diagonal operator `x ↦ ∑ √λᵢ ⟪eᵢ, x⟫ eᵢ`. -/
noncomputable def diag (l : Fin n → ℝ) : W →L[ℝ] W :=
  LinearMap.toContinuousLinearMap
    (∑ i, √(l i) • (LinearMap.toSpanSingleton ℝ W (e i)).comp (innerₛₗ ℝ (e i)))

lemma diag_apply (l : Fin n → ℝ) (x : W) : diag e l x = ∑ i, (√(l i) * ⟪e i, x⟫) • e i := by
  simp [diag, mul_smul]

lemma norm_diag_sq {l : Fin n → ℝ} (hl : ∀ i, 0 ≤ l i) (x : W) :
    ‖diag e l x‖ ^ 2 = ∑ i, l i * ⟪e i, x⟫ ^ 2 := by
  rw [diag_apply, ← real_inner_self_eq_norm_sq, e.orthonormal.inner_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [conj_trivial]
  linear_combination ⟪e i, x⟫ ^ 2 * mul_self_sqrt (hl i)

lemma adjoint_diag (l : Fin n → ℝ) : ContinuousLinearMap.adjoint (diag e l) = diag e l := by
  symm
  rw [ContinuousLinearMap.eq_adjoint_iff]
  intro x y
  simp only [diag_apply, sum_inner, inner_sum, inner_smul_left, inner_smul_right, conj_trivial]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [real_inner_comm x (e i)]
  ring

end Diagonal

section OneFactor

variable [Nontrivial W]

/-- For any linear `A` into a `D`-dimensional space, `E‖A g‖² = Λ` and `√D E‖A g‖ ≤ √Λ μ_D`. -/
theorem gaussian_image_moments (A : V →L[ℝ] W) :
    ∃ L : ℝ, 0 ≤ L ∧ Integrable (fun x => ‖A x‖ ^ 2) (stdG V) ∧
      ∫ x, ‖A x‖ ^ 2 ∂(stdG V) = L ∧
      √(finrank ℝ W) * ∫ x, ‖A x‖ ∂(stdG V) ≤ √L * mu (finrank ℝ W) := by
  set D := finrank ℝ W with hDdef
  have hD : 0 < D := finrank_pos
  have hD' : (0 : ℝ) < D := by exact_mod_cast hD
  -- diagonalise `A A†`
  let T : W →ₗ[ℝ] W := (A.comp (ContinuousLinearMap.adjoint A)).toLinearMap
  have hT : T.IsSymmetric := by
    intro x y
    exact (ContinuousLinearMap.adjoint_inner_right A _ y).symm.trans
      (ContinuousLinearMap.adjoint_inner_left A _ x)
  obtain ⟨e, l, hTe⟩ : ∃ (e : OrthonormalBasis (Fin D) ℝ W) (l : Fin D → ℝ),
      ∀ i, T (e i) = l i • e i :=
    ⟨hT.eigenvectorBasis hDdef.symm, hT.eigenvalues hDdef.symm, fun i => by
      simpa using hT.apply_eigenvectorBasis hDdef.symm i⟩
  have ncont : Continuous fun y : W => ‖y‖ ^ 2 := by fun_prop
  have hTn : ∀ t, ⟪T t, t⟫ = ‖ContinuousLinearMap.adjoint A t‖ ^ 2 := by
    intro t
    simp only [T, ContinuousLinearMap.coe_coe, ContinuousLinearMap.comp_apply]
    rw [← ContinuousLinearMap.adjoint_inner_right, real_inner_self_eq_norm_sq]
  have hl : ∀ i, 0 ≤ l i := by
    intro i
    have := hTn (e i)
    rw [hTe, inner_smul_left, real_inner_self_eq_norm_sq, e.orthonormal.1 i] at this
    simp only [conj_trivial, one_pow, mul_one] at this
    rw [this]; positivity
  -- same law as the diagonal operator applied to a standard Gaussian of `W`
  have hlaw : (stdG V).map A = (stdG W).map (diag e l) := by
    refine map_stdG_eq _ _ fun t => ?_
    rw [← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), adjoint_diag, norm_diag_sq e hl, ← hTn]
    conv_lhs => rw [← e.sum_inner_mul_inner (T t) t]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [hT t (e i), hTe, inner_smul_right, real_inner_comm]
    ring
  have hmA : AEMeasurable A (stdG V) := A.continuous.measurable.aemeasurable
  have hmd : AEMeasurable (diag e l) (stdG W) := (diag e l).continuous.measurable.aemeasurable
  have tr : ∀ f : W → ℝ, Continuous f →
      ∫ x, f (A x) ∂(stdG V) = ∫ x, f (diag e l x) ∂(stdG W) := by
    intro f hf
    rw [← integral_map hmA hf.aestronglyMeasurable, hlaw,
      integral_map hmd hf.aestronglyMeasurable]
  have i2 : Integrable (fun x : W => ‖x‖ ^ 2) (stdG W) := integrable_norm_pow 2
  have i2' : Integrable (fun x : W => ‖x‖ ^ 2 * (fun _ : ℝ => (1 : ℝ)) ‖x‖) (stdG W) := by
    simpa using i2
  have c2 : ∀ i, Integrable (fun x => ⟪e i, x⟫ ^ 2) (stdG W) := fun i => by
    simpa using integrable_coord e measurable_const i2' i
  have m2 : ∀ i, ∫ x, ⟪e i, x⟫ ^ 2 ∂(stdG W) = 1 := by
    intro i
    have := integral_coord e measurable_const i2' i
    simp only [mul_one] at this
    rw [integral_norm_sq] at this
    exact mul_left_cancel₀ hD'.ne' (this.trans (mul_one _).symm)
  have inorm : Integrable (fun x : W => ‖x‖) (stdG W) := by simpa using integrable_norm_pow (V := W) 1
  have hinv : (fun x : W => ‖x‖ ^ 2 * (fun r : ℝ => r⁻¹) ‖x‖) = fun x => ‖x‖ := by
    funext x
    rcases eq_or_ne ‖x‖ 0 with h | h
    · simp [h]
    · field_simp; ring
  have i1' : Integrable (fun x : W => ‖x‖ ^ 2 * (fun r : ℝ => r⁻¹) ‖x‖) (stdG W) := by
    rw [hinv]; exact inorm
  have c1 : ∀ i, Integrable (fun x => ⟪e i, x⟫ ^ 2 * ‖x‖⁻¹) (stdG W) := fun i =>
    integrable_coord e measurable_inv i1' i
  have m1 : ∀ i, ∫ x, ⟪e i, x⟫ ^ 2 * ‖x‖⁻¹ ∂(stdG W) = mu D / D := by
    intro i
    have := integral_coord e measurable_inv i1' i
    rw [hinv, integral_norm] at this
    rw [eq_div_iff hD'.ne', ← this]
    ring
  have hsq : ∀ x, ‖diag e l x‖ ^ 2 = ∑ i, l i * ⟪e i, x⟫ ^ 2 := norm_diag_sq e hl
  have isq : Integrable (fun x => ‖diag e l x‖ ^ 2) (stdG W) := by
    simp_rw [hsq]
    exact integrable_finset_sum _ fun i _ => (c2 i).const_mul _
  refine ⟨∑ i, l i, Finset.sum_nonneg fun i _ => hl i, ?_, ?_, ?_⟩
  · have h1 : Integrable (fun y : W => ‖y‖ ^ 2) ((stdG W).map (diag e l)) :=
      (integrable_map_measure (f := diag e l) ncont.aestronglyMeasurable hmd).2 isq
    rw [← hlaw] at h1
    exact (integrable_map_measure (f := A) ncont.aestronglyMeasurable hmA).1 h1
  · rw [tr (fun y => ‖y‖ ^ 2) ncont]
    simp_rw [hsq]
    rw [integral_finset_sum _ fun i _ => (c2 i).const_mul _]
    simp_rw [integral_const_mul, m2, mul_one]
  · rw [tr (fun y => ‖y‖) (by fun_prop)]
    set L := ∑ i, l i with hL
    have hL0 : 0 ≤ L := Finset.sum_nonneg fun i _ => hl i
    rcases hL0.eq_or_lt with h0 | hpos
    · have z : ∀ i, l i = 0 := fun i =>
        (Finset.sum_eq_zero_iff_of_nonneg fun i _ => hl i).1 h0.symm i (Finset.mem_univ i)
      have : ∀ x, ‖diag e l x‖ = 0 := fun x => by
        have := hsq x
        simpa [z] using this
      simp [this, ← h0]
    -- AM-GM: `2 c ‖S x‖ ≤ ‖S x‖² / ‖x‖ + c² ‖x‖` with `c = √(L / D)`
    set c := √(L / D) with hc
    have cpos : 0 < c := sqrt_pos.2 (by positivity)
    have csq : c ^ 2 = L / D := sq_sqrt (by positivity)
    have amgm : ∀ x, 2 * c * ‖diag e l x‖
        ≤ (∑ i, l i * (⟪e i, x⟫ ^ 2 * ‖x‖⁻¹)) + c ^ 2 * ‖x‖ := by
      intro x
      have e1 : ∑ i, l i * (⟪e i, x⟫ ^ 2 * ‖x‖⁻¹) = ‖diag e l x‖ ^ 2 * ‖x‖⁻¹ := by
        rw [hsq, Finset.sum_mul]; exact Finset.sum_congr rfl fun i _ => by ring
      rw [e1]
      rcases eq_or_ne x 0 with rfl | hx
      · simp
      have hx : 0 < ‖x‖ := norm_pos_iff.2 hx
      have := sq_nonneg (‖diag e l x‖ - c * ‖x‖)
      have h2 : 2 * c * ‖diag e l x‖ * ‖x‖ ≤ ‖diag e l x‖ ^ 2 + c ^ 2 * ‖x‖ ^ 2 := by nlinarith
      calc 2 * c * ‖diag e l x‖ = 2 * c * ‖diag e l x‖ * ‖x‖ * ‖x‖⁻¹ := by field_simp
        _ ≤ (‖diag e l x‖ ^ 2 + c ^ 2 * ‖x‖ ^ 2) * ‖x‖⁻¹ := by gcongr
        _ = _ := by field_simp; ring
    have i3 : Integrable (fun x => ∑ i, l i * (⟪e i, x⟫ ^ 2 * ‖x‖⁻¹)) (stdG W) :=
      integrable_finset_sum _ fun i _ => (c1 i).const_mul _
    have i4 : Integrable (fun x => ‖diag e l x‖) (stdG W) := by
      refine (inorm.const_mul ‖diag e l‖).mono (diag e l).continuous.norm.aestronglyMeasurable
        (.of_forall fun x => ?_)
      rw [norm_norm, norm_of_nonneg (by positivity)]
      exact (diag e l).le_opNorm x
    have iadd : Integrable (fun x => (∑ i, l i * (⟪e i, x⟫ ^ 2 * ‖x‖⁻¹)) + c ^ 2 * ‖x‖) (stdG W) :=
      i3.add (inorm.const_mul (c ^ 2))
    have hint := integral_mono (i4.const_mul (2 * c)) iadd amgm
    rw [integral_const_mul] at hint
    have r : ∫ x, ((∑ i, l i * (⟪e i, x⟫ ^ 2 * ‖x‖⁻¹)) + c ^ 2 * ‖x‖) ∂(stdG W)
        = 2 * c ^ 2 * mu D := by
      rw [integral_add i3 (inorm.const_mul _), integral_finset_sum _ fun i _ => (c1 i).const_mul _]
      simp_rw [integral_const_mul, m1]
      rw [← Finset.sum_mul, integral_norm, csq]
      ring
    rw [r] at hint
    have hle : ∫ x, ‖diag e l x‖ ∂(stdG W) ≤ c * mu D := by
      refine le_of_mul_le_mul_left ?_ (show 0 < 2 * c by positivity)
      linarith
    calc √(D : ℝ) * ∫ x, ‖diag e l x‖ ∂(stdG W) ≤ √(D : ℝ) * (c * mu D) := by gcongr
      _ = √L * mu D := by
        rw [hc, sqrt_div hL0, ← mul_assoc, mul_div_cancel₀ _ (sqrt_pos.2 hD').ne']

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- **Theorem 2, one factor.** If `h ~ N(0, I)` and `‖z‖ = √D`, no linear map predicts `z` from `h`
with error below `cost D`, whatever the coupling. -/
theorem cost_le_error {z : Ω → W} {h : Ω → V} (hz : AEStronglyMeasurable z P)
    (hzn : ∀ᵐ ω ∂P, ‖z ω‖ = √(finrank ℝ W)) (hh : AEMeasurable h P) (hlaw : P.map h = stdG V)
    (A : V →L[ℝ] W) :
    Integrable (fun ω => ‖z ω - A (h ω)‖ ^ 2) P ∧
      cost (finrank ℝ W) ≤ ∫ ω, ‖z ω - A (h ω)‖ ^ 2 ∂P := by
  obtain ⟨L, hL, iA, eA, bA⟩ := gaussian_image_moments (V := V) A
  set D := finrank ℝ W
  have mA : AEStronglyMeasurable (fun ω => A (h ω)) P :=
    (A.continuous.measurable.comp_aemeasurable hh).aestronglyMeasurable
  have cA2 : Continuous fun x => ‖A x‖ ^ 2 := by fun_prop
  have cA1 : Continuous fun x => ‖A x‖ := by fun_prop
  have i2 : Integrable (fun ω => ‖A (h ω)‖ ^ 2) P := by
    rw [← hlaw] at iA
    exact (integrable_map_measure (f := h) cA2.aestronglyMeasurable hh).1 iA
  have e2 : ∫ ω, ‖A (h ω)‖ ^ 2 ∂P = L := by
    rw [← eA, ← hlaw, integral_map hh cA2.aestronglyMeasurable]
  have e1 : ∫ ω, ‖A (h ω)‖ ∂P = ∫ x, ‖A x‖ ∂(stdG V) := by
    rw [← hlaw, integral_map hh cA1.aestronglyMeasurable]
  have i1 : Integrable (fun ω => ‖A (h ω)‖) P := by
    refine ((integrable_const (1 : ℝ)).add i2).mono mA.norm (.of_forall fun ω => ?_)
    rw [norm_norm, norm_of_nonneg (by simp only [Pi.add_apply]; positivity)]
    simp only [Pi.add_apply]
    nlinarith [sq_nonneg (‖A (h ω)‖ - 1), norm_nonneg (A (h ω))]
  have hDs : √(D : ℝ) ^ 2 = D := sq_sqrt (by positivity)
  have iz : Integrable (fun ω => ‖z ω - A (h ω)‖ ^ 2) P := by
    refine ((integrable_const (2 * (D : ℝ))).add (i2.const_mul 2)).mono
      ((hz.sub mA).norm.pow 2) ?_
    filter_upwards [hzn] with ω hω
    rw [norm_of_nonneg (by positivity), norm_of_nonneg (by simp only [Pi.add_apply]; positivity)]
    have t := norm_sub_le (z ω) (A (h ω))
    rw [hω] at t
    have := pow_le_pow_left₀ (norm_nonneg _) t 2
    simp only [Pi.add_apply]
    nlinarith [sq_nonneg (√(D : ℝ) - ‖A (h ω)‖)]
  refine ⟨iz, ?_⟩
  have low : ∫ ω, ((D : ℝ) - 2 * √(D : ℝ) * ‖A (h ω)‖ + ‖A (h ω)‖ ^ 2) ∂P
      ≤ ∫ ω, ‖z ω - A (h ω)‖ ^ 2 ∂P := by
    refine integral_mono_ae (((integrable_const _).sub (i1.const_mul _)).add i2) iz ?_
    filter_upwards [hzn] with ω hω
    have t := abs_norm_sub_norm_le (z ω) (A (h ω))
    rw [hω] at t
    have := sq_le_sq' (by linarith [abs_nonneg (√(D : ℝ) - ‖A (h ω)‖), neg_abs_le (√(D : ℝ) - ‖A (h ω)‖)])
      ((le_abs_self _).trans t)
    nlinarith
  have i3 : Integrable (fun ω => (D : ℝ) - 2 * √(D : ℝ) * ‖A (h ω)‖) P :=
    (integrable_const _).sub (i1.const_mul _)
  rw [integral_add i3 i2, integral_sub (integrable_const _) (i1.const_mul _), integral_const_mul,
    e2, e1] at low
  simp only [integral_const, measureReal_univ_eq_one, smul_eq_mul, one_mul] at low
  have hLs : √L ^ 2 = L := sq_sqrt hL
  unfold cost
  nlinarith [sq_nonneg (√L - mu D)]

/-- The mean of a linear image of a standard Gaussian vanishes. -/
lemma integral_inner_stdG (A : V →L[ℝ] W) (c : W) : ∫ x, ⟪c, A x⟫ ∂(stdG V) = 0 := by
  have h := integral_stdG_isometry (LinearIsometryEquiv.neg ℝ (E := V)) (fun x => ⟪c, A x⟫)
  simp only [LinearIsometryEquiv.coe_neg, map_neg, inner_neg_right, integral_neg] at h
  linarith

/-- **Theorem 2, one factor, with an intercept.** This is the error behind the linear `R²`. The latent has
to be centred: a constant `z` would be predicted exactly by the intercept. -/
theorem cost_le_affine_error {z : Ω → W} {h : Ω → V} (hz : AEStronglyMeasurable z P)
    (hzn : ∀ᵐ ω ∂P, ‖z ω‖ = √(finrank ℝ W)) (hz0 : ∫ ω, z ω ∂P = 0)
    (hh : AEMeasurable h P) (hlaw : P.map h = stdG V) (A : V →L[ℝ] W) (c : W) :
    cost (finrank ℝ W) ≤ ∫ ω, ‖z ω - (A (h ω) + c)‖ ^ 2 ∂P := by
  obtain ⟨iz, low⟩ := cost_le_error hz hzn hh hlaw A
  have mA : AEStronglyMeasurable (fun ω => A (h ω)) P :=
    (A.continuous.measurable.comp_aemeasurable hh).aestronglyMeasurable
  have i1 : Integrable z P := by
    refine (integrable_const (√(finrank ℝ W : ℝ))).mono' hz ?_
    filter_upwards [hzn] with ω hω using hω.le
  have ie : Integrable (fun ω => z ω - A (h ω)) P := by
    refine ((integrable_const (1 : ℝ)).add iz).mono' (hz.sub mA) (.of_forall fun ω => ?_)
    simp only [Pi.add_apply]
    nlinarith [sq_nonneg (‖z ω - A (h ω)‖ - 1), norm_nonneg (z ω - A (h ω))]
  have iA : Integrable (fun ω => A (h ω)) P := by
    have := i1.sub ie
    refine this.congr (.of_forall fun ω => ?_)
    simp
  have m0 : ∫ ω, ⟪c, z ω - A (h ω)⟫ ∂P = 0 := by
    have e1 : ∫ ω, ⟪c, A (h ω)⟫ ∂P = 0 := by
      have cc : Continuous fun x => ⟪c, A x⟫ := by fun_prop
      rw [← integral_inner_stdG A c, ← hlaw, integral_map hh cc.aestronglyMeasurable]
    have e2 : ∫ ω, ⟪c, z ω⟫ ∂P = 0 := by rw [integral_inner i1, hz0, inner_zero_right]
    simp_rw [inner_sub_right]
    rw [integral_sub (i1.const_inner c) (iA.const_inner c), e1, e2, sub_zero]
  have pt : ∀ ω, ‖z ω - (A (h ω) + c)‖ ^ 2
      = ‖z ω - A (h ω)‖ ^ 2 - 2 * ⟪c, z ω - A (h ω)⟫ + ‖c‖ ^ 2 := by
    intro ω
    rw [← sub_sub, norm_sub_sq_real, real_inner_comm]
  simp_rw [pt]
  have i2 : Integrable (fun ω => 2 * ⟪c, z ω - A (h ω)⟫) P := (ie.const_inner c).const_mul 2
  have i3 : Integrable (fun ω => ‖z ω - A (h ω)‖ ^ 2 - 2 * ⟪c, z ω - A (h ω)⟫) P := iz.sub i2
  rw [integral_add i3 (integrable_const _), integral_sub iz i2, integral_const_mul, m0]
  simp only [integral_const, measureReal_univ_eq_one, smul_eq_mul, one_mul]
  nlinarith [sq_nonneg ‖c‖]

end OneFactor

section Product

variable {ι : Type*} [Fintype ι] {E : ι → Type*} [∀ i, NormedAddCommGroup (E i)]
  [∀ i, InnerProductSpace ℝ (E i)] [∀ i, FiniteDimensional ℝ (E i)] [∀ i, Nontrivial (E i)]
  [∀ i, MeasurableSpace (E i)] [∀ i, BorelSpace (E i)]
  {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F] [FiniteDimensional ℝ F]
  {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- **Theorem 2, lower bound.** Centred spheres `z i`, flat part `w`, exactly Gaussian code `h`, any affine
read-out. Neither uniformity nor independence of the `z i` is needed for this direction. -/
theorem gaussian_target_cost {z : ∀ i, Ω → E i} {w : Ω → F} {h : Ω → V}
    (hz : ∀ i, AEStronglyMeasurable (z i) P)
    (hzn : ∀ i, ∀ᵐ ω ∂P, ‖z i ω‖ = √(finrank ℝ (E i))) (hz0 : ∀ i, ∫ ω, z i ω ∂P = 0)
    (hh : AEMeasurable h P) (hlaw : P.map h = stdG V)
    (A : ∀ i, V →L[ℝ] E i) (c : ∀ i, E i) (B : V →L[ℝ] F) (c' : F) :
    ∑ i, cost (finrank ℝ (E i))
      ≤ ∑ i, ∫ ω, ‖z i ω - (A i (h ω) + c i)‖ ^ 2 ∂P + ∫ ω, ‖w ω - (B (h ω) + c')‖ ^ 2 ∂P := by
  have h1 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) =>
    cost_le_affine_error (hz i) (hzn i) (hz0 i) hh hlaw (A i) (c i)
  have h2 : 0 ≤ ∫ ω, ‖w ω - (B (h ω) + c')‖ ^ 2 ∂P := integral_nonneg fun ω => by positivity
  linarith

end Product

section Attained

variable [Nontrivial W]

/-- The point of the sphere of radius `√D` in the direction of `x`. -/
noncomputable def toSphere (x : W) : W := (√(finrank ℝ W) / ‖x‖) • x

lemma measurable_toSphere : Measurable (toSphere : W → W) := by unfold toSphere; fun_prop

lemma ae_ne_zero : ∀ᵐ x ∂(stdG W), x ≠ 0 := by
  have : (stdG W) {0} = 0 := by
    refine withDensity_absolutelyContinuous _ _ ?_
    simp
  rw [ae_iff]
  simpa using this

lemma norm_toSphere : ∀ᵐ x ∂(stdG W), ‖toSphere x‖ = √(finrank ℝ W) := by
  filter_upwards [ae_ne_zero] with x hx
  have := norm_pos_iff.2 hx
  rw [toSphere, norm_smul, norm_of_nonneg (by positivity)]
  field_simp

/-- `toSphere g` is uniform on its sphere: its law is invariant under every rotation. -/
theorem toSphere_uniform (U : W ≃ₗᵢ[ℝ] W) :
    ((stdG W).map toSphere).map U = (stdG W).map toSphere := by
  have hU : Measurable U := U.continuous.measurable
  have comm : U ∘ toSphere = (toSphere : W → W) ∘ U := by
    funext x; simp [toSphere, U.norm_map]
  rw [Measure.map_map hU measurable_toSphere, comm, ← Measure.map_map measurable_toSphere hU,
    map_stdG_isometry]

/-- **Theorem 2, attained.** With `z = √D g / ‖g‖` and the read-out `(μ_D / √D) g`, the error is
exactly `cost D`. -/
theorem cost_attained :
    ∫ x, ‖toSphere x - (mu (finrank ℝ W) / √(finrank ℝ W)) • x‖ ^ 2 ∂(stdG W)
      = cost (finrank ℝ W) := by
  set D := finrank ℝ W
  have hD' : (0 : ℝ) < D := by exact_mod_cast (finrank_pos : 0 < finrank ℝ W)
  have hs : 0 < √(D : ℝ) := sqrt_pos.2 hD'
  have hs2 : √(D : ℝ) ^ 2 = D := sq_sqrt hD'.le
  have pt : ∀ᵐ x ∂(stdG W), ‖toSphere x - (mu D / √(D : ℝ)) • x‖ ^ 2
      = (D : ℝ) - 2 * mu D * ‖x‖ + mu D ^ 2 / D * ‖x‖ ^ 2 := by
    filter_upwards [ae_ne_zero] with x hx
    have hx := norm_pos_iff.2 hx
    rw [toSphere, ← sub_smul, norm_smul, mul_pow, norm_eq_abs, sq_abs]
    change (√(D : ℝ) / ‖x‖ - mu D / √(D : ℝ)) ^ 2 * ‖x‖ ^ 2 = _
    have e1 : (√(D : ℝ) / ‖x‖ - mu D / √(D : ℝ)) ^ 2 * ‖x‖ ^ 2
        = √(D : ℝ) ^ 2 - 2 * mu D * ‖x‖ + mu D ^ 2 / √(D : ℝ) ^ 2 * ‖x‖ ^ 2 := by
      have key : ∀ s y m : ℝ, s ≠ 0 → y ≠ 0 →
          (s / y - m / s) ^ 2 * y ^ 2 = s ^ 2 - 2 * m * y + m ^ 2 / s ^ 2 * y ^ 2 := by
        intro s y m hs hy
        field_simp
        ring
      exact key _ _ _ hs.ne' hx.ne'
    rw [e1, hs2]
  have i1 : Integrable (fun x : W => ‖x‖) (stdG W) := by simpa using integrable_norm_pow (V := W) 1
  have i2 : Integrable (fun x : W => ‖x‖ ^ 2) (stdG W) := integrable_norm_pow 2
  have i3 : Integrable (fun x : W => (D : ℝ) - 2 * mu D * ‖x‖) (stdG W) :=
    (integrable_const _).sub (i1.const_mul _)
  rw [integral_congr_ae pt, integral_add i3 (i2.const_mul _),
    integral_sub (integrable_const _) (i1.const_mul _), integral_const_mul, integral_const_mul,
    integral_norm, integral_norm_sq]
  simp only [integral_const, measureReal_univ_eq_one, smul_eq_mul, one_mul]
  change (D : ℝ) - 2 * mu D * mu D + mu D ^ 2 / D * D = cost D
  unfold cost
  field_simp
  ring

end Attained

section AttainedProduct

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {E : ι → Type*} [∀ i, NormedAddCommGroup (E i)]
  [∀ i, InnerProductSpace ℝ (E i)] [∀ i, FiniteDimensional ℝ (E i)] [∀ i, Nontrivial (E i)]
  [∀ i, MeasurableSpace (E i)] [∀ i, BorelSpace (E i)]
  [MeasurableSpace (PiLp 2 E)] [BorelSpace (PiLp 2 E)] (curved : ι → Prop) [DecidablePred curved]

/-- The true latent built from the code `y`: curved blocks are sent to their sphere, flat ones are kept. -/
noncomputable def truth (y : PiLp 2 E) (i : ι) : E i := if curved i then toSphere (y i) else y i

lemma measurable_block (i : ι) : Measurable fun y : PiLp 2 E => y i :=
  (PiLp.proj 2 E i : PiLp 2 E →L[ℝ] E i).continuous.measurable

lemma measurable_truth : Measurable (truth (E := E) curved) := by
  refine measurable_pi_lambda _ fun i => ?_
  by_cases h : curved i
  · simpa [truth, h] using measurable_toSphere.comp (measurable_block i)
  · simpa [truth, h] using measurable_block (E := E) i

/-- Each block of a standard Gaussian is a standard Gaussian. -/
lemma map_block (i : ι) : (stdG (PiLp 2 E)).map (fun y => y i) = stdG (E i) := by
  refine map_stdG_coisometry (PiLp.proj 2 E i : PiLp 2 E →L[ℝ] E i) fun t => ?_
  have : ContinuousLinearMap.adjoint (PiLp.proj 2 E i : PiLp 2 E →L[ℝ] E i) t
      = (WithLp.equiv 2 (∀ i, E i)).symm (Pi.single i t) := by
    refine ext_inner_right ℝ fun x => ?_
    rw [ContinuousLinearMap.adjoint_inner_left, PiLp.inner_apply,
      Finset.sum_eq_single i (fun j _ hj => by simp [Pi.single_eq_of_ne hj]) (by simp)]
    simp
  rw [this, ← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _), PiLp.norm_sq_eq_of_L2,
    Finset.sum_eq_single i (fun j _ hj => by simp [Pi.single_eq_of_ne hj]) (by simp)]
  simp

/-- The latent `truth` is a genuine product: its joint law is unchanged when every curved block is rotated
independently of all the others, so the curved blocks are uniform on their spheres and independent of each
other and of the flat blocks. The flat blocks are Gaussian by `map_block`. -/
theorem truth_product_law (U : ∀ i, E i ≃ₗᵢ[ℝ] E i)
    (hU : ∀ i, ¬ curved i → U i = LinearIsometryEquiv.refl ℝ (E i)) :
    (stdG (PiLp 2 E)).map (fun y i => U i (truth curved y i)) = (stdG (PiLp 2 E)).map (truth curved) := by
  let R : PiLp 2 E ≃ₗᵢ[ℝ] PiLp 2 E := LinearIsometryEquiv.piLpCongrRight 2 U
  have comm : (fun y i => U i (truth curved y i)) = truth curved ∘ R := by
    funext y i
    by_cases h : curved i
    · simp [truth, h, R, toSphere, (U i).norm_map]
    · simp [truth, h, R]
  rw [comm, ← Measure.map_map (measurable_truth curved) R.continuous.measurable, map_stdG_isometry]

/-- **Theorem 2, attained.** With a code of exactly the true dimension, a linear read-out of a Gaussian code
reaches `∑ cost (D i)` over the curved blocks, for the genuine product latent `truth`. -/
theorem gaussian_target_attained :
    ∑ i, ∫ y : PiLp 2 E, ‖truth curved y i
        - (if curved i then mu (finrank ℝ (E i)) / √(finrank ℝ (E i)) else 1) • y i‖ ^ 2 ∂(stdG (PiLp 2 E))
      = ∑ i, if curved i then cost (finrank ℝ (E i)) else 0 := by
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases h : curved i
  · have hm : Measurable fun v : E i =>
        ‖toSphere v - (mu (finrank ℝ (E i)) / √(finrank ℝ (E i))) • v‖ ^ 2 :=
      ((measurable_toSphere.sub (measurable_id.const_smul _)).norm).pow_const 2
    simp only [truth, h, if_true]
    rw [← cost_attained, ← map_block i,
      integral_map (measurable_block i).aemeasurable hm.aestronglyMeasurable]
  · simp [truth, h]

end AttainedProduct

end MixedWM
