import MixedWM.Cost

/-!
# The standard Gaussian of a Euclidean space

Defined by its density. Two facts are used later: the law of `T g` depends only on `T T†`, and the
moments of `‖g‖`.
-/

open Real MeasureTheory Set Module
open scoped RealInnerProductSpace

namespace MixedWM

variable (V : Type*) [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V]
  [MeasurableSpace V] [BorelSpace V]

/-- Density of the standard Gaussian. -/
noncomputable def gaussDensity (x : V) : ℝ :=
  (2 * π) ^ (-(finrank ℝ V : ℝ) / 2) * rexp (-(1 / 2) * ‖x‖ ^ 2)

/-- The standard Gaussian measure `N(0, I)` on `V`. -/
noncomputable def stdG : Measure V :=
  volume.withDensity fun x => ENNReal.ofReal (gaussDensity V x)

variable {V}

lemma gaussDensity_nonneg (x : V) : 0 ≤ gaussDensity V x := by unfold gaussDensity; positivity

lemma continuous_gaussDensity : Continuous (gaussDensity V) := by
  unfold gaussDensity; fun_prop

lemma integral_stdG {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F] (f : V → F) :
    ∫ x, f x ∂(stdG V) = ∫ x, gaussDensity V x • f x := by
  unfold stdG
  rw [integral_withDensity_eq_integral_toReal_smul₀
    (continuous_gaussDensity.measurable.ennreal_ofReal.aemeasurable) (by simp)]
  simp_rw [ENNReal.toReal_ofReal (gaussDensity_nonneg _)]

private lemma integral_cexp_stdG (t : V) :
    ∫ x, Complex.exp (⟪x, t⟫ * Complex.I) ∂(stdG V) = Complex.exp (-‖t‖ ^ 2 / 2) := by
  rw [integral_stdG]
  have key := GaussianFourier.integral_cexp_neg_mul_sq_norm_add (V := V) (b := (1 / 2 : ℂ))
    (by norm_num) Complex.I t
  have h2 : (0 : ℝ) < 2 * π := by positivity
  have hpt : ∀ x : V, gaussDensity V x • Complex.exp (⟪x, t⟫ * Complex.I)
      = (((2 * π) ^ (-(finrank ℝ V : ℝ) / 2) : ℝ) : ℂ)
        * Complex.exp (-(1 / 2 : ℂ) * ‖x‖ ^ 2 + Complex.I * ⟪t, x⟫) := by
    intro x
    rw [Complex.exp_add, Complex.real_smul, gaussDensity, real_inner_comm]
    push_cast
    ring_nf
  simp_rw [hpt]
  rw [integral_const_mul, key, ← mul_assoc]
  have hc : (((2 * π) ^ (-(finrank ℝ V : ℝ) / 2) : ℝ) : ℂ)
      * ((π : ℂ) / (1 / 2)) ^ ((finrank ℝ V : ℂ) / 2) = 1 := by
    have e : ((π : ℂ) / (1 / 2)) = ((2 * π : ℝ) : ℂ) := by push_cast; ring
    have e2 : ((finrank ℝ V : ℂ) / 2) = (((finrank ℝ V : ℝ) / 2 : ℝ) : ℂ) := by push_cast; ring
    rw [e, e2, ← Complex.ofReal_cpow h2.le, ← Complex.ofReal_mul, ← rpow_add h2]
    norm_num [neg_div]
  rw [hc, one_mul, Complex.I_sq]
  congr 1
  ring

instance : IsProbabilityMeasure (stdG V) := by
  have h : ∫ _x : V, (1 : ℂ) ∂(stdG V) = 1 := by simpa using integral_cexp_stdG (0 : V)
  rw [integral_const, Complex.real_smul, mul_one] at h
  have h' : ((stdG V) univ).toReal = 1 := by exact_mod_cast h
  exact ⟨(ENNReal.toReal_eq_one_iff _).1 h'⟩

theorem charFun_stdG (t : V) : charFun (stdG V) t = Complex.exp (-‖t‖ ^ 2 / 2) := by
  rw [charFun_apply]; exact integral_cexp_stdG t

section Law

variable {V' W : Type*} [NormedAddCommGroup V'] [InnerProductSpace ℝ V'] [FiniteDimensional ℝ V']
  [MeasurableSpace V'] [BorelSpace V']
  [NormedAddCommGroup W] [InnerProductSpace ℝ W] [FiniteDimensional ℝ W]
  [MeasurableSpace W] [BorelSpace W]

lemma charFun_map_stdG (T : V →L[ℝ] W) (t : W) :
    charFun ((stdG V).map T) t = Complex.exp (-‖ContinuousLinearMap.adjoint T t‖ ^ 2 / 2) := by
  rw [← charFun_stdG, charFun_apply, charFun_apply,
    integral_map T.continuous.measurable.aemeasurable
      (Continuous.aestronglyMeasurable (by fun_prop))]
  simp_rw [ContinuousLinearMap.adjoint_inner_right]

/-- The law of `T g` depends only on the quadratic form of `T T†`. -/
theorem map_stdG_eq (T : V →L[ℝ] W) (S : V' →L[ℝ] W)
    (h : ∀ t, ‖ContinuousLinearMap.adjoint T t‖ = ‖ContinuousLinearMap.adjoint S t‖) :
    (stdG V).map T = (stdG V').map S := by
  haveI := isProbabilityMeasure_map (μ := stdG V) T.continuous.measurable.aemeasurable
  haveI := isProbabilityMeasure_map (μ := stdG V') S.continuous.measurable.aemeasurable
  refine Measure.ext_of_charFun (funext fun t => ?_)
  rw [charFun_map_stdG, charFun_map_stdG, h]

/-- A co-isometry (for instance a coordinate projection) sends a standard Gaussian to a standard
Gaussian. -/
theorem map_stdG_coisometry (T : V →L[ℝ] W)
    (h : ∀ t, ‖ContinuousLinearMap.adjoint T t‖ = ‖t‖) : (stdG V).map T = stdG W := by
  have := map_stdG_eq T (ContinuousLinearMap.id ℝ W) (fun t => by
    rw [h, ContinuousLinearMap.adjoint_id]; rfl)
  rw [this]
  exact Measure.map_id

/-- Rotation invariance. -/
theorem map_stdG_isometry (U : V ≃ₗᵢ[ℝ] V) : (stdG V).map U = stdG V := by
  refine map_stdG_coisometry (U.toContinuousLinearEquiv : V →L[ℝ] V) fun t => ?_
  have : ContinuousLinearMap.adjoint (U.toContinuousLinearEquiv : V →L[ℝ] V) t = U.symm t := by
    refine ext_inner_right ℝ fun x => ?_
    rw [ContinuousLinearMap.adjoint_inner_left]
    have := U.inner_map_map (U.symm t) x
    simpa using this
  rw [this, U.symm.norm_map]

lemma integral_stdG_isometry (U : V ≃ₗᵢ[ℝ] V) (f : V → ℝ) :
    ∫ x, f (U x) ∂(stdG V) = ∫ x, f x ∂(stdG V) := by
  conv_rhs => rw [← map_stdG_isometry U]
  exact (integral_map_equiv U.toHomeomorph.toMeasurableEquiv f).symm

end Law

section Moments

private lemma radial_integral {D : ℕ} (hD : 0 < D) (k : ℕ) :
    ∫ y in Ioi (0 : ℝ), y ^ (D - 1) • (rexp (-(1 / 2) * y ^ 2) * y ^ k)
      = (1 / 2 : ℝ) ^ (-((D : ℝ) + k) / 2) * (1 / 2) * Gamma (((D : ℝ) + k) / 2) := by
  have h := integral_rpow_mul_exp_neg_mul_rpow (p := 2) (q := (D : ℝ) + k - 1) (b := 1 / 2)
    (by norm_num) (by have : (0 : ℝ) < D := by exact_mod_cast hD
                      have : (0 : ℝ) ≤ k := by positivity
                      linarith) (by norm_num)
  rw [show (D : ℝ) + k - 1 + 1 = D + k by ring] at h
  rw [← h]
  refine setIntegral_congr_fun measurableSet_Ioi fun y hy => ?_
  have hy : 0 < y := hy
  have e : y ^ ((D : ℝ) + k - 1) = y ^ (D - 1) * y ^ k := by
    rw [← pow_add, ← rpow_natCast]
    congr 1
    rw [Nat.cast_add, Nat.cast_sub hD]
    push_cast
    ring
  simp only [smul_eq_mul, e, rpow_two]
  ring

/-- Moments of the norm: `E ‖g‖^k = 2^(k/2) Γ((D+k)/2) / Γ(D/2)`. -/
theorem integral_norm_pow [Nontrivial V] (k : ℕ) :
    ∫ x, ‖x‖ ^ k ∂(stdG V)
      = 2 ^ ((k : ℝ) / 2) * Gamma (((finrank ℝ V : ℝ) + k) / 2) / Gamma ((finrank ℝ V : ℝ) / 2) := by
  have hD : 0 < finrank ℝ V := finrank_pos
  have hD' : (0 : ℝ) < finrank ℝ V := by exact_mod_cast hD
  have gen : ∀ j : ℕ, ∫ x, ‖x‖ ^ j ∂(stdG V)
      = ((2 * π) ^ (-(finrank ℝ V : ℝ) / 2) * (finrank ℝ V * (volume : Measure V).real (Metric.ball 0 1)))
        * ((1 / 2 : ℝ) ^ (-((finrank ℝ V : ℝ) + j) / 2) * (1 / 2)
          * Gamma (((finrank ℝ V : ℝ) + j) / 2)) := by
    intro j
    rw [integral_stdG, ← radial_integral hD j]
    have := integral_fun_norm_addHaar (volume : Measure V)
      (fun y : ℝ => rexp (-(1 / 2) * y ^ 2) * y ^ j)
    simp only [gaussDensity, smul_eq_mul, mul_assoc]
    rw [integral_const_mul]
    simp only [smul_eq_mul, nsmul_eq_mul, mul_assoc] at this
    rw [this]
  have g0 := gen 0
  simp only [pow_zero, integral_const, measureReal_univ_eq_one, smul_eq_mul, mul_one,
    Nat.cast_zero, add_zero] at g0
  rw [gen k]
  set C := (2 * π) ^ (-(finrank ℝ V : ℝ) / 2) * (finrank ℝ V * (volume : Measure V).real (Metric.ball 0 1))
  have hG := (Gamma_pos_of_pos (show (0 : ℝ) < (finrank ℝ V : ℝ) / 2 by positivity)).ne'
  have e : (1 / 2 : ℝ) ^ (-((finrank ℝ V : ℝ) + k) / 2)
      = (1 / 2 : ℝ) ^ (-(finrank ℝ V : ℝ) / 2) * 2 ^ ((k : ℝ) / 2) := by
    rw [show -((finrank ℝ V : ℝ) + k) / 2 = -(finrank ℝ V : ℝ) / 2 + -((k : ℝ) / 2) by ring,
      rpow_add (by norm_num), one_div, inv_rpow (by norm_num) (-((k : ℝ) / 2)),
      rpow_neg (by norm_num), inv_inv]
  rw [e, eq_div_iff hG]
  linear_combination (-(2 ^ ((k : ℝ) / 2) * Gamma (((finrank ℝ V : ℝ) + k) / 2))) * g0

theorem integral_norm [Nontrivial V] : ∫ x, ‖x‖ ∂(stdG V) = mu (finrank ℝ V) := by
  have := integral_norm_pow (V := V) 1
  simp only [pow_one, Nat.cast_one] at this
  rw [this, mu, sqrt_eq_rpow]

theorem integral_norm_sq [Nontrivial V] : ∫ x, ‖x‖ ^ 2 ∂(stdG V) = finrank ℝ V := by
  have hD' : (0 : ℝ) < finrank ℝ V := by exact_mod_cast (finrank_pos : 0 < finrank ℝ V)
  have hG := (Gamma_pos_of_pos (show (0 : ℝ) < (finrank ℝ V : ℝ) / 2 by positivity)).ne'
  rw [integral_norm_pow 2, show ((finrank ℝ V : ℝ) + (2 : ℕ)) / 2 = (finrank ℝ V : ℝ) / 2 + 1 by
    push_cast; ring, Gamma_add_one (by positivity)]
  norm_num
  field_simp

theorem integral_norm_pow_four [Nontrivial V] :
    ∫ x, ‖x‖ ^ 4 ∂(stdG V) = finrank ℝ V * (finrank ℝ V + 2) := by
  have hD' : (0 : ℝ) < finrank ℝ V := by exact_mod_cast (finrank_pos : 0 < finrank ℝ V)
  have hG := (Gamma_pos_of_pos (show (0 : ℝ) < (finrank ℝ V : ℝ) / 2 by positivity)).ne'
  rw [integral_norm_pow 4, show ((finrank ℝ V : ℝ) + (4 : ℕ)) / 2 = (finrank ℝ V : ℝ) / 2 + 1 + 1 by
    push_cast; ring, Gamma_add_one (by positivity), Gamma_add_one (by positivity),
    show ((4 : ℕ) : ℝ) / 2 = (2 : ℕ) by norm_num, rpow_natCast]
  field_simp
  ring

lemma integrable_norm_pow [Nontrivial V] (k : ℕ) : Integrable (fun x : V => ‖x‖ ^ k) (stdG V) := by
  refine Integrable.of_integral_ne_zero ?_
  rw [integral_norm_pow]
  have hD' : (0 : ℝ) < finrank ℝ V := by exact_mod_cast (finrank_pos : 0 < finrank ℝ V)
  have h1 := Gamma_pos_of_pos (show (0 : ℝ) < (finrank ℝ V : ℝ) / 2 by positivity)
  have h2 := Gamma_pos_of_pos (show (0 : ℝ) < ((finrank ℝ V : ℝ) + k) / 2 by positivity)
  positivity

end Moments

end MixedWM
