import MixedWM.Gaussian

/-!
# Proposition 5: random slices hardly see the shape

`μ` is any whitened law carried by the sphere of radius `√d` of a `d`-dimensional space: one big sphere, or a
product of spheres (whose squared radii `D i` add up to `d`). Slices are drawn as `g / √d` with
`g ~ N(0, I)`, whose length concentrates at `1`; SIGReg normalises them exactly.

* Averaged over slices, the characteristic function of the slice is exactly the Gaussian one.
* The mean squared deviation of a single slice from the Gaussian is at most `t⁴ / d`.

Both statements see `μ` only through `‖z‖² = d` and whiteness, so they cannot separate the two shapes.
-/

open Real MeasureTheory Module
open scoped RealInnerProductSpace

namespace MixedWM

variable {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V] [FiniteDimensional ℝ V]
  [MeasurableSpace V] [BorelSpace V] [Nontrivial V] {μ : Measure V} [IsProbabilityMeasure μ]

/-- Characteristic function at `t` of the slice of `μ` along `g / √d`. -/
noncomputable def sliceChar (μ : Measure V) (t : ℝ) (g : V) : ℂ :=
  ∫ z, Complex.exp (((t / √(finrank ℝ V) * ⟪z, g⟫ : ℝ) : ℂ) * Complex.I) ∂μ

omit [Nontrivial V] in
private lemma gauss_wave (a : ℝ) (v : V) :
    ∫ g, Complex.exp (((a * ⟪v, g⟫ : ℝ) : ℂ) * Complex.I) ∂(stdG V)
      = ((rexp (-(a ^ 2 * ‖v‖ ^ 2) / 2) : ℝ) : ℂ) := by
  have := charFun_stdG (V := V) (a • v)
  rw [charFun_apply] at this
  simp only [inner_smul_right, norm_smul, real_inner_comm] at this
  rw [this]
  push_cast
  congr 2
  rw [mul_pow, ← Complex.ofReal_pow, ← Complex.ofReal_pow]
  simp [sq_abs]

private lemma wave_integrable {X : Type*} [MeasurableSpace X] {ν : Measure X} [IsFiniteMeasure ν]
    {f : X → ℝ} (hf : Measurable f) :
    Integrable (fun x => Complex.exp ((f x : ℂ) * Complex.I)) ν := by
  refine (integrable_const (1 : ℝ)).mono' (Measurable.aestronglyMeasurable (by fun_prop))
    (.of_forall fun x => ?_)
  rw [Complex.norm_exp_ofReal_mul_I]

/-- **Proposition 5, pooled slices.** Exactly Gaussian, whatever the shape inside the sphere. -/
theorem pooled_slice (hr : ∀ᵐ z ∂μ, ‖z‖ ^ 2 = finrank ℝ V) (t : ℝ) :
    ∫ g, sliceChar μ t g ∂(stdG V) = ((rexp (-t ^ 2 / 2) : ℝ) : ℂ) := by
  have hd : (0 : ℝ) < finrank ℝ V := by exact_mod_cast (finrank_pos : 0 < finrank ℝ V)
  unfold sliceChar
  rw [integral_integral_swap (wave_integrable (by fun_prop))]
  have : ∀ᵐ z ∂μ, ∫ g, Complex.exp (((t / √(finrank ℝ V) * ⟪z, g⟫ : ℝ) : ℂ) * Complex.I) ∂(stdG V)
      = ((rexp (-t ^ 2 / 2) : ℝ) : ℂ) := by
    filter_upwards [hr] with z hz
    rw [gauss_wave, hz, div_pow, sq_sqrt hd.le, div_mul_cancel₀ _ hd.ne', neg_div]
  rw [integral_congr_ae this]
  simp

omit [Nontrivial V] in
/-- **Proposition 5, exact, for SIGReg's unit slices `g / ‖g‖`.** Pooled over slices, any statistic `f` of the
slice depends on a point only through its norm. -/
theorem unit_slice_eq {z z' : V} (hz : ‖z‖ = ‖z'‖) (f : ℝ → ℝ) :
    ∫ g, f ⟪z, ‖g‖⁻¹ • g⟫ ∂(stdG V) = ∫ g, f ⟪z', ‖g‖⁻¹ • g⟫ ∂(stdG V) := by
  let U : V ≃ₗᵢ[ℝ] V := Submodule.reflection (Submodule.span ℝ {z - z'})ᗮ
  have hU : U z = z' := Submodule.reflection_sub hz
  rw [← integral_stdG_isometry U (fun g => f ⟪z', ‖g‖⁻¹ • g⟫)]
  refine integral_congr_ae (.of_forall fun g => ?_)
  simp only [U.norm_map, inner_smul_right, ← hU, U.inner_map_map]

omit [Nontrivial V] in
/-- Hence two laws on the same big sphere, such as a product of spheres and the uniform law of one sphere,
have the same pooled unit slices. -/
theorem unit_slices_indistinguishable {ν : Measure V} [IsProbabilityMeasure ν] {R : ℝ}
    (hμ : ∀ᵐ z ∂μ, ‖z‖ = R) (hν : ∀ᵐ z ∂ν, ‖z‖ = R) (f : ℝ → ℝ) :
    ∫ z, ∫ g, f ⟪z, ‖g‖⁻¹ • g⟫ ∂(stdG V) ∂μ = ∫ z, ∫ g, f ⟪z, ‖g‖⁻¹ • g⟫ ∂(stdG V) ∂ν := by
  obtain ⟨z₀, h₀⟩ := hμ.exists
  have key : ∀ (m : Measure V) [IsProbabilityMeasure m], (∀ᵐ z ∂m, ‖z‖ = R) →
      ∫ z, ∫ g, f ⟪z, ‖g‖⁻¹ • g⟫ ∂(stdG V) ∂m = ∫ g, f ⟪z₀, ‖g‖⁻¹ • g⟫ ∂(stdG V) := by
    intro m _ hm
    have : ∀ᵐ z ∂m, ∫ g, f ⟪z, ‖g‖⁻¹ • g⟫ ∂(stdG V) = ∫ g, f ⟪z₀, ‖g‖⁻¹ • g⟫ ∂(stdG V) := by
      filter_upwards [hm] with z hz using unit_slice_eq (hz.trans h₀.symm) f
    rw [integral_congr_ae this]
    simp
  rw [key μ hμ, key ν hν]

private lemma exp_quadratic {x s : ℝ} (h : |x| ≤ s) : rexp x ≤ 1 + x + x ^ 2 * rexp s := by
  have h1 := Complex.norm_exp_sub_sum_le_norm_mul_exp (x : ℂ) 2
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, pow_zero, pow_one,
    Nat.factorial, Nat.cast_one, div_one, zero_add, mul_one] at h1
  rw [← Complex.ofReal_exp, ← Complex.ofReal_one, ← Complex.ofReal_add, ← Complex.ofReal_sub,
    Complex.norm_real, Complex.norm_real, norm_eq_abs, norm_eq_abs, sq_abs] at h1
  have h2 : x ^ 2 * rexp |x| ≤ x ^ 2 * rexp s := by gcongr
  linarith [le_abs_self (rexp x - (1 + x))]

/-- **Proposition 5, one slice.** For a whitened law on the sphere of radius `√d`, the mean over slices of
`|φ_slice(t) - e^{-t²/2}|²` is at most `t⁴ / d`. -/
theorem slice_deviation (hr : ∀ᵐ z ∂μ, ‖z‖ ^ 2 = finrank ℝ V) (hmean : ∀ v, ∫ z, ⟪z, v⟫ ∂μ = 0)
    (hcov : ∀ v, ∫ z, ⟪z, v⟫ ^ 2 ∂μ = ‖v‖ ^ 2) (t : ℝ) :
    ∫ g, ‖sliceChar μ t g - ((rexp (-t ^ 2 / 2) : ℝ) : ℂ)‖ ^ 2 ∂(stdG V) ≤ t ^ 4 / finrank ℝ V := by
  set d : ℝ := (finrank ℝ V : ℝ) with hd_def
  have hd : 0 < d := by rw [hd_def]; exact_mod_cast (finrank_pos : 0 < finrank ℝ V)
  set a : ℝ := t / √d with ha
  have ha2 : a ^ 2 * d = t ^ 2 := by rw [ha, div_pow, sq_sqrt hd.le, div_mul_cancel₀ _ hd.ne']
  set c : ℝ := rexp (-t ^ 2 / 2) with hc
  -- squared modulus as an integral over pairs
  have sq : ∀ g, ((‖sliceChar μ t g‖ ^ 2 : ℝ) : ℂ)
      = ∫ p : V × V, Complex.exp (((a * ⟪p.1 - p.2, g⟫ : ℝ) : ℂ) * Complex.I) ∂(μ.prod μ) := by
    intro g
    have e1 : ((‖sliceChar μ t g‖ ^ 2 : ℝ) : ℂ)
        = sliceChar μ t g * (starRingEnd ℂ) (sliceChar μ t g) := by
      rw [Complex.mul_conj, Complex.normSq_eq_norm_sq]
    rw [e1]
    unfold sliceChar
    rw [← integral_conj, ← integral_prod_mul]
    refine integral_congr_ae (.of_forall fun p => ?_)
    simp only
    rw [← Complex.exp_conj, ← Complex.exp_add]
    congr 1
    simp only [map_mul, Complex.conj_ofReal, Complex.conj_I, inner_sub_left, ha, hd_def]
    push_cast
    ring
  have meas : Measurable (fun q : V × (V × V) => a * ⟪q.2.1 - q.2.2, q.1⟫) := by fun_prop
  have contS : Measurable (sliceChar μ t) := by
    have : StronglyMeasurable (fun q : V × V =>
        Complex.exp (((t / √(finrank ℝ V) * ⟪q.2, q.1⟫ : ℝ) : ℂ) * Complex.I)) :=
      Measurable.stronglyMeasurable (by fun_prop)
    exact this.integral_prod_right.measurable
  have bS : ∀ g, ‖sliceChar μ t g‖ ≤ 1 := by
    intro g
    refine (norm_integral_le_integral_norm _).trans ?_
    simp only [Complex.norm_exp_ofReal_mul_I]
    simp
  have iS : Integrable (sliceChar μ t) (stdG V) :=
    (integrable_const (1 : ℝ)).mono' contS.aestronglyMeasurable (.of_forall bS)
  have iS2 : Integrable (fun g => ‖sliceChar μ t g‖ ^ 2) (stdG V) := by
    refine (integrable_const (1 : ℝ)).mono' (contS.norm.pow_const 2).aestronglyMeasurable
      (.of_forall fun g => ?_)
    rw [norm_of_nonneg (by positivity)]
    exact pow_le_one₀ (norm_nonneg _) (bS g)
  -- second moment
  have m2 : ∫ g, ‖sliceChar μ t g‖ ^ 2 ∂(stdG V)
      = ∫ p : V × V, rexp (-(a ^ 2 * ‖p.1 - p.2‖ ^ 2) / 2) ∂(μ.prod μ) := by
    have : ((∫ g, ‖sliceChar μ t g‖ ^ 2 ∂(stdG V) : ℝ) : ℂ)
        = ((∫ p : V × V, rexp (-(a ^ 2 * ‖p.1 - p.2‖ ^ 2) / 2) ∂(μ.prod μ) : ℝ) : ℂ) := by
      rw [← integral_complex_ofReal, ← integral_complex_ofReal]
      simp_rw [sq]
      rw [integral_integral_swap (wave_integrable meas)]
      exact integral_congr_ae (.of_forall fun p => gauss_wave a (p.1 - p.2))
    exact_mod_cast this
  have m1 : ∫ g, (sliceChar μ t g).re ∂(stdG V) = c := by
    have := congrArg Complex.re (pooled_slice hr t)
    rw [Complex.ofReal_re] at this
    exact (integral_re iS).trans this
  -- expand the square
  have expand : ∀ g, ‖sliceChar μ t g - (c : ℂ)‖ ^ 2
      = ‖sliceChar μ t g‖ ^ 2 - 2 * c * (sliceChar μ t g).re + c ^ 2 := by
    intro g
    rw [← Complex.normSq_eq_norm_sq, ← Complex.normSq_eq_norm_sq, Complex.normSq_apply,
      Complex.normSq_apply]
    simp
    ring
  simp_rw [expand]
  have ire : Integrable (fun g => 2 * c * (sliceChar μ t g).re) (stdG V) := iS.re.const_mul (2 * c)
  have isub : Integrable (fun g => ‖sliceChar μ t g‖ ^ 2 - 2 * c * (sliceChar μ t g).re) (stdG V) :=
    iS2.sub ire
  rw [integral_add isub (integrable_const _), integral_sub iS2 ire, integral_const_mul, m1, m2]
  simp only [integral_const, measureReal_univ_eq_one, smul_eq_mul, one_mul]
  -- bound the pair integral
  have hpair : ∀ᵐ p ∂(μ.prod μ), ‖p.1‖ ^ 2 = d ∧ ‖p.2‖ ^ 2 = d := by
    have h1 : ∀ᵐ p ∂(μ.prod μ), ‖p.1‖ ^ 2 = d := Measure.quasiMeasurePreserving_fst.ae hr
    have h2 : ∀ᵐ p ∂(μ.prod μ), ‖p.2‖ ^ 2 = d := Measure.quasiMeasurePreserving_snd.ae hr
    exact h1.and h2
  have hbound : ∀ᵐ p ∂(μ.prod μ), rexp (-(a ^ 2 * ‖p.1 - p.2‖ ^ 2) / 2)
      ≤ c ^ 2 + c ^ 2 * a ^ 2 * ⟪p.1, p.2⟫ + a ^ 4 * ⟪p.1, p.2⟫ ^ 2 := by
    filter_upwards [hpair] with p hp
    have e1 : -(a ^ 2 * ‖p.1 - p.2‖ ^ 2) / 2 = -t ^ 2 + a ^ 2 * ⟪p.1, p.2⟫ := by
      rw [norm_sub_sq_real, hp.1, hp.2, ← ha2]; ring
    have hcs : |a ^ 2 * ⟪p.1, p.2⟫| ≤ t ^ 2 := by
      rw [abs_mul, abs_of_nonneg (sq_nonneg a), ← ha2]
      gcongr
      refine (abs_real_inner_le_norm _ _).trans ?_
      nlinarith [sq_nonneg (‖p.1‖ - ‖p.2‖), hp.1, hp.2]
    have hc2 : c ^ 2 = rexp (-t ^ 2) := by rw [hc, ← exp_nat_mul]; congr 1; push_cast; ring
    have h1 := exp_quadratic hcs
    have hone : rexp (-t ^ 2) * rexp (t ^ 2) = 1 := by rw [← exp_add]; simp
    rw [e1, exp_add, hc2]
    calc rexp (-t ^ 2) * rexp (a ^ 2 * ⟪p.1, p.2⟫)
        ≤ rexp (-t ^ 2) * (1 + a ^ 2 * ⟪p.1, p.2⟫ + (a ^ 2 * ⟪p.1, p.2⟫) ^ 2 * rexp (t ^ 2)) := by
          gcongr
      _ = rexp (-t ^ 2) + rexp (-t ^ 2) * a ^ 2 * ⟪p.1, p.2⟫
          + (rexp (-t ^ 2) * rexp (t ^ 2)) * (a ^ 4 * ⟪p.1, p.2⟫ ^ 2) := by ring
      _ = _ := by rw [hone, one_mul]
  have bin : ∀ᵐ p ∂(μ.prod μ), ‖⟪p.1, p.2⟫‖ ≤ d := by
    filter_upwards [hpair] with p hp
    refine (norm_inner_le_norm (𝕜 := ℝ) _ _).trans ?_
    nlinarith [sq_nonneg (‖p.1‖ - ‖p.2‖), hp.1, hp.2]
  have i1 : Integrable (fun p : V × V => ⟪p.1, p.2⟫) (μ.prod μ) :=
    (integrable_const d).mono' (Measurable.aestronglyMeasurable (by fun_prop)) bin
  have i2 : Integrable (fun p : V × V => ⟪p.1, p.2⟫ ^ 2) (μ.prod μ) := by
    refine (integrable_const (d ^ 2)).mono' (Measurable.aestronglyMeasurable (by fun_prop)) ?_
    filter_upwards [bin] with p hp
    rw [norm_pow]
    gcongr
  have v1 : ∫ p : V × V, ⟪p.1, p.2⟫ ∂(μ.prod μ) = 0 := by
    rw [integral_prod_symm _ i1]
    simp [hmean]
  have v2 : ∫ p : V × V, ⟪p.1, p.2⟫ ^ 2 ∂(μ.prod μ) = d := by
    rw [integral_prod_symm _ i2]
    simp_rw [hcov]
    rw [integral_congr_ae hr]
    simp [hd_def]
  have iexp : Integrable (fun p : V × V => rexp (-(a ^ 2 * ‖p.1 - p.2‖ ^ 2) / 2)) (μ.prod μ) := by
    refine (integrable_const (1 : ℝ)).mono' (Measurable.aestronglyMeasurable (by fun_prop))
      (.of_forall fun p => ?_)
    rw [norm_of_nonneg (exp_pos _).le, exp_le_one_iff]
    have : 0 ≤ a ^ 2 * ‖p.1 - p.2‖ ^ 2 := by positivity
    linarith
  have hint := integral_mono_ae iexp
    (((integrable_const (c ^ 2)).add (i1.const_mul (c ^ 2 * a ^ 2))).add (i2.const_mul (a ^ 4))) hbound
  have hrhs : ∫ p : V × V, (c ^ 2 + c ^ 2 * a ^ 2 * ⟪p.1, p.2⟫ + a ^ 4 * ⟪p.1, p.2⟫ ^ 2) ∂(μ.prod μ)
      = c ^ 2 + a ^ 4 * d := by
    have i3 : Integrable (fun p : V × V => c ^ 2 + c ^ 2 * a ^ 2 * ⟪p.1, p.2⟫) (μ.prod μ) :=
      (integrable_const _).add (i1.const_mul _)
    rw [integral_add i3 (i2.const_mul _),
      integral_add (integrable_const _) (i1.const_mul _), integral_const_mul, integral_const_mul, v1, v2]
    simp
  have hfinal : a ^ 4 * d = t ^ 4 / d := by
    rw [eq_div_iff hd.ne']
    calc a ^ 4 * d * d = (a ^ 2 * d) ^ 2 := by ring
      _ = t ^ 4 := by rw [ha2]; ring
  have := hint.trans_eq hrhs
  rw [← hfinal]
  linarith

end MixedWM
