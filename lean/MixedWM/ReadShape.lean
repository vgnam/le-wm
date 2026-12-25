import MixedWM.Gaussian

/-!
# Theorem 4: the shape can be read from the whitened latent

* The score used by `shape.py`, `Var ‖y‖² / (2 r)` for a whitened block `y` of dimension `r`, is `0` exactly
  when the block lies on the sphere of radius `√r`, and `1` for a Gaussian block.
* The quadratic forms that are constant on a product of spheres and a flat part are the combinations of the
  `‖x i‖²`. Their space has dimension the number of spheres, so this number is a measurable quantity.
  Neither uniformity nor independence of the factors is used.
-/

open MeasureTheory Module
open scoped RealInnerProductSpace

namespace MixedWM

section Score

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- Score of a block of dimension `r` with squared radius `q`: `Var(q) / (2 r)`, as in `shape.py`. -/
noncomputable def score (P : Measure Ω) (r : ℕ) (q : Ω → ℝ) : ℝ :=
  (∫ ω, (q ω - ∫ ω', q ω' ∂P) ^ 2 ∂P) / (2 * r)

/-- The score vanishes iff the block lies on the sphere of radius `√r`. The hypothesis `hmean` is what
whitening gives: the squared radius of an `r`-dimensional whitened block has mean `r`. -/
theorem score_eq_zero_iff {r : ℕ} (hr : 0 < r) {q : Ω → ℝ} (hmean : ∫ ω, q ω ∂P = r)
    (hq : Integrable (fun ω => (q ω - r) ^ 2) P) : score P r q = 0 ↔ ∀ᵐ ω ∂P, q ω = r := by
  have hr' : (0 : ℝ) < r := by exact_mod_cast hr
  rw [score, hmean, div_eq_zero_iff, or_iff_left (by positivity),
    integral_eq_zero_iff_of_nonneg (fun ω => sq_nonneg _) hq]
  refine ⟨fun h => ?_, fun h => ?_⟩
  · filter_upwards [h] with ω hω
    have : (q ω - r) ^ 2 = 0 := hω
    linarith [pow_eq_zero_iff two_ne_zero |>.1 this]
  · filter_upwards [h] with ω hω
    simp [hω]

/-- A Gaussian block has score `1`. -/
theorem score_gaussian {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [FiniteDimensional ℝ W] [MeasurableSpace W] [BorelSpace W] [Nontrivial W] :
    score (stdG W) (finrank ℝ W) (fun x => ‖x‖ ^ 2) = 1 := by
  have hD : (0 : ℝ) < finrank ℝ W := by exact_mod_cast (finrank_pos : 0 < finrank ℝ W)
  have i2 : Integrable (fun x : W => ‖x‖ ^ 2) (stdG W) := integrable_norm_pow 2
  have i4 : Integrable (fun x : W => ‖x‖ ^ 4) (stdG W) := integrable_norm_pow 4
  have e : (fun x : W => (‖x‖ ^ 2 - (finrank ℝ W : ℝ)) ^ 2)
      = fun x => (‖x‖ ^ 4 - 2 * (finrank ℝ W : ℝ) * ‖x‖ ^ 2) + (finrank ℝ W : ℝ) ^ 2 := by
    funext x; ring
  have i5 : Integrable (fun x : W => ‖x‖ ^ 4 - 2 * (finrank ℝ W : ℝ) * ‖x‖ ^ 2) (stdG W) :=
    i4.sub (i2.const_mul _)
  rw [score, integral_norm_sq, e, integral_add i5 (integrable_const _),
    integral_sub i4 (i2.const_mul _), integral_const_mul, integral_norm_sq, integral_norm_pow_four]
  simp only [integral_const, measureReal_univ_eq_one, smul_eq_mul, one_mul]
  field_simp
  ring

end Score

section Count

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {E : ι → Type*} [∀ i, NormedAddCommGroup (E i)]
  [∀ i, InnerProductSpace ℝ (E i)] {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]

/-- Product of the spheres of radii `ρ i` with the flat space `F`. -/
def shapeSet (ρ : ι → ℝ) : Set ((∀ i, E i) × F) := {p | ∀ i, ‖p.1 i‖ = ρ i}

/-- Symmetric bilinear forms whose quadratic form is constant on the shape. -/
def constForms (ρ : ι → ℝ) : Submodule ℝ (LinearMap.BilinForm ℝ ((∀ i, E i) × F)) where
  carrier := {B | (∀ x y, B x y = B y x) ∧ ∃ C, ∀ p ∈ shapeSet ρ, B p p = C}
  add_mem' := by
    rintro B B' ⟨h1, C, h2⟩ ⟨h1', C', h2'⟩
    exact ⟨fun x y => by simp [h1 x y, h1' x y], C + C', fun p hp => by simp [h2 p hp, h2' p hp]⟩
  zero_mem' := ⟨by simp, 0, by simp⟩
  smul_mem' := by
    rintro c B ⟨h1, C, h2⟩
    exact ⟨fun x y => by simp [h1 x y], c * C, fun p hp => by simp [h2 p hp]⟩

/-- The form `∑ c i ‖x i‖²`. -/
noncomputable def radialForm : (ι → ℝ) →ₗ[ℝ] LinearMap.BilinForm ℝ ((∀ i, E i) × F) where
  toFun c := LinearMap.mk₂ ℝ (fun x y => ∑ i, c i * ⟪x.1 i, y.1 i⟫)
    (fun x x' y => by simp [inner_add_left, mul_add, Finset.sum_add_distrib])
    (fun a x y => by simp [inner_smul_left, Finset.mul_sum, mul_left_comm])
    (fun x y y' => by simp [inner_add_right, mul_add, Finset.sum_add_distrib])
    (fun a x y => by simp [inner_smul_right, Finset.mul_sum, mul_left_comm])
  map_add' c c' := by
    ext <;> simp [add_mul, Finset.sum_add_distrib]
  map_smul' a c := by
    ext <;> simp [mul_assoc, Finset.mul_sum]

lemma radialForm_apply (c : ι → ℝ) (x y : (∀ i, E i) × F) :
    radialForm c x y = ∑ i, c i * ⟪x.1 i, y.1 i⟫ := rfl

variable [∀ i, Nontrivial (E i)] {ρ : ι → ℝ}

lemma exists_shape_point (hρ : ∀ i, 0 < ρ i) : ∃ x : ∀ i, E i, ∀ i, ‖x i‖ = ρ i := by
  choose x hx using fun i => NormedSpace.exists_lt_norm ℝ (E i) 0
  refine ⟨fun i => (ρ i / ‖x i‖) • x i, fun i => ?_⟩
  rw [norm_smul, Real.norm_of_nonneg (div_nonneg (hρ i).le (norm_nonneg _)),
    div_mul_cancel₀ _ (hx i).ne']

/-- Every form that is constant on the shape is radial. -/
theorem constForms_radial (hρ : ∀ i, 0 < ρ i) {B : LinearMap.BilinForm ℝ ((∀ i, E i) × F)}
    (hB : B ∈ constForms ρ) : ∃ c : ι → ℝ, B = radialForm c := by
  obtain ⟨sym, C, hC⟩ := hB
  obtain ⟨p, hp⟩ := exists_shape_point (E := E) hρ
  let inj : ∀ i, E i → (∀ i, E i) × F := fun i v => (Pi.single i v, 0)
  -- `emb i` is linear
  have inj_smul : ∀ i (a : ℝ) v, inj i (a • v) = a • inj i v := fun i a v => by
    ext <;> simp [inj, Pi.single_smul]
  -- flipping block `i` of a point of the shape stays in the shape
  have flip : ∀ i (x : ∀ i, E i) (w : F), (∀ j, ‖x j‖ = ρ j) →
      B (inj i (x i)) ((x, w) - inj i (x i)) = 0 := by
    intro i x w hx
    have m1 : ((x, w) : (∀ i, E i) × F) ∈ shapeSet ρ := hx
    have m2 : ((x, w) - (2 : ℝ) • inj i (x i) : (∀ i, E i) × F) ∈ shapeSet ρ := by
      intro j
      rcases eq_or_ne j i with rfl | hj
      · have : ((x, w) - (2 : ℝ) • inj j (x j) : (∀ i, E i) × F).1 j = -x j := by
          simp [inj, two_smul]
        rw [this, norm_neg, hx]
      · have : ((x, w) - (2 : ℝ) • inj i (x i) : (∀ i, E i) × F).1 j = x j := by
          simp [inj, Pi.single_eq_of_ne hj]
        rw [this, hx]
    have h1 := hC _ m1
    have h2 := hC _ m2
    simp only [map_sub, map_smul, LinearMap.sub_apply, LinearMap.smul_apply, smul_eq_mul] at h2 ⊢
    have := sym (x, w) (inj i (x i))
    linarith
  -- cross terms with the flat part vanish
  have flat_cross : ∀ i (v : E i) (w : F), ‖v‖ = ρ i → B (inj i v) (0, w) = 0 := by
    intro i v w hv
    let x := Function.update p i v
    have hx : ∀ j, ‖x j‖ = ρ j := by
      intro j
      rcases eq_or_ne j i with rfl | hj
      · simp [x, hv]
      · simp [x, hj, hp]
    have xi : x i = v := by simp [x]
    have h1 := flip i x w hx
    have h2 := flip i x 0 hx
    rw [xi] at h1 h2
    have e : ((0, w) : (∀ i, E i) × F) = ((x, w) - inj i v) - ((x, 0) - inj i v) := by
      ext <;> simp
    rw [e, map_sub, h1, h2, sub_zero]
  -- cross terms between two spheres vanish
  have cross : ∀ i j, i ≠ j → ∀ (v : E i) (u : E j), ‖v‖ = ρ i → ‖u‖ = ρ j →
      B (inj i v) (inj j u) = 0 := by
    intro i j hij v u hv hu
    let x := Function.update (Function.update p i v) j u
    let x' := Function.update (Function.update p i v) j (-u)
    have hx : ∀ k, ‖x k‖ = ρ k := by
      intro k
      rcases eq_or_ne k j with rfl | hk
      · simp [x, hu]
      · rcases eq_or_ne k i with rfl | hk'
        · simp [x, hk, hv]
        · simp [x, hk, hk', hp]
    have hx' : ∀ k, ‖x' k‖ = ρ k := by
      intro k
      rcases eq_or_ne k j with rfl | hk
      · simp [x', hu]
      · rcases eq_or_ne k i with rfl | hk'
        · simp [x', hk, hv]
        · simp [x', hk, hk', hp]
    have h1 := flip i x 0 hx
    have h2 := flip i x' 0 hx'
    have xi : x i = v := by simp [x, hij]
    have xi' : x' i = v := by simp [x', hij]
    rw [xi] at h1
    rw [xi'] at h2
    have e : (2 : ℝ) • inj j u = ((x, 0) - inj i v) - ((x', 0) - inj i v) := by
      refine Prod.ext ?_ (by simp [inj])
      funext k
      rcases eq_or_ne k j with rfl | hk
      · simp [inj, x, x', two_smul]
      · simp [inj, x, x', hk, Pi.single_eq_of_ne hk]
    have h3 : B (inj i v) ((2 : ℝ) • inj j u) = 0 := by rw [e, map_sub, h1, h2, sub_zero]
    simpa using h3
  -- remove the normalisation of the vectors
  have scale : ∀ i (v : E i), v ≠ 0 → ∃ (a : ℝ) (v' : E i), ‖v'‖ = ρ i ∧ v = a • v' := by
    intro i v hv
    have hv' := norm_pos_iff.2 hv
    refine ⟨‖v‖ / ρ i, (ρ i / ‖v‖) • v, ?_, ?_⟩
    · rw [norm_smul, Real.norm_of_nonneg (div_nonneg (hρ i).le hv'.le), div_mul_cancel₀ _ hv'.ne']
    · rw [smul_smul, div_mul_div_cancel₀ (hρ i).ne', div_self hv'.ne', one_smul]
  have inj_zero : ∀ i, inj i (0 : E i) = 0 := fun i => by simp [inj]
  have cross' : ∀ i j, i ≠ j → ∀ (v : E i) (u : E j), B (inj i v) (inj j u) = 0 := by
    intro i j hij v u
    rcases eq_or_ne v 0 with rfl | hv
    · simp [inj_zero]
    rcases eq_or_ne u 0 with rfl | hu
    · simp [inj_zero]
    obtain ⟨a, v', hv', rfl⟩ := scale i v hv
    obtain ⟨a', u', hu', rfl⟩ := scale j u hu
    simp [inj_smul, cross i j hij v' u' hv' hu']
  have flat_cross' : ∀ i (v : E i) (w : F), B (inj i v) (0, w) = 0 := by
    intro i v w
    rcases eq_or_ne v 0 with rfl | hv
    · simp [inj_zero]
    obtain ⟨a, v', hv', rfl⟩ := scale i v hv
    simp [inj_smul, flat_cross i v' w hv']
  have decomp : ∀ (x : ∀ i, E i) (w : F), ((x, w) : (∀ i, E i) × F) = ∑ i, inj i (x i) + (0, w) := by
    intro x w
    refine Prod.ext ?_ (by simp [inj, Prod.snd_sum])
    funext k
    simp [inj, Prod.fst_sum, Finset.sum_apply, Finset.sum_pi_single]
  have bilin : ∀ (x y : ∀ i, E i) (w w' : F),
      B (x, w) (y, w') = ∑ i, B (inj i (x i)) (inj i (y i)) + B (0, w) (0, w') := by
    intro x y w w'
    rw [decomp x w, decomp y w']
    have z : ∀ i, B (0, w) (inj i (y i)) = 0 := fun i => by rw [sym, flat_cross']
    simp only [map_add, LinearMap.add_apply, map_sum, LinearMap.sum_apply, flat_cross', z,
      Finset.sum_const_zero, add_zero, zero_add]
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    exact Finset.sum_eq_single i (fun j _ hj => cross' j i hj _ _) (by simp)
  -- the flat block vanishes
  have flat0 : ∀ w : F, B (0, w) (0, w) = 0 := by
    intro w
    have h1 := hC (p, w) hp
    have h2 := hC (p, 0) hp
    rw [bilin] at h1 h2
    have h3 : B ((0, 0) : (∀ i, E i) × F) (0, 0) = 0 := by
      have : ((0, 0) : (∀ i, E i) × F) = 0 := rfl
      simp [this]
    linarith
  -- on each block the form is constant on the sphere
  let q : ∀ i, E i → ℝ := fun i v => B (inj i v) (inj i v)
  have qconst : ∀ i (v : E i), ‖v‖ = ρ i → q i v = q i (p i) := by
    intro i v hv
    let x := Function.update p i v
    have hx : ∀ j, ‖x j‖ = ρ j := by
      intro j
      rcases eq_or_ne j i with rfl | hj
      · simp [x, hv]
      · simp [x, hj, hp]
    have h1 := hC (x, 0) hx
    have h2 := hC (p, 0) hp
    rw [bilin] at h1 h2
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)] at h1 h2
    have e : ∑ j ∈ Finset.univ.erase i, B (inj j (x j)) (inj j (x j))
        = ∑ j ∈ Finset.univ.erase i, B (inj j (p j)) (inj j (p j)) :=
      Finset.sum_congr rfl fun j hj => by simp [x, Finset.ne_of_mem_erase hj]
    have xi : x i = v := by simp [x]
    rw [e, xi] at h1
    simp only [q]
    linarith
  let c : ι → ℝ := fun i => q i (p i) / ρ i ^ 2
  have qform : ∀ i (v : E i), q i v = c i * ‖v‖ ^ 2 := by
    intro i v
    rcases eq_or_ne v 0 with rfl | hv
    · simp [q, inj_zero]
    obtain ⟨a, v', hv', rfl⟩ := scale i v hv
    have h1 : q i (a • v') = a ^ 2 * q i v' := by simp [q, inj_smul]; ring
    rw [h1, qconst i v' hv', norm_smul, hv', mul_pow, Real.norm_eq_abs, sq_abs]
    have := (hρ i).ne'
    simp only [c]
    field_simp
    ring
  refine ⟨c, ?_⟩
  -- two symmetric forms with the same diagonal are equal
  have diag : ∀ z, B z z = radialForm c z z := by
    rintro ⟨x, w⟩
    rw [bilin, flat0, add_zero, radialForm_apply]
    exact Finset.sum_congr rfl fun i _ => by
      rw [real_inner_self_eq_norm_sq]; exact qform i (x i)
  refine LinearMap.ext fun x => LinearMap.ext fun y => ?_
  have h1 := diag (x + y)
  have symR : radialForm c y x = radialForm c x y := by
    simp only [radialForm_apply]
    exact Finset.sum_congr rfl fun i _ => by rw [real_inner_comm]
  simp only [map_add, LinearMap.add_apply] at h1
  have := sym x y
  linarith [diag x, diag y]

/-- **Theorem 4.** The quadratic forms that are constant on the latent form a space whose dimension is the
number of spheres. -/
theorem finrank_constForms (hρ : ∀ i, 0 < ρ i) :
    finrank ℝ (constForms (E := E) (F := F) ρ) = Fintype.card ι := by
  have hinj : Function.Injective (radialForm (E := E) (F := F)) := by
    refine (injective_iff_map_eq_zero _).2 fun c hc => funext fun i => ?_
    obtain ⟨x, hx⟩ := exists_ne (0 : E i)
    have h1 := congrArg (fun B => B ((Pi.single i x, 0) : (∀ i, E i) × F) (Pi.single i x, 0)) hc
    simp only [radialForm_apply, LinearMap.zero_apply] at h1
    rw [Finset.sum_eq_single i (fun j _ hj => by simp [Pi.single_eq_of_ne hj]) (by simp)] at h1
    simp only [Pi.single_eq_same, real_inner_self_eq_norm_sq] at h1
    exact (mul_eq_zero.1 h1).resolve_right (pow_ne_zero 2 (norm_ne_zero_iff.2 hx))
  have hrange : constForms (E := E) (F := F) ρ = LinearMap.range (radialForm (E := E) (F := F)) := by
    ext B
    refine ⟨fun hB => ?_, ?_⟩
    · obtain ⟨c, rfl⟩ := constForms_radial hρ hB
      exact ⟨c, rfl⟩
    · rintro ⟨c, rfl⟩
      refine ⟨fun x y => ?_, ∑ i, c i * ρ i ^ 2, fun p hp => ?_⟩
      · simp only [radialForm_apply]
        exact Finset.sum_congr rfl fun i _ => by rw [real_inner_comm]
      · rw [radialForm_apply]
        exact Finset.sum_congr rfl fun i _ => by rw [real_inner_self_eq_norm_sq, hp i]
  rw [hrange, LinearMap.finrank_range_of_inj hinj, finrank_fintype_fun_eq_card]

/-- Inner product of the whole latent. -/
noncomputable def ip (x y : (∀ i, E i) × F) : ℝ := ∑ i, ⟪x.1 i, y.1 i⟫ + ⟪x.2, y.2⟫

omit [DecidableEq ι] [∀ i, Nontrivial (E i)] in
/-- The form `(x, y) ↦ ⟨u, x⟩⟨u, y⟩ + ⟨v, x⟩⟨v, y⟩`: squared radius in the plane of `u` and `v`. -/
lemma exists_planeForm (u v : (∀ i, E i) × F) : ∃ B : LinearMap.BilinForm ℝ ((∀ i, E i) × F),
    ∀ x y, B x y = ip u x * ip u y + ip v x * ip v y := by
  have add : ∀ u x y : (∀ i, E i) × F, ip u (x + y) = ip u x + ip u y := fun u x y => by
    simp [ip, inner_add_right, Finset.sum_add_distrib]; ring
  have smul : ∀ (u : (∀ i, E i) × F) (a : ℝ) x, ip u (a • x) = a * ip u x := fun u a x => by
    simp [ip, inner_smul_right, Finset.mul_sum, mul_add]
  exact ⟨LinearMap.mk₂ ℝ (fun x y => ip u x * ip u y + ip v x * ip v y)
    (fun x x' y => by simp only [add]; ring) (fun a x y => by simp only [smul, smul_eq_mul]; ring)
    (fun x y y' => by simp only [add]; ring) (fun a x y => by simp only [smul, smul_eq_mul]; ring),
    fun x y => rfl⟩

/-- **Theorem 4, circles.** If every sphere has dimension at least one (`D i ≥ 2`), a plane on which the
latent has constant radius (score `0`) lies in one factor, and that factor is a circle (`D i = 2`). This is what
`shape.py` counts. The latent here has the true dimension; in a wider latent the harmonics of a circle are
perfect circles too, and are not covered. -/
theorem zero_score_plane [∀ i, FiniteDimensional ℝ (E i)] (hρ : ∀ i, 0 < ρ i)
    (hD : ∀ i, 2 ≤ finrank ℝ (E i)) {u v : (∀ i, E i) × F} (hu : ip u u = 1) (hv : ip v v = 1)
    {C : ℝ} (hC : ∀ p ∈ shapeSet ρ, ip u p ^ 2 + ip v p ^ 2 = C) :
    ∃ i, finrank ℝ (E i) = 2 ∧ (∀ j, j ≠ i → u.1 j = 0 ∧ v.1 j = 0) ∧ u.2 = 0 ∧ v.2 = 0 := by
  obtain ⟨B, hB⟩ := exists_planeForm u v
  have mem : B ∈ constForms ρ :=
    ⟨fun x y => by rw [hB, hB]; ring, C, fun p hp => by rw [hB, ← hC p hp]; ring⟩
  obtain ⟨c, hc⟩ := constForms_radial hρ mem
  have key : ∀ x, ip u x ^ 2 + ip v x ^ 2 = ∑ i, c i * ‖x.1 i‖ ^ 2 := by
    intro x
    have h1 := hB x x
    rw [hc, radialForm_apply] at h1
    simp only [real_inner_self_eq_norm_sq] at h1
    linarith
  -- the flat part of the plane vanishes
  have flat : ∀ w : F, ⟪u.2, w⟫ ^ 2 + ⟪v.2, w⟫ ^ 2 = 0 := by
    intro w
    simpa [ip] using key (0, w)
  have u2 : u.2 = 0 := by
    have h1 : ⟪u.2, u.2⟫ ^ 2 = 0 := by
      linarith [flat u.2, sq_nonneg ⟪u.2, u.2⟫, sq_nonneg ⟪v.2, u.2⟫]
    exact inner_self_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 h1)
  have v2 : v.2 = 0 := by
    have h1 : ⟪v.2, v.2⟫ ^ 2 = 0 := by
      linarith [flat v.2, sq_nonneg ⟪v.2, v.2⟫, sq_nonneg ⟪u.2, v.2⟫]
    exact inner_self_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 h1)
  -- trace on each block
  have block : ∀ j (x : E j), ⟪u.1 j, x⟫ ^ 2 + ⟪v.1 j, x⟫ ^ 2 = c j * ‖x‖ ^ 2 := by
    intro j x
    have h1 := key (Pi.single j x, 0)
    have s : ∀ w : (∀ i, E i) × F, ip w (Pi.single j x, 0) = ⟪w.1 j, x⟫ := by
      intro w
      simp only [ip, inner_zero_right, add_zero]
      rw [Finset.sum_eq_single j (fun k _ hk => by simp [Pi.single_eq_of_ne hk]) (by simp)]
      simp
    rw [s, s, Finset.sum_eq_single j (fun k _ hk => by simp [Pi.single_eq_of_ne hk]) (by simp)] at h1
    simpa using h1
  have trace : ∀ j, ‖u.1 j‖ ^ 2 + ‖v.1 j‖ ^ 2 = c j * finrank ℝ (E j) := by
    intro j
    have par : ∀ w : E j, ∑ k, ⟪w, stdOrthonormalBasis ℝ (E j) k⟫ ^ 2 = ‖w‖ ^ 2 := by
      intro w
      have := (stdOrthonormalBasis ℝ (E j)).sum_sq_norm_inner w
      simpa [real_inner_comm] using this
    rw [← par, ← par, ← Finset.sum_add_distrib]
    simp_rw [block, (stdOrthonormalBasis ℝ (E j)).orthonormal.1]
    simp [mul_comm]
  have su : ∑ j, ‖u.1 j‖ ^ 2 = 1 := by
    simpa [ip, u2, real_inner_self_eq_norm_sq] using hu
  have sv : ∑ j, ‖v.1 j‖ ^ 2 = 1 := by
    simpa [ip, v2, real_inner_self_eq_norm_sq] using hv
  have ule : ∀ j, ‖u.1 j‖ ^ 2 ≤ 1 := fun j => su ▸
    Finset.single_le_sum (f := fun j => ‖u.1 j‖ ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ j)
  have vle : ∀ j, ‖v.1 j‖ ^ 2 ≤ 1 := fun j => sv ▸
    Finset.single_le_sum (f := fun j => ‖v.1 j‖ ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ j)
  have hD' : ∀ j, (2 : ℝ) ≤ finrank ℝ (E j) := fun j => by exact_mod_cast hD j
  have c1 : ∀ j, c j ≤ 1 := by
    intro j
    by_contra hgt
    push_neg at hgt
    nlinarith [trace j, ule j, vle j, hD' j]
  -- `u` only charges blocks with `c = 1`
  have uu : ∑ j, c j * ‖u.1 j‖ ^ 2 ≥ 1 := by
    rw [← key u, hu]; nlinarith [sq_nonneg (ip v u)]
  obtain ⟨i, hi⟩ : ∃ i, u.1 i ≠ 0 := by
    by_contra hall
    push_neg at hall
    simp [hall] at su
  have zero : ∑ j, (1 - c j) * ‖u.1 j‖ ^ 2 = 0 := by
    refine le_antisymm ?_ (Finset.sum_nonneg fun j _ =>
      mul_nonneg (sub_nonneg.2 (c1 j)) (sq_nonneg _))
    simp only [sub_mul, one_mul, Finset.sum_sub_distrib, su]
    linarith
  have ci : c i = 1 := by
    have h1 := (Finset.sum_eq_zero_iff_of_nonneg fun j _ =>
      mul_nonneg (sub_nonneg.2 (c1 j)) (sq_nonneg _)).1 zero i (Finset.mem_univ i)
    have h2 := (mul_eq_zero.1 h1).resolve_right (pow_ne_zero 2 (norm_ne_zero_iff.2 hi))
    linarith
  have ti := trace i
  rw [ci, one_mul] at ti
  have hdim : (finrank ℝ (E i) : ℝ) = 2 := by linarith [hD' i, ule i, vle i]
  have ui : ‖u.1 i‖ ^ 2 = 1 := by linarith [ule i, vle i]
  have vi : ‖v.1 i‖ ^ 2 = 1 := by linarith [ule i, vle i]
  have rest : ∀ (w : ∀ j, E j), ∑ j, ‖w j‖ ^ 2 = 1 → ‖w i‖ ^ 2 = 1 → ∀ j, j ≠ i → w j = 0 := by
    intro w h1 h2 j hj
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), h2] at h1
    have h3 : ∑ k ∈ Finset.univ.erase i, ‖w k‖ ^ 2 = 0 := by linarith
    have h4 := (Finset.sum_eq_zero_iff_of_nonneg fun k _ => sq_nonneg _).1 h3 j
      (Finset.mem_erase.2 ⟨hj, Finset.mem_univ j⟩)
    exact norm_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 h4)
  exact ⟨i, by exact_mod_cast hdim, fun j hj => ⟨rest _ su ui j hj, rest _ sv vi j hj⟩, u2, v2⟩

/-- From data to geometry: a continuous function that is almost surely constant under a law charging every
neighbourhood of the shape is constant on the shape. -/
theorem const_on_shape_of_ae {X : Type*} [TopologicalSpace X] [MeasurableSpace X] {μ : Measure X}
    {S : Set X} (hS : ∀ x ∈ S, ∀ U : Set X, IsOpen U → x ∈ U → μ U ≠ 0) {q : X → ℝ}
    (hq : Continuous q) {C : ℝ} (hae : ∀ᵐ x ∂μ, q x = C) : ∀ x ∈ S, q x = C := by
  intro x hx
  by_contra hne
  refine hS x hx {y | q y ≠ C} (isOpen_ne_fun hq continuous_const) hne ?_
  simpa [ae_iff] using hae

end Count

end MixedWM
