import Mathlib

/-!
# Whitening selects the slowest modes

A whitened code is an orthonormal family of `L²(μ)` orthogonal to the constants. If the `n` "linear"
modes have multipliers `≥ α` and every other non-constant mode has multiplier `≤ β < α`, the code that
maximises the spectral objective is the family of linear modes up to an orthogonal matrix. The bound is
quantitative: what is lost is at least `(α - β)` times the energy put on the other modes.
-/

open Finset
open scoped RealInnerProductSpace

namespace MixedWM

variable {H ι : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H] {n : ℕ}
  (b : HilbertBasis ι ℝ H) (h : Fin n → H)

/-- Energy of the code `h` on the mode `b i`. -/
noncomputable def energy (i : ι) : ℝ := ∑ j, ⟪b i, h j⟫ ^ 2

lemma energy_nonneg (i : ι) : 0 ≤ energy b h i := sum_nonneg fun _ _ => sq_nonneg _

variable {h}

lemma energy_le_one (ho : Orthonormal ℝ h) (i : ι) : energy b h i ≤ 1 := by
  have := ho.sum_inner_products_le (b i) (s := univ)
  rw [b.orthonormal.1 i, one_pow] at this
  refine le_trans (le_of_eq (sum_congr rfl fun j _ => ?_)) this
  rw [real_inner_comm, Real.norm_eq_abs, sq_abs]

lemma hasSum_energy (ho : Orthonormal ℝ h) : HasSum (energy b h) n := by
  have : ∀ j ∈ (univ : Finset (Fin n)), HasSum (fun i => ⟪b i, h j⟫ ^ 2) (1 : ℝ) := by
    intro j _
    have := b.hasSum_inner_mul_inner (h j) (h j)
    rw [real_inner_self_eq_norm_sq, ho.1 j, one_pow] at this
    convert this using 1
    funext i
    rw [real_inner_comm (b i) (h j)]
    ring
  simpa [energy] using hasSum_sum this

section KyFan

variable {s : Fin n ↪ ι} {o : ι} {l : ι → ℝ} {α β v : ℝ}

/-- Quantitative Ky Fan inequality with a gap. -/
theorem ky_fan (ho : Orthonormal ℝ h) (hc : ∀ j, ⟪b o, h j⟫ = 0) (hβα : β ≤ α)
    (hα : ∀ k, α ≤ l (s k)) (hβ : ∀ i, i ≠ o → (∀ k, i ≠ s k) → l i ≤ β)
    (hv : HasSum (fun i => l i * energy b h i) v) :
    v ≤ ∑ k, l (s k) - (α - β) * (n - ∑ k, energy b h (s k)) := by
  classical
  let S := univ.map s
  let c : ι → ℝ := fun i => (l i - β) * energy b h i
  have h1 : HasSum (fun i => if i ∈ S then c i else 0) (∑ i ∈ S, if i ∈ S then c i else 0) :=
    hasSum_sum_of_ne_finset_zero fun i hi => if_neg hi
  have h2 := ((hasSum_energy b ho).mul_left β).add h1
  have hle : v ≤ β * n + ∑ i ∈ S, if i ∈ S then c i else 0 := by
    refine hasSum_le (fun i => ?_) hv h2
    by_cases hi : i ∈ S
    · simp only [hi, if_true, c]
      linarith
    · simp only [hi, if_false, add_zero]
      rcases eq_or_ne i o with rfl | hio
      · have : energy b h i = 0 := by simp [energy, hc]
        simp [this]
      · refine mul_le_mul_of_nonneg_right (hβ i hio fun k hk => hi ?_) (energy_nonneg b h i)
        rw [hk]
        exact mem_map_of_mem s (mem_univ k)
  have h3 : ∑ i ∈ S, (if i ∈ S then c i else 0) = ∑ k, c (s k) := by
    rw [sum_congr rfl fun i hi => if_pos hi, sum_map]
  rw [h3] at hle
  have h4 : ∑ k, c (s k) ≤ ∑ k, ((l (s k) - β) - (α - β) * (1 - energy b h (s k))) := by
    refine sum_le_sum fun k _ => ?_
    have a1 := hα k
    have a2 := energy_le_one b ho (s k)
    simp only [c]
    nlinarith [mul_nonneg (sub_nonneg.2 a1) (sub_nonneg.2 a2)]
  have h5 : ∑ k, ((l (s k) - β) - (α - β) * (1 - energy b h (s k)))
      = ∑ k, l (s k) - n * β - (α - β) * (n - ∑ k, energy b h (s k)) := by
    rw [sum_sub_distrib, sum_sub_distrib, ← mul_sum, sum_sub_distrib]
    simp
  linarith

/-- If all the energy sits on the modes `s`, the code is an orthogonal matrix times these modes. -/
theorem code_of_energy (ho : Orthonormal ℝ h) (hE : (n : ℝ) ≤ ∑ k, energy b h (s k)) :
    ∃ Q ∈ Matrix.orthogonalGroup (Fin n) ℝ, ∀ j, h j = ∑ k, Q j k • b (s k) := by
  classical
  let S := univ.map s
  have zero : ∀ i, i ∉ S → ∀ j, ⟪b i, h j⟫ = 0 := by
    intro i hi j
    have h1 := sum_le_hasSum (insert i S) (fun i _ => energy_nonneg b h i) (hasSum_energy b ho)
    rw [sum_insert hi, sum_map] at h1
    have h2 : energy b h i ≤ 0 := by linarith
    have h3 : ⟪b i, h j⟫ ^ 2 ≤ energy b h i :=
      single_le_sum (f := fun j => ⟪b i, h j⟫ ^ 2) (fun _ _ => sq_nonneg _) (mem_univ j)
    exact pow_eq_zero_iff two_ne_zero |>.1 (le_antisymm (h3.trans h2) (sq_nonneg _))
  have expand : ∀ j, h j = ∑ k, ⟪b (s k), h j⟫ • b (s k) := by
    intro j
    have h1 := b.hasSum_repr (h j)
    simp only [b.repr_apply_apply] at h1
    have h2 : HasSum (fun i => ⟪b i, h j⟫ • b i) (∑ i ∈ S, ⟪b i, h j⟫ • b i) :=
      hasSum_sum_of_ne_finset_zero fun i hi => by rw [zero i hi j, zero_smul]
    have := h1.unique h2
    rwa [sum_map] at this
  refine ⟨Matrix.of fun j k => ⟪b (s k), h j⟫, ?_, fun j => expand j⟩
  rw [Matrix.mem_orthogonalGroup_iff]
  ext j j'
  have h1 : ⟪h j, h j'⟫ = ∑ k, ⟪b (s k), h j⟫ * ⟪b (s k), h j'⟫ := by
    conv_lhs => rw [expand j]
    simp [sum_inner, inner_smul_left]
  have h2 : ⟪h j, h j'⟫ = if j = j' then 1 else 0 := by
    split_ifs with e
    · rw [← e, real_inner_self_eq_norm_sq, ho.1 j, one_pow]
    · exact ho.2 e
  simp only [Matrix.mul_apply, Matrix.star_apply, Matrix.of_apply, star_trivial, Matrix.one_apply]
  rw [← h1, h2]

/-- **Rigidity.** Reaching the optimum forces the code to be the linear modes up to an orthogonal
matrix. -/
theorem ky_fan_rigid (ho : Orthonormal ℝ h) (hc : ∀ j, ⟪b o, h j⟫ = 0) (hβα : β < α)
    (hα : ∀ k, α ≤ l (s k)) (hβ : ∀ i, i ≠ o → (∀ k, i ≠ s k) → l i ≤ β)
    (hv : HasSum (fun i => l i * energy b h i) v) (hopt : ∑ k, l (s k) ≤ v) :
    ∃ Q ∈ Matrix.orthogonalGroup (Fin n) ℝ, ∀ j, h j = ∑ k, Q j k • b (s k) := by
  have k1 := ky_fan b ho hc hβα.le hα hβ hv
  refine code_of_energy b ho ?_
  by_contra hlt
  push_neg at hlt
  have := mul_pos (sub_pos.2 hβα) (sub_pos.2 hlt)
  linarith

end KyFan

/-! ## The rates of a product of spheres and lines -/

/-- Decay rates of the degree-`k` functions of one factor, in units of the rate of its coordinates. -/
structure IsFactorRate (r : ℕ → ℝ) : Prop where
  zero : r 0 = 0
  one : r 1 = 1
  two_le : ∀ k, 2 ≤ k → 2 ≤ r k

/-- Spherical harmonics of `S^(D-1)`: Laplace eigenvalues `k (k + D - 2)`, normalised at `k = 1`. -/
theorem sphere_isFactorRate {D : ℕ} (hD : 2 ≤ D) :
    IsFactorRate fun k => (k : ℝ) * (k + D - 2) / (D - 1) := by
  have h : (2 : ℝ) ≤ D := by exact_mod_cast hD
  refine ⟨by simp, ?_, fun k hk => ?_⟩
  · push_cast
    rw [div_eq_one_iff_eq (by linarith)]
    ring
  · have hk : (2 : ℝ) ≤ k := by exact_mod_cast hk
    rw [le_div_iff₀ (by linarith)]
    nlinarith

/-- Hermite polynomials on a Gaussian line: rate `k`. -/
theorem line_isFactorRate : IsFactorRate fun k => (k : ℝ) :=
  ⟨by simp, by simp, fun k hk => by exact_mod_cast hk⟩

variable {Φ : Type*} [Fintype Φ]

/-- Rate of a product function of multi-degree `deg`; factor `f` is mixed at speed `κ f`. -/
def totalRate (κ : Φ → ℝ) (r : Φ → ℕ → ℝ) (deg : Φ → ℕ) : ℝ := ∑ f, κ f * r f (deg f)

theorem two_mul_le_totalRate {κ : Φ → ℝ} {r : Φ → ℕ → ℝ} {deg : Φ → ℕ} {κmin : ℝ}
    (hr : ∀ f, IsFactorRate (r f)) (h0 : 0 ≤ κmin) (hκ : ∀ f, κmin ≤ κ f) (hd : 2 ≤ ∑ f, deg f) :
    2 * κmin ≤ totalRate κ r deg := by
  have nonneg : ∀ f k, 0 ≤ r f k := fun f k => by
    rcases k with _ | _ | k
    · exact (hr f).zero.ge
    · rw [zero_add, (hr f).one]; norm_num
    · exact le_trans (by norm_num) ((hr f).two_le _ (by omega))
  have tn : ∀ f, 0 ≤ κ f * r f (deg f) := fun f => mul_nonneg (h0.trans (hκ f)) (nonneg _ _)
  by_cases hbig : ∃ f, 2 ≤ deg f
  · obtain ⟨f, hf⟩ := hbig
    calc 2 * κmin ≤ κ f * r f (deg f) := by nlinarith [(hr f).two_le _ hf, hκ f]
      _ ≤ _ := single_le_sum (f := fun f => κ f * r f (deg f)) (fun f _ => tn f) (mem_univ f)
  · push_neg at hbig
    have hd' : (2 : ℝ) ≤ ∑ f, (deg f : ℝ) := by exact_mod_cast hd
    calc 2 * κmin ≤ (∑ f, (deg f : ℝ)) * κmin := mul_le_mul_of_nonneg_right hd' h0
      _ = ∑ f, (deg f : ℝ) * κmin := sum_mul _ _ _
      _ ≤ _ := sum_le_sum fun f _ => ?_
    have := hbig f
    interval_cases hdf : deg f
    · simp [(hr f).zero]
    · simpa [(hr f).one] using hκ f

theorem totalRate_single [DecidableEq Φ] {κ : Φ → ℝ} {r : Φ → ℕ → ℝ} (hr : ∀ f, IsFactorRate (r f))
    {deg : Φ → ℕ} (hd : ∑ f, deg f = 1) : ∃ f, totalRate κ r deg = κ f := by
  obtain ⟨f, hf⟩ : ∃ f, deg f ≠ 0 := by
    by_contra hall
    push_neg at hall
    simp [hall] at hd
  have hs := sum_erase_add univ deg (mem_univ f)
  have h1 : deg f = 1 := by omega
  have h2 : ∑ g ∈ univ.erase f, deg g = 0 := by omega
  refine ⟨f, ?_⟩
  unfold totalRate
  rw [sum_eq_single f, h1, (hr f).one, mul_one]
  · intro g _ hg
    rw [sum_eq_zero_iff.1 h2 g (mem_erase.2 ⟨hg, mem_univ g⟩), (hr g).zero, mul_zero]
  · exact fun hf => absurd (mem_univ f) hf

/-- Beyond the threshold the linear code is no longer optimal: replacing a linear mode by any slower
non-linear mode gives another whitened code with a strictly larger objective. Here for the objective of
Theorem 3 (no predictor). -/
theorem beyond_threshold {s : Fin n ↪ ι} {q : ι} {l : ι → ℝ} (hq : ∀ k, q ≠ s k) {k₀ : Fin n}
    (hl : l (s k₀) < l q) :
    let h' : Fin n → H := fun k => b (Function.update s k₀ q k)
    Orthonormal ℝ h' ∧ ∑ k, l (s k) < ∑ k, l (Function.update s k₀ q k) := by
  classical
  refine ⟨b.orthonormal.comp _ ?_, ?_⟩
  · intro x y hxy
    by_cases hx : x = k₀ <;> by_cases hy : y = k₀
    · rw [hx, hy]
    · subst hx
      rw [Function.update_self, Function.update_of_ne hy] at hxy
      exact absurd hxy (hq y)
    · subst hy
      rw [Function.update_self, Function.update_of_ne hx] at hxy
      exact absurd hxy.symm (hq x)
    · rw [Function.update_of_ne hx, Function.update_of_ne hy] at hxy
      exact s.injective hxy
  · refine sum_lt_sum (fun k _ => ?_) ⟨k₀, mem_univ _, by simpa using hl⟩
    by_cases hk : k = k₀
    · subst hk; simpa using hl.le
    · rw [Function.update_of_ne hk]

end MixedWM
