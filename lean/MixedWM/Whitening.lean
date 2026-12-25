import MixedWM.Spectral

/-!
# Theorems 3 and 7: whitening recovers the latent up to a rotation

`μ` is the law of the true latent, `K` the noise (a Markov kernel leaving `μ` invariant).

What is assumed, not proved: `NoiseModel`, the classical spectral decomposition of the noise (spherical
harmonics, Hermite polynomials and their products form a Hilbert basis of `L²(μ)` diagonalising `K`).
Mathlib has no such result for spheres.

For Theorem 7 the pre-noise state is `φ (z, a)` for an arbitrary measurable `φ`, and the condition is that this
state has law `μ`, the law under which the code is whitened. The brief does not state this condition, and some
condition of this kind is necessary: if `φ` is constant, the loss only sees the noise around one point. It
holds for instance when `φ (·, a)` preserves `μ` for every action `a` drawn independently of `z`.

The true latent coordinates are functions `x k : Z → ℝ`; the hypothesis `hx` says that they are the linear modes.
-/

open MeasureTheory ProbabilityTheory Finset
open scoped RealInnerProductSpace

namespace MixedWM

variable {Z : Type*} [MeasurableSpace Z] {μ : Measure Z} [IsProbabilityMeasure μ]
  {K : Kernel Z Z} [IsMarkovKernel K] {ι : Type*}

/-- Spectral decomposition of the noise. -/
structure NoiseModel (μ : Measure Z) [IsProbabilityMeasure μ] (K : Kernel Z Z) (ι : Type*) where
  invariant : K.Invariant μ
  /-- the averaging operator `f ↦ (y ↦ E[f(z') | y])` on `L²` -/
  P : Lp ℝ 2 μ →L[ℝ] Lp ℝ 2 μ
  P_apply : ∀ f : Lp ℝ 2 μ, P f =ᵐ[μ] fun y => ∫ x, f x ∂(K y)
  /-- its eigenfunctions -/
  b : HilbertBasis ι ℝ (Lp ℝ 2 μ)
  l : ι → ℝ
  l_nonneg : ∀ i, 0 ≤ l i
  eig : ∀ i, P (b i) = l i • b i
  /-- index of the constants -/
  o : ι
  const : b o =ᵐ[μ] fun _ => 1

/-- A whitened code: mean `0` and covariance exactly `I`. -/
structure Whitened {n : ℕ} (h : Fin n → Lp ℝ 2 μ) : Prop where
  mean : ∀ j, ∫ z, h j z ∂μ = 0
  cov : ∀ j k, ∫ z, h j z * h k z ∂μ = if j = k then 1 else 0

lemma inner_eq_integral {X : Type*} [MeasurableSpace X] {μ : Measure X} (f g : Lp ℝ 2 μ) : ⟪f, g⟫ = ∫ z, f z * g z ∂μ := by
  rw [L2.inner_def]
  refine integral_congr_ae (.of_forall fun z => ?_)
  simp [mul_comm]

lemma Whitened.orthonormal {n : ℕ} {h : Fin n → Lp ℝ 2 μ} (w : Whitened h) : Orthonormal ℝ h := by
  classical
  rw [orthonormal_iff_ite]
  intro j k
  rw [inner_eq_integral, w.cov]

namespace NoiseModel

variable (N : NoiseModel μ K ι) {n : ℕ} {h : Fin n → Lp ℝ 2 μ}

lemma inner_const (w : Whitened h) (j : Fin n) : ⟪N.b N.o, h j⟫ = 0 := by
  rw [inner_eq_integral, ← w.mean j]
  refine integral_congr_ae ?_
  filter_upwards [N.const] with z hz
  rw [hz, one_mul]

lemma inner_P (f : Lp ℝ 2 μ) (i : ι) : ⟪N.b i, N.P f⟫ = N.l i * ⟪N.b i, f⟫ := by
  classical
  have h1 := ((N.b.hasSum_repr f).mapL N.P).mapL (innerSL ℝ (N.b i))
  simp only [N.b.repr_apply_apply, map_smul, N.eig, innerSL_apply, smul_eq_mul] at h1
  have h2 : HasSum (fun k => ⟪N.b k, f⟫ * (N.l k * ⟪N.b i, N.b k⟫))
      (⟪N.b i, f⟫ * (N.l i * ⟪N.b i, N.b i⟫)) := by
    refine hasSum_single i fun k hk => ?_
    rw [N.b.orthonormal.2 (Ne.symm hk)]
    ring
  rw [h1.unique h2, real_inner_self_eq_norm_sq, N.b.orthonormal.1 i]
  ring

lemma hasSum_inner_P : HasSum (fun i => N.l i * energy N.b h i) (∑ j, ⟪h j, N.P (h j)⟫) := by
  have := hasSum_sum (s := univ) fun (j : Fin n) _ => N.b.hasSum_inner_mul_inner (h j) (N.P (h j))
  convert this using 1
  funext i
  simp only [N.inner_P, energy, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [real_inner_comm (N.b i) (h j)]
  ring

lemma hasSum_norm_P : HasSum (fun i => N.l i ^ 2 * energy N.b h i) (∑ j, ‖N.P (h j)‖ ^ 2) := by
  have := hasSum_sum (s := univ) fun (j : Fin n) _ =>
    N.b.hasSum_inner_mul_inner (N.P (h j)) (N.P (h j))
  simp only [real_inner_self_eq_norm_sq] at this
  convert this using 1
  funext i
  simp only [energy, mul_sum]
  refine sum_congr rfl fun j _ => ?_
  rw [real_inner_comm (N.b i) (N.P (h j)), N.inner_P]
  ring

end NoiseModel

section Push

/-! Transport along a map with a known image law. -/

variable {X Y : Type*} [MeasurableSpace X] [MeasurableSpace Y] {ν : Measure X} {m : Measure Y} {π : X → Y}

lemma push_integrable (hπ : Measurable π) (h : ν.map π = m) {g : Y → ℝ} (hg : Integrable g m) :
    Integrable (fun x => g (π x)) ν := by
  subst h
  exact (integrable_map_measure hg.1 hπ.aemeasurable).1 hg

lemma push_memLp (hπ : Measurable π) (h : ν.map π = m) {g : Y → ℝ} (hg : MemLp g 2 m) :
    MemLp (fun x => g (π x)) 2 ν := by
  subst h
  exact (memLp_map_measure_iff hg.1 hπ.aemeasurable).1 hg

lemma push_integral (hπ : Measurable π) (h : ν.map π = m) {g : Y → ℝ} (hg : AEStronglyMeasurable g m) :
    ∫ x, g (π x) ∂ν = ∫ y, g y ∂m := by
  subst h
  exact (integral_map hπ.aemeasurable hg).symm

lemma push_ae (hπ : Measurable π) (h : ν.map π = m) {p : Y → Prop} (hp : ∀ᵐ y ∂m, p y) :
    ∀ᵐ x ∂ν, p (π x) := by
  subst h
  exact ae_of_ae_map hπ.aemeasurable hp

lemma integral_sq_eq {μ : Measure X} (f : Lp ℝ 2 μ) : ∫ z, f z ^ 2 ∂μ = ‖f‖ ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, inner_eq_integral]
  exact integral_congr_ae (.of_forall fun z => sq _)

lemma integrable_inner_integral [SFinite ν] {κ : Kernel X Y} [IsSFiniteKernel κ] {f : X × Y → ℝ}
    (hf : Integrable f (ν ⊗ₘ κ)) : Integrable (fun x => ∫ y, f (x, y) ∂(κ x)) ν := by
  rw [Measure.compProd] at hf
  simpa using hf.integral_compProd

end Push

section Loss

variable {A : Type*} [MeasurableSpace A] {ρ : Measure (Z × A)} [IsProbabilityMeasure ρ]
  {φ : Z × A → Z}

/-- Joint law of `((z, a), z')`: the action moves the state to `φ (z, a)`, then the noise acts. -/
noncomputable def transition (ρ : Measure (Z × A)) (K : Kernel Z Z) (hφ : Measurable φ) :
    Measure ((Z × A) × Z) := ρ ⊗ₘ (K.comap φ hφ)

lemma transition_map_snd (hK : K.Invariant μ) (hφ : Measurable φ) (hρ : ρ.map φ = μ) :
    (transition ρ K hφ).map Prod.snd = μ := by
  have h1 : (transition ρ K hφ).map Prod.snd = ρ.bind (K.comap φ hφ) := Measure.snd_compProd _ _
  rw [h1]
  conv_rhs => rw [← hK.def, ← hρ]
  ext s hs
  rw [Measure.bind_apply hs (Kernel.aemeasurable _), Measure.bind_apply hs (Kernel.aemeasurable _),
    lintegral_map (K.measurable_coe hs) hφ]
  rfl

/-- One-step loss of the code `h` with a predictor `F`. The predictor may see the true state, which only
makes the lower bound stronger. -/
noncomputable def predLoss {n : ℕ} (ρ : Measure (Z × A)) (K : Kernel Z Z) (hφ : Measurable φ)
    (h : Fin n → Lp ℝ 2 μ) (F : Fin n → Z × A → ℝ) : ℝ :=
  ∑ j, ∫ p, (F j p.1 - h j p.2) ^ 2 ∂(transition ρ K hφ)

lemma const_sub_sq {ν : Measure Z} [IsProbabilityMeasure ν] {f : Z → ℝ} (h1 : Integrable f ν)
    (h2 : Integrable (fun x => f x ^ 2) ν) (c : ℝ) :
    ∫ x, (c - f x) ^ 2 ∂ν = (c - ∫ x, f x ∂ν) ^ 2 + (∫ x, f x ^ 2 ∂ν - (∫ x, f x ∂ν) ^ 2) := by
  have e : (fun x => (c - f x) ^ 2) = fun x => c ^ 2 - 2 * c * f x + f x ^ 2 := by funext x; ring
  have i1 : Integrable (fun x => c ^ 2 - 2 * c * f x) ν := (integrable_const _).sub (h1.const_mul _)
  rw [e, integral_add i1 h2, integral_sub (integrable_const _) (h1.const_mul _), integral_const_mul]
  simp only [integral_const, measureReal_univ_eq_one, smul_eq_mul, one_mul]
  ring

/-- Exact decomposition: error of the predictor around the conditional mean, plus the irreducible part
`‖f‖² - ‖P f‖²`. -/
theorem loss_decomposition (N : NoiseModel μ K ι) (hφ : Measurable φ) (hρ : ρ.map φ = μ)
    (f : Lp ℝ 2 μ) (G : Z × A → ℝ)
    (hG : Integrable (fun p : (Z × A) × Z => (G p.1 - f p.2) ^ 2) (transition ρ K hφ)) :
    ∫ p, (G p.1 - f p.2) ^ 2 ∂(transition ρ K hφ)
      = ∫ q, (G q - N.P f (φ q)) ^ 2 ∂ρ + (‖f‖ ^ 2 - ‖N.P f‖ ^ 2) := by
  have hsnd := transition_map_snd (ρ := ρ) N.invariant hφ hρ
  have f2 : Integrable (fun z => f z ^ 2) μ := (Lp.memLp f).integrable_sq
  have Pf2 : Integrable (fun z => N.P f z ^ 2) μ := (Lp.memLp (N.P f)).integrable_sq
  have f1 : Integrable f μ := (Lp.memLp f).integrable (by norm_num)
  have j2 : Integrable (fun p : (Z × A) × Z => f p.2 ^ 2) (transition ρ K hφ) :=
    push_integrable (g := fun z => f z ^ 2) measurable_snd hsnd f2
  have j1 : Integrable (fun p : (Z × A) × Z => f p.2) (transition ρ K hφ) :=
    push_integrable measurable_snd hsnd f1
  unfold transition at j1 j2 hG hsnd ⊢
  have a2 := ((Measure.integrable_compProd_iff j2.aestronglyMeasurable).1 j2).1
  have a1 := ((Measure.integrable_compProd_iff j1.aestronglyMeasurable).1 j1).1
  have mean : ∀ᵐ x ∂ρ, ∫ y, f y ∂(K.comap φ hφ x) = N.P f (φ x) := by
    filter_upwards [push_ae hφ hρ (N.P_apply f)] with x hx
    rw [hx, Kernel.comap_apply]
  have Pφ : Integrable (fun x => N.P f (φ x) ^ 2) ρ :=
    push_integrable (g := fun z => N.P f z ^ 2) hφ hρ Pf2
  have e1 : ∫ x, ∫ y, f y ^ 2 ∂(K.comap φ hφ x) ∂ρ = ‖f‖ ^ 2 := by
    rw [← Measure.integral_compProd j2, ← integral_sq_eq]
    exact push_integral (g := fun z => f z ^ 2) measurable_snd hsnd f2.aestronglyMeasurable
  have e2 : ∫ x, N.P f (φ x) ^ 2 ∂ρ = ‖N.P f‖ ^ 2 := by
    rw [← integral_sq_eq]
    exact push_integral (g := fun z => N.P f z ^ 2) hφ hρ Pf2.aestronglyMeasurable
  have iV : Integrable (fun x => ∫ y, f y ^ 2 ∂(K.comap φ hφ x) - N.P f (φ x) ^ 2) ρ :=
    (integrable_inner_integral j2).sub Pφ
  have inner : ∀ᵐ x ∂ρ, ∫ y, (G x - f y) ^ 2 ∂(K.comap φ hφ x)
      = (G x - N.P f (φ x)) ^ 2 + (∫ y, f y ^ 2 ∂(K.comap φ hφ x) - N.P f (φ x) ^ 2) := by
    filter_upwards [a1, a2, mean] with x h1 h2 hm
    rw [const_sub_sq h1 h2, hm]
  have iG : Integrable (fun x => (G x - N.P f (φ x)) ^ 2) ρ := by
    refine ((integrable_inner_integral hG).sub iV).congr ?_
    filter_upwards [inner] with x hx
    simp only [Pi.sub_apply]
    rw [hx]
    ring
  rw [Measure.integral_compProd hG, integral_congr_ae inner, integral_add iG iV,
    integral_sub (integrable_inner_integral j2) Pφ, e1, e2]

variable {n : ℕ} {h : Fin n → Lp ℝ 2 μ} {s : Fin n ↪ ι} {α β : ℝ}

/-- The gap condition: linear modes are multiplied by at least `α`, the other non-constant ones by at most
`β`. It is derived from `κ_max < 2 κ_min` in `gap_of_threshold`. -/
structure Gap (N : NoiseModel μ K ι) (s : Fin n ↪ ι) (α β : ℝ) : Prop where
  nonconst : ∀ k, s k ≠ N.o
  lt : β < α
  nonneg : 0 ≤ β
  linear : ∀ k, α ≤ N.l (s k)
  other : ∀ i, i ≠ N.o → (∀ k, i ≠ s k) → N.l i ≤ β

/-- **Theorem 7, lower bound with its margin.** Any whitened code, any predictor, any action-dependent
`φ`: the loss exceeds the optimum by at least `(α² - β²)` times the energy on non-linear functions. -/
theorem loss_lower_bound (N : NoiseModel μ K ι) (g : Gap N s α β) (w : Whitened h)
    (hφ : Measurable φ) (hρ : ρ.map φ = μ) (F : Fin n → Z × A → ℝ)
    (hF : ∀ j, Integrable (fun p : (Z × A) × Z => (F j p.1 - h j p.2) ^ 2) (transition ρ K hφ)) :
    ∑ k, (1 - N.l (s k) ^ 2) + (α ^ 2 - β ^ 2) * (n - ∑ k, energy N.b h (s k))
      ≤ predLoss ρ K hφ h F := by
  have h1 : ∑ j, (‖h j‖ ^ 2 - ‖N.P (h j)‖ ^ 2) ≤ predLoss ρ K hφ h F :=
    sum_le_sum fun j _ => by
      rw [loss_decomposition N hφ hρ (h j) (F j) (hF j)]
      exact le_add_of_nonneg_left (integral_nonneg fun q => sq_nonneg _)
  have h2 := ky_fan N.b w.orthonormal (N.inner_const w) (l := fun i => N.l i ^ 2)
    (pow_le_pow_left₀ g.nonneg g.lt.le 2)
    (fun k => pow_le_pow_left₀ (g.nonneg.trans g.lt.le) (g.linear k) 2)
    (fun i hi hs => pow_le_pow_left₀ (N.l_nonneg i) (g.other i hi hs) 2) N.hasSum_norm_P
  rw [sum_sub_distrib] at h1 ⊢
  simp only [w.orthonormal.1, one_pow] at h1
  linarith

/-- **Theorem 7.** A whitened code whose loss reaches the optimum is the true latent up to an orthogonal
matrix, for an arbitrary non-linear predictor and arbitrary action-dependent dynamics `φ`. -/
theorem whitening_recovers_with_actions (N : NoiseModel μ K ι) (g : Gap N s α β) (w : Whitened h)
    (hφ : Measurable φ) (hρ : ρ.map φ = μ) (F : Fin n → Z × A → ℝ)
    (hF : ∀ j, Integrable (fun p : (Z × A) × Z => (F j p.1 - h j p.2) ^ 2) (transition ρ K hφ))
    (hopt : predLoss ρ K hφ h F ≤ ∑ k, (1 - N.l (s k) ^ 2)) :
    ∃ Q ∈ Matrix.orthogonalGroup (Fin n) ℝ, ∀ j, h j = ∑ k, Q j k • N.b (s k) := by
  refine code_of_energy N.b w.orthonormal ?_
  by_contra hlt
  push_neg at hlt
  have h1 := loss_lower_bound N g w hφ hρ F hF
  have h2 : 0 < α ^ 2 - β ^ 2 := sub_pos.2 (pow_lt_pow_left₀ g.lt g.nonneg two_ne_zero)
  have := mul_pos h2 (sub_pos.2 hlt)
  linarith

/-- The linear modes themselves form a whitened code. -/
lemma linear_whitened (N : NoiseModel μ K ι) (hs : ∀ k, s k ≠ N.o) :
    Whitened fun k => N.b (s k) := by
  classical
  refine ⟨fun j => ?_, fun j k => ?_⟩
  · have h1 : ⟪N.b N.o, N.b (s j)⟫ = 0 := N.b.orthonormal.2 (hs j).symm
    rw [inner_eq_integral] at h1
    rw [← h1]
    refine integral_congr_ae ?_
    filter_upwards [N.const] with z hz
    rw [hz, one_mul]
  · rw [← inner_eq_integral, orthonormal_iff_ite.1 N.b.orthonormal]
    simp [s.injective.eq_iff]

set_option maxHeartbeats 1000000 in
/-- **Theorem 7, the optimum is reached** by the linear code, with a predictor `F'` that sees only the code
and the action. `r` recovers the state from its coordinates (on spheres and lines the state is its
coordinates). -/
theorem optimum_reached_with_actions (N : NoiseModel μ K ι) (hφ : Measurable φ) (hρ : ρ.map φ = μ)
    {x : Fin n → Z → ℝ} (hx : ∀ k, N.b (s k) =ᵐ[μ] x k) {r : (Fin n → ℝ) → Z}
    (hr : ∀ z, r (fun k => x k z) = z) :
    ∃ F' : Fin n → (Fin n → ℝ) × A → ℝ,
      predLoss ρ K hφ (fun k => N.b (s k)) (fun k p => F' k (fun i => x i p.1, p.2))
        = ∑ k, (1 - N.l (s k) ^ 2) := by
  refine ⟨fun k q => N.l (s k) * x k (φ (r q.1, q.2)), sum_congr rfl fun k _ => ?_⟩
  simp only [hr, Prod.mk.eta]
  set f := N.b (s k) with hf
  have hsnd := transition_map_snd (ρ := ρ) N.invariant hφ hρ
  have hfst : (transition ρ K hφ).map Prod.fst = ρ := Measure.fst_compProd _ _
  -- the predictor is the conditional mean
  have hP : N.P f =ᵐ[μ] fun z => N.l (s k) * x k z := by
    have h1 : N.P f = N.l (s k) • f := N.eig (s k)
    rw [h1]
    filter_upwards [Lp.coeFn_smul (N.l (s k)) f, hx k] with z hz hz'
    rw [hz, Pi.smul_apply, smul_eq_mul, hz']
  have hPφ : ∀ᵐ q ∂ρ, N.P f (φ q) = N.l (s k) * x k (φ q) := push_ae hφ hρ hP
  have hPJ : ∀ᵐ p ∂(transition ρ K hφ), N.P f (φ p.1) = N.l (s k) * x k (φ p.1) :=
    push_ae measurable_fst hfst hPφ
  have e0 : ∫ p, (N.l (s k) * x k (φ p.1) - f p.2) ^ 2 ∂(transition ρ K hφ)
      = ∫ p, (N.P f (φ p.1) - f p.2) ^ 2 ∂(transition ρ K hφ) := by
    refine integral_congr_ae ?_
    filter_upwards [hPJ] with p hp
    rw [hp]
  have hfm : MemLp (fun p : (Z × A) × Z => f p.2) 2 (transition ρ K hφ) :=
    push_memLp measurable_snd hsnd (Lp.memLp f)
  have hPm : MemLp (fun p : (Z × A) × Z => N.P f (φ p.1)) 2 (transition ρ K hφ) :=
    push_memLp (g := fun q => N.P f (φ q)) measurable_fst hfst (push_memLp hφ hρ (Lp.memLp (N.P f)))
  have hG : Integrable (fun p : (Z × A) × Z => (N.P f (φ p.1) - f p.2) ^ 2) (transition ρ K hφ) :=
    (hPm.sub hfm).integrable_sq
  have hnorm : ‖f‖ = 1 := N.b.orthonormal.1 _
  have hPnorm : ‖N.P f‖ ^ 2 = N.l (s k) ^ 2 := by
    rw [hf, N.eig, norm_smul, N.b.orthonormal.1, mul_one, Real.norm_eq_abs, sq_abs]
  rw [e0, loss_decomposition N hφ hρ f (fun q => N.P f (φ q)) hG, hnorm, hPnorm]
  simp

/-- `f` in coordinates. -/
lemma coeFn_code (N : NoiseModel μ K ι) {x : Fin n → Z → ℝ} (hx : ∀ k, N.b (s k) =ᵐ[μ] x k)
    (q : Fin n → ℝ) (t : Finset (Fin n)) :
    (∑ k ∈ t, q k • N.b (s k) : Lp ℝ 2 μ) =ᵐ[μ] fun z => ∑ k ∈ t, q k * x k z := by
  classical
  induction t using Finset.induction_on with
  | empty =>
    simp only [sum_empty]
    exact Lp.coeFn_zero ℝ 2 μ
  | insert k t hk ih =>
    rw [sum_insert hk]
    filter_upwards [Lp.coeFn_add (q k • N.b (s k)) (∑ k ∈ t, q k • N.b (s k)),
      Lp.coeFn_smul (q k) (N.b (s k)), hx k, ih] with z h1 h2 h3 h4
    rw [h1, Pi.add_apply, h2, Pi.smul_apply, h3, h4, sum_insert hk, smul_eq_mul]

/-- **Theorem 7 in latent coordinates**: at the optimum `h(z) = Q x(z)` almost surely, `Q` orthogonal. -/
theorem theorem7 (N : NoiseModel μ K ι) (g : Gap N s α β) (w : Whitened h)
    {x : Fin n → Z → ℝ} (hx : ∀ k, N.b (s k) =ᵐ[μ] x k)
    (hφ : Measurable φ) (hρ : ρ.map φ = μ) (F : Fin n → Z × A → ℝ)
    (hF : ∀ j, Integrable (fun p : (Z × A) × Z => (F j p.1 - h j p.2) ^ 2) (transition ρ K hφ))
    (hopt : predLoss ρ K hφ h F ≤ ∑ k, (1 - N.l (s k) ^ 2)) :
    ∃ Q ∈ Matrix.orthogonalGroup (Fin n) ℝ, ∀ j, h j =ᵐ[μ] fun z => ∑ k, Q j k * x k z := by
  obtain ⟨Q, hQ, e⟩ := whitening_recovers_with_actions N g w hφ hρ F hF hopt
  refine ⟨Q, hQ, fun j => ?_⟩
  rw [e j]
  exact coeFn_code N hx (Q j) univ

end Loss

section NoPredictor

variable {n : ℕ} {h : Fin n → Lp ℝ 2 μ} {s : Fin n ↪ ι} {α β : ℝ}

/-- Loss of Theorem 3: `E‖h(z') - h(z)‖²` with `z ~ μ` and `z'` one noise step later. -/
noncomputable def alignLoss (K : Kernel Z Z) (h : Fin n → Lp ℝ 2 μ) : ℝ :=
  ∑ j, ∫ p : Z × Z, (h j p.2 - h j p.1) ^ 2 ∂(μ ⊗ₘ K)

lemma align_one (N : NoiseModel μ K ι) (f : Lp ℝ 2 μ) :
    ∫ p : Z × Z, (f p.2 - f p.1) ^ 2 ∂(μ ⊗ₘ K) = 2 * ‖f‖ ^ 2 - 2 * ⟪f, N.P f⟫ := by
  have hfst : (μ ⊗ₘ K).map Prod.fst = μ := Measure.fst_compProd _ _
  have hsnd : (μ ⊗ₘ K).map Prod.snd = μ := by
    have h1 : (μ ⊗ₘ K).map Prod.snd = μ.bind K := Measure.snd_compProd _ _
    rw [h1, N.invariant.def]
  have hf := Lp.memLp f
  have f2 : AEStronglyMeasurable (fun z => f z ^ 2) μ := hf.integrable_sq.aestronglyMeasurable
  have m1 : MemLp (fun p : Z × Z => f p.1) 2 (μ ⊗ₘ K) := push_memLp measurable_fst hfst hf
  have m2 : MemLp (fun p : Z × Z => f p.2) 2 (μ ⊗ₘ K) := push_memLp measurable_snd hsnd hf
  have e1 : ∫ p : Z × Z, f p.1 ^ 2 ∂(μ ⊗ₘ K) = ‖f‖ ^ 2 :=
    (push_integral (g := fun z => f z ^ 2) measurable_fst hfst f2).trans (integral_sq_eq f)
  have e2 : ∫ p : Z × Z, f p.2 ^ 2 ∂(μ ⊗ₘ K) = ‖f‖ ^ 2 :=
    (push_integral (g := fun z => f z ^ 2) measurable_snd hsnd f2).trans (integral_sq_eq f)
  have ic : Integrable (fun p : Z × Z => f p.1 * f p.2) (μ ⊗ₘ K) := m1.integrable_mul m2
  have e3 : ∫ p : Z × Z, f p.1 * f p.2 ∂(μ ⊗ₘ K) = ⟪f, N.P f⟫ := by
    rw [Measure.integral_compProd ic, inner_eq_integral]
    refine integral_congr_ae ?_
    filter_upwards [N.P_apply f] with z hz
    rw [integral_const_mul, hz]
  have e : (fun p : Z × Z => (f p.2 - f p.1) ^ 2)
      = fun p => (f p.2 ^ 2 + f p.1 ^ 2) - 2 * (f p.1 * f p.2) := by funext p; ring
  have i12 : Integrable (fun p : Z × Z => f p.2 ^ 2 + f p.1 ^ 2) (μ ⊗ₘ K) :=
    m2.integrable_sq.add m1.integrable_sq
  rw [e, integral_sub i12 (ic.const_mul 2),
    integral_add m2.integrable_sq m1.integrable_sq, integral_const_mul, e1, e2, e3]
  ring

lemma alignLoss_eq (N : NoiseModel μ K ι) (w : Whitened h) :
    alignLoss K h = 2 * (n : ℝ) - 2 * ∑ j, ⟪h j, N.P (h j)⟫ := by
  unfold alignLoss
  simp_rw [align_one N, w.orthonormal.1, sum_sub_distrib, ← mul_sum]
  simp [mul_comm]

/-- **Theorem 3.** Among whitened codes, without action or predictor: (1) the loss is at least
`∑ 2 (1 - l_k)`; (2) the true coordinates reach it; (3) any code reaching it is `Q x(z)` almost surely, with
`Q` orthogonal. -/
theorem theorem3 (N : NoiseModel μ K ι) (g : Gap N s α β) {x : Fin n → Z → ℝ}
    (hx : ∀ k, N.b (s k) =ᵐ[μ] x k) :
    (∀ h : Fin n → Lp ℝ 2 μ, Whitened h → ∑ k, 2 * (1 - N.l (s k)) ≤ alignLoss K h) ∧
    (Whitened (fun k => N.b (s k)) ∧ alignLoss K (fun k => N.b (s k)) = ∑ k, 2 * (1 - N.l (s k))) ∧
    ∀ h : Fin n → Lp ℝ 2 μ, Whitened h → alignLoss K h ≤ ∑ k, 2 * (1 - N.l (s k)) →
      ∃ Q ∈ Matrix.orthogonalGroup (Fin n) ℝ, ∀ j, h j =ᵐ[μ] fun z => ∑ k, Q j k * x k z := by
  have tot : ∑ k, 2 * (1 - N.l (s k)) = 2 * (n : ℝ) - 2 * ∑ k, N.l (s k) := by
    rw [← mul_sum, sum_sub_distrib]
    simp
    ring
  refine ⟨fun h w => ?_, ⟨linear_whitened N g.nonconst, ?_⟩, fun h w hopt => ?_⟩
  · have h1 := ky_fan N.b w.orthonormal (N.inner_const w) g.lt.le g.linear g.other N.hasSum_inner_P
    have h2 : ∑ k, energy N.b h (s k) ≤ n := by
      have := sum_le_hasSum (univ.map s) (fun i _ => energy_nonneg N.b h i)
        (hasSum_energy N.b w.orthonormal)
      rwa [sum_map] at this
    rw [alignLoss_eq N w, tot]
    nlinarith [mul_nonneg (sub_nonneg.2 g.lt.le) (sub_nonneg.2 h2)]
  · rw [alignLoss_eq N (linear_whitened N g.nonconst), tot]
    congr 2
    refine sum_congr rfl fun k _ => ?_
    rw [N.inner_P, real_inner_self_eq_norm_sq, N.b.orthonormal.1]
    ring
  · rw [alignLoss_eq N w, tot] at hopt
    obtain ⟨Q, hQ, e⟩ := ky_fan_rigid N.b w.orthonormal (N.inner_const w) g.lt g.linear g.other
      N.hasSum_inner_P (by linarith)
    refine ⟨Q, hQ, fun j => ?_⟩
    rw [e j]
    exact coeFn_code N hx (Q j) univ

end NoPredictor

section Threshold

variable {Φ : Type*} [Fintype Φ] {n : ℕ}

/-- **The threshold.** Modes are indexed by their degree in every factor; factor `f` is mixed at speed
`κ f`; the noise acts for a time `τ`. If `κ_max < 2 κ_min` then the gap condition holds. -/
theorem gap_of_threshold (N : NoiseModel μ K ι) (s : Fin n ↪ ι) (deg : ι → Φ → ℕ) {κ : Φ → ℝ}
    {r : Φ → ℕ → ℝ} (hr : ∀ f, IsFactorRate (r f)) {τ κmin κmax : ℝ} (hτ : 0 < τ) (h0 : 0 ≤ κmin)
    (hmin : ∀ f, κmin ≤ κ f) (hmax : ∀ f, κ f ≤ κmax) (hthr : κmax < 2 * κmin)
    (hl : ∀ i, N.l i = Real.exp (-(τ * totalRate κ r (deg i))))
    (hconst : ∀ i, ∑ f, deg i f = 0 ↔ i = N.o)
    (hlin : ∀ i, ∑ f, deg i f = 1 ↔ ∃ k, i = s k) :
    Gap N s (Real.exp (-(τ * κmax))) (Real.exp (-(τ * (2 * κmin)))) := by
  classical
  refine ⟨fun k hk => ?_, ?_, (Real.exp_pos _).le, fun k => ?_, fun i hi hs => ?_⟩
  · have h1 := (hlin (s k)).2 ⟨k, rfl⟩
    have h2 := (hconst (s k)).2 hk
    omega
  · exact Real.exp_lt_exp.2 (neg_lt_neg (mul_lt_mul_of_pos_left hthr hτ))
  · obtain ⟨f, hf⟩ := totalRate_single (κ := κ) hr ((hlin (s k)).2 ⟨k, rfl⟩)
    rw [hl, hf]
    exact Real.exp_le_exp.2 (neg_le_neg (mul_le_mul_of_nonneg_left (hmax f) hτ.le))
  · have h2 : 2 ≤ ∑ f, deg i f := by
      have n0 : ∑ f, deg i f ≠ 0 := fun h => hi ((hconst i).1 h)
      have n1 : ∑ f, deg i f ≠ 1 := fun h => by
        obtain ⟨k, hk⟩ := (hlin i).1 h
        exact hs k hk
      omega
    rw [hl]
    exact Real.exp_le_exp.2 (neg_le_neg
      (mul_le_mul_of_nonneg_left (two_mul_le_totalRate hr h0 hmin h2) hτ.le))

end Threshold

end MixedWM
