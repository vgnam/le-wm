import Mathlib

/-!
# The price of a Gaussian target: the numbers

`mu D` is the mean norm of a standard Gaussian vector of `ℝ^D` (proved in `Gaussian.lean`) and
`cost D = D - mu D ^ 2` is the price of one sphere `S^(D-1)` in Theorem 2.
-/

open Real Filter Topology

namespace MixedWM

noncomputable def mu (D : ℕ) : ℝ := √2 * Gamma (((D : ℝ) + 1) / 2) / Gamma ((D : ℝ) / 2)

noncomputable def cost (D : ℕ) : ℝ := D - mu D ^ 2

lemma mu_pos {D : ℕ} (hD : 0 < D) : 0 < mu D := by
  have h : (0 : ℝ) < D := by exact_mod_cast hD
  have h1 := Gamma_pos_of_pos (show (0 : ℝ) < ((D : ℝ) + 1) / 2 by positivity)
  have h2 := Gamma_pos_of_pos (show (0 : ℝ) < (D : ℝ) / 2 by positivity)
  unfold mu
  positivity

lemma mu_mul_succ {D : ℕ} (hD : 0 < D) : mu D * mu (D + 1) = D := by
  have h : (0 : ℝ) < D := by exact_mod_cast hD
  have h1 := (Gamma_pos_of_pos (show (0 : ℝ) < ((D : ℝ) + 1) / 2 by positivity)).ne'
  have h2 := (Gamma_pos_of_pos (show (0 : ℝ) < (D : ℝ) / 2 by positivity)).ne'
  have h3 : Gamma (((D : ℝ) + 1 + 1) / 2) = (D : ℝ) / 2 * Gamma ((D : ℝ) / 2) := by
    rw [← Gamma_add_one (by positivity)]
    congr 1
    ring
  have h4 : √2 * √2 = (2 : ℝ) := mul_self_sqrt (by norm_num)
  unfold mu
  push_cast
  rw [h3]
  field_simp
  linear_combination ((D : ℝ) * Gamma (((D : ℝ) + 1) / 2) * Gamma ((D : ℝ) / 2)) * h4

lemma mu_sq_le (D : ℕ) : mu D ^ 2 ≤ D := by
  rcases Nat.eq_zero_or_pos D with rfl | hD
  · simp [mu]
  have h : (0 : ℝ) < D := by exact_mod_cast hD
  have g := Gamma_pos_of_pos (show (0 : ℝ) < (D : ℝ) / 2 by positivity)
  have g' := Gamma_pos_of_pos (show (0 : ℝ) < ((D : ℝ) + 1) / 2 by positivity)
  have key := Gamma_mul_add_mul_le_rpow_Gamma_mul_rpow_Gamma (s := (D : ℝ) / 2)
    (t := (D : ℝ) / 2 + 1) (a := 1 / 2) (b := 1 / 2) (by positivity) (by positivity)
    (by norm_num) (by norm_num) (by norm_num)
  rw [Gamma_add_one (by positivity),
    show 1 / 2 * ((D : ℝ) / 2) + 1 / 2 * ((D : ℝ) / 2 + 1) = ((D : ℝ) + 1) / 2 by ring,
    ← mul_rpow g.le (by positivity), ← sqrt_eq_rpow] at key
  have hs := pow_le_pow_left₀ g'.le key 2
  rw [sq_sqrt (by positivity)] at hs
  unfold mu
  rw [div_pow, mul_pow, sq_sqrt (by norm_num : (0 : ℝ) ≤ 2), div_le_iff₀ (by positivity)]
  nlinarith

lemma mu_sq_mul_succ {D : ℕ} (hD : 0 < D) : mu D ^ 2 * mu (D + 1) ^ 2 = (D : ℝ) ^ 2 := by
  rw [← mul_pow, mu_mul_succ hD]

/-- `μ_D² ≥ D²/(D+1)`. -/
lemma le_mu_sq {D : ℕ} (hD : 0 < D) : (D : ℝ) ^ 2 / (D + 1) ≤ mu D ^ 2 := by
  have h := mu_sq_mul_succ hD
  have h1 := mu_sq_le (D + 1)
  push_cast at h1
  rw [div_le_iff₀ (by positivity), ← h]
  exact mul_le_mul_of_nonneg_left h1 (sq_nonneg _)

lemma mu_sq_step {n : ℕ} (hn : 0 < n) :
    ((n : ℝ) - 1 / 2) * mu (n + 2) ^ 2 ≤ mu n ^ 2 * (n + 3 / 2) := by
  have a := mu_sq_mul_succ hn
  have b := mu_sq_mul_succ (Nat.succ_pos n)
  have p := pow_pos (mu_pos (Nat.succ_pos n)) 2
  have h : (0 : ℝ) < n := by exact_mod_cast hn
  simp only [Nat.succ_eq_add_one] at b p
  push_cast at b
  have hle : ((n : ℝ) - 1 / 2) * ((n : ℝ) + 1) ^ 2 ≤ (n : ℝ) ^ 2 * (n + 3 / 2) := by nlinarith
  refine le_of_mul_le_mul_right ?_ p
  calc ((n : ℝ) - 1 / 2) * mu (n + 2) ^ 2 * mu (n + 1) ^ 2
      = ((n : ℝ) - 1 / 2) * ((n : ℝ) + 1) ^ 2 := by rw [← b]; ring
    _ ≤ (n : ℝ) ^ 2 * (n + 3 / 2) := hle
    _ = mu n ^ 2 * (n + 3 / 2) * mu (n + 1) ^ 2 := by rw [← a]; ring

lemma mu_sq_iterate {D : ℕ} (hD : 0 < D) (k : ℕ) :
    ((D : ℝ) - 1 / 2) * mu (D + 2 * k) ^ 2 ≤ mu D ^ 2 * (D + 2 * k - 1 / 2) := by
  have hD' : (1 : ℝ) ≤ D := by exact_mod_cast hD
  induction k with
  | zero => simp [mul_comm]
  | succ k ih =>
    have s := mu_sq_step (n := D + 2 * k) (by omega)
    push_cast at s ⊢
    rw [show D + 2 * (k + 1) = D + 2 * k + 2 by ring]
    have hk : (0 : ℝ) ≤ k := by positivity
    have c : (0 : ℝ) < D + 2 * k - 1 / 2 := by linarith
    refine le_of_mul_le_mul_left ?_ c
    calc ((D : ℝ) + 2 * k - 1 / 2) * (((D : ℝ) - 1 / 2) * mu (D + 2 * k + 2) ^ 2)
        = ((D : ℝ) - 1 / 2) * (((D : ℝ) + 2 * k - 1 / 2) * mu (D + 2 * k + 2) ^ 2) := by ring
      _ ≤ ((D : ℝ) - 1 / 2) * (mu (D + 2 * k) ^ 2 * (D + 2 * k + 3 / 2)) :=
          mul_le_mul_of_nonneg_left s (by linarith)
      _ = (((D : ℝ) - 1 / 2) * mu (D + 2 * k) ^ 2) * (D + 2 * k + 3 / 2) := by ring
      _ ≤ (mu D ^ 2 * (D + 2 * k - 1 / 2)) * (D + 2 * k + 3 / 2) :=
          mul_le_mul_of_nonneg_right ih (by linarith)
      _ = _ := by ring

/-- `μ_D² ≥ D - 1/2`. -/
lemma sub_half_le_mu_sq {D : ℕ} (hD : 0 < D) : (D : ℝ) - 1 / 2 ≤ mu D ^ 2 := by
  have hD' : (1 : ℝ) ≤ D := by exact_mod_cast hD
  have bound : ∀ k : ℕ, ((D : ℝ) - 1 / 2) * (1 - 1 / ((D : ℝ) + 2 * k)) ≤ mu D ^ 2 := by
    intro k
    have hk : (0 : ℝ) ≤ k := by positivity
    have i := mu_sq_iterate hD k
    have l := le_mu_sq (D := D + 2 * k) (by omega)
    push_cast at l
    set x : ℝ := (D : ℝ) + 2 * k with hx
    have x1 : 1 ≤ x := by linarith
    have e : (1 - 1 / x) * (x - 1 / 2) ≤ x ^ 2 / (x + 1) := by
      rw [le_div_iff₀ (by linarith), one_sub_div (by linarith), div_mul_eq_mul_div,
        div_mul_eq_mul_div, div_le_iff₀ (by linarith)]
      nlinarith [sq_nonneg (x - 1), mul_nonneg (sub_nonneg.2 x1) (sub_nonneg.2 x1)]
    refine le_of_mul_le_mul_right ?_ (show (0 : ℝ) < x - 1 / 2 by linarith)
    calc ((D : ℝ) - 1 / 2) * (1 - 1 / x) * (x - 1 / 2)
        = ((D : ℝ) - 1 / 2) * ((1 - 1 / x) * (x - 1 / 2)) := by ring
      _ ≤ ((D : ℝ) - 1 / 2) * mu (D + 2 * k) ^ 2 :=
          mul_le_mul_of_nonneg_left (e.trans l) (by linarith)
      _ ≤ _ := i
  have t0 : Tendsto (fun k : ℕ => (D : ℝ) + 2 * (k : ℝ)) atTop atTop :=
    tendsto_atTop_add_const_left _ _
      (tendsto_natCast_atTop_atTop.const_mul_atTop (by norm_num : (0 : ℝ) < 2))
  have t : Tendsto (fun k : ℕ => ((D : ℝ) - 1 / 2) * (1 - 1 / ((D : ℝ) + 2 * k))) atTop
      (𝓝 (((D : ℝ) - 1 / 2) * (1 - 0))) := by
    refine (tendsto_const_nhds.sub ?_).const_mul _
    simpa [one_div] using t0.inv_tendsto_atTop
  simpa using le_of_tendsto' t bound

theorem cost_nonneg (D : ℕ) : 0 ≤ cost D := sub_nonneg.2 (mu_sq_le D)

/-- A curved factor never costs more than `1/2`. -/
theorem cost_le_half {D : ℕ} (hD : 0 < D) : cost D ≤ 1 / 2 := by
  have := sub_half_le_mu_sq hD
  unfold cost
  linarith

theorem half_sub_le_cost {D : ℕ} (hD : 0 < D) : 1 / 2 - 1 / (4 * D + 2) ≤ cost D := by
  have h : (0 : ℝ) < D := by exact_mod_cast hD
  have a := mu_sq_mul_succ hD
  have b := sub_half_le_mu_sq (Nat.succ_pos D)
  simp only [Nat.succ_eq_add_one] at b
  push_cast at b
  have c : mu D ^ 2 * (D + 1 / 2) ≤ (D : ℝ) ^ 2 := by
    rw [← a]
    exact mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg _)
  have d : mu D ^ 2 ≤ (D : ℝ) ^ 2 / (D + 1 / 2) := (le_div_iff₀ (by positivity)).2 c
  have e : (D : ℝ) ^ 2 / (D + 1 / 2) = D - 1 / 2 + 1 / (4 * D + 2) := by
    field_simp
    ring
  unfold cost
  linarith

/-- The price of one sphere tends to `1/2` as its dimension grows. -/
theorem cost_tendsto : Tendsto cost atTop (𝓝 (1 / 2)) := by
  have t0 : Tendsto (fun D : ℕ => 4 * (D : ℝ) + 2) atTop atTop :=
    tendsto_atTop_add_const_right _ _
      (tendsto_natCast_atTop_atTop.const_mul_atTop (by norm_num : (0 : ℝ) < 4))
  have t : Tendsto (fun D : ℕ => 1 / 2 - 1 / (4 * (D : ℝ) + 2)) atTop (𝓝 (1 / 2 - 0)) := by
    refine tendsto_const_nhds.sub ?_
    simpa [one_div] using t0.inv_tendsto_atTop
  rw [sub_zero] at t
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' t tendsto_const_nhds ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with D hD using half_sub_le_cost hD
  · filter_upwards [eventually_gt_atTop 0] with D hD using cost_le_half hD

/-- Circle: `2 - π/2 = 0.429...` -/
theorem cost_two : cost 2 = 2 - π / 2 := by
  have h : Gamma (((2 : ℕ) + 1 : ℝ) / 2) = √π / 2 := by
    rw [show (((2 : ℕ) + 1 : ℝ) / 2) = 1 / 2 + 1 by norm_num, Gamma_add_one (by norm_num),
      Gamma_one_half_eq]
    ring
  unfold cost mu
  rw [h]
  norm_num [mul_pow, div_pow, sq_sqrt pi_pos.le]
  ring

/-- Sphere `S²`: `3 - 8/π = 0.453...` -/
theorem cost_three : cost 3 = 3 - 8 / π := by
  have h : Gamma (((3 : ℕ) : ℝ) / 2) = √π / 2 := by
    rw [show (((3 : ℕ) : ℝ) / 2) = 1 / 2 + 1 by norm_num, Gamma_add_one (by norm_num),
      Gamma_one_half_eq]
    ring
  have h2 : Gamma ((((3 : ℕ) : ℝ) + 1) / 2) = 1 := by
    rw [show ((((3 : ℕ) : ℝ) + 1) / 2) = 1 + 1 by norm_num, Gamma_add_one (by norm_num), Gamma_one]
    norm_num
  unfold cost mu
  rw [h, h2, div_pow, div_pow, mul_pow, sq_sqrt pi_pos.le, sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  have := pi_ne_zero
  push_cast
  field_simp
  ring

theorem cost_two_bounds : 0.429 < cost 2 ∧ cost 2 < 0.430 := by
  rw [cost_two]
  constructor <;> linarith [pi_gt_d4, pi_lt_d4]

theorem cost_three_bounds : 0.453 < cost 3 ∧ cost 3 < 0.454 := by
  rw [cost_three]
  have h1 : 8 / π < 2.547 := by rw [div_lt_iff₀ pi_pos]; linarith [pi_gt_d4]
  have h2 : 2.546 < 8 / π := by rw [lt_div_iff₀ pi_pos]; linarith [pi_lt_d4]
  constructor <;> linarith

/-- Every curved factor (`D ≥ 2`) costs at least as much as a circle, hence more than `0.429`. -/
theorem cost_two_le {D : ℕ} (hD : 2 ≤ D) : cost 2 ≤ cost D := by
  rcases hD.eq_or_lt with rfl | h3
  · rfl
  rcases (Nat.succ_le_of_lt h3).eq_or_lt with h | h4
  · have : D = 3 := h.symm
    subst this
    linarith [cost_two_bounds.2, cost_three_bounds.1]
  · have hD4 : (4 : ℝ) ≤ D := by exact_mod_cast h4
    have a := half_sub_le_cost (D := D) (by omega)
    have b : 1 / (4 * (D : ℝ) + 2) ≤ 1 / 18 := one_div_le_one_div_of_le (by norm_num) (by linarith)
    linarith [cost_two_bounds.2]

/-- The linear `R²` ceilings quoted in the brief: products of circles, and `S¹ × ℝ`. -/
theorem r2_circles {n : ℕ} (hn : 0 < n) : 1 - n * cost 2 / (2 * n) = π / 4 := by
  have : (n : ℝ) ≠ 0 := by exact_mod_cast hn.ne'
  rw [cost_two]
  field_simp
  ring

theorem r2_circles_bounds : 0.785 < π / 4 ∧ π / 4 < 0.786 := by
  constructor <;> linarith [pi_gt_d4, pi_lt_d4]

theorem r2_circle_line : 0.856 < 1 - cost 2 / 3 ∧ 1 - cost 2 / 3 < 0.858 := by
  constructor <;> linarith [cost_two_bounds.1, cost_two_bounds.2]

end MixedWM
