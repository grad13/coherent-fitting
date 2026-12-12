module

public import Paper.Math.Kronecker.TensionRecovery
public import Paper.Math.Kronecker.TanhLinearization
public import Paper.Vanilla.Loss
import Mathlib.Tactic

/-!
# Paper.Derived.InterlockingLimitCollapse — Interlocking Three-Limit Collapse & Passive-Tube Trilemma

Layer-2 formalization of **Theorem `thm:ch5-interlocking-collapse`** (`0` `sorry`):
1. `eta_zero_cc_fiber_escape_to_progress_ratio_and_blowup`: CC-fiber escape-to-progress velocity
   ratio `k * √(∑ a_j² - 1 / k)`, finite-`η` ceiling, and unbounded `η → 0` blowup (`> M`).
2. `infinite_width_k_movement_holonomy_or_catapult_collapse`: `k → ∞` travel bound forcing Sub-EoS
   catapult violation on `sparseCCAlloc k` at fixed `(T : ℝ) > 0` or horizon divergence `T → ∞`.
3. `unmemorized_softmax_residual_floor_and_finite_step_cap`: `C ≥ 2` unmemorized Softmax residual
   floor `1 / 2` and finite step-count cap `|S| * δ_step ≤ ζ_cap - ζ(0)`.
4. `passive_gronwall_scale_cancellation_and_uniform_drift_trilemma`: `L_σ = 1` anchoring for `relu`
   and `tanh`, two-layer origin bilinear vanishing, `η`/`T`/`‖θ₀‖`-independent scale cancellation
   `‖P_{U^⊥} θ₀‖ / ‖θ₀‖ ≤ δ_tube * √(L_σ * R_x / γ₀)`, and uniform-drift `‖θ₀‖` lower bound.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla Paper.Ch1
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Part (1) — `η → 0` CC-Fiber Escape-to-Progress Ratio & Uncompactified Blowup -/

private lemma ccAlloc_sum_dev_sq {k : ℕ} (hk : 1 ≤ k) {a : Fin k → ℝ} (ha : IsCCAlloc a) :
    ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 = ∑ j : Fin k, a j ^ 2 - 1 / (k : ℝ) := by
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hk)
  have hsum1 : ∑ j : Fin k, a j = 1 := ha
  have hexp : ∀ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 =
      a j ^ 2 - (2 / (k : ℝ)) * a j + (1 / (k : ℝ)) ^ 2 := fun _ => by ring
  simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
    hsum1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp [hk_pos.ne']; ring

/-- **Part (1)**: CC-fiber coherent mean speed `(1/k)‖g_w0‖`, transverse speed² `(∑ a_j² - 1/k)‖g_w0‖²`,
ratio `k√(∑ a_j² - 1/k)`, finite-`η` ceiling, and unbounded iso-functional blowup without `η > 0`. -/
theorem eta_zero_cc_fiber_escape_to_progress_ratio_and_blowup
    {k d : ℕ} (hk : 2 ≤ k) {a : Fin k → ℝ} (ha : IsCCAlloc a)
    (g_w0 : EuclideanSpace ℝ (Fin d)) (hg : g_w0 ≠ 0) (σ_val : ℝ) :
    (∑ j : Fin k, a j * σ_val = σ_val) ∧
    (‖(1 / (k : ℝ)) • ∑ j : Fin k, -(a j • g_w0)‖ = (1 / (k : ℝ)) * ‖g_w0‖) ∧
    (∑ j : Fin k, ‖-((a j - 1 / (k : ℝ)) • g_w0)‖ ^ 2 =
      (∑ j : Fin k, a j ^ 2 - 1 / (k : ℝ)) * ‖g_w0‖ ^ 2) ∧
    (Real.sqrt (∑ j : Fin k, ‖-((a j - 1 / (k : ℝ)) • g_w0)‖ ^ 2) /
        ‖(1 / (k : ℝ)) • ∑ j : Fin k, -(a j • g_w0)‖ =
      (k : ℝ) * Real.sqrt (∑ j : Fin k, a j ^ 2 - 1 / (k : ℝ))) ∧
    (∀ {η lam_w : ℝ}, 0 < η → 0 < lam_w → η * (∑ j : Fin k, a j ^ 2) * lam_w ≤ 2 →
      (k : ℝ) * Real.sqrt (∑ j : Fin k, a j ^ 2 - 1 / (k : ℝ)) ≤
        (k : ℝ) * Real.sqrt (max 0 (2 / (η * lam_w) - 1 / (k : ℝ)))) ∧
    (∀ M : ℝ, ∃ a_M : Fin k → ℝ,
      IsCCAlloc a_M ∧ (∑ j : Fin k, a_M j * σ_val = σ_val) ∧
      M < (k : ℝ) * Real.sqrt (∑ j : Fin k, a_M j ^ 2 - 1 / (k : ℝ))) := by
  have hk1 : 1 ≤ k := le_trans (by decide : 1 ≤ 2) hk
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hk1)
  have hg_pos : 0 < ‖g_w0‖ := norm_pos_iff.mpr hg
  have hsum1 : ∑ j : Fin k, a j = 1 := ha
  have hiso : ∑ j : Fin k, a j * σ_val = σ_val := by rw [← Finset.sum_mul, hsum1, one_mul]
  have hcoh : ‖(1 / (k : ℝ)) • ∑ j : Fin k, -(a j • g_w0)‖ = (1 / (k : ℝ)) * ‖g_w0‖ := by
    have hv : ∑ j : Fin k, -(a j • g_w0) = -g_w0 := by
      rw [Finset.sum_neg_distrib, ← Finset.sum_smul, hsum1, one_smul]
    rw [hv, norm_smul, norm_neg, Real.norm_eq_abs, abs_of_pos (one_div_pos.mpr hk_pos)]
  have hdev_eq := ccAlloc_sum_dev_sq hk1 ha
  have hdev_nn : 0 ≤ ∑ j : Fin k, a j ^ 2 - 1 / (k : ℝ) := by
    rw [← hdev_eq]; exact Finset.sum_nonneg fun j _ => sq_nonneg _
  have htrans : ∑ j : Fin k, ‖-((a j - 1 / (k : ℝ)) • g_w0)‖ ^ 2 =
      (∑ j : Fin k, a j ^ 2 - 1 / (k : ℝ)) * ‖g_w0‖ ^ 2 := by
    have hterm : ∀ j : Fin k, ‖-((a j - 1 / (k : ℝ)) • g_w0)‖ ^ 2 =
        (a j - 1 / (k : ℝ)) ^ 2 * ‖g_w0‖ ^ 2 := fun j => by
      rw [norm_neg, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
    simp_rw [hterm, ← Finset.sum_mul, hdev_eq]
  have hratio : Real.sqrt (∑ j : Fin k, ‖-((a j - 1 / (k : ℝ)) • g_w0)‖ ^ 2) /
      ‖(1 / (k : ℝ)) • ∑ j : Fin k, -(a j • g_w0)‖ =
      (k : ℝ) * Real.sqrt (∑ j : Fin k, a j ^ 2 - 1 / (k : ℝ)) := by
    rw [htrans, hcoh, Real.sqrt_mul hdev_nn, Real.sqrt_sq (norm_nonneg g_w0)]
    field_simp [hk_pos.ne', hg_pos.ne']
  refine ⟨hiso, hcoh, htrans, hratio, ?_, ?_⟩
  · intro η lam_w hη hlam heos
    have hτ_le : ∑ j : Fin k, a j ^ 2 ≤ 2 / (η * lam_w) :=
      (le_div_iff₀ (mul_pos hη hlam)).mpr (by linarith)
    exact mul_le_mul_of_nonneg_left
      (Real.sqrt_le_sqrt (le_trans (by linarith) (le_max_right 0 _))) hk_pos.le
  · intro M
    let j0 : Fin k := ⟨0, by omega⟩
    let j1 : Fin k := ⟨1, by omega⟩
    have hj01 : j0 ≠ j1 := Fin.ne_of_val_ne (by norm_num)
    let R : ℝ := max 0 M + 1
    have hR_pos : 0 < R := by linarith [le_max_left (0 : ℝ) M]
    have hM_lt_R : M < R := by linarith [le_max_right (0 : ℝ) M]
    let a_M : Fin k → ℝ := fun j =>
      1 / (k : ℝ) + (if j = j0 then R else 0) - (if j = j1 then R else 0)
    have ha_M : IsCCAlloc a_M := by
      unfold IsCCAlloc; dsimp [a_M]
      simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, Finset.sum_ite_eq', Finset.mem_univ,
        ↓reduceIte]
      field_simp [hk_pos.ne']; ring
    have hiso_M : ∑ j : Fin k, a_M j * σ_val = σ_val := by
      have hs : ∑ j : Fin k, a_M j = 1 := ha_M; rw [← Finset.sum_mul, hs, one_mul]
    have hdev_M_ge : R ^ 2 ≤ ∑ j : Fin k, a_M j ^ 2 - 1 / (k : ℝ) := by
      rw [← ccAlloc_sum_dev_sq hk1 ha_M]
      have hsingle := Finset.single_le_sum (f := fun j => (a_M j - 1 / (k : ℝ)) ^ 2)
        (fun j _ => sq_nonneg _) (Finset.mem_univ j0)
      have hj0_val : a_M j0 - 1 / (k : ℝ) = R := by dsimp [a_M]; simp [hj01]
      rwa [hj0_val] at hsingle
    have hsqrt_ge : R ≤ Real.sqrt (∑ j : Fin k, a_M j ^ 2 - 1 / (k : ℝ)) :=
      (Real.sqrt_sq hR_pos.le).symm.trans_le (Real.sqrt_le_sqrt hdev_M_ge)
    have hk_ge1 : (1 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk1
    exact ⟨a_M, ha_M, hiso_M, hM_lt_R.trans_le
      ((one_mul R).symm.trans_le (mul_le_mul hk_ge1 hsqrt_ge hR_pos.le hk_pos.le))⟩

/-! ## Section 2: Part (2) — `k → ∞` Movement, Holonomy, or Catapult Collapse -/

/-- Sparse CC-fiber point `e₀ = (1, 0, …, 0) ∈ 𝒜_k` (`e₀ 0 = 1`, `e₀ j = 0` for `j ≠ 0`). -/
def sparseCCAlloc (k : ℕ) : Fin k → ℝ :=
  fun j => if j.val = 0 then (1 : ℝ) else 0

/-- **Part (2)**: Non-vanishing travel `Δ_min ≤ η * T * G_w / k` implies `k * (Δ_min / G_w) ≤ η * T`,
forcing either Sub-EoS catapult violation on `sparseCCAlloc k` at fixed `(T : ℝ) > 0` or `T → ∞`. -/
theorem infinite_width_k_movement_holonomy_or_catapult_collapse
    {k T : ℕ} (hk : 2 ≤ k) {η G_w lam_w Δ_min : ℝ}
    (_hη : 0 < η) (hG : 0 < G_w) (hlam : 0 < lam_w) (hΔ : 0 < Δ_min)
    (htravel : Δ_min ≤ η * (T : ℝ) * G_w / (k : ℝ)) :
    let e₀ : Fin k → ℝ := sparseCCAlloc k
    ((k : ℝ) * (Δ_min / G_w) ≤ η * (T : ℝ)) ∧
    (IsCCAlloc e₀ ∧
      (e₀ ⟨0, by omega⟩ = 1 ∧ ∀ j : Fin k, j ≠ ⟨0, by omega⟩ → e₀ j = 0) ∧
      (∑ j : Fin k, e₀ j = 1) ∧
      (∑ j : Fin k, e₀ j ^ 2 = 1) ∧
      ((0 : ℝ) < (T : ℝ) → 2 * (T : ℝ) * G_w / (Δ_min * lam_w) < (k : ℝ) →
        2 < η * (∑ j : Fin k, e₀ j ^ 2) * lam_w)) ∧
    (∀ {η_cat : ℝ}, 0 < η_cat → η ≤ η_cat →
      (k : ℝ) * (Δ_min / (η_cat * G_w)) ≤ (T : ℝ)) := by
  intro e₀
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (by omega)
  have hkΔ : (k : ℝ) * Δ_min ≤ η * (T : ℝ) * G_w := by
    linarith [(le_div_iff₀ hk_pos).mp htravel]
  have hprod : (k : ℝ) * (Δ_min / G_w) ≤ η * (T : ℝ) := by
    rw [← mul_div_assoc]; exact (div_le_iff₀ hG).mpr hkΔ
  let j0 : Fin k := ⟨0, by omega⟩
  have he₀_ite : ∀ j : Fin k, e₀ j = if j = j0 then (1 : ℝ) else 0 := fun j => by
    dsimp [e₀, sparseCCAlloc, j0]
    by_cases h : j.val = 0
    · have hj : j = ⟨0, by omega⟩ := Fin.ext h; simp [hj]
    · have hj : j ≠ ⟨0, by omega⟩ := fun heq => h (congrArg Fin.val heq); simp [h, hj]
  have he₀_sum : ∑ j : Fin k, e₀ j = 1 := by
    simp only [he₀_ite, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  have he₀_sq : ∑ j : Fin k, e₀ j ^ 2 = 1 := by
    have hsq : ∀ j : Fin k, e₀ j ^ 2 = if j = j0 then (1 : ℝ) else 0 := fun j => by
      rw [he₀_ite j]; split_ifs <;> norm_num
    simp only [hsq, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  refine ⟨hprod, ⟨he₀_sum, ⟨by rw [he₀_ite]; simp [j0], fun j hj => by rw [he₀_ite]; simp [j0, hj]⟩,
    he₀_sum, he₀_sq, ?_⟩, ?_⟩
  · intro hT hk_gt
    rw [he₀_sq, mul_one]
    have hTG : 0 < (T : ℝ) * G_w := mul_pos hT hG
    have h1 : 2 * ((T : ℝ) * G_w) < (k : ℝ) * (Δ_min * lam_w) := by
      linarith [(div_lt_iff₀ (mul_pos hΔ hlam)).mp hk_gt]
    have h2 : (k : ℝ) * (Δ_min * lam_w) ≤ (η * lam_w) * ((T : ℝ) * G_w) := by
      linarith [mul_le_mul_of_nonneg_right hkΔ hlam.le]
    exact lt_of_mul_lt_mul_right (lt_of_lt_of_le h1 h2) hTG.le
  · intro η_cat hη_cat hη_le
    have hle : (k : ℝ) * Δ_min ≤ (T : ℝ) * (η_cat * G_w) := by
      linarith [mul_le_mul_of_nonneg_right hη_le (mul_nonneg (Nat.cast_nonneg T) hG.le)]
    rw [← mul_div_assoc]; exact (div_le_iff₀ (mul_pos hη_cat hG)).mpr hle

/-- Symmetric Kronecker CC-fiber center `a^K = (1 / k, …, 1 / k) ∈ 𝒜_k`. -/
def symCCAlloc (k : ℕ) : Fin k → ℝ :=
  fun _ => 1 / (k : ℝ)

/-- **Part (2b) (`a^K`-centered `k → ∞` dichotomy without sparse `e₀` evaluation)**:
Directly on the symmetric trajectory center `a^K = (1/k, …, 1/k)` (`τ_k(a^K) = 1/k`):
1. Discrete stage tension floor `1 / k` and consecutive stage gap `1 / k - 1 / (k + 1) = 1 / (k * (k + 1))`
   both collapse to `0` as `k → ∞`;
2. Under mean-field step rescaling `η` maintaining travel `Δ_min ≤ η * T * G_w / k` at finite `T > 0`
   (even when `a^K` itself stays linearly stable `η * (1 / k) * lam_w ≤ 2`), **every** linearly stable
   CC-fiber point `a ∈ 𝒜_k` (`η * (∑ a_j²) * lam_w ≤ 2`) is squeezed into the shrinking ball
   `∑ (a_j - 1 / k)² ≤ (2 * T * G_w / (Δ_min * lam_w)) / k → 0`. -/
theorem infinite_width_k_symmetric_freeze_or_meanfield_stage_dissolution
    {k : ℕ} (hk : 2 ≤ k) :
    let aK : Fin k → ℝ := symCCAlloc k
    (IsCCAlloc aK ∧
      (∑ j : Fin k, aK j ^ 2 = 1 / (k : ℝ)) ∧
      (1 / (k : ℝ) - 1 / ((k + 1 : ℕ) : ℝ) = 1 / ((k : ℝ) * ((k + 1 : ℕ) : ℝ)))) ∧
    (∀ {T : ℕ} {η G_w lam_w Δ_min : ℝ},
      0 < η → 0 < G_w → 0 < lam_w → 0 < Δ_min → (0 : ℝ) < (T : ℝ) →
      Δ_min ≤ η * (T : ℝ) * G_w / (k : ℝ) →
      ∀ {a : Fin k → ℝ}, IsCCAlloc a → η * (∑ j : Fin k, a j ^ 2) * lam_w ≤ 2 →
        ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 ≤ (2 * (T : ℝ) * G_w / (Δ_min * lam_w)) / (k : ℝ)) := by
  intro aK
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (by omega)
  have hk1_pos : (0 : ℝ) < ((k + 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (by omega)
  have haK_cc : IsCCAlloc aK := by
    change ∑ _ : Fin k, (1 / (k : ℝ)) = 1
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hk_pos.ne']
  have haK_sq : ∑ j : Fin k, aK j ^ 2 = 1 / (k : ℝ) := by
    change ∑ _ : Fin k, (1 / (k : ℝ)) ^ 2 = 1 / (k : ℝ)
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hk_pos.ne']
  have hgap : 1 / (k : ℝ) - 1 / ((k + 1 : ℕ) : ℝ) = 1 / ((k : ℝ) * ((k + 1 : ℕ) : ℝ)) := by
    push_cast; field_simp [hk_pos.ne', hk1_pos.ne']; ring
  refine ⟨⟨haK_cc, haK_sq, hgap⟩, ?_⟩
  intro T η G_w lam_w Δ_min hη hG hlam hΔ _hT htravel a ha hstab
  rw [ccAlloc_sum_dev_sq (by omega) ha]
  have hkΔ : (k : ℝ) * Δ_min ≤ η * (T : ℝ) * G_w := by
    linarith [(le_div_iff₀ hk_pos).mp htravel]
  have hτ_le : ∑ j : Fin k, a j ^ 2 ≤ 2 / (η * lam_w) := by
    rw [le_div_iff₀ (mul_pos hη hlam)]; linarith
  have hinv_η : 1 / η ≤ (T : ℝ) * G_w / ((k : ℝ) * Δ_min) := by
    rw [div_le_div_iff₀ hη (mul_pos hk_pos hΔ)]; linarith
  have hbound : 2 / (η * lam_w) ≤ (2 * (T : ℝ) * G_w / (Δ_min * lam_w)) / (k : ℝ) := by
    have hmul := mul_le_mul_of_nonneg_left hinv_η (div_nonneg (by norm_num : (0 : ℝ) ≤ 2) hlam.le)
    calc 2 / (η * lam_w) = (2 / lam_w) * (1 / η) := by ring
      _ ≤ (2 / lam_w) * ((T : ℝ) * G_w / ((k : ℝ) * Δ_min)) := hmul
      _ = (2 * (T : ℝ) * G_w / (Δ_min * lam_w)) / (k : ℝ) := by
          field_simp [hlam.ne', hk_pos.ne', hΔ.ne']
  linarith [div_pos one_pos hk_pos]

/-! ## Section 3: Part (3) — `T → ∞` Unmemorized Softmax Residual Floor & Finite-Step Cap -/

private lemma sum_range_sub_eq (ζ : ℕ → ℝ) (N : ℕ) :
    ∑ t ∈ Finset.range N, (ζ (t + 1) - ζ t) = ζ N - ζ 0 := by
  induction N with
  | zero => simp
  | succ m ih => rw [Finset.sum_range_succ, ih]; ring

/-- **Part (3)**: Non-positive multiclass margin (`∃ c ≠ y, f y ≤ f c`) implies Softmax residual
`≥ 1 / 2`, and bounded monotone progress `δ_step > 0` on `S ⊆ range N` obeys `|S| * δ_step ≤ ζ_cap - ζ 0`. -/
theorem unmemorized_softmax_residual_floor_and_finite_step_cap
    {C : ℕ} (_hC : 2 ≤ C) (f : Fin C → ℝ) (y : Fin C)
    (hmargin : ∃ c : Fin C, c ≠ y ∧ f y ≤ f c)
    (ζ : ℕ → ℝ) (N : ℕ) {ζ_cap δ_step : ℝ}
    (hmono : ∀ t < N, ζ t ≤ ζ (t + 1)) (hcap : ζ N ≤ ζ_cap)
    (S : Finset ℕ) (hS : S ⊆ Finset.range N) (_hδ_pos : 0 < δ_step)
    (hstep : ∀ t ∈ S, ζ t + δ_step ≤ ζ (t + 1)) :
    ((1 / 2 : ℝ) ≤ 1 - Real.exp (f y) / ∑ c : Fin C, Real.exp (f c) ∧
      (1 / 2 : ℝ) ≤ 1 - vanillaSoftmax f y) ∧
    ((S.card : ℝ) * δ_step ≤ ζ_cap - ζ 0) := by
  obtain ⟨c, hcy, hfc⟩ := hmargin
  have hexp_le : Real.exp (f y) ≤ Real.exp (f c) := Real.exp_le_exp.mpr hfc
  have hsplit := Finset.add_sum_erase Finset.univ (fun k => Real.exp (f k)) (Finset.mem_univ y)
  have herase_ge : Real.exp (f c) ≤ ∑ k ∈ Finset.univ.erase y, Real.exp (f k) :=
    Finset.single_le_sum (fun k _ => (Real.exp_pos (f k)).le)
      (Finset.mem_erase.mpr ⟨hcy, Finset.mem_univ c⟩)
  have hZ_ge : 2 * Real.exp (f y) ≤ ∑ k : Fin C, Real.exp (f k) := by linarith
  have hZ_pos : 0 < ∑ k : Fin C, Real.exp (f k) :=
    lt_of_lt_of_le (by positivity : 0 < 2 * Real.exp (f y)) hZ_ge
  have hp_le : Real.exp (f y) / ∑ k : Fin C, Real.exp (f k) ≤ (1 / 2 : ℝ) := by
    rw [div_le_iff₀ hZ_pos]; linarith
  have hres : (1 / 2 : ℝ) ≤ 1 - Real.exp (f y) / ∑ k : Fin C, Real.exp (f k) := by linarith
  have hfilter_eq : (Finset.range N).filter (· ∈ S) = S := by
    ext t; simp only [Finset.mem_filter]; exact ⟨fun h => h.2, fun h => ⟨hS h, h⟩⟩
  have hcard_mul : ∑ t ∈ Finset.range N, (if t ∈ S then δ_step else 0) = (S.card : ℝ) * δ_step := by
    rw [← Finset.sum_filter, hfilter_eq, Finset.sum_const, nsmul_eq_mul]
  have hsum_le : ∑ t ∈ Finset.range N, (if t ∈ S then δ_step else 0) ≤
      ∑ t ∈ Finset.range N, (ζ (t + 1) - ζ t) := by
    refine Finset.sum_le_sum fun t ht => ?_
    split_ifs with htS
    · linarith [hstep t htS]
    · linarith [hmono t (Finset.mem_range.mp ht)]
  have htele : (S.card : ℝ) * δ_step ≤ ζ_cap - ζ 0 := by
    linarith [hcard_mul, hsum_le, sum_range_sub_eq ζ N]
  exact ⟨⟨hres, by simpa [vanillaSoftmax] using hres⟩, htele⟩

/-! ## Section 4: Part (4) — Passive-Grönwall Scale-Cancellation Law & Uniform-Drift Trilemma -/

/-- Class-separated bias-free 2-layer logits `f_c(x) = ∑ j, a_{c,j} * σ(⟨w_{c,j}, x⟩)`. -/
def twoLayerClassSepLogits {C m d : ℕ} (σ : ℝ → ℝ)
    (w : Fin C → Fin m → EuclideanSpace ℝ (Fin d)) (a : Fin C → Fin m → ℝ)
    (x : EuclideanSpace ℝ (Fin d)) (c : Fin C) : ℝ :=
  ∑ j : Fin m, a c j * σ (inner ℝ (w c j) x)

/-- Total squared Euclidean parameter norm `‖θ‖² = ∑_{c,j} ‖w_{c,j}‖² + ∑_{c,j} a_{c,j}²`. -/
def twoLayerClassSepNormSq {C m d : ℕ}
    (w : Fin C → Fin m → EuclideanSpace ℝ (Fin d)) (a : Fin C → Fin m → ℝ) : ℝ :=
  (∑ c : Fin C, ∑ j : Fin m, ‖w c j‖ ^ 2) + (∑ c : Fin C, ∑ j : Fin m, (a c j) ^ 2)

/-- Shared-hidden-layer bias-free 2-layer logits `f_c(x) = ∑ j, a_{c,j} * σ(⟨w_j, x⟩)`. -/
def twoLayerSharedLogits {C m d : ℕ} (σ : ℝ → ℝ)
    (w : Fin m → EuclideanSpace ℝ (Fin d)) (a : Fin C → Fin m → ℝ)
    (x : EuclideanSpace ℝ (Fin d)) (c : Fin C) : ℝ :=
  ∑ j : Fin m, a c j * σ (inner ℝ (w j) x)

/-- Total squared Euclidean parameter norm `‖θ‖² = ∑_j ‖w_j‖² + ∑_{c,j} a_{c,j}²` for shared units. -/
def twoLayerSharedNormSq {C m d : ℕ}
    (w : Fin m → EuclideanSpace ℝ (Fin d)) (a : Fin C → Fin m → ℝ) : ℝ :=
  (∑ j : Fin m, ‖w j‖ ^ 2) + (∑ c : Fin C, ∑ j : Fin m, (a c j) ^ 2)

/-- Zero-anchored `1`-Lipschitz origin bound (`L_σ = 1`) for both `Paper.Vanilla.relu` and `Real.tanh`. -/
theorem relu_and_tanh_zero_anchored_one_lip :
    (∀ z : ℝ, |Paper.Vanilla.relu z| ≤ 1 * |z|) ∧ (∀ z : ℝ, |Real.tanh z| ≤ 1 * |z|) := by
  refine ⟨fun z => ?_, fun z => by rw [one_mul]; exact real_tanh_small_init_bounds.2.2.1 z⟩
  unfold Paper.Vanilla.relu; rw [one_mul]
  rcases le_total 0 z with hz | hz
  · rw [max_eq_left hz, abs_of_nonneg hz]
  · rw [max_eq_right hz, abs_zero]; exact abs_nonneg z

private lemma pair_sum_le_univ_of_ne {C : ℕ} (g : Fin C → ℝ) (hg : ∀ k, 0 ≤ g k)
    {c c' : Fin C} (hne : c ≠ c') : g c + g c' ≤ ∑ k : Fin C, g k := by
  rw [← Finset.add_sum_erase Finset.univ g (Finset.mem_univ c)]
  have hc' := Finset.single_le_sum (fun k _ => hg k)
    (Finset.mem_erase.mpr ⟨Ne.symm hne, Finset.mem_univ c'⟩)
  linarith

/-- Bilinear origin bound `|f_c - f_{c'}| ≤ L_σ * R_x * normSq θ` for class-separated 2-layer models. -/
theorem twoLayerClassSep_origin_bilinear_bound {C m d : ℕ}
    {σ : ℝ → ℝ} {L_σ R_x : ℝ} (hLσ : 0 < L_σ) (hσ : ∀ z : ℝ, |σ z| ≤ L_σ * |z|)
    (w : Fin C → Fin m → EuclideanSpace ℝ (Fin d)) (a : Fin C → Fin m → ℝ)
    (x : EuclideanSpace ℝ (Fin d)) (hx : ‖x‖ ≤ R_x) (c c' : Fin C) :
    |twoLayerClassSepLogits σ w a x c - twoLayerClassSepLogits σ w a x c'| ≤
      L_σ * R_x * twoLayerClassSepNormSq w a := by
  have hRx_nn : 0 ≤ R_x := le_trans (norm_nonneg x) hx
  have hLR_nn : 0 ≤ L_σ * R_x := mul_nonneg hLσ.le hRx_nn
  have hnormSq_nn : 0 ≤ twoLayerClassSepNormSq w a :=
    add_nonneg (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
      (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
  by_cases hcc' : c = c'
  · subst hcc'; rw [sub_self, abs_zero]; exact mul_nonneg hLR_nn hnormSq_nn
  · have hsingle : ∀ k : Fin C, |twoLayerClassSepLogits σ w a x k| ≤
        (L_σ * R_x) * ((1 / 2 : ℝ) * ∑ j : Fin m, (‖w k j‖ ^ 2 + (a k j) ^ 2)) := fun k => by
      unfold twoLayerClassSepLogits
      refine (Finset.abs_sum_le_sum_abs _ _).trans
        ((Finset.sum_le_sum (g := fun j => (L_σ * R_x) * ((1 / 2 : ℝ) * (‖w k j‖ ^ 2 + (a k j) ^ 2)))
          fun j _ => ?_).trans_eq ?_)
      · rw [abs_mul]
        have h1 : |σ (inner ℝ (w k j) x)| ≤ L_σ * (‖w k j‖ * R_x) :=
          (hσ _).trans ((mul_le_mul_of_nonneg_left (abs_real_inner_le_norm _ _) hLσ.le).trans
            (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hx (norm_nonneg _)) hLσ.le))
        have hamgm : |a k j| * ‖w k j‖ ≤ (1 / 2 : ℝ) * (‖w k j‖ ^ 2 + (a k j) ^ 2) := by
          nlinarith [sq_nonneg (‖w k j‖ - |a k j|), sq_abs (a k j)]
        exact (mul_le_mul_of_nonneg_left h1 (abs_nonneg _)).trans
          ((by ring : |a k j| * (L_σ * (‖w k j‖ * R_x)) = (L_σ * R_x) * (|a k j| * ‖w k j‖)).trans_le
            (mul_le_mul_of_nonneg_left hamgm hLR_nn))
      · rw [← Finset.mul_sum, ← Finset.mul_sum]
    have hpair := pair_sum_le_univ_of_ne (fun k => ∑ j : Fin m, (‖w k j‖ ^ 2 + (a k j) ^ 2))
      (fun k => Finset.sum_nonneg fun j _ => add_nonneg (sq_nonneg _) (sq_nonneg _)) hcc'
    have htot_eq : (∑ k : Fin C, ∑ j : Fin m, (‖w k j‖ ^ 2 + (a k j) ^ 2)) =
        twoLayerClassSepNormSq w a := by unfold twoLayerClassSepNormSq; simp_rw [Finset.sum_add_distrib]
    rw [htot_eq] at hpair
    have htri : |twoLayerClassSepLogits σ w a x c - twoLayerClassSepLogits σ w a x c'| ≤
        |twoLayerClassSepLogits σ w a x c| + |twoLayerClassSepLogits σ w a x c'| := by
      simpa [sub_eq_add_neg] using
        abs_add_le (twoLayerClassSepLogits σ w a x c) (-twoLayerClassSepLogits σ w a x c')
    have hsum_le : |twoLayerClassSepLogits σ w a x c| + |twoLayerClassSepLogits σ w a x c'| ≤
        (L_σ * R_x) * ((1 / 2 : ℝ) * twoLayerClassSepNormSq w a) := by
      linarith [hsingle c, hsingle c',
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hpair (by norm_num : (0 : ℝ) ≤ 1 / 2)) hLR_nn]
    exact htri.trans (hsum_le.trans (by nlinarith))

/-- Bilinear origin bound `|f_c - f_{c'}| ≤ L_σ * R_x * normSq θ` for shared-hidden-unit 2-layer models. -/
theorem twoLayerShared_origin_bilinear_bound {C m d : ℕ}
    {σ : ℝ → ℝ} {L_σ R_x : ℝ} (hLσ : 0 < L_σ) (hσ : ∀ z : ℝ, |σ z| ≤ L_σ * |z|)
    (w : Fin m → EuclideanSpace ℝ (Fin d)) (a : Fin C → Fin m → ℝ)
    (x : EuclideanSpace ℝ (Fin d)) (hx : ‖x‖ ≤ R_x) (c c' : Fin C) :
    |twoLayerSharedLogits σ w a x c - twoLayerSharedLogits σ w a x c'| ≤
      L_σ * R_x * twoLayerSharedNormSq w a := by
  have hRx_nn : 0 ≤ R_x := le_trans (norm_nonneg x) hx
  have hLR_nn : 0 ≤ L_σ * R_x := mul_nonneg hLσ.le hRx_nn
  have hnormSq_nn : 0 ≤ twoLayerSharedNormSq w a :=
    add_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _)
      (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
  by_cases hcc' : c = c'
  · subst hcc'; rw [sub_self, abs_zero]; exact mul_nonneg hLR_nn hnormSq_nn
  · have hdiff : twoLayerSharedLogits σ w a x c - twoLayerSharedLogits σ w a x c' =
        ∑ j : Fin m, (a c j - a c' j) * σ (inner ℝ (w j) x) := by
      unfold twoLayerSharedLogits; rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun _ _ => by ring
    rw [hdiff]
    have hpt : ∀ j : Fin m, |(a c j - a c' j) * σ (inner ℝ (w j) x)| ≤
        (L_σ * R_x) * (‖w j‖ ^ 2 + (a c j) ^ 2 + (a c' j) ^ 2) := fun j => by
      rw [abs_mul]
      have h1 : |σ (inner ℝ (w j) x)| ≤ L_σ * (‖w j‖ * R_x) :=
        (hσ _).trans ((mul_le_mul_of_nonneg_left (abs_real_inner_le_norm _ _) hLσ.le).trans
          (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hx (norm_nonneg _)) hLσ.le))
      have hamgm : |a c j - a c' j| * ‖w j‖ ≤ ‖w j‖ ^ 2 + (a c j) ^ 2 + (a c' j) ^ 2 := by
        rcases le_total 0 (a c j - a c' j) with hs | hs
        · rw [abs_of_nonneg hs]; nlinarith [sq_nonneg (a c j + a c' j), sq_nonneg (a c j - a c' j - ‖w j‖)]
        · rw [abs_of_nonpos hs]; nlinarith [sq_nonneg (a c j + a c' j), sq_nonneg (a c j - a c' j + ‖w j‖)]
      exact (mul_le_mul_of_nonneg_left h1 (abs_nonneg _)).trans
        ((by ring : |a c j - a c' j| * (L_σ * (‖w j‖ * R_x)) = (L_σ * R_x) * (|a c j - a c' j| * ‖w j‖)).trans_le
          (mul_le_mul_of_nonneg_left hamgm hLR_nn))
    have hpair := pair_sum_le_univ_of_ne (fun k => ∑ j : Fin m, (a k j) ^ 2)
      (fun k => Finset.sum_nonneg fun j _ => sq_nonneg _) hcc'
    have hsum_le : ∑ j : Fin m, (‖w j‖ ^ 2 + (a c j) ^ 2 + (a c' j) ^ 2) ≤ twoLayerSharedNormSq w a := by
      unfold twoLayerSharedNormSq; simp only [Finset.sum_add_distrib]; linarith
    exact (Finset.abs_sum_le_sum_abs _ _).trans (((Finset.sum_le_sum fun j _ => hpt j).trans_eq
      (Finset.mul_sum _ _ _).symm).trans (mul_le_mul_of_nonneg_left hsum_le hLR_nn))

/-- **Part (4)**: `relu`/`tanh` zero-anchored `1`-Lipschitz property, two-layer origin bilinear bound,
exact `η`/`T`/`‖θ₀‖`-independent scale cancellation, and uniform `t = 0` drift degeneration bounds. -/
theorem passive_gronwall_scale_cancellation_and_uniform_drift_trilemma
    {d m T : ℕ} {σ : ℝ → ℝ}
    {L_σ R_x L_g L_trans η γ₀ norm_θ0 norm_θT norm_perp0 δ_tube : ℝ}
    (hLσ : 0 < L_σ) (hσ : ∀ z : ℝ, |σ z| ≤ L_σ * |z|)
    (hRx : 0 < R_x) (hLg : 0 < L_g) (hL_le : L_g ≤ L_trans)
    (hη : 0 < η) (hγ₀ : 0 < γ₀)
    (hθ0 : 0 < norm_θ0) (hθT_nn : 0 ≤ norm_θT) (hperp0 : 0 ≤ norm_perp0)
    (hgrow : norm_θT ≤ (1 + η * L_g) ^ T * norm_θ0)
    (hmarginT : γ₀ ≤ L_σ * R_x * norm_θT ^ 2)
    (htube : (1 + η * L_trans) ^ T * norm_perp0 ≤ δ_tube) :
    ((∀ z : ℝ, |Paper.Vanilla.relu z| ≤ 1 * |z|) ∧ (∀ z : ℝ, |Real.tanh z| ≤ 1 * |z|)) ∧
    (∀ (w : Fin 3 → Fin 2 → EuclideanSpace ℝ (Fin d)) (a : Fin 3 → Fin 2 → ℝ)
      (x : EuclideanSpace ℝ (Fin d)), ‖x‖ ≤ R_x → ∀ c c' : Fin 3,
        |twoLayerClassSepLogits σ w a x c - twoLayerClassSepLogits σ w a x c'| ≤
          L_σ * R_x * twoLayerClassSepNormSq w a) ∧
    (∀ (w : Fin m → EuclideanSpace ℝ (Fin d)) (a : Fin 3 → Fin m → ℝ)
      (x : EuclideanSpace ℝ (Fin d)), ‖x‖ ≤ R_x → ∀ c c' : Fin 3,
        |twoLayerSharedLogits σ w a x c - twoLayerSharedLogits σ w a x c'| ≤
          L_σ * R_x * twoLayerSharedNormSq w a) ∧
    (norm_perp0 / norm_θ0 ≤ δ_tube * Real.sqrt (L_σ * R_x / γ₀)) ∧
    (∀ {β₀ G_ℓ : ℝ}, 0 < β₀ → 0 < G_ℓ →
      β₀ ≤ Real.sqrt 2 * G_ℓ * L_σ ^ 2 * R_x ^ 2 * norm_θ0 ^ 2 →
      Real.sqrt (β₀ / (2 * Real.sqrt 2 * G_ℓ * L_σ ^ 2 * R_x ^ 2)) ≤ norm_θ0 ∧
      norm_perp0 ≤ δ_tube / (1 + η * L_trans) ^ T) := by
  have h1_Lg_pos : 0 < 1 + η * L_g := by positivity
  have h1_Lt_pos : 0 < 1 + η * L_trans := lt_of_lt_of_le h1_Lg_pos (by nlinarith)
  have hpow_le : (1 + η * L_g) ^ T ≤ (1 + η * L_trans) ^ T := pow_le_pow_left₀ h1_Lg_pos.le (by nlinarith) T
  have hpow_t_pos : 0 < (1 + η * L_trans) ^ T := pow_pos h1_Lt_pos T
  have hδ_nn : 0 ≤ δ_tube := le_trans (mul_nonneg hpow_t_pos.le hperp0) htube
  have hθT_sq : norm_θT ^ 2 ≤ ((1 + η * L_g) ^ T * norm_θ0) ^ 2 := pow_le_pow_left₀ hθT_nn hgrow 2
  have hperp_grow_sq : ((1 + η * L_g) ^ T * norm_perp0) ^ 2 ≤ δ_tube ^ 2 :=
    pow_le_pow_left₀ (mul_nonneg (pow_pos h1_Lg_pos T).le hperp0)
      (le_trans (mul_le_mul_of_nonneg_right hpow_le hperp0) htube) 2
  have hLR_pos : 0 < L_σ * R_x := mul_pos hLσ hRx
  have hcross_sq : γ₀ * norm_perp0 ^ 2 ≤ (L_σ * R_x) * norm_θ0 ^ 2 * δ_tube ^ 2 := by
    calc γ₀ * norm_perp0 ^ 2
        ≤ (L_σ * R_x * norm_θT ^ 2) * norm_perp0 ^ 2 := mul_le_mul_of_nonneg_right hmarginT (sq_nonneg _)
      _ ≤ (L_σ * R_x * ((1 + η * L_g) ^ T * norm_θ0) ^ 2) * norm_perp0 ^ 2 :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hθT_sq hLR_pos.le) (sq_nonneg _)
      _ = (L_σ * R_x) * norm_θ0 ^ 2 * ((1 + η * L_g) ^ T * norm_perp0) ^ 2 := by ring
      _ ≤ (L_σ * R_x) * norm_θ0 ^ 2 * δ_tube ^ 2 :=
          mul_le_mul_of_nonneg_left hperp_grow_sq (mul_nonneg hLR_pos.le (sq_nonneg _))
  have hratio_sq : (norm_perp0 / norm_θ0) ^ 2 ≤ (δ_tube * Real.sqrt (L_σ * R_x / γ₀)) ^ 2 := by
    rw [div_pow, mul_pow, Real.sq_sqrt (div_pos hLR_pos hγ₀).le, div_le_iff₀ (sq_pos_of_pos hθ0)]
    have h1 : norm_perp0 ^ 2 ≤ (δ_tube ^ 2 * (L_σ * R_x) * norm_θ0 ^ 2) / γ₀ :=
      (le_div_iff₀ hγ₀).mpr (by linarith)
    linarith [show (δ_tube ^ 2 * (L_σ * R_x) * norm_θ0 ^ 2) / γ₀ =
      δ_tube ^ 2 * (L_σ * R_x / γ₀) * norm_θ0 ^ 2 by ring]
  have hscale_cancel : norm_perp0 / norm_θ0 ≤ δ_tube * Real.sqrt (L_σ * R_x / γ₀) := by
    nlinarith [div_nonneg hperp0 hθ0.le, mul_nonneg hδ_nn (Real.sqrt_nonneg (L_σ * R_x / γ₀))]
  refine ⟨relu_and_tanh_zero_anchored_one_lip,
    fun w a x hx c c' => twoLayerClassSep_origin_bilinear_bound hLσ hσ w a x hx c c',
    fun w a x hx c c' => twoLayerShared_origin_bilinear_bound hLσ hσ w a x hx c c',
    hscale_cancel, ?_⟩
  intro β₀ G_ℓ hβ₀ hGℓ hdrift0
  have hsqrt2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have hD_pos : 0 < 2 * Real.sqrt 2 * G_ℓ * L_σ ^ 2 * R_x ^ 2 := by positivity
  have hhalf_pos : 0 < Real.sqrt 2 * G_ℓ * L_σ ^ 2 * R_x ^ 2 := by positivity
  have hdiv_le_sq : β₀ / (2 * Real.sqrt 2 * G_ℓ * L_σ ^ 2 * R_x ^ 2) ≤ norm_θ0 ^ 2 :=
    (div_le_iff₀ hD_pos).mpr (by nlinarith [sq_nonneg norm_θ0])
  have hθ0_lb : Real.sqrt (β₀ / (2 * Real.sqrt 2 * G_ℓ * L_σ ^ 2 * R_x ^ 2)) ≤ norm_θ0 := by
    nlinarith [Real.sq_sqrt (div_pos hβ₀ hD_pos).le,
      Real.sqrt_nonneg (β₀ / (2 * Real.sqrt 2 * G_ℓ * L_σ ^ 2 * R_x ^ 2))]
  exact ⟨hθ0_lb, (le_div_iff₀ hpow_t_pos).mpr (by linarith)⟩

/-! ## Section 5: Master Theorem — Interlocking Three-Limit Collapse & Passive-Tube Trilemma -/

/-- **Master Theorem (`interlocking_three_limit_collapse_and_passive_tube_trilemma`)**:
Unifies Parts (1)–(4) (`Theorem~\ref{thm:ch5-interlocking-collapse}`). -/
theorem interlocking_three_limit_collapse_and_passive_tube_trilemma :
    (∀ {k d : ℕ} (_hk : 2 ≤ k) {a : Fin k → ℝ} (_ha : IsCCAlloc a)
      (g_w0 : EuclideanSpace ℝ (Fin d)) (_hg : g_w0 ≠ 0) (σ_val : ℝ),
      (∑ j : Fin k, a j * σ_val = σ_val) ∧
      (‖(1 / (k : ℝ)) • ∑ j : Fin k, -(a j • g_w0)‖ = (1 / (k : ℝ)) * ‖g_w0‖) ∧
      (∑ j : Fin k, ‖-((a j - 1 / (k : ℝ)) • g_w0)‖ ^ 2 =
        (∑ j : Fin k, a j ^ 2 - 1 / (k : ℝ)) * ‖g_w0‖ ^ 2) ∧
      (Real.sqrt (∑ j : Fin k, ‖-((a j - 1 / (k : ℝ)) • g_w0)‖ ^ 2) /
          ‖(1 / (k : ℝ)) • ∑ j : Fin k, -(a j • g_w0)‖ =
        (k : ℝ) * Real.sqrt (∑ j : Fin k, a j ^ 2 - 1 / (k : ℝ))) ∧
      (∀ {η lam_w : ℝ}, 0 < η → 0 < lam_w → η * (∑ j : Fin k, a j ^ 2) * lam_w ≤ 2 →
        (k : ℝ) * Real.sqrt (∑ j : Fin k, a j ^ 2 - 1 / (k : ℝ)) ≤
          (k : ℝ) * Real.sqrt (max 0 (2 / (η * lam_w) - 1 / (k : ℝ)))) ∧
      (∀ M : ℝ, ∃ a_M : Fin k → ℝ,
        IsCCAlloc a_M ∧ (∑ j : Fin k, a_M j * σ_val = σ_val) ∧
        M < (k : ℝ) * Real.sqrt (∑ j : Fin k, a_M j ^ 2 - 1 / (k : ℝ)))) ∧
    (∀ {k T : ℕ} (hk : 2 ≤ k) {η G_w lam_w Δ_min : ℝ},
      0 < η → 0 < G_w → 0 < lam_w → 0 < Δ_min →
      Δ_min ≤ η * (T : ℝ) * G_w / (k : ℝ) →
      let e₀ : Fin k → ℝ := sparseCCAlloc k
      ((k : ℝ) * (Δ_min / G_w) ≤ η * (T : ℝ)) ∧
      (IsCCAlloc e₀ ∧
        (e₀ ⟨0, by omega⟩ = 1 ∧ ∀ j : Fin k, j ≠ ⟨0, by omega⟩ → e₀ j = 0) ∧
        (∑ j : Fin k, e₀ j = 1) ∧ (∑ j : Fin k, e₀ j ^ 2 = 1) ∧
        ((0 : ℝ) < (T : ℝ) → 2 * (T : ℝ) * G_w / (Δ_min * lam_w) < (k : ℝ) →
          2 < η * (∑ j : Fin k, e₀ j ^ 2) * lam_w)) ∧
      (∀ {η_cat : ℝ}, 0 < η_cat → η ≤ η_cat →
        (k : ℝ) * (Δ_min / (η_cat * G_w)) ≤ (T : ℝ))) ∧
    (∀ {C : ℕ} (_hC : 2 ≤ C) (f : Fin C → ℝ) (y : Fin C),
      (∃ c : Fin C, c ≠ y ∧ f y ≤ f c) →
      ∀ (ζ : ℕ → ℝ) (N : ℕ) {ζ_cap δ_step : ℝ},
        (∀ t < N, ζ t ≤ ζ (t + 1)) → ζ N ≤ ζ_cap →
        ∀ (S : Finset ℕ), S ⊆ Finset.range N → 0 < δ_step →
        (∀ t ∈ S, ζ t + δ_step ≤ ζ (t + 1)) →
        ((1 / 2 : ℝ) ≤ 1 - Real.exp (f y) / ∑ c : Fin C, Real.exp (f c) ∧
          (1 / 2 : ℝ) ≤ 1 - vanillaSoftmax f y) ∧
        ((S.card : ℝ) * δ_step ≤ ζ_cap - ζ 0)) ∧
    (∀ {d m T : ℕ} {σ : ℝ → ℝ}
      {L_σ R_x L_g L_trans η γ₀ norm_θ0 norm_θT norm_perp0 δ_tube : ℝ},
      0 < L_σ → (∀ z : ℝ, |σ z| ≤ L_σ * |z|) →
      0 < R_x → 0 < L_g → L_g ≤ L_trans → 0 < η → 0 < γ₀ →
      0 < norm_θ0 → 0 ≤ norm_θT → 0 ≤ norm_perp0 →
      norm_θT ≤ (1 + η * L_g) ^ T * norm_θ0 →
      γ₀ ≤ L_σ * R_x * norm_θT ^ 2 →
      (1 + η * L_trans) ^ T * norm_perp0 ≤ δ_tube →
      ((∀ z : ℝ, |Paper.Vanilla.relu z| ≤ 1 * |z|) ∧ (∀ z : ℝ, |Real.tanh z| ≤ 1 * |z|)) ∧
      (∀ (w : Fin 3 → Fin 2 → EuclideanSpace ℝ (Fin d)) (a : Fin 3 → Fin 2 → ℝ)
        (x : EuclideanSpace ℝ (Fin d)), ‖x‖ ≤ R_x → ∀ c c' : Fin 3,
          |twoLayerClassSepLogits σ w a x c - twoLayerClassSepLogits σ w a x c'| ≤
            L_σ * R_x * twoLayerClassSepNormSq w a) ∧
      (∀ (w : Fin m → EuclideanSpace ℝ (Fin d)) (a : Fin 3 → Fin m → ℝ)
        (x : EuclideanSpace ℝ (Fin d)), ‖x‖ ≤ R_x → ∀ c c' : Fin 3,
          |twoLayerSharedLogits σ w a x c - twoLayerSharedLogits σ w a x c'| ≤
            L_σ * R_x * twoLayerSharedNormSq w a) ∧
      (norm_perp0 / norm_θ0 ≤ δ_tube * Real.sqrt (L_σ * R_x / γ₀)) ∧
      (∀ {β₀ G_ℓ : ℝ}, 0 < β₀ → 0 < G_ℓ →
        β₀ ≤ Real.sqrt 2 * G_ℓ * L_σ ^ 2 * R_x ^ 2 * norm_θ0 ^ 2 →
        Real.sqrt (β₀ / (2 * Real.sqrt 2 * G_ℓ * L_σ ^ 2 * R_x ^ 2)) ≤ norm_θ0 ∧
        norm_perp0 ≤ δ_tube / (1 + η * L_trans) ^ T)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro _ _ hk _ ha g_w0 hg σ_val
    exact eta_zero_cc_fiber_escape_to_progress_ratio_and_blowup hk ha g_w0 hg σ_val
  · intro _ _ hk _ _ _ _ hη hG hlam hΔ htravel
    exact infinite_width_k_movement_holonomy_or_catapult_collapse hk hη hG hlam hΔ htravel
  · intro _ hC f y hm ζ N _ _ hmono hcap S hS hδ hstep
    exact unmemorized_softmax_residual_floor_and_finite_step_cap hC f y hm ζ N hmono hcap S hS hδ hstep
  · intro _ _ _ _ _ _ _ _ _ _ _ _ _ _ hLσ hσ hRx hLg hL_le hη hγ₀ hθ0 hθT_nn hperp0 hgrow hmarginT htube
    exact passive_gronwall_scale_cancellation_and_uniform_drift_trilemma
      hLσ hσ hRx hLg hL_le hη hγ₀ hθ0 hθT_nn hperp0 hgrow hmarginT htube

end
end
end Paper.CoherentFitting
