module

public import Paper.Math.Splitting.CapacityReleaseCore
import Mathlib.Tactic

/-!
# Chapter 5 — First-Principles Sub-EoS Coherent Fitting (Theorem 5C.9) & Frame Rotation
-/

namespace Paper.Math.Splitting.Multistage

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Theorem 5C.9 (`theorem_5C_subEoS_first_principles_coherent_fitting`)**:
Sub-EoS closure combining Regime I (`Paper.Math.DynamicEoS`) and `K`-stage CE coherent fitting
(`Paper.Math.Splitting.Multistage`) without discrete EoS oscillation hypotheses (`hH1`/`hH2`/`hH3`):
1. **Regime I Sub-EoS Invariance (`C_ov = 0`)**: For all `t ≤ T_full ≤ T_env`,
   `r t ≤ r_EoS` and `S t ≤ 2 / η`.
2. **Sub-EoS Cancellation Tension & Holonomy Pinch (`O(η⁻⁴/³)`)**: For all `t ≤ T_full`,
   tubular sharpness recovery `τ_k * lam_w ≤ S t` yields `τ_k ≤ 2 / (η * lam_w)`, and
   the step-diameter bound `η * G_max ≤ D_max` yields `τ_k^3 ≤ 16 * D_max^2 / (η^4 * E₀)`,
   strictly beating `(2 / (η * lam_w))^3` whenever `2 * D_max^2 * lam_w^3 / E₀ < η`.
3. **Canonical `K`-Stage Coherent Fitting Window**: With `T := cumulativeStageTime (fun j => γ₀ / α j)`
   and `T_mem := (γ_mem - γ_noisy 0) / β_noisy`, we have `0 = T 0 < T 1 < ... < T K < T_mem`,
   all `K` coherent stages retain margin `γ₀ ≤ γ_stage s t` on `[T K, T_mem)`, the
   non-catapult EoS margin `(2 / η_cat) * exp γ₀ < 2 / (η * exp (-γ₀))` holds, and noisy
   examples remain unmemorized (`γ_noisy t < γ_mem`). -/
theorem theorem_5C_subEoS_first_principles_coherent_fitting
    {K : ℕ} (L : ℕ)
    (η η_cat c_CE c_g R r₀ r_EoS lam_w E₀ D_max γ₀ γ_mem β_noisy : ℝ)
    (T_full : ℕ) (r S : ℕ → ℝ) (α : Fin K → ℝ)
    (γ_stage : Fin K → ℝ → ℝ) (γ_noisy : ℝ → ℝ)
    (hη : 0 < η) (hη_cat : η < η_cat)
    (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < r_EoS)
    (hEoS_def : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η)
    (hr_init : r 0 = r₀)
    (hr_step : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L)
    (hS_env : ∀ t, S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L))
    (hT_full : T_full ≤ Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L)))
    (hlam : 0 < lam_w) (hE₀ : 0 < E₀) (hDmax : 0 < D_max)
    (hγ₀ : 0 < γ₀) (hβ_noisy : 0 < β_noisy)
    (hα : ∀ s : Fin K, 0 < α s)
    (hstage_dyn : ∀ s : Fin K,
      (∀ j : Fin K, j.val < s.val → ∀ t : ℝ,
        cumulativeStageTime (fun j => γ₀ / α j) s.val ≤ t →
        sigmoid (γ_stage j t) * (1 - sigmoid (γ_stage j t)) ≤ Real.exp (-γ₀)) →
      0 ≤ γ_stage s (cumulativeStageTime (fun j => γ₀ / α j) s.val) ∧
      (∀ t : ℝ, cumulativeStageTime (fun j => γ₀ / α j) s.val ≤ t →
        t ≤ cumulativeStageTime (fun j => γ₀ / α j) (s.val + 1) →
        γ_stage s (cumulativeStageTime (fun j => γ₀ / α j) s.val) +
          (t - cumulativeStageTime (fun j => γ₀ / α j) s.val) * α s ≤ γ_stage s t) ∧
      (γ₀ ≤ γ_stage s (cumulativeStageTime (fun j => γ₀ / α j) (s.val + 1)) →
        ∀ t : ℝ, cumulativeStageTime (fun j => γ₀ / α j) (s.val + 1) ≤ t →
          γ₀ ≤ γ_stage s t))
    (hγ_mem : γ_noisy 0 < γ_mem)
    (hnoisy_drift : ∀ t : ℝ, 0 ≤ t → γ_noisy t ≤ γ_noisy 0 + t * β_noisy)
    (hsep : ∑ s : Fin K, (γ₀ / α s) < (γ_mem - γ_noisy 0) / β_noisy) :
    let T : ℕ → ℝ := cumulativeStageTime (fun j => γ₀ / α j)
    let T_mem : ℝ := (γ_mem - γ_noisy 0) / β_noisy
    -- (a) Regime I sub-EoS invariance (C_ov = 0) for all t ≤ T_full
    (∀ t ≤ T_full, r t ≤ r_EoS ∧ S t ≤ 2 / η) ∧
    -- (b) Sub-EoS cancellation tension ceiling & O(η⁻⁴/³) holonomy pinch
    (∀ t ≤ T_full, ∀ τ_k, 0 < τ_k →
      (τ_k * lam_w ≤ S t → τ_k ≤ 2 / (η * lam_w)) ∧
      (η ^ 4 * τ_k ^ 3 * E₀ ≤ (2 * η ^ 2 * (2 / η) * (D_max / η)) ^ 2 →
        τ_k ^ 3 ≤ 16 * D_max ^ 2 / (η ^ 4 * E₀))) ∧
    (2 * D_max ^ 2 * lam_w ^ 3 / E₀ < η →
      16 * D_max ^ 2 / (η ^ 4 * E₀) < (2 / (η * lam_w)) ^ 3) ∧
    -- (c) Canonical K-stage coherent fitting window with margin retention
    (T 0 = 0 ∧
      (∀ s : Fin K, T s.val < T (s.val + 1)) ∧
      T K = ∑ s : Fin K, (γ₀ / α s) ∧
      T K < T_mem ∧
      (∀ t : ℝ, T K ≤ t → t < T_mem →
        (∀ s : Fin K, γ₀ ≤ γ_stage s t) ∧
        (2 / η_cat) * Real.exp γ₀ < 2 / (η * Real.exp (-γ₀)) ∧
        γ_noisy t < γ_mem)) := by
  intro T T_mem
  have hRegI_env := Paper.Math.DynamicEoS.regimeI_subEoS_invariance_up_to_T_env
    L η c_CE c_g R r₀ r_EoS r S hη hcCE hcg hR hr₀_nn hr₀_lt hEoS_def hr_init hr_step hS_env
  have hRegI : ∀ t ≤ T_full, r t ≤ r_EoS ∧ S t ≤ 2 / η :=
    fun t ht => hRegI_env t (le_trans ht hT_full)
  have hfit_sep := k_stage_coherent_fitting_and_noisy_separation
    hη hη_cat hγ₀ hβ_noisy α (fun j => γ₀ / α j) hα (fun _ => le_rfl) γ_stage hstage_dyn
    γ_noisy hγ_mem hnoisy_drift hsep
  have hfit_can := k_stage_coherent_fitting_canonical_window
    hη hη_cat hγ₀ hβ_noisy α hα γ_stage hstage_dyn γ_noisy hγ_mem hnoisy_drift hsep
  refine ⟨hRegI, ?_, ?_, ?_⟩
  · intro t ht τ_k hτ
    refine ⟨?_, ?_⟩
    · intro htub
      have hceil := Paper.Math.DynamicEoS.dynamic_cancellation_tension_ceiling hlam
        (show S t ≤ 2 / η + 0 by linarith [(hRegI t ht).2]) htub
      simpa [add_zero, div_div] using hceil
    · intro hpinch
      have htax := Paper.Math.DynamicEoS.dynamic_holonomy_eta_scaling_taxonomy
        (η := η) (S_max := 2 / η + 0) (C_ov := 0) (τ := τ_k) (E₀ := E₀) (lam_w := lam_w)
        (G_w := 1) (G_max := 1) (D_max := D_max) (δ_tube := 1)
        hη rfl le_rfl hτ hE₀ hlam one_pos one_pos hDmax
      have hres := htax.2.2.2.1 (by simpa [add_zero] using hpinch)
      simpa using hres
  · have htax := Paper.Math.DynamicEoS.dynamic_holonomy_eta_scaling_taxonomy
      (η := η) (S_max := 2 / η + 0) (C_ov := 0) (τ := 1) (E₀ := E₀) (lam_w := lam_w)
      (G_w := 1) (G_max := 1) (D_max := D_max) (δ_tube := 1)
      hη rfl le_rfl one_pos hE₀ hlam one_pos one_pos hDmax
    exact htax.2.2.2.2.1
  · refine ⟨cumulativeStageTime_zero _, fun s => (hfit_sep.1 s).1, hfit_can.1, hfit_can.2.1,
      hfit_can.2.2⟩

/-! ## Section 4: First-Principles `L`-Layer Gradient Envelope (`hr_step`) & 2-Subspace Frame-Rotation Leakage -/

/-- **Theorem 5C.10 (`multilayer_one_lipschitz_gradient_and_radius_step`)**:
First-principles discharge of the 1-step operator-norm envelope recursion `hr_step`
(`r_{t+1} ≤ r_t + η * c_g * R * r_t ^ L`) for an `L`-hidden-layer (`L + 1` weight layers)
`1`-Lipschitz `ReLU`-type or `tanh`-type network (`σ(0) = 0`, `|σ'| ≤ 1`) under Cross-Entropy SGD
(`‖∇_z ℓ_CE‖ ≤ c_g`):
1. Forward hidden-state norms unroll by upward induction on `ℓ` as `h_norm ℓ ≤ R * r_t ^ ℓ.val`,
   and backpropagated adjoint norms unroll by downward induction as
   `δ_norm ℓ ≤ c_g * r_t ^ (L - ℓ.val)`;
2. Multiplying the two bounds collapses the layer exponent `ℓ.val + (L - ℓ.val) = L` identically,
   yielding the uniform per-layer gradient bound `h_norm ℓ * δ_norm ℓ ≤ c_g * R * r_t ^ L` for
   every `ℓ : Fin (L + 1)` and full-network squared gradient bound
   `∑ ℓ, (h_norm ℓ * δ_norm ℓ) ^ 2 ≤ (L + 1) * (c_g * R * r_t ^ L) ^ 2`;
3. Consequently, whenever `w_op_next ℓ ≤ w_op ℓ + η * (h_norm ℓ * δ_norm ℓ)` (`0 ≤ η`), every
   next-step layer operator norm and the uniform envelope radius
   `r_next = sup_ℓ w_op_next ℓ` satisfy `r_next ≤ r_t + η * c_g * R * r_t ^ L`. -/
theorem multilayer_one_lipschitz_gradient_and_radius_step
    {L : ℕ} {w_op w_op_next h_norm δ_norm : Fin (L + 1) → ℝ}
    {r_t R c_g η : ℝ}
    (hr_t : 0 ≤ r_t) (hR : 0 ≤ R) (_hcg : 0 ≤ c_g) (hη : 0 ≤ η)
    (hw_op : ∀ ℓ : Fin (L + 1), 0 ≤ w_op ℓ ∧ w_op ℓ ≤ r_t)
    (hh_nn : ∀ ℓ : Fin (L + 1), 0 ≤ h_norm ℓ)
    (hh_init : h_norm 0 ≤ R)
    (hh_step : ∀ ℓ : Fin L, h_norm ℓ.succ ≤ w_op ℓ.castSucc * h_norm ℓ.castSucc)
    (hδ_nn : ∀ ℓ : Fin (L + 1), 0 ≤ δ_norm ℓ)
    (hδ_last : δ_norm (Fin.last L) ≤ c_g)
    (hδ_step : ∀ ℓ : Fin L, δ_norm ℓ.castSucc ≤ w_op ℓ.succ * δ_norm ℓ.succ)
    (hw_next : ∀ ℓ : Fin (L + 1), w_op_next ℓ ≤ w_op ℓ + η * (h_norm ℓ * δ_norm ℓ)) :
    let r_next : ℝ := Finset.univ.sup' Finset.univ_nonempty w_op_next
    (∀ ℓ : Fin (L + 1), h_norm ℓ ≤ R * r_t ^ ℓ.val ∧ δ_norm ℓ ≤ c_g * r_t ^ (L - ℓ.val)) ∧
    (∀ ℓ : Fin (L + 1), h_norm ℓ * δ_norm ℓ ≤ c_g * R * r_t ^ L) ∧
    (∑ ℓ : Fin (L + 1), (h_norm ℓ * δ_norm ℓ) ^ 2 ≤ ((L : ℝ) + 1) * (c_g * R * r_t ^ L) ^ 2) ∧
    (∀ ℓ : Fin (L + 1), w_op_next ℓ ≤ r_t + η * c_g * R * r_t ^ L) ∧
    r_next ≤ r_t + η * c_g * R * r_t ^ L := by
  dsimp only
  have hfwd_nat : ∀ n : ℕ, (hn : n < L + 1) → h_norm ⟨n, hn⟩ ≤ R * r_t ^ n := by
    intro n
    induction n with
    | zero =>
      intro hn
      have h0 : (⟨0, hn⟩ : Fin (L + 1)) = 0 := Fin.ext (by simp)
      rw [h0, pow_zero, mul_one]
      exact hh_init
    | succ n ih =>
      intro hn
      let j : Fin L := ⟨n, by omega⟩
      have hj_succ : j.succ = ⟨n + 1, hn⟩ := Fin.ext rfl
      have hj_cast : j.castSucc = ⟨n, by omega⟩ := Fin.ext rfl
      rw [← hj_succ]
      calc h_norm j.succ
          ≤ w_op j.castSucc * h_norm j.castSucc := hh_step j
        _ ≤ r_t * (R * r_t ^ n) :=
            mul_le_mul (hw_op j.castSucc).2 (by rw [hj_cast]; exact ih (by omega))
              (hh_nn j.castSucc) hr_t
        _ = R * r_t ^ (n + 1) := by rw [pow_succ]; ring
  have hbwd_nat : ∀ k : ℕ, (hk : k ≤ L) → δ_norm ⟨L - k, by omega⟩ ≤ c_g * r_t ^ k := by
    intro k
    induction k with
    | zero =>
      intro hk
      have hlast : (⟨L - 0, by omega⟩ : Fin (L + 1)) = Fin.last L := Fin.ext (by simp)
      rw [hlast, pow_zero, mul_one]
      exact hδ_last
    | succ k ih =>
      intro hk
      let j : Fin L := ⟨L - (k + 1), by omega⟩
      have hj_cast : j.castSucc = ⟨L - (k + 1), by omega⟩ := Fin.ext rfl
      have hj_succ : j.succ = ⟨L - k, by omega⟩ := Fin.ext (by dsimp [j]; omega)
      rw [← hj_cast]
      calc δ_norm j.castSucc
          ≤ w_op j.succ * δ_norm j.succ := hδ_step j
        _ ≤ r_t * (c_g * r_t ^ k) :=
            mul_le_mul (hw_op j.succ).2 (by rw [hj_succ]; exact ih (by omega))
              (hδ_nn j.succ) hr_t
        _ = c_g * r_t ^ (k + 1) := by rw [pow_succ]; ring
  have hpair : ∀ ℓ : Fin (L + 1),
      h_norm ℓ ≤ R * r_t ^ ℓ.val ∧ δ_norm ℓ ≤ c_g * r_t ^ (L - ℓ.val) := by
    intro ℓ
    have hf : h_norm ℓ ≤ R * r_t ^ ℓ.val := hfwd_nat ℓ.val ℓ.isLt
    have hk : L - ℓ.val ≤ L := Nat.sub_le L ℓ.val
    have hℓ_sub : (⟨L - (L - ℓ.val), by omega⟩ : Fin (L + 1)) = ℓ :=
      Fin.ext (by dsimp; have := ℓ.isLt; omega)
    have hb : δ_norm ℓ ≤ c_g * r_t ^ (L - ℓ.val) := by
      simpa [hℓ_sub] using hbwd_nat (L - ℓ.val) hk
    exact ⟨hf, hb⟩
  have hgrad : ∀ ℓ : Fin (L + 1), h_norm ℓ * δ_norm ℓ ≤ c_g * R * r_t ^ L := by
    intro ℓ
    have hf := (hpair ℓ).1
    have hb := (hpair ℓ).2
    have hR_pow_nn : 0 ≤ R * r_t ^ ℓ.val := mul_nonneg hR (pow_nonneg hr_t ℓ.val)
    have hexp : ℓ.val + (L - ℓ.val) = L := by omega
    calc h_norm ℓ * δ_norm ℓ
        ≤ (R * r_t ^ ℓ.val) * (c_g * r_t ^ (L - ℓ.val)) :=
          mul_le_mul hf hb (hδ_nn ℓ) hR_pow_nn
      _ = c_g * R * (r_t ^ ℓ.val * r_t ^ (L - ℓ.val)) := by ring
      _ = c_g * R * r_t ^ (ℓ.val + (L - ℓ.val)) := by rw [← pow_add]
      _ = c_g * R * r_t ^ L := by rw [hexp]
  have hsum_sq :
      ∑ ℓ : Fin (L + 1), (h_norm ℓ * δ_norm ℓ) ^ 2 ≤
        ((L : ℝ) + 1) * (c_g * R * r_t ^ L) ^ 2 := by
    calc ∑ ℓ : Fin (L + 1), (h_norm ℓ * δ_norm ℓ) ^ 2
        ≤ ∑ _ℓ : Fin (L + 1), (c_g * R * r_t ^ L) ^ 2 := by
          refine Finset.sum_le_sum fun ℓ _ => ?_
          have hprod_nn : 0 ≤ h_norm ℓ * δ_norm ℓ := mul_nonneg (hh_nn ℓ) (hδ_nn ℓ)
          exact pow_le_pow_left₀ hprod_nn (hgrad ℓ) 2
      _ = ((L : ℝ) + 1) * (c_g * R * r_t ^ L) ^ 2 := by
          simp [Finset.sum_const, Nat.cast_add, Nat.cast_one]
  have hnext_layer : ∀ ℓ : Fin (L + 1), w_op_next ℓ ≤ r_t + η * c_g * R * r_t ^ L := by
    intro ℓ
    have hw := (hw_op ℓ).2
    have hηg : η * (h_norm ℓ * δ_norm ℓ) ≤ η * (c_g * R * r_t ^ L) :=
      mul_le_mul_of_nonneg_left (hgrad ℓ) hη
    linarith [hw_next ℓ]
  have hr_next : Finset.univ.sup' Finset.univ_nonempty w_op_next ≤
      r_t + η * c_g * R * r_t ^ L :=
    Finset.sup'_le _ _ fun ℓ _ => hnext_layer ℓ
  exact ⟨hpair, hgrad, hsum_sq, hnext_layer, hr_next⟩

/-- Exact operator-norm bound `‖(a a^⊤ - b b^⊤) x‖ ≤ ‖x‖ * ‖b - a‖` for unit vectors `a, b`
in any real inner-product space (Bessel decomposition on the orthogonal pair `a + b`, `a - b`). -/
private lemma rank_one_proj_diff_norm_le
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (x a b : V) (ha : ‖a‖ = 1) (hb : ‖b‖ = 1) :
    ‖inner ℝ x a • a - inner ℝ x b • b‖ ≤ ‖x‖ * ‖b - a‖ := by
  set u : V := a + b
  set v : V := a - b
  have horth_uv : inner ℝ u v = 0 := by
    simp only [u, v, inner_add_left, inner_sub_right, real_inner_self_eq_norm_sq, ha, hb]
    linarith [real_inner_comm a b]
  have horth_vu : inner ℝ v u = 0 := by
    rw [real_inner_comm]; exact horth_uv
  have hsum_uv : ‖u‖ ^ 2 + ‖v‖ ^ 2 = 4 := by
    have h1 : ‖a + b‖ ^ 2 = ‖a‖ ^ 2 + 2 * inner ℝ a b + ‖b‖ ^ 2 := norm_add_sq_real a b
    have h2 : ‖a - b‖ ^ 2 = ‖a‖ ^ 2 - 2 * inner ℝ a b + ‖b‖ ^ 2 := norm_sub_sq_real a b
    simp only [u, v]
    rw [h1, h2, ha, hb]
    ring
  have h2diff : (2 : ℝ) • (inner ℝ x a • a - inner ℝ x b • b) =
      inner ℝ x u • v + inner ℝ x v • u := by
    simp only [u, v, inner_add_right, inner_sub_right, add_smul, sub_smul, smul_add, smul_sub,
      smul_smul]
    module
  have h4sq : 4 * ‖inner ℝ x a • a - inner ℝ x b • b‖ ^ 2 =
      (inner ℝ x u) ^ 2 * ‖v‖ ^ 2 + (inner ℝ x v) ^ 2 * ‖u‖ ^ 2 := by
    have hlhs : ‖(2 : ℝ) • (inner ℝ x a • a - inner ℝ x b • b)‖ ^ 2 =
        4 * ‖inner ℝ x a • a - inner ℝ x b • b‖ ^ 2 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      ring
    rw [← hlhs, h2diff, norm_add_sq_real, inner_smul_left, inner_smul_right, horth_vu]
    simp only [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, mul_zero]
    ring
  have hbessel :
      (inner ℝ x u) ^ 2 * ‖v‖ ^ 2 + (inner ℝ x v) ^ 2 * ‖u‖ ^ 2 ≤ 4 * ‖x‖ ^ 2 * ‖v‖ ^ 2 := by
    by_cases hu0 : u = 0
    · simp [hu0]; positivity
    · by_cases hv0 : v = 0
      · simp [hv0]
      · have hA : 0 < ‖u‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hu0)
        have hB : 0 < ‖v‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hv0)
        set A : ℝ := ‖u‖ ^ 2
        set B : ℝ := ‖v‖ ^ 2
        let w : V := (A * B) • x - (B * inner ℝ x u) • u - (A * inner ℝ x v) • v
        have hw_nn : 0 ≤ inner ℝ w w := real_inner_self_nonneg
        have hw_exp : inner ℝ w w =
            A * B * (A * B * ‖x‖ ^ 2 - (inner ℝ x u) ^ 2 * B - (inner ℝ x v) ^ 2 * A) := by
          simp only [w, inner_sub_left, inner_sub_right, inner_smul_left, inner_smul_right,
            real_inner_self_eq_norm_sq, horth_uv, horth_vu, RCLike.conj_to_real]
          rw [real_inner_comm x u, real_inner_comm x v]
          dsimp only [A, B]
          ring
        rw [hw_exp] at hw_nn
        have hAB_pos : 0 < A * B := mul_pos hA hB
        have hcore : 0 ≤ A * B * ‖x‖ ^ 2 - (inner ℝ x u) ^ 2 * B - (inner ℝ x v) ^ 2 * A :=
          nonneg_of_mul_nonneg_right hw_nn hAB_pos
        have hA_le4 : A ≤ 4 := by linarith
        nlinarith [sq_nonneg ‖x‖]
  have hsq_le : ‖inner ℝ x a • a - inner ℝ x b • b‖ ^ 2 ≤ (‖x‖ * ‖b - a‖) ^ 2 := by
    have hv_norm : ‖v‖ = ‖b - a‖ := norm_sub_rev a b
    have h1 : 4 * ‖inner ℝ x a • a - inner ℝ x b • b‖ ^ 2 ≤ 4 * (‖x‖ * ‖b - a‖) ^ 2 := by
      rw [h4sq, ← hv_norm]
      linarith
    linarith
  have hrhs_nn : 0 ≤ ‖x‖ * ‖b - a‖ := mul_nonneg (norm_nonneg x) (norm_nonneg (b - a))
  nlinarith [norm_nonneg (inner ℝ x a • a - inner ℝ x b • b)]

/-- **Theorem 5C.11 (`two_subspace_frame_rotation_leakage_bound`)**:
Exact discrete-time 2-subspace frame-rotation kinematics and leakage bounds in any real
inner-product space `V` (Proposition 1 of `2026-12-09-multilayer-global-eos-reduction.md`).
Given `δθ_next = z_t + u_t • v_t - η • g_t` with `inner ℝ z_t v_t = 0` and unit top eigenvectors
`‖v_t‖ = 1`, `‖v_next‖ = 1`, define `u_next := inner ℝ δθ_next v_next` and
`z_next := δθ_next - u_next • v_next`. Then:
(a) `δθ_next = z_next + u_next • v_next` with exact orthogonality `inner ℝ z_next v_next = 0`;
(b) the fast EoS coordinate leakage satisfies
    `|u_next - (u_t - η * inner ℝ g_t v_t)| = |inner ℝ δθ_next (v_next - v_t)| ≤ ‖δθ_next‖ * ‖v_next - v_t‖`;
(c) the transverse bulk/valley leakage relative to `P_⊥(t) g_t = g_t - inner ℝ g_t v_t • v_t`
    satisfies `‖z_next - (z_t - η • (g_t - inner ℝ g_t v_t • v_t))‖ ≤ ‖δθ_next‖ * ‖v_next - v_t‖`. -/
theorem two_subspace_frame_rotation_leakage_bound
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    {z_t v_t v_next g_t δθ_next : V} {u_t η : ℝ}
    (hδθ : δθ_next = z_t + u_t • v_t - η • g_t)
    (horth : inner ℝ z_t v_t = 0)
    (hv_t : ‖v_t‖ = 1)
    (hv_next : ‖v_next‖ = 1) :
    let u_next : ℝ := inner ℝ δθ_next v_next
    let z_next : V := δθ_next - u_next • v_next
    (δθ_next = z_next + u_next • v_next ∧ inner ℝ z_next v_next = 0) ∧
    (|u_next - (u_t - η * inner ℝ g_t v_t)| = |inner ℝ δθ_next (v_next - v_t)| ∧
      |inner ℝ δθ_next (v_next - v_t)| ≤ ‖δθ_next‖ * ‖v_next - v_t‖) ∧
    ‖z_next - (z_t - η • (g_t - inner ℝ g_t v_t • v_t))‖ ≤ ‖δθ_next‖ * ‖v_next - v_t‖ := by
  dsimp only
  have hinner_vt_self : inner ℝ v_t v_t = 1 := by
    rw [real_inner_self_eq_norm_sq, hv_t, one_pow]
  have hinner_vnext_self : inner ℝ v_next v_next = 1 := by
    rw [real_inner_self_eq_norm_sq, hv_next, one_pow]
  have hproj_t : inner ℝ δθ_next v_t = u_t - η * inner ℝ g_t v_t := by
    rw [hδθ, inner_sub_left, inner_add_left, inner_smul_left, inner_smul_left, horth,
      hinner_vt_self]
    simp only [RCLike.conj_to_real]
    ring
  have hdecomp : δθ_next = (δθ_next - inner ℝ δθ_next v_next • v_next) +
      inner ℝ δθ_next v_next • v_next := by
    abel
  have horth_next : inner ℝ (δθ_next - inner ℝ δθ_next v_next • v_next) v_next = 0 := by
    rw [inner_sub_left, inner_smul_left, hinner_vnext_self]
    simp only [RCLike.conj_to_real]
    ring
  have hu_diff :
      inner ℝ δθ_next v_next - (u_t - η * inner ℝ g_t v_t) =
        inner ℝ δθ_next (v_next - v_t) := by
    rw [← hproj_t, ← inner_sub_right]
  have hu_le : |inner ℝ δθ_next (v_next - v_t)| ≤ ‖δθ_next‖ * ‖v_next - v_t‖ :=
    abs_real_inner_le_norm δθ_next (v_next - v_t)
  have hz_diff :
      (δθ_next - inner ℝ δθ_next v_next • v_next) -
          (z_t - η • (g_t - inner ℝ g_t v_t • v_t)) =
        inner ℝ δθ_next v_t • v_t - inner ℝ δθ_next v_next • v_next := by
    rw [hproj_t, hδθ]
    module
  have hz_le :
      ‖(δθ_next - inner ℝ δθ_next v_next • v_next) -
          (z_t - η • (g_t - inner ℝ g_t v_t • v_t))‖ ≤
        ‖δθ_next‖ * ‖v_next - v_t‖ := by
    rw [hz_diff]
    exact rank_one_proj_diff_norm_le δθ_next v_t v_next hv_t hv_next
  exact ⟨⟨hdecomp, horth_next⟩, ⟨congrArg abs hu_diff, hu_le⟩, hz_le⟩

end
end
end Paper.Math.Splitting.Multistage
