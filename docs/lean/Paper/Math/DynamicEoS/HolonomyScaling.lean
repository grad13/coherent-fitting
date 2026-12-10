module

public import Paper.Math.DynamicEoS.HolonomyScalingCore
import Mathlib.Tactic

/-!
# Chapter 5 — Theorem 5B.6/5B.7 Dynamic EoS Assembly & Fixed-Radius Sub-EoS Confinement
-/

namespace Paper.Math.DynamicEoS

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 4: Theorem 5B.6 — End-to-End Dynamic EoS & Holonomy Confinement from `t = 0` -/

/-- **Theorem 5B.6 (End-to-End Dynamic EoS Ceiling & Holonomy Confinement from `t = 0`)**:
Assembles Lemmas 5B.1–5B.5 into a single theorem starting from `t = 0`:
1. **Regime I**: For all `t ≤ T_env`, `r t ≤ r_EoS` and `S t ≤ 2 / η`.
2. **Regime II**: Every excursion above `2 / η + δ` returns within `K₁ + K₂` steps, and for
   all `t : ℕ`, `S t ≤ 2 / η + C_ov` where `C_ov = δ + (K₁ + 1) * η * γ_ps`.
3. **Dynamic Cancellation Tension**: On any step where `τ_k * lam_w ≤ S t`,
   `τ_k ≤ (2 / η + C_ov) / lam_w`.
4. **Dynamic Holonomy Pinch (H3 & H4)**: Under step-diameter bound `G_max = D_max / η` or
   tubular confinement `‖[T₁, T₂]‖ ≤ 2 * δ_tube`, the exact `O(η⁻⁴/³)` pinch holds and
   strictly beats EoS `O(η⁻¹)` for large `η`. -/
theorem theorem_5B_6_end_to_end_dynamic_eos_holonomy_from_t0
    (L : ℕ) (η c_CE c_g R r₀ r_EoS δ γ_ps c₃ E_min E_sat lam_w E₀ D_max δ_tube : ℝ)
    (K₁ K₂ : ℕ) (r S E : ℕ → ℝ)
    (hη : 0 < η) (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < r_EoS)
    (hEoS_def : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η)
    (hr_init : r 0 = r₀)
    (hr_step : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L)
    (hS_env : ∀ t, S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L))
    (hδ : 0 < δ) (hγ : 0 ≤ γ_ps) (hc₃ : 0 < c₃)
    (hEmin : 0 < E_min) (hE_le : E_min ≤ E_sat)
    (hμ : 0 < c₃ * E_sat - γ_ps)
    (hK₁ : E_sat ≤ (1 + η * δ) ^ K₁ * E_min)
    (hK₂ : ((K₁ : ℝ) + 1) * γ_ps ≤ (K₂ : ℝ) * (c₃ * E_sat - γ_ps))
    (hE_nn : ∀ t, 0 ≤ E t)
    (hH1 : ∀ t, S (t + 1) ≤ S t + η * γ_ps - η * c₃ * E t)
    (hH2 : ∀ t, S t ≤ 2 / η + δ → 2 / η + δ < S (t + 1) → E_min ≤ E (t + 1))
    (hH3 : ∀ t, 2 / η + δ < S t → E_min ≤ E t →
      min ((1 + η * δ) * E t) E_sat ≤ E (t + 1))
    (hlam : 0 < lam_w) (hE₀ : 0 < E₀) (hDmax : 0 < D_max) :
    -- (1) Regime I: sub-EoS invariance for all t ≤ T_env
    (∀ t ≤ Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L)),
      r t ≤ r_EoS ∧ S t ≤ 2 / η) ∧
    -- (2) Regime II: finite-time excursion return & uniform all-time dynamic EoS ceiling
    (∀ t₀, 1 ≤ t₀ → S (t₀ - 1) ≤ 2 / η + δ → 2 / η + δ < S t₀ →
      ∃ k ≤ K₁ + K₂, 1 ≤ k ∧ S (t₀ + k) ≤ 2 / η + δ) ∧
    (∀ t, S t ≤ 2 / η + (δ + ((K₁ : ℝ) + 1) * η * γ_ps)) ∧
    -- (3) Dynamic cancellation tension ceiling
    (∀ t τ_k, τ_k * lam_w ≤ S t →
      τ_k ≤ (2 / η + (δ + ((K₁ : ℝ) + 1) * η * γ_ps)) / lam_w) ∧
    -- (4) Dynamic H3 & H4 holonomy O(η⁻⁴/³) pinch and H4 strict improvement over EoS
    (∀ τ_k, 0 < τ_k →
      (η ^ 4 * τ_k ^ 3 * E₀ ≤
        (2 * η ^ 2 * (2 / η + (δ + ((K₁ : ℝ) + 1) * η * γ_ps)) * (D_max / η)) ^ 2 →
        τ_k ^ 3 ≤ 16 * D_max ^ 2 * (1 + (δ + ((K₁ : ℝ) + 1) * η * γ_ps) * η / 2) ^ 2 /
          (η ^ 4 * E₀)) ∧
      (δ_tube ^ 2 * lam_w ^ 3 / (2 * E₀) < η →
        4 * δ_tube ^ 2 / (η ^ 4 * E₀) < (2 / (η * lam_w)) ^ 3)) := by
  have hRegI := regimeI_subEoS_invariance_up_to_T_env L η c_CE c_g R r₀ r_EoS r S
    hη hcCE hcg hR hr₀_nn hr₀_lt hEoS_def hr_init hr_step hS_env
  have hS0 : S 0 ≤ 2 / η + δ := by
    have h0 := (hRegI 0 (Nat.zero_le _)).2
    linarith
  obtain ⟨hRet, hCeil⟩ := dynamic_eos_finite_return_and_uniform_ceiling
    S E η δ γ_ps c₃ E_min E_sat K₁ K₂ hη hδ hγ hc₃ hEmin hE_le hμ hK₁ hK₂
    hE_nn hS0 hH1 hH2 hH3
  have hCeil' : ∀ t, S t ≤ 2 / η + (δ + ((K₁ : ℝ) + 1) * η * γ_ps) := fun t => by
    linarith [hCeil t]
  refine ⟨hRegI, hRet, hCeil', ?_, ?_⟩
  · intro t τ_k htub
    exact dynamic_cancellation_tension_ceiling hlam (hCeil' t) htub
  · intro τ_k hτ
    have hCov_nn : 0 ≤ δ + ((K₁ : ℝ) + 1) * η * γ_ps := by positivity
    have htax := dynamic_holonomy_eta_scaling_taxonomy
      (η := η) (S_max := 2 / η + (δ + ((K₁ : ℝ) + 1) * η * γ_ps))
      (C_ov := δ + ((K₁ : ℝ) + 1) * η * γ_ps) (τ := τ_k) (E₀ := E₀) (lam_w := lam_w)
      (G_w := 1) (G_max := 1) (D_max := D_max) (δ_tube := δ_tube)
      hη rfl hCov_nn hτ hE₀ hlam one_pos one_pos hDmax
    exact ⟨htax.2.2.2.1, htax.2.2.2.2.2⟩

/-! ## Section 5: Microscopic C^3/C^4 Derivation of `(H1)` and `r_EoS` Displacement Cancellation -/

/-- **Microscopic C^3/C^4 Damian–Nichani–Lee Taylor Step → `(H1)`**:
From the 3rd-order Taylor step expansion around the valley projection `θ̄ t = θ t - x t • u t`
with `E t = (x t)^2`, cancels the `Θ(η⁻¹)` kinetic `D^2 S(u, u)` term via
`|η * lam₁ t - 2| ≤ η * Δ_EoS`, absorbs any linear cubic asymmetry `|err_lin t| ≤ A_asym * √(E t)`
by Young's inequality, and derives `(H1)` with `O(1)` self-stabilization coefficient
`c₃ = c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2`. -/
theorem microscopic_c3_taylor_implies_hH1
    (S E lam₁ D2S_uu gradS_sq err_lin err_cub : ℕ → ℝ)
    (η γ_ps0 A_asym Δ_EoS L_S2 c₃_raw : ℝ)
    (hη : 0 < η) (hΔ : 0 ≤ Δ_EoS) (_hLS2 : 0 ≤ L_S2) (hc₃_raw : 0 < c₃_raw)
    (hE_nn : ∀ t, 0 ≤ E t)
    (hStep : ∀ t, S (t + 1) - S t ≤
      η * γ_ps0
      + η * err_lin t
      - η * (gradS_sq t / 2) * E t
      + η * (lam₁ t * (η * lam₁ t - 2) / 2) * D2S_uu t * E t
      + η * err_cub t)
    (hEoS_band : ∀ t, 0 ≤ lam₁ t ∧ lam₁ t ≤ 2 / η + Δ_EoS ∧ |η * lam₁ t - 2| ≤ η * Δ_EoS)
    (hD2S : ∀ t, |D2S_uu t| ≤ L_S2)
    (hLin : ∀ t, |err_lin t| ≤ A_asym * Real.sqrt (E t))
    (hCub : ∀ t, err_cub t ≤ (gradS_sq t / 2 - c₃_raw) * E t) :
    ∀ t, S (t + 1) ≤ S t + η * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw))
      - η * (c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2) * E t := by
  intro t
  have hEt := hE_nn t
  have hsq : (Real.sqrt (E t)) ^ 2 = E t := Real.sq_sqrt hEt
  have h2c : (0 : ℝ) < 2 * c₃_raw := by positivity
  have hYoung_mul : 2 * c₃_raw * (A_asym * Real.sqrt (E t)) ≤
      A_asym ^ 2 + c₃_raw ^ 2 * E t := by
    nlinarith [sq_nonneg (A_asym - c₃_raw * Real.sqrt (E t)), hsq]
  have hYoung : A_asym * Real.sqrt (E t) ≤
      A_asym ^ 2 / (2 * c₃_raw) + (c₃_raw / 2) * E t := by
    have hEq : A_asym ^ 2 / (2 * c₃_raw) + (c₃_raw / 2) * E t =
        (A_asym ^ 2 + c₃_raw ^ 2 * E t) / (2 * c₃_raw) := by
      field_simp
    rw [hEq, le_div_iff₀ h2c]
    linarith [hYoung_mul]
  have hlin_ub : err_lin t ≤ A_asym ^ 2 / (2 * c₃_raw) + (c₃_raw / 2) * E t :=
    le_trans (le_trans (le_abs_self _) (hLin t)) hYoung
  obtain ⟨hlam_nn, hlam_ub, hband⟩ := hEoS_band t
  have hD2S_abs : |(lam₁ t * (η * lam₁ t - 2) / 2) * D2S_uu t| ≤
      Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2 := by
    have h1 : |lam₁ t * (η * lam₁ t - 2) / 2| = lam₁ t * |η * lam₁ t - 2| / 2 := by
      rw [abs_div, abs_mul, abs_of_nonneg hlam_nn, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have h2 : lam₁ t * |η * lam₁ t - 2| / 2 ≤ (2 / η + Δ_EoS) * (η * Δ_EoS) / 2 := by
      have hmul : lam₁ t * |η * lam₁ t - 2| ≤ (2 / η + Δ_EoS) * (η * Δ_EoS) :=
        mul_le_mul hlam_ub hband (abs_nonneg _) (by positivity)
      linarith
    have h3 : (2 / η + Δ_EoS) * (η * Δ_EoS) / 2 = Δ_EoS * (1 + η * Δ_EoS / 2) := by
      field_simp
    rw [abs_mul, h1]
    calc (lam₁ t * |η * lam₁ t - 2| / 2) * |D2S_uu t|
        ≤ ((2 / η + Δ_EoS) * (η * Δ_EoS) / 2) * L_S2 :=
          mul_le_mul h2 (hD2S t) (abs_nonneg _) (by positivity)
      _ = Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2 := by rw [h3]
  have hD2S_ub : (lam₁ t * (η * lam₁ t - 2) / 2) * D2S_uu t ≤
      Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2 :=
    le_trans (le_abs_self _) hD2S_abs
  have hD2S_E : (lam₁ t * (η * lam₁ t - 2) / 2) * D2S_uu t * E t ≤
      Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2 * E t :=
    mul_le_mul_of_nonneg_right hD2S_ub hEt
  have hst := hStep t
  have hcb := hCub t
  nlinarith

/-- **`r_EoS` Step-Displacement Cancellation**:
At the sub-EoS envelope radius `r_EoS` defined by `c_CE * (L + 1) * R^2 * r_EoS^(2 * L) = 2 / η`,
the factors `(L + 1)`, `R`, and `r_EoS^L` cancel identically in the squared full-network step
displacement, yielding `(η * √(L + 1) * c_g * R * r_EoS^L)^2 = 2 * η * c_g^2 / c_CE = O(η)`. -/
theorem tanh_rEoS_step_displacement_cancellation
    (L : ℕ) (η c_CE c_g R r_EoS : ℝ)
    (hη : 0 < η) (hcCE : 0 < c_CE) (_hcg : 0 < c_g) (_hR : 0 < R) (_hrEoS : 0 ≤ r_EoS)
    (hEoS_def : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η) :
    (η * Real.sqrt ((L : ℝ) + 1) * c_g * R * r_EoS ^ L) ^ 2 =
      2 * η * c_g ^ 2 / c_CE := by
  have hL_nn : (0 : ℝ) ≤ (L : ℝ) + 1 := by positivity
  have hsqrt : Real.sqrt ((L : ℝ) + 1) ^ 2 = (L : ℝ) + 1 := Real.sq_sqrt hL_nn
  have hpow : (r_EoS ^ L) ^ 2 = r_EoS ^ (2 * L) := by
    rw [← pow_mul]; ring_nf
  have hmul : c_CE * (η * Real.sqrt ((L : ℝ) + 1) * c_g * R * r_EoS ^ L) ^ 2 =
      2 * η * c_g ^ 2 := by
    calc c_CE * (η * Real.sqrt ((L : ℝ) + 1) * c_g * R * r_EoS ^ L) ^ 2
        = η ^ 2 * c_g ^ 2 * (c_CE * Real.sqrt ((L : ℝ) + 1) ^ 2 * R ^ 2 * (r_EoS ^ L) ^ 2) := by
          ring
      _ = η ^ 2 * c_g ^ 2 * (c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L)) := by
          rw [hsqrt, hpow]
      _ = η ^ 2 * c_g ^ 2 * (2 / η) := by rw [hEoS_def]
      _ = 2 * η * c_g ^ 2 := by field_simp
  exact (eq_div_iff hcCE.ne').mpr (by linarith [hmul])

/-- **Theorem 5B.7 (Microscopic C^3/C^4 End-to-End Dynamic EoS & Holonomy from `t = 0`)**:
Plugs `microscopic_c3_taylor_implies_hH1` directly into
`theorem_5B_6_end_to_end_dynamic_eos_holonomy_from_t0` so that `(H1)` is derived from the
microscopic `C^3`/`C^4` Taylor step rather than assumed directly. -/
theorem theorem_5B_7_microscopic_c3_dynamic_eos_holonomy
    (L : ℕ) (η c_CE c_g R r₀ r_EoS δ γ_ps0 A_asym Δ_EoS L_S2 c₃_raw
      E_min E_sat lam_w E₀ D_max δ_tube : ℝ)
    (K₁ K₂ : ℕ) (r S E lam₁ D2S_uu gradS_sq err_lin err_cub : ℕ → ℝ)
    (hη : 0 < η) (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < r_EoS)
    (hEoS_def : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η)
    (hr_init : r 0 = r₀)
    (hr_step : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L)
    (hS_env : ∀ t, S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L))
    (hδ : 0 < δ) (hγ₀ : 0 ≤ γ_ps0) (hΔ : 0 ≤ Δ_EoS) (hLS2 : 0 ≤ L_S2) (hc₃_raw : 0 < c₃_raw)
    (hc₃ : 0 < c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2)
    (hEmin : 0 < E_min) (hE_le : E_min ≤ E_sat)
    (hμ : 0 < (c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2) * E_sat -
      (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)))
    (hK₁ : E_sat ≤ (1 + η * δ) ^ K₁ * E_min)
    (hK₂ : ((K₁ : ℝ) + 1) * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)) ≤
      (K₂ : ℝ) * ((c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2) * E_sat -
        (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw))))
    (hE_nn : ∀ t, 0 ≤ E t)
    (hStep : ∀ t, S (t + 1) - S t ≤
      η * γ_ps0
      + η * err_lin t
      - η * (gradS_sq t / 2) * E t
      + η * (lam₁ t * (η * lam₁ t - 2) / 2) * D2S_uu t * E t
      + η * err_cub t)
    (hEoS_band : ∀ t, 0 ≤ lam₁ t ∧ lam₁ t ≤ 2 / η + Δ_EoS ∧ |η * lam₁ t - 2| ≤ η * Δ_EoS)
    (hD2S : ∀ t, |D2S_uu t| ≤ L_S2)
    (hLin : ∀ t, |err_lin t| ≤ A_asym * Real.sqrt (E t))
    (hCub : ∀ t, err_cub t ≤ (gradS_sq t / 2 - c₃_raw) * E t)
    (hH2 : ∀ t, S t ≤ 2 / η + δ → 2 / η + δ < S (t + 1) → E_min ≤ E (t + 1))
    (hH3 : ∀ t, 2 / η + δ < S t → E_min ≤ E t →
      min ((1 + η * δ) * E t) E_sat ≤ E (t + 1))
    (hlam : 0 < lam_w) (hE₀ : 0 < E₀) (hDmax : 0 < D_max) :
    (∀ t ≤ Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L)),
      r t ≤ r_EoS ∧ S t ≤ 2 / η) ∧
    (∀ t₀, 1 ≤ t₀ → S (t₀ - 1) ≤ 2 / η + δ → 2 / η + δ < S t₀ →
      ∃ k ≤ K₁ + K₂, 1 ≤ k ∧ S (t₀ + k) ≤ 2 / η + δ) ∧
    (∀ t, S t ≤ 2 / η + (δ + ((K₁ : ℝ) + 1) * η * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)))) ∧
    (∀ t τ_k, τ_k * lam_w ≤ S t →
      τ_k ≤ (2 / η + (δ + ((K₁ : ℝ) + 1) * η * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)))) / lam_w) ∧
    (∀ τ_k, 0 < τ_k →
      (η ^ 4 * τ_k ^ 3 * E₀ ≤
        (2 * η ^ 2 * (2 / η + (δ + ((K₁ : ℝ) + 1) * η * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)))) *
          (D_max / η)) ^ 2 →
        τ_k ^ 3 ≤ 16 * D_max ^ 2 *
          (1 + (δ + ((K₁ : ℝ) + 1) * η * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw))) * η / 2) ^ 2 /
          (η ^ 4 * E₀)) ∧
      (δ_tube ^ 2 * lam_w ^ 3 / (2 * E₀) < η →
        4 * δ_tube ^ 2 / (η ^ 4 * E₀) < (2 / (η * lam_w)) ^ 3)) := by
  have hγ : 0 ≤ γ_ps0 + A_asym ^ 2 / (2 * c₃_raw) := by positivity
  have hH1 : ∀ t, S (t + 1) ≤ S t + η * (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw)) -
      η * (c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2) * E t :=
    microscopic_c3_taylor_implies_hH1 S E lam₁ D2S_uu gradS_sq err_lin err_cub
      η γ_ps0 A_asym Δ_EoS L_S2 c₃_raw hη hΔ hLS2 hc₃_raw hE_nn
      hStep hEoS_band hD2S hLin hCub
  exact theorem_5B_6_end_to_end_dynamic_eos_holonomy_from_t0
    L η c_CE c_g R r₀ r_EoS δ (γ_ps0 + A_asym ^ 2 / (2 * c₃_raw))
    (c₃_raw / 2 - Δ_EoS * (1 + η * Δ_EoS / 2) * L_S2) E_min E_sat lam_w E₀ D_max δ_tube
    K₁ K₂ r S E hη hcCE hcg hR hr₀_nn hr₀_lt hEoS_def hr_init hr_step hS_env
    hδ hγ hc₃ hEmin hE_le hμ hK₁ hK₂ hE_nn hH1 hH2 hH3 hlam hE₀ hDmax

/-! ## Section 6: Fixed-Radius Sub-EoS Confinement & Exact `C^∞` Curvature-Attenuating Witness -/

/-- **Fixed-Radius Sub-EoS Confinement** (without oscillation hypotheses `hH1`–`hH3`):
For any fixed radius `r_star > r₀` and any step size `0 < η ≤ 2 / (c_CE * (L + 1) * R^2 * r_star^(2L))`,
every step `t` up to physical horizon `t * η ≤ (r_star - r₀) / (c_g * R * r_star^L)` satisfies
`r t ≤ r_star`, `S t ≤ 2 / η` (`C_ov = 0`), and tubular holonomy `O(η⁻⁴/³)` pinching. -/
theorem subEoS_first_principles_confinement
    (L : ℕ) (η c_CE c_g R r₀ r_star δ_tube E₀ : ℝ) (r S : ℕ → ℝ)
    (hη : 0 < η) (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < r_star)
    (hη_sub : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_star ^ (2 * L) ≤ 2 / η)
    (hinit : r 0 = r₀)
    (hstep : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L)
    (hS_env : ∀ t, S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L))
    (hE₀ : 0 < E₀) :
    ∀ t : ℕ, (t : ℝ) * (η * c_g * R * r_star ^ L) ≤ r_star - r₀ →
      r t ≤ r_star ∧ S t ≤ 2 / η ∧
      (∀ τ_k : ℝ, η ^ 4 * τ_k ^ 3 * E₀ ≤ 4 * δ_tube ^ 2 →
        τ_k ^ 3 ≤ 4 * δ_tube ^ 2 / (η ^ 4 * E₀)) := by
  have hr_pos : 0 < r_star := lt_of_le_of_lt hr₀_nn hr₀_lt
  have hlin : ∀ t : ℕ, (t : ℝ) * (η * c_g * R * r_star ^ L) ≤ r_star - r₀ →
      r t ≤ r₀ + (t : ℝ) * (η * c_g * R * r_star ^ L) := by
    intro t
    induction t with
    | zero => intro _; simp [hinit]
    | succ t ih =>
      intro ht
      have hcast : ((t + 1 : ℕ) : ℝ) = (t : ℝ) + 1 := by push_cast; ring
      rw [hcast] at ht ⊢
      have ht_prev : (t : ℝ) * (η * c_g * R * r_star ^ L) ≤ r_star - r₀ := by
        have : 0 < η * c_g * R * r_star ^ L := by positivity
        nlinarith
      have hrt_le : r t ≤ r_star := by linarith [ih ht_prev]
      have hpow : (r t) ^ L ≤ r_star ^ L := pow_le_pow_left₀ (hstep t).1 hrt_le L
      have hmul : η * c_g * R * (r t) ^ L ≤ η * c_g * R * r_star ^ L :=
        mul_le_mul_of_nonneg_left hpow (by positivity)
      linarith [(hstep t).2, ih ht_prev]
  intro t ht
  have hrt_le : r t ≤ r_star := by linarith [hlin t ht]
  have hpow2L : (r t) ^ (2 * L) ≤ r_star ^ (2 * L) :=
    pow_le_pow_left₀ (hstep t).1 hrt_le (2 * L)
  have hS_le : S t ≤ 2 / η := by
    calc S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L) := hS_env t
      _ ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * r_star ^ (2 * L) :=
          mul_le_mul_of_nonneg_left hpow2L (by positivity)
      _ ≤ 2 / η := hη_sub
  refine ⟨hrt_le, hS_le, fun τ_k hhol => ?_⟩
  rw [le_div_iff₀ (by positivity : 0 < η ^ 4 * E₀)]
  linarith

/-- Elementary log lower bound `x / (1 + x) ≤ log (1 + x)` for `x ≥ 0`. -/
lemma real_log_one_add_ge_div {x : ℝ} (hx : 0 ≤ x) :
    x / (1 + x) ≤ Real.log (1 + x) := by
  have h1x : 0 < 1 + x := by linarith
  have hexp : 1 / (1 + x) ≤ Real.exp (-(x / (1 + x))) := by
    have h1 : 1 - x / (1 + x) = 1 / (1 + x) := by field_simp; ring
    linarith [Real.add_one_le_exp (-(x / (1 + x)))]
  have hexp_pos : Real.exp (x / (1 + x)) ≤ 1 + x := by
    have hmul := mul_le_mul_of_nonneg_left hexp (Real.exp_pos (x / (1 + x))).le
    have hcancel : Real.exp (x / (1 + x)) * Real.exp (-(x / (1 + x))) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    rw [hcancel] at hmul
    have h1x_ne : 1 + x ≠ 0 := h1x.ne'
    calc Real.exp (x / (1 + x))
        = Real.exp (x / (1 + x)) * (1 / (1 + x) * (1 + x)) := by field_simp
      _ = (Real.exp (x / (1 + x)) * (1 / (1 + x))) * (1 + x) := by ring
      _ ≤ 1 * (1 + x) := mul_le_mul_of_nonneg_right hmul h1x.le
      _ = 1 + x := one_mul _
  calc x / (1 + x) = Real.log (Real.exp (x / (1 + x))) := (Real.log_exp _).symm
    _ ≤ Real.log (1 + x) := Real.log_le_log (Real.exp_pos _) hexp_pos

/-- Exact `(H1)` curvature descent for the smooth attenuating-curvature `C^∞` witness
`S_{t+1} = S_t + η α_gps - η (‖α‖² / (2κ)) log(1 + κ E_t)` on the invariant tube `κ E_t ≤ ε₂`. -/
theorem smooth_eos_log_hH1
    {S_t S_next η α_gps α_norm_sq κ E_t ε₂ : ℝ}
    (hη : 0 < η) (hα_sq : 0 ≤ α_norm_sq) (hκ : 0 < κ) (hE_nn : 0 ≤ E_t)
    (hε₂_nn : 0 ≤ ε₂) (hE_ub : κ * E_t ≤ ε₂)
    (hS_eq : S_next = S_t + η * α_gps - η * (α_norm_sq / (2 * κ)) * Real.log (1 + κ * E_t)) :
    S_next ≤ S_t + η * max 0 α_gps - η * (α_norm_sq / (2 * (1 + ε₂))) * E_t := by
  have hlog : (κ * E_t) / (1 + κ * E_t) ≤ Real.log (1 + κ * E_t) :=
    real_log_one_add_ge_div (mul_nonneg hκ.le hE_nn)
  have h1kE : 0 < 1 + κ * E_t := by nlinarith
  have h1ε : 0 < 1 + ε₂ := by linarith
  have hfrac : E_t / (1 + ε₂) ≤ (κ * E_t) / (κ * (1 + κ * E_t)) := by
    have hdiv : E_t / (1 + ε₂) ≤ E_t / (1 + κ * E_t) :=
      div_le_div_of_nonneg_left hE_nn h1kE (by linarith)
    have heq : E_t / (1 + κ * E_t) = (κ * E_t) / (κ * (1 + κ * E_t)) := by
      field_simp [hκ.ne', h1kE.ne']
    linarith
  have hlog_div : E_t / (1 + ε₂) ≤ Real.log (1 + κ * E_t) / κ := by
    have h1 : (κ * E_t) / (1 + κ * E_t) / κ ≤ Real.log (1 + κ * E_t) / κ :=
      div_le_div_of_nonneg_right hlog hκ.le
    have h2 : (κ * E_t) / (1 + κ * E_t) / κ = (κ * E_t) / (κ * (1 + κ * E_t)) := by
      field_simp [hκ.ne', h1kE.ne']
    linarith
  have hcoef : η * (α_norm_sq / 2) * (E_t / (1 + ε₂)) ≤
      η * (α_norm_sq / (2 * κ)) * Real.log (1 + κ * E_t) := by
    have hmul := mul_le_mul_of_nonneg_left hlog_div (by positivity : 0 ≤ η * (α_norm_sq / 2))
    have heq : η * (α_norm_sq / 2) * (Real.log (1 + κ * E_t) / κ) =
        η * (α_norm_sq / (2 * κ)) * Real.log (1 + κ * E_t) := by ring
    linarith
  have hmax : α_gps ≤ max 0 α_gps := le_max_right 0 α_gps
  have hgps : η * α_gps ≤ η * max 0 α_gps := mul_le_mul_of_nonneg_left hmax hη.le
  have hrew : η * (α_norm_sq / (2 * (1 + ε₂))) * E_t =
      η * (α_norm_sq / 2) * (E_t / (1 + ε₂)) := by
    field_simp [h1ε.ne']
  linarith

/-- Non-catapult tube forward invariance + first-principles derivation of `(H3)`
for the smooth attenuating-curvature SGD update `u⁺ = u - η S u / (1 + κ u²)`
in dimensionless variable `x = κ u²`, `A = η S`, `ε₁ = η δ`, `ε₂ = η C_ov ≤ 2/5`. -/
theorem smooth_eos_tube_invariance_and_hH3
    {x A ε₁ ε₂ : ℝ}
    (hε₁_pos : 0 < ε₁) (hε_le : ε₁ ≤ ε₂) (hε₂_ub : ε₂ ≤ 2 / 5)
    (hx_nn : 0 ≤ x) (hx_ub : x ≤ ε₂) (hA_nn : 0 ≤ A) (hA_ub : A ≤ 2 + ε₂) :
    let x_next := x * (1 - A / (1 + x)) ^ 2
    (0 ≤ x_next ∧ x_next ≤ ε₂) ∧
    (2 + ε₁ ≤ A → min ((1 + ε₁ / 2) * x) (ε₁ / 4) ≤ x_next) := by
  intro x_next
  have h1x_pos : 0 < 1 + x := by linarith
  have h1x_sq_pos : 0 < (1 + x) ^ 2 := sq_pos_of_pos h1x_pos
  have hx_next_eq : x_next = x * (A - 1 - x) ^ 2 / (1 + x) ^ 2 := by
    dsimp [x_next]; field_simp [h1x_pos.ne']; ring
  have hinv : 0 ≤ x_next ∧ x_next ≤ ε₂ := by
    refine ⟨by dsimp [x_next]; positivity, ?_⟩
    rw [hx_next_eq, div_le_iff₀ h1x_sq_pos]
    by_cases hA_split : A ≤ 1 + x
    · have hsq : (A - 1 - x) ^ 2 ≤ (1 + x) ^ 2 := by nlinarith
      nlinarith
    · by_cases hx_half : ε₂ / 2 ≤ x
      · have hsq : (A - 1 - x) ^ 2 ≤ (1 + x) ^ 2 := by nlinarith
        nlinarith
      · have hsq : (A - 1 - x) ^ 2 ≤ 2 * (1 + x) ^ 2 := by nlinarith
        nlinarith
  refine ⟨hinv, fun hA_sup => ?_⟩
  rw [hx_next_eq, le_div_iff₀ h1x_sq_pos]
  have hnum_mono : (1 + ε₁ - x) ^ 2 ≤ (A - 1 - x) ^ 2 := by nlinarith
  have hx_mono : x * (1 + ε₁ - x) ^ 2 ≤ x * (A - 1 - x) ^ 2 :=
    mul_le_mul_of_nonneg_left hnum_mono hx_nn
  by_cases hx_sat : x ≤ ε₁ / 4
  · have hmin : min ((1 + ε₁ / 2) * x) (ε₁ / 4) ≤ (1 + ε₁ / 2) * x := min_le_left _ _
    have hpoly : (1 + ε₁ / 2) * (1 + x) ^ 2 ≤ (1 + ε₁ - x) ^ 2 := by
      have hgap : 0 < ε₁ * (8 + 4 * ε₁ - ε₁ ^ 2 / 2) := by nlinarith
      nlinarith
    have hmul := mul_le_mul_of_nonneg_left hpoly hx_nn
    nlinarith
  · have hmin : min ((1 + ε₁ / 2) * x) (ε₁ / 4) ≤ ε₁ / 4 := min_le_right _ _
    set u : ℝ := x - ε₁ / 4
    have hu_nn : 0 ≤ u := by dsimp [u]; linarith
    have hu_ub : u ≤ 2 / 5 := by dsimp [u]; linarith
    have hid : 16 * x * (1 + ε₁ - x) ^ 2 - 4 * ε₁ * (1 + x) ^ 2 =
        2 * ε₁ ^ 3 + 4 * ε₁ ^ 2 + u * ((4 + ε₁ - 4 * u) ^ 2 - 16 * ε₁ * u) := by
      dsimp [u]; ring
    have hquad_pos : 0 ≤ (4 + ε₁ - 4 * u) ^ 2 - 16 * ε₁ * u := by nlinarith
    have hprod_nn : 0 ≤ u * ((4 + ε₁ - 4 * u) ^ 2 - 16 * ε₁ * u) :=
      mul_nonneg hu_nn hquad_pos
    have hpoly_ge : 4 * ε₁ * (1 + x) ^ 2 ≤ 16 * x * (1 + ε₁ - x) ^ 2 := by
      have hpos_eps : 0 ≤ 2 * ε₁ ^ 3 + 4 * ε₁ ^ 2 := by positivity
      linarith
    have hdiv4 : (ε₁ / 4) * (1 + x) ^ 2 ≤ x * (1 + ε₁ - x) ^ 2 := by linarith
    exact le_trans (mul_le_mul_of_nonneg_right hmin h1x_sq_pos.le) (le_trans hdiv4 hx_mono)

end
end
end Paper.Math.DynamicEoS
