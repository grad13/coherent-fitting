module

public import Paper.Shared
public import Mathlib.Analysis.Normed.Operator.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5B) — Dynamic EoS Ceiling and Discrete-Holonomy Confinement from `t = 0`

Standalone Lean 4 formalisation of dynamic Edge-of-Stability self-stabilization and
discrete-holonomy confinement from `t = 0`, importing only `Paper.Shared` and Mathlib:

1. **Lemma 5B.1** (`regimeI_subEoS_envelope_invariance`,
   `regimeI_subEoS_invariance_up_to_T_env`, `regimeI_lipschitz_sharpness_entry_overshoot`):
   Arbitrary-depth `L ≥ 1` sub-EoS invariance from `t = 0`: `r₀ < r_EoS` implies
   `r t ≤ r_EoS` and `S t ≤ 2 / η` for all `t ≤ T_env`, together with the Lipschitz
   sharpness step bound and first-crossing entry overshoot `S t_hit ≤ 2 / η + η * L_S * G_max`.
2. **Lemmas 5B.2–5B.3** (`dynamic_eos_finite_return_and_uniform_ceiling`,
   `dynamic_eos_zero_ps_monotone`, `dynamic_cancellation_tension_ceiling`,
   `relu_kink_death_vs_active_cone_dichotomy`):
   Pure discrete-time third-order self-stabilization return bound (every excursion above
   `2 / η + δ` returns within `K₁ + K₂` steps), uniform all-time dynamic EoS ceiling
   `S t ≤ 2 / η + C_ov`, dynamic cancellation-tension ceiling `τ_k(a) ≤ (2 / η + C_ov) / λ_w`,
   and the `γ_ps = 0` (zero-overshoot `tanh` symmetric witness) vs. `relu` kink-death split.
3. **Lemmas 5B.4–5B.5** (`dynamic_gn_commutator_norm_bound`,
   `dynamic_exact_commutator_norm_bound`, `dynamic_commutator_diameter_bound`,
   `dynamic_holonomy_eta_scaling_taxonomy`,
   `dynamic_eos_vs_bounded_displacement_regime_dichotomy`):
   Dynamic discrete-holonomy commutator norm bound
   `‖[T₁, T₂]‖² ≤ 16 * η² * G_max² * (1 + C_ov * η / 2)²` (both Gauss–Newton and exact
   nonlinear `sgdComm` via segment MVT), the exact four-regime `η`-scaling taxonomy
   (H1–H4), and the regime dichotomy comparing pure dynamic-EoS `O(η⁻¹)` scaling against
   uniformly bounded step-displacement `(C_max / (η⁴ E_0))^(1/3)` pinching on the non-divergent
   finite-step EoS window `η ∈ (η_cross, η_cat)` bounded above by the non-catapult local
   tubular stability cutoff `η < η_cat` (rather than `η → ∞`).
4. **Theorem 5B.6** (`theorem_5B_6_end_to_end_dynamic_eos_holonomy_from_t0`):
   End-to-end assembly from `t = 0` combining Regimes I–II, dynamic cancellation tension,
   and dynamic holonomy confinement.
-/

namespace Paper.Ch5Bridge5B

open Paper.Shared

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Lemma 5B.1 — Arbitrary-Depth Sub-EoS Invariance from `t = 0` -/

/-- **Lemma 5B.1 (Part 3 — Core Envelope Invariance)**:
For arbitrary depth `L : ℕ`, if the uniform operator-norm radius `r : ℕ → ℝ` starts at
`r 0 = r₀ < r_EoS` and satisfies the exact 1-step recursion `r (t + 1) ≤ r t + η * c_g * R * (r t)^L`,
then for every step `t` within the Regime-I horizon `t * (η * c_g * R * r_EoS^L) ≤ r_EoS - r₀`,
we have `r t ≤ r₀ + t * (η * c_g * R * r_EoS^L) ≤ r_EoS` and therefore
`c_CE * (L + 1) * R^2 * (r t)^(2 * L) ≤ 2 / η`. -/
theorem regimeI_subEoS_envelope_invariance
    (L : ℕ) (η c_CE c_g R r₀ r_EoS : ℝ) (r : ℕ → ℝ)
    (hη : 0 < η) (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < r_EoS)
    (hEoS_def : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η)
    (hinit : r 0 = r₀)
    (hstep : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L) :
    ∀ t : ℕ, (t : ℝ) * (η * c_g * R * r_EoS ^ L) ≤ r_EoS - r₀ →
      r t ≤ r_EoS ∧ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L) ≤ 2 / η := by
  have hrEoS_pos : 0 < r_EoS := lt_of_le_of_lt hr₀_nn hr₀_lt
  have hstep_pos : 0 < η * c_g * R * r_EoS ^ L := by positivity
  have hlin : ∀ t : ℕ, (t : ℝ) * (η * c_g * R * r_EoS ^ L) ≤ r_EoS - r₀ →
      r t ≤ r₀ + (t : ℝ) * (η * c_g * R * r_EoS ^ L) := by
    intro t
    induction t with
    | zero =>
      intro _
      simp [hinit]
    | succ t ih =>
      intro ht
      have ht_prev : (t : ℝ) * (η * c_g * R * r_EoS ^ L) ≤ r_EoS - r₀ := by
        have hcast : ((t + 1 : ℕ) : ℝ) = (t : ℝ) + 1 := by push_cast; ring
        rw [hcast] at ht
        nlinarith
      have hrt_lin : r t ≤ r₀ + (t : ℝ) * (η * c_g * R * r_EoS ^ L) := ih ht_prev
      have hrt_le : r t ≤ r_EoS := by linarith
      have hrt_nn : 0 ≤ r t := (hstep t).1
      have hpow : (r t) ^ L ≤ r_EoS ^ L := pow_le_pow_left₀ hrt_nn hrt_le L
      have hmul : η * c_g * R * (r t) ^ L ≤ η * c_g * R * r_EoS ^ L :=
        mul_le_mul_of_nonneg_left hpow (by positivity)
      have hcast : ((t + 1 : ℕ) : ℝ) = (t : ℝ) + 1 := by push_cast; ring
      rw [hcast]
      linarith [(hstep t).2]
  intro t ht
  have hrt_le : r t ≤ r_EoS := by linarith [hlin t ht]
  have hrt_nn : 0 ≤ r t := (hstep t).1
  have hpow2L : (r t) ^ (2 * L) ≤ r_EoS ^ (2 * L) := pow_le_pow_left₀ hrt_nn hrt_le (2 * L)
  have hS : c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L) ≤ 2 / η := by
    rw [← hEoS_def]
    exact mul_le_mul_of_nonneg_left hpow2L (by positivity)
  exact ⟨hrt_le, hS⟩

/-- **Lemma 5B.1 (Explicit `T_env` Horizon Corollary)**:
With `T_env := ⌊(r_EoS - r₀) / (η * c_g * R * r_EoS^L)⌋₊`, for all `t ≤ T_env` we have
`r t ≤ r_EoS` and any sharpness sequence `S : ℕ → ℝ` bounded by the Gauss–Newton envelope
satisfies `S t ≤ 2 / η`. -/
theorem regimeI_subEoS_invariance_up_to_T_env
    (L : ℕ) (η c_CE c_g R r₀ r_EoS : ℝ) (r S : ℕ → ℝ)
    (hη : 0 < η) (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < r_EoS)
    (hEoS_def : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η)
    (hinit : r 0 = r₀)
    (hstep : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L)
    (hS_env : ∀ t, S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L)) :
    ∀ t : ℕ, t ≤ Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L)) →
      r t ≤ r_EoS ∧ S t ≤ 2 / η := by
  have hrEoS_pos : 0 < r_EoS := lt_of_le_of_lt hr₀_nn hr₀_lt
  have hstep_pos : 0 < η * c_g * R * r_EoS ^ L := by positivity
  intro t ht
  have ht_real : (t : ℝ) ≤ (r_EoS - r₀) / (η * c_g * R * r_EoS ^ L) := by
    have hnonneg : 0 ≤ (r_EoS - r₀) / (η * c_g * R * r_EoS ^ L) := by
      exact div_nonneg (by linarith) hstep_pos.le
    calc
      (t : ℝ) ≤ (Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L)) : ℝ) :=
        Nat.cast_le.mpr ht
      _ ≤ (r_EoS - r₀) / (η * c_g * R * r_EoS ^ L) := Nat.floor_le hnonneg
  have hcond : (t : ℝ) * (η * c_g * R * r_EoS ^ L) ≤ r_EoS - r₀ :=
    (le_div_iff₀ hstep_pos).mp ht_real
  obtain ⟨hr_le, hEnv_le⟩ :=
    regimeI_subEoS_envelope_invariance L η c_CE c_g R r₀ r_EoS r hη hcCE hcg hR
      hr₀_nn hr₀_lt hEoS_def hinit hstep t hcond
  exact ⟨hr_le, le_trans (hS_env t) hEnv_le⟩

/-- **Lemma 5B.1 (Part 4 — Lipschitz Sharpness Step Bound & Entry Overshoot)**:
If `S 0 ≤ Λ₀ < 2 / η` and `S (t + 1) - S t ≤ η * L_S * G_max` for all `t`, then:
(a) `S t ≤ Λ₀ + t * (η * L_S * G_max)` for all `t`, so `S t ≤ 2 / η` whenever
    `t * (η * L_S * G_max) ≤ 2 / η - Λ₀`;
(b) At any first crossing time `t_hit ≥ 1` with `S (t_hit - 1) ≤ 2 / η`, the entry overshoot
    satisfies `S t_hit ≤ 2 / η + η * L_S * G_max`. -/
theorem regimeI_lipschitz_sharpness_entry_overshoot
    (S : ℕ → ℝ) (η Λ₀ L_S G_max : ℝ)
    (hinit : S 0 ≤ Λ₀)
    (hstep : ∀ t, S (t + 1) - S t ≤ η * L_S * G_max) :
    (∀ t : ℕ, S t ≤ Λ₀ + (t : ℝ) * (η * L_S * G_max)) ∧
    (∀ t : ℕ, (t : ℝ) * (η * L_S * G_max) ≤ 2 / η - Λ₀ → S t ≤ 2 / η) ∧
    (∀ t_hit : ℕ, 1 ≤ t_hit → S (t_hit - 1) ≤ 2 / η →
      S t_hit ≤ 2 / η + η * L_S * G_max) := by
  have hlin : ∀ t : ℕ, S t ≤ Λ₀ + (t : ℝ) * (η * L_S * G_max) := by
    intro t
    induction t with
    | zero => simpa using hinit
    | succ t ih =>
      have hcast : ((t + 1 : ℕ) : ℝ) = (t : ℝ) + 1 := by push_cast; ring
      rw [hcast]
      linarith [ih, hstep t]
  refine ⟨hlin, ?_, ?_⟩
  · intro t ht
    linarith [hlin t]
  · intro t_hit ht_pos hprev
    have hsucc : (t_hit - 1) + 1 = t_hit := Nat.sub_add_cancel ht_pos
    have hst := hstep (t_hit - 1)
    rw [hsucc] at hst
    linarith

/-! ## Section 2: Lemmas 5B.2–5B.3 — Discrete-Time Third-Order Self-Stabilization & Dynamic EoS Ceiling -/

/-- Auxiliary growth-phase lemma for Lemma 5B.2:
while an excursion above `2 / η + δ` persists from `t₀` through `t₀ + k - 1`,
the squared unstable-mode amplitude satisfies `min ((1 + η * δ)^k * E_min) E_sat ≤ E (t₀ + k)`. -/
private lemma eos_excursion_amplitude_growth
    (S E : ℕ → ℝ) (η δ E_min E_sat : ℝ)
    (hη : 0 < η) (hδ : 0 < δ) (hEmin : 0 < E_min) (hE_le : E_min ≤ E_sat)
    (hH3 : ∀ t, 2 / η + δ < S t → E_min ≤ E t →
      min ((1 + η * δ) * E t) E_sat ≤ E (t + 1))
    (t₀ : ℕ) (hE₀ : E_min ≤ E t₀) :
    ∀ k : ℕ, (∀ j < k, 2 / η + δ < S (t₀ + j)) →
      min ((1 + η * δ) ^ k * E_min) E_sat ≤ E (t₀ + k) := by
  have h1 : 1 ≤ 1 + η * δ := by nlinarith
  have h1_nn : 0 ≤ 1 + η * δ := by linarith
  have hEsat_nn : 0 ≤ E_sat := le_trans hEmin.le hE_le
  intro k
  induction k with
  | zero =>
    intro _
    simpa [min_eq_left hE_le] using hE₀
  | succ k ih =>
    intro hex
    have hprev : min ((1 + η * δ) ^ k * E_min) E_sat ≤ E (t₀ + k) :=
      ih fun j hj => hex j (Nat.lt_succ_of_lt hj)
    have hpow_ge : 1 ≤ (1 + η * δ) ^ k := one_le_pow₀ h1
    have hEmin_le_min : E_min ≤ min ((1 + η * δ) ^ k * E_min) E_sat :=
      le_min (by nlinarith) hE_le
    have hEk_ge : E_min ≤ E (t₀ + k) := le_trans hEmin_le_min hprev
    have hSk : 2 / η + δ < S (t₀ + k) := hex k (Nat.lt_succ_self k)
    have hstep := hH3 (t₀ + k) hSk hEk_ge
    rw [show t₀ + k + 1 = t₀ + (k + 1) by omega] at hstep
    refine le_trans ?_ hstep
    refine le_min ?_ (min_le_right _ _)
    have hmul : (1 + η * δ) * min ((1 + η * δ) ^ k * E_min) E_sat ≤
        (1 + η * δ) * E (t₀ + k) := mul_le_mul_of_nonneg_left hprev h1_nn
    refine le_trans ?_ hmul
    rw [mul_min_of_nonneg _ _ h1_nn]
    refine le_min ?_ ?_
    · have hpow_eq : (1 + η * δ) ^ (k + 1) * E_min =
          (1 + η * δ) * ((1 + η * δ) ^ k * E_min) := by
        rw [pow_succ']; ring
      rw [← hpow_eq]
      exact min_le_left _ _
    · exact le_trans (min_le_right _ _) (by nlinarith)

/-- Auxiliary peak-bound lemma for Lemma 5B.2:
under `(H1)` and `E ≥ 0`, `S (t₀ + j) ≤ S t₀ + j * (η * γ_ps)`. -/
private lemma eos_excursion_linear_peak
    (S E : ℕ → ℝ) (η γ_ps c₃ : ℝ)
    (hη : 0 < η) (hc₃ : 0 < c₃)
    (hE_nn : ∀ t, 0 ≤ E t)
    (hH1 : ∀ t, S (t + 1) ≤ S t + η * γ_ps - η * c₃ * E t)
    (t₀ : ℕ) :
    ∀ j : ℕ, S (t₀ + j) ≤ S t₀ + (j : ℝ) * (η * γ_ps) := by
  intro j
  induction j with
  | zero => simp
  | succ j ih =>
    have hstep := hH1 (t₀ + j)
    have hdrop : 0 ≤ η * c₃ * E (t₀ + j) := by
      have := hE_nn (t₀ + j)
      positivity
    rw [show t₀ + j + 1 = t₀ + (j + 1) by omega] at hstep
    have hcast : ((j + 1 : ℕ) : ℝ) = (j : ℝ) + 1 := by push_cast; ring
    rw [hcast]
    linarith

/-- Auxiliary descent-phase lemma for Lemma 5B.2:
once `E (t₀ + K₁ + i) ≥ E_sat` for all `0 ≤ i < m`, sharpness drops by at least
`η * (c₃ * E_sat - γ_ps)` per step. -/
private lemma eos_excursion_descent
    (S E : ℕ → ℝ) (η γ_ps c₃ E_sat : ℝ)
    (hη : 0 < η) (hc₃ : 0 < c₃)
    (hH1 : ∀ t, S (t + 1) ≤ S t + η * γ_ps - η * c₃ * E t)
    (t₀ K₁ : ℕ) :
    ∀ m : ℕ, (∀ i < m, E_sat ≤ E (t₀ + K₁ + i)) →
      S (t₀ + K₁ + m) ≤ S (t₀ + K₁) - (m : ℝ) * (η * (c₃ * E_sat - γ_ps)) := by
  intro m
  induction m with
  | zero => intro _; simp
  | succ m ih =>
    intro hsat
    have hprev := ih fun i hi => hsat i (Nat.lt_succ_of_lt hi)
    have hstep := hH1 (t₀ + K₁ + m)
    have hEm := hsat m (Nat.lt_succ_self m)
    have hmul : η * c₃ * E_sat ≤ η * c₃ * E (t₀ + K₁ + m) :=
      mul_le_mul_of_nonneg_left hEm (by positivity)
    rw [show t₀ + K₁ + m + 1 = t₀ + K₁ + (m + 1) by omega] at hstep
    have hcast : ((m + 1 : ℕ) : ℝ) = (m : ℝ) + 1 := by push_cast; ring
    rw [hcast]
    nlinarith

/-- Auxiliary discrete-time last-entry lemma:
if `S 0 ≤ B` and `B < S t`, there exists `t₀ ∈ [1, t]` with `S (t₀ - 1) ≤ B < S t₀`
and `B < S (t₀ + j)` for all `j ≤ t - t₀`. -/
private lemma exists_last_excursion_entry
    (S : ℕ → ℝ) (B : ℝ) (h0 : S 0 ≤ B) :
    ∀ t : ℕ, B < S t →
      ∃ t₀ : ℕ, 1 ≤ t₀ ∧ t₀ ≤ t ∧ S (t₀ - 1) ≤ B ∧ B < S t₀ ∧
        ∀ j ≤ t - t₀, B < S (t₀ + j) := by
  intro t
  induction t with
  | zero =>
    intro h
    exact absurd h (not_lt.mpr h0)
  | succ t ih =>
    intro hsucc
    by_cases ht : B < S t
    · obtain ⟨t₀, h1, hle, hprev, hgt, hall⟩ := ih ht
      refine ⟨t₀, h1, Nat.le_succ_of_le hle, hprev, hgt, ?_⟩
      intro j hj
      by_cases hjeq : j = t + 1 - t₀
      · subst hjeq
        have heq : t₀ + (t + 1 - t₀) = t + 1 := by omega
        rw [heq]
        exact hsucc
      · exact hall j (by omega)
    · refine ⟨t + 1, Nat.succ_le_succ (Nat.zero_le t), le_rfl, ?_, hsucc, ?_⟩
      · simpa using not_lt.mp ht
      · intro j hj
        have hj0 : j = 0 := by omega
        subst hj0
        simpa using hsucc

/-- **Lemma 5B.2 (Discrete-Time Finite Return Time & Uniform All-Time Dynamic EoS Ceiling)**:
Under third-order sharpness drift `(H1)`, excursion excitation floor `(H2)`, supercritical
amplification up to saturation `(H3)`, net-restoring condition `c₃ * E_sat - γ_ps > 0`, and
sub-EoS start `S 0 ≤ 2 / η + δ`:
1. Every excursion above `2 / η + δ` returns to `≤ 2 / η + δ` within at most `K₁ + K₂` steps.
2. For **every** `t : ℕ`, `S t ≤ 2 / η + δ + (K₁ + 1) * η * γ_ps`. -/
theorem dynamic_eos_finite_return_and_uniform_ceiling
    (S E : ℕ → ℝ) (η δ γ_ps c₃ E_min E_sat : ℝ) (K₁ K₂ : ℕ)
    (hη : 0 < η) (hδ : 0 < δ) (hγ : 0 ≤ γ_ps) (hc₃ : 0 < c₃)
    (hEmin : 0 < E_min) (hE_le : E_min ≤ E_sat)
    (hμ : 0 < c₃ * E_sat - γ_ps)
    (hK₁ : E_sat ≤ (1 + η * δ) ^ K₁ * E_min)
    (hK₂ : ((K₁ : ℝ) + 1) * γ_ps ≤ (K₂ : ℝ) * (c₃ * E_sat - γ_ps))
    (hE_nn : ∀ t, 0 ≤ E t)
    (hH0 : S 0 ≤ 2 / η + δ)
    (hH1 : ∀ t, S (t + 1) ≤ S t + η * γ_ps - η * c₃ * E t)
    (hH2 : ∀ t, S t ≤ 2 / η + δ → 2 / η + δ < S (t + 1) → E_min ≤ E (t + 1))
    (hH3 : ∀ t, 2 / η + δ < S t → E_min ≤ E t →
      min ((1 + η * δ) * E t) E_sat ≤ E (t + 1)) :
    (∀ t₀, 1 ≤ t₀ → S (t₀ - 1) ≤ 2 / η + δ → 2 / η + δ < S t₀ →
      ∃ k ≤ K₁ + K₂, 1 ≤ k ∧ S (t₀ + k) ≤ 2 / η + δ) ∧
    (∀ t, S t ≤ 2 / η + δ + ((K₁ : ℝ) + 1) * η * γ_ps) := by
  have h1 : 1 ≤ 1 + η * δ := by nlinarith
  have hEntry_bound : ∀ t₀, 1 ≤ t₀ → S (t₀ - 1) ≤ 2 / η + δ → 2 / η + δ < S t₀ →
      S t₀ ≤ 2 / η + δ + η * γ_ps ∧ E_min ≤ E t₀ := by
    intro t₀ h1t₀ hprev hcur
    have hsucc : (t₀ - 1) + 1 = t₀ := Nat.sub_add_cancel h1t₀
    have hstep := hH1 (t₀ - 1)
    have hdrop : 0 ≤ η * c₃ * E (t₀ - 1) := by
      have := hE_nn (t₀ - 1)
      positivity
    rw [hsucc] at hstep
    have hE₀ := hH2 (t₀ - 1) hprev (by rwa [hsucc])
    rw [hsucc] at hE₀
    exact ⟨by linarith, hE₀⟩
  constructor
  · -- Part (1): Finite-time return within K₁ + K₂ steps
    intro t₀ h1t₀ hprev hcur
    obtain ⟨hSt₀, hEt₀⟩ := hEntry_bound t₀ h1t₀ hprev hcur
    by_contra hno
    push Not at hno
    have hall : ∀ j ≤ K₁ + K₂, 2 / η + δ < S (t₀ + j) := by
      intro j hj
      by_cases hj0 : j = 0
      · subst hj0; simpa using hcur
      · exact hno j hj (Nat.pos_of_ne_zero hj0)
    have hsat : ∀ i < K₂, E_sat ≤ E (t₀ + K₁ + i) := by
      intro i hi
      have hgrow := eos_excursion_amplitude_growth S E η δ E_min E_sat
        hη hδ hEmin hE_le hH3 t₀ hEt₀ (K₁ + i)
        (fun j hj => hall j (by omega))
      rw [← add_assoc] at hgrow
      have hpow_ge : (1 + η * δ) ^ K₁ ≤ (1 + η * δ) ^ (K₁ + i) :=
        pow_le_pow_right₀ h1 (Nat.le_add_right K₁ i)
      have hmin_eq : min ((1 + η * δ) ^ (K₁ + i) * E_min) E_sat = E_sat :=
        min_eq_right (le_trans hK₁ (mul_le_mul_of_nonneg_right hpow_ge hEmin.le))
      rwa [hmin_eq] at hgrow
    have hpeak : S (t₀ + K₁) ≤ 2 / η + δ + ((K₁ : ℝ) + 1) * η * γ_ps := by
      have hlin := eos_excursion_linear_peak S E η γ_ps c₃ hη hc₃ hE_nn hH1 t₀ K₁
      linarith
    have hdesc := eos_excursion_descent S E η γ_ps c₃ E_sat hη hc₃ hH1 t₀ K₁ K₂ hsat
    have hdrop_ge : ((K₁ : ℝ) + 1) * η * γ_ps ≤
        (K₂ : ℝ) * (η * (c₃ * E_sat - γ_ps)) := by
      have := mul_le_mul_of_nonneg_left hK₂ hη.le
      linarith
    have hret : S (t₀ + K₁ + K₂) ≤ 2 / η + δ := by linarith
    have hgt : 2 / η + δ < S (t₀ + (K₁ + K₂)) := hall (K₁ + K₂) le_rfl
    rw [← add_assoc] at hgt
    linarith
  · -- Part (2): Uniform all-time dynamic EoS ceiling from t = 0
    intro t
    by_cases ht : S t ≤ 2 / η + δ
    · have hnn : 0 ≤ ((K₁ : ℝ) + 1) * η * γ_ps := by positivity
      linarith
    · push Not at ht
      obtain ⟨t₀, h1t₀, ht₀_le, hprev, hcur, hall⟩ :=
        exists_last_excursion_entry S (2 / η + δ) hH0 t ht
      obtain ⟨hSt₀, hEt₀⟩ := hEntry_bound t₀ h1t₀ hprev hcur
      by_cases hshort : t - t₀ ≤ K₁
      · have hlin := eos_excursion_linear_peak S E η γ_ps c₃ hη hc₃ hE_nn hH1 t₀ (t - t₀)
        have heq : t₀ + (t - t₀) = t := Nat.add_sub_of_le ht₀_le
        rw [heq] at hlin
        have hcast : ((t - t₀ : ℕ) : ℝ) ≤ (K₁ : ℝ) := Nat.cast_le.mpr hshort
        have hmul : ((t - t₀ : ℕ) : ℝ) * (η * γ_ps) ≤ (K₁ : ℝ) * (η * γ_ps) :=
          mul_le_mul_of_nonneg_right hcast (by positivity)
        linarith
      · push Not at hshort
        set m := t - t₀ - K₁ with hm_def
        have ht_eq : t₀ + K₁ + m = t := by omega
        have hsat : ∀ i < m, E_sat ≤ E (t₀ + K₁ + i) := by
          intro i hi
          have hgrow := eos_excursion_amplitude_growth S E η δ E_min E_sat
            hη hδ hEmin hE_le hH3 t₀ hEt₀ (K₁ + i)
            (fun j hj => hall j (by omega))
          rw [← add_assoc] at hgrow
          have hpow_ge : (1 + η * δ) ^ K₁ ≤ (1 + η * δ) ^ (K₁ + i) :=
            pow_le_pow_right₀ h1 (Nat.le_add_right K₁ i)
          have hmin_eq : min ((1 + η * δ) ^ (K₁ + i) * E_min) E_sat = E_sat :=
            min_eq_right (le_trans hK₁ (mul_le_mul_of_nonneg_right hpow_ge hEmin.le))
          rwa [hmin_eq] at hgrow
        have hpeak : S (t₀ + K₁) ≤ 2 / η + δ + ((K₁ : ℝ) + 1) * η * γ_ps := by
          have hlin := eos_excursion_linear_peak S E η γ_ps c₃ hη hc₃ hE_nn hH1 t₀ K₁
          linarith
        have hdesc := eos_excursion_descent S E η γ_ps c₃ E_sat hη hc₃ hH1 t₀ K₁ m hsat
        rw [ht_eq] at hdesc
        have hdrop_nn : 0 ≤ (m : ℝ) * (η * (c₃ * E_sat - γ_ps)) := by positivity
        linarith

/-- **Lemma 5B.2 (Zero Progressive-Sharpening Corollary — `γ_ps = 0`)**:
When `γ_ps = 0` (as in the symmetric `Real.tanh` witness), sharpness is monotonically
non-increasing (`S (t + 1) ≤ S t`, strict drop whenever `E t > 0`), so `S 0 ≤ 2 / η`
yields `S t ≤ 2 / η` for all `t : ℕ` with **zero overshoot** (`C_ov = 0`). -/
theorem dynamic_eos_zero_ps_monotone
    (S E : ℕ → ℝ) (η c₃ : ℝ)
    (hη : 0 < η) (hc₃ : 0 < c₃)
    (hE_nn : ∀ t, 0 ≤ E t)
    (hH1 : ∀ t, S (t + 1) ≤ S t - η * c₃ * E t) :
    (∀ t, S (t + 1) ≤ S t) ∧
    (∀ t, 0 < E t → S (t + 1) < S t) ∧
    (S 0 ≤ 2 / η → ∀ t, S t ≤ 2 / η) := by
  have hmono : ∀ t, S (t + 1) ≤ S t := fun t => by
    have hnn : 0 ≤ η * c₃ * E t := by have := hE_nn t; positivity
    linarith [hH1 t]
  have hstrict : ∀ t, 0 < E t → S (t + 1) < S t := fun t hEt => by
    have hpos : 0 < η * c₃ * E t := by positivity
    linarith [hH1 t]
  refine ⟨hmono, hstrict, ?_⟩
  intro h0 t
  induction t with
  | zero => exact h0
  | succ t ih => exact le_trans (hmono t) ih

/-- **Lemma 5B.2 (Part 4 — Dynamic Cancellation Tension Ceiling without Static EoS)**:
Whenever the dynamic EoS ceiling `S t ≤ 2 / η + C_ov` holds and Bridge 4 tubular sharpness
recovery gives `τ_k * λ_w ≤ S t` with `λ_w > 0`, the cancellation tension obeys
`τ_k ≤ (2 / η + C_ov) / λ_w`. -/
theorem dynamic_cancellation_tension_ceiling
    {η C_ov S_t τ_k lam_w : ℝ}
    (hlam : 0 < lam_w)
    (hEoS : S_t ≤ 2 / η + C_ov)
    (htub : τ_k * lam_w ≤ S_t) :
    τ_k ≤ (2 / η + C_ov) / lam_w := by
  rw [le_div_iff₀ hlam]
  exact le_trans htub hEoS

/-- **Lemma 5B.3 (Exact `relu` Active-Cone vs. Kink-Death Dichotomy)**:
For `relu x = max x 0`:
(a) On the active half-line `0 < x`, `relu x = x` (linear, zero intrinsic curvature);
(b) On the dead half-line `x ≤ 0`, `relu x = 0` (kink death: zero activation and zero
    sharpness `0 ≤ 2 / η` for every `η > 0`). -/
theorem relu_kink_death_vs_active_cone_dichotomy (η : ℝ) (hη : 0 < η) :
    (∀ x : ℝ, 0 < x → relu x = x) ∧
    (∀ x : ℝ, x ≤ 0 → relu x = 0 ∧ (0 : ℝ) ≤ 2 / η) := by
  refine ⟨fun x hx => max_eq_left hx.le, fun x hx => ⟨max_eq_right hx, by positivity⟩⟩

/-! ## Section 3: Lemmas 5B.4–5B.5 — Dynamic Discrete-Holonomy Bounds & Exact `η`-Scaling Taxonomy -/

/-- Exact algebraic identity for the nonlinear SGD commutator `sgdComm`:
`[T₁, T₂](θ) = η • (g₁ (θ - η • g₂ θ) - g₁ θ) - η • (g₂ (θ - η • g₁ θ) - g₂ θ)`. -/
lemma sgdComm_eq_eta_sub_diff {V : Type*} [AddCommGroup V] [Module ℝ V]
    (g₁ g₂ : V → V) (η : ℝ) (θ : V) :
    sgdComm g₁ g₂ η θ =
      η • (g₁ (θ - η • g₂ θ) - g₁ θ) - η • (g₂ (θ - η • g₁ θ) - g₂ θ) := by
  unfold sgdComm sgdStep
  rw [smul_sub, smul_sub]
  abel

/-- **Lemma 5B.4 (Part 1 — Dynamic Gauss–Newton Commutator Norm Bound)**:
If `‖H₁‖, ‖H₂‖ ≤ 2 / η + C_ov` and `‖g₁‖, ‖g₂‖ ≤ G_max` with `η > 0`, `C_ov ≥ 0`, `G_max ≥ 0`,
then the Gauss–Newton commutator `[T₁, T₂]^{GN} = η² • (H₂ g₁ - H₁ g₂)` satisfies:
- `‖[T₁, T₂]^{GN}‖ ≤ 4 * η * G_max * (1 + C_ov * η / 2)`
- `‖[T₁, T₂]^{GN}‖² ≤ 16 * η² * G_max² * (1 + C_ov * η / 2)²`. -/
theorem dynamic_gn_commutator_norm_bound
    {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (H₁ H₂ : V →L[ℝ] V) (g₁ g₂ : V) (η C_ov G_max : ℝ)
    (hη : 0 < η) (hCov : 0 ≤ C_ov)
    (hH₁ : ‖H₁‖ ≤ 2 / η + C_ov) (hH₂ : ‖H₂‖ ≤ 2 / η + C_ov)
    (hg₁ : ‖g₁‖ ≤ G_max) (hg₂ : ‖g₂‖ ≤ G_max) :
    ‖(η ^ 2) • (H₂ g₁ - H₁ g₂)‖ ≤ 4 * η * G_max * (1 + C_ov * η / 2) ∧
    ‖(η ^ 2) • (H₂ g₁ - H₁ g₂)‖ ^ 2 ≤
      16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by
  have hS_nn : 0 ≤ 2 / η + C_ov := by positivity
  have hnorm : ‖(η ^ 2) • (H₂ g₁ - H₁ g₂)‖ ≤ 4 * η * G_max * (1 + C_ov * η / 2) := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (sq_nonneg η)]
    have htri : ‖H₂ g₁ - H₁ g₂‖ ≤ ‖H₂ g₁‖ + ‖H₁ g₂‖ := norm_sub_le _ _
    have h1 : ‖H₂ g₁‖ ≤ (2 / η + C_ov) * G_max := by
      calc ‖H₂ g₁‖ ≤ ‖H₂‖ * ‖g₁‖ := H₂.le_opNorm g₁
        _ ≤ (2 / η + C_ov) * G_max :=
          mul_le_mul hH₂ hg₁ (norm_nonneg _) hS_nn
    have h2 : ‖H₁ g₂‖ ≤ (2 / η + C_ov) * G_max := by
      calc ‖H₁ g₂‖ ≤ ‖H₁‖ * ‖g₂‖ := H₁.le_opNorm g₂
        _ ≤ (2 / η + C_ov) * G_max :=
          mul_le_mul hH₁ hg₂ (norm_nonneg _) hS_nn
    have hcomb : η ^ 2 * ‖H₂ g₁ - H₁ g₂‖ ≤ η ^ 2 * (2 * ((2 / η + C_ov) * G_max)) :=
      mul_le_mul_of_nonneg_left (by linarith) (sq_nonneg η)
    have hsimp : η ^ 2 * (2 * ((2 / η + C_ov) * G_max)) =
        4 * η * G_max * (1 + C_ov * η / 2) := by
      field_simp [hη.ne']
      ring
    linarith
  have hsq : ‖(η ^ 2) • (H₂ g₁ - H₁ g₂)‖ ^ 2 ≤
      16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by
    have hle := pow_le_pow_left₀ (norm_nonneg _) hnorm 2
    have hring : (4 * η * G_max * (1 + C_ov * η / 2)) ^ 2 =
        16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by ring
    linarith
  exact ⟨hnorm, hsq⟩

/-- **Lemma 5B.4 (Part 2a — Exact Nonlinear Commutator Bound via Segment Lipschitz/MVT)**:
If `g₁, g₂` obey the segment Lipschitz bounds with constant `2 / η + C_ov` along the
SGD steps and `‖g₁ θ‖, ‖g₂ θ‖ ≤ G_max`, then the exact nonlinear commutator `sgdComm g₁ g₂ η θ`
obeys the identical bound `‖sgdComm g₁ g₂ η θ‖² ≤ 16 * η² * G_max² * (1 + C_ov * η / 2)²`
with zero `O(η³)` remainder. -/
theorem dynamic_exact_commutator_norm_bound
    {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (g₁ g₂ : V → V) (η C_ov G_max : ℝ) (θ : V)
    (hη : 0 < η) (hCov : 0 ≤ C_ov)
    (hg₁ : ‖g₁ θ‖ ≤ G_max) (hg₂ : ‖g₂ θ‖ ≤ G_max)
    (hlip₁ : ‖g₁ (θ - η • g₂ θ) - g₁ θ‖ ≤ (2 / η + C_ov) * ‖η • g₂ θ‖)
    (hlip₂ : ‖g₂ (θ - η • g₁ θ) - g₂ θ‖ ≤ (2 / η + C_ov) * ‖η • g₁ θ‖) :
    ‖sgdComm g₁ g₂ η θ‖ ≤ 4 * η * G_max * (1 + C_ov * η / 2) ∧
    ‖sgdComm g₁ g₂ η θ‖ ^ 2 ≤
      16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by
  have hS_nn : 0 ≤ 2 / η + C_ov := by positivity
  have hnorm : ‖sgdComm g₁ g₂ η θ‖ ≤ 4 * η * G_max * (1 + C_ov * η / 2) := by
    rw [sgdComm_eq_eta_sub_diff]
    have htri := norm_sub_le (η • (g₁ (θ - η • g₂ θ) - g₁ θ))
      (η • (g₂ (θ - η • g₁ θ) - g₂ θ))
    rw [norm_smul, norm_smul, Real.norm_eq_abs, abs_of_pos hη] at htri
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη] at hlip₁ hlip₂
    have h1 : ‖g₁ (θ - η • g₂ θ) - g₁ θ‖ ≤ (2 / η + C_ov) * (η * G_max) :=
      le_trans hlip₁ (mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hg₂ hη.le) hS_nn)
    have h2 : ‖g₂ (θ - η • g₁ θ) - g₂ θ‖ ≤ (2 / η + C_ov) * (η * G_max) :=
      le_trans hlip₂ (mul_le_mul_of_nonneg_left
        (mul_le_mul_of_nonneg_left hg₁ hη.le) hS_nn)
    have hcomb : η * ‖g₁ (θ - η • g₂ θ) - g₁ θ‖ + η * ‖g₂ (θ - η • g₁ θ) - g₂ θ‖ ≤
        2 * η * ((2 / η + C_ov) * (η * G_max)) := by
      have hm1 := mul_le_mul_of_nonneg_left h1 hη.le
      have hm2 := mul_le_mul_of_nonneg_left h2 hη.le
      linarith
    have hsimp : 2 * η * ((2 / η + C_ov) * (η * G_max)) =
        4 * η * G_max * (1 + C_ov * η / 2) := by
      field_simp [hη.ne']
      ring
    linarith
  have hsq : ‖sgdComm g₁ g₂ η θ‖ ^ 2 ≤
      16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by
    have hle := pow_le_pow_left₀ (norm_nonneg _) hnorm 2
    have hring : (4 * η * G_max * (1 + C_ov * η / 2)) ^ 2 =
        16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by ring
    linarith
  exact ⟨hnorm, hsq⟩

/-- **Lemma 5B.4 (Part 2b — Smoothness-Free Diameter / Tubular Commutator Bound)**:
Independently of smoothness (holding for both `tanh` and `relu` even across kinks), if
`T₂(T₁(θ))` and `T₁(T₂(θ))` both lie within distance `δ` of a common center `c`, then
`‖sgdComm g₁ g₂ η θ‖ ≤ 2 * δ` and `‖sgdComm g₁ g₂ η θ‖² ≤ 4 * δ²`. -/
theorem dynamic_commutator_diameter_bound
    {V : Type*} [NormedAddCommGroup V] [Module ℝ V]
    (g₁ g₂ : V → V) (η δ : ℝ) (θ c : V)
    (h12 : ‖sgdStep g₂ η (sgdStep g₁ η θ) - c‖ ≤ δ)
    (h21 : ‖sgdStep g₁ η (sgdStep g₂ η θ) - c‖ ≤ δ) :
    ‖sgdComm g₁ g₂ η θ‖ ≤ 2 * δ ∧ ‖sgdComm g₁ g₂ η θ‖ ^ 2 ≤ 4 * δ ^ 2 := by
  have hnorm : ‖sgdComm g₁ g₂ η θ‖ ≤ 2 * δ := by
    unfold sgdComm
    have hsplit : sgdStep g₂ η (sgdStep g₁ η θ) - sgdStep g₁ η (sgdStep g₂ η θ) =
        (sgdStep g₂ η (sgdStep g₁ η θ) - c) - (sgdStep g₁ η (sgdStep g₂ η θ) - c) := by abel
    rw [hsplit]
    linarith [norm_sub_le (sgdStep g₂ η (sgdStep g₁ η θ) - c)
      (sgdStep g₁ η (sgdStep g₂ η θ) - c)]
  have hsq : ‖sgdComm g₁ g₂ η θ‖ ^ 2 ≤ 4 * δ ^ 2 := by
    have hle := pow_le_pow_left₀ (norm_nonneg _) hnorm 2
    linarith [show (2 * δ) ^ 2 = 4 * δ ^ 2 by ring]
  exact ⟨hnorm, hsq⟩

/-- **Lemma 5B.5 (Exact Four-Regime `η`-Scaling Taxonomy H1–H4 on `(η_cross, η_cat)`)**:
Exact algebraic comparison of how the dynamic commutator bound `C_max(η)` interacts with
the cubic holonomy pinch `η⁴ * τ³ * E₀ ≤ C_max(η)` within the non-catapult local tubular
stability envelope `0 < η < η_cat` (never an `η → ∞` divergent limit):
- **(H1 — Pure Dynamic EoS)**: `O(η)` commutator ceiling and `O(η⁻¹)` tension cancellation.
- **(H2 — EoS + Fixed `G_max`)**: `C_max = O(η²)` and `τ³ ≤ O(η⁻²)` (`τ = O(η⁻²/³)`).
- **(H3 — EoS + Step Diameter `η * G_max ≤ D_max`)**: `C_max = 16 * D_max² * (1 + C_ov * η / 2)²`
  recovers the exact `O(η⁻⁴/³)` pinch `τ³ ≤ 16 * D_max² * (1 + C_ov * η / 2)² / (η⁴ * E₀)`,
  and strictly beats the EoS `O(η⁻¹)` bound `(2 / (η * lam_w))³` across the finite-step window
  `η ∈ (η_cross, η_cat)` when `C_ov = 0` (`η_cross = 2 * D_max² * lam_w³ / E₀ < η < η_cat`).
- **(H4 — Tubular Commutator Confinement `‖[T₁, T₂]‖ ≤ 2 * δ_tube`)**: `C_max = 4 * δ_tube²`
  gives `τ³ ≤ 4 * δ_tube² / (η⁴ * E₀)` and strictly beats EoS `(2 / (η * lam_w))³` on the
  non-catapult finite-step window `δ_tube² * lam_w³ / (2 * E₀) < η < η_cat`. -/
theorem dynamic_holonomy_eta_scaling_taxonomy
    {η S_max C_ov τ E₀ lam_w G_w G_max D_max δ_tube : ℝ}
    (hη : 0 < η) (hS : S_max = 2 / η + C_ov) (hCov : 0 ≤ C_ov)
    (hτ : 0 < τ) (hE₀ : 0 < E₀) (hlam : 0 < lam_w)
    (hGw : 0 < G_w) (hGmax : 0 < G_max) (hDmax : 0 < D_max) :
    -- (H1) Pure dynamic EoS: O(η) commutator ceiling & O(η⁻¹) tension cancellation
    (τ * lam_w ≤ S_max →
      4 * η ^ 4 * S_max ^ 2 * τ * G_w ^ 2 ≤
        (32 * G_w ^ 2 / lam_w) * η * (1 + C_ov * η / 2) ^ 3) ∧
    (η ^ 4 * τ ^ 3 * E₀ ≤ 4 * η ^ 4 * S_max ^ 2 * τ * G_w ^ 2 →
      τ ^ 2 ≤ 4 * S_max ^ 2 * G_w ^ 2 / E₀) ∧
    -- (H2) EoS + fixed G_max: C_max = O(η²), holonomy pinch gives τ³ ≤ O(η⁻²)
    (η ^ 4 * τ ^ 3 * E₀ ≤ (2 * η ^ 2 * S_max * G_max) ^ 2 →
      τ ^ 3 ≤ 16 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 / (η ^ 2 * E₀)) ∧
    -- (H3) EoS + step diameter D_max (G_max = D_max / η): C_max = O(1), exact O(η⁻⁴/³) pinch
    (η ^ 4 * τ ^ 3 * E₀ ≤ (2 * η ^ 2 * S_max * (D_max / η)) ^ 2 →
      τ ^ 3 ≤ 16 * D_max ^ 2 * (1 + C_ov * η / 2) ^ 2 / (η ^ 4 * E₀)) ∧
    -- (H3 strict beat over EoS for large η at C_ov = 0)
    (2 * D_max ^ 2 * lam_w ^ 3 / E₀ < η →
      16 * D_max ^ 2 / (η ^ 4 * E₀) < (2 / (η * lam_w)) ^ 3) ∧
    -- (H4) Tubular commutator confinement C_max = 4 δ_tube²: strictly beats EoS for large η
    (δ_tube ^ 2 * lam_w ^ 3 / (2 * E₀) < η →
      4 * δ_tube ^ 2 / (η ^ 4 * E₀) < (2 / (η * lam_w)) ^ 3) := by
  have hS_eq : S_max = (2 / η) * (1 + C_ov * η / 2) := by
    rw [hS]; field_simp [hη.ne']
  have hS_nn : 0 ≤ S_max := by rw [hS]; positivity
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- H1a: commutator ceiling O(η)
    intro hτ_le
    have hτ_div : τ ≤ S_max / lam_w := (le_div_iff₀ hlam).mpr hτ_le
    have h1 : 4 * η ^ 4 * S_max ^ 2 * τ * G_w ^ 2 ≤
        4 * η ^ 4 * S_max ^ 2 * (S_max / lam_w) * G_w ^ 2 := by
      have hfac : 0 ≤ 4 * η ^ 4 * S_max ^ 2 := by positivity
      have hstep := mul_le_mul_of_nonneg_left hτ_div hfac
      exact mul_le_mul_of_nonneg_right hstep (sq_nonneg G_w)
    have h2 : 4 * η ^ 4 * S_max ^ 2 * (S_max / lam_w) * G_w ^ 2 =
        (32 * G_w ^ 2 / lam_w) * η * (1 + C_ov * η / 2) ^ 3 := by
      rw [hS_eq]
      field_simp [hη.ne', hlam.ne']
      ring
    linarith
  · -- H1b: O(η⁻¹) cancellation
    intro hpinch
    rw [le_div_iff₀ hE₀]
    have hpos : 0 < η ^ 4 * τ := by positivity
    have hrew : η ^ 4 * τ * (τ ^ 2 * E₀) ≤ η ^ 4 * τ * (4 * S_max ^ 2 * G_w ^ 2) := by
      linarith
    exact le_of_mul_le_mul_left hrew hpos
  · -- H2: fixed G_max -> τ³ ≤ O(η⁻²)
    intro hpinch
    have hden : 0 < η ^ 2 * E₀ := by positivity
    rw [le_div_iff₀ hden]
    have hrhs : (2 * η ^ 2 * S_max * G_max) ^ 2 =
        16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by
      rw [hS_eq]; field_simp [hη.ne']; ring
    rw [hrhs] at hpinch
    have hpos : 0 < η ^ 2 := by positivity
    have hrew : η ^ 2 * (τ ^ 3 * (η ^ 2 * E₀)) ≤
        η ^ 2 * (16 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2) := by linarith
    exact le_of_mul_le_mul_left hrew hpos
  · -- H3: step diameter D_max -> exact O(η⁻⁴/³) pinch
    intro hpinch
    have hden : 0 < η ^ 4 * E₀ := by positivity
    rw [le_div_iff₀ hden]
    have hrhs : (2 * η ^ 2 * S_max * (D_max / η)) ^ 2 =
        16 * D_max ^ 2 * (1 + C_ov * η / 2) ^ 2 := by
      rw [hS_eq]; field_simp [hη.ne']; ring
    linarith
  · -- H3 strict beat over EoS for large η (at C_ov = 0)
    intro hη_large
    have h1 : 2 * D_max ^ 2 * lam_w ^ 3 < η * E₀ := (div_lt_iff₀ hE₀).mp hη_large
    have hden1 : 0 < η ^ 4 * E₀ := by positivity
    have hden2 : 0 < (η * lam_w) ^ 3 := by positivity
    rw [div_pow, div_lt_div_iff₀ hden1 hden2]
    have hmul : 0 < 8 * η ^ 3 := by positivity
    have hstep := mul_lt_mul_of_pos_left h1 hmul
    nlinarith
  · -- H4: tubular commutator confinement strictly beats EoS for large η
    intro hη_large
    have h1 : δ_tube ^ 2 * lam_w ^ 3 < η * (2 * E₀) :=
      (div_lt_iff₀ (by positivity : (0 : ℝ) < 2 * E₀)).mp hη_large
    have hden1 : 0 < η ^ 4 * E₀ := by positivity
    have hden2 : 0 < (η * lam_w) ^ 3 := by positivity
    rw [div_pow, div_lt_div_iff₀ hden1 hden2]
    have hmul : 0 < 4 * η ^ 3 := by positivity
    have hstep := mul_lt_mul_of_pos_left h1 hmul
    nlinarith

private lemma rpow_one_third_lt_iff {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) :
    A ^ ((1 : ℝ) / 3) < B ↔ A < B ^ 3 := by
  constructor
  · intro hlt
    have hpow : (A ^ ((1 : ℝ) / 3)) ^ (3 : ℕ) < B ^ (3 : ℕ) :=
      pow_lt_pow_left₀ hlt (Real.rpow_nonneg hA _) (by norm_num)
    have hlhs : (A ^ ((1 : ℝ) / 3)) ^ (3 : ℕ) = A := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hA]
      norm_num
    rwa [hlhs] at hpow
  · intro hlt
    have hrpow : A ^ ((1 : ℝ) / 3) < (B ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) :=
      Real.rpow_lt_rpow hA hlt (by norm_num)
    have hrhs : (B ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) = B := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hB]
      norm_num
    rwa [hrhs] at hrpow

private lemma le_rpow_one_third_iff {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B) :
    B ≤ A ^ ((1 : ℝ) / 3) ↔ B ^ 3 ≤ A := by
  constructor
  · intro hle
    have hpow : B ^ (3 : ℕ) ≤ (A ^ ((1 : ℝ) / 3)) ^ (3 : ℕ) :=
      pow_le_pow_left₀ hB hle 3
    have hrhs : (A ^ ((1 : ℝ) / 3)) ^ (3 : ℕ) = A := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hA]
      norm_num
    rwa [hrhs] at hpow
  · intro hle
    have hrpow : (B ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) ≤ A ^ ((1 : ℝ) / 3) :=
      Real.rpow_le_rpow (pow_nonneg hB 3) hle (by norm_num)
    have hlhs : (B ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) = B := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hB]
      norm_num
    rwa [hlhs] at hrpow

/-- **Theorem 5B.5b (`dynamic_eos_vs_bounded_displacement_regime_dichotomy`)**:
Explicit regime comparison between pure dynamic-EoS gradient scaling (`H1`) and uniformly
bounded step displacement (`H3`) with general overshoot `C_ov ≥ 0` and explicit non-catapult
upper step-size cutoff `η < η_cat` (the non-exploding local tubular stability envelope):
1. **Pure Dynamic-EoS Gradient Scaling (`H1`, exact `O(η⁻¹)`)**:
   Under `C_max_H1 = 16 * η² * τ * G_w²` with `τ > 0` and `E_0 > 0`, the holonomy constraint
   `η⁴ * τ³ * E_0 ≤ C_max_H1` simplifies equivalently to `τ ≤ (4 * G_w / √E_0) / η`,
   exhibiting exact `O(η⁻¹)` scaling that reinforces the dynamic EoS ceiling
   `2 / (η * lam_w) + C_ov / lam_w`.
2. **Uniformly Bounded Step Displacement (`H3`, `(C_max / (η⁴ * E_0))^(1/3)` on `(η_cross, η_cat)`)**:
   Under `η * G_max ≤ D_max` (`C_ov ≥ 0`), `C_max = 16 * D_max² * (1 + C_ov * η / 2)²`;
   `(C_max / (η⁴ * E_0))^(1/3)` is strictly tighter than `2 / (η * lam_w) + C_ov / lam_w` **iff**
   `C_max * lam_w³ < 8 * E_0 * η * (1 + C_ov * η / 2)³`, and stays compatible with the
   Kronecker floor `1 / k ≤ τ` precisely on the finite-step window `η⁴ * E_0 ≤ k³ * C_max`.
3. **Non-Catapult Finite-Step Window `η ∈ (η_cross, η_cat)` (Not `η → ∞`)**:
   Within the non-exploding local tubular stability cutoff `η < η_cat` satisfying
   `η_cat⁴ * E_0 ≤ k³ * C_max`, every step size `η ∈ (η_cross, η_cat)` with
   `η_cross = C_max * lam_w³ / (8 * E_0)` simultaneously preserves strict Kronecker slack
   `1 / k < (C_max / (η⁴ * E_0))^(1/3)` and strictly tightens the dynamic EoS ceiling
   `(C_max / (η⁴ * E_0))^(1/3) < 2 / (η * lam_w) + C_ov / lam_w`. -/
theorem dynamic_eos_vs_bounded_displacement_regime_dichotomy
    {k : ℕ} (hk : 0 < k)
    {η η_cat C_ov τ E_0 lam_w G_w G_max D_max : ℝ}
    (hη : 0 < η) (hη_cat : η < η_cat) (hCov : 0 ≤ C_ov) (hτ : 0 < τ) (hE0 : 0 < E_0)
    (hlam : 0 < lam_w) (hGw : 0 ≤ G_w) (hGmax : 0 ≤ G_max) (hDmax : 0 < D_max)
    (hdisp : η * G_max ≤ D_max)
    (hcat_tubular :
      η_cat ^ 4 * E_0 ≤ (k : ℝ) ^ 3 * (16 * D_max ^ 2 * (1 + C_ov * η / 2) ^ 2)) :
    let eos_ceil := 2 / (η * lam_w) + C_ov / lam_w
    let C_max_H1 := 16 * η ^ 2 * τ * G_w ^ 2
    let C_max := 16 * D_max ^ 2 * (1 + C_ov * η / 2) ^ 2
    let η_cross := C_max * lam_w ^ 3 / (8 * E_0)
    -- (a) Pure dynamic EoS scaling: exact O(η⁻¹) simplification reinforcing EoS ceiling
    ((η ^ 4 * τ ^ 3 * E_0 ≤ C_max_H1 ↔ τ ≤ (4 * G_w / Real.sqrt E_0) / η) ∧
      (τ ≤ eos_ceil → η ^ 4 * τ ^ 3 * E_0 ≤ C_max_H1 →
        τ ≤ min eos_ceil ((4 * G_w / Real.sqrt E_0) / η))) ∧
    -- (b) Bounded step displacement: commutator bound, strict tightness iff, and Kronecker window iff
    (16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 ≤ C_max ∧
      ((C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) < eos_ceil ↔
        C_max * lam_w ^ 3 < 8 * E_0 * η * (1 + C_ov * η / 2) ^ 3) ∧
      (1 / (k : ℝ) ≤ (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) ↔
        η ^ 4 * E_0 ≤ (k : ℝ) ^ 3 * C_max) ∧
      ((∃ τ_adm : ℝ, 1 / (k : ℝ) ≤ τ_adm ∧ η ^ 4 * τ_adm ^ 3 * E_0 ≤ C_max) ↔
        η ^ 4 * E_0 ≤ (k : ℝ) ^ 3 * C_max)) ∧
    -- (c) Non-catapult local tubular stability window η ∈ (η_cross, η_cat)
    (1 / (k : ℝ) < (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) ∧
      (η_cross < η →
        1 / (k : ℝ) < (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) ∧
        (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) < eos_ceil)) := by
  intro eos_ceil C_max_H1 C_max η_cross
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hsqrtE : 0 < Real.sqrt E_0 := Real.sqrt_pos.mpr hE0
  have h1p_pos : 0 < 1 + C_ov * η / 2 := by positivity
  have hCmax_pos : 0 < C_max := by dsimp [C_max]; positivity
  have hden_hol : 0 < η ^ 4 * E_0 := by positivity
  -- (a) Pure dynamic EoS O(η⁻¹) equivalence
  have hH1_iff : η ^ 4 * τ ^ 3 * E_0 ≤ C_max_H1 ↔ τ ≤ (4 * G_w / Real.sqrt E_0) / η := by
    have hη2τ_pos : 0 < η ^ 2 * τ := by positivity
    have hcancel : η ^ 4 * τ ^ 3 * E_0 ≤ C_max_H1 ↔
        (η * τ * Real.sqrt E_0) ^ 2 ≤ (4 * G_w) ^ 2 := by
      have hlhs : η ^ 4 * τ ^ 3 * E_0 = (η ^ 2 * τ) * ((η * τ * Real.sqrt E_0) ^ 2) := by
        rw [mul_pow, mul_pow, Real.sq_sqrt hE0.le]
        ring
      have hrhs : C_max_H1 = (η ^ 2 * τ) * ((4 * G_w) ^ 2) := by
        dsimp [C_max_H1]; ring
      rw [hlhs, hrhs]
      constructor
      · exact fun h => le_of_mul_le_mul_left h hη2τ_pos
      · exact fun h => mul_le_mul_of_nonneg_left h hη2τ_pos.le
    have hlin_sq : (η * τ * Real.sqrt E_0) ^ 2 ≤ (4 * G_w) ^ 2 ↔
        η * τ * Real.sqrt E_0 ≤ 4 * G_w := by
      have ha_nn : 0 ≤ η * τ * Real.sqrt E_0 := by positivity
      have hb_nn : 0 ≤ 4 * G_w := by positivity
      constructor
      · intro hsq; nlinarith
      · intro hle; exact pow_le_pow_left₀ ha_nn hle 2
    have hdiv_iff : η * τ * Real.sqrt E_0 ≤ 4 * G_w ↔ τ ≤ (4 * G_w / Real.sqrt E_0) / η := by
      rw [le_div_iff₀ hη, le_div_iff₀ hsqrtE]
      constructor <;> intro h <;> linarith
    exact hcancel.trans (hlin_sq.trans hdiv_iff)
  have hH1_min : τ ≤ eos_ceil → η ^ 4 * τ ^ 3 * E_0 ≤ C_max_H1 →
      τ ≤ min eos_ceil ((4 * G_w / Real.sqrt E_0) / η) :=
    fun heos hhol => le_min heos (hH1_iff.mp hhol)
  -- (b1) Commutator ceiling under η * G_max ≤ D_max
  have hcomm_le : 16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 ≤ C_max := by
    have hsq : (η * G_max) ^ 2 ≤ D_max ^ 2 :=
      pow_le_pow_left₀ (mul_nonneg hη.le hGmax) hdisp 2
    dsimp [C_max]
    have h1 := mul_le_mul_of_nonneg_left hsq (by norm_num : (0 : ℝ) ≤ 16)
    have h2 := mul_le_mul_of_nonneg_right h1 (sq_nonneg (1 + C_ov * η / 2))
    linarith [show 16 * (η * G_max) ^ 2 * (1 + C_ov * η / 2) ^ 2 =
      16 * η ^ 2 * G_max ^ 2 * (1 + C_ov * η / 2) ^ 2 by ring]
  -- (b2) Strict tightness over dynamic EoS ceiling
  have heos_eq : eos_ceil = 2 * (1 + C_ov * η / 2) / (η * lam_w) := by
    dsimp [eos_ceil]
    field_simp [hη.ne', hlam.ne']
  have heos_pos : 0 < eos_ceil := by rw [heos_eq]; positivity
  have htight_iff : (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) < eos_ceil ↔
      C_max * lam_w ^ 3 < 8 * E_0 * η * (1 + C_ov * η / 2) ^ 3 := by
    rw [rpow_one_third_lt_iff (div_pos hCmax_pos hden_hol).le heos_pos.le, heos_eq]
    have hpow_eos : (2 * (1 + C_ov * η / 2) / (η * lam_w)) ^ 3 =
        8 * (1 + C_ov * η / 2) ^ 3 / (η ^ 3 * lam_w ^ 3) := by
      rw [div_pow]
      congr 1 <;> ring
    rw [hpow_eos, div_lt_div_iff₀ hden_hol (by positivity)]
    have hη3_pos : 0 < η ^ 3 := pow_pos hη 3
    have hlhs_f : C_max * (η ^ 3 * lam_w ^ 3) = η ^ 3 * (C_max * lam_w ^ 3) := by ring
    have hrhs_f : 8 * (1 + C_ov * η / 2) ^ 3 * (η ^ 4 * E_0) =
        η ^ 3 * (8 * E_0 * η * (1 + C_ov * η / 2) ^ 3) := by ring
    rw [hlhs_f, hrhs_f]
    constructor
    · exact fun h => lt_of_mul_lt_mul_left h hη3_pos.le
    · exact fun h => mul_lt_mul_of_pos_left h hη3_pos
  -- (b3) Compatibility with Kronecker floor 1 / k ≤ τ
  have hfloor_iff : 1 / (k : ℝ) ≤ (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) ↔
      η ^ 4 * E_0 ≤ (k : ℝ) ^ 3 * C_max := by
    rw [le_rpow_one_third_iff (div_pos hCmax_pos hden_hol).le (one_div_pos.mpr hk_pos).le]
    rw [div_pow, one_pow, div_le_div_iff₀ (pow_pos hk_pos 3) hden_hol, one_mul, mul_comm C_max]
  have hex_iff : (∃ τ_adm : ℝ, 1 / (k : ℝ) ≤ τ_adm ∧ η ^ 4 * τ_adm ^ 3 * E_0 ≤ C_max) ↔
      η ^ 4 * E_0 ≤ (k : ℝ) ^ 3 * C_max := by
    constructor
    · rintro ⟨τ_adm, hlo, hhi⟩
      have hpow : (1 / (k : ℝ)) ^ 3 ≤ τ_adm ^ 3 :=
        pow_le_pow_left₀ (one_div_pos.mpr hk_pos).le hlo 3
      have h1 : η ^ 4 * (1 / (k : ℝ)) ^ 3 * E_0 ≤ C_max := by
        have hmul := mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hpow (pow_pos hη 4).le) hE0.le
        exact le_trans hmul hhi
      have h2 := mul_le_mul_of_nonneg_left h1 (pow_pos hk_pos 3).le
      have hcancel : (k : ℝ) ^ 3 * (η ^ 4 * (1 / (k : ℝ)) ^ 3 * E_0) = η ^ 4 * E_0 := by
        field_simp [hk_pos.ne']
      rwa [hcancel] at h2
    · intro hwin
      refine ⟨1 / (k : ℝ), le_rfl, ?_⟩
      have hdiv : η ^ 4 * E_0 / (k : ℝ) ^ 3 ≤ C_max :=
        (div_le_iff₀ (pow_pos hk_pos 3)).mpr (by linarith)
      have heq : η ^ 4 * (1 / (k : ℝ)) ^ 3 * E_0 = η ^ 4 * E_0 / (k : ℝ) ^ 3 := by
        field_simp [hk_pos.ne']
      rwa [heq]
  -- (c) Non-catapult local tubular stability window η ∈ (η_cross, η_cat)
  have hstrict_floor : 1 / (k : ℝ) < (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) := by
    have hη4_lt : η ^ 4 * E_0 < (k : ℝ) ^ 3 * C_max := by
      have hp4 : η ^ 4 < η_cat ^ 4 := pow_lt_pow_left₀ hη_cat hη.le (by norm_num)
      exact lt_of_lt_of_le (mul_lt_mul_of_pos_right hp4 hE0) hcat_tubular
    have hcube_lt : (1 / (k : ℝ)) ^ (3 : ℕ) < C_max / (η ^ 4 * E_0) := by
      rw [div_pow, one_pow, div_lt_div_iff₀ (pow_pos hk_pos 3) hden_hol, one_mul, mul_comm C_max]
      exact hη4_lt
    have hrpow := Real.rpow_lt_rpow (pow_nonneg (one_div_pos.mpr hk_pos).le 3) hcube_lt
      (by norm_num : (0 : ℝ) < (1 : ℝ) / 3)
    have hlhs : ((1 / (k : ℝ)) ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) = 1 / (k : ℝ) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (one_div_pos.mpr hk_pos).le]
      norm_num
    rwa [hlhs] at hrpow
  have hwin_both : η_cross < η →
      1 / (k : ℝ) < (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) ∧
      (C_max / (η ^ 4 * E_0)) ^ ((1 : ℝ) / 3) < eos_ceil := by
    intro hcross
    refine ⟨hstrict_floor, htight_iff.mpr ?_⟩
    have hbase : C_max * lam_w ^ 3 < 8 * E_0 * η := by
      dsimp [η_cross] at hcross
      have h8E : 0 < 8 * E_0 := by positivity
      have hm := (div_lt_iff₀ h8E).mp hcross
      linarith
    have h1p_ge1 : (1 : ℝ) ≤ (1 + C_ov * η / 2) ^ 3 :=
      one_le_pow₀ (by linarith [mul_nonneg hCov hη.le])
    have h8Eη_pos : 0 < 8 * E_0 * η := by positivity
    have hscale : 8 * E_0 * η ≤ 8 * E_0 * η * (1 + C_ov * η / 2) ^ 3 := by
      simpa using mul_le_mul_of_nonneg_left h1p_ge1 h8Eη_pos.le
    exact lt_of_lt_of_le hbase hscale
  exact ⟨⟨hH1_iff, hH1_min⟩, ⟨hcomm_le, htight_iff, hfloor_iff, hex_iff⟩,
    ⟨hstrict_floor, hwin_both⟩⟩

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

end
end
end Paper.Ch5Bridge5B
