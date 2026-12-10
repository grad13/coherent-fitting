module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.Deriv.MeanValue
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Operator.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5B.1) — Sub-EoS Envelope Invariance and Third-Order Self-Stabilization Return

Sections 1–2 of Bridge 5B: arbitrary-depth `L ≥ 1` sub-EoS invariance from `t = 0`,
discrete-time third-order self-stabilization return, and dynamic cancellation tension.
-/

namespace Paper.Math.DynamicEoS

open Paper.Vanilla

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

end
end
end Paper.Math.DynamicEoS
