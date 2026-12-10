module

public import Paper.Math.Core.Base
public import Paper.Math.Kronecker.TensionEoS
public import Paper.Math.Kronecker.ConeAlignment
public import Mathlib.Analysis.InnerProductSpace.Basic
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Chapter 1 — Two-Phase Warm-Up to Active `τ_k` Pinch (`G1-B.3`)

Explicit warm-up horizon `warmupHorizon` and two-phase warm-up-to-pinch transition
(`theorem_G1B_part3_two_phase_warmup_to_pinch`): unpinched `t = 0` converse, sub-EoS
Phase-0 radial growth & cone alignment (`0 ≤ t ≤ T_warm`), and Phase-1 pre-saturation
`1/k → 1` recovery activating the dynamic `τ_k` pinch.
-/

namespace Paper.Ch1

open Paper.Vanilla
open scoped BigOperators InnerProductSpace

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 4: Theorem G1-B.3 — Two-Phase Warm-Up → Active `τ_k` Pinch Transition -/

/-- Explicit finite discrete-time warm-up horizon `T_warm` guaranteeing both radial norm activation
`‖w_j(t)‖ ≥ ⟪w_j(t), u⟫ ≥ r_act` and angular defect `γ_j(t) ≤ γ_target` (`cos(w_j, w_ℓ) ≥ 1 - 2 γ_target²`). -/
def warmupHorizon (r_0 r_act η a_min b_norm ξ_bar γ_target : ℝ) : ℕ :=
  max (Nat.ceil ((r_act + r_0) / (η * (a_min * b_norm - ξ_bar))) + 1)
    (Nat.ceil (r_0 / (η * (γ_target * a_min * b_norm - ξ_bar))) + 1)

/-- **Theorem G1-B.3 (Two-Phase Warm-Up-to-Pinch Transition from Small Initialization)**:
Bridges small initialization `r_0 ≪ 1` (`t = 0`) to the active `τ_k`-pinched tubular regime
(`t ≥ T_warm`, strictly before coarse CE margin saturation `T_0`):
1. **Unpinched `t = 0` Converse (Necessity of Radial Warm-Up)**:
   At `t = 0`, when initial curvature `0 < lam_w0 ≤ C_lam * r_0 ^ (2 * L)` and base holonomy
   `0 < E0_init ≤ C_E * r_0 ^ (6 * L)` satisfy the small-scale inequalities
   `η * (C_lam * r_0 ^ (2 * L)) * (M_unpinched + 1 / k) < 2` and
   `η ^ 4 * (C_E * r_0 ^ (6 * L)) * (M_unpinched + 1 / k) ^ 3 < C_max` (`M_unpinched ≥ 0`),
   the initial pinch radius satisfies `M_unpinched < pinchRadius k η lam_w0 C_max E0_init`
   (arbitrary excess tension `τ_k` is admissible at `t = 0`; no pinching occurs before warm-up);
2. **Phase 0 (`0 ≤ t ≤ T_warm` — Sub-EoS Radial Growth & Spontaneous Cone Entry)**:
   Along `k` unit trajectories `w j = sgdUnitTraj (w0 j) b η (a_gain j) (ξ j)` (`0 < k`,
   `‖w0 j‖ ≤ r_0`, `a_gain j τ ≥ a_min > 0`, `‖∑_{τ<t} ξ j τ‖ ≤ t * ξ_bar`) under coherent SNR
   dominance `ξ_bar < γ_target * a_min * ‖b‖` (`0 < γ_target < 1`, `0 < r_act`):
   - While the sub-EoS radius envelope `r_env(t)` satisfies `r_env 0 = r_0 < r_EoS` and
     `r_env(t + 1) ≤ r_env(t) + η * G_env` with `C_S * r_EoS ^ (2 * L) = 2 / η`, sharpness
     `S(t) ≤ C_S * r_env(t) ^ (2 * L)` remains strictly sub-EoS (`S(t) ≤ 2 / η`) across the
     sub-EoS envelope horizon `(t : ℝ) * (η * G_env) ≤ r_EoS - r_0`;
   - For **every** step `t ≥ warmupHorizon r_0 r_act η a_min ‖b‖ ξ_bar γ_target`:
     * **Radial activation**: `∀ j, r_act ≤ @inner ℝ E _ (w j t) (‖b‖⁻¹ • b) ∧ r_act ≤ ‖w j t‖`;
     * **Angular tube**: `∀ j, 1 - (@inner ℝ E _ (w j t) (‖b‖⁻¹ • b) / ‖w j t‖) ^ 2 ≤ γ_target ^ 2`;
     * **Pairwise cosine alignment**:
       `∀ j l, 1 - 2 * γ_target ^ 2 ≤ @inner ℝ E _ (w j t) (w l t) / (‖w j t‖ * ‖w l t‖)`;
3. **Phase 1 (`T_warm ≤ t < T_0` — Pre-Saturation Tubular `1/k → 1` Recovery & Active `τ_k` Pinch)**:
   At any post-warmup pre-saturation step `t ≥ T_warm` where logit margin satisfies `|γ_margin| ≤
   γ_warm` (keeping binary-CE Fisher factor `p(γ)(1 - p(γ)) ≥ exp(-γ_warm) / (1 + exp(-γ_warm))² > 0`,
   strictly unsaturated), tubular derivative alignment closes the `1/k → 1` dilution to yield
   `cancellationTension a_alloc * lam_act ≤ S_post` (`S_post ≤ 2 / η + C_ov`, `0 < lam_act`) and
   tubular holonomy yields `η ^ 4 * (cancellationTension a_alloc) ^ 3 * E_act ≤ C_max` (`0 < E_act`)
   for `IsCCAlloc a_alloc`:
   the excess tension is pinched strictly to
   `∑ j : Fin k, (a_alloc j - 1 / k) ^ 2 = cancellationTension a_alloc - 1 / k ≤
     dynamicPinchRadius k η C_ov lam_act C_max E_act`. -/
theorem theorem_G1B_part3_two_phase_warmup_to_pinch
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {k L : ℕ} (hk : 0 < k)
    -- Small-init unpinched t = 0 parameters
    {η C_max lam_w0 E0_init C_lam C_E r_0 M_unpinched : ℝ}
    (hη : 0 < η) (hC_max : 0 < C_max)
    (hlam0_pos : 0 < lam_w0) (hlam0_ub : lam_w0 ≤ C_lam * r_0 ^ (2 * L))
    (hE0_pos : 0 < E0_init) (hE0_ub : E0_init ≤ C_E * r_0 ^ (6 * L))
    (hM_nn : 0 ≤ M_unpinched)
    (hsmall_eos : η * (C_lam * r_0 ^ (2 * L)) * (M_unpinched + 1 / (k : ℝ)) < 2)
    (hsmall_hol : η ^ 4 * (C_E * r_0 ^ (6 * L)) * (M_unpinched + 1 / (k : ℝ)) ^ 3 < C_max)
    -- Phase 0 sub-EoS envelope & multi-unit SGD trajectory parameters
    {r_EoS G_env C_S : ℝ} (r_env S_seq : ℕ → ℝ)
    (hr0_nn : 0 ≤ r_0) (hr0_lt : r_0 < r_EoS) (hG_env : 0 < G_env) (hCS : 0 < C_S)
    (hEoS_wall : C_S * r_EoS ^ (2 * L) = 2 / η)
    (hrenv0 : r_env 0 = r_0)
    (hrenv_step : ∀ t : ℕ, 0 ≤ r_env t ∧ r_env (t + 1) ≤ r_env t + η * G_env)
    (hS_env : ∀ t : ℕ, S_seq t ≤ C_S * (r_env t) ^ (2 * L))
    (w0 : Fin k → E) (b : E) (hb : 0 < ‖b‖)
    (a_gain : Fin k → ℕ → ℝ) (ξ : Fin k → ℕ → E)
    {a_min ξ_bar r_act γ_target : ℝ}
    (ha_min : 0 < a_min) (hξ_nn : 0 ≤ ξ_bar)
    (hr_act : 0 < r_act) (hγ_pos : 0 < γ_target) (hγ_lt1 : γ_target < 1)
    (hsnr : ξ_bar < γ_target * a_min * ‖b‖)
    (hw0_bd : ∀ j : Fin k, ‖w0 j‖ ≤ r_0)
    (ha_bd : ∀ (j : Fin k) (τ : ℕ), a_min ≤ a_gain j τ)
    (hξ_bd : ∀ (j : Fin k) (t : ℕ), ‖∑ τ ∈ Finset.range t, ξ j τ‖ ≤ (t : ℝ) * ξ_bar)
    -- Phase 1 post-warmup pre-saturation pinch parameters
    (a_alloc : Fin k → ℝ) (ha_sum : IsCCAlloc a_alloc)
    {C_ov lam_act E_act S_post γ_margin γ_warm : ℝ}
    (hCov_nn : 0 ≤ C_ov) (hlam_act : 0 < lam_act) (hE_act : 0 < E_act)
    (hmargin_pre : |γ_margin| ≤ γ_warm) (hγ_warm_nn : 0 ≤ γ_warm)
    (htub_eos : cancellationTension a_alloc * lam_act ≤ S_post)
    (hdyn_eos : S_post ≤ 2 / η + C_ov)
    (htub_hol : η ^ 4 * (cancellationTension a_alloc) ^ 3 * E_act ≤ C_max) :
    let u : E := ‖b‖⁻¹ • b
    let w : Fin k → ℕ → E := fun j => sgdUnitTraj (w0 j) b η (a_gain j) (ξ j)
    let T_warm : ℕ := warmupHorizon r_0 r_act η a_min ‖b‖ ξ_bar γ_target
    let p_sig : ℝ → ℝ := fun z => (1 + Real.exp (-z))⁻¹
    -- (1) Necessity of warm-up: τ_k is unpinched at t = 0
    (M_unpinched < pinchRadius k η lam_w0 C_max E0_init) ∧
    -- (2a) Phase 0 sub-EoS invariance
    (∀ t : ℕ, (t : ℝ) * (η * G_env) ≤ r_EoS - r_0 →
      r_env t ≤ r_EoS ∧ S_seq t ≤ 2 / η) ∧
    -- (2b) Phase 0 finite-time radial activation & directional cone alignment for all t ≥ T_warm
    (0 < T_warm ∧
      ∀ t : ℕ, T_warm ≤ t →
        (∀ j : Fin k, r_act ≤ @inner ℝ E _ (w j t) u ∧ r_act ≤ ‖w j t‖) ∧
        (∀ j : Fin k, 1 - (@inner ℝ E _ (w j t) u / ‖w j t‖) ^ 2 ≤ γ_target ^ 2) ∧
        (∀ j l : Fin k,
          1 - 2 * γ_target ^ 2 ≤ @inner ℝ E _ (w j t) (w l t) / (‖w j t‖ * ‖w l t‖))) ∧
    -- (3) Phase 1 pre-saturation Fisher positivity & active τ_k pinch
    ((Real.exp (-γ_warm) / (1 + Real.exp (-γ_warm)) ^ 2 ≤
        p_sig γ_margin * (1 - p_sig γ_margin) ∧
      0 < Real.exp (-γ_warm) / (1 + Real.exp (-γ_warm)) ^ 2) ∧
      ∑ j : Fin k, (a_alloc j - 1 / (k : ℝ)) ^ 2 = cancellationTension a_alloc - 1 / (k : ℝ) ∧
      ∑ j : Fin k, (a_alloc j - 1 / (k : ℝ)) ^ 2 ≤
        dynamicPinchRadius k η C_ov lam_act C_max E_act) := by
  intro u w T_warm p_sig
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have _ := hC_max; have _ := hM_nn; have _ := hr0_nn; have _ := hr0_lt
  have _ := hG_env; have _ := hξ_nn; have _ := hr_act; have _ := hγ_warm_nn; have _ := hCov_nn
  -- (1) Unpinched at t = 0
  have hunpinched : M_unpinched < pinchRadius k η lam_w0 C_max E0_init := by
    set B_thr : ℝ := M_unpinched + 1 / (k : ℝ)
    have hB_pos : 0 < B_thr := by dsimp [B_thr]; positivity
    have heos_gt : B_thr < 2 / (η * lam_w0) := by
      rw [lt_div_iff₀ (mul_pos hη hlam0_pos)]
      have h1 : η * lam_w0 * B_thr ≤ η * (C_lam * r_0 ^ (2 * L)) * B_thr := by
        have := mul_le_mul_of_nonneg_left hlam0_ub hη.le
        exact mul_le_mul_of_nonneg_right this hB_pos.le
      linarith
    have hhol_gt : B_thr < (C_max / (η ^ 4 * E0_init)) ^ ((1 : ℝ) / 3) := by
      have hden_pos : 0 < η ^ 4 * E0_init := mul_pos (pow_pos hη 4) hE0_pos
      have hcube : B_thr ^ (3 : ℕ) < C_max / (η ^ 4 * E0_init) := by
        rw [lt_div_iff₀ hden_pos]
        have h1 : B_thr ^ (3 : ℕ) * (η ^ 4 * E0_init) ≤
            η ^ 4 * (C_E * r_0 ^ (6 * L)) * B_thr ^ (3 : ℕ) := by
          have := mul_le_mul_of_nonneg_left hE0_ub (pow_pos hη 4).le
          have := mul_le_mul_of_nonneg_right this (pow_nonneg hB_pos.le 3)
          linarith
        linarith
      have hrpow := Real.rpow_lt_rpow (pow_nonneg hB_pos.le 3) hcube
        (by norm_num : (0 : ℝ) < (1 : ℝ) / 3)
      have hlhs : (B_thr ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) = B_thr := by
        rw [← Real.rpow_natCast B_thr 3, ← Real.rpow_mul hB_pos.le]
        norm_num
      rwa [hlhs] at hrpow
    have hmin_gt : B_thr < min (2 / (η * lam_w0)) ((C_max / (η ^ 4 * E0_init)) ^ ((1 : ℝ) / 3)) :=
      lt_min heos_gt hhol_gt
    unfold pinchRadius
    dsimp [B_thr] at hmin_gt
    linarith
  -- (2a) Sub-EoS envelope invariance
  have hsub_eos : ∀ t : ℕ, (t : ℝ) * (η * G_env) ≤ r_EoS - r_0 →
      r_env t ≤ r_EoS ∧ S_seq t ≤ 2 / η := by
    have hlin : ∀ t : ℕ, r_env t ≤ r_0 + (t : ℝ) * (η * G_env) := by
      intro t
      induction t with
      | zero => simp [hrenv0]
      | succ m ih =>
        have hcast : ((m + 1 : ℕ) : ℝ) = (m : ℝ) + 1 := by push_cast; ring
        rw [hcast]
        linarith [(hrenv_step m).2, ih]
    intro t ht
    have hr_le : r_env t ≤ r_EoS := by linarith [hlin t]
    have hpow : (r_env t) ^ (2 * L) ≤ r_EoS ^ (2 * L) :=
      pow_le_pow_left₀ (hrenv_step t).1 hr_le (2 * L)
    have hS_le : S_seq t ≤ 2 / η := by
      calc S_seq t ≤ C_S * (r_env t) ^ (2 * L) := hS_env t
        _ ≤ C_S * r_EoS ^ (2 * L) := mul_le_mul_of_nonneg_left hpow hCS.le
        _ = 2 / η := hEoS_wall
    exact ⟨hr_le, hS_le⟩
  -- (2b) Phase 0 finite-time radial growth & cone entry at t ≥ T_warm
  have hTwarm_pos : 0 < T_warm := by
    dsimp [T_warm, warmupHorizon]
    exact lt_of_lt_of_le (Nat.succ_pos _) (le_max_left _ _)
  have hdrift_pos : 0 < a_min * ‖b‖ - ξ_bar := by
    have h1 : γ_target * (a_min * ‖b‖) < 1 * (a_min * ‖b‖) :=
      mul_lt_mul_of_pos_right hγ_lt1 (mul_pos ha_min hb)
    nlinarith
  have hcone_denom_pos : 0 < γ_target * a_min * ‖b‖ - ξ_bar := by linarith
  have hphase0_done : ∀ t : ℕ, T_warm ≤ t →
      (∀ j : Fin k, r_act ≤ @inner ℝ E _ (w j t) u ∧ r_act ≤ ‖w j t‖) ∧
      (∀ j : Fin k, 1 - (@inner ℝ E _ (w j t) u / ‖w j t‖) ^ 2 ≤ γ_target ^ 2) ∧
      (∀ j l : Fin k,
        1 - 2 * γ_target ^ 2 ≤ @inner ℝ E _ (w j t) (w l t) / (‖w j t‖ * ‖w l t‖)) := by
    intro t ht
    have ht_pos : 0 < t := lt_of_lt_of_le hTwarm_pos ht
    have ht_r : (0 : ℝ) < (t : ℝ) := Nat.cast_pos.mpr ht_pos
    have ht1_nat : Nat.ceil ((r_act + r_0) / (η * (a_min * ‖b‖ - ξ_bar))) < t := by
      have h1 : Nat.ceil ((r_act + r_0) / (η * (a_min * ‖b‖ - ξ_bar))) + 1 ≤ T_warm :=
        le_max_left _ _
      omega
    have ht2_nat :
        Nat.ceil (r_0 / (η * (γ_target * a_min * ‖b‖ - ξ_bar))) < t := by
      have h2 : Nat.ceil (r_0 / (η * (γ_target * a_min * ‖b‖ - ξ_bar))) + 1 ≤ T_warm :=
        le_max_right _ _
      omega
    have ht1_real : (r_act + r_0) / (η * (a_min * ‖b‖ - ξ_bar)) < (t : ℝ) :=
      lt_of_le_of_lt (Nat.le_ceil _) (Nat.cast_lt.mpr ht1_nat)
    have ht2_real : r_0 / (η * (γ_target * a_min * ‖b‖ - ξ_bar)) < (t : ℝ) :=
      lt_of_le_of_lt (Nat.le_ceil _) (Nat.cast_lt.mpr ht2_nat)
    have hrad_ineq : r_act + r_0 < (t : ℝ) * (η * (a_min * ‖b‖ - ξ_bar)) :=
      (div_lt_iff₀ (mul_pos hη hdrift_pos)).mp ht1_real
    have hcone_ineq : r_0 < (t : ℝ) * (η * (γ_target * a_min * ‖b‖ - ξ_bar)) :=
      (div_lt_iff₀ (mul_pos hη hcone_denom_pos)).mp ht2_real
    have hA_lb : ∀ j : Fin k, (t : ℝ) * a_min ≤ ∑ τ ∈ Finset.range t, a_gain j τ := fun j => by
      calc (t : ℝ) * a_min
          = ∑ _τ ∈ Finset.range t, a_min := by
              rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
        _ ≤ ∑ τ ∈ Finset.range t, a_gain j τ :=
            Finset.sum_le_sum fun τ _ => ha_bd j τ
    have hA_pos : ∀ j : Fin k, 0 < ∑ τ ∈ Finset.range t, a_gain j τ :=
      fun j => lt_of_lt_of_le (mul_pos ht_r ha_min) (hA_lb j)
    have hγ_le_target : ∀ j : Fin k,
        alignmentNoiseRatio (w0 j) b η (a_gain j) (ξ j) t ≤ γ_target := fun j => by
      unfold alignmentNoiseRatio
      set A_j := ∑ τ ∈ Finset.range t, a_gain j τ
      have hden_pos : 0 < η * A_j * ‖b‖ := mul_pos (mul_pos hη (hA_pos j)) hb
      have hden_lo : η * ((t : ℝ) * a_min) * ‖b‖ ≤ η * A_j * ‖b‖ :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hA_lb j) hη.le) hb.le
      have hnum_hi : ‖w0 j‖ + η * ‖∑ τ ∈ Finset.range t, ξ j τ‖ ≤
          r_0 + η * ((t : ℝ) * ξ_bar) :=
        add_le_add (hw0_bd j) (mul_le_mul_of_nonneg_left (hξ_bd j t) hη.le)
      rw [div_le_iff₀ hden_pos]
      have h2 : γ_target * (η * ((t : ℝ) * a_min) * ‖b‖) ≤ γ_target * (η * A_j * ‖b‖) :=
        mul_le_mul_of_nonneg_left hden_lo hγ_pos.le
      have hcone_exp : (t : ℝ) * (η * (γ_target * a_min * ‖b‖ - ξ_bar)) =
          γ_target * (η * ((t : ℝ) * a_min) * ‖b‖) - η * ((t : ℝ) * ξ_bar) := by ring
      linarith only [hcone_ineq, hcone_exp, hnum_hi, h2]
    have hγ_lt1_j : ∀ j : Fin k,
        alignmentNoiseRatio (w0 j) b η (a_gain j) (ξ j) t < 1 :=
      fun j => lt_of_le_of_lt (hγ_le_target j) hγ_lt1
    have hrad_exp : (t : ℝ) * (η * (a_min * ‖b‖ - ξ_bar)) =
        η * ((t : ℝ) * a_min) * ‖b‖ - η * ((t : ℝ) * ξ_bar) := by ring
    refine ⟨fun j => ?_, fun j => ?_, fun j l => ?_⟩
    · obtain ⟨⟨hu_norm, hlb, _, _, _, _, _⟩, _, _, _⟩ :=
        theorem_G1A_multistep_sgd_cone_alignment
          (w0 j) (w0 j) b hη hb (a_gain j) (a_gain j) (ξ j) (ξ j) t
          (hA_pos j) (hA_pos j) (hγ_lt1_j j) (hγ_lt1_j j)
      have hden_lo : η * ((t : ℝ) * a_min) * ‖b‖ ≤
          η * (∑ τ ∈ Finset.range t, a_gain j τ) * ‖b‖ :=
        mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hA_lb j) hη.le) hb.le
      have hnum_hi : ‖w0 j‖ + η * ‖∑ τ ∈ Finset.range t, ξ j τ‖ ≤
          r_0 + η * ((t : ℝ) * ξ_bar) :=
        add_le_add (hw0_bd j) (mul_le_mul_of_nonneg_left (hξ_bd j t) hη.le)
      have hrad_j : r_act ≤ @inner ℝ E _ (w j t) u := by
        change η * (∑ τ ∈ Finset.range t, a_gain j τ) * ‖b‖ -
            (‖w0 j‖ + η * ‖∑ τ ∈ Finset.range t, ξ j τ‖) ≤
          @inner ℝ E _ (w j t) u at hlb
        linarith only [hlb, hden_lo, hnum_hi, hrad_ineq, hrad_exp]
      have hnorm_ge : @inner ℝ E _ (w j t) u ≤ ‖w j t‖ := by
        calc @inner ℝ E _ (w j t) u
            ≤ ‖w j t‖ * ‖u‖ := real_inner_le_norm (w j t) u
          _ = ‖w j t‖ := by rw [hu_norm, mul_one]
      exact ⟨hrad_j, hrad_j.trans hnorm_ge⟩
    · obtain ⟨_, ⟨hγ_nn_j, _, htube_j, _, _, _, _, _⟩, _, _⟩ :=
        theorem_G1A_multistep_sgd_cone_alignment
          (w0 j) (w0 j) b hη hb (a_gain j) (a_gain j) (ξ j) (ξ j) t
          (hA_pos j) (hA_pos j) (hγ_lt1_j j) (hγ_lt1_j j)
      exact htube_j.trans (pow_le_pow_left₀ hγ_nn_j (hγ_le_target j) 2)
    · obtain ⟨_, ⟨hγ_nn_j, _, _, _, _, _, _, _⟩, _, ⟨_, hcos_jl, _⟩⟩ :=
        theorem_G1A_multistep_sgd_cone_alignment
          (w0 j) (w0 l) b hη hb (a_gain j) (a_gain l) (ξ j) (ξ l) t
          (hA_pos j) (hA_pos l) (hγ_lt1_j j) (hγ_lt1_j l)
      have hmax_le :
          max (alignmentNoiseRatio (w0 j) b η (a_gain j) (ξ j) t)
            (alignmentNoiseRatio (w0 l) b η (a_gain l) (ξ l) t) ≤ γ_target :=
        max_le (hγ_le_target j) (hγ_le_target l)
      have hmax_nn :
          0 ≤ max (alignmentNoiseRatio (w0 j) b η (a_gain j) (ξ j) t)
            (alignmentNoiseRatio (w0 l) b η (a_gain l) (ξ l) t) :=
        le_trans hγ_nn_j (le_max_left _ _)
      have hsq_le := pow_le_pow_left₀ hmax_nn hmax_le 2
      linarith only [hcos_jl, hsq_le]
  -- (3) Phase 1 pre-saturation Fisher positivity & active τ_k pinch
  have hfisher :
      Real.exp (-γ_warm) / (1 + Real.exp (-γ_warm)) ^ 2 ≤
        p_sig γ_margin * (1 - p_sig γ_margin) ∧
      0 < Real.exp (-γ_warm) / (1 + Real.exp (-γ_warm)) ^ 2 := by
    have hsig_eq : ∀ z : ℝ,
        Real.exp (-z) / (1 + Real.exp (-z)) ^ 2 = 1 / (2 + Real.exp z + Real.exp (-z)) := by
      intro z
      have h1 : 0 < (1 + Real.exp (-z)) ^ 2 := by
        have hp := Real.exp_pos (-z); positivity
      have h2 : 0 < 2 + Real.exp z + Real.exp (-z) := by
        have hp1 := Real.exp_pos z; have hp2 := Real.exp_pos (-z); linarith only [hp1, hp2]
      have hexp_prod : Real.exp z * Real.exp (-z) = 1 := by
        rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      rw [div_eq_div_iff h1.ne' h2.ne']
      nlinarith only [hexp_prod]
    have hp_id : ∀ z : ℝ,
        p_sig z * (1 - p_sig z) = Real.exp (-z) / (1 + Real.exp (-z)) ^ 2 := by
      intro z
      dsimp [p_sig]
      have h1 : (1 + Real.exp (-z)) ≠ 0 := by
        have hp := Real.exp_pos (-z); linarith only [hp]
      field_simp [h1]
      ring
    have hpos_warm : 0 < Real.exp (-γ_warm) / (1 + Real.exp (-γ_warm)) ^ 2 := by
      have hexp := Real.exp_pos (-γ_warm)
      positivity
    refine ⟨?_, hpos_warm⟩
    rw [hp_id γ_margin, hsig_eq γ_margin, hsig_eq γ_warm]
    have hcosh_le :
        Real.exp γ_margin + Real.exp (-γ_margin) ≤
          Real.exp γ_warm + Real.exp (-γ_warm) := by
      have habs_eq :
          Real.exp γ_margin + Real.exp (-γ_margin) =
            Real.exp |γ_margin| + Real.exp (-|γ_margin|) := by
        rcases le_or_gt 0 γ_margin with hnn | hneg
        · rw [abs_of_nonneg hnn]
        · rw [abs_of_neg hneg, neg_neg, add_comm]
      rw [habs_eq]
      set a := Real.exp |γ_margin|
      set b_w := Real.exp γ_warm
      have ha_ge1 : 1 ≤ a := Real.one_le_exp (abs_nonneg _)
      have ha_pos : 0 < a := Real.exp_pos _
      have hbw_pos : 0 < b_w := Real.exp_pos _
      have ha_le_bw : a ≤ b_w := Real.exp_le_exp.mpr hmargin_pre
      have ha_inv : Real.exp (-|γ_margin|) = a⁻¹ := Real.exp_neg _
      have hbw_inv : Real.exp (-γ_warm) = b_w⁻¹ := Real.exp_neg _
      rw [ha_inv, hbw_inv]
      have hab_ge1 : 1 ≤ a * b_w := by
        have hbw_ge1 : 1 ≤ b_w := le_trans ha_ge1 ha_le_bw
        nlinarith only [ha_ge1, hbw_ge1]
      have hdiff_nn : 0 ≤ (b_w - a) * (a * b_w - 1) / (a * b_w) :=
        div_nonneg (mul_nonneg (sub_nonneg.mpr ha_le_bw) (sub_nonneg.mpr hab_ge1))
          (mul_pos ha_pos hbw_pos).le
      have hid : (b_w + b_w⁻¹) - (a + a⁻¹) = (b_w - a) * (a * b_w - 1) / (a * b_w) := by
        field_simp [ha_pos.ne', hbw_pos.ne']
        ring
      linarith only [hdiff_nn, hid]
    have hden1 : 0 < 2 + Real.exp γ_margin + Real.exp (-γ_margin) := by
      have hp1 := Real.exp_pos γ_margin; have hp2 := Real.exp_pos (-γ_margin)
      linarith only [hp1, hp2]
    exact one_div_le_one_div_of_le hden1 (by linarith only [hcosh_le])
  have hpyth := cc_pythagorean hk ha_sum
  have hdev_eq : ∑ j : Fin k, (a_alloc j - 1 / (k : ℝ)) ^ 2 =
      cancellationTension a_alloc - 1 / (k : ℝ) := by
    change cancellationTension a_alloc = (1 : ℝ) / (k : ℝ) +
      ∑ j : Fin k, (a_alloc j - 1 / (k : ℝ)) ^ 2 at hpyth
    linarith only [hpyth]
  have hτ_nn : 0 ≤ cancellationTension a_alloc := sqNorm_nonneg a_alloc
  have hτ_eos : cancellationTension a_alloc ≤ (2 + η * C_ov) / (η * lam_act) := by
    rw [le_div_iff₀ (mul_pos hη hlam_act)]
    have h1 : cancellationTension a_alloc * lam_act ≤ 2 / η + C_ov := htub_eos.trans hdyn_eos
    have h2 := mul_le_mul_of_nonneg_left h1 hη.le
    have hrew : η * (2 / η + C_ov) = 2 + η * C_ov := by
      field_simp [hη.ne']
    have h3 : η * (cancellationTension a_alloc * lam_act) =
        cancellationTension a_alloc * (η * lam_act) := by ring
    linarith only [h2, hrew, h3]
  have hτ_hol : cancellationTension a_alloc ≤ (C_max / (η ^ 4 * E_act)) ^ ((1 : ℝ) / 3) := by
    have hden_pos : 0 < η ^ 4 * E_act := mul_pos (pow_pos hη 4) hE_act
    have hcube : (cancellationTension a_alloc) ^ (3 : ℕ) ≤ C_max / (η ^ 4 * E_act) := by
      rw [le_div_iff₀ hden_pos]
      have hrew : (cancellationTension a_alloc) ^ (3 : ℕ) * (η ^ 4 * E_act) =
          η ^ 4 * (cancellationTension a_alloc) ^ 3 * E_act := by ring
      linarith only [htub_hol, hrew]
    have hrpow := Real.rpow_le_rpow (pow_nonneg hτ_nn 3) hcube
      (by norm_num : (0 : ℝ) ≤ (1 : ℝ) / 3)
    have hlhs : ((cancellationTension a_alloc) ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) =
        cancellationTension a_alloc := by
      rw [← Real.rpow_natCast (cancellationTension a_alloc) 3, ← Real.rpow_mul hτ_nn]
      norm_num
    rwa [hlhs] at hrpow
  have hpinch_act :
      ∑ j : Fin k, (a_alloc j - 1 / (k : ℝ)) ^ 2 ≤
        dynamicPinchRadius k η C_ov lam_act C_max E_act := by
    rw [hdev_eq]
    unfold dynamicPinchRadius
    have hmin_le := le_min hτ_eos hτ_hol
    linarith only [hmin_le]
  exact ⟨hunpinched, hsub_eos, ⟨hTwarm_pos, hphase0_done⟩, ⟨hfisher, hdev_eq, hpinch_act⟩⟩

end
end
end Paper.Ch1
