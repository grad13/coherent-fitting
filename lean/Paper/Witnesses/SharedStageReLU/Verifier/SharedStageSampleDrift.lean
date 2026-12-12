module

public import Paper.Witnesses.SharedStageReLU.Verifier.SharedStageReadout
import Mathlib.Tactic

/-!
# Paper.Witnesses.SharedStageReLU.Verifier.SharedStageSampleDrift — Per-Step Softmax, Sample-Gradient & Class-Slot Averages

Establishes per-step sample-level `sharedNegDa` interval bounds (`ratchetDaBoundsI`), class-slot
mini-batch averages (`ratchetSlotAvg_bounds`), and noisy-slot perturbation caps (`ratchetNoisyBatch_abs_le`)
whenever `RatchetStateHolds` and `ratchetStepGatesOk` hold at step `t < cfg.N_tot`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla Paper.Ch5
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

def ratchetDaBoundsI (cfg : RatchetIntConfig) (st : RatchetIntState) :
    ℤ × ℤ × ℤ × ℤ × ℤ × ℤ :=
  let (_, _, _, dpoth, coarse_lo, coarse_hi, sib_lo, sib_hi, oth_lo) := ratchetMarginsI cfg st
  let oth_hi := ratchetOthHiI cfg st
  let R_opp_hi := cfg.kSibI * expHiI (-coarse_lo)
  let R_opp_lo := cfg.kSibI * expLoI (-coarse_hi)
  let e_sib_lo := expLoI (-sib_hi); let e_sib_hi := expHiI (-sib_lo)
  let e_oth_lo := expLoI (-oth_hi); let e_oth_hi := expHiI (-oth_lo)
  let D_same_lo := e_sib_lo + (cfg.kSibI - 2) * e_oth_lo
  let D_same_hi := e_sib_hi + (cfg.kSibI - 2) * e_oth_hi
  let p_opp_hi := cdivI (R_opp_hi * ratchetScaleI) (ratchetScaleI + D_same_lo + R_opp_hi)
  let p_opp_lo := fdivI (R_opp_lo * ratchetScaleI) (ratchetScaleI + D_same_hi + R_opp_lo)
  let r_rest_lo := (cfg.kSibI - 2) * e_oth_lo + R_opp_lo
  let r_rest_hi := (cfg.kSibI - 2) * e_oth_hi + R_opp_hi
  let osd_lo := min (fdivI ((2 * e_sib_lo + r_rest_lo) * ratchetScaleI) (ratchetScaleI + e_sib_lo + r_rest_lo))
                    (fdivI ((2 * e_sib_lo + r_rest_hi) * ratchetScaleI) (ratchetScaleI + e_sib_lo + r_rest_hi))
  let osd_hi := max (cdivI ((2 * e_sib_hi + r_rest_lo) * ratchetScaleI) (ratchetScaleI + e_sib_hi + r_rest_lo))
                    (cdivI ((2 * e_sib_hi + r_rest_hi) * ratchetScaleI) (ratchetScaleI + e_sib_hi + r_rest_hi))
  let diff_oth_hi := if 2 ≤ cfg.k_half then
      let dz_oth := 2 * cfg.B0_b * dpoth + 2
      let p_oth_hi := cdivI (e_oth_hi * ratchetScaleI) (ratchetScaleI + e_oth_hi)
      cdivI (p_oth_hi * dz_oth) ratchetScaleI
    else 0
  (2 * cfg.A0_b * p_opp_lo + cfg.B0_b * osd_lo - 1,
   2 * cfg.A0_b * p_opp_hi + cfg.B0_b * osd_hi + 1,
   2 * cfg.A0_b * p_opp_lo - cfg.B0_b * osd_hi - 1,
   2 * cfg.A0_b * p_opp_hi - cfg.B0_b * osd_lo + 1,
   2 * cfg.A0_b * p_opp_lo - cfg.B0_b * diff_oth_hi - 1,
   2 * cfg.A0_b * p_opp_hi + cfg.B0_b * diff_oth_hi + 1)

lemma ratchetStepI_eq_of_daBounds (cfg : RatchetIntConfig) (st : RatchetIntState)
    {da_own_lo da_own_hi da_sib_lo da_sib_hi da_oth_lo da_oth_hi : ℤ}
    (h_daB : ratchetDaBoundsI cfg st = (da_own_lo, da_own_hi, da_sib_lo, da_sib_hi, da_oth_lo, da_oth_hi)) :
    let cl_lo := cfg.cleanLoI; let cl_hi := cfg.cleanHiI
    let c_own_lo := min (fdivI (da_own_lo * cl_lo) ratchetScaleI) (fdivI (da_own_lo * cl_hi) ratchetScaleI)
    let c_own_hi := max (cdivI (da_own_hi * cl_lo) ratchetScaleI) (cdivI (da_own_hi * cl_hi) ratchetScaleI)
    let c_sib_lo := min (fdivI (da_sib_lo * cl_lo) ratchetScaleI) (fdivI (da_sib_lo * cl_hi) ratchetScaleI)
    let c_sib_hi := max (cdivI (da_sib_hi * cl_lo) ratchetScaleI) (cdivI (da_sib_hi * cl_hi) ratchetScaleI)
    let c_oth_lo := min (fdivI (da_oth_lo * cl_lo) ratchetScaleI) (fdivI (da_oth_lo * cl_hi) ratchetScaleI)
    let c_oth_hi := max (cdivI (da_oth_hi * cl_lo) ratchetScaleI) (cdivI (da_oth_hi * cl_hi) ratchetScaleI)
    ratchetStepI cfg st =
      { Z_lo := st.Z_lo + fdivI (2 * cfg.alpha_num ^ 2 * c_own_lo + (cfg.kSibI - 2) * cfg.alpha_num ^ 2 * c_oth_lo) (cfg.kpNum * cfg.etaPowI) - cfg.noisy_pad_I
        Z_hi := st.Z_hi + cdivI (2 * cfg.alpha_num ^ 2 * c_own_hi + (cfg.kSibI - 2) * cfg.alpha_num ^ 2 * c_oth_hi) (cfg.kpNum * cfg.etaPowI) + cfg.noisy_pad_I
        V_lo := if 0 < st.V_lo - 1 then
            st.V_lo + fdivI (cfg.kmNum * c_own_lo + cfg.kpNum * c_sib_lo + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_lo) (cfg.kDen * cfg.etaPowI) - cfg.noisy_pad_I
          else
            min (st.V_lo + fdivI (cfg.kmNum * c_own_lo + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_lo) (cfg.kDen * cfg.etaPowI) - cfg.noisy_pad_I)
                (max st.V_lo (-1) + fdivI (cfg.kmNum * c_own_lo + cfg.kpNum * min 0 c_sib_lo + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_lo) (cfg.kDen * cfg.etaPowI) - cfg.noisy_pad_I)
        V_hi := if 0 < st.V_lo - 1 then
            st.V_hi + cdivI (cfg.kmNum * c_own_hi + cfg.kpNum * c_sib_hi + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_hi) (cfg.kDen * cfg.etaPowI) + cfg.noisy_pad_I
          else
            let V_on := st.V_hi + cdivI (cfg.kmNum * c_own_hi + cfg.kpNum * c_sib_hi + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_hi) (cfg.kDen * cfg.etaPowI) + cfg.noisy_pad_I
            let V_part := min st.V_hi 1 + cdivI (cfg.kmNum * c_own_hi + cfg.kpNum * max 0 c_sib_hi + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_hi) (cfg.kDen * cfg.etaPowI) + cfg.noisy_pad_I
            if 1 < st.V_hi then max V_on V_part else V_part
        o_hi := if 2 ≤ cfg.k_half then
            st.o_hi + cdivI (cfg.alpha_num * (c_oth_hi - c_oth_lo)) (2 * cfg.alpha_den * cfg.etaPowI)
          else st.o_hi } := by
  dsimp only [ratchetStepI, ratchetDaBoundsI] at h_daB ⊢
  revert h_daB; cases ratchetMarginsI cfg st; rintro ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩; rfl

/-- Bounded `k`-step chunk verifier for `ratchetLoopOk` (`rem` steps remaining after the chunk). -/
def ratchetChunkOk (cfg : RatchetIntConfig) : ℕ → ℕ → RatchetIntState → RatchetIntState → Bool
  | 0, _, a, b => decide (a.Z_lo = b.Z_lo ∧ a.Z_hi = b.Z_hi ∧ a.V_lo = b.V_lo ∧ a.V_hi = b.V_hi ∧ a.o_hi = b.o_hi)
  | k + 1, rem, st, st' =>
      let t := cfg.N_tot - (k + rem + 1)
      ratchetObsOkAt cfg t st && ratchetStepGatesOk cfg st && ratchetChunkOk cfg k rem (ratchetStepI cfg st) st'

/-- Compositional checkpoint lemma: chaining `ratchetChunkOk` chunks yields `ratchetLoopOk`. -/
lemma ratchetChunkOk_loop (cfg : RatchetIntConfig) :
    ∀ (k rem : ℕ) (st st' : RatchetIntState),
      ratchetChunkOk cfg k rem st st' = true →
      ratchetLoopOk cfg rem st' = true →
      ratchetLoopOk cfg (k + rem) st = true
  | 0, rem, ⟨z1, z2, v1, v2, o1⟩, ⟨z1', z2', v1', v2', o2'⟩, h, hloop => by
      simp only [ratchetChunkOk, decide_eq_true_eq] at h
      rcases h with ⟨rfl, rfl, rfl, rfl, rfl⟩
      rw [Nat.zero_add]; exact hloop
  | k + 1, rem, st, st', h, hloop => by
      dsimp only [ratchetChunkOk] at h; simp only [Bool.and_eq_true] at h
      rw [Nat.succ_add]; dsimp [ratchetLoopOk]; simp only [Bool.and_eq_true]
      exact ⟨h.1, ratchetChunkOk_loop cfg k rem (ratchetStepI cfg st) st' h.2 hloop⟩

def ratchetBatchClassSlots (P : SharedTwoStageParams) (B : Fin P.m_b → Fin P.n) (y : Fin P.C) : Finset (Fin P.m_b) :=
  Finset.univ.filter fun s : Fin P.m_b => (B s).val < P.n_clean ∧ P.datasetY (B s) = y

private lemma ratchetSoftmaxInt_bounds {C : ℕ} (z : Fin C → ℝ) (y s : Fin C) (hys : y ≠ s)
    (S_opp : Finset (Fin C)) (hy_not : y ∉ S_opp) (hs_not : s ∉ S_opp)
    {kSibI dpoth B0_b R_opp_lo R_opp_hi e_sib_lo e_sib_hi e_oth_lo e_oth_hi : ℤ}
    (hkSib_nn : 0 ≤ kSibI - 2) (he_sib_lo_nn : 0 ≤ e_sib_lo) (he_oth_lo_nn : 0 ≤ e_oth_lo)
    (hR_opp_lo_nn : 0 ≤ R_opp_lo) (he_sib_hi_pos : 0 < e_sib_hi)
    (he_oth_hi_pos : 0 < e_oth_hi) (hR_opp_hi_pos : 0 < R_opp_hi)
    (hes : (e_sib_lo : ℝ) / ratchetScaleR ≤ Real.exp (z s - z y) ∧ Real.exp (z s - z y) ≤ (e_sib_hi : ℝ) / ratchetScaleR)
    (heo : (((kSibI - 2) * e_oth_lo : ℤ) : ℝ) / ratchetScaleR ≤ ∑ v ∈ ((Finset.univ \ S_opp).erase y).erase s, Real.exp (z v - z y) ∧
           ∑ v ∈ ((Finset.univ \ S_opp).erase y).erase s, Real.exp (z v - z y) ≤ (((kSibI - 2) * e_oth_hi : ℤ) : ℝ) / ratchetScaleR)
    (hro : (R_opp_lo : ℝ) / ratchetScaleR ≤ ∑ k ∈ S_opp, Real.exp (z k - z y) ∧ ∑ k ∈ S_opp, Real.exp (z k - z y) ≤ (R_opp_hi : ℝ) / ratchetScaleR) :
    let D_same_lo := e_sib_lo + (kSibI - 2) * e_oth_lo
    let D_same_hi := e_sib_hi + (kSibI - 2) * e_oth_hi
    let p_opp_hi := cdivI (R_opp_hi * ratchetScaleI) (ratchetScaleI + D_same_lo + R_opp_hi)
    let p_opp_lo := fdivI (R_opp_lo * ratchetScaleI) (ratchetScaleI + D_same_hi + R_opp_lo)
    let r_rest_lo := (kSibI - 2) * e_oth_lo + R_opp_lo
    let r_rest_hi := (kSibI - 2) * e_oth_hi + R_opp_hi
    let osd_lo := min (fdivI ((2 * e_sib_lo + r_rest_lo) * ratchetScaleI) (ratchetScaleI + e_sib_lo + r_rest_lo))
                      (fdivI ((2 * e_sib_lo + r_rest_hi) * ratchetScaleI) (ratchetScaleI + e_sib_lo + r_rest_hi))
    let osd_hi := max (cdivI ((2 * e_sib_hi + r_rest_lo) * ratchetScaleI) (ratchetScaleI + e_sib_hi + r_rest_lo))
                      (cdivI ((2 * e_sib_hi + r_rest_hi) * ratchetScaleI) (ratchetScaleI + e_sib_hi + r_rest_hi))
    let p_oth_hi := cdivI (e_oth_hi * ratchetScaleI) (ratchetScaleI + e_oth_hi)
    (p_opp_lo : ℝ) ≤ ratchetScaleR * ∑ k ∈ S_opp, vanillaSoftmax z k ∧
    ratchetScaleR * ∑ k ∈ S_opp, vanillaSoftmax z k ≤ (p_opp_hi : ℝ) ∧
    (osd_lo : ℝ) ≤ ratchetScaleR * (1 - vanillaSoftmax z y + vanillaSoftmax z s) ∧
    ratchetScaleR * (1 - vanillaSoftmax z y + vanillaSoftmax z s) ≤ (osd_hi : ℝ) ∧
    (∀ u v : Fin C, u ≠ y → v ≠ y →
      Real.exp (z u - z y) ≤ (e_oth_hi : ℝ) / ratchetScaleR →
      Real.exp (z v - z y) ≤ (e_oth_hi : ℝ) / ratchetScaleR →
      |z u - z v| ≤ ((2 * B0_b * dpoth + 2 : ℤ) : ℝ) / ratchetScaleR →
      ratchetScaleR * |vanillaSoftmax z u - vanillaSoftmax z v| ≤
        (cdivI (p_oth_hi * (2 * B0_b * dpoth + 2)) ratchetScaleI : ℝ)) := by
  intro D_same_lo D_same_hi p_opp_hi p_opp_lo r_rest_lo r_rest_hi osd_lo osd_hi p_oth_hi
  have hS := ratchetScaleR_pos
  have hs_bds := softmax_opp_and_osd_bounds z y s hys S_opp hy_not hs_not
    (div_nonneg (by exact_mod_cast he_sib_lo_nn) hS.le)
    (div_nonneg (by exact_mod_cast mul_nonneg hkSib_nn he_oth_lo_nn) hS.le)
    (div_nonneg (by exact_mod_cast hR_opp_lo_nn) hS.le) hes heo hro
  have hfrac_simp : ∀ (num d1 d2 d3 : ℤ), 0 < ratchetScaleI + (d1 + d2) + d3 →
      ratchetScaleR * (((num : ℝ) / ratchetScaleR) / (1 + ((d1 : ℝ) / ratchetScaleR + (d2 : ℝ) / ratchetScaleR) + (d3 : ℝ) / ratchetScaleR)) =
      (((num * ratchetScaleI : ℤ) : ℝ)) / (((ratchetScaleI + (d1 + d2) + d3 : ℤ) : ℝ)) := fun num d1 d2 d3 hpos => by
    have hpR : (0 : ℝ) < ((ratchetScaleI + (d1 + d2) + d3 : ℤ) : ℝ) := by exact_mod_cast hpos
    have hinv : ratchetScaleR * ratchetScaleR⁻¹ = 1 := mul_inv_cancel₀ hS.ne'
    have h1 : ratchetScaleR * (1 + ((d1 : ℝ) / ratchetScaleR + (d2 : ℝ) / ratchetScaleR) + (d3 : ℝ) / ratchetScaleR) =
        ((ratchetScaleI + (d1 + d2) + d3 : ℤ) : ℝ) := by
      rw [Int.cast_add, Int.cast_add, Int.cast_add, ratchetScaleI_cast]
      calc ratchetScaleR * (1 + ((d1 : ℝ) / ratchetScaleR + (d2 : ℝ) / ratchetScaleR) + (d3 : ℝ) / ratchetScaleR)
          = ratchetScaleR * 1 + (d1 : ℝ) * (ratchetScaleR * ratchetScaleR⁻¹) +
              (d2 : ℝ) * (ratchetScaleR * ratchetScaleR⁻¹) + (d3 : ℝ) * (ratchetScaleR * ratchetScaleR⁻¹) := by
            simp only [div_eq_mul_inv]; ring
        _ = ratchetScaleR + ((d1 : ℝ) + (d2 : ℝ)) + (d3 : ℝ) := by rw [hinv]; ring
    have hd_pos : 0 < 1 + ((d1 : ℝ) / ratchetScaleR + (d2 : ℝ) / ratchetScaleR) + (d3 : ℝ) / ratchetScaleR :=
      (mul_pos_iff_of_pos_left hS).mp (by rw [h1]; exact hpR)
    rw [mul_div_assoc', div_eq_div_iff hd_pos.ne' hpR.ne', ← h1, Int.cast_mul, ratchetScaleI_cast]
    calc ratchetScaleR * ((num : ℝ) / ratchetScaleR) * (ratchetScaleR * (1 + ((d1 : ℝ) / ratchetScaleR + (d2 : ℝ) / ratchetScaleR) + (d3 : ℝ) / ratchetScaleR))
        = (num : ℝ) * (ratchetScaleR * ratchetScaleR⁻¹) * (ratchetScaleR * (1 + ((d1 : ℝ) / ratchetScaleR + (d2 : ℝ) / ratchetScaleR) + (d3 : ℝ) / ratchetScaleR)) := by
          simp only [div_eq_mul_inv]; ring
      _ = ((num : ℝ) * ratchetScaleR) * (1 + ((d1 : ℝ) / ratchetScaleR + (d2 : ℝ) / ratchetScaleR) + (d3 : ℝ) / ratchetScaleR) := by
          rw [hinv, mul_one]; ring
  have hosd_eq_frac : ∀ (es eo ro : ℤ), 0 < ratchetScaleI + es + (eo + ro) →
      ratchetScaleR * ((2 * ((es : ℝ) / ratchetScaleR) + ((eo : ℝ) / ratchetScaleR + (ro : ℝ) / ratchetScaleR)) /
        (1 + ((es : ℝ) / ratchetScaleR) + ((eo : ℝ) / ratchetScaleR + (ro : ℝ) / ratchetScaleR))) =
      ((((2 * es + (eo + ro)) * ratchetScaleI : ℤ) : ℝ)) / (((ratchetScaleI + es + (eo + ro) : ℤ) : ℝ)) := fun es eo ro hpos => by
    have hpR : (0 : ℝ) < ((ratchetScaleI + es + (eo + ro) : ℤ) : ℝ) := by exact_mod_cast hpos
    have hinv : ratchetScaleR * ratchetScaleR⁻¹ = 1 := mul_inv_cancel₀ hS.ne'
    have hd_eq : ratchetScaleR * (1 + ((es : ℝ) / ratchetScaleR) + ((eo : ℝ) / ratchetScaleR + (ro : ℝ) / ratchetScaleR)) =
        ((ratchetScaleI + es + (eo + ro) : ℤ) : ℝ) := by
      rw [Int.cast_add, Int.cast_add, Int.cast_add, ratchetScaleI_cast]
      calc ratchetScaleR * (1 + (es : ℝ) / ratchetScaleR + ((eo : ℝ) / ratchetScaleR + (ro : ℝ) / ratchetScaleR))
          = ratchetScaleR * 1 + (es : ℝ) * (ratchetScaleR * ratchetScaleR⁻¹) +
              ((eo : ℝ) * (ratchetScaleR * ratchetScaleR⁻¹) + (ro : ℝ) * (ratchetScaleR * ratchetScaleR⁻¹)) := by
            simp only [div_eq_mul_inv]; ring
        _ = ratchetScaleR + (es : ℝ) + ((eo : ℝ) + (ro : ℝ)) := by rw [hinv]; ring
    have hd_pos : 0 < 1 + ((es : ℝ) / ratchetScaleR) + ((eo : ℝ) / ratchetScaleR + (ro : ℝ) / ratchetScaleR) :=
      (mul_pos_iff_of_pos_left hS).mp (by rw [hd_eq]; exact hpR)
    rw [mul_div_assoc', div_eq_div_iff hd_pos.ne' hpR.ne', ← hd_eq]
    rw [Int.cast_mul, Int.cast_add, Int.cast_add, Int.cast_mul, Int.cast_ofNat, ratchetScaleI_cast]
    calc ratchetScaleR * (2 * ((es : ℝ) / ratchetScaleR) + ((eo : ℝ) / ratchetScaleR + (ro : ℝ) / ratchetScaleR)) *
          (ratchetScaleR * (1 + (es : ℝ) / ratchetScaleR + ((eo : ℝ) / ratchetScaleR + (ro : ℝ) / ratchetScaleR)))
        = (2 * (es : ℝ) * (ratchetScaleR * ratchetScaleR⁻¹) + ((eo : ℝ) * (ratchetScaleR * ratchetScaleR⁻¹) + (ro : ℝ) * (ratchetScaleR * ratchetScaleR⁻¹))) *
          ratchetScaleR * (1 + (es : ℝ) / ratchetScaleR + ((eo : ℝ) / ratchetScaleR + (ro : ℝ) / ratchetScaleR)) := by
            simp only [div_eq_mul_inv]; ring
      _ = ((2 * (es : ℝ) + ((eo : ℝ) + (ro : ℝ))) * ratchetScaleR) *
          (1 + (es : ℝ) / ratchetScaleR + ((eo : ℝ) / ratchetScaleR + (ro : ℝ) / ratchetScaleR)) := by
            rw [hinv]; ring
  have hpopp_l : (p_opp_lo : ℝ) ≤ ratchetScaleR * ∑ k ∈ S_opp, vanillaSoftmax z k := by
    have hp1 : 0 < ratchetScaleI + D_same_hi + R_opp_lo := by
      dsimp [D_same_hi]; nlinarith [ratchetScaleI_pos]
    refine (fdivI_le_div hp1).trans ((le_of_eq ?_).trans (mul_le_mul_of_nonneg_left hs_bds.1.1 hS.le))
    exact (hfrac_simp R_opp_lo e_sib_hi ((kSibI - 2) * e_oth_hi) R_opp_lo hp1).symm
  have hpopp_r : ratchetScaleR * ∑ k ∈ S_opp, vanillaSoftmax z k ≤ (p_opp_hi : ℝ) := by
    have hp1 : 0 < ratchetScaleI + D_same_lo + R_opp_hi := by
      dsimp [D_same_lo]; nlinarith [ratchetScaleI_pos]
    refine (mul_le_mul_of_nonneg_left hs_bds.1.2 hS.le).trans ((le_of_eq ?_).trans (div_le_cdivI hp1))
    exact hfrac_simp R_opp_hi e_sib_lo ((kSibI - 2) * e_oth_lo) R_opp_hi hp1
  have hosd_l : (osd_lo : ℝ) ≤ ratchetScaleR * (1 - vanillaSoftmax z y + vanillaSoftmax z s) := by
    dsimp only [osd_lo]; rw [Int.cast_min]
    have hp1 : 0 < ratchetScaleI + e_sib_lo + r_rest_lo := by dsimp [r_rest_lo]; nlinarith [ratchetScaleI_pos]
    have hp2 : 0 < ratchetScaleI + e_sib_lo + r_rest_hi := by dsimp [r_rest_hi]; nlinarith [ratchetScaleI_pos]
    have h1 := (fdivI_le_div hp1).trans (hosd_eq_frac e_sib_lo ((kSibI - 2) * e_oth_lo) R_opp_lo hp1).symm.le
    have h2 := (fdivI_le_div hp2).trans (hosd_eq_frac e_sib_lo ((kSibI - 2) * e_oth_hi) R_opp_hi hp2).symm.le
    exact (min_le_min h1 h2).trans ((le_of_eq (mul_min_of_nonneg _ _ hS.le).symm).trans (mul_le_mul_of_nonneg_left hs_bds.2.1 hS.le))
  have hosd_r : ratchetScaleR * (1 - vanillaSoftmax z y + vanillaSoftmax z s) ≤ (osd_hi : ℝ) := by
    dsimp only [osd_hi]; rw [Int.cast_max]
    have hp1 : 0 < ratchetScaleI + e_sib_hi + r_rest_lo := by dsimp [r_rest_lo]; nlinarith [ratchetScaleI_pos]
    have hp2 : 0 < ratchetScaleI + e_sib_hi + r_rest_hi := by dsimp [r_rest_hi]; nlinarith [ratchetScaleI_pos]
    have h1 := (hosd_eq_frac e_sib_hi ((kSibI - 2) * e_oth_lo) R_opp_lo hp1).le.trans (div_le_cdivI hp1)
    have h2 := (hosd_eq_frac e_sib_hi ((kSibI - 2) * e_oth_hi) R_opp_hi hp2).le.trans (div_le_cdivI hp2)
    exact (mul_le_mul_of_nonneg_left hs_bds.2.2 hS.le).trans ((le_of_eq (mul_max_of_nonneg _ _ hS.le)).trans (max_le_max h1 h2))
  refine ⟨hpopp_l, hpopp_r, hosd_l, hosd_r, fun u v huy hvy hu_exp hv_exp hdz => ?_⟩
  have hdz_nn : 0 ≤ ((2 * B0_b * dpoth + 2 : ℤ) : ℝ) / ratchetScaleR := (abs_nonneg _).trans hdz
  have hoff_lip := softmax_offpair_diff_abs_le z y u v huy hvy
    (div_nonneg (by exact_mod_cast he_oth_hi_pos.le) hS.le) hdz_nn hu_exp hv_exp hdz
  have hp_oth : ratchetScaleR * (((e_oth_hi : ℝ) / ratchetScaleR) / (1 + (e_oth_hi : ℝ) / ratchetScaleR)) ≤ (p_oth_hi : ℝ) := by
    have hp1 : 0 < ratchetScaleI + (0 + 0) + e_oth_hi := by linarith [ratchetScaleI_pos, he_oth_hi_pos]
    have hfr := hfrac_simp e_oth_hi 0 0 e_oth_hi hp1
    simp only [Int.cast_zero, zero_div, add_zero] at hfr
    exact (le_of_eq hfr).trans (div_le_cdivI (by linarith [ratchetScaleI_pos, he_oth_hi_pos]))
  have hdzI_nn : (0 : ℝ) ≤ ((2 * B0_b * dpoth + 2 : ℤ) : ℝ) := by
    have h := (le_div_iff₀ hS).mp hdz_nn; linarith
  calc ratchetScaleR * |vanillaSoftmax z u - vanillaSoftmax z v|
      ≤ ((ratchetScaleR * (((e_oth_hi : ℝ) / ratchetScaleR) / (1 + (e_oth_hi : ℝ) / ratchetScaleR))) * ((2 * B0_b * dpoth + 2 : ℤ) : ℝ)) / ratchetScaleR :=
        (mul_le_mul_of_nonneg_left hoff_lip hS.le).trans_eq (by ring)
    _ ≤ (((p_oth_hi * (2 * B0_b * dpoth + 2) : ℤ) : ℝ)) / ratchetScaleR := by
        rw [Int.cast_mul]; exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right hp_oth hdzI_nn) hS.le
    _ ≤ _ := by rw [← ratchetScaleI_cast]; exact div_le_cdivI ratchetScaleI_pos

private lemma sameSup_card (P : SharedTwoStageParams) (b : Bool) :
    (Finset.univ.filter fun u : Fin P.C => decide (u.val < P.k_sib) = b).card = P.k_sib := by
  cases b
  · refine (Finset.card_bij (s := Finset.univ) (fun (r : Fin P.k_sib) _ => (⟨P.k_sib + r.val, by have := r.isLt; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega⟩ : Fin P.C))
      (fun r _ => Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simp⟩)
      (fun _ _ _ _ h => Fin.ext (Nat.add_left_cancel (congrArg Fin.val h)))
      (fun u hu => let hge : P.k_sib ≤ u.val := by simpa using (Finset.mem_filter.mp hu).2
        ⟨⟨u.val - P.k_sib, by have := u.isLt; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega⟩, Finset.mem_univ _, Fin.ext (by dsimp only; omega)⟩)).symm.trans (by simp)
  · refine (Finset.card_bij (s := Finset.univ) (fun (r : Fin P.k_sib) _ => (⟨r.val, by have := r.isLt; dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib] at *; omega⟩ : Fin P.C))
      (fun r _ => Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simp [r.isLt]⟩)
      (fun _ _ _ _ h => Fin.ext (congrArg (Fin.val : Fin P.C → ℕ) h))
      (fun u hu => ⟨⟨u.val, by simpa using (Finset.mem_filter.mp hu).2⟩, Finset.mem_univ _, rfl⟩)).symm.trans (by simp)

lemma ratchetStep_sampleDa_bounds {P : SharedTwoStageParams} {scale ε_B δ_no : ℝ} {cfg : RatchetIntConfig}
    (hM : SharedRatchetConfigMatch P scale ε_B δ_no cfg)
    (hcfg : decide (1 ≤ cfg.k_half ∧ 0 < cfg.alpha_num ∧ 0 < cfg.alpha_den ∧ cfg.alpha_num ≤ cfg.alpha_den ∧
      0 < cfg.A0_b ∧ 0 < cfg.B0_b ∧ cfg.B0_b ≤ cfg.A0_b ∧ 0 < cfg.cleanLoI ∧ cfg.T0 ≤ cfg.N_tot) = true)
    {ω : Fin cfg.N_tot → (Fin P.m_b → Fin P.n)} (hω : ω ∈ sharedGoodBatches P cfg.N_tot ε_B δ_no)
    {t : ℕ} (ht : t < cfg.N_tot) {st : RatchetIntState}
    (hst : RatchetStateHolds P scale (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht.le) st)
    (hgates : ratchetStepGatesOk cfg st = true) :
    let θ := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht.le
    let daSc : Fin P.n → Fin P.m → ℝ := fun i j => ((P.q_rep : ℝ) / scale) * sharedNegDa P θ i j
    let (da_own_lo, da_own_hi, da_sib_lo, da_sib_hi, da_oth_lo, da_oth_hi) := ratchetDaBoundsI cfg st
    ∀ (i : Fin P.n) (j : Fin P.m), i.val < P.n_clean → P.isPlusUnit j = P.isPlusSample i →
      (P.datasetY i = P.unitClass j → (da_own_lo : ℝ) ≤ ratchetScaleR * daSc i j ∧ ratchetScaleR * daSc i j ≤ (da_own_hi : ℝ)) ∧
      (P.datasetY i = P.siblingPartner (P.unitClass j) → (da_sib_lo : ℝ) ≤ ratchetScaleR * daSc i j ∧ ratchetScaleR * daSc i j ≤ (da_sib_hi : ℝ)) ∧
      (P.datasetY i ≠ P.unitClass j → P.datasetY i ≠ P.siblingPartner (P.unitClass j) →
        (da_oth_lo : ℝ) ≤ ratchetScaleR * daSc i j ∧ ratchetScaleR * daSc i j ≤ (da_oth_hi : ℝ)) := by
  obtain ⟨hσ_pos, hα0, hα1, hA0, hB0, _, _, _, _⟩ := ratchetCfg_basic_pos hM hcfg
  have hc := of_decide_eq_true hcfg
  have hS := ratchetScaleR_pos; have hsc := hM.hscale_pos
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := Nat.cast_pos.mpr (by have := P.hq_rep; omega)
  intro θ daSc
  have hbox := ratchetBox_unit_and_logit_bounds hM hcfg hω ht.le hst
  dsimp only at hbox
  unfold ratchetStepGatesOk at hgates
  dsimp only at hgates
  dsimp only [ratchetDaBoundsI]
  rcases h_mT : ratchetMarginsI cfg st with ⟨_, _, _, dpoth, coarse_lo, coarse_hi, sib_lo, sib_hi, oth_lo⟩
  rw [h_mT] at hgates hbox
  dsimp only at hgates hbox ⊢
  have hg := of_decide_eq_true hgates
  have hclean := hbox.2.2
  obtain ⟨_, hW1_drift, _⟩ := shared_tight_two_scale_envelope P hσ_pos.le hM.hsp_nn hA0.le hB0.le hα0.le hα1 hM.hε0 hM.hε1 hM.hr0 hM.hr1 hM.hη_pos cfg.N_tot hM.hη_bd ω hω t ht.le
  set oth_hi := ratchetOthHiI cfg st
  have hkSib_nn : (0 : ℤ) ≤ cfg.kSibI - 2 := by have := hc.1; dsimp [RatchetIntConfig.kSibI]; omega
  have hkSib_pos : (0 : ℤ) < cfg.kSibI := by have := hc.1; dsimp [RatchetIntConfig.kSibI]; omega
  have hg_cl : 0 < expLoI (-(-coarse_lo)) := by simpa only [neg_neg] using hg.2.2.2.1
  have hg_sl : 0 < expLoI (-(-sib_lo)) := by simpa only [neg_neg] using hg.2.2.2.2.1
  have hg_ol : 0 < expLoI (-(-oth_lo)) := by simpa only [neg_neg] using hg.2.2.2.2.2
  have he_sib_hi_pos : 0 < expHiI (-sib_lo) := by
    have h1 := le_expHiI (t := -sib_lo) hg_sl
    have hpos : (0 : ℝ) < ratchetScaleR * Real.exp (((-sib_lo : ℤ) : ℝ) / ratchetScaleR) := by positivity
    exact_mod_cast hpos.trans_le h1
  have he_oth_hi_pos : 0 < expHiI (-oth_lo) := by
    have h1 := le_expHiI (t := -oth_lo) hg_ol
    have hpos : (0 : ℝ) < ratchetScaleR * Real.exp (((-oth_lo : ℤ) : ℝ) / ratchetScaleR) := by positivity
    exact_mod_cast hpos.trans_le h1
  have hR_opp_hi_pos : 0 < cfg.kSibI * expHiI (-coarse_lo) := by
    have h1 := le_expHiI (t := -coarse_lo) hg_cl
    have hpos : (0 : ℝ) < ratchetScaleR * Real.exp (((-coarse_lo : ℤ) : ℝ) / ratchetScaleR) := by positivity
    have he_pos : (0 : ℤ) < expHiI (-coarse_lo) := by exact_mod_cast hpos.trans_le h1
    exact mul_pos hkSib_pos he_pos
  have hk_cast : (P.k_sib : ℝ) = (cfg.kSibI : ℝ) := by
    dsimp [SharedTwoStageParams.k_sib, RatchetIntConfig.kSibI]; rw [hM.hk_half]; push_cast; ring
  have hk2_cast : ((P.k_sib - 2 : ℕ) : ℝ) = ((cfg.kSibI - 2 : ℤ) : ℝ) := by
    have hk2_le : 2 ≤ 2 * cfg.k_half := by have := P.hk_half; rw [hM.hk_half] at this; omega
    dsimp [SharedTwoStageParams.k_sib, RatchetIntConfig.kSibI]; rw [hM.hk_half, Nat.cast_sub hk2_le]; push_cast; ring
  intro i j hcl hsame
  let u := P.unitClass j; let y := P.datasetY i
  let z := vanillaLogits P.modelConfig θ (P.datasetX i)
  obtain ⟨hg_opp, hg_sib, hg_oth⟩ := hclean i hcl
  let S_opp := Finset.univ.filter fun k : Fin P.C => (k.val < P.k_sib) ≠ (y.val < P.k_sib)
  have hcard_opp : S_opp.card = P.k_sib := by
    have heq : S_opp = Finset.univ.filter (fun k : Fin P.C => decide (k.val < P.k_sib) = !decide (y.val < P.k_sib)) := by
      ext k; simp only [S_opp, Finset.mem_filter, Finset.mem_univ, true_and]
      by_cases h1 : k.val < P.k_sib <;> by_cases h2 : y.val < P.k_sib <;> simp [h1, h2]
    rw [heq]; exact sameSup_card P _
  have hSc_eq : Finset.univ \ S_opp = Finset.univ.filter (fun k : Fin P.C => decide (k.val < P.k_sib) = decide (y.val < P.k_sib)) := by
    ext k; simp only [S_opp, Finset.mem_sdiff, Finset.mem_filter, Finset.mem_univ, true_and, not_ne_iff]
    by_cases h1 : k.val < P.k_sib <;> by_cases h2 : y.val < P.k_sib <;> simp [h1, h2]
  have hcard_oth : (((Finset.univ \ S_opp).erase y).erase (P.siblingPartner y)).card = P.k_sib - 2 := by
    let S_same := Finset.univ.filter (fun k : Fin P.C => decide (k.val < P.k_sib) = decide (y.val < P.k_sib))
    have hy_mem : y ∈ S_same := Finset.mem_filter.mpr ⟨Finset.mem_univ y, rfl⟩
    have hsy_mem : P.siblingPartner y ∈ S_same.erase y :=
      Finset.mem_erase.mpr ⟨P.siblingPartner_ne y, Finset.mem_filter.mpr ⟨Finset.mem_univ _, decide_eq_decide.mpr (P.siblingPartner_superclass y)⟩⟩
    rw [show Finset.univ \ S_opp = S_same from hSc_eq, Finset.card_erase_of_mem hsy_mem, Finset.card_erase_of_mem hy_mem]
    exact congrArg (· - 2) (sameSup_card P _)
  have hes : (expLoI (-sib_hi) : ℝ) / ratchetScaleR ≤ Real.exp (z (P.siblingPartner y) - z y) ∧
             Real.exp (z (P.siblingPartner y) - z y) ≤ (expHiI (-sib_lo) : ℝ) / ratchetScaleR :=
    ⟨((div_le_iff₀ hS).mpr ((expLoI_le (-sib_hi)).trans_eq (mul_comm _ _))).trans
      (Real.exp_le_exp.mpr (by rw [Int.cast_neg, neg_div]; linarith [hg_sib.2])),
     (Real.exp_le_exp.mpr (show z (P.siblingPartner y) - z y ≤ ((-sib_lo : ℤ) : ℝ) / ratchetScaleR by
        rw [Int.cast_neg, neg_div]; linarith [hg_sib.1])).trans
      ((le_div_iff₀' hS).mpr (le_expHiI hg_sl))⟩
  have hro : ((cfg.kSibI * expLoI (-coarse_hi) : ℤ) : ℝ) / ratchetScaleR ≤ ∑ k ∈ S_opp, Real.exp (z k - z y) ∧
             ∑ k ∈ S_opp, Real.exp (z k - z y) ≤ ((cfg.kSibI * expHiI (-coarse_lo) : ℤ) : ℝ) / ratchetScaleR := by
    constructor
    · refine (le_of_eq ?_).trans (Finset.sum_le_sum fun k hk =>
        ((div_le_iff₀ hS).mpr ((expLoI_le (-coarse_hi)).trans_eq (mul_comm _ _))).trans
          (Real.exp_le_exp.mpr (by rw [Int.cast_neg, neg_div]; linarith [(hg_opp k (Finset.mem_filter.mp hk).2).2])))
      rw [Finset.sum_const, hcard_opp, nsmul_eq_mul, hk_cast, Int.cast_mul, mul_div_assoc]
    · refine (Finset.sum_le_sum fun k hk =>
        (Real.exp_le_exp.mpr (show z k - z y ≤ ((-coarse_lo : ℤ) : ℝ) / ratchetScaleR by
          rw [Int.cast_neg, neg_div]; linarith [(hg_opp k (Finset.mem_filter.mp hk).2).1])).trans
          ((le_div_iff₀' hS).mpr (le_expHiI hg_cl))).trans_eq ?_
      exact (by rw [Finset.sum_const, hcard_opp, nsmul_eq_mul, hk_cast, ← mul_div_assoc, ← Int.cast_mul] :
        (∑ _k ∈ S_opp, (expHiI (-coarse_lo) : ℝ) / ratchetScaleR) =
          ((cfg.kSibI * expHiI (-coarse_lo) : ℤ) : ℝ) / ratchetScaleR)
  have heo : (((cfg.kSibI - 2) * expLoI (-oth_hi) : ℤ) : ℝ) / ratchetScaleR ≤
               ∑ v ∈ ((Finset.univ \ S_opp).erase y).erase (P.siblingPartner y), Real.exp (z v - z y) ∧
             ∑ v ∈ ((Finset.univ \ S_opp).erase y).erase (P.siblingPartner y), Real.exp (z v - z y) ≤
               (((cfg.kSibI - 2) * expHiI (-oth_lo) : ℤ) : ℝ) / ratchetScaleR := by
    constructor
    · refine (le_of_eq ?_).trans (Finset.sum_le_sum fun v hv => by
        have hv1 := (Finset.mem_erase.mp hv).1; have hv2 := (Finset.mem_erase.mp (Finset.mem_erase.mp hv).2).1
        have hvs : (v.val < P.k_sib) = (y.val < P.k_sib) := propext (decide_eq_decide.mp (by rw [hSc_eq] at hv; exact (Finset.mem_filter.mp (Finset.mem_erase.mp (Finset.mem_erase.mp hv).2).2).2))
        exact ((div_le_iff₀ hS).mpr ((expLoI_le (-oth_hi)).trans_eq (mul_comm _ _))).trans
          (Real.exp_le_exp.mpr (by rw [Int.cast_neg, neg_div]; linarith [(hg_oth v hvs hv2 hv1).2.1])))
      rw [Finset.sum_const, hcard_oth, nsmul_eq_mul, hk2_cast, Int.cast_mul, mul_div_assoc]
    · refine (Finset.sum_le_sum fun v hv => by
        have hv1 := (Finset.mem_erase.mp hv).1; have hv2 := (Finset.mem_erase.mp (Finset.mem_erase.mp hv).2).1
        have hvs : (v.val < P.k_sib) = (y.val < P.k_sib) := propext (decide_eq_decide.mp (by rw [hSc_eq] at hv; exact (Finset.mem_filter.mp (Finset.mem_erase.mp (Finset.mem_erase.mp hv).2).2).2))
        exact (Real.exp_le_exp.mpr (show z v - z y ≤ ((-oth_lo : ℤ) : ℝ) / ratchetScaleR by
          rw [Int.cast_neg, neg_div]; linarith [(hg_oth v hvs hv2 hv1).1])).trans
          ((le_div_iff₀' hS).mpr (le_expHiI hg_ol))).trans_eq ?_
      rw [Finset.sum_const, hcard_oth, nsmul_eq_mul, hk2_cast, Int.cast_mul, mul_div_assoc]
  have hs_int := ratchetSoftmaxInt_bounds z y (P.siblingPartner y) (P.siblingPartner_ne y).symm S_opp
    (fun h => (Finset.mem_filter.mp h).2 rfl) (fun h => (Finset.mem_filter.mp h).2 (propext (P.siblingPartner_superclass y)))
    (dpoth := dpoth) (B0_b := cfg.B0_b)
    hkSib_nn (expLoI_nonneg _) (expLoI_nonneg _) (mul_nonneg hkSib_pos.le (expLoI_nonneg _))
    he_sib_hi_pos he_oth_hi_pos hR_opp_hi_pos hes heo hro
  generalize cfg.kSibI * expHiI (-coarse_lo) = R_opp_hi at hs_int ⊢
  generalize cfg.kSibI * expLoI (-coarse_hi) = R_opp_lo at hs_int ⊢
  generalize expLoI (-sib_hi) = e_sib_lo at hs_int ⊢
  generalize expHiI (-sib_lo) = e_sib_hi at hs_int ⊢
  generalize expLoI (-oth_hi) = e_oth_lo at hs_int ⊢
  generalize he_ohi : expHiI (-oth_lo) = e_oth_hi at hs_int ⊢
  obtain ⟨hpo_l, hpo_r, hos_l, hos_r, hoff_int⟩ := hs_int
  have hy_sup : (y.val < P.k_sib) = (u.val < P.k_sib) := by
    have h1 : decide (y.val < P.k_sib) = P.isPlusSample i := by simp [y, SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
    exact propext (decide_eq_decide.mp (h1.trans hsame.symm))
  have hda_err : |ratchetScaleR * (daSc i j - ((P.q_rep : ℝ) / scale) * sharedNegDa0 P θ i j)| ≤ 1 := by
    rw [← mul_sub, abs_mul, abs_mul, abs_of_pos hS, abs_of_pos (div_pos hq hsc)]
    exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (shared_negDa_sub_negDa0_abs_le P θ hW1_drift i j) (div_pos hq hsc).le) hS.le).trans hM.herr_da
  rw [mul_sub] at hda_err
  have hda_up : ratchetScaleR * daSc i j ≤ ratchetScaleR * (((P.q_rep : ℝ) / scale) * sharedNegDa0 P θ i j) + 1 := by
    linarith only [(abs_le.mp hda_err).2]
  have hda0_eq := sharedNegDa0_eq P θ i j
  have hopp_set : (Finset.univ.filter fun k : Fin P.C => (k.val < P.k_sib) ≠ (u.val < P.k_sib)) = S_opp := by
    dsimp only [S_opp]; simp_rw [hy_sup]
  have hAb_nn : (0 : ℝ) ≤ (cfg.A0_b : ℝ) := by exact_mod_cast hc.2.2.2.2.1.le
  have hBb_nn : (0 : ℝ) ≤ (cfg.B0_b : ℝ) := by exact_mod_cast hc.2.2.2.2.2.1.le
  have hda0_sc : ratchetScaleR * (((P.q_rep : ℝ) / scale) * sharedNegDa0 P θ i j) =
      2 * (cfg.A0_b : ℝ) * (ratchetScaleR * ∑ k ∈ S_opp, vanillaSoftmax z k) +
      (cfg.B0_b : ℝ) * (ratchetScaleR * ((if y = u then 1 else if y = P.siblingPartner u then -1 else 0) -
        (vanillaSoftmax z u - vanillaSoftmax z (P.siblingPartner u)))) := by
    dsimp only [z, y, u]
    rw [hda0_eq, hopp_set, ite_eq_left (iff_of_eq hy_sup), sub_zero, hM.hA0, hM.hB0]
    field_simp [hq.ne', hsc.ne']
  refine ⟨fun hyu => ?_, fun hys => ?_, fun h1 h2 => ?_⟩
  · have hp_eq : (if y = u then (1 : ℝ) else if y = P.siblingPartner u then -1 else 0) -
        (vanillaSoftmax z u - vanillaSoftmax z (P.siblingPartner u)) =
        1 - vanillaSoftmax z y + vanillaSoftmax z (P.siblingPartner y) := by
      dsimp only [y, u]; rw [ite_eq_left hyu, hyu]; ring
    have h_a1 := mul_le_mul_of_nonneg_left hpo_l (mul_nonneg zero_le_two hAb_nn)
    have h_a2 := mul_le_mul_of_nonneg_left hpo_r (mul_nonneg zero_le_two hAb_nn)
    have h_b1 := mul_le_mul_of_nonneg_left hos_l hBb_nn
    have h_b2 := mul_le_mul_of_nonneg_left hos_r hBb_nn
    rw [Int.cast_min] at h_b1; rw [Int.cast_max] at h_b2
    rw [hp_eq] at hda0_sc; push_cast
    exact ⟨(sub_le_sub_right ((add_le_add h_a1 h_b1).trans_eq hda0_sc.symm) 1).trans (by linarith only [(abs_le.mp hda_err).1]),
           hda_up.trans (add_le_add (hda0_sc.le.trans (add_le_add h_a2 h_b2)) le_rfl)⟩
  · have hp_eq : (if y = u then (1 : ℝ) else if y = P.siblingPartner u then -1 else 0) -
        (vanillaSoftmax z u - vanillaSoftmax z (P.siblingPartner u)) =
        -(1 - vanillaSoftmax z y + vanillaSoftmax z (P.siblingPartner y)) := by
      dsimp only [y, u]
      rw [ite_eq_right (fun (h0 : P.datasetY i = P.unitClass j) => P.siblingPartner_ne (P.unitClass j) (hys.symm.trans h0)),
        ite_eq_left hys, hys, shared_siblingPartner_involutive]; ring
    have h_a1 := mul_le_mul_of_nonneg_left hpo_l (mul_nonneg zero_le_two hAb_nn)
    have h_a2 := mul_le_mul_of_nonneg_left hpo_r (mul_nonneg zero_le_two hAb_nn)
    have h_b1 := mul_le_mul_of_nonneg_left hos_l hBb_nn
    have h_b2 := mul_le_mul_of_nonneg_left hos_r hBb_nn
    rw [Int.cast_min] at h_b1; rw [Int.cast_max] at h_b2
    rw [hp_eq, mul_neg, mul_neg] at hda0_sc; push_cast
    exact ⟨(sub_le_sub_right ((sub_le_sub h_a1 h_b2).trans_eq ((sub_eq_add_neg _ _).trans hda0_sc.symm)) 1).trans (by linarith only [(abs_le.mp hda_err).1]),
           hda_up.trans (add_le_add (hda0_sc.le.trans ((sub_eq_add_neg _ _).symm.trans_le (sub_le_sub h_a2 h_b1))) le_rfl)⟩
  · have hk2 : 2 ≤ cfg.k_half := by
      by_contra hlt; have hk1 : P.k_half = 1 := by have := P.hk_half; have := hM.hk_half; omega
      have huc := u.isLt; have hyc := y.isLt
      have hne1 : u.val ≠ y.val := Fin.val_ne_of_ne (Ne.symm h1)
      have hne2 : u.val ≠ (P.siblingPartner y).val := Fin.val_ne_of_ne (fun h => h2 (by dsimp only [u, y] at h; rw [h, shared_siblingPartner_involutive]))
      dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib, SharedTwoStageParams.siblingPartner] at huc hyc hy_sup hne2
      rw [eq_iff_iff] at hy_sup; split_ifs at hne2 <;> omega
    rw [ite_eq_left hk2]
    have hp_eq : (if y = u then (1 : ℝ) else if y = P.siblingPartner u then -1 else 0) -
        (vanillaSoftmax z u - vanillaSoftmax z (P.siblingPartner u)) =
        -(vanillaSoftmax z u - vanillaSoftmax z (P.siblingPartner u)) := by
      dsimp only [y, u]; rw [ite_eq_right h1, ite_eq_right h2, zero_sub]
    have husy : u ≠ P.siblingPartner y := fun h => h2 (by dsimp only [u, y] at h; rw [h, shared_siblingPartner_involutive])
    have hsu_sup : ((P.siblingPartner u).val < P.k_sib) = (y.val < P.k_sib) :=
      (propext (P.siblingPartner_superclass u)).trans hy_sup.symm
    have hsu_y : P.siblingPartner u ≠ y := Ne.symm h2
    have hsu_sy : P.siblingPartner u ≠ P.siblingPartner y := fun h =>
      h1 (by have := congrArg P.siblingPartner h; simpa [shared_siblingPartner_involutive] using this.symm)
    have hu_exp : Real.exp (z u - z y) ≤ (e_oth_hi : ℝ) / ratchetScaleR := by
      rw [← he_ohi]
      exact (Real.exp_le_exp.mpr (show z u - z y ≤ ((-oth_lo : ℤ) : ℝ) / ratchetScaleR by
        rw [Int.cast_neg, neg_div]; linarith [(hg_oth u hy_sup.symm (Ne.symm h1) husy).1])).trans
        ((le_div_iff₀' hS).mpr (le_expHiI hg_ol))
    have hsu_exp : Real.exp (z (P.siblingPartner u) - z y) ≤ (e_oth_hi : ℝ) / ratchetScaleR := by
      rw [← he_ohi]
      exact (Real.exp_le_exp.mpr (show z (P.siblingPartner u) - z y ≤ ((-oth_lo : ℤ) : ℝ) / ratchetScaleR by
        rw [Int.cast_neg, neg_div]; linarith [(hg_oth _ hsu_sup hsu_y hsu_sy).1])).trans
        ((le_div_iff₀' hS).mpr (le_expHiI hg_ol))
    have hd_abs : |ratchetScaleR * (vanillaSoftmax z u - vanillaSoftmax z (P.siblingPartner u))| ≤
        (cdivI (cdivI (e_oth_hi * ratchetScaleI) (ratchetScaleI + e_oth_hi) * (2 * cfg.B0_b * dpoth + 2)) ratchetScaleI : ℝ) := by
      rw [abs_mul, abs_of_pos hS]
      exact hoff_int u (P.siblingPartner u) (Ne.symm h1) hsu_y hu_exp hsu_exp (hg_oth u hy_sup.symm (Ne.symm h1) husy).2.2
    have h_a1 := mul_le_mul_of_nonneg_left hpo_l (mul_nonneg zero_le_two hAb_nn)
    have h_a2 := mul_le_mul_of_nonneg_left hpo_r (mul_nonneg zero_le_two hAb_nn)
    have h_b1 := mul_le_mul_of_nonneg_left (abs_le.mp hd_abs).1 hBb_nn
    have h_b2 := mul_le_mul_of_nonneg_left (abs_le.mp hd_abs).2 hBb_nn
    rw [hp_eq, mul_neg, mul_neg] at hda0_sc; push_cast
    constructor
    · exact (sub_le_sub_right ((sub_le_sub h_a1 h_b2).trans_eq ((sub_eq_add_neg _ _).trans hda0_sc.symm)) 1).trans (by linarith only [(abs_le.mp hda_err).1])
    · rw [mul_neg] at h_b1
      exact hda_up.trans (add_le_add (hda0_sc.le.trans ((sub_eq_add_neg _ _).symm.trans_le ((sub_le_sub h_a2 h_b1).trans_eq (sub_neg_eq_add _ _)))) le_rfl)

lemma ratchetSlotAvg_bounds {P : SharedTwoStageParams} {scale ε_B δ_no : ℝ} {cfg : RatchetIntConfig}
    (hM : SharedRatchetConfigMatch P scale ε_B δ_no cfg) (hclean_pos : 0 < cfg.cleanLoI)
    {ω : Fin cfg.N_tot → (Fin P.m_b → Fin P.n)} (hω : ω ∈ sharedGoodBatches P cfg.N_tot ε_B δ_no)
    {t : ℕ} (ht : t < cfg.N_tot) (y : Fin P.C) (f : Fin P.m_b → ℝ) {lo hi : ℤ}
    (hf : ∀ s ∈ ratchetBatchClassSlots P (ω ⟨t, ht⟩) y, (lo : ℝ) ≤ ratchetScaleR * f s ∧ ratchetScaleR * f s ≤ (hi : ℝ)) :
    0 ≤ cfg.cleanLoI ∧ 0 ≤ cfg.cleanHiI ∧
    ((min (fdivI (lo * cfg.cleanLoI) ratchetScaleI) (fdivI (lo * cfg.cleanHiI) ratchetScaleI) : ℤ) : ℝ) ≤
      ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ ratchetBatchClassSlots P (ω ⟨t, ht⟩) y, f s) ∧
    ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ ratchetBatchClassSlots P (ω ⟨t, ht⟩) y, f s) ≤
      ((max (cdivI (hi * cfg.cleanLoI) ratchetScaleI) (cdivI (hi * cfg.cleanHiI) ratchetScaleI) : ℤ) : ℝ) := by
  have hS := ratchetScaleR_pos; let slots := ratchetBatchClassSlots P (ω ⟨t, ht⟩) y
  have hgood := (Finset.mem_filter.mp hω).2.1 ⟨t, ht⟩ y
  have hcl_l : (cfg.cleanLoI : ℝ) ≤ ratchetScaleR * (((slots).card : ℝ) * (P.m_b : ℝ)⁻¹) :=
    hM.hcl_lo.trans (mul_le_mul_of_nonneg_left (by dsimp [ratchetCleanFracLo, slots, ratchetBatchClassSlots, batchCleanClassCount] at hgood ⊢; linarith [(abs_le.mp hgood).1]) hS.le)
  have hcl_r : ratchetScaleR * (((slots).card : ℝ) * (P.m_b : ℝ)⁻¹) ≤ (cfg.cleanHiI : ℝ) :=
    (mul_le_mul_of_nonneg_left (by dsimp [ratchetCleanFracHi, slots, ratchetBatchClassSlots, batchCleanClassCount] at hgood ⊢; linarith [(abs_le.mp hgood).2]) hS.le).trans hM.hcl_hi
  have hpos_card : 0 < slots.card := by
    by_contra h0; have h0' : slots.card = 0 := Nat.eq_zero_of_not_pos h0
    rw [h0', Nat.cast_zero, zero_mul, mul_zero] at hcl_l
    have hposI : (0 : ℝ) < (cfg.cleanLoI : ℝ) := by exact_mod_cast hclean_pos
    linarith
  have hcnt_pos : (0 : ℝ) < (slots.card : ℝ) := Nat.cast_pos.mpr hpos_card
  let avg := ((slots.card : ℝ))⁻¹ * ∑ s ∈ slots, f s
  have havg_l : (lo : ℝ) ≤ ratchetScaleR * avg := by
    dsimp [avg]; rw [← mul_assoc, mul_comm ratchetScaleR, mul_assoc, Finset.mul_sum, ← inv_mul_cancel_left₀ hcnt_pos.ne' (lo : ℝ),
      show (slots.card : ℝ) * (lo : ℝ) = ∑ _s ∈ slots, (lo : ℝ) by rw [Finset.sum_const, nsmul_eq_mul]]
    exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun s hs => (hf s hs).1) (inv_nonneg.mpr hcnt_pos.le)
  have havg_r : ratchetScaleR * avg ≤ (hi : ℝ) := by
    dsimp [avg]; rw [← mul_assoc, mul_comm ratchetScaleR, mul_assoc, Finset.mul_sum, ← inv_mul_cancel_left₀ hcnt_pos.ne' (hi : ℝ),
      show (slots.card : ℝ) * (hi : ℝ) = ∑ _s ∈ slots, (hi : ℝ) by rw [Finset.sum_const, nsmul_eq_mul]]
    exact mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun s hs => (hf s hs).2) (inv_nonneg.mpr hcnt_pos.le)
  have hrew : (P.m_b : ℝ)⁻¹ * ∑ s ∈ slots, f s = avg * ((slots.card : ℝ) * (P.m_b : ℝ)⁻¹) := by
    dsimp [avg]
    calc (P.m_b : ℝ)⁻¹ * ∑ s ∈ slots, f s
        = (((slots.card : ℝ))⁻¹ * (slots.card : ℝ)) * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slots, f s) := by
            rw [inv_mul_cancel₀ hcnt_pos.ne', one_mul]
      _ = (((slots.card : ℝ))⁻¹ * ∑ s ∈ slots, f s) * ((slots.card : ℝ) * (P.m_b : ℝ)⁻¹) := by ring
  have hc_hi_nn : 0 ≤ cfg.cleanHiI := le_trans hclean_pos.le (by exact_mod_cast hcl_l.trans hcl_r)
  rw [hrew]; exact ⟨hclean_pos.le, hc_hi_nn, (mul_scaled_bounds havg_l havg_r hclean_pos.le hcl_l hcl_r).1, (mul_scaled_bounds havg_l havg_r hclean_pos.le hcl_l hcl_r).2⟩

lemma ratchetNoisyBatch_abs_le {P : SharedTwoStageParams} {scale ε_B δ_no : ℝ} {cfg : RatchetIntConfig}
    (hM : SharedRatchetConfigMatch P scale ε_B δ_no cfg)
    (hcfg : decide (1 ≤ cfg.k_half ∧ 0 < cfg.alpha_num ∧ 0 < cfg.alpha_den ∧ cfg.alpha_num ≤ cfg.alpha_den ∧
      0 < cfg.A0_b ∧ 0 < cfg.B0_b ∧ cfg.B0_b ≤ cfg.A0_b ∧ 0 < cfg.cleanLoI ∧ cfg.T0 ≤ cfg.N_tot) = true)
    {ω : Fin cfg.N_tot → (Fin P.m_b → Fin P.n)} (hω : ω ∈ sharedGoodBatches P cfg.N_tot ε_B δ_no)
    {t : ℕ} (ht : t < cfg.N_tot) (j : Fin P.m) (c_wt : ℝ) (hc0 : 0 ≤ c_wt) (hc12 : c_wt ≤ 1 / 2) :
    let θ := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht.le; let B := ω ⟨t, ht⟩
    |ratchetScaleR * (scale * P.η * (P.m_b : ℝ)⁻¹ * ∑ s ∈ Finset.univ.filter (fun s : Fin P.m_b => ¬ ((B s).val < P.n_clean)),
      c_wt * (if P.isPlusSample (B s) = P.isPlusUnit j ∧ 0 < sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0))| ≤ (cfg.noisy_pad_I : ℝ) := by
  obtain ⟨hσ_pos, hα0, hα1, hA0, hB0, _, _, _, _⟩ := ratchetCfg_basic_pos hM hcfg
  have hS := ratchetScaleR_pos; have hsc := hM.hscale_pos; have hsp := hM.hsp_nn; have hη := hM.hη_pos
  have hmb : (0 : ℝ) < (P.m_b : ℝ) := Nat.cast_pos.mpr P.hm_b
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := Nat.cast_pos.mpr (by have := P.hq_rep; omega)
  let θ := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht.le; let B := ω ⟨t, ht⟩
  obtain ⟨_, hW1_drift, _⟩ := shared_tight_two_scale_envelope P hσ_pos.le hM.hsp_nn hA0.le hB0.le hα0.le hα1 hM.hε0 hM.hε1 hM.hr0 hM.hr1 hM.hη_pos cfg.N_tot hM.hη_bd ω hω t ht.le
  have hAk : ∀ c j', |(θ 1).W c j'| ≤ ratchetAEff P cfg.N_tot := fun c j' => by
    have hiA : |(P.initParams 1).W c j'| ≤ ratchetA0 P := by
      have hr : (P.initParams 1).W c j' = P.initW1Entry c j' := rfl
      rw [hr]; unfold SharedTwoStageParams.initW1Entry
      split_ifs <;> [exact (abs_add_le _ _).trans_eq (by rw [abs_div, abs_div, abs_of_pos hA0, abs_of_pos hB0, abs_of_pos hq]; dsimp [ratchetA0]; ring);
        exact (abs_sub _ _).trans_eq (by rw [abs_div, abs_div, abs_of_pos hA0, abs_of_pos hB0, abs_of_pos hq]; dsimp [ratchetA0]; ring);
        (rw [abs_div, abs_of_pos hq, abs_of_pos hA0]; dsimp [ratchetA0]; exact div_le_div_of_nonneg_right (by linarith) hq.le);
        (rw [abs_neg, abs_div, abs_of_pos hq, abs_of_pos hA0]; dsimp [ratchetA0]; exact div_le_div_of_nonneg_right (by linarith) hq.le)]
    dsimp [ratchetAEff]; linarith [hW1_drift c j', abs_sub_abs_le_abs_sub ((θ 1).W c j') ((P.initParams 1).W c j')]
  let S_no := Finset.univ.filter fun s : Fin P.m_b => P.n_clean ≤ (B s).val
  have hSno_eq : (Finset.univ.filter fun s : Fin P.m_b => ¬ ((B s).val < P.n_clean)) = S_no := by ext s; simp [S_no]
  dsimp only; rw [hSno_eq, abs_mul, abs_mul, abs_of_pos hS, abs_of_pos (mul_pos (mul_pos hsc hM.hη_pos) (inv_pos.mpr hmb))]
  have hsum : |∑ s ∈ S_no, c_wt * (if P.isPlusSample (B s) = P.isPlusUnit j ∧ 0 < sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0)| ≤
      (S_no.card : ℝ) * ((1 / 2) * (2 * ratchetAEff P cfg.N_tot)) := by
    refine ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun s _ => ?_)).trans_eq (by rw [Finset.sum_const, nsmul_eq_mul])
    rw [abs_mul, abs_of_nonneg hc0]; refine mul_le_mul hc12 ?_ (abs_nonneg _) (by norm_num)
    split_ifs
    · exact shared_negDa_abs_le P θ hAk (B s) j
    · rw [abs_zero]; dsimp [ratchetAEff, ratchetATight, ratchetWTight, ratchetW0, ratchetA0]; positivity
  have hfr := shared_goodBatch_noisy_frac_le P cfg.N_tot ε_B δ_no hω ⟨t, ht⟩
  calc ratchetScaleR * ((scale * P.η * (P.m_b : ℝ)⁻¹) * |∑ s ∈ S_no, _|)
      ≤ ratchetScaleR * ((scale * P.η * (P.m_b : ℝ)⁻¹) * ((S_no.card : ℝ) * ((1 / 2) * (2 * ratchetAEff P cfg.N_tot)))) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hsum (by positivity)) hS.le
    _ = ratchetScaleR * (scale * (P.η / 2) * (((S_no.card : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹) * (2 * ratchetAEff P cfg.N_tot)) := by ring
    _ ≤ ratchetScaleR * (scale * (P.η / 2) * ratchetNoisyFracHi P δ_no * (2 * ratchetAEff P cfg.N_tot)) :=
        mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hfr (by positivity)) (by dsimp [ratchetAEff, ratchetATight, ratchetWTight, ratchetW0, ratchetA0]; positivity)) hS.le
    _ ≤ (cfg.noisy_pad_I : ℝ) := hM.hnoisy_wc

end
end
end Paper.CoherentFitting
