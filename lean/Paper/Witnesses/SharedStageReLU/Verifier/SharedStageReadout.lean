module

public import Paper.Witnesses.SharedStageReLU.Verifier.SharedStageVerifier
import Mathlib.Tactic

/-!
# Paper.Witnesses.SharedStageReLU.Verifier.SharedStageReadout — Initialization Soundness & Clean/Noisy Margin Readout

Proves the soundness of the computable `S = 2^48` fixed-point interval verifier `ratchetVerifyAll`
(`Paper.Witnesses.SharedStageReLU.Verifier.SharedStageVerifier`) along the true finite-step mini-batch CE-SGD trajectory
`prefixStochTraj (vanillaStochStep P.setting) P.initParams ω`, yielding the closed-form
probabilistic single-trajectory Stage Ratchet & Non-Memorization theorem
`shared_two_stage_ratchet_trajectory_prob`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla Paper.Ch5
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Basic Parameter Extraction & Initialization Soundness -/

lemma ratchetCfg_basic_pos {P : SharedTwoStageParams} {scale ε_B δ_no : ℝ} {cfg : RatchetIntConfig}
    (hM : SharedRatchetConfigMatch P scale ε_B δ_no cfg)
    (hcfg : decide (1 ≤ cfg.k_half ∧ 0 < cfg.alpha_num ∧ 0 < cfg.alpha_den ∧ cfg.alpha_num ≤ cfg.alpha_den ∧
      0 < cfg.A0_b ∧ 0 < cfg.B0_b ∧ cfg.B0_b ≤ cfg.A0_b ∧ 0 < cfg.cleanLoI ∧ cfg.T0 ≤ cfg.N_tot) = true) :
    0 < P.σ_w ∧ 0 < P.α ∧ P.α ≤ 1 ∧ 0 < P.A0_t ∧ 0 < P.B0_t ∧ P.B0_t ≤ P.A0_t ∧
    0 < cfg.kpNum ∧ 0 ≤ cfg.kmNum ∧ 0 < cfg.kDen := by
  have hc := of_decide_eq_true hcfg
  obtain ⟨_, han, had, hand, hAb, hBb, hBAb, _, _⟩ := hc
  have hanR : (0 : ℝ) < (cfg.alpha_num : ℝ) := by exact_mod_cast han
  have hadR : (0 : ℝ) < (cfg.alpha_den : ℝ) := by exact_mod_cast had
  have handR : (cfg.alpha_num : ℝ) ≤ (cfg.alpha_den : ℝ) := by exact_mod_cast hand
  have hσ_pos : 0 < P.σ_w := by rw [hM.hσ]; exact div_pos (zpow_pos (by norm_num) _) hM.hscale_pos
  have hα_pos : 0 < P.α := by rw [hM.hα]; exact div_pos hanR hadR
  have hα_le : P.α ≤ 1 := by rw [hM.hα]; exact (div_le_one hadR).mpr handR
  have hA0_pos : 0 < P.A0_t := by rw [hM.hA0]; exact mul_pos (by exact_mod_cast hAb) hM.hscale_pos
  have hB0_pos : 0 < P.B0_t := by rw [hM.hB0]; exact mul_pos (by exact_mod_cast hBb) hM.hscale_pos
  have hBA : P.B0_t ≤ P.A0_t := by
    rw [hM.hB0, hM.hA0]; exact mul_le_mul_of_nonneg_right (by exact_mod_cast hBAb) hM.hscale_pos.le
  have hkp : 0 < cfg.kpNum := by dsimp [RatchetIntConfig.kpNum]; nlinarith
  have hkm : 0 ≤ cfg.kmNum := by dsimp [RatchetIntConfig.kmNum]; nlinarith
  have hkd : 0 < cfg.kDen := by dsimp [RatchetIntConfig.kDen]; nlinarith
  exact ⟨hσ_pos, hα_pos, hα_le, hA0_pos, hB0_pos, hBA, hkp, hkm, hkd⟩

lemma ratchetInitState_sound {P : SharedTwoStageParams} {scale ε_B δ_no : ℝ} {cfg : RatchetIntConfig}
    (hM : SharedRatchetConfigMatch P scale ε_B δ_no cfg)
    (hcfg : decide (1 ≤ cfg.k_half ∧ 0 < cfg.alpha_num ∧ 0 < cfg.alpha_den ∧ cfg.alpha_num ≤ cfg.alpha_den ∧
      0 < cfg.A0_b ∧ 0 < cfg.B0_b ∧ cfg.B0_b ≤ cfg.A0_b ∧ 0 < cfg.cleanLoI ∧ cfg.T0 ≤ cfg.N_tot) = true) :
    RatchetStateHolds P scale P.initParams cfg.initState := by
  obtain ⟨_, hα0, hα1, _, _, _, hkp, _, _⟩ := ratchetCfg_basic_pos hM hcfg
  have hc := of_decide_eq_true hcfg
  have hsc := hM.hscale_pos
  have had_pos : (0 : ℝ) < (cfg.alpha_den : ℝ) := by exact_mod_cast hc.2.2.1
  have hcol_sp : ∀ (j : Fin P.m) (col : Fin P.d), 2 ≤ col.val → |(P.initParams 0).W j col| ≤ P.ε_span := fun j col hcol => by
    have hr : (P.initParams 0).W j col = if col.val = 0 then (if P.isPlusUnit j then 3 * P.σ_w else -3 * P.σ_w)
      else if col.val = 1 then 2 * P.σ_w else if P.spanUnitIdx (col.val - 2) = j.val then P.ε_span else 0 := rfl
    rw [hr, ite_eq_right (by omega), ite_eq_right (by omega)]; split_ifs <;> [exact (abs_of_nonneg hM.hsp_nn).le; simp [hM.hsp_nn]]
  refine ⟨fun j => ?_, fun j v _ _ _ => ?_⟩
  · have hwc : ratchetScaleR * (scale * sharedWCoarse P P.initParams j) = (cfg.c0I : ℝ) := by
      have hr0 : (P.initParams 0).W j ⟨0, P.hd_pos⟩ = if P.isPlusUnit j then 3 * P.σ_w else -3 * P.σ_w := rfl
      have hr1 : (P.initParams 0).W j ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩ = 2 * P.σ_w := rfl
      unfold sharedWCoarse; erw [hr0, hr1]
      have hw2 : ((if P.isPlusUnit j then if P.isPlusUnit j then 3 * P.σ_w else -3 * P.σ_w else -(if P.isPlusUnit j then 3 * P.σ_w else -3 * P.σ_w)) + 2 * P.σ_w) / 2 = (5 / 2 : ℝ) * P.σ_w := by
        cases P.isPlusUnit j <;> simp <;> ring
      rw [hw2, hM.hσ, show scale * ((5 / 2 : ℝ) * ((2 : ℝ) ^ (-(cfg.c0_sh : ℤ)) / scale)) = (5 / 2 : ℝ) * (2 : ℝ) ^ (-(cfg.c0_sh : ℤ)) by field_simp [hM.hscale_pos.ne']]
      unfold ratchetScaleR
      have hpow : (2 ^ 48 : ℝ) * ((5 / 2 : ℝ) * (2 : ℝ) ^ (-(cfg.c0_sh : ℤ))) = 5 * ((2 : ℝ) ^ (47 : ℤ) * (2 : ℝ) ^ (-(cfg.c0_sh : ℤ))) := by norm_num; ring
      rw [hpow, ← zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0),
        show (47 : ℤ) + -(cfg.c0_sh : ℤ) = ((47 - cfg.c0_sh : ℕ) : ℤ) by have := hM.hc0_sh; omega, zpow_natCast]
      dsimp [RatchetIntConfig.c0I]; push_cast; rfl
    have hwf_bd : ratchetScaleR * (scale * |sharedWFineOwn P P.initParams j|) ≤ 1 := by
      dsimp [sharedWFineOwn]; rw [abs_mul]
      have hs1 : |sharedClassSign (P.unitClass j)| = 1 := by dsimp [sharedClassSign]; split_ifs <;> norm_num
      rw [hs1, one_mul]
      exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hcol_sp j _ (sharedPairColOfClass_bounds P _).1) hM.hscale_pos.le) ratchetScaleR_pos.le).trans hM.hsp_bd
    have hwf_half : |ratchetScaleR * (scale * ((P.α / 2) * sharedWFineOwn P P.initParams j))| ≤ 1 := by
      rw [abs_mul, abs_mul, abs_mul, abs_of_pos ratchetScaleR_pos, abs_of_pos hM.hscale_pos, abs_of_pos (by linarith : 0 < P.α / 2)]
      calc ratchetScaleR * (scale * ((P.α / 2) * |sharedWFineOwn P P.initParams j|))
          = (P.α / 2) * (ratchetScaleR * (scale * |sharedWFineOwn P P.initParams j|)) := by ring
        _ ≤ 1 * (ratchetScaleR * (scale * |sharedWFineOwn P P.initParams j|)) := mul_le_mul_of_nonneg_right (by linarith) (by positivity)
        _ ≤ 1 := by linarith
    have hZ_eq : ratchetScaleR * (scale * sharedZ P P.initParams j) =
        (((2 * cfg.alpha_num ^ 2 * cfg.c0I : ℤ) : ℝ)) / (cfg.kpNum : ℝ) +
        (2 * P.α / (2 + P.α ^ 2)) * (ratchetScaleR * (scale * sharedWFineOwn P P.initParams j)) := by
      have hden : (0 : ℝ) < 2 + P.α ^ 2 := by positivity
      have had2 : (cfg.alpha_den : ℝ) ^ 2 ≠ 0 := pow_ne_zero 2 had_pos.ne'
      have h2p : (2 + P.α ^ 2) * (cfg.alpha_den : ℝ) ^ 2 = (cfg.kpNum : ℝ) := by
        rw [hM.hα, div_pow]; dsimp [RatchetIntConfig.kpNum]; push_cast
        rw [add_mul, div_mul_cancel₀ _ had2]
      have hk_eq : 2 * P.α ^ 2 / (2 + P.α ^ 2) = ((2 * cfg.alpha_num ^ 2 : ℤ) : ℝ) / (cfg.kpNum : ℝ) := by
        rw [div_eq_div_iff hden.ne' (by exact_mod_cast hkp.ne'), ← h2p, hM.hα, div_pow]; push_cast
        calc 2 * ((cfg.alpha_num : ℝ) ^ 2 / (cfg.alpha_den : ℝ) ^ 2) *
              ((2 + ((cfg.alpha_num : ℝ) ^ 2 / (cfg.alpha_den : ℝ) ^ 2)) * (cfg.alpha_den : ℝ) ^ 2)
            = 2 * (((cfg.alpha_num : ℝ) ^ 2 / (cfg.alpha_den : ℝ) ^ 2) * (cfg.alpha_den : ℝ) ^ 2) *
              (2 + (cfg.alpha_num : ℝ) ^ 2 / (cfg.alpha_den : ℝ) ^ 2) := by ring
          _ = 2 * (cfg.alpha_num : ℝ) ^ 2 * (2 + (cfg.alpha_num : ℝ) ^ 2 / (cfg.alpha_den : ℝ) ^ 2) := by
              rw [div_mul_cancel₀ _ had2]
      have hz_lin : ratchetScaleR * (scale * sharedZ P P.initParams j) =
          (2 * P.α ^ 2 / (2 + P.α ^ 2)) * (ratchetScaleR * (scale * sharedWCoarse P P.initParams j)) +
          (2 * P.α / (2 + P.α ^ 2)) * (ratchetScaleR * (scale * sharedWFineOwn P P.initParams j)) := by
        dsimp [sharedZ, sharedU, sharedV]; field_simp [hden.ne']; ring
      rw [hz_lin, hwc, hk_eq]; push_cast; ring
    have hZ_err : |(2 * P.α / (2 + P.α ^ 2)) * (ratchetScaleR * (scale * sharedWFineOwn P P.initParams j))| ≤ 1 := by
      rw [abs_mul, abs_mul, abs_mul, abs_of_pos (by positivity : 0 < 2 * P.α / (2 + P.α ^ 2)), abs_of_pos ratchetScaleR_pos, abs_of_pos hM.hscale_pos]
      have hle1 : 2 * P.α / (2 + P.α ^ 2) ≤ 1 := (div_le_one (by positivity)).mpr (by nlinarith [sq_nonneg (1 - P.α)])
      exact ((mul_le_mul_of_nonneg_right hle1 (by positivity)).trans_eq (one_mul _)).trans hwf_bd
    have hV_eq : ratchetScaleR * (scale * sharedV P P.initParams j) =
        (cfg.c0I : ℝ) - ratchetScaleR * (scale * ((P.α / 2) * sharedWFineOwn P P.initParams j)) := by
      dsimp [sharedV]; rw [mul_sub, mul_sub, hwc]
    have hf := fdivI_le_div (a := 2 * cfg.alpha_num ^ 2 * cfg.c0I) hkp
    have hc_div := div_le_cdivI (a := 2 * cfg.alpha_num ^ 2 * cfg.c0I) hkp
    dsimp [RatchetIntConfig.initState]; push_cast
    refine ⟨by linarith [(abs_le.mp hZ_err).1], by linarith [(abs_le.mp hZ_err).2],
            by linarith [hV_eq, (abs_le.mp hwf_half).2], by linarith [hV_eq, (abs_le.mp hwf_half).1]⟩
  · dsimp [RatchetIntConfig.initState]; push_cast
    exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hcol_sp j _ (sharedPairColOfClass_bounds P v).1) hM.hscale_pos.le) ratchetScaleR_pos.le).trans hM.hsp_bd

/-! ## Section 2: Clean/Noisy Unit Box & Logit-Gap Readout -/

lemma ratchetBox_unit_and_logit_bounds {P : SharedTwoStageParams} {scale ε_B δ_no : ℝ} {cfg : RatchetIntConfig}
    (hM : SharedRatchetConfigMatch P scale ε_B δ_no cfg)
    (hcfg : decide (1 ≤ cfg.k_half ∧ 0 < cfg.alpha_num ∧ 0 < cfg.alpha_den ∧ cfg.alpha_num ≤ cfg.alpha_den ∧
      0 < cfg.A0_b ∧ 0 < cfg.B0_b ∧ cfg.B0_b ≤ cfg.A0_b ∧ 0 < cfg.cleanLoI ∧ cfg.T0 ≤ cfg.N_tot) = true)
    {ω : Fin cfg.N_tot → (Fin P.m_b → Fin P.n)} (hω : ω ∈ sharedGoodBatches P cfg.N_tot ε_B δ_no)
    {t : ℕ} (ht : t ≤ cfg.N_tot) {st : RatchetIntState}
    (hst : RatchetStateHolds P scale (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht) st) :
    let θ := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht
    let U_lo := st.Z_lo + fdivI (cfg.kmNum * st.V_lo) cfg.kpNum
    let U_hi := st.Z_hi + cdivI (cfg.kmNum * st.V_hi) cfg.kpNum
    let c_lo := fdivI (cfg.kpNum * st.Z_lo + 4 * cfg.alpha_den ^ 2 * st.V_lo) (2 * cfg.kpNum)
    let c_hi := cdivI (cfg.kpNum * st.Z_hi + 4 * cfg.alpha_den ^ 2 * st.V_hi) (2 * cfg.kpNum)
    let off_rad := cdivI (cfg.alpha_num * st.o_hi) (2 * cfg.alpha_den)
    let (_, _, _, dpoth, coarse_lo, coarse_hi, sib_lo, sib_hi, oth_lo) := ratchetMarginsI cfg st
    let oth_hi := ratchetOthHiI cfg st
    (∀ j : Fin P.m, (U_lo : ℝ) ≤ ratchetScaleR * (scale * sharedU P θ j) ∧ ratchetScaleR * (scale * sharedU P θ j) ≤ (U_hi : ℝ) ∧
                    (c_lo : ℝ) ≤ ratchetScaleR * (scale * sharedWCoarse P θ j) ∧ ratchetScaleR * (scale * sharedWCoarse P θ j) ≤ (c_hi : ℝ)) ∧
    (∀ (i : Fin P.n) (j : Fin P.m), i.val < P.n_clean → P.isPlusUnit j = P.isPlusSample i →
      (P.datasetY i = P.unitClass j → (U_lo - 1 : ℝ) ≤ ratchetScaleR * (scale * sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j)) ∧
      (P.datasetY i = P.siblingPartner (P.unitClass j) →
        (st.V_lo - 1 : ℝ) ≤ ratchetScaleR * (scale * sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) ∧
        ratchetScaleR * (scale * sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) ≤ (st.V_hi + 1 : ℝ)) ∧
      (P.datasetY i ≠ P.unitClass j → P.datasetY i ≠ P.siblingPartner (P.unitClass j) →
        (c_lo - off_rad - 1 : ℝ) ≤ ratchetScaleR * (scale * sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j))) ∧
    (∀ i : Fin P.n, i.val < P.n_clean →
      let y := P.datasetY i; let z := vanillaLogits P.modelConfig θ (P.datasetX i)
      (∀ k : Fin P.C, (k.val < P.k_sib) ≠ (y.val < P.k_sib) → (coarse_lo : ℝ) / ratchetScaleR ≤ z y - z k ∧ z y - z k ≤ (coarse_hi : ℝ) / ratchetScaleR) ∧
      ((sib_lo : ℝ) / ratchetScaleR ≤ z y - z (P.siblingPartner y) ∧ z y - z (P.siblingPartner y) ≤ (sib_hi : ℝ) / ratchetScaleR) ∧
      (∀ v : Fin P.C, (v.val < P.k_sib) = (y.val < P.k_sib) → v ≠ y → v ≠ P.siblingPartner y →
        (oth_lo : ℝ) / ratchetScaleR ≤ z y - z v ∧ z y - z v ≤ (oth_hi : ℝ) / ratchetScaleR ∧
        |z v - z (P.siblingPartner v)| ≤ ((2 * cfg.B0_b * dpoth + 2 : ℤ) : ℝ) / ratchetScaleR)) := by
  obtain ⟨hσ_pos, hα0, hα1, hA0, hB0, hBA, hkp, hkm, _⟩ := ratchetCfg_basic_pos hM hcfg
  have hc := of_decide_eq_true hcfg
  have had_pos : (0 : ℝ) < (cfg.alpha_den : ℝ) := by exact_mod_cast hc.2.2.1
  have hS := ratchetScaleR_pos; have hsc := hM.hscale_pos; have hSs : 0 < ratchetScaleR * scale := mul_pos hS hsc
  intro θ U_lo U_hi c_lo c_hi off_rad
  have hkm_kp : (2 - P.α ^ 2) / (2 + P.α ^ 2) = (cfg.kmNum : ℝ) / (cfg.kpNum : ℝ) := by
    have hden : (0 : ℝ) < 2 + P.α ^ 2 := by positivity
    have had2 : (cfg.alpha_den : ℝ) ^ 2 ≠ 0 := pow_ne_zero 2 had_pos.ne'
    have h2p : (2 + P.α ^ 2) * (cfg.alpha_den : ℝ) ^ 2 = (cfg.kpNum : ℝ) := by
      rw [hM.hα, div_pow]; dsimp [RatchetIntConfig.kpNum]; push_cast; rw [add_mul, div_mul_cancel₀ _ had2]
    have h2m : (2 - P.α ^ 2) * (cfg.alpha_den : ℝ) ^ 2 = (cfg.kmNum : ℝ) := by
      rw [hM.hα, div_pow]; dsimp [RatchetIntConfig.kmNum]; push_cast; rw [sub_mul, div_mul_cancel₀ _ had2]
    rw [div_eq_div_iff hden.ne' (by exact_mod_cast hkp.ne'), ← h2p, ← h2m]; ring
  have hUC : ∀ j : Fin P.m, (U_lo : ℝ) ≤ ratchetScaleR * (scale * sharedU P θ j) ∧ ratchetScaleR * (scale * sharedU P θ j) ≤ (U_hi : ℝ) ∧
      (c_lo : ℝ) ≤ ratchetScaleR * (scale * sharedWCoarse P θ j) ∧ ratchetScaleR * (scale * sharedWCoarse P θ j) ≤ (c_hi : ℝ) := fun j => by
    obtain ⟨hZl, hZh, hVl, hVh⟩ := hst.1 j
    obtain ⟨hU_eq, hC_eq⟩ := sharedU_wCoarse_from_ZV P θ j
    have hkmR : (0 : ℝ) ≤ (cfg.kmNum : ℝ) := by exact_mod_cast hkm
    have hkpR : (0 : ℝ) < (cfg.kpNum : ℝ) := by exact_mod_cast hkp
    have hU_s : ratchetScaleR * (scale * sharedU P θ j) = ratchetScaleR * (scale * sharedZ P θ j) + ((cfg.kmNum : ℝ) * (ratchetScaleR * (scale * sharedV P θ j))) / (cfg.kpNum : ℝ) := by
      rw [hU_eq, hkm_kp]; ring
    have hC_s : ratchetScaleR * (scale * sharedWCoarse P θ j) =
        ((cfg.kpNum : ℝ) * (ratchetScaleR * (scale * sharedZ P θ j)) + 4 * (cfg.alpha_den : ℝ) ^ 2 * (ratchetScaleR * (scale * sharedV P θ j))) / (2 * (cfg.kpNum : ℝ)) := by
      have hden : (0 : ℝ) < 2 + P.α ^ 2 := by positivity
      rw [hC_eq, hM.hα]; dsimp [RatchetIntConfig.kpNum]; push_cast
      field_simp [hden.ne', had_pos.ne', hkpR.ne']
    refine ⟨?_, ?_, ?_, ?_⟩
    · dsimp [U_lo]; push_cast; rw [hU_s]
      linarith [(fdivI_le_div (a := cfg.kmNum * st.V_lo) hkp).trans (by push_cast; exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hVl hkmR) hkpR.le)]
    · dsimp [U_hi]; push_cast; rw [hU_s]
      have hcd : ((cfg.kmNum : ℝ) * (st.V_hi : ℝ)) / (cfg.kpNum : ℝ) ≤ (cdivI (cfg.kmNum * st.V_hi) cfg.kpNum : ℝ) := by
        rw [← Int.cast_mul]; exact div_le_cdivI (a := cfg.kmNum * st.V_hi) hkp
      linarith [(div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hVh hkmR) hkpR.le).trans hcd]
    · dsimp [c_lo]; rw [hC_s]
      exact (fdivI_le_div (by omega : 0 < 2 * cfg.kpNum)).trans (by push_cast; exact div_le_div_of_nonneg_right (by nlinarith [sq_nonneg (cfg.alpha_den : ℝ)]) (by positivity))
    · dsimp [c_hi]; rw [hC_s]
      exact (by push_cast; exact div_le_div_of_nonneg_right (by nlinarith [sq_nonneg (cfg.alpha_den : ℝ)]) (by positivity) : _ ≤ (((cfg.kpNum * st.Z_hi + 4 * cfg.alpha_den ^ 2 * st.V_hi : ℤ) : ℝ)) / ((2 * cfg.kpNum : ℤ) : ℝ)).trans (div_le_cdivI (by omega))
  let pre := sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ
  have hpre_cl : ∀ (i : Fin P.n) (j : Fin P.m), i.val < P.n_clean → P.isPlusUnit j = P.isPlusSample i →
      (P.datasetY i = P.unitClass j → (U_lo - 1 : ℝ) ≤ ratchetScaleR * (scale * pre (P.datasetX i) j) ∧ ratchetScaleR * (scale * pre (P.datasetX i) j) ≤ (U_hi + 1 : ℝ)) ∧
      (P.datasetY i = P.siblingPartner (P.unitClass j) → (st.V_lo - 1 : ℝ) ≤ ratchetScaleR * (scale * pre (P.datasetX i) j) ∧ ratchetScaleR * (scale * pre (P.datasetX i) j) ≤ (st.V_hi + 1 : ℝ)) ∧
      (P.datasetY i ≠ P.unitClass j → P.datasetY i ≠ P.siblingPartner (P.unitClass j) → (c_lo - off_rad - 1 : ℝ) ≤ ratchetScaleR * (scale * pre (P.datasetX i) j) ∧ ratchetScaleR * (scale * pre (P.datasetX i) j) ≤ (c_hi + off_rad + 1 : ℝ)) := fun i j hcl hsame => by
    have hp := (shared_pre_decomp P hσ_pos hM.hsp_nn hA0.le hB0.le hα0.le hα1 hM.hε0 hM.hε1 hM.hr0 hM.hr1 cfg.N_tot hM.hη_pos hM.hη_bd ω hω t ht j i hsame).1 hcl
    let base := sharedWCoarse P θ j +
      (if P.datasetY i = P.unitClass j then (P.α / 2) * sharedWFineOwn P θ j
       else if P.datasetY i = P.siblingPartner (P.unitClass j) then -(P.α / 2) * sharedWFineOwn P θ j
       else (P.α / 2) * sharedClassSign (P.datasetY i) *
         (θ 0).W j ⟨sharedPairColOfClass P (P.datasetY i), by have := (sharedPairColOfClass_bounds P (P.datasetY i)).2; dsimp [SharedTwoStageParams.d]; omega⟩)
    have hp' : |pre (P.datasetX i) j - base| ≤ ratchetErrPreClean P cfg.N_tot ε_B := by
      simpa [pre, θ, base, hcl] using hp
    have herr : |ratchetScaleR * (scale * (pre (P.datasetX i) j - base))| ≤ 1 := by
      rw [abs_mul, abs_mul, abs_of_pos hS, abs_of_pos hsc]
      exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hp' hsc.le) hS.le).trans hM.herr_pre
    obtain ⟨hUl, hUh, hCl, hCh⟩ := hUC j; obtain ⟨_, _, hVl, hVh⟩ := hst.1 j
    refine ⟨fun hy => ?_, fun hy => ?_, fun h1 h2 => ?_⟩
    · dsimp [base] at herr; rw [ite_eq_left hy, mul_sub, mul_sub] at herr
      have hUl' : (U_lo : ℝ) ≤ ratchetScaleR * (scale * (sharedWCoarse P θ j + P.α / 2 * sharedWFineOwn P θ j)) := by simpa [sharedU] using hUl
      have hUh' : ratchetScaleR * (scale * (sharedWCoarse P θ j + P.α / 2 * sharedWFineOwn P θ j)) ≤ (U_hi : ℝ) := by simpa [sharedU] using hUh
      exact ⟨by linarith [(abs_le.mp herr).1, hUl'], by linarith [(abs_le.mp herr).2, hUh']⟩
    · dsimp [base] at herr; rw [ite_eq_right (hy.symm ▸ P.siblingPartner_ne (P.unitClass j)), ite_eq_left hy, mul_sub, mul_sub,
        show sharedWCoarse P θ j + -(P.α / 2) * sharedWFineOwn P θ j = sharedV P θ j by dsimp [sharedV]; ring] at herr
      have hVl' : (st.V_lo : ℝ) ≤ ratchetScaleR * (scale * sharedV P θ j) := hVl
      have hVh' : ratchetScaleR * (scale * sharedV P θ j) ≤ (st.V_hi : ℝ) := hVh
      exact ⟨by linarith [(abs_le.mp herr).1, hVl'], by linarith [(abs_le.mp herr).2, hVh']⟩
    · let col_y : Fin P.d := ⟨sharedPairColOfClass P (P.datasetY i), by have := (sharedPairColOfClass_bounds P (P.datasetY i)).2; dsimp [SharedTwoStageParams.d]; omega⟩
      dsimp [base] at herr; rw [ite_eq_right h1, ite_eq_right h2, mul_sub, mul_sub, mul_add, mul_add] at herr
      change |ratchetScaleR * (scale * pre (P.datasetX i) j) - (ratchetScaleR * (scale * sharedWCoarse P θ j) + ratchetScaleR * (scale * ((P.α / 2) * sharedClassSign (P.datasetY i) * (θ 0).W j col_y)))| ≤ 1 at herr
      have hy_sup : (P.datasetY i).val < P.k_sib ↔ (P.unitClass j).val < P.k_sib := by
        have h1' : decide ((P.datasetY i).val < P.k_sib) = P.isPlusSample i := by simp [SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
        exact decide_eq_decide.mp (h1'.trans hsame.symm)
      have ho_bd : ratchetScaleR * (scale * |(θ 0).W j col_y|) ≤ (st.o_hi : ℝ) := hst.2 j (P.datasetY i) hy_sup h1 h2
      have hoff : |ratchetScaleR * (scale * ((P.α / 2) * sharedClassSign (P.datasetY i) * (θ 0).W j col_y))| ≤ (off_rad : ℝ) := by
        have hs1 : |sharedClassSign (P.datasetY i)| = 1 := by dsimp [sharedClassSign]; split_ifs <;> norm_num
        rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_of_pos hS, abs_of_pos hsc, abs_of_pos (by linarith : 0 < P.α / 2), hs1, mul_one]
        calc ratchetScaleR * (scale * (P.α / 2 * |(θ 0).W j col_y|))
            = (P.α / 2) * (ratchetScaleR * (scale * |(θ 0).W j col_y|)) := by ring
          _ ≤ ((cfg.alpha_num * st.o_hi : ℤ) : ℝ) / ((2 * cfg.alpha_den : ℤ) : ℝ) := by
              rw [hM.hα]; push_cast
              rw [show (cfg.alpha_num : ℝ) / (cfg.alpha_den : ℝ) / 2 * (ratchetScaleR * (scale * |(θ 0).W j col_y|)) =
                ((cfg.alpha_num : ℝ) * (ratchetScaleR * (scale * |(θ 0).W j col_y|))) / (2 * (cfg.alpha_den : ℝ)) by ring]
              exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left ho_bd (by exact_mod_cast hc.2.1.le)) (by positivity)
          _ ≤ (off_rad : ℝ) := div_le_cdivI (by have := hc.2.2.1; omega)
      exact ⟨by linarith [(abs_le.mp herr).1, (abs_le.mp hoff).1], by linarith [(abs_le.mp herr).2, (abs_le.mp hoff).2]⟩
  dsimp only [ratchetMarginsI]
  refine ⟨hUC, fun i j hcl hsame => ⟨fun hy => (hpre_cl i j hcl hsame).1 hy |>.1, (hpre_cl i j hcl hsame).2.1, fun h1 h2 => (hpre_cl i j hcl hsame).2.2 h1 h2 |>.1⟩, ?_⟩
  intro i hcl
  let po_loI := max (0 : ℤ) (U_lo - 1); let po_hiI := max (0 : ℤ) (U_hi + 1)
  let ps_loI := max (0 : ℤ) (st.V_lo - 1); let ps_hiI := max (0 : ℤ) (st.V_hi + 1)
  let poth_loI := max (0 : ℤ) (c_lo - off_rad - 1); let poth_hiI := max (0 : ℤ) (c_hi + off_rad + 1)
  have hrelu_conv : ∀ {x : ℝ} {a b : ℤ}, (a : ℝ) ≤ ratchetScaleR * (scale * x) → ratchetScaleR * (scale * x) ≤ (b : ℝ) →
      ((max (0 : ℤ) a : ℤ) : ℝ) / (ratchetScaleR * scale) ≤ relu x ∧ relu x ≤ ((max (0 : ℤ) b : ℤ) : ℝ) / (ratchetScaleR * scale) := fun {x a b} hl hr => by
    rw [Int.cast_max, Int.cast_max, Int.cast_zero]; dsimp [relu]
    constructor
    · rw [div_le_iff₀ hSs]; exact max_le (by linarith [le_max_right x 0, mul_nonneg hSs.le (le_max_right x 0)])
        (hl.trans (by calc ratchetScaleR * (scale * x) = (ratchetScaleR * scale) * x := by ring
          _ ≤ (ratchetScaleR * scale) * max x 0 := mul_le_mul_of_nonneg_left (le_max_left x 0) hSs.le
          _ = max x 0 * (ratchetScaleR * scale) := by ring))
    · rw [le_div_iff₀ hSs, max_mul_of_nonneg _ _ hSs.le, zero_mul]; exact max_le ((hr.trans' (le_of_eq (by ring))).trans (le_max_right (0 : ℝ) (b : ℝ))) (le_max_left (0 : ℝ) (b : ℝ))
  have hsp := hM.hsp_nn; have hη := hM.hη_pos; have hq : (0 : ℝ) < (P.q_rep : ℝ) := Nat.cast_pos.mpr (by have := P.hq_rep; omega)
  have henv := shared_tight_two_scale_envelope P hσ_pos.le hsp hA0.le hB0.le hα0.le hα1 hM.hε0 hM.hε1 hM.hr0 hM.hr1 hη cfg.N_tot hM.hη_bd ω hω t ht
  have hW1_err : ∀ c : Fin P.C, |vanillaLogits P.modelConfig θ (P.datasetX i) c - sharedInitW1Logits P θ (P.datasetX i) c| ≤ 1 / ratchetScaleR := fun c => by
    have hb := shared_logits_sub_initW1_abs_le P θ hα0.le hα1 hM.hε0 hM.hε1 hM.hr0 hM.hr1
      (by dsimp [ratchetWTight, ratchetW0, ratchetA0]; positivity) (by dsimp [ratchetATight, ratchetWTight, ratchetW0, ratchetA0]; positivity) henv.1 henv.2.1 i c
    exact hb.trans ((le_div_iff₀' hS).mpr hM.herr_W1)
  have hgaps := shared_clean_initW1_logit_gaps P θ hA0.le hB0.le hBA hcl
    (fun j hcr => max_eq_right (shared_cross_gate_exclusion_all_steps P hσ_pos hsp hα0.le hM.hε0 hM.hr0 hM.hcross_gap cfg.N_tot ω t ht j i hcr).2.le)
    (fun j huj => by
      have hps : P.isPlusUnit j = P.isPlusSample i := by simp [SharedTwoStageParams.isPlusUnit, huj, SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
      exact hrelu_conv (a := U_lo - 1) (b := U_hi + 1)
        (by push_cast; exact ((hpre_cl i j hcl hps).1 huj.symm).1)
        (by push_cast; exact ((hpre_cl i j hcl hps).1 huj.symm).2))
    (fun j huj => by
      have hps : P.isPlusUnit j = P.isPlusSample i := by
        have h1' : decide ((P.datasetY i).val < P.k_sib) = P.isPlusSample i := by simp [SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
        rw [← h1', SharedTwoStageParams.isPlusUnit, huj]; exact decide_eq_decide.mpr (P.siblingPartner_superclass (P.datasetY i))
      have hys : P.datasetY i = P.siblingPartner (P.unitClass j) := by rw [huj, shared_siblingPartner_involutive]
      exact hrelu_conv (a := st.V_lo - 1) (b := st.V_hi + 1)
        (by push_cast; exact ((hpre_cl i j hcl hps).2.1 hys).1)
        (by push_cast; exact ((hpre_cl i j hcl hps).2.1 hys).2))
    (fun j hps h1 h2 => by
      have hne2 : P.datasetY i ≠ P.siblingPartner (P.unitClass j) := fun h => h2 (by rw [h, shared_siblingPartner_involutive])
      exact hrelu_conv (a := c_lo - off_rad - 1) (b := c_hi + off_rad + 1)
        (by push_cast; exact ((hpre_cl i j hcl hps).2.2 (Ne.symm h1) hne2).1)
        (by push_cast; exact ((hpre_cl i j hcl hps).2.2 (Ne.symm h1) hne2).2))
  have hkSib_eq : ((P.k_sib - 2 : ℕ) : ℝ) = ((cfg.kSibI - 2 : ℤ) : ℝ) := by
    have hk2_le : 2 ≤ 2 * cfg.k_half := by have := P.hk_half; rw [hM.hk_half] at this; omega
    dsimp [SharedTwoStageParams.k_sib, RatchetIntConfig.kSibI]; rw [hM.hk_half, Nat.cast_sub hk2_le]; push_cast; ring
  dsimp only [ratchetOthHiI]
  refine ⟨fun k hk => ?_, ?_, fun v hv hvy hvsy => ?_⟩
  · obtain ⟨hl0, hr0⟩ := hgaps.1 k hk
    have hl1 : (((2 * cfg.A0_b + cfg.B0_b) * po_loI + (2 * cfg.A0_b - cfg.B0_b) * ps_loI + (cfg.kSibI - 2) * (2 * cfg.A0_b) * poth_loI : ℤ) : ℝ) / ratchetScaleR ≤
        sharedInitW1Logits P θ (P.datasetX i) (P.datasetY i) - sharedInitW1Logits P θ (P.datasetX i) k := by
      dsimp only [po_loI, ps_loI, poth_loI]; refine le_trans (le_of_eq ?_) hl0; rw [hM.hA0, hM.hB0, hkSib_eq]; push_cast; field_simp [hS.ne', hsc.ne']
    have hr1 : sharedInitW1Logits P θ (P.datasetX i) (P.datasetY i) - sharedInitW1Logits P θ (P.datasetX i) k ≤
        (((2 * cfg.A0_b + cfg.B0_b) * po_hiI + (2 * cfg.A0_b - cfg.B0_b) * ps_hiI + (cfg.kSibI - 2) * (2 * cfg.A0_b) * poth_hiI : ℤ) : ℝ) / ratchetScaleR := by
      dsimp only [po_hiI, ps_hiI, poth_hiI]; refine hr0.trans (le_of_eq ?_); rw [hM.hA0, hM.hB0, hkSib_eq]; push_cast; field_simp [hS.ne', hsc.ne']
    dsimp only [po_loI, po_hiI, ps_loI, ps_hiI, poth_loI, poth_hiI, U_lo, U_hi, c_lo, c_hi, off_rad] at hl1 hr1
    push_cast at hl1 hr1
    have he1 := hW1_err (P.datasetY i); have he2 := hW1_err k
    constructor <;> [ (push_cast; rw [sub_div]; linarith [(abs_le.mp he1).1, (abs_le.mp he2).2, show (2 : ℝ) / ratchetScaleR = 1 / ratchetScaleR + 1 / ratchetScaleR by ring]);
                      (push_cast; rw [add_div]; linarith [(abs_le.mp he1).2, (abs_le.mp he2).1, show (2 : ℝ) / ratchetScaleR = 1 / ratchetScaleR + 1 / ratchetScaleR by ring]) ]
  · obtain ⟨hl0, hr0⟩ := hgaps.2.1
    have he1 := hW1_err (P.datasetY i); have he2 := hW1_err (P.siblingPartner (P.datasetY i))
    have hl1 : (((2 * cfg.B0_b * (po_loI - ps_hiI) : ℤ) : ℝ)) / ratchetScaleR ≤
        sharedInitW1Logits P θ (P.datasetX i) (P.datasetY i) - sharedInitW1Logits P θ (P.datasetX i) (P.siblingPartner (P.datasetY i)) := by
      dsimp only [po_loI, ps_hiI]; refine le_trans (le_of_eq ?_) hl0; rw [hM.hB0]; push_cast; field_simp [hS.ne', hsc.ne']
    have hr1 : sharedInitW1Logits P θ (P.datasetX i) (P.datasetY i) - sharedInitW1Logits P θ (P.datasetX i) (P.siblingPartner (P.datasetY i)) ≤
        (((2 * cfg.B0_b * (po_hiI - ps_loI) : ℤ) : ℝ)) / ratchetScaleR := by
      dsimp only [po_hiI, ps_loI]; refine hr0.trans (le_of_eq ?_); rw [hM.hB0]; push_cast; field_simp [hS.ne', hsc.ne']
    dsimp only [po_loI, po_hiI, ps_loI, ps_hiI, U_lo, U_hi] at hl1 hr1
    push_cast at hl1 hr1
    constructor <;> [ (push_cast; rw [sub_div]; linarith [(abs_le.mp he1).1, (abs_le.mp he2).2, show (2 : ℝ) / ratchetScaleR = 1 / ratchetScaleR + 1 / ratchetScaleR by ring]);
                      (push_cast; rw [add_div]; linarith [(abs_le.mp he1).2, (abs_le.mp he2).1, show (2 : ℝ) / ratchetScaleR = 1 / ratchetScaleR + 1 / ratchetScaleR by ring]) ]
  · have hk2 : 2 ≤ cfg.k_half := by
      by_contra hlt; have hk1 : P.k_half = 1 := by have := P.hk_half; have := hM.hk_half; omega
      have hvc := v.isLt; have hyc := (P.datasetY i).isLt
      have hne1 : v.val ≠ (P.datasetY i).val := Fin.val_ne_of_ne hvy
      have hne2 : v.val ≠ (P.siblingPartner (P.datasetY i)).val := Fin.val_ne_of_ne hvsy
      dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib, SharedTwoStageParams.siblingPartner] at hvc hyc hv hne2
      rw [eq_iff_iff] at hv; split_ifs at hne2 <;> omega
    rw [ite_eq_left hk2, ite_eq_left hk2]; simp only [mul_one, add_zero]
    obtain ⟨hl0, hr0, habs0⟩ := hgaps.2.2 v hv hvy hvsy
    have he1 := hW1_err (P.datasetY i); have he2 := hW1_err v; have he3 := hW1_err (P.siblingPartner v)
    have hl1 : (((cfg.B0_b * (po_loI - ps_hiI - (poth_hiI - poth_loI)) : ℤ) : ℝ)) / ratchetScaleR ≤
        sharedInitW1Logits P θ (P.datasetX i) (P.datasetY i) - sharedInitW1Logits P θ (P.datasetX i) v := by
      dsimp only [po_loI, ps_hiI, poth_hiI, poth_loI]; refine le_trans (le_of_eq ?_) hl0; rw [hM.hB0]; push_cast; field_simp [hS.ne', hsc.ne']
    have hr1 : sharedInitW1Logits P θ (P.datasetX i) (P.datasetY i) - sharedInitW1Logits P θ (P.datasetX i) v ≤
        (((cfg.B0_b * (po_hiI - ps_loI + (poth_hiI - poth_loI)) : ℤ) : ℝ)) / ratchetScaleR := by
      dsimp only [po_hiI, ps_loI, poth_hiI, poth_loI]; refine hr0.trans (le_of_eq ?_); rw [hM.hB0]; push_cast; field_simp [hS.ne', hsc.ne']
    have ha1 : |sharedInitW1Logits P θ (P.datasetX i) v - sharedInitW1Logits P θ (P.datasetX i) (P.siblingPartner v)| ≤
        (((2 * cfg.B0_b * (poth_hiI - poth_loI) : ℤ) : ℝ)) / ratchetScaleR := by
      dsimp only [poth_hiI, poth_loI]; refine habs0.trans (le_of_eq ?_); rw [hM.hB0]; push_cast; field_simp [hS.ne', hsc.ne']
    dsimp only [po_loI, po_hiI, ps_loI, ps_hiI, poth_loI, poth_hiI, U_lo, U_hi, c_lo, c_hi, off_rad] at hl1 hr1 ha1
    push_cast at hl1 hr1 ha1
    refine ⟨by push_cast; rw [sub_div]; linarith [(abs_le.mp he1).1, (abs_le.mp he2).2, show (2 : ℝ) / ratchetScaleR = 1 / ratchetScaleR + 1 / ratchetScaleR by ring],
            by push_cast; rw [add_div]; linarith [(abs_le.mp he1).2, (abs_le.mp he2).1, show (2 : ℝ) / ratchetScaleR = 1 / ratchetScaleR + 1 / ratchetScaleR by ring], ?_⟩
    push_cast; rw [add_div]; rw [abs_le]
    exact ⟨by linarith [(abs_le.mp ha1).1, (abs_le.mp he2).1, (abs_le.mp he3).2, show (2 : ℝ) / ratchetScaleR = 1 / ratchetScaleR + 1 / ratchetScaleR by ring],
           by linarith [(abs_le.mp ha1).2, (abs_le.mp he2).2, (abs_le.mp he3).1, show (2 : ℝ) / ratchetScaleR = 1 / ratchetScaleR + 1 / ratchetScaleR by ring]⟩

/-! ## Section 3: Observable Readout & One-Step Soundness -/

lemma ratchetObsOkAt_sound {P : SharedTwoStageParams} {scale ε_B δ_no : ℝ} {cfg : RatchetIntConfig}
    (hM : SharedRatchetConfigMatch P scale ε_B δ_no cfg)
    (hcfg : decide (1 ≤ cfg.k_half ∧ 0 < cfg.alpha_num ∧ 0 < cfg.alpha_den ∧ cfg.alpha_num ≤ cfg.alpha_den ∧
      0 < cfg.A0_b ∧ 0 < cfg.B0_b ∧ cfg.B0_b ≤ cfg.A0_b ∧ 0 < cfg.cleanLoI ∧ cfg.T0 ≤ cfg.N_tot) = true)
    {ω : Fin cfg.N_tot → (Fin P.m_b → Fin P.n)} (hω : ω ∈ sharedGoodBatches P cfg.N_tot ε_B δ_no)
    {t : ℕ} (ht : t ≤ cfg.N_tot) {st : RatchetIntState}
    (hst : RatchetStateHolds P scale (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht) st)
    (hobs : ratchetObsOkAt cfg t st = true) :
    let θ := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht
    P.noisyMaxMargin θ < 0 ∧
    (t = cfg.T0 → 1 ≤ P.cleanCoarseMargin θ ∧ P.cleanFineMargin θ < 1) ∧
    (cfg.T0 ≤ t → 1 ≤ P.cleanCoarseMargin θ) ∧
    (t = cfg.N_tot → 1 ≤ P.cleanFineMargin θ) := by
  obtain ⟨hσ_pos, hα0, hα1, hA0, hB0, hBA, _, _, _⟩ := ratchetCfg_basic_pos hM hcfg
  have hS := ratchetScaleR_pos; have hsc := hM.hscale_pos; have hSs : 0 < ratchetScaleR * scale := mul_pos hS hsc
  obtain ⟨hUC, _, hclean⟩ := ratchetBox_unit_and_logit_bounds hM hcfg hω ht hst
  have ho := of_decide_eq_true hobs
  let θ := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht
  have hcoarse_ge : ratchetScaleI ≤ (ratchetMarginsI cfg st).2.2.2.2.1 → 1 ≤ P.cleanCoarseMargin θ := fun hge => by
    refine Finset.le_inf' _ _ fun i hi => Finset.le_inf' _ _ fun k hk => ?_
    have hcl : i.val < P.n_clean := (Finset.mem_filter.mp hi).2
    have h1 : (1 : ℝ) ≤ (((ratchetMarginsI cfg st).2.2.2.2.1 : ℤ) : ℝ) / ratchetScaleR :=
      (one_le_div hS).mpr (by rw [← ratchetScaleI_cast]; exact_mod_cast hge)
    exact h1.trans ((hclean i hcl).1 k (Finset.mem_filter.mp hk).2).1
  refine ⟨?_, fun ht0 => ⟨hcoarse_ge (ho.2.2.1 ht0).1, ?_⟩, fun hge => hcoarse_ge (ho.2.2.2.1 hge), fun htN => ?_⟩
  · have hsp := hM.hsp_nn; have hη := hM.hη_pos; have hr0 := hM.hr0; have hq : (0 : ℝ) < (P.q_rep : ℝ) := Nat.cast_pos.mpr (by have := P.hq_rep; omega)
    refine (Finset.sup'_lt_iff P.noisyIndices_nonempty).mpr fun i hi => ?_
    have hncl : P.n_clean ≤ i.val := (Finset.mem_filter.mp hi).2
    have henv := shared_tight_two_scale_envelope P hσ_pos.le hsp hA0.le hB0.le hα0.le hα1 hM.hε0 hM.hε1 hr0 hM.hr1 hη cfg.N_tot hM.hη_bd ω hω t ht
    have hW1_err : ∀ c : Fin P.C, |vanillaLogits P.modelConfig θ (P.datasetX i) c - sharedInitW1Logits P θ (P.datasetX i) c| ≤ 1 / ratchetScaleR := fun c =>
      (shared_logits_sub_initW1_abs_le P θ hα0.le hα1 hM.hε0 hM.hε1 hr0 hM.hr1
        (by dsimp [ratchetWTight, ratchetW0, ratchetA0]; positivity) (by dsimp [ratchetATight, ratchetWTight, ratchetW0, ratchetA0]; positivity) henv.1 henv.2.1 i c).trans ((le_div_iff₀' hS).mpr hM.herr_W1)
    let c_lo := (ratchetMarginsI cfg st).2.1
    have hpno : ∀ j : Fin P.m, P.isPlusUnit j = P.isPlusSample i → (((c_lo - cfg.err_no_I : ℤ) : ℝ)) / (ratchetScaleR * scale) ≤
        relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) := fun j hsame => by
      have hp := (shared_pre_decomp P hσ_pos hsp hA0.le hB0.le hα0.le hα1 hM.hε0 hM.hε1 hr0 hM.hr1 cfg.N_tot hη hM.hη_bd ω hω t ht j i hsame).2 hncl
      have hstep_nn : 0 ≤ ratchetStepIdNoisy P cfg.N_tot δ_no := by
        have hno_nn : 0 ≤ ratchetNoisyFracHi P δ_no := hM.hδ_no
        dsimp [ratchetStepIdNoisy, ratchetAEff, ratchetATight, ratchetWTight, ratchetW0, ratchetA0]; positivity
      have herr : |ratchetScaleR * (scale * (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j - sharedWCoarse P θ j))| ≤ (cfg.err_no_I : ℝ) := by
        rw [abs_mul, abs_mul, abs_of_pos hS, abs_of_pos hsc]
        have h1 : P.ε_span * P.r_id + (t : ℝ) * ratchetStepIdNoisy P cfg.N_tot δ_no * P.r_id ≤
            P.ε_span * P.r_id + (cfg.N_tot : ℝ) * ratchetStepIdNoisy P cfg.N_tot δ_no * P.r_id := by
          nlinarith [mul_le_mul_of_nonneg_right (by exact_mod_cast ht : (t : ℝ) ≤ (cfg.N_tot : ℝ)) (mul_nonneg hstep_nn hr0)]
        exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hp.trans h1) hsc.le) hS.le).trans hM.herr_no
      rw [mul_sub, mul_sub] at herr
      have hCl : (c_lo : ℝ) ≤ ratchetScaleR * (scale * sharedWCoarse P θ j) := (hUC j).2.2.1
      dsimp [relu]; rw [div_le_iff₀ hSs]; refine le_trans ?_ (mul_le_mul_of_nonneg_right (le_max_left _ _) hSs.le)
      rw [show sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j * (ratchetScaleR * scale) =
        ratchetScaleR * (scale * sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) by ring]
      push_cast; linarith [(abs_le.mp herr).1]
    obtain ⟨k_true, hne, hgap0⟩ := shared_noisy_initW1_logit_gap P θ hA0.le hB0.le hBA hncl
      (fun j hcr => max_eq_right (shared_cross_gate_exclusion_all_steps P hσ_pos hM.hsp_nn hα0.le hM.hε0 hM.hr0 hM.hcross_gap cfg.N_tot ω t ht j i hcr).2.le) hpno
    have hk_eq : (P.k_sib : ℝ) = (cfg.kSibI : ℝ) := by dsimp [SharedTwoStageParams.k_sib, RatchetIntConfig.kSibI]; rw [hM.hk_half]; push_cast; ring
    have hgap1 : sharedInitW1Logits P θ (P.datasetX i) (P.datasetY i) - sharedInitW1Logits P θ (P.datasetX i) k_true ≤
        -((((cfg.kSibI * (2 * cfg.A0_b - cfg.B0_b) * (c_lo - cfg.err_no_I) : ℤ) : ℝ)) / ratchetScaleR) := by
      refine hgap0.trans_eq ?_; rw [hk_eq, hM.hA0, hM.hB0]; push_cast; field_simp [hS.ne', hsc.ne']
    have he1 := hW1_err (P.datasetY i); have he2 := hW1_err k_true
    have hlt2 : (2 : ℝ) < ((cfg.kSibI * (2 * cfg.A0_b - cfg.B0_b) * (c_lo - cfg.err_no_I) : ℤ) : ℝ) := by exact_mod_cast ho.2.1
    refine (Finset.inf'_le _ (Finset.mem_erase.mpr ⟨hne, Finset.mem_univ k_true⟩)).trans_lt ?_
    have hlt_div : (2 : ℝ) / ratchetScaleR < (((cfg.kSibI * (2 * cfg.A0_b - cfg.B0_b) * (c_lo - cfg.err_no_I) : ℤ) : ℝ)) / ratchetScaleR :=
      div_lt_div_of_pos_right hlt2 hS
    linarith [(abs_le.mp he1).2, (abs_le.mp he2).1, show (2 : ℝ) / ratchetScaleR = 1 / ratchetScaleR + 1 / ratchetScaleR by ring]
  · let i0 : Fin P.n := ⟨0, P.hn_pos⟩
    have hi0_cl : i0.val < P.n_clean := by have := P.hk_half; have := P.hq_clean; dsimp [SharedTwoStageParams.n_clean, SharedTwoStageParams.C, i0]; nlinarith
    have hm1 : P.cleanFineMargin θ ≤ P.sampleFineMargin θ i0 := Finset.inf'_le _ (Finset.mem_filter.mpr ⟨Finset.mem_univ i0, hi0_cl⟩)
    have hm2 : P.sampleFineMargin θ i0 ≤ vanillaLogits P.modelConfig θ (P.datasetX i0) (P.datasetY i0) -
        vanillaLogits P.modelConfig θ (P.datasetX i0) (P.siblingPartner (P.datasetY i0)) :=
      Finset.inf'_le _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _, propext (P.siblingPartner_superclass _), P.siblingPartner_ne _⟩)
    have hhi := (hclean i0 hi0_cl).2.1.2
    have hlt1 : (((ratchetMarginsI cfg st).2.2.2.2.2.2.2.1 : ℤ) : ℝ) / ratchetScaleR < 1 :=
      (div_lt_one hS).mpr (by rw [← ratchetScaleI_cast]; exact_mod_cast (ho.2.2.1 ht0).2)
    dsimp only [ratchetMarginsI] at hlt1; linarith
  · have hfine := ho.2.2.2.2 htN
    refine Finset.le_inf' _ _ fun i hi => Finset.le_inf' _ _ fun k hk => ?_
    have hcl : i.val < P.n_clean := (Finset.mem_filter.mp hi).2
    obtain ⟨_, hksup, hkne⟩ := Finset.mem_filter.mp hk
    by_cases hksib : k = P.siblingPartner (P.datasetY i)
    · rw [hksib]
      have h1 : (1 : ℝ) ≤ (((ratchetMarginsI cfg st).2.2.2.2.2.2.1 : ℤ) : ℝ) / ratchetScaleR :=
        (one_le_div hS).mpr (by rw [← ratchetScaleI_cast]; exact_mod_cast hfine.trans (min_le_left _ _))
      exact h1.trans (hclean i hcl).2.1.1
    · have h1 : (1 : ℝ) ≤ (((ratchetMarginsI cfg st).2.2.2.2.2.2.2.2 : ℤ) : ℝ) / ratchetScaleR :=
        (one_le_div hS).mpr (by rw [← ratchetScaleI_cast]; exact_mod_cast hfine.trans (min_le_right _ _))
      exact h1.trans ((hclean i hcl).2.2 k hksup hkne hksib).1

end
end
end Paper.CoherentFitting
