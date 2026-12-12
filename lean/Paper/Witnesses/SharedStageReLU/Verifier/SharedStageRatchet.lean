module

public import Paper.Witnesses.SharedStageReLU.Verifier.SharedStageSampleDrift
import Mathlib.Tactic

/-!
# Paper.Witnesses.SharedStageReLU.Verifier.SharedStageRatchet — Single-Trajectory Stage Ratchet & Non-Memorization Theorem

Proves one-step preservation `ratchetStepI_sound` of `RatchetStateHolds` under `ratchetStepI`
and concludes the single-trajectory probabilistic Stage Ratchet & Non-Memorization theorem
`shared_two_stage_ratchet_trajectory_prob` on `prefixStochTraj (vanillaStochStep P.setting) P.initParams ω`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla Paper.Ch5
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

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

private lemma scalePow_div_le (cfg : RatchetIntConfig) {k a : ℤ} {rhs : ℝ} (hk : (0 : ℝ) < (k : ℝ)) (h : (a : ℝ) ≤ rhs) :
    (a : ℝ) / ((k * cfg.etaPowI : ℤ) : ℝ) ≤ rhs / ((k : ℝ) * ((2 : ℝ) ^ cfg.eta_sh)) := by
  dsimp [RatchetIntConfig.etaPowI]; rw [Int.cast_mul, Int.cast_pow, Int.cast_ofNat]
  exact div_le_div_of_nonneg_right h (mul_pos hk (pow_pos (by norm_num : (0 : ℝ) < 2) cfg.eta_sh)).le

private lemma scalePow_le_div (cfg : RatchetIntConfig) {k a : ℤ} {lhs : ℝ} (hk : (0 : ℝ) < (k : ℝ)) (h : lhs ≤ (a : ℝ)) :
    lhs / ((k : ℝ) * ((2 : ℝ) ^ cfg.eta_sh)) ≤ (a : ℝ) / ((k * cfg.etaPowI : ℤ) : ℝ) := by
  dsimp [RatchetIntConfig.etaPowI]; rw [Int.cast_mul, Int.cast_pow, Int.cast_ofNat]
  exact div_le_div_of_nonneg_right h (mul_pos hk (pow_pos (by norm_num : (0 : ℝ) < 2) cfg.eta_sh)).le

lemma ratchetStepI_sound {P : SharedTwoStageParams} {scale ε_B δ_no : ℝ} {cfg : RatchetIntConfig}
    (hM : SharedRatchetConfigMatch P scale ε_B δ_no cfg)
    (hcfg : decide (1 ≤ cfg.k_half ∧ 0 < cfg.alpha_num ∧ 0 < cfg.alpha_den ∧ cfg.alpha_num ≤ cfg.alpha_den ∧
      0 < cfg.A0_b ∧ 0 < cfg.B0_b ∧ cfg.B0_b ≤ cfg.A0_b ∧ 0 < cfg.cleanLoI ∧ cfg.T0 ≤ cfg.N_tot) = true)
    {ω : Fin cfg.N_tot → (Fin P.m_b → Fin P.n)} (hω : ω ∈ sharedGoodBatches P cfg.N_tot ε_B δ_no)
    {t : ℕ} (ht : t < cfg.N_tot) {st : RatchetIntState}
    (hst : RatchetStateHolds P scale (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht.le) st)
    (hgates : ratchetStepGatesOk cfg st = true) :
    RatchetStateHolds P scale (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω (t + 1) (Nat.succ_le_of_lt ht))
      (ratchetStepI cfg st) := by
  obtain ⟨hσ_pos, hα0, hα1, hA0, hB0, _, hkp, _, hkd⟩ := ratchetCfg_basic_pos hM hcfg
  have hc := of_decide_eq_true hcfg; have hg := of_decide_eq_true hgates; have hS := ratchetScaleR_pos; have hsc := hM.hscale_pos
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := Nat.cast_pos.mpr (by have := P.hq_rep; omega)
  let θ := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht.le
  let B := ω ⟨t, ht⟩
  obtain ⟨_, hpre_box, _⟩ := ratchetBox_unit_and_logit_bounds hM hcfg hω ht.le hst
  have hda_sample := ratchetStep_sampleDa_bounds hM hcfg hω ht hst hgates
  dsimp only at hda_sample
  rcases h_daB : ratchetDaBoundsI cfg st with ⟨da_own_lo, da_own_hi, da_sib_lo, da_sib_hi, da_oth_lo, da_oth_hi⟩
  rw [h_daB] at hda_sample
  dsimp only at hda_sample
  let daSc : Fin P.n → Fin P.m → ℝ := fun i j => ((P.q_rep : ℝ) / scale) * sharedNegDa P θ i j
  have hη_da : ∀ i j, scale * P.η * sharedNegDa P θ i j = ((2 : ℝ) ^ cfg.eta_sh)⁻¹ * daSc i j := fun i j => by
    dsimp [daSc]; rw [← mul_assoc]; congr 1
    calc scale * P.η = (P.η * scale ^ 2) / scale := by rw [pow_two]; field_simp [hsc.ne']
      _ = ((2 : ℝ) ^ cfg.eta_sh)⁻¹ * ((P.q_rep : ℝ) / scale) := by
          rw [hM.hη_scale, zpow_neg, zpow_natCast, mul_div_assoc]
  let mT := ratchetMarginsI cfg st
  let slotsOf := ratchetBatchClassSlots P B
  let cl_lo := cfg.cleanLoI; let cl_hi := cfg.cleanHiI
  let c_own_lo := min (fdivI (da_own_lo * cl_lo) ratchetScaleI) (fdivI (da_own_lo * cl_hi) ratchetScaleI); let c_own_hi := max (cdivI (da_own_hi * cl_lo) ratchetScaleI) (cdivI (da_own_hi * cl_hi) ratchetScaleI)
  let c_sib_lo := min (fdivI (da_sib_lo * cl_lo) ratchetScaleI) (fdivI (da_sib_lo * cl_hi) ratchetScaleI); let c_sib_hi := max (cdivI (da_sib_hi * cl_lo) ratchetScaleI) (cdivI (da_sib_hi * cl_hi) ratchetScaleI)
  let c_oth_lo := min (fdivI (da_oth_lo * cl_lo) ratchetScaleI) (fdivI (da_oth_lo * cl_hi) ratchetScaleI); let c_oth_hi := max (cdivI (da_oth_hi * cl_lo) ratchetScaleI) (cdivI (da_oth_hi * cl_hi) ratchetScaleI)
  have hstep_eq := ratchetStepI_eq_of_daBounds cfg st h_daB
  have hθ_succ : prefixStochTraj (vanillaStochStep P.setting) P.initParams ω (t + 1) (Nat.succ_le_of_lt ht) = vanillaCESGDStep P.setting B θ := rfl
  rw [hθ_succ]
  refine ⟨fun j => ?_, fun j v hv_sup hvu hvsu => ?_⟩
  · let u := P.unitClass j; let pre := sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ
    obtain ⟨hZl, hZh, hVl, hVh⟩ := hst.1 j
    obtain ⟨hZ_step, hV_step⟩ := shared_ZV_step_eq P hσ_pos hM.hsp_nn hα0.le hM.hε0 hM.hr0 hM.hcross_gap cfg.N_tot ω t ht j
    have hown_gate : ∀ s ∈ slotsOf u, 0 < pre (P.datasetX (B s)) j := fun s hs => by
      obtain ⟨hcl, hy⟩ := (Finset.mem_filter.mp hs).2
      have hsame : P.isPlusUnit j = P.isPlusSample (B s) := by simp [SharedTwoStageParams.isPlusUnit, u, ← hy, SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
      have h1 := (hpre_box (B s) j hcl hsame).1 hy
      have hpos : (0 : ℝ) < (mT.1 - 1 : ℝ) := by exact_mod_cast hg.1
      dsimp only [mT, ratchetMarginsI] at hpos; nlinarith
    have hoth_gate : ∀ (y : Fin P.C), (y.val < P.k_sib) = (u.val < P.k_sib) → y ≠ u → y ≠ P.siblingPartner u →
        ∀ s ∈ slotsOf y, 0 < pre (P.datasetX (B s)) j := fun y hys h1 h2 s hs => by
      obtain ⟨hcl, hy⟩ := (Finset.mem_filter.mp hs).2
      have hsame : P.isPlusUnit j = P.isPlusSample (B s) := by
        have h' : decide ((P.datasetY (B s)).val < P.k_sib) = P.isPlusSample (B s) := by simp [SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
        rw [← h', hy, SharedTwoStageParams.isPlusUnit]; exact decide_eq_decide.mpr (iff_of_eq hys.symm)
      have hb := (hpre_box (B s) j hcl hsame).2.2 (fun h0 => h1 (hy.symm.trans h0)) (fun h0 => h2 (hy.symm.trans h0))
      have hpos : (0 : ℝ) < (mT.2.1 - mT.2.2.1 - 1 : ℝ) := by exact_mod_cast hg.2.1
      dsimp only [mT, ratchetMarginsI] at hpos; nlinarith
    have hown_avg := (ratchetSlotAvg_bounds hM hc.2.2.2.2.2.2.2.1 hω ht u (fun s => daSc (B s) j) fun s hs => by
      obtain ⟨hcl, hy⟩ := (Finset.mem_filter.mp hs).2
      have hsame : P.isPlusUnit j = P.isPlusSample (B s) := by
        dsimp only [B]; simp [SharedTwoStageParams.isPlusUnit, u, ← hy, SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
      exact (hda_sample (B s) j hcl hsame).1 hy).2.2
    let S_same := Finset.univ.filter fun y : Fin P.C => decide (y.val < P.k_sib) = P.isPlusUnit j
    let S_oth := (S_same.erase u).erase (P.siblingPartner u)
    have hu_mem : u ∈ S_same := Finset.mem_filter.mpr ⟨Finset.mem_univ u, rfl⟩
    have hsu_mem : P.siblingPartner u ∈ S_same.erase u := Finset.mem_erase.mpr ⟨P.siblingPartner_ne u, Finset.mem_filter.mpr ⟨Finset.mem_univ _, decide_eq_decide.mpr (P.siblingPartner_superclass u)⟩⟩
    have hcard_oth : S_oth.card = P.k_sib - 2 := by
      rw [Finset.card_erase_of_mem hsu_mem, Finset.card_erase_of_mem hu_mem]; exact congrArg (· - 2) (sameSup_card P (P.isPlusUnit j))
    have hk2_cast : ((P.k_sib - 2 : ℕ) : ℝ) = ((cfg.kSibI - 2 : ℤ) : ℝ) := by
      have hk1 := P.hk_half; dsimp [SharedTwoStageParams.k_sib, RatchetIntConfig.kSibI]; rw [hM.hk_half] at hk1 ⊢; rw [Nat.cast_sub (by omega)]; push_cast; ring
    have hoth_sum : ((cfg.kSibI : ℝ) - 2) * (c_oth_lo : ℝ) ≤ ratchetScaleR * (∑ y ∈ S_oth, (P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j) ∧
        ratchetScaleR * (∑ y ∈ S_oth, (P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j) ≤ ((cfg.kSibI : ℝ) - 2) * (c_oth_hi : ℝ) := by
      have hpt : ∀ y ∈ S_oth, (c_oth_lo : ℝ) ≤ ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j) ∧
          ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j) ≤ (c_oth_hi : ℝ) := fun y hy => by
        have hy1 := (Finset.mem_erase.mp hy).1; have hy2 := (Finset.mem_erase.mp (Finset.mem_erase.mp hy).2).1
        exact (ratchetSlotAvg_bounds hM hc.2.2.2.2.2.2.2.1 hω ht y (fun s => daSc (B s) j) fun s hs => by
          obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2
          have hsame : P.isPlusUnit j = P.isPlusSample (B s) := by
            dsimp only [B]
            have h' : decide ((P.datasetY (ω ⟨t, ht⟩ s)).val < P.k_sib) = P.isPlusSample (ω ⟨t, ht⟩ s) := by
              simp [SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
            rw [← h', hys]; exact (Finset.mem_filter.mp (Finset.mem_erase.mp (Finset.mem_erase.mp hy).2).2).2.symm
          exact (hda_sample (B s) j hcl hsame).2.2 (fun h0 => hy2 (hys.symm.trans h0)) (fun h0 => hy1 (hys.symm.trans h0))).2.2
      rw [Finset.mul_sum]; constructor
      · refine (le_of_eq ?_).trans (Finset.sum_le_sum fun y hy => (hpt y hy).1)
        rw [Finset.sum_const, hcard_oth, nsmul_eq_mul, hk2_cast]; push_cast; ring
      · refine (Finset.sum_le_sum fun y hy => (hpt y hy).2).trans_eq ?_
        rw [Finset.sum_const, hcard_oth, nsmul_eq_mul, hk2_cast]; push_cast; ring
    have hsplit_clean : ∀ g : Fin P.m_b → ℝ, ∑ s : Fin P.m_b, g s =
        (∑ y : Fin P.C, ∑ s ∈ slotsOf y, g s) + ∑ s ∈ Finset.univ.filter (fun s : Fin P.m_b => ¬ ((B s).val < P.n_clean)), g s := fun g => by
      rw [← Finset.sum_filter_add_sum_filter_not Finset.univ (fun s : Fin P.m_b => (B s).val < P.n_clean) g]
      congr 1; rw [← Finset.sum_fiberwise_of_maps_to (g := fun s : Fin P.m_b => P.datasetY (B s)) (fun _ _ => Finset.mem_univ _)]
      exact Finset.sum_congr rfl fun y _ => by congr 1; ext s; simp [slotsOf, ratchetBatchClassSlots]
    have hSsame_split : ∀ F : Fin P.C → ℝ, (∀ y : Fin P.C, y ∉ S_same → F y = 0) →
        ∑ y : Fin P.C, F y = F u + F (P.siblingPartner u) + ∑ y ∈ S_oth, F y := fun F hF0 => by
      rw [(Finset.sum_subset (Finset.subset_univ _) fun y _ hy => hF0 y hy).symm,
        ← Finset.add_sum_erase S_same F hu_mem, ← Finset.add_sum_erase (S_same.erase u) F hsu_mem, add_assoc]
    have hSsame_zero : ∀ y ∉ S_same, ∀ s ∈ slotsOf y, P.isPlusSample (B s) ≠ P.isPlusUnit j ∧ y ≠ u ∧ y ≠ P.siblingPartner u := fun y hy s hs => by
      obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2
      refine ⟨fun h => hy (Finset.mem_filter.mpr ⟨Finset.mem_univ y, ?_⟩),
        fun h => hy (by rw [h]; exact Finset.mem_filter.mpr ⟨Finset.mem_univ u, rfl⟩),
        fun h => hy (by rw [h]; exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, decide_eq_decide.mpr (P.siblingPartner_superclass u)⟩)⟩
      have h' : decide (y.val < P.k_sib) = P.isPlusSample (B s) := by simp [← hys, SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
      exact h'.trans h
    have hsib_isPlus : ∀ s ∈ slotsOf (P.siblingPartner u), P.isPlusUnit j = P.isPlusSample (B s) := fun s hs => by
      obtain ⟨hcl, hy⟩ := (Finset.mem_filter.mp hs).2
      have h' : decide ((P.datasetY (B s)).val < P.k_sib) = P.isPlusSample (B s) := by simp [SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
      rw [← h', hy, SharedTwoStageParams.isPlusUnit]; exact (decide_eq_decide.mpr (P.siblingPartner_superclass u)).symm
    have had_pos : (0 : ℝ) < (cfg.alpha_den : ℝ) := by exact_mod_cast hc.2.2.1
    have had2 : (cfg.alpha_den : ℝ) ^ 2 ≠ 0 := pow_ne_zero 2 had_pos.ne'
    have hkpR : (0 : ℝ) < (cfg.kpNum : ℝ) := by exact_mod_cast hkp
    have hkdR : (0 : ℝ) < (cfg.kDen : ℝ) := by exact_mod_cast hkd
    have h2p : (2 + P.α ^ 2) * (cfg.alpha_den : ℝ) ^ 2 = (cfg.kpNum : ℝ) := by
      rw [hM.hα, div_pow]; dsimp [RatchetIntConfig.kpNum]; push_cast; rw [add_mul, div_mul_cancel₀ _ had2]
    have hkz_eq : P.α ^ 2 / (2 + P.α ^ 2) = ((cfg.alpha_num ^ 2 : ℤ) : ℝ) / (cfg.kpNum : ℝ) := by
      rw [div_eq_div_iff (by positivity : (2 + P.α ^ 2 : ℝ) ≠ 0) hkpR.ne', ← h2p, hM.hα, div_pow]; push_cast
      rw [show ((cfg.alpha_num : ℝ) ^ 2 / (cfg.alpha_den : ℝ) ^ 2) * ((2 + (cfg.alpha_num : ℝ) ^ 2 / (cfg.alpha_den : ℝ) ^ 2) * (cfg.alpha_den : ℝ) ^ 2) = (((cfg.alpha_num : ℝ) ^ 2 / (cfg.alpha_den : ℝ) ^ 2) * (cfg.alpha_den : ℝ) ^ 2) * (2 + (cfg.alpha_num : ℝ) ^ 2 / (cfg.alpha_den : ℝ) ^ 2) by ring, div_mul_cancel₀ _ had2]
    have hZ_clean_eq : ratchetScaleR * (scale * (sharedZ P (vanillaCESGDStep P.setting B θ) j - sharedZ P θ j)) =
        ((2 * (cfg.alpha_num : ℝ) ^ 2 * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf u, daSc (B s) j)) +
          (cfg.alpha_num : ℝ) ^ 2 * (ratchetScaleR * (∑ y ∈ S_oth, (P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j))) / ((cfg.kpNum : ℝ) * ((2 : ℝ) ^ cfg.eta_sh))) +
        ratchetScaleR * (scale * P.η * (P.m_b : ℝ)⁻¹ * ∑ s ∈ Finset.univ.filter (fun s : Fin P.m_b => ¬ ((B s).val < P.n_clean)),
          (P.α ^ 2 / (2 + P.α ^ 2)) * (if P.isPlusSample (B s) = P.isPlusUnit j ∧ 0 < pre (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0)) := by
      rw [hZ_step, hsplit_clean]; simp only [mul_add, Finset.mul_sum]
      congr 1
      · rw [hSsame_split _ fun y hy => Finset.sum_eq_zero fun s hs => by
          obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2; obtain ⟨hnp, hne_u, hne_su⟩ := hSsame_zero y hy s hs
          dsimp only [B, u] at hcl hys hne_u hne_su hnp; simp [hcl, hys, hne_u, hne_su, hnp]]
        rw [Finset.sum_eq_zero (s := slotsOf (P.siblingPartner u)) fun s hs => by
            obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2; dsimp only [B, u] at hcl hys
            simp [hcl, hys, P.siblingPartner_ne (P.unitClass j)], add_zero, add_div]
        congr 1
        · rw [Finset.sum_div]; refine Finset.sum_congr rfl fun s hs => ?_
          obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2
          rw [ite_eq_left hcl, ite_eq_left hys, ite_eq_left (hown_gate s hs)]; have h1 := hη_da (B s) j
          rw [show ratchetScaleR * (scale * (P.η * (P.m_b : ℝ)⁻¹ * ((2 * P.α ^ 2 / (2 + P.α ^ 2)) * sharedNegDa P θ (B s) j))) =
            ratchetScaleR * (P.m_b : ℝ)⁻¹ * (2 * (P.α ^ 2 / (2 + P.α ^ 2))) * (scale * P.η * sharedNegDa P θ (B s) j) by ring,
            h1, hkz_eq]; push_cast; simp only [div_eq_mul_inv, mul_inv]; ring
        · rw [Finset.sum_div]; refine Finset.sum_congr rfl fun y hy => ?_
          have hy1 := (Finset.mem_erase.mp hy).1; have hy2 := (Finset.mem_erase.mp (Finset.mem_erase.mp hy).2).1
          have hys_sup : (y.val < P.k_sib) = (u.val < P.k_sib) := propext (decide_eq_decide.mp (Finset.mem_filter.mp (Finset.mem_erase.mp (Finset.mem_erase.mp hy).2).2).2)
          rw [Finset.sum_div]; refine Finset.sum_congr rfl fun s hs => ?_
          obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2
          have hps : P.isPlusSample (B s) = P.isPlusUnit j := by
            have h' : decide ((P.datasetY (B s)).val < P.k_sib) = P.isPlusSample (B s) := by simp [SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
            rw [← h', hys]; exact (Finset.mem_filter.mp (Finset.mem_erase.mp (Finset.mem_erase.mp hy).2).2).2
          rw [ite_eq_left hcl, ite_eq_right (fun h0 => hy2 (hys.symm.trans h0)), ite_eq_right (fun h0 => hy1 (hys.symm.trans h0)), ite_eq_left hps, ite_eq_left (hoth_gate y hys_sup hy2 hy1 s hs)]
          have h1 := hη_da (B s) j
          rw [show ratchetScaleR * (scale * (P.η * (P.m_b : ℝ)⁻¹ * ((P.α ^ 2 / (2 + P.α ^ 2)) * sharedNegDa P θ (B s) j))) =
            ratchetScaleR * (P.m_b : ℝ)⁻¹ * (P.α ^ 2 / (2 + P.α ^ 2)) * (scale * P.η * sharedNegDa P θ (B s) j) by ring,
            h1, hkz_eq]; push_cast; simp only [div_eq_mul_inv, mul_inv]; ring
      · refine Finset.sum_congr rfl fun s hs => ?_
        have hncl := (Finset.mem_filter.mp hs).2; dsimp only [B] at hncl; rw [ite_eq_right hncl]; ring
    have hZ_no := ratchetNoisyBatch_abs_le hM hcfg hω ht j (P.α ^ 2 / (2 + P.α ^ 2)) (by positivity) (by rw [div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith)
    have ha_nn : (0 : ℝ) ≤ (cfg.alpha_num : ℝ) ^ 2 := sq_nonneg _
    have hZ_lin : ratchetScaleR * (scale * sharedZ P (vanillaCESGDStep P.setting B θ) j) =
        ratchetScaleR * (scale * sharedZ P θ j) + ratchetScaleR * (scale * (sharedZ P (vanillaCESGDStep P.setting B θ) j - sharedZ P θ j)) := by ring
    have hZ_lo' : ((ratchetStepI cfg st).Z_lo : ℝ) ≤ ratchetScaleR * (scale * sharedZ P (vanillaCESGDStep P.setting B θ) j) := by
      have hf := fdivI_le_div (a := 2 * cfg.alpha_num ^ 2 * c_own_lo + (cfg.kSibI - 2) * cfg.alpha_num ^ 2 * c_oth_lo) (mul_pos hkp cfg.etaPowI_pos)
      have hnum := scalePow_div_le cfg hkpR (a := 2 * cfg.alpha_num ^ 2 * c_own_lo + (cfg.kSibI - 2) * cfg.alpha_num ^ 2 * c_oth_lo)
        (rhs := 2 * (cfg.alpha_num : ℝ) ^ 2 * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf u, daSc (B s) j)) +
          (cfg.alpha_num : ℝ) ^ 2 * (ratchetScaleR * (∑ y ∈ S_oth, (P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j))) (by
        push_cast; rw [show 2 * (cfg.alpha_num : ℝ) ^ 2 * (c_own_lo : ℝ) + ((cfg.kSibI : ℝ) - 2) * (cfg.alpha_num : ℝ) ^ 2 * (c_oth_lo : ℝ) =
          2 * (cfg.alpha_num : ℝ) ^ 2 * (c_own_lo : ℝ) + (cfg.alpha_num : ℝ) ^ 2 * (((cfg.kSibI : ℝ) - 2) * (c_oth_lo : ℝ)) by ring]
        exact add_le_add (mul_le_mul_of_nonneg_left hown_avg.1 (mul_nonneg zero_le_two ha_nn)) (mul_le_mul_of_nonneg_left hoth_sum.1 ha_nn))
      rw [hstep_eq]; dsimp only; rw [Int.cast_sub, Int.cast_add, sub_eq_add_neg, add_assoc, hZ_lin, hZ_clean_eq]
      exact add_le_add hZl (add_le_add (hf.trans hnum) (abs_le.mp hZ_no).1)
    have hZ_hi' : ratchetScaleR * (scale * sharedZ P (vanillaCESGDStep P.setting B θ) j) ≤ ((ratchetStepI cfg st).Z_hi : ℝ) := by
      have hc_d := div_le_cdivI (a := 2 * cfg.alpha_num ^ 2 * c_own_hi + (cfg.kSibI - 2) * cfg.alpha_num ^ 2 * c_oth_hi) (mul_pos hkp cfg.etaPowI_pos)
      have hnum := scalePow_le_div cfg hkpR (a := 2 * cfg.alpha_num ^ 2 * c_own_hi + (cfg.kSibI - 2) * cfg.alpha_num ^ 2 * c_oth_hi)
        (lhs := 2 * (cfg.alpha_num : ℝ) ^ 2 * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf u, daSc (B s) j)) +
          (cfg.alpha_num : ℝ) ^ 2 * (ratchetScaleR * (∑ y ∈ S_oth, (P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j))) (by
        push_cast; rw [show 2 * (cfg.alpha_num : ℝ) ^ 2 * (c_own_hi : ℝ) + ((cfg.kSibI : ℝ) - 2) * (cfg.alpha_num : ℝ) ^ 2 * (c_oth_hi : ℝ) =
          2 * (cfg.alpha_num : ℝ) ^ 2 * (c_own_hi : ℝ) + (cfg.alpha_num : ℝ) ^ 2 * (((cfg.kSibI : ℝ) - 2) * (c_oth_hi : ℝ)) by ring]
        exact add_le_add (mul_le_mul_of_nonneg_left hown_avg.2 (mul_nonneg zero_le_two ha_nn)) (mul_le_mul_of_nonneg_left hoth_sum.2 ha_nn))
      rw [hstep_eq]; dsimp only; rw [Int.cast_add, Int.cast_add, add_assoc, hZ_lin, hZ_clean_eq]
      exact add_le_add hZh (add_le_add (hnum.trans hc_d) (abs_le.mp hZ_no).2)
    have hkm_eq : (2 - P.α ^ 2) / 4 = (cfg.kmNum : ℝ) / (cfg.kDen : ℝ) := by
      rw [div_eq_div_iff (by norm_num) hkdR.ne', hM.hα, div_pow]; dsimp [RatchetIntConfig.kmNum, RatchetIntConfig.kDen]; push_cast
      rw [sub_mul, show ((cfg.alpha_num : ℝ) ^ 2 / (cfg.alpha_den : ℝ) ^ 2) * (4 * (cfg.alpha_den : ℝ) ^ 2) = (((cfg.alpha_num : ℝ) ^ 2 / (cfg.alpha_den : ℝ) ^ 2) * (cfg.alpha_den : ℝ) ^ 2) * 4 by ring, div_mul_cancel₀ _ had2]; ring
    have hkp_eq : (2 + P.α ^ 2) / 4 = (cfg.kpNum : ℝ) / (cfg.kDen : ℝ) := by rw [div_eq_div_iff (by norm_num) hkdR.ne', ← h2p]; dsimp [RatchetIntConfig.kDen]; push_cast; ring
    have hhalf_eq : (1 / 2 : ℝ) = (2 * (cfg.alpha_den : ℝ) ^ 2) / (cfg.kDen : ℝ) := by rw [div_eq_div_iff (by norm_num) hkdR.ne']; dsimp [RatchetIntConfig.kDen]; push_cast; ring
    let sibTerm : ℝ := ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf (P.siblingPartner u), if 0 < pre (P.datasetX (B s)) j then daSc (B s) j else 0)
    have hV_clean_eq : ratchetScaleR * (scale * (sharedV P (vanillaCESGDStep P.setting B θ) j - sharedV P θ j)) =
        (((cfg.kmNum : ℝ) * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf u, daSc (B s) j)) +
          (cfg.kpNum : ℝ) * sibTerm +
          (2 * (cfg.alpha_den : ℝ) ^ 2) * (ratchetScaleR * (∑ y ∈ S_oth, (P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j))) / ((cfg.kDen : ℝ) * ((2 : ℝ) ^ cfg.eta_sh))) +
        ratchetScaleR * (scale * P.η * (P.m_b : ℝ)⁻¹ * ∑ s ∈ Finset.univ.filter (fun s : Fin P.m_b => ¬ ((B s).val < P.n_clean)),
          (1 / 2 : ℝ) * (if P.isPlusSample (B s) = P.isPlusUnit j ∧ 0 < pre (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0)) := by
      rw [hV_step, hsplit_clean]; simp only [mul_add, Finset.mul_sum]; congr 1
      · rw [hSsame_split _ fun y hy => Finset.sum_eq_zero fun s hs => by
          obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2; obtain ⟨hnp, hne_u, hne_su⟩ := hSsame_zero y hy s hs
          dsimp only [B, u] at hcl hys hne_u hne_su hnp; simp [hcl, hys, hne_u, hne_su, hnp]]
        conv_rhs => rw [add_div, add_div]
        congr 1
        · congr 1
          · rw [Finset.sum_div]; refine Finset.sum_congr rfl fun s hs => ?_
            obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2
            rw [ite_eq_left hcl, ite_eq_left hys, ite_eq_left (hown_gate s hs)]; have h1 := hη_da (B s) j
            rw [show ratchetScaleR * (scale * (P.η * (P.m_b : ℝ)⁻¹ * (((2 - P.α ^ 2) / 4) * sharedNegDa P θ (B s) j))) =
              ratchetScaleR * (P.m_b : ℝ)⁻¹ * ((2 - P.α ^ 2) / 4) * (scale * P.η * sharedNegDa P θ (B s) j) by ring,
              h1, hkm_eq]; simp only [div_eq_mul_inv, mul_inv]; ring
          · dsimp [sibTerm]; rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, Finset.sum_div]; refine Finset.sum_congr rfl fun s hs => ?_
            obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2
            rw [ite_eq_left hcl, ite_eq_right (fun h0 => P.siblingPartner_ne u (hys.symm.trans h0)), ite_eq_left hys]
            by_cases ha : 0 < pre (P.datasetX (B s)) j
            · rw [ite_eq_left ha, ite_eq_left ha]; have h1 := hη_da (B s) j
              rw [show ratchetScaleR * (scale * (P.η * (P.m_b : ℝ)⁻¹ * (((2 + P.α ^ 2) / 4) * sharedNegDa P θ (B s) j))) =
                ratchetScaleR * (P.m_b : ℝ)⁻¹ * ((2 + P.α ^ 2) / 4) * (scale * P.η * sharedNegDa P θ (B s) j) by ring,
                h1, hkp_eq]; simp only [div_eq_mul_inv, mul_inv]; ring
            · rw [ite_eq_right ha, ite_eq_right ha]; ring
        · rw [Finset.sum_div]; refine Finset.sum_congr rfl fun y hy => ?_
          have hy1 := (Finset.mem_erase.mp hy).1; have hy2 := (Finset.mem_erase.mp (Finset.mem_erase.mp hy).2).1
          have hys_sup : (y.val < P.k_sib) = (u.val < P.k_sib) := propext (decide_eq_decide.mp (Finset.mem_filter.mp (Finset.mem_erase.mp (Finset.mem_erase.mp hy).2).2).2)
          rw [Finset.sum_div]; refine Finset.sum_congr rfl fun s hs => ?_
          obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2
          have hps : P.isPlusSample (B s) = P.isPlusUnit j := by
            have h' : decide ((P.datasetY (B s)).val < P.k_sib) = P.isPlusSample (B s) := by simp [SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
            rw [← h', hys]; exact (Finset.mem_filter.mp (Finset.mem_erase.mp (Finset.mem_erase.mp hy).2).2).2
          rw [ite_eq_left hcl, ite_eq_right (fun h0 => hy2 (hys.symm.trans h0)), ite_eq_right (fun h0 => hy1 (hys.symm.trans h0)), ite_eq_left hps, ite_eq_left (hoth_gate y hys_sup hy2 hy1 s hs)]
          have h1 := hη_da (B s) j
          rw [show ratchetScaleR * (scale * (P.η * (P.m_b : ℝ)⁻¹ * ((1 / 2 : ℝ) * sharedNegDa P θ (B s) j))) =
            ratchetScaleR * (P.m_b : ℝ)⁻¹ * (1 / 2 : ℝ) * (scale * P.η * sharedNegDa P θ (B s) j) by ring,
            h1, hhalf_eq]; simp only [div_eq_mul_inv, mul_inv]; ring
      · refine Finset.sum_congr rfl fun s hs => ?_
        have hncl := (Finset.mem_filter.mp hs).2; dsimp only [B] at hncl; rw [ite_eq_right hncl]; ring
    have hV_no := ratchetNoisyBatch_abs_le hM hcfg hω ht j (1 / 2) (by norm_num) (by norm_num)
    have hsib_all_full := ratchetSlotAvg_bounds hM hc.2.2.2.2.2.2.2.1 hω ht (P.siblingPartner u) (fun s => daSc (B s) j) fun s hs => by
      obtain ⟨hcl, hy⟩ := (Finset.mem_filter.mp hs).2; exact (hda_sample (B s) j hcl (hsib_isPlus s hs)).2.1 hy
    have hsib_all_avg := hsib_all_full.2.2
    have hsib_part_avg : ((min 0 c_sib_lo : ℤ) : ℝ) ≤ sibTerm ∧ sibTerm ≤ ((max 0 c_sib_hi : ℤ) : ℝ) := by
      have hb := (ratchetSlotAvg_bounds hM hc.2.2.2.2.2.2.2.1 hω ht (P.siblingPartner u) (fun s => if 0 < pre (P.datasetX (B s)) j then daSc (B s) j else 0) (lo := min 0 da_sib_lo) (hi := max 0 da_sib_hi) fun s hs => by
        obtain ⟨hcl, hy⟩ := (Finset.mem_filter.mp hs).2; have hd := (hda_sample (B s) j hcl (hsib_isPlus s hs)).2.1 hy
        by_cases ha : 0 < pre (P.datasetX (B s)) j
        · rw [ite_eq_left ha, Int.cast_min, Int.cast_max, Int.cast_zero]; exact ⟨(min_le_right _ _).trans hd.1, hd.2.trans (le_max_right _ _)⟩
        · rw [ite_eq_right ha, mul_zero, Int.cast_min, Int.cast_max, Int.cast_zero]; exact ⟨min_le_left _ _, le_max_left _ _⟩).2.2
      have hcl_lo_nn : 0 ≤ cl_lo := hsib_all_full.1; have hcl_hi_nn : 0 ≤ cl_hi := hsib_all_full.2.1
      have hmin_eq : min (fdivI (min 0 da_sib_lo * cl_lo) ratchetScaleI) (fdivI (min 0 da_sib_lo * cl_hi) ratchetScaleI) = min 0 c_sib_lo := by
        rcases le_total 0 da_sib_lo with h | h
        · rw [min_eq_left h, zero_mul, zero_mul, show fdivI 0 ratchetScaleI = 0 by rfl, min_self]
          exact (min_eq_left (le_min (Int.ediv_nonneg (mul_nonneg h hcl_lo_nn) ratchetScaleI_pos.le) (Int.ediv_nonneg (mul_nonneg h hcl_hi_nn) ratchetScaleI_pos.le))).symm
        · rw [min_eq_right h]; symm; refine min_eq_right (le_trans (min_le_right _ _) ?_)
          exact_mod_cast (fdivI_le_div (a := da_sib_lo * cl_hi) ratchetScaleI_pos).trans
            (div_nonpos_of_nonpos_of_nonneg (by exact_mod_cast mul_nonpos_of_nonpos_of_nonneg h hcl_hi_nn) (by exact_mod_cast ratchetScaleI_pos.le))
      have hmax_eq : max (cdivI (max 0 da_sib_hi * cl_lo) ratchetScaleI) (cdivI (max 0 da_sib_hi * cl_hi) ratchetScaleI) = max 0 c_sib_hi := by
        rcases le_total da_sib_hi 0 with h | h
        · rw [max_eq_left h, zero_mul, zero_mul, show cdivI 0 ratchetScaleI = 0 by rfl, max_self]
          have hc0 : c_sib_hi ≤ 0 := max_le
            (by have hle : 0 ≤ (-da_sib_hi) * cl_lo := mul_nonneg (by omega) hcl_lo_nn; dsimp [cdivI]; have : 0 ≤ (-(da_sib_hi * cl_lo)) / ratchetScaleI := Int.ediv_nonneg (by linarith) ratchetScaleI_pos.le; omega)
            (by have hle : 0 ≤ (-da_sib_hi) * cl_hi := mul_nonneg (by omega) hcl_hi_nn; dsimp [cdivI]; have : 0 ≤ (-(da_sib_hi * cl_hi)) / ratchetScaleI := Int.ediv_nonneg (by linarith) ratchetScaleI_pos.le; omega)
          exact (max_eq_left hc0).symm
        · rw [max_eq_right h]; symm; refine max_eq_right (le_trans ?_ (le_max_right _ _))
          exact_mod_cast (div_nonneg (by exact_mod_cast mul_nonneg h hcl_hi_nn) (by exact_mod_cast ratchetScaleI_pos.le)).trans
            (div_le_cdivI (a := da_sib_hi * cl_hi) ratchetScaleI_pos)
      rw [hmin_eq] at hb; rw [hmax_eq] at hb; exact hb
    have hV_lin : ratchetScaleR * (scale * sharedV P (vanillaCESGDStep P.setting B θ) j) =
        ratchetScaleR * (scale * sharedV P θ j) + ratchetScaleR * (scale * (sharedV P (vanillaCESGDStep P.setting B θ) j - sharedV P θ j)) := by ring
    have hkmR : (0 : ℝ) ≤ (cfg.kmNum : ℝ) := by exact_mod_cast (ratchetCfg_basic_pos hM hcfg).2.2.2.2.2.2.2.1
    have hsib_eq_of_on : 0 < st.V_lo - 1 →
        sibTerm = ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf (P.siblingPartner u), daSc (B s) j) := fun hsib_on => by
      dsimp [sibTerm]; congr 2; refine Finset.sum_congr rfl fun s hs => ite_eq_left ?_
      obtain ⟨hcl, hy⟩ := (Finset.mem_filter.mp hs).2; have hb := ((hpre_box (B s) j hcl (hsib_isPlus s hs)).2.1 hy).1
      have hpos : (0 : ℝ) < (st.V_lo : ℝ) - 1 := by exact_mod_cast hsib_on
      nlinarith only [hS, hsc, hpos, hb]
    let vCleanDen : ℝ := (cfg.kDen : ℝ) * ((2 : ℝ) ^ cfg.eta_sh)
    let vAllR : ℝ := ((cfg.kmNum : ℝ) * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf u, daSc (B s) j)) + (cfg.kpNum : ℝ) * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf (P.siblingPartner u), daSc (B s) j)) + (2 * (cfg.alpha_den : ℝ) ^ 2) * (ratchetScaleR * (∑ y ∈ S_oth, (P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j))) / vCleanDen
    let vPartR : ℝ := ((cfg.kmNum : ℝ) * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf u, daSc (B s) j)) + (cfg.kpNum : ℝ) * sibTerm + (2 * (cfg.alpha_den : ℝ) ^ 2) * (ratchetScaleR * (∑ y ∈ S_oth, (P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j))) / vCleanDen
    have had2_nn : (0 : ℝ) ≤ 2 * (cfg.alpha_den : ℝ) ^ 2 := mul_nonneg zero_le_two (sq_nonneg _)
    have hvAll_hi : vAllR ≤ (((cfg.kmNum * c_own_hi + cfg.kpNum * c_sib_hi + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_hi : ℤ) : ℝ)) / (((cfg.kDen * cfg.etaPowI : ℤ) : ℝ)) :=
      scalePow_le_div cfg hkdR (by
        push_cast; rw [show (cfg.kmNum : ℝ) * (c_own_hi : ℝ) + (cfg.kpNum : ℝ) * (c_sib_hi : ℝ) + ((cfg.kSibI : ℝ) - 2) * (2 * (cfg.alpha_den : ℝ) ^ 2) * (c_oth_hi : ℝ) =
          (cfg.kmNum : ℝ) * (c_own_hi : ℝ) + (cfg.kpNum : ℝ) * (c_sib_hi : ℝ) + (2 * (cfg.alpha_den : ℝ) ^ 2) * (((cfg.kSibI : ℝ) - 2) * (c_oth_hi : ℝ)) by ring]
        exact add_le_add (add_le_add (mul_le_mul_of_nonneg_left hown_avg.2 hkmR) (mul_le_mul_of_nonneg_left hsib_all_avg.2 hkpR.le)) (mul_le_mul_of_nonneg_left hoth_sum.2 had2_nn))
    refine ⟨hZ_lo', hZ_hi', ?_, ?_⟩
    · rw [hstep_eq]; dsimp only; by_cases hsib_on : 0 < st.V_lo - 1
      · rw [ite_eq_left hsib_on, hV_lin, hV_clean_eq, hsib_eq_of_on hsib_on]
        have hf := fdivI_le_div (a := cfg.kmNum * c_own_lo + cfg.kpNum * c_sib_lo + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_lo) (mul_pos hkd cfg.etaPowI_pos)
        have hnum := scalePow_div_le cfg hkdR (a := cfg.kmNum * c_own_lo + cfg.kpNum * c_sib_lo + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_lo)
          (rhs := (cfg.kmNum : ℝ) * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf u, daSc (B s) j)) + (cfg.kpNum : ℝ) * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf (P.siblingPartner u), daSc (B s) j)) + (2 * (cfg.alpha_den : ℝ) ^ 2) * (ratchetScaleR * (∑ y ∈ S_oth, (P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j))) (by
          push_cast; rw [show (cfg.kmNum : ℝ) * (c_own_lo : ℝ) + (cfg.kpNum : ℝ) * (c_sib_lo : ℝ) + ((cfg.kSibI : ℝ) - 2) * (2 * (cfg.alpha_den : ℝ) ^ 2) * (c_oth_lo : ℝ) =
            (cfg.kmNum : ℝ) * (c_own_lo : ℝ) + (cfg.kpNum : ℝ) * (c_sib_lo : ℝ) + (2 * (cfg.alpha_den : ℝ) ^ 2) * (((cfg.kSibI : ℝ) - 2) * (c_oth_lo : ℝ)) by ring]
          exact add_le_add (add_le_add (mul_le_mul_of_nonneg_left hown_avg.1 hkmR) (mul_le_mul_of_nonneg_left hsib_all_avg.1 hkpR.le)) (mul_le_mul_of_nonneg_left hoth_sum.1 had2_nn))
        rw [Int.cast_sub, Int.cast_add, sub_eq_add_neg, add_assoc (st.V_lo : ℝ)]
        exact add_le_add hVl (add_le_add (hf.trans hnum) (abs_le.mp hV_no).1)
      · rw [ite_eq_right hsib_on, hV_lin, hV_clean_eq]
        by_cases hVj : ratchetScaleR * (scale * sharedV P θ j) ≤ -1
        · have hsib0 : sibTerm = 0 := by
            dsimp [sibTerm]; rw [Finset.sum_eq_zero fun s hs => ?_, mul_zero, mul_zero]
            obtain ⟨hcl, hy⟩ := (Finset.mem_filter.mp hs).2
            have hp := (shared_pre_decomp P hσ_pos hM.hsp_nn hA0.le hB0.le hα0.le hα1 hM.hε0 hM.hε1 hM.hr0 hM.hr1 cfg.N_tot hM.hη_pos hM.hη_bd ω hω t ht.le j (B s) (hsib_isPlus s hs)).1 hcl
            rw [ite_eq_left hcl, ite_eq_right (fun h0 => P.siblingPartner_ne u (hy.symm.trans h0)), ite_eq_left hy] at hp
            rw [show sharedWCoarse P θ j + -(P.α / 2) * sharedWFineOwn P θ j = sharedV P θ j by dsimp [sharedV]; ring] at hp
            have herr : ratchetScaleR * (scale * (pre (P.datasetX (B s)) j - sharedV P θ j)) ≤ 1 :=
              (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left ((le_abs_self _).trans hp) hsc.le) hS.le).trans hM.herr_pre
            exact ite_eq_right (not_lt.mpr (by nlinarith only [hS, hsc, hVj, herr]))
          rw [hsib0, mul_zero, add_zero, Int.cast_min]; refine (min_le_left _ _).trans ?_
          have hf := fdivI_le_div (a := cfg.kmNum * c_own_lo + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_lo) (mul_pos hkd cfg.etaPowI_pos)
          have hnum := scalePow_div_le cfg hkdR (a := cfg.kmNum * c_own_lo + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_lo)
            (rhs := (cfg.kmNum : ℝ) * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf u, daSc (B s) j)) + (2 * (cfg.alpha_den : ℝ) ^ 2) * (ratchetScaleR * (∑ y ∈ S_oth, (P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j))) (by
            push_cast; rw [show (cfg.kmNum : ℝ) * (c_own_lo : ℝ) + ((cfg.kSibI : ℝ) - 2) * (2 * (cfg.alpha_den : ℝ) ^ 2) * (c_oth_lo : ℝ) =
              (cfg.kmNum : ℝ) * (c_own_lo : ℝ) + (2 * (cfg.alpha_den : ℝ) ^ 2) * (((cfg.kSibI : ℝ) - 2) * (c_oth_lo : ℝ)) by ring]
            exact add_le_add (mul_le_mul_of_nonneg_left hown_avg.1 hkmR) (mul_le_mul_of_nonneg_left hoth_sum.1 had2_nn))
          rw [Int.cast_sub, Int.cast_add, sub_eq_add_neg, add_assoc (st.V_lo : ℝ)]
          exact add_le_add hVl (add_le_add (hf.trans hnum) (abs_le.mp hV_no).1)
        · rw [Int.cast_min]; refine (min_le_right _ _).trans ?_
          have hmax_V : max (st.V_lo : ℝ) (-1) ≤ ratchetScaleR * (scale * sharedV P θ j) := max_le hVl (by linarith only [hVj])
          have hf := fdivI_le_div (a := cfg.kmNum * c_own_lo + cfg.kpNum * min 0 c_sib_lo + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_lo) (mul_pos hkd cfg.etaPowI_pos)
          have hnum := scalePow_div_le cfg hkdR (a := cfg.kmNum * c_own_lo + cfg.kpNum * min 0 c_sib_lo + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_lo)
            (rhs := (cfg.kmNum : ℝ) * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf u, daSc (B s) j)) + (cfg.kpNum : ℝ) * sibTerm + (2 * (cfg.alpha_den : ℝ) ^ 2) * (ratchetScaleR * (∑ y ∈ S_oth, (P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j))) (by
            push_cast; rw [show (cfg.kmNum : ℝ) * (c_own_lo : ℝ) + (cfg.kpNum : ℝ) * min 0 (c_sib_lo : ℝ) + ((cfg.kSibI : ℝ) - 2) * (2 * (cfg.alpha_den : ℝ) ^ 2) * (c_oth_lo : ℝ) =
              (cfg.kmNum : ℝ) * (c_own_lo : ℝ) + (cfg.kpNum : ℝ) * ((min 0 c_sib_lo : ℤ) : ℝ) + (2 * (cfg.alpha_den : ℝ) ^ 2) * (((cfg.kSibI : ℝ) - 2) * (c_oth_lo : ℝ)) by push_cast; ring]
            exact add_le_add (add_le_add (mul_le_mul_of_nonneg_left hown_avg.1 hkmR) (mul_le_mul_of_nonneg_left hsib_part_avg.1 hkpR.le)) (mul_le_mul_of_nonneg_left hoth_sum.1 had2_nn))
          rw [Int.cast_sub, Int.cast_add, Int.cast_max, Int.cast_neg, Int.cast_one, sub_eq_add_neg, add_assoc (max (st.V_lo : ℝ) (-1))]
          exact add_le_add hmax_V (add_le_add (hf.trans hnum) (abs_le.mp hV_no).1)
    · rw [hstep_eq]; dsimp only; by_cases hsib_on : 0 < st.V_lo - 1
      · rw [ite_eq_left hsib_on, hV_lin, hV_clean_eq, hsib_eq_of_on hsib_on]
        have hc_d := div_le_cdivI (a := cfg.kmNum * c_own_hi + cfg.kpNum * c_sib_hi + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_hi) (mul_pos hkd cfg.etaPowI_pos)
        rw [Int.cast_add, Int.cast_add, add_assoc (st.V_hi : ℝ)]; exact add_le_add hVh (add_le_add (hvAll_hi.trans hc_d) (abs_le.mp hV_no).2)
      · rw [ite_eq_right hsib_on, hV_lin, hV_clean_eq]
        by_cases hVj : (1 : ℝ) < ratchetScaleR * (scale * sharedV P θ j)
        · have hVh1 : 1 < st.V_hi := by exact_mod_cast hVj.trans_le hVh
          rw [ite_eq_left hVh1, Int.cast_max]; refine le_trans ?_ (le_max_left _ _)
          have hgate_on : ∀ s ∈ slotsOf (P.siblingPartner u), 0 < pre (P.datasetX (B s)) j := fun s hs => by
            obtain ⟨hcl, hy⟩ := (Finset.mem_filter.mp hs).2
            have hp := (shared_pre_decomp P hσ_pos hM.hsp_nn hA0.le hB0.le hα0.le hα1 hM.hε0 hM.hε1 hM.hr0 hM.hr1 cfg.N_tot hM.hη_pos hM.hη_bd ω hω t ht.le j (B s) (hsib_isPlus s hs)).1 hcl
            rw [ite_eq_left hcl, ite_eq_right (fun h0 => P.siblingPartner_ne u (hy.symm.trans h0)), ite_eq_left hy] at hp
            rw [show sharedWCoarse P θ j + -(P.α / 2) * sharedWFineOwn P θ j = sharedV P θ j by dsimp [sharedV]; ring] at hp
            have herr : |ratchetScaleR * (scale * (pre (P.datasetX (B s)) j - sharedV P θ j))| ≤ 1 := by
              rw [abs_mul, abs_mul, abs_of_pos hS, abs_of_pos hsc]
              exact (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hp hsc.le) hS.le).trans hM.herr_pre
            nlinarith only [hS, hsc, hVj, (abs_le.mp herr).1]
          have hsib_eq : sibTerm = ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf (P.siblingPartner u), daSc (B s) j) := by
            dsimp [sibTerm]; congr 2; exact Finset.sum_congr rfl fun s hs => ite_eq_left (hgate_on s hs)
          rw [hsib_eq]
          have hc_d := div_le_cdivI (a := cfg.kmNum * c_own_hi + cfg.kpNum * c_sib_hi + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_hi) (mul_pos hkd cfg.etaPowI_pos)
          rw [Int.cast_add, Int.cast_add, add_assoc (st.V_hi : ℝ)]; exact add_le_add hVh (add_le_add (hvAll_hi.trans hc_d) (abs_le.mp hV_no).2)
        · have hmin_V : ratchetScaleR * (scale * sharedV P θ j) ≤ min (st.V_hi : ℝ) 1 := le_min hVh (by linarith only [hVj])
          refine le_trans (b := ((min st.V_hi 1 + cdivI (cfg.kmNum * c_own_hi + cfg.kpNum * max 0 c_sib_hi + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_hi) (cfg.kDen * cfg.etaPowI) + cfg.noisy_pad_I : ℤ) : ℝ)) ?_ ?_
          · have hc_d := div_le_cdivI (a := cfg.kmNum * c_own_hi + cfg.kpNum * max 0 c_sib_hi + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_hi) (mul_pos hkd cfg.etaPowI_pos)
            have hnum := scalePow_le_div cfg hkdR (a := cfg.kmNum * c_own_hi + cfg.kpNum * max 0 c_sib_hi + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_hi)
              (lhs := (cfg.kmNum : ℝ) * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf u, daSc (B s) j)) + (cfg.kpNum : ℝ) * sibTerm + (2 * (cfg.alpha_den : ℝ) ^ 2) * (ratchetScaleR * (∑ y ∈ S_oth, (P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf y, daSc (B s) j))) (by
              push_cast; rw [show (cfg.kmNum : ℝ) * (c_own_hi : ℝ) + (cfg.kpNum : ℝ) * max 0 (c_sib_hi : ℝ) + ((cfg.kSibI : ℝ) - 2) * (2 * (cfg.alpha_den : ℝ) ^ 2) * (c_oth_hi : ℝ) =
                (cfg.kmNum : ℝ) * (c_own_hi : ℝ) + (cfg.kpNum : ℝ) * ((max 0 c_sib_hi : ℤ) : ℝ) + (2 * (cfg.alpha_den : ℝ) ^ 2) * (((cfg.kSibI : ℝ) - 2) * (c_oth_hi : ℝ)) by push_cast; ring]
              exact add_le_add (add_le_add (mul_le_mul_of_nonneg_left hown_avg.2 hkmR) (mul_le_mul_of_nonneg_left hsib_part_avg.2 hkpR.le)) (mul_le_mul_of_nonneg_left hoth_sum.2 had2_nn))
            rw [Int.cast_add, Int.cast_add, Int.cast_min, Int.cast_one, add_assoc (min (st.V_hi : ℝ) 1)]
            exact add_le_add hmin_V (add_le_add (hnum.trans hc_d) (abs_le.mp hV_no).2)
          · split_ifs <;> [exact Int.cast_le.mpr (le_max_right _ _); exact le_rfl]
  · have hk2 : 2 ≤ cfg.k_half := by
      by_contra hlt; have hk1 : P.k_half = 1 := by have := P.hk_half; have := hM.hk_half; omega
      have hvc := v.isLt; have huc := (P.unitClass j).isLt
      have hne1 : v.val ≠ (P.unitClass j).val := Fin.val_ne_of_ne hvu; have hne2 : v.val ≠ (P.siblingPartner (P.unitClass j)).val := Fin.val_ne_of_ne hvsu
      dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib, SharedTwoStageParams.siblingPartner] at hvc huc hv_sup hne2
      split_ifs at hne2 <;> omega
    let col : Fin P.d := ⟨sharedPairColOfClass P v, by have := (sharedPairColOfClass_bounds P v).2; dsimp [SharedTwoStageParams.d]; omega⟩
    let pre := sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ
    have hp_step := shared_pairCol_step_eq P B θ j v
    have hsv_sup : (P.siblingPartner v).val < P.k_sib ↔ (P.unitClass j).val < P.k_sib := (P.siblingPartner_superclass v).trans hv_sup
    have hsv_u : P.siblingPartner v ≠ P.unitClass j := fun h => hvsu (by rw [← h, shared_siblingPartner_involutive])
    have hsv_su : P.siblingPartner v ≠ P.siblingPartner (P.unitClass j) := fun h => hvu (by have := congrArg P.siblingPartner h; simpa [shared_siblingPartner_involutive] using this)
    have hgate_y : ∀ y : Fin P.C, (y = v ∨ y = P.siblingPartner v) → ∀ s ∈ slotsOf y, 0 < pre (P.datasetX (B s)) j := fun y hy s hs => by
      obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2
      have hsame : P.isPlusUnit j = P.isPlusSample (B s) := by
        have h' : decide ((P.datasetY (B s)).val < P.k_sib) = P.isPlusSample (B s) := by simp [SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
        rw [← h', hys, SharedTwoStageParams.isPlusUnit]
        rcases hy with rfl | rfl <;> [exact decide_eq_decide.mpr hv_sup.symm; exact decide_eq_decide.mpr hsv_sup.symm]
      have hb := (hpre_box (B s) j hcl hsame).2.2 (fun h0 => by rcases hy with rfl | rfl <;> [exact hvu (hys.symm.trans h0); exact hsv_u (hys.symm.trans h0)]) (fun h0 => by rcases hy with rfl | rfl <;> [exact hvsu (hys.symm.trans h0); exact hsv_su (hys.symm.trans h0)])
      have hpos : (0 : ℝ) < (mT.2.1 - mT.2.2.1 - 1 : ℝ) := by exact_mod_cast hg.2.1
      dsimp only [mT, ratchetMarginsI] at hpos; nlinarith
    have hv_avg := (ratchetSlotAvg_bounds hM hc.2.2.2.2.2.2.2.1 hω ht v (fun s => daSc (B s) j) fun s hs => by
      obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2
      have hsame : P.isPlusUnit j = P.isPlusSample (B s) := by
        dsimp only [B]
        have h' : decide ((P.datasetY (ω ⟨t, ht⟩ s)).val < P.k_sib) = P.isPlusSample (ω ⟨t, ht⟩ s) := by
          simp [SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
        rw [← h', hys, SharedTwoStageParams.isPlusUnit]; exact decide_eq_decide.mpr hv_sup.symm
      exact (hda_sample (B s) j hcl hsame).2.2 (fun h0 => hvu (hys.symm.trans h0)) (fun h0 => hvsu (hys.symm.trans h0))).2.2
    have hsv_avg := (ratchetSlotAvg_bounds hM hc.2.2.2.2.2.2.2.1 hω ht (P.siblingPartner v) (fun s => daSc (B s) j) fun s hs => by
      obtain ⟨hcl, hys⟩ := (Finset.mem_filter.mp hs).2
      have hsame : P.isPlusUnit j = P.isPlusSample (B s) := by
        dsimp only [B]
        have h' : decide ((P.datasetY (ω ⟨t, ht⟩ s)).val < P.k_sib) = P.isPlusSample (ω ⟨t, ht⟩ s) := by
          simp [SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
        rw [← h', hys, SharedTwoStageParams.isPlusUnit]; exact decide_eq_decide.mpr hsv_sup.symm
      exact (hda_sample (B s) j hcl hsame).2.2 (fun h0 => hsv_u (hys.symm.trans h0)) (fun h0 => hsv_su (hys.symm.trans h0))).2.2
    have hsum_pair : ∑ s : Fin P.m_b, (if (B s).val < P.n_clean ∧ (P.datasetY (B s) = v ∨ P.datasetY (B s) = P.siblingPartner v) ∧ 0 < pre (P.datasetX (B s)) j then (if P.datasetY (B s) = v then 1 else -1) * sharedNegDa P θ (B s) j else 0) =
        (∑ s ∈ slotsOf v, sharedNegDa P θ (B s) j) - (∑ s ∈ slotsOf (P.siblingPartner v), sharedNegDa P θ (B s) j) := by
      have hdisj : Disjoint (slotsOf v) (slotsOf (P.siblingPartner v)) :=
        Finset.disjoint_filter.mpr fun s _ h1 h2 => P.siblingPartner_ne v (h2.2.symm.trans h1.2)
      rw [← Finset.sum_subset (Finset.subset_univ (slotsOf v ∪ slotsOf (P.siblingPartner v))) fun s _ hnot => by
          rw [ite_eq_right]; rintro ⟨hcl, hpair, _⟩
          rcases hpair with hv1 | hv2
          · exact hnot (Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨Finset.mem_univ s, hcl, hv1⟩))
          · exact hnot (Finset.mem_union_right _ (Finset.mem_filter.mpr ⟨Finset.mem_univ s, hcl, hv2⟩)),
        Finset.sum_union hdisj, sub_eq_add_neg, ← Finset.sum_neg_distrib]
      refine congrArg₂ (· + ·) (Finset.sum_congr rfl fun s hs => ?_) (Finset.sum_congr rfl fun s hs => ?_)
      · obtain ⟨hcl, hy⟩ := (Finset.mem_filter.mp hs).2
        rw [ite_eq_left ⟨hcl, Or.inl hy, hgate_y v (Or.inl rfl) s hs⟩, ite_eq_left hy, one_mul]
      · obtain ⟨hcl, hy⟩ := (Finset.mem_filter.mp hs).2
        rw [ite_eq_left ⟨hcl, Or.inr hy, hgate_y _ (Or.inr rfl) s hs⟩, ite_eq_right (fun h0 => P.siblingPartner_ne v (hy.symm.trans h0))]; ring
    have had_pos : (0 : ℝ) < (cfg.alpha_den : ℝ) := by exact_mod_cast hc.2.2.1
    have hdiff_sc : ratchetScaleR * (scale * |sharedClassSign v * (vanillaCESGDStep P.setting B θ 0).W j col - sharedClassSign v * (θ 0).W j col|) ≤
        (((cfg.alpha_num * (c_oth_hi - c_oth_lo) : ℤ) : ℝ)) / (((2 * cfg.alpha_den * cfg.etaPowI : ℤ) : ℝ)) := by
      have heq1 : ratchetScaleR * (scale * (sharedClassSign v * (vanillaCESGDStep P.setting B θ 0).W j col - sharedClassSign v * (θ 0).W j col)) =
          ((cfg.alpha_num : ℝ) * (ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf v, daSc (B s) j) -
            ratchetScaleR * ((P.m_b : ℝ)⁻¹ * ∑ s ∈ slotsOf (P.siblingPartner v), daSc (B s) j))) / (2 * (cfg.alpha_den : ℝ) * ((2 : ℝ) ^ cfg.eta_sh)) := by
        rw [hp_step, hsum_pair, hM.hα]
        have hv1 : scale * P.η * ∑ s ∈ slotsOf v, sharedNegDa P θ (B s) j = ((2 : ℝ) ^ cfg.eta_sh)⁻¹ * ∑ s ∈ slotsOf v, daSc (B s) j := by rw [Finset.mul_sum, Finset.mul_sum]; exact Finset.sum_congr rfl fun s _ => hη_da (B s) j
        have hv2 : scale * P.η * ∑ s ∈ slotsOf (P.siblingPartner v), sharedNegDa P θ (B s) j = ((2 : ℝ) ^ cfg.eta_sh)⁻¹ * ∑ s ∈ slotsOf (P.siblingPartner v), daSc (B s) j := by rw [Finset.mul_sum, Finset.mul_sum]; exact Finset.sum_congr rfl fun s _ => hη_da (B s) j
        calc ratchetScaleR * (scale * (P.η * ((cfg.alpha_num : ℝ) / (cfg.alpha_den : ℝ) / 2) * (P.m_b : ℝ)⁻¹ * ((∑ s ∈ slotsOf v, sharedNegDa P θ (B s) j) - (∑ s ∈ slotsOf (P.siblingPartner v), sharedNegDa P θ (B s) j))))
            = ratchetScaleR * (P.m_b : ℝ)⁻¹ * ((cfg.alpha_num : ℝ) / (2 * (cfg.alpha_den : ℝ))) * (scale * P.η * ∑ s ∈ slotsOf v, sharedNegDa P θ (B s) j - scale * P.η * ∑ s ∈ slotsOf (P.siblingPartner v), sharedNegDa P θ (B s) j) := by ring
          _ = _ := by rw [hv1, hv2]; simp only [div_eq_mul_inv, mul_inv]; ring
      have habs_eq : ratchetScaleR * (scale * |sharedClassSign v * (vanillaCESGDStep P.setting B θ 0).W j col - sharedClassSign v * (θ 0).W j col|) =
          |ratchetScaleR * (scale * (sharedClassSign v * (vanillaCESGDStep P.setting B θ 0).W j col - sharedClassSign v * (θ 0).W j col))| := by
        rw [abs_mul, abs_mul, abs_of_pos hS, abs_of_pos hsc]
      have h2ad_pos : (0 : ℝ) < 2 * (cfg.alpha_den : ℝ) * ((2 : ℝ) ^ cfg.eta_sh) := mul_pos (mul_pos (by norm_num) had_pos) (pow_pos (by norm_num) cfg.eta_sh)
      rw [habs_eq, heq1, abs_div, abs_of_pos h2ad_pos, abs_mul, abs_of_pos (by exact_mod_cast hc.2.1)]
      dsimp [RatchetIntConfig.etaPowI]; rw [Int.cast_mul, Int.cast_mul, Int.cast_mul, Int.cast_ofNat, Int.cast_pow, Int.cast_ofNat, Int.cast_sub]
      refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left ?_ (by exact_mod_cast hc.2.1.le)) h2ad_pos.le
      rw [abs_le]; exact ⟨(neg_sub (c_oth_hi : ℝ) (c_oth_lo : ℝ)).trans_le (sub_le_sub hv_avg.1 hsv_avg.2), sub_le_sub hv_avg.2 hsv_avg.1⟩
    have hs1 : ∀ x : ℝ, |sharedClassSign v * x| = |x| := fun x => by
      rw [abs_mul, show |sharedClassSign v| = 1 from by dsimp [sharedClassSign]; split_ifs <;> norm_num, one_mul]
    have htri : |(vanillaCESGDStep P.setting B θ 0).W j col| ≤ |(θ 0).W j col| + |sharedClassSign v * (vanillaCESGDStep P.setting B θ 0).W j col - sharedClassSign v * (θ 0).W j col| := by
      rw [← hs1 ((vanillaCESGDStep P.setting B θ 0).W j col), ← hs1 ((θ 0).W j col)]
      linarith [abs_sub_abs_le_abs_sub (sharedClassSign v * (vanillaCESGDStep P.setting B θ 0).W j col) (sharedClassSign v * (θ 0).W j col)]
    rw [hstep_eq]; dsimp only; rw [ite_eq_left hk2, Int.cast_add]
    have hc_d := div_le_cdivI (a := cfg.alpha_num * (c_oth_hi - c_oth_lo)) (mul_pos (by have := hc.2.2.1; omega : 0 < 2 * cfg.alpha_den) cfg.etaPowI_pos)
    calc ratchetScaleR * (scale * |(vanillaCESGDStep P.setting B θ 0).W j col|)
        ≤ ratchetScaleR * (scale * |(θ 0).W j col|) + ratchetScaleR * (scale * |sharedClassSign v * (vanillaCESGDStep P.setting B θ 0).W j col - sharedClassSign v * (θ 0).W j col|) := by
          have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left htri hsc.le) hS.le; linarith
      _ ≤ _ := add_le_add (hst.2 j v hv_sup hvu hvsu) (hdiff_sc.trans hc_d)

/-- **Single-Trajectory Shared-Width Two-Stage Ratchet & Non-Memorization Theorem**:
Whenever `SharedRatchetConfigMatch P scale ε_B cfg` and `ratchetVerifyAll cfg = true` hold,
the finite-pool mini-batch product measure over `cfg.N_tot` steps assigns probability at least
`1 - sharedRatchetFailureTail P cfg.N_tot ε_B` to `sharedGoodBatches P cfg.N_tot ε_B`, and on
every good batch sequence `ω` the single finite-step CE-SGD trajectory `traj t` satisfies:
1. At `t = cfg.T0`: `1 ≤ P.cleanCoarseMargin (traj cfg.T0)` and `P.cleanFineMargin (traj cfg.T0) < 1`;
2. For all `cfg.T0 ≤ t ≤ cfg.N_tot`: `1 ≤ P.cleanCoarseMargin (traj t)` (Stage-1 retention);
3. At `t = cfg.N_tot`: `1 ≤ P.cleanFineMargin (traj cfg.N_tot)` (Stage-2 completion);
4. For all `0 ≤ t ≤ cfg.N_tot`: `P.noisyMaxMargin (traj t) < 0` (horizon-wide non-memorization). -/
theorem shared_two_stage_ratchet_trajectory_prob
    (P : SharedTwoStageParams) (scale ε_B δ_no : ℝ) (cfg : RatchetIntConfig)
    (hM : SharedRatchetConfigMatch P scale ε_B δ_no cfg) (hver : ratchetVerifyAll cfg = true) :
    (1 - sharedRatchetFailureTail P cfg.N_tot ε_B δ_no ≤
      ∑ ω ∈ sharedGoodBatches P cfg.N_tot ε_B δ_no, prodProb (finitePoolBatchProb P.n P.m_b) cfg.N_tot ω) ∧
    (∀ ω ∈ sharedGoodBatches P cfg.N_tot ε_B δ_no,
      let traj := fun (t : ℕ) (ht : t ≤ cfg.N_tot) => prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht
      (1 ≤ P.cleanCoarseMargin (traj cfg.T0 (of_decide_eq_true (Bool.and_eq_true_iff.mp hver).1).2.2.2.2.2.2.2.2) ∧
       P.cleanFineMargin (traj cfg.T0 (of_decide_eq_true (Bool.and_eq_true_iff.mp hver).1).2.2.2.2.2.2.2.2) < 1) ∧
      (∀ (t : ℕ) (ht : t ≤ cfg.N_tot), cfg.T0 ≤ t → 1 ≤ P.cleanCoarseMargin (traj t ht)) ∧
      1 ≤ P.cleanFineMargin (traj cfg.N_tot le_rfl) ∧
      (∀ (t : ℕ) (ht : t ≤ cfg.N_tot), P.noisyMaxMargin (traj t ht) < 0)) := by
  obtain ⟨hcfg, hloop0⟩ := Bool.and_eq_true_iff.mp hver
  refine ⟨sharedGoodBatches_prob_ge P cfg.N_tot hM.hεB hM.hεB_var, fun ω hω => ?_⟩
  have hloop_split : ∀ (rem : ℕ) (hrem : rem ≤ cfg.N_tot),
      ratchetLoopOk cfg rem (ratchetStateAt cfg (cfg.N_tot - rem)) = true ∧
      RatchetStateHolds P scale (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω (cfg.N_tot - rem) (Nat.sub_le _ _))
        (ratchetStateAt cfg (cfg.N_tot - rem)) := by
    intro rem hrem
    have hk_ind : ∀ (k : ℕ) (hk : k ≤ cfg.N_tot),
        ratchetLoopOk cfg (cfg.N_tot - k) (ratchetStateAt cfg k) = true ∧
        RatchetStateHolds P scale (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k hk) (ratchetStateAt cfg k) := fun k => by
      induction k with
      | zero =>
        intro _; simp only [Nat.sub_zero, ratchetStateAt, prefixStochTraj]
        exact ⟨hloop0, ratchetInitState_sound hM hcfg⟩
      | succ k ih =>
        intro hk1
        obtain ⟨ihL, ihS⟩ := ih (Nat.le_of_succ_le hk1)
        have hsub : cfg.N_tot - k = (cfg.N_tot - (k + 1)) + 1 := by omega
        rw [hsub] at ihL; dsimp [ratchetLoopOk] at ihL
        obtain ⟨⟨_, hgate⟩, hnextL⟩ := by simpa only [Bool.and_eq_true_iff] using ihL
        exact ⟨hnextL, ratchetStepI_sound hM hcfg hω (Nat.lt_of_succ_le hk1) ihS hgate⟩
    have h := hk_ind (cfg.N_tot - rem) (Nat.sub_le _ _)
    rwa [Nat.sub_sub_self hrem] at h
  have hobs_all : ∀ (t : ℕ) (ht : t ≤ cfg.N_tot),
      RatchetStateHolds P scale (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht) (ratchetStateAt cfg t) ∧
      ratchetObsOkAt cfg t (ratchetStateAt cfg t) = true := fun t ht => by
    obtain ⟨hL, hS⟩ := hloop_split (cfg.N_tot - t) (Nat.sub_le _ _)
    have hsub : cfg.N_tot - (cfg.N_tot - t) = t := Nat.sub_sub_self ht
    have hS' : RatchetStateHolds P scale (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht) (ratchetStateAt cfg t) := by
      convert hS using 2 <;> [exact hsub.symm; exact hsub.symm]
    refine ⟨hS', ?_⟩
    by_cases hlt : t < cfg.N_tot
    · have hr1 : cfg.N_tot - t = (cfg.N_tot - t - 1) + 1 := by omega
      rw [hr1] at hL; dsimp [ratchetLoopOk] at hL
      have ho := (Bool.and_eq_true_iff.mp (Bool.and_eq_true_iff.mp hL).1).1
      have ht_eq : cfg.N_tot - ((cfg.N_tot - t - 1) + 1) = t := by omega
      rwa [ht_eq] at ho
    · have heq : t = cfg.N_tot := by omega
      subst heq; simp [ratchetLoopOk] at hL; exact hL
  have hT0_le := (of_decide_eq_true hcfg).2.2.2.2.2.2.2.2
  have hT0_obs := ratchetObsOkAt_sound hM hcfg hω hT0_le (hobs_all cfg.T0 hT0_le).1 (hobs_all cfg.T0 hT0_le).2
  have hN_obs := ratchetObsOkAt_sound hM hcfg hω le_rfl (hobs_all cfg.N_tot le_rfl).1 (hobs_all cfg.N_tot le_rfl).2
  exact ⟨hT0_obs.2.1 rfl, fun t ht hge => (ratchetObsOkAt_sound hM hcfg hω ht (hobs_all t ht).1 (hobs_all t ht).2).2.2.1 hge,
    hN_obs.2.2.2 rfl, fun t ht => (ratchetObsOkAt_sound hM hcfg hω ht (hobs_all t ht).1 (hobs_all t ht).2).1⟩

end
end
end Paper.CoherentFitting
