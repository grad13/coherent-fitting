module

public import Paper.Witnesses.SharedStageReLU.Model.SharedStageEnvelope
import Mathlib.Tactic

/-! # Paper.Witnesses.SharedStageReLU.Model.SharedStageCoordinates — Coarse/Fine Coordinates, Step Identities & Logit Gaps -/

namespace Paper.CoherentFitting
open Paper.Vanilla Paper.Ch5
open scoped BigOperators
@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 3: Coordinates, `sharedNegDa0`, Preactivations, Step & Logit-Gap Identities -/

def sharedPairColOfClass (P : SharedTwoStageParams) (c : Fin P.C) : ℕ :=
  if c.val < P.k_sib then 2 + c.val / 2 else 2 + P.k_half + (c.val - P.k_sib) / 2
lemma sharedPairColOfClass_eq (P : SharedTwoStageParams) (c : Fin P.C) : sharedPairColOfClass P c = 2 + c.val / 2 := by
  dsimp [sharedPairColOfClass, SharedTwoStageParams.k_sib]; split_ifs <;> omega
lemma sharedPairColOfClass_bounds (P : SharedTwoStageParams) (c : Fin P.C) :
    2 ≤ sharedPairColOfClass P c ∧ sharedPairColOfClass P c < 2 + P.k_sib := by
  have hc := c.isLt; rw [sharedPairColOfClass_eq]; dsimp [SharedTwoStageParams.k_sib, SharedTwoStageParams.C] at hc ⊢; omega
lemma sharedPairColOfClass_eq_iff (P : SharedTwoStageParams) (y v : Fin P.C) :
    sharedPairColOfClass P y = sharedPairColOfClass P v ↔ (y = v ∨ y = P.siblingPartner v) := by
  rw [sharedPairColOfClass_eq, sharedPairColOfClass_eq]; simp only [Fin.ext_iff, SharedTwoStageParams.siblingPartner]; split_ifs <;> omega
def sharedClassSign {C : ℕ} (c : Fin C) : ℝ := if c.val % 2 = 0 then 1 else -1
def sharedWCoarse (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (j : Fin P.m) : ℝ :=
  ((if P.isPlusUnit j then (θ 0).W j ⟨0, P.hd_pos⟩ else -(θ 0).W j ⟨0, P.hd_pos⟩) + (θ 0).W j ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩) / 2
def sharedWFineOwn (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (j : Fin P.m) : ℝ :=
  sharedClassSign (P.unitClass j) * (θ 0).W j ⟨sharedPairColOfClass P (P.unitClass j), by have := (sharedPairColOfClass_bounds P (P.unitClass j)).2; dsimp [SharedTwoStageParams.d]; omega⟩
def sharedClassUnits (P : SharedTwoStageParams) (c : Fin P.C) : Finset (Fin P.m) := Finset.univ.filter fun j : Fin P.m => P.unitClass j = c
lemma sharedClassUnits_card (P : SharedTwoStageParams) (c : Fin P.C) : (sharedClassUnits P c).card = P.q_rep := by
  have hq : 0 < P.q_rep := by have := P.hq_rep; omega
  refine (Finset.card_bij (s := Finset.univ) (fun (r : Fin P.q_rep) _ => (⟨c.val * P.q_rep + r.val, by have := c.isLt; have := r.isLt; dsimp [SharedTwoStageParams.m]; nlinarith⟩ : Fin P.m))
    (fun r _ => by dsimp only [sharedClassUnits]; exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, Fin.ext (by dsimp [SharedTwoStageParams.unitClass]; rw [mul_comm, Nat.mul_add_div hq, Nat.div_eq_of_lt r.isLt, add_zero])⟩)
    (fun _ _ _ _ h => Fin.ext (Nat.add_left_cancel (congrArg Fin.val h)))
    (fun j hj => by dsimp only [sharedClassUnits] at hj; have hdiv : j.val / P.q_rep = c.val := congrArg Fin.val (Finset.mem_filter.mp hj).2; refine ⟨⟨j.val % P.q_rep, Nat.mod_lt _ hq⟩, Finset.mem_univ _, Fin.ext ?_⟩; dsimp only; rw [← hdiv, mul_comm]; exact Nat.div_add_mod j.val P.q_rep)).symm.trans (by simp)

def sharedNegDa (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (i : Fin P.n) (j : Fin P.m) : ℝ :=
  (θ 1).W (P.datasetY i) j - ∑ c : Fin P.C, vanillaSoftmax (vanillaLogits P.modelConfig θ (P.datasetX i)) c * (θ 1).W c j
def sharedNegDa0 (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (i : Fin P.n) (j : Fin P.m) : ℝ :=
  (P.initParams 1).W (P.datasetY i) j - ∑ c : Fin P.C, vanillaSoftmax (vanillaLogits P.modelConfig θ (P.datasetX i)) c * (P.initParams 1).W c j
def sharedInitW1Logits (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (x : Fin P.d → ℝ) (c : Fin P.C) : ℝ :=
  ∑ j : Fin P.m, (P.initParams 1).W c j * relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ x j)
lemma shared_negDa_sub_negDa0_abs_le (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig)
    {A_err : ℝ} (hA : ∀ (c : Fin P.C) (j : Fin P.m), |(θ 1).W c j - (P.initParams 1).W c j| ≤ A_err)
    (i : Fin P.n) (j : Fin P.m) :
    |sharedNegDa P θ i j - sharedNegDa0 P θ i j| ≤ 2 * A_err := by
  let p : Fin P.C → ℝ := vanillaSoftmax (vanillaLogits P.modelConfig θ (P.datasetX i))
  have hp_nn : ∀ c : Fin P.C, 0 ≤ p c := fun c => ((vanillaCELoss_properties (vanillaLogits P.modelConfig θ (P.datasetX i)) (P.datasetY i)).2.1.1 c).le
  have hp_sum : ∑ c : Fin P.C, p c = 1 := (vanillaCELoss_properties (vanillaLogits P.modelConfig θ (P.datasetX i)) (P.datasetY i)).2.1.2
  have hA_nn : 0 ≤ A_err := (abs_nonneg _).trans (hA (P.datasetY i) j)
  have heq : sharedNegDa P θ i j - sharedNegDa0 P θ i j =
      ((θ 1).W (P.datasetY i) j - (P.initParams 1).W (P.datasetY i) j) -
        ∑ c : Fin P.C, p c * ((θ 1).W c j - (P.initParams 1).W c j) := by
    dsimp [sharedNegDa, sharedNegDa0, p]; simp only [mul_sub, Finset.sum_sub_distrib]; ring
  rw [heq]; refine (abs_sub _ _).trans ?_
  have hsum : |∑ c : Fin P.C, p c * ((θ 1).W c j - (P.initParams 1).W c j)| ≤ A_err := calc
    _ ≤ ∑ c : Fin P.C, |p c * ((θ 1).W c j - (P.initParams 1).W c j)| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ c : Fin P.C, p c * A_err := Finset.sum_le_sum fun c _ => by rw [abs_mul, abs_of_nonneg (hp_nn c)]; exact mul_le_mul_of_nonneg_left (hA c j) (hp_nn c)
    _ = A_err := by rw [← Finset.sum_mul, hp_sum, one_mul]
  linarith [hA (P.datasetY i) j, hA_nn]
lemma shared_negDa_abs_le (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig)
    {A_eff : ℝ} (hA : ∀ (c : Fin P.C) (j : Fin P.m), |(θ 1).W c j| ≤ A_eff) (i : Fin P.n) (j : Fin P.m) :
    |sharedNegDa P θ i j| ≤ 2 * A_eff := by
  let p : Fin P.C → ℝ := vanillaSoftmax (vanillaLogits P.modelConfig θ (P.datasetX i))
  have hp_nn : ∀ c : Fin P.C, 0 ≤ p c := fun c => ((vanillaCELoss_properties (vanillaLogits P.modelConfig θ (P.datasetX i)) (P.datasetY i)).2.1.1 c).le
  have hp_sum : ∑ c : Fin P.C, p c = 1 := (vanillaCELoss_properties (vanillaLogits P.modelConfig θ (P.datasetX i)) (P.datasetY i)).2.1.2
  change |(θ 1).W (P.datasetY i) j - ∑ c : Fin P.C, p c * (θ 1).W c j| ≤ 2 * A_eff
  refine (abs_sub _ _).trans ?_
  have hsum : |∑ c : Fin P.C, p c * (θ 1).W c j| ≤ A_eff := calc
    _ ≤ ∑ c : Fin P.C, |p c * (θ 1).W c j| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ c : Fin P.C, p c * A_eff := Finset.sum_le_sum fun c _ => by rw [abs_mul, abs_of_nonneg (hp_nn c)]; exact mul_le_mul_of_nonneg_left (hA c j) (hp_nn c)
    _ = A_eff := by rw [← Finset.sum_mul, hp_sum, one_mul]
  linarith [hA (P.datasetY i) j]
lemma shared_logits_sub_initW1_abs_le (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig)
    (hα0 : 0 ≤ P.α) (hα1 : P.α ≤ 1) (hε0 : 0 ≤ P.ε_cl) (hε1 : P.ε_cl ≤ 1 / 2)
    (hr0 : 0 ≤ P.r_id) (hr1 : P.r_id ≤ 1 / 2)
    {W_bd A_err : ℝ} (hW_nn : 0 ≤ W_bd) (hA_nn : 0 ≤ A_err)
    (hW : ∀ j : Fin P.m, ‖vanillaFirstLayerUnitWeight P.setting j θ‖ ≤ W_bd)
    (hA : ∀ (c : Fin P.C) (j : Fin P.m), |(θ 1).W c j - (P.initParams 1).W c j| ≤ A_err)
    (i : Fin P.n) (c : Fin P.C) :
    |vanillaLogits P.modelConfig θ (P.datasetX i) c - sharedInitW1Logits P θ (P.datasetX i) c| ≤
      (P.m : ℝ) * A_err * W_bd := by
  have hX := sharedDatasetX_norm_le_one P hα0 hα1 hε0 hε1 hr0 hr1 i
  let pre := sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i)
  have hpre_bd : ∀ j : Fin P.m, relu (pre j) ≤ W_bd := fun j => by
    have hin : pre j = inner ℝ (vanillaFirstLayerUnitWeight P.setting j θ) (WithLp.toLp 2 (P.datasetX i)) := by
      rw [PiLp.inner_apply]; exact Finset.sum_congr rfl fun col _ => by change (θ 0).W j col * P.datasetX i col = P.datasetX i col * (θ 0).W j col; ring
    exact max_le (le_trans (le_abs_self _) (hin ▸ (abs_real_inner_le_norm _ _).trans (mul_le_of_le_one_right (norm_nonneg _) hX) |>.trans (hW j))) hW_nn
  rw [shared_vanillaLogits_eq, sharedInitW1Logits, ← Finset.sum_sub_distrib]
  calc _ ≤ ∑ j : Fin P.m, |((θ 1).W c j - (P.initParams 1).W c j) * relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j)| :=
        (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => by rw [← sub_mul])
    _ ≤ ∑ _j : Fin P.m, A_err * W_bd := Finset.sum_le_sum fun j _ => by
        rw [abs_mul]; exact mul_le_mul (hA c j) (by rw [abs_of_nonneg (le_max_right _ 0)]; exact hpre_bd j) (abs_nonneg _) hA_nn
    _ = (P.m : ℝ) * A_err * W_bd := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
lemma shared_w0_step_eq (P : SharedTwoStageParams) (B : Fin P.m_b → Fin P.n) (θ : VanillaParams P.modelConfig) (j : Fin P.m) (col : Fin P.d) :
    (vanillaCESGDStep P.setting B θ 0).W j col = (θ 0).W j col + P.η * ((P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b,
      if 0 < sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j * P.datasetX (B s) col else 0) := by
  have hstep : (vanillaCESGDStep P.setting B θ 0).W j col = _ := shared_vanillaCESGDStep_W0_eq P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.setting.data P.setting.opt B θ j col
  rw [hstep]; dsimp only [SharedTwoStageParams.setting, SharedTwoStageParams.modelConfig]; rw [sub_eq_add_neg, ← mul_neg, ← mul_neg, ← Finset.sum_neg_distrib]; congr 3
  exact Finset.sum_congr rfl fun s _ => by
    by_cases h : 0 < sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX (B s)) j
    · rw [ite_eq_left h, ite_eq_left h, ← neg_mul]; congr 1
      dsimp only [sharedNegDa, SharedTwoStageParams.modelConfig, vanillaCELogitGrad]
      simp only [sub_mul, Finset.sum_sub_distrib, ite_mul, one_mul, zero_mul]
      have hite_y : (∑ x : Fin P.C, if x = P.datasetY (B s) then (θ 1).W x j else 0) = (θ 1).W (P.datasetY (B s)) j := by
        rw [Finset.sum_eq_single (P.datasetY (B s)) (fun c _ hc => ite_eq_right hc) (fun h => absurd (Finset.mem_univ _) h), ite_eq_left rfl]
      change -(∑ x : Fin P.C, vanillaSoftmax (vanillaLogits P.modelConfig θ (P.datasetX (B s))) x * (θ 1).W x j - ∑ x : Fin P.C, if x = P.datasetY (B s) then (θ 1).W x j else 0) = _
      rw [hite_y, neg_sub]
    · rw [ite_eq_right h, ite_eq_right h, neg_zero]
lemma sharedNegDa0_eq (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (i : Fin P.n) (j : Fin P.m) :
    let u := P.unitClass j; let p := vanillaSoftmax (vanillaLogits P.modelConfig θ (P.datasetX i))
    let p_opp := ∑ k ∈ Finset.univ.filter (fun k : Fin P.C => (k.val < P.k_sib) ≠ (u.val < P.k_sib)), p k
    sharedNegDa0 P θ i j = 2 * (P.A0_t / (P.q_rep : ℝ)) * (p_opp - if (P.datasetY i).val < P.k_sib ↔ u.val < P.k_sib then 0 else 1) +
      (P.B0_t / (P.q_rep : ℝ)) * ((if P.datasetY i = u then 1 else if P.datasetY i = P.siblingPartner u then -1 else 0) - (p u - p (P.siblingPartner u))) := by
  intro u p_orig p_opp; dsimp only [p_orig] at *; let p : Fin P.C → ℝ := vanillaSoftmax (vanillaLogits P.modelConfig θ (P.datasetX i))
  have hsum1 : ∑ c : Fin P.C, p c = 1 := (vanillaCELoss_properties (vanillaLogits P.modelConfig θ (P.datasetX i)) (P.datasetY i)).2.1.2
  have hdec : ∀ c : Fin P.C, (P.initParams 1).W c j = (P.A0_t / (P.q_rep : ℝ)) * (if c.val < P.k_sib ↔ u.val < P.k_sib then 1 else -1) + (P.B0_t / (P.q_rep : ℝ)) * (if c = u then 1 else if c = P.siblingPartner u then -1 else 0) := fun c => by
    have hr : (P.initParams 1).W c j = P.initW1Entry c j := rfl; rw [hr]; unfold SharedTwoStageParams.initW1Entry; dsimp only [u]
    by_cases hs : c.val < P.k_sib ↔ (P.unitClass j).val < P.k_sib
    · rw [ite_eq_left hs, ite_eq_left hs]; by_cases h1 : c = P.unitClass j
      · rw [ite_eq_left h1, ite_eq_left h1]; ring
      · rw [ite_eq_right h1, ite_eq_right h1]; by_cases h2 : c = P.siblingPartner (P.unitClass j) <;> [ (rw [ite_eq_left h2, ite_eq_left h2]; ring); (rw [ite_eq_right h2, ite_eq_right h2]; ring) ]
    · rw [ite_eq_right hs, ite_eq_right hs, ite_eq_right (fun (hc : c = P.unitClass j) => hs (hc ▸ Iff.rfl)), ite_eq_right (fun (hc : c = P.siblingPartner (P.unitClass j)) => hs (hc ▸ P.siblingPartner_superclass (P.unitClass j)))]; ring
  have hS1_pt : ∀ c : Fin P.C, p c * (if c.val < P.k_sib ↔ u.val < P.k_sib then (1 : ℝ) else -1) = p c - if (c.val < P.k_sib) ≠ (u.val < P.k_sib) then 2 * p c else 0 := fun c => by
    by_cases hs : c.val < P.k_sib ↔ u.val < P.k_sib <;> [rw [ite_eq_left hs, ite_eq_right (by simpa using hs)]; rw [ite_eq_right hs, ite_eq_left (by simpa using hs)]] <;> ring
  have hS1 : ∑ c : Fin P.C, p c * (if c.val < P.k_sib ↔ u.val < P.k_sib then (1 : ℝ) else -1) = 1 - 2 * p_opp := by
    rw [Finset.sum_congr rfl fun c _ => hS1_pt c, Finset.sum_sub_distrib, hsum1, ← Finset.sum_filter, ← Finset.mul_sum]; rfl
  have hS2_pt : ∀ c : Fin P.C, p c * (if c = u then (1 : ℝ) else if c = P.siblingPartner u then -1 else 0) = (if c = u then p u else 0) - (if c = P.siblingPartner u then p (P.siblingPartner u) else 0) := fun c => by
    by_cases h1 : c = u
    · rw [h1, ite_eq_left rfl, ite_eq_left rfl, ite_eq_right (P.siblingPartner_ne u).symm]; ring
    · rw [ite_eq_right h1, ite_eq_right h1]; by_cases h2 : c = P.siblingPartner u
      · rw [h2, ite_eq_left rfl, ite_eq_left rfl]; ring
      · rw [ite_eq_right h2, ite_eq_right h2]; ring
  have hS2 : ∑ c : Fin P.C, p c * (if c = u then (1 : ℝ) else if c = P.siblingPartner u then -1 else 0) = p u - p (P.siblingPartner u) := by
    rw [Finset.sum_congr rfl fun c _ => hS2_pt c, Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.sum_ite_eq', ite_eq_left (Finset.mem_univ _), ite_eq_left (Finset.mem_univ _)]
  have hsum_dec : ∑ c : Fin P.C, p c * (P.initParams 1).W c j = (P.A0_t / (P.q_rep : ℝ)) * (1 - 2 * p_opp) + (P.B0_t / (P.q_rep : ℝ)) * (p u - p (P.siblingPartner u)) := by
    calc ∑ c : Fin P.C, p c * (P.initParams 1).W c j
        = ∑ c : Fin P.C, (p c * ((P.A0_t / (P.q_rep : ℝ)) * if c.val < P.k_sib ↔ u.val < P.k_sib then 1 else -1) + p c * ((P.B0_t / (P.q_rep : ℝ)) * if c = u then 1 else if c = P.siblingPartner u then -1 else 0)) := Finset.sum_congr rfl fun c _ => by rw [hdec c, mul_add]
      _ = (P.A0_t / (P.q_rep : ℝ)) * ∑ c : Fin P.C, p c * (if c.val < P.k_sib ↔ u.val < P.k_sib then 1 else -1) + (P.B0_t / (P.q_rep : ℝ)) * ∑ c : Fin P.C, p c * (if c = u then 1 else if c = P.siblingPartner u then -1 else 0) := by
          rw [Finset.sum_add_distrib, Finset.mul_sum, Finset.mul_sum]; congr 1 <;> exact Finset.sum_congr rfl fun c _ => by ring
      _ = _ := by rw [hS1, hS2]
  dsimp only [sharedNegDa0]; change (P.initParams 1).W (P.datasetY i) j - ∑ c : Fin P.C, p c * (P.initParams 1).W c j =
    2 * (P.A0_t / (P.q_rep : ℝ)) * (p_opp - if (P.datasetY i).val < P.k_sib ↔ u.val < P.k_sib then 0 else 1) + (P.B0_t / (P.q_rep : ℝ)) * ((if P.datasetY i = u then 1 else if P.datasetY i = P.siblingPartner u then -1 else 0) - (p u - p (P.siblingPartner u)))
  rw [hdec (P.datasetY i), hsum_dec]; split_ifs <;> ring
private lemma shared_datasetX_id_col (P : SharedTwoStageParams) (s i : Fin P.n) :
    P.datasetX s ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩ =
      if s = i then (if i.val < P.n_clean then P.ε_cl else P.r_id) else 0 := by
  dsimp [SharedTwoStageParams.datasetX]; rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]
  by_cases hs : s = i <;> [(subst hs; rw [ite_eq_left rfl, ite_eq_left rfl]); rw [ite_eq_right hs, ite_eq_right (fun h => hs (Fin.ext (by omega)))]]
lemma shared_pre_decomp (P : SharedTwoStageParams) (hσ : 0 < P.σ_w) (hsp : 0 ≤ P.ε_span)
    (hA0 : 0 ≤ P.A0_t) (hB0 : 0 ≤ P.B0_t) (hα : 0 ≤ P.α) (hα1 : P.α ≤ 1)
    (hε : 0 ≤ P.ε_cl) (hε1 : P.ε_cl ≤ 1 / 2) (hr : 0 ≤ P.r_id) (hr1 : P.r_id ≤ 1 / 2)
    (N_tot : ℕ) (hη : 0 < P.η) (hη_bd : 2 * (N_tot : ℝ) * P.η ≤ 1 / 2) {ε_B δ_no : ℝ}
    (ω : Fin N_tot → (Fin P.m_b → Fin P.n)) (hω : ω ∈ sharedGoodBatches P N_tot ε_B δ_no)
    (t : ℕ) (ht : t ≤ N_tot) (j : Fin P.m) (i : Fin P.n) (hsame : P.isPlusUnit j = P.isPlusSample i) :
    let θ := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht; let u := P.unitClass j
    let base := sharedWCoarse P θ j + if i.val < P.n_clean then
      (if P.datasetY i = u then (P.α / 2) * sharedWFineOwn P θ j else if P.datasetY i = P.siblingPartner u then -(P.α / 2) * sharedWFineOwn P θ j
      else (P.α / 2) * sharedClassSign (P.datasetY i) * (θ 0).W j ⟨sharedPairColOfClass P (P.datasetY i), by have := (sharedPairColOfClass_bounds P (P.datasetY i)).2; dsimp [SharedTwoStageParams.d]; omega⟩) else 0
    (i.val < P.n_clean → |sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j - base| ≤ ratchetErrPreClean P N_tot ε_B) ∧
    (P.n_clean ≤ i.val → |sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j - sharedWCoarse P θ j| ≤ P.ε_span * P.r_id + (t : ℝ) * ratchetStepIdNoisy P N_tot δ_no * P.r_id) := by
  intro θ u base
  let c0 : Fin P.d := ⟨0, P.hd_pos⟩; let c1 : Fin P.d := ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩
  let cId : Fin P.d := ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩
  have hcol01 : (θ 0).W j c0 * P.datasetX i c0 + (θ 0).W j c1 * P.datasetX i c1 = sharedWCoarse P θ j := by
    dsimp only [SharedTwoStageParams.datasetX, sharedWCoarse, c0, c1]
    rw [ite_eq_left (rfl : (0 : ℕ) = 0), ite_eq_right (by omega : (1 : ℕ) ≠ 0), ite_eq_left (rfl : (1 : ℕ) = 1), ← hsame]; cases P.isPlusUnit j <;> simp <;> ring
  have hid_bd := (shared_tight_two_scale_envelope P hσ.le hsp hA0 hB0 hα hα1 hε hε1 hr hr1 hη N_tot hη_bd ω hω t ht).2.2 j i
  have hinit_sp : ∀ col : Fin P.d, 2 ≤ col.val → |(P.initParams 0).W j col| ≤ P.ε_span := fun col hc => by
    have hr0' : (P.initParams 0).W j col = if col.val = 0 then (if P.isPlusUnit j then 3 * P.σ_w else -3 * P.σ_w) else if col.val = 1 then 2 * P.σ_w else if P.spanUnitIdx (col.val - 2) = j.val then P.ε_span else 0 := rfl
    rw [hr0', ite_eq_right (by omega), ite_eq_right (by omega)]; split_ifs <;> [ (rw [abs_of_nonneg hsp]); (rw [abs_zero]; exact hsp) ]
  have hid_bd' : |(θ 0).W j cId - (P.initParams 0).W j cId| ≤ (t : ℝ) * (if i.val < P.n_clean then ratchetStepIdClean P N_tot ε_B else ratchetStepIdNoisy P N_tot δ_no) := hid_bd
  have hid_init : |(θ 0).W j cId| ≤ P.ε_span + (t : ℝ) * (if i.val < P.n_clean then ratchetStepIdClean P N_tot ε_B else ratchetStepIdNoisy P N_tot δ_no) := by
    dsimp only [θ] at hid_bd' ⊢; exact abs_le.mpr ⟨by linarith [(abs_le.mp hid_bd').1, (abs_le.mp (hinit_sp cId (by dsimp [cId]; omega))).1], by linarith [(abs_le.mp hid_bd').2, (abs_le.mp (hinit_sp cId (by dsimp [cId]; omega))).2]⟩
  have hzero_col : ∀ col : Fin P.d, col.val ≠ 0 → col.val ≠ 1 → (col.val < 2 + P.k_sib → ¬ (i.val < P.n_clean ∧ col.val = sharedPairColOfClass P (P.datasetY i))) → col.val ≠ 2 + P.k_sib + i.val → P.datasetX i col = 0 := fun col h0 h1 hp hid => by
    dsimp [SharedTwoStageParams.datasetX]; rw [ite_eq_right h0, ite_eq_right h1]; by_cases hk : col.val < 2 + P.k_sib
    · rw [ite_eq_left hk]; by_cases hcl : i.val < P.n_clean
      · rw [ite_eq_left hcl]; exact ite_eq_right fun h => hp hk ⟨hcl, by simpa [SharedTwoStageParams.datasetY, hcl, sharedPairColOfClass] using h⟩
      · rw [ite_eq_right hcl]
    · rw [ite_eq_right hk, ite_eq_right hid]
  constructor
  · intro hcl; let cP : Fin P.d := ⟨sharedPairColOfClass P (P.datasetY i), by have := (sharedPairColOfClass_bounds P (P.datasetY i)).2; dsimp [SharedTwoStageParams.d]; omega⟩
    have hsub : sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j = ∑ col ∈ ({c0, c1, cP, cId} : Finset (Fin P.d)), (θ 0).W j col * P.datasetX i col := by
      unfold sharedUnitPre; symm; refine Finset.sum_subset (Finset.subset_univ _) fun col _ hnot => ?_
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or, Fin.ext_iff] at hnot
      rw [hzero_col col hnot.1 hnot.2.1 (fun _ ⟨_, hc⟩ => hnot.2.2.1 hc) hnot.2.2.2, mul_zero]
    have hPc := sharedPairColOfClass_bounds P (P.datasetY i)
    have h_step : sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j = sharedWCoarse P θ j + (θ 0).W j cP * P.datasetX i cP + (θ 0).W j cId * P.datasetX i cId := by
      rw [hsub, Finset.sum_insert (by simp [c0, c1, cP, cId, Fin.ext_iff]; omega), Finset.sum_insert (by simp [c1, cP, cId, Fin.ext_iff]; omega), Finset.sum_insert (by simp [cP, cId, Fin.ext_iff]; omega), Finset.sum_singleton, ← add_assoc, ← add_assoc]
      exact congrArg (· + (θ 0).W j cP * P.datasetX i cP + (θ 0).W j cId * P.datasetX i cId) hcol01
    have hX_P : P.datasetX i cP = sharedClassSign (P.datasetY i) * (P.α / 2) := by
      dsimp only [SharedTwoStageParams.datasetX, cP]; rw [ite_eq_right (by have := hPc.1; omega), ite_eq_right (by have := hPc.1; omega), ite_eq_left hPc.2, ite_eq_left hcl]
      simp only [SharedTwoStageParams.datasetY, hcl, ↓reduceDIte, sharedPairColOfClass, sharedClassSign, ↓reduceIte]; split_ifs <;> ring
    have hP_eq : (θ 0).W j cP * P.datasetX i cP = (if P.datasetY i = u then (P.α / 2) * sharedWFineOwn P θ j else if P.datasetY i = P.siblingPartner u then -(P.α / 2) * sharedWFineOwn P θ j else (P.α / 2) * sharedClassSign (P.datasetY i) * (θ 0).W j cP) := by
      let w_u : Fin P.d := ⟨sharedPairColOfClass P (P.unitClass j), by have := (sharedPairColOfClass_bounds P (P.unitClass j)).2; dsimp [SharedTwoStageParams.d]; omega⟩
      rw [hX_P]; by_cases h1 : P.datasetY i = u
      · rw [ite_eq_left h1]; dsimp only [sharedWFineOwn]; have hcol_eq : cP = w_u := Fin.ext (by dsimp only [cP, w_u]; rw [h1])
        rw [hcol_eq, h1]; change (θ 0).W j w_u * (sharedClassSign (P.unitClass j) * (P.α / 2)) = (P.α / 2) * (sharedClassSign (P.unitClass j) * (θ 0).W j w_u); ring
      · rw [ite_eq_right h1]; by_cases h2 : P.datasetY i = P.siblingPartner u
        · rw [ite_eq_left h2]; have hpc : sharedPairColOfClass P (P.siblingPartner u) = sharedPairColOfClass P u := (sharedPairColOfClass_eq_iff P _ u).mpr (Or.inr rfl)
          have hsg : sharedClassSign (P.siblingPartner u) = -sharedClassSign u := by dsimp [sharedClassSign, SharedTwoStageParams.siblingPartner]; split_ifs <;> first | omega | ring
          have hcol_eq : cP = w_u := Fin.ext (by dsimp only [cP, w_u]; rw [h2, hpc]); rw [hcol_eq, h2, hsg]; dsimp only [sharedWFineOwn, u]
          change (θ 0).W j w_u * (-sharedClassSign (P.unitClass j) * (P.α / 2)) = -(P.α / 2) * (sharedClassSign (P.unitClass j) * (θ 0).W j w_u); ring
        · rw [ite_eq_right h2]; ring
    have hX_id : P.datasetX i cId = P.ε_cl := by rw [shared_datasetX_id_col, ite_eq_left rfl, ite_eq_left hcl]
    have hsum_eq : sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j - base = (θ 0).W j cId * P.ε_cl := by
      dsimp only [base]; rw [h_step, ite_eq_left hcl, hP_eq, hX_id]
      change sharedWCoarse P θ j + (if P.datasetY i = u then (P.α / 2) * sharedWFineOwn P θ j else if P.datasetY i = P.siblingPartner u then -(P.α / 2) * sharedWFineOwn P θ j else (P.α / 2) * sharedClassSign (P.datasetY i) * (θ 0).W j cP) + (θ 0).W j cId * P.ε_cl - (sharedWCoarse P θ j + (if P.datasetY i = u then (P.α / 2) * sharedWFineOwn P θ j else if P.datasetY i = P.siblingPartner u then -(P.α / 2) * sharedWFineOwn P θ j else (P.α / 2) * sharedClassSign (P.datasetY i) * (θ 0).W j cP)) = (θ 0).W j cId * P.ε_cl; ring
    rw [hsum_eq, abs_mul, abs_of_nonneg hε]; rw [ite_eq_left hcl] at hid_init
    by_cases hN : 0 < N_tot
    · have hcl_hi : 0 ≤ ratchetCleanFracHi P ε_B := by
        have hc0 := (abs_le.mp ((Finset.mem_filter.mp hω).2.1 ⟨0, hN⟩ ⟨0, P.hC_pos⟩)).2
        have hcnt : 0 ≤ ((batchCleanClassCount P ⟨0, P.hC_pos⟩ (ω ⟨0, hN⟩) : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹ := by positivity
        dsimp [ratchetCleanFracHi]; linarith
      have hstep_nn : 0 ≤ ratchetStepIdClean P N_tot ε_B := by dsimp [ratchetStepIdClean, ratchetAEff, ratchetATight, ratchetWTight, ratchetW0, ratchetA0]; positivity
      exact (mul_le_mul_of_nonneg_right hid_init hε).trans (by dsimp [ratchetErrPreClean]; nlinarith [le_max_right (P.α / 2) P.ε_cl, mul_le_mul_of_nonneg_right (by exact_mod_cast ht : (t : ℝ) ≤ (N_tot : ℝ)) hstep_nn])
    · have ht0 : t = 0 := by omega
      have hN0 : N_tot = 0 := by omega
      subst ht0; subst hN0; simp only [Nat.cast_zero, zero_mul, add_zero] at hid_init ⊢; dsimp [ratchetErrPreClean]; nlinarith [le_max_right (P.α / 2) P.ε_cl]
  · intro hncl; have hsub : sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j = ∑ col ∈ ({c0, c1, cId} : Finset (Fin P.d)), (θ 0).W j col * P.datasetX i col := by
      unfold sharedUnitPre; symm; refine Finset.sum_subset (Finset.subset_univ _) fun col _ hnot => ?_
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or, Fin.ext_iff] at hnot
      rw [hzero_col col hnot.1 hnot.2.1 (fun _ ⟨h, _⟩ => by omega) hnot.2.2, mul_zero]
    have hX_id : P.datasetX i cId = P.r_id := by rw [shared_datasetX_id_col, ite_eq_left rfl, ite_eq_right (by omega)]
    have h_step : sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j = sharedWCoarse P θ j + (θ 0).W j cId * P.datasetX i cId := by
      rw [hsub, Finset.sum_insert (by simp [c0, c1, cId, Fin.ext_iff]; omega), Finset.sum_insert (by simp [c1, cId, Fin.ext_iff]; omega), Finset.sum_singleton, ← add_assoc]
      exact congrArg (· + (θ 0).W j cId * P.datasetX i cId) hcol01
    rw [h_step, add_sub_cancel_left, hX_id, abs_mul, abs_of_nonneg hr]
    rw [ite_eq_right (by omega)] at hid_init; exact (mul_le_mul_of_nonneg_right hid_init hr).trans_eq (by ring)
lemma shared_wCoarse_step_eq (P : SharedTwoStageParams) (hσ : 0 < P.σ_w) (hsp : 0 ≤ P.ε_span) (hα : 0 ≤ P.α)
    (hε : 0 ≤ P.ε_cl) (hr : 0 ≤ P.r_id) (hgap : P.ε_span * (P.α / 2 + max P.ε_cl P.r_id) < P.σ_w / 2)
    (N_tot : ℕ) (ω : Fin N_tot → (Fin P.m_b → Fin P.n)) (t : ℕ) (ht : t < N_tot) (j : Fin P.m) :
    let θ := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht.le
    let B := ω ⟨t, ht⟩; let θ' := vanillaCESGDStep P.setting B θ
    let pre := sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos
    sharedWCoarse P θ' j - sharedWCoarse P θ j = (P.η / 2) * (P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b,
      if P.isPlusSample (B s) = P.isPlusUnit j ∧ 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0 := by
  intro θ B θ' pre
  let c0 : Fin P.d := ⟨0, P.hd_pos⟩; let c1 : Fin P.d := ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩
  have hsplit : ∀ s : Fin P.m_b, (if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j *
      ((if P.isPlusUnit j then P.datasetX (B s) c0 else -P.datasetX (B s) c0) + P.datasetX (B s) c1) else 0) =
      if P.isPlusSample (B s) = P.isPlusUnit j ∧ 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0 := fun s => by
    by_cases hs : P.isPlusSample (B s) = P.isPlusUnit j
    · by_cases ha : 0 < pre θ (P.datasetX (B s)) j
      · rw [ite_eq_left ha, ite_eq_left (⟨hs, ha⟩ : P.isPlusSample (B s) = P.isPlusUnit j ∧ 0 < pre θ (P.datasetX (B s)) j)]
        dsimp only [SharedTwoStageParams.datasetX, c0, c1]
        rw [ite_eq_left (rfl : (0 : ℕ) = 0), ite_eq_right (by omega : (1 : ℕ) ≠ 0), ite_eq_left (rfl : (1 : ℕ) = 1), hs]; cases P.isPlusUnit j <;> simp <;> ring
      · rw [ite_eq_right ha, ite_eq_right (fun h => ha h.2)]
    · have hneg := (shared_cross_gate_exclusion_all_steps P hσ hsp hα hε hr hgap N_tot ω t ht.le j (B s) (Ne.symm hs)).2
      rw [ite_eq_right (not_lt.mpr hneg.le), ite_eq_right (fun h => hs h.1)]
  have hs0 : (θ' 0).W j ⟨0, P.hd_pos⟩ = _ := shared_w0_step_eq P B θ j ⟨0, P.hd_pos⟩
  have hs1 : (θ' 0).W j ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩ = _ := shared_w0_step_eq P B θ j ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩
  dsimp only [sharedWCoarse]; rw [hs0, hs1]
  cases hp : P.isPlusUnit j
  · simp only [Bool.false_eq_true, ↓reduceIte]
    calc (-((θ 0).W j ⟨0, P.hd_pos⟩ + P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j * P.datasetX (B s) ⟨0, P.hd_pos⟩ else 0)) +
          ((θ 0).W j ⟨1, _⟩ + P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j * P.datasetX (B s) ⟨1, _⟩ else 0))) / 2 -
          (-(θ 0).W j ⟨0, P.hd_pos⟩ + (θ 0).W j ⟨1, _⟩) / 2
        = (P.η / 2) * (P.m_b : ℝ)⁻¹ * ((∑ s, if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j * P.datasetX (B s) ⟨1, _⟩ else 0) -
            (∑ s, if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j * P.datasetX (B s) ⟨0, P.hd_pos⟩ else 0)) := by ring
      _ = _ := by
        rw [← Finset.sum_sub_distrib]; congr 1; refine Finset.sum_congr rfl fun s _ => ?_
        have hs := hsplit s; simp only [hp, Bool.false_eq_true, ↓reduceIte, c0, c1] at hs; rw [← hs]; split_ifs <;> ring
  · simp only [↓reduceIte]
    calc (((θ 0).W j ⟨0, P.hd_pos⟩ + P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j * P.datasetX (B s) ⟨0, P.hd_pos⟩ else 0)) +
          ((θ 0).W j ⟨1, _⟩ + P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j * P.datasetX (B s) ⟨1, _⟩ else 0))) / 2 -
          ((θ 0).W j ⟨0, P.hd_pos⟩ + (θ 0).W j ⟨1, _⟩) / 2
        = (P.η / 2) * (P.m_b : ℝ)⁻¹ * ((∑ s, if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j * P.datasetX (B s) ⟨0, P.hd_pos⟩ else 0) +
            (∑ s, if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j * P.datasetX (B s) ⟨1, _⟩ else 0)) := by ring
      _ = _ := by
        rw [← Finset.sum_add_distrib]; congr 1; refine Finset.sum_congr rfl fun s _ => ?_
        have hs := hsplit s; simp only [hp, ↓reduceIte, c0, c1] at hs; rw [← hs]; split_ifs <;> ring
lemma shared_pairCol_step_eq (P : SharedTwoStageParams) (B : Fin P.m_b → Fin P.n) (θ : VanillaParams P.modelConfig)
    (j : Fin P.m) (v : Fin P.C) :
    let θ' := vanillaCESGDStep P.setting B θ
    let col : Fin P.d := ⟨sharedPairColOfClass P v, by have := (sharedPairColOfClass_bounds P v).2; dsimp [SharedTwoStageParams.d]; omega⟩
    let pre := sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos
    sharedClassSign v * (θ' 0).W j col - sharedClassSign v * (θ 0).W j col =
      P.η * (P.α / 2) * (P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b,
        if (B s).val < P.n_clean ∧ (P.datasetY (B s) = v ∨ P.datasetY (B s) = P.siblingPartner v) ∧
            0 < pre θ (P.datasetX (B s)) j then
          (if P.datasetY (B s) = v then 1 else -1) * sharedNegDa P θ (B s) j else 0 := by
  intro θ' col pre; rw [shared_w0_step_eq P B θ j col]; dsimp only [pre]
  have hPc := sharedPairColOfClass_bounds P v
  calc sharedClassSign v * ((θ 0).W j col + P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, if 0 < sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j * P.datasetX (B s) col else 0)) -
        sharedClassSign v * (θ 0).W j col
      = P.η * (P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b, sharedClassSign v *
          (if 0 < sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j * P.datasetX (B s) col else 0) := by
        rw [← Finset.mul_sum]; ring
    _ = _ := by
      rw [show P.η * (P.α / 2) * (P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b,
            (if (B s).val < P.n_clean ∧ (P.datasetY (B s) = v ∨ P.datasetY (B s) = P.siblingPartner v) ∧
                0 < sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX (B s)) j then
              (if P.datasetY (B s) = v then 1 else -1) * sharedNegDa P θ (B s) j else 0) =
          P.η * (P.m_b : ℝ)⁻¹ * ((P.α / 2) * ∑ s : Fin P.m_b,
            (if (B s).val < P.n_clean ∧ (P.datasetY (B s) = v ∨ P.datasetY (B s) = P.siblingPartner v) ∧
                0 < sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX (B s)) j then
              (if P.datasetY (B s) = v then 1 else -1) * sharedNegDa P θ (B s) j else 0)) by ring]
      congr 1; rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun s _ => ?_
      by_cases hcl : (B s).val < P.n_clean
      · have hX : P.datasetX (B s) col = if P.datasetY (B s) = v ∨ P.datasetY (B s) = P.siblingPartner v then
            sharedClassSign (P.datasetY (B s)) * (P.α / 2) else 0 := by
          have hp_eq : (let c := (B s).val / P.q_clean; if c < P.k_sib then 2 + c / 2 else 2 + P.k_half + (c - P.k_sib) / 2) =
              sharedPairColOfClass P (P.datasetY (B s)) := by simp [SharedTwoStageParams.datasetY, hcl, sharedPairColOfClass]
          dsimp only [SharedTwoStageParams.datasetX, col]; rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left hPc.2, ite_eq_left hcl, hp_eq]
          by_cases hpair : P.datasetY (B s) = v ∨ P.datasetY (B s) = P.siblingPartner v
          · rw [ite_eq_left ((sharedPairColOfClass_eq_iff P (P.datasetY (B s)) v).mpr hpair |>.symm), ite_eq_left hpair]
            simp [SharedTwoStageParams.datasetY, hcl, sharedClassSign]
          · rw [ite_eq_right (fun h => hpair ((sharedPairColOfClass_eq_iff P (P.datasetY (B s)) v).mp h.symm)), ite_eq_right hpair]
        rw [hX]
        by_cases hpair : P.datasetY (B s) = v ∨ P.datasetY (B s) = P.siblingPartner v
        · rw [ite_eq_left hpair]
          have hsg : sharedClassSign v * sharedClassSign (P.datasetY (B s)) = if P.datasetY (B s) = v then 1 else -1 := by
            rcases hpair with hv | hsib
            · rw [hv, ite_eq_left rfl]; dsimp [sharedClassSign]; split_ifs <;> ring
            · rw [hsib, ite_eq_right (P.siblingPartner_ne v)]; dsimp [sharedClassSign, SharedTwoStageParams.siblingPartner]; split_ifs <;> [omega; ring; ring; omega]
          by_cases ha : 0 < sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX (B s)) j
          · rw [ite_eq_left ha, ite_eq_left ⟨hcl, hpair, ha⟩, ← hsg]; ring
          · rw [ite_eq_right ha, ite_eq_right (fun h => ha h.2.2), mul_zero, mul_zero]
        · simp [hpair]
      · have hX0 : P.datasetX (B s) col = 0 := by
          dsimp only [SharedTwoStageParams.datasetX, col]; rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left hPc.2, ite_eq_right hcl]
        rw [hX0]; simp [hcl]
lemma shared_wFineOwn_step_eq (P : SharedTwoStageParams) (B : Fin P.m_b → Fin P.n) (θ : VanillaParams P.modelConfig) (j : Fin P.m) :
    let θ' := vanillaCESGDStep P.setting B θ; let u := P.unitClass j
    let pre := sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos
    sharedWFineOwn P θ' j - sharedWFineOwn P θ j =
      P.η * (P.α / 2) * (P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b,
        if (B s).val < P.n_clean ∧ (P.datasetY (B s) = u ∨ P.datasetY (B s) = P.siblingPartner u) ∧
            0 < pre θ (P.datasetX (B s)) j then
          (if P.datasetY (B s) = u then 1 else -1) * sharedNegDa P θ (B s) j else 0 :=
  shared_pairCol_step_eq P B θ j (P.unitClass j)
private lemma shared_sameSup_card (P : SharedTwoStageParams) (b : Bool) :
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
private lemma shared_initW1_diff_sum_eq (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (x : Fin P.d → ℝ) (c₁ c₂ : Fin P.C) :
    sharedInitW1Logits P θ x c₁ - sharedInitW1Logits P θ x c₂ =
      ∑ u : Fin P.C, ((if c₁.val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) +
        (if c₁ = u then P.B0_t else if c₁ = P.siblingPartner u then -P.B0_t else 0) -
        ((if c₂.val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) +
          (if c₂ = u then P.B0_t else if c₂ = P.siblingPartner u then -P.B0_t else 0))) *
        ((P.q_rep : ℝ)⁻¹ * ∑ j ∈ sharedClassUnits P u, relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ x j)) := by
  rw [sharedInitW1Logits, sharedInitW1Logits, ← Finset.sum_sub_distrib, ← Finset.sum_fiberwise_of_maps_to (g := P.unitClass) (fun _ _ => Finset.mem_univ _)]
  refine Finset.sum_congr rfl fun u _ => ?_
  dsimp [sharedClassUnits]; rw [← mul_assoc, Finset.mul_sum]; refine Finset.sum_congr rfl fun j hj => ?_
  have hu : P.unitClass j = u := (Finset.mem_filter.mp hj).2
  have hw : ∀ c : Fin P.C, (P.initParams 1).W c j = ((if c.val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) +
      (if c = u then P.B0_t else if c = P.siblingPartner u then -P.B0_t else 0)) * (P.q_rep : ℝ)⁻¹ := fun c => by
    have hr : (P.initParams 1).W c j = P.initW1Entry c j := rfl
    rw [hr]; unfold SharedTwoStageParams.initW1Entry; rw [hu]
    by_cases hs : c.val < P.k_sib ↔ u.val < P.k_sib
    · rw [ite_eq_left hs, ite_eq_left hs]; by_cases h1 : c = u
      · rw [ite_eq_left h1, ite_eq_left h1]; ring
      · rw [ite_eq_right h1, ite_eq_right h1]; by_cases h2 : c = P.siblingPartner u <;> [ (rw [ite_eq_left h2, ite_eq_left h2]; ring); (rw [ite_eq_right h2, ite_eq_right h2]; ring) ]
    · rw [ite_eq_right hs, ite_eq_right hs, ite_eq_right (fun (hc : c = u) => hs (hc ▸ Iff.rfl)), ite_eq_right (fun (hc : c = P.siblingPartner u) => hs (hc ▸ P.siblingPartner_superclass u))]; ring
  rw [hw c₁, hw c₂]; ring
lemma shared_siblingPartner_involutive (P : SharedTwoStageParams) (c : Fin P.C) :
    P.siblingPartner (P.siblingPartner c) = c := by ext; dsimp [SharedTwoStageParams.siblingPartner]; split_ifs <;> omega
lemma shared_clean_initW1_logit_gaps (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig)
    (hA0 : 0 ≤ P.A0_t) (hB0 : 0 ≤ P.B0_t) (hBA : P.B0_t ≤ P.A0_t)
    {i : Fin P.n} (hi : i.val < P.n_clean) {po_lo po_hi ps_lo ps_hi poth_lo poth_hi : ℝ}
    (hcross : ∀ j : Fin P.m, P.isPlusUnit j ≠ P.isPlusSample i → relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) = 0)
    (hown : ∀ j : Fin P.m, P.unitClass j = P.datasetY i → po_lo ≤ relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) ∧ relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) ≤ po_hi)
    (hsib : ∀ j : Fin P.m, P.unitClass j = P.siblingPartner (P.datasetY i) → ps_lo ≤ relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) ∧ relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) ≤ ps_hi)
    (hoth : ∀ j : Fin P.m, P.isPlusUnit j = P.isPlusSample i → P.unitClass j ≠ P.datasetY i → P.unitClass j ≠ P.siblingPartner (P.datasetY i) →
      poth_lo ≤ relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) ∧ relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) ≤ poth_hi) :
    let y := P.datasetY i; let z0 := sharedInitW1Logits P θ (P.datasetX i)
    (∀ k : Fin P.C, (k.val < P.k_sib) ≠ (y.val < P.k_sib) →
      (2 * P.A0_t + P.B0_t) * po_lo + (2 * P.A0_t - P.B0_t) * ps_lo + ((P.k_sib - 2 : ℕ) : ℝ) * (2 * P.A0_t) * poth_lo ≤ z0 y - z0 k ∧
      z0 y - z0 k ≤ (2 * P.A0_t + P.B0_t) * po_hi + (2 * P.A0_t - P.B0_t) * ps_hi + ((P.k_sib - 2 : ℕ) : ℝ) * (2 * P.A0_t) * poth_hi) ∧
    (2 * P.B0_t * (po_lo - ps_hi) ≤ z0 y - z0 (P.siblingPartner y) ∧ z0 y - z0 (P.siblingPartner y) ≤ 2 * P.B0_t * (po_hi - ps_lo)) ∧
    (∀ v : Fin P.C, (v.val < P.k_sib) = (y.val < P.k_sib) → v ≠ y → v ≠ P.siblingPartner y →
      P.B0_t * (po_lo - ps_hi - (poth_hi - poth_lo)) ≤ z0 y - z0 v ∧
      z0 y - z0 v ≤ P.B0_t * (po_hi - ps_lo + (poth_hi - poth_lo)) ∧
      |z0 v - z0 (P.siblingPartner v)| ≤ 2 * P.B0_t * (poth_hi - poth_lo)) := by
  intro y z0; have hq : (0 : ℝ) < (P.q_rep : ℝ) := Nat.cast_pos.mpr (by have := P.hq_rep; omega)
  let μ : Fin P.C → ℝ := fun u => (P.q_rep : ℝ)⁻¹ * ∑ j ∈ sharedClassUnits P u, relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j)
  have hy_pl : decide (y.val < P.k_sib) = P.isPlusSample i := by simp [y, SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hi]
  have hμ_opp : ∀ u : Fin P.C, ¬ (u.val < P.k_sib ↔ y.val < P.k_sib) → μ u = 0 := fun u hu => by
    dsimp [μ]; rw [Finset.sum_eq_zero fun j hj => hcross j (by rw [SharedTwoStageParams.isPlusUnit, (Finset.mem_filter.mp hj).2, ← hy_pl]; simpa using hu), mul_zero]
  have havg_bd : ∀ (u : Fin P.C) {lo hi : ℝ}, (∀ j ∈ sharedClassUnits P u, lo ≤ relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) ∧ relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) ≤ hi) → lo ≤ μ u ∧ μ u ≤ hi := fun u {lo hi} h => by
    have hcard : ((sharedClassUnits P u).card : ℝ) = (P.q_rep : ℝ) := by exact_mod_cast sharedClassUnits_card P u
    refine ⟨?_, ?_⟩
    · rw [← inv_mul_cancel_left₀ hq.ne' lo]; refine mul_le_mul_of_nonneg_left ?_ (inv_nonneg.mpr hq.le)
      rw [← hcard, ← nsmul_eq_mul, ← Finset.sum_const]; exact Finset.sum_le_sum fun j hj => (h j hj).1
    · rw [← inv_mul_cancel_left₀ hq.ne' hi]; refine mul_le_mul_of_nonneg_left ?_ (inv_nonneg.mpr hq.le)
      rw [← hcard, ← nsmul_eq_mul, ← Finset.sum_const]; exact Finset.sum_le_sum fun j hj => (h j hj).2
  have hμ_y : po_lo ≤ μ y ∧ μ y ≤ po_hi := havg_bd y fun j hj => hown j (Finset.mem_filter.mp hj).2
  have hμ_s : ps_lo ≤ μ (P.siblingPartner y) ∧ μ (P.siblingPartner y) ≤ ps_hi := havg_bd _ fun j hj => hsib j (Finset.mem_filter.mp hj).2
  have hμ_o : ∀ u : Fin P.C, (u.val < P.k_sib ↔ y.val < P.k_sib) → u ≠ y → u ≠ P.siblingPartner y → poth_lo ≤ μ u ∧ μ u ≤ poth_hi := fun u hu h1 h2 =>
    havg_bd u fun j hj => by have huj := (Finset.mem_filter.mp hj).2; exact hoth j (by rw [SharedTwoStageParams.isPlusUnit, huj, ← hy_pl]; simpa using hu) (huj ▸ h1) (huj ▸ h2)
  have hsy_ne : P.siblingPartner y ≠ y := P.siblingPartner_ne y
  have hsy_sup : (P.siblingPartner y).val < P.k_sib ↔ y.val < P.k_sib := P.siblingPartner_superclass y
  let S_same := Finset.univ.filter fun u : Fin P.C => decide (u.val < P.k_sib) = decide (y.val < P.k_sib)
  let S_oth := (S_same.erase y).erase (P.siblingPartner y)
  have hy_mem : y ∈ S_same := Finset.mem_filter.mpr ⟨Finset.mem_univ y, rfl⟩
  have hcard_oth : S_oth.card = P.k_sib - 2 := by
    rw [Finset.card_erase_of_mem (Finset.mem_erase.mpr ⟨hsy_ne, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simpa using hsy_sup⟩⟩), Finset.card_erase_of_mem hy_mem, shared_sameSup_card]; omega
  have hpair : ∀ c : Fin P.C, z0 c - z0 (P.siblingPartner c) = 2 * P.B0_t * (μ c - μ (P.siblingPartner c)) := fun c => by
    rw [shared_initW1_diff_sum_eq]
    let F : Fin P.C → ℝ := fun u => ((if c.val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) + (if c = u then P.B0_t else if c = P.siblingPartner u then -P.B0_t else 0) - ((if (P.siblingPartner c).val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) + (if P.siblingPartner c = u then P.B0_t else if P.siblingPartner c = P.siblingPartner u then -P.B0_t else 0))) * μ u
    have hsub : ∑ u : Fin P.C, F u = ∑ u ∈ ({c, P.siblingPartner c} : Finset (Fin P.C)), F u := by
      symm; refine Finset.sum_subset (Finset.subset_univ _) fun u _ hnot => ?_; simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hnot
      have h1 : (P.siblingPartner c).val < P.k_sib ↔ c.val < P.k_sib := P.siblingPartner_superclass c
      have h2 : c ≠ P.siblingPartner u := fun h => hnot.2 (by have := congrArg P.siblingPartner h; simpa [shared_siblingPartner_involutive] using this.symm)
      have h3 : P.siblingPartner c ≠ P.siblingPartner u := fun h => hnot.1 (by have := congrArg P.siblingPartner h; simpa [shared_siblingPartner_involutive] using this.symm)
      dsimp only [F]; rw [ite_eq_right (Ne.symm hnot.1), ite_eq_right h2, ite_eq_right (Ne.symm hnot.2), ite_eq_right h3]
      by_cases hs : c.val < P.k_sib ↔ u.val < P.k_sib <;> [rw [ite_eq_left hs, ite_eq_left (h1.trans hs)]; rw [ite_eq_right hs, ite_eq_right (fun h => hs (h1.symm.trans h))]] <;> ring
    change ∑ u : Fin P.C, F u = _; rw [hsub, Finset.sum_pair (P.siblingPartner_ne c).symm]; dsimp only [F]
    have hc_sup := P.siblingPartner_superclass c; have hc_ne := P.siblingPartner_ne c
    simp only [shared_siblingPartner_involutive, hc_sup, iff_self, hc_ne, hc_ne.symm, ↓reduceIte]; ring
  refine ⟨fun k hk => ?_, ?_, fun v hv hvy hvsy => ?_⟩
  · have hk_iff : ¬ (k.val < P.k_sib ↔ y.val < P.k_sib) := fun h => hk (propext h)
    have hsum : z0 y - z0 k = (2 * P.A0_t + P.B0_t) * μ y + (2 * P.A0_t - P.B0_t) * μ (P.siblingPartner y) + ∑ u ∈ S_oth, (2 * P.A0_t) * μ u := by
      rw [shared_initW1_diff_sum_eq]
      let F1 : Fin P.C → ℝ := fun u => ((if y.val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) + (if y = u then P.B0_t else if y = P.siblingPartner u then -P.B0_t else 0) - ((if k.val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) + (if k = u then P.B0_t else if k = P.siblingPartner u then -P.B0_t else 0))) * μ u
      have hsub : ∑ u : Fin P.C, F1 u = ∑ u ∈ S_same, F1 u := by
        symm; refine Finset.sum_subset (Finset.subset_univ _) fun u _ hnot => ?_
        dsimp only [F1]; rw [hμ_opp u (fun h => hnot (Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simpa using h⟩)), mul_zero]
      change ∑ u : Fin P.C, F1 u = _
      rw [hsub, ← Finset.add_sum_erase S_same F1 (Finset.mem_filter.mpr ⟨Finset.mem_univ y, rfl⟩),
        ← Finset.add_sum_erase (S_same.erase y) F1 (Finset.mem_erase.mpr ⟨hsy_ne, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simpa using hsy_sup⟩⟩)]
      dsimp only [F1]
      have ht1 : ((if y.val < P.k_sib ↔ y.val < P.k_sib then P.A0_t else -P.A0_t) + (if y = y then P.B0_t else if y = P.siblingPartner y then -P.B0_t else 0) - ((if k.val < P.k_sib ↔ y.val < P.k_sib then P.A0_t else -P.A0_t) + (if k = y then P.B0_t else if k = P.siblingPartner y then -P.B0_t else 0))) = 2 * P.A0_t + P.B0_t := by
        rw [ite_eq_left Iff.rfl, ite_eq_left rfl, ite_eq_right hk_iff, ite_eq_right (fun (h : k = y) => hk_iff (h ▸ Iff.rfl)), ite_eq_right (fun (h : k = P.siblingPartner y) => hk_iff (h ▸ hsy_sup))]; ring
      have ht2 : ((if y.val < P.k_sib ↔ (P.siblingPartner y).val < P.k_sib then P.A0_t else -P.A0_t) + (if y = P.siblingPartner y then P.B0_t else if y = P.siblingPartner (P.siblingPartner y) then -P.B0_t else 0) - ((if k.val < P.k_sib ↔ (P.siblingPartner y).val < P.k_sib then P.A0_t else -P.A0_t) + (if k = P.siblingPartner y then P.B0_t else if k = P.siblingPartner (P.siblingPartner y) then -P.B0_t else 0))) = 2 * P.A0_t - P.B0_t := by
        rw [ite_eq_left hsy_sup.symm, ite_eq_right hsy_ne.symm, shared_siblingPartner_involutive, ite_eq_left rfl, ite_eq_right (fun h => hk_iff (h.trans hsy_sup)), ite_eq_right (fun (h : k = P.siblingPartner y) => hk_iff (h ▸ hsy_sup)), ite_eq_right (fun (h : k = y) => hk_iff (h ▸ Iff.rfl))]; ring
      have ht3 : ∀ u ∈ S_oth, ((if y.val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) + (if y = u then P.B0_t else if y = P.siblingPartner u then -P.B0_t else 0) - ((if k.val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) + (if k = u then P.B0_t else if k = P.siblingPartner u then -P.B0_t else 0))) * μ u = (2 * P.A0_t) * μ u := fun u hu => by
        have hu1 : u ≠ P.siblingPartner y := (Finset.mem_erase.mp hu).1
        have hu2 : u ≠ y := (Finset.mem_erase.mp (Finset.mem_erase.mp hu).2).1
        have hus : u.val < P.k_sib ↔ y.val < P.k_sib := by simpa [S_same] using (Finset.mem_filter.mp (Finset.mem_erase.mp (Finset.mem_erase.mp hu).2).2).2
        have hysu : y ≠ P.siblingPartner u := fun h => hu1 (by have := congrArg P.siblingPartner h; simpa [shared_siblingPartner_involutive] using this.symm)
        rw [ite_eq_left hus.symm, ite_eq_right hu2.symm, ite_eq_right hysu, ite_eq_right (fun h => hk_iff (h.trans hus)), ite_eq_right (fun (h : k = u) => hk_iff (h ▸ hus)), ite_eq_right (fun (h : k = P.siblingPartner u) => hk_iff (h ▸ (P.siblingPartner_superclass u).trans hus))]; ring
      rw [ht1, ht2, Finset.sum_congr rfl ht3, add_assoc]
    have hsum_lo : ((P.k_sib - 2 : ℕ) : ℝ) * (2 * P.A0_t) * poth_lo ≤ ∑ u ∈ S_oth, (2 * P.A0_t) * μ u := by
      rw [← hcard_oth, mul_assoc, ← nsmul_eq_mul, ← Finset.sum_const]
      exact Finset.sum_le_sum fun u hu => mul_le_mul_of_nonneg_left (hμ_o u (by simpa [S_same] using (Finset.mem_filter.mp (Finset.mem_erase.mp (Finset.mem_erase.mp hu).2).2).2) (Finset.mem_erase.mp (Finset.mem_erase.mp hu).2).1 (Finset.mem_erase.mp hu).1).1 (by linarith)
    have hsum_hi : ∑ u ∈ S_oth, (2 * P.A0_t) * μ u ≤ ((P.k_sib - 2 : ℕ) : ℝ) * (2 * P.A0_t) * poth_hi := by
      rw [← hcard_oth, mul_assoc, ← nsmul_eq_mul, ← Finset.sum_const]
      exact Finset.sum_le_sum fun u hu => mul_le_mul_of_nonneg_left (hμ_o u (by simpa [S_same] using (Finset.mem_filter.mp (Finset.mem_erase.mp (Finset.mem_erase.mp hu).2).2).2) (Finset.mem_erase.mp (Finset.mem_erase.mp hu).2).1 (Finset.mem_erase.mp hu).1).2 (by linarith)
    rw [hsum]; constructor <;> nlinarith [hμ_y.1, hμ_y.2, hμ_s.1, hμ_s.2]
  · rw [hpair y]; constructor <;> nlinarith [hμ_y.1, hμ_y.2, hμ_s.1, hμ_s.2]
  · have hv_iff : v.val < P.k_sib ↔ y.val < P.k_sib := by simpa using hv
    have hsv_sup : (P.siblingPartner v).val < P.k_sib ↔ y.val < P.k_sib := (P.siblingPartner_superclass v).trans hv_iff
    have hsv_y : P.siblingPartner v ≠ y := fun h => hvsy (by rw [← h, shared_siblingPartner_involutive])
    have hsv_sy : P.siblingPartner v ≠ P.siblingPartner y := fun h => hvy (by have := congrArg P.siblingPartner h; simpa [shared_siblingPartner_involutive] using this)
    have hμ_v := hμ_o v hv_iff hvy hvsy; have hμ_sv := hμ_o (P.siblingPartner v) hsv_sup hsv_y hsv_sy
    have heq_yv : z0 y - z0 v = P.B0_t * (μ y - μ (P.siblingPartner y) - μ v + μ (P.siblingPartner v)) := by
      rw [shared_initW1_diff_sum_eq]
      let Q : Finset (Fin P.C) := {y, P.siblingPartner y, v, P.siblingPartner v}
      let F2 : Fin P.C → ℝ := fun u => ((if y.val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) + (if y = u then P.B0_t else if y = P.siblingPartner u then -P.B0_t else 0) - ((if v.val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) + (if v = u then P.B0_t else if v = P.siblingPartner u then -P.B0_t else 0))) * μ u
      have hsub : ∑ u : Fin P.C, F2 u = ∑ u ∈ Q, F2 u := by
        symm; refine Finset.sum_subset (Finset.subset_univ _) fun u _ hnot => ?_; dsimp only [F2]
        simp only [Q, Finset.mem_insert, Finset.mem_singleton, not_or] at hnot
        have hysu : y ≠ P.siblingPartner u := fun h => hnot.2.1 (by have := congrArg P.siblingPartner h; simpa [shared_siblingPartner_involutive] using this.symm)
        have hvsu : v ≠ P.siblingPartner u := fun h => hnot.2.2.2 (by have := congrArg P.siblingPartner h; simpa [shared_siblingPartner_involutive] using this.symm)
        rw [ite_eq_right (Ne.symm hnot.1), ite_eq_right hysu, ite_eq_right (Ne.symm hnot.2.2.1), ite_eq_right hvsu]
        by_cases hs : y.val < P.k_sib ↔ u.val < P.k_sib <;> [rw [ite_eq_left hs, ite_eq_left (hv_iff.trans hs)]; rw [ite_eq_right hs, ite_eq_right (fun h => hs (hv_iff.symm.trans h))]] <;> ring
      change ∑ u : Fin P.C, F2 u = _; rw [hsub]
      have hd1 : y ∉ ({P.siblingPartner y, v, P.siblingPartner v} : Finset (Fin P.C)) := by simp [hsy_ne.symm, hvy.symm, hsv_y.symm]
      have hd2 : P.siblingPartner y ∉ ({v, P.siblingPartner v} : Finset (Fin P.C)) := by simp [hvsy.symm, hsv_sy.symm]
      have hd3 : v ∉ ({P.siblingPartner v} : Finset (Fin P.C)) := by simp [(P.siblingPartner_ne v).symm]
      dsimp only [Q]; rw [Finset.sum_insert hd1, Finset.sum_insert hd2, Finset.sum_insert hd3, Finset.sum_singleton]; dsimp only [F2]
      rw [shared_siblingPartner_involutive, shared_siblingPartner_involutive]
      simp only [hsy_sup, hv_iff, hsv_sup, iff_self,
        hsy_ne.symm, hvy, hvy.symm, hvsy, hsv_y.symm, (P.siblingPartner_ne v).symm, ↓reduceIte]
      ring
    rw [heq_yv, hpair v]; refine ⟨by nlinarith, by nlinarith, abs_le.mpr ⟨by nlinarith, by nlinarith⟩⟩
lemma shared_noisy_initW1_logit_gap (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig)
    (hA0 : 0 ≤ P.A0_t) (hB0 : 0 ≤ P.B0_t) (hBA : P.B0_t ≤ P.A0_t) {i : Fin P.n} (hi : P.n_clean ≤ i.val) {pno_lo : ℝ}
    (hcross : ∀ j : Fin P.m, P.isPlusUnit j ≠ P.isPlusSample i → relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) = 0)
    (hact : ∀ j : Fin P.m, P.isPlusUnit j = P.isPlusSample i → pno_lo ≤ relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j)) :
    ∃ k_true : Fin P.C, k_true ≠ P.datasetY i ∧
      sharedInitW1Logits P θ (P.datasetX i) (P.datasetY i) - sharedInitW1Logits P θ (P.datasetX i) k_true ≤
        -((P.k_sib : ℝ) * (2 * P.A0_t - P.B0_t) * pno_lo) := by
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := Nat.cast_pos.mpr (by have := P.hq_rep; omega)
  have hk_pos : 0 < P.k_sib := by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib]; omega
  let k_true : Fin P.C := if P.isPlusSample i then ⟨0, P.hC_pos⟩ else ⟨P.k_sib, by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib, SharedTwoStageParams.C]; omega⟩
  have hkt_sup : decide (k_true.val < P.k_sib) = P.isPlusSample i := by
    by_cases hp : P.isPlusSample i = true
    · have hval : k_true = ⟨0, P.hC_pos⟩ := by dsimp only [k_true]; exact ite_eq_left hp
      exact (congrArg (fun z : Fin P.C => decide (z.val < P.k_sib)) hval).trans (by simp [hp, hk_pos])
    · have hval : k_true = ⟨P.k_sib, by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib, SharedTwoStageParams.C]; omega⟩ := by dsimp only [k_true]; exact ite_eq_right hp
      exact (congrArg (fun z : Fin P.C => decide (z.val < P.k_sib)) hval).trans (by simp [Bool.eq_false_iff.mpr hp])
  have hy_sup : decide ((P.datasetY i).val < P.k_sib) = !P.isPlusSample i := by
    have hncl : ¬ i.val < P.n_clean := by omega
    simp only [SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hncl, ↓reduceDIte, ↓reduceIte]
    by_cases heq : i.val = P.n_clean <;> [simp [heq]; simp [heq, hk_pos]]
  have hne : k_true ≠ P.datasetY i := fun h => by have := hkt_sup.symm.trans (h ▸ hy_sup); cases P.isPlusSample i <;> simp at this
  refine ⟨k_true, hne, ?_⟩; rw [shared_initW1_diff_sum_eq]
  let S_act := Finset.univ.filter fun u : Fin P.C => decide (u.val < P.k_sib) = P.isPlusSample i
  let F : Fin P.C → ℝ := fun u => ((if (P.datasetY i).val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) + (if P.datasetY i = u then P.B0_t else if P.datasetY i = P.siblingPartner u then -P.B0_t else 0) - ((if k_true.val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) + (if k_true = u then P.B0_t else if k_true = P.siblingPartner u then -P.B0_t else 0))) * ((P.q_rep : ℝ)⁻¹ * ∑ j ∈ sharedClassUnits P u, relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j))
  have hsub : ∑ u : Fin P.C, F u = ∑ u ∈ S_act, F u := by
    symm; refine Finset.sum_subset (Finset.subset_univ _) fun u _ hnot => ?_
    have h0 : ∑ j ∈ sharedClassUnits P u, relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) = 0 :=
      Finset.sum_eq_zero fun j hj => hcross j (by rw [SharedTwoStageParams.isPlusUnit, (Finset.mem_filter.mp hj).2]; exact fun h => hnot (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩))
    dsimp only [F]; rw [h0, mul_zero, mul_zero]
  change ∑ u : Fin P.C, F u ≤ _; rw [hsub]; dsimp only [F]
  have hterm : ∀ u ∈ S_act, ((if (P.datasetY i).val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) + (if P.datasetY i = u then P.B0_t else if P.datasetY i = P.siblingPartner u then -P.B0_t else 0) - ((if k_true.val < P.k_sib ↔ u.val < P.k_sib then P.A0_t else -P.A0_t) + (if k_true = u then P.B0_t else if k_true = P.siblingPartner u then -P.B0_t else 0))) * ((P.q_rep : ℝ)⁻¹ * ∑ j ∈ sharedClassUnits P u, relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j)) ≤ -(2 * P.A0_t - P.B0_t) * pno_lo := fun u hu => by
    have hus : decide (u.val < P.k_sib) = P.isPlusSample i := (Finset.mem_filter.mp hu).2
    have h_opp : ¬ ((P.datasetY i).val < P.k_sib ↔ u.val < P.k_sib) := fun h => by have := hy_sup.symm.trans ((decide_eq_decide.mpr h).trans hus); cases P.isPlusSample i <;> simp at this
    have h_same : k_true.val < P.k_sib ↔ u.val < P.k_sib := decide_eq_decide.mp (hkt_sup.trans hus.symm)
    rw [ite_eq_right h_opp, ite_eq_right (fun (h : P.datasetY i = u) => h_opp (h ▸ Iff.rfl)), ite_eq_right (fun (h : P.datasetY i = P.siblingPartner u) => h_opp (h ▸ P.siblingPartner_superclass u)), ite_eq_left h_same]
    have hcoef : -P.A0_t + 0 - (P.A0_t + if k_true = u then P.B0_t else if k_true = P.siblingPartner u then -P.B0_t else 0) ≤ -(2 * P.A0_t - P.B0_t) := by split_ifs <;> linarith
    have hμ_ge : pno_lo ≤ (P.q_rep : ℝ)⁻¹ * ∑ j ∈ sharedClassUnits P u, relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) := by
      have hcard : ((sharedClassUnits P u).card : ℝ) = (P.q_rep : ℝ) := by exact_mod_cast sharedClassUnits_card P u
      rw [← inv_mul_cancel_left₀ hq.ne' pno_lo]; refine mul_le_mul_of_nonneg_left ?_ (inv_nonneg.mpr hq.le)
      rw [← hcard, ← nsmul_eq_mul, ← Finset.sum_const]
      exact Finset.sum_le_sum fun j hj => hact j (by rw [SharedTwoStageParams.isPlusUnit, (Finset.mem_filter.mp hj).2, hus])
    have hμ_nn : 0 ≤ (P.q_rep : ℝ)⁻¹ * ∑ j ∈ sharedClassUnits P u, relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) :=
      mul_nonneg (inv_nonneg.mpr hq.le) (Finset.sum_nonneg fun _ _ => le_max_right _ _)
    nlinarith
  refine (Finset.sum_le_sum hterm).trans_eq ?_
  rw [Finset.sum_const, shared_sameSup_card, nsmul_eq_mul]; ring

end
end
end Paper.CoherentFitting
