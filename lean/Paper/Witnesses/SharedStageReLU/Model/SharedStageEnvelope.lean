module

public import Paper.Witnesses.SharedStageReLU.Model.SharedStageModel
public import Paper.Derived.OriginSoftmaxExpansion
public import Paper.Derived.StageDriftDerivation
public import Paper.Math.Ratchet.VarianceMinibatchMGF
import Mathlib.Tactic

/-!
# Paper.Witnesses.SharedStageReLU.Model.SharedStageEnvelope — Mini-Batch Concentration, Two-Scale Envelope & Logit Gaps

First half of the single-trajectory shared-width ReLU Stage Ratchet closure on
`prefixStochTraj (vanillaStochStep P.setting) P.initParams ω`:
1. Exact finite-pool variance-aware & sparse-noisy mini-batch concentration `sharedGoodBatches_prob_ge`
   with closed-form `Real.exp` failure probability `sharedRatchetFailureTail`;
2. Simultaneous two-scale parameter & idiosyncratic-column envelope `shared_tight_two_scale_envelope`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla Paper.Ch5
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Mini-Batch Class/Noisy Concentration & Closed-Form `Real.exp` Tail -/

def batchCleanClassCount (P : SharedTwoStageParams) (c : Fin P.C) (B : Fin P.m_b → Fin P.n) : ℕ :=
  (Finset.univ.filter fun s : Fin P.m_b => (B s).val < P.n_clean ∧ P.datasetY (B s) = c).card

def batchNoisyCount (P : SharedTwoStageParams) (B : Fin P.m_b → Fin P.n) : ℕ :=
  (Finset.univ.filter fun s : Fin P.m_b => P.n_clean ≤ (B s).val).card

def sharedClassVarCap (P : SharedTwoStageParams) : ℝ :=
  ((P.C : ℝ) - 1) / (P.C : ℝ) ^ 2

lemma sharedClassVarCap_pos (P : SharedTwoStageParams) : 0 < sharedClassVarCap P := by
  have hC4 : (4 : ℝ) ≤ (P.C : ℝ) := by
    have := P.hk_half; exact_mod_cast (show 4 ≤ P.C by dsimp [SharedTwoStageParams.C]; omega)
  dsimp [sharedClassVarCap]
  exact div_pos (by linarith) (by positivity)

def sharedGoodBatches (P : SharedTwoStageParams) (N_tot : ℕ) (ε_B δ_no : ℝ) :
    Finset (Fin N_tot → (Fin P.m_b → Fin P.n)) :=
  Finset.univ.filter fun ω =>
    (∀ (k : Fin N_tot) (c : Fin P.C),
      |((batchCleanClassCount P c (ω k) : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹ - (P.q_clean : ℝ) * (P.n : ℝ)⁻¹| ≤ ε_B) ∧
    (∀ (k : Fin N_tot), ((batchNoisyCount P (ω k) : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹ ≤ δ_no)

def sharedRatchetFailureTail (P : SharedTwoStageParams) (N_tot : ℕ) (ε_B δ_no : ℝ) : ℝ :=
  2 * (N_tot : ℝ) * (P.C : ℝ) * Real.exp (-((P.m_b : ℝ) * ε_B ^ 2 / (3 * sharedClassVarCap P))) +
    (N_tot : ℝ) * Real.exp (-((P.m_b : ℝ) * (δ_no - 4 * (P.n : ℝ)⁻¹)))

private lemma exp_neg_le_inv_pow16 {x : ℝ} (hx : 0 ≤ x) :
    Real.exp (-x) ≤ ((1 + x / 16) ^ 16)⁻¹ := by
  have h1 : 1 + x / 16 ≤ Real.exp (x / 16) := by linarith [Real.add_one_le_exp (x / 16)]
  have h2 : (1 + x / 16) ^ 16 ≤ Real.exp x := by
    have hp := pow_le_pow_left₀ (by positivity : 0 ≤ 1 + x / 16) h1 16
    rwa [← Real.exp_nat_mul, show ((16 : ℕ) : ℝ) * (x / 16) = x by push_cast; ring] at hp
  rw [Real.exp_neg]
  exact inv_anti₀ (pow_pos (by positivity) 16) h2

theorem sharedRatchetFailureTail_le (P : SharedTwoStageParams) (N_tot : ℕ) {ε_B δ_no : ℝ}
    (hδ : 4 * (P.n : ℝ)⁻¹ ≤ δ_no) :
    sharedRatchetFailureTail P N_tot ε_B δ_no ≤
      2 * (N_tot : ℝ) * (P.C : ℝ) * ((1 + ((P.m_b : ℝ) * ε_B ^ 2 / (3 * sharedClassVarCap P)) / 16) ^ 16)⁻¹ +
        (N_tot : ℝ) * ((1 + ((P.m_b : ℝ) * (δ_no - 4 * (P.n : ℝ)⁻¹)) / 16) ^ 16)⁻¹ := by
  have hv := sharedClassVarCap_pos P
  have hx1 : 0 ≤ (P.m_b : ℝ) * ε_B ^ 2 / (3 * sharedClassVarCap P) := by positivity
  have hx2 : 0 ≤ (P.m_b : ℝ) * (δ_no - 4 * (P.n : ℝ)⁻¹) :=
    mul_nonneg (Nat.cast_nonneg P.m_b) (sub_nonneg.mpr hδ)
  dsimp only [sharedRatchetFailureTail]
  exact add_le_add
    (mul_le_mul_of_nonneg_left (exp_neg_le_inv_pow16 hx1) (by positivity))
    (mul_le_mul_of_nonneg_left (exp_neg_le_inv_pow16 hx2) (Nat.cast_nonneg N_tot))

private lemma cleanClass_card_eq (P : SharedTwoStageParams) (c : Fin P.C) :
    (Finset.univ.filter fun u : Fin P.n => u.val < P.n_clean ∧ P.datasetY u = c).card = P.q_clean := by
  have hq : 0 < P.q_clean := by have := P.hq_clean; omega
  refine (Finset.card_bij (s := Finset.univ) (fun (r : Fin P.q_clean) _ =>
      (⟨c.val * P.q_clean + r.val, by have := c.isLt; have := r.isLt; dsimp [SharedTwoStageParams.n, SharedTwoStageParams.n_clean]; nlinarith⟩ : Fin P.n))
    (fun r _ => by
      have hcl : c.val * P.q_clean + r.val < P.n_clean := by have := c.isLt; have := r.isLt; dsimp [SharedTwoStageParams.n_clean]; nlinarith
      refine Finset.mem_filter.mpr ⟨Finset.mem_univ _, hcl, ?_⟩
      dsimp only [SharedTwoStageParams.datasetY]; rw [dite_eq_left hcl]; ext; dsimp only
      rw [mul_comm, Nat.mul_add_div hq, Nat.div_eq_of_lt r.isLt, add_zero])
    (fun _ _ _ _ h => Fin.ext (Nat.add_left_cancel (congrArg Fin.val h)))
    (fun u hu => by
      obtain ⟨_, hcl, hy⟩ := Finset.mem_filter.mp hu
      refine ⟨⟨u.val % P.q_clean, Nat.mod_lt _ hq⟩, Finset.mem_univ _, Fin.ext ?_⟩
      have hdiv : u.val / P.q_clean = c.val := by
        dsimp [SharedTwoStageParams.datasetY] at hy; rw [dite_eq_left hcl] at hy; exact congrArg Fin.val hy
      dsimp only; rw [← hdiv, mul_comm]; exact Nat.div_add_mod u.val P.q_clean)).symm.trans (by simp)

private lemma noisyPool_card_eq_two (P : SharedTwoStageParams) :
    (Finset.univ.filter fun u : Fin P.n => P.n_clean ≤ u.val).card = 2 := by
  let u0 : Fin P.n := ⟨P.n_clean, by dsimp [SharedTwoStageParams.n]; omega⟩
  let u1 : Fin P.n := ⟨P.n_clean + 1, by dsimp [SharedTwoStageParams.n]; omega⟩
  have hset : (Finset.univ.filter fun u : Fin P.n => P.n_clean ≤ u.val) = {u0, u1} := by
    ext u
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert,
      Finset.mem_singleton, Fin.ext_iff, u0, u1]
    have hu := u.isLt; dsimp [SharedTwoStageParams.n] at hu; omega
  rw [hset]
  exact Finset.card_pair (fun h => by have hv := congrArg Fin.val h; dsimp [u0, u1] at hv; omega)

private lemma prodProb_coord_event_eq {Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (p : Ω → ℝ) (hp_sum : ∑ B : Ω, p B = 1) {N_tot : ℕ} (k : Fin N_tot) (E : Finset Ω) :
    ∑ ω : Fin N_tot → Ω, (if ω k ∈ E then prodProb p N_tot ω else 0) = ∑ B ∈ E, p B := by
  let f : Fin N_tot → Ω → ℝ := fun r B => if r = k then (if B ∈ E then p B else 0) else p B
  have hpt : ∀ ω : Fin N_tot → Ω, (if ω k ∈ E then prodProb p N_tot ω else 0) = ∏ r : Fin N_tot, f r (ω r) := fun ω => by
    rw [← Finset.mul_prod_erase Finset.univ (fun r => f r (ω r)) (Finset.mem_univ k)]
    dsimp [f, prodProb]; rw [Finset.prod_congr rfl fun r hr => ite_eq_right (Finset.mem_erase.mp hr).1,
      ite_eq_left rfl, ← Finset.mul_prod_erase Finset.univ (fun r => p (ω r)) (Finset.mem_univ k)]
    by_cases hmem : ω k ∈ E <;> [rw [ite_eq_left hmem, ite_eq_left hmem]; rw [ite_eq_right hmem, ite_eq_right hmem, zero_mul]]
  simp_rw [hpt]; rw [← Fintype.prod_sum f, ← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ k),
    Finset.prod_eq_one fun r hr => by dsimp [f]; simp_rw [ite_eq_right (Finset.mem_erase.mp hr).1]; exact hp_sum, mul_one]
  dsimp [f]; rw [Finset.sum_congr rfl fun _ _ => ite_eq_left (rfl : k = k), Finset.sum_ite_mem, Finset.univ_inter]

private lemma env_sum_union_le_of_nonneg {ι : Type*} [DecidableEq ι]
    (P : ι → ℝ) (hP : ∀ ω, 0 ≤ P ω) (A B : Finset ι) :
    ∑ ω ∈ A ∪ B, P ω ≤ ∑ ω ∈ A, P ω + ∑ ω ∈ B, P ω := by
  have h := Finset.sum_union_inter (s₁ := A) (s₂ := B) (f := P)
  have hinter : 0 ≤ ∑ ω ∈ A ∩ B, P ω := Finset.sum_nonneg fun ω _ => hP ω
  linarith

private lemma env_sum_biUnion_le_of_nonneg {α ι : Type*} [Fintype α] [DecidableEq α] [DecidableEq ι]
    (s : Finset ι) (f : ι → Finset α) (g : α → ℝ) (hg : ∀ x, 0 ≤ g x) :
    ∑ x ∈ s.biUnion f, g x ≤ ∑ i ∈ s, ∑ x ∈ f i, g x := by
  have hpt : ∀ x : α, (if x ∈ s.biUnion f then g x else 0) ≤ ∑ i ∈ s, if x ∈ f i then g x else 0 := fun x => by
    by_cases hx : x ∈ s.biUnion f
    · obtain ⟨i, hi, hxi⟩ := Finset.mem_biUnion.mp hx
      rw [ite_eq_left hx]
      exact le_trans (by rw [ite_eq_left hxi]) (Finset.single_le_sum (fun j _ => by split_ifs <;> [exact hg x; exact le_rfl]) hi)
    · rw [ite_eq_right hx]
      exact Finset.sum_nonneg fun i _ => by split_ifs <;> [exact hg x; exact le_rfl]
  calc ∑ x ∈ s.biUnion f, g x
      = ∑ x : α, if x ∈ s.biUnion f then g x else 0 := by rw [Finset.sum_ite_mem, Finset.univ_inter]
    _ ≤ ∑ x : α, ∑ i ∈ s, if x ∈ f i then g x else 0 := Finset.sum_le_sum fun x _ => hpt x
    _ = ∑ i ∈ s, ∑ x ∈ f i, g x := by rw [Finset.sum_comm]; exact Finset.sum_congr rfl fun i _ => by rw [Finset.sum_ite_mem, Finset.univ_inter]

theorem sharedGoodBatches_prob_ge (P : SharedTwoStageParams) (N_tot : ℕ) {ε_B δ_no : ℝ}
    (hε : 0 ≤ ε_B) (hε_var : 2 * ε_B ≤ 3 * sharedClassVarCap P) :
    1 - sharedRatchetFailureTail P N_tot ε_B δ_no ≤
      ∑ ω ∈ sharedGoodBatches P N_tot ε_B δ_no, prodProb (finitePoolBatchProb P.n P.m_b) N_tot ω := by
  let Ω := Fin P.m_b → Fin P.n; let p := finitePoolBatchProb P.n P.m_b
  have hn_pos : (0 : ℝ) < (P.n : ℝ) := Nat.cast_pos.mpr P.hn_pos
  have hmb_pos : (0 : ℝ) < (P.m_b : ℝ) := Nat.cast_pos.mpr P.hm_b
  have hp_nn : ∀ B : Ω, 0 ≤ p B := fun _ => inv_nonneg.mpr (pow_pos hn_pos P.m_b).le
  have hp_sum : ∑ B : Ω, p B = 1 := by
    dsimp only [p, finitePoolBatchProb, Ω]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const, Finset.card_univ,
      Fintype.card_fin, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow]
    exact mul_inv_cancel₀ (pow_ne_zero P.m_b hn_pos.ne')
  have hsingle_cl : ∀ c : Fin P.C,
      ∑ B ∈ (Finset.univ.filter fun B : Ω =>
        ε_B < |((batchCleanClassCount P c B : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹ - (P.q_clean : ℝ) * (P.n : ℝ)⁻¹|), p B ≤
        2 * Real.exp (-((P.m_b : ℝ) * ε_B ^ 2 / (3 * sharedClassVarCap P))) := fun c => by
    let p_c : ℝ := (P.q_clean : ℝ) * (P.n : ℝ)⁻¹
    let ind : Fin P.n → ℝ := fun u => if u.val < P.n_clean ∧ P.datasetY u = c then 1 else 0
    let X : Fin P.n → ℝ := fun u => ind u - p_c
    have hCq_le : (P.C : ℝ) * (P.q_clean : ℝ) ≤ (P.n : ℝ) := by
      exact_mod_cast (show P.C * P.q_clean ≤ P.n by dsimp [SharedTwoStageParams.n, SharedTwoStageParams.n_clean]; omega)
    have hC4 : (4 : ℝ) ≤ (P.C : ℝ) := by
      have := P.hk_half; exact_mod_cast (show 4 ≤ P.C by dsimp [SharedTwoStageParams.C]; omega)
    have hCp : (P.C : ℝ) * p_c ≤ 1 := by
      dsimp [p_c]
      calc (P.C : ℝ) * ((P.q_clean : ℝ) * (P.n : ℝ)⁻¹)
          = ((P.C : ℝ) * (P.q_clean : ℝ)) * (P.n : ℝ)⁻¹ := by ring
        _ ≤ (P.n : ℝ) * (P.n : ℝ)⁻¹ := mul_le_mul_of_nonneg_right hCq_le (inv_nonneg.mpr hn_pos.le)
        _ = 1 := mul_inv_cancel₀ hn_pos.ne'
    have hpc_nn : 0 ≤ p_c := by dsimp [p_c]; positivity
    have hpc_le1 : p_c ≤ 1 := by nlinarith
    have hX_bd : ∀ u, |X u| ≤ 1 := fun u => by
      rw [abs_le]; dsimp [X, ind]; split_ifs <;> constructor <;> linarith
    have hi : ∑ u : Fin P.n, ind u = (P.q_clean : ℝ) := by
      dsimp [ind]; rw [Finset.sum_boole, cleanClass_card_eq]
    have hX_mean : (P.n : ℝ)⁻¹ * ∑ u : Fin P.n, X u = 0 := by
      dsimp [X, p_c]; rw [Finset.sum_sub_distrib, hi, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul, mul_sub, ← mul_assoc, inv_mul_cancel₀ hn_pos.ne',
        one_mul, mul_comm (P.n : ℝ)⁻¹, sub_self]
    have hX_var : (P.n : ℝ)⁻¹ * ∑ u : Fin P.n, (X u) ^ 2 ≤ sharedClassVarCap P := by
      have hsq_pt : ∀ u : Fin P.n, (X u) ^ 2 = ind u * (1 - 2 * p_c) + p_c ^ 2 := fun u => by
        dsimp [X, ind]; split_ifs <;> ring
      have hvar_eq : (P.n : ℝ)⁻¹ * ∑ u : Fin P.n, (X u) ^ 2 = p_c * (1 - p_c) := by
        simp_rw [hsq_pt, Finset.sum_add_distrib, ← Finset.sum_mul, hi, Finset.sum_const,
          Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        rw [mul_add, ← mul_assoc, mul_comm (P.n : ℝ)⁻¹ (P.q_clean : ℝ),
          ← mul_assoc (P.n : ℝ)⁻¹ (P.n : ℝ), inv_mul_cancel₀ hn_pos.ne', one_mul]
        dsimp [p_c]; ring
      rw [hvar_eq]; dsimp [sharedClassVarCap]
      rw [le_div_iff₀ (by positivity : (0 : ℝ) < (P.C : ℝ) ^ 2)]
      have hfac : ((P.C : ℝ) - 1) - p_c * (1 - p_c) * (P.C : ℝ) ^ 2 =
          (1 - (P.C : ℝ) * p_c) * ((P.C : ℝ) - 1 - (P.C : ℝ) * p_c) := by ring
      linarith [mul_nonneg (show 0 ≤ 1 - (P.C : ℝ) * p_c by linarith)
        (show 0 ≤ (P.C : ℝ) - 1 - (P.C : ℝ) * p_c by linarith)]
    have havg : ∀ B : Ω, (P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b, X (B s) =
        ((batchCleanClassCount P c B : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹ - (P.q_clean : ℝ) * (P.n : ℝ)⁻¹ := fun B => by
      have hs : ∑ s : Fin P.m_b, ind (B s) = ((batchCleanClassCount P c B : ℕ) : ℝ) := by
        dsimp [ind, batchCleanClassCount]; rw [Finset.sum_boole]
      dsimp [X, p_c]; rw [Finset.sum_sub_distrib, hs, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul, mul_sub, ← mul_assoc, inv_mul_cancel₀ hmb_pos.ne',
        one_mul, mul_comm (P.m_b : ℝ)⁻¹]
    have htail := variance_minibatch_two_sided_tail_le P.hn_pos P.hm_b X hX_mean hX_bd
      (sharedClassVarCap_pos P) hX_var hε hε_var
    simpa only [havg] using htail
  have hsingle_no :
      ∑ B ∈ (Finset.univ.filter fun B : Ω => δ_no < ((batchNoisyCount P B : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹), p B ≤
        Real.exp (-((P.m_b : ℝ) * (δ_no - 4 * (P.n : ℝ)⁻¹))) := by
    let I : Fin P.n → ℝ := fun u => if P.n_clean ≤ u.val then 1 else 0
    have hI : ∀ u : Fin P.n, 0 ≤ I u ∧ I u ≤ 1 := fun u => by dsimp [I]; split_ifs <;> norm_num
    have hI_mean : (P.n : ℝ)⁻¹ * ∑ u : Fin P.n, I u ≤ 2 * (P.n : ℝ)⁻¹ := by
      dsimp [I]; rw [Finset.sum_boole, noisyPool_card_eq_two]; push_cast; linarith
    have hI_avg : ∀ B : Ω, (P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b, I (B s) =
        ((batchNoisyCount P B : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹ := fun B => by
      dsimp [I, batchNoisyCount]; rw [Finset.sum_boole, mul_comm]
    have htail := sparse_indicator_minibatch_upper_tail_le P.hn_pos P.hm_b I hI hI_mean
      (t := (1 : ℝ)) zero_le_one (δ := δ_no)
    simp_rw [hI_avg] at htail
    refine htail.trans (Real.exp_le_exp.mpr ?_)
    have he1 : Real.exp 1 - 1 ≤ 2 := by
      have h := exp_le_one_add_add_three_quarters_sq (x := (1 : ℝ)) (by norm_num)
      norm_num at h; linarith
    have h2n : 0 ≤ 2 * (P.n : ℝ)⁻¹ := by positivity
    have hmul1 : 2 * (P.n : ℝ)⁻¹ * (Real.exp 1 - 1) ≤ 4 * (P.n : ℝ)⁻¹ :=
      (mul_le_mul_of_nonneg_left he1 h2n).trans_eq (by ring)
    nlinarith [hmb_pos]
  let bad := Finset.univ \ sharedGoodBatches P N_tot ε_B δ_no
  let bad_kc : Fin N_tot × Fin P.C → Finset (Fin N_tot → Ω) := fun kc =>
    Finset.univ.filter fun ω =>
      ε_B < |((batchCleanClassCount P kc.2 (ω kc.1) : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹ - (P.q_clean : ℝ) * (P.n : ℝ)⁻¹|
  let bad_no : Fin N_tot → Finset (Fin N_tot → Ω) := fun k =>
    Finset.univ.filter fun ω => δ_no < ((batchNoisyCount P (ω k) : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹
  have hcov : bad ⊆ (Finset.univ.biUnion bad_kc) ∪ (Finset.univ.biUnion bad_no) := fun ω hω => by
    have hnot : ω ∉ sharedGoodBatches P N_tot ε_B δ_no := (Finset.mem_sdiff.mp hω).2
    simp only [sharedGoodBatches, Finset.mem_filter, Finset.mem_univ, true_and] at hnot
    rcases not_and_or.mp hnot with h1 | h2
    · simp only [not_forall, not_le] at h1
      rcases h1 with ⟨k, c, hkc⟩
      exact Finset.mem_union_left _ (Finset.mem_biUnion.mpr ⟨(k, c), Finset.mem_univ _, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hkc⟩⟩)
    · simp only [not_forall, not_le] at h2
      rcases h2 with ⟨k, hk⟩
      exact Finset.mem_union_right _ (Finset.mem_biUnion.mpr ⟨k, Finset.mem_univ _, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hk⟩⟩)
  have hnn : ∀ ω, 0 ≤ prodProb p N_tot ω := fun ω => prodProb_nonneg hp_nn N_tot ω
  have hbad_cl : ∑ ω ∈ Finset.univ.biUnion bad_kc, prodProb p N_tot ω ≤
      2 * (N_tot : ℝ) * (P.C : ℝ) * Real.exp (-((P.m_b : ℝ) * ε_B ^ 2 / (3 * sharedClassVarCap P))) := by
    calc ∑ ω ∈ Finset.univ.biUnion bad_kc, prodProb p N_tot ω
        ≤ ∑ kc : Fin N_tot × Fin P.C, ∑ ω ∈ bad_kc kc, prodProb p N_tot ω :=
          env_sum_biUnion_le_of_nonneg Finset.univ bad_kc (prodProb p N_tot) hnn
      _ = ∑ kc : Fin N_tot × Fin P.C, ∑ B ∈ (Finset.univ.filter fun B : Ω =>
            ε_B < |((batchCleanClassCount P kc.2 B : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹ - (P.q_clean : ℝ) * (P.n : ℝ)⁻¹|), p B :=
          Finset.sum_congr rfl fun kc _ => by
            rw [Finset.sum_filter, ← prodProb_coord_event_eq p hp_sum kc.1]
            exact Finset.sum_congr rfl fun ω _ => by simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      _ ≤ ∑ _kc : Fin N_tot × Fin P.C, (2 * Real.exp (-((P.m_b : ℝ) * ε_B ^ 2 / (3 * sharedClassVarCap P)))) :=
          Finset.sum_le_sum fun kc _ => hsingle_cl kc.2
      _ = _ := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_prod, Fintype.card_fin,
            Fintype.card_fin, nsmul_eq_mul]; push_cast; ring
  have hbad_no : ∑ ω ∈ Finset.univ.biUnion bad_no, prodProb p N_tot ω ≤
      (N_tot : ℝ) * Real.exp (-((P.m_b : ℝ) * (δ_no - 4 * (P.n : ℝ)⁻¹))) := by
    calc ∑ ω ∈ Finset.univ.biUnion bad_no, prodProb p N_tot ω
        ≤ ∑ k : Fin N_tot, ∑ ω ∈ bad_no k, prodProb p N_tot ω :=
          env_sum_biUnion_le_of_nonneg Finset.univ bad_no (prodProb p N_tot) hnn
      _ = ∑ _k : Fin N_tot, ∑ B ∈ (Finset.univ.filter fun B : Ω =>
            δ_no < ((batchNoisyCount P B : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹), p B :=
          Finset.sum_congr rfl fun k _ => by
            rw [Finset.sum_filter, ← prodProb_coord_event_eq p hp_sum k]
            exact Finset.sum_congr rfl fun ω _ => by simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      _ ≤ ∑ _k : Fin N_tot, Real.exp (-((P.m_b : ℝ) * (δ_no - 4 * (P.n : ℝ)⁻¹))) :=
          Finset.sum_le_sum fun _ _ => hsingle_no
      _ = _ := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hbad_le : ∑ ω ∈ bad, prodProb p N_tot ω ≤ sharedRatchetFailureTail P N_tot ε_B δ_no :=
    (Finset.sum_le_sum_of_subset_of_nonneg hcov fun ω _ _ => hnn ω).trans
      ((env_sum_union_le_of_nonneg (prodProb p N_tot) hnn _ _).trans (add_le_add hbad_cl hbad_no))
  have htot := prodProb_sum_eq_one hp_sum N_tot
  rw [← Finset.sum_sdiff (Finset.subset_univ (sharedGoodBatches P N_tot ε_B δ_no))] at htot
  dsimp only [bad] at hbad_le; linarith

/-! ## Section 2: Simultaneous Tight Two-Scale Envelope & Readout Drift Bounds -/

def ratchetW0 (P : SharedTwoStageParams) : ℝ := 4 * P.σ_w + P.ε_span
def ratchetA0 (P : SharedTwoStageParams) : ℝ := (P.A0_t + P.B0_t) / (P.q_rep : ℝ)
def ratchetWTight (P : SharedTwoStageParams) (N_tot : ℕ) : ℝ := (5 / 4 : ℝ) * (ratchetW0 P + (N_tot : ℝ) * 2 * P.η * ratchetA0 P)
def ratchetATight (P : SharedTwoStageParams) (N_tot : ℕ) : ℝ := (N_tot : ℝ) * P.η * ratchetWTight P N_tot
def ratchetAEff (P : SharedTwoStageParams) (N_tot : ℕ) : ℝ := ratchetA0 P + ratchetATight P N_tot
def ratchetNoisyFracHi (_P : SharedTwoStageParams) (δ_no : ℝ) : ℝ := δ_no
def ratchetCleanFracLo (P : SharedTwoStageParams) (ε_B : ℝ) : ℝ := (P.q_clean : ℝ) * (P.n : ℝ)⁻¹ - ε_B
def ratchetCleanFracHi (P : SharedTwoStageParams) (ε_B : ℝ) : ℝ := (P.q_clean : ℝ) * (P.n : ℝ)⁻¹ + ε_B
def ratchetStepIdClean (P : SharedTwoStageParams) (N_tot : ℕ) (ε_B : ℝ) : ℝ := P.η * 2 * ratchetAEff P N_tot * ratchetCleanFracHi P ε_B * P.ε_cl
def ratchetStepIdNoisy (P : SharedTwoStageParams) (N_tot : ℕ) (δ_no : ℝ) : ℝ := P.η * 2 * ratchetAEff P N_tot * ratchetNoisyFracHi P δ_no * P.r_id
def ratchetErrPreClean (P : SharedTwoStageParams) (N_tot : ℕ) (ε_B : ℝ) : ℝ := P.ε_span * max (P.α / 2) P.ε_cl + (N_tot : ℝ) * ratchetStepIdClean P N_tot ε_B * P.ε_cl

lemma shared_goodBatch_noisy_frac_le (P : SharedTwoStageParams) (N_tot : ℕ) (ε_B δ_no : ℝ)
    {ω : Fin N_tot → (Fin P.m_b → Fin P.n)} (hω : ω ∈ sharedGoodBatches P N_tot ε_B δ_no) (k : Fin N_tot) :
    (((Finset.univ.filter fun s : Fin P.m_b => P.n_clean ≤ (ω k s).val).card : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹ ≤
      ratchetNoisyFracHi P δ_no :=
  (Finset.mem_filter.mp hω).2.2 k

private lemma shared_datasetX_id_col (P : SharedTwoStageParams) (s i : Fin P.n) :
    P.datasetX s ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩ =
      if s = i then (if i.val < P.n_clean then P.ε_cl else P.r_id) else 0 := by
  dsimp [SharedTwoStageParams.datasetX]; rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega)]
  by_cases hs : s = i <;> [(subst hs; rw [ite_eq_left rfl, ite_eq_left rfl]); rw [ite_eq_right hs, ite_eq_right (fun h => hs (Fin.ext (by omega)))]]

private lemma shared_init_W0_norm_le_tight (P : SharedTwoStageParams) (hσ : 0 ≤ P.σ_w) (hsp : 0 ≤ P.ε_span) (j : Fin P.m) :
    ‖vanillaFirstLayerUnitWeight P.setting j P.initParams‖ ≤ ratchetW0 P := by
  have hmono : StrictMono P.spanUnitIdx := fun _ _ hk => by dsimp [SharedTwoStageParams.spanUnitIdx]; split_ifs <;> omega
  have hw0 : ∀ col : Fin P.d, (P.initParams 0).W j col = if col.val = 0 then (if P.isPlusUnit j then 3 * P.σ_w else -3 * P.σ_w) else if col.val = 1 then 2 * P.σ_w else if P.spanUnitIdx (col.val - 2) = j.val then P.ε_span else 0 := fun _ => rfl
  let S_sp := Finset.univ.filter fun col : Fin P.d => 2 ≤ col.val ∧ P.spanUnitIdx (col.val - 2) = j.val
  have hcard : S_sp.card ≤ 1 := Finset.card_le_one.mpr fun c₁ h₁ c₂ h₂ => by rw [Finset.mem_filter] at h₁ h₂; exact Fin.ext (by have := hmono.injective (h₁.2.2.trans h₂.2.2.symm); omega)
  let col0 : Fin P.d := ⟨0, P.hd_pos⟩; let col1 : Fin P.d := ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩
  have hsub : ∑ col : Fin P.d, ((P.initParams 0).W j col) ^ 2 = ∑ col ∈ insert col0 (insert col1 S_sp), ((P.initParams 0).W j col) ^ 2 := by
    symm; refine Finset.sum_subset (Finset.subset_univ _) fun col _ hnot => ?_
    have hn0 : col.val ≠ 0 := fun h => hnot (Finset.mem_insert.mpr (Or.inl (Fin.ext h)))
    have hn1 : col.val ≠ 1 := fun h => hnot (Finset.mem_insert.mpr (Or.inr (Finset.mem_insert.mpr (Or.inl (Fin.ext h)))))
    have hnS : P.spanUnitIdx (col.val - 2) ≠ j.val := fun h => hnot (Finset.mem_insert.mpr (Or.inr (Finset.mem_insert.mpr (Or.inr (Finset.mem_filter.mpr ⟨Finset.mem_univ col, by omega, h⟩)))))
    rw [hw0 col, ite_eq_right hn0, ite_eq_right hn1, ite_eq_right hnS, sq, mul_zero]
  have hsq_le : ‖vanillaFirstLayerUnitWeight P.setting j P.initParams‖ ^ 2 ≤ (ratchetW0 P) ^ 2 := by
    rw [euclidSpace_norm_sq_eq_sum]
    change ∑ col : Fin P.d, ((P.initParams 0).W j col) ^ 2 ≤ (ratchetW0 P) ^ 2
    have hc0 : col0 ∉ insert col1 S_sp := fun hm => by rcases Finset.mem_insert.mp hm with h01 | hS; have hv := congrArg Fin.val h01; change (0 : ℕ) = 1 at hv; omega; have := (Finset.mem_filter.mp hS).2.1; change 2 ≤ 0 at this; omega
    have hc1 : col1 ∉ S_sp := fun hS => by have := (Finset.mem_filter.mp hS).2.1; change 2 ≤ 1 at this; omega
    rw [hsub, Finset.sum_insert hc0, Finset.sum_insert hc1, show ((P.initParams 0).W j col0) ^ 2 = 9 * P.σ_w ^ 2 from by rw [hw0 col0, ite_eq_left rfl]; split_ifs <;> ring,
      show ((P.initParams 0).W j col1) ^ 2 = 4 * P.σ_w ^ 2 from by rw [hw0 col1, ite_eq_right (by decide : (1 : ℕ) ≠ 0), ite_eq_left rfl]; ring,
      Finset.sum_congr rfl fun col hc => by have hm := (Finset.mem_filter.mp hc).2; rw [hw0 col, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left hm.2], Finset.sum_const, nsmul_eq_mul]
    dsimp [ratchetW0]; nlinarith [(mul_le_mul_of_nonneg_right (by exact_mod_cast hcard : (S_sp.card : ℝ) ≤ 1) (sq_nonneg P.ε_span)).trans_eq (one_mul _), mul_nonneg hσ hsp]
  nlinarith [norm_nonneg (vanillaFirstLayerUnitWeight P.setting j P.initParams), show 0 ≤ ratchetW0 P by dsimp [ratchetW0]; positivity]

theorem shared_tight_two_scale_envelope (P : SharedTwoStageParams)
    (hσ : 0 ≤ P.σ_w) (hsp : 0 ≤ P.ε_span) (hA0 : 0 ≤ P.A0_t) (hB0 : 0 ≤ P.B0_t)
    (hα0 : 0 ≤ P.α) (hα1 : P.α ≤ 1) (hε0 : 0 ≤ P.ε_cl) (hε1 : P.ε_cl ≤ 1 / 2)
    (hr0 : 0 ≤ P.r_id) (hr1 : P.r_id ≤ 1 / 2) (hη : 0 < P.η) (N_tot : ℕ) (hη_bd : 2 * (N_tot : ℝ) * P.η ≤ 1 / 2)
    {ε_B δ_no : ℝ} (ω : Fin N_tot → (Fin P.m_b → Fin P.n)) (hω : ω ∈ sharedGoodBatches P N_tot ε_B δ_no) (t : ℕ) (ht : t ≤ N_tot) :
    let θ_t := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht
    (∀ j : Fin P.m, ‖vanillaFirstLayerUnitWeight P.setting j θ_t‖ ≤ ratchetWTight P N_tot) ∧
    (∀ (c : Fin P.C) (j : Fin P.m), |(θ_t 1).W c j - (P.initParams 1).W c j| ≤ ratchetATight P N_tot) ∧
    (∀ (j : Fin P.m) (i : Fin P.n), |(θ_t 0).W j ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩ -
      (P.initParams 0).W j ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩| ≤
        (t : ℝ) * (if i.val < P.n_clean then ratchetStepIdClean P N_tot ε_B else ratchetStepIdNoisy P N_tot δ_no)) := by
  have hX := sharedDatasetX_norm_le_one P hα0 hα1 hε0 hε1 hr0 hr1; have hmb : (0 : ℝ) < (P.m_b : ℝ) := Nat.cast_pos.mpr P.hm_b; have hq : (0 : ℝ) < (P.q_rep : ℝ) := Nat.cast_pos.mpr (by have := P.hq_rep; omega)
  have hWT_nn : 0 ≤ ratchetWTight P N_tot := by dsimp [ratchetWTight, ratchetW0, ratchetA0]; positivity
  have hAeff_nn : 0 ≤ ratchetAEff P N_tot := by dsimp [ratchetAEff, ratchetATight, ratchetWTight, ratchetW0, ratchetA0]; positivity
  have hW_fix : ratchetW0 P + (N_tot : ℝ) * 2 * P.η * ratchetAEff P N_tot ≤ ratchetWTight P N_tot := by
    have hsq : (2 * (N_tot : ℝ) * P.η) ^ 2 ≤ (1 / 2 : ℝ) ^ 2 := pow_le_pow_left₀ (by positivity) hη_bd 2
    have hprod : (N_tot : ℝ) * 2 * P.η * ((N_tot : ℝ) * P.η * ratchetWTight P N_tot) ≤ (1 / 8 : ℝ) * ratchetWTight P N_tot := by
      have heq : (N_tot : ℝ) * 2 * P.η * ((N_tot : ℝ) * P.η * ratchetWTight P N_tot) = (1 / 2 : ℝ) * (2 * (N_tot : ℝ) * P.η) ^ 2 * ratchetWTight P N_tot := by ring
      rw [heq]; nlinarith
    have hlin : ratchetW0 P + (N_tot : ℝ) * 2 * P.η * ratchetA0 P = (4 / 5 : ℝ) * ratchetWTight P N_tot := by dsimp [ratchetWTight]; ring
    dsimp only [ratchetAEff, ratchetATight]
    linarith [show (N_tot : ℝ) * 2 * P.η * (ratchetA0 P + (N_tot : ℝ) * P.η * ratchetWTight P N_tot) =
      (N_tot : ℝ) * 2 * P.η * ratchetA0 P + (N_tot : ℝ) * 2 * P.η * ((N_tot : ℝ) * P.η * ratchetWTight P N_tot) by ring]
  have hinit_A : ∀ c j, |(P.initParams 1).W c j| ≤ ratchetA0 P := fun c j => by
    have hr : (P.initParams 1).W c j = P.initW1Entry c j := rfl
    rw [hr]; unfold SharedTwoStageParams.initW1Entry; dsimp only [ratchetA0]
    split_ifs <;> [exact (abs_add_le _ _).trans_eq (by rw [abs_div, abs_div, abs_of_nonneg hA0, abs_of_nonneg hB0, abs_of_pos hq]; ring);
      exact (abs_sub _ _).trans_eq (by rw [abs_div, abs_div, abs_of_nonneg hA0, abs_of_nonneg hB0, abs_of_pos hq]; ring);
      (rw [abs_div, abs_of_pos hq, abs_of_nonneg hA0]; exact div_le_div_of_nonneg_right (by linarith) hq.le);
      (rw [abs_neg, abs_div, abs_of_pos hq, abs_of_nonneg hA0]; exact div_le_div_of_nonneg_right (by linarith) hq.le)]
  let pre := sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos
  have hind : ∀ k (hk : k ≤ N_tot),
      (∀ (j : Fin P.m), ‖vanillaFirstLayerUnitWeight P.setting j (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k hk)‖ ≤ ratchetW0 P + (k : ℝ) * 2 * P.η * ratchetAEff P N_tot) ∧
      (∀ (c : Fin P.C) (j : Fin P.m), |(prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k hk 1).W c j - (P.initParams 1).W c j| ≤ (k : ℝ) * P.η * ratchetWTight P N_tot) ∧
      (∀ (j : Fin P.m) (i : Fin P.n), |(prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k hk 0).W j ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩ - (P.initParams 0).W j ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩| ≤ (k : ℝ) * (if i.val < P.n_clean then ratchetStepIdClean P N_tot ε_B else ratchetStepIdNoisy P N_tot δ_no)) := fun k => by
    induction k with
    | zero =>
      intro _
      refine ⟨fun j => ?_, fun _ _ => ?_, fun _ _ => ?_⟩
      · dsimp only [prefixStochTraj]; rw [Nat.cast_zero, zero_mul, zero_mul, zero_mul, add_zero]; exact shared_init_W0_norm_le_tight P hσ hsp j
      · dsimp only [prefixStochTraj]; rw [sub_self, abs_zero, Nat.cast_zero, zero_mul, zero_mul]
      · dsimp only [prefixStochTraj]; rw [sub_self, abs_zero, Nat.cast_zero, zero_mul]
    | succ k ih =>
      intro hk; obtain ⟨ihW, ihA, ihid⟩ := ih (Nat.le_of_succ_le hk); let θ_k := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k (Nat.le_of_succ_le hk); let B := ω ⟨k, Nat.lt_of_succ_le hk⟩
      have hkR : (k : ℝ) ≤ (N_tot : ℝ) := by exact_mod_cast Nat.le_of_succ_le hk
      have hWk : ∀ j : Fin P.m, ‖vanillaFirstLayerUnitWeight P.setting j θ_k‖ ≤ ratchetWTight P N_tot := fun j =>
        (ihW j).trans (le_trans (by have hm := mul_le_mul_of_nonneg_right hkR (by positivity : 0 ≤ 2 * P.η * ratchetAEff P N_tot); rw [← mul_assoc, ← mul_assoc] at hm; linarith) hW_fix)
      have hAk : ∀ (c : Fin P.C) (j : Fin P.m), |(θ_k 1).W c j| ≤ ratchetAEff P N_tot := fun c j => by
        have h := (ihA c j).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hkR hη.le) hWT_nn)
        dsimp only [ratchetAEff, ratchetATight]; linarith [hinit_A c j, abs_sub_abs_le_abs_sub ((θ_k 1).W c j) ((P.initParams 1).W c j)]
      have hlg : ∀ (j : Fin P.m) (i : Fin P.n), |∑ c : Fin P.C, vanillaCELogitGrad (vanillaLogits P.modelConfig θ_k (P.datasetX i)) (P.datasetY i) c * (θ_k 1).W c j| ≤ 2 * ratchetAEff P N_tot := fun j i => by
        have h1 : |∑ c : Fin P.C, vanillaCELogitGrad (vanillaLogits P.modelConfig θ_k (P.datasetX i)) (P.datasetY i) c * (θ_k 1).W c j| ≤
            ∑ c : Fin P.C, |vanillaCELogitGrad (vanillaLogits P.modelConfig θ_k (P.datasetX i)) (P.datasetY i) c| * ratchetAEff P N_tot :=
          (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun c _ => by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hAk c j) (abs_nonneg _))
        rw [← Finset.sum_mul] at h1; exact h1.trans (mul_le_mul_of_nonneg_right (vanillaCELogitGrad_l1_le_two _ _) hAeff_nn)
      have hpre_bd : ∀ (j : Fin P.m) (i : Fin P.n), relu (pre θ_k (P.datasetX i) j) ≤ ratchetWTight P N_tot := fun j i => by
        have hin : pre θ_k (P.datasetX i) j = inner ℝ (vanillaFirstLayerUnitWeight P.setting j θ_k) (WithLp.toLp 2 (P.datasetX i)) := by rw [PiLp.inner_apply]; exact Finset.sum_congr rfl fun col _ => by change (θ_k 0).W j col * P.datasetX i col = P.datasetX i col * (θ_k 0).W j col; ring
        exact max_le (le_trans (le_abs_self _) (hin ▸ (abs_real_inner_le_norm _ _).trans (mul_le_of_le_one_right (norm_nonneg _) (hX i)) |>.trans (hWk j))) hWT_nn
      refine ⟨fun (j : Fin P.m) => ?_, fun (c : Fin P.C) (j : Fin P.m) => ?_, fun (j : Fin P.m) (i : Fin P.n) => ?_⟩
      · erw [vanillaFirstLayerUnitWeight_step_eq]; let a : Fin P.m_b → ℝ := fun s => if 0 < pre θ_k (P.datasetX (B s)) j then ∑ c, vanillaCELogitGrad (vanillaLogits P.modelConfig θ_k (P.datasetX (B s))) (P.datasetY (B s)) c * (θ_k 1).W c j else 0
        let g : EuclideanSpace ℝ (Fin P.d) := (P.m_b : ℝ)⁻¹ • ∑ s : Fin P.m_b, a s • WithLp.toLp 2 (P.datasetX (B s))
        have hg_eq : ‖vanillaFirstLayerUnitGrad P.setting j B θ_k‖ = ‖g‖ := by
          congr 1; ext (col : Fin P.d); change (P.m_b : ℝ)⁻¹ * ∑ s, (vanillaSampleCEGrad P.setting (B s) θ_k 0).W j col = (P.m_b : ℝ)⁻¹ * (∑ s, a s • WithLp.toLp 2 (P.datasetX (B s))).ofLp col
          rw [WithLp.ofLp_sum, Finset.sum_apply]; congr 1; refine Finset.sum_congr rfl fun s _ => ?_
          have hg := shared_vanillaSampleCEGrad_W0_eq P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.setting.data P.setting.opt (B s) θ_k j col
          dsimp only at hg; change _ = a s * P.datasetX (B s) col; rw [hg]; dsimp only [a, pre, SharedTwoStageParams.modelConfig]; split_ifs
          · exact rfl
          · exact (zero_mul (P.datasetX (B s) col)).symm
        have ha : ∀ s, |a s| ≤ 2 * ratchetAEff P N_tot := fun s => by dsimp [a]; split_ifs; exact hlg j (B s); rw [abs_zero]; positivity
        have hg_bd : ‖g‖ ≤ 2 * ratchetAEff P N_tot := by
          dsimp [g]; rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hmb.le)]
          have hsum : ‖∑ s : Fin P.m_b, a s • WithLp.toLp 2 (P.datasetX (B s))‖ ≤ ∑ _s : Fin P.m_b, (2 * ratchetAEff P N_tot) :=
            (norm_sum_le (Finset.univ : Finset (Fin P.m_b)) _).trans (Finset.sum_le_sum fun s _ => by rw [norm_smul, Real.norm_eq_abs]; exact (mul_le_mul (ha s) (hX (B s)) (norm_nonneg _) (by positivity)).trans_eq (mul_one _))
          exact (mul_le_mul_of_nonneg_left hsum (inv_nonneg.mpr hmb.le)).trans_eq (by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; field_simp [hmb.ne'])
        have hsub := norm_sub_le (vanillaFirstLayerUnitWeight P.setting j θ_k) (P.η • vanillaFirstLayerUnitGrad P.setting j B θ_k)
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη, hg_eq] at hsub
        rw [show ((k + 1 : ℕ) : ℝ) * 2 * P.η * ratchetAEff P N_tot = (k : ℝ) * 2 * P.η * ratchetAEff P N_tot + P.η * (2 * ratchetAEff P N_tot) by push_cast; ring]
        linarith [mul_le_mul_of_nonneg_left hg_bd hη.le, ihW j]
      · have hd : (vanillaCESGDStep P.setting B θ_k 1).W c j - (θ_k 1).W c j = -(P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, (vanillaSampleCEGrad P.setting (B s) θ_k 1).W c j)) := by change (θ_k 1).W c j - P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, _) - (θ_k 1).W c j = _; ring
        have hstep1 : |(vanillaCESGDStep P.setting B θ_k 1).W c j - (θ_k 1).W c j| ≤ P.η * ratchetWTight P N_tot := by
          rw [hd, abs_neg, abs_mul, abs_of_pos hη, abs_mul, abs_of_nonneg (inv_nonneg.mpr hmb.le)]
          have hs : ∀ s, |(vanillaSampleCEGrad P.setting (B s) θ_k 1).W c j| ≤ ratchetWTight P N_tot := fun s => by
            have hg := shared_vanillaSampleCEGrad_W1_eq P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.setting.data P.setting.opt (B s) θ_k c j
            dsimp only at hg; have hrl_nn : 0 ≤ relu (pre θ_k (P.datasetX (B s)) j) := le_max_right _ _
            rw [hg]; dsimp only [pre] at hrl_nn hpre_bd; erw [abs_mul, abs_of_nonneg hrl_nn]
            exact (mul_le_mul (vanillaCELogitGrad_abs_le_one _ _ _) (hpre_bd j (B s)) hrl_nn zero_le_one).trans_eq (one_mul _)
          have hsum_bd : |∑ s : Fin P.m_b, (vanillaSampleCEGrad P.setting (B s) θ_k 1).W c j| ≤ ∑ _s : Fin P.m_b, ratchetWTight P N_tot :=
            (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun s _ => hs s)
          exact mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_left hsum_bd (inv_nonneg.mpr hmb.le)).trans_eq (by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; field_simp [hmb.ne'])) hη.le
        change |(vanillaCESGDStep P.setting B θ_k 1).W c j - (P.initParams 1).W c j| ≤ _; rw [show ((k + 1 : ℕ) : ℝ) * P.η * ratchetWTight P N_tot = (k : ℝ) * P.η * ratchetWTight P N_tot + P.η * ratchetWTight P N_tot by push_cast; ring]
        linarith [abs_sub_le ((vanillaCESGDStep P.setting B θ_k 1).W c j) ((θ_k 1).W c j) ((P.initParams 1).W c j), ihA c j]
      · let col_i : Fin P.d := ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩; let amp := if i.val < P.n_clean then P.ε_cl else P.r_id; have hamp_nn : 0 ≤ amp := by dsimp [amp]; split_ifs <;> linarith
        have hs_bd : ∀ s, |(vanillaSampleCEGrad P.setting (B s) θ_k 0).W j col_i| ≤ if B s = i then 2 * ratchetAEff P N_tot * amp else 0 := fun s => by
          have hg := shared_vanillaSampleCEGrad_W0_eq P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.setting.data P.setting.opt (B s) θ_k j col_i
          dsimp only at hg; rw [hg, shared_datasetX_id_col]; by_cases hBs : B s = i
          · rw [ite_eq_left hBs, ite_eq_left hBs]; by_cases ha : 0 < sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ_k (P.datasetX (B s)) j
            · rw [ite_eq_left ha, abs_mul, abs_of_nonneg hamp_nn]; exact mul_le_mul (hlg j (B s)) le_rfl hamp_nn (by positivity)
            · rw [ite_eq_right ha, abs_zero]; exact mul_nonneg (by positivity) hamp_nn
          · rw [ite_eq_right hBs, ite_eq_right hBs, mul_zero]; simp
        let cnt_i := (Finset.univ.filter fun s : Fin P.m_b => B s = i).card
        have hfrac : ((cnt_i : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹ ≤ if i.val < P.n_clean then ratchetCleanFracHi P ε_B else ratchetNoisyFracHi P δ_no := by
          by_cases hcl : i.val < P.n_clean
          · rw [ite_eq_left hcl]
            have hcard_le : cnt_i ≤ batchCleanClassCount P (P.datasetY i) (ω ⟨k, Nat.lt_of_succ_le hk⟩) :=
              Finset.card_le_card (fun s hs => by have he := (Finset.mem_filter.mp hs).2; dsimp only [B] at he; exact Finset.mem_filter.mpr ⟨Finset.mem_univ s, he ▸ hcl, he ▸ rfl⟩)
            have hfrac_le : ((cnt_i : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹ ≤ ((batchCleanClassCount P (P.datasetY i) (ω ⟨k, Nat.lt_of_succ_le hk⟩) : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹ :=
              mul_le_mul_of_nonneg_right (by exact_mod_cast hcard_le) (inv_nonneg.mpr hmb.le)
            have hgood := (abs_le.mp ((Finset.mem_filter.mp hω).2.1 ⟨k, Nat.lt_of_succ_le hk⟩ (P.datasetY i))).2
            dsimp only [ratchetCleanFracHi]; linarith
          · rw [ite_eq_right hcl]
            have hcard_le : cnt_i ≤ (Finset.univ.filter fun s : Fin P.m_b => P.n_clean ≤ (ω ⟨k, Nat.lt_of_succ_le hk⟩ s).val).card :=
              Finset.card_le_card (fun s hs => by have he := (Finset.mem_filter.mp hs).2; dsimp only [B] at he; have hv := congrArg Fin.val he; exact Finset.mem_filter.mpr ⟨Finset.mem_univ s, by omega⟩)
            exact (mul_le_mul_of_nonneg_right (by exact_mod_cast hcard_le) (inv_nonneg.mpr hmb.le)).trans
              (shared_goodBatch_noisy_frac_le P N_tot ε_B δ_no hω ⟨k, Nat.lt_of_succ_le hk⟩)
        have hstep : |(vanillaCESGDStep P.setting B θ_k 0).W j col_i - (θ_k 0).W j col_i| ≤ if i.val < P.n_clean then ratchetStepIdClean P N_tot ε_B else ratchetStepIdNoisy P N_tot δ_no := by
          have hd : (vanillaCESGDStep P.setting B θ_k 0).W j col_i - (θ_k 0).W j col_i = -(P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, (vanillaSampleCEGrad P.setting (B s) θ_k 0).W j col_i)) := by change (θ_k 0).W j col_i - P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, _) - (θ_k 0).W j col_i = _; ring
          rw [hd, abs_neg, abs_mul, abs_of_pos hη, abs_mul, abs_of_nonneg (inv_nonneg.mpr hmb.le)]
          have hsum : |∑ s : Fin P.m_b, (vanillaSampleCEGrad P.setting (B s) θ_k 0).W j col_i| ≤ (cnt_i : ℝ) * (2 * ratchetAEff P N_tot * amp) :=
            ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun s _ => hs_bd s)).trans_eq (by rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul])
          have hm1 : P.η * ((P.m_b : ℝ)⁻¹ * |∑ s, (vanillaSampleCEGrad P.setting (B s) θ_k 0).W j col_i|) ≤ P.η * 2 * ratchetAEff P N_tot * (((cnt_i : ℕ) : ℝ) * (P.m_b : ℝ)⁻¹) * amp := by
            calc P.η * ((P.m_b : ℝ)⁻¹ * |∑ s, _|) ≤ P.η * ((P.m_b : ℝ)⁻¹ * ((cnt_i : ℝ) * (2 * ratchetAEff P N_tot * amp))) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hsum (inv_nonneg.mpr hmb.le)) hη.le
              _ = _ := by ring
          have hamp_eq : P.η * 2 * ratchetAEff P N_tot * (if i.val < P.n_clean then ratchetCleanFracHi P ε_B else ratchetNoisyFracHi P δ_no) * amp =
              if i.val < P.n_clean then ratchetStepIdClean P N_tot ε_B else ratchetStepIdNoisy P N_tot δ_no := by
            dsimp only [amp, ratchetStepIdClean, ratchetStepIdNoisy]; by_cases hcl : i.val < P.n_clean <;> simp only [hcl, ↓reduceIte]
          exact (hm1.trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hfrac (by positivity)) hamp_nn)).trans_eq hamp_eq
        have hih : |(θ_k 0).W j col_i - (P.initParams 0).W j col_i| ≤ (k : ℝ) * (if i.val < P.n_clean then ratchetStepIdClean P N_tot ε_B else ratchetStepIdNoisy P N_tot δ_no) := ihid j i
        change |(vanillaCESGDStep P.setting B θ_k 0).W j col_i - (P.initParams 0).W j col_i| ≤ _; rw [show ((k + 1 : ℕ) : ℝ) = (k : ℝ) + 1 by push_cast; ring, add_mul, one_mul]
        linarith [abs_sub_le ((vanillaCESGDStep P.setting B θ_k 0).W j col_i) ((θ_k 0).W j col_i) ((P.initParams 0).W j col_i)]
  obtain ⟨h1, h2, h3⟩ := hind t ht
  exact ⟨fun j => (h1 j).trans (le_trans (by have hm := mul_le_mul_of_nonneg_right (by exact_mod_cast ht : (t : ℝ) ≤ (N_tot : ℝ)) (by positivity : 0 ≤ 2 * P.η * ratchetAEff P N_tot); rw [← mul_assoc, ← mul_assoc] at hm; linarith) hW_fix),
    fun c j => (h2 c j).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (by exact_mod_cast ht) hη.le) hWT_nn), h3⟩

end
end
end Paper.CoherentFitting
