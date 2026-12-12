module

public import Paper.Witnesses.SharedStageReLU.Model.SharedStageModel
public import Paper.Derived.OriginSoftmaxExpansion
public import Paper.Assumptions
import Mathlib.Tactic

/-!
# Paper.Witnesses.SharedStageReLU.Validate.BoxLogitBounds — Layer 4: Open-Ball Preactivation & Logit Bounds

Pure static `SharedStageValid` hypotheses, combinatorial class counts (`card_cleanClass`,
`card_isPlusUnit`), the 2-stage Kronecker architecture `sharedStageArch`, and open-ball
preactivation, logit, and zero-sum readout bounds around `P.initParams`.
-/

namespace Paper.Witnesses.SharedStageReLU

open Matrix Paper.Vanilla Paper.CoherentFitting
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Clean Valid-Parameter Bundle & Combinatorial Helpers -/

/-- Minimal scaling hypotheses on `P : SharedTwoStageParams` guaranteeing `(A1)–(A4)` and
`NonDegenerateWitnessGate_v2`. -/
structure SharedStageValid (P : SharedTwoStageParams) : Prop where
  hα0 : 0 ≤ P.α
  hα1 : P.α ≤ 1
  hα_sib : P.α ≤ (P.k_sib : ℝ) / 4
  hε0 : 0 < P.ε_cl
  hε1 : P.ε_cl ≤ 1 / 2
  hr0 : 0 < P.r_id
  hr1 : P.r_id ≤ 1 / 2
  hσ_pos : 0 < P.σ_w
  hspan_pos : 0 < P.ε_span
  hspan_le : P.ε_span ≤ P.σ_w / 16
  hm_σ : (P.m : ℝ) * P.σ_w ^ 2 ≤ 1
  hA0_pos : 0 < P.A0_t
  hB0_nn : 0 ≤ P.B0_t
  hB0_le : P.B0_t ≤ P.A0_t
  hspan_A0 : P.ε_span / 4 ≤ P.A0_t / (32 * (P.q_rep : ℝ))
  hκ_small : 3 * (P.k_sib : ℝ) * (P.A0_t + P.B0_t) * P.σ_w + 3 * (P.ε_span / 4) ≤ 1 / 64
  hη_pos : 0 < P.η
  hη_lt : P.η < 2
  hq_clean_large : 4096 ≤ P.q_clean
  hm_b_large : 20000 ≤ P.m_b
  hm_b_le : P.m_b ≤ P.n / 4

lemma valid_span_le_one (P : SharedTwoStageParams) (hV : SharedStageValid P) : P.ε_span ≤ 1 := by
  have hm_ge : (1 : ℝ) ≤ (P.m : ℝ) := by
    have := P.hk_half; have := P.hq_rep
    exact_mod_cast (by dsimp [SharedTwoStageParams.m, SharedTwoStageParams.C]; nlinarith : 1 ≤ P.m)
  have hsq : P.σ_w ^ 2 ≤ 1 := by nlinarith [hV.hm_σ, sq_nonneg P.σ_w]
  have hσ1 : P.σ_w ≤ 1 := by nlinarith [hV.hσ_pos]
  linarith [hV.hspan_le]

lemma card_cleanClass (P : SharedTwoStageParams) (c : ℕ) (hc : c < P.C) :
    (Finset.univ.filter fun u : Fin P.n => u.val < P.n_clean ∧ u.val / P.q_clean = c).card = P.q_clean := by
  have hq : 0 < P.q_clean := by have := P.hq_clean; omega
  refine (Finset.card_bij (t := (Finset.univ : Finset (Fin P.q_clean)))
    (fun u _ => ⟨u.val % P.q_clean, Nat.mod_lt _ hq⟩)
    (fun _ _ => Finset.mem_univ _) ?_ ?_).trans (by simp)
  · intro u₁ hu₁ u₂ hu₂ h
    have h1 := (Finset.mem_filter.mp hu₁).2.2; have h2 := (Finset.mem_filter.mp hu₂).2.2
    have hv : u₁.val % P.q_clean = u₂.val % P.q_clean := congrArg Fin.val h
    exact Fin.ext (by rw [← Nat.div_add_mod u₁.val P.q_clean, ← Nat.div_add_mod u₂.val P.q_clean, h1, h2, hv])
  · intro r _
    have hlt_cl : c * P.q_clean + r.val < P.n_clean := by
      dsimp [SharedTwoStageParams.n_clean]; nlinarith [r.isLt, show c + 1 ≤ P.C by omega]
    have hdiv : (c * P.q_clean + r.val) / P.q_clean = c := by
      rw [mul_comm c P.q_clean, Nat.mul_add_div hq, Nat.div_eq_of_lt r.isLt, add_zero]
    refine ⟨⟨c * P.q_clean + r.val, by dsimp [SharedTwoStageParams.n]; omega⟩,
      Finset.mem_filter.mpr ⟨Finset.mem_univ _, hlt_cl, hdiv⟩,
      Fin.ext (by simp [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt r.isLt])⟩

lemma card_isPlusUnit (P : SharedTwoStageParams) (b : Bool) :
    (Finset.univ.filter fun j : Fin P.m => P.isPlusUnit j = b).card = P.k_sib * P.q_rep := by
  have hq : 0 < P.q_rep := by have := P.hq_rep; omega
  have hC : P.C = 2 * P.k_sib := by dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib]; ring
  have hm : P.m = 2 * (P.k_sib * P.q_rep) := by dsimp [SharedTwoStageParams.m]; rw [hC]; ring
  have hiff : ∀ j : Fin P.m, P.isPlusUnit j = true ↔ j.val < P.k_sib * P.q_rep := fun j => by
    change decide (j.val / P.q_rep < P.k_sib) = true ↔ j.val < P.k_sib * P.q_rep
    rw [decide_eq_true_eq, Nat.div_lt_iff_lt_mul hq]
  rw [← Fintype.card_fin (P.k_sib * P.q_rep), ← Finset.card_univ]
  cases b
  · refine Finset.card_bij (fun j _ => ⟨j.val - P.k_sib * P.q_rep, by omega⟩)
      (fun _ _ => Finset.mem_univ _) ?_ ?_
    · intro j₁ hj₁ j₂ hj₂ h
      have h1 := not_lt.mp fun ht => Bool.noConfusion ((hiff j₁).mpr ht ▸ (Finset.mem_filter.mp hj₁).2)
      have h2 := not_lt.mp fun ht => Bool.noConfusion ((hiff j₂).mpr ht ▸ (Finset.mem_filter.mp hj₂).2)
      exact Fin.ext (by have hv := congrArg Fin.val h; dsimp at hv; omega)
    · intro r _
      refine ⟨⟨P.k_sib * P.q_rep + r.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _,
        Bool.eq_false_iff.mpr fun ht => by have := (hiff _).mp ht; dsimp at this; omega⟩,
        Fin.ext (by simp)⟩
  · refine Finset.card_bij (fun j hj => ⟨j.val, (hiff j).mp (Finset.mem_filter.mp hj).2⟩)
      (fun _ _ => Finset.mem_univ _) (fun _ _ _ _ h => Fin.ext (by have hv := congrArg Fin.val h; exact hv))
      fun r _ => ⟨⟨r.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, (hiff _).mpr r.isLt⟩, rfl⟩

/-! ## Section 2: `VanillaStageArchitecture P.setting 2` (`sharedStageArch`) -/

def sharedUnitIdx (P : SharedTwoStageParams) : Fin 2 ↪ Fin P.m :=
  ⟨fun j => ⟨j.val, by have := P.hk_half; have := P.hq_rep; dsimp [SharedTwoStageParams.m, SharedTwoStageParams.C]; nlinarith [j.isLt]⟩,
   fun _ _ h => Fin.ext (by simpa using congrArg Fin.val h)⟩

def sharedBCoh (P : SharedTwoStageParams) : VanillaInputEuclid P.setting :=
  WithLp.toLp 2 fun col : Fin P.d => if col.val = 0 ∨ col.val = 1 then (1 / 2 : ℝ) else 0

lemma sharedBCoh_norm_sq (P : SharedTwoStageParams) : ‖sharedBCoh P‖ ^ 2 = 1 / 2 := by
  rw [euclidSpace_norm_sq_eq_sum]
  let c0 : Fin P.d := ⟨0, P.hd_pos⟩; let c1 : Fin P.d := ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩
  have hsub : ∑ col ∈ ({c0, c1} : Finset (Fin P.d)), ((sharedBCoh P) col) ^ 2 =
      ∑ col : Fin P.d, ((sharedBCoh P) col) ^ 2 := by
    refine Finset.sum_subset (Finset.subset_univ _) fun col _ hnot => ?_
    simp only [Finset.mem_insert, Finset.mem_singleton, not_or, Fin.ext_iff, c0, c1] at hnot
    change (if col.val = 0 ∨ col.val = 1 then (1 / 2 : ℝ) else 0) ^ 2 = 0
    rw [ite_eq_right (by omega)]; norm_num
  refine hsub.symm.trans ?_
  rw [Finset.sum_pair (by simp [c0, c1])]
  change (if (0 : ℕ) = 0 ∨ (0 : ℕ) = 1 then (1 / 2 : ℝ) else 0) ^ 2 +
    (if (1 : ℕ) = 0 ∨ (1 : ℕ) = 1 then (1 / 2 : ℝ) else 0) ^ 2 = 1 / 2
  norm_num

def sharedPermFamily1 (P : SharedTwoStageParams) : HiddenPermFamily P.modelConfig :=
  {π | ∀ j : Fin P.m, P.unitClass (π 0 j) = P.unitClass j}

def sharedSwap01 (P : SharedTwoStageParams) :
    ∀ m : Fin P.modelConfig.depth, Equiv.Perm (Fin (P.modelConfig.widths m.succ.castSucc)) :=
  Fin.cases (Equiv.swap (sharedUnitIdx P 0) (sharedUnitIdx P 1)) (fun z => Fin.elim0 z)

lemma sharedUnitIdx_unitClass (P : SharedTwoStageParams) (k : Fin 2) :
    P.unitClass (sharedUnitIdx P k) = ⟨0, P.hC_pos⟩ := by
  have hq : 2 ≤ P.q_rep := P.hq_rep; have hk := k.isLt
  have hv : (sharedUnitIdx P k).val = k.val := rfl
  exact Fin.ext (by dsimp [SharedTwoStageParams.unitClass]; rw [hv]; exact Nat.div_eq_of_lt (by omega))

private lemma sharedSwap01_mem_family1 (P : SharedTwoStageParams) :
    sharedSwap01 P ∈ sharedPermFamily1 P := fun j => by
  change P.unitClass (Equiv.swap (sharedUnitIdx P 0) (sharedUnitIdx P 1) j) = P.unitClass j
  by_cases h0 : j = sharedUnitIdx P 0
  · rw [h0, Equiv.swap_apply_left, sharedUnitIdx_unitClass, sharedUnitIdx_unitClass]
  · by_cases h1 : j = sharedUnitIdx P 1
    · rw [h1, Equiv.swap_apply_right, sharedUnitIdx_unitClass, sharedUnitIdx_unitClass]
    · rw [Equiv.swap_apply_of_ne_of_ne h0 h1]

private lemma hiddenLayerPerm_sharedSwap01 (P : SharedTwoStageParams) :
    hiddenLayerPerm (sharedSwap01 P) 1 (sharedUnitIdx P 0) = sharedUnitIdx P 1 ∧
    hiddenLayerPerm (sharedSwap01 P) 1 (sharedUnitIdx P 1) = sharedUnitIdx P 0 := by
  have hun : ∀ j : Fin P.m, hiddenLayerPerm (sharedSwap01 P) 1 j =
      Equiv.swap (sharedUnitIdx P 0) (sharedUnitIdx P 1) j := fun j => by
    change hiddenLayerPerm (sharedSwap01 P) (0 : Fin 2).succ j = _; unfold hiddenLayerPerm
    simp only [(by decide : ((0 : Fin 2).succ : Fin 3).val ≠ 0), ↓reduceDIte,
      (by decide : ((0 : Fin 2).succ : Fin 3).val < 1 + 1)]; rfl
  rw [hun, hun, Equiv.swap_apply_left, Equiv.swap_apply_right]; exact ⟨rfl, rfl⟩

def sharedStageChain (P : SharedTwoStageParams) : StagePartitionChain P.setting.model 2 where
  perms m := if m.val = 0 then P.stage0PermFamily else if m.val = 1 then sharedPermFamily1 P else {fun _ => Equiv.refl _}
  h_antitone s := by
    fin_cases s
    · intro π hπ
      change π ∈ sharedPermFamily1 P at hπ
      change π ∈ P.stage0PermFamily
      intro j; exact congrArg (fun u : Fin P.C => decide (u.val < P.k_sib)) (hπ j)
    · intro π hπ
      change π ∈ ({fun _ => Equiv.refl _} : HiddenPermFamily P.setting.model) at hπ
      change π ∈ sharedPermFamily1 P
      rcases Set.mem_singleton_iff.mp hπ with rfl; intro j; rfl

def sharedFeatProj (P : SharedTwoStageParams) :
    Fin 2 → VanillaParamSpace P.setting.model →ₗ[ℝ] EuclideanSpace ℝ (Fin 1) :=
  let idx0 : VanillaParamIdx P.setting.model := ⟨0, Sum.inl (⟨0, P.hm_pos⟩, ⟨0, P.hd_pos⟩)⟩
  let idx1 : VanillaParamIdx P.setting.model := ⟨0, Sum.inl (⟨0, P.hm_pos⟩, ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩)⟩
  fun _ =>
    { toFun := fun v => WithLp.toLp 2 fun _ : Fin 1 => v idx0 + v idx1
      map_add' := fun u v => by
        ext _; change (u idx0 + v idx0) + (u idx1 + v idx1) = (u idx0 + u idx1) + (v idx0 + v idx1); ring
      map_smul' := fun r u => by
        ext _; change r * u idx0 + r * u idx1 = r * (u idx0 + u idx1); ring }

def sharedStageArch (P : SharedTwoStageParams) (hV : SharedStageValid P) :
    VanillaStageArchitecture P.setting 2 where
  chain := sharedStageChain P
  p_blk := 1
  hp_blk := Nat.one_pos
  k_copy := 2
  hk_copy := le_rfl
  d_feat := 1
  featProj := sharedFeatProj P
  R_par := ‖vanillaParamsToEuclid P.initParams‖ + 1
  hR_par_pos := by linarith [norm_nonneg (vanillaParamsToEuclid P.initParams)]
  InForwardCone := fun _ θ => ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4
  δ_tube := fun _ => ‖vanillaParamsToEuclid P.initParams‖ + 1
  hδ_tube0_pos := by linarith [norm_nonneg (vanillaParamsToEuclid P.initParams)]
  hδ_tube_nn := fun _ => by linarith [norm_nonneg (vanillaParamsToEuclid P.initParams)]
  hδ_tube_mono := fun _ => le_rfl
  ε_split := fun _ => P.ε_span / 2
  hε_split_pos := fun _ => by linarith [hV.hspan_pos]
  γ₀ := 1
  hγ₀_pos := one_pos
  γ_mem := 1 / 2
  rLocLayers := {0}
  h0_mem_rLocLayers := Finset.mem_singleton_self 0
  unitIdx := sharedUnitIdx P
  b_coh := sharedBCoh P
  hb_coh_pos := by
    have hsq := sharedBCoh_norm_sq P
    rw [norm_pos_iff]; intro h0; rw [h0, norm_zero, zero_pow (by decide)] at hsq; norm_num at hsq
  layout :=
    { ℓ := fun _ => 0
      copyIdx := fun _ _ j => sharedUnitIdx P j
      hinj := fun _ p q h => Prod.ext (Subsingleton.elim p.1 q.1) ((sharedUnitIdx P).injective h) }
  hlayout_ℓ0 := fun _ => rfl
  hlayout_perm := fun s _ j₁ j₂ => by
    let reflPerm : ∀ m : Fin P.setting.model.depth, Equiv.Perm (Fin (P.setting.model.widths m.succ.castSucc)) :=
      fun _ => Equiv.refl _
    have hmem_refl : reflPerm ∈ (sharedStageChain P).perms s.castSucc := by
      fin_cases s <;> dsimp [sharedStageChain] <;> intro j <;> rfl
    have hmem_swap : sharedSwap01 P ∈ (sharedStageChain P).perms s.castSucc := by
      fin_cases s <;> dsimp [sharedStageChain]
      · intro j; exact congrArg (fun u : Fin P.C => decide (u.val < P.k_sib)) (sharedSwap01_mem_family1 P j)
      · exact sharedSwap01_mem_family1 P
    have hrefl_act : ∀ j : Fin P.m, @hiddenLayerPerm P.setting.model reflPerm 1 j = j := fun j => by
      change @hiddenLayerPerm P.setting.model reflPerm (0 : Fin 2).succ j = j; unfold hiddenLayerPerm
      simp only [(by decide : ((0 : Fin 2).succ : Fin 3).val ≠ 0), ↓reduceDIte,
        (by decide : ((0 : Fin 2).succ : Fin 3).val < 1 + 1)]; rfl
    fin_cases j₁ <;> fin_cases j₂
    · exact ⟨reflPerm, hmem_refl, Fin.ext (congrArg Fin.val (hrefl_act (sharedUnitIdx P 0)))⟩
    · exact ⟨sharedSwap01 P, hmem_swap, Fin.ext (congrArg Fin.val (hiddenLayerPerm_sharedSwap01 P).1)⟩
    · exact ⟨sharedSwap01 P, hmem_swap, Fin.ext (congrArg Fin.val (hiddenLayerPerm_sharedSwap01 P).2)⟩
    · exact ⟨reflPerm, hmem_refl, Fin.ext (congrArg Fin.val (hrefl_act (sharedUnitIdx P 1)))⟩
  w_bar := fun _ => 0
  u_coarse := fun _ => 0
  v₀ := fun _ => 0
  Δv := fun _ => 0
  horth_split := fun _ => inner_zero_left _
  splitPair := fun _ => (sharedUnitIdx P 0, sharedUnitIdx P 1)
  hsplitPair_perm := fun s => by
    refine ⟨sharedSwap01 P, ?_, (hiddenLayerPerm_sharedSwap01 P).1⟩
    fin_cases s <;> dsimp [sharedStageChain]
    · intro j; exact congrArg (fun u : Fin P.C => decide (u.val < P.k_sib)) (sharedSwap01_mem_family1 P j)
    · exact sharedSwap01_mem_family1 P
  cleanPool := fun _ => Finset.univ.filter fun i : Fin P.n => i.val < P.q_clean
  posClass := fun _ => ⟨0, P.hC_pos⟩
  negClass := fun s => if s.val = 0 then ⟨P.k_sib, by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib, SharedTwoStageParams.C]; omega⟩
    else ⟨1, by have := P.hk_half; dsimp [SharedTwoStageParams.C]; omega⟩
  noisyPool := P.noisyIndices
  noisyPosClass := ⟨P.k_sib, by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib, SharedTwoStageParams.C]; omega⟩
  noisyNegClass := ⟨0, P.hC_pos⟩

/-! ## Section 3: Open-Ball Preactivation, Logit & Zero-Sum Readout Bounds -/

private def pairColNat (P : SharedTwoStageParams) (i : Fin P.n) : ℕ :=
  if i.val < P.n_clean then let c := i.val / P.q_clean
    if c < P.k_sib then 2 + c / 2 else 2 + P.k_half + (c - P.k_sib) / 2 else 2

private lemma pairColNat_bounds (P : SharedTwoStageParams) (i : Fin P.n) :
    2 ≤ pairColNat P i ∧ pairColNat P i < 2 + P.k_sib := by
  unfold pairColNat; dsimp [SharedTwoStageParams.k_sib]; by_cases hi : i.val < P.n_clean
  · rw [ite_eq_left hi]
    have hc : i.val / P.q_clean < P.C := Nat.div_lt_of_lt_mul (by dsimp [SharedTwoStageParams.n_clean] at hi; linarith)
    dsimp [SharedTwoStageParams.C] at hc; generalize i.val / P.q_clean = c at hc ⊢; split_ifs <;> omega
  · have := P.hk_half; rw [ite_eq_right hi]; omega

lemma initPre_bounds (P : SharedTwoStageParams) (hV : SharedStageValid P)
    (j : Fin P.m) (i : Fin P.n) :
    (P.isPlusUnit j = P.isPlusSample i →
      (39 / 16 : ℝ) * P.σ_w ≤ sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.initParams (P.datasetX i) j ∧
      sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.initParams (P.datasetX i) j ≤ (41 / 16 : ℝ) * P.σ_w) ∧
    (P.isPlusUnit j ≠ P.isPlusSample i →
      sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.initParams (P.datasetX i) j ≤ -(7 / 16 : ℝ) * P.σ_w) := by
  let col0 : Fin P.d := ⟨0, P.hd_pos⟩; let col1 : Fin P.d := ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩
  let colP : Fin P.d := ⟨pairColNat P i, by have := (pairColNat_bounds P i).2; dsimp [SharedTwoStageParams.d]; omega⟩
  let colId : Fin P.d := ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩
  have hcol0 : (P.initParams 0).W j col0 * P.datasetX i col0 =
      if P.isPlusUnit j = P.isPlusSample i then (3 / 2 : ℝ) * P.σ_w else -(3 / 2 : ℝ) * P.σ_w := by
    change (if P.isPlusUnit j then 3 * P.σ_w else -3 * P.σ_w) * (if P.isPlusSample i then 1 / 2 else -(1 / 2 : ℝ)) = _
    cases P.isPlusUnit j <;> cases P.isPlusSample i <;> simp <;> ring
  have hcol1 : (P.initParams 0).W j col1 * P.datasetX i col1 = P.σ_w := by
    change (2 * P.σ_w) * (1 / 2 : ℝ) = P.σ_w; ring
  have htail2 : ∀ col : Fin P.d, 2 ≤ col.val → |(P.initParams 0).W j col * P.datasetX i col| ≤ P.ε_span / 2 := fun col hc => by
    have hW : |(P.initParams 0).W j col| ≤ P.ε_span := by
      change |if col.val = 0 then (if P.isPlusUnit j then 3 * P.σ_w else -3 * P.σ_w)
        else if col.val = 1 then 2 * P.σ_w else if P.spanUnitIdx (col.val - 2) = j.val then P.ε_span else 0| ≤ P.ε_span
      rw [ite_eq_right (by omega : col.val ≠ 0), ite_eq_right (by omega : col.val ≠ 1)]
      split_ifs
      · exact (abs_of_pos hV.hspan_pos).le
      · rw [abs_zero]; exact hV.hspan_pos.le
    have hX : |P.datasetX i col| ≤ 1 / 2 := by
      dsimp [SharedTwoStageParams.datasetX]; rw [ite_eq_right (by omega : col.val ≠ 0), ite_eq_right (by omega : col.val ≠ 1)]
      split_ifs <;> rw [abs_le] <;> constructor <;> linarith [hV.hα0, hV.hα1, hV.hε0, hV.hε1, hV.hr0, hV.hr1]
    rw [abs_mul]; exact (mul_le_mul hW hX (abs_nonneg _) hV.hspan_pos.le).trans_eq (by ring)
  have hdecomp : sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.initParams (P.datasetX i) j =
      (P.initParams 0).W j col0 * P.datasetX i col0 + (P.initParams 0).W j col1 * P.datasetX i col1 +
      ((P.initParams 0).W j colP * P.datasetX i colP + (P.initParams 0).W j colId * P.datasetX i colId) := by
    unfold sharedUnitPre
    have hsub : ∑ col : Fin P.d, (P.initParams 0).W j col * P.datasetX i col =
        ∑ col ∈ ({col0, col1, colP, colId} : Finset (Fin P.d)), (P.initParams 0).W j col * P.datasetX i col := by
      symm; refine Finset.sum_subset (Finset.subset_univ _) fun col _ hnot => ?_
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or, Fin.ext_iff] at hnot
      have hx0 : P.datasetX i col = 0 := by
        dsimp [SharedTwoStageParams.datasetX]; rw [ite_eq_right hnot.1, ite_eq_right hnot.2.1]
        by_cases hk : col.val < 2 + P.k_sib
        · rw [ite_eq_left hk]; by_cases hi : i.val < P.n_clean
          · rw [ite_eq_left hi, ite_eq_right (by simpa [colP, pairColNat, hi] using hnot.2.2.1)]
          · rw [ite_eq_right hi]
        · rw [ite_eq_right hk, ite_eq_right hnot.2.2.2]
      rw [hx0, mul_zero]
    have ⟨hge, hlt⟩ := pairColNat_bounds P i
    rw [hsub, Finset.sum_insert (by simp [col0, col1, colP, colId, Fin.ext_iff]; omega),
      Finset.sum_insert (by simp [col1, colP, colId, Fin.ext_iff]; omega),
      Finset.sum_insert (by simp [colP, colId, Fin.ext_iff]; omega), Finset.sum_singleton]; ring
  have hP := abs_le.mp (htail2 colP (pairColNat_bounds P i).1)
  have hI := abs_le.mp (htail2 colId (by dsimp [colId]; omega))
  rw [hdecomp, hcol0, hcol1]; refine ⟨fun hs => ?_, fun hns => ?_⟩
  · rw [ite_eq_left hs]; constructor <;> linarith [hV.hspan_le]
  · rw [ite_eq_right hns]; linarith [hV.hspan_le]

lemma box_pre_bounds (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (j : Fin P.m) (i : Fin P.n) :
    (P.isPlusUnit j = P.isPlusSample i →
      0 < sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j ∧
      sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j ≤ 3 * P.σ_w) ∧
    (P.isPlusUnit j ≠ P.isPlusSample i →
      sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j < 0) := by
  have hdiff : |sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j -
      sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.initParams (P.datasetX i) j| ≤ P.ε_span / 4 := by
    let dw := vanillaFirstLayerUnitWeight P.setting j θ - vanillaFirstLayerUnitWeight P.setting j P.initParams
    have hin : sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j -
        sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.initParams (P.datasetX i) j =
        inner ℝ dw (WithLp.toLp 2 (P.datasetX i)) := by
      unfold sharedUnitPre; rw [← Finset.sum_sub_distrib, PiLp.inner_apply]
      refine Finset.sum_congr rfl fun col _ => ?_
      change (θ 0).W j col * P.datasetX i col - (P.initParams 0).W j col * P.datasetX i col =
        P.datasetX i col * ((θ 0).W j col - (P.initParams 0).W j col); ring
    have hdw_le : ‖dw‖ ≤ ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ := by
      rw [← Real.sqrt_sq (norm_nonneg dw),
        ← Real.sqrt_sq (norm_nonneg (vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams))]
      refine Real.sqrt_le_sqrt ?_; rw [euclidSpace_norm_sq_eq_sum, euclidSpace_norm_sq_eq_sum]
      let emb : Fin P.d ↪ VanillaParamIdx P.setting.model :=
        ⟨fun col => ⟨0, Sum.inl (j, col)⟩, fun _ _ h => (Prod.ext_iff.mp (Sum.inl.inj (eq_of_heq (Sigma.mk.inj h).2))).2⟩
      have hsum_eq : ∑ col : Fin P.d, (dw col) ^ 2 =
          ∑ idx ∈ Finset.univ.image emb, ((vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams) idx) ^ 2 := by
        symm; exact Finset.sum_image (fun _ _ _ _ h => emb.injective h)
      change ∑ col : Fin P.d, (dw col) ^ 2 ≤ _
      rw [hsum_eq]
      exact Finset.sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _
    have hX := sharedDatasetX_norm_le_one P hV.hα0 hV.hα1 hV.hε0.le hV.hε1 hV.hr0.le hV.hr1 i
    rw [hin]; exact (abs_real_inner_le_norm _ _).trans ((mul_le_mul (hdw_le.trans hθ) hX (norm_nonneg _) (by linarith [hV.hspan_pos])).trans_eq (mul_one _))
  obtain ⟨hl, hu⟩ := abs_le.mp hdiff; obtain ⟨h0p, h0n⟩ := initPre_bounds P hV j i
  exact ⟨fun hs => ⟨by linarith [(h0p hs).1, hV.hspan_le, hV.hσ_pos], by linarith [(h0p hs).2, hV.hspan_le, hV.hσ_pos]⟩,
    fun hns => by linarith [h0n hns, hV.hspan_le, hV.hσ_pos]⟩

lemma initW1_abs_le (P : SharedTwoStageParams) (hV : SharedStageValid P) (c : Fin P.C) (j : Fin P.m) :
    |(P.initParams 1).W c j| ≤ (P.A0_t + P.B0_t) / (P.q_rep : ℝ) := by
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := by have := P.hq_rep; exact Nat.cast_pos.mpr (by omega)
  rw [initParams_W1_at]; unfold SharedTwoStageParams.initW1Entry
  split_ifs <;> [exact (abs_add_le _ _).trans_eq (by rw [abs_div, abs_div, abs_of_pos hV.hA0_pos, abs_of_nonneg hV.hB0_nn, abs_of_pos hq]; ring);
    exact (abs_sub _ _).trans_eq (by rw [abs_div, abs_div, abs_of_pos hV.hA0_pos, abs_of_nonneg hV.hB0_nn, abs_of_pos hq]; ring);
    (rw [abs_div, abs_of_pos hV.hA0_pos, abs_of_pos hq]; exact div_le_div_of_nonneg_right (by linarith [hV.hB0_nn]) hq.le);
    (rw [abs_neg, abs_div, abs_of_pos hV.hA0_pos, abs_of_pos hq]; exact div_le_div_of_nonneg_right (by linarith [hV.hB0_nn]) hq.le)]

lemma shared_box_logits_abs_le (P : SharedTwoStageParams) (hV : SharedStageValid P)
    {θ : VanillaParams P.setting.model}
    (hθ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams‖ ≤ P.ε_span / 4)
    (i : Fin P.n) (c : Fin P.C) :
    |vanillaLogits P.modelConfig θ (P.datasetX i) c| ≤ 1 / 64 := by
  rw [shared_vanillaLogits_eq]
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := by have := P.hq_rep; exact Nat.cast_pos.mpr (by omega)
  let S_act := Finset.univ.filter fun j : Fin P.m => P.isPlusUnit j = P.isPlusSample i
  have hsplit : ∑ j : Fin P.m, (θ 1).W c j * relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) =
      ∑ j ∈ S_act, (P.initParams 1).W c j * relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) +
      ∑ j ∈ S_act, ((θ 1).W c j - (P.initParams 1).W c j) * relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) := by
    have hsub : ∑ j ∈ S_act, (θ 1).W c j * relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) =
        ∑ j : Fin P.m, (θ 1).W c j * relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) := by
      refine Finset.sum_subset (Finset.subset_univ _) fun j _ hnot => ?_
      have hneg := (box_pre_bounds P hV hθ j i).2 (fun h => hnot (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h⟩))
      rw [show relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j) = 0 from max_eq_right hneg.le, mul_zero]
    rw [← hsub, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hrl_bd : ∀ j ∈ S_act, |relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j)| ≤ 3 * P.σ_w := fun j hj => by
    have ⟨hp, hu⟩ := (box_pre_bounds P hV hθ j i).1 (Finset.mem_filter.mp hj).2
    unfold relu; rw [abs_of_nonneg (le_max_right _ _), max_eq_left hp.le]; exact hu
  have h1 : |∑ j ∈ S_act, (P.initParams 1).W c j * relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j)| ≤
      3 * (P.k_sib : ℝ) * (P.A0_t + P.B0_t) * P.σ_w := by
    have hnn_bd : 0 ≤ (P.A0_t + P.B0_t) / (P.q_rep : ℝ) :=
      div_nonneg (add_nonneg hV.hA0_pos.le hV.hB0_nn) hq.le
    calc |∑ j ∈ S_act, _| ≤ ∑ j ∈ S_act, |(P.initParams 1).W c j| * |relu _| :=
          (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => by rw [abs_mul])
      _ ≤ ∑ _j ∈ S_act, ((P.A0_t + P.B0_t) / (P.q_rep : ℝ) * (3 * P.σ_w)) :=
          Finset.sum_le_sum fun j hj => mul_le_mul (initW1_abs_le P hV c j) (hrl_bd j hj) (abs_nonneg _) hnn_bd
      _ = (S_act.card : ℝ) * ((P.A0_t + P.B0_t) / (P.q_rep : ℝ) * (3 * P.σ_w)) := by rw [Finset.sum_const, nsmul_eq_mul]
      _ = 3 * (P.k_sib : ℝ) * (P.A0_t + P.B0_t) * P.σ_w * ((P.q_rep : ℝ) / (P.q_rep : ℝ)) := by
          rw [card_isPlusUnit P (P.isPlusSample i), Nat.cast_mul]; ring
      _ = 3 * (P.k_sib : ℝ) * (P.A0_t + P.B0_t) * P.σ_w := by rw [div_self hq.ne', mul_one]
  have h2 : |∑ j ∈ S_act, ((θ 1).W c j - (P.initParams 1).W c j) * relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j)| ≤
      3 * (P.ε_span / 4) := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq S_act
      (fun j => (θ 1).W c j - (P.initParams 1).W c j)
      (fun j => relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j))
    have hdw1 : ∑ j ∈ S_act, ((θ 1).W c j - (P.initParams 1).W c j) ^ 2 ≤ (P.ε_span / 4) ^ 2 := by
      refine le_trans ?_ (pow_le_pow_left₀ (norm_nonneg _) hθ 2)
      rw [euclidSpace_norm_sq_eq_sum]
      let emb : Fin P.m ↪ VanillaParamIdx P.setting.model :=
        ⟨fun j => ⟨1, Sum.inl (c, j)⟩, fun _ _ h => (Prod.ext_iff.mp (Sum.inl.inj (eq_of_heq (Sigma.mk.inj h).2))).2⟩
      have hsum_eq : ∑ j : Fin P.m, ((θ 1).W c j - (P.initParams 1).W c j) ^ 2 =
          ∑ idx ∈ Finset.univ.image emb, ((vanillaParamsToEuclid θ - vanillaParamsToEuclid P.initParams) idx) ^ 2 := by
        symm; exact Finset.sum_image (fun _ _ _ _ h => emb.injective h)
      exact (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun _ _ _ => sq_nonneg _).trans
        (by rw [hsum_eq]; exact Finset.sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _)
    have hrl_sq : ∑ j ∈ S_act, (relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j)) ^ 2 ≤ 9 := by
      have hsub_le : ∑ j ∈ S_act, (relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j)) ^ 2 ≤ ∑ _j ∈ S_act, (3 * P.σ_w) ^ 2 :=
        Finset.sum_le_sum fun j hj => by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hrl_bd j hj) 2
      have hcard_le : (S_act.card : ℝ) ≤ (P.m : ℝ) := by
        exact_mod_cast (Finset.card_le_univ S_act).trans_eq (Fintype.card_fin P.m)
      rw [Finset.sum_const, nsmul_eq_mul] at hsub_le
      calc ∑ j ∈ S_act, (relu (sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j)) ^ 2
          ≤ (S_act.card : ℝ) * (3 * P.σ_w) ^ 2 := hsub_le
        _ = (S_act.card : ℝ) * (9 * P.σ_w ^ 2) := by ring
        _ ≤ 9 * ((P.m : ℝ) * P.σ_w ^ 2) := by nlinarith [sq_nonneg P.σ_w]
        _ ≤ 9 := by linarith [hV.hm_σ]
    have hsq_tot : (∑ j ∈ S_act, ((θ 1).W c j - (P.initParams 1).W c j) * relu _) ^ 2 ≤ (3 * (P.ε_span / 4)) ^ 2 :=
      (hcs.trans (mul_le_mul hdw1 hrl_sq (Finset.sum_nonneg fun _ _ => sq_nonneg _) (by positivity))).trans_eq (by ring)
    exact le_of_sq_le_sq (by simpa [sq_abs] using hsq_tot) (by linarith [hV.hspan_pos])
  rw [hsplit]; exact (abs_add_le _ _).trans ((add_le_add h1 h2).trans hV.hκ_small)

lemma initW1_sum_eq_zero_unit0 (P : SharedTwoStageParams) {j₀ : Fin P.m}
    (hj₀ : P.unitClass j₀ = ⟨0, P.hC_pos⟩) : ∑ c : Fin P.C, (P.initParams 1).W c j₀ = 0 := by
  have hk2 : 2 ≤ P.k_sib := by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib]; omega
  have hk_pos : 0 < P.k_sib := by omega
  have hsib : P.siblingPartner ⟨0, P.hC_pos⟩ = ⟨1, by have := P.hk_half; dsimp [SharedTwoStageParams.C]; omega⟩ := by ext; simp [SharedTwoStageParams.siblingPartner]
  have hval : ∀ c : Fin P.C, (P.initParams 1).W c j₀ =
      (if c.val < P.k_sib then P.A0_t / (P.q_rep : ℝ) else -(P.A0_t / (P.q_rep : ℝ))) +
      (if c.val = 0 then P.B0_t / (P.q_rep : ℝ) else if c.val = 1 then -(P.B0_t / (P.q_rep : ℝ)) else 0) := fun c => by
    rw [initParams_W1_at]; unfold SharedTwoStageParams.initW1Entry; simp only [hj₀, hk_pos, iff_true, hsib]
    by_cases hck : c.val < P.k_sib
    · rw [ite_eq_left hck, ite_eq_left hck]
      by_cases hc0 : c.val = 0
      · rw [ite_eq_left (Fin.ext hc0), ite_eq_left hc0]
      · rw [ite_eq_right (fun h => hc0 (congrArg Fin.val h)), ite_eq_right hc0]
        by_cases hc1 : c.val = 1
        · rw [ite_eq_left (Fin.ext hc1), ite_eq_left hc1]; ring
        · rw [ite_eq_right (fun h => hc1 (congrArg Fin.val h)), ite_eq_right hc1]; ring
    · rw [ite_eq_right hck, ite_eq_right hck, ite_eq_right (by omega : c.val ≠ 0), ite_eq_right (by omega : c.val ≠ 1)]; ring
  simp_rw [hval, Finset.sum_add_distrib]
  have hC_eq : P.C = 2 * P.k_sib := by dsimp [SharedTwoStageParams.C, SharedTwoStageParams.k_sib]; ring
  let S_lt := Finset.univ.filter fun c : Fin P.C => c.val < P.k_sib
  have hc_lt : S_lt.card = P.k_sib := (Finset.card_bij (t := (Finset.univ : Finset (Fin P.k_sib)))
    (fun c hc => ⟨c.val, (Finset.mem_filter.mp hc).2⟩)
    (fun _ _ => Finset.mem_univ _) (fun _ _ _ _ h => Fin.ext (by have hv := congrArg Fin.val h; exact hv))
    fun r _ => ⟨⟨r.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, r.isLt⟩, rfl⟩).trans (by simp)
  have hc_ge : S_ltᶜ.card = P.k_sib := by have := Finset.card_compl S_lt; rw [Fintype.card_fin, hc_lt] at this; omega
  have h1 : ∑ c : Fin P.C, (if c.val < P.k_sib then P.A0_t / (P.q_rep : ℝ) else -(P.A0_t / (P.q_rep : ℝ))) = 0 := by
    rw [← Finset.sum_add_sum_compl S_lt, Finset.sum_congr rfl fun c hc => ite_eq_left (Finset.mem_filter.mp hc).2,
      Finset.sum_congr rfl fun c hc => ite_eq_right (by simpa [S_lt] using Finset.mem_compl.mp hc),
      Finset.sum_const, Finset.sum_const, hc_lt, hc_ge, nsmul_eq_mul, nsmul_eq_mul]; ring
  have h2 : ∑ c : Fin P.C, (if c.val = 0 then P.B0_t / (P.q_rep : ℝ) else if c.val = 1 then -(P.B0_t / (P.q_rep : ℝ)) else 0) = 0 := by
    let c0 : Fin P.C := ⟨0, P.hC_pos⟩; let c1 : Fin P.C := ⟨1, by have := P.hk_half; dsimp [SharedTwoStageParams.C]; omega⟩
    rw [show ∑ c : Fin P.C, _ = ∑ c ∈ ({c0, c1} : Finset (Fin P.C)), _ from by
      symm; refine Finset.sum_subset (Finset.subset_univ _) fun c _ hnot => ?_
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or, Fin.ext_iff, c0, c1] at hnot
      rw [ite_eq_right hnot.1, ite_eq_right hnot.2], Finset.sum_pair (by simp [c0, c1])]; simp [c0, c1]
  rw [h1, h2, add_zero]

end
end
end Paper.Witnesses.SharedStageReLU
