module
public import Paper.Assumptions.A3.SmallFullRankInit
public import Paper.Derived.ConservationBreaking
public import Paper.Derived.NoisyDilution
public import Paper.Math.Ratchet.StochasticMarginHitting
import Mathlib.Tactic
/-! # Paper.Witnesses.SharedStageReLU.Model.SharedStageModel — Shared-Width 2-Layer Bias-Free ReLU Model & Stage-0 Bounds -/

namespace Paper.CoherentFitting
open Paper.Vanilla Paper.Ch5
open scoped BigOperators
@[expose] public section
noncomputable section
set_option autoImplicit false
/-! ## Section 1: Concrete Bias-Free Shared 2-Layer ReLU Config & Coordinate Formulas -/

abbrev sharedTwoLayerReLUConfig (d m C : ℕ) (hd : 0 < d) (_hm : 0 < m) (hC : 0 < C) : VanillaModelConfig :=
  { depth := 1, widths := ![d, m, C], activation := .relu,
    hd_in := by simpa using hd, hd_out := by simpa using hC, useBias := false }
def sharedUnitPre (d m C : ℕ) (hd : 0 < d) (hm : 0 < m) (hC : 0 < C) (θ : VanillaParams (sharedTwoLayerReLUConfig d m C hd hm hC)) (x : Fin d → ℝ) (j : Fin m) : ℝ :=
  ∑ col : Fin d, (θ 0).W j col * x col
private lemma shared_biasFactor_eq_zero (d m C : ℕ) (hd : 0 < d) (hm : 0 < m) (hC : 0 < C) : biasFactor (sharedTwoLayerReLUConfig d m C hd hm hC) = 0 := by unfold biasFactor sharedTwoLayerReLUConfig; simp
private lemma shared_vanillaActivations_zero_eq (d m C : ℕ) (hd : 0 < d) (hm : 0 < m) (hC : 0 < C) (θ : VanillaParams (sharedTwoLayerReLUConfig d m C hd hm hC)) (x : Fin d → ℝ) (col : Fin d) :
    vanillaActivations (sharedTwoLayerReLUConfig d m C hd hm hC) θ x 0 col = x col := rfl
private lemma shared_vanillaActivations_one_eq (d m C : ℕ) (hd : 0 < d) (hm : 0 < m) (hC : 0 < C) (θ : VanillaParams (sharedTwoLayerReLUConfig d m C hd hm hC)) (x : Fin d → ℝ) (j : Fin m) :
    vanillaActivations (sharedTwoLayerReLUConfig d m C hd hm hC) θ x 1 j = relu (sharedUnitPre d m C hd hm hC θ x j) := by
  let cfg := sharedTwoLayerReLUConfig d m C hd hm hC; change vanillaActivations cfg θ x (0 : Fin 2).succ j = _
  unfold vanillaActivations; erw [Fin.induction_succ, ite_eq_left (by simp [cfg] : (0 : Fin 2).val < cfg.depth)]
  change cfg.activation.eval (((θ 0).W j ⬝ᵥ vanillaActivations cfg θ x 0) + biasFactor cfg * (θ 0).b j) = _; rw [shared_biasFactor_eq_zero, zero_mul, add_zero]
  exact congrArg relu (Finset.sum_congr rfl fun col _ => by erw [shared_vanillaActivations_zero_eq d m C hd hm hC θ x col])
theorem shared_vanillaLogits_eq (d m C : ℕ) (hd : 0 < d) (hm : 0 < m) (hC : 0 < C) (θ : VanillaParams (sharedTwoLayerReLUConfig d m C hd hm hC)) (x : Fin d → ℝ) (c : Fin C) : vanillaLogits (sharedTwoLayerReLUConfig d m C hd hm hC) θ x c =
      ∑ j : Fin m, (θ 1).W c j * relu (sharedUnitPre d m C hd hm hC θ x j) := by
  let cfg := sharedTwoLayerReLUConfig d m C hd hm hC; change vanillaActivations cfg θ x (1 : Fin 2).succ c = _
  unfold vanillaActivations; erw [Fin.induction_succ, ite_eq_right (by simp [cfg] : ¬ ((1 : Fin 2).val < cfg.depth))]
  change ((θ 1).W c ⬝ᵥ vanillaActivations cfg θ x 1) + biasFactor cfg * (θ 1).b c = _; rw [shared_biasFactor_eq_zero, zero_mul, add_zero]
  exact Finset.sum_congr rfl fun j _ => by erw [shared_vanillaActivations_one_eq d m C hd hm hC θ x j]
theorem shared_vanillaSampleCEGrad_eq (d m C : ℕ) (hd : 0 < d) (hm : 0 < m) (hC : 0 < C) (data : VanillaDataset d C) (opt : VanillaOptimizerConfig data.n_samples) (idx : Fin data.n_samples)
    (θ : VanillaParams (sharedTwoLayerReLUConfig d m C hd hm hC)) : let setting : VanillaSetting := ⟨sharedTwoLayerReLUConfig d m C hd hm hC, data, opt⟩
    (∀ j col, (vanillaSampleCEGrad setting idx θ 0).W j col = if 0 < sharedUnitPre d m C hd hm hC θ (data.X idx) j then
      (∑ c : Fin C, vanillaCELogitGrad (vanillaLogits setting.model θ (data.X idx)) (data.Y idx) c * (θ 1).W c j) * data.X idx col else 0) ∧ (∀ c j, (vanillaSampleCEGrad setting idx θ 1).W c j =
      vanillaCELogitGrad (vanillaLogits setting.model θ (data.X idx)) (data.Y idx) c * relu (sharedUnitPre d m C hd hm hC θ (data.X idx) j)) ∧ (∀ i, (vanillaSampleCEGrad setting idx θ i).b = 0) := by
  intro setting; let cfg := sharedTwoLayerReLUConfig d m C hd hm hC; let x := data.X idx; let δ := vanillaCELogitGrad (vanillaLogits cfg θ x) (data.Y idx)
  have hs1 : ∀ c : Fin C, vanillaBackpropSensitivities cfg θ x δ 1 c = δ c := fun c => by change vanillaBackpropSensitivities cfg θ x δ (Fin.last 1) c = δ c; unfold vanillaBackpropSensitivities; erw [Fin.reverseInduction_last]
  have hp0 : ∀ j : Fin m, vanillaPreactivations cfg θ x 0 j = sharedUnitPre d m C hd hm hC θ x j := fun j => by unfold vanillaPreactivations sharedUnitPre; rw [shared_biasFactor_eq_zero, zero_mul, add_zero]; exact Finset.sum_congr rfl fun col _ => by erw [shared_vanillaActivations_zero_eq d m C hd hm hC θ x col]
  refine ⟨fun j col => ?_, fun c j => by
    change vanillaBackpropSensitivities cfg θ x δ 1 c * vanillaActivations cfg θ x 1 j = _; erw [hs1 c, shared_vanillaActivations_one_eq d m C hd hm hC θ x j],
    fun i => by ext r; change biasFactor cfg * _ = 0; rw [shared_biasFactor_eq_zero, zero_mul]⟩
  have hs0 : vanillaBackpropSensitivities cfg θ x δ 0 j = (if 0 < sharedUnitPre d m C hd hm hC θ x j then (1 : ℝ) else 0) * ∑ c : Fin C, δ c * (θ 1).W c j := by
    change vanillaBackpropSensitivities cfg θ x δ (0 : Fin 1).castSucc j = _; unfold vanillaBackpropSensitivities; erw [Fin.reverseInduction_castSucc]; dsimp only
    change cfg.activation.deriv (vanillaPreactivations cfg θ x 0 j) * Matrix.mulVec (Matrix.transpose (θ 1).W) (vanillaBackpropSensitivities cfg θ x δ 1) j = _
    erw [hp0 j]; dsimp [cfg, sharedTwoLayerReLUConfig, VanillaActivation.deriv]; simp only [Matrix.mulVec, dotProduct]; congr 1; exact Finset.sum_congr rfl fun c _ => by erw [hs1 c]; exact mul_comm _ _
  change vanillaBackpropSensitivities cfg θ x δ 0 j * vanillaActivations cfg θ x 0 col = _; erw [hs0, shared_vanillaActivations_zero_eq d m C hd hm hC θ x col]
  by_cases h : 0 < sharedUnitPre d m C hd hm hC θ x j
  · rw [ite_eq_left h, ite_eq_left h, one_mul]
  · rw [ite_eq_right h, ite_eq_right h, zero_mul, zero_mul]
theorem shared_vanillaSampleCEGrad_W0_eq (d m C : ℕ) (hd : 0 < d) (hm : 0 < m) (hC : 0 < C) (data : VanillaDataset d C) (opt : VanillaOptimizerConfig data.n_samples) (idx : Fin data.n_samples)
    (θ : VanillaParams (sharedTwoLayerReLUConfig d m C hd hm hC)) (j : Fin m) (col : Fin d) : let setting : VanillaSetting := ⟨sharedTwoLayerReLUConfig d m C hd hm hC, data, opt⟩
    (vanillaSampleCEGrad setting idx θ 0).W j col = if 0 < sharedUnitPre d m C hd hm hC θ (data.X idx) j then
      (∑ c : Fin C, vanillaCELogitGrad (vanillaLogits setting.model θ (data.X idx)) (data.Y idx) c * (θ 1).W c j) * data.X idx col else 0 := (shared_vanillaSampleCEGrad_eq d m C hd hm hC data opt idx θ).1 j col
theorem shared_vanillaSampleCEGrad_W1_eq (d m C : ℕ) (hd : 0 < d) (hm : 0 < m) (hC : 0 < C) (data : VanillaDataset d C) (opt : VanillaOptimizerConfig data.n_samples) (idx : Fin data.n_samples)
    (θ : VanillaParams (sharedTwoLayerReLUConfig d m C hd hm hC)) (c : Fin C) (j : Fin m) : let setting : VanillaSetting := ⟨sharedTwoLayerReLUConfig d m C hd hm hC, data, opt⟩; (vanillaSampleCEGrad setting idx θ 1).W c j =
      vanillaCELogitGrad (vanillaLogits setting.model θ (data.X idx)) (data.Y idx) c * relu (sharedUnitPre d m C hd hm hC θ (data.X idx) j) := (shared_vanillaSampleCEGrad_eq d m C hd hm hC data opt idx θ).2.1 c j
theorem shared_vanillaSampleCEGrad_b_eq (d m C : ℕ) (hd : 0 < d) (hm : 0 < m) (hC : 0 < C) (data : VanillaDataset d C) (opt : VanillaOptimizerConfig data.n_samples) (idx : Fin data.n_samples)
    (θ : VanillaParams (sharedTwoLayerReLUConfig d m C hd hm hC)) (i : Fin 2) : (vanillaSampleCEGrad ⟨sharedTwoLayerReLUConfig d m C hd hm hC, data, opt⟩ idx θ i).b = 0 :=
  (shared_vanillaSampleCEGrad_eq d m C hd hm hC data opt idx θ).2.2 i
theorem shared_vanillaCESGDStep_W0_eq (d m C : ℕ) (hd : 0 < d) (hm : 0 < m) (hC : 0 < C) (data : VanillaDataset d C) (opt : VanillaOptimizerConfig data.n_samples) (B : Fin opt.batchSize → Fin data.n_samples)
    (θ : VanillaParams (sharedTwoLayerReLUConfig d m C hd hm hC)) (j : Fin m) (col : Fin d) : let setting : VanillaSetting := ⟨sharedTwoLayerReLUConfig d m C hd hm hC, data, opt⟩
    (vanillaCESGDStep setting B θ 0).W j col = (θ 0).W j col - opt.η * ((opt.batchSize : ℝ)⁻¹ * ∑ s : Fin opt.batchSize,
      if 0 < sharedUnitPre d m C hd hm hC θ (data.X (B s)) j then
        (∑ c : Fin C, vanillaCELogitGrad (vanillaLogits setting.model θ (data.X (B s))) (data.Y (B s)) c * (θ 1).W c j) * data.X (B s) col else 0) := by
  intro setting; change (θ 0).W j col - opt.η * ((opt.batchSize : ℝ)⁻¹ * ∑ s, (vanillaSampleCEGrad setting (B s) θ 0).W j col) = _; congr 3; exact Finset.sum_congr rfl fun s _ => shared_vanillaSampleCEGrad_W0_eq d m C hd hm hC data opt (B s) θ j col
theorem shared_vanillaCESGDStep_W1_eq (d m C : ℕ) (hd : 0 < d) (hm : 0 < m) (hC : 0 < C) (data : VanillaDataset d C) (opt : VanillaOptimizerConfig data.n_samples) (B : Fin opt.batchSize → Fin data.n_samples)
    (θ : VanillaParams (sharedTwoLayerReLUConfig d m C hd hm hC)) (c : Fin C) (j : Fin m) : let setting : VanillaSetting := ⟨sharedTwoLayerReLUConfig d m C hd hm hC, data, opt⟩
    (vanillaCESGDStep setting B θ 1).W c j = (θ 1).W c j - opt.η * ((opt.batchSize : ℝ)⁻¹ * ∑ s : Fin opt.batchSize,
      vanillaCELogitGrad (vanillaLogits setting.model θ (data.X (B s))) (data.Y (B s)) c * relu (sharedUnitPre d m C hd hm hC θ (data.X (B s)) j)) := by
  intro setting; change (θ 1).W c j - opt.η * ((opt.batchSize : ℝ)⁻¹ * ∑ s, (vanillaSampleCEGrad setting (B s) θ 1).W c j) = _; congr 3; exact Finset.sum_congr rfl fun s _ => shared_vanillaSampleCEGrad_W1_eq d m C hd hm hC data opt (B s) θ c j
theorem shared_vanillaCESGDStep_b_eq (d m C : ℕ) (hd : 0 < d) (hm : 0 < m) (hC : 0 < C)
    (data : VanillaDataset d C) (opt : VanillaOptimizerConfig data.n_samples) (B : Fin opt.batchSize → Fin data.n_samples) (θ : VanillaParams (sharedTwoLayerReLUConfig d m C hd hm hC)) (i : Fin 2) :
    (vanillaCESGDStep ⟨sharedTwoLayerReLUConfig d m C hd hm hC, data, opt⟩ B θ i).b = (θ i).b := by
  let setting : VanillaSetting := ⟨sharedTwoLayerReLUConfig d m C hd hm hC, data, opt⟩; ext r; change (θ i).b r - opt.η * ((opt.batchSize : ℝ)⁻¹ * ∑ s, (vanillaSampleCEGrad setting (B s) θ i).b r) = _; simp [setting, fun s => congrFun (shared_vanillaSampleCEGrad_b_eq d m C hd hm hC data opt (B s) θ i) r]
/-! ## Section 2: `SharedTwoStageParams`, Derived Setting, Initialization & Observables -/

structure SharedTwoStageParams where
  k_half : ℕ
  q_clean : ℕ
  q_rep : ℕ
  m_b : ℕ
  hk_half : 1 ≤ k_half
  hq_clean : 4 ≤ q_clean
  hq_rep : 2 ≤ q_rep
  hm_b : 1 ≤ m_b
  hwidth_cover : 2 + 2 * k_half + (4 * k_half * q_clean + 2) ≤ 4 * k_half * q_rep
  (α A0_t B0_t σ_w ε_span ε_cl r_id η : ℝ)
  batches : ℕ → Fin m_b → Fin (4 * k_half * q_clean + 2) := fun _ _ => ⟨0, Nat.zero_lt_succ _⟩
namespace SharedTwoStageParams
abbrev k_sib (P : SharedTwoStageParams) : ℕ := 2 * P.k_half
abbrev C (P : SharedTwoStageParams) : ℕ := 4 * P.k_half
abbrev n_clean (P : SharedTwoStageParams) : ℕ := P.C * P.q_clean
abbrev n (P : SharedTwoStageParams) : ℕ := P.n_clean + 2
abbrev d (P : SharedTwoStageParams) : ℕ := 2 + P.k_sib + P.n
abbrev m (P : SharedTwoStageParams) : ℕ := P.C * P.q_rep
lemma hd_pos (P : SharedTwoStageParams) : 0 < P.d := by dsimp [d]; omega
lemma hm_pos (P : SharedTwoStageParams) : 0 < P.m := by have := P.hk_half; have := P.hq_rep; dsimp [m, C]; nlinarith
lemma hC_pos (P : SharedTwoStageParams) : 0 < P.C := by have := P.hk_half; dsimp [C]; omega
lemma hn_ge_two (P : SharedTwoStageParams) : 2 ≤ P.n := by dsimp [n]; omega
lemma hn_pos (P : SharedTwoStageParams) : 0 < P.n := by have := P.hn_ge_two; omega
abbrev modelConfig (P : SharedTwoStageParams) : VanillaModelConfig := sharedTwoLayerReLUConfig P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos
def isPlusSample (P : SharedTwoStageParams) (i : Fin P.n) : Bool :=
  if i.val < P.n_clean then decide (i.val / P.q_clean < P.k_sib) else decide (i.val = P.n_clean)
def datasetY (P : SharedTwoStageParams) (i : Fin P.n) : Fin P.C :=
  if h : i.val < P.n_clean then ⟨i.val / P.q_clean, Nat.div_lt_of_lt_mul (by dsimp [n_clean] at h; linarith)⟩
  else if i.val = P.n_clean then ⟨P.k_sib, by have := P.hk_half; dsimp [k_sib, C]; omega⟩ else ⟨0, P.hC_pos⟩
def datasetX (P : SharedTwoStageParams) (i : Fin P.n) (col : Fin P.d) : ℝ :=
  if col.val = 0 then (if P.isPlusSample i then (1 / 2 : ℝ) else -(1 / 2 : ℝ)) else if col.val = 1 then (1 / 2 : ℝ)
  else if col.val < 2 + P.k_sib then if i.val < P.n_clean then
    let c := i.val / P.q_clean; let p := if c < P.k_sib then 2 + c / 2 else 2 + P.k_half + (c - P.k_sib) / 2; if col.val = p then (if c % 2 = 0 then P.α / 2 else -(P.α / 2)) else 0 else 0
  else if col.val = 2 + P.k_sib + i.val then (if i.val < P.n_clean then P.ε_cl else P.r_id) else 0
abbrev setting (P : SharedTwoStageParams) : VanillaSetting :=
  { model := P.modelConfig, data := { n_samples := P.n, hn_samples := P.hn_ge_two, X := P.datasetX, Y := P.datasetY },
    opt := { η := P.η, batchSize := P.m_b, hbatchSize := P.hm_b, batches := P.batches } }
def unitClass (P : SharedTwoStageParams) (j : Fin P.m) : Fin P.C :=
  ⟨j.val / P.q_rep, Nat.div_lt_of_lt_mul (by have hj := j.isLt; dsimp [m] at hj; linarith)⟩
def isPlusUnit (P : SharedTwoStageParams) (j : Fin P.m) : Bool := decide ((P.unitClass j).val < P.k_sib)
def siblingPartner (P : SharedTwoStageParams) (c : Fin P.C) : Fin P.C :=
  ⟨if c.val % 2 = 0 then c.val + 1 else c.val - 1, by have hc := c.isLt; dsimp [C] at hc ⊢; split_ifs <;> omega⟩
def spanUnitIdx (P : SharedTwoStageParams) (k : ℕ) : ℕ := if k + 1 < P.k_sib * P.q_rep then k + 1 else k + 2
def initW1Entry (P : SharedTwoStageParams) (c : Fin P.C) (j : Fin P.m) : ℝ :=
  if (c.val < P.k_sib ↔ (P.unitClass j).val < P.k_sib) then
    (if c = P.unitClass j then P.A0_t / (P.q_rep : ℝ) + P.B0_t / (P.q_rep : ℝ) else if c = P.siblingPartner (P.unitClass j) then P.A0_t / (P.q_rep : ℝ) - P.B0_t / (P.q_rep : ℝ) else P.A0_t / (P.q_rep : ℝ))
  else -(P.A0_t / (P.q_rep : ℝ))
def initParams (P : SharedTwoStageParams) : VanillaParams P.modelConfig :=
  Fin.cases { W := Matrix.of fun j col => if col.val = 0 then (if P.isPlusUnit j then 3 * P.σ_w else -3 * P.σ_w)
      else if col.val = 1 then 2 * P.σ_w else if P.spanUnitIdx (col.val - 2) = j.val then P.ε_span else 0, b := 0 } (fun k => Fin.cases { W := Matrix.of P.initW1Entry, b := 0 } (fun z => Fin.elim0 z) k)
lemma siblingPartner_ne (P : SharedTwoStageParams) (c : Fin P.C) : P.siblingPartner c ≠ c := by
  intro h; have hv := congrArg Fin.val h; dsimp [siblingPartner] at hv; split_ifs at hv <;> omega
lemma siblingPartner_superclass (P : SharedTwoStageParams) (c : Fin P.C) : ((P.siblingPartner c).val < P.k_sib) ↔ (c.val < P.k_sib) := by dsimp [siblingPartner, k_sib]; split_ifs <;> omega
def cleanIndices (P : SharedTwoStageParams) : Finset (Fin P.n) := Finset.univ.filter fun i => i.val < P.n_clean
def noisyIndices (P : SharedTwoStageParams) : Finset (Fin P.n) := Finset.univ.filter fun i => P.n_clean ≤ i.val
lemma cleanIndices_nonempty (P : SharedTwoStageParams) : P.cleanIndices.Nonempty := ⟨⟨0, P.hn_pos⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by have := P.hk_half; have := P.hq_clean; dsimp [n_clean, C]; nlinarith⟩⟩
lemma noisyIndices_nonempty (P : SharedTwoStageParams) : P.noisyIndices.Nonempty := ⟨⟨P.n_clean, by dsimp [n]; omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, le_rfl⟩⟩
lemma oppositeSuperclass_nonempty (P : SharedTwoStageParams) (i : Fin P.n) : (Finset.univ.filter fun k : Fin P.C => (k.val < P.k_sib) ≠ ((P.datasetY i).val < P.k_sib)).Nonempty := by
  by_cases hy : (P.datasetY i).val < P.k_sib <;> [exact ⟨⟨P.k_sib, by have := P.hk_half; dsimp [k_sib, C]; omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by simp [hy]⟩⟩; exact ⟨⟨0, P.hC_pos⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, by have := P.hk_half; simp [(show 0 < P.k_sib by dsimp [k_sib]; omega), hy]⟩⟩]
lemma sameSuperclassOther_nonempty (P : SharedTwoStageParams) (i : Fin P.n) : (Finset.univ.filter fun k : Fin P.C => (k.val < P.k_sib) = ((P.datasetY i).val < P.k_sib) ∧ k ≠ P.datasetY i).Nonempty :=
  ⟨P.siblingPartner (P.datasetY i), Finset.mem_filter.mpr ⟨Finset.mem_univ _, propext (P.siblingPartner_superclass (P.datasetY i)), P.siblingPartner_ne (P.datasetY i)⟩⟩
def sampleCoarseMargin (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (i : Fin P.n) : ℝ :=
  (Finset.univ.filter fun k : Fin P.C => (k.val < P.k_sib) ≠ ((P.datasetY i).val < P.k_sib)).inf' (P.oppositeSuperclass_nonempty i)
    (fun k => vanillaLogits P.modelConfig θ (P.datasetX i) (P.datasetY i) - vanillaLogits P.modelConfig θ (P.datasetX i) k)
def sampleFineMargin (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (i : Fin P.n) : ℝ :=
  (Finset.univ.filter fun k : Fin P.C => (k.val < P.k_sib) = ((P.datasetY i).val < P.k_sib) ∧ k ≠ P.datasetY i).inf' (P.sameSuperclassOther_nonempty i)
    (fun k => vanillaLogits P.modelConfig θ (P.datasetX i) (P.datasetY i) - vanillaLogits P.modelConfig θ (P.datasetX i) k)
def cleanCoarseMargin (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) : ℝ := P.cleanIndices.inf' P.cleanIndices_nonempty (P.sampleCoarseMargin θ)
def cleanFineMargin (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) : ℝ := P.cleanIndices.inf' P.cleanIndices_nonempty (P.sampleFineMargin θ)
def sampleTrueVsOtherMargin (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (i : Fin P.n) : ℝ :=
  (Finset.univ.erase (P.datasetY i)).inf' ⟨P.siblingPartner (P.datasetY i), Finset.mem_erase.mpr ⟨P.siblingPartner_ne (P.datasetY i), Finset.mem_univ _⟩⟩
    (fun k => vanillaLogits P.modelConfig θ (P.datasetX i) (P.datasetY i) - vanillaLogits P.modelConfig θ (P.datasetX i) k)
def noisyMaxMargin (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) : ℝ := P.noisyIndices.sup' P.noisyIndices_nonempty (P.sampleTrueVsOtherMargin θ)
end SharedTwoStageParams
/-! ## Section 3: Dataset Geometry & Full-Rank Initialization -/

private lemma datasetX_id_col (P : SharedTwoStageParams) (s i : Fin P.n) : P.datasetX s ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩ =
      if s = i then (if i.val < P.n_clean then P.ε_cl else P.r_id) else 0 := by
  dsimp [SharedTwoStageParams.datasetX]; rw [ite_eq_right (by omega : 2 + P.k_sib + i.val ≠ 0),
    ite_eq_right (by omega : 2 + P.k_sib + i.val ≠ 1), ite_eq_right (by omega : ¬ (2 + P.k_sib + i.val < 2 + P.k_sib))]
  by_cases hs : s = i <;> [ (subst hs; rw [ite_eq_left rfl, ite_eq_left rfl]); rw [ite_eq_right hs, ite_eq_right (fun h => hs (Fin.ext (by omega)))] ]
theorem sharedDatasetX_linearIndependent (P : SharedTwoStageParams) (hε : 0 < P.ε_cl) (hr : 0 < P.r_id) : LinearIndependent ℝ (fun i : Fin P.n => WithLp.toLp 2 (P.datasetX i)) := by
  refine Fintype.linearIndependent_iff.mpr fun g hg i₀ => ?_
  let col₀ : Fin P.d := ⟨2 + P.k_sib + i₀.val, by have := i₀.isLt; dsimp [SharedTwoStageParams.d]; omega⟩
  have hc := congr_arg (fun v : EuclideanSpace ℝ (Fin P.d) => v.ofLp col₀) hg; rw [WithLp.ofLp_sum, Finset.sum_apply] at hc; change _ = (0 : ℝ) at hc
  have hpt : ∀ i, (g i • WithLp.toLp 2 (P.datasetX i)).ofLp col₀ = if i = i₀ then g i₀ * (if i₀.val < P.n_clean then P.ε_cl else P.r_id) else 0 := fun i => by
    change g i * P.datasetX i col₀ = _; rw [datasetX_id_col]; by_cases h : i = i₀ <;> [ (subst h; simp); (rw [ite_eq_right h, ite_eq_right h, mul_zero]) ]
  simp_rw [hpt, Finset.sum_ite_eq', ite_eq_left (Finset.mem_univ i₀)] at hc; exact (mul_eq_zero.mp hc).resolve_right (by split_ifs <;> linarith)
theorem sharedDatasetX_intra_cluster_dist_pos (P : SharedTwoStageParams) (hε : 0 < P.ε_cl) {i₁ i₂ : Fin P.n}
    (hi₁ : i₁.val < P.n_clean) (_hi₂ : i₂.val < P.n_clean) (hne : i₁ ≠ i₂) (_hY : P.datasetY i₁ = P.datasetY i₂) : 0 < ‖WithLp.toLp 2 (P.datasetX i₁) - WithLp.toLp 2 (P.datasetX i₂)‖ := by
  refine norm_pos_iff.mpr (sub_ne_zero.mpr fun h => ?_)
  have hc := congr_arg (fun v : EuclideanSpace ℝ (Fin P.d) => v.ofLp ⟨2 + P.k_sib + i₁.val, by have := i₁.isLt; dsimp [SharedTwoStageParams.d]; omega⟩) h
  change P.datasetX i₁ _ = P.datasetX i₂ _ at hc; rw [datasetX_id_col, ite_eq_left rfl, ite_eq_left hi₁, datasetX_id_col, ite_eq_right hne.symm] at hc; linarith
private def samplePairCol (P : SharedTwoStageParams) (i : Fin P.n) : ℕ :=
  if i.val < P.n_clean then (let c := i.val / P.q_clean; if c < P.k_sib then 2 + c / 2 else 2 + P.k_half + (c - P.k_sib) / 2) else 2
private lemma samplePairCol_bounds (P : SharedTwoStageParams) (i : Fin P.n) : 2 ≤ samplePairCol P i ∧ samplePairCol P i < 2 + P.k_sib := by
  unfold samplePairCol; dsimp [SharedTwoStageParams.k_sib]; by_cases hi : i.val < P.n_clean
  · rw [ite_eq_left hi]; have hc : i.val / P.q_clean < P.C := Nat.div_lt_of_lt_mul (by dsimp [SharedTwoStageParams.n_clean] at hi; linarith)
    dsimp [SharedTwoStageParams.C] at hc; generalize i.val / P.q_clean = c at hc ⊢; split_ifs <;> omega
  · have := P.hk_half; rw [ite_eq_right hi]; omega
private lemma datasetX_eq_zero_of_outside (P : SharedTwoStageParams) (i : Fin P.n) (col : Fin P.d) (h0 : col.val ≠ 0) (h1 : col.val ≠ 1) (hp : col.val ≠ samplePairCol P i) (hid : col.val ≠ 2 + P.k_sib + i.val) : P.datasetX i col = 0 := by
  dsimp [SharedTwoStageParams.datasetX]; rw [ite_eq_right h0, ite_eq_right h1]
  by_cases hk : col.val < 2 + P.k_sib
  · rw [ite_eq_left hk]; by_cases hi : i.val < P.n_clean <;> [ (rw [ite_eq_left hi]; exact ite_eq_right (by simpa [samplePairCol, hi] using hp)); rw [ite_eq_right hi] ]
  · rw [ite_eq_right hk, ite_eq_right hid]
private lemma datasetX_sum_support (P : SharedTwoStageParams) (i : Fin P.n) (f : Fin P.d → ℝ) (hf : ∀ col : Fin P.d, col.val ≠ 0 → col.val ≠ 1 → col.val ≠ samplePairCol P i → col.val ≠ 2 + P.k_sib + i.val → f col = 0) :
    ∑ col : Fin P.d, f col = f ⟨0, P.hd_pos⟩ + f ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩ +
      f ⟨samplePairCol P i, by have := (samplePairCol_bounds P i).2; dsimp [SharedTwoStageParams.d]; omega⟩ +
      f ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩ := by
  have ⟨hge, hlt⟩ := samplePairCol_bounds P i; let col0 : Fin P.d := ⟨0, P.hd_pos⟩; let col1 : Fin P.d := ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩
  let colP : Fin P.d := ⟨samplePairCol P i, by dsimp [SharedTwoStageParams.d]; omega⟩; let colId : Fin P.d := ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩
  have hsub : ∑ col : Fin P.d, f col = ∑ col ∈ ({col0, col1, colP, colId} : Finset (Fin P.d)), f col := by
    symm; refine Finset.sum_subset (Finset.subset_univ _) fun col _ hnot => ?_; simp only [Finset.mem_insert, Finset.mem_singleton, not_or, Fin.ext_iff] at hnot; exact hf col hnot.1 hnot.2.1 hnot.2.2.1 hnot.2.2.2
  rw [hsub, Finset.sum_insert (by simp [col0, col1, colP, colId, Fin.ext_iff]; omega), Finset.sum_insert (by simp [col1, colP, colId, Fin.ext_iff]; omega), Finset.sum_insert (by simp [colP, colId, Fin.ext_iff]; omega), Finset.sum_singleton]; ring
theorem sharedDatasetX_norm_le_one (P : SharedTwoStageParams) (hα0 : 0 ≤ P.α) (hα1 : P.α ≤ 1) (hε0 : 0 ≤ P.ε_cl) (hε : P.ε_cl ≤ 1 / 2) (hr0 : 0 ≤ P.r_id) (hr : P.r_id ≤ 1 / 2) (i : Fin P.n) : ‖WithLp.toLp 2 (P.datasetX i)‖ ≤ 1 := by
  rw [← Real.sqrt_sq (norm_nonneg _), ← Real.sqrt_one]; refine Real.sqrt_le_sqrt ?_; rw [euclidSpace_norm_sq_eq_sum]
  have hsum := datasetX_sum_support P i (fun col => (P.datasetX i col) ^ 2) fun col h0 h1 hp hid => by rw [datasetX_eq_zero_of_outside P i col h0 h1 hp hid, sq, mul_zero]
  have hpt : ∀ col : Fin P.d, (P.datasetX i col) ^ 2 ≤ 1 / 4 := fun col => by dsimp [SharedTwoStageParams.datasetX]; split_ifs <;> nlinarith
  change ∑ col : Fin P.d, (P.datasetX i col) ^ 2 ≤ 1; rw [hsum]; exact (add_le_add (add_le_add (add_le_add (hpt _) (hpt _)) (hpt _)) (hpt _)).trans_eq (by norm_num)
theorem sharedSetting_R_x_le_one (P : SharedTwoStageParams) (hα0 : 0 ≤ P.α) (hα1 : P.α ≤ 1) (hε0 : 0 ≤ P.ε_cl) (hε : P.ε_cl ≤ 1 / 2) (hr0 : 0 ≤ P.r_id) (hr : P.r_id ≤ 1 / 2) : P.setting.R_x ≤ 1 :=
  Finset.sup'_le _ _ fun i _ => sharedDatasetX_norm_le_one P hα0 hα1 hε0 hε hr0 hr i
theorem sharedDatasetX_cross_orth (P : SharedTwoStageParams) (i i' : Fin P.n) (hi : P.isPlusSample i = true) (hi' : P.isPlusSample i' = false) : ∑ col : Fin P.d, P.datasetX i col * P.datasetX i' col = 0 := by
  have hne : i ≠ i' := fun h => by rw [h, hi'] at hi; exact Bool.noConfusion hi
  rw [datasetX_sum_support P i (fun col => P.datasetX i col * P.datasetX i' col) fun col h0 h1 hp hid => by rw [datasetX_eq_zero_of_outside P i col h0 h1 hp hid, zero_mul]]
  have h0 : P.datasetX i ⟨0, P.hd_pos⟩ * P.datasetX i' ⟨0, P.hd_pos⟩ = -(1 / 4 : ℝ) := by simp [SharedTwoStageParams.datasetX, hi, hi']; norm_num
  have h1 : P.datasetX i ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩ * P.datasetX i' ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩ = 1 / 4 := by simp [SharedTwoStageParams.datasetX]; norm_num
  have hid : P.datasetX i ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩ * P.datasetX i' ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩ = 0 := by have := datasetX_id_col P i' i; rw [ite_eq_right hne.symm] at this; rw [this, mul_zero]
  have hP0 : P.datasetX i ⟨samplePairCol P i, by have := (samplePairCol_bounds P i).2; dsimp [SharedTwoStageParams.d]; omega⟩ * P.datasetX i' ⟨samplePairCol P i, by have := (samplePairCol_bounds P i).2; dsimp [SharedTwoStageParams.d]; omega⟩ = 0 := by
    have ⟨hge, hlt⟩ := samplePairCol_bounds P i; let colP : Fin P.d := ⟨samplePairCol P i, by have := (samplePairCol_bounds P i).2; dsimp [SharedTwoStageParams.d]; omega⟩
    have hcolP : colP.val = samplePairCol P i := rfl; have hXi' : P.datasetX i' colP = 0 := by
      unfold SharedTwoStageParams.datasetX; simp only [hcolP]
      rw [ite_eq_right (by omega : samplePairCol P i ≠ 0), ite_eq_right (by omega : samplePairCol P i ≠ 1), ite_eq_left hlt]
      by_cases hi'_cl : i'.val < P.n_clean
      · have hc2 : ¬ i'.val / P.q_clean < P.k_sib := by simpa [SharedTwoStageParams.isPlusSample, hi'_cl] using hi'
        have hhalf : samplePairCol P i < 2 + P.k_half := by
          unfold samplePairCol; by_cases hi_cl : i.val < P.n_clean
          · have hc1 : i.val / P.q_clean < P.k_sib := by simpa [SharedTwoStageParams.isPlusSample, hi_cl] using hi
            rw [ite_eq_left hi_cl]; dsimp only; rw [ite_eq_left hc1]; dsimp [SharedTwoStageParams.k_sib] at hc1; generalize i.val / P.q_clean = c at hc1 ⊢; omega
          · rw [ite_eq_right hi_cl]; have := P.hk_half; omega
        rw [ite_eq_left hi'_cl, ite_eq_right (by rw [ite_eq_right hc2]; omega)]
      · rw [ite_eq_right hi'_cl]
    change P.datasetX i colP * P.datasetX i' colP = 0; rw [hXi', mul_zero]
  rw [h0, h1, hid, hP0]; norm_num
private lemma spanUnitIdx_strictMono (P : SharedTwoStageParams) : StrictMono P.spanUnitIdx := fun _ _ hk => by dsimp [SharedTwoStageParams.spanUnitIdx]; split_ifs <;> omega
private lemma initParams_W0_at (P : SharedTwoStageParams) (j : Fin P.m) (col : Fin P.d) : (P.initParams 0).W j col = if col.val = 0 then (if P.isPlusUnit j then 3 * P.σ_w else -3 * P.σ_w)
      else if col.val = 1 then 2 * P.σ_w else if P.spanUnitIdx (col.val - 2) = j.val then P.ε_span else 0 := rfl
theorem sharedInitParams_fullRankFirstLayer (P : SharedTwoStageParams) (hσ : 0 < P.σ_w) (hspan : 0 < P.ε_span) : FullRankFirstLayer P.setting P.initParams := by
  unfold FullRankFirstLayer; rw [eq_top_iff]; change ∀ v : EuclideanSpace ℝ (Fin P.d), v ∈ (⊤ : Submodule ℝ (EuclideanSpace ℝ (Fin P.d))) →
    v ∈ Submodule.span ℝ (Set.range fun r : Fin P.m => (vanillaFirstLayerUnitWeight P.setting r P.initParams : EuclideanSpace ℝ (Fin P.d)))
  intro v _
  let w : Fin P.m → EuclideanSpace ℝ (Fin P.d) := fun r => vanillaFirstLayerUnitWeight P.setting r P.initParams; let S := Submodule.span ℝ (Set.range w); have hw : ∀ r, w r ∈ S := fun r => Submodule.subset_span ⟨r, rfl⟩
  let j0 : Fin P.m := ⟨0, P.hm_pos⟩; let j1 : Fin P.m := ⟨P.k_sib * P.q_rep, by have := P.hk_half; have := P.hq_rep; dsimp [SharedTwoStageParams.m, SharedTwoStageParams.k_sib, SharedTwoStageParams.C]; nlinarith⟩
  have hj0_p : P.isPlusUnit j0 = true := by have := P.hk_half; simp [SharedTwoStageParams.isPlusUnit, SharedTwoStageParams.unitClass, j0, (show 0 < P.k_sib by dsimp [SharedTwoStageParams.k_sib]; omega)]
  have hj1_p : P.isPlusUnit j1 = false := by have := P.hq_rep; simp [SharedTwoStageParams.isPlusUnit, SharedTwoStageParams.unitClass, j1, Nat.mul_div_left _ (by omega : 0 < P.q_rep)]
  have hanc : ∀ col : Fin P.d, 2 ≤ col.val → (P.initParams 0).W j0 col = 0 ∧ (P.initParams 0).W j1 col = 0 := fun col hc => by
    have h0 : P.spanUnitIdx (col.val - 2) ≠ j0.val := by
      change (if (col.val - 2) + 1 < P.k_sib * P.q_rep then (col.val - 2) + 1 else (col.val - 2) + 2) ≠ 0
      by_cases hlt : (col.val - 2) + 1 < P.k_sib * P.q_rep <;> [rw [ite_eq_left hlt]; rw [ite_eq_right hlt]] <;> omega
    have h1 : P.spanUnitIdx (col.val - 2) ≠ j1.val := by
      change (if (col.val - 2) + 1 < P.k_sib * P.q_rep then (col.val - 2) + 1 else (col.val - 2) + 2) ≠ P.k_sib * P.q_rep; generalize col.val - 2 = u; generalize P.k_sib * P.q_rep = B
      by_cases hlt : u + 1 < B <;> [rw [ite_eq_left hlt]; rw [ite_eq_right hlt]] <;> omega
    exact ⟨by rw [initParams_W0_at, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right h0],
           by rw [initParams_W0_at, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right h1]⟩
  let e : Fin P.d → EuclideanSpace ℝ (Fin P.d) := fun col => WithLp.toLp 2 (Pi.single col (1 : ℝ) : Fin P.d → ℝ)
  have he : ∀ col : Fin P.d, e col ∈ S := fun col => by
    by_cases h0 : col.val = 0
    · suffices e col = (6 * P.σ_w)⁻¹ • (w j0 - w j1) from this ▸ S.smul_mem _ (S.sub_mem (hw j0) (hw j1))
      ext col'; change (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col' = (6 * P.σ_w)⁻¹ * ((P.initParams 0).W j0 col' - (P.initParams 0).W j1 col')
      rcases (by omega : col'.val = 0 ∨ col'.val = 1 ∨ 2 ≤ col'.val) with h0' | h1' | h2'
      · rw [show (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col' = 1 from by rw [show col' = col from Fin.ext (h0'.trans h0.symm)]; exact Pi.single_eq_same _ _, initParams_W0_at, initParams_W0_at, ite_eq_left h0', ite_eq_left h0', hj0_p, hj1_p]; simp; field_simp [hσ.ne']; norm_num
      · rw [show (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col' = 0 from Pi.single_eq_of_ne (fun h => by have := congrArg Fin.val h; omega) _, initParams_W0_at, initParams_W0_at, ite_eq_right (by omega), ite_eq_left h1', ite_eq_right (by omega), ite_eq_left h1', sub_self, mul_zero]
      · rw [show (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col' = 0 from Pi.single_eq_of_ne (fun h => by have := congrArg Fin.val h; omega) _, (hanc col' h2').1, (hanc col' h2').2, sub_self, mul_zero]
    · by_cases h1 : col.val = 1
      · suffices e col = (4 * P.σ_w)⁻¹ • (w j0 + w j1) from this ▸ S.smul_mem _ (S.add_mem (hw j0) (hw j1))
        ext col'; change (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col' = (4 * P.σ_w)⁻¹ * ((P.initParams 0).W j0 col' + (P.initParams 0).W j1 col')
        rcases (by omega : col'.val = 0 ∨ col'.val = 1 ∨ 2 ≤ col'.val) with h0' | h1' | h2'
        · rw [show (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col' = 0 from Pi.single_eq_of_ne (fun h => by have := congrArg Fin.val h; omega) _, initParams_W0_at, initParams_W0_at, ite_eq_left h0', ite_eq_left h0', hj0_p, hj1_p]; simp
        · rw [show (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col' = 1 from by rw [show col' = col from Fin.ext (h1'.trans h1.symm)]; exact Pi.single_eq_same _ _, initParams_W0_at, initParams_W0_at, ite_eq_right (by omega), ite_eq_left h1', ite_eq_right (by omega), ite_eq_left h1']; field_simp [hσ.ne']; ring
        · rw [show (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col' = 0 from Pi.single_eq_of_ne (fun h => by have := congrArg Fin.val h; omega) _, (hanc col' h2').1, (hanc col' h2').2, add_zero, mul_zero]
      · have hj_lt : P.spanUnitIdx (col.val - 2) < P.m := by
          have hcol := col.isLt; have hcov := P.hwidth_cover
          dsimp [SharedTwoStageParams.d, SharedTwoStageParams.m, SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C, SharedTwoStageParams.k_sib, SharedTwoStageParams.spanUnitIdx] at hcol hcov ⊢; split_ifs <;> omega
        let j : Fin P.m := ⟨P.spanUnitIdx (col.val - 2), hj_lt⟩; let anc : Fin P.m := if P.isPlusUnit j then j0 else j1
        suffices e col = P.ε_span⁻¹ • (w j - w anc) from this ▸ S.smul_mem _ (S.sub_mem (hw j) (hw anc))
        ext col'; change (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col' = P.ε_span⁻¹ * ((P.initParams 0).W j col' - (P.initParams 0).W anc col')
        rcases (by omega : col'.val = 0 ∨ col'.val = 1 ∨ 2 ≤ col'.val) with h0' | h1' | h2'
        · have hs : P.isPlusUnit anc = P.isPlusUnit j := by dsimp [anc]; split_ifs with hp <;> simp [hp, hj0_p, hj1_p]
          rw [show (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col' = 0 from Pi.single_eq_of_ne (fun h => by have := congrArg Fin.val h; omega) _, initParams_W0_at, initParams_W0_at, ite_eq_left h0', ite_eq_left h0', hs, sub_self, mul_zero]
        · rw [show (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col' = 0 from Pi.single_eq_of_ne (fun h => by have := congrArg Fin.val h; omega) _, initParams_W0_at, initParams_W0_at, ite_eq_right (by omega), ite_eq_left h1', ite_eq_right (by omega), ite_eq_left h1', sub_self, mul_zero]
        · have ha0 : (P.initParams 0).W anc col' = 0 := by dsimp [anc]; split_ifs <;> [exact (hanc col' h2').1; exact (hanc col' h2').2]
          rw [ha0, sub_zero, initParams_W0_at, ite_eq_right (by omega : col'.val ≠ 0), ite_eq_right (by omega : col'.val ≠ 1)]
          by_cases hcc : col' = col
          · rw [hcc, show (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col = 1 from Pi.single_eq_same col 1, ite_eq_left rfl, inv_mul_cancel₀ hspan.ne']
          · rw [show (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col' = 0 from Pi.single_eq_of_ne hcc 1, ite_eq_right (fun heq => hcc (Fin.ext (by have := (spanUnitIdx_strictMono P).injective heq; omega))), mul_zero]
  have hv : v = ∑ col : Fin P.d, (v.ofLp col) • e col := by
    ext col'; rw [WithLp.ofLp_sum, Finset.sum_apply]; change v.ofLp col' = ∑ col : Fin P.d, v.ofLp col * (Pi.single col (1 : ℝ) : Fin P.d → ℝ) col'; simp [Pi.single_apply]
  rw [hv]; exact S.sum_mem fun col _ => S.smul_mem _ (he col)
/-! ## Section 4: Stage-0 Permutation Family, Cross-Gate Exclusion & Deterministic Envelopes -/

private lemma shared_euclid_roundtrip {cfg : VanillaModelConfig} (θ : VanillaParams cfg) : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by
  funext i; cases h : θ i with | mk W b =>
  dsimp [euclidToVanillaParams, vanillaParamsToEuclid]; congr 1
  · ext r c; change (θ i).W r c = W r c; rw [h]
  · ext r; change (θ i).b r = b r; rw [h]
def SharedTwoStageParams.stage0PermFamily (P : SharedTwoStageParams) : HiddenPermFamily P.modelConfig :=
  {π | ∀ j : Fin P.m, P.isPlusUnit (π 0 j) = P.isPlusUnit j}
theorem shared_stage0PermFixed_step_invariant (P : SharedTwoStageParams) (B : Fin P.m_b → Fin P.n) (θ : VanillaParams P.modelConfig)
    (hθ : vanillaParamsToEuclid θ ∈ permFixedSubspace P.stage0PermFamily) : vanillaParamsToEuclid (vanillaCESGDStep P.setting B θ) ∈ permFixedSubspace P.stage0PermFamily := by
  have heq : vanillaParamsToEuclid (vanillaCESGDStep P.setting B θ) =
      vanillaParamsToEuclid θ - P.setting.opt.η • vanillaEuclidMiniBatchCEGrad P.setting B (vanillaParamsToEuclid θ) := by
    unfold vanillaEuclidMiniBatchCEGrad; rw [shared_euclid_roundtrip]; ext ⟨i, s⟩; cases s <;> rfl
  rw [heq]; exact (permFixedSubspace P.stage0PermFamily).sub_mem hθ ((permFixedSubspace P.stage0PermFamily).smul_mem _
    (vanillaEuclidMiniBatchCEGrad_mem_permFixedSubspace P.setting P.stage0PermFamily B (vanillaParamsToEuclid θ) hθ))
theorem shared_stage0_fine_margin_le_zero (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (hfix : vanillaParamsToEuclid θ ∈ permFixedSubspace P.stage0PermFamily)
    (hcross : ∀ (j : Fin P.m) (i : Fin P.n), P.isPlusUnit j = false → P.isPlusSample i = true →
      sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ (P.datasetX i) j ≤ 0) : P.cleanFineMargin θ ≤ 0 := by
  let pre := sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos θ; let j0 : Fin P.m := ⟨0, P.hm_pos⟩
  have hj0_p : P.isPlusUnit j0 = true := by have := P.hk_half; simp [SharedTwoStageParams.isPlusUnit, SharedTwoStageParams.unitClass, j0, (show 0 < P.k_sib by dsimp [SharedTwoStageParams.k_sib]; omega)]
  have hcol_eq : ∀ j : Fin P.m, P.isPlusUnit j = true → (∀ col : Fin P.d, (θ 0).W j col = (θ 0).W j0 col) ∧ (∀ c : Fin P.C, (θ 1).W c j = (θ 1).W c j0) := fun j hj => by
    let σ_sw : Equiv.Perm (Fin P.m) := Equiv.swap j0 j
    have hsw : ∀ r : Fin P.m, P.isPlusUnit (σ_sw r) = P.isPlusUnit r := fun r => by
      dsimp [σ_sw]; by_cases h0 : r = j0
      · rw [h0, Equiv.swap_apply_left, hj, hj0_p]
      · by_cases hjr : r = j
        · rw [hjr, Equiv.swap_apply_right, hj0_p, hj]
        · rw [Equiv.swap_apply_of_ne_of_ne h0 hjr]
    let π : ∀ m : Fin P.modelConfig.depth, Equiv.Perm (Fin (P.modelConfig.widths m.succ.castSucc)) := Fin.cases σ_sw (fun z => Fin.elim0 z)
    have hπ : π ∈ P.stage0PermFamily := fun r => hsw r
    have hp1 : (hiddenLayerPerm π 1 : Equiv.Perm (Fin P.m)) j0 = j := by
      change hiddenLayerPerm π (0 : Fin 2).succ j0 = j; unfold hiddenLayerPerm
      simp only [(by decide : ((0 : Fin 2).succ : Fin 3).val ≠ 0), ↓reduceDIte, (by decide : ((0 : Fin 2).succ : Fin 3).val < 1 + 1)]; exact Equiv.swap_apply_left j0 j
    have hp1_symm : (hiddenLayerPerm π 1 : Equiv.Perm (Fin P.m)).symm j = j0 := (hiddenLayerPerm π 1 : Equiv.Perm (Fin P.m)).symm_apply_eq.mpr hp1.symm
    exact ⟨fun col => by
      have h0 := congr_arg (fun w : VanillaParamSpace P.modelConfig => w ⟨0, Sum.inl (j, col)⟩) (hfix π hπ)
      have hc0 : (hiddenLayerPerm π (0 : Fin 2).castSucc).symm col = col := by change (hiddenLayerPerm π 0).symm col = col; rw [hiddenLayerPerm_zero]; rfl
      change (vanillaParamsToEuclid θ) ⟨0, Sum.inl ((hiddenLayerPerm π (0 : Fin 2).succ).symm j, (hiddenLayerPerm π (0 : Fin 2).castSucc).symm col)⟩ = (θ 0).W j col at h0
      erw [hc0, hp1_symm] at h0; exact h0.symm,
    fun c => by
      have h1 := congr_arg (fun w : VanillaParamSpace P.modelConfig => w ⟨1, Sum.inl (c, j)⟩) (hfix π hπ)
      have hcl : (hiddenLayerPerm π (1 : Fin 2).succ).symm c = c := by change (hiddenLayerPerm π (Fin.last 2)).symm c = c; rw [hiddenLayerPerm_last]; rfl
      change (vanillaParamsToEuclid θ) ⟨1, Sum.inl ((hiddenLayerPerm π (1 : Fin 2).succ).symm c, (hiddenLayerPerm π (1 : Fin 2).castSucc).symm j)⟩ = (θ 1).W c j at h1
      erw [hcl, hp1_symm] at h1; exact h1.symm⟩
  have hq : 0 < P.q_clean := by have := P.hq_clean; omega
  have hk1 : 1 < P.k_sib := by have := P.hk_half; dsimp [SharedTwoStageParams.k_sib]; omega
  let i0 : Fin P.n := ⟨0, P.hn_pos⟩; let i1 : Fin P.n := ⟨P.q_clean, by have := P.hk_half; have := P.hq_clean; dsimp [SharedTwoStageParams.n, SharedTwoStageParams.n_clean, SharedTwoStageParams.C]; nlinarith⟩
  have hi0_cl : i0.val < P.n_clean := by have := P.hk_half; have := P.hq_clean; dsimp [SharedTwoStageParams.n_clean, SharedTwoStageParams.C, i0]; nlinarith
  have hi1_cl : i1.val < P.n_clean := by have := P.hk_half; have := P.hq_clean; dsimp [SharedTwoStageParams.n_clean, SharedTwoStageParams.C, i1]; nlinarith
  let c0 : Fin P.C := ⟨0, P.hC_pos⟩; let c1 : Fin P.C := ⟨1, by have := P.hk_half; dsimp [SharedTwoStageParams.C]; omega⟩
  have hy0 : P.datasetY i0 = c0 := by simp [SharedTwoStageParams.datasetY, i0, hi0_cl, c0]
  have hy1 : P.datasetY i1 = c1 := by simp [SharedTwoStageParams.datasetY, i1, hi1_cl, Nat.div_self hq, c1]
  have hc_sup : (c1.val < P.k_sib) = (c0.val < P.k_sib) := by simp [c0, c1, hk1, (by omega : 0 < P.k_sib)]
  let plusU : Finset (Fin P.m) := Finset.univ.filter fun j => P.isPlusUnit j = true
  have hdiff : ∀ i, P.isPlusSample i = true → vanillaLogits P.modelConfig θ (P.datasetX i) c0 - vanillaLogits P.modelConfig θ (P.datasetX i) c1 =
      (plusU.card : ℝ) * ((θ 1).W c0 j0 - (θ 1).W c1 j0) * relu (pre (P.datasetX i) j0) := fun i hi => by
    rw [shared_vanillaLogits_eq, shared_vanillaLogits_eq, ← Finset.sum_sub_distrib]
    have hterm : ∀ j : Fin P.m, (θ 1).W c0 j * relu (pre (P.datasetX i) j) - (θ 1).W c1 j * relu (pre (P.datasetX i) j) =
        if P.isPlusUnit j = true then ((θ 1).W c0 j0 - (θ 1).W c1 j0) * relu (pre (P.datasetX i) j0) else 0 := fun j => by
      by_cases hj : P.isPlusUnit j = true
      · rw [ite_eq_left hj]; obtain ⟨hW0, hW1⟩ := hcol_eq j hj; erw [hW1 c0, hW1 c1]; rw [show pre (P.datasetX i) j = pre (P.datasetX i) j0 from Finset.sum_congr rfl fun c _ => by rw [hW0 c]]; ring
      · have hrl0 : relu (pre (P.datasetX i) j) = 0 := max_eq_right (hcross j i (Bool.eq_false_iff.mpr hj) hi)
        rw [ite_eq_right hj, hrl0, mul_zero, mul_zero, sub_self]
    rw [Finset.sum_congr rfl fun j _ => hterm j, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]; dsimp [plusU]; ring
  rcases le_total ((θ 1).W c0 j0 - (θ 1).W c1 j0) 0 with hΔ | hΔ
  · have hm0 : P.cleanFineMargin θ ≤ P.sampleFineMargin θ i0 := Finset.inf'_le (P.sampleFineMargin θ) (Finset.mem_filter.mpr ⟨Finset.mem_univ i0, hi0_cl⟩)
    have hf0 : P.sampleFineMargin θ i0 ≤ vanillaLogits P.modelConfig θ (P.datasetX i0) c0 - vanillaLogits P.modelConfig θ (P.datasetX i0) c1 := by
      rw [← hy0]; exact Finset.inf'_le _ (Finset.mem_filter.mpr ⟨Finset.mem_univ c1, by rw [hy0]; exact hc_sup, by rw [hy0]; exact fun h => absurd (congrArg Fin.val h) (by change 1 ≠ 0; decide)⟩)
    rw [hdiff i0 (by simp [SharedTwoStageParams.isPlusSample, i0, hi0_cl, (by omega : 0 < P.k_sib)])] at hf0; have hrl0 : 0 ≤ relu (pre (P.datasetX i0) j0) := le_max_right _ _
    linarith [mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonneg_of_nonpos (Nat.cast_nonneg plusU.card) hΔ) hrl0]
  · have hm1 : P.cleanFineMargin θ ≤ P.sampleFineMargin θ i1 := Finset.inf'_le (P.sampleFineMargin θ) (Finset.mem_filter.mpr ⟨Finset.mem_univ i1, hi1_cl⟩)
    have hf1 : P.sampleFineMargin θ i1 ≤ vanillaLogits P.modelConfig θ (P.datasetX i1) c1 - vanillaLogits P.modelConfig θ (P.datasetX i1) c0 := by
      rw [← hy1]; exact Finset.inf'_le _ (Finset.mem_filter.mpr ⟨Finset.mem_univ c0, by rw [hy1]; exact hc_sup.symm, by rw [hy1]; exact fun h => absurd (congrArg Fin.val h) (by change 0 ≠ 1; decide)⟩)
    have hrl1 : 0 ≤ relu (pre (P.datasetX i1) j0) := le_max_right _ _; have hnn := mul_nonneg (mul_nonneg (Nat.cast_nonneg plusU.card) hΔ) hrl1
    have hd1 := hdiff i1 (by simp [SharedTwoStageParams.isPlusSample, i1, hi1_cl, Nat.div_self hq, hk1]); linarith
private lemma shared_init_cross_pre_lt_zero (P : SharedTwoStageParams) (_hσ : 0 < P.σ_w) (hspan : 0 ≤ P.ε_span) (hα : 0 ≤ P.α)
    (hε : 0 ≤ P.ε_cl) (_hr : 0 ≤ P.r_id) (hgap : P.ε_span * (P.α / 2 + max P.ε_cl P.r_id) < P.σ_w / 2) (j : Fin P.m) (i : Fin P.n) (hcross : P.isPlusUnit j ≠ P.isPlusSample i) :
    sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.initParams (P.datasetX i) j < 0 := by
  let col0 : Fin P.d := ⟨0, P.hd_pos⟩; let col1 : Fin P.d := ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩
  let colP : Fin P.d := ⟨samplePairCol P i, by have := (samplePairCol_bounds P i).2; dsimp [SharedTwoStageParams.d]; omega⟩
  let colId : Fin P.d := ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩
  unfold sharedUnitPre; rw [datasetX_sum_support P i (fun col => (P.initParams 0).W j col * P.datasetX i col) fun col h0 h1 hp hid => by rw [datasetX_eq_zero_of_outside P i col h0 h1 hp hid, mul_zero]]
  have hc0 : (P.initParams 0).W j col0 * P.datasetX i col0 = -(3 / 2 : ℝ) * P.σ_w := by
    rw [initParams_W0_at, ite_eq_left (rfl : col0.val = 0)]; dsimp [SharedTwoStageParams.datasetX, col0]; cases hj : P.isPlusUnit j <;> cases hi : P.isPlusSample i <;> first | exact absurd (hj.trans hi.symm) hcross | (simp; ring)
  have hc1 : (P.initParams 0).W j col1 * P.datasetX i col1 = P.σ_w := by
    have h10 : col1.val ≠ 0 := Nat.one_ne_zero; have h11 : col1.val = 1 := rfl
    have hW1 : (P.initParams 0).W j col1 = 2 * P.σ_w := by rw [initParams_W0_at, ite_eq_right h10, ite_eq_left h11]
    have hX1 : P.datasetX i col1 = 1 / 2 := by unfold SharedTwoStageParams.datasetX; rw [ite_eq_right h10, ite_eq_left h11]
    rw [hW1, hX1]; ring
  have hW : ∀ col : Fin P.d, 2 ≤ col.val → 0 ≤ (P.initParams 0).W j col ∧ (P.initParams 0).W j col ≤ P.ε_span := fun col hc => by rw [initParams_W0_at, ite_eq_right (by omega : col.val ≠ 0), ite_eq_right (by omega : col.val ≠ 1)]; split_ifs <;> [exact ⟨hspan, le_rfl⟩; exact ⟨le_rfl, hspan⟩]
  have hcP : (P.initParams 0).W j colP * P.datasetX i colP ≤ P.ε_span * (P.α / 2) := by
    have ⟨hge, hlt⟩ := samplePairCol_bounds P i; have := hW colP hge; have hx : P.datasetX i colP ≤ P.α / 2 := by dsimp [SharedTwoStageParams.datasetX, colP]; rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left hlt]; split_ifs <;> linarith
    by_cases hx0 : 0 ≤ P.datasetX i colP <;> [exact mul_le_mul this.2 hx hx0 hspan; exact (mul_nonpos_of_nonneg_of_nonpos this.1 (le_of_not_ge hx0)).trans (mul_nonneg hspan (by linarith))]
  have hcId : (P.initParams 0).W j colId * P.datasetX i colId ≤ P.ε_span * max P.ε_cl P.r_id := by
    have := hW colId (by dsimp [colId]; omega); have hx : P.datasetX i colId ≤ max P.ε_cl P.r_id := by rw [datasetX_id_col, ite_eq_left rfl]; split_ifs <;> [exact le_max_left _ _; exact le_max_right _ _]
    exact (mul_le_mul_of_nonneg_left hx this.1).trans (mul_le_mul_of_nonneg_right this.2 (le_max_of_le_left hε))
  linarith
theorem shared_cross_gate_exclusion_all_steps (P : SharedTwoStageParams) (hσ : 0 < P.σ_w) (hspan : 0 ≤ P.ε_span) (hα : 0 ≤ P.α) (hε : 0 ≤ P.ε_cl) (hr : 0 ≤ P.r_id) (hgap : P.ε_span * (P.α / 2 + max P.ε_cl P.r_id) < P.σ_w / 2)
    (N_tot : ℕ) (ω : Fin N_tot → (Fin P.m_b → Fin P.n)) (t : ℕ) (ht : t ≤ N_tot) (j : Fin P.m) (i : Fin P.n) (hcross : P.isPlusUnit j ≠ P.isPlusSample i) :
    sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht) (P.datasetX i) j =
      sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.initParams (P.datasetX i) j ∧ sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht) (P.datasetX i) j < 0 := by
  let pre := sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos
  have hind : ∀ t' (ht' : t' ≤ N_tot) j' i', P.isPlusUnit j' ≠ P.isPlusSample i' → pre (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t' ht') (P.datasetX i') j' = pre P.initParams (P.datasetX i') j' := by
    intro t'; induction t' with | zero => intro _ _ _ _; rfl | succ k ih =>
      intro hk j' i' hcr'; let θ_k := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k (Nat.le_of_succ_le hk); let B := ω ⟨k, Nat.lt_of_succ_le hk⟩
      change pre (vanillaCESGDStep P.setting B θ_k) (P.datasetX i') j' = _; rw [← ih (Nat.le_of_succ_le hk) j' i' hcr']; unfold pre sharedUnitPre
      have hbatch : ∀ s : Fin P.m_b, ∑ col : Fin P.d, (vanillaSampleCEGrad P.setting (B s) θ_k 0).W j' col * P.datasetX i' col = 0 := fun s => by
        have hg : ∀ col : Fin P.d, (vanillaSampleCEGrad P.setting (B s) θ_k 0).W j' col =
            if 0 < pre θ_k (P.datasetX (B s)) j' then
              (∑ c : Fin P.C, vanillaCELogitGrad (vanillaLogits P.modelConfig θ_k (P.datasetX (B s))) (P.datasetY (B s)) c * (θ_k 1).W c j') * P.datasetX (B s) col else 0 :=
          fun col => shared_vanillaSampleCEGrad_W0_eq P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.setting.data P.setting.opt (B s) θ_k j' col
        simp_rw [hg]
        by_cases hsame : P.isPlusUnit j' = P.isPlusSample (B s)
        · have horth : ∑ col : Fin P.d, P.datasetX (B s) col * P.datasetX i' col = 0 := by
            cases hb : P.isPlusSample (B s) <;> cases hi' : P.isPlusSample i' <;> first | exact absurd (hb.trans hi'.symm) (hsame ▸ hcr') | exact sharedDatasetX_cross_orth P (B s) i' hb hi' | (rw [Finset.sum_congr rfl fun _ _ => mul_comm _ _]; exact sharedDatasetX_cross_orth P i' (B s) hi' hb)
          by_cases ha : 0 < pre θ_k (P.datasetX (B s)) j'
          · simp_rw [ite_eq_left ha, mul_assoc, ← Finset.mul_sum]; rw [horth, mul_zero]
          · simp_rw [ite_eq_right ha, zero_mul, Finset.sum_const_zero]
        · have hneg : pre θ_k (P.datasetX (B s)) j' < 0 := by
            rw [ih (Nat.le_of_succ_le hk) j' (B s) hsame]; exact shared_init_cross_pre_lt_zero P hσ hspan hα hε hr hgap j' (B s) hsame
          simp_rw [ite_eq_right (not_lt.mpr hneg.le), zero_mul, Finset.sum_const_zero]
      have hexp : ∀ col : Fin P.d, (vanillaCESGDStep P.setting B θ_k 0).W j' col * P.datasetX i' col = (θ_k 0).W j' col * P.datasetX i' col - (P.η * (P.m_b : ℝ)⁻¹) * ∑ s : Fin P.m_b, (vanillaSampleCEGrad P.setting (B s) θ_k 0).W j' col * P.datasetX i' col := fun col => by
        change ((θ_k 0).W j' col - P.η * ((P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b, (vanillaSampleCEGrad P.setting (B s) θ_k 0).W j' col)) * P.datasetX i' col = _
        rw [sub_mul, ← mul_assoc, mul_assoc (P.η * (P.m_b : ℝ)⁻¹), Finset.sum_mul]
      rw [Finset.sum_congr rfl fun col _ => hexp col, Finset.sum_sub_distrib, ← Finset.mul_sum, Finset.sum_comm]
      simp_rw [hbatch, Finset.sum_const_zero, mul_zero, sub_zero]; rfl
  have heq := hind t ht j i hcross; refine ⟨heq, ?_⟩; dsimp only [pre] at heq; rw [heq]; exact shared_init_cross_pre_lt_zero P hσ hspan hα hε hr hgap j i hcross
private lemma shared_init_W0_norm_le (P : SharedTwoStageParams) (j : Fin P.m) : ‖vanillaFirstLayerUnitWeight P.setting j P.initParams‖ ≤ 4 * |P.σ_w| + |P.ε_span| := by
  rw [← Real.sqrt_sq (norm_nonneg _), ← Real.sqrt_sq (by positivity : 0 ≤ 4 * |P.σ_w| + |P.ε_span|)]; refine Real.sqrt_le_sqrt ?_; rw [euclidSpace_norm_sq_eq_sum]
  let S_sp := Finset.univ.filter fun col : Fin P.d => 2 ≤ col.val ∧ P.spanUnitIdx (col.val - 2) = j.val
  have hcard : S_sp.card ≤ 1 := Finset.card_le_one.mpr fun c₁ h₁ c₂ h₂ => by rw [Finset.mem_filter] at h₁ h₂; exact Fin.ext (by have := (spanUnitIdx_strictMono P).injective (h₁.2.2.trans h₂.2.2.symm); omega)
  let col0 : Fin P.d := ⟨0, P.hd_pos⟩; let col1 : Fin P.d := ⟨1, by dsimp [SharedTwoStageParams.d]; omega⟩
  have hsub : ∑ col : Fin P.d, ((P.initParams 0).W j col) ^ 2 = ∑ col ∈ insert col0 (insert col1 S_sp), ((P.initParams 0).W j col) ^ 2 := by
    symm; refine Finset.sum_subset (Finset.subset_univ _) fun col _ hnot => ?_
    have hn0 : col.val ≠ 0 := fun h => hnot (Finset.mem_insert.mpr (Or.inl (Fin.ext h)))
    have hn1 : col.val ≠ 1 := fun h => hnot (Finset.mem_insert.mpr (Or.inr (Finset.mem_insert.mpr (Or.inl (Fin.ext h)))))
    have hnS : P.spanUnitIdx (col.val - 2) ≠ j.val := fun h => hnot (Finset.mem_insert.mpr (Or.inr (Finset.mem_insert.mpr (Or.inr (Finset.mem_filter.mpr ⟨Finset.mem_univ col, by omega, h⟩)))))
    rw [initParams_W0_at, ite_eq_right hn0, ite_eq_right hn1, ite_eq_right hnS, sq, mul_zero]
  change ∑ col : Fin P.d, ((P.initParams 0).W j col) ^ 2 ≤ _
  have hc0_not : col0 ∉ insert col1 S_sp := fun hm => by
    rcases Finset.mem_insert.mp hm with h01 | hS <;> [exact absurd (congrArg Fin.val h01) (by decide : (0 : ℕ) ≠ 1); (have := (Finset.mem_filter.mp hS).2.1; change 2 ≤ 0 at this; omega)]
  have hc1_not : col1 ∉ S_sp := fun hS => by have := (Finset.mem_filter.mp hS).2.1; change 2 ≤ 1 at this; omega
  rw [hsub, Finset.sum_insert hc0_not, Finset.sum_insert hc1_not,
    show ((P.initParams 0).W j col0) ^ 2 = 9 * P.σ_w ^ 2 from by rw [initParams_W0_at, ite_eq_left rfl]; split_ifs <;> ring,
    show ((P.initParams 0).W j col1) ^ 2 = 4 * P.σ_w ^ 2 from by rw [initParams_W0_at, ite_eq_right (by decide : (1 : ℕ) ≠ 0), ite_eq_left rfl]; ring,
    Finset.sum_congr rfl fun col hc => by have hm := (Finset.mem_filter.mp hc).2; rw [initParams_W0_at, ite_eq_right (by omega : col.val ≠ 0), ite_eq_right (by omega : col.val ≠ 1), ite_eq_left hm.2], Finset.sum_const, nsmul_eq_mul]
  have hcardR : (S_sp.card : ℝ) ≤ 1 := by exact_mod_cast hcard
  have hc1 : (S_sp.card : ℝ) * P.ε_span ^ 2 ≤ P.ε_span ^ 2 := (mul_le_mul_of_nonneg_right hcardR (sq_nonneg P.ε_span)).trans_eq (one_mul _)
  nlinarith [hc1, sq_abs P.σ_w, sq_abs P.ε_span, mul_nonneg (abs_nonneg P.σ_w) (abs_nonneg P.ε_span)]
lemma initParams_W1_at (P : SharedTwoStageParams) (c : Fin P.C) (j : Fin P.m) : (P.initParams 1).W c j = P.initW1Entry c j := rfl
private lemma shared_init_W1_abs_le (P : SharedTwoStageParams) (c : Fin P.C) (j : Fin P.m) : |(P.initParams 1).W c j| ≤ (|P.A0_t| + |P.B0_t|) / (P.q_rep : ℝ) := by
  have hq : (0 : ℝ) < (P.q_rep : ℝ) := by have := P.hq_rep; exact Nat.cast_pos.mpr (by omega)
  rw [initParams_W1_at]; unfold SharedTwoStageParams.initW1Entry
  split_ifs <;> [exact (abs_add_le _ _).trans_eq (by rw [abs_div, abs_div, abs_of_pos hq]; ring); exact (abs_sub _ _).trans_eq (by rw [abs_div, abs_div, abs_of_pos hq]; ring);
    (rw [abs_div, abs_of_pos hq]; exact div_le_div_of_nonneg_right (by linarith [abs_nonneg P.B0_t]) hq.le); (rw [abs_neg, abs_div, abs_of_pos hq]; exact div_le_div_of_nonneg_right (by linarith [abs_nonneg P.B0_t]) hq.le)]
theorem shared_deterministic_weight_and_readout_envelope (P : SharedTwoStageParams) (hη : 0 < P.η) (hX : ∀ i : Fin P.n, ‖WithLp.toLp 2 (P.datasetX i)‖ ≤ 1)
    (N_tot : ℕ) (ω : Fin N_tot → (Fin P.m_b → Fin P.n)) (t : ℕ) (ht : t ≤ N_tot) : let W0 := 4 * |P.σ_w| + |P.ε_span|; let A0 := (|P.A0_t| + |P.B0_t|) / (P.q_rep : ℝ)
    let W_cap := (1 + 2 * P.η) ^ N_tot * (W0 + 2 * A0); let ΔA_cap := (N_tot : ℝ) * P.η * W_cap
    let θ_t := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht
    (∀ j : Fin P.m, ‖vanillaFirstLayerUnitWeight P.setting j θ_t‖ ≤ W_cap) ∧
    (∀ (c : Fin P.C) (j : Fin P.m), |(θ_t 1).W c j - (P.initParams 1).W c j| ≤ ΔA_cap) ∧ (∀ (j : Fin P.m) (i : Fin P.n), let col_i : Fin P.d := ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩
      |(θ_t 0).W j col_i - (P.initParams 0).W j col_i| ≤ P.η * (P.m_b : ℝ)⁻¹ * (trajDrawCount i ω : ℝ) * W_cap * (if i.val < P.n_clean then |P.ε_cl| else |P.r_id|)) := by
  intro W0 A0 W_cap ΔA_cap θ_t; have hmb : (0 : ℝ) < (P.m_b : ℝ) := Nat.cast_pos.mpr P.hm_b; let pre := sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos
  let M_A : VanillaParams P.modelConfig → Fin P.m → ℝ := fun θ j => Finset.univ.sup' ⟨⟨0, P.hC_pos⟩, Finset.mem_univ _⟩ (fun c : Fin P.C => |(θ 1).W c j|)
  have hMA_nn : ∀ θ j, 0 ≤ M_A θ j := fun θ j => (abs_nonneg _).trans (Finset.le_sup' (f := fun c : Fin P.C => |(θ 1).W c j|) (Finset.mem_univ ⟨0, P.hC_pos⟩))
  have hpre_le : ∀ θ j i, |pre θ (P.datasetX i) j| ≤ ‖vanillaFirstLayerUnitWeight P.setting j θ‖ := fun θ j i => by
    have hin : pre θ (P.datasetX i) j = inner ℝ (vanillaFirstLayerUnitWeight P.setting j θ) (WithLp.toLp 2 (P.datasetX i)) := by rw [PiLp.inner_apply]; exact Finset.sum_congr rfl fun col _ => by change (θ 0).W j col * P.datasetX i col = P.datasetX i col * (θ 0).W j col; ring
    rw [hin]; exact (abs_real_inner_le_norm _ _).trans (mul_le_of_le_one_right (norm_nonneg _) (hX i))
  have havg_bd : ∀ (f : Fin P.m_b → ℝ) (B_bd : ℝ), (∀ s, |f s| ≤ B_bd) → |((P.m_b : ℝ)⁻¹ * ∑ s, f s)| ≤ B_bd := fun f B_bd hf => by
    rw [abs_mul, abs_of_nonneg (inv_nonneg.mpr hmb.le)]; exact (mul_le_mul_of_nonneg_left ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun s _ => hf s)) (inv_nonneg.mpr hmb.le)).trans_eq (by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; field_simp [hmb.ne'])
  have hstep_W0 : ∀ (θ : VanillaParams P.modelConfig) (B : Fin P.m_b → Fin P.n) (j : Fin P.m), ‖vanillaFirstLayerUnitWeight P.setting j (vanillaCESGDStep P.setting B θ)‖ ≤ ‖vanillaFirstLayerUnitWeight P.setting j θ‖ + 2 * P.η * M_A θ j := fun θ B j => by
    erw [vanillaFirstLayerUnitWeight_step_eq]; let δ_fn : Fin P.m_b → Fin P.C → ℝ := fun s => vanillaCELogitGrad (vanillaLogits P.modelConfig θ (P.datasetX (B s))) (P.datasetY (B s))
    let a : Fin P.m_b → ℝ := fun s => if 0 < pre θ (P.datasetX (B s)) j then ∑ c : Fin P.C, δ_fn s c * (θ 1).W c j else 0
    let g_vec : EuclideanSpace ℝ (Fin P.d) := (P.m_b : ℝ)⁻¹ • ∑ s : Fin P.m_b, a s • WithLp.toLp 2 (P.datasetX (B s)); have hdec : ‖vanillaFirstLayerUnitGrad P.setting j B θ‖ = ‖g_vec‖ := by
      congr 1; ext (col : Fin P.d)
      change (P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b, (vanillaSampleCEGrad P.setting (B s) θ 0).W j col = (P.m_b : ℝ)⁻¹ * (∑ s : Fin P.m_b, a s • WithLp.toLp 2 (P.datasetX (B s))).ofLp col
      rw [WithLp.ofLp_sum, Finset.sum_apply]; congr 1
      exact Finset.sum_congr rfl fun s _ => by have hg := shared_vanillaSampleCEGrad_W0_eq P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.setting.data P.setting.opt (B s) θ j col; dsimp only at hg; change _ = a s * P.datasetX (B s) col; rw [hg]; dsimp [a, δ_fn]; split_ifs <;> ring
    have ha : ∀ s, |a s| ≤ 2 * M_A θ j := fun s => by
      dsimp [a]; split_ifs
      · have h1 : |∑ c : Fin P.C, δ_fn s c * (θ 1).W c j| ≤ ∑ c : Fin P.C, |δ_fn s c| * M_A θ j :=
          (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun c _ => by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (Finset.le_sup' (f := fun c' : Fin P.C => |(θ 1).W c' j|) (Finset.mem_univ c)) (abs_nonneg _))
        have h2 : ∑ c : Fin P.C, |δ_fn s c| ≤ 2 := vanillaCELogitGrad_l1_le_two _ _
        rw [← Finset.sum_mul] at h1; exact h1.trans (mul_le_mul_of_nonneg_right h2 (hMA_nn θ j))
      · rw [abs_zero]; linarith [hMA_nn θ j]
    have hg_bd : ‖g_vec‖ ≤ 2 * M_A θ j := by
      dsimp [g_vec]; rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hmb.le)]
      have hsum : ‖∑ s : Fin P.m_b, a s • WithLp.toLp 2 (P.datasetX (B s))‖ ≤ ∑ _s : Fin P.m_b, (2 * M_A θ j) :=
        (norm_sum_le (Finset.univ : Finset (Fin P.m_b)) _).trans (Finset.sum_le_sum fun s _ => by rw [norm_smul, Real.norm_eq_abs]; exact (mul_le_mul (ha s) (hX (B s)) (norm_nonneg _) (by linarith [hMA_nn θ j])).trans_eq (mul_one _))
      exact (mul_le_mul_of_nonneg_left hsum (inv_nonneg.mpr hmb.le)).trans_eq (by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; field_simp [hmb.ne'])
    exact ((norm_sub_le _ _).trans (by rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη, hdec])).trans (by linarith [mul_le_mul_of_nonneg_left hg_bd hη.le])
  have hstep_W1 : ∀ (θ : VanillaParams P.modelConfig) (B : Fin P.m_b → Fin P.n) (c : Fin P.C) (j : Fin P.m), |(vanillaCESGDStep P.setting B θ 1).W c j - (θ 1).W c j| ≤ P.η * ‖vanillaFirstLayerUnitWeight P.setting j θ‖ := fun θ B c j => by
    have hdiff : (vanillaCESGDStep P.setting B θ 1).W c j - (θ 1).W c j = -(P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, (vanillaSampleCEGrad P.setting (B s) θ 1).W c j)) := by change (θ 1).W c j - P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, (vanillaSampleCEGrad P.setting (B s) θ 1).W c j) - (θ 1).W c j = _; ring
    have hs : ∀ s : Fin P.m_b, |(vanillaSampleCEGrad P.setting (B s) θ 1).W c j| ≤ ‖vanillaFirstLayerUnitWeight P.setting j θ‖ := fun s => by
      have hg := shared_vanillaSampleCEGrad_W1_eq P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.setting.data P.setting.opt (B s) θ c j; dsimp only at hg
      have hrl_nn : 0 ≤ relu (pre θ (P.datasetX (B s)) j) := le_max_right _ _
      have hrl_le : relu (pre θ (P.datasetX (B s)) j) ≤ ‖vanillaFirstLayerUnitWeight P.setting j θ‖ := max_le (le_trans (le_abs_self _) (hpre_le θ j (B s))) (norm_nonneg _)
      rw [hg]; erw [abs_mul, abs_of_nonneg hrl_nn]; exact (mul_le_mul (vanillaCELogitGrad_abs_le_one _ _ _) hrl_le hrl_nn zero_le_one).trans_eq (one_mul _)
    rw [hdiff, abs_neg, abs_mul, abs_of_pos hη]; exact mul_le_mul_of_nonneg_left (havg_bd _ _ hs) hη.le
  have hcouple : ∀ k (hk : k ≤ N_tot) j, ‖vanillaFirstLayerUnitWeight P.setting j (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k hk)‖ + 2 * M_A (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k hk) j ≤ (1 + 2 * P.η) ^ k * (W0 + 2 * A0) := by
    intro k; induction k with | zero =>
      intro _ j; simp only [prefixStochTraj, pow_zero, one_mul]
      have hMA0 : M_A P.initParams j ≤ A0 := Finset.sup'_le ⟨⟨0, P.hC_pos⟩, Finset.mem_univ _⟩ (fun c : Fin P.C => |(P.initParams 1).W c j|) fun c _ => shared_init_W1_abs_le P c j
      linarith [shared_init_W0_norm_le P j] | succ k ih =>
      intro hk j; let θ_k := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k (Nat.le_of_succ_le hk); let B := ω ⟨k, Nat.lt_of_succ_le hk⟩
      have hMA_s : M_A (vanillaCESGDStep P.setting B θ_k) j ≤ M_A θ_k j + P.η * ‖vanillaFirstLayerUnitWeight P.setting j θ_k‖ := Finset.sup'_le _ _ fun c _ => by have hc := Finset.le_sup' (f := fun c' : Fin P.C => |(θ_k 1).W c' j|) (Finset.mem_univ c); linarith [hstep_W1 θ_k B c j, abs_sub_abs_le_abs_sub ((vanillaCESGDStep P.setting B θ_k 1).W c j) ((θ_k 1).W c j)]
      calc ‖vanillaFirstLayerUnitWeight P.setting j (vanillaCESGDStep P.setting B θ_k)‖ + 2 * M_A (vanillaCESGDStep P.setting B θ_k) j ≤ (1 + 2 * P.η) * (‖vanillaFirstLayerUnitWeight P.setting j θ_k‖ + 2 * M_A θ_k j) := by nlinarith [hη, hMA_nn θ_k j, hstep_W0 θ_k B j, hMA_s]
        _ ≤ (1 + 2 * P.η) * ((1 + 2 * P.η) ^ k * (W0 + 2 * A0)) := mul_le_mul_of_nonneg_left (ih (Nat.le_of_succ_le hk) j) (by linarith)
        _ = (1 + 2 * P.η) ^ (k + 1) * (W0 + 2 * A0) := by rw [pow_succ']; ring
  have hpow : ∀ k, k ≤ N_tot → (1 + 2 * P.η) ^ k * (W0 + 2 * A0) ≤ W_cap := fun k hk => mul_le_mul_of_nonneg_right (pow_le_pow_right₀ (by linarith) hk) (by dsimp [W0, A0]; positivity)
  have hW_cap_all : ∀ k (hk : k ≤ N_tot) j, ‖vanillaFirstLayerUnitWeight P.setting j (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k hk)‖ ≤ W_cap := fun k hk j => by linarith [hcouple k hk j, hMA_nn (prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k hk) j, hpow k hk]
  have hA_cap_all : ∀ k (hk : k ≤ N_tot) (c : Fin P.C) (j : Fin P.m), |(prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k hk 1).W c j| ≤ W_cap / 2 := fun k hk c j => by
    let θ_k := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k hk; change |(θ_k 1).W c j| ≤ W_cap / 2
    linarith [hcouple k hk j, norm_nonneg (vanillaFirstLayerUnitWeight P.setting j θ_k), Finset.le_sup' (f := fun c' : Fin P.C => |(θ_k 1).W c' j|) (Finset.mem_univ c), hpow k hk]
  have hW1_drift : ∀ k (hk : k ≤ N_tot) (c : Fin P.C) (j : Fin P.m), |(prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k hk 1).W c j - (P.initParams 1).W c j| ≤ (k : ℝ) * P.η * W_cap := by
    intro k; induction k with | zero => intro _ c j; simp [prefixStochTraj] | succ k ih =>
      intro hk c j; let θ_k := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k (Nat.le_of_succ_le hk)
      change |(vanillaCESGDStep P.setting (ω ⟨k, Nat.lt_of_succ_le hk⟩) θ_k 1).W c j - (P.initParams 1).W c j| ≤ _
      have hs1 := (hstep_W1 θ_k (ω ⟨k, Nat.lt_of_succ_le hk⟩) c j).trans (mul_le_mul_of_nonneg_left (hW_cap_all k (Nat.le_of_succ_le hk) j) hη.le)
      have hcast : ((k + 1 : ℕ) : ℝ) * P.η * W_cap = P.η * W_cap + (k : ℝ) * P.η * W_cap := by push_cast; ring
      have hih : |(θ_k 1).W c j - (P.initParams 1).W c j| ≤ (k : ℝ) * P.η * W_cap := ih (Nat.le_of_succ_le hk) c j
      linarith [abs_sub_le ((vanillaCESGDStep P.setting (ω ⟨k, Nat.lt_of_succ_le hk⟩) θ_k 1).W c j) ((θ_k 1).W c j) ((P.initParams 1).W c j)]
  have hW_nn : 0 ≤ W_cap := by dsimp [W_cap, W0, A0]; positivity
  have hid_drift : ∀ k (hk : k ≤ N_tot) (j : Fin P.m) (i : Fin P.n),
      |(prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k hk 0).W j ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩ - (P.initParams 0).W j ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩| ≤ P.η * (P.m_b : ℝ)⁻¹ * ((∑ r : Fin k, batchDrawCount i (ω ⟨r.val, lt_of_lt_of_le r.isLt hk⟩) : ℕ) : ℝ) * W_cap * (if i.val < P.n_clean then |P.ε_cl| else |P.r_id|) := by
    intro k; induction k with | zero => intro _ j i; simp only [prefixStochTraj, sub_self, abs_zero]; positivity | succ k ih =>
      intro hk j i; let col_i : Fin P.d := ⟨2 + P.k_sib + i.val, by have := i.isLt; dsimp [SharedTwoStageParams.d]; omega⟩
      let θ_k : VanillaParams P.modelConfig := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω k (Nat.le_of_succ_le hk); let B := ω ⟨k, Nat.lt_of_succ_le hk⟩
      let amp : ℝ := if i.val < P.n_clean then |P.ε_cl| else |P.r_id|
      have hamp_nn0 : 0 ≤ amp := by dsimp [amp]; split_ifs <;> exact abs_nonneg _
      change |(vanillaCESGDStep P.setting B θ_k 0).W j col_i - (P.initParams 0).W j col_i| ≤ P.η * (P.m_b : ℝ)⁻¹ * ((∑ r : Fin (k + 1), batchDrawCount i (ω ⟨r.val, lt_of_lt_of_le r.isLt hk⟩) : ℕ) : ℝ) * W_cap * amp
      have hs_bd : ∀ s : Fin P.m_b, |(vanillaSampleCEGrad P.setting (B s) θ_k 0).W j col_i| ≤ if B s = i then W_cap * amp else 0 := fun s => by
        have hg := shared_vanillaSampleCEGrad_W0_eq P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos P.setting.data P.setting.opt (B s) θ_k j col_i; dsimp only at hg; rw [hg, datasetX_id_col]
        by_cases hBs : B s = i
        · rw [ite_eq_left hBs, ite_eq_left hBs]; by_cases ha : 0 < pre θ_k (P.datasetX (B s)) j
          · rw [ite_eq_left ha, abs_mul]; let δ_s : Fin P.C → ℝ := vanillaCELogitGrad (vanillaLogits P.modelConfig θ_k (P.datasetX (B s))) (P.datasetY (B s))
            have h1 : |∑ c : Fin P.C, δ_s c * (θ_k 1).W c j| ≤ ∑ c : Fin P.C, |δ_s c| * (W_cap / 2) :=
              (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun c _ => by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hA_cap_all k (Nat.le_of_succ_le hk) c j) (abs_nonneg _))
            have h2 : ∑ c : Fin P.C, |δ_s c| ≤ 2 := vanillaCELogitGrad_l1_le_two _ _
            rw [← Finset.sum_mul] at h1
            have hcoeff : |∑ c : Fin P.C, δ_s c * (θ_k 1).W c j| ≤ W_cap := h1.trans ((mul_le_mul_of_nonneg_right h2 (by linarith)).trans_eq (by ring))
            have hamp_eq : |if i.val < P.n_clean then P.ε_cl else P.r_id| ≤ amp := by dsimp [amp]; split_ifs <;> exact le_rfl
            exact mul_le_mul hcoeff hamp_eq (abs_nonneg _) hW_nn
          · rw [ite_eq_right ha, abs_zero]; exact mul_nonneg hW_nn hamp_nn0
        · rw [ite_eq_right hBs, ite_eq_right hBs]; split_ifs <;> simp
      have hstep_col : |(vanillaCESGDStep P.setting B θ_k 0).W j col_i - (θ_k 0).W j col_i| ≤ P.η * (P.m_b : ℝ)⁻¹ * (batchDrawCount i B : ℝ) * W_cap * amp := by
        have hdiff : (vanillaCESGDStep P.setting B θ_k 0).W j col_i - (θ_k 0).W j col_i = -(P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, (vanillaSampleCEGrad P.setting (B s) θ_k 0).W j col_i)) := by change (θ_k 0).W j col_i - P.η * ((P.m_b : ℝ)⁻¹ * ∑ s, (vanillaSampleCEGrad P.setting (B s) θ_k 0).W j col_i) - (θ_k 0).W j col_i = _; ring
        rw [hdiff, abs_neg, abs_mul, abs_of_pos hη, abs_mul, abs_of_nonneg (inv_nonneg.mpr hmb.le)]
        have hsum_bd : |∑ s : Fin P.m_b, (vanillaSampleCEGrad P.setting (B s) θ_k 0).W j col_i| ≤ (batchDrawCount i B : ℝ) * (W_cap * amp) := ((Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun s _ => hs_bd s)).trans_eq (by rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]; rfl)
        linarith [mul_le_mul_of_nonneg_left hsum_bd (mul_nonneg hη.le (inv_nonneg.mpr hmb.le))]
      have hcnt : ((∑ r : Fin (k + 1), batchDrawCount i (ω ⟨r.val, lt_of_lt_of_le r.isLt hk⟩) : ℕ) : ℝ) = ((∑ r : Fin k, batchDrawCount i (ω ⟨r.val, lt_of_lt_of_le r.isLt (Nat.le_of_succ_le hk)⟩) : ℕ) : ℝ) + (batchDrawCount i B : ℝ) := by rw [Fin.sum_univ_castSucc, Nat.cast_add]; rfl
      have hih : |(θ_k 0).W j col_i - (P.initParams 0).W j col_i| ≤ P.η * (P.m_b : ℝ)⁻¹ * ((∑ r : Fin k, batchDrawCount i (ω ⟨r.val, lt_of_lt_of_le r.isLt (Nat.le_of_succ_le hk)⟩) : ℕ) : ℝ) * W_cap * amp := ih (Nat.le_of_succ_le hk) j i
      rw [hcnt]; have hadd : P.η * (P.m_b : ℝ)⁻¹ * (((∑ r : Fin k, batchDrawCount i (ω ⟨r.val, lt_of_lt_of_le r.isLt (Nat.le_of_succ_le hk)⟩) : ℕ) : ℝ) + (batchDrawCount i B : ℝ)) * W_cap * amp = P.η * (P.m_b : ℝ)⁻¹ * ((∑ r : Fin k, batchDrawCount i (ω ⟨r.val, lt_of_lt_of_le r.isLt (Nat.le_of_succ_le hk)⟩) : ℕ) : ℝ) * W_cap * amp + P.η * (P.m_b : ℝ)⁻¹ * (batchDrawCount i B : ℝ) * W_cap * amp := by ring
      linarith [abs_sub_le ((vanillaCESGDStep P.setting B θ_k 0).W j col_i) ((θ_k 0).W j col_i) ((P.initParams 0).W j col_i)]
  refine ⟨hW_cap_all t ht, fun c j => (hW1_drift t ht c j).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (by exact_mod_cast ht) hη.le) hW_nn), fun j i => ?_⟩
  have hsub : ((∑ r : Fin t, batchDrawCount i (ω ⟨r.val, lt_of_lt_of_le r.isLt ht⟩) : ℕ) : ℝ) ≤ (trajDrawCount i ω : ℝ) := by
    let emb : Fin t ↪ Fin N_tot := ⟨fun r => ⟨r.val, lt_of_lt_of_le r.isLt ht⟩, fun r₁ r₂ h => Fin.ext (by simpa using congrArg Fin.val h)⟩; have hnat : ∑ r : Fin t, batchDrawCount i (ω (emb r)) ≤ trajDrawCount i ω := by
      rw [← Finset.sum_map Finset.univ emb (fun u => batchDrawCount i (ω u))]
      exact Finset.sum_le_univ_sum_of_nonneg fun _ => Nat.zero_le _
    exact_mod_cast hnat
  have hamp_nn : 0 ≤ W_cap * (if i.val < P.n_clean then |P.ε_cl| else |P.r_id|) := by refine mul_nonneg hW_nn ?_; split_ifs <;> positivity
  have hid := hid_drift t ht j i; have hmul := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hsub (mul_nonneg hη.le (inv_nonneg.mpr hmb.le))) hamp_nn
  exact hid.trans (by simpa only [mul_assoc] using hmul)
end
end
end Paper.CoherentFitting
