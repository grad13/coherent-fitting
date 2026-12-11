module

public import Paper.Witnesses.TwoStageTanh.Validate.Corridor.StageArchitecture
public import Paper.Witnesses.Common.TwoLayer.BackpropIdentities
public import Paper.Witnesses.Common.Smoothness.LogitDerivatives
public import Paper.Witnesses.Common.Algebra.LogisticExpBounds
public import Paper.Witnesses.Common.Algebra.TanhBounds
public import Paper.Math.Splitting.TanhCoarseInterference
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Validate.Corridor.BackpropUnpacking — Prototype Sums, Forward & Backprop Unpacking

Reduces `Fin 1024` sums to 4 prototypes via `ClusterPoolSums`, proves closed-form `.tanh` forward
logits/margins/softmax (`2 → 4 → 3`), exact `tsArch.stageMarginObs` (`s = 0` with
`symmetricSplitCoarsePerturb`, `s = 1` exact) and `tsArch.m_noisy_of`, and exact 27-coordinate
`vanillaSampleCEGrad`, `corridorStageMarginGrad`, and `corridorSubsetMarginGrad` formulas.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Prototype Cluster Decomposition on `Fin 1024` -/

lemma ts_proto_0_iff (u : Fin 1024) : tsProto u = 0 ↔ u.val < 1021 := by
  unfold tsProto; split_ifs with h1 <;> simp [h1, show (1 : Fin 4) ≠ 0 by decide, show (2 : Fin 4) ≠ 0 by decide, show (3 : Fin 4) ≠ 0 by decide]

lemma ts_proto_1_iff (u : Fin 1024) : tsProto u = 1 ↔ u.val = 1021 := by
  unfold tsProto; split_ifs <;> simp [show (0 : Fin 4) ≠ 1 by decide, show (2 : Fin 4) ≠ 1 by decide, show (3 : Fin 4) ≠ 1 by decide] <;> omega

lemma ts_proto_2_iff (u : Fin 1024) : tsProto u = 2 ↔ u.val = 1022 := by
  unfold tsProto; split_ifs <;> simp [show (0 : Fin 4) ≠ 2 by decide, show (1 : Fin 4) ≠ 2 by decide, show (3 : Fin 4) ≠ 2 by decide] <;> omega

lemma ts_proto_3_iff (u : Fin 1024) : tsProto u = 3 ↔ u.val = 1023 := by
  unfold tsProto; split_ifs <;> simp [show (0 : Fin 4) ≠ 3 by decide, show (1 : Fin 4) ≠ 3 by decide, show (2 : Fin 4) ≠ 3 by decide] <;> have := u.isLt <;> omega

private lemma ts_card_lt (k : ℕ) (hk : k ≤ 1024) : (Finset.univ.filter (fun u : Fin 1024 => u.val < k)).card = k := by
  refine (Finset.card_bij (fun u hu => ⟨u.val, (Finset.mem_filter.mp hu).2⟩) (fun _ _ => Finset.mem_univ _)
    (fun _ _ _ _ h => Fin.ext (by simpa [Fin.ext_iff] using h))
    (fun i _ => ⟨⟨i.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, i.isLt⟩, Fin.ext rfl⟩)).trans (Finset.card_fin k)

private lemma ts_card_eq (k : ℕ) (hk : k < 1024) : (Finset.univ.filter (fun u : Fin 1024 => u.val = k)).card = 1 := by
  rw [show Finset.univ.filter (fun u : Fin 1024 => u.val = k) = {⟨k, hk⟩} from by ext u; simp [Fin.ext_iff], Finset.card_singleton]

lemma ts_clusterCount_eq :
    clusterCount tsProto 0 = 1021 ∧ clusterCount tsProto 1 = 1 ∧
    clusterCount tsProto 2 = 1 ∧ clusterCount tsProto 3 = 1 := by
  dsimp [clusterCount]
  rw [Finset.filter_congr fun u _ => ts_proto_0_iff u, Finset.filter_congr fun u _ => ts_proto_1_iff u,
    Finset.filter_congr fun u _ => ts_proto_2_iff u, Finset.filter_congr fun u _ => ts_proto_3_iff u]
  exact ⟨ts_card_lt 1021 (by decide), ts_card_eq 1021 (by decide),
    ts_card_eq 1022 (by decide), ts_card_eq 1023 (by decide)⟩

lemma ts_cleanPool_counts :
    tsCleanPool.card = 1021 ∧ (tsCleanPool.filter (fun u => tsProto u = 0)).card = 1021 ∧
    (tsCleanPool.filter (fun u => tsProto u = 1)).card = 0 ∧
    (tsCleanPool.filter (fun u => tsProto u = 2)).card = 0 ∧
    (tsCleanPool.filter (fun u => tsProto u = 3)).card = 0 := by
  have hclean : tsCleanPool = Finset.univ.filter (fun u : Fin 1024 => u.val < 1021) := by
    ext u; simp only [tsCleanPool, Finset.mem_filter, Finset.mem_univ, true_and, ts_proto_0_iff]
  have hempty : ∀ p : Fin 4, p ≠ 0 → tsCleanPool.filter (fun u => tsProto u = p) = ∅ := fun p hp => by
    ext u; simp only [tsCleanPool, Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]
    rintro ⟨h0, h1⟩; exact hp (h1.symm.trans h0)
  rw [hempty 1 (by decide), hempty 2 (by decide), hempty 3 (by decide),
    show tsCleanPool.filter (fun u => tsProto u = 0) = tsCleanPool from Finset.filter_true_of_mem fun _ h =>
      (Finset.mem_filter.mp h).2, hclean]
  exact ⟨ts_card_lt 1021 (by decide), ts_card_lt 1021 (by decide), rfl, rfl, rfl⟩

lemma ts_noisyPool_card : tsNoisyPool.card = 1 := Finset.card_singleton _

lemma ts_noisySupport_eq :
    tsNoisySupport = {⟨1021, by decide⟩, ⟨1022, by decide⟩, ⟨1023, by decide⟩} := by
  ext u
  simp only [tsNoisySupport, Finset.mem_filter, Finset.mem_univ, true_and,
    Finset.mem_insert, Finset.mem_singleton, Fin.ext_iff]
  rw [ne_eq, ts_proto_0_iff]; have : u.val < 1024 := u.isLt; omega

lemma ts_noisySupport_card : tsNoisySupport.card = 3 := by
  rw [ts_noisySupport_eq, Finset.card_insert_of_notMem (by decide),
    Finset.card_insert_of_notMem (by decide), Finset.card_singleton]

lemma ts_sum_comp_proto (f : Fin 4 → ℝ) :
    ∑ u : Fin 1024, f (tsProto u) = 1021 * f 0 + f 1 + f 2 + f 3 := by
  rw [sum_comp_proto tsProto f, Fin.sum_univ_four]
  have hc := ts_clusterCount_eq; dsimp [clusterCount] at hc
  rw [hc.1, hc.2.1, hc.2.2.1, hc.2.2.2]; norm_num

lemma ts_sum_comp_proto_smul {E : Type*} [AddCommMonoid E] [Module ℝ E] (f : Fin 4 → E) :
    ∑ u : Fin 1024, f (tsProto u) = (1021 : ℝ) • f 0 + f 1 + f 2 + f 3 := by
  rw [sum_comp_proto_smul tsProto f, Fin.sum_univ_four]
  have hc := ts_clusterCount_eq; dsimp [clusterCount] at hc
  rw [hc.1, hc.2.1, hc.2.2.1, hc.2.2.2]; norm_num

/-! ## Section 2: Closed-Form `.tanh` Forward Pass (`2 → 4 → 3`) -/

lemma ts_vanillaLogits_proto_eq (θ : VanillaParams tsSetting.model) (p : Fin 4) (c : Fin 3) :
    vanillaLogits tsSetting.model θ (tsProtoX p) c = tsProtoLogit θ c p := by
  have ha1 : ∀ j : Fin 4, vanillaActivations tsSetting.model θ (tsProtoX p) 1 j = tsProtoH0 θ j p := fun j => by
    erw [twoLayer_activations_1 tsSetting.model Nat.zero_lt_one θ (tsProtoX p) j]
    have hpre : ((θ 0).W j ⬝ᵥ tsProtoX p) + (θ 0).b j = tsProtoZ0 θ j p := by
      dsimp [dotProduct, tsProtoZ0]; rw [Fin.sum_univ_two]
    rw [hpre]; rfl
  rw [twoLayer_activations_2]; dsimp [dotProduct, tsProtoLogit]
  congr 1; exact Finset.sum_congr rfl fun j _ => by rw [ha1 j]

lemma ts_vanillaLogits_eq (θ : VanillaParams tsSetting.model) (u : Fin 1024) (c : Fin 3) :
    vanillaLogits tsSetting.model θ (tsX u) c = tsLogit θ c u :=
  ts_vanillaLogits_proto_eq θ (tsProto u) c

lemma ts_proto_logits_diff_eq (θ : VanillaParams tsSetting.model) (cp cn : Fin 3) (p : Fin 4) :
    vanillaLogits tsSetting.model θ (tsProtoX p) cp -
      vanillaLogits tsSetting.model θ (tsProtoX p) cn = tsProtoMargin θ cp cn p := by
  rw [ts_vanillaLogits_proto_eq θ p cp, ts_vanillaLogits_proto_eq θ p cn]
  dsimp [tsProtoLogit, tsProtoMargin, tsReadoutDiff]; simp only [Fin.sum_univ_four]; ring

lemma ts_trueMargin_eq (θ : VanillaParams tsSetting.model) (cp cn : Fin 3) (u : Fin 1024) :
    tsTrueMargin θ cp cn u = tsMargin θ cp cn u :=
  ts_proto_logits_diff_eq θ cp cn (tsProto u)

lemma ts_vanillaSoftmax_proto_eq (θ : VanillaParams tsSetting.model) (p : Fin 4) (c : Fin 3) :
    vanillaSoftmax (vanillaLogits tsSetting.model θ (tsProtoX p)) c = tsProtoSoftmax θ c p := by
  dsimp [vanillaSoftmax, tsProtoSoftmax]; simp_rw [ts_vanillaLogits_proto_eq θ p]

lemma ts_vanillaSoftmax_eq (θ : VanillaParams tsSetting.model) (u : Fin 1024) (c : Fin 3) :
    vanillaSoftmax (vanillaLogits tsSetting.model θ (tsX u)) c = tsSoftmax θ c u :=
  ts_vanillaSoftmax_proto_eq θ (tsProto u) c

lemma ts_protoLogit_sub_eq_margin (θ : VanillaParams tsSetting.model) (k c : Fin 3) (p : Fin 4) :
    tsProtoLogit θ k p - tsProtoLogit θ c p = tsProtoMargin θ k c p := by
  dsimp [tsProtoLogit, tsProtoMargin, tsReadoutDiff]; simp only [Fin.sum_univ_four]; ring

lemma ts_protoSoftmax_eq_inv_sum_margin (θ : VanillaParams tsSetting.model) (c : Fin 3) (p : Fin 4) :
    tsProtoSoftmax θ c p = (∑ k : Fin 3, Real.exp (tsProtoMargin θ k c p))⁻¹ := by
  dsimp [tsProtoSoftmax]
  have hm : ∀ k : Fin 3, tsProtoMargin θ k c p = tsProtoLogit θ k p - tsProtoLogit θ c p :=
    fun k => (ts_protoLogit_sub_eq_margin θ k c p).symm
  simp_rw [hm, Real.exp_sub, ← Finset.sum_div, inv_div]

lemma ts_protoSoftmax_sum_one (θ : VanillaParams tsSetting.model) (p : Fin 4) :
    tsProtoSoftmax θ 0 p + tsProtoSoftmax θ 1 p + tsProtoSoftmax θ 2 p = 1 := by
  dsimp [tsProtoSoftmax]
  have hden : ∑ k : Fin 3, Real.exp (tsProtoLogit θ k p) ≠ 0 := by positivity
  rw [← add_div, ← add_div, ← Fin.sum_univ_three (fun k => Real.exp (tsProtoLogit θ k p)), div_self hden]

lemma ts_protoSoftmax_pos_lt_one (θ : VanillaParams tsSetting.model) (c : Fin 3) (p : Fin 4) :
    0 < tsProtoSoftmax θ c p ∧ tsProtoSoftmax θ c p < 1 := by
  have hpos : ∀ k : Fin 3, 0 < tsProtoSoftmax θ k p := fun k => by dsimp [tsProtoSoftmax]; positivity
  have hsum := ts_protoSoftmax_sum_one θ p
  refine ⟨hpos c, ?_⟩; fin_cases c <;> dsimp <;> linarith [hpos 0, hpos 1, hpos 2]

/-! ## Section 3: Closed-Form `tsArch.stageMarginObs` and `tsArch.m_noisy_of` -/

/-- Closed-form Stage-0 symmetric-split coarse perturbation at prototype `p : Fin 4`. -/
def tsCoarsePerturbProto (θ : VanillaParams tsSetting.model) (p : Fin 4) : ℝ :=
  (3 / 16 : ℝ) *
    ((Real.tanh (inner ℝ (tsArch.w_bar 0) (WithLp.toLp 2 (tsProtoX p)) +
          inner ℝ (tsArch.Δw_of 0 θ) (WithLp.toLp 2 (tsProtoX p))) +
        Real.tanh (inner ℝ (tsArch.w_bar 0) (WithLp.toLp 2 (tsProtoX p)) -
          inner ℝ (tsArch.Δw_of 0 θ) (WithLp.toLp 2 (tsProtoX p)))) / 2 -
      Real.tanh (inner ℝ (tsArch.w_bar 0) (WithLp.toLp 2 (tsProtoX p))))

private lemma ts_inner_uCoarse_v0 : inner ℝ (tsArch.u_coarse 0) (tsArch.v₀ 0) = (3 / 16 : ℝ) := by
  rw [PiLp.inner_apply]; erw [Fin.sum_univ_three]; dsimp [tsArch]
  simp only [conj_trivial]; norm_num

lemma ts_coarsePerturb_eq (θ : VanillaParams tsSetting.model) (u : Fin 1024) :
    symmetricSplitCoarsePerturb tsSetting.model.activation (tsArch.w_bar 0)
        (tsArch.u_coarse 0) (tsArch.v₀ 0) (tsArch.Δv 0) (tsArch.Δw_of 0 θ)
        (vanillaDatasetInputEuclid tsSetting u) =
      tsCoarsePerturbProto θ (tsProto u) := by
  change symmetricSplitCoarsePerturb .tanh _ _ _ _ _ _ = _
  dsimp [symmetricSplitCoarsePerturb, VanillaActivation.eval]
  rw [Paper.Math.Splitting.Multistage.symmetric_split_coarse_projection_perturbation_eq
    Real.tanh (tsArch.w_bar 0) (tsArch.Δw_of 0 θ) (vanillaDatasetInputEuclid tsSetting u)
    (tsArch.u_coarse 0) (tsArch.v₀ 0) (tsArch.Δv 0) (tsArch.horth_split 0), ts_inner_uCoarse_v0]; rfl

lemma ts_m_self_0_eq (θ : VanillaParams tsSetting.model) : tsArch.m_self_of 0 θ = tsProtoMargin θ 0 2 0 := by
  change vanillaSubsetMargin tsSetting tsCleanPool 0 2 θ = _
  rw [vanillaSubsetMargin_comp_proto tsSetting tsCleanPool tsProto tsProtoX (fun _ _ => rfl) 0 2 θ]
  have hc := ts_cleanPool_counts
  rw [hc.1, Fin.sum_univ_four, hc.2.1, hc.2.2.1, hc.2.2.2.1, hc.2.2.2.2, ts_proto_logits_diff_eq θ 0 2 0]; norm_num

lemma ts_m_self_1_eq (θ : VanillaParams tsSetting.model) : tsArch.m_self_of 1 θ = tsProtoMargin θ 0 1 0 := by
  change vanillaSubsetMargin tsSetting tsCleanPool 0 1 θ = _
  rw [vanillaSubsetMargin_comp_proto tsSetting tsCleanPool tsProto tsProtoX (fun _ _ => rfl) 0 1 θ]
  have hc := ts_cleanPool_counts
  rw [hc.1, Fin.sum_univ_four, hc.2.1, hc.2.2.1, hc.2.2.2.1, hc.2.2.2.2, ts_proto_logits_diff_eq θ 0 1 0]; norm_num

lemma ts_stageMarginObs_0_eq (θ : VanillaParams tsSetting.model) :
    tsArch.stageMarginObs 0 θ = tsProtoMargin θ 0 2 0 +
      ((1021 : ℝ) * tsCoarsePerturbProto θ 0 + tsCoarsePerturbProto θ 1 +
        tsCoarsePerturbProto θ 2 + tsCoarsePerturbProto θ 3) / 1024 := by
  dsimp [VanillaStageArchitecture.stageMarginObs]; rw [ts_m_self_0_eq θ]
  simp_rw [ts_coarsePerturb_eq θ, ts_sum_comp_proto]

lemma ts_stageMarginObs_0_sub_abs_le {θ : VanillaParams tsSetting.model} (htube : tsArch.InStageTube 0 θ) :
    |tsArch.stageMarginObs 0 θ - tsProtoMargin θ 0 2 0| ≤ 3663 / 500000000 := by
  have hdw_sq : 2 * ‖tsArch.Δw_of 0 θ‖ ^ 2 ≤ (1 / 100 : ℝ) ^ 2 :=
    (vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl tsSetting (tsArch.U 0)
      (tsArch.splitPair 0).1 (tsArch.splitPair 0).2 (tsArch.hsplitPair_sym 0) θ).trans
      (pow_le_pow_left₀ (norm_nonneg _) htube 2)
  have hpt : ∀ u : Fin 1024, |symmetricSplitCoarsePerturb tsSetting.model.activation (tsArch.w_bar 0)
      (tsArch.u_coarse 0) (tsArch.v₀ 0) (tsArch.Δv 0) (tsArch.Δw_of 0 θ)
      (vanillaDatasetInputEuclid tsSetting u)| ≤ 3663 / 500000000 := fun u => by
    change |symmetricSplitCoarsePerturb .tanh _ _ _ _ _ _| ≤ _
    have hb := (Paper.Math.Splitting.Multistage.tanh_symmetric_split_coarse_interference_bound
      (tsArch.w_bar 0) (tsArch.Δw_of 0 θ) (vanillaDatasetInputEuclid tsSetting u)
      (tsArch.u_coarse 0) (tsArch.v₀ 0) (tsArch.Δv 0) (tsArch.horth_split 0)).1.1
    rw [ts_inner_uCoarse_v0, abs_of_pos (by norm_num : (0 : ℝ) < 3 / 16)] at hb
    have hx_sq : ‖vanillaDatasetInputEuclid tsSetting u‖ ^ 2 ≤ (12501 / 10000 : ℝ) ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) ((tsArch.hX_bd u).trans ts_R_x_le) 2
    exact hb.trans ((mul_le_mul (by nlinarith : (1 / 2 : ℝ) * (3 / 16) * ‖tsArch.Δw_of 0 θ‖ ^ 2 ≤
        (3 / 64) * (1 / 100 : ℝ) ^ 2) hx_sq (sq_nonneg _) (by positivity)).trans (by norm_num))
  dsimp [VanillaStageArchitecture.stageMarginObs]
  rw [ts_m_self_0_eq θ, add_sub_cancel_left, abs_div,
    abs_of_pos (by norm_num : (0 : ℝ) < 1024), div_le_iff₀ (by norm_num : (0 : ℝ) < 1024)]
  exact (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun u _ => hpt u).trans_eq (by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]; norm_num))

lemma ts_stageMarginObs_1_eq (θ : VanillaParams tsSetting.model) :
    tsArch.stageMarginObs 1 θ = tsProtoMargin θ 0 1 0 := by
  dsimp [VanillaStageArchitecture.stageMarginObs]
  have hpert : ∀ u : Fin 1024, symmetricSplitCoarsePerturb tsSetting.model.activation (tsArch.w_bar 1)
      (tsArch.u_coarse 1) (tsArch.v₀ 1) (tsArch.Δv 1) (tsArch.Δw_of 1 θ)
      (vanillaDatasetInputEuclid tsSetting u) = 0 :=
    fun _ => by dsimp [symmetricSplitCoarsePerturb, tsArch]; exact inner_zero_left _
  rw [Finset.sum_eq_zero fun u _ => hpert u, zero_div, add_zero, ts_m_self_1_eq θ]

lemma ts_m_noisy_eq (θ : VanillaParams tsSetting.model) :
    tsArch.m_noisy_of θ = tsProtoMargin θ 2 0 3 ∧ tsArch.m_noisy_of θ = -tsProtoMargin θ 0 2 0 := by
  have h1 : tsArch.m_noisy_of θ = tsProtoMargin θ 2 0 3 := by
    dsimp [VanillaStageArchitecture.m_noisy_of, tsArch, vanillaSubsetMargin, tsNoisyPool]
    rw [Finset.sum_singleton, Finset.card_singleton, Nat.cast_one, div_one]
    have hp3 : tsProto (1023 : Fin 1024) = 3 := by rw [ts_proto_3_iff]; decide
    change vanillaLogits tsSetting.model θ (tsProtoX (tsProto (1023 : Fin 1024))) 2 -
      vanillaLogits tsSetting.model θ (tsProtoX (tsProto (1023 : Fin 1024))) 0 = _
    rw [hp3, ts_proto_logits_diff_eq]
  refine ⟨h1, ?_⟩; rw [h1]; dsimp [tsProtoMargin, tsReadoutDiff, tsProtoH0, tsProtoZ0, tsProtoX]
  simp only [Fin.sum_univ_four]; ring

/-! ## Section 4: Closed-Form `vanillaSampleCEGrad` & Stage Margin Gradients (27 Coordinates) -/

/-- Closed-form 3-class CE output logit residual `p_c - 1_{c = y_p}` on prototype `p : Fin 4`. -/
def tsProtoCEOutGrad (θ : VanillaParams tsSetting.model) (p : Fin 4) (c : Fin 3) : ℝ :=
  tsProtoSoftmax θ c p - if c = tsProtoY p then 1 else 0

lemma ts_ceOutGrad_sum_zero (θ : VanillaParams tsSetting.model) (p : Fin 4) :
    tsProtoCEOutGrad θ p 0 + tsProtoCEOutGrad θ p 1 + tsProtoCEOutGrad θ p 2 = 0 := by
  dsimp [tsProtoCEOutGrad]
  fin_cases p <;>
    [have hsum := ts_protoSoftmax_sum_one θ 0; have hsum := ts_protoSoftmax_sum_one θ 1;
     have hsum := ts_protoSoftmax_sum_one θ 2; have hsum := ts_protoSoftmax_sum_one θ 3] <;>
    dsimp [tsProtoY] <;> linarith

lemma ts_ceOutGrad_abs_le_one (θ : VanillaParams tsSetting.model) (p : Fin 4) (c : Fin 3) :
    |tsProtoCEOutGrad θ p c| ≤ 1 := by
  have hp := ts_protoSoftmax_pos_lt_one θ c p
  dsimp [tsProtoCEOutGrad]; split_ifs <;> rw [abs_le] <;> constructor <;> linarith

/-- Closed-form `.tanh` 3-class linear-logit gradient `∇_θ (∑ c, α c * z_c(x_p))`. -/
def tsProtoComboGrad (θ : VanillaParams tsSetting.model) (p : Fin 4) (α : Fin 3 → ℝ) :
    VanillaParamSpace tsSetting.model :=
  WithLp.toLp 2 fun ⟨i, s⟩ =>
    if hi0 : i.val = 0 then
      have hi : i = 0 := Fin.ext hi0
      match s with
      | Sum.inl (j, c) => (∑ k : Fin 3, α k * (θ 1).W k ⟨j.val, by subst hi; exact j.isLt⟩) *
          tsProtoS0 θ ⟨j.val, by subst hi; exact j.isLt⟩ p * tsProtoX p ⟨c.val, by subst hi; exact c.isLt⟩
      | Sum.inr j => (∑ k : Fin 3, α k * (θ 1).W k ⟨j.val, by subst hi; exact j.isLt⟩) *
          tsProtoS0 θ ⟨j.val, by subst hi; exact j.isLt⟩ p
    else
      have hi1 : i.val = 1 := by have h := i.isLt; dsimp [tsSetting, tsModel] at h; omega
      have hi : i = 1 := Fin.ext hi1
      match s with
      | Sum.inl (c, j) => α ⟨c.val, by subst hi; exact c.isLt⟩ * tsProtoH0 θ ⟨j.val, by subst hi; exact j.isLt⟩ p
      | Sum.inr c => α ⟨c.val, by subst hi; exact c.isLt⟩

/-- Closed-form `.tanh` prototype logit-margin gradient `∇_θ (z_{cp} - z_{cn})(x_p)`. -/
def tsProtoMarginGrad (θ : VanillaParams tsSetting.model) (cp cn : Fin 3) (p : Fin 4) :
    VanillaParamSpace tsSetting.model :=
  WithLp.toLp 2 fun ⟨i, s⟩ =>
    if hi0 : i.val = 0 then
      have hi : i = 0 := Fin.ext hi0
      match s with
      | Sum.inl (j, c) => tsReadoutDiff θ cp cn ⟨j.val, by subst hi; exact j.isLt⟩ *
          tsProtoS0 θ ⟨j.val, by subst hi; exact j.isLt⟩ p * tsProtoX p ⟨c.val, by subst hi; exact c.isLt⟩
      | Sum.inr j => tsReadoutDiff θ cp cn ⟨j.val, by subst hi; exact j.isLt⟩ *
          tsProtoS0 θ ⟨j.val, by subst hi; exact j.isLt⟩ p
    else
      have hi1 : i.val = 1 := by have h := i.isLt; dsimp [tsSetting, tsModel] at h; omega
      have hi : i = 1 := Fin.ext hi1
      match s with
      | Sum.inl (c, j) => let c' : Fin 3 := ⟨c.val, by subst hi; exact c.isLt⟩
          ((if c' = cp then (1 : ℝ) else 0) - (if c' = cn then (1 : ℝ) else 0)) *
            tsProtoH0 θ ⟨j.val, by subst hi; exact j.isLt⟩ p
      | Sum.inr c => let c' : Fin 3 := ⟨c.val, by subst hi; exact c.isLt⟩
          (if c' = cp then (1 : ℝ) else 0) - (if c' = cn then (1 : ℝ) else 0)

/-- Stage-0 coarse-perturbation scalar gradient factor at prototype `p : Fin 4`. -/
def tsCoarseGradScalar (θ : VanillaParams tsSetting.model) (p : Fin 4) : ℝ :=
  (3 / 64 : ℝ) *
    ((1 - Real.tanh (inner ℝ (tsArch.w_bar 0 + tsArch.Δw_of 0 θ) (WithLp.toLp 2 (tsProtoX p))) ^ 2) -
      (1 - Real.tanh (inner ℝ (tsArch.w_bar 0 - tsArch.Δw_of 0 θ) (WithLp.toLp 2 (tsProtoX p))) ^ 2))

/-- Stage-0 coarse-perturbation gradient vector at prototype `p : Fin 4` (supported on `(0, 1)`). -/
def tsCoarseGradProto (θ : VanillaParams tsSetting.model) (p : Fin 4) : VanillaParamSpace tsSetting.model :=
  WithLp.toLp 2 fun ⟨i, s⟩ =>
    if hi0 : i.val = 0 then
      have hi : i = 0 := Fin.ext hi0
      match s with
      | Sum.inl (j, c) =>
          if j.val = 0 then tsCoarseGradScalar θ p * tsProtoX p ⟨c.val, by subst hi; exact c.isLt⟩
          else if j.val = 1 then -(tsCoarseGradScalar θ p * tsProtoX p ⟨c.val, by subst hi; exact c.isLt⟩)
          else 0
      | Sum.inr _ => 0
    else 0

/-- Closed-form Stage-0 margin gradient `∇_θ stageMarginObs 0 θ`. -/
abbrev tsGradM0 (θ : VanillaParams tsSetting.model) : VanillaParamSpace tsSetting.model :=
  tsProtoMarginGrad θ 0 2 0 + (1024 : ℝ)⁻¹ •
    ((1021 : ℝ) • tsCoarseGradProto θ 0 + tsCoarseGradProto θ 1 +
      tsCoarseGradProto θ 2 + tsCoarseGradProto θ 3)

/-- Closed-form Stage-1 margin gradient `∇_θ stageMarginObs 1 θ`. -/
abbrev tsGradM1 (θ : VanillaParams tsSetting.model) : VanillaParamSpace tsSetting.model :=
  tsProtoMarginGrad θ 0 1 0

/-- Closed-form noisy-pool margin gradient `∇_θ m_noisy_of θ`. -/
abbrev tsGradMNoisy (θ : VanillaParams tsSetting.model) : VanillaParamSpace tsSetting.model :=
  tsProtoMarginGrad θ 2 0 3

lemma ts_ceLogitGrad_eq (θ : VanillaParams tsSetting.model) (p : Fin 4) :
    vanillaCELogitGrad (vanillaLogits tsSetting.model θ (tsProtoX p)) (tsProtoY p) = tsProtoCEOutGrad θ p := by
  funext c; dsimp [vanillaCELogitGrad, tsProtoCEOutGrad]; rw [ts_vanillaSoftmax_proto_eq θ p c]

private lemma ts_backpropGrad_eq (θ : VanillaParams tsSetting.model) (p : Fin 4) (α : Fin 3 → ℝ) :
    vanillaParamsToEuclid (vanillaBackpropGrad tsSetting.model θ (tsProtoX p) α) = tsProtoComboGrad θ p α := by
  have hpre : ∀ j, vanillaPreactivations tsSetting.model θ (tsProtoX p) 0 j = tsProtoZ0 θ j p :=
    fun j => by dsimp [vanillaPreactivations, dotProduct, tsProtoZ0]; rw [Fin.sum_univ_two]; rfl
  have ha1 : ∀ j, vanillaActivations tsSetting.model θ (tsProtoX p) 1 j = tsProtoH0 θ j p := fun j => by
    erw [twoLayer_activations_1 tsSetting.model Nat.zero_lt_one θ (tsProtoX p) j]
    have hdot : ((θ 0).W j ⬝ᵥ tsProtoX p) + (θ 0).b j = tsProtoZ0 θ j p := by
      dsimp [dotProduct, tsProtoZ0]; rw [Fin.sum_univ_two]
    rw [hdot]; rfl
  have hδ1 : ∀ c, vanillaBackpropSensitivities tsSetting.model θ (tsProtoX p) α 1 c = α c :=
    fun c => twoLayer_backprop_1 tsSetting.model θ (tsProtoX p) α c
  have hδ0 : ∀ j, vanillaBackpropSensitivities tsSetting.model θ (tsProtoX p) α 0 j =
      (∑ k : Fin 3, α k * (θ 1).W k j) * tsProtoS0 θ j p := fun j => by
    erw [twoLayer_backprop_0 tsSetting.model Nat.zero_lt_one θ (tsProtoX p) α j, hpre j]
    have hderiv : tsSetting.model.activation.deriv (tsProtoZ0 θ j p) = tsProtoS0 θ j p := rfl
    rw [hderiv]; dsimp [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
    erw [Fin.sum_univ_three, hδ1 0, hδ1 1, hδ1 2, Fin.sum_univ_three]; ring
  ext ⟨i, s⟩; have hi_lt := i.isLt; dsimp [tsSetting, tsModel] at hi_lt
  rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
  · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, c⟩ | j
    · change vanillaBackpropSensitivities _ _ _ _ 0 j * vanillaActivations _ _ _ 0 c = _
      rw [hδ0 j, twoLayer_activations_0]; dsimp [tsProtoComboGrad]
    · change vanillaBackpropSensitivities _ _ _ _ 0 j = _; rw [hδ0 j]; dsimp [tsProtoComboGrad]
  · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c
    · change vanillaBackpropSensitivities _ _ _ _ 1 c * vanillaActivations _ _ _ 1 j = _
      rw [hδ1 c, ha1 j]; dsimp [tsProtoComboGrad]
    · change vanillaBackpropSensitivities tsSetting.model θ (tsProtoX p) α 1 c = _
      rw [hδ1 c]; dsimp [tsProtoComboGrad]

lemma ts_sampleCEGrad_eq (θ : VanillaParams tsSetting.model) (u : Fin 1024) :
    vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ) =
      tsProtoComboGrad θ (tsProto u) (tsProtoCEOutGrad θ (tsProto u)) := by
  dsimp [vanillaSampleCEGrad]
  change vanillaParamsToEuclid (vanillaBackpropGrad tsSetting.model θ (tsProtoX (tsProto u))
    (vanillaCELogitGrad (vanillaLogits tsSetting.model θ (tsProtoX (tsProto u)))
      (tsProtoY (tsProto u)))) = _
  rw [ts_ceLogitGrad_eq θ (tsProto u)]; exact ts_backpropGrad_eq θ (tsProto u) _

lemma ts_sampleCEGrad_coord_eq (θ : VanillaParams tsSetting.model) (u : Fin 1024) (k : Fin 27) :
    vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ) (tsConeIdx k) =
      if hk8 : k.val < 8 then
        (∑ q : Fin 3, tsProtoCEOutGrad θ (tsProto u) q * (θ 1).W q ⟨k.val / 2, by dsimp [tsSetting, tsModel]; omega⟩) *
          tsProtoS0 θ ⟨k.val / 2, by omega⟩ (tsProto u) * tsProtoX (tsProto u) ⟨k.val % 2, by omega⟩
      else if hk12 : k.val < 12 then
        (∑ q : Fin 3, tsProtoCEOutGrad θ (tsProto u) q * (θ 1).W q ⟨k.val - 8, by dsimp [tsSetting, tsModel]; omega⟩) *
          tsProtoS0 θ ⟨k.val - 8, by omega⟩ (tsProto u)
      else if hk24 : k.val < 24 then
        tsProtoCEOutGrad θ (tsProto u) ⟨(k.val - 12) / 4, by omega⟩ *
          tsProtoH0 θ ⟨(k.val - 12) % 4, by omega⟩ (tsProto u)
      else tsProtoCEOutGrad θ (tsProto u) ⟨k.val - 24, by omega⟩ := by
  rw [ts_sampleCEGrad_eq θ u]; fin_cases k <;> rfl

lemma ts_corridorLogitGrad_diff_eq (θ : VanillaParams tsSetting.model) (cp cn : Fin 3) (p : Fin 4) :
    corridorLogitGrad tsSetting.model θ (tsProtoX p) cp -
      corridorLogitGrad tsSetting.model θ (tsProtoX p) cn = tsProtoMarginGrad θ cp cn p := by
  unfold corridorLogitGrad; rw [ts_backpropGrad_eq, ts_backpropGrad_eq]
  ext ⟨i, s⟩; have hi_lt := i.isLt; dsimp [tsSetting, tsModel] at hi_lt
  rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
  · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, c⟩ | j <;>
      · simp only [PiLp.sub_apply, tsProtoComboGrad, tsProtoMarginGrad, tsReadoutDiff, Fin.sum_univ_three]
        fin_cases cp <;> fin_cases cn <;> simp <;> ring
  · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c
    · simp only [PiLp.sub_apply, tsProtoComboGrad, tsProtoMarginGrad]
      fin_cases cp <;> fin_cases cn <;> fin_cases c <;> simp
    · simp only [PiLp.sub_apply, tsProtoComboGrad, tsProtoMarginGrad]
      fin_cases cp <;> fin_cases cn <;> fin_cases c <;> simp

private lemma ts_corridorSubsetMarginGrad_clean_eq (θ : VanillaParams tsSetting.model) (cp cn : Fin 3) :
    corridorSubsetMarginGrad tsSetting tsCleanPool cp cn θ = tsProtoMarginGrad θ cp cn 0 := by
  dsimp [corridorSubsetMarginGrad]
  rw [Finset.sum_congr rfl (fun u _ => ts_corridorLogitGrad_diff_eq θ cp cn (tsProto u)),
    sum_comp_proto_on tsCleanPool tsProto (fun p => tsProtoMarginGrad θ cp cn p)]
  have hc := ts_cleanPool_counts
  rw [hc.1, Fin.sum_univ_four, hc.2.1, hc.2.2.1, hc.2.2.2.1, hc.2.2.2.2]
  simp_rw [← Nat.cast_smul_eq_nsmul ℝ]; simp only [Nat.cast_zero, zero_smul, add_zero, smul_smul]; norm_num

private lemma ts_pi_single_eq (a b : VanillaParamIdx tsSetting.model) :
    (Pi.single a (1 : ℝ) : ∀ _ : VanillaParamIdx tsSetting.model, ℝ) b = if b = a then 1 else 0 := by
  split_ifs with h
  · subst h; exact Pi.single_eq_same _ _
  · exact Pi.single_eq_of_ne h _

private lemma ts_coarse_sum2 (f : Fin (tsSetting.model.widths 0) → VanillaParamSpace tsSetting.model) :
    (∑ c, f c) = f ⟨0, by dsimp [tsSetting, tsModel]; decide⟩ + f ⟨1, by dsimp [tsSetting, tsModel]; decide⟩ := by
  erw [Fin.sum_univ_two]; rfl

lemma ts_corridorStageMarginGrad_0_eq (θ : VanillaParams tsSetting.model) :
    corridorStageMarginGrad tsArch 0 θ = tsGradM0 θ := by
  have h1 : inner ℝ (tsArch.u_coarse 0) ((1 / 2 : ℝ) • tsArch.v₀ 0 + tsArch.Δv 0) = 3 / 32 := by
    rw [inner_add_right, real_inner_smul_right, ts_inner_uCoarse_v0, tsArch.horth_split 0]; norm_num
  have h2 : inner ℝ (tsArch.u_coarse 0) ((1 / 2 : ℝ) • tsArch.v₀ 0 - tsArch.Δv 0) = 3 / 32 := by
    rw [inner_sub_right, real_inner_smul_right, ts_inner_uCoarse_v0, tsArch.horth_split 0]; norm_num
  have hwb : tsArch.w_bar 0 = WithLp.toLp 2 ![(3 / 16 : ℝ), (3 / 16 : ℝ)] := rfl
  have hsp : tsArch.splitPair 0 = (⟨0, by decide⟩, ⟨1, by decide⟩) := rfl
  have hpert_u : ∀ u : Fin 1024, (1 / 2 : ℝ) • ∑ c : Fin (tsSetting.model.widths 0),
        (corridorCoarsePerturbGradW tsSetting.model.activation (tsArch.w_bar 0) (tsArch.u_coarse 0)
          (tsArch.v₀ 0) (tsArch.Δv 0) (tsArch.Δw_of 0 θ) (vanillaDatasetInputEuclid tsSetting u) c) •
        (WithLp.toLp 2 (Pi.single (⟨0, Sum.inl ((tsArch.splitPair 0).1, c)⟩ :
            VanillaParamIdx tsSetting.model) (1 : ℝ)) -
          WithLp.toLp 2 (Pi.single (⟨0, Sum.inl ((tsArch.splitPair 0).2, c)⟩ :
            VanillaParamIdx tsSetting.model) (1 : ℝ))) = tsCoarseGradProto θ (tsProto u) := fun u => by
    rw [ts_coarse_sum2]; ext idx
    rw [PiLp.smul_apply, PiLp.add_apply, PiLp.smul_apply, PiLp.smul_apply, PiLp.sub_apply, PiLp.sub_apply,
      smul_eq_mul, smul_eq_mul, smul_eq_mul]
    dsimp only [corridorCoarsePerturbGradW, VanillaActivation.deriv]; rw [h1, h2, hsp]
    rw [ts_pi_single_eq, ts_pi_single_eq, ts_pi_single_eq, ts_pi_single_eq]
    rcases idx with ⟨i, s⟩
    have hi_lt := i.isLt; dsimp [tsSetting, tsModel] at hi_lt
    rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
    · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, c⟩ | j
      · have hxvec : vanillaDatasetInputEuclid tsSetting u = WithLp.toLp 2 (tsProtoX (tsProto u)) := rfl
        have hx0 : (WithLp.toLp 2 (tsProtoX (tsProto u)) : VanillaInputEuclid tsSetting) ⟨0, by dsimp [tsSetting, tsModel]; decide⟩ = tsProtoX (tsProto u) 0 := rfl
        have hx1 : (WithLp.toLp 2 (tsProtoX (tsProto u)) : VanillaInputEuclid tsSetting) ⟨1, by dsimp [tsSetting, tsModel]; decide⟩ = tsProtoX (tsProto u) 1 := rfl
        have hiff : ∀ (j₀ : Fin (tsSetting.model.widths (Fin.succ 0))) (c₀ : Fin (tsSetting.model.widths (Fin.castSucc 0))),
            ((⟨0, Sum.inl (j, c)⟩ : VanillaParamIdx tsSetting.model) = ⟨0, Sum.inl (j₀, c₀)⟩) ↔ j.val = j₀.val ∧ c.val = c₀.val := fun j₀ c₀ =>
          ⟨fun h => let h1 := Prod.mk.inj (Sum.inl.inj (eq_of_heq (Sigma.mk.inj_iff.mp h).2)); ⟨congrArg Fin.val h1.1, congrArg Fin.val h1.2⟩,
           fun ⟨h1, h2⟩ => by rw [Fin.ext h1, Fin.ext h2]⟩
        simp_rw [hiff]; rw [PiLp.smul_apply, PiLp.smul_apply, smul_eq_mul, smul_eq_mul, hxvec, hx0, hx1]
        dsimp [tsCoarseGradProto, tsCoarseGradScalar]; rw [hwb]; fin_cases j <;> fin_cases c <;> norm_num <;> ring
      · have hne : ∀ a, (⟨0, Sum.inr j⟩ : VanillaParamIdx tsSetting.model) ≠ ⟨0, Sum.inl a⟩ :=
          fun _ h => by cases eq_of_heq (Sigma.mk.inj_iff.mp h).2
        rw [ite_eq_right (fun h => absurd h (hne _)), ite_eq_right (fun h => absurd h (hne _)),
          ite_eq_right (fun h => absurd h (hne _)), ite_eq_right (fun h => absurd h (hne _))]
        norm_num; rfl
    · obtain rfl : i = 1 := Fin.ext hi1
      have hne : ∀ a, (⟨1, s⟩ : VanillaParamIdx tsSetting.model) ≠ ⟨0, Sum.inl a⟩ :=
        fun _ h => by cases (Sigma.mk.inj_iff.mp h).1
      rw [ite_eq_right (fun h => absurd h (hne _)), ite_eq_right (fun h => absurd h (hne _)),
        ite_eq_right (fun h => absurd h (hne _)), ite_eq_right (fun h => absurd h (hne _))]
      norm_num; rfl
  unfold corridorStageMarginGrad
  have hp : tsArch.posClass 0 = 0 := rfl; have hn : tsArch.negClass 0 = 2 := rfl; have hcl : tsArch.cleanPool 0 = tsCleanPool := rfl
  rw [hp, hn, hcl, ts_corridorSubsetMarginGrad_clean_eq θ 0 2, Finset.sum_congr rfl fun u _ => hpert_u u, ts_sum_comp_proto_smul]
  dsimp [tsGradM0]

lemma ts_corridorStageMarginGrad_1_eq (θ : VanillaParams tsSetting.model) :
    corridorStageMarginGrad tsArch 1 θ = tsGradM1 θ := by
  have hpert0 : ∀ u : Fin 1024, corridorCoarsePerturbGradW tsSetting.model.activation (tsArch.w_bar 1)
      (tsArch.u_coarse 1) (tsArch.v₀ 1) (tsArch.Δv 1) (tsArch.Δw_of 1 θ) (vanillaDatasetInputEuclid tsSetting u) = 0 :=
    fun _ => by dsimp [corridorCoarsePerturbGradW, tsArch]; simp only [inner_zero_left, zero_mul, sub_self, zero_smul]
  dsimp [corridorStageMarginGrad]; simp only [hpert0, PiLp.zero_apply, zero_smul, Finset.sum_const_zero, smul_zero, add_zero]
  exact ts_corridorSubsetMarginGrad_clean_eq θ 0 1

lemma ts_corridorSubsetMarginGrad_noisy_eq (θ : VanillaParams tsSetting.model) :
    corridorSubsetMarginGrad tsSetting tsNoisyPool 2 0 θ = tsGradMNoisy θ := by
  dsimp [corridorSubsetMarginGrad, tsNoisyPool]; rw [Finset.sum_singleton, Finset.card_singleton, Nat.cast_one, inv_one, one_smul]
  have hp1023 : tsProto ⟨1023, by decide⟩ = 3 := by rw [ts_proto_3_iff]
  change corridorLogitGrad tsSetting.model θ (tsProtoX (tsProto ⟨1023, by decide⟩)) 2 -
      corridorLogitGrad tsSetting.model θ (tsProtoX (tsProto ⟨1023, by decide⟩)) 0 = _
  rw [hp1023, ts_corridorLogitGrad_diff_eq θ 2 0 3]

lemma ts_coarseGradScalar_abs_le {θ : VanillaParams tsSetting.model} (htube : tsArch.InStageTube 0 θ) (p : Fin 4) :
    |tsCoarseGradScalar θ p| ≤ (3 / 32 : ℝ) * (1 / 100 / Real.sqrt 2) * (12501 / 10000) := by
  have hdw_sq : 2 * ‖tsArch.Δw_of 0 θ‖ ^ 2 ≤ (1 / 100 : ℝ) ^ 2 :=
    (vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl tsSetting (tsArch.U 0)
      (tsArch.splitPair 0).1 (tsArch.splitPair 0).2 (tsArch.hsplitPair_sym 0) θ).trans
      (pow_le_pow_left₀ (norm_nonneg _) htube 2)
  have hdw : ‖tsArch.Δw_of 0 θ‖ ≤ (1 / 100 : ℝ) / Real.sqrt 2 :=
    le_of_sq_le_sq (by rw [div_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]; linarith) (by positivity)
  have hx : ‖(WithLp.toLp 2 (tsProtoX p) : VanillaInputEuclid tsSetting)‖ ≤ 12501 / 10000 := by
    rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), witnessEuclid_norm_sq]; erw [Fin.sum_univ_two]
    dsimp [tsProtoX]; split_ifs <;> simp only [Matrix.cons_val_zero, Matrix.cons_val_one] <;> norm_num
  have hlip := Paper.Math.Splitting.Multistage.tanh_deriv_one_lipschitz
    (inner ℝ (tsArch.w_bar 0 + tsArch.Δw_of 0 θ) (WithLp.toLp 2 (tsProtoX p)))
    (inner ℝ (tsArch.w_bar 0 - tsArch.Δw_of 0 θ) (WithLp.toLp 2 (tsProtoX p)))
  have hdiff : inner ℝ (tsArch.w_bar 0 + tsArch.Δw_of 0 θ) (WithLp.toLp 2 (tsProtoX p)) -
      inner ℝ (tsArch.w_bar 0 - tsArch.Δw_of 0 θ) (WithLp.toLp 2 (tsProtoX p)) =
      2 * inner ℝ (tsArch.Δw_of 0 θ) (WithLp.toLp 2 (tsProtoX p)) := by rw [inner_add_left, inner_sub_left]; ring
  rw [hdiff, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 2)] at hlip
  have hcs := (abs_real_inner_le_norm (tsArch.Δw_of 0 θ) (WithLp.toLp 2 (tsProtoX p))).trans
    (mul_le_mul hdw hx (norm_nonneg _) (by positivity))
  dsimp [tsCoarseGradScalar]; rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3 / 64)]
  exact (mul_le_mul_of_nonneg_left (hlip.trans (mul_le_mul_of_nonneg_left hcs (by norm_num)))
    (by norm_num)).trans_eq (by ring)

end
end
end Paper.CoherentFitting
