module

public import Paper.Witnesses.ThreeClassNoisyReLU.Validate.Dynamics.CorridorProbBounds
public import Paper.Witnesses.Common.TwoLayer.LinearConeDrift
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.Validate.Dynamics.ConeAndPhase0Drift — 26-Face Box-Cone Drift

Re-exports `CorridorProbBounds` and proves the 26-face linear box-cone step & affine drift bounds
(`witness2ConeDrift`, `witness2ConeDelta`, `witness2_hcone_init`, `witness2_hcone_step_bd` with
`G_cone = 1`, `witness2_hcone_affine_lb` via `LinearConeDrift`, and
`witness2_hcone_drift_budget_of_T_le` with `T ≤ 58`, `Δ_cone_eff = 827 / 50000`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

def witness2ConeDrift (r : Fin 26) : ℝ :=
  if r.val = 1 ∨ r.val = 3 then 4217 / 5000
  else if r.val = 5 ∨ r.val = 7 then 9733 / 10000
  else if r.val = 9 ∨ r.val = 11 then 1543 / 2000
  else if r.val = 12 ∨ r.val = 14 then 9561 / 10000
  else if r.val = 16 ∨ r.val = 18 then 433 / 2500
  else if r.val = 21 then 7171 / 10000
  else if r.val = 22 then 9751 / 10000
  else if r.val = 24 then 1601 / 10000
  else 0

lemma witness2_hc_drift_nn (r : Fin 26) : 0 ≤ witness2ConeDrift r := by
  fin_cases r <;> dsimp [witness2ConeDrift] <;> norm_num

def witness2ConeDelta (r : Fin 26) : ℝ := (827 / 50000 : ℝ) + (29 / 100 : ℝ) * witness2ConeDrift r

private lemma witness2_protoCEOutGrad_eq (θ : VanillaParams witness2Setting.model) :
    (witness2ProtoCEOutGrad θ 0 0 = -witness2ProtoQ θ 0 ∧
     witness2ProtoCEOutGrad θ 0 1 = witness2ProtoProb θ 1 0 ∧
     witness2ProtoCEOutGrad θ 0 2 = witness2ProtoProb θ 2 0) ∧
    (witness2ProtoCEOutGrad θ 1 0 = -witness2ProtoQ θ 1 ∧
     witness2ProtoCEOutGrad θ 1 1 = witness2ProtoProb θ 1 1 ∧
     witness2ProtoCEOutGrad θ 1 2 = witness2ProtoProb θ 2 1) ∧
    (witness2ProtoCEOutGrad θ 2 0 = witness2ProtoProb θ 0 0 ∧
     witness2ProtoCEOutGrad θ 2 1 = witness2ProtoProb θ 1 0 ∧
     witness2ProtoCEOutGrad θ 2 2 = -witness2ProtoNoisyQ θ 0) := by
  refine ⟨⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_⟩⟩ <;> simp [witness2ProtoCEOutGrad] <;> rfl

lemma witness2_box_sampleGrad_coords_tight {θ : VanillaParams witness2Setting.model}
    (hb : Witness2ConeBox θ) (u : Fin 256) :
    let g := vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ)
    (∀ j : Fin 2, |g ⟨0, Sum.inl (j, 0)⟩| ≤ 2967 / 10000) ∧
    (∀ j : Fin 2, |g ⟨0, Sum.inr j⟩| ≤ 2067 / 5000) ∧
    (∀ j : Fin 2, |g ⟨1, Sum.inl (0, j)⟩| ≤ 933 / 2500) ∧
    (∀ j : Fin 2, |g ⟨1, Sum.inl (1, j)⟩| ≤ 251 / 1250) ∧
    (∀ j : Fin 2, |g ⟨1, Sum.inl (2, j)⟩| ≤ 1113 / 2000) ∧
    |g ⟨1, Sum.inr 0⟩| ≤ 6929 / 10000 ∧ |g ⟨1, Sum.inr 1⟩| ≤ 681 / 2000 ∧ |g ⟨1, Sum.inr 2⟩| ≤ 5167 / 5000 ∧
    (∀ j : Fin 2, |g ⟨1, Sum.inl (2, j)⟩ - g ⟨1, Sum.inl (0, j)⟩| ≤ 87 / 100) ∧
    (∀ j : Fin 2, |g ⟨0, Sum.inl (j, 0)⟩ * (1 / 2 : ℝ) + g ⟨0, Sum.inr j⟩| ≤ 55 / 100) := by
  intro g
  have hp_bds := witness2_cone_p_bounds hb; dsimp only at hp_bds
  have hce := witness2_protoCEOutGrad_eq θ
  have hd0 := witness2_cone_readoutDiff hb 0; have hd1 := witness2_cone_readoutDiff hb 1
  have hz0 := witness2_cone_protoZ0 hb 0; have hz1 := witness2_cone_protoZ0 hb 1
  have hgrad := witness2_sampleCEGrad_eq θ u (fun k => witness2_cone_protoZ0_pos hb k (witness2Proto u))
  have hp0_0 : (0 : ℝ) ≤ witness2ProtoProb θ 0 0 ∧ witness2ProtoProb θ 0 0 ≤ 6929 / 10000 :=
    ⟨(witness2_prob_pos_lt_one θ 0).1 0 |>.1.le, hp_bds.1.2.trans (by norm_num)⟩
  have hp1_0 : (1878 / 10000 : ℝ) ≤ witness2ProtoProb θ 1 0 ∧ witness2ProtoProb θ 1 0 ≤ 681 / 2000 :=
    ⟨(by norm_num : (1878 / 10000 : ℝ) ≤ _).trans hp_bds.2.1.1, hp_bds.2.1.2.trans (by norm_num)⟩
  have hp2_0 : (0 : ℝ) ≤ witness2ProtoProb θ 2 0 ∧ witness2ProtoProb θ 2 0 ≤ 1712 / 10000 :=
    ⟨(witness2_prob_pos_lt_one θ 0).1 2 |>.1.le, hp_bds.2.2.1.2.trans (by norm_num)⟩
  have hq0 : (0 : ℝ) ≤ witness2ProtoQ θ 0 ∧ witness2ProtoQ θ 0 ≤ 4627 / 10000 :=
    ⟨(witness2_prob_pos_lt_one θ 0).2.1.1.le, hp_bds.2.2.2.1.2.trans (by norm_num)⟩
  have hnq0 : (0 : ℝ) ≤ witness2ProtoNoisyQ θ 0 ∧ witness2ProtoNoisyQ θ 0 ≤ 9146 / 10000 :=
    ⟨(witness2_prob_pos_lt_one θ 0).2.2.1.le, hp_bds.2.2.2.2.1.2.trans (by norm_num)⟩
  have hp1_1 : (0 : ℝ) ≤ witness2ProtoProb θ 1 1 ∧ witness2ProtoProb θ 1 1 ≤ 3234 / 10000 :=
    ⟨(witness2_prob_pos_lt_one θ 1).1 1 |>.1.le, hp_bds.2.2.2.2.2.2.1.2.trans (by norm_num)⟩
  have hp2_1 : (0 : ℝ) ≤ witness2ProtoProb θ 2 1 ∧ witness2ProtoProb θ 2 1 ≤ 1675 / 10000 :=
    ⟨(witness2_prob_pos_lt_one θ 1).1 2 |>.1.le, hp_bds.2.2.2.2.2.2.2.1.2.trans (by norm_num)⟩
  have hq1 : (0 : ℝ) ≤ witness2ProtoQ θ 1 ∧ witness2ProtoQ θ 1 ≤ 4429 / 10000 :=
    ⟨(witness2_prob_pos_lt_one θ 1).2.1.1.le, hp_bds.2.2.2.2.2.2.2.2.1.2.trans (by norm_num)⟩
  have hb0_bd : ∀ j : Fin 2, |g ⟨0, Sum.inr j⟩| ≤ if (witness2Proto u).val = 1 then (39 / 100 : ℝ) else 2 / 5 := fun j => by
    have hd := witness2_cone_readoutDiff hb j
    dsimp [g]; rw [hgrad]; change |∑ c : Fin 3, witness2ProtoCEOutGrad θ (witness2Proto u) c * (θ 1).W c j| ≤ _
    rw [Fin.sum_univ_three]
    generalize witness2Proto u = p; fin_cases p <;> dsimp
    · rw [hce.1.1, hce.1.2.1, hce.1.2.2]
      have heq : -(witness2ProtoQ θ 0) * (θ 1).W 0 j + witness2ProtoProb θ 1 0 * (θ 1).W 1 j +
          witness2ProtoProb θ 2 0 * (θ 1).W 2 j =
          -(witness2ProtoQ θ 0 * witness2ReadoutDiff θ 0 2 j +
            witness2ProtoProb θ 1 0 * (-witness2ReadoutDiff θ 1 2 j)) := by
        dsimp [witness2ProtoQ, witness2ReadoutDiff]; ring
      rw [heq, abs_neg, abs_le]; constructor <;> nlinarith only [hq0.1, hq0.2, hp1_0.1, hp1_0.2, hd.2.1.1, hd.2.1.2, hd.2.2.1, hd.2.2.2]
    · rw [hce.2.1.1, hce.2.1.2.1, hce.2.1.2.2]
      have heq : -(witness2ProtoQ θ 1) * (θ 1).W 0 j + witness2ProtoProb θ 1 1 * (θ 1).W 1 j +
          witness2ProtoProb θ 2 1 * (θ 1).W 2 j =
          -(witness2ProtoQ θ 1 * witness2ReadoutDiff θ 0 2 j +
            witness2ProtoProb θ 1 1 * (-witness2ReadoutDiff θ 1 2 j)) := by
        dsimp [witness2ProtoQ, witness2ReadoutDiff]; ring
      rw [heq, abs_neg, abs_le]; constructor <;> nlinarith only [hq1.1, hq1.2, hp1_1.1, hp1_1.2, hd.2.1.1, hd.2.1.2, hd.2.2.1, hd.2.2.2]
    · rw [hce.2.2.1, hce.2.2.2.1, hce.2.2.2.2]
      rw [show witness2ProtoProb θ 0 0 * (θ 1).W 0 j + witness2ProtoProb θ 1 0 * (θ 1).W 1 j +
        -(witness2ProtoNoisyQ θ 0) * (θ 1).W 2 j =
        witness2ProtoProb θ 0 0 * witness2ReadoutDiff θ 0 2 j +
          witness2ProtoProb θ 1 0 * witness2ReadoutDiff θ 1 2 j by
        dsimp [witness2ProtoNoisyQ, witness2ReadoutDiff]; ring, abs_le]
      constructor <;> nlinarith only [hp0_0.1, hp0_0.2, hp1_0.1, hp1_0.2, hd.2.1.1, hd.2.1.2, hd.2.2.1, hd.2.2.2]
  have hw0_eq : ∀ j : Fin 2, g ⟨0, Sum.inl (j, 0)⟩ = g ⟨0, Sum.inr j⟩ * witness2ProtoX (witness2Proto u) 0 := fun j => by
    dsimp [g]; rw [hgrad]; rfl
  refine ⟨fun j => ?_, fun j => (hb0_bd j).trans (by split_ifs <;> norm_num), fun j => ?_, fun j => ?_, fun j => ?_, ?_, ?_, ?_, fun j => ?_, fun j => ?_⟩
  · rw [hw0_eq j, abs_mul]; have h0 := hb0_bd j
    generalize witness2Proto u = p at h0 ⊢
    fin_cases p <;> dsimp [witness2ProtoX] at h0 ⊢ <;> norm_num at h0 ⊢ <;> nlinarith only [h0]
  · dsimp [g]; rw [hgrad]; change |witness2ProtoCEOutGrad θ (witness2Proto u) 0 * ((θ 0).W j 0 * witness2ProtoX (witness2Proto u) 0 + (θ 0).b j)| ≤ _
    rw [abs_mul]; have hz := witness2_cone_protoZ0 hb j
    generalize witness2Proto u = p; fin_cases p <;> dsimp
    · rw [hce.1.1, abs_neg, abs_of_nonneg hq0.1]; change _ * |witness2ProtoZ0 θ j 0| ≤ _; rw [abs_of_pos (witness2_cone_protoZ0_pos hb j 0)]; nlinarith only [hq0.1, hq0.2, hz.1.1, hz.1.2]
    · rw [hce.2.1.1, abs_neg, abs_of_nonneg hq1.1]; change _ * |witness2ProtoZ0 θ j 1| ≤ _; rw [abs_of_pos (witness2_cone_protoZ0_pos hb j 1)]; nlinarith only [hq1.1, hq1.2, hz.2.1.1, hz.2.1.2]
    · rw [hce.2.2.1, abs_of_nonneg hp0_0.1]; change _ * |witness2ProtoZ0 θ j 2| ≤ _; rw [abs_of_pos (witness2_cone_protoZ0_pos hb j 2), hz.2.2]; nlinarith only [hp0_0.1, hp0_0.2, hz.1.1, hz.1.2]
  · dsimp [g]; rw [hgrad]; change |witness2ProtoCEOutGrad θ (witness2Proto u) 1 * ((θ 0).W j 0 * witness2ProtoX (witness2Proto u) 0 + (θ 0).b j)| ≤ _
    rw [abs_mul]; have hz := witness2_cone_protoZ0 hb j
    generalize witness2Proto u = p; fin_cases p <;> dsimp
    · rw [hce.1.2.1, abs_of_nonneg (by linarith only [hp1_0.1])]; change _ * |witness2ProtoZ0 θ j 0| ≤ _; rw [abs_of_pos (witness2_cone_protoZ0_pos hb j 0)]; nlinarith only [hp1_0.1, hp1_0.2, hz.1.1, hz.1.2]
    · rw [hce.2.1.2.1, abs_of_nonneg hp1_1.1]; change _ * |witness2ProtoZ0 θ j 1| ≤ _; rw [abs_of_pos (witness2_cone_protoZ0_pos hb j 1)]; nlinarith only [hp1_1.1, hp1_1.2, hz.2.1.1, hz.2.1.2]
    · rw [hce.2.2.2.1, abs_of_nonneg (by linarith only [hp1_0.1])]; change _ * |witness2ProtoZ0 θ j 2| ≤ _; rw [abs_of_pos (witness2_cone_protoZ0_pos hb j 2), hz.2.2]; nlinarith only [hp1_0.1, hp1_0.2, hz.1.1, hz.1.2]
  · dsimp [g]; rw [hgrad]; change |witness2ProtoCEOutGrad θ (witness2Proto u) 2 * ((θ 0).W j 0 * witness2ProtoX (witness2Proto u) 0 + (θ 0).b j)| ≤ _
    rw [abs_mul]; have hz := witness2_cone_protoZ0 hb j
    generalize witness2Proto u = p; fin_cases p <;> dsimp
    · rw [hce.1.2.2, abs_of_nonneg hp2_0.1]; change _ * |witness2ProtoZ0 θ j 0| ≤ _; rw [abs_of_pos (witness2_cone_protoZ0_pos hb j 0)]; nlinarith only [hp2_0.1, hp2_0.2, hz.1.1, hz.1.2]
    · rw [hce.2.1.2.2, abs_of_nonneg hp2_1.1]; change _ * |witness2ProtoZ0 θ j 1| ≤ _; rw [abs_of_pos (witness2_cone_protoZ0_pos hb j 1)]; nlinarith only [hp2_1.1, hp2_1.2, hz.2.1.1, hz.2.1.2]
    · rw [hce.2.2.2.2, abs_neg, abs_of_nonneg hnq0.1]; change _ * |witness2ProtoZ0 θ j 2| ≤ _; rw [abs_of_pos (witness2_cone_protoZ0_pos hb j 2), hz.2.2]; nlinarith only [hnq0.1, hnq0.2, hz.1.1, hz.1.2]
  · dsimp [g]; rw [hgrad]; change |witness2ProtoCEOutGrad θ (witness2Proto u) 0| ≤ _
    generalize witness2Proto u = p; fin_cases p <;> dsimp
    · rw [hce.1.1, abs_neg, abs_of_nonneg hq0.1]; linarith only [hq0.2]
    · rw [hce.2.1.1, abs_neg, abs_of_nonneg hq1.1]; linarith only [hq1.2]
    · rw [hce.2.2.1, abs_of_nonneg hp0_0.1]; linarith only [hp0_0.2]
  · dsimp [g]; rw [hgrad]; change |witness2ProtoCEOutGrad θ (witness2Proto u) 1| ≤ _
    generalize witness2Proto u = p; fin_cases p <;> dsimp
    · rw [hce.1.2.1, abs_of_nonneg (by linarith only [hp1_0.1])]; linarith only [hp1_0.2]
    · rw [hce.2.1.2.1, abs_of_nonneg hp1_1.1]; linarith only [hp1_1.2]
    · rw [hce.2.2.2.1, abs_of_nonneg (by linarith only [hp1_0.1])]; linarith only [hp1_0.2]
  · dsimp [g]; rw [hgrad]; change |witness2ProtoCEOutGrad θ (witness2Proto u) 2| ≤ _
    generalize witness2Proto u = p; fin_cases p <;> dsimp
    · rw [hce.1.2.2, abs_of_nonneg hp2_0.1]; linarith only [hp2_0.2]
    · rw [hce.2.1.2.2, abs_of_nonneg hp2_1.1]; linarith only [hp2_1.2]
    · rw [hce.2.2.2.2, abs_neg, abs_of_nonneg hnq0.1]; linarith only [hnq0.2]
  · dsimp [g]; rw [hgrad]
    change |witness2ProtoCEOutGrad θ (witness2Proto u) 2 * ((θ 0).W j 0 * witness2ProtoX (witness2Proto u) 0 + (θ 0).b j) -
        witness2ProtoCEOutGrad θ (witness2Proto u) 0 * ((θ 0).W j 0 * witness2ProtoX (witness2Proto u) 0 + (θ 0).b j)| ≤ _
    rw [← sub_mul, abs_mul]; have hz := witness2_cone_protoZ0 hb j
    generalize witness2Proto u = p; fin_cases p <;> dsimp
    · rw [hce.1.1, hce.1.2.2, show witness2ProtoProb θ 2 0 - -witness2ProtoQ θ 0 =
        witness2ProtoProb θ 1 0 + 2 * witness2ProtoProb θ 2 0 by dsimp [witness2ProtoQ]; ring,
        abs_of_nonneg (by linarith only [hp1_0.1, hp2_0.1])]
      change _ * |witness2ProtoZ0 θ j 0| ≤ _; rw [abs_of_pos (witness2_cone_protoZ0_pos hb j 0)]; nlinarith only [hp1_0.2, hp2_0.2, hz.1.1, hz.1.2]
    · rw [hce.2.1.1, hce.2.1.2.2, show witness2ProtoProb θ 2 1 - -witness2ProtoQ θ 1 =
        witness2ProtoProb θ 1 1 + 2 * witness2ProtoProb θ 2 1 by dsimp [witness2ProtoQ]; ring,
        abs_of_nonneg (by linarith only [hp1_1.1, hp2_1.1])]
      change _ * |witness2ProtoZ0 θ j 1| ≤ _; rw [abs_of_pos (witness2_cone_protoZ0_pos hb j 1)]; nlinarith only [hp1_1.2, hp2_1.2, hz.2.1.1, hz.2.1.2]
    · rw [hce.2.2.1, hce.2.2.2.2, abs_of_nonpos (by linarith only [hnq0.1, hp0_0.1])]
      change _ * |witness2ProtoZ0 θ j 2| ≤ _; rw [abs_of_pos (witness2_cone_protoZ0_pos hb j 2), hz.2.2]
      nlinarith only [hnq0.2, hp0_0.2, hz.1.1, hz.1.2]
  · rw [hw0_eq j, show g ⟨0, Sum.inr j⟩ * witness2ProtoX (witness2Proto u) 0 * (1 / 2) + g ⟨0, Sum.inr j⟩ =
      g ⟨0, Sum.inr j⟩ * (witness2ProtoX (witness2Proto u) 0 * (1 / 2) + 1) by ring, abs_mul]; have h0 := hb0_bd j
    generalize witness2Proto u = p at h0 ⊢
    fin_cases p <;> dsimp [witness2ProtoX] at h0 ⊢ <;> norm_num at h0 ⊢ <;> nlinarith only [h0]

private lemma witness2_sampleCEGrad_cone_abs_le {θ : VanillaParams witness2Setting.model}
    (hb : Witness2ConeBox θ) (u : Fin 256) (r : Fin 26) :
    |inner ℝ (witness2ConeVec r) (vanillaEuclidSampleCEGrad witness2Setting u (vanillaParamsToEuclid θ))| ≤ 1 := by
  have hg := witness2_box_sampleGrad_coords_tight hb u
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  set k : Fin 13 := ⟨r.val / 2, by omega⟩
  have hcap_all : ∀ k' : Fin 13, 0 < witness2ConeGradCap k' := fun k' => by
    fin_cases k' <;> dsimp [witness2ConeGradCap] <;> norm_num
  have hcap_pos : 0 < witness2ConeGradCap k := hcap_all k
  dsimp [witness2ConeVec, vanillaEuclidSampleCEGrad]
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right, abs_mul, abs_div,
    abs_of_pos hcap_pos, show |if r.val % 2 = 0 then (1 : ℝ) else -1| = 1 by split_ifs <;> norm_num,
    mul_comm, mul_one_div, div_le_one hcap_pos, hθ_rt]
  have hstep_k : ∀ k' : Fin 13,
      |vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ) (witness2ConeIdx k')| ≤ witness2ConeGradCap k' := fun k' => by
    fin_cases k' <;> dsimp [witness2ConeIdx, witness2ConeGradCap] <;> norm_num <;>
      first | exact hg.1 0 | exact hg.1 1 | exact hg.2.1 0 | exact hg.2.1 1 | exact hg.2.2.1 0 |
        exact hg.2.2.1 1 | exact hg.2.2.2.1 0 | exact hg.2.2.2.1 1 | exact hg.2.2.2.2.1 0 |
        exact hg.2.2.2.2.1 1 | exact hg.2.2.2.2.2.1 | exact hg.2.2.2.2.2.2.1 | exact hg.2.2.2.2.2.2.2.1
  exact hstep_k k

lemma witness2_hcone_step_bd : ∀ (r : Fin 26) (θ : VanillaParams witness2Setting.model)
      (B : Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples),
      witness2Arch.InAllCorridors θ →
      |witness2ConeCoord r (vanillaCESGDStep witness2Setting B θ) - witness2ConeCoord r θ| ≤ witness2Setting.opt.η * 1 :=
  linear_cone_hcone_step_bd_of_eq witness2Arch witness2ConeCoord witness2ConeVec (fun _ _ => rfl)
    (by dsimp [witness2Setting, witness2Opt]; norm_num)
    fun r θ u hcorr => witness2_sampleCEGrad_cone_abs_le (witness2_cone_box_bounds (hcorr 0).2.2) u r

private lemma witness2_linearMarginGrad_coneIdx (θ : VanillaParams witness2Setting.model)
    (k : Fin 13) (c₁ c₂ : Fin 3) (x : ℝ) :
    witness2LinearMarginGrad θ c₁ c₂ x (witness2ConeIdx k) =
      if k.val = 0 then witness2ReadoutDiff θ c₁ c₂ 0 * x
      else if k.val = 1 then witness2ReadoutDiff θ c₁ c₂ 1 * x
      else if k.val = 2 then witness2ReadoutDiff θ c₁ c₂ 0
      else if k.val = 3 then witness2ReadoutDiff θ c₁ c₂ 1
      else if k.val = 4 then ((if (0 : Fin 3) = c₁ then (1 : ℝ) else 0) - (if (0 : Fin 3) = c₂ then 1 else 0)) * ((θ 0).W 0 0 * x + (θ 0).b 0)
      else if k.val = 5 then ((if (0 : Fin 3) = c₁ then (1 : ℝ) else 0) - (if (0 : Fin 3) = c₂ then 1 else 0)) * ((θ 0).W 1 0 * x + (θ 0).b 1)
      else if k.val = 6 then ((if (1 : Fin 3) = c₁ then (1 : ℝ) else 0) - (if (1 : Fin 3) = c₂ then 1 else 0)) * ((θ 0).W 0 0 * x + (θ 0).b 0)
      else if k.val = 7 then ((if (1 : Fin 3) = c₁ then (1 : ℝ) else 0) - (if (1 : Fin 3) = c₂ then 1 else 0)) * ((θ 0).W 1 0 * x + (θ 0).b 1)
      else if k.val = 8 then ((if (2 : Fin 3) = c₁ then (1 : ℝ) else 0) - (if (2 : Fin 3) = c₂ then 1 else 0)) * ((θ 0).W 0 0 * x + (θ 0).b 0)
      else if k.val = 9 then ((if (2 : Fin 3) = c₁ then (1 : ℝ) else 0) - (if (2 : Fin 3) = c₂ then 1 else 0)) * ((θ 0).W 1 0 * x + (θ 0).b 1)
      else if k.val = 10 then (if (0 : Fin 3) = c₁ then (1 : ℝ) else 0) - (if (0 : Fin 3) = c₂ then 1 else 0)
      else if k.val = 11 then (if (1 : Fin 3) = c₁ then (1 : ℝ) else 0) - (if (1 : Fin 3) = c₂ then 1 else 0)
      else (if (2 : Fin 3) = c₁ then (1 : ℝ) else 0) - (if (2 : Fin 3) = c₂ then 1 else 0) := by
  fin_cases k <;> rfl

private lemma witness2_cone_pool_drift_bound (r : Fin 26) (θ : VanillaParams witness2Setting.model)
    (hb : Witness2ConeBox θ) :
    -witness2ConeDrift r ≤
      -((256 : ℝ)⁻¹ * ∑ u : Fin 256,
        inner ℝ (witness2ConeVec r) (vanillaEuclidSampleCEGrad witness2Setting u (vanillaParamsToEuclid θ))) := by
  have hp := witness2_cone_p_bounds hb; dsimp only at hp
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  let w0 : Fin 2 → ℝ := fun j => (128 * ((witness2ProtoProb θ 1 0 * witness2ReadoutDiff θ 0 1 j +
      witness2ProtoProb θ 2 0 * witness2ReadoutDiff θ 0 2 j) * (1 / 2)) + 127 * ((witness2ProtoProb θ 1 1 *
      witness2ReadoutDiff θ 0 1 j + witness2ProtoProb θ 2 1 * witness2ReadoutDiff θ 0 2 j) * (3 / 4)) -
      (witness2ProtoProb θ 0 0 * witness2ReadoutDiff θ 0 2 j + witness2ProtoProb θ 1 0 * witness2ReadoutDiff θ 1 2 j) * (1 / 2)) / 256
  let b0 : Fin 2 → ℝ := fun j => (128 * (witness2ProtoProb θ 1 0 * witness2ReadoutDiff θ 0 1 j +
      witness2ProtoProb θ 2 0 * witness2ReadoutDiff θ 0 2 j) + 127 * (witness2ProtoProb θ 1 1 *
      witness2ReadoutDiff θ 0 1 j + witness2ProtoProb θ 2 1 * witness2ReadoutDiff θ 0 2 j) -
      (witness2ProtoProb θ 0 0 * witness2ReadoutDiff θ 0 2 j + witness2ProtoProb θ 1 0 * witness2ReadoutDiff θ 1 2 j)) / 256
  let w10 : Fin 2 → ℝ := fun j => (128 * ((witness2ProtoProb θ 1 0 + witness2ProtoProb θ 2 0) * ((θ 0).W j 0 * (1 / 2) + (θ 0).b j)) +
      127 * ((witness2ProtoProb θ 1 1 + witness2ProtoProb θ 2 1) * ((θ 0).W j 0 * (3 / 4) + (θ 0).b j)) -
      witness2ProtoProb θ 0 0 * ((θ 0).W j 0 * (1 / 2) + (θ 0).b j)) / 256
  let w11 : Fin 2 → ℝ := fun j => (-128 * (witness2ProtoProb θ 1 0 * ((θ 0).W j 0 * (1 / 2) + (θ 0).b j)) -
      127 * (witness2ProtoProb θ 1 1 * ((θ 0).W j 0 * (3 / 4) + (θ 0).b j)) -
      witness2ProtoProb θ 1 0 * ((θ 0).W j 0 * (1 / 2) + (θ 0).b j)) / 256
  let w12 : Fin 2 → ℝ := fun j => (-128 * (witness2ProtoProb θ 2 0 * ((θ 0).W j 0 * (1 / 2) + (θ 0).b j)) -
      127 * (witness2ProtoProb θ 2 1 * ((θ 0).W j 0 * (3 / 4) + (θ 0).b j)) +
      (witness2ProtoProb θ 0 0 + witness2ProtoProb θ 1 0) * ((θ 0).W j 0 * (1 / 2) + (θ 0).b j)) / 256
  let b10 : ℝ := (128 * (witness2ProtoProb θ 1 0 + witness2ProtoProb θ 2 0) + 127 * (witness2ProtoProb θ 1 1 + witness2ProtoProb θ 2 1) -
      witness2ProtoProb θ 0 0) / 256
  let b11 : ℝ := (-128 * witness2ProtoProb θ 1 0 - 127 * witness2ProtoProb θ 1 1 - witness2ProtoProb θ 1 0) / 256
  let b12 : ℝ := (-128 * witness2ProtoProb θ 2 0 - 127 * witness2ProtoProb θ 2 1 + (witness2ProtoProb θ 0 0 + witness2ProtoProb θ 1 0)) / 256
  have hW0_pool : ∀ j : Fin 2, (2627 / 25000 : ℝ) ≤ w0 j ∧ w0 j ≤ 250235 / 1000000 := fun j => by
    have hd := witness2_cone_readoutDiff hb j; dsimp only [w0]
    constructor <;> nlinarith only [hp.1.1, hp.1.2, hp.2.1.1, hp.2.1.2, hp.2.2.1.1, hp.2.2.1.2,
      hp.2.2.2.2.2.2.1.1, hp.2.2.2.2.2.2.1.2, hp.2.2.2.2.2.2.2.1.1, hp.2.2.2.2.2.2.2.1.2,
      hd.1.1, hd.1.2, hd.2.1.1, hd.2.1.2, hd.2.2.1, hd.2.2.2]
  have hb0_pool : ∀ j : Fin 2, (2121 / 12500 : ℝ) ≤ b0 j ∧ b0 j ≤ 8047 / 20000 := fun j => by
    have hd := witness2_cone_readoutDiff hb j; dsimp only [b0]
    constructor <;> nlinarith only [hp.1.1, hp.1.2, hp.2.1.1, hp.2.1.2, hp.2.2.1.1, hp.2.2.1.2,
      hp.2.2.2.2.2.2.1.1, hp.2.2.2.2.2.2.1.2, hp.2.2.2.2.2.2.2.1.1, hp.2.2.2.2.2.2.2.1.2,
      hd.1.1, hd.1.2, hd.2.1.1, hd.2.1.2, hd.2.2.1, hd.2.2.2]
  have hW10_pool : ∀ j : Fin 2, (1421 / 12500 : ℝ) ≤ w10 j ∧ w10 j ≤ 13 / 50 := fun j => by
    have hz := witness2_cone_protoZ0 hb j; dsimp [witness2ProtoZ0, witness2ProtoX] at hz
    have hq0' := hp.2.2.2.1; have hq1' := hp.2.2.2.2.2.2.2.2.1
    dsimp [witness2ProtoQ] at hq0' hq1'; dsimp only [w10]
    constructor <;> nlinarith only [hp.1.1, hp.1.2, hq0'.1, hq0'.2, hq1'.1, hq1'.2, hz.1.1, hz.1.2, hz.2.1.1, hz.2.1.2]
  have hW11_pool : ∀ j : Fin 2, (-9599 / 50000 : ℝ) ≤ w11 j ∧ w11 j ≤ -3507 / 50000 := fun j => by
    have hz := witness2_cone_protoZ0 hb j; dsimp [witness2ProtoZ0, witness2ProtoX] at hz; dsimp only [w11]
    constructor <;> nlinarith only [hp.2.1.1, hp.2.1.2, hp.2.2.2.2.2.2.1.1, hp.2.2.2.2.2.2.1.2, hz.1.1, hz.1.2, hz.2.1.1, hz.2.1.2]
  have hW12_pool : ∀ j : Fin 2, (-1203 / 12500 : ℝ) ≤ w12 j ∧ w12 j ≤ -1539 / 50000 := fun j => by
    have hz := witness2_cone_protoZ0 hb j; dsimp [witness2ProtoZ0, witness2ProtoX] at hz
    have hnq' := hp.2.2.2.2.1; dsimp [witness2ProtoNoisyQ] at hnq'; dsimp only [w12]
    constructor <;> nlinarith only [hp.2.2.1.1, hp.2.2.1.2, hnq'.1, hnq'.2, hp.2.2.2.2.2.2.2.1.1, hp.2.2.2.2.2.2.2.1.2,
      hz.1.1, hz.1.2, hz.2.1.1, hz.2.1.2]
  have hb10_pool : (7239 / 25000 : ℝ) ≤ b10 ∧ b10 ≤ 44861 / 100000 := by
    have hq0' := hp.2.2.2.1; have hq1' := hp.2.2.2.2.2.2.2.2.1; dsimp [witness2ProtoQ] at hq0' hq1'; dsimp only [b10]
    exact ⟨by linarith only [hp.1.2, hq0'.1, hq1'.1], by linarith only [hp.1.1, hq0'.2, hq1'.2]⟩
  have hb11_pool : (-83 / 250 : ℝ) ≤ b11 ∧ b11 ≤ -557 / 3125 := by
    dsimp only [b11]
    exact ⟨by linarith only [hp.2.1.2, hp.2.2.2.2.2.2.1.2], by linarith only [hp.2.1.1, hp.2.2.2.2.2.2.1.1]⟩
  have hb12_pool : (-8251 / 50000 : ℝ) ≤ b12 ∧ b12 ≤ -3967 / 50000 := by
    have hnq' := hp.2.2.2.2.1; dsimp [witness2ProtoNoisyQ] at hnq'; dsimp only [b12]
    exact ⟨by linarith only [hp.2.2.1.2, hnq'.1, hp.2.2.2.2.2.2.2.1.2], by linarith only [hp.2.2.1.1, hnq'.2, hp.2.2.2.2.2.2.2.1.1]⟩
  let Lk : Fin 13 → VanillaParamSpace witness2Setting.model →ₗ[ℝ] ℝ := fun k' =>
    { toFun := fun v => v (witness2ConeIdx k'), map_add' := fun _ _ => rfl, map_smul' := fun _ _ => rfl }
  have hcoord_pool : ∀ k' : Fin 13,
      -((256 : ℝ)⁻¹ * ∑ u : Fin 256, Lk k' (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ))) =
        if k'.val = 0 then w0 0 else if k'.val = 1 then w0 1 else if k'.val = 2 then b0 0
        else if k'.val = 3 then b0 1 else if k'.val = 4 then w10 0 else if k'.val = 5 then w10 1
        else if k'.val = 6 then w11 0 else if k'.val = 7 then w11 1 else if k'.val = 8 then w12 0
        else if k'.val = 9 then w12 1 else if k'.val = 10 then b10 else if k'.val = 11 then b11 else b12 := fun k' => by
    rw [witness2_pool_linear_eq hb (Lk k')]
    have hLk_m : ∀ c₁ c₂ x, Lk k' (witness2LinearMarginGrad θ c₁ c₂ x) =
        witness2LinearMarginGrad θ c₁ c₂ x (witness2ConeIdx k') := fun _ _ _ => rfl
    simp_rw [hLk_m, witness2_linearMarginGrad_coneIdx]
    fin_cases k' <;> dsimp only [w0, b0, w10, w11, w12, b10, b11, b12] <;> norm_num <;> ring
  have hinner_eq : -((256 : ℝ)⁻¹ * ∑ u : Fin 256,
        inner ℝ (witness2ConeVec r) (vanillaEuclidSampleCEGrad witness2Setting u (vanillaParamsToEuclid θ))) =
      ((if r.val % 2 = 0 then (1 : ℝ) else -1) / witness2ConeGradCap ⟨r.val / 2, by omega⟩) *
        -((256 : ℝ)⁻¹ * ∑ u : Fin 256,
          Lk ⟨r.val / 2, by omega⟩ (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ))) := by
    have hLk_coe : ∀ k' v, Lk k' v = v (witness2ConeIdx k') := fun _ _ => rfl
    dsimp [witness2ConeVec, vanillaEuclidSampleCEGrad]
    simp_rw [hθ_rt, hLk_coe, real_inner_smul_left, real_inner_comm _ (EuclideanSpace.single _ _),
      witness_inner_single_right, ← Finset.mul_sum]; ring
  rw [hinner_eq, hcoord_pool ⟨r.val / 2, by omega⟩]
  clear hp hθ_rt hinner_eq hcoord_pool Lk
  fin_cases r <;> dsimp [witness2ConeDrift, witness2ConeGradCap] <;> norm_num <;>
    [linarith only [(hW0_pool 0).1]; linarith only [(hW0_pool 0).2]; linarith only [(hW0_pool 1).1]; linarith only [(hW0_pool 1).2];
     linarith only [(hb0_pool 0).1]; linarith only [(hb0_pool 0).2]; linarith only [(hb0_pool 1).1]; linarith only [(hb0_pool 1).2];
     linarith only [(hW10_pool 0).1]; linarith only [(hW10_pool 0).2]; linarith only [(hW10_pool 1).1]; linarith only [(hW10_pool 1).2];
     linarith only [(hW11_pool 0).1]; linarith only [(hW11_pool 0).2]; linarith only [(hW11_pool 1).1]; linarith only [(hW11_pool 1).2];
     linarith only [(hW12_pool 0).1]; linarith only [(hW12_pool 0).2]; linarith only [(hW12_pool 1).1]; linarith only [(hW12_pool 1).2];
     linarith only [hb10_pool.1]; linarith only [hb10_pool.2]; linarith only [hb11_pool.1]; linarith only [hb11_pool.2];
     linarith only [hb12_pool.1]; linarith only [hb12_pool.2]]

lemma witness2_hcone_affine_lb : ∀ (r : Fin 26) (θ : VanillaParams witness2Setting.model),
      witness2Arch.InAllCorridors θ →
      ∃ (X : Fin witness2Setting.data.n_samples → ℝ) (c_curv : ℝ),
        (∀ u : Fin witness2Setting.data.n_samples, |X u| ≤ witness2Setting.opt.η * 1) ∧
        -(witness2Setting.opt.η * witness2ConeDrift r) ≤
          ((witness2Setting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin witness2Setting.data.n_samples, X u) - c_curv ∧
        ∀ B : Fin witness2Setting.opt.batchSize → Fin witness2Setting.data.n_samples,
          ((witness2Setting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin witness2Setting.opt.batchSize, X (B i)) - c_curv ≤
            witness2ConeCoord r (vanillaCESGDStep witness2Setting B θ) - witness2ConeCoord r θ :=
  linear_cone_hcone_affine_lb_of_eq witness2Arch witness2ConeCoord witness2ConeVec (fun _ _ => rfl)
    (by dsimp [witness2Setting, witness2Opt]; norm_num)
    (fun r θ u hcorr => witness2_sampleCEGrad_cone_abs_le (witness2_cone_box_bounds (hcorr 0).2.2) u r)
    fun r θ hcorr => witness2_cone_pool_drift_bound r θ (witness2_cone_box_bounds (hcorr 0).2.2)

lemma witness2_hcone_init : ∀ r : Fin 26, witness2ConeThresh r + witness2ConeDelta r ≤ witness2ConeCoord r witness2Theta0 := by
  intro r
  have heps : 0 ≤ witness2SeedEps ∧ witness2SeedEps ≤ 1 / 1000 := by dsimp [witness2SeedEps]; constructor <;> norm_num
  dsimp [witness2ConeCoord, witness2ConeVec, witness2ConeThresh]
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right]
  fin_cases r <;> dsimp [witness2ConeDelta, witness2ConeDrift, witness2ConeGradCap, witness2BoxBounds,
      witness2ConeIdx, vanillaParamsToEuclid, witness2Theta0] <;> norm_num <;> linarith [heps.1, heps.2]

lemma witness2_hcone_drift_budget_of_T_le {T : ℕ} (hT : T ≤ 58) (r : Fin 26) :
    (827 / 50000 : ℝ) + (T : ℝ) * (witness2Setting.opt.η * witness2ConeDrift r) ≤ witness2ConeDelta r := by
  have hT_real : (T : ℝ) ≤ 58 := by exact_mod_cast hT
  have hη : witness2Setting.opt.η = 1 / 200 := rfl
  rw [hη, witness2ConeDelta]
  have hd := witness2_hc_drift_nn r
  nlinarith

end
end
end Paper.CoherentFitting
