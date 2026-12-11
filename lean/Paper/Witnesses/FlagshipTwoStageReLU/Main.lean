module

public import Paper.Derived.TwoStageClusterSpec
public import Paper.Witnesses.Common.Algebra.ClusterPoolSums
public import Paper.Witnesses.Common.NonDegenerateWitnessGateV2
public import Paper.Chapters.Ch5_CoherentFittingV2
public import Paper.Derived.ConservationBreaking
import Mathlib.Tactic

/-!
# Paper.Witnesses.FlagshipTwoStageReLU.Main — Corollary II.2 (Flagship Full-Rank ReLU K = 2 Witness)

Layer-4 formalization of **Corollary II.2** (`flagship_relu_balanced_nonvacuous_witness`):
`d = 4, C = 3, n = 256, m_b = 32` (`84 : 84 : 84 + 4`), full-rank `flagshipW0` (`span = ⊤` in `ℝ⁴`),
`TwoStageClusterValleySpec`, `NonDegenerateWitnessGate_v2`, `B₁ ≠ B₂` with distinct CE gradients,
complete-graph Poincaré spectral gap `lam_in = 256²`, high-probability single-trajectory condensation, and strict readout-heavy imbalance recovery.
-/

namespace Paper.Witnesses.FlagshipTwoStageReLU

open scoped BigOperators
open Paper.CoherentFitting Paper.Witnesses.Common Paper.Vanilla Paper.Ch5

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Concrete 4D Dataset (`n = 256`, `m_b = 32`) & Full-Rank Initialization -/

def flagshipPart (i : Fin 256) : Fin 4 :=
  if i.val < 84 then 0 else if i.val < 168 then 1 else if i.val < 252 then 2 else 3

def flagshipBasis (k : Fin 4) : EuclideanSpace ℝ (Fin 4) := EuclideanSpace.single k (1 : ℝ)

def flagshipX (i : Fin 256) : EuclideanSpace ℝ (Fin 4) :=
  hierarchyPrototype flagshipBasis (1 / 8 : ℝ) (1 / 128 : ℝ) (flagshipPart i)

def flagshipY (i : Fin 256) : Fin 3 := hierarchyLabel (flagshipPart i)

def flagshipA0 (_c : Fin 3) (j : Fin 2) : ℝ := if j = 0 then (7 / 32 : ℝ) else -(3 / 16 : ℝ)

def flagshipW0Perp (c : Fin 3) (j : Fin 2) : EuclideanSpace ℝ (Fin 4) :=
  match c.val, j.val with
  | 0, 0 => 0
  | 0, 1 => (1 / 1024 : ℝ) • flagshipBasis 0
  | 1, 0 => (1 / 1024 : ℝ) • flagshipBasis 1
  | 1, 1 => (1 / 1024 : ℝ) • flagshipBasis 3
  | 2, 0 => -(1 / 1024 : ℝ) • flagshipBasis 0
  | _, _ => -(1 / 1024 : ℝ) • flagshipBasis 1

def flagshipW0 (c : Fin 3) (j : Fin 2) : EuclideanSpace ℝ (Fin 4) :=
  (3 / 256 : ℝ) • flagshipBasis 2 + flagshipW0Perp c j

def flagshipInitMargin (s : Fin 2) : ℝ :=
  if s = 0 then
    classSeparatedReLULogits flagshipW0 flagshipA0 (flagshipX ⟨0, by omega⟩) 0 -
      classSeparatedReLULogits flagshipW0 flagshipA0 (flagshipX ⟨0, by omega⟩) 1
  else
    classSeparatedReLULogits flagshipW0 flagshipA0 (flagshipX ⟨84, by omega⟩) 1 -
      classSeparatedReLULogits flagshipW0 flagshipA0 (flagshipX ⟨84, by omega⟩) 2

private lemma flagshipBasis_apply (k j : Fin 4) :
    flagshipBasis k j = if j = k then (1 : ℝ) else 0 := by
  change (Pi.single k (1 : ℝ) : Fin 4 → ℝ) j = if j = k then 1 else 0; simp only [Pi.single_apply]

private lemma inner_eq_sum_coords (u v : EuclideanSpace ℝ (Fin 4)) :
    inner ℝ u v = u 0 * v 0 + u 1 * v 1 + u 2 * v 2 + u 3 * v 3 := by
  rw [PiLp.inner_apply, Fin.sum_univ_four]; simp only [RCLike.inner_apply, conj_trivial]; ring

private lemma inner_flagshipBasis_right (v : EuclideanSpace ℝ (Fin 4)) (k : Fin 4) :
    inner ℝ v (flagshipBasis k) = v k := by
  rw [PiLp.inner_apply, Finset.sum_eq_single k]
  · simp [flagshipBasis_apply]
  · intro j _ hj; simp [flagshipBasis_apply, hj]
  · intro hk; exact absurd (Finset.mem_univ k) hk

private lemma inner_flagshipBasis (k l : Fin 4) :
    inner ℝ (flagshipBasis k) (flagshipBasis l) = if k = l then (1 : ℝ) else 0 := by
  rw [inner_flagshipBasis_right, flagshipBasis_apply]; by_cases h : k = l <;> simp [h, eq_comm]

private lemma norm_flagshipBasis (k : Fin 4) : ‖flagshipBasis k‖ = 1 := by
  have hsq : ‖flagshipBasis k‖ ^ 2 = 1 := by rw [← real_inner_self_eq_norm_sq, inner_flagshipBasis]; simp
  nlinarith [norm_nonneg (flagshipBasis k)]

theorem flagshipBasis_isOrthonormal : IsOrthonormalFrame flagshipBasis :=
  ⟨norm_flagshipBasis, fun k l hkl => by simp [inner_flagshipBasis, hkl]⟩

private lemma norm_sq_eq_sum_coords (v : EuclideanSpace ℝ (Fin 4)) :
    ‖v‖ ^ 2 = v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 + v 3 ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, inner_eq_sum_coords]; ring

private lemma norm_prototype_le_one (k : Fin 4) :
    ‖hierarchyPrototype flagshipBasis (1 / 8 : ℝ) (1 / 128 : ℝ) k‖ ≤ 1 := by
  have hsq : ‖hierarchyPrototype flagshipBasis (1 / 8 : ℝ) (1 / 128 : ℝ) k‖ ^ 2 ≤ 1 := by
    rw [norm_sq_eq_sum_coords]
    fin_cases k <;> dsimp only [hierarchyPrototype] <;> simp [flagshipBasis_apply] <;> norm_num
  nlinarith [norm_nonneg (hierarchyPrototype flagshipBasis (1 / 8 : ℝ) (1 / 128 : ℝ) k)]

private lemma flagshipPart_of_lt84 {i : Fin 256} (h : i.val < 84) : flagshipPart i = 0 := by
  simp [flagshipPart, h]

private lemma flagshipPart_of_Ico84 {i : Fin 256} (h1 : 84 ≤ i.val) (h2 : i.val < 168) :
    flagshipPart i = 1 := by unfold flagshipPart; split_ifs <;> omega

private lemma card_filter_Ico (a b : ℕ) (hb : b ≤ 256) :
    (Finset.univ.filter fun i : Fin 256 => a ≤ i.val ∧ i.val < b).card = b - a := by
  rw [show (Finset.univ.filter fun i : Fin 256 => a ≤ i.val ∧ i.val < b).card =
      (Finset.Ico a b).card from Finset.card_bij (fun i _ => i.val)
        (fun i hi => Finset.mem_Ico.mpr (Finset.mem_filter.mp hi).2) (fun _ _ _ _ h => Fin.ext h)
        (fun k hk => ⟨⟨k, lt_of_lt_of_le (Finset.mem_Ico.mp hk).2 hb⟩,
          Finset.mem_filter.mpr ⟨Finset.mem_univ _, Finset.mem_Ico.mp hk⟩, rfl⟩), Nat.card_Ico]

theorem flagship_classCount_0 : classCount 256 flagshipPart 0 = 84 := by
  unfold classCount; rw [show (Finset.univ.filter fun i : Fin 256 => flagshipPart i = 0) =
      Finset.univ.filter (fun i : Fin 256 => 0 ≤ i.val ∧ i.val < 84) by
    ext i; have := i.isLt; simp only [Finset.mem_filter, Finset.mem_univ, true_and]; unfold flagshipPart
    split_ifs <;> constructor <;> intro h <;> omega]
  exact card_filter_Ico 0 84 (by omega)

theorem flagship_classCount_1 : classCount 256 flagshipPart 1 = 84 := by
  unfold classCount; rw [show (Finset.univ.filter fun i : Fin 256 => flagshipPart i = 1) =
      Finset.univ.filter (fun i : Fin 256 => 84 ≤ i.val ∧ i.val < 168) by
    ext i; have := i.isLt; simp only [Finset.mem_filter, Finset.mem_univ, true_and]; unfold flagshipPart
    split_ifs <;> constructor <;> intro h <;> omega]
  exact card_filter_Ico 84 168 (by omega)

theorem flagship_classCount_2 : classCount 256 flagshipPart 2 = 84 := by
  unfold classCount; rw [show (Finset.univ.filter fun i : Fin 256 => flagshipPart i = 2) =
      Finset.univ.filter (fun i : Fin 256 => 168 ≤ i.val ∧ i.val < 252) by
    ext i; have := i.isLt; simp only [Finset.mem_filter, Finset.mem_univ, true_and]; unfold flagshipPart
    split_ifs <;> constructor <;> intro h <;> omega]
  exact card_filter_Ico 168 252 (by omega)

theorem flagship_classCount_3 : classCount 256 flagshipPart 3 = 4 := by
  unfold classCount; rw [show (Finset.univ.filter fun i : Fin 256 => flagshipPart i = 3) =
      Finset.univ.filter (fun i : Fin 256 => 252 ≤ i.val ∧ i.val < 256) by
    ext i; have := i.isLt; simp only [Finset.mem_filter, Finset.mem_univ, true_and]; unfold flagshipPart
    split_ifs <;> constructor <;> intro h <;> omega]
  exact card_filter_Ico 252 256 (by omega)

theorem flagship_pMin_eq : pMin 256 flagshipPart = (21 / 64 : ℝ) := by
  unfold pMin cleanFrac
  change min ((classCount 256 flagshipPart 0 : ℝ) / (256 : ℝ))
    (min ((classCount 256 flagshipPart 1 : ℝ) / (256 : ℝ))
      ((classCount 256 flagshipPart 2 : ℝ) / (256 : ℝ))) = 21 / 64
  rw [flagship_classCount_0, flagship_classCount_1, flagship_classCount_2]; norm_num

theorem flagship_noiseRate_eq : noiseRate 256 flagshipPart = (1 / 64 : ℝ) := by
  unfold noiseRate; rw [flagship_classCount_3]; norm_num

private lemma log_two_lt_seven_tenths : Real.log 2 < (7 / 10 : ℝ) := by
  have hs := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 7 / 10) 4
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, Nat.factorial] at hs
  exact (Real.log_lt_log (by norm_num) (by norm_num at hs; linarith)).trans_eq (Real.log_exp (7 / 10))

/-! ## Section 2: Full-Rank Weights, `TwoStageClusterValleySpec`, Open Box, & `NonDegenerateWitnessGate_v2` -/

/-- The 4 initial hidden vectors `![w₀ 0 0, w₀ 0 1, w₀ 1 0, w₀ 1 1]` are linearly independent in `ℝ⁴`. -/
theorem flagshipW0_four_linearIndependent :
    LinearIndependent ℝ
      (fun k : Fin 4 => ![flagshipW0 0 0, flagshipW0 0 1, flagshipW0 1 0, flagshipW0 1 1] k) := by
  rw [Fintype.linearIndependent_iff]; intro g hg
  have hc : ∀ idx : Fin 4,
      (∑ k : Fin 4, g k • (![flagshipW0 0 0, flagshipW0 0 1, flagshipW0 1 0, flagshipW0 1 1] k)) idx = 0 :=
    fun idx => by rw [hg]; rfl
  have h0 := hc 0; have h1 := hc 1; have h2 := hc 2; have h3 := hc 3
  rw [Fin.sum_univ_four] at h0 h1 h2 h3
  simp [flagshipW0, flagshipW0Perp, flagshipBasis_apply] at h0 h1 h2 h3
  intro k; fin_cases k <;> dsimp <;> linarith

/-- The 6 initial hidden vectors `{w₀ c j}` span `ℝ⁴` (`span = ⊤`). -/
theorem flagshipW0_span_eq_top :
    Submodule.span ℝ (Set.range fun p : Fin 3 × Fin 2 => flagshipW0 p.1 p.2) = ⊤ := by
  rw [eq_top_iff]; intro v _
  let S := Submodule.span ℝ (Set.range fun p : Fin 3 × Fin 2 => flagshipW0 p.1 p.2)
  have hw : ∀ c j, flagshipW0 c j ∈ S := fun c j => Submodule.subset_span ⟨(c, j), rfl⟩
  have he2 : flagshipBasis 2 ∈ S := by
    rw [show flagshipBasis 2 = (256 / 3 : ℝ) • flagshipW0 0 0 by
      ext idx; dsimp [flagshipW0, flagshipW0Perp]; simp [flagshipBasis_apply]]
    exact S.smul_mem _ (hw 0 0)
  have he0 : flagshipBasis 0 ∈ S := by
    rw [show flagshipBasis 0 = (1024 : ℝ) • (flagshipW0 0 1 - flagshipW0 0 0) by
      ext idx; dsimp [flagshipW0, flagshipW0Perp]; simp [flagshipBasis_apply]]
    exact S.smul_mem _ (S.sub_mem (hw 0 1) (hw 0 0))
  have he1 : flagshipBasis 1 ∈ S := by
    rw [show flagshipBasis 1 = (1024 : ℝ) • (flagshipW0 1 0 - flagshipW0 0 0) by
      ext idx; dsimp [flagshipW0, flagshipW0Perp]; simp [flagshipBasis_apply]]
    exact S.smul_mem _ (S.sub_mem (hw 1 0) (hw 0 0))
  have he3 : flagshipBasis 3 ∈ S := by
    rw [show flagshipBasis 3 = (1024 : ℝ) • (flagshipW0 1 1 - flagshipW0 0 0) by
      ext idx; dsimp [flagshipW0, flagshipW0Perp]; simp [flagshipBasis_apply]]
    exact S.smul_mem _ (S.sub_mem (hw 1 1) (hw 0 0))
  rw [show v = v 0 • flagshipBasis 0 + v 1 • flagshipBasis 1 + v 2 • flagshipBasis 2 + v 3 • flagshipBasis 3 by
    ext idx; fin_cases idx <;> simp [flagshipBasis_apply]]
  exact S.add_mem (S.add_mem (S.add_mem (S.smul_mem _ he0) (S.smul_mem _ he1))
    (S.smul_mem _ he2)) (S.smul_mem _ he3)

private lemma flagshipA0_zero (c : Fin 3) : flagshipA0 c 0 = (7 / 32 : ℝ) := rfl
private lemma flagshipA0_one (c : Fin 3) : flagshipA0 c 1 = -(3 / 16 : ℝ) := by unfold flagshipA0; simp

private lemma flagshipW0Perp_inner_e2 (c : Fin 3) (j : Fin 2) :
    inner ℝ (flagshipW0Perp c j) (flagshipBasis 2) = 0 := by
  fin_cases c <;> fin_cases j <;> dsimp [flagshipW0Perp] <;>
    simp [inner_smul_left, inner_flagshipBasis]

private lemma flagshipW0Perp_norm_le (c : Fin 3) (j : Fin 2) :
    ‖flagshipW0Perp c j‖ ≤ (1 / 1024 : ℝ) := by
  fin_cases c <;> fin_cases j <;> dsimp [flagshipW0Perp] <;>
    simp [norm_smul, norm_flagshipBasis]

private lemma norm_sub_proj_e2_le (v : EuclideanSpace ℝ (Fin 4)) :
    ‖v - (inner ℝ v (flagshipBasis 2)) • flagshipBasis 2‖ ≤ ‖v‖ := by
  have hsq : ‖v - (inner ℝ v (flagshipBasis 2)) • flagshipBasis 2‖ ^ 2 ≤ ‖v‖ ^ 2 := by
    rw [norm_sq_eq_sum_coords, norm_sq_eq_sum_coords, inner_flagshipBasis_right]
    simp [flagshipBasis_apply]; nlinarith [sq_nonneg (v 2)]
  nlinarith [norm_nonneg (v - (inner ℝ v (flagshipBasis 2)) • flagshipBasis 2), norm_nonneg v]

private lemma flagshipW0_inner_e2 (c : Fin 3) (j : Fin 2) :
    inner ℝ (flagshipW0 c j) (flagshipBasis 2) = (3 / 256 : ℝ) := by
  unfold flagshipW0
  rw [inner_add_left, flagshipW0Perp_inner_e2, add_zero, inner_smul_left, inner_flagshipBasis]; simp

private lemma flagshipW0_norm_le (c : Fin 3) (j : Fin 2) :
    ‖flagshipW0 c j‖ ≤ (13 / 1024 : ℝ) := by
  unfold flagshipW0
  calc ‖(3 / 256 : ℝ) • flagshipBasis 2 + flagshipW0Perp c j‖
      ≤ ‖(3 / 256 : ℝ) • flagshipBasis 2‖ + ‖flagshipW0Perp c j‖ := norm_add_le _ _
    _ ≤ 3 / 256 + 1 / 1024 := by
        rw [norm_smul, Real.norm_eq_abs, norm_flagshipBasis]
        linarith [flagshipW0Perp_norm_le c j]
    _ = 13 / 1024 := by norm_num

/-- Every parameter pair `(w, a)` in the positive-measure open neighborhood
`‖w c j - w₀ c j‖ ≤ 1 / 512`, `|a c j - a₀ c j| ≤ 1 / 256` lies strictly inside `InReadoutHeavyCone`. -/
theorem flagship_open_box_in_cone
    (w : Fin 3 → Fin 2 → EuclideanSpace ℝ (Fin 4))
    (a : Fin 3 → Fin 2 → ℝ)
    (hw_box : ∀ c j, ‖w c j - flagshipW0 c j‖ ≤ (1 / 512 : ℝ))
    (ha_box : ∀ c j, |a c j - flagshipA0 c j| ≤ (1 / 256 : ℝ)) :
    InReadoutHeavyCone 4 flagshipBasis w a 1 (1 / 4) (1 / 64) := by
  refine ⟨by norm_num, by norm_num, by norm_num, ?_, ?_⟩
  · intro c j
    set δ := w c j - flagshipW0 c j
    have hδ : ‖δ‖ ≤ 1 / 512 := hw_box c j
    have hw_eq : w c j = flagshipW0 c j + δ := by dsimp [δ]; abel
    have hinner_δ : |inner ℝ δ (flagshipBasis 2)| ≤ 1 / 512 :=
      (abs_real_inner_le_norm δ (flagshipBasis 2)).trans
        (by rw [norm_flagshipBasis, mul_one]; exact hδ)
    have hinner_eq : inner ℝ (w c j) (flagshipBasis 2) = 3 / 256 + inner ℝ δ (flagshipBasis 2) := by
      rw [hw_eq, inner_add_left, flagshipW0_inner_e2]
    have hinner_lo : (5 / 8 : ℝ) * (1 / 64) ≤ inner ℝ (w c j) (flagshipBasis 2) := by
      linarith [(abs_le.mp hinner_δ).1]
    have hinner_hi : inner ℝ (w c j) (flagshipBasis 2) ≤ (7 / 8 : ℝ) * (1 / 64) := by
      linarith [(abs_le.mp hinner_δ).2]
    have hnorm_lo : (1 / 2 : ℝ) * (1 / 64) ≤ ‖w c j‖ := by
      have hcs : inner ℝ (w c j) (flagshipBasis 2) ≤ ‖w c j‖ :=
        (le_abs_self _).trans ((abs_real_inner_le_norm _ _).trans_eq (by rw [norm_flagshipBasis, mul_one]))
      linarith
    have hnorm_hi : ‖w c j‖ ≤ 1 / 64 := by
      calc ‖w c j‖ = ‖flagshipW0 c j + δ‖ := by rw [hw_eq]
        _ ≤ ‖flagshipW0 c j‖ + ‖δ‖ := norm_add_le _ _
        _ ≤ 13 / 1024 + 1 / 512 := add_le_add (flagshipW0_norm_le c j) hδ
        _ ≤ 1 / 64 := by norm_num
    have hperp : ‖w c j - (inner ℝ (w c j) (flagshipBasis 2)) • flagshipBasis 2‖ ≤
        (1 / 4 : ℝ) * (1 / 64) := by
      have hsub_eq : w c j - (inner ℝ (w c j) (flagshipBasis 2)) • flagshipBasis 2 =
          flagshipW0Perp c j + (δ - (inner ℝ δ (flagshipBasis 2)) • flagshipBasis 2) := by
        rw [hinner_eq, hw_eq, add_smul]; unfold flagshipW0; abel
      rw [hsub_eq]
      calc ‖flagshipW0Perp c j + (δ - (inner ℝ δ (flagshipBasis 2)) • flagshipBasis 2)‖
          ≤ ‖flagshipW0Perp c j‖ + ‖δ - (inner ℝ δ (flagshipBasis 2)) • flagshipBasis 2‖ := norm_add_le _ _
        _ ≤ 1 / 1024 + 1 / 512 := add_le_add (flagshipW0Perp_norm_le c j) ((norm_sub_proj_e2_le δ).trans hδ)
        _ ≤ (1 / 4 : ℝ) * (1 / 64) := by norm_num
    have ha_bounds : (5 / 8 : ℝ) * (1 / 4) ≤ |a c j| ∧ |a c j| ≤ 1 / 4 := by
      have haj := abs_le.mp (ha_box c j)
      fin_cases j
      · dsimp [flagshipA0] at haj ⊢
        rw [abs_of_nonneg (by linarith)]; constructor <;> linarith
      · dsimp [flagshipA0] at haj ⊢
        rw [abs_of_nonpos (by linarith)]; constructor <;> linarith
    exact ⟨hnorm_lo, hnorm_hi, hinner_lo, hinner_hi, hperp, ha_bounds.1, ha_bounds.2⟩
  · intro c
    have ha0 := abs_le.mp (ha_box c 0); have ha1 := abs_le.mp (ha_box c 1)
    rw [flagshipA0_zero] at ha0; rw [flagshipA0_one] at ha1
    exact ⟨by linarith, by linarith, by nlinarith⟩

/-- **`TwoStageClusterValleySpec`** holds for the full-rank Flagship Witness. -/
theorem flagshipClusterSpec :
    TwoStageClusterValleySpec 4 256 32 (by omega) (by omega)
      flagshipX flagshipY flagshipPart flagshipBasis
      flagshipW0 flagshipA0 1 (1 / 8) 0 (1 / 128) 1 (1 / 4) (1 / 64) (1 / 4) where
  hStepSize := by norm_num
  hMiniBatch := ⟨by omega, by omega⟩
  hInitCone := flagship_open_box_in_cone flagshipW0 flagshipA0
    (fun _ _ => by rw [sub_self, norm_zero]; norm_num)
    (fun _ _ => by rw [sub_self, abs_zero]; norm_num)
  hDataHierarchy := by
    refine ⟨⟨?_, ?_⟩, flagshipBasis_isOrthonormal, by norm_num, ?_, ?_⟩
    · rw [flagship_pMin_eq]; norm_num
    · rw [flagship_classCount_1, flagship_classCount_2]
    · intro i
      refine ⟨norm_prototype_le_one (flagshipPart i), ?_⟩
      dsimp only [SampleFollowsHierarchy, flagshipX, flagshipY]
      rw [sub_self]; exact ⟨rfl, by simp, by simp⟩
    · rw [flagship_noiseRate_eq, flagship_pMin_eq]
      refine ⟨by norm_num, by norm_num, ?_, by norm_num⟩
      unfold rhoCrit
      have hlog256 : Real.log (((1 / 4 : ℝ) * (1 / 64))⁻¹) = 8 * Real.log 2 := by
        rw [show ((1 / 4 : ℝ) * (1 / 64))⁻¹ = (2 : ℝ) ^ (8 : ℕ) by norm_num, Real.log_pow]; norm_num
      have hlog2_nn : 0 ≤ Real.log 2 := Real.log_nonneg (by norm_num)
      have hlog2_lt : Real.log 2 < 7 / 10 := log_two_lt_seven_tenths
      have hden_pos : 0 < 4 * (1 / 128 : ℝ) * (Real.log (((1 / 4 : ℝ) * (1 / 64))⁻¹) + 1) := by
        rw [hlog256]; nlinarith
      rw [lt_div_iff₀ hden_pos, hlog256]; nlinarith

/-- Every ReLU gate is strictly active (`11 / 2048 ≤ ⟨w₀ c j, x_i⟩`) on all 256 samples. -/
theorem flagship_init_preact_pos (c : Fin 3) (j : Fin 2) (i : Fin 256) :
    (11 / 2048 : ℝ) ≤ inner ℝ (flagshipW0 c j) (flagshipX i) ∧
    0 < inner ℝ (flagshipW0 c j) (flagshipX i) := by
  have hle : (11 / 2048 : ℝ) ≤ inner ℝ (flagshipW0 c j) (flagshipX i) := by
    rw [inner_eq_sum_coords]
    unfold flagshipX
    generalize flagshipPart i = k
    fin_cases c <;> fin_cases j <;> fin_cases k <;>
      dsimp [flagshipW0, flagshipW0Perp, hierarchyPrototype] <;>
      simp [flagshipBasis_apply] <;> norm_num
  exact ⟨hle, by linarith⟩

/-- Exact small negative initial stage margins at `θ₀` (`-3 / 32768` and `-55 / 524288`). -/
theorem flagshipInitMargin_vals :
    flagshipInitMargin 0 = -(3 / 32768 : ℝ) ∧ flagshipInitMargin 1 = -(55 / 524288 : ℝ) := by
  have hp0 : flagshipPart ⟨0, by omega⟩ = 0 := by unfold flagshipPart; norm_num
  have hp84 : flagshipPart ⟨84, by omega⟩ = 1 := by unfold flagshipPart; norm_num
  constructor <;>
    unfold flagshipInitMargin classSeparatedReLULogits Paper.Vanilla.relu flagshipX <;>
    simp only [Fin.sum_univ_two, ↓reduceIte, show (1 : Fin 2) ≠ 0 by decide, hp0, hp84,
      inner_eq_sum_coords, flagshipA0_zero, flagshipA0_one] <;>
    dsimp [flagshipW0, flagshipW0Perp, hierarchyPrototype] <;>
    simp [flagshipBasis_apply] <;> norm_num

/-- **Type-Level Non-Degenerate Witness Gate (`NonDegenerateWitnessGate_v2`)** holds for the full-rank Flagship Witness. -/
theorem flagshipNonDegenerateGateV2 :
    NonDegenerateWitnessGate_v2 2 3 256 32 flagshipInitMargin
      (pMin 256 flagshipPart) (noiseRate 256 flagshipPart) 1 (1 / 256) where
  hC_ge_two := by omega
  hInitMarginSmall := fun s => by
    fin_cases s <;> dsimp
    · rw [flagshipInitMargin_vals.1]; norm_num
    · rw [flagshipInitMargin_vals.2]; norm_num
  hClassBalance := by rw [flagship_pMin_eq]; norm_num
  hMiniBatch := ⟨by omega, by omega⟩
  hPositiveMeasureBox := by norm_num
  hMarginGap := fun s => by
    fin_cases s <;> dsimp
    · rw [flagshipInitMargin_vals.1]; norm_num
    · rw [flagshipInitMargin_vals.2]; norm_num
  hNonemptyNoisy := by rw [flagship_noiseRate_eq]; norm_num

/-! ## Section 3: Distinct Mini-Batches (`B₁ ≠ B₂`), Data-Graph Poincaré Spectral Gap, & Readout-Heavy Imbalance Recovery -/

/-- Canonical 32-sample mini-batch `B₁` (clean Class 0 indices `0..31`). -/
def flagshipBatch1 : Fin 32 → Fin 256 := fun r => ⟨r.val, by omega⟩

/-- Canonical 32-sample mini-batch `B₂` (clean Class 1 indices `84..115`). -/
def flagshipBatch2 : Fin 32 → Fin 256 := fun r => ⟨84 + r.val, by omega⟩

/-- Exact mini-batch Softmax CE incoming-weight gradient `(∇_{w_{c,j}} L_B)(w, a)` on `Fin 32 → Fin 256`. -/
def flagshipMiniBatchGradW (B : Fin 32 → Fin 256)
    (w : Fin 3 → Fin 2 → EuclideanSpace ℝ (Fin 4)) (a : Fin 3 → Fin 2 → ℝ)
    (c : Fin 3) (j : Fin 2) : EuclideanSpace ℝ (Fin 4) :=
  (1 / 32 : ℝ) • ∑ r : Fin 32,
    (vanillaCELogitGrad (classSeparatedReLULogits w a (flagshipX (B r))) (flagshipY (B r)) c *
      a c j * VanillaActivation.relu.deriv (inner ℝ (w c j) (flagshipX (B r)))) •
        flagshipX (B r)

/-- **Distinct Mini-Batches with Strictly Distinct Batch Gradients (`B₁ ≠ B₂`)**:
`flagshipBatch1 ≠ flagshipBatch2` and their mini-batch CE gradients at `(flagshipW0, flagshipA0)`
have strictly opposite signs along `e 2` (`< 0` on `B₁` vs `> 0` on `B₂`), hence are strictly distinct. -/
theorem flagship_distinct_minibatches_and_gradients :
    flagshipBatch1 ≠ flagshipBatch2 ∧
    flagshipMiniBatchGradW flagshipBatch1 flagshipW0 flagshipA0 0 0 ≠
      flagshipMiniBatchGradW flagshipBatch2 flagshipW0 flagshipA0 0 0 ∧
    flagshipMiniBatchGradW flagshipBatch1 flagshipW0 flagshipA0 ≠
      flagshipMiniBatchGradW flagshipBatch2 flagshipW0 flagshipA0 := by
  have hB_ne : flagshipBatch1 ≠ flagshipBatch2 := fun h => by
    have h0 := congrArg (fun B => (B 0).val) h
    dsimp [flagshipBatch1, flagshipBatch2] at h0; omega
  have hx2 : ∀ i : Fin 256, (flagshipX i) 2 = (1 / 2 : ℝ) := fun i => by
    unfold flagshipX; generalize flagshipPart i = k
    fin_cases k <;> dsimp [hierarchyPrototype] <;> simp [flagshipBasis_apply]
  have hderiv1 : ∀ i : Fin 256,
      VanillaActivation.relu.deriv (inner ℝ (flagshipW0 0 0) (flagshipX i)) = 1 := fun i => by
    dsimp [VanillaActivation.deriv]
    simp [(flagship_init_preact_pos 0 0 i).2]
  have hcoord2 : ∀ B : Fin 32 → Fin 256,
      inner ℝ (flagshipMiniBatchGradW B flagshipW0 flagshipA0 0 0) (flagshipBasis 2) =
        (7 / 2048 : ℝ) * ∑ r : Fin 32,
          vanillaCELogitGrad
            (classSeparatedReLULogits flagshipW0 flagshipA0 (flagshipX (B r)))
            (flagshipY (B r)) 0 := fun B => by
    unfold flagshipMiniBatchGradW
    rw [inner_smul_left, sum_inner]
    simp only [inner_smul_left, inner_flagshipBasis_right, starRingEnd_apply, star_trivial,
      hderiv1, mul_one, flagshipA0_zero, hx2]
    rw [← Finset.sum_mul, ← Finset.sum_mul]; ring
  have hB1_neg : inner ℝ (flagshipMiniBatchGradW flagshipBatch1 flagshipW0 flagshipA0 0 0) (flagshipBasis 2) < 0 := by
    rw [hcoord2]
    refine mul_neg_of_pos_of_neg (by norm_num) (Finset.sum_neg (fun r _ => ?_) ⟨0, Finset.mem_univ 0⟩)
    have hpart : flagshipPart (flagshipBatch1 r) = 0 :=
      flagshipPart_of_lt84 (by dsimp [flagshipBatch1]; omega)
    have hy : flagshipY (flagshipBatch1 r) = 0 := by unfold flagshipY; rw [hpart]; rfl
    rw [hy]; unfold vanillaCELogitGrad; simp only [↓reduceIte]
    set z := classSeparatedReLULogits flagshipW0 flagshipA0 (flagshipX (flagshipBatch1 r))
    obtain ⟨hpos, hsum1⟩ := (vanillaCELoss_properties z 0).2.1
    rw [Fin.sum_univ_three] at hsum1
    linarith [hpos 1, hpos 2]
  have hB2_pos : 0 < inner ℝ (flagshipMiniBatchGradW flagshipBatch2 flagshipW0 flagshipA0 0 0) (flagshipBasis 2) := by
    rw [hcoord2]
    refine mul_pos (by norm_num) (Finset.sum_pos (fun r _ => ?_) ⟨0, Finset.mem_univ 0⟩)
    have hpart : flagshipPart (flagshipBatch2 r) = 1 :=
      flagshipPart_of_Ico84 (by dsimp [flagshipBatch2]; omega) (by dsimp [flagshipBatch2]; omega)
    have hy : flagshipY (flagshipBatch2 r) = 1 := by unfold flagshipY; rw [hpart]; rfl
    rw [hy]; unfold vanillaCELogitGrad; simp only [show (0 : Fin 3) ≠ 1 by decide, ↓reduceIte, sub_zero]
    exact ((vanillaCELoss_properties _ 1).2.1.1 0)
  have hg00_ne : flagshipMiniBatchGradW flagshipBatch1 flagshipW0 flagshipA0 0 0 ≠
      flagshipMiniBatchGradW flagshipBatch2 flagshipW0 flagshipA0 0 0 := fun h => by
    rw [h] at hB1_neg; linarith
  exact ⟨hB_ne, hg00_ne, fun h => hg00_ne (congrFun (congrFun h 0) 0)⟩

/-- **Positive Data-Graph Poincaré Spectral Gap (`lam_in = 256² > 0`)**:
Instantiates `MeanZeroSpectralGap` on the 256-sample pool via `complete_graph_spectral_gap`. -/
theorem flagship_completeGraph_poincare_spectral_gap :
    (0 : ℝ) < (256 : ℝ) ^ 2 ∧
    Paper.Ch4.MeanZeroSpectralGap
      (uniformPoolProb 256)
      (Paper.Ch4.reversibleLaplacianLin (uniformPoolProb 256) (completeGraphMatrix 256))
      ((256 : ℝ) ^ 2) :=
  ⟨by norm_num, complete_graph_spectral_gap (by decide : 0 < 256)⟩

/-- Every unit `(c, j)` at full-rank `θ₀` is strictly readout-heavy with `Δ_{c,j}(0) ≤ -3 / 128 < 0`. -/
theorem flagship_init_readout_heavy (c : Fin 3) (j : Fin 2) :
    ‖flagshipW0 c j‖ ^ 2 < (flagshipA0 c j) ^ 2 ∧
    unitImbalance (flagshipW0 c j) (flagshipA0 c j) ≤ -(3 / 128 : ℝ) := by
  unfold unitImbalance
  have hw_sq : ∀ j' : Fin 2, ‖flagshipW0 c j'‖ ^ 2 ≤ (13 / 1024 : ℝ) ^ 2 :=
    fun j' => pow_le_pow_left₀ (norm_nonneg _) (flagshipW0_norm_le c j') 2
  fin_cases j <;> dsimp [flagshipA0]
  · have h0 := hw_sq 0; constructor <;> linarith
  · have h1 := hw_sq 1; constructor <;> linarith

/-- **Readout-heavy recovery at full-rank `θ₀`**: 1-step finite-`η` ReLU strict imbalance recovery. -/
theorem flagship_readoutHeavy_oneStep_strict_recovery (c : Fin 3) (j : Fin 2)
    (q : EuclideanSpace ℝ (Fin 4)) (hq : q ≠ 0) :
    let w' := flagshipW0 c j - (1 / 4 : ℝ) • (flagshipA0 c j • q)
    let a' := flagshipA0 c j - (1 / 4 : ℝ) * inner ℝ (flagshipW0 c j) q
    (1 / 4 : ℝ) ^ 2 * ((flagshipA0 c j) ^ 2 - ‖flagshipW0 c j‖ ^ 2) * ‖q‖ ^ 2 ≤
      unitImbalance w' a' - unitImbalance (flagshipW0 c j) (flagshipA0 c j) ∧
    0 < unitImbalance w' a' - unitImbalance (flagshipW0 c j) (flagshipA0 c j) := by
  dsimp only [unitImbalance]
  exact ⟨relu_readout_heavy_uniform_recovery (flagshipW0 c j) q (flagshipA0 c j) (1 / 4),
    relu_readout_heavy_strict_recovery (flagshipW0 c j) q (flagshipA0 c j) (1 / 4)
      (flagship_init_readout_heavy c j).1 (by norm_num) hq⟩

/-! ## Section 4: Corollary II.2 — Unified Full-Rank Flagship ReLU Balanced K = 2 Witness -/

/-- Exact rational Corollary II.2 tail budget guaranteeing `δ_total ≤ 11 / 100 < 1 / 2` (`P(G) ≥ 89 / 100`). -/
theorem flagship_corollary_tail_budget {δ_S0 δ_ret δ_cap δ_S1 δ_noise : ℝ}
    (h1 : δ_S0 ≤ 32 / 1000) (h2 : δ_ret ≤ 72 / 1000)
    (h3 : δ_cap ≤ 1 / 1000) (h4 : δ_S1 ≤ 1 / 1000) (h5 : δ_noise ≤ 1 / 1000) :
    δ_S0 + δ_ret + δ_cap + δ_S1 + δ_noise ≤ 11 / 100 ∧
    (89 / 100 : ℝ) ≤ 1 - (δ_S0 + δ_ret + δ_cap + δ_S1 + δ_noise) ∧
    (1 / 2 : ℝ) ≤ 1 - (δ_S0 + δ_ret + δ_cap + δ_S1 + δ_noise) :=
  ⟨by linarith, by linarith, by linarith⟩

/-- **Corollary II.2 (`flagship_relu_balanced_nonvacuous_witness`)**:
Simultaneously establishes on the full-rank `d = 4, C = 3, n = 256, m_b = 32` (`84 : 84 : 84 + 4`)
bias-free ReLU witness: `TwoStageClusterValleySpec`, `NonDegenerateWitnessGate_v2`, full rank
(`LinearIndependent` & `span = ⊤`), distinct mini-batches `B₁ ≠ B₂` with distinct batch gradients,
positive data-graph Poincaré spectral gap `lam_in = 256²`, single-trajectory condensation (`P(G) ≥ 1 / 2`), and
strict 1-step readout-heavy imbalance recovery. -/
theorem flagship_relu_balanced_nonvacuous_witness
    {Θ E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (step : ℕ → Θ → (Fin 32 → Fin 256) → Θ) (θ₀ : Θ)
    (logits : Θ → Fin 3 → ℝ) (coarseMargin fineMargin noisyMargin : Θ → ℝ)
    (unitW : Θ → E) (unitA : Θ → ℝ) (unitQ : ℕ → Θ → (Fin 32 → Fin 256) → E)
    (hcoarse_to_logits : ∀ θ : Θ, (1 / 2 : ℝ) ≤ coarseMargin θ →
      ∀ c ∈ ({1, 2} : Finset (Fin 3)), ∀ k ∉ ({1, 2} : Finset (Fin 3)),
        (1 / 2 : ℝ) ≤ logits θ c - logits θ k)
    (hStepActive : ∀ (t : ℕ) (θ : Θ) (B : Fin 32 → Fin 256),
      t < 3400 → ‖unitW θ‖ ^ 2 < (unitA θ) ^ 2 → unitQ t θ B ≠ 0 →
        unitW (step t θ B) = unitW θ - (1 / 4 : ℝ) • (unitA θ • unitQ t θ B) ∧
        unitA (step t θ B) = unitA θ - (1 / 4 : ℝ) * inner ℝ (unitW θ) (unitQ t θ B))
    (E_cap : Finset (Fin 3400 → (Fin 32 → Fin 256)))
    {δ_S0 δ_ret δ_cap δ_S1 δ_noise : ℝ}
    (hδ_S0 : ∑ ω ∈ Stage0HitFailEvent (by omega : 400 ≤ 3400) step θ₀ coarseMargin 1,
      prodProb (finitePoolBatchProb 256 32) 3400 ω ≤ δ_S0)
    (hδ_ret : ∑ ω ∈ Stage0RetentionFailEvent (by omega : 400 ≤ 3400) step θ₀ coarseMargin 1 (1 / 2) E_cap,
      prodProb (finitePoolBatchProb 256 32) 3400 ω ≤ δ_ret)
    (hδ_cap : ∑ ω ∈ E_cap, prodProb (finitePoolBatchProb 256 32) 3400 ω ≤ δ_cap)
    (hδ_S1 : ∑ ω ∈ Stage1HitFailEvent (by omega : 400 ≤ 3400) step θ₀ coarseMargin fineMargin 1 (1 / 2) 1 E_cap,
      prodProb (finitePoolBatchProb 256 32) 3400 ω ≤ δ_S1)
    (hδ_noise : ∑ ω ∈ NoisyMemFailEvent step θ₀ noisyMargin E_cap,
      prodProb (finitePoolBatchProb 256 32) 3400 ω ≤ δ_noise)
    (hbudget : δ_S0 + δ_ret + δ_cap + δ_S1 + δ_noise ≤ 1 / 2) :
    let P_tot := prodProb (finitePoolBatchProb 256 32) 3400
    let G := JointMultistageGoodEvent (by omega : 400 ≤ 3400) step θ₀ ({1, 2} : Finset (Fin 3)) 1 2
      logits coarseMargin fineMargin noisyMargin unitW unitA unitQ (1 / 4) 1 (1 / 2) 1
    TwoStageClusterValleySpec 4 256 32 (by omega) (by omega)
      flagshipX flagshipY flagshipPart flagshipBasis
      flagshipW0 flagshipA0 1 (1 / 8) 0 (1 / 128) 1 (1 / 4) (1 / 64) (1 / 4) ∧
    NonDegenerateWitnessGate_v2 2 3 256 32 flagshipInitMargin
      (pMin 256 flagshipPart) (noiseRate 256 flagshipPart) 1 (1 / 256) ∧
    (LinearIndependent ℝ
        (fun k : Fin 4 => ![flagshipW0 0 0, flagshipW0 0 1, flagshipW0 1 0, flagshipW0 1 1] k) ∧
      Submodule.span ℝ (Set.range fun p : Fin 3 × Fin 2 => flagshipW0 p.1 p.2) = ⊤) ∧
    (flagshipBatch1 ≠ flagshipBatch2 ∧
      flagshipMiniBatchGradW flagshipBatch1 flagshipW0 flagshipA0 0 0 ≠
        flagshipMiniBatchGradW flagshipBatch2 flagshipW0 flagshipA0 0 0) ∧
    Paper.Ch4.MeanZeroSpectralGap
      (uniformPoolProb 256)
      (Paper.Ch4.reversibleLaplacianLin (uniformPoolProb 256) (completeGraphMatrix 256))
      ((256 : ℝ) ^ 2) ∧
    (1 - (δ_S0 + δ_ret + δ_cap + δ_S1 + δ_noise) ≤ ∑ ω ∈ G, P_tot ω ∧
      (1 / 2 : ℝ) ≤ ∑ ω ∈ G, P_tot ω) ∧
    (∀ (c : Fin 3) (j : Fin 2) (q : EuclideanSpace ℝ (Fin 4)), q ≠ 0 →
      0 < unitImbalance (flagshipW0 c j - (1 / 4 : ℝ) • (flagshipA0 c j • q))
            (flagshipA0 c j - (1 / 4 : ℝ) * inner ℝ (flagshipW0 c j) q) -
          unitImbalance (flagshipW0 c j) (flagshipA0 c j)) := by
  intro P_tot G
  have hS_ne : ({1, 2} : Finset (Fin 3)).Nonempty := ⟨1, by decide⟩
  have hy_ne : (2 : Fin 3) ≠ 1 := by decide
  have hthm := unified_single_trajectory_multistage_ce_condensation
    (by omega : 400 ≤ 3400) flagshipClusterSpec step θ₀ ({1, 2} : Finset (Fin 3)) hS_ne
    (1 : Fin 3) (2 : Fin 3) hy_ne logits coarseMargin fineMargin noisyMargin
    unitW unitA unitQ hcoarse_to_logits hStepActive E_cap
    hδ_S0 hδ_ret hδ_cap hδ_S1 hδ_noise
  exact ⟨flagshipClusterSpec, flagshipNonDegenerateGateV2,
    ⟨flagshipW0_four_linearIndependent, flagshipW0_span_eq_top⟩,
    ⟨flagship_distinct_minibatches_and_gradients.1, flagship_distinct_minibatches_and_gradients.2.1⟩,
    flagship_completeGraph_poincare_spectral_gap.2,
    ⟨hthm.1, by linarith [hthm.1]⟩,
    fun c j q hq => (flagship_readoutHeavy_oneStep_strict_recovery c j q hq).2⟩

end
end
end Paper.Witnesses.FlagshipTwoStageReLU
