module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.Witness2.SetupAndBall
public import Paper.Witnesses.Witness2.MarginAndGrad
public import Paper.Witnesses.Witness2.LayoutAndComm1
public import Paper.Witnesses.Witness2.Comm2
public import Paper.Witnesses.Witness2.JacobianLip
public import Paper.Witnesses.Witness2.TaylorAndCoarse
import Mathlib.Tactic

/-!
# Paper.Witnesses.Witness2.InstanceData — Witness 2 Architecture, A2, A1 & A3

Instantiates the pure static `VanillaStageArchitecture` (`witness2Arch`, 46 fields) and the first
three layers of the minimized acyclic assumption DAG `A2 → A1 → A3` (`witness2A2`, `witness2A1`,
`witness2A3`) for the 3-class mixed/noisy-label witness.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators
open Classical

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Concrete `VanillaStageArchitecture witness2Setting 1` (`K = 1`, `k_copy = 2`, `.relu`,
non-uniform CC allocation `a_of = (1/2 + 10⁻¹⁴, 1/2 - 10⁻¹⁴)` with `Δτ_2 = 2·10⁻²⁸ > 0`, and
mixed/noisy labels `Y = ![0, 0, 0, 2]`). -/
def witness2Arch : VanillaStageArchitecture witness2Setting 1 where
  U := fun s => if s = 0 then witness2U0 else ⊤
  h_nested s := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    simp only [Fin.castSucc_zero, ↓reduceIte]
    split_ifs <;> [exact le_rfl; exact le_top]
  p_blk := 1
  hp_blk := by norm_num
  k_copy := 2
  hk_copy := by decide
  d_feat := 1
  θ_ref := witness2Theta0
  R_horizon := 1 / 2000
  hR_horizon_pos := by norm_num
  δ_tube := fun _ => 1 / 10
  hδ_tube0_pos := by norm_num
  hδ_tube_nn _ := by norm_num
  hδ_tube_mono _ := le_rfl
  ε_split := fun _ => 1 / 1000000
  hε_split_pos _ := by norm_num
  γ₀ := 4 + 1 / 10 ^ 10
  hγ₀_pos := by norm_num
  γ_mem := 0
  rLocLayers := {0}
  h0_mem_rLocLayers := Finset.mem_singleton_self 0
  unitIdx := ⟨fun j => ⟨j.val, j.isLt⟩, fun _ _ h => Fin.ext (Fin.mk.inj h)⟩
  b_coh := EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  hb_coh_pos := by
    rw [witness_single_norm, abs_one]
    exact zero_lt_one
  layout := witness2Layout
  hlayout_ℓ0 _ := rfl
  hlayout_U_sym s v hv r j₁ j₂ := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    simp only [Fin.castSucc_zero, ↓reduceIte] at hv
    ext c
    fin_cases c
    fin_cases j₁ <;> fin_cases j₂
    · rfl
    · exact hv.1
    · exact hv.1.symm
    · rfl
  R_x := 5
  hR_x_nn := by norm_num
  hX_bd u := by
    have hnorm : ‖vanillaDatasetInputEuclid witness2Setting u‖ = |witness2X u 0| := by
      have hsq : ‖vanillaDatasetInputEuclid witness2Setting u‖ ^ 2 = (witness2X u 0) ^ 2 := by
        rw [witnessEuclid_norm_sq]
        change ∑ i : Fin 1, (vanillaDatasetInputEuclid witness2Setting u).ofLp i ^ 2 = (witness2X u 0) ^ 2
        rw [Fin.sum_univ_one]
        rfl
      have h2 := congrArg Real.sqrt hsq
      rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq_eq_abs] at h2
      exact h2
    rw [hnorm]
    fin_cases u <;> dsimp [witness2X] <;> norm_num
  w_bar := fun _ => EuclideanSpace.single (0 : Fin 1) (1 : ℝ)
  u_coarse := fun _ => EuclideanSpace.single (0 : Fin 3) (1 : ℝ)
  v₀ := fun _ => EuclideanSpace.single (0 : Fin 3) (1 / 2000 : ℝ)
  Δv := fun _ => EuclideanSpace.single (1 : Fin 3) (1 : ℝ)
  horth_split _ := by
    rw [witness_inner_single_right, witness_single_coord_apply]
    norm_num
  r_split := fun _ => 1
  hr_split_nn _ := by norm_num
  splitPair := fun _ => (0, 1)
  hsplitPair_sym s v hv c := by
    have hs : s = 0 := Subsingleton.elim s 0
    subst hs
    simp only [Fin.castSucc_zero, ↓reduceIte] at hv
    fin_cases c
    exact hv.1
  hδ_tube_split _ := by norm_num
  cleanPool := fun _ => {0, 1, 2}
  posClass := fun _ => 0
  negClass := fun _ => 1
  noisyPool := {3}
  noisyPosClass := 2
  noisyNegClass := 0

/-- Concrete Standing Assumption (A2) for Witness 2 (`7` fields): distinct mini-batches
(`0` vs `3`) and positive per-block holonomy scale `E₀ = 16·10²²`. -/
def witness2A2 :
    StandingAssumption2_DistinctMiniBatch witness2Setting witness2Arch where
  E₀ := fun _ _ => 16 * (10 : ℝ) ^ 22
  hE₀_pos _ _ := by positivity
  ActiveHolonomyPair := fun _ B₁ B₂ => B₁ 0 = 0 ∧ B₂ 0 = 3
  b₁ := fun _ _ => 0
  b₂ := fun _ _ => 3
  hb_distinct _ h := by
    have h0 := congrFun h 0
    exact absurd h0 (by decide)
  hb_active _ := ⟨rfl, rfl⟩

/-- Concrete Standing Assumption (A1) for Witness 2 (`15` fields, `0 < η = 1/(4·10⁹) < η_cat = 1`). -/
def witness2A1 :
    StandingAssumption1_StepSize witness2Setting witness2Arch witness2A2 where
  η_cat := 1
  hη_pos := by dsimp [witness2Setting, witness2Opt]; norm_num
  hη_lt_cat := by dsimp [witness2Setting, witness2Opt]; norm_num
  InSubEoSRegion := fun _ θ =>
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 10 ^ 18
  lam_w := fun _ => 1
  hlam_w_pos _ := by norm_num
  hcat_subEoS _ := by norm_num
  D_max := fun _ => 3 * witness2Setting.opt.η
  hhol_dom s := by
    have hEmin : witness2A2.E_min s = 16 * (10 : ℝ) ^ 22 := by
      dsimp [StandingAssumption2_DistinctMiniBatch.E_min]
      exact le_antisymm
        (Finset.inf'_le (witness2A2.E₀ s) (Finset.mem_univ ⟨0, witness2Arch.hp_blk⟩))
        (Finset.le_inf' _ _ fun _ _ => by dsimp [witness2A2]; exact le_rfl)
    rw [hEmin]
    dsimp [witness2Arch, witness2Setting, witness2Opt]
    norm_num
  C_ov := 0
  hC_ov_nn := le_rfl
  hsubEoS_disp s θ B hsub := by
    have hg_bd := (witness2_ball_bounds θ (hsub.trans (by norm_num))).hgnorm B
    rw [mul_comm]
    exact mul_le_mul_of_nonneg_right hg_bd (by dsimp [witness2Setting, witness2Opt]; norm_num)
  hsubEoS_seg_lip s θ B₁ B₂ hsub := by
    let θ' := euclidToVanillaParams
      (vanillaParamsToEuclid θ -
        witness2Setting.opt.η •
          vanillaEuclidMiniBatchCEGrad witness2Setting B₂ (vanillaParamsToEuclid θ))
    have hθ'_eq : vanillaParamsToEuclid θ' =
        vanillaParamsToEuclid θ -
          witness2Setting.opt.η •
            vanillaEuclidMiniBatchCEGrad witness2Setting B₂ (vanillaParamsToEuclid θ) := by
      ext ⟨i, idx⟩; cases idx <;> rfl
    have hθ'_step : θ' = vanillaCESGDStep witness2Setting B₂ θ := by ext i; rfl
    have hball' : ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid witness2Theta0‖ ≤ 1 / 1000 := by
      rw [hθ'_step]
      exact witness2_step_stays_in_larger_ball θ B₂ (hsub.trans (by norm_num))
    have hlip := witness2_grad_diff_lip θ θ' B₁ (hsub.trans (by norm_num)) hball'
    rw [hθ'_eq] at hlip
    have hcoef : (10000 : ℝ) ≤ 2 / witness2Setting.opt.η := by
      dsimp [witness2Setting, witness2Opt]; norm_num
    calc ‖vanillaEuclidMiniBatchCEGrad witness2Setting B₁
            (vanillaParamsToEuclid θ -
              witness2Setting.opt.η •
                vanillaEuclidMiniBatchCEGrad witness2Setting B₂ (vanillaParamsToEuclid θ)) -
            vanillaEuclidMiniBatchCEGrad witness2Setting B₁ (vanillaParamsToEuclid θ)‖
        ≤ 10000 *
            ‖(vanillaParamsToEuclid θ -
                witness2Setting.opt.η •
                  vanillaEuclidMiniBatchCEGrad witness2Setting B₂ (vanillaParamsToEuclid θ)) -
              vanillaParamsToEuclid θ‖ := hlip
      _ = 10000 * ‖witness2Setting.opt.η •
            vanillaEuclidMiniBatchCEGrad witness2Setting B₂ (vanillaParamsToEuclid θ)‖ := by
          congr 1
          rw [sub_sub_cancel_left, norm_neg]
      _ ≤ (2 / witness2Setting.opt.η) *
            ‖witness2Setting.opt.η •
              vanillaEuclidMiniBatchCEGrad witness2Setting B₂ (vanillaParamsToEuclid θ)‖ :=
          mul_le_mul_of_nonneg_right hcoef (norm_nonneg _)
  hsubEoS_dyn_eos s θ r hsub := by
    change Fin 1 at r
    have hs : s = 0 := Subsingleton.elim s 0
    have hr : r = 0 := Subsingleton.elim r 0
    subst hs hr
    have hτ := vanillaCCAlloc_tension_le witness2Setting witness2Layout 0 θ 0 (by
      intro h0
      have h1 : (vanillaStageBlockOutSum witness2Setting witness2Layout 0 θ 0) 0 =
          (θ 1).W 0 0 + (θ 1).W 0 1 := by
        dsimp [vanillaStageBlockOutSum, vanillaLayerOutCol, witness2Layout]
        rw [Fin.sum_univ_two]; rfl
      have hcoord := abs_le.mp (witness2Param_coord_abs_le hsub ⟨1, Sum.inl (0, 0)⟩)
      have hcoord1 := abs_le.mp (witness2Param_coord_abs_le hsub ⟨1, Sum.inl (0, 1)⟩)
      change -(1 / 10 ^ 18) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 18 at hcoord
      change -(1 / 10 ^ 18) ≤ (θ 1).W 0 1 - 1 ∧ (θ 1).W 0 1 - 1 ≤ 1 / 10 ^ 18 at hcoord1
      have hpos : (1 : ℝ) ≤ (vanillaStageBlockOutSum witness2Setting witness2Layout 0 θ 0) 0 := by
        rw [h1]; linarith
      rw [h0] at hpos; have : (1 : ℝ) ≤ 0 := by simpa using hpos
      linarith)
    have hnum_le :
        (∑ j : Fin 2,
          ‖vanillaLayerOutCol witness2Setting.model (witness2Layout.ℓ 0).succ
              (witness2Layout.copyIdx 0 0 j) θ‖ ^ 2) /
          ‖vanillaStageBlockOutSum witness2Setting witness2Layout 0 θ 0‖ ^ 2 ≤ 1 := by
      have hden_pos : 0 < ‖vanillaStageBlockOutSum witness2Setting witness2Layout 0 θ 0‖ ^ 2 := by
        refine sq_pos_iff.mpr (norm_ne_zero_iff.mpr fun h0 => ?_)
        have h1 : (vanillaStageBlockOutSum witness2Setting witness2Layout 0 θ 0) 0 =
            (θ 1).W 0 0 + (θ 1).W 0 1 := by
          dsimp [vanillaStageBlockOutSum, vanillaLayerOutCol, witness2Layout]
          rw [Fin.sum_univ_two]; rfl
        have hcoord := abs_le.mp (witness2Param_coord_abs_le hsub ⟨1, Sum.inl (0, 0)⟩)
        have hcoord1 := abs_le.mp (witness2Param_coord_abs_le hsub ⟨1, Sum.inl (0, 1)⟩)
        change -(1 / 10 ^ 18) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 18 at hcoord
        change -(1 / 10 ^ 18) ≤ (θ 1).W 0 1 - 1 ∧ (θ 1).W 0 1 - 1 ≤ 1 / 10 ^ 18 at hcoord1
        have h0_ge : 1 ≤ (vanillaStageBlockOutSum witness2Setting witness2Layout 0 θ 0) 0 := by
          rw [h1]; linarith
        rw [h0] at h0_ge
        change (1 : ℝ) ≤ 0 at h0_ge
        linarith
      rw [div_le_one hden_pos]
      rw [Fin.sum_univ_two, witnessEuclid_norm_sq, witnessEuclid_norm_sq, witnessEuclid_norm_sq]
      change ((∑ i : Fin 3, (vanillaLayerOutCol witness2Setting.model (witness2Layout.ℓ 0).succ
              (witness2Layout.copyIdx 0 0 0) θ).ofLp i ^ 2) +
            (∑ i : Fin 3, (vanillaLayerOutCol witness2Setting.model (witness2Layout.ℓ 0).succ
              (witness2Layout.copyIdx 0 0 1) θ).ofLp i ^ 2)) ≤
          ∑ i : Fin 3, (vanillaStageBlockOutSum witness2Setting witness2Layout 0 θ 0).ofLp i ^ 2
      rw [Fin.sum_univ_three, Fin.sum_univ_three, Fin.sum_univ_three]
      dsimp only [vanillaStageBlockOutSum]
      erw [Fin.sum_univ_two, PiLp.add_apply, PiLp.add_apply, PiLp.add_apply]
      have hcoord00 := abs_le.mp (witness2Param_coord_abs_le hsub ⟨1, Sum.inl (0, 0)⟩)
      have hcoord01 := abs_le.mp (witness2Param_coord_abs_le hsub ⟨1, Sum.inl (0, 1)⟩)
      have hcoord10 := abs_le.mp (witness2Param_coord_abs_le hsub ⟨1, Sum.inl (1, 0)⟩)
      have hcoord11 := abs_le.mp (witness2Param_coord_abs_le hsub ⟨1, Sum.inl (1, 1)⟩)
      have hcoord20 := abs_le.mp (witness2Param_coord_abs_le hsub ⟨1, Sum.inl (2, 0)⟩)
      have hcoord21 := abs_le.mp (witness2Param_coord_abs_le hsub ⟨1, Sum.inl (2, 1)⟩)
      change -(1 / 10 ^ 18) ≤ (θ 1).W 0 0 - 1 ∧ (θ 1).W 0 0 - 1 ≤ 1 / 10 ^ 18 at hcoord00
      change -(1 / 10 ^ 18) ≤ (θ 1).W 0 1 - 1 ∧ (θ 1).W 0 1 - 1 ≤ 1 / 10 ^ 18 at hcoord01
      change -(1 / 10 ^ 18) ≤ (θ 1).W 1 0 - 1 / 20 ∧ (θ 1).W 1 0 - 1 / 20 ≤ 1 / 10 ^ 18 at hcoord10
      change -(1 / 10 ^ 18) ≤ (θ 1).W 1 1 - (-(1 / 20)) ∧ (θ 1).W 1 1 - (-(1 / 20)) ≤ 1 / 10 ^ 18 at hcoord11
      change -(1 / 10 ^ 18) ≤ (θ 1).W 2 0 - (129 / 125 + 1 / (6 * 10 ^ 13)) ∧
        (θ 1).W 2 0 - (129 / 125 + 1 / (6 * 10 ^ 13)) ≤ 1 / 10 ^ 18 at hcoord20
      change -(1 / 10 ^ 18) ≤ (θ 1).W 2 1 - 129 / 125 ∧ (θ 1).W 2 1 - 129 / 125 ≤ 1 / 10 ^ 18 at hcoord21
      change ((θ 1).W 0 0 ^ 2 + (θ 1).W 1 0 ^ 2 + (θ 1).W 2 0 ^ 2) +
          ((θ 1).W 0 1 ^ 2 + (θ 1).W 1 1 ^ 2 + (θ 1).W 2 1 ^ 2) ≤
        ((θ 1).W 0 0 + (θ 1).W 0 1) ^ 2 + ((θ 1).W 1 0 + (θ 1).W 1 1) ^ 2 +
          ((θ 1).W 2 0 + (θ 1).W 2 1) ^ 2
      have h0 : 0 ≤ (θ 1).W 0 0 * (θ 1).W 0 1 := by nlinarith [hcoord00.1, hcoord01.1]
      have h1 : -(1 / 100 : ℝ) ≤ (θ 1).W 1 0 * (θ 1).W 1 1 := by
        nlinarith [hcoord10.1, hcoord10.2, hcoord11.1, hcoord11.2]
      have h2 : 0 ≤ (θ 1).W 2 0 * (θ 1).W 2 1 := by nlinarith [hcoord20.1, hcoord21.1]
      nlinarith [h0, h1, h2]
    have hτ1 : Paper.Ch1.cancellationTension (vanillaCCAlloc witness2Setting witness2Layout 0 θ 0) ≤ 1 :=
      hτ.trans hnum_le
    dsimp [witness2Setting, witness2Opt, witness2Arch]
    linarith
  hsubEoS_taylor s θ r hsub := by
    change Fin 1 at r
    have hs : s = 0 := Subsingleton.elim s 0
    have hr : r = 0 := Subsingleton.elim r 0
    subst hs hr
    have hsqrt : Real.sqrt (16 * (10 : ℝ) ^ 22) = 4 * (10 : ℝ) ^ 11 := by
      have hsq : (4 * (10 : ℝ) ^ 11) ^ 2 = 16 * (10 : ℝ) ^ 22 := by ring
      rw [← hsq, Real.sqrt_sq (by positivity)]
    refine ⟨EuclideanSpace.single (0 : Fin 1) (-4 * (10 : ℝ) ^ 11), ?_, ?_⟩
    · dsimp only [witness2A2]
      rw [witness_single_norm, show (-4 * (10 : ℝ) ^ 11) = -(4 * (10 : ℝ) ^ 11) by ring,
        abs_neg, abs_of_pos (by positivity), hsqrt]
    · intro B₁ B₂ hact
      have hproof := (witness2_subEoS_taylor_proof θ B₁ B₂ hsub hact).1
      dsimp only at hproof
      have hsum : ∑ i : Fin 2, vanillaCCAlloc witness2Setting witness2Layout 0 θ 0 i = 1 :=
        vanillaCCAlloc_sum_eq_one witness2Setting (by omega) witness2Layout 0 θ 0
      have herr_eq : ∀ j : Fin 2,
          vanillaErrTaylor witness2Setting
            (vanillaCCAlloc witness2Setting witness2Layout)
            (fun _ _ _ => (EuclideanSpace.single (0 : Fin 1) (-4 * (10 : ℝ) ^ 11) :
              VanillaInputEuclid witness2Setting))
            (vanillaCommPerp witness2Setting (witness2Layout.layer0CopyIdx witness2Layout_ℓ0))
            0 θ B₁ B₂ 0 j =
          vanillaCommPerp witness2Setting (witness2Layout.layer0CopyIdx witness2Layout_ℓ0) 0 θ B₁ B₂ 0 j -
            (witness2Setting.opt.η ^ 2 *
              Paper.Ch1.cancellationTension (vanillaCCAlloc witness2Setting witness2Layout 0 θ 0) *
              (vanillaCCAlloc witness2Setting witness2Layout 0 θ 0 j - 1 / ((2 : ℕ) : ℝ))) •
              (EuclideanSpace.single (0 : Fin 1) (-4 * (10 : ℝ) ^ 11) :
                VanillaInputEuclid witness2Setting) := by
        intro j
        unfold vanillaErrTaylor Paper.Ch1.cancellationTension Paper.Ch1.sqNorm
        dsimp only
        rw [← Finset.sum_smul, ← Finset.mul_sum, hsum, mul_one, smul_smul, ← sub_smul]
        congr 2
        ring
      have h1 :
          Real.sqrt (∑ j : Fin 2,
            ‖vanillaCommPerp witness2Setting (witness2Layout.layer0CopyIdx witness2Layout_ℓ0) 0 θ B₁ B₂ 0 j -
              (witness2Setting.opt.η ^ 2 *
                Paper.Ch1.cancellationTension (vanillaCCAlloc witness2Setting witness2Layout 0 θ 0) *
                (vanillaCCAlloc witness2Setting witness2Layout 0 θ 0 j - 1 / ((2 : ℕ) : ℝ))) •
                (EuclideanSpace.single (0 : Fin 1) (-4 * (10 : ℝ) ^ 11) :
                  VanillaInputEuclid witness2Setting)‖ ^ 2) ≤
            witness2Setting.opt.η ^ 2 *
              Paper.Ch1.cancellationTension (vanillaCCAlloc witness2Setting witness2Layout 0 θ 0) *
              Real.sqrt
                (Paper.Ch1.cancellationTension (vanillaCCAlloc witness2Setting witness2Layout 0 θ 0) -
                  1 / ((2 : ℕ) : ℝ)) *
              ((1 / 2 : ℝ) * (4 * (10 : ℝ) ^ 11) +
                0 * witness2Setting.opt.η *
                  Paper.Ch1.cancellationTension (vanillaCCAlloc witness2Setting witness2Layout 0 θ 0) *
                  (0 : ℝ) ^ 2) := by
        simpa only [herr_eq] using hproof
      have h2 :
          Real.sqrt (∑ j : Fin 2,
            ‖vanillaCommPerp witness2Setting (witness2Layout.layer0CopyIdx witness2Layout_ℓ0) 0 θ B₁ B₂ 0 j -
              (witness2Setting.opt.η ^ 2 *
                Paper.Ch1.cancellationTension (vanillaCCAlloc witness2Setting witness2Layout 0 θ 0) *
                (vanillaCCAlloc witness2Setting witness2Layout 0 θ 0 j - 1 / ((2 : ℕ) : ℝ))) •
                (EuclideanSpace.single (0 : Fin 1) (-4 * (10 : ℝ) ^ 11) :
                  VanillaInputEuclid witness2Setting)‖ ^ 2) ≤
            (1 / 2 : ℝ) * witness2Setting.opt.η ^ 2 *
              Paper.Ch1.cancellationTension (vanillaCCAlloc witness2Setting witness2Layout 0 θ 0) *
              Real.sqrt
                (Paper.Ch1.cancellationTension (vanillaCCAlloc witness2Setting witness2Layout 0 θ 0) -
                  1 / ((2 : ℕ) : ℝ)) *
              Real.sqrt (16 * (10 : ℝ) ^ 22) := by
        rw [hsqrt]
        exact h1.trans_eq (by ring)
      exact h2

lemma witness2_theta0_r_loc_eq :
    vanillaWeightSubFrobNorm witness2Setting.model {0} witness2Theta0 =
      Real.sqrt ((3 / 10 ^ 9 : ℝ) ^ 2 + (1 / 10 ^ 9 : ℝ) ^ 2) := by
  unfold vanillaWeightSubFrobNorm
  rw [Finset.sum_singleton]
  dsimp [witness2Setting, witness2Model, witness2Theta0]
  rw [Fin.sum_univ_two, Fin.sum_univ_one, Fin.sum_univ_one]
  rfl

lemma witness2_theta0_r_loc_pos :
    0 < vanillaWeightSubFrobNorm witness2Setting.model {0} witness2Theta0 := by
  rw [witness2_theta0_r_loc_eq]
  exact Real.sqrt_pos.mpr (by norm_num)

lemma witness2_theta0_r_loc_le :
    vanillaWeightSubFrobNorm witness2Setting.model {0} witness2Theta0 ≤ 32 / 10 ^ 10 := by
  rw [witness2_theta0_r_loc_eq, Real.sqrt_le_iff]
  constructor <;> norm_num

lemma witness2_m_noisy0_le :
    witness2Arch.m_noisy_of witness2Theta0 ≤ -29 / 10 := by
  dsimp [VanillaStageArchitecture.m_noisy_of, witness2Arch]
  erw [witness2_subset_margin_noisy witness2Theta0]
  have hp := witness2_ball_bounds witness2Theta0 (by rw [sub_self, norm_zero]; norm_num)
  dsimp [witness2NoisyMargin]
  linarith [(hp.hlog_2 3).2, (hp.hlog_0 3).1]

lemma witness2_stageMarginObs0_ge :
    4 ≤ witness2Arch.stageMarginObs 0 witness2Theta0 := by
  dsimp [VanillaStageArchitecture.stageMarginObs, VanillaStageArchitecture.m_self_of,
    VanillaStageArchitecture.Δw_of, witness2Arch]
  erw [witness2_subset_margin_clean witness2Theta0]
  have hpert := witness2_coarse_perturb_zero_on_ball witness2Theta0
    (by rw [sub_self, norm_zero]; norm_num)
  simp only [hpert, Finset.sum_const_zero, zero_div, add_zero]
  have hp := witness2_ball_bounds witness2Theta0 (by rw [sub_self, norm_zero]; norm_num)
  have hact : ∀ u : Fin 4,
      vanillaLogits witness2Setting.model witness2Theta0 (witness2X u) 0 -
        vanillaLogits witness2Setting.model witness2Theta0 (witness2X u) 1 =
        4 + (39 / 10 ^ 10 : ℝ) * witness2X u 0 := by
    intro u
    rw [witness2_activations_2, witness2_activations_2]
    have hj : ∀ j : Fin 2,
        vanillaActivations witness2Setting.model witness2Theta0 (witness2X u) 1 j =
          witness2Z0 witness2Theta0 j u := fun j => by
      rw [witness2_activations_1]
      have hz_eq : ((witness2Theta0 0).W j ⬝ᵥ witness2X u) + (witness2Theta0 0).b j =
          witness2Z0 witness2Theta0 j u := by
        change ∑ i : Fin 1, (witness2Theta0 0).W j i * witness2X u i + (witness2Theta0 0).b j = _
        rw [Fin.sum_univ_one]; rfl
      rw [hz_eq]
      exact max_eq_left (lt_of_lt_of_le (by norm_num) (hp.hz0_bd j u).1).le
    change (∑ i : Fin 2, (witness2Theta0 1).W 0 i *
        vanillaActivations witness2Setting.model witness2Theta0 (witness2X u) 1 i +
        (witness2Theta0 1).b 0) -
      (∑ i : Fin 2, (witness2Theta0 1).W 1 i *
        vanillaActivations witness2Setting.model witness2Theta0 (witness2X u) 1 i +
        (witness2Theta0 1).b 1) = _
    rw [Fin.sum_univ_two, Fin.sum_univ_two, hj 0, hj 1]
    dsimp [witness2Z0, witness2Theta0]
    ring
  dsimp [witness2CleanMargin]
  rw [hact 0, hact 1, hact 2]
  dsimp [witness2X]
  norm_num

/-- Concrete Standing Assumption (A3) for Witness 2 (`22` fields): small asymmetric full-rank
init `witness2Theta0`. -/
def witness2A3 :
    StandingAssumption3_SmallFullRankInit witness2Setting witness2Arch witness2A1 witness2Theta0 where
  r_EoS := Real.sqrt (2 / witness2Setting.opt.η)
  hr0_lt_EoS := by
    change vanillaWeightSubFrobNorm witness2Setting.model {0} witness2Theta0 <
      Real.sqrt (2 / witness2Setting.opt.η)
    refine lt_of_le_of_lt witness2_theta0_r_loc_le (Real.lt_sqrt_of_sq_lt ?_)
    dsimp [witness2Setting, witness2Opt]
    norm_num
  hθ0_subEoS _ := by
    dsimp [witness2A1]
    rw [sub_self, norm_zero]
    norm_num
  lam_w0 := (witness2Arch.r_loc witness2Theta0) ^ 2
  E0_init := (witness2Arch.r_loc witness2Theta0) ^ 6
  M_unpinched := 1
  r_act := 1 / 10 ^ 9
  γ_target := 1 / 2
  γ_warm := 10
  hM_unpinched_nn := by norm_num
  hr_act_pos := by norm_num
  hγ_target_pos := by norm_num
  hγ_target_lt1 := by norm_num
  hlam0_pos := sq_pos_of_pos witness2_theta0_r_loc_pos
  hE0_init_pos := pow_pos witness2_theta0_r_loc_pos 6
  hsmall_eos := by
    change witness2Setting.opt.η *
        (vanillaWeightSubFrobNorm witness2Setting.model {0} witness2Theta0) ^ 2 *
        (1 + 1 / ((2 : ℕ) : ℝ)) < 2
    have hsq : (vanillaWeightSubFrobNorm witness2Setting.model {0} witness2Theta0) ^ 2 ≤
        (32 / 10 ^ 10 : ℝ) ^ 2 :=
      pow_le_pow_left₀ (vanillaWeightSubFrobNorm_nonneg _ _ _) witness2_theta0_r_loc_le 2
    have hη_nn : 0 ≤ witness2Setting.opt.η := by dsimp [witness2Setting, witness2Opt]; norm_num
    calc witness2Setting.opt.η *
            (vanillaWeightSubFrobNorm witness2Setting.model {0} witness2Theta0) ^ 2 *
            (1 + 1 / ((2 : ℕ) : ℝ))
        ≤ witness2Setting.opt.η * (32 / 10 ^ 10 : ℝ) ^ 2 * (1 + 1 / ((2 : ℕ) : ℝ)) := by
          gcongr
      _ < 2 := by dsimp [witness2Setting, witness2Opt]; norm_num
  hsmall_hol := by
    change witness2Setting.opt.η ^ 4 *
        (vanillaWeightSubFrobNorm witness2Setting.model {0} witness2Theta0) ^ 6 *
        (1 + 1 / ((2 : ℕ) : ℝ)) ^ 3 < 4 * (1 / 10 : ℝ) ^ 2
    have hpow : (vanillaWeightSubFrobNorm witness2Setting.model {0} witness2Theta0) ^ 6 ≤
        (32 / 10 ^ 10 : ℝ) ^ 6 :=
      pow_le_pow_left₀ (vanillaWeightSubFrobNorm_nonneg _ _ _) witness2_theta0_r_loc_le 6
    calc witness2Setting.opt.η ^ 4 *
            (vanillaWeightSubFrobNorm witness2Setting.model {0} witness2Theta0) ^ 6 *
            (1 + 1 / ((2 : ℕ) : ℝ)) ^ 3
        ≤ witness2Setting.opt.η ^ 4 * (32 / 10 ^ 10 : ℝ) ^ 6 * (1 + 1 / ((2 : ℕ) : ℝ)) ^ 3 := by
          gcongr
      _ < 4 * (1 / 10 : ℝ) ^ 2 := by dsimp [witness2Setting, witness2Opt]; norm_num
  hm_noisy0_lt := lt_of_le_of_lt witness2_m_noisy0_le (by dsimp [witness2Arch]; norm_num)
  δ_init := fun _ => 1
  hδ_init_pos _ := by norm_num
  s_pos_of := fun _ θ => (θ 1).W 0 0
  hseed0 _ := by
    dsimp [witness2Theta0]
    norm_num

end
end
end Paper.CoherentFitting
