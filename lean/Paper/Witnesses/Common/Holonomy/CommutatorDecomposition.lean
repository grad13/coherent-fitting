module

public import Paper.Witnesses.Common.Algebra.EuclideanNorms
public import Paper.Witnesses.Common.Algebra.LogisticExpBounds
public import Paper.Witnesses.Common.Holonomy.CopyAllocationError
public import Paper.Chapters.Ch5_CoherentFitting
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.Holonomy.CommutatorDecomposition — Generic 2-Layer SGD Step, Ball-Stay, Commutator & Horizon Helpers

Reusable generic lemmas for all 4 constructive witnesses (`TwoClassReLU`, `ThreeClassNoisyReLU`,
`TwoClassTanh`, `TwoStageTanh`):
- Euclidean 1-step equality (`witness_euclid_step_eq`) and 1-step ball stay (`witness_step_in_ball`);
- Generic `sgdComm` 2-step difference identity (`witness_sgdComm_eq_grad_diff`,
  `witness_vanilla_sgdComm_eq_grad_diff`);
- Segment Lipschitz helper (`witness_seg_lip_of_grad_lip`, `witness_vanilla_seg_lip_of_grad_lip`);
- `Real.log` and `canonicalStageStepCount` / `canonicalCumSteps` horizon upper bounds
  (`witness_canonicalStageStepCount_le`, `witness_canonicalCumSteps_succ_le`,
  `witness_canonicalCumSteps_one_le`);
- Transverse seed lower bound from subspace pair symmetry (`witness_orthCompl_norm_ge_of_pair_diff`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## 1. Euclidean 1-Step Update & Ball Stay -/

/-- Under `vanillaParamsToEuclid`, a single `vanillaCESGDStep` is `θ_E - η • g_E(θ_E)`. -/
lemma witness_euclid_step_eq
    (setting : VanillaSetting)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) :
    vanillaParamsToEuclid (vanillaCESGDStep setting B θ) =
      vanillaParamsToEuclid θ -
        setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) := by
  ext ⟨i, idx⟩
  cases idx <;> rfl

/-- Generic 1-step ball stay: if `θ` lies in the `R`-ball around `θ_ref`, the mini-batch
Euclidean gradient norm at `θ` is at most `G`, `0 ≤ η`, and `R + η * G ≤ R'`, then one
`vanillaCESGDStep` lands in the `R'`-ball around `θ_ref`. -/
lemma witness_step_in_ball
    (setting : VanillaSetting)
    (θ θ_ref : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    {R G R' : ℝ}
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R)
    (hgrad : ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤ G)
    (hη : 0 ≤ setting.opt.η)
    (hRR' : R + setting.opt.η * G ≤ R') :
    ‖vanillaParamsToEuclid (vanillaCESGDStep setting B θ) - vanillaParamsToEuclid θ_ref‖ ≤ R' := by
  rw [witness_euclid_step_eq, sub_right_comm]
  calc ‖(vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref) -
          setting.opt.η •
            vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖
      ≤ ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ +
          ‖setting.opt.η •
            vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ :=
        norm_sub_le _ _
    _ = ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ +
          setting.opt.η *
            ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]
    _ ≤ R + setting.opt.η * G :=
        add_le_add hball (mul_le_mul_of_nonneg_left hgrad hη)
    _ ≤ R' := hRR'

/-! ## 2. Generic `sgdComm` 2-Step Difference & Segment-Lipschitz Helpers -/

/-- Generic 2-step gradient-difference identity for `sgdComm`. -/
lemma witness_sgdComm_eq_grad_diff
    {V : Type*} [AddCommGroup V] [Module ℝ V]
    (g₁ g₂ : V → V) (η : ℝ) (v : V) :
    sgdComm g₁ g₂ η v =
      η • ((g₁ (v - η • g₂ v) - g₁ v) - (g₂ (v - η • g₁ v) - g₂ v)) := by
  rw [Paper.Math.DynamicEoS.sgdComm_eq_eta_sub_diff, ← smul_sub]

/-- Specialization of `witness_sgdComm_eq_grad_diff` to concrete `vanillaCESGDStep` iterates. -/
lemma witness_vanilla_sgdComm_eq_grad_diff
    (setting : VanillaSetting)
    (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples) :
    let θ₁ := vanillaCESGDStep setting B₁ θ
    let θ₂ := vanillaCESGDStep setting B₂ θ
    let η := setting.opt.η
    let g₁ := vanillaEuclidMiniBatchCEGrad setting B₁
    let g₂ := vanillaEuclidMiniBatchCEGrad setting B₂
    sgdComm g₁ g₂ η (vanillaParamsToEuclid θ) =
      η • ((g₁ (vanillaParamsToEuclid θ₂) - g₁ (vanillaParamsToEuclid θ)) -
        (g₂ (vanillaParamsToEuclid θ₁) - g₂ (vanillaParamsToEuclid θ))) := by
  intro θ₁ θ₂ η g₁ g₂
  dsimp only [θ₁, θ₂, η, g₁, g₂]
  rw [witness_sgdComm_eq_grad_diff, ← witness_euclid_step_eq setting B₁ θ,
    ← witness_euclid_step_eq setting B₂ θ]

/-- Package a local Lipschitz gradient bound along `v - η • g₂ v` into the `hsubEoS_seg_lip`
form `‖g₁ (v - η • g₂ v) - g₁ v‖ ≤ L * ‖η • g₂ v‖`. -/
lemma witness_seg_lip_of_grad_lip
    {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]
    (g₁ g₂ : V → V) (η L : ℝ) (v : V)
    (hlip : ‖g₁ (v - η • g₂ v) - g₁ v‖ ≤ L * ‖(v - η • g₂ v) - v‖) :
    ‖g₁ (v - η • g₂ v) - g₁ v‖ ≤ L * ‖η • g₂ v‖ := by
  simpa only [sub_sub_cancel_left, norm_neg] using hlip

/-- `VanillaParams` specialization of `witness_seg_lip_of_grad_lip` directly consuming a
ball-Lipschitz bound between `vanillaCESGDStep setting B₂ θ` and `θ`. -/
lemma witness_vanilla_seg_lip_of_grad_lip
    (setting : VanillaSetting)
    (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (L : ℝ)
    (hlip :
      ‖vanillaEuclidMiniBatchCEGrad setting B₁
          (vanillaParamsToEuclid (vanillaCESGDStep setting B₂ θ)) -
        vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)‖ ≤
      L * ‖vanillaParamsToEuclid (vanillaCESGDStep setting B₂ θ) - vanillaParamsToEuclid θ‖) :
    let g₁ := vanillaEuclidMiniBatchCEGrad setting B₁
    let g₂ := vanillaEuclidMiniBatchCEGrad setting B₂
    let θ_E := vanillaParamsToEuclid θ
    ‖g₁ (θ_E - setting.opt.η • g₂ θ_E) - g₁ θ_E‖ ≤ L * ‖setting.opt.η • g₂ θ_E‖ := by
  dsimp only
  rw [witness_euclid_step_eq setting B₂ θ] at hlip
  exact witness_seg_lip_of_grad_lip _ _ _ _ _ hlip

/-! ## 3. Generic `Real.log` & `canonicalStageStepCount` / `canonicalCumSteps` Bounds -/

lemma witness_log_four_le_three_halves :
    Real.log (1 / (1 / 4 : ℝ)) ≤ 3 / 2 := by
  rw [one_div_one_div]
  have hexp1 : (65 / 24 : ℝ) ≤ Real.exp 1 := by linarith [witness_exp1_tight.1]
  have hexp_half : (13 / 8 : ℝ) ≤ Real.exp (1 / 2 : ℝ) := by
    have hs := Real.sum_le_exp_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2) 3
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_one] at hs
    norm_num [Nat.factorial] at hs
    exact hs
  have hexp32 : (4 : ℝ) ≤ Real.exp (3 / 2 : ℝ) := by
    rw [show (3 / 2 : ℝ) = (1 : ℝ) + (1 / 2 : ℝ) by norm_num, Real.exp_add]
    nlinarith
  exact (Real.log_le_log (by norm_num) hexp32).trans_eq (Real.log_exp (3 / 2 : ℝ))

lemma witness_log_four_le_two :
    Real.log (1 / (1 / 4 : ℝ)) ≤ 2 :=
  witness_log_four_le_three_halves.trans (by norm_num)

lemma witness_log_eight_le_three :
    Real.log (1 / (1 / 8 : ℝ)) ≤ 3 := by
  rw [one_div_one_div]
  have hexp1 : (2 : ℝ) ≤ Real.exp 1 := by linarith [witness_exp1_tight.1]
  have hexp3 : (8 : ℝ) ≤ Real.exp 3 := by
    rw [show (3 : ℝ) = ((3 : ℕ) : ℝ) * 1 by norm_num, Real.exp_nat_mul]
    exact (by norm_num : (8 : ℝ) = (2 : ℝ) ^ 3).trans_le
      (pow_le_pow_left₀ (by norm_num) hexp1 3)
  exact (Real.log_le_log (by norm_num) hexp3).trans_eq (Real.log_exp 3)

lemma witness_canonicalStageStepCount_ge_one
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (m_entry β_s κ_hit : Fin K → ℝ) (δ_stage : ℝ) (s : Fin K) :
    1 ≤ canonicalStageStepCount arch m_entry β_s κ_hit δ_stage s := by
  dsimp only [canonicalStageStepCount, Paper.Math.Splitting.Multistage.discreteStageStepCount]
  exact le_max_of_le_left (le_max_left _ _)

lemma witness_canonicalCumSteps_succ_eq
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (m_entry β_s κ_hit : Fin K → ℝ) (δ_stage : ℝ)
    (k : ℕ) (hk : k < K) :
    canonicalCumSteps arch m_entry β_s κ_hit δ_stage (k + 1) =
      canonicalCumSteps arch m_entry β_s κ_hit δ_stage k +
        canonicalStageStepCount arch m_entry β_s κ_hit δ_stage ⟨k, hk⟩ := by
  dsimp only [canonicalCumSteps, canonicalStageStepCount]
  simp only [dite_eq_left hk]

lemma witness_canonicalCumSteps_one_eq
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (m_entry β_s κ_hit : Fin K → ℝ) (δ_stage : ℝ)
    (hK : 0 < K) :
    canonicalCumSteps arch m_entry β_s κ_hit δ_stage 1 =
      canonicalStageStepCount arch m_entry β_s κ_hit δ_stage ⟨0, hK⟩ := by
  rw [witness_canonicalCumSteps_succ_eq arch m_entry β_s κ_hit δ_stage 0 hK]
  exact Nat.zero_add _

/-- Generic per-stage `canonicalStageStepCount` upper bound from explicit rational bounds on the
drift and Azuma-confidence terms. -/
lemma witness_canonicalStageStepCount_le
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (m_entry β_s κ_hit : Fin K → ℝ) (δ_stage : ℝ) (s : Fin K)
    {N_ub : ℕ} {log_ub : ℝ}
    (hN_pos : 1 ≤ N_ub)
    (hηβ_pos : 0 < setting.opt.η * (β_s s / 2))
    (hdrift : arch.γ₀ - m_entry s ≤ (N_ub : ℝ) * (setting.opt.η * (β_s s / 2)))
    (hlog : Real.log (1 / δ_stage) ≤ log_ub)
    (hconf :
      2 * (setting.opt.η * κ_hit s) ^ 2 * log_ub ≤
        (N_ub : ℝ) * ((setting.opt.batchSize : ℝ) * (setting.opt.η * (β_s s / 2)) ^ 2)) :
    canonicalStageStepCount arch m_entry β_s κ_hit δ_stage s ≤ N_ub := by
  dsimp only [canonicalStageStepCount, Paper.Math.Splitting.Multistage.discreteStageStepCount]
  refine max_le (max_le hN_pos (Nat.ceil_le.mpr ?_)) (Nat.ceil_le.mpr ?_)
  · exact (div_le_iff₀ hηβ_pos).mpr hdrift
  · have hm_pos : (0 : ℝ) < (setting.opt.batchSize : ℝ) :=
      Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one setting.opt.hbatchSize)
    have hdenom_pos : 0 < (setting.opt.batchSize : ℝ) * (setting.opt.η * (β_s s / 2)) ^ 2 := by
      positivity
    rw [div_le_iff₀ hdenom_pos]
    calc 2 * (setting.opt.η * κ_hit s) ^ 2 * Real.log (1 / δ_stage)
        ≤ 2 * (setting.opt.η * κ_hit s) ^ 2 * log_ub :=
          mul_le_mul_of_nonneg_left hlog (by positivity)
      _ ≤ (N_ub : ℝ) * ((setting.opt.batchSize : ℝ) * (setting.opt.η * (β_s s / 2)) ^ 2) := hconf

/-- Inductive step bound for `canonicalCumSteps` across multi-stage horizons. -/
lemma witness_canonicalCumSteps_succ_le
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (m_entry β_s κ_hit : Fin K → ℝ) (δ_stage : ℝ)
    (k : ℕ) (hk : k < K)
    {T_prev_ub N_ub T_ub : ℕ}
    (hprev : canonicalCumSteps arch m_entry β_s κ_hit δ_stage k ≤ T_prev_ub)
    (hstage : canonicalStageStepCount arch m_entry β_s κ_hit δ_stage ⟨k, hk⟩ ≤ N_ub)
    (hsum : T_prev_ub + N_ub ≤ T_ub) :
    canonicalCumSteps arch m_entry β_s κ_hit δ_stage (k + 1) ≤ T_ub := by
  rw [witness_canonicalCumSteps_succ_eq arch m_entry β_s κ_hit δ_stage k hk]
  exact (Nat.add_le_add hprev hstage).trans hsum

/-- Single-call `canonicalCumSteps ... 1 ≤ N_ub` bound for `K ≥ 1` witnesses. -/
lemma witness_canonicalCumSteps_one_le
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (m_entry β_s κ_hit : Fin K → ℝ) (δ_stage : ℝ)
    (hK : 0 < K)
    {N_ub : ℕ} {log_ub : ℝ}
    (hN_pos : 1 ≤ N_ub)
    (hηβ_pos : 0 < setting.opt.η * (β_s ⟨0, hK⟩ / 2))
    (hdrift :
      arch.γ₀ - m_entry ⟨0, hK⟩ ≤
        (N_ub : ℝ) * (setting.opt.η * (β_s ⟨0, hK⟩ / 2)))
    (hlog : Real.log (1 / δ_stage) ≤ log_ub)
    (hconf :
      2 * (setting.opt.η * κ_hit ⟨0, hK⟩) ^ 2 * log_ub ≤
        (N_ub : ℝ) * ((setting.opt.batchSize : ℝ) * (setting.opt.η * (β_s ⟨0, hK⟩ / 2)) ^ 2)) :
    canonicalCumSteps arch m_entry β_s κ_hit δ_stage 1 ≤ N_ub := by
  rw [witness_canonicalCumSteps_one_eq arch m_entry β_s κ_hit δ_stage hK]
  exact witness_canonicalStageStepCount_le arch m_entry β_s κ_hit δ_stage ⟨0, hK⟩
    hN_pos hηβ_pos hdrift hlog hconf

/-! ## 4. Generic `hseed0` Coordinate-Difference Lower Bound -/

/-- If every vector `p ∈ U` satisfies `p i₁ = p i₂`, then the orthogonal-complement norm
`‖orthComplProj U v‖` is at least `|v i₁ - v i₂| / 2`. -/
lemma witness_orthCompl_norm_ge_of_pair_diff
    {ι : Type*} [Fintype ι]
    (U : Submodule ℝ (EuclideanSpace ℝ ι)) [U.HasOrthogonalProjection]
    (v : EuclideanSpace ℝ ι) (i₁ i₂ : ι)
    (hU : ∀ p ∈ U, p i₁ = p i₂) :
    |v i₁ - v i₂| / 2 ≤ ‖Paper.Math.DynamicEoS.orthComplProj U v‖ := by
  set u := Paper.Math.DynamicEoS.orthComplProj U v
  have hp_eq : (U.starProjection v : EuclideanSpace ℝ ι) i₁ =
      (U.starProjection v : EuclideanSpace ℝ ι) i₂ :=
    hU _ (U.starProjection_apply_mem v)
  have hu_diff : u i₁ - u i₂ = v i₁ - v i₂ := by
    dsimp [u, Paper.Math.DynamicEoS.orthComplProj]
    rw [hp_eq]
    ring
  have h0 := witnessEuclid_abs_apply_le u i₁
  have h1 := witnessEuclid_abs_apply_le u i₂
  have habs : |v i₁ - v i₂| ≤ 2 * ‖u‖ := by
    rw [← hu_diff]
    calc |u i₁ - u i₂| ≤ |u i₁| + |u i₂| := abs_sub _ _
      _ ≤ ‖u‖ + ‖u‖ := add_le_add h0 h1
      _ = 2 * ‖u‖ := by ring
  linarith

end
end
end Paper.CoherentFitting
