module

public import Paper.Assumptions.A4.DataLaplacian
public import Paper.Derived.ModelRegularity
public import Paper.Derived.CorridorSupBounds
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic

/-!
# Paper.Derived.OneStepDynamics — Layer-2 Derivation of 1-Step SGD Inequalities

Derives the Euclidean `C^{1,1}` Descent Lemma (`descent_lemma_abs_err`), 1D-FTC / Mean-Value
segment step bounds along `stepSegmentPoint`, and all Layer-2 1-step `vanillaCESGDStep` /
`noisyMarginStepDiff` and equivariant transverse inequalities from Layer 0–1:
- `A4_derived_hm_pre_step_loc`
- `A4_derived_hnoisy_step_bd`
- `A4_derived_hΔg_trans_bd`
- `A4_derived_hs_surv_loc`
- `A4_derived_htube_one_step`
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma vanillaCESGDStep_euclid (setting : VanillaSetting)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) :
    vanillaParamsToEuclid (vanillaCESGDStep setting B θ) =
      vanillaParamsToEuclid θ -
        setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) := by
  ext ⟨i, s⟩; cases s with | inl _ => rfl | inr _ => rfl

private lemma euclidToVanilla_vanillaToEuclid {cfg : VanillaModelConfig} (θ : VanillaParams cfg) :
    euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by
  funext i
  cases hθ : θ i with
  | mk W b =>
    dsimp [euclidToVanillaParams, vanillaParamsToEuclid]
    congr 1
    · ext r c; simp [hθ]
    · ext r; simp [hθ]

private lemma orthComplProj_step_eq (setting : VanillaSetting)
    (U : Submodule ℝ (VanillaParamSpace setting.model)) [U.HasOrthogonalProjection]
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) :
    Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid (vanillaCESGDStep setting B θ)) =
      Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid θ) -
        setting.opt.η • Paper.Math.DynamicEoS.orthComplProj U
          (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)) := by
  rw [vanillaCESGDStep_euclid]
  unfold Paper.Math.DynamicEoS.orthComplProj
  rw [map_sub, map_smul]
  module

private lemma stepSegmentPoint_eq (setting : VanillaSetting)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) (t : ℝ) :
    stepSegmentPoint setting θ B t =
      euclidToVanillaParams
        (vanillaParamsToEuclid θ +
          t • (-(setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)))) := by
  dsimp [stepSegmentPoint]
  congr 1
  rw [smul_neg, smul_smul, ← sub_eq_add_neg]

private lemma stepSegmentPoint_zero (setting : VanillaSetting)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) :
    stepSegmentPoint setting θ B 0 = θ := by
  dsimp [stepSegmentPoint]
  rw [zero_mul, zero_smul, sub_zero, euclidToVanilla_vanillaToEuclid]

private lemma stepSegmentPoint_one (setting : VanillaSetting)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) :
    stepSegmentPoint setting θ B 1 = vanillaCESGDStep setting B θ := by
  dsimp [stepSegmentPoint]
  rw [one_mul, ← vanillaCESGDStep_euclid, euclidToVanilla_vanillaToEuclid]

private lemma segment_step_eq_inner_of_hasFDerivAt (setting : VanillaSetting)
    (f : VanillaParams setting.model → ℝ)
    (grad_f : VanillaParams setting.model → VanillaParamSpace setting.model)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hf : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      HasFDerivAt (fun w => f (euclidToVanillaParams w))
        (innerSL ℝ (grad_f (stepSegmentPoint setting θ B t)))
        (vanillaParamsToEuclid θ +
          t • (-(setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))))) :
    ∃ t : ℝ, 0 ≤ t ∧ t ≤ 1 ∧
      f (vanillaCESGDStep setting B θ) - f θ =
        setting.opt.η *
          inner ℝ (grad_f (stepSegmentPoint setting θ B t))
            (-vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)) := by
  let v := vanillaParamsToEuclid θ
  let g := vanillaEuclidMiniBatchCEGrad setting B v
  let d := -(setting.opt.η • g)
  let φ : ℝ → ℝ := fun t => f (stepSegmentPoint setting θ B t)
  let φ' : ℝ → ℝ := fun t => setting.opt.η * inner ℝ (grad_f (stepSegmentPoint setting θ B t)) (-g)
  have hderiv : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivAt φ (φ' t) t := fun t ht => by
    have hγ : HasDerivAt (fun s : ℝ => v + s • d) d t :=
      (((hasDerivAt_id t).smul_const d).const_add v).congr_deriv (one_smul ℝ d)
    have hcomp := (hf t ht).comp_hasDerivAt t hγ
    change HasDerivAt (fun s : ℝ => f (euclidToVanillaParams (v + s • d))) _ t at hcomp
    have hfun : (fun s : ℝ => f (euclidToVanillaParams (v + s • d))) = φ := by
      funext s
      dsimp [φ]
      rw [stepSegmentPoint_eq]
    rw [hfun] at hcomp
    refine hcomp.congr_deriv ?_
    dsimp [φ', d]
    rw [← smul_neg, real_inner_smul_right]
  obtain ⟨t, ht_mem, ht_slope⟩ := exists_hasDerivAt_eq_slope φ φ' (by norm_num : (0 : ℝ) < 1)
    (fun t ht => (hderiv t ht).continuousAt.continuousWithinAt)
    (fun t ht => hderiv t (Set.Ioo_subset_Icc_self ht))
  refine ⟨t, ht_mem.1.le, ht_mem.2.le, ?_⟩
  have h10 : φ 1 - φ 0 = φ' t := by
    rw [ht_slope, sub_zero, div_one]
  dsimp [φ, φ'] at h10
  rwa [stepSegmentPoint_one, stepSegmentPoint_zero] at h10

/-- **Euclidean `C^{1,1}` Descent Lemma (`descent_lemma_abs_err`)**:
If `f` has Fréchet derivative `innerSL ℝ (grad_f w)` and `L_f`-Lipschitz gradient `grad_f` on
`B(v_ref, R_ball + η * G_cap)`, then for `‖v - v_ref‖ ≤ R_ball`, `‖g‖ ≤ G_cap`, `η > 0`:
`|f (v - η • g) - f v - η * inner ℝ (grad_f v) (-g)| ≤ (1 / 2) * L_f * η ^ 2 * G_cap ^ 2`. -/
theorem descent_lemma_abs_err
    {cfg : VanillaModelConfig}
    (f : VanillaParamSpace cfg → ℝ) (grad_f : VanillaParamSpace cfg → VanillaParamSpace cfg)
    (L_f : ℝ) (v_ref : VanillaParamSpace cfg) (R_ball G_cap η : ℝ) (hL : 0 ≤ L_f) (hη : 0 < η)
    (v g : VanillaParamSpace cfg) (hv : ‖v - v_ref‖ ≤ R_ball) (hg : ‖g‖ ≤ G_cap)
    (hf : ∀ w : VanillaParamSpace cfg, ‖w - v_ref‖ ≤ R_ball + η * G_cap →
      HasFDerivAt f (innerSL ℝ (grad_f w)) w)
    (hgrad_lip : ∀ w₁ w₂ : VanillaParamSpace cfg,
      ‖w₁ - v_ref‖ ≤ R_ball + η * G_cap → ‖w₂ - v_ref‖ ≤ R_ball + η * G_cap →
      ‖grad_f w₁ - grad_f w₂‖ ≤ L_f * ‖w₁ - w₂‖) :
    |f (v - η • g) - f v - η * inner ℝ (grad_f v) (-g)| ≤
      (1 / 2 : ℝ) * L_f * η ^ 2 * G_cap ^ 2 := by
  have hG_nn : 0 ≤ G_cap := (norm_nonneg g).trans hg
  let d : VanillaParamSpace cfg := -(η • g)
  let γ : ℝ → VanillaParamSpace cfg := fun t => v + t • d
  have hd_norm : ‖d‖ ≤ η * G_cap := by
    dsimp [d]; rw [norm_neg, norm_smul, Real.norm_eq_abs, abs_of_pos hη]
    exact mul_le_mul_of_nonneg_left hg hη.le
  have hseg : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖γ t - v_ref‖ ≤ R_ball + η * G_cap := fun t ht => by
    rw [show γ t - v_ref = (v - v_ref) + t • d by dsimp [γ]; abel]
    calc ‖(v - v_ref) + t • d‖ ≤ ‖v - v_ref‖ + ‖t • d‖ := norm_add_le _ _
      _ = ‖v - v_ref‖ + t * ‖d‖ := by rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg ht.1]
      _ ≤ R_ball + 1 * (η * G_cap) :=
          add_le_add hv (mul_le_mul ht.2 hd_norm (norm_nonneg _) zero_le_one)
      _ = R_ball + η * G_cap := by ring
  let ψ : ℝ → ℝ := fun t => f (γ t) - t * inner ℝ (grad_f v) d
  let ψ' : ℝ → ℝ := fun t => inner ℝ (grad_f (γ t) - grad_f v) d
  have hdψ : ∀ t ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt ψ (ψ' t) t := fun t ht => by
    rw [Set.uIcc_of_le zero_le_one] at ht
    have hγ : HasDerivAt γ d t :=
      (((hasDerivAt_id t).smul_const d).const_add v).congr_deriv (one_smul ℝ d)
    have hf_t := (hf (γ t) (hseg t ht)).comp_hasDerivAt t hγ
    have hlin : HasDerivAt (fun s : ℝ => s * inner ℝ (grad_f v) d) (inner ℝ (grad_f v) d) t := by
      simpa using (hasDerivAt_id t).mul_const (inner ℝ (grad_f v) d)
    refine (hf_t.sub hlin).congr_deriv ?_
    dsimp [ψ']; simp only [inner_sub_left]
  have hψ'_cont : ContinuousOn ψ' (Set.Icc (0 : ℝ) 1) := by
    rw [Metric.continuousOn_iff]; intro t₁ ht₁ ε hε
    let C : ℝ := L_f * ‖d‖ ^ 2 + 1
    have hC_pos : 0 < C := by positivity
    refine ⟨ε / C, div_pos hε hC_pos, fun t₂ ht₂ hdist => ?_⟩
    rw [Real.dist_eq] at hdist ⊢
    rw [show ψ' t₂ - ψ' t₁ = inner ℝ (grad_f (γ t₂) - grad_f (γ t₁)) d by
      dsimp [ψ']; rw [← inner_sub_left, sub_sub_sub_cancel_right]]
    have hsub_γ : γ t₂ - γ t₁ = (t₂ - t₁) • d := by dsimp [γ]; module
    calc |inner ℝ (grad_f (γ t₂) - grad_f (γ t₁)) d|
        ≤ ‖grad_f (γ t₂) - grad_f (γ t₁)‖ * ‖d‖ := abs_real_inner_le_norm _ _
      _ ≤ (L_f * ‖γ t₂ - γ t₁‖) * ‖d‖ :=
          mul_le_mul_of_nonneg_right
            (hgrad_lip (γ t₂) (γ t₁) (hseg t₂ ht₂) (hseg t₁ ht₁)) (norm_nonneg d)
      _ = (L_f * ‖d‖ ^ 2) * |t₂ - t₁| := by rw [hsub_γ, norm_smul, Real.norm_eq_abs]; ring
      _ ≤ C * |t₂ - t₁| := mul_le_mul_of_nonneg_right (by dsimp [C]; linarith) (abs_nonneg _)
      _ < C * (ε / C) := mul_lt_mul_of_pos_left hdist hC_pos
      _ = ε := mul_div_cancel₀ ε hC_pos.ne'
  have hi_ψ' : IntervalIntegrable ψ' MeasureTheory.volume 0 1 :=
    hψ'_cont.intervalIntegrable_of_Icc zero_le_one
  have hftc_ψ := intervalIntegral.integral_eq_sub_of_hasDerivAt hdψ hi_ψ'
  have hψ_val : ψ 1 - ψ 0 = f (v - η • g) - f v - η * inner ℝ (grad_f v) (-g) := by
    have hγ0 : γ 0 = v := by dsimp [γ]; rw [zero_smul, add_zero]
    have hγ1 : γ 1 = v - η • g := by dsimp [γ, d]; rw [one_smul, ← sub_eq_add_neg]
    have hd_in : inner ℝ (grad_f v) d = η * inner ℝ (grad_f v) (-g) := by
      dsimp [d]; rw [← smul_neg, real_inner_smul_right]
    dsimp [ψ]; rw [hγ1, hγ0, hd_in]; ring
  rw [hψ_val] at hftc_ψ
  let q : ℝ → ℝ := fun t => (1 / 2 : ℝ) * L_f * (η * G_cap) ^ 2 * t ^ 2
  let q' : ℝ → ℝ := fun t => L_f * (η * G_cap) ^ 2 * t
  have hdq : ∀ t ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt q (q' t) t := fun t _ =>
    ((by simpa using hasDerivAt_pow 2 t : HasDerivAt (fun s : ℝ => s ^ 2) (2 * t) t).const_mul
      ((1 / 2 : ℝ) * L_f * (η * G_cap) ^ 2)).congr_deriv (by dsimp [q']; ring)
  have hi_q' : IntervalIntegrable q' MeasureTheory.volume 0 1 :=
    (continuous_const.mul continuous_id).continuousOn.intervalIntegrable_of_Icc zero_le_one
  have hftc_q := intervalIntegral.integral_eq_sub_of_hasDerivAt hdq hi_q'
  have hftc_nq := intervalIntegral.integral_eq_sub_of_hasDerivAt
    (fun t ht => (hdq t ht).neg) hi_q'.neg
  rw [show q 1 - q 0 = (1 / 2 : ℝ) * L_f * η ^ 2 * G_cap ^ 2 by dsimp [q]; ring] at hftc_q
  rw [show (-q) 1 - (-q) 0 = -((1 / 2 : ℝ) * L_f * η ^ 2 * G_cap ^ 2) by
    simp only [Pi.neg_apply, q]; ring] at hftc_nq
  have hpt_abs : ∀ t ∈ Set.Icc (0 : ℝ) 1, |ψ' t| ≤ q' t := fun t ht => by
    have hv_ball : ‖v - v_ref‖ ≤ R_ball + η * G_cap := by
      have : 0 ≤ η * G_cap := mul_nonneg hη.le hG_nn; linarith
    have hγv : γ t - v = t • d := by dsimp [γ]; rw [add_sub_cancel_left]
    have hnorm_d_sq : ‖d‖ ^ 2 ≤ (η * G_cap) ^ 2 := pow_le_pow_left₀ (norm_nonneg d) hd_norm 2
    calc |ψ' t| ≤ ‖grad_f (γ t) - grad_f v‖ * ‖d‖ := abs_real_inner_le_norm _ _
      _ ≤ (L_f * ‖γ t - v‖) * ‖d‖ :=
          mul_le_mul_of_nonneg_right (hgrad_lip (γ t) v (hseg t ht) hv_ball) (norm_nonneg d)
      _ = (L_f * ‖d‖ ^ 2) * t := by rw [hγv, norm_smul, Real.norm_eq_abs, abs_of_nonneg ht.1]; ring
      _ ≤ (L_f * (η * G_cap) ^ 2) * t :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hnorm_d_sq hL) ht.1
      _ = q' t := rfl
  have hhi := intervalIntegral.integral_mono_on zero_le_one hi_ψ' hi_q'
    fun t ht => (abs_le.mp (hpt_abs t ht)).2
  have hlo := intervalIntegral.integral_mono_on zero_le_one hi_q'.neg hi_ψ'
    fun t ht => (abs_le.mp (hpt_abs t ht)).1
  rw [hftc_ψ, hftc_q] at hhi
  change ∫ u in (0 : ℝ)..1, -q' u ≤ _ at hlo
  rw [hftc_ψ, hftc_nq] at hlo
  exact abs_le.mpr ⟨hlo, hhi⟩

/-- **Derived 1-Step Stage-Margin Lipschitz Step Bound (`A4_derived_hm_pre_step_loc`)**. -/
theorem A4_derived_hm_pre_step_loc
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hact : arch.InStageActive s θ) :
    |arch.stageMarginObs s (vanillaCESGDStep setting B θ) - arch.stageMarginObs s θ| ≤
      setting.opt.η * A4.κ_pre s := by
  obtain ⟨t, ht0, ht1, hdiff⟩ := segment_step_eq_inner_of_hasFDerivAt setting
    (arch.stageMarginObs s) (corridorStageMarginGrad arch s) θ B fun t ht => by
      have hsm := A4.hseg_smooth s θ B t hact ht.1 ht.2
      have hf := hasFDerivAt_stageMarginObsRaw setting (arch.cleanPool s)
        (arch.posClass s) (arch.negClass s) (arch.w_bar s) (arch.u_coarse s)
        (arch.v₀ s) (arch.Δv s) (arch.splitPair s).1 (arch.splitPair s).2
        (vanillaParamsToEuclid θ +
          t • (-(setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))))
        (fun u _ => by rw [← stepSegmentPoint_eq]; exact hsm.1 u)
        (fun u => by rw [← stepSegmentPoint_eq]; exact hsm.2 u)
      rw [← stepSegmentPoint_eq] at hf
      exact hf
  rw [hdiff, abs_mul, abs_of_pos A1.hη_pos]
  exact mul_le_mul_of_nonneg_left
    ((arch.le_κ_pre_sup s θ B t hact ht0 ht1).trans (le_max_right 1 _))
    A1.hη_pos.le

/-- **Derived 1-Step Noisy-Margin Step Lipschitz Bound (`A4_derived_hnoisy_step_bd`)**. -/
theorem A4_derived_hnoisy_step_bd
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hK : 0 < K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hcorr : ∀ s : Fin K, arch.StageCorridor s θ) :
    |arch.noisyMarginStepDiff θ B| ≤ setting.opt.η * A4.L_noisy_ball := by
  let s₀ : Fin K := ⟨0, hK⟩
  obtain ⟨t, ht0, ht1, hdiff⟩ := segment_step_eq_inner_of_hasFDerivAt setting
    arch.m_noisy_of
    (corridorSubsetMarginGrad setting arch.noisyPool arch.noisyPosClass arch.noisyNegClass)
    θ B fun t ht => by
      have hsm := A4.hseg_smooth s₀ θ B t (hcorr s₀) ht.1 ht.2
      have hf := hasFDerivAt_vanillaSubsetMargin setting
        arch.noisyPool arch.noisyPosClass arch.noisyNegClass
        (vanillaParamsToEuclid θ +
          t • (-(setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))))
        (fun u _ => by rw [← stepSegmentPoint_eq]; exact hsm.1 u)
      rw [← stepSegmentPoint_eq] at hf
      exact hf
  unfold VanillaStageArchitecture.noisyMarginStepDiff
  rw [hdiff, abs_mul, abs_of_pos A1.hη_pos]
  exact mul_le_mul_of_nonneg_left
    ((arch.le_L_noisy_sup hK θ B t hcorr ht0 ht1).trans (le_max_right 1 _))
    A1.hη_pos.le

/-- **Derived Transverse Gradient Norm Bound (`A4_derived_hΔg_trans_bd`)**:
Combines unconditional Layer-0 equivariance `arch.arch_orthComplProj_grad_proj_eq_zero` (for
`s_pos_of = 0`) with `arch.le_L_trans_sup` and `A4.hL_trans_bdd`. -/
theorem A4_derived_hΔg_trans_bd
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hact : arch.InStageActive s θ) :
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
        (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ ≤
      A4.L_trans s * arch.s_pos_of s θ := by
  by_cases hs0 : arch.s_pos_of s θ = 0
  · have horth0 : Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
        (vanillaParamsToEuclid θ) = 0 :=
      norm_eq_zero.mp hs0
    have hproj_eq : vanillaParamsToEuclid θ =
        ((arch.U s.castSucc).starProjection (vanillaParamsToEuclid θ) :
          VanillaParamSpace setting.model) :=
      sub_eq_zero.mp horth0
    have hzero := arch.arch_orthComplProj_grad_proj_eq_zero s.castSucc B (vanillaParamsToEuclid θ)
    rw [← hproj_eq] at hzero
    rw [hzero, norm_zero, hs0, mul_zero]
  · have hs_pos : 0 < arch.s_pos_of s θ :=
      lt_of_le_of_ne (norm_nonneg _) (Ne.symm hs0)
    exact (div_le_iff₀ hs_pos).mp (arch.le_L_trans_sup s (A4.hL_trans_bdd s) θ B hact hs_pos)

/-- **Derived 1-Step Transverse Symmetry-Breaking Seed Survival (`A4_derived_hs_surv_loc`)**. -/
theorem A4_derived_hs_surv_loc
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hact : arch.InStageActive s θ) :
    (1 - setting.opt.η * A4.L_trans s) * arch.s_pos_of s θ ≤
      arch.s_pos_of s (vanillaCESGDStep setting B θ) := by
  change (1 - setting.opt.η * A4.L_trans s) *
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid (vanillaCESGDStep setting B θ))‖
  rw [orthComplProj_step_eq]
  set x := Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)
  set y := Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))
  have htri : ‖x‖ - ‖setting.opt.η • y‖ ≤ ‖x - setting.opt.η • y‖ := norm_sub_norm_le x (setting.opt.η • y)
  have hy_bd : ‖setting.opt.η • y‖ ≤ setting.opt.η * (A4.L_trans s * ‖x‖) := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos A1.hη_pos]
    exact mul_le_mul_of_nonneg_left (A4_derived_hΔg_trans_bd A4 s θ B hact) A1.hη_pos.le
  linarith [show (1 - setting.opt.η * A4.L_trans s) * ‖x‖ = ‖x‖ - setting.opt.η * (A4.L_trans s * ‖x‖) by ring]

/-- **Derived 1-Step Homogeneous Grönwall Transverse Upper Bound (`A4_derived_htube_one_step`)**. -/
theorem A4_derived_htube_one_step
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hact : arch.InStageActive s θ) :
    arch.s_pos_of s (vanillaCESGDStep setting B θ) ≤
      (1 + setting.opt.η * A4.L_trans s) * arch.s_pos_of s θ := by
  change ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
        (vanillaParamsToEuclid (vanillaCESGDStep setting B θ))‖ ≤
      (1 + setting.opt.η * A4.L_trans s) *
        ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖
  rw [orthComplProj_step_eq]
  set x := Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)
  set y := Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))
  have htri : ‖x - setting.opt.η • y‖ ≤ ‖x‖ + ‖setting.opt.η • y‖ := norm_sub_le x (setting.opt.η • y)
  have hy_bd : ‖setting.opt.η • y‖ ≤ setting.opt.η * (A4.L_trans s * ‖x‖) := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos A1.hη_pos]
    exact mul_le_mul_of_nonneg_left (A4_derived_hΔg_trans_bd A4 s θ B hact) A1.hη_pos.le
  linarith [show (1 + setting.opt.η * A4.L_trans s) * ‖x‖ = ‖x‖ + setting.opt.η * (A4.L_trans s * ‖x‖) by ring]

end
end
end Paper.CoherentFitting
