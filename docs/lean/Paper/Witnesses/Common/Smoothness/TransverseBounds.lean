module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Algebra.EuclideanNorms
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.Smoothness.TransverseBounds — Shared Transverse & Noisy-Step Bounds

Shared orthogonal-complement projection identities, equivariant homogeneous transverse gradient
and 1-step Grönwall bounds (`G_trans = 0`), exponential horizon budget helpers
(`(1 + x)^N ≤ Real.exp (N * x)` via `Real.add_one_le_exp`), and derived noisy-step Lipschitz
helpers for arbitrary `VanillaSetting` instances.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma witness_orthComplProj_eq_zero_of_mem
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Submodule ℝ E) [U.HasOrthogonalProjection] {v : E} (hv : v ∈ U) :
    Paper.Math.DynamicEoS.orthComplProj U v = 0 := by
  unfold Paper.Math.DynamicEoS.orthComplProj
  rw [Submodule.starProjection_eq_self_iff.mpr hv, sub_self]

lemma witness_orthComplProj_smul
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Submodule ℝ E) [U.HasOrthogonalProjection] (c : ℝ) (v : E) :
    Paper.Math.DynamicEoS.orthComplProj U (c • v) =
      c • Paper.Math.DynamicEoS.orthComplProj U v := by
  unfold Paper.Math.DynamicEoS.orthComplProj
  rw [map_smul, smul_sub]

/-- Homogeneous transverse gradient bound from symmetric-projection vanishing and Lipschitzness
(`G_trans = 0`): if `orthComplProj U g_sym = 0` and `‖g_v - g_sym‖ ≤ L_trans * s_norm`, then
`‖orthComplProj U g_v‖ ≤ L_trans * s_norm`. -/
lemma witness_orthCompl_grad_le_of_proj_lip
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Submodule ℝ E) [U.HasOrthogonalProjection]
    {g_v g_sym : E} {L_trans s_norm : ℝ}
    (hzero : Paper.Math.DynamicEoS.orthComplProj U g_sym = 0)
    (hlip : ‖g_v - g_sym‖ ≤ L_trans * s_norm) :
    ‖Paper.Math.DynamicEoS.orthComplProj U g_v‖ ≤ L_trans * s_norm := by
  have hprop := Paper.Math.DynamicEoS.orthComplProj_properties U
  have hsub : Paper.Math.DynamicEoS.orthComplProj U g_v =
      Paper.Math.DynamicEoS.orthComplProj U (g_v - g_sym) := by
    rw [hprop.1, hzero, sub_zero]
  rw [hsub]
  exact (hprop.2.2 _).trans hlip

lemma witness_orthCompl_grad_le_of_lb {cfg : VanillaModelConfig}
    (U : Submodule ℝ (VanillaParamSpace cfg)) [U.HasOrthogonalProjection]
    (θ : VanillaParams cfg) (g : VanillaParamSpace cfg) {s_min G L_trans : ℝ} (hs_pos : 0 < s_min)
    (hs_lb : s_min ≤ ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid θ)‖)
    (hg_le : ‖g‖ ≤ G) (hL : G / s_min ≤ L_trans) :
    ‖Paper.Math.DynamicEoS.orthComplProj U g‖ ≤
      L_trans * ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid θ)‖ := by
  have hproj : ‖Paper.Math.DynamicEoS.orthComplProj U g‖ ≤ G :=
    ((Paper.Math.DynamicEoS.orthComplProj_properties U).2.2 g).trans hg_le
  have hG_le : G ≤ L_trans * s_min := (div_le_iff₀ hs_pos).mp hL
  have hL_nn : 0 ≤ L_trans := le_trans (div_nonneg ((norm_nonneg g).trans hg_le) hs_pos.le) hL
  exact hproj.trans (hG_le.trans (mul_le_mul_of_nonneg_left hs_lb hL_nn))

/-- Honest 1-step homogeneous Grönwall upper and seed-survival lower bounds:
if `0 ≤ η` and `‖y‖ ≤ L_trans * ‖x‖`, then
`‖x - η • y‖ ≤ (1 + η * L_trans) * ‖x‖` and `(1 - η * L_trans) * ‖x‖ ≤ ‖x - η • y‖`. -/
lemma witness_homogeneous_gronwall_one_step
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {η L_trans : ℝ} (x y : E) (hη : 0 ≤ η)
    (hy : ‖y‖ ≤ L_trans * ‖x‖) :
    ‖x - η • y‖ ≤ (1 + η * L_trans) * ‖x‖ ∧
      (1 - η * L_trans) * ‖x‖ ≤ ‖x - η • y‖ := by
  have hηy : ‖η • y‖ ≤ η * (L_trans * ‖x‖) := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]
    exact mul_le_mul_of_nonneg_left hy hη
  constructor
  · have htri : ‖x - η • y‖ ≤ ‖x‖ + ‖η • y‖ := norm_sub_le x (η • y)
    linarith
  · have hrev : ‖x‖ ≤ ‖x - η • y‖ + ‖η • y‖ := by
      simpa [sub_add_cancel] using norm_add_le (x - η • y) (η • y)
    linarith

/-- Projected 1-step homogeneous Grönwall bounds along `v - η • g` via `orthComplProj_properties`. -/
lemma witness_orthCompl_step_gronwall
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Submodule ℝ E) [U.HasOrthogonalProjection]
    {η L_trans : ℝ} (v g : E) (hη : 0 ≤ η)
    (hg : ‖Paper.Math.DynamicEoS.orthComplProj U g‖ ≤
      L_trans * ‖Paper.Math.DynamicEoS.orthComplProj U v‖) :
    ‖Paper.Math.DynamicEoS.orthComplProj U (v - η • g)‖ ≤
        (1 + η * L_trans) * ‖Paper.Math.DynamicEoS.orthComplProj U v‖ ∧
      (1 - η * L_trans) * ‖Paper.Math.DynamicEoS.orthComplProj U v‖ ≤
        ‖Paper.Math.DynamicEoS.orthComplProj U (v - η • g)‖ := by
  rw [(Paper.Math.DynamicEoS.orthComplProj_properties U).1, witness_orthComplProj_smul]
  exact witness_homogeneous_gronwall_one_step
    (Paper.Math.DynamicEoS.orthComplProj U v)
    (Paper.Math.DynamicEoS.orthComplProj U g) hη hg

/-- Elementary exponential upper bound `(1 + x) ^ N ≤ Real.exp (N * x)` for `0 ≤ 1 + x`. -/
lemma witness_one_add_pow_le_exp {x : ℝ} (hx : 0 ≤ 1 + x) (N : ℕ) :
    (1 + x) ^ N ≤ Real.exp ((N : ℝ) * x) := by
  have h1 : 1 + x ≤ Real.exp x := by linarith [Real.add_one_le_exp x]
  calc (1 + x) ^ N ≤ (Real.exp x) ^ N := pow_le_pow_left₀ hx h1 N
    _ = Real.exp ((N : ℝ) * x) := (Real.exp_nat_mul x N).symm

/-- Two-line witness helper for `htube_horizon_budget`: combines `T ≤ N`,
`N * (η * L_trans) ≤ M`, `Real.exp M ≤ E_cap`, `seed ≤ seed_cap`, and `E_cap * seed_cap ≤ δ_tube`
to prove `(1 + η * L_trans) ^ T * seed ≤ δ_tube`. -/
lemma witness_homogeneous_tube_budget_of_exp
    {η L_trans seed seed_cap δ_tube M E_cap : ℝ} {T N : ℕ}
    (hηL : 0 ≤ η * L_trans)
    (hseed_nn : 0 ≤ seed)
    (hseed_le : seed ≤ seed_cap)
    (hTN : T ≤ N)
    (hM : (N : ℝ) * (η * L_trans) ≤ M)
    (hE : Real.exp M ≤ E_cap)
    (hbudget : E_cap * seed_cap ≤ δ_tube) :
    (1 + η * L_trans) ^ T * seed ≤ δ_tube := by
  have hpow : (1 + η * L_trans) ^ T ≤ E_cap :=
    (pow_le_pow_right₀ (by linarith) hTN).trans
      ((witness_one_add_pow_le_exp (by linarith) N).trans
        ((Real.exp_le_exp.mpr hM).trans hE))
  have hE_nn : 0 ≤ E_cap := (Real.exp_pos M).le.trans hE
  exact (mul_le_mul hpow hseed_le hseed_nn hE_nn).trans hbudget

lemma witness_derivedNoisyStepLip_pos
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) :
    0 < arch.derivedNoisyStepLip :=
  lt_of_lt_of_le zero_lt_one (le_max_left _ _)

lemma witness_derivedNoisyStepLip_ball_bd
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (hη : 0 ≤ setting.opt.η)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hball : arch.InParamBall θ) :
    |arch.noisyMarginStepDiff θ B| ≤ setting.opt.η * arch.derivedNoisyStepLip := by
  have h0 : vanillaParamsToEuclid (euclidToVanillaParams (0 : VanillaParamSpace setting.model)) = 0 := by
    ext ⟨i, s⟩; cases s <;> rfl
  have hball' :
      ‖vanillaParamsToEuclid θ -
        vanillaParamsToEuclid (euclidToVanillaParams (0 : VanillaParamSpace setting.model))‖ ≤
        arch.R_par := by
    simpa [VanillaStageArchitecture.InParamBall, h0] using hball
  have hraw := vanillaSubsetMargin_step_abs_diff_le_on_ball setting arch.noisyPool
    arch.noisyPosClass arch.noisyNegClass
    (euclidToVanillaParams (0 : VanillaParamSpace setting.model))
    arch.hX_bd θ B hη hball'
  rw [h0, norm_zero, zero_add] at hraw
  dsimp only [VanillaStageArchitecture.noisyMarginStepDiff,
    VanillaStageArchitecture.m_noisy_of,
    VanillaStageArchitecture.derivedNoisyStepLip,
    VanillaStageArchitecture.derivedStepGradCap,
    VanillaStageArchitecture.R_x] at hraw ⊢
  exact hraw.trans (mul_le_mul_of_nonneg_left (le_max_right _ _) hη)

end
end
end Paper.CoherentFitting
