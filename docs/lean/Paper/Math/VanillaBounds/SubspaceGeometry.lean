module

public import Paper.Math.Core.Base
public import Paper.Math.DynamicEoS.SubspaceTubeHolonomy
import Mathlib.Tactic

/-!
# Paper.Math.VanillaBounds.SubspaceGeometry — Layer 0 Pure Static Stage Geometry

Pure static model/subspace/stage-coordinate definitions for `VanillaSetting` (`VanillaStageArchitecture`)
and pure `def`/`abbrev` observable projections (`w_unit`, `Δw_of`, `m_self_of`, `m_noisy_of`,
`InHorizonBall`, `derivedStepGradCap`, `r_loc`, `a_of`, `comm_perp_of`, `v_M_of`, `InStageTube`,
`InStageActive`, `stageMarginObs`, `derivedStageMarginCap`, `M_obs_max`).

Contains **zero** dynamics inequalities, **zero** initial-state (`t = 0`) conditions, and **zero**
standing assumptions — all assumptions live exclusively in Layer 1 (`Paper/Assumptions/A1..A4`).
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- First-layer input Euclidean space `ℝ^{d_in}` of `setting.model`. -/
abbrev VanillaInputEuclid (setting : VanillaSetting) : Type :=
  EuclideanSpace ℝ (Fin (setting.model.widths 0))

/-- Output logit Euclidean space `ℝ^{d_out}` of `setting.model`. -/
abbrev VanillaOutputEuclid (setting : VanillaSetting) : Type :=
  EuclideanSpace ℝ (Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))

/-- Finite dataset inputs `setting.data.X` lifted to `VanillaInputEuclid setting`. -/
def vanillaDatasetInputEuclid (setting : VanillaSetting)
    (u : Fin setting.data.n_samples) : VanillaInputEuclid setting :=
  WithLp.toLp 2 (setting.data.X u)

/-- Uniform empirical probability measure `p_i = 1 / n` on an `n`-sample dataset pool. -/
def uniformPoolProb (n : ℕ) : Fin n → ℝ :=
  fun _ => (n : ℝ)⁻¹

/-- Canonical stochastic 1-step operator wrapping `vanillaCESGDStep` for `prefixStochTraj`. -/
def vanillaStochStep (setting : VanillaSetting) :
    ℕ → VanillaParams setting.model →
      (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
      VanillaParams setting.model :=
  fun _ θ B => vanillaCESGDStep setting B θ

/-- Nonlinear symmetric 2-copy split coarse-logit perturbation for `act : VanillaActivation`
(`.relu` or `.tanh`) at split offset `dw` and input `x`. -/
def symmetricSplitCoarsePerturb
    {W V : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (act : VanillaActivation) (w_bar : W) (u_coarse v₀ Δv : V) (dw x : W) : ℝ :=
  let v₁ : V := (1 / 2 : ℝ) • v₀ + Δv
  let v₂ : V := (1 / 2 : ℝ) • v₀ - Δv
  inner ℝ u_coarse
    (act.eval (inner ℝ (w_bar + dw) x) • v₁ +
      act.eval (inner ℝ (w_bar - dw) x) • v₂ -
      act.eval (inner ℝ w_bar x) • v₀)

/-- **Pure Static Stage-Subspace Geometry (`VanillaStageArchitecture`)**:
Packages only static model/subspace/coordinate data: nested Kronecker subspaces
`U 0 ≤ U 1 ≤ ... ≤ U K`, copy multiplicity `2 ≤ k_copy`, operational horizon ball
`B(θ_ref, R_horizon)`, subspace-tube radii `δ_tube`, margin thresholds `(γ₀, γ_mem)`,
concrete layer/unit/split-pair/dataset-pool indices, and static dataset input bound `R_x`.
Contains **zero** dynamics inequalities and **zero** `t = 0` assumptions. -/
structure VanillaStageArchitecture (setting : VanillaSetting) (K : ℕ) where
  /-- Nested stage Kronecker subspaces `U 0 ≤ U 1 ≤ ... ≤ U K`. -/
  U : Fin (K + 1) → Submodule ℝ (VanillaParamSpace setting.model)
  h_nested : ∀ s : Fin K, U s.castSucc ≤ U s.succ
  /-- Number of replicated weight blocks per stage (`0 < p_blk`) and copy multiplicity `2 ≤ k_copy`. -/
  p_blk : ℕ
  hp_blk : 0 < p_blk
  k_copy : ℕ
  hk_copy : 2 ≤ k_copy
  /-- Stage gradient-feature dimension for discrete data-graph Poincaré analysis. -/
  d_feat : ℕ
  /-- Compact operational Euclidean horizon ball `B(θ_ref, R_horizon)`. -/
  θ_ref : VanillaParams setting.model
  R_horizon : ℝ
  hR_horizon_pos : 0 < R_horizon
  /-- Subspace-tube radii (`0 < δ_tube 0`, non-decreasing across nested stages) & splitting floor. -/
  δ_tube : Fin (K + 1) → ℝ
  hδ_tube0_pos : 0 < δ_tube 0
  hδ_tube_nn : ∀ m : Fin (K + 1), 0 ≤ δ_tube m
  hδ_tube_mono : ∀ s : Fin K, δ_tube s.castSucc ≤ δ_tube s.succ
  ε_split : Fin K → ℝ
  hε_split_pos : ∀ s : Fin K, 0 < ε_split s
  /-- Stage saturation margin `γ₀ > 0` and memorization threshold `γ_mem`. -/
  γ₀ : ℝ
  hγ₀_pos : 0 < γ₀
  γ_mem : ℝ
  /-- Layer subset for `r_loc = vanillaWeightSubFrobNorm setting.model rLocLayers θ`. -/
  rLocLayers : Finset (Fin (setting.model.depth + 1))
  h0_mem_rLocLayers : (0 : Fin (setting.model.depth + 1)) ∈ rLocLayers
  /-- Concrete first-layer unit row indices (`Fin k_copy ↪ Fin (widths 1)`) and coherent direction. -/
  unitIdx : Fin k_copy ↪ Fin (setting.model.widths 1)
  b_coh : VanillaInputEuclid setting
  hb_coh_pos : 0 < ‖b_coh‖
  /-- Stage copy layout (`StageCopyLayout`) aligned with `U s.castSucc`. -/
  layout : StageCopyLayout setting.model K p_blk k_copy
  hlayout_ℓ0 : ∀ s : Fin K, (layout.ℓ s).val = 0
  hlayout_U_sym : ∀ (s : Fin K), ∀ v ∈ U s.castSucc, ∀ (r : Fin p_blk) (j₁ j₂ : Fin k_copy),
    euclidLayerRowSlice setting.model 0 (layout.layer0CopyIdx hlayout_ℓ0 s r j₁) v =
      euclidLayerRowSlice setting.model 0 (layout.layer0CopyIdx hlayout_ℓ0 s r j₂) v
  /-- Static dataset input norm bound & symmetric-split geometry. -/
  R_x : ℝ
  hR_x_nn : 0 ≤ R_x
  hX_bd : ∀ u : Fin setting.data.n_samples, ‖vanillaDatasetInputEuclid setting u‖ ≤ R_x
  w_bar : Fin K → VanillaInputEuclid setting
  u_coarse : Fin K → VanillaOutputEuclid setting
  v₀ : Fin K → VanillaOutputEuclid setting
  Δv : Fin K → VanillaOutputEuclid setting
  horth_split : ∀ s : Fin K, inner ℝ (u_coarse s) (Δv s) = 0
  r_split : Fin K → ℝ
  hr_split_nn : ∀ s : Fin K, 0 ≤ r_split s
  /-- Concrete first-layer symmetric split pair `(j₁, j₂)` per stage (equated on `U s.castSucc`). -/
  splitPair : Fin K → Fin (setting.model.widths 1) × Fin (setting.model.widths 1)
  hsplitPair_sym : ∀ (s : Fin K), ∀ v ∈ U s.castSucc, ∀ (c : Fin (setting.model.widths 0)),
    (euclidToVanillaParams v 0).W (splitPair s).1 c =
      (euclidToVanillaParams v 0).W (splitPair s).2 c
  hδ_tube_split : ∀ s : Fin K, δ_tube s.castSucc ^ 2 ≤ 2 * r_split s ^ 2
  /-- Concrete clean & noisy dataset pools and class-pair indices. -/
  cleanPool : Fin K → Finset (Fin setting.data.n_samples)
  posClass : Fin K → Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))
  negClass : Fin K → Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))
  noisyPool : Finset (Fin setting.data.n_samples)
  noisyPosClass : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))
  noisyNegClass : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))

/-- Concrete first-layer unit weight slice `vanillaFirstLayerUnitWeight` at `arch.unitIdx j`. -/
abbrev VanillaStageArchitecture.w_unit
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (j : Fin arch.k_copy) (θ : VanillaParams setting.model) :
    VanillaInputEuclid setting :=
  vanillaFirstLayerUnitWeight setting (arch.unitIdx j) θ

/-- Concrete Phase-0 coherent gain `vanillaAGainLoc` along `arch.b_coh`. -/
abbrev VanillaStageArchitecture.a_gain_loc
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (j : Fin arch.k_copy) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) : ℝ :=
  vanillaAGainLoc setting arch.unitIdx arch.b_coh j θ B

/-- Concrete Phase-0 residual `vanillaXiLoc` orthogonal to `arch.b_coh`. -/
abbrev VanillaStageArchitecture.ξ_loc
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (j : Fin arch.k_copy) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) :
    VanillaInputEuclid setting :=
  vanillaXiLoc setting arch.unitIdx arch.b_coh j θ B

/-- Concrete symmetric first-layer pair half-difference `vanillaFirstLayerPairHalfDiff` at
`arch.splitPair s`. -/
abbrev VanillaStageArchitecture.Δw_of
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) :
    VanillaInputEuclid setting :=
  vanillaFirstLayerPairHalfDiff setting (arch.splitPair s).1 (arch.splitPair s).2 θ

/-- Concrete first-layer pair half-difference mini-batch gradient at `arch.splitPair s`. -/
abbrev VanillaStageArchitecture.g_Δw_of
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) :
    VanillaInputEuclid setting :=
  (1 / 2 : ℝ) •
    (vanillaFirstLayerUnitGrad setting (arch.splitPair s).1 B θ -
      vanillaFirstLayerUnitGrad setting (arch.splitPair s).2 B θ)

/-- Concrete subset-averaged clean logit margin `vanillaSubsetMargin` on `(cleanPool s, posClass s, negClass s)`. -/
abbrev VanillaStageArchitecture.m_self_of
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) : ℝ :=
  vanillaSubsetMargin setting (arch.cleanPool s) (arch.posClass s) (arch.negClass s) θ

/-- Concrete subset-averaged noisy logit margin `vanillaSubsetMargin` on `(noisyPool, noisyPosClass, noisyNegClass)`. -/
abbrev VanillaStageArchitecture.m_noisy_of
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ : VanillaParams setting.model) : ℝ :=
  vanillaSubsetMargin setting arch.noisyPool arch.noisyPosClass arch.noisyNegClass θ

/-- Operational Euclidean horizon ball `‖θ_E - θ_ref_E‖ ≤ R_horizon`. -/
def VanillaStageArchitecture.InHorizonBall
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ : VanillaParams setting.model) : Prop :=
  ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid arch.θ_ref‖ ≤ arch.R_horizon

/-- Derived arbitrary-depth Euclidean mini-batch CE gradient norm cap on `InHorizonBall`,
computed directly from `θ_ref`, `R_horizon`, and dataset input bound `R_x` via
`vanillaBallGradBound`. -/
def VanillaStageArchitecture.derivedStepGradCap
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) : ℝ :=
  vanillaBallGradBound setting arch.θ_ref arch.R_horizon arch.R_x

/-- Concrete `r_loc` observable: weight-subblock Frobenius norm on `arch.rLocLayers`. -/
abbrev VanillaStageArchitecture.r_loc
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ : VanillaParams setting.model) : ℝ :=
  vanillaWeightSubFrobNorm setting.model arch.rLocLayers θ

/-- Derived 1-step `r_loc` envelope constant `G_env := derivedStepGradCap`. -/
abbrev VanillaStageArchitecture.G_env
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) : ℝ :=
  arch.derivedStepGradCap

/-- Concrete CC allocation `vanillaCCAlloc` derived from `arch.layout`. -/
abbrev VanillaStageArchitecture.a_of
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) (r : Fin arch.p_blk) :
    Fin arch.k_copy → ℝ :=
  vanillaCCAlloc setting arch.layout s θ r

/-- Concrete centered normal-complement commutator row slice `vanillaCommPerp`. -/
abbrev VanillaStageArchitecture.comm_perp_of
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (r : Fin arch.p_blk) (j : Fin arch.k_copy) :
    VanillaInputEuclid setting :=
  vanillaCommPerp setting (arch.layout.layer0CopyIdx arch.hlayout_ℓ0) s θ B₁ B₂ r j

/-- Concrete logit Jacobian column slice `vanillaLogitJacobianCol`. -/
abbrev VanillaStageArchitecture.v_M_of
    {setting : VanillaSetting} {K : ℕ}
    (_arch : VanillaStageArchitecture setting K)
    (θ : VanillaParams setting.model)
    (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))) :
    VanillaParamSpace setting.model :=
  vanillaLogitJacobianCol setting θ j

/-- Stage-`s` subspace orthogonal-complement tube
`‖orthComplProj (U s.castSucc) θ_E‖ ≤ δ_tube s.castSucc`. -/
def VanillaStageArchitecture.InStageTube
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) : Prop :=
  ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
    arch.δ_tube s.castSucc

/-- Combined stage-`s` active operational domain `InHorizonBall θ ∧ InStageTube s θ`. -/
def VanillaStageArchitecture.InStageActive
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) : Prop :=
  arch.InHorizonBall θ ∧ arch.InStageTube s θ

/-- Derived transverse leakage cap `leak_trans s := derivedStepGradCap` on `InHorizonBall`. -/
abbrev VanillaStageArchitecture.leak_trans
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (_s : Fin K) : ℝ :=
  arch.derivedStepGradCap

/-- Point-local stage margin observable `m_self_of s θ + avg_u Δf_coarse(Δw_of s θ, X u)`. -/
def VanillaStageArchitecture.stageMarginObs
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) : ℝ :=
  arch.m_self_of s θ +
    (∑ u : Fin setting.data.n_samples,
      symmetricSplitCoarsePerturb setting.model.activation (arch.w_bar s)
        (arch.u_coarse s) (arch.v₀ s) (arch.Δv s)
        (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u)) /
    (setting.data.n_samples : ℝ)

/-- Derived ball+tube upper cap on `stageMarginObs s θ`, proved from
`vanillaSubsetMargin_abs_le_on_ball` and `tanh`/`relu` coarse-interference bounds. -/
def VanillaStageArchitecture.derivedStageMarginCap
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) : ℝ :=
  2 * Real.sqrt (vanillaFwdSqBound (‖vanillaParamsToEuclid arch.θ_ref‖ + arch.R_horizon) arch.R_x
      (setting.model.depth + 1)) +
    match setting.model.activation with
    | .tanh => (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * (arch.r_split s) ^ 2 * arch.R_x ^ 2
    | .relu => (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * arch.r_split s * arch.R_x

/-- Derived active observable ceiling `M_obs_max s := max γ₀ (derivedStageMarginCap s)`. -/
def VanillaStageArchitecture.M_obs_max
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) : ℝ :=
  max arch.γ₀ (arch.derivedStageMarginCap s)

/-- Concrete 1-step noisy-margin increment `m_noisy(step B θ) - m_noisy(θ)`. -/
def VanillaStageArchitecture.noisyMarginStepDiff
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) : ℝ :=
  arch.m_noisy_of (vanillaCESGDStep setting B θ) - arch.m_noisy_of θ

/-- Unconditional Layer-0 1-step noisy-margin Lipschitz cap on `InHorizonBall`, derived from
`vanillaSubsetMargin_step_abs_diff_le_on_ball` (floored at `1` so `0 < derivedNoisyStepLip`). -/
def VanillaStageArchitecture.derivedNoisyStepLip
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) : ℝ :=
  max 1
    (2 *
      vanillaLogitLipBound setting.model
        (‖vanillaParamsToEuclid arch.θ_ref‖ + arch.R_horizon +
          setting.opt.η * arch.derivedStepGradCap)
        arch.R_x *
      arch.derivedStepGradCap)

end
end
end Paper.CoherentFitting
