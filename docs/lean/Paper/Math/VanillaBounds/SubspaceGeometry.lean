module

public import Paper.Math.Core.Base
public import Paper.Math.DynamicEoS.SubspaceTubeHolonomy
public import Paper.Math.VanillaBounds.StagePartition
import Mathlib.Tactic

/-!
# Paper.Math.VanillaBounds.SubspaceGeometry — Layer 0 Pure Static Stage Geometry

Pure static model/subspace/stage-coordinate definitions for `VanillaSetting` (`VanillaStageArchitecture`)
built on `StagePartitionChain`, origin-centered macro parameter ball `R_par`, and directed
forward-invariant corridor `StageCorridor` (`InParamBall ∧ InStageTube ∧ InForwardCone`), together
with pure `def`/`abbrev` observable projections (`w_unit`, `Δw_of`, `m_self_of`, `m_noisy_of`,
`derivedStepGradCap`, `r_loc`, `a_of`, `comm_perp_of`, `v_M_of`, `stageMarginObs`,
`derivedStageMarginCap`, `M_obs_max`, `noisyMarginStepDiff`, `derivedNoisyStepLip`) and
unconditional permutation-equivariance lemmas (`arch_hv_M_sym_inv`,
`arch_orthComplProj_grad_proj_eq_zero`).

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

export Paper.Vanilla (VanillaInputEuclid VanillaOutputEuclid vanillaDatasetInputEuclid)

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
Packages only static model/subspace/coordinate data: combinatorial permutation chain `chain`
(inducing nested Kronecker subspaces `U 0 ≤ U 1 ≤ ... ≤ U K`), copy multiplicity `2 ≤ k_copy`,
origin-centered macro parameter ball radius `R_par > 0`, directed forward-invariant cone
`InForwardCone`, subspace-tube radii `δ_tube`, margin thresholds `(γ₀, γ_mem)`, and concrete
layer/unit/split-pair/dataset-pool indices.
Contains **zero** dynamics inequalities and **zero** `t = 0` assumptions. -/
structure VanillaStageArchitecture (setting : VanillaSetting) (K : ℕ) where
  /-- Combinatorial chain of hidden-unit permutation families inducing `U 0 ≤ ... ≤ U K`. -/
  chain : StagePartitionChain setting.model K
  /-- Number of replicated weight blocks per stage (`0 < p_blk`) and copy multiplicity `2 ≤ k_copy`. -/
  p_blk : ℕ
  hp_blk : 0 < p_blk
  k_copy : ℕ
  hk_copy : 2 ≤ k_copy
  /-- Stage gradient-feature dimension and static linear projection from parameter gradients
  `-vanillaSampleCEGrad` into `ℝ^{d_feat}` for discrete data-graph Poincaré analysis. -/
  d_feat : ℕ
  featProj : Fin K → VanillaParamSpace setting.model →ₗ[ℝ] EuclideanSpace ℝ (Fin d_feat)
  /-- Origin-centered macro parameter ball radius `‖θ_E‖ ≤ R_par` (for smoothness & Lipschitz bounds). -/
  R_par : ℝ
  hR_par_pos : 0 < R_par
  /-- Directed forward-invariant alignment cone per stage. -/
  InForwardCone : Fin K → VanillaParams setting.model → Prop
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
  /-- Stage copy layout (`StageCopyLayout`) aligned with `chain.perms s.castSucc`. -/
  layout : StageCopyLayout setting.model K p_blk k_copy
  hlayout_ℓ0 : ∀ s : Fin K, (layout.ℓ s).val = 0
  hlayout_perm : ∀ (s : Fin K) (r : Fin p_blk) (j₁ j₂ : Fin k_copy),
    ∃ π ∈ chain.perms s.castSucc,
      hiddenLayerPerm π 1 (layout.layer0CopyIdx hlayout_ℓ0 s r j₁) =
        layout.layer0CopyIdx hlayout_ℓ0 s r j₂
  /-- Symmetric-split coarse-feature geometry. -/
  w_bar : Fin K → VanillaInputEuclid setting
  u_coarse : Fin K → VanillaOutputEuclid setting
  v₀ : Fin K → VanillaOutputEuclid setting
  Δv : Fin K → VanillaOutputEuclid setting
  horth_split : ∀ s : Fin K, inner ℝ (u_coarse s) (Δv s) = 0
  /-- Concrete first-layer symmetric split pair `(j₁, j₂)` per stage, paired by `chain.perms s.castSucc`. -/
  splitPair : Fin K → Fin (setting.model.widths 1) × Fin (setting.model.widths 1)
  hsplitPair_perm : ∀ s : Fin K,
    ∃ π ∈ chain.perms s.castSucc,
      hiddenLayerPerm π 1 (splitPair s).1 = (splitPair s).2
  /-- Concrete clean & noisy dataset pools and class-pair indices. -/
  cleanPool : Fin K → Finset (Fin setting.data.n_samples)
  posClass : Fin K → Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))
  negClass : Fin K → Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))
  noisyPool : Finset (Fin setting.data.n_samples)
  noisyPosClass : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))
  noisyNegClass : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))

/-! ## Derived Subspaces, Dataset Norm Bound, Split Radius & Symmetry Lemmas -/

/-- Nested stage Kronecker subspace `U m = Fix(chain.perms m)`. -/
def VanillaStageArchitecture.U
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (m : Fin (K + 1)) :
    Submodule ℝ (VanillaParamSpace setting.model) :=
  arch.chain.U m

/-- Nesting `U s.castSucc ≤ U s.succ` derived from `arch.chain`. -/
lemma VanillaStageArchitecture.h_nested
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) :
    arch.U s.castSucc ≤ arch.U s.succ :=
  arch.chain.h_nested s

/-- Computed dataset input Euclidean norm bound `R_x := setting.R_x`. -/
def VanillaStageArchitecture.R_x
    {setting : VanillaSetting} {K : ℕ}
    (_arch : VanillaStageArchitecture setting K) : ℝ :=
  setting.R_x

lemma VanillaStageArchitecture.hR_x_nn
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) :
    0 ≤ arch.R_x :=
  setting.R_x_nonneg

lemma VanillaStageArchitecture.hX_bd
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (u : Fin setting.data.n_samples) :
    ‖vanillaDatasetInputEuclid setting u‖ ≤ arch.R_x :=
  setting.dataset_input_norm_le_R_x u

/-- Computed split-pair radius `r_split s := δ_tube s.castSucc / √2`. -/
def VanillaStageArchitecture.r_split
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) : ℝ :=
  arch.δ_tube s.castSucc / Real.sqrt 2

lemma VanillaStageArchitecture.hr_split_nn
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) :
    0 ≤ arch.r_split s :=
  div_nonneg (arch.hδ_tube_nn s.castSucc) (Real.sqrt_nonneg 2)

lemma VanillaStageArchitecture.hδ_tube_split
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) :
    arch.δ_tube s.castSucc ^ 2 ≤ 2 * arch.r_split s ^ 2 := by
  unfold VanillaStageArchitecture.r_split
  rw [div_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  ring_nf
  exact le_rfl

/-- Derived row-slice equality across layout copies on `arch.U s.castSucc`. -/
lemma VanillaStageArchitecture.hlayout_U_sym
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (v : VanillaParamSpace setting.model) (hv : v ∈ arch.U s.castSucc)
    (r : Fin arch.p_blk) (j₁ j₂ : Fin arch.k_copy) :
    euclidLayerRowSlice setting.model 0 (arch.layout.layer0CopyIdx arch.hlayout_ℓ0 s r j₁) v =
      euclidLayerRowSlice setting.model 0 (arch.layout.layer0CopyIdx arch.hlayout_ℓ0 s r j₂) v :=
  euclidLayerRowSlice_layer0_eq_of_mem_permFixedSubspace hv (arch.hlayout_perm s r j₁ j₂)

/-- Derived row equality for `arch.splitPair s` on `arch.U s.castSucc`. -/
lemma VanillaStageArchitecture.hsplitPair_sym
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (v : VanillaParamSpace setting.model) (hv : v ∈ arch.U s.castSucc)
    (c : Fin (setting.model.widths 0)) :
    (euclidToVanillaParams v 0).W (arch.splitPair s).1 c =
      (euclidToVanillaParams v 0).W (arch.splitPair s).2 c :=
  layer0_row_eq_of_mem_permFixedSubspace hv (arch.hsplitPair_perm s) c

/-! ## Pure Static Observables & Directed Corridor Domains -/

/-- Concrete per-sample stage gradient feature `g_pool_of s θ u`, defined directly from the
real backpropagation gradient `-vanillaSampleCEGrad setting u θ` via static projection `featProj`. -/
def VanillaStageArchitecture.g_pool_of
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model)
    (u : Fin setting.data.n_samples) : EuclideanSpace ℝ (Fin arch.d_feat) :=
  arch.featProj s (-vanillaParamsToEuclid (vanillaSampleCEGrad setting u θ))

/-- Concrete stage symmetry-breaking seed observable
`s_pos_of s θ := ‖orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖`,
defined as the full-network transverse distance from the symmetric subspace `arch.U s.castSucc`. -/
def VanillaStageArchitecture.s_pos_of
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) : ℝ :=
  ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖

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

/-- Origin-centered macro parameter norm ball `‖θ_E‖ ≤ R_par`. -/
def VanillaStageArchitecture.InParamBall
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ : VanillaParams setting.model) : Prop :=
  ‖vanillaParamsToEuclid θ‖ ≤ arch.R_par

/-- Stage-`s` subspace orthogonal-complement tube
`‖orthComplProj (U s.castSucc) θ_E‖ ≤ δ_tube s.castSucc`. -/
def VanillaStageArchitecture.InStageTube
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) : Prop :=
  ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
    arch.δ_tube s.castSucc

/-- Directed stage-`s` operational corridor: `InParamBall θ ∧ InStageTube s θ ∧ InForwardCone s θ`. -/
def VanillaStageArchitecture.StageCorridor
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) : Prop :=
  arch.InParamBall θ ∧ arch.InStageTube s θ ∧ arch.InForwardCone s θ

/-- Stage-`s` active operational domain alias for `StageCorridor`. -/
abbrev VanillaStageArchitecture.InStageActive
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) : Prop :=
  arch.StageCorridor s θ

/-- Derived arbitrary-depth Euclidean mini-batch CE gradient norm cap on `InParamBall`,
computed directly from `0`, `R_par`, and `setting.R_x` via `vanillaBallGradBound`. -/
def VanillaStageArchitecture.derivedStepGradCap
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) : ℝ :=
  vanillaBallGradBound setting (euclidToVanillaParams 0) arch.R_par setting.R_x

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

/-- Derived transverse leakage cap `leak_trans s := derivedStepGradCap` on `InParamBall`. -/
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
  2 * Real.sqrt (vanillaFwdSqBound arch.R_par arch.R_x (setting.model.depth + 1)) +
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

/-- Unconditional Layer-0 1-step noisy-margin Lipschitz cap on `InParamBall`, derived from
`vanillaSubsetMargin_step_abs_diff_le_on_ball` (floored at `1` so `0 < derivedNoisyStepLip`). -/
def VanillaStageArchitecture.derivedNoisyStepLip
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) : ℝ :=
  max 1
    (2 *
      vanillaLogitLipBound setting.model
        (arch.R_par + setting.opt.η * arch.derivedStepGradCap)
        arch.R_x *
      arch.derivedStepGradCap)

/-! ## Unconditional Equivariance Lemmas on `VanillaStageArchitecture` -/

/-- Unconditional permutation-equivariance invariance of the logit-Jacobian column `v_M_of`
evaluated at the orthogonal projection onto `arch.U m`. -/
lemma VanillaStageArchitecture.arch_hv_M_sym_inv
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (m : Fin (K + 1)) (v : VanillaParamSpace setting.model)
    (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))) :
    arch.v_M_of (euclidToVanillaParams ((arch.U m).starProjection v)) j ∈ arch.U m :=
  vanillaLogitJacobianCol_proj_mem_permFixedSubspace setting (arch.chain.perms m) v j

/-- Unconditional vanishing of the transverse mini-batch CE gradient on `arch.U m`:
`P_{U_m}^⊥ g(P_{U_m} v) = 0`. -/
lemma VanillaStageArchitecture.arch_orthComplProj_grad_proj_eq_zero
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (m : Fin (K + 1))
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (v : VanillaParamSpace setting.model) :
    Paper.Math.DynamicEoS.orthComplProj (arch.U m)
      (vanillaEuclidMiniBatchCEGrad setting B ((arch.U m).starProjection v)) = 0 :=
  orthComplProj_vanillaEuclidMiniBatchCEGrad_proj_eq_zero setting (arch.chain.perms m) B v

end
end
end Paper.CoherentFitting
