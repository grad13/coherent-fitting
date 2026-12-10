module

public import Paper.Assumptions.A4.Phase0SNR
public import Paper.Assumptions.A4.DataGraphPoincare
public import Paper.Assumptions.A4.CrossStageRetention
public import Paper.Assumptions.A4.LocalStepDynamics
public import Paper.Math.Kronecker.AlignmentAndWarmup
public import Paper.Math.Splitting.KronDoubleSuppression
public import Paper.Math.Splitting.MicroscopicDischarges

/-!
# Paper.Assumptions.A4.DataLaplacian — Standing Assumption (A4)

Combines `Phase0SNR` (A4a), `DataGraphPoincare` (A4b), and `CrossStageRetention` (A4c) with only
**7** horizon/dilution fields (`δ_stage`, `hδ_stage_pos`, `hTwarm_ball_budget`,
`hball_horizon_budget`, `htube_horizon_budget`, `hnoisy_exp_dilution`, `hpool_capacity`).
Stage step counts `N_stage`, cumulative horizon `cumSteps`/`totalSteps`, and noisy-tail parameters
`β_noisy`/`δ_noisy` are all derived as pure `def`s. Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Canonical cumulative stage step index `T_cum(k)` defined recursively from drift & Azuma
confidence requirements (pure `def`, eliminating `N_stage`, `hN_drift`, `hN_conf` from A4). -/
def canonicalCumSteps
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ₀ : VanillaParams setting.model)
    (G_stage β_s κ_pre : Fin K → ℝ) (δ_stage : ℝ) : ℕ → ℕ
  | 0 => 0
  | k + 1 =>
      let T_prev := canonicalCumSteps arch θ₀ G_stage β_s κ_pre δ_stage k
      if hk : k < K then
        let s : Fin K := ⟨k, hk⟩
        let m_low : ℝ := arch.stageMarginObs s θ₀ - (T_prev : ℝ) * (setting.opt.η * κ_pre s)
        let n_drift := Paper.Math.Splitting.Multistage.discreteStageStepCount
          arch.γ₀ setting.opt.η m_low (β_s s / 4)
        let n_conf := Nat.ceil
          (2 * (setting.opt.η * G_stage s) ^ 2 * Real.log (1 / δ_stage) /
            (setting.opt.η * (β_s s / 4)) ^ 2)
        T_prev + max n_drift n_conf
      else T_prev

/-- Canonical per-stage step count `N_stage s = max n_drift n_conf` (pure `def`). -/
def canonicalStageStepCount
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ₀ : VanillaParams setting.model)
    (G_stage β_s κ_pre : Fin K → ℝ) (δ_stage : ℝ) (s : Fin K) : ℕ :=
  let T_prev := canonicalCumSteps arch θ₀ G_stage β_s κ_pre δ_stage s.val
  let m_low : ℝ := arch.stageMarginObs s θ₀ - (T_prev : ℝ) * (setting.opt.η * κ_pre s)
  let n_drift := Paper.Math.Splitting.Multistage.discreteStageStepCount
    arch.γ₀ setting.opt.η m_low (β_s s / 4)
  let n_conf := Nat.ceil
    (2 * (setting.opt.η * G_stage s) ^ 2 * Real.log (1 / δ_stage) /
      (setting.opt.η * (β_s s / 4)) ^ 2)
  max n_drift n_conf

/-- **Standing Assumption (A4): Data-Graph Laplacian, Double-Suppression SNR, Cross-Stage
Retention & Stochastic `1 / n_samples` Private Dilution**:
Extends `Phase0SNR` (6), `DataGraphPoincare` (18), and `CrossStageRetention` (18) with only 7
horizon/dilution fields; `N_stage`, `β_noisy`, and `δ_noisy` are pure `def`s. -/
structure StandingAssumption4_DataLaplacian
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    extends
      Phase0SNR setting arch A3,
      DataGraphPoincare setting arch,
      CrossStageRetention setting arch A1 A3,
      LocalStepDynamics setting arch A1 A3 u_dir g_pool g_self κ_pre L_trans L_M where
  /-- Per-stage Azuma–Hoeffding failure budget `0 < δ_stage`. -/
  δ_stage : ℝ
  hδ_stage_pos : 0 < δ_stage
  /-- Tight 1-step Euclidean gradient-norm cap on `arch.InHorizonBall` (replaces coarse
  `derivedStepGradCap` so finite `O(1)` step sizes & `O(1)` margin growth are not crushed). -/
  G_ball : ℝ
  hG_ball_bd : ∀ (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InHorizonBall θ →
    ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤ G_ball
  /-- 1-step transverse `U_s^⊥` contraction rate `μ_trans ≥ 0` and transverse leakage `G_trans`.
  When `μ_trans > 0` and `G_trans ≤ μ_trans * δ_tube`, tube residence holds inductively for
  arbitrarily large horizons `T`; when `μ_trans = 0`, transverse separation `G_trans ≪ G_ball`
  or the finite-sum fallback applies. -/
  μ_trans : Fin K → ℝ
  G_trans : Fin K → ℝ
  hμ_trans_nn : ∀ s : Fin K, 0 ≤ μ_trans s
  hη_μ_trans_le1 : ∀ s : Fin K, setting.opt.η * μ_trans s ≤ 1
  htube_step_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InStageActive s θ →
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
        (vanillaParamsToEuclid (vanillaCESGDStep setting B θ))‖ ≤
      (1 - setting.opt.η * μ_trans s) *
        ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ +
        setting.opt.η * G_trans s
  /-- Tight 1-step noisy-margin increment cap on `arch.InHorizonBall` (replaces coarse
  `derivedNoisyStepLip` in `hnoisy_exp_dilution`, `hpool_capacity`, and `δ_noisy`). -/
  L_noisy_ball : ℝ
  hL_noisy_ball_pos : 0 < L_noisy_ball
  hL_noisy_ball_bd : ∀ (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InHorizonBall θ →
    |arch.noisyMarginStepDiff θ B| ≤ setting.opt.η * L_noisy_ball
  /-- Operational-ball horizon stay budgets anchored at `θ₀` using tight `G_ball`. -/
  hTwarm_ball_budget :
    let T_warm_max : ℕ :=
      Paper.Ch1.warmupHorizon (arch.r_loc θ₀) A3.r_act setting.opt.η
        a_min ‖arch.b_coh‖ ξ_bar A3.γ_target
    ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
      (T_warm_max : ℝ) * (setting.opt.η * G_ball) ≤ arch.R_horizon
  hball_horizon_budget :
    ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
      ((canonicalCumSteps arch θ₀ G_stage β_s κ_pre δ_stage K + 2 : ℕ) : ℝ) *
        (setting.opt.η * G_ball) ≤
      arch.R_horizon
  /-- Stage-tube stay condition: either horizon-independent transverse self-stabilization
  (`G_trans s ≤ μ_trans s * δ_tube`) or finite-horizon transverse separation (`G_trans ≪ G_ball`). -/
  htube_horizon_budget : ∀ s : Fin K,
    (G_trans s ≤ μ_trans s * arch.δ_tube s.castSucc ∧
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ ≤
        arch.δ_tube s.castSucc) ∨
    (0 ≤ G_trans s ∧
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ +
        ((canonicalCumSteps arch θ₀ G_stage β_s κ_pre δ_stage K + 2 : ℕ) : ℝ) *
          (setting.opt.η * G_trans s) ≤
        arch.δ_tube s.castSucc)
  /-- Stochastic `1 / setting.data.n_samples` batch-expectation private dilution & pool capacity. -/
  hnoisy_exp_dilution : ∀ (θ : VanillaParams setting.model),
    arch.InHorizonBall θ →
    (∑ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B *
        arch.noisyMarginStepDiff θ B) ≤
      setting.opt.η * (L_noisy_ball / (setting.data.n_samples : ℝ))
  hpool_capacity :
    2 * ((canonicalCumSteps arch θ₀ G_stage β_s κ_pre δ_stage K : ℕ) : ℝ) *
        (setting.opt.η * L_noisy_ball) <
      (setting.data.n_samples : ℝ) * (arch.γ_mem - arch.m_noisy_of θ₀)

/-- Derived canonical stage step count `N_stage s`. -/
def StandingAssumption4_DataLaplacian.N_stage
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) (s : Fin K) : ℕ :=
  canonicalStageStepCount arch θ₀ A4.G_stage A4.β_s A4.κ_pre A4.δ_stage s

/-- Cumulative stage boundary step index `T_cum k = canonicalCumSteps ... k`. -/
def StandingAssumption4_DataLaplacian.cumSteps
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) (k : ℕ) : ℕ :=
  canonicalCumSteps arch θ₀ A4.G_stage A4.β_s A4.κ_pre A4.δ_stage k

/-- Total `K`-stage coherent-fitting horizon `T_total = cumSteps K`. -/
def StandingAssumption4_DataLaplacian.totalSteps
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) : ℕ :=
  A4.cumSteps K

/-- Composable stage-tube stay invariant supporting both horizon-independent self-stabilization
(`G_trans s ≤ μ_trans s * δ_tube`) and finite-horizon transverse separation. -/
def StandingAssumption4_DataLaplacian.TubeStayInv
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) (step_idx : ℕ) (θ : VanillaParams setting.model) : Prop :=
  if (A4.G_trans s ≤ A4.μ_trans s * arch.δ_tube s.castSucc ∧
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ ≤
        arch.δ_tube s.castSucc)
  then arch.InStageTube s θ
  else
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ +
        (step_idx : ℝ) * (setting.opt.η * A4.G_trans s)

/-- Derived `1 / n_samples` noisy-margin drift cap `β_noisy = L_noisy_ball / n_samples`. -/
def StandingAssumption4_DataLaplacian.β_noisy
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) : ℝ :=
  A4.L_noisy_ball / (setting.data.n_samples : ℝ)

/-- Derived Azuma–Hoeffding noisy-memorization failure bound `δ_noisy`. -/
def StandingAssumption4_DataLaplacian.δ_noisy
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) : ℝ :=
  if A4.totalSteps = 0 then 0
  else
    let Δ_noisy : ℝ :=
      (arch.γ_mem - arch.m_noisy_of θ₀) -
        (A4.totalSteps : ℝ) * (setting.opt.η * A4.β_noisy)
    Real.exp
      (-(Δ_noisy ^ 2 /
        (2 * (A4.totalSteps : ℝ) * (setting.opt.η * A4.L_noisy_ball) ^ 2)))

/-- Concrete `VanillaActivation` (`.relu` or `.tanh`) cross-stage interference rate `κ_ret`
evaluated directly on `setting.data.X`. -/
def StandingAssumption4_DataLaplacian.concreteKappaRet
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) (s : Fin K) : ℝ :=
  Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet setting.model.activation
    (arch.w_bar s) (vanillaDatasetInputEuclid setting)
    (inner ℝ (arch.u_coarse s) (arch.v₀ s))
    (arch.r_split s) (A4.G_Δ s) arch.R_x

/-- Point-local 1-step directional mini-batch margin increment at `(θ, B)`. -/
def StandingAssumption4_DataLaplacian.localMarginIncrement
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) : ℝ :=
  setting.opt.η *
    inner ℝ (A4.u_dir s)
      ((1 / (setting.opt.batchSize : ℝ)) •
        ∑ r : Fin setting.opt.batchSize, A4.g_pool s θ (B r))

/-- Derived 1-step sub-Gaussian half-width `R_step s = η * G_stage s > 0` (`‖u_dir s‖ ≤ 1`). -/
def StandingAssumption4_DataLaplacian.stepSubGaussianRadius
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) (s : Fin K) : ℝ :=
  setting.opt.η * A4.G_stage s

/-- Stage-`s` guaranteed entry margin floor `stageMarginObs s θ₀ - T_cum(s) * η * κ_pre s`. -/
def StandingAssumption4_DataLaplacian.stageEntryFloor
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) (s : Fin K) : ℝ :=
  arch.stageMarginObs s θ₀ - (A4.cumSteps s.val : ℝ) * (setting.opt.η * A4.κ_pre s)

end
end
end Paper.CoherentFitting
