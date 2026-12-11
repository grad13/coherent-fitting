module

public import Paper.Assumptions.A4.Phase0SNR
public import Paper.Assumptions.A4.DataGraphPoincare
public import Paper.Assumptions.A4.CrossStageRetention
public import Paper.Assumptions.A4.CorridorAlignment
public import Paper.Math.Kronecker.AlignmentAndWarmup
public import Paper.Math.Splitting.KronDoubleSuppression
public import Paper.Math.Splitting.MicroscopicDischarges

/-!
# Paper.Assumptions.A4.DataLaplacian — Standing Assumption (A4)

Combines `Phase0SNR` (A4a, 6 fields), `DataGraphPoincare` (A4b, 11 fields), `CrossStageRetention`
(A4c, 8 fields), and `CorridorAlignment` (A4d, 20 fields) with **11** horizon stay, homogeneous
Grönwall thin-tube residence, cone drift budget, and affine noisy-dilution fields (56 fields total in A4;
**zero** `HasFDerivAt`, **zero** `grad_m*`/`L_m*`, **zero** fake `μ_trans`/`G_trans`,
**zero** `vanillaCESGDStep` in `Phase0SNR` / `G_Δ` / `L_trans` / `G_corridor`).

Stage step counts `N_stage`, cumulative horizon `cumSteps`/`totalSteps`, homogeneous Grönwall
invariant `TubeStayInv`, noisy-tail parameters `β_noisy`/`δ_noisy`, first-exit cone failure bound
`δ_corridor`, and barrier retention excursion tail `δ_ret` are all derived as pure `def`s.
Contains **zero** proofs.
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
    (m_entry : Fin K → ℝ)
    (β_s κ_hit : Fin K → ℝ) (δ_stage : ℝ) : ℕ → ℕ
  | 0 => 0
  | k + 1 =>
      let T_prev := canonicalCumSteps arch m_entry β_s κ_hit δ_stage k
      if hk : k < K then
        let s : Fin K := ⟨k, hk⟩
        let m_low : ℝ := m_entry s
        let n_drift := Paper.Math.Splitting.Multistage.discreteStageStepCount
          arch.γ₀ setting.opt.η m_low (β_s s / 2)
        let n_conf := Nat.ceil
          (2 * (setting.opt.η * κ_hit s) ^ 2 * Real.log (1 / δ_stage) /
            ((setting.opt.batchSize : ℝ) * (setting.opt.η * (β_s s / 2)) ^ 2))
        T_prev + max n_drift n_conf
      else T_prev

/-- Canonical per-stage step count `N_stage s = max n_drift n_conf` (pure `def`). -/
def canonicalStageStepCount
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (m_entry : Fin K → ℝ)
    (β_s κ_hit : Fin K → ℝ) (δ_stage : ℝ) (s : Fin K) : ℕ :=
  let m_low : ℝ := m_entry s
  let n_drift := Paper.Math.Splitting.Multistage.discreteStageStepCount
    arch.γ₀ setting.opt.η m_low (β_s s / 2)
  let n_conf := Nat.ceil
    (2 * (setting.opt.η * κ_hit s) ^ 2 * Real.log (1 / δ_stage) /
      ((setting.opt.batchSize : ℝ) * (setting.opt.η * (β_s s / 2)) ^ 2))
  max n_drift n_conf

/-- **Standing Assumption (A4): Data-Graph Laplacian, Double-Suppression SNR, Cross-Stage
Retention, Stochastic Cone First-Exit & `1 / n_samples` Private Dilution**:
Extends `Phase0SNR` (6), `DataGraphPoincare` (11), `CrossStageRetention` (8), and
`CorridorAlignment` (20) with 11 horizon/cone-drift/dilution fields (56 fields total); `N_stage`,
`cumSteps`, `totalSteps`, `TubeStayInv`, `β_noisy`, `δ_noisy`, `δ_corridor`, and `δ_ret` are pure `def`s. -/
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
      CorridorAlignment setting arch θ₀ u_dir M_buf μ_ret where
  /-- Per-stage Azuma–Hoeffding failure budget `0 < δ_stage`. -/
  δ_stage : ℝ
  hδ_stage_pos : 0 < δ_stage
  /-- Macro origin-centered ball horizon stay budgets (`‖θ_E‖ ≤ R_par`) using tight `G_corridor_sup`. -/
  hTwarm_ball_budget :
    let T_warm_max : ℕ :=
      Paper.Ch1.warmupHorizon (arch.r_loc θ₀) A3.r_act setting.opt.η
        a_min ‖arch.b_coh‖ ξ_bar A3.γ_target
    ‖vanillaParamsToEuclid θ₀‖ +
      (T_warm_max : ℝ) * (setting.opt.η * arch.G_corridor_sup) ≤ arch.R_par
  hball_horizon_budget :
    ‖vanillaParamsToEuclid θ₀‖ +
      ((canonicalCumSteps arch m_entry β_s (fun s => max 1 (arch.κ_hit_sup s)) δ_stage K + 2 : ℕ) : ℝ) *
        (setting.opt.η * arch.G_corridor_sup) ≤
      arch.R_par
  /-- Homogeneous Grönwall thin-tube stay budget (`G_trans = 0` via permutation equivariance):
  `(1 + η * L_trans_sup s) ^ (T_total + 2) * ‖P_{U_s^⊥} θ₀‖ ≤ δ_tube s.castSucc`. -/
  htube_horizon_budget : ∀ s : Fin K,
    (1 + setting.opt.η * arch.L_trans_sup s) ^
        (canonicalCumSteps arch m_entry β_s (fun s => max 1 (arch.κ_hit_sup s)) δ_stage K + 2) *
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ ≤
      arch.δ_tube s.castSucc
  /-- Two-sided cone drift budget: `Δ_cone_eff + T_total * η * c_drift r ≤ Δ_cone r`. -/
  hcone_drift_budget : ∀ r : Fin M_cone,
    Δ_cone_eff +
      (canonicalCumSteps arch m_entry β_s (fun s => max 1 (arch.κ_hit_sup s)) δ_stage K : ℝ) *
        (setting.opt.η * c_drift r) ≤
      Δ_cone r
  /-- Affine sample-average noisy-margin drift upper bound (`m_b`-free `1 / n_samples` dilution). -/
  noisy_support : Finset (Fin setting.data.n_samples)
  c_curv_noisy : ℝ
  hc_curv_noisy_nn : 0 ≤ c_curv_noisy
  hnoisy_affine_ub : ∀ θ : VanillaParams setting.model,
    arch.InAllCorridors θ →
    ∃ X : Fin setting.data.n_samples → ℝ,
      (∀ u : Fin setting.data.n_samples, |X u| ≤ setting.opt.η * max 1 arch.L_noisy_sup) ∧
      (∀ u : Fin setting.data.n_samples, u ∉ noisy_support → X u ≤ 0) ∧
      ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
        arch.m_noisy_of (vanillaCESGDStep setting B θ) - arch.m_noisy_of θ ≤
          ((setting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin setting.opt.batchSize, X (B i)) +
            setting.opt.η * c_curv_noisy
  hpool_capacity :
    2 * ((canonicalCumSteps arch m_entry β_s (fun s => max 1 (arch.κ_hit_sup s)) δ_stage K : ℕ) : ℝ) *
        (setting.opt.η *
          ((max 1 (noisy_support.card : ℝ)) * max 1 arch.L_noisy_sup /
            (setting.data.n_samples : ℝ) + c_curv_noisy)) <
      arch.γ_mem - arch.m_noisy_of θ₀

/-- Derived canonical stage step count `N_stage s`. -/
def StandingAssumption4_DataLaplacian.N_stage
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch} {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) (s : Fin K) : ℕ :=
  canonicalStageStepCount arch A4.m_entry A4.β_s A4.κ_hit A4.δ_stage s

/-- Cumulative stage boundary step index `T_cum k = canonicalCumSteps ... k`. -/
def StandingAssumption4_DataLaplacian.cumSteps
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch} {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) (k : ℕ) : ℕ :=
  canonicalCumSteps arch A4.m_entry A4.β_s A4.κ_hit A4.δ_stage k

/-- Total `K`-stage coherent-fitting horizon `T_total = cumSteps K`. -/
def StandingAssumption4_DataLaplacian.totalSteps
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch} {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) : ℕ :=
  A4.cumSteps K

/-- Composable homogeneous Grönwall stage-tube stay invariant
`‖P_{U_s^⊥} θ‖ ≤ (1 + η * L_trans s) ^ step_idx * ‖P_{U_s^⊥} θ₀‖`. -/
def StandingAssumption4_DataLaplacian.TubeStayInv
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch} {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) (step_idx : ℕ) (θ : VanillaParams setting.model) : Prop :=
  ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
    (1 + setting.opt.η * A4.L_trans s) ^ step_idx *
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖

/-- Derived `1 / n_samples` noisy-margin drift cap `β_noisy` (no `batchSize` penalty). -/
def StandingAssumption4_DataLaplacian.β_noisy
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch} {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) : ℝ :=
  (max 1 (A4.noisy_support.card : ℝ)) * A4.L_noisy_ball / (setting.data.n_samples : ℝ) +
    A4.c_curv_noisy

/-- Derived Azuma–Hoeffding noisy-memorization failure bound `δ_noisy`. -/
def StandingAssumption4_DataLaplacian.δ_noisy
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch} {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) : ℝ :=
  if A4.totalSteps = 0 then 0
  else
    let Δ_noisy : ℝ :=
      (arch.γ_mem - arch.m_noisy_of θ₀) -
        (A4.totalSteps : ℝ) * (setting.opt.η * A4.β_noisy)
    Real.exp
      (-((setting.opt.batchSize : ℝ) * Δ_noisy ^ 2 /
        (2 * (A4.totalSteps : ℝ) * (setting.opt.η * A4.L_noisy_ball) ^ 2)))

/-- Derived Azuma–Hoeffding first-exit forward-cone failure bound `δ_corridor`. -/
def StandingAssumption4_DataLaplacian.δ_corridor
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch} {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) : ℝ :=
  if A4.totalSteps = 0 then 0
  else
    (A4.M_cone : ℝ) *
      Real.exp
        (-((setting.opt.batchSize : ℝ) * A4.Δ_cone_eff ^ 2 /
          (2 * (A4.totalSteps : ℝ) * (setting.opt.η * A4.G_cone) ^ 2)))

/-- Derived stage-`s` Azuma–Hoeffding barrier retention excursion tail `δ_ret s`. -/
def StandingAssumption4_DataLaplacian.δ_ret
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch} {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) (s : Fin K) : ℝ :=
  if A4.totalSteps = 0 then 0
  else
    ((A4.totalSteps : ℝ) ^ 2 / 2) *
      Real.exp
        (-((setting.opt.batchSize : ℝ) * A4.μ_ret s * A4.M_buf s /
          (2 * setting.opt.η * (A4.κ_hit s) ^ 2)))

/-- Concrete `VanillaActivation` (`.relu` or `.tanh`) cross-stage interference rate `κ_ret`
evaluated directly on `setting.data.X`. -/
def StandingAssumption4_DataLaplacian.concreteKappaRet
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch} {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) (s : Fin K) : ℝ :=
  Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet setting.model.activation
    (arch.w_bar s) (vanillaDatasetInputEuclid setting)
    (inner ℝ (arch.u_coarse s) (arch.v₀ s))
    (arch.r_split s) (A4.G_Δ s) arch.R_x

/-- Point-local 1-step directional mini-batch margin increment at `(θ, B)`. -/
def StandingAssumption4_DataLaplacian.localMarginIncrement
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch} {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) : ℝ :=
  setting.opt.η *
    inner ℝ (A4.u_dir s θ)
      ((1 / (setting.opt.batchSize : ℝ)) •
        ∑ r : Fin setting.opt.batchSize, arch.g_pool_of s θ (B r))

/-- Derived 1-step sub-Gaussian half-width `R_step s = η * max 1 (arch.κ_hit_sup s) > 0`
bounding `|m_s(θ_{k+1}) - m_s(θ_k)|`. -/
def StandingAssumption4_DataLaplacian.stepSubGaussianRadius
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch} {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (_A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) (s : Fin K) : ℝ :=
  setting.opt.η * max 1 (arch.κ_hit_sup s)

/-- Stage-`s` guaranteed entry margin floor `A4.m_entry s`. -/
def StandingAssumption4_DataLaplacian.stageEntryFloor
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch} {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model} {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) (s : Fin K) : ℝ :=
  A4.m_entry s

end
end
end Paper.CoherentFitting
