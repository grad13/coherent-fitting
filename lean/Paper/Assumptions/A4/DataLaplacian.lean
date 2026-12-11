module

public import Paper.Assumptions.A4.Phase0SNR
public import Paper.Assumptions.A4.DataGraphPoincare

/-!
# Paper.Assumptions.A4.DataLaplacian — Standing Assumption (A4)

Slimmed, zero-stuffing data-Laplacian & SNR assumption (`StandingAssumption4_DataLaplacian`,
18 fields total): extends **only** `Phase0SNR` (A4a, 6 fields) and `DataGraphPoincare` (A4b,
11 fields), plus optional pure dataset noise-subset metadata `noisy_support` (defaulting to
`arch.noisyPool`), with `ρ_noisy` and `localMarginIncrement` exposed as pure `def`s.

Contains **zero** proofs, **zero** `CorridorAlignment` / `CrossStageRetention` trajectory walls,
**zero** passive Grönwall `htube_horizon_budget` fields, and **zero** `vanillaCESGDStep` dynamics.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Standing Assumption (A4): Data-Graph Laplacian Poincaré & Double-Suppression SNR**:
Extends only `Phase0SNR` (6 fields) and `DataGraphPoincare` (11 fields), plus pure noise-subset
metadata `noisy_support` (18 fields total; zero trajectory, corridor, retention, or Grönwall
horizon-budget stuffing). -/
structure StandingAssumption4_DataLaplacian
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    extends
      Phase0SNR setting arch A3,
      DataGraphPoincare setting arch where
  /-- Mislabeled / idiosyncratic-noise training index subset `D_noisy ⊆ [n]`
  (defaults to `arch.noisyPool`). -/
  noisy_support : Finset (Fin setting.data.n_samples) := arch.noisyPool

/-- Empirical mislabeling / noise fraction `ρ_noisy = |noisy_support| / n_samples` (pure `def`). -/
def StandingAssumption4_DataLaplacian.ρ_noisy
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) : ℝ :=
  (A4.noisy_support.card : ℝ) / (setting.data.n_samples : ℝ)

/-- Point-local 1-step directional mini-batch margin increment at `(θ, B)` (pure `def`). -/
def StandingAssumption4_DataLaplacian.localMarginIncrement
    {setting : VanillaSetting} {K : ℕ} {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) : ℝ :=
  setting.opt.η *
    inner ℝ (A4.u_dir s θ)
      ((1 / (setting.opt.batchSize : ℝ)) •
        ∑ r : Fin setting.opt.batchSize, arch.g_pool_of s θ (B r))

end
end
end Paper.CoherentFitting
