module

public import Paper.Assumptions.A2.DistinctMiniBatch
public import Paper.Assumptions.A1.StepSize
public import Paper.Assumptions.A3.SmallFullRankInit
public import Paper.Assumptions.A4.DataLaplacian

/-!
# Paper.Assumptions — Layer 1 Thin Entrypoint (Strictly 4 Standing Assumptions A1–A4)

Re-exports the paper's four general standing assumptions on `VanillaSetting` in acyclic dependency
order (`A2 → A1 → A3 → A4`):
- `Paper.Assumptions.A2.DistinctMiniBatch` (`StandingAssumption2_DistinctMiniBatch`)
- `Paper.Assumptions.A1.StepSize` (`StandingAssumption1_StepSize`)
- `Paper.Assumptions.A3.SmallFullRankInit` (`StandingAssumption3_SmallFullRankInit`, `FullRankFirstLayer`)
- `Paper.Assumptions.A4.DataLaplacian` (`StandingAssumption4_DataLaplacian`)

Pure static stage-subspace geometry (`VanillaStageArchitecture`) lives in Layer 0
(`Paper.Math.VanillaBounds.SubspaceGeometry`), and concrete 2-stage cluster-valley trajectory
specifications live in Layer 2 (`Paper.Derived.TwoStageClusterSpec`). Contains **zero** proofs.
-/
