# `Paper/Assumptions/` — Layer 1: Centralized Four Standing Assumptions (A1–A4)

This directory is the **single centralized source of general standing assumptions** on `VanillaSetting`
across `Ch1`–`Ch4`. It contains **zero proofs**, **zero** 2-layer toy networks, and **zero**
`CorridorAlignment`, `CrossStageRetention`, or passive Grönwall `htube_horizon_budget` stuffing.

## Strict Acyclic Dependency DAG (`A2 → A1 → A3 → A4`)

| Main Entrypoint | Sub-Directory | Fields | Pure `def`s | Summary |
|---|---|---:|---|---|
| `A2/DistinctMiniBatch.lean` | `A2/` ([README](A2/README.md)) | 7 | `E_min` | Distinct holonomy-active mini-batch pairs `b₁ s ≠ b₂ s` & positive block holonomy `E₀ > 0` |
| `A1/StepSize.lean` | `A1/` ([README](A1/README.md)) | 12 | `D_max` | Non-catapult step size `0 < η < η_cat` (`η_cat * lam_w ≤ 2`, additive Taylor dominance `hhol_dom`) + minimal Sub-EoS region (`LocalSmoothness`: 7; `StepSize`: 5) |
| `A3/SmallFullRankInit.lean` | `A3/` ([README](A3/README.md)) | 22 | `C_S`, `S_loc`, `FullRankFirstLayer` | `t = 0` small full-rank init below `r_EoS`, unpinched scales, transverse seeds & initial `StageCorridor` residence (`SmallInitEnvelope`: 17; `StageSeeds`: 5) |
| `A4/DataLaplacian.lean` | `A4/` ([README](A4/README.md)) | 18 | `poolAGainLoc`, `poolXiLoc`, `G_stage`, `ρ_noisy`, `localMarginIncrement` | Slimmed data-Laplacian & SNR bundle extending **only** `Phase0SNR` (6) and `DataGraphPoincare` (11), plus `noisy_support` metadata (1) |
