# Standing Assumption (A4): Data-Graph Laplacian, Stochastic Cone First-Exit & Barrier Retention

This directory decomposes Standing Assumption (A4) into focused, zero-proof sub-modules combined
by `DataLaplacian.lean` (**56 fields total**):

| File | Fields | Role |
|---|---:|---|
| `Phase0SNR.lean` | 6 | Pool-mean Phase-0 directional gain `a_min` & orthogonal residual cap `ξ_bar` (`poolAGainLoc`, `poolXiLoc` via `vanillaFirstLayerUnitPoolGrad`) on `arch.InAllCorridors` |
| `DataGraphPoincare.lean` | 11 | Data-graph affinity `W_graph`, Laplacian spectral gap `lam_in > 0`, state-dependent `u_dir s θ`, causal `0 < arch.s_pos_of s θ` in `hcoh_sig`, and double-suppression SNR using `arch.M_frob_sq_sup W_graph s`; exposes pure `def` `G_stage s := max 1 (arch.G_stage_sup s)` |
| `CrossStageRetention.lean` | 8 | Barrier retention buffer `M_buf`, expected retention drift `μ_ret > 0`, quarter-step Azuma stability `hstep_quarter`, transverse non-catapult bound `hcat_trans`, and cross-stage buffer domination `hcat_buf` using `arch.G_Δ_sup`, `arch.L_trans_sup`, `arch.κ_pre_sup`; exposes pure `def`s `G_Δ`, `L_trans`, `κ_pre` |
| `CorridorAlignment.lean` | 20 | Segment kink-avoidance `hseg_smooth` (automatic for `.tanh`), transverse ratio boundedness `hL_trans_bdd`, first-exit cone representation (`M_cone`, `coneCoord`, `coneThresh`, `c_drift`, `hc_drift_nn`, `Δ_cone`, `Δ_cone_eff`, `hΔ_cone_eff_pos`, `G_cone`, `hG_cone_pos`, `hcone_eq`, `hcone_init`, `hcone_step_bd`, `hcone_affine_lb`), entry floor (`m_entry`, `hm_entry`), and affine sample-average drift lower bounds (`hm_dir_affine_lb`, `hm_self_affine_lb`); exposes pure `def`s `G_corridor := arch.G_corridor_sup`, `L_noisy_ball := max 1 arch.L_noisy_sup`, and `κ_hit s := max 1 (arch.κ_hit_sup s)` |
| `DataLaplacian.lean` | 11 | `extends` the above + Azuma failure budget (`δ_stage`, `hδ_stage_pos`), macro origin-centered ball horizon budgets (`hTwarm_ball_budget`, `hball_horizon_budget`), homogeneous Grönwall thin-tube stay budget (`htube_horizon_budget`), cone drift budget (`hcone_drift_budget`), and affine noisy-margin dilution (`noisy_support`, `c_curv_noisy`, `hc_curv_noisy_nn`, `hnoisy_affine_ub`, `hpool_capacity`); defines `N_stage`, `cumSteps`, `totalSteps`, `TubeStayInv`, `β_noisy`, `δ_noisy`, `δ_corridor`, `δ_ret`, `concreteKappaRet`, `localMarginIncrement`, `stepSubGaussianRadius`, `stageEntryFloor` as pure `def`s |

## What Was Slimmed via `sSup` + `𝔼_B` + First-Exit Cone + Barrier Retention

- **Pool-mean Phase-0 SNR (`Phase0SNR.lean`)**: `ha_gain_lb` and `hξ_ub` use `vanillaFirstLayerUnitPoolGrad` instead of `∀ B`, eliminating noisy-batch sign contradictions while `PoolMeanExpectation.expect_firstLayerUnitGrad_eq_pool` connects directly to `𝔼_B`.
- **Tight `sSup` constants (`CorridorSupDefs.lean`)**: `G_stage`, `M_frob_sq`, `G_Δ`, `L_trans`, `κ_pre`, `G_corridor`, and `L_noisy_ball` are all replaced by tight `sSup` constants (with `hL_trans_bdd` as the sole `BddAbove` field).
- **Stochastic first-exit cone & `𝔼_B` drift (`CorridorAlignment.lean`)**: deterministic `hcone_inv` and pointwise `∀ B` alignment (`hm_dir_align`, `hm_self_align`) are replaced by stopped Azuma–Hoeffding first-exit cone bounds (`δ_corridor`) and expected `𝔼_B` drift / Barrier Retention (`μ_ret`, `δ_ret`).
