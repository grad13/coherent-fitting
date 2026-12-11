# `Paper/Math/VanillaBounds/` — Layer 0 `VanillaSetting` Bounds & Static Geometry

Assumption-free ball gradient bounds, Lipschitz bounds, microscopic first-layer slices, permutation
equivariance, and the pure static stage-subspace geometry (`VanillaStageArchitecture`) for `VanillaSetting`.

## Files (11 — all in `Ch5` transitive core)

| File | Status | Role |
|---|---|---|
| `UnitSlices.lean` | `Ch5` core | CE logit gradient bounds (`\|vanillaCELogitGrad\| ≤ 1`), activation bounds, and first-layer unit slices |
| `BallGradBounds.lean` | `Ch5` core | Arbitrary-depth forward/backward squared bounds (`vanillaBallGradBound`) on parameter balls |
| `SubsetMarginAndSlices.lean` | `Ch5` core | `vanillaSubsetMargin` ball bound, `StageCopyLayout`, sub-Frobenius norms & unit-drift observables |
| `CCAllocAndCommPerp.lean` | `Ch5` core | `vanillaCCAlloc`, `vanillaCommPerp`, `vanillaUHol`, `vanillaErrTaylor` & multi-block `starProjection` inequalities |
| `LipschitzBounds.lean` | `Ch5` core | Arbitrary-depth `vanillaLogits_lip_on_ball` & 1-step margin difference cap (`vanillaSubsetMargin_step_abs_diff_le_on_ball`) |
| `DiscreteSecant.lean` | `Ch5` core | Limit-free exact discrete secant `vanillaActSecant`, zero-error identity `vanillaAct_sub_eq_secant_mul`, unconditional `[0, 1]` bounds `vanillaActSecant_mem_Icc`, and kink-crossing ReLU convexity `relu_sub_ge_subgrad_mul` |
| `PermEquivariance.lean` | `Ch5` core | `vanillaLogitJacobianCol`, hidden-unit permutation equivariance & active-ReLU Jacobian Lipschitzness |
| `StagePartition.lean` | `Ch5` core | Computed dataset norm ceiling `VanillaSetting.R_x`, `HiddenPermFamily`, `permFixedSubspace`, `StagePartitionChain`, and unconditional equivariance/vanishing theorems (`orthComplProj_vanillaEuclidMiniBatchCEGrad_proj_eq_zero`, `vanillaLogitJacobianCol_proj_mem_permFixedSubspace`, layer-0 row equality) |
| `BackpropCorrectness.lean` | `Ch5` core | Arbitrary-depth chain rule proving `vanillaSampleCEGrad_eq_coord_deriv` & `vanillaMiniBatchCEGrad_eq_coord_deriv` via `HasDerivAt` (closes Layer-0 TCB for `.tanh` unconditionally and `.relu` off kinks) |
| `SubspaceGeometry.lean` | `Ch5` core | Slim pure static `VanillaStageArchitecture` (`StagePartitionChain`, `R_par`, `InForwardCone`, `StageCorridor`), computed `R_x`/`r_split`, observables (`stageMarginObs`, `M_obs_max`, `derivedNoisyStepLip`), and derived equivariance lemmas (`arch_hv_M_sym_inv`, `arch_orthComplProj_grad_proj_eq_zero`), **0 dynamics inequalities** |
| `CorridorSupDefs.lean` | `Ch5` core | Pure Layer-0 `def`s (0 proofs) for full-pool gradients (`vanillaEuclidPoolCEGrad`, `vanillaFirstLayerUnitPoolGrad`), `InAllCorridors`, segment margin gradients (`stepSegmentPoint`, `corridorLogitGrad`, `corridorSubsetMarginGrad`, `corridorCoarsePerturbGradW`, `corridorStageMarginGrad`), and the 7 tight `sSup` corridor constants (`G_corridor_sup`, `G_stage_sup`, `M_frob_sq_sup`, `G_Δ_sup`, `L_trans_sup`, `κ_pre_sup`, `L_noisy_sup`) |
