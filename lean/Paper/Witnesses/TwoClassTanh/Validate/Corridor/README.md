# `Paper/Witnesses/TwoClassTanh/Validate/Corridor/`

Layer 2a — Concrete `VanillaStageArchitecture` construction, closed-form backprop unpacking, analytic corridor bounds, transverse/Poincaré bounds, and tight corridor supremum bounds for `TwoClassTanh`.

| File | Lines | Responsibility |
|---|---|---|
| [`StageArchitecture.lean`](StageArchitecture.lean) | 349 | Concrete `tanhArch`, `tanhParamToFeat`, `R_x ≤ 63 / 50`, `U 0 = tanhU0`, `TanhBoxBounds`, and initial corridor residence (`tanh_hθ0_corridor`) |
| [`BackpropUnpacking.lean`](BackpropUnpacking.lean) | 549 | Box-cone preactivation/margin bounds, `Fin 256 → Fin 3` prototype sums, closed-form `.tanh` forward/backprop gradients, and 1-step segment smoothness (`tanh_hseg_smooth`) |
| [`CorridorAnalyticBounds.lean`](CorridorAnalyticBounds.lean) | 398 | Stage-level analytic corridor bounds (certified `tanh`/`sech²`, `tanhProtoLogit`, `TanhBoxProbs`, sample-gradient coordinate/norm bounds, and segment box bounds) |
| [`TransversePoincareBounds.lean`](TransversePoincareBounds.lean) | 411 | Transverse projection Lipschitz bounds (`L_trans_sup 0 ≤ 1523 / 250`) and complete-graph Poincaré double-suppression caps (`M_frob_sq_sup ≤ 1559 / 1250`) |
| [`SupremumBounds.lean`](SupremumBounds.lean) | 263 | Tight corridor supremum bounds (`G_corridor_sup ≤ 3772317 / 1000000`, `κ_hit_sup 0 ≤ 27291 / 2000`, `κ_pre_sup 0 ≤ 153229 / 10000`, `L_noisy_sup ≤ 5871 / 400`) |
