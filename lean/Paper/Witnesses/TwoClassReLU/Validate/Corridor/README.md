# `Paper/Witnesses/TwoClassReLU/Validate/Corridor/`

Layer 2a — Concrete `VanillaStageArchitecture` construction, closed-form backprop unpacking, segment smoothness, and tight corridor supremum bounds for `TwoClassReLU`.

| File | Lines | Responsibility |
|---|---|---|
| [`StageArchitecture.lean`](StageArchitecture.lean) | 361 | Concrete `nonvacuousWitnessArch`, `witnessParamToFeat`, `R_x = 3 / 4`, `U 0 = witnessU0`, and initial corridor residence (`witness_hθ0_corridor`) |
| [`BackpropUnpacking.lean`](BackpropUnpacking.lean) | 537 | Box-cone unpacking (`WitnessBoxBounds`), `Fin 256 → Fin 3` prototype sums, closed-form `.relu` forward/backprop gradients, and 1-step segment smoothness (`witness_hseg_smooth`) |
| [`SupremumBounds.lean`](SupremumBounds.lean) | 450 | Tight corridor supremum bounds (`G_corridor_sup ≤ 23/10`, `κ_hit_sup 0 ≤ 5`, `κ_pre_sup 0 ≤ 13/2`, `L_noisy_sup ≤ 61/10`, `BddAbove` / `L_trans_sup 0 ≤ 3`, and `M_frob_sq_sup` double-suppression cap `≤ 41/50`) |
