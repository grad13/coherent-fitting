# `Paper/Witnesses/ThreeClassNoisyReLU/Validate/Corridor/`

Layer 2a — Concrete `VanillaStageArchitecture` construction, closed-form backprop unpacking, segment smoothness, and tight corridor supremum bounds for `ThreeClassNoisyReLU`.

| File | Lines | Responsibility |
|---|---|---|
| [`StageArchitecture.lean`](StageArchitecture.lean) | 353 | Concrete `witness2Arch`, `witness2ParamToFeat`, `R_x = 3 / 4`, `U 0 = witness2U0`, and initial corridor residence (`witness2_hθ0_corridor`) |
| [`BackpropUnpacking.lean`](BackpropUnpacking.lean) | 476 | Box-cone unpacking (`Witness2BoxBounds`), `Fin 256 → Fin 3` prototype sums, closed-form 3-class `.relu` forward/backprop gradients, and 1-step segment smoothness (`witness2_hseg_smooth`) |
| [`SampleGradBounds.lean`](SampleGradBounds.lean) | 459 | Updated 13-coordinate box (`W2Box`), softmax/sample-gradient norm bounds (`≤ 17 / 10`), 1-step segment bounds (`w2_seg_coords`), `witness2_G_corridor_sup_le`, `witness2_kappa_hit_sup_le`, and `witness2_kappa_pre_sup_le` |
| [`SupremumBounds.lean`](SupremumBounds.lean) | 319 | Re-exports `SampleGradBounds` and proves `witness2_L_noisy_sup_le`, `witness2_hL_trans_bdd`, `witness2_L_trans_sup_le`, and `witness2_double_supp_cap` |
