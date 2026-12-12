# `Paper/Witnesses/SharedStageReLU/Validate/` — Open-Ball Corridor Bounds & `(A1)–(A4)` Valley-Graph Instantiation

Static scaling validation (`SharedStageValid`), open-ball preactivation/signal bounds, and explicit `(A1)–(A4)` instantiation via the label-free two-scale input-metric valley graph `valleyAffinityMatrix`.

| File | Key Declarations | Role |
|---|---|---|
| `BoxLogitBounds.lean` | `SharedStageValid`, `sharedStageArch`, `initPre_bounds`, `box_pre_bounds`, `shared_box_logits_abs_le` | Static scaling hypotheses, 2-stage Kronecker architecture, and open-ball preactivation & logit bounds |
| `BoxSignalBounds.lean` | `box_poolAGain_lb`, `box_poolXi_ub`, `box_gpool_ub`, `box_gpool_mean_inner_ge`, `box_init_sample0_grad00_neg` | Open-ball Phase-0 SNR bounds, gradient caps, mean inner bound, and initial batch-0 separation |
| `StandingInstantiation.lean` | `sharedStandingA2`, `sharedStandingA1`, `sharedStandingA3`, `sharedStandingA4`, `sharedStandingA4_valleyGraph_noncomplete`, `sharedNonDegenerateGateV2`, `sharedOpenBox_in_corridor` | Concrete `(A1)–(A4)` instantiation on `valleyAffinityMatrix`, `FullRankFirstLayer`, `NonDegenerateWitnessGate_v2`, and positive-measure corridor box |
