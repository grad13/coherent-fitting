# `Paper/Witnesses/SharedStageReLU/Model/` — Shared-Stage ReLU Witness Model, Envelope & Coordinates

Parameterized 2-layer bias-free ReLU witness model (`SharedTwoStageParams`), mini-batch class concentration & two-scale trajectory envelope, and coarse/fine unit coordinate identities backing `WitnessA` and `WitnessB`.

| File | Key Declarations | Role |
|---|---|---|
| `SharedStageModel.lean` | `SharedTwoStageParams`, `shared_vanillaLogits_eq`, `shared_vanillaSampleCEGrad_eq`, `sharedInitParams_fullRankFirstLayer`, `shared_stage0PermFixed_step_invariant` | Shared-hidden-layer 2-layer ReLU witness setting, full-rank initialization, and Stage-0 subspace invariance |
| `SharedStageEnvelope.lean` | `sharedGoodBatches_prob_ge`, `sharedRatchetFailureTail_le`, `shared_tight_two_scale_envelope` | Finite-pool mini-batch concentration and simultaneous two-scale parameter/idiosyncratic-column envelope |
| `SharedStageCoordinates.lean` | `sharedNegDa0_eq`, `shared_pre_decomp`, `shared_wCoarse_step_eq`, `shared_pairCol_step_eq`, `shared_clean_initW1_logit_gaps`, `shared_noisy_initW1_logit_gap` | Coarse/fine unit coordinates, exact preactivation & 1-step identities, and fiberwise clean/noisy logit gaps |
