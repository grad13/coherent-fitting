# `Paper/Witnesses/SharedStageReLU/Verifier/` — Fixed-Point Interval Verifier & Single-Trajectory Ratchet Engine

Computable fixed-point (`S = 2^48`) interval verifier and single-trajectory probabilistic Stage Ratchet & Non-Memorization closure for `SharedTwoStageParams` (`WitnessA` and `WitnessB`).

| File | Key Declarations | Role |
|---|---|---|
| `SharedStageVerifier.lean` | `expLoI`, `expHiI`, `softmax_opp_and_osd_bounds`, `shared_ZV_step_eq`, `ratchetVerifyAll`, `SharedRatchetConfigMatch` | Gate-cancelling `sharedZ` invariant, 20-squaring exponential bounds, and computable fixed-point interval verifier |
| `SharedStageReadout.lean` | `ratchetInitState_sound`, `ratchetBox_unit_and_logit_bounds`, `ratchetObsOkAt_sound` | Initialization box soundness and clean/noisy margin observable readout |
| `SharedStageSampleDrift.lean` | `ratchetStep_sampleDa_bounds`, `ratchetSlotAvg_bounds`, `ratchetNoisyBatch_abs_le`, `ratchetChunkOk_loop` | Per-step softmax/sample-gradient bounds, class-slot averages, and noisy-slot perturbation caps |
| `SharedStageRatchet.lean` | `ratchetStepI_sound`, `shared_two_stage_ratchet_trajectory_prob` | Single-trajectory probabilistic Stage Ratchet & horizon-wide Non-Memorization closure |
