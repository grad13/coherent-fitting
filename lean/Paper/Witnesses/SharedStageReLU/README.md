# `Paper/Witnesses/SharedStageReLU/` — Shared-Hidden-Layer Two-Stage ReLU Witnesses (`WitnessA` & `WitnessB`)

Constructive Layer-4 shared-hidden-layer ReLU witnesses organized as a strict one-way DAG (`Model/ → {Verifier/, Validate/} → {WitnessA.lean, WitnessB.lean}`), with zero Witness code in `Paper/Derived/`.

| Subdirectory / File | Files | Role |
|---|---|---|
| [`Model/`](Model/README.md) | `3` files (`SharedStageModel.lean`, `SharedStageEnvelope.lean`, `SharedStageCoordinates.lean`) | Shared-width 2-layer ReLU witness model, mini-batch concentration, two-scale envelope, and coarse/fine coordinates |
| [`Verifier/`](Verifier/README.md) | `4` files (`SharedStageVerifier.lean`, `SharedStageReadout.lean`, `SharedStageSampleDrift.lean`, `SharedStageRatchet.lean`) | Fixed-point interval verifier and single-trajectory probabilistic Stage Ratchet & Non-Memorization engine |
| [`Validate/`](Validate/README.md) | `3` files (`BoxLogitBounds.lean`, `BoxSignalBounds.lean`, `StandingInstantiation.lean`) | Open-ball corridor bounds and `(A1)–(A4)` instantiation on the label-free two-scale valley graph `valleyAffinityMatrix` |
| `WitnessA.lean` | `1` file | Equal-amplitude (`α = 1`, `C = 8`) shared-hidden-layer Witness A (`(A1)–(A4)` + single-trajectory Stage Ratchet) |
| `WitnessB.lean` | `1` file | Non-small-norm (`‖θ₀‖ ≥ 2048 > 1`, `C = 4`, `α = 1/2`) + Dinh-conjugate Witness B (`(A1)–(A4)` + single-trajectory Stage Ratchet) |
