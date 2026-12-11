# `Paper/Math/Kronecker/` — Chapter 1 Kronecker Structure, EoS Pinch & Warm-Up

Formalizes Kronecker stage lifting, Parseval conservation, arbitrary-depth truncation & backprop rates,
cancellation tension EoS compactification, K-FAC invariance/converses, `tanh`/`ReLU` small-init dynamics,
and two-phase warm-up-to-pinch transitions.

## Files (21 — all in `Ch5` transitive core)

| File(s) | Key Results & Role |
|---|---|
| `AsyncTransport.lean`, `Parseval.lean` | Shared Kronecker primitives (`sqNorm`, `asyncRateTraj`), K-stage Parseval conservation & unbalanced exit (`theorem_1_2`) |
| `LayerParamBounds.lean`, `SpectralTruncation.lean` | Arbitrary-depth `Layer`/`Params` bounds & spectral truncation + function-space converse (`theorem_1_3`) |
| `RationalRates.lean`, `BackpropDefs.lean`, `BackpropStageLift.lean`, `BackpropRates.lean`, `RateDuality.lean` | Rational effective-rate law, arbitrary-depth reverse-mode backprop stage lift (`theorem_1_4`) & rate duality |
| `TensionRecovery.lean`, `TensionEoS.lean` | `IsCCAlloc`, `cancellationTension`, tubular recovery & EoS compactification (`theorem_1_5`, `theorem_1_6`) |
| `KFACHelpers.lean`, `KFACInvariance.lean`, `KFAC.lean`, `ConstructiveUpgrades.lean` | Multi-stage K-FAC invariance + isotropic damping converse (`proposition_1_10`) & constructive pullback upgrades |
| `ConeAlignmentCore.lean`, `ConeAlignment.lean`, `TanhLinearization.lean`, `TanhReluLinearization.lean`, `WarmupToPinch.lean`, `AlignmentAndWarmup.lean` | Pinch radii, Phase-0 SGD cone alignment (`theorem_G1A`), `tanh` linearization & `ReLU` fiber (`theorem_G1B`), `warmupHorizon` & `AlignmentAndWarmup` umbrella |
