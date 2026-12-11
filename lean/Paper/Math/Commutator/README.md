# `Paper/Math/Commutator/` — Chapter 3 SGD Commutator, Holonomy & Potential Obstruction

Formalizes exact finite-step SGD commutators (`ExactCommutator.lean` in `Ch5` core) together with
**8 standalone** chapter-section modules on finite-step Helmholtz–Hodge decomposition, `C³` non-potential
loop work, commutativity dichotomy, and weight-decay grokking separation (imported in `Paper.lean`).

## Files (9 — 1 `Ch5` core, 8 standalone)

| File | Status | Key Declarations & Role |
|---|---|---|
| `ExactCommutator.lean` | `Ch5` core | `sgdStep`, `staleErr`, `sgdComm`, `theorem_3_1_exact_sgd_commutator_and_projection_hierarchy` |
| `HelmholtzHodgeDefs.lean`, `HelmholtzHodge.lean` | Standalone | `fsHHd`, `magnusPairCurl`, `magnusEpochCurl`, `tanh2dGrad0`/`Hess0` |
| `BeaRemainder.lean`, `NonPotentialLoopWork.lean` | Standalone | `beaModField12`/`21`, `no_scalar_potential_of_noncommuting_hessians_c3`, `rectLoopWork` |
| `CalculusWitnesses.lean` | Standalone | `bce_tanh_and_relu_calculus_witnesses` |
| `DichotomySetup.lean`, `CommutativityDichotomy.lean` | Standalone | `MLP2`, `theorem_3_3_commutativity_dichotomy_and_staircase` |
| `WeightDecayAndC11.lean` | Standalone | `sgdStepDecay`, `theorem_3_4_weight_decay_commutator_and_grokking_separation`, `lipschitz_fderiv_segment_remainder_bound` |
