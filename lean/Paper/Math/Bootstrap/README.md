# `Paper/Math/Bootstrap/` — Chapter 5 Standalone Bihari–LaSalle & ReLU Kink Bootstraps

Formalizes discrete/time-integrated Bihari–LaSalle amplification bounds, multilayer signal persistence,
explicit Euclidean `ε`-net Bernstein flip tails, and multilayer ReLU kink slab pullback theorems.
All **11 modules are standalone** chapter-section results imported by `../../Paper.lean`.

## Files (11 — all standalone chapter-section modules)

| File(s) | Key Declarations & Role |
|---|---|
| `DiscreteBihari.lean`, `AnisotropicBihari.lean` | `discrete_bihari_lasalle_L1`, `anisotropic_multilayer_spectral_bootstrap`, `theorem_1_3_anisotropic_bootstrap_canonical` |
| `SignalPersistence.lean`, `SignalAndVariance.lean` | `theorem_2_3_coherent_signal_persistence`, `theorem_3_2_noncircular_closure`, `uniform_iid_pool_minibatch_variance_compression` |
| `TimeIntegratedBihari.lean`, `TimeIntegratedAndGridNet.lean` | `time_integrated_ce_bihari_lasalle`, `explicitEuclideanGridNet`, `stage_local_intrinsic_dimension_bernstein_flip_bound` |
| `ConcreteReLUEuler.lean`, `ConcreteReLUAndBernstein.lean` | `multiclass_ce_convex_euler_lower_bound`, `bernoulli_iid_bernstein_tail_from_first_principles`, `marginal_density_implies_slab_flip_bound` |
| `ReLUKinkSlabBootstrap.lean`, `SlabPullbackCore.lean`, `MultilayerSlabPullback.lean` | `cellwise_coherent_signal_implies_transversality`, `dead_cone_zero_to_zero_no_gate_flip`, `multilayer_relu_simultaneous_update_input_slab_pullback` |
