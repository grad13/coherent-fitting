# `Paper/Math/DynamicEoS/` — Chapter 5 Non-Circular Sub-EoS Holonomy & Tube Projection

Formalizes subspace orthogonal-complement commutator pinching, non-circular Sub-EoS Taylor
holonomy, and `C^{1,1}` commutator remainders (**6** modules in `Ch5` core), together with **5
standalone** closure modules (cubic-Hermite spectral filters, pigeonhole cutoffs, DAG bounds).

## Files (11 — 6 `Ch5` core, 5 standalone)

| File | Status | Key Declarations & Role |
|---|---|---|
| `SubEoSAndSelfStabilization.lean` | `Ch5` core | `regimeI_subEoS_envelope_invariance`, `dynamic_eos_finite_return_and_uniform_ceiling` |
| `HolonomyScalingCore.lean`, `HolonomyScaling.lean` | `Ch5` core | `dynamic_exact_commutator_norm_bound`, `theorem_5B_6`/`5B_7` dynamic EoS holonomy |
| `C11CommutatorRemainder.lean` | `Ch5` core | `exact_c11_sgdComm_decomposition_and_remainder`, `tanh_saturation_and_taylor_omission_counterexample` |
| `SubspaceTubeProjection.lean`, `SubspaceTubeHolonomy.lean` | `Ch5` core | `orthComplProj`, `subspace_tube_normal_commutator_holonomy_pinch`, `noncircular_subEoS_holonomy_with_taylor_validity`, `subEoS_holonomy_strict_separation_witness` |
| `SubspaceAmplificationAndLossBalance.lean`, `PigeonholeAndRadialBootstrap.lean` | Standalone | `full_RP_loss_balance_tension_ceiling`, `stage_local_weyl_spike_gap`, `eos_stage_local_pigeonhole_cutoff` |
| `CubicHermiteFilter.lean`, `CubicHermiteClosure.lean`, `TubeTensionAndDAG.lean` | Standalone | `cubicHermiteFilter`, `theorem_5B_8_constructed_gap_free_eos_closure`, `multistep_full_RP_cc_fiber_window_pinch`, `dagUpperIter` |
