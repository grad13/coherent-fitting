# `Paper/Math/Ratchet/` — Chapter 5 Martingale Concentration, `stableRank` & Ratchet

Formalizes first-principles Hoeffding/Azuma–Hoeffding concentration on finite-horizon product
measures, stochastic margin hitting, SNR drift, sample dilution, and the Pythagorean stage ratchet.

## Files (11 — all in `Ch5` transitive core)

| File | Status | Key Declarations & Role |
|---|---|---|
| `HoeffdingProductMeasure.lean` | `Ch5` core | `prodProb`, `snocSeq`, `snocEquiv`, Hoeffding cumulant lemma & finite product-measure factorization |
| `AdaptedAzuma.lean` | `Ch5` core | `adapted_azuma_hoeffding_mgf_le`, `adapted_azuma_hoeffding_lower_tail` |
| `StochasticMarginHitting.lean` | `Ch5` core | `prefixStochTraj`, `prefixStochTraj_congr`, `stochastic_multistep_margin_hitting_high_prob` |
| `BarrierRetention.lean` | `Ch5` core | `retentionWindowEvent`, `am_gm_excursion_exponent`, `fixed_window_excursion_azuma_tail`, `barrier_retention_lemma` (Lemma C.5) |
| `MartingaleConcentration.lean` | `Ch5` core | Umbrella re-exporting `HoeffdingProductMeasure`, `AdaptedAzuma`, and `StochasticMarginHitting` |
| `PythagorasAndBootstrap.lean` | `Ch5` core | `pythagorean_stage_handoff_identity`, `pythagorean_stage_handoff_strict_contraction`, `first_exit_local_tube_bootstrap` |
| `SnrAndMultiBlockTension.lean` | `Ch5` core | `stochastic_snr_implies_stage_margin_growth`, `mlpSgdStep_euclid_eq_sgdStep`, `sample_dilution_derives_T_lt_T_mem` |
| `MasterRatchet.lean` | `Ch5` core | `stableRank_bound_near_coherent_subspace`, `theorem_5D_four_premise_pythagorean_ratchet` |
| `MinibatchMGF.lean` | `Ch5` core | `minibatch_avg_mgf_le` finite-pool mini-batch Hoeffding MGF bound |
| `MinibatchBarrierRetention.lean` | `Ch5` core | Mini-batch backward-slicing AM-GM barrier retention bound |
| `VarianceMinibatchMGF.lean` | `Ch5` core | `variance_minibatch_avg_mgf_le`, `variance_minibatch_two_sided_tail_le`, `sparse_indicator_minibatch_upper_tail_le`, `pair_symmetrized_coarse_fine_decoupling`, `pair_softmax_self_damping_le` |
