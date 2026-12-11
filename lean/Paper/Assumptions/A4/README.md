# Standing Assumption (A4): Data-Graph Laplacian Poincaré & Double-Suppression SNR

Slimmed, zero-stuffing Standing Assumption (A4) combined in `DataLaplacian.lean` (**18 fields total**,
**0 proofs**):

- `Phase0SNR.lean` (6 fields): pool-mean Phase-0 directional gain `a_min` and orthogonal residual
  cap `ξ_bar` (`poolAGainLoc`, `poolXiLoc`) on `arch.InAllCorridors`.
- `DataGraphPoincare.lean` (11 fields): symmetric data-graph affinity `W_graph`, Laplacian spectral
  gap `lam_in > 0`, unit-bounded dual direction `u_dir`, coherent signal floor `β_s > 0`, and
  double-suppression SNR dominance `hdouble_supp_snr` via `arch.M_frob_sq_sup W_graph s`; exposes
  pure `def` `G_stage`.
- `DataLaplacian.lean` (1 metadata field + 2 pure `def`s): `extends Phase0SNR, DataGraphPoincare`
  with `noisy_support : Finset (Fin setting.data.n_samples) := arch.noisyPool`, and pure `def`s
  `ρ_noisy` and `localMarginIncrement` (zero corridor, retention, or Grönwall horizon-budget walls).
