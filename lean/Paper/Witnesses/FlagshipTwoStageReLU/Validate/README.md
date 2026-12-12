# `Paper/Witnesses/FlagshipTwoStageReLU/Validate/` — Valley Graph & Dirichlet Separation

- `ValleyDirichletSeparation.lean`: Constructs the label-free input-metric two-scale valley graph
  `flagshipValleyMatrix` (`r_val = 1 / 256`, `ε_br = 1 / 64`), proves exact cluster-edge equivalence
  (`flagshipValleyMatrix_cluster_eq`), establishes its Poincaré spectral gap
  `lam_in = (1 / 64) * 256²` (`flagship_valleyGraph_poincare_spectral_gap`), and proves normalized
  Dirichlet energy separation (`flagship_valleyGraph_dirichlet_energy_separation`) between
  `flagshipNaturalOneHotY` (`< 1 / 8`) and `flagshipShuffledOneHotY` (`> 1 / 2`).
