# `Paper/Math/` — Layer 0 Assumption-Free Mathematical Foundations

Contains **93 assumption-free modules** across 10 domain sub-directories (`0` dependencies on
[`../Assumptions/`](../Assumptions/README.md)): **62** modules lie inside the transitive dependency
cone of `Paper.Chapters.Ch5_CoherentFitting`, and **31** are standalone chapter-section theorems
imported at top-level in `../../Paper.lean`.

## Sub-Directories (10)

| Sub-Directory | Total | `Ch5` Core | Standalone | Domain Summary |
|---|---:|---:|---:|---|
| [`Core/`](Core/README.md) | 2 | 2 | 0 | Base primitives (`relu`, `frobNormSq`, `vecMean`, `vecVar`) & `Base` umbrella |
| [`VanillaBounds/`](VanillaBounds/README.md) | 7 | 7 | 0 | `VanillaSetting` ball/Lipschitz/slice bounds, perm equivariance & static `VanillaStageArchitecture` |
| [`Kronecker/`](Kronecker/README.md) | 21 | 21 | 0 | Ch1 Kronecker transport, Parseval, truncation, rational rates, tension EoS, K-FAC, warm-up pinch |
| [`Spectral/`](Spectral/README.md) | 3 | 0 | 3 | Ch2 generalized Schur complement, singular-valley MP pseudoinverse & softmax Fisher bounds |
| [`Commutator/`](Commutator/README.md) | 9 | 1 | 8 | Ch3 exact SGD commutator (`ExactCommutator` in core) + BEA, fsHHd, loop work, dichotomy, WD |
| [`Poincare/`](Poincare/README.md) | 5 | 1 | 4 | Ch4 discrete graph Dirichlet Poincaré (`GraphDirichletPoincare` in core) + continuum box/Witten |
| [`DynamicEoS/`](DynamicEoS/README.md) | 11 | 6 | 5 | Ch5 non-circular Sub-EoS holonomy, `C^{1,1}` remainder, subspace-tube projection + closures |
| [`Bootstrap/`](Bootstrap/README.md) | 11 | 0 | 11 | Ch5 standalone Bihari–LaSalle bootstraps, ReLU kink slab pullback & Bernstein flip bounds |
| [`Splitting/`](Splitting/README.md) | 17 | 17 | 0 | Ch5 double-suppression SNR, `ceProb`/notch retention, multiclass softmax & `κ_ret` splitting |
| [`Ratchet/`](Ratchet/README.md) | 7 | 7 | 0 | Ch5 adapted Azuma–Hoeffding, `stableRank` confinement, sample dilution & Pythagorean ratchet |
