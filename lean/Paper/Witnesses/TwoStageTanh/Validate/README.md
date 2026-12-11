# `Paper/Witnesses/TwoStageTanh/Validate/` — Layer 2: Condition Validation

Validates the standing conditions on `Setting/` for `TwoStageTanh` following the strict DAG `Base/ → (Margin/ ∥ Commutator/) → Records/` (zero generic lemmas; zero imports of `Main.lean` or sibling witnesses).

| Sub-Directory | Files | Responsibility |
|---|---|---|
| [`Base/`](Base/README.md) | 3 | Layer 2a — Concrete backprop unpacking, local ball bounds, and (for `TwoStageTanh`) symmetry subspace projections. |
| [`Margin/`](Margin/README.md) | 3 | Layer 2b — Exact margin gradient formula, Fréchet differentiability / Lipschitz regularity, signal alignment, and Jacobian regularity. |
| [`Commutator/`](Commutator/README.md) | 2 | Layer 2c — Two-step SGD commutator decomposition, step sensitivity, curvature bounds, and Sub-EoS holonomy condition. |
| [`Records/`](Records/README.md) | 4 | Layer 2d — Assembly of concrete `VanillaStageArchitecture`, step-size/batch (`A1`/`A2`), small-init (`A3`), and data-Laplacian (`A4`) records. |
