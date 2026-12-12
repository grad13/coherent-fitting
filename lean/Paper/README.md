# `Paper/` — 5-Layer Lean 4 Architecture (`0 sorry`, Standard Axioms Only)

`Paper/` formalizes *Why Does Deep Learning Generalize? Coherent Fitting* in a strict **one-way 5-layer DAG**
with zero cyclic imports, zero `sorry`/`admit`, and every `.lean` module verified under `[propext, Classical.choice, Quot.sound]`.

## Layer Map

| Layer | Directory | Role |
|---|---|---|
| **0 (Definitions)** | [`Vanilla/`](Vanilla/README.md) | Strictly 4 files defining `VanillaActivation` (`.relu`/`.tanh`), `VanillaParams`, softmax CE loss, and `VanillaSetting` SGD |
| **0 (Math)** | [`Math/`](Math/README.md) | 100 assumption-free math modules (incl. static `VanillaStageArchitecture`, `StagePartition`, `BackpropCorrectness`, `DiscreteSecant`, and standalone chapter-section theorems) |
| **1 (Assumptions)** | `Assumptions.lean` & [`Assumptions/`](Assumptions/README.md) | Centralized four standing assumptions (`A2 → A1 → A3 → A4`, **59** general `VanillaSetting` fields + pure `def`s, **0 proofs**, **0 corridor/retention/Grönwall stuffing**, **0 `vanillaCESGDStep` calls**) |
| **2 (Derived)** | [`Derived/`](Derived/README.md) | 21 modules deriving regularity, finite-step tension relaxation, Jacobian-frame bridge, quotient-valley dichotomy, origin Softmax expansion, stage drift, AM-GM barrier retention, Azuma–Hoeffding tails, tube generalization, and the interlocking three-limit collapse trilemma |
| **3 (Chapters)** | [`Chapters/`](Chapters/README.md) | 6 modules: `Ch1`–`Ch4` chapter bridges plus `Ch5_CoherentFitting` and `Ch5_CoherentFittingV2` |
| **4 (Witnesses)** | [`Witnesses/`](Witnesses/README.md) | Shared complete-graph Poincaré toolkit `Common/` (3 files) plus balanced full-rank `FlagshipTwoStageReLU` and stationary CC-fiber `TanhInterpolationFiber` witnesses (`n_samples = 256`, `batchSize = 64`, `η = 1 / 200`) |
