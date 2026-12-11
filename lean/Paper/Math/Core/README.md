# `Paper/Math/Core/` — Layer 0 Shared Mathematical Primitives

Minimal Mathlib-only mathematical primitives and the Layer-0 base umbrella shared across all
chapters (`Ch1`–`Ch5`) and [`../../Vanilla/`](../../Vanilla/README.md).

## Files (2 — both in `Ch5` transitive core)

| File | Status | Key Declarations & Role |
|---|---|---|
| `Primitives.lean` | `Ch5` core | `relu`, `frobNormSq`, `expect`, `vecMean`, `vecVar`, `coarseGrad` — minimal Mathlib-only shared primitives |
| `Base.lean` | `Ch5` core | Umbrella re-exporting `Primitives` and all 7 [`../VanillaBounds/`](../VanillaBounds/README.md) modules (`BallGradBounds`, `LipschitzBounds`, `PermEquivariance`, etc.) |
