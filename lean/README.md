# Standalone Lean 4 Formalization (`Paper`)

Machine-checked Lean 4 formalization for:

> **Cancellation Tension, Discrete Holonomy, and Coherent Fitting under Finite-Step SGD**
> Takuo Hamaguchi (2026)

- **Toolchain**: `leanprover/lean4:v4.35.0`
- **Dependencies**: `Mathlib` `v4.35.0` **only** (zero external local dependencies)
- **Verification Status**: **0 `sorry`**, **0 `admit`**, standard foundational axioms only (`propext`, `Classical.choice`, `Quot.sound`)
- **Total Size**: `10` proof modules + `Paper.lean` entrypoint (`10,852` lines)

## Quick Build Instructions

With [`elan` / Lean 4](https://leanprover-community.github.io/get_started.html) installed:

```bash
lake exe cache get
lake --fail-fast build Paper
```

## Module Inventory

| Module | Lines |
|---|---:|
| `Paper/Ch1.lean` | 1,982 |
| `Paper/Ch2.lean` | 505 |
| `Paper/Ch3.lean` | 1,820 |
| `Paper/Ch4.lean` | 303 |
| `Paper/Ch5.lean` | 2,136 |
| `Paper/Ch5Bridge5A.lean` | 1,338 |
| `Paper/Ch5Bridge5B.lean` | 729 |
| `Paper/Ch5Bridge5C.lean` | 835 |
| `Paper/Ch6.lean` | 972 |
| `Paper/Shared.lean` | 213 |
