# Standalone Lean 4 Formalization (`Paper`)

Machine-checked Lean 4 formalization for:

> **Why Does Deep Learning Generalize? Coherent Fitting**
> Takuo Hamaguchi (2026)

- **Toolchain**: `leanprover/lean4:v4.35.0`
- **Dependencies**: `Mathlib` `v4.35.0` **only** (zero external local dependencies)
- **Verification Status**: **0 `sorry`**, **0 `admit`**, standard foundational axioms only (`propext`, `Classical.choice`, `Quot.sound`)
- **Total Size**: `9` proof modules + `Paper.lean` entrypoint (`15,091` lines)

## Quick Build Instructions

```bash
lake exe cache get
LEAN_NUM_THREADS=1 lake --fail-fast build Paper
```

## Module Inventory

| Module | Lines |
|---|---:|
| `Paper.lean` | 21 |
| `Paper/Ch1.lean` | 4,388 |
| `Paper/Ch2.lean` | 509 |
| `Paper/Ch3.lean` | 2,967 |
| `Paper/Ch4.lean` | 953 |
| `Paper/Ch5.lean` | 2,216 |
| `Paper/Ch5Bridge5A.lean` | 1,656 |
| `Paper/Ch5Bridge5B.lean` | 946 |
| `Paper/Ch5Bridge5C.lean` | 1,222 |
| `Paper/Shared.lean` | 213 |
