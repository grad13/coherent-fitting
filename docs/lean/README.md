# Standalone Lean 4 Formalization (`Paper`)

Machine-checked Lean 4 formalization for:

> **Why Does Deep Learning Generalize? Coherent Fitting**
> Takuo Hamaguchi (2026)

- **Toolchain**: `leanprover/lean4:v4.35.0`
- **Dependencies**: `Mathlib` `v4.35.0` **only** (zero external local dependencies)
- **Verification Status**: **0 `sorry`**, **0 `admit`**, standard foundational axioms only (`propext`, `Classical.choice`, `Quot.sound`)
- **Architecture**: **65 modular `.lean` files** (`39,400+` lines, `2,032` `Paper.*` declarations; `1,616` primary theorem/definition declarations verified by `Lean.collectAxioms`) organized across `Paper/Vanilla/`, `Paper/Shared/`, and `Paper/Ch1/`–`Paper/Ch5/`
- **End-to-End Master Theorem & Non-Vacuity Witness**: `Paper.Ch5Bridge5D.vanilla_coherent_fitting_strict_four_assumptions` (`Paper/Ch5/Ratchet/FourAssumptionMaster.lean`) and constructive 2-layer ReLU witness `Paper.Ch5Bridge5D.four_assumptions_nonvacuous_witness` (`Paper/Ch5/Ratchet/NonVacuityWitness.lean`), formalizing the four standing assumptions (`StandingAssumption1_StepSize`–`StandingAssumption4_DataLaplacian`) over the canonical `ReLU`/`tanh` finite-step mini-batch CE-SGD specification (`Paper/Vanilla/`) and locally scoped stage-tube reduction (`VanillaStageArchitecture`) with non-collapsing first-exit tube propagation (`totalSteps + 2 ≤ τ_exit`), stochastic batch-expectation `1 / n_samples` dilution, joint union bound `≥ 1 - (K * δ_stage + δ_noisy)`, and zero trajectory-index (`t : ℕ`) recurrences

## Quick Build Instructions

```bash
lake exe cache get
LEAN_NUM_THREADS=1 lake --fail-fast build Paper
```

## Modular Package Layout (65 `.lean` Files)

| Directory / Entrypoint | Modules | Scope |
|---|---:|---|
| `Paper.lean` | 1 | Top-level library entrypoint importing all umbrellas |
| `Paper/Shared.lean` & `Paper/Shared/` | 4 | Matrix norms, symmetric groups, and finite-sum calculus helpers |
| `Paper/Vanilla/` | 5 | Canonical `ReLU`/`tanh` multilayer network (`Model.lean`), finite pool (`Data.lean`), softmax cross-entropy (`Loss.lean`), finite-step mini-batch SGD (`Optimizer.lean`), and neuron slices (`MicroscopicSlices.lean`) |
| `Paper/Ch1.lean` & `Paper/Ch1/` | 11 | Section 2.1: Multistage Kronecker transport, Parseval filtration, rational effective-rate law, CC-fiber EoS compactification, and Phase-0 cone alignment (`AlignmentAndWarmup.lean`) |
| `Paper/Ch2.lean` & `Paper/Ch2/` | 4 | Section 2.2: Singular-valley Moore–Penrose Schur complement, Gauss–Newton Cross-Hessian rank, and input-Jacobian sensitivity |
| `Paper/Ch3.lean` & `Paper/Ch3/` | 7 | Section 2.3: Exact finite-step SGD commutator, local Jacobian curl decomposition, $C^3$ non-potential theorem, three-way commutativity dichotomy, and weight-decay grokking separation |
| `Paper/Ch4.lean` & `Paper/Ch4/` | 6 | Section 2.4: Reversible graph Dirichlet Poincaré–Cross-Hessian inequality, boundary-free smooth box Poincaré & 1D ReLU kink counterexample, and PSD Kron harmonic-lift reduction |
| `Paper/Ch5.lean`, `Paper/Ch5Bridge5A`–`5D.lean` & `Paper/Ch5/` | 27 | Section 2.5: Tubular capacity gating, finite-pool $1/m_s$ variance compression, centered `orthComplProj` Sub-EoS holonomy, multiclass coarse CE Fisher attenuation, Azuma–Hoeffding martingale concentration, four-assumption master ratchet, and constructive 2-layer non-vacuity witness |
