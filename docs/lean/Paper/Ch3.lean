module

public import Paper.Ch3.ExactCommutator
public import Paper.Ch3.HelmholtzHodge
public import Paper.Ch3.NonPotentialLoopWork
public import Paper.Ch3.CalculusWitnesses
public import Paper.Ch3.CommutativityDichotomy
public import Paper.Ch3.WeightDecayAndC11

/-!
# Chapter 3 — Discrete Holonomy, `fsHHd`, SGD Commutators, and Grokking Separation

Standalone Lean 4 formalisation of the exact Chapter 3 statements:
1. `theorem_3_1_exact_sgd_commutator_and_projection_hierarchy`:
   Exact finite-step SGD commutator identity `C = η (Δ_stale(B₂, θ, T_{B₁} θ) - Δ_stale(B₁, θ, T_{B₂} θ))`
   `= -η (Δ_{12} - Δ_{21})`, identical-batch cancellation `B₁ = B₂ ⇒ C = 0`, zero cross-staleness
   commutativity, and multistage orthogonal projection monotonicity `‖P_{U₀}(C)‖² ≤ ‖P_{U₁}(C)‖² ≤ ‖C‖²`.
2. `theorem_3_2_helmholtz_hodge_and_magnus_drift`:
   Finite-step SGD Helmholtz–Hodge decomposition (`fsHHd`) into conservative `SymZero` potential
   gradient plus divergence-free Frobenius-orthogonal non-conservative curl `(η / 2)[H₂, H₁]`,
   epoch-scale discrete Magnus drift identity, and concrete non-vanishing Binary CE witnesses for
   both `Real.tanh` and `relu`.
3. `theorem_3_3_commutativity_dichotomy_and_staircase`:
   Three-way finite-step Binary CE SGD commutativity dichotomy (Regimes 1–3) and two-stage
   commutator staircase (`U₀ ≤ U₁ ≤ E`) for both `Real.tanh` and `relu`.
4. `theorem_3_4_weight_decay_commutator_and_grokking_separation`:
   Exact weight-decayed commutator identity, zero-offset subspace invariance, and selective
   grokking separation (Regime 1 commutes for all `λ, η`; Regime 2 commutes at `λ = 0` and breaks
   commutativity for every `λ ≠ 0, η ≠ 0`) for both `Real.tanh` and `relu`.
-/
