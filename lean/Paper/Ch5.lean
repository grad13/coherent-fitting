module

public import Paper.Ch5.Core.KronDoubleSuppression
public import Paper.Ch5.Core.TimescaleAndMainTheorem
public import Paper.Ch5.Core.TubularClosure
public import Paper.Ch5.Core.MicroscopicDischarges

/-!
# Chapter 5 — Kronecker Valleys and Coherent Fitting: Double Suppression, Two-Timescale Separation, and the Formal Coherent Fitting Theorem

Standalone Lean 4 formalisation of the exact Chapter 5 monograph statements:
1. `theorem_5_1_kron_double_suppression_and_ce_margin_notch`:
   (a) Hierarchical block-Laplacian Kron harmonic lifting (`L_IB u_B + L_II (H_blk u_B) = 0`,
       `L_BB u_B + L_BI (H_blk u_B) = L_inter u_B`, exact Dirichlet-energy Pythagorean split),
       identification with conditional expectation `B_k := E[g | F_k]` and mean-zero residual
       `A_k := g - B_k`, `L²` Pythagorean split, and `√m_k` coherent-vs.-orthogonal SNR gain.
   (b) Exact double-suppression bound:
       `‖Ā_k‖² ≤ (λ_in * m_k)⁻¹ * E[‖M‖_F²]` and
       `‖Ā_k‖ ≤ (√λ_in * √m_k)⁻¹ * √E[‖M‖_F²]`.
   (c) Cross-Entropy margin notch `p_i (1 - p_i) ≤ exp (-γ_0)` and `1 - p_i ≤ exp (-γ_0)` for
       `γ_i ≥ γ_0`, all-time lower-stage margin retention without weight freezing, and
       squared-loss counterexample exclusion (`d²/df² [½(f - y)²] = 1`).
2. `theorem_5_2_two_timescale_separation_and_rank_blowup`:
   (a) Two-timescale coherent-fitting vs. label-noise memorisation separation `T_fit < T_mem`
       for `ρ ∈ (0, 1/2)` with non-empty generalization window `[T_fit, T_mem)`, and window
       collapse at pure random labels `ρ = 1/2`.
   (b) Coherent Cross-Hessian cap vs. sample-gradient memorisation rank blowup:
       width-independent cap `rank(M), stableRank(M) ≤ p_k` on a `p_k`-dimensional coherent
       stratum `F_{π_k}` (`v_coh`), contrasted with the `P × n` sample-indexed memorisation
       gradient matrix `V_mem` (`v_mem : Fin n → E`), whose rank jumps to `n` and
       `stableRank(V_mem) ≥ (2/3) * n` whenever ambient parameter dimension `P ≥ n`
       (even when sample count `n > d_in`).
3. `theorem_5_3_formal_coherent_fitting_main_theorem`:
   Sufficiency (ordered finite crossing times `0 < T_0 < ... < T_{K-1} < T_mem`, Kron harmonic
   lift = conditional expectation, non-frozen lower-stage retention inside nested Kronecker strata
   `F_{π_0} ≤ ... ≤ F_{π_{K-1}}`, width-independent Cross-Hessian rank cap, and unbounded window at
   zero noise) together with all five sharp converses (random labels, squared loss, prime width &
   orthogonal lookup, bilateral Cross-Hessian misalignment, and `η = 0` commuting limit).
-/
