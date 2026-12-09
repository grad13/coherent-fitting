module

public import Paper.Ch5.MultilayerBootstrap.AnisotropicBihari
public import Paper.Ch5.MultilayerBootstrap.SignalAndVariance
public import Paper.Ch5.MultilayerBootstrap.TimeIntegratedAndGridNet
public import Paper.Ch5.MultilayerBootstrap.ConcreteReLUAndBernstein
public import Paper.Ch5.MultilayerBootstrap.MultilayerSlabPullback

/-!
# Chapter 5 — Bridge 5A: Self-Consistent Multi-Layer Spectral Bounds, Non-Circular Closure, and Stochastic Mini-Batch Variance Suppression

Standalone Lean 4 formalisation (importing only `Paper.Shared` and Mathlib) of the
self-consistent multi-layer spectral bootstrap, non-circular alignment horizon closure,
and stochastic mini-batch expectation variance bound:

1. **Elementary Primitives**:
   - `softmax_hessian_quad_le_half` (Proposition 0.1: `L_CE = 1/2`).
   - `one_sub_mul_le_one_add_pow_inv` (Proposition 0.2: `(1 + u)^{-p} ≥ 1 - p u`).
   - `depth_independent_amplification_le_exp`: `(1 + 1/L)^L ≤ exp 1`.
2. **Theorem 1.2 (`discrete_bihari_lasalle_L1`, `discrete_bihari_lasalle_bound`,
   `theorem_1_2_discrete_bihari_lasalle`)**:
   Closed-form uniform discrete Bihari–LaSalle spectral bounds for `L = 1` and `L ≥ 2`.
3. **Theorem 1.3 (`anisotropic_multilayer_spectral_bootstrap`,
   `theorem_1_3_anisotropic_bootstrap_canonical`)**:
   Anisotropic `(B_ℓ, α)`-bootstrap and depth-independent `α = 1/L` amplification
   `(1 + 1/L)^L ≤ exp 1`, giving `Λ_up`, `Λ_down`, and `Λ_down_tilde` bounds for all
   `η * t ≤ T_spec`.
4. **Theorem 2.3 (`forward_telescoping_perturbation`, `backward_telescoping_perturbation`,
   `coherent_signal_persistence_half_floor`, `theorem_2_3_coherent_signal_persistence`)**:
   Multi-layer forward/backward telescoping perturbation and finite-horizon coherent signal
   persistence `ς * β_r^{(ℓ, t)} ≥ β_0^{(ℓ)} / 2 > 0` and transverse bias control for
   `η * t ≤ H_coh`.
5. **Lemma 3.1 & Theorem 3.2 (`lemma_3_1_horizon_feasibility`,
   `bridge5a_bootstrap_window_closure`, `theorem_3_2_noncircular_closure`)**:
   Non-circular closure `1 ≤ t_0 < T_coh` placing the layer-`ℓ` tubular alignment time `t_0`
   strictly inside the self-consistent horizon `T_coh`, together with the self-consistent
   spectral/signal invariants on `[0, T_coh]` and the three-term alignment budget `γ̄ ≤ γ_* < 1`.
6. **Stochastic Mini-Batch Expectation Variance Bound (`vecExpect`, `expectNormSq`,
   `stochastic_minibatch_variance_reduction`, `iid_minibatch_pairwise_uncorrelated`,
   `uniform_iid_pool_minibatch_variance_compression`,
   `theorem_5_2_part1_expected_transverse_leakage_bound`)**:
   Exact finite-probability mini-batch variance reduction `E[‖Ā_s‖₂²] = (1 / m²) ∑_i E[‖ξ_i‖₂²]`
   under pairwise uncorrelated draws in expectation (including an explicit first-principles proof
   on the uniform product sample space `Ω = Fin m → Fin N` for any zero-sum `N`-point pool
   `∑ u, ξ u = 0` with zero assumption on `U(x)`), yielding
   `E[‖Ā_s‖₂²] ≤ (1 / (λ_in * m)) * E[‖M_b‖_F²]`.
-/
