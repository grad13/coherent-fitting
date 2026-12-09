module

public import Paper.Ch5.DynamicEoS.SubEoSAndSelfStabilization
public import Paper.Ch5.DynamicEoS.HolonomyScaling
public import Paper.Ch5.DynamicEoS.PigeonholeAndRadialBootstrap
public import Paper.Ch5.DynamicEoS.CubicHermiteClosure
public import Paper.Ch5.DynamicEoS.TubeTensionAndDAG
public import Paper.Ch5.DynamicEoS.SubspaceTubeHolonomy

/-!
# Chapter 5 (Bridge 5B) — Dynamic EoS Ceiling and Discrete-Holonomy Confinement from `t = 0`

Standalone Lean 4 formalisation of dynamic Edge-of-Stability self-stabilization and
discrete-holonomy confinement from `t = 0`, importing only `Paper.Shared` and Mathlib:

1. **Lemma 5B.1** (`regimeI_subEoS_envelope_invariance`,
   `regimeI_subEoS_invariance_up_to_T_env`, `regimeI_lipschitz_sharpness_entry_overshoot`):
   Arbitrary-depth `L ≥ 1` sub-EoS invariance from `t = 0`: `r₀ < r_EoS` implies
   `r t ≤ r_EoS` and `S t ≤ 2 / η` for all `t ≤ T_env`, together with the Lipschitz
   sharpness step bound and first-crossing entry overshoot `S t_hit ≤ 2 / η + η * L_S * G_max`.
2. **Lemmas 5B.2–5B.3** (`dynamic_eos_finite_return_and_uniform_ceiling`,
   `dynamic_eos_zero_ps_monotone`, `dynamic_cancellation_tension_ceiling`,
   `relu_kink_death_vs_active_cone_dichotomy`):
   Pure discrete-time third-order self-stabilization return bound (every excursion above
   `2 / η + δ` returns within `K₁ + K₂` steps), uniform all-time dynamic EoS ceiling
   `S t ≤ 2 / η + C_ov`, dynamic cancellation-tension ceiling `τ_k(a) ≤ (2 / η + C_ov) / λ_w`,
   and the `γ_ps = 0` (zero-overshoot `tanh` symmetric witness) vs. `relu` kink-death split.
3. **Lemmas 5B.4–5B.5** (`dynamic_gn_commutator_norm_bound`,
   `dynamic_exact_commutator_norm_bound`, `dynamic_commutator_diameter_bound`,
   `dynamic_holonomy_eta_scaling_taxonomy`,
   `dynamic_eos_vs_bounded_displacement_regime_dichotomy`):
   Dynamic discrete-holonomy commutator norm bound
   `‖[T₁, T₂]‖² ≤ 16 * η² * G_max² * (1 + C_ov * η / 2)²` (both Gauss–Newton and exact
   nonlinear `sgdComm` via segment MVT), the exact four-regime `η`-scaling taxonomy
   (H1–H4), and the regime dichotomy comparing pure dynamic-EoS `O(η⁻¹)` scaling against
   uniformly bounded step-displacement `(C_max / (η⁴ E_0))^(1/3)` pinching on the non-divergent
   finite-step EoS window `η ∈ (η_cross, η_cat)` bounded above by the non-catapult local
   tubular stability cutoff `η < η_cat` (rather than `η → ∞`).
4. **Theorem 5B.6** (`theorem_5B_6_end_to_end_dynamic_eos_holonomy_from_t0`):
   End-to-end assembly from `t = 0` combining Regimes I–II, dynamic cancellation tension,
   and dynamic holonomy confinement.
-/
