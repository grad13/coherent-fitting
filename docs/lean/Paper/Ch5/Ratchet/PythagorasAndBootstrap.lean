module

public import Paper.Shared
import Mathlib.Tactic

/-!
# Paper.Ch5.Ratchet.PythagorasAndBootstrap — Pythagorean Stage Handoff & First-Exit Local Tube Bootstrap
-/

namespace Paper.Ch5Bridge5D

open Paper.Shared
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Hilbert-Space Pythagorean Stage-Handoff Identity & Strict Contraction -/

/-- **Orthogonal Projection Stage-Handoff Absorption (`starProjection_handoff_absorption`)**:
For nested subspaces `U_s ≤ U_next` with orthogonal projections on a real inner-product space `E`,
`U_next.starProjection` fixes `U_s.starProjection θ` and projects the stage-`s` normal residual
`θ - U_s.starProjection θ` onto the inter-stage detail band
`U_next.starProjection θ - U_s.starProjection θ`. -/
lemma starProjection_handoff_absorption
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {U_s U_next : Submodule ℝ E} [U_s.HasOrthogonalProjection] [U_next.HasOrthogonalProjection]
    (h_nested : U_s ≤ U_next) (θ : E) :
    (U_next.starProjection (U_s.starProjection θ : E) : E) = (U_s.starProjection θ : E) ∧
    (U_next.starProjection (θ - (U_s.starProjection θ : E)) : E) =
      (U_next.starProjection θ : E) - (U_s.starProjection θ : E) := by
  have hw_mem : (U_s.starProjection θ : E) ∈ U_next :=
    h_nested (U_s.starProjection_apply_mem θ)
  have hfix : (U_next.starProjection (U_s.starProjection θ : E) : E) =
      (U_s.starProjection θ : E) := by
    set w : E := (U_s.starProjection θ : E)
    have hdiff_mem : w - (U_next.starProjection w : E) ∈ U_next :=
      U_next.sub_mem hw_mem (U_next.starProjection_apply_mem w)
    have horth : inner ℝ (w - (U_next.starProjection w : E))
        (w - (U_next.starProjection w : E)) = 0 :=
      U_next.starProjection_inner_eq_zero w (w - (U_next.starProjection w : E)) hdiff_mem
    rw [inner_self_eq_zero, sub_eq_zero] at horth
    exact horth.symm
  refine ⟨hfix, ?_⟩
  rw [map_sub, hfix]

/-- **Hilbert-Space Pythagorean Stage-Handoff Identity (`pythagorean_stage_handoff_identity`)**:
For nested subspaces `U_s ≤ U_next` of a real inner-product space `E` with orthogonal projections,
every `θ : E` satisfies:
1. Inter-stage band vs. next-stage normal orthogonality:
   `inner ℝ ((U_next.starProjection θ : E) - (U_s.starProjection θ : E)) (θ - (U_next.starProjection θ : E)) = 0`;
2. Exact Pythagorean stage-handoff identity:
   `‖θ - (U_s.starProjection θ : E)‖ ^ 2 = ‖(U_next.starProjection θ : E) - (U_s.starProjection θ : E)‖ ^ 2 + ‖θ - (U_next.starProjection θ : E)‖ ^ 2`. -/
theorem pythagorean_stage_handoff_identity
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {U_s U_next : Submodule ℝ E} [U_s.HasOrthogonalProjection] [U_next.HasOrthogonalProjection]
    (h_nested : U_s ≤ U_next) (θ : E) :
    inner ℝ ((U_next.starProjection θ : E) - (U_s.starProjection θ : E))
      (θ - (U_next.starProjection θ : E)) = 0 ∧
    ‖θ - (U_s.starProjection θ : E)‖ ^ 2 =
      ‖(U_next.starProjection θ : E) - (U_s.starProjection θ : E)‖ ^ 2 +
        ‖θ - (U_next.starProjection θ : E)‖ ^ 2 := by
  have hw_mem : (U_next.starProjection θ : E) - (U_s.starProjection θ : E) ∈ U_next :=
    U_next.sub_mem (U_next.starProjection_apply_mem θ)
      (h_nested (U_s.starProjection_apply_mem θ))
  have horth :
      inner ℝ ((U_next.starProjection θ : E) - (U_s.starProjection θ : E))
        (θ - (U_next.starProjection θ : E)) = 0 := by
    rw [real_inner_comm]
    exact U_next.starProjection_inner_eq_zero θ
      ((U_next.starProjection θ : E) - (U_s.starProjection θ : E)) hw_mem
  refine ⟨horth, ?_⟩
  have hsplit :
      θ - (U_s.starProjection θ : E) =
        ((U_next.starProjection θ : E) - (U_s.starProjection θ : E)) +
          (θ - (U_next.starProjection θ : E)) := by abel
  rw [hsplit, norm_add_sq_real, horth]
  ring

/-- **Strict Pythagorean Stage-Handoff Normal-Distance Contraction
(`pythagorean_stage_handoff_strict_contraction`)**:
If `U_s ≤ U_next`, `‖θ - P_{U_s} θ‖ ≤ δ_s`, `0 < ε_next ≤ ‖P_{U_next} θ - P_{U_s} θ‖`, and
`δ_s ≤ δ_next`, then at handoff into `U_next`:
1. `‖θ - (U_next.starProjection θ : E)‖ ^ 2 ≤ δ_s ^ 2 - ε_next ^ 2`,
2. `‖θ - (U_next.starProjection θ : E)‖ ^ 2 < δ_s ^ 2`, and
3. `‖θ - (U_next.starProjection θ : E)‖ < δ_next`. -/
theorem pythagorean_stage_handoff_strict_contraction
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {U_s U_next : Submodule ℝ E} [U_s.HasOrthogonalProjection] [U_next.HasOrthogonalProjection]
    (h_nested : U_s ≤ U_next) (θ : E) {δ_s δ_next ε_next : ℝ}
    (htub_s : ‖θ - (U_s.starProjection θ : E)‖ ≤ δ_s)
    (hε_pos : 0 < ε_next)
    (hseed_next : ε_next ≤ ‖(U_next.starProjection θ : E) - (U_s.starProjection θ : E)‖)
    (hδ_mono : δ_s ≤ δ_next) :
    ‖θ - (U_next.starProjection θ : E)‖ ^ 2 ≤ δ_s ^ 2 - ε_next ^ 2 ∧
    ‖θ - (U_next.starProjection θ : E)‖ ^ 2 < δ_s ^ 2 ∧
    ‖θ - (U_next.starProjection θ : E)‖ < δ_next := by
  have hpyth := (pythagorean_stage_handoff_identity h_nested θ).2
  have hδs_nn : 0 ≤ δ_s := le_trans (norm_nonneg _) htub_s
  have hδn_nn : 0 ≤ δ_next := le_trans hδs_nn hδ_mono
  have htub_sq : ‖θ - (U_s.starProjection θ : E)‖ ^ 2 ≤ δ_s ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) htub_s 2
  have hseed_sq :
      ε_next ^ 2 ≤ ‖(U_next.starProjection θ : E) - (U_s.starProjection θ : E)‖ ^ 2 :=
    pow_le_pow_left₀ hε_pos.le hseed_next 2
  have h1 : ‖θ - (U_next.starProjection θ : E)‖ ^ 2 ≤ δ_s ^ 2 - ε_next ^ 2 := by
    linarith
  have h2 : ‖θ - (U_next.starProjection θ : E)‖ ^ 2 < δ_s ^ 2 := by
    have hε_sq_pos : 0 < ε_next ^ 2 := sq_pos_of_pos hε_pos
    linarith
  have h3 : ‖θ - (U_next.starProjection θ : E)‖ < δ_next := by
    have hδ_sq_mono : δ_s ^ 2 ≤ δ_next ^ 2 := pow_le_pow_left₀ hδs_nn hδ_mono 2
    have hlt_sq : ‖θ - (U_next.starProjection θ : E)‖ ^ 2 < δ_next ^ 2 :=
      lt_of_lt_of_le h2 hδ_sq_mono
    by_contra hge
    push Not at hge
    have hge_sq : δ_next ^ 2 ≤ ‖θ - (U_next.starProjection θ : E)‖ ^ 2 :=
      pow_le_pow_left₀ hδn_nn hge 2
    linarith
  exact ⟨h1, h2, h3⟩

/-! ## Section 2: Discrete First-Exit Stopping-Time Local Tube Bootstrap -/

/-- **Zero-Lookahead Horizon Tube Bootstrap (`first_exit_horizon_tube_bootstrap`)**:
By strong prefix induction on `[T_s, T_s + ΔT_max]`, initial residence `P_tube T_s` together with
the purely causal one-step bootstrap `(∀ τ ∈ [T_s, t], P_tube τ) → P_tube (t + 1)` for
`T_s ≤ t < T_s + ΔT_max` guarantees `P_tube t` across `[T_s, T_s + ΔT_max]` and forces every
first-exit time `τ_exit ≥ T_s` with `¬ P_tube τ_exit` to satisfy `T_s + ΔT_max < τ_exit`. -/
lemma first_exit_horizon_tube_bootstrap
    {T_s ΔT_max : ℕ} {P_tube : ℕ → Prop}
    (h_init : P_tube T_s)
    (h_boot : ∀ t : ℕ, T_s ≤ t → t < T_s + ΔT_max →
      (∀ τ : ℕ, T_s ≤ τ → τ ≤ t → P_tube τ) → P_tube (t + 1)) :
    (∀ t : ℕ, T_s ≤ t → t ≤ T_s + ΔT_max → P_tube t) ∧
    (∀ τ_exit : ℕ, T_s ≤ τ_exit → ¬ P_tube τ_exit → T_s + ΔT_max < τ_exit) := by
  have hprefix : ∀ k : ℕ, k ≤ ΔT_max → ∀ j : ℕ, j ≤ k → P_tube (T_s + j) := by
    intro k
    induction k with
    | zero =>
      intro _ j hj
      have hj0 : j = 0 := Nat.eq_zero_of_le_zero hj
      subst hj0
      simpa using h_init
    | succ k ih =>
      intro hk1 j hj
      have hk : k ≤ ΔT_max := Nat.le_of_succ_le hk1
      by_cases hjk : j ≤ k
      · exact ih hk j hjk
      · have hjeq : j = k + 1 := by omega
        subst hjeq
        have hhist : ∀ τ : ℕ, T_s ≤ τ → τ ≤ T_s + k → P_tube τ := by
          intro τ hlo hhi
          have hsub : τ = T_s + (τ - T_s) := by omega
          rw [hsub]
          exact ih hk (τ - T_s) (by omega)
        have hstep := h_boot (T_s + k) (Nat.le_add_right T_s k) (by omega) hhist
        simpa [Nat.add_assoc] using hstep
  have hall : ∀ t : ℕ, T_s ≤ t → t ≤ T_s + ΔT_max → P_tube t := by
    intro t hlo hhi
    have hsub : t = T_s + (t - T_s) := by omega
    rw [hsub]
    exact hprefix ΔT_max le_rfl (t - T_s) (by omega)
  refine ⟨hall, ?_⟩
  intro τ_exit hlo hnot
  by_contra hle
  push Not at hle
  exact hnot (hall τ_exit hlo hle)

/-- **Discrete First-Exit Stopping-Time Local Tube Bootstrap (`first_exit_local_tube_bootstrap`)**:
Eliminates `assump:5-2(ii)` with zero global or future-trajectory assumptions:
if `P_tube T_s` holds at stage start `T_s`, the one-step causal bootstrap holds for
`T_s ≤ t < T_s + ΔT_max`, and local tube residence implies stage-`s` margin reaches `γ₀` at some
`T_next` with `T_s < T_next ≤ T_s + ΔT_max`, then:
1. `P_tube t` holds for all `t ∈ [T_s, T_s + ΔT_max]` (and hence all `t ∈ [T_s, T_next]`), and
2. Every first-exit stopping time `τ_exit ≥ T_s` with `¬ P_tube τ_exit` strictly exceeds the
   saturation handoff time: `T_next < τ_exit`. -/
theorem first_exit_local_tube_bootstrap
    {T_s ΔT_max : ℕ} {P_tube : ℕ → Prop} {m_s : ℕ → ℝ} {γ₀ : ℝ}
    (h_init : P_tube T_s)
    (h_boot : ∀ t : ℕ, T_s ≤ t → t < T_s + ΔT_max →
      (∀ τ : ℕ, T_s ≤ τ → τ ≤ t → P_tube τ) → P_tube (t + 1))
    (h_sat : ∃ T_next : ℕ, T_s < T_next ∧ T_next ≤ T_s + ΔT_max ∧
      ((∀ t : ℕ, T_s ≤ t → t ≤ T_next → P_tube t) → γ₀ ≤ m_s T_next)) :
    (∀ t : ℕ, T_s ≤ t → t ≤ T_s + ΔT_max → P_tube t) ∧
    ∃ T_next : ℕ,
      T_s < T_next ∧
      T_next ≤ T_s + ΔT_max ∧
      (∀ t : ℕ, T_s ≤ t → t ≤ T_next → P_tube t) ∧
      γ₀ ≤ m_s T_next ∧
      (∀ τ_exit : ℕ, T_s ≤ τ_exit → ¬ P_tube τ_exit → T_next < τ_exit) := by
  obtain ⟨hall, hexit_hor⟩ := first_exit_horizon_tube_bootstrap h_init h_boot
  rcases h_sat with ⟨T_next, hT_gt, hT_le, hT_margin⟩
  have hsub_tube : ∀ t : ℕ, T_s ≤ t → t ≤ T_next → P_tube t :=
    fun t hlo hhi => hall t hlo (le_trans hhi hT_le)
  refine ⟨hall, T_next, hT_gt, hT_le, hsub_tube, hT_margin hsub_tube, ?_⟩
  intro τ_exit hlo hnot
  exact lt_of_le_of_lt hT_le (hexit_hor τ_exit hlo hnot)

end
end
end Paper.Ch5Bridge5D
