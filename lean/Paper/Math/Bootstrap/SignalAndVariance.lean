module

public import Paper.Math.Bootstrap.SignalPersistence
import Mathlib.Tactic

/-!
# Chapter 5 — Non-Circular Closure (Theorem 3.2) & Stochastic Mini-Batch Variance Compression
-/

namespace Paper.Math.Bootstrap

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Theorem 3.2 (Master non-circular multi-layer bootstrap & Bridge 4 alignment closure):
combines Lemma 3.1, Theorem 1.3(3), Theorem 2.3, and the three-term alignment budget
`γ̄ ≤ γ_* < 1` at `t = t_0 < T_coh`. -/
theorem theorem_3_2_noncircular_closure {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1))
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {u_hat : E} (hu : ‖u_hat‖ = 1)
    {η D_CE R γ_star γ_rem c0 ρ_ℓ0 ρmin K_coh ε_det0 ς : ℝ}
    {m : ℕ} {ζ lam_min M_max V_inter : ℝ}
    (ρ : Fin (L + 1) → ℝ) (hρ : ∀ s, 0 < ρ s) (hρmin : ∀ s, s ≠ ℓ → ρmin ≤ ρ s)
    (hη : 0 < η) (hD : 0 < D_CE) (hR : 0 < R)
    (hγ_star : γ_star < 1) (hγ_rem_pos : 0 < γ_rem)
    (hγ_rem_def : γ_rem = γ_star - 2 * ε_det0 / (c0 * R * P0_excl ℓ ρ))
    (hε_det0 : 0 ≤ ε_det0)
    (hc0 : 0 < c0) (hρ_ℓ0 : 0 < ρ_ℓ0) (hρmin_pos : 0 < ρmin) (hK : 0 < K_coh)
    (hς : ς = 1 ∨ ς = -1)
    (hm : 0 < m) (hζ : 0 < ζ) (hlam : 0 < lam_min)
    (hcond1 : ρ_ℓ0 * (ρ ℓ + 12 * Real.exp 1 * D_CE / (γ_rem * c0) * ρ_ℓ0) <
      γ_rem * c0 / (6 * Real.exp 1 * (L : ℝ) * D_CE) * ρmin ^ 2)
    (hcond2 : 36 * K_coh / (γ_rem ^ 2 * (c0 * R * P0_excl ℓ ρ) ^ 2) * ρ_ℓ0 < 1)
    (W_norm Δ_norm : ℕ → Fin (L + 1) → ℝ)
    (hW_nonneg : ∀ τ s, 0 ≤ W_norm τ s)
    (hW0 : ∀ s, W_norm 0 s ≤ ρ s ∧ Δ_norm 0 s = 0)
    (hWstep : ∀ τ s,
      let g_bound := D_CE * R * ∏ r ∈ Finset.univ.erase s, W_norm τ r
      W_norm (τ + 1) s ≤ W_norm τ s + η * g_bound ∧
      Δ_norm (τ + 1) s ≤ Δ_norm τ s + η * g_bound)
    (b : ℕ → E)
    (hb_drift : ∀ t : ℕ,
      η * (t : ℝ) ≤ T_spec hL ℓ D_CE R
        (ρ ℓ + 12 * Real.exp 1 * D_CE / (γ_rem * c0) * ρ_ℓ0) ((L : ℝ)⁻¹) ρ →
      ‖b t - b 0‖ ≤ η * (t : ℝ) * K_coh)
    (hβ_init : c0 * R * P0_excl ℓ ρ ≤ ς * inner ℝ (b 0) u_hat)
    (he_init : ‖b 0 - inner ℝ (b 0) u_hat • u_hat‖ ≤ ε_det0)
    (hη_ub1 : η <
      (min (T_spec hL ℓ D_CE R (ρ ℓ + 12 * Real.exp 1 * D_CE / (γ_rem * c0) * ρ_ℓ0)
              ((L : ℝ)⁻¹) ρ)
           (γ_rem * (c0 * R * P0_excl ℓ ρ) / (6 * K_coh)) -
        6 * ρ_ℓ0 / (γ_rem * (c0 * R * P0_excl ℓ ρ))) / 2)
    (hη_ub2 :
      let β0 := c0 * R * P0_excl ℓ ρ
      let S_up := Finset.univ.filter (fun s : Fin (L + 1) => s.val < ℓ.val)
      let Λ_up_cap := Real.exp 1 * ∏ s ∈ S_up, ρ s
      let t_var := 72 / (ζ * (m : ℝ) * γ_rem ^ 2 * β0 ^ 2) *
        (Λ_up_cap ^ 2 * M_max ^ 2 / lam_min + V_inter ^ 2)
      let H_coh_star := min (T_spec hL ℓ D_CE R
          (ρ ℓ + 12 * Real.exp 1 * D_CE / (γ_rem * c0) * ρ_ℓ0) ((L : ℝ)⁻¹) ρ)
        (γ_rem * β0 / (6 * K_coh))
      η < H_coh_star / ((max 1 (Nat.ceil t_var) : ℕ) + 1 : ℝ)) :
    let β0 := c0 * R * P0_excl ℓ ρ
    let B_ℓ := ρ ℓ + 12 * Real.exp 1 * D_CE / (γ_rem * c0) * ρ_ℓ0
    let H_init := 6 * ρ_ℓ0 / (γ_rem * β0)
    let H_coh_star := min (T_spec hL ℓ D_CE R B_ℓ ((L : ℝ)⁻¹) ρ) (γ_rem * β0 / (6 * K_coh))
    let S_up := Finset.univ.filter (fun s : Fin (L + 1) => s.val < ℓ.val)
    let S_down := Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val + 1 < s.val)
    let Λ_up_cap := Real.exp 1 * ∏ s ∈ S_up, ρ s
    let Λ_down_cap := Real.exp 1 * ∏ s ∈ S_down, ρ s
    let t_var := 72 / (ζ * (m : ℝ) * γ_rem ^ 2 * β0 ^ 2) *
      (Λ_up_cap ^ 2 * M_max ^ 2 / lam_min + V_inter ^ 2)
    let t0 : ℕ := max (Nat.ceil (H_init / η)) (max (Nat.ceil t_var) 1)
    let T_coh : ℕ := Nat.floor (H_coh_star / η)
    let β : ℕ → ℝ := fun τ => inner ℝ (b τ) u_hat
    let e_det : ℕ → E := fun τ => b τ - β τ • u_hat
    let ε_det_cap := ε_det0 + γ_rem / 6 * β0
    let γ_bar :=
      ρ_ℓ0 / (η * (t0 : ℝ) * (β0 / 2)) +
      ε_det_cap / (β0 / 2) +
      Real.sqrt (2 / (ζ * (t0 : ℝ) * (m : ℝ))) * (2 / β0) *
        Real.sqrt (Λ_up_cap ^ 2 * M_max ^ 2 / lam_min + V_inter ^ 2)
    -- (1) Strict horizon ordering, zero circularity
    (1 ≤ t0 ∧ t0 < T_coh ∧ η * (T_coh : ℝ) ≤ H_coh_star) ∧
    -- (2) Self-consistent spectral & coherent-signal invariants on [0, T_coh]
    (∀ t ≤ T_coh,
      ∏ s ∈ S_up, W_norm t s ≤ Λ_up_cap ∧
      ∏ s ∈ S_down, W_norm t s ≤ Λ_down_cap ∧
      β0 / 2 ≤ ς * β t ∧ 0 < ς * β t ∧
      ‖e_det t‖ ≤ ε_det_cap) ∧
    -- (3) Bridge 4 / Theorem A^{(L)} alignment budget closes strictly inside [0, T_coh]
    (γ_bar ≤ γ_star ∧ γ_bar < 1) := by
  intro β0 B_ℓ H_init H_coh_star S_up S_down Λ_up_cap Λ_down_cap t_var t0 T_coh β e_det
    ε_det_cap γ_bar
  have hP0 : 0 < P0_excl ℓ ρ := P0_excl_pos ℓ hρ
  have hβ0 : 0 < β0 := by dsimp [β0]; positivity
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hγ_rem_lt1 : γ_rem < 1 := by
    have hnonneg : 0 ≤ 2 * ε_det0 / β0 := div_nonneg (by linarith) hβ0.le
    linarith
  have hfeas := lemma_3_1_horizon_feasibility hL ℓ hD hR hγ_rem_pos hc0 hρ_ℓ0 hρmin_pos hK
    ρ hρ hρmin hcond1 hcond2
  obtain ⟨hB_gt, hH_pos, hH_lt⟩ := hfeas
  have hvar_rad_nn : 0 ≤ Λ_up_cap ^ 2 * M_max ^ 2 / lam_min + V_inter ^ 2 := by positivity
  have ht_var_nn : 0 ≤ t_var := by dsimp [t_var]; positivity
  have hwin := bridge5a_bootstrap_window_closure hH_pos hH_lt ht_var_nn hη hη_ub1 hη_ub2
  obtain ⟨h1_le_t0, ht0_lt_T, hH_init_le, ht_var_le, hT_le⟩ := hwin
  refine ⟨⟨h1_le_t0, ht0_lt_T, hT_le⟩, ?_, ?_⟩
  · intro t ht_le
    have hηt_le_H : η * (t : ℝ) ≤ H_coh_star := by
      have ht_cast : (t : ℝ) ≤ (T_coh : ℝ) := by exact_mod_cast ht_le
      exact le_trans (mul_le_mul_of_nonneg_left ht_cast hη.le) hT_le
    have hηt_spec : η * (t : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ ((L : ℝ)⁻¹) ρ :=
      le_trans hηt_le_H (min_le_left _ _)
    have hηt_coh_tight : η * (t : ℝ) ≤ γ_rem * β0 / (6 * K_coh) :=
      le_trans hηt_le_H (min_le_right _ _)
    have hηt_coh : η * (t : ℝ) ≤
        min (T_spec hL ℓ D_CE R B_ℓ ((L : ℝ)⁻¹) ρ) (β0 / (2 * K_coh)) := by
      refine le_min hηt_spec (le_trans hηt_coh_tight ?_)
      have hdiv : γ_rem * β0 / (6 * K_coh) ≤ β0 / (2 * K_coh) := by
        rw [div_le_div_iff₀ (by positivity) (by positivity)]
        have hbk : 0 < β0 * K_coh := mul_pos hβ0 hK
        nlinarith only [hγ_rem_lt1, hbk]
      exact hdiv
    have hboot := theorem_1_3_anisotropic_bootstrap_canonical hL ℓ hη hD hR ρ hρ hB_gt
      W_norm Δ_norm hW_nonneg hW0 hWstep t hηt_spec
    have hpers := theorem_2_3_coherent_signal_persistence hu hς hβ0 hK b hb_drift
      hβ_init he_init t hηt_coh
    have hdrift_tight : η * (t : ℝ) * K_coh ≤ γ_rem / 6 * β0 := by
      have h1 := (le_div_iff₀ (show (0 : ℝ) < 6 * K_coh by positivity)).mp hηt_coh_tight
      linarith
    exact ⟨le_trans hboot.1.1 hboot.1.2,
           le_trans hboot.2.1.1 hboot.2.1.2,
           hpers.1.1, hpers.1.2,
           le_trans hpers.2 (by dsimp only [ε_det_cap]; linarith only [hdrift_tight])⟩
  · have ht0_pos : (0 : ℝ) < (t0 : ℝ) := Nat.cast_pos.mpr (by omega)
    -- Term 1 (init): ρ_{ℓ,0} / (η t_0 (β_0 / 2)) ≤ γ_rem / 3
    have hterm1 : ρ_ℓ0 / (η * (t0 : ℝ) * (β0 / 2)) ≤ γ_rem / 3 := by
      have hden : 0 < η * (t0 : ℝ) * (β0 / 2) := by positivity
      rw [div_le_iff₀ hden]
      have hH_mul : 6 * ρ_ℓ0 ≤ γ_rem * β0 * (η * (t0 : ℝ)) := by
        have h := (div_le_iff₀ (show (0 : ℝ) < γ_rem * β0 by positivity)).mp
          (show 6 * ρ_ℓ0 / (γ_rem * β0) ≤ η * (t0 : ℝ) from hH_init_le)
        linarith
      linarith
    -- Term 2 (deterministic bias): ε_det_cap / (β_0 / 2) = γ_star - γ_rem + γ_rem / 3
    have hterm2 : ε_det_cap / (β0 / 2) = (γ_star - γ_rem) + γ_rem / 3 := by
      have h2ε : 2 * ε_det0 / β0 = γ_star - γ_rem := by
        dsimp [β0] at hγ_rem_def ⊢; linarith
      dsimp [ε_det_cap]
      have hsplit : (ε_det0 + γ_rem / 6 * β0) / (β0 / 2) = 2 * ε_det0 / β0 + γ_rem / 3 := by
        field_simp [hβ0.ne']; ring
      rw [hsplit, h2ε]
    -- Term 3 (stochastic variance): √(2 / (ζ t_0 m)) * (2 / β_0) * √(...) ≤ γ_rem / 3
    have hterm3 :
        Real.sqrt (2 / (ζ * (t0 : ℝ) * (m : ℝ))) * (2 / β0) *
          Real.sqrt (Λ_up_cap ^ 2 * M_max ^ 2 / lam_min + V_inter ^ 2) ≤ γ_rem / 3 := by
      set A : ℝ := Real.sqrt (2 / (ζ * (t0 : ℝ) * (m : ℝ))) * (2 / β0) *
        Real.sqrt (Λ_up_cap ^ 2 * M_max ^ 2 / lam_min + V_inter ^ 2)
      set R_var : ℝ := Λ_up_cap ^ 2 * M_max ^ 2 / lam_min + V_inter ^ 2
      have hA_nn : 0 ≤ A := by positivity
      have hrhs_nn : 0 ≤ γ_rem / 3 := by positivity
      have hsq_le : A ^ 2 ≤ (γ_rem / 3) ^ 2 := by
        have hA_sq : A ^ 2 =
            2 / (ζ * (t0 : ℝ) * (m : ℝ)) * (2 / β0) ^ 2 * R_var := by
          dsimp [A, R_var]
          rw [mul_pow, mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt hvar_rad_nn]
        rw [hA_sq]
        have hden : 0 < ζ * (m : ℝ) * γ_rem ^ 2 * β0 ^ 2 := by positivity
        have h1 : 72 * R_var / (ζ * (m : ℝ) * γ_rem ^ 2 * β0 ^ 2) ≤ (t0 : ℝ) := by
          have heq : t_var = 72 * R_var / (ζ * (m : ℝ) * γ_rem ^ 2 * β0 ^ 2) := by
            dsimp [t_var, R_var]; ring
          linarith only [ht_var_le, heq]
        have htvar_mul : 72 * R_var ≤ (t0 : ℝ) * (ζ * (m : ℝ) * γ_rem ^ 2 * β0 ^ 2) :=
          (div_le_iff₀ hden).mp h1
        have hden_lhs : 0 < ζ * (t0 : ℝ) * (m : ℝ) * β0 ^ 2 := by positivity
        have hrew : 2 / (ζ * (t0 : ℝ) * (m : ℝ)) * (2 / β0) ^ 2 * R_var =
            8 * R_var / (ζ * (t0 : ℝ) * (m : ℝ) * β0 ^ 2) := by
          field_simp [hζ.ne', ht0_pos.ne', hm_pos.ne', hβ0.ne']; ring
        rw [hrew, div_le_iff₀ hden_lhs]
        have hscaled : (γ_rem / 3) ^ 2 * (ζ * (t0 : ℝ) * (m : ℝ) * β0 ^ 2) =
            (t0 : ℝ) * (ζ * (m : ℝ) * γ_rem ^ 2 * β0 ^ 2) / 9 := by ring
        rw [hscaled]
        linarith only [htvar_mul]
      have hsqrt := Real.sqrt_le_sqrt hsq_le
      rwa [Real.sqrt_sq hA_nn, Real.sqrt_sq hrhs_nn] at hsqrt
    have hγ_le : γ_bar ≤ γ_star := by
      dsimp [γ_bar]
      linarith only [hterm1, hterm2, hterm3]
    exact ⟨hγ_le, lt_of_le_of_lt hγ_le hγ_star⟩

/-! ## Section 5: Genuine Stochastic Mini-Batch Expectation Variance Bound

Formalises a finite-probability expectation model over an arbitrary finite sample space `(Ω, prob)`
to establish the stochastic mini-batch transverse leakage bound
`E[‖Ā_s‖₂²] ≤ (1 / (λ_in * m)) * E[‖M_b‖_F²]` under pairwise uncorrelated draws in expectation,
avoiding deterministic Euclidean orthogonality and holding for arbitrary batch sizes `m`
independently of parameter or stratum dimension `P`. -/

/-- Vector expectation `E[X] = ∑ ω, prob ω • X ω` over a finite probability space `(Ω, prob)`. -/
def vecExpect {Ω : Type*} [Fintype Ω] {P : ℕ}
    (prob : Ω → ℝ) (X : Ω → EuclideanSpace ℝ (Fin P)) : EuclideanSpace ℝ (Fin P) :=
  ∑ ω : Ω, prob ω • X ω

/-- Expected squared Euclidean norm `E[‖X‖₂²] = ∑ ω, prob ω * ‖X ω‖²`. -/
def expectNormSq {Ω : Type*} [Fintype Ω] {P : ℕ}
    (prob : Ω → ℝ) (X : Ω → EuclideanSpace ℝ (Fin P)) : ℝ :=
  ∑ ω : Ω, prob ω * ‖X ω‖ ^ 2

/-- Linearity of `vecExpect` over finite sums and scalar multiplication:
if every draw `ξ i` has zero expectation, then the mini-batch average has zero expectation. -/
lemma vecExpect_minibatch_eq_zero
    {Ω : Type*} [Fintype Ω] {P m : ℕ}
    (prob : Ω → ℝ) (ξ : Fin m → Ω → EuclideanSpace ℝ (Fin P))
    (hzero : ∀ i : Fin m, vecExpect prob (ξ i) = 0) :
    vecExpect prob (fun ω => (1 / (m : ℝ)) • ∑ i : Fin m, ξ i ω) = 0 := by
  unfold vecExpect at hzero ⊢
  calc ∑ ω : Ω, prob ω • ((1 / (m : ℝ)) • ∑ i : Fin m, ξ i ω)
      = (1 / (m : ℝ)) • ∑ ω : Ω, ∑ i : Fin m, prob ω • ξ i ω := by
        rw [Finset.smul_sum]
        refine Finset.sum_congr rfl fun ω _ => ?_
        rw [smul_comm, Finset.smul_sum]
    _ = (1 / (m : ℝ)) • ∑ i : Fin m, ∑ ω : Ω, prob ω • ξ i ω := by
        rw [Finset.sum_comm]
    _ = 0 := by
        simp [hzero]

/-- Exact stochastic mini-batch variance reduction identity:
for `m > 0` random transverse gradient residuals `ξ : Fin m → Ω → EuclideanSpace ℝ (Fin P)`
that are pairwise uncorrelated in expectation (`∑ ω, prob ω * ⟪ξ_i(ω), ξ_j(ω)⟫ = 0` for `i ≠ j`),
`expectNormSq prob (fun ω => (1 / m) • ∑ i, ξ i ω) = (1 / m²) * ∑ i, expectNormSq prob (ξ i)`. -/
theorem stochastic_minibatch_variance_reduction
    {Ω : Type*} [Fintype Ω] {P m : ℕ} (hm : 0 < m)
    (prob : Ω → ℝ)
    (ξ : Fin m → Ω → EuclideanSpace ℝ (Fin P))
    (huncorr : ∀ i j : Fin m, i ≠ j →
      ∑ ω : Ω, prob ω * @inner ℝ (EuclideanSpace ℝ (Fin P)) _ (ξ i ω) (ξ j ω) = 0) :
    expectNormSq prob (fun ω => (1 / (m : ℝ)) • ∑ i : Fin m, ξ i ω) =
      (1 / (m : ℝ) ^ 2) * ∑ i : Fin m, expectNormSq prob (ξ i) := by
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hinv_pos : (0 : ℝ) < 1 / (m : ℝ) := one_div_pos.mpr hm_pos
  unfold expectNormSq
  have hpt : ∀ ω : Ω,
      prob ω * ‖(1 / (m : ℝ)) • ∑ i : Fin m, ξ i ω‖ ^ 2 =
        (1 / (m : ℝ) ^ 2) *
          ∑ i : Fin m, ∑ j : Fin m,
            prob ω * @inner ℝ (EuclideanSpace ℝ (Fin P)) _ (ξ i ω) (ξ j ω) := by
    intro ω
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hinv_pos, mul_pow, div_pow, one_pow]
    have hinner : ‖∑ i : Fin m, ξ i ω‖ ^ 2 =
        ∑ i : Fin m, ∑ j : Fin m,
          @inner ℝ (EuclideanSpace ℝ (Fin P)) _ (ξ i ω) (ξ j ω) := by
      rw [← real_inner_self_eq_norm_sq, sum_inner]
      exact Finset.sum_congr rfl fun i _ => inner_sum _ _ _
    have hscale : prob ω * ((1 / (m : ℝ) ^ 2) * ‖∑ i : Fin m, ξ i ω‖ ^ 2) =
        (1 / (m : ℝ) ^ 2) * (prob ω * ‖∑ i : Fin m, ξ i ω‖ ^ 2) := by ring
    rw [hscale, hinner, Finset.mul_sum]
    congr 1
    exact Finset.sum_congr rfl fun i _ => Finset.mul_sum _ _ _
  simp_rw [hpt]
  rw [← Finset.mul_sum]
  congr 1
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm, Finset.sum_eq_single i]
  · refine Finset.sum_congr rfl fun ω _ => ?_
    rw [real_inner_self_eq_norm_sq]
  · intro j _ hji
    exact huncorr i j (Ne.symm hji)
  · intro hi
    exact absurd (Finset.mem_univ i) hi

/-- Independent mean-zero mini-batch draws over the `m`-fold product space `Fin m → Fin n`
are automatically pairwise uncorrelated in expectation for arbitrary batch size `m` and
arbitrary ambient dimension `P` (including `m > P`). -/
lemma iid_minibatch_pairwise_uncorrelated
    {n P m : ℕ} (p : Fin n → ℝ) (hp_sum : ∑ s : Fin n, p s = 1)
    (ξ₀ : Fin n → EuclideanSpace ℝ (Fin P)) (hmean0 : vecExpect p ξ₀ = 0) :
    let prob : (Fin m → Fin n) → ℝ := fun ω => ∏ k : Fin m, p (ω k)
    let ξ : Fin m → (Fin m → Fin n) → EuclideanSpace ℝ (Fin P) := fun i ω => ξ₀ (ω i)
    (∑ ω : Fin m → Fin n, prob ω = 1) ∧
    (∀ i j : Fin m, i ≠ j →
      ∑ ω : Fin m → Fin n,
        prob ω * @inner ℝ (EuclideanSpace ℝ (Fin P)) _ (ξ i ω) (ξ j ω) = 0) := by
  intro prob ξ
  have hprod_sum : ∑ ω : Fin m → Fin n, prob ω = 1 := by
    dsimp [prob]
    rw [← Fintype.prod_sum]
    simp [hp_sum]
  refine ⟨hprod_sum, fun i j hij => ?_⟩
  have hcoord0 : ∀ r : Fin P, ∑ s : Fin n, p s * ξ₀ s r = 0 := by
    intro r
    have hr := congrArg (fun v : EuclideanSpace ℝ (Fin P) => v r) hmean0
    simpa [vecExpect, Finset.sum_apply] using hr
  have hinner_expand : ∀ ω : Fin m → Fin n,
      prob ω * @inner ℝ (EuclideanSpace ℝ (Fin P)) _ (ξ i ω) (ξ j ω) =
        ∑ r : Fin P, prob ω * (ξ₀ (ω i) r * ξ₀ (ω j) r) := by
    intro ω
    rw [PiLp.inner_apply, Finset.mul_sum]
    refine Finset.sum_congr rfl fun r _ => ?_
    dsimp [ξ]
    change prob ω * (ξ₀ (ω j) r * ξ₀ (ω i) r) = prob ω * (ξ₀ (ω i) r * ξ₀ (ω j) r)
    ring
  simp_rw [hinner_expand]
  rw [Finset.sum_comm]
  refine Finset.sum_eq_zero fun r _ => ?_
  let f : Fin m → Fin n → ℝ := fun k s =>
    if k = i then p s * ξ₀ s r else if k = j then p s * ξ₀ s r else p s
  have hfactor : ∀ ω : Fin m → Fin n,
      prob ω * (ξ₀ (ω i) r * ξ₀ (ω j) r) = ∏ k : Fin m, f k (ω k) := by
    intro ω
    dsimp [prob, f]
    rw [← Finset.mul_prod_erase Finset.univ (fun k => if k = i then p (ω k) * ξ₀ (ω k) r
      else if k = j then p (ω k) * ξ₀ (ω k) r else p (ω k)) (Finset.mem_univ i)]
    have hj_mem : j ∈ Finset.univ.erase i := Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩
    rw [← Finset.mul_prod_erase (Finset.univ.erase i) _ hj_mem]
    have hrest : ∏ k ∈ (Finset.univ.erase i).erase j,
        (if k = i then p (ω k) * ξ₀ (ω k) r else if k = j then p (ω k) * ξ₀ (ω k) r else p (ω k)) =
        ∏ k ∈ (Finset.univ.erase i).erase j, p (ω k) := by
      refine Finset.prod_congr rfl fun k hk => ?_
      have hkj : k ≠ j := (Finset.mem_erase.mp hk).1
      have hki : k ≠ i := (Finset.mem_erase.mp (Finset.mem_erase.mp hk).2).1
      simp [hki, hkj]
    rw [hrest]
    simp only [↓reduceIte, hij.symm]
    have hp_split : (∏ k : Fin m, p (ω k)) =
        p (ω i) * (p (ω j) * ∏ k ∈ (Finset.univ.erase i).erase j, p (ω k)) := by
      rw [← Finset.mul_prod_erase Finset.univ (fun k => p (ω k)) (Finset.mem_univ i),
        ← Finset.mul_prod_erase (Finset.univ.erase i) (fun k => p (ω k)) hj_mem]
    rw [hp_split]
    ring
  simp_rw [hfactor]
  rw [← Fintype.prod_sum]
  refine Finset.prod_eq_zero (Finset.mem_univ i) ?_
  simpa [f] using hcoord0 r

/-- Uniform probability weight `1 / N^m` on the `m`-sample i.i.d. product space `Fin m → Fin N`
drawn with replacement from an `N`-point data pool. -/
def unifPoolProb (N m : ℕ) : (Fin m → Fin N) → ℝ :=
  fun _ => 1 / ((N : ℝ) ^ m)

/-- **First-Principles Uniform `N`-Point Pool Mini-Batch Variance Compression
(`uniform_iid_pool_minibatch_variance_compression`)**:
On the finite product sample space `Ω = Fin m → Fin N` of uniform i.i.d. mini-batches `b` drawn
from an `N`-point data pool (`N > 0`, `m > 0`) whose centered transverse residuals satisfy
`∑ u : Fin N, ξ u = 0` (making **zero assumption on the potential `U(x)`**):
1. `unifPoolProb N m` is a normalized probability distribution on `Fin m → Fin N`;
2. Every off-diagonal pair `i ≠ j` vanishes in expectation:
   `∑ b, unifPoolProb N m b * ⟪ξ (b i), ξ (b j)⟫ = 0` (even when `m > P` or `m > N`);
3. The expected squared norm of the mini-batch average `(1 / m) • ∑ i, ξ (b i)` equals exactly
   `(1 / m)` times the single-draw pool variance `(1 / N) * ∑ u, ‖ξ u‖²`;
4. Applying a `1 / λ_in` Poincaré–Cross-Hessian bound to the single-draw variance yields
   `E[‖(1 / m) • ∑ i, ξ (b i)‖²] ≤ (1 / (λ_in * m)) * poolCrossHessianFrobSq`. -/
theorem uniform_iid_pool_minibatch_variance_compression
    {N P m : ℕ} (hN : 0 < N) (hm : 0 < m)
    (ξ : Fin N → EuclideanSpace ℝ (Fin P))
    (hsum_zero : ∑ u : Fin N, ξ u = 0)
    {lam_in poolCrossHessianFrobSq : ℝ} (hlam_in : 0 < lam_in)
    (hpoinc_pool : (1 / (N : ℝ)) * ∑ u : Fin N, ‖ξ u‖ ^ 2 ≤
      (1 / lam_in) * poolCrossHessianFrobSq) :
    ((∀ b : Fin m → Fin N, 0 ≤ unifPoolProb N m b) ∧
      ∑ b : Fin m → Fin N, unifPoolProb N m b = 1) ∧
    (∀ i j : Fin m, i ≠ j →
      ∑ b : Fin m → Fin N,
        unifPoolProb N m b * @inner ℝ (EuclideanSpace ℝ (Fin P)) _ (ξ (b i)) (ξ (b j)) = 0) ∧
    (expectNormSq (unifPoolProb N m) (fun b => (1 / (m : ℝ)) • ∑ i : Fin m, ξ (b i)) =
      (1 / (m : ℝ)) * ((1 / (N : ℝ)) * ∑ u : Fin N, ‖ξ u‖ ^ 2)) ∧
    (expectNormSq (unifPoolProb N m) (fun b => (1 / (m : ℝ)) • ∑ i : Fin m, ξ (b i)) ≤
      (1 / (lam_in * (m : ℝ))) * poolCrossHessianFrobSq) := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  let p : Fin N → ℝ := fun _ => 1 / (N : ℝ)
  have hp_sum : ∑ u : Fin N, p u = 1 := by
    dsimp [p]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hN_pos.ne']
  have hprob_eq : unifPoolProb N m = fun b : Fin m → Fin N => ∏ k : Fin m, p (b k) := by
    funext b
    unfold unifPoolProb
    dsimp [p]
    rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin, div_pow, one_pow]
  have hmean0 : vecExpect p ξ = 0 := by
    unfold vecExpect
    dsimp [p]
    rw [← Finset.smul_sum, hsum_zero, smul_zero]
  have hiid := iid_minibatch_pairwise_uncorrelated (m := m) p hp_sum ξ hmean0
  rw [← hprob_eq] at hiid
  have hprob_nn : ∀ b : Fin m → Fin N, 0 ≤ unifPoolProb N m b := fun _ => by
    unfold unifPoolProb; positivity
  have hmarg : ∀ i : Fin m,
      expectNormSq (unifPoolProb N m) (fun b => ξ (b i)) =
        (1 / (N : ℝ)) * ∑ u : Fin N, ‖ξ u‖ ^ 2 := by
    intro i
    unfold expectNormSq
    let g : Fin m → Fin N → ℝ := fun k u =>
      if k = i then p u * ‖ξ u‖ ^ 2 else p u
    have hfactor : ∀ b : Fin m → Fin N,
        unifPoolProb N m b * ‖ξ (b i)‖ ^ 2 = ∏ k : Fin m, g k (b k) := by
      intro b
      rw [hprob_eq]
      dsimp [g]
      rw [← Finset.mul_prod_erase Finset.univ
        (fun k => if k = i then p (b k) * ‖ξ (b k)‖ ^ 2 else p (b k)) (Finset.mem_univ i)]
      have hrest : ∏ k ∈ Finset.univ.erase i,
          (if k = i then p (b k) * ‖ξ (b k)‖ ^ 2 else p (b k)) =
          ∏ k ∈ Finset.univ.erase i, p (b k) := by
        refine Finset.prod_congr rfl fun k hk => ?_
        have hki : k ≠ i := (Finset.mem_erase.mp hk).1
        simp [hki]
      rw [hrest]
      simp only [↓reduceIte]
      have hp_split : (∏ k : Fin m, p (b k)) = p (b i) * ∏ k ∈ Finset.univ.erase i, p (b k) := by
        rw [← Finset.mul_prod_erase Finset.univ (fun k => p (b k)) (Finset.mem_univ i)]
      rw [hp_split]
      ring
    simp_rw [hfactor]
    rw [← Fintype.prod_sum]
    rw [← Finset.mul_prod_erase Finset.univ (fun k => ∑ u : Fin N, g k u) (Finset.mem_univ i)]
    have hrest_one : ∏ k ∈ Finset.univ.erase i, (∑ u : Fin N, g k u) = 1 := by
      refine Finset.prod_eq_one fun k hk => ?_
      have hki : k ≠ i := (Finset.mem_erase.mp hk).1
      simpa [g, hki] using hp_sum
    rw [hrest_one, mul_one]
    dsimp [g, p]
    simp only [↓reduceIte, ← Finset.mul_sum]
  have hcomp : expectNormSq (unifPoolProb N m)
      (fun b => (1 / (m : ℝ)) • ∑ i : Fin m, ξ (b i)) =
      (1 / (m : ℝ)) * ((1 / (N : ℝ)) * ∑ u : Fin N, ‖ξ u‖ ^ 2) := by
    rw [stochastic_minibatch_variance_reduction hm (unifPoolProb N m) (fun i b => ξ (b i)) hiid.2]
    simp_rw [hmarg]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hm_pos.ne']
  have hpoinc_mb : expectNormSq (unifPoolProb N m)
      (fun b => (1 / (m : ℝ)) • ∑ i : Fin m, ξ (b i)) ≤
      (1 / (lam_in * (m : ℝ))) * poolCrossHessianFrobSq := by
    rw [hcomp]
    calc (1 / (m : ℝ)) * ((1 / (N : ℝ)) * ∑ u : Fin N, ‖ξ u‖ ^ 2)
        ≤ (1 / (m : ℝ)) * ((1 / lam_in) * poolCrossHessianFrobSq) :=
          mul_le_mul_of_nonneg_left hpoinc_pool (by positivity)
      _ = (1 / (lam_in * (m : ℝ))) * poolCrossHessianFrobSq := by
          field_simp [hm_pos.ne', hlam_in.ne']
  exact ⟨⟨hprob_nn, hiid.1⟩, hiid.2, hcomp, hpoinc_mb⟩

/-- **Theorem 5.2(1) (`theorem_5_2_part1_expected_transverse_leakage_bound`)**:
Genuine stochastic mini-batch expectation bound for the averaged transverse gradient leakage
`A_bar ω = (1 / m) • ∑ i, ξ i ω` on a finite probability space `(Ω, prob)`:
combining exact `1 / m` variance reduction under pairwise uncorrelated draws with the per-draw
Poincaré–Cross-Hessian variance bound `E[‖ξ_i‖₂²] ≤ (1 / λ_in) * E[‖M_i‖_F²]` yields
`E[‖Ā_s‖₂²] ≤ (1 / (λ_in * m)) * meanCrossHessianFrobSq` as well as the `L¹` expectation
bound `E[‖Ā_s‖₂] ≤ √((1 / (λ_in * m)) * meanCrossHessianFrobSq)`. -/
theorem theorem_5_2_part1_expected_transverse_leakage_bound
    {Ω : Type*} [Fintype Ω] {P m : ℕ} (hm : 0 < m)
    (prob : Ω → ℝ) (hprob_nn : ∀ ω : Ω, 0 ≤ prob ω) (hprob_sum : ∑ ω : Ω, prob ω = 1)
    {lam_in : ℝ} (hlam_in : 0 < lam_in)
    (ξ : Fin m → Ω → EuclideanSpace ℝ (Fin P))
    (expectCrossHessianFrobSq : Fin m → ℝ)
    (huncorr : ∀ i j : Fin m, i ≠ j →
      ∑ ω : Ω, prob ω * @inner ℝ (EuclideanSpace ℝ (Fin P)) _ (ξ i ω) (ξ j ω) = 0)
    (hpoinc_draw : ∀ i : Fin m,
      expectNormSq prob (ξ i) ≤ (1 / lam_in) * expectCrossHessianFrobSq i) :
    let A_bar : Ω → EuclideanSpace ℝ (Fin P) := fun ω => (1 / (m : ℝ)) • ∑ i : Fin m, ξ i ω
    let meanCrossHessianFrobSq : ℝ := (1 / (m : ℝ)) * ∑ i : Fin m, expectCrossHessianFrobSq i
    0 ≤ expectNormSq prob A_bar ∧
    expectNormSq prob A_bar ≤ (1 / (lam_in * (m : ℝ))) * meanCrossHessianFrobSq ∧
    ∑ ω : Ω, prob ω * ‖A_bar ω‖ ≤
      Real.sqrt ((1 / (lam_in * (m : ℝ))) * meanCrossHessianFrobSq) := by
  intro A_bar meanCrossHessianFrobSq
  have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
  have hA_nn : 0 ≤ expectNormSq prob A_bar :=
    Finset.sum_nonneg fun ω _ => mul_nonneg (hprob_nn ω) (sq_nonneg _)
  have hred : expectNormSq prob A_bar =
      (1 / (m : ℝ) ^ 2) * ∑ i : Fin m, expectNormSq prob (ξ i) :=
    stochastic_minibatch_variance_reduction hm prob ξ huncorr
  have hsum_le : ∑ i : Fin m, expectNormSq prob (ξ i) ≤
      (1 / lam_in) * ∑ i : Fin m, expectCrossHessianFrobSq i := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => hpoinc_draw i
  have hvar_bound : expectNormSq prob A_bar ≤
      (1 / (lam_in * (m : ℝ))) * meanCrossHessianFrobSq := by
    rw [hred]
    calc (1 / (m : ℝ) ^ 2) * ∑ i : Fin m, expectNormSq prob (ξ i)
        ≤ (1 / (m : ℝ) ^ 2) * ((1 / lam_in) * ∑ i : Fin m, expectCrossHessianFrobSq i) :=
          mul_le_mul_of_nonneg_left hsum_le (by positivity)
      _ = (1 / (lam_in * (m : ℝ))) * meanCrossHessianFrobSq := by
          dsimp [meanCrossHessianFrobSq]
          field_simp [hm_pos.ne', hlam_in.ne']
  have hl1_sq : (∑ ω : Ω, prob ω * ‖A_bar ω‖) ^ 2 ≤ expectNormSq prob A_bar := by
    have hsplit : ∀ ω : Ω,
        prob ω * ‖A_bar ω‖ = Real.sqrt (prob ω) * (Real.sqrt (prob ω) * ‖A_bar ω‖) := by
      intro ω
      rw [← mul_assoc, Real.mul_self_sqrt (hprob_nn ω)]
    simp_rw [hsplit]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset Ω)
      (fun ω => Real.sqrt (prob ω)) (fun ω => Real.sqrt (prob ω) * ‖A_bar ω‖)
    have hsum1 : ∑ ω : Ω, (Real.sqrt (prob ω)) ^ 2 = 1 := by
      rw [← hprob_sum]
      exact Finset.sum_congr rfl fun ω _ => Real.sq_sqrt (hprob_nn ω)
    have hsum2 : ∑ ω : Ω, (Real.sqrt (prob ω) * ‖A_bar ω‖) ^ 2 = expectNormSq prob A_bar := by
      unfold expectNormSq
      refine Finset.sum_congr rfl fun ω _ => ?_
      rw [mul_pow, Real.sq_sqrt (hprob_nn ω)]
    rw [hsum1, one_mul, hsum2] at hcs
    exact hcs
  have hl1_nn : 0 ≤ ∑ ω : Ω, prob ω * ‖A_bar ω‖ :=
    Finset.sum_nonneg fun ω _ => mul_nonneg (hprob_nn ω) (norm_nonneg _)
  have hl1_bound : ∑ ω : Ω, prob ω * ‖A_bar ω‖ ≤
      Real.sqrt ((1 / (lam_in * (m : ℝ))) * meanCrossHessianFrobSq) := by
    have hsqrt := Real.sqrt_le_sqrt (le_trans hl1_sq hvar_bound)
    rwa [Real.sqrt_sq hl1_nn] at hsqrt
  exact ⟨hA_nn, hvar_bound, hl1_bound⟩

end
end
end Paper.Math.Bootstrap
