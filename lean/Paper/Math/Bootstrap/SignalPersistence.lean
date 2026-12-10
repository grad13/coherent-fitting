module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Math.Bootstrap.AnisotropicBihari
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5A.2) — Multi-Layer Signal Persistence, Non-Circular Closure, and Mini-Batch Variance Suppression

Sections 3–5 of Bridge 5A: forward/backward telescoping perturbations, finite-horizon
coherent signal persistence, non-circular closure `1 ≤ t_0 < T_coh`, and pairwise
uncorrelated / uniform i.i.d. mini-batch variance compression.
-/

namespace Paper.Math.Bootstrap

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 3: Lemma 2.1, Lemma 2.2, and Theorem 2.3 (Multi-Layer Signal Persistence) -/

/-- Lemma 2.1: Forward pre-activation and activation telescoping perturbation bound. -/
theorem forward_telescoping_perturbation {L : ℕ} {R : ℝ}
    (Λ ε : Fin (L + 1) → ℝ) (hΛ : ∀ s, 0 < Λ s)
    (δh δz : ℕ → ℝ) (h0 : δh 0 = 0)
    (hz : ∀ s : Fin (L + 1),
      δz (s.val + 1) ≤
        ε s * Λ s * (R * ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val < s.val), Λ r) +
        Λ s * δh s.val)
    (hh : ∀ s : Fin L, δh (s.val + 1) ≤ δz (s.val + 1)) :
    ∀ s : Fin (L + 1),
      δz (s.val + 1) ≤
        R * (∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ s.val), Λ r) *
          (∑ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ s.val), ε r) := by
  have hmain : ∀ k (hk : k ≤ L),
      let s : Fin (L + 1) := ⟨k, by omega⟩
      δz (k + 1) ≤
        R * (∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ k), Λ r) *
          (∑ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ k), ε r) := by
    intro k
    induction k with
    | zero =>
      intro hk
      let s0 : Fin (L + 1) := ⟨0, by omega⟩
      have hlt_empty : Finset.univ.filter (fun r : Fin (L + 1) => r.val < 0) = ∅ := by
        ext r; simp
      have hle_sing : Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ 0) = {s0} := by
        ext r
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_singleton, Fin.ext_iff]
        dsimp [s0]
        omega
      have h := hz s0
      simp only [s0] at h
      rw [hlt_empty, Finset.prod_empty, mul_one, h0, mul_zero, add_zero] at h
      rw [hle_sing, Finset.prod_singleton, Finset.sum_singleton]
      linarith
    | succ k ih =>
      intro hk
      have hkL : k < L := by omega
      let s : Fin (L + 1) := ⟨k + 1, by omega⟩
      let s_prev : Fin (L + 1) := ⟨k, by omega⟩
      have hlt_eq : Finset.univ.filter (fun r : Fin (L + 1) => r.val < k + 1) =
          Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ k) := by
        ext r; simp only [Finset.mem_filter, Finset.mem_univ, true_and]; omega
      have hle_insert : Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ k + 1) =
          insert s (Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ k)) := by
        ext r
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.ext_iff]
        dsimp [s]
        omega
      have hs_nmem : s ∉ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ k) := by
        simp [s]
      have hprod_step :
          ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ k + 1), Λ r =
            Λ s * ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ k), Λ r := by
        rw [hle_insert, Finset.prod_insert hs_nmem]
      have hsum_step :
          ∑ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ k + 1), ε r =
            ε s + ∑ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ k), ε r := by
        rw [hle_insert, Finset.sum_insert hs_nmem]
      have hih := ih (by omega)
      have hhh : δh (k + 1) ≤ δz (k + 1) := hh ⟨k, hkL⟩
      have hzs := hz s
      simp only [s] at hzs
      rw [hlt_eq] at hzs
      have hmul_ih : Λ s * δh (k + 1) ≤
          Λ s * (R * (∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ k), Λ r) *
            (∑ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ k), ε r)) :=
        mul_le_mul_of_nonneg_left (le_trans hhh hih) (hΛ s).le
      rw [hprod_step, hsum_step]
      linarith
  intro s
  exact hmain s.val (Nat.lt_succ_iff.mp s.isLt)

/-- Lemma 2.2: Backward adjoint telescoping perturbation bound (exact formula for all `s`). -/
theorem backward_telescoping_perturbation {L : ℕ} {D_CE L_CE L_σ' R : ℝ}
    (Λ ε : Fin (L + 1) → ℝ) (hΛ : ∀ s, 0 < Λ s)
    (δ_adj : Fin (L + 1) → ℝ)
    (hlast : δ_adj (Fin.last L) ≤
      L_CE * R * (∏ r : Fin (L + 1), Λ r) * (∑ r : Fin (L + 1), ε r))
    (hback : ∀ s : Fin L,
      δ_adj s.castSucc ≤
        L_σ' * (R * (∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ s.val), Λ r) *
          (∑ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ s.val), ε r)) *
          (Λ s.succ * (D_CE * ∏ r ∈ Finset.univ.filter
            (fun r : Fin (L + 1) => s.val + 1 < r.val), Λ r)) +
        ε s.succ * Λ s.succ *
          (D_CE * ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => s.val + 1 < r.val), Λ r) +
        Λ s.succ * δ_adj s.succ) :
    ∀ s : Fin (L + 1),
      δ_adj s ≤
        (∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => s.val < r.val), Λ r) *
          (D_CE * ∑ q ∈ Finset.univ.filter (fun q : Fin (L + 1) => s.val < q.val), ε q +
           L_CE * R * (∏ r : Fin (L + 1), Λ r) * (∑ r : Fin (L + 1), ε r) +
           D_CE * L_σ' * R *
             ∑ q ∈ Finset.univ.filter (fun q : Fin (L + 1) => s.val ≤ q.val ∧ q.val < L),
               (∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ q.val), Λ r) *
                 (∑ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ q.val), ε r)) := by
  -- Downward induction on `d = L - s.val`.
  have hdown : ∀ (d : ℕ) (s : Fin (L + 1)), s.val + d = L →
      δ_adj s ≤
        (∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => s.val < r.val), Λ r) *
          (D_CE * ∑ q ∈ Finset.univ.filter (fun q : Fin (L + 1) => s.val < q.val), ε q +
           L_CE * R * (∏ r : Fin (L + 1), Λ r) * (∑ r : Fin (L + 1), ε r) +
           D_CE * L_σ' * R *
             ∑ q ∈ Finset.univ.filter (fun q : Fin (L + 1) => s.val ≤ q.val ∧ q.val < L),
               (∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ q.val), Λ r) *
                 (∑ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ q.val), ε r)) := by
    intro d
    induction d with
    | zero =>
      intro s hs
      have hs_eq : s = Fin.last L := by ext; simp; omega
      subst hs_eq
      have hgt_empty : Finset.univ.filter (fun r : Fin (L + 1) => (Fin.last L).val < r.val) = ∅ := by
        ext r; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty,
          iff_false, Fin.val_last]; omega
      have hmid_empty : Finset.univ.filter
          (fun q : Fin (L + 1) => (Fin.last L).val ≤ q.val ∧ q.val < L) = ∅ := by
        ext q; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty,
          iff_false, Fin.val_last]; omega
      rw [hgt_empty, hmid_empty, Finset.prod_empty, Finset.sum_empty, Finset.sum_empty]
      linarith
    | succ d ih =>
      intro s hs
      have h_ex : ∃ sL : Fin L, s = sL.castSucc :=
        ⟨⟨s.val, by omega⟩, by ext; rfl⟩
      rcases h_ex with ⟨sL, rfl⟩
      have hih := ih sL.succ (by simp only [Fin.val_castSucc, Fin.val_succ] at hs ⊢; omega)
      have hb := hback sL
      have hprod_step :
          ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => sL.castSucc.val < r.val), Λ r =
            Λ sL.succ *
              ∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => sL.succ.val < r.val), Λ r := by
        have hins : Finset.univ.filter (fun r : Fin (L + 1) => sL.castSucc.val < r.val) =
            insert sL.succ
              (Finset.univ.filter (fun r : Fin (L + 1) => sL.succ.val < r.val)) := by
          ext r
          simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert,
            Fin.ext_iff, Fin.val_castSucc, Fin.val_succ]
          omega
        have hnmem : sL.succ ∉
            Finset.univ.filter (fun r : Fin (L + 1) => sL.succ.val < r.val) := by
          simp
        rw [hins, Finset.prod_insert hnmem]
      have hsum1_step :
          ∑ q ∈ Finset.univ.filter (fun q : Fin (L + 1) => sL.castSucc.val < q.val), ε q =
            ε sL.succ +
              ∑ q ∈ Finset.univ.filter (fun q : Fin (L + 1) => sL.succ.val < q.val), ε q := by
        have hins : Finset.univ.filter (fun q : Fin (L + 1) => sL.castSucc.val < q.val) =
            insert sL.succ
              (Finset.univ.filter (fun q : Fin (L + 1) => sL.succ.val < q.val)) := by
          ext q
          simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert,
            Fin.ext_iff, Fin.val_castSucc, Fin.val_succ]
          omega
        have hnmem : sL.succ ∉
            Finset.univ.filter (fun q : Fin (L + 1) => sL.succ.val < q.val) := by
          simp
        rw [hins, Finset.sum_insert hnmem]
      have hsum3_step :
          ∑ q ∈ Finset.univ.filter
              (fun q : Fin (L + 1) => sL.castSucc.val ≤ q.val ∧ q.val < L),
            (∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ q.val), Λ r) *
              (∑ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ q.val), ε r) =
            (∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ sL.val), Λ r) *
              (∑ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ sL.val), ε r) +
            ∑ q ∈ Finset.univ.filter
                (fun q : Fin (L + 1) => sL.succ.val ≤ q.val ∧ q.val < L),
              (∏ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ q.val), Λ r) *
                (∑ r ∈ Finset.univ.filter (fun r : Fin (L + 1) => r.val ≤ q.val), ε r) := by
        have hins : Finset.univ.filter
              (fun q : Fin (L + 1) => sL.castSucc.val ≤ q.val ∧ q.val < L) =
            insert sL.castSucc
              (Finset.univ.filter (fun q : Fin (L + 1) => sL.succ.val ≤ q.val ∧ q.val < L)) := by
          ext q
          simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert,
            Fin.ext_iff, Fin.val_castSucc, Fin.val_succ]
          have := sL.isLt
          omega
        have hnmem : sL.castSucc ∉
            Finset.univ.filter (fun q : Fin (L + 1) => sL.succ.val ≤ q.val ∧ q.val < L) := by
          simp [Fin.val_castSucc, Fin.val_succ]
        rw [hins, Finset.sum_insert hnmem]
        rfl
      have hmul_ih := mul_le_mul_of_nonneg_left hih (hΛ sL.succ).le
      have hfilt_eq : Finset.univ.filter (fun r : Fin (L + 1) => sL.val + 1 < r.val) =
          Finset.univ.filter (fun r : Fin (L + 1) => sL.succ.val < r.val) := by
        rfl
      rw [hfilt_eq] at hb
      rw [hprod_step, hsum1_step, hsum3_step]
      linarith
  intro s
  exact hdown (L - s.val) s (by have := s.isLt; omega)

/-- Theorem 2.3 (Scalar core): finite-horizon coherent signal persistence `β(t) ≥ β0 / 2`. -/
theorem coherent_signal_persistence_half_floor
    {β0 K_coh η H_spec : ℝ} (hK : 0 < K_coh)
    (β : ℕ → ℝ) (hβ_init : β0 ≤ β 0)
    (hβ_drift : ∀ t : ℕ, η * (t : ℝ) ≤ H_spec → |β t - β 0| ≤ η * (t : ℝ) * K_coh)
    (t : ℕ) (ht : η * (t : ℝ) ≤ min H_spec (β0 / (2 * K_coh))) :
    β0 / 2 ≤ β t := by
  have hspec : η * (t : ℝ) ≤ H_spec := le_trans ht (min_le_left _ _)
  have hcoh : η * (t : ℝ) ≤ β0 / (2 * K_coh) := le_trans ht (min_le_right _ _)
  have hdrift := hβ_drift t hspec
  have hsub : β 0 - β t ≤ η * (t : ℝ) * K_coh := by
    have := (abs_le.mp hdrift).1
    linarith
  have hmul : η * (t : ℝ) * K_coh ≤ β0 / 2 := by
    have h1 := (le_div_iff₀ (show (0 : ℝ) < 2 * K_coh by positivity)).mp hcoh
    linarith
  linarith

/-- Theorem 2.3 (Full inner-product form): finite-horizon coherent signal persistence
`ς * β_r^{(ℓ, t)} ≥ β0 / 2 > 0` and transverse deterministic bias control
`‖e_det(t)‖ ≤ ε_det0 + η * t * K_coh` for all `η * t ≤ H_coh`. -/
theorem theorem_2_3_coherent_signal_persistence
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {u_hat : E} (hu : ‖u_hat‖ = 1)
    {ς β0 ε_det0 K_coh η H_spec : ℝ}
    (hς : ς = 1 ∨ ς = -1) (hβ0 : 0 < β0) (hK : 0 < K_coh)
    (b : ℕ → E)
    (hdrift : ∀ t : ℕ, η * (t : ℝ) ≤ H_spec → ‖b t - b 0‖ ≤ η * (t : ℝ) * K_coh)
    (hβ_init : β0 ≤ ς * inner ℝ (b 0) u_hat)
    (he_init : ‖b 0 - inner ℝ (b 0) u_hat • u_hat‖ ≤ ε_det0)
    (t : ℕ) (ht : η * (t : ℝ) ≤ min H_spec (β0 / (2 * K_coh))) :
    let β : ℕ → ℝ := fun τ => inner ℝ (b τ) u_hat
    let e_det : ℕ → E := fun τ => b τ - β τ • u_hat
    (β0 / 2 ≤ ς * β t ∧ 0 < ς * β t) ∧
    ‖e_det t‖ ≤ ε_det0 + η * (t : ℝ) * K_coh := by
  intro β e_det
  have hspec : η * (t : ℝ) ≤ H_spec := le_trans ht (min_le_left _ _)
  have hdt := hdrift t hspec
  have hβ_lip : ∀ τ : ℕ, η * (τ : ℝ) ≤ H_spec → |ς * β τ - ς * β 0| ≤ η * (τ : ℝ) * K_coh := by
    intro τ hτ
    have hς_abs : |ς| = 1 := by rcases hς with rfl | rfl <;> norm_num
    have hdiff : ς * β τ - ς * β 0 = ς * inner ℝ (b τ - b 0) u_hat := by
      dsimp [β]
      rw [inner_sub_left]; ring
    rw [hdiff, abs_mul, hς_abs, one_mul]
    calc |inner ℝ (b τ - b 0) u_hat|
        ≤ ‖b τ - b 0‖ * ‖u_hat‖ := abs_real_inner_le_norm (b τ - b 0) u_hat
      _ = ‖b τ - b 0‖ := by rw [hu, mul_one]
      _ ≤ η * (τ : ℝ) * K_coh := hdrift τ hτ
  have hhalf : β0 / 2 ≤ ς * β t :=
    coherent_signal_persistence_half_floor hK (fun τ => ς * β τ) hβ_init hβ_lip t ht
  have he_lip : ‖e_det t - e_det 0‖ ≤ ‖b t - b 0‖ := by
    have he_eq : e_det t - e_det 0 = (b t - b 0) - inner ℝ (b t - b 0) u_hat • u_hat := by
      dsimp [e_det, β]
      rw [inner_sub_left, sub_smul]
      abel
    rw [he_eq]
    generalize b t - b 0 = v
    have hsq : ‖v - inner ℝ v u_hat • u_hat‖ ^ 2 = ‖v‖ ^ 2 - (inner ℝ v u_hat) ^ 2 := by
      rw [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_right, inner_sub_right,
        inner_smul_left, inner_smul_right, inner_smul_left, inner_smul_right,
        real_inner_comm u_hat v, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, hu]
      simp only [conj_trivial]
      ring
    have hle_sq : ‖v - inner ℝ v u_hat • u_hat‖ ^ 2 ≤ ‖v‖ ^ 2 := by
      nlinarith [sq_nonneg (inner ℝ v u_hat)]
    nlinarith [norm_nonneg (v - inner ℝ v u_hat • u_hat), norm_nonneg v]
  have he_tri : ‖e_det t‖ ≤ ‖e_det 0‖ + ‖e_det t - e_det 0‖ := by
    simpa [sub_add_cancel] using norm_add_le (e_det 0) (e_det t - e_det 0)
  exact ⟨⟨hhalf, by linarith⟩, by linarith⟩

/-! ## Section 4: Lemma 3.1 & Theorem 3.2 (Non-Circular Closure `1 ≤ t_0 < T_coh`) -/

/-- Lemma 3.1: Explicit algebraic feasibility of `H_init < H_coh_star(B_ℓ)` under the
canonical choice `α = 1/L` and `B_ℓ = ρ_ℓ + (12 e D_CE / (γ_rem c_0)) ρ_{ℓ,0}`. -/
theorem lemma_3_1_horizon_feasibility {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1))
    {D_CE R γ_rem c0 ρ_ℓ0 ρmin K_coh : ℝ}
    (hD : 0 < D_CE) (hR : 0 < R) (hγ : 0 < γ_rem) (hc0 : 0 < c0)
    (hρ_ℓ0 : 0 < ρ_ℓ0) (hρmin_pos : 0 < ρmin) (hK : 0 < K_coh)
    (ρ : Fin (L + 1) → ℝ) (hρ : ∀ s, 0 < ρ s) (hρmin : ∀ s, s ≠ ℓ → ρmin ≤ ρ s)
    (hcond1 : ρ_ℓ0 * (ρ ℓ + 12 * Real.exp 1 * D_CE / (γ_rem * c0) * ρ_ℓ0) <
      γ_rem * c0 / (6 * Real.exp 1 * (L : ℝ) * D_CE) * ρmin ^ 2)
    (hcond2 : 36 * K_coh / (γ_rem ^ 2 * (c0 * R * P0_excl ℓ ρ) ^ 2) * ρ_ℓ0 < 1) :
    let β0 : ℝ := c0 * R * P0_excl ℓ ρ
    let B_ℓ : ℝ := ρ ℓ + 12 * Real.exp 1 * D_CE / (γ_rem * c0) * ρ_ℓ0
    let H_init : ℝ := 6 * ρ_ℓ0 / (γ_rem * β0)
    let H_coh_star : ℝ :=
      min (T_spec hL ℓ D_CE R B_ℓ ((L : ℝ)⁻¹) ρ) (γ_rem * β0 / (6 * K_coh))
    ρ ℓ < B_ℓ ∧ 0 < H_init ∧ H_init < H_coh_star := by
  intro β0 B_ℓ H_init H_coh_star
  have hL_pos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr (by omega)
  have hP0 : 0 < P0_excl ℓ ρ := P0_excl_pos ℓ hρ
  have hβ0 : 0 < β0 := by dsimp [β0]; positivity
  have hB_gt : ρ ℓ < B_ℓ := by
    dsimp [B_ℓ]
    have : 0 < 12 * Real.exp 1 * D_CE / (γ_rem * c0) * ρ_ℓ0 := by positivity
    linarith
  have hB_pos : 0 < B_ℓ := lt_trans (hρ ℓ) hB_gt
  have hH_pos : 0 < H_init := by dsimp [H_init]; positivity
  have hH_lt_spec : H_init < T_spec hL ℓ D_CE R B_ℓ ((L : ℝ)⁻¹) ρ := by
    have hlb := T_spec_canonical_lower_bound hL ℓ hD hR ρ hρ hB_gt hρmin_pos hρmin
    have h1 : H_init < (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ * (B_ℓ - ρ ℓ) := by
      have heq : (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ * (B_ℓ - ρ ℓ) = 2 * H_init := by
        dsimp [B_ℓ, H_init, β0]
        field_simp [hD.ne', hR.ne', hγ.ne', hc0.ne', hP0.ne', (Real.exp_pos 1).ne']
        ring
      linarith
    have h2 : H_init < (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ *
        (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) := by
      dsimp [H_init, β0]
      have hden1 : 0 < γ_rem * (c0 * R * P0_excl ℓ ρ) := by positivity
      have hden2 : 0 < Real.exp 1 * D_CE * R * P0_excl ℓ ρ * ((L : ℝ) * B_ℓ) := by positivity
      have hrew : (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ * (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) =
          ρmin ^ 2 / (Real.exp 1 * D_CE * R * P0_excl ℓ ρ * ((L : ℝ) * B_ℓ)) := by
        field_simp [hD.ne', hR.ne', hP0.ne', hL_pos.ne', hB_pos.ne', (Real.exp_pos 1).ne']
      rw [hrew, div_lt_div_iff₀ hden1 hden2]
      have hcond1' : 6 * Real.exp 1 * (L : ℝ) * D_CE * (ρ_ℓ0 * B_ℓ) < γ_rem * c0 * ρmin ^ 2 := by
        have hpos6 : 0 < 6 * Real.exp 1 * (L : ℝ) * D_CE := by positivity
        have h := mul_lt_mul_of_pos_left hcond1 hpos6
        have hcancel : 6 * Real.exp 1 * (L : ℝ) * D_CE *
            (γ_rem * c0 / (6 * Real.exp 1 * (L : ℝ) * D_CE) * ρmin ^ 2) =
            γ_rem * c0 * ρmin ^ 2 := by
          field_simp [hpos6.ne']
        linarith
      have hRP : 0 < R * P0_excl ℓ ρ := mul_pos hR hP0
      have hmul := mul_lt_mul_of_pos_right hcond1' hRP
      linarith
    have hmin_lt : H_init < (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ *
        min (B_ℓ - ρ ℓ) (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) := by
      rw [mul_min_of_nonneg _ _ (by positivity)]
      exact lt_min h1 h2
    exact lt_of_lt_of_le hmin_lt hlb
  have hH_lt_coh : H_init < γ_rem * β0 / (6 * K_coh) := by
    dsimp [H_init]
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    have hden : 0 < γ_rem ^ 2 * β0 ^ 2 := by positivity
    have h := mul_lt_mul_of_pos_left hcond2 hden
    have hcancel : γ_rem ^ 2 * β0 ^ 2 * (36 * K_coh / (γ_rem ^ 2 * β0 ^ 2) * ρ_ℓ0) =
        36 * K_coh * ρ_ℓ0 := by
      field_simp [hden.ne']
    dsimp [β0] at hcancel
    linarith
  exact ⟨hB_gt, hH_pos, lt_min hH_lt_spec hH_lt_coh⟩

/-- Theorem 3.2(1): Non-circular integer window closure `1 ≤ t_0 < T_coh` linking the
alignment time `t_0` strictly inside the self-consistent horizon `T_coh`. -/
theorem bridge5a_bootstrap_window_closure
    {H_init H_coh t_var η : ℝ}
    (hH_pos : 0 < H_init) (hH_lt : H_init < H_coh) (_ht_var : 0 ≤ t_var)
    (hη_pos : 0 < η)
    (hη_ub1 : η < (H_coh - H_init) / 2)
    (hη_ub2 : η < H_coh / ((max 1 (Nat.ceil t_var) : ℕ) + 1 : ℝ)) :
    let t0 : ℕ := max (Nat.ceil (H_init / η)) (max (Nat.ceil t_var) 1)
    let T_coh : ℕ := Nat.floor (H_coh / η)
    1 ≤ t0 ∧ t0 < T_coh ∧ H_init ≤ η * (t0 : ℝ) ∧ t_var ≤ (t0 : ℝ) ∧ η * (T_coh : ℝ) ≤ H_coh := by
  intro t0 T_coh
  have hH_coh_pos : 0 < H_coh := lt_trans hH_pos hH_lt
  have h1_le_t0 : 1 ≤ t0 := le_trans (le_max_right _ _) (le_max_right _ _)
  have hceil_init_le : (Nat.ceil (H_init / η) : ℝ) < H_init / η + 1 :=
    Nat.ceil_lt_add_one (div_nonneg hH_pos.le hη_pos.le)
  have h1_lt : ((Nat.ceil (H_init / η) : ℕ) : ℝ) + 1 < H_coh / η := by
    have h2 : H_init / η + 2 < H_coh / η := by
      rw [← sub_pos]
      have : H_coh / η - (H_init / η + 2) = (H_coh - H_init - 2 * η) / η := by
        field_simp [hη_pos.ne']; ring
      rw [this]
      exact div_pos (by linarith) hη_pos
    linarith
  have h2_lt : ((max (Nat.ceil t_var) 1 : ℕ) : ℝ) + 1 < H_coh / η := by
    have hcomm : max (Nat.ceil t_var) 1 = max 1 (Nat.ceil t_var) := max_comm _ _
    rw [hcomm]
    have hden_pos : (0 : ℝ) < ((max 1 (Nat.ceil t_var) : ℕ) + 1 : ℝ) := by positivity
    have hmul := (lt_div_iff₀ hden_pos).mp hη_ub2
    rw [lt_div_iff₀ hη_pos]
    linarith
  have ht0_succ_lt : ((t0 + 1 : ℕ) : ℝ) < H_coh / η := by
    push_cast
    dsimp [t0]
    rcases le_total (Nat.ceil (H_init / η)) (max (Nat.ceil t_var) 1) with hle | hle
    · rw [max_eq_right hle]; exact h2_lt
    · rw [max_eq_left hle]; exact h1_lt
  have ht0_lt_T : t0 < T_coh := by
    have hle_floor : t0 + 1 ≤ T_coh :=
      Nat.le_floor ht0_succ_lt.le
    omega
  have hH_init_le : H_init ≤ η * (t0 : ℝ) := by
    have hc : H_init / η ≤ (Nat.ceil (H_init / η) : ℝ) := Nat.le_ceil _
    have hm : (Nat.ceil (H_init / η) : ℝ) ≤ (t0 : ℝ) := by exact_mod_cast le_max_left _ _
    exact (div_le_iff₀ hη_pos).mp (le_trans hc hm) |> fun h => by linarith
  have ht_var_le : t_var ≤ (t0 : ℝ) := by
    have hc : t_var ≤ (Nat.ceil t_var : ℝ) := Nat.le_ceil _
    have hm : (Nat.ceil t_var : ℝ) ≤ (t0 : ℝ) := by
      exact_mod_cast le_trans (le_max_left _ _) (le_max_right _ _)
    exact le_trans hc hm
  have hT_le : η * (T_coh : ℝ) ≤ H_coh := by
    have hf : (T_coh : ℝ) ≤ H_coh / η := Nat.floor_le (div_nonneg hH_coh_pos.le hη_pos.le)
    exact (le_div_iff₀ hη_pos).mp hf |> fun h => by linarith
  exact ⟨h1_le_t0, ht0_lt_T, hH_init_le, ht_var_le, hT_le⟩

end
end
end Paper.Math.Bootstrap
