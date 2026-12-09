module

public import Paper.Shared
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Ch5.MultilayerBootstrap.AnisotropicBihari
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5A.2) — Multi-Layer Signal Persistence, Non-Circular Closure, and Mini-Batch Variance Suppression

Sections 3–5 of Bridge 5A: forward/backward telescoping perturbations, finite-horizon
coherent signal persistence, non-circular closure `1 ≤ t_0 < T_coh`, and pairwise
uncorrelated / uniform i.i.d. mini-batch variance compression.
-/

namespace Paper.Ch5Bridge5A

open Paper.Shared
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
end Paper.Ch5Bridge5A
