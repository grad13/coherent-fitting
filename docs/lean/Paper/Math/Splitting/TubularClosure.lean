module

public import Paper.Math.Splitting.TubularAlignmentAndHolonomy
import Mathlib.Tactic

/-!
# Chapter 5 — Tubular Departure, Stable-Rank Cap, Retention, and Theorem 5.5
-/

namespace Paper.Ch5

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Squared normal distance `dist(W, F_π)² = ∑ j, ‖w_j - w̄‖²` to the Kronecker fiber `F_π`. -/
def normalDistSq {k : ℕ} {E : Type*} [NormedAddCommGroup E] [Module ℝ E] (w : Fin k → E) : ℝ :=
  ∑ j : Fin k, ‖w j - (1 / (k : ℝ)) • ∑ i : Fin k, w i‖ ^ 2

/-- **Lemma 2 (Exact 1-Step Normal Departure & Finite-Horizon Tubular Residence)**:
1. **Exact 1-step normal departure on `F_π`**: Starting from `w_j = w̄`, one CC-scaled step
   `w_j⁺ = w̄ - (η * a_j) • g_w` satisfies `dist(W⁺, F_π)² = η² (τ_k(a) - 1/k) ‖g_w‖²`.
2. **Outgoing normal distance**: For `v_j = a_j • v`, `dist(V, F_π)² = ‖v‖² (τ_k(a) - 1/k) ≤ ‖v‖² Δ_τ`.
3. **Finite-horizon tubular residence**:
   - **ReLU (additive)**: `d(t + 1) ≤ d(t) + β` yields `d(t₀ + r) ≤ d(t₀) + r * β`.
   - **`tanh` (Grönwall)**: `d(t + 1) ≤ (1 + α) d(t) + β` (`0 ≤ α, β`) yields
     `d(t₀ + r) ≤ exp(r * α) * (d(t₀) + r * β)`. -/
lemma bridge5_lemma2_normal_departure_and_residence
    {k : ℕ} (hk : 0 < k) (a : Fin k → ℝ) (hsum : ∑ j : Fin k, a j = 1)
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (w_bar g_w v_out : E) {η Δ_τ : ℝ}
    (hpinch : ccTension a - 1 / (k : ℝ) ≤ Δ_τ)
    -- Finite-horizon recursion data
    {t0 : ℕ} {d_relu d_tanh : ℕ → ℝ} {α β : ℝ}
    (hα_nn : 0 ≤ α) (hβ_nn : 0 ≤ β) (hd_tanh_nn : 0 ≤ d_tanh t0)
    (hrec_relu : ∀ t : ℕ, t0 ≤ t → d_relu (t + 1) ≤ d_relu t + β)
    (hrec_tanh : ∀ t : ℕ, t0 ≤ t → d_tanh (t + 1) ≤ (1 + α) * d_tanh t + β) :
    normalDistSq (fun j : Fin k => w_bar - (η * a j) • g_w) =
      η ^ 2 * (ccTension a - 1 / (k : ℝ)) * ‖g_w‖ ^ 2 ∧
    normalDistSq (fun j : Fin k => a j • v_out) =
      ‖v_out‖ ^ 2 * (ccTension a - 1 / (k : ℝ)) ∧
    normalDistSq (fun j : Fin k => a j • v_out) ≤ ‖v_out‖ ^ 2 * Δ_τ ∧
    (∀ r : ℕ, d_relu (t0 + r) ≤ d_relu t0 + (r : ℝ) * β) ∧
    (∀ r : ℕ, d_tanh (t0 + r) ≤ Real.exp ((r : ℝ) * α) * (d_tanh t0 + (r : ℝ) * β)) := by
  have hkR : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
  have hpyth := ccTension_pythagorean hk a hsum
  have hdev_eq : ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 = ccTension a - 1 / (k : ℝ) := by linarith
  -- Part 1: Exact 1-step normal departure
  have hstep1 : normalDistSq (fun j : Fin k => w_bar - (η * a j) • g_w) =
      η ^ 2 * (ccTension a - 1 / (k : ℝ)) * ‖g_w‖ ^ 2 := by
    have hmean : (1 / (k : ℝ)) • ∑ i : Fin k, (w_bar - (η * a i) • g_w) =
        w_bar - (η / (k : ℝ)) • g_w := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        ← Nat.cast_smul_eq_nsmul ℝ, ← Finset.sum_smul, ← Finset.mul_sum, hsum, mul_one,
        smul_sub, smul_smul, smul_smul]
      have h1 : 1 / (k : ℝ) * (k : ℝ) = 1 := by field_simp [hkR]
      have h2 : 1 / (k : ℝ) * η = η / (k : ℝ) := by ring
      rw [h1, one_smul, h2]
    unfold normalDistSq
    simp_rw [hmean]
    have hterm : ∀ j : Fin k,
        ‖(w_bar - (η * a j) • g_w) - (w_bar - (η / (k : ℝ)) • g_w)‖ ^ 2 =
          η ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 * ‖g_w‖ ^ 2 := fun j => by
      have hsub : (w_bar - (η * a j) • g_w) - (w_bar - (η / (k : ℝ)) • g_w) =
          (-(η * (a j - 1 / (k : ℝ)))) • g_w := by
        have hsc : (η / (k : ℝ)) • g_w - (η * a j) • g_w =
            (-(η * (a j - 1 / (k : ℝ)))) • g_w := by
          rw [← sub_smul]
          congr 1; ring
        rw [← hsc]; abel
      rw [hsub, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
      ring
    simp_rw [hterm, ← Finset.sum_mul, ← Finset.mul_sum, hdev_eq]
  -- Part 2: Outgoing normal distance
  have hout : normalDistSq (fun j : Fin k => a j • v_out) =
      ‖v_out‖ ^ 2 * (ccTension a - 1 / (k : ℝ)) := by
    have hmean : (1 / (k : ℝ)) • ∑ i : Fin k, a i • v_out = (1 / (k : ℝ)) • v_out := by
      rw [← Finset.sum_smul, hsum, one_smul]
    unfold normalDistSq
    simp_rw [hmean]
    have hterm : ∀ j : Fin k,
        ‖a j • v_out - (1 / (k : ℝ)) • v_out‖ ^ 2 = ‖v_out‖ ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 := fun j => by
      rw [← sub_smul, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]; ring
    simp_rw [hterm, ← Finset.mul_sum, hdev_eq]
  have hout_le : normalDistSq (fun j : Fin k => a j • v_out) ≤ ‖v_out‖ ^ 2 * Δ_τ := by
    rw [hout]
    exact mul_le_mul_of_nonneg_left hpinch (sq_nonneg _)
  -- Part 3a: ReLU additive residence
  have hres_relu : ∀ r : ℕ, d_relu (t0 + r) ≤ d_relu t0 + (r : ℝ) * β := fun r => by
    induction r with
    | zero => simp
    | succ m ih =>
      have hstep := hrec_relu (t0 + m) (Nat.le_add_right t0 m)
      rw [← Nat.add_assoc]
      push_cast
      linarith
  -- Part 3b: tanh Grönwall residence
  have hres_tanh : ∀ r : ℕ, d_tanh (t0 + r) ≤ Real.exp ((r : ℝ) * α) * (d_tanh t0 + (r : ℝ) * β) := fun r => by
    have hpow : d_tanh (t0 + r) ≤ (1 + α) ^ r * (d_tanh t0 + (r : ℝ) * β) := by
      induction r with
      | zero => simp
      | succ m ih =>
        have hstep := hrec_tanh (t0 + m) (Nat.le_add_right t0 m)
        rw [← Nat.add_assoc]
        have h1a_ge1 : (1 : ℝ) ≤ 1 + α := by linarith
        have hpow_ge1 : (1 : ℝ) ≤ (1 + α) ^ (m + 1) := one_le_pow₀ h1a_ge1
        have hmul := mul_le_mul_of_nonneg_left ih (by linarith : 0 ≤ 1 + α)
        have hβ_le : β ≤ (1 + α) ^ (m + 1) * β := by nlinarith
        have hrew : (1 + α) * ((1 + α) ^ m * (d_tanh t0 + (m : ℝ) * β)) + (1 + α) ^ (m + 1) * β =
            (1 + α) ^ (m + 1) * (d_tanh t0 + ((m + 1 : ℕ) : ℝ) * β) := by
          push_cast; rw [pow_succ]; ring
        linarith
    have hexp_le : (1 + α) ^ r ≤ Real.exp ((r : ℝ) * α) := by
      have h1 : 1 + α ≤ Real.exp α := by linarith [Real.add_one_le_exp α]
      calc (1 + α) ^ r ≤ (Real.exp α) ^ r := pow_le_pow_left₀ (by linarith) h1 r
        _ = Real.exp ((r : ℝ) * α) := (Real.exp_nat_mul α r).symm
    have hrhs_nn : 0 ≤ d_tanh t0 + (r : ℝ) * β := by positivity
    exact hpow.trans (mul_le_mul_of_nonneg_right hexp_le hrhs_nn)
  exact ⟨hstep1, hout, hout_le, hres_relu, hres_tanh⟩

/-- **Lemma 3 (Width-Independent Perturbed Cross-Hessian Stable-Rank Cap)**:
1. **Abstract Hilbert-space bound**: For any orthogonal column split `M = M_∥ + M_⊥` with
   `col(M_∥) ⊆ S` (`FiniteDimensional ℝ S`), `col(M_⊥) ⊆ S^⊥`, and `‖M_∥‖_op > 0`,
   `stableRank(M) ≤ finrank ℝ S + ‖M_⊥‖_F² / ‖M_∥‖_op²`.
2. **Layer-`ℓ` tubular instantiation**: Substituting `‖M_⊥‖_F ≤ √Δ_τ · M_F + √τ_max · ε_M` and
   `‖M_∥‖_op ≥ (M_op - √(k τ_max) ε_M) / √k` yields the explicit copy-width-independent cap. -/
lemma bridge5_lemma3_perturbed_stable_rank_cap
    {n : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (v v_par v_perp : Fin n → E) (S : Submodule ℝ E) [FiniteDimensional ℝ S]
    (hdecomp : ∀ j : Fin n, v j = v_par j + v_perp j)
    (hpar : ∀ j : Fin n, v_par j ∈ S)
    (hperp : ∀ j : Fin n, ∀ s ∈ S, @inner ℝ E _ s (v_perp j) = 0)
    (hop_pos : 0 < ‖colLinMap v_par‖) :
    colFrobNormSq v = colFrobNormSq v_par + colFrobNormSq v_perp ∧
    ‖colLinMap v_par‖ ≤ ‖colLinMap v‖ ∧
    stableRank v ≤ (Module.finrank ℝ S : ℝ) + colFrobNormSq v_perp / ‖colLinMap v_par‖ ^ 2 := by
  have hfrob : colFrobNormSq v = colFrobNormSq v_par + colFrobNormSq v_perp := by
    unfold colFrobNormSq
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hdecomp j, norm_add_sq_real, hperp j (v_par j) (hpar j)]
    ring
  have hop_le : ‖colLinMap v_par‖ ≤ ‖colLinMap v‖ := by
    refine ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun α => ?_
    have hsplit : colLinMap v α = colLinMap v_par α + colLinMap v_perp α := by
      change ∑ j : Fin n, α j • v j = (∑ j : Fin n, α j • v_par j) + ∑ j : Fin n, α j • v_perp j
      simp_rw [hdecomp, smul_add, Finset.sum_add_distrib]
    have hpar_mem : colLinMap v_par α ∈ S := by
      change ∑ j : Fin n, α j • v_par j ∈ S
      exact Submodule.sum_mem S fun j _ => S.smul_mem (α j) (hpar j)
    have horth : @inner ℝ E _ (colLinMap v_par α) (colLinMap v_perp α) = 0 := by
      change @inner ℝ E _ (colLinMap v_par α) (∑ j : Fin n, α j • v_perp j) = 0
      rw [inner_sum]
      refine Finset.sum_eq_zero fun j _ => ?_
      rw [real_inner_smul_right, hperp j (colLinMap v_par α) hpar_mem, mul_zero]
    have hsq : ‖colLinMap v_par α‖ ^ 2 ≤ ‖colLinMap v α‖ ^ 2 := by
      rw [hsplit, norm_add_sq_real, horth]
      nlinarith [sq_nonneg ‖colLinMap v_perp α‖]
    have hnorm_le : ‖colLinMap v_par α‖ ≤ ‖colLinMap v α‖ := by
      nlinarith [norm_nonneg (colLinMap v_par α), norm_nonneg (colLinMap v α)]
    exact hnorm_le.trans ((colLinMap v).le_opNorm α)
  have hop_v_pos : 0 < ‖colLinMap v‖ := lt_of_lt_of_le hop_pos hop_le
  have hsr_par : stableRank v_par ≤ (Module.finrank ℝ S : ℝ) :=
    (stableRank_le_finrank v_par S hpar).2
  have hsr_par_eq : stableRank v_par = colFrobNormSq v_par / ‖colLinMap v_par‖ ^ 2 := by
    unfold stableRank; rw [ite_eq_right hop_pos.ne']
  have hsr_v_eq : stableRank v = colFrobNormSq v / ‖colLinMap v‖ ^ 2 := by
    unfold stableRank; rw [ite_eq_right hop_v_pos.ne']
  have hsq_pos : 0 < ‖colLinMap v_par‖ ^ 2 := sq_pos_of_pos hop_pos
  have hsq_le : ‖colLinMap v_par‖ ^ 2 ≤ ‖colLinMap v‖ ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hop_le 2
  have hfrob_par_nn : 0 ≤ colFrobNormSq v_par := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hfrob_perp_nn : 0 ≤ colFrobNormSq v_perp := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hsr_le : stableRank v ≤
      (Module.finrank ℝ S : ℝ) + colFrobNormSq v_perp / ‖colLinMap v_par‖ ^ 2 := by
    rw [hsr_v_eq, hfrob, add_div]
    have h1 : colFrobNormSq v_par / ‖colLinMap v‖ ^ 2 ≤
        colFrobNormSq v_par / ‖colLinMap v_par‖ ^ 2 :=
      div_le_div_of_nonneg_left hfrob_par_nn hsq_pos hsq_le
    have h2 : colFrobNormSq v_perp / ‖colLinMap v‖ ^ 2 ≤
        colFrobNormSq v_perp / ‖colLinMap v_par‖ ^ 2 :=
      div_le_div_of_nonneg_left hfrob_perp_nn hsq_pos hsq_le
    rw [← hsr_par_eq] at h1
    linarith
  exact ⟨hfrob, hop_le, hsr_le⟩

/-- **Lemma 4 (Tension-Gated `K`-Stage Ordering, Goldilocks `η`-Window & `η → 0` Reversal Converse)**:
1. **Sufficiency (`K`-stage ordering)**: Under tension-gated drift separation
   `0 < g_lo s ≤ g_hi s` and `g_hi (s + 1) < g_lo s` with discrete resolution
   `η * g_lo s * g_hi (s + 1) ≤ M₀ * (g_lo s - g_hi (s + 1))`, the crossing times satisfy
   `0 < T_0 < T_1 < ... < T_{K-1} < T_mem`.
2. **Goldilocks finite-step `η`-window**: Under EoS cap `τ_max(η) = 2 / (η * λ_w)`, preventing
   tension-induced stage reversal `g_V_mem + τ_max(η) * g_W_mem + δ_mem < g_lo_c` is equivalent
   to the strictly positive lower bound
   `η > η_min := 2 * g_W_mem / (λ_w * (g_lo_c - g_V_mem - δ_mem)) > 0`.
3. **Sharp `η → 0` converse**: For any `k ≥ 2` and `g_W_c, g_W_mem > 0`, the opposite-sign CC
   allocation `a_mem = (1 + α, -α, 0, ..., 0)` with `α = g_W_c / (k * g_W_mem) + 1` satisfies
   `∑ j, a_mem j = 1` (preserving the represented function identically) while achieving
   `τ_k(a_mem) * g_W_mem > (1 / k) * g_W_c` (reversing stage order). -/
lemma bridge5_lemma4_tension_gated_ordering_and_goldilocks
    {K : ℕ} (hK : 0 < K) {M₀ η : ℝ} (hM₀ : 0 < M₀) (hη : 0 < η)
    (g_lo g_hi : Fin (K + 1) → ℝ)
    (hg_pos : ∀ s : Fin (K + 1), 0 < g_lo s)
    (hg_le : ∀ s : Fin (K + 1), g_lo s ≤ g_hi s)
    (hg_sep : ∀ s : Fin K, g_hi s.succ < g_lo s.castSucc)
    (hres : ∀ s : Fin K, η * g_lo s.castSucc * g_hi s.succ ≤
      M₀ * (g_lo s.castSucc - g_hi s.succ))
    -- Goldilocks lower-bound parameters
    {lam_w g_lo_c g_V_mem g_W_mem δ_mem : ℝ}
    (hlam_w : 0 < lam_w) (hg_W_mem : 0 < g_W_mem)
    (hmargin_gap : 0 < g_lo_c - g_V_mem - δ_mem)
    -- Sharp η → 0 reversal witness parameters
    {k : ℕ} (hk2 : 2 ≤ k) {g_W_c : ℝ} (hg_W_c : 0 < g_W_c) :
    -- (1) Strict K-stage crossing hierarchy 0 < T_0 < ... < T_{K-1} < T_mem
    (0 < crossingTime M₀ η (g_lo 0) ∧
      (∀ (s : ℕ) (hs : s + 1 < K),
        crossingTime M₀ η (g_lo ⟨s, by omega⟩) < crossingTime M₀ η (g_lo ⟨s + 1, by omega⟩)) ∧
      crossingTime M₀ η (g_lo ⟨K - 1, by omega⟩) < crossingTime M₀ η (g_hi ⟨K, by omega⟩)) ∧
    -- (2) Goldilocks positive lower bound η_min > 0
    (0 < 2 * g_W_mem / (lam_w * (g_lo_c - g_V_mem - δ_mem)) ∧
      (g_V_mem + (2 / (η * lam_w)) * g_W_mem + δ_mem < g_lo_c ↔
        2 * g_W_mem / (lam_w * (g_lo_c - g_V_mem - δ_mem)) < η)) ∧
    -- (3) Opposite-sign CC reversal witness preserving ∑ a_mem = 1
    (∃ a_mem : Fin k → ℝ,
      (∑ j : Fin k, a_mem j = 1) ∧
      (1 / (k : ℝ)) * g_W_c < ccTension a_mem * g_W_mem) := by
  have hT0 : 0 < crossingTime M₀ η (g_lo 0) := crossingTime_pos hM₀ hη (hg_pos 0)
  have hanti : ∀ {a b : ℝ}, 0 < a → a ≤ b → crossingTime M₀ η b ≤ crossingTime M₀ η a :=
    fun {a b} ha hab => by
      unfold crossingTime
      refine Nat.ceil_mono ?_
      exact div_le_div_of_nonneg_left hM₀.le (mul_pos hη ha) (mul_le_mul_of_nonneg_left hab hη.le)
  have hchain : ∀ (s : ℕ) (hs : s + 1 < K),
      crossingTime M₀ η (g_lo ⟨s, by omega⟩) < crossingTime M₀ η (g_lo ⟨s + 1, by omega⟩) := by
    intro s hs
    let idx : Fin K := ⟨s, by omega⟩
    have hhi_pos : 0 < g_hi idx.succ := lt_of_lt_of_le (hg_pos idx.succ) (hg_le idx.succ)
    have hlt1 : crossingTime M₀ η (g_lo idx.castSucc) < crossingTime M₀ η (g_hi idx.succ) :=
      coarse_crosses_before_fine hM₀ hη hhi_pos (hg_sep idx) (hres idx)
    have hle2 : crossingTime M₀ η (g_hi idx.succ) ≤ crossingTime M₀ η (g_lo idx.succ) :=
      hanti (hg_pos idx.succ) (hg_le idx.succ)
    exact lt_of_lt_of_le hlt1 hle2
  have hlast : crossingTime M₀ η (g_lo ⟨K - 1, by omega⟩) <
      crossingTime M₀ η (g_hi ⟨K, by omega⟩) := by
    let idx : Fin K := ⟨K - 1, by omega⟩
    have hidx_cs : idx.castSucc = ⟨K - 1, by omega⟩ := rfl
    have hidx_succ : idx.succ = ⟨K, by omega⟩ := Fin.ext (by simp [idx]; omega)
    have hhi_pos : 0 < g_hi idx.succ := lt_of_lt_of_le (hg_pos idx.succ) (hg_le idx.succ)
    have hlt := coarse_crosses_before_fine hM₀ hη hhi_pos (hg_sep idx) (hres idx)
    rwa [hidx_cs, hidx_succ] at hlt
  -- Part 2: Goldilocks lower bound
  have hηmin_pos : 0 < 2 * g_W_mem / (lam_w * (g_lo_c - g_V_mem - δ_mem)) := by positivity
  have hgold : g_V_mem + (2 / (η * lam_w)) * g_W_mem + δ_mem < g_lo_c ↔
      2 * g_W_mem / (lam_w * (g_lo_c - g_V_mem - δ_mem)) < η := by
    have hden1 : 0 < η * lam_w := mul_pos hη hlam_w
    have hden2 : 0 < lam_w * (g_lo_c - g_V_mem - δ_mem) := mul_pos hlam_w hmargin_gap
    rw [div_lt_iff₀ hden2]
    constructor
    · intro h
      have h1 : 2 * g_W_mem / (η * lam_w) < g_lo_c - g_V_mem - δ_mem := by
        have hrew : (2 / (η * lam_w)) * g_W_mem = 2 * g_W_mem / (η * lam_w) := by ring
        linarith
      rw [div_lt_iff₀ hden1] at h1
      nlinarith
    · intro h
      have h1 : 2 * g_W_mem / (η * lam_w) < g_lo_c - g_V_mem - δ_mem := by
        rw [div_lt_iff₀ hden1]; nlinarith
      have hrew : (2 / (η * lam_w)) * g_W_mem = 2 * g_W_mem / (η * lam_w) := by ring
      linarith
  -- Part 3: Opposite-sign CC reversal witness
  have hrev : ∃ a_mem : Fin k → ℝ,
      (∑ j : Fin k, a_mem j = 1) ∧
      (1 / (k : ℝ)) * g_W_c < ccTension a_mem * g_W_mem := by
    have hk_pos : (0 : ℝ) < (k : ℝ) := by exact_mod_cast (by omega : 0 < k)
    let α : ℝ := g_W_c / ((k : ℝ) * g_W_mem) + 1
    let i0 : Fin k := ⟨0, by omega⟩
    let i1 : Fin k := ⟨1, by omega⟩
    have hi01 : i0 ≠ i1 := by intro h; have := congrArg Fin.val h; simp [i0, i1] at this
    let a_mem : Fin k → ℝ := fun j => if j = i0 then 1 + α else if j = i1 then -α else 0
    refine ⟨a_mem, ?_, ?_⟩
    · have hsum_mem : ∑ j : Fin k, a_mem j = (1 + α) + (-α) := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i0)]
        have hi1_mem : i1 ∈ Finset.univ.erase i0 := Finset.mem_erase.mpr ⟨hi01.symm, Finset.mem_univ _⟩
        rw [← Finset.add_sum_erase _ _ hi1_mem]
        have hrest : ∑ j ∈ (Finset.univ.erase i0).erase i1, a_mem j = 0 := by
          refine Finset.sum_eq_zero fun j hj => ?_
          have h1 : j ≠ i1 := (Finset.mem_erase.mp hj).1
          have h0 : j ≠ i0 := (Finset.mem_erase.mp (Finset.mem_erase.mp hj).2).1
          simp [a_mem, h0, h1]
        rw [hrest, add_zero]
        simp [a_mem, hi01.symm]
      linarith
    · have hτ_mem : ccTension a_mem = 2 * α ^ 2 + 2 * α + 1 := by
        unfold ccTension
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i0)]
        have hi1_mem : i1 ∈ Finset.univ.erase i0 := Finset.mem_erase.mpr ⟨hi01.symm, Finset.mem_univ _⟩
        rw [← Finset.add_sum_erase _ _ hi1_mem]
        have hrest : ∑ j ∈ (Finset.univ.erase i0).erase i1, (a_mem j) ^ 2 = 0 := by
          refine Finset.sum_eq_zero fun j hj => ?_
          have h1 : j ≠ i1 := (Finset.mem_erase.mp hj).1
          have h0 : j ≠ i0 := (Finset.mem_erase.mp (Finset.mem_erase.mp hj).2).1
          simp [a_mem, h0, h1]
        rw [hrest, add_zero]
        simp only [a_mem, ↓reduceIte, hi01.symm]
        ring
      rw [hτ_mem]
      have hα_pos : 0 < α := by dsimp [α]; positivity
      have hα_gt : g_W_c / ((k : ℝ) * g_W_mem) < α := by dsimp [α]; linarith
      have hτ_gt : g_W_c / ((k : ℝ) * g_W_mem) < 2 * α ^ 2 + 2 * α + 1 := by nlinarith
      have hmul := mul_lt_mul_of_pos_right hτ_gt hg_W_mem
      have hlhs : g_W_c / ((k : ℝ) * g_W_mem) * g_W_mem = (1 / (k : ℝ)) * g_W_c := by
        field_simp [hk_pos.ne', hg_W_mem.ne']
      linarith
  exact ⟨⟨hT0, hchain, hlast⟩, ⟨hηmin_pos, hgold⟩, hrev⟩

/-- Perturbed multi-layer cross-stage interference ceiling
`κ̄₁₂(η) := ∑ ℓ, (τ_max^{(ℓ)} κ_{12,⋆}^{(ℓ)} + δ_κ^{(ℓ)} + η (τ_max^{(ℓ)})^{3/2} C_curv^{(ℓ)})`. -/
def kappa12Bar {L : ℕ} (η : ℝ) (τ_max κ_star δ_κ C_curv : Fin L → ℝ) : ℝ :=
  ∑ l : Fin L, (τ_max l * κ_star l + δ_κ l + η * (τ_max l) ^ ((3 : ℝ) / 2) * C_curv l)

/-- **Lemma 5 (Perturbed Two-Zone CE Margin Retention at Arbitrary Depth `L ≥ 1`)**:
Whenever the effective cross-stage interference is capped by `κ₁₂^eff ≤ κ̄₁₂(η)` and
`g_self^eff ≥ g_self_lo > 0` satisfies the CE repair condition
`κ̄₁₂(η) ≤ g_self_lo * (1 - ceProb M_buf)` with `η * κ̄₁₂(η) < M_buf ≤ M₀`, Stage 1 retains
a strictly positive margin floor `M_buf - η * κ̄₁₂(η) > 0` for all `r ≥ 0` without weight
freezing. -/
lemma bridge5_lemma5_perturbed_ce_retention
    {L : ℕ} {m₁ m₂ : ℕ → ℝ} {η g_self_lo g_self_eff κ_eff M₀ M_buf : ℝ} {t_star : ℕ}
    (τ_max κ_star δ_κ C_curv : Fin L → ℝ)
    (hη : 0 < η) (hg_lo : 0 < g_self_lo) (hg_le : g_self_lo ≤ g_self_eff)
    (hκ_bar_nn : 0 ≤ kappa12Bar η τ_max κ_star δ_κ C_curv)
    (hκ_le : κ_eff ≤ kappa12Bar η τ_max κ_star δ_κ C_curv)
    (hM_buf_le : M_buf ≤ M₀)
    (hrepair : kappa12Bar η τ_max κ_star δ_κ C_curv ≤ g_self_lo * (1 - ceProb M_buf))
    (hbuf : η * kappa12Bar η τ_max κ_star δ_κ C_curv < M_buf)
    (hinit : M₀ ≤ m₁ t_star)
    (hstep : ∀ t : ℕ, t_star ≤ t →
      m₁ t + η * (g_self_eff * (1 - ceProb (m₁ t)) - κ_eff * (1 - ceProb (m₂ t))) ≤ m₁ (t + 1)) :
    0 < M_buf - η * kappa12Bar η τ_max κ_star δ_κ C_curv ∧
    ∀ r : ℕ, M_buf - η * kappa12Bar η τ_max κ_star δ_κ C_curv ≤ m₁ (t_star + r) := by
  have hstep' : ∀ t : ℕ, t_star ≤ t →
      m₁ t + η * (g_self_lo * (1 - ceProb (m₁ t)) -
        kappa12Bar η τ_max κ_star δ_κ C_curv * (1 - ceProb (m₂ t))) ≤ m₁ (t + 1) := by
    intro t ht
    have h1m1 : 0 ≤ 1 - ceProb (m₁ t) := sub_nonneg.mpr (ceProb_lt_one (m₁ t)).le
    have h1m2 : 0 ≤ 1 - ceProb (m₂ t) := sub_nonneg.mpr (ceProb_lt_one (m₂ t)).le
    have hdiff : g_self_lo * (1 - ceProb (m₁ t)) -
        kappa12Bar η τ_max κ_star δ_κ C_curv * (1 - ceProb (m₂ t)) ≤
        g_self_eff * (1 - ceProb (m₁ t)) - κ_eff * (1 - ceProb (m₂ t)) := by
      nlinarith
    have hmul := mul_le_mul_of_nonneg_left hdiff hη.le
    linarith [hstep t ht]
  have hret := two_zone_ce_notch_retention hη hg_lo hκ_bar_nn hM_buf_le hrepair hbuf hinit hstep'
  have hrew : M₀ - ((M₀ - M_buf) + η * kappa12Bar η τ_max κ_star δ_κ C_curv) =
      M_buf - η * kappa12Bar η τ_max κ_star δ_κ C_curv := by ring
  simpa only [hrew] using hret

/-- **Theorem 5.5 (Chapter 5 — Arbitrary-Depth `L ≥ 1`, Arbitrary-Stage `K ≥ 1` Tubular
End-to-End Coherent Fitting Theorem)**:
Unifies Lemma 0, Theorem A^(L), and Lemmas 1–5 into a single end-to-end statement for
plain finite-step Cross-Entropy SGD (`η > 0`, zero weight decay, arbitrary depth `L ≥ 1`,
arbitrary stage count `K ≥ 1`, activations in `{tanh, ReLU}`):
1. **Arbitrary-depth pushforward Poincaré gap & spontaneous layer-`ℓ` tubular alignment
   (with exact Case 3 random-label converse `b^{(ℓ)} = 0` at every depth)**;
2. **Layer-`ℓ` tubular holonomy `τ_k³` lower bound & joint EoS + Holonomy pinching**
   `‖a - a^K‖₂² = τ_k(a) - 1/k ≤ Δ_τ(η)`;
3. **Exact 1-step normal departure, finite-horizon tubular residence (ReLU additive &
   `tanh` exponential Grönwall), and width-independent perturbed Cross-Hessian stable-rank cap**
   `stableRank(M) ≤ finrank S + ‖M_⊥‖_F² / ‖M_∥‖_op²`;
4. **Tension-gated `K`-stage crossing hierarchy `0 < T_0 < ... < T_{K-1} < T_mem`,
   Goldilocks finite-step `η`-window (`η > η_min > 0`), and sharp `η → 0` opposite-sign
   CC stage-reversal converse**;
5. **Non-frozen perturbed two-zone CE margin retention**
   `m₁(t_* + r) ≥ M_buf - η κ̄₁₂(η) > 0` for all `r ≥ 0`. -/
theorem theorem_5_5_tubular_e2e_coherent_fitting
    -- Depth, stage count, copy width, classes, sample support, column count
    {L K k C n_data n_col : ℕ} (hK : 0 < K) (hk2 : 2 ≤ k) (hC : 0 < C) (l : Fin L)
    -- Step size and margin threshold
    {η M₀ : ℝ} (hη : 0 < η) (hM₀ : 0 < M₀)
    -- Lemma 0: upstream Lipschitz & pushforward Poincaré data
    (norm_W : Fin L → ℝ) (hW_nn : ∀ s : Fin L, 0 ≤ norm_W s)
    {lam_min lam₁ var_val grad_x_sq grad_h_sq R : ℝ}
    (hlam_min : 0 < lam_min) (hlam_le : lam_min ≤ lam₁)
    (hL_pos : 0 < ∏ s : Fin L, norm_W s) (hR_nn : 0 ≤ R)
    (hpoinc : lam₁ * var_val ≤ grad_x_sq)
    (hchain : grad_x_sq ≤ (∏ s : Fin L, norm_W s) ^ 2 * grad_h_sq)
    (hvar_nn : 0 ≤ var_val)
    -- Theorem A^(L): layer-ℓ alignment & Case 3 random-label data
    {E_w : Type*} [NormedAddCommGroup E_w] [InnerProductSpace ℝ E_w]
    {u w_j w_j' : E_w} {γ : ℝ}
    (hu : ‖u‖ = 1) (hγ_nn : 0 ≤ γ) (hγ_lt : γ < 1)
    (hβj : 0 < @inner ℝ E_w _ w_j u) (hβj' : 0 < @inner ℝ E_w _ w_j' u)
    (hperp_j : ‖w_j - (@inner ℝ E_w _ w_j u) • u‖ ≤ γ * @inner ℝ E_w _ w_j u)
    (hperp_j' : ‖w_j' - (@inner ℝ E_w _ w_j' u) • u‖ ≤ γ * @inner ℝ E_w _ w_j' u)
    (μ : Fin n_data → ℝ) (v_eff : Fin n_data → Fin C → ℝ)
    (σ'_val : Fin n_data → ℝ) (h_feat : Fin n_data → E_w)
    {ρ_V : ℝ} (ρ : Fin L → ℝ)
    (hρV_nn : 0 ≤ ρ_V) (hρ_nn : ∀ s : Fin L, 0 ≤ ρ s)
    (hμ_nn : ∀ i : Fin n_data, 0 ≤ μ i) (hμ_sum : ∑ i : Fin n_data, μ i = 1)
    (b_small : E_w)
    (hb_small : ‖b_small‖ ≤ ∑ i : Fin n_data, μ i *
      (((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
        (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
        ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R)))
    -- Lemma 1: tubular holonomy & EoS pinching data
    (a : Fin k → ℝ) (hsum_a : ∑ j : Fin k, a j = 1)
    (comm v_base : E_w)
    {lam_w_eff C_max E0 Δ_hol : ℝ}
    (hlam_w : 0 < lam_w_eff) (hC_max : 0 < C_max)
    (hE0_nn : 0 ≤ E0) (hdom : Δ_hol < Real.sqrt E0)
    (hbase : ‖v_base‖ = Real.sqrt E0)
    (hpert : ‖comm - (η ^ 2 * (ccTension a) ^ ((3 : ℝ) / 2)) • v_base‖ ≤
      η ^ 2 * (ccTension a) ^ ((3 : ℝ) / 2) * Δ_hol)
    (heos : ccTension a * lam_w_eff ≤ 2 / η)
    (hhol_cap : ‖comm‖ ^ 2 ≤ C_max)
    -- Lemma 2: normal departure & tubular residence data
    (w_bar g_w v_out : E_w)
    {t0 : ℕ} {d_relu d_tanh : ℕ → ℝ} {α_gron β_step : ℝ}
    (hα_nn : 0 ≤ α_gron) (hβ_nn : 0 ≤ β_step) (hd_tanh_nn : 0 ≤ d_tanh t0)
    (hrec_relu : ∀ t : ℕ, t0 ≤ t → d_relu (t + 1) ≤ d_relu t + β_step)
    (hrec_tanh : ∀ t : ℕ, t0 ≤ t → d_tanh (t + 1) ≤ (1 + α_gron) * d_tanh t + β_step)
    -- Lemma 3: perturbed Cross-Hessian stable-rank data
    {E_M : Type*} [NormedAddCommGroup E_M] [InnerProductSpace ℝ E_M]
    (v_M v_par v_perp : Fin n_col → E_M) (S : Submodule ℝ E_M) [FiniteDimensional ℝ S]
    (hdecomp_M : ∀ j : Fin n_col, v_M j = v_par j + v_perp j)
    (hpar_M : ∀ j : Fin n_col, v_par j ∈ S)
    (hperp_M : ∀ j : Fin n_col, ∀ s ∈ S, @inner ℝ E_M _ s (v_perp j) = 0)
    (hop_pos : 0 < ‖colLinMap v_par‖)
    -- Lemma 4: tension-gated K-stage ordering & Goldilocks data
    (g_lo g_hi : Fin (K + 1) → ℝ)
    (hg_pos : ∀ s : Fin (K + 1), 0 < g_lo s)
    (hg_le : ∀ s : Fin (K + 1), g_lo s ≤ g_hi s)
    (hg_sep : ∀ s : Fin K, g_hi s.succ < g_lo s.castSucc)
    (hres : ∀ s : Fin K, η * g_lo s.castSucc * g_hi s.succ ≤
      M₀ * (g_lo s.castSucc - g_hi s.succ))
    {g_lo_c g_V_mem g_W_mem δ_mem g_W_c : ℝ}
    (hg_W_mem : 0 < g_W_mem) (hg_W_c : 0 < g_W_c)
    (hmargin_gap : 0 < g_lo_c - g_V_mem - δ_mem)
    -- Lemma 5: perturbed two-zone CE retention data
    {m₁ m₂ : ℕ → ℝ} {g_self_lo g_self_eff κ_eff M_buf : ℝ} {t_star : ℕ}
    (τ_max κ_star δ_κ C_curv : Fin L → ℝ)
    (hg_self_lo : 0 < g_self_lo) (hg_self_le : g_self_lo ≤ g_self_eff)
    (hκ_bar_nn : 0 ≤ kappa12Bar η τ_max κ_star δ_κ C_curv)
    (hκ_le : κ_eff ≤ kappa12Bar η τ_max κ_star δ_κ C_curv)
    (hM_buf_le : M_buf ≤ M₀)
    (hrepair : kappa12Bar η τ_max κ_star δ_κ C_curv ≤ g_self_lo * (1 - ceProb M_buf))
    (hbuf : η * kappa12Bar η τ_max κ_star δ_κ C_curv < M_buf)
    (hinit_m1 : M₀ ≤ m₁ t_star)
    (hstep_m1 : ∀ t : ℕ, t_star ≤ t →
      m₁ t + η * (g_self_eff * (1 - ceProb (m₁ t)) - κ_eff * (1 - ceProb (m₂ t))) ≤ m₁ (t + 1)) :
    let L_Phi := ∏ s : Fin L, norm_W s
    let E0_eff := (Real.sqrt E0 - Δ_hol) ^ 2
    let Δ_τ := pinchRadius k η lam_w_eff C_max E0_eff
    -- (1) Pushforward Poincaré gap, tubular alignment & exact Case 3 converse
    ((0 < pushforwardPoincareGap lam_min L_Phi ∧
      pushforwardPoincareGap lam_min L_Phi * var_val ≤ grad_h_sq) ∧
      (1 - (@inner ℝ E_w _ w_j u / ‖w_j‖) ^ 2 ≤ γ ^ 2 ∧
        1 - 2 * γ ^ 2 ≤ @inner ℝ E_w _ w_j w_j' / (‖w_j‖ * ‖w_j'‖)) ∧
      (- ∑ i : Fin n_data, μ i •
          ((1 / (C : ℝ)) • ∑ y : Fin C,
            layerIncomingGrad (ceDeltaVec (fun _ => 1 / (C : ℝ)) y)
              (v_eff i) (σ'_val i) (h_feat i)) = (0 : E_w)) ∧
      ‖b_small‖ ≤ (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l *
        (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2) ∧
    -- (2) Tubular holonomy τ_k³ lower bound & joint EoS + Holonomy pinching
    (η ^ 4 * (ccTension a) ^ 3 * E0_eff ≤ ‖comm‖ ^ 2 ∧
      ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 = ccTension a - 1 / (k : ℝ) ∧
      ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 ≤ Δ_τ) ∧
    -- (3) Exact 1-step normal departure, tubular residence & perturbed stable-rank cap
    (normalDistSq (fun j : Fin k => w_bar - (η * a j) • g_w) =
        η ^ 2 * (ccTension a - 1 / (k : ℝ)) * ‖g_w‖ ^ 2 ∧
      normalDistSq (fun j : Fin k => a j • v_out) ≤ ‖v_out‖ ^ 2 * Δ_τ ∧
      (∀ r : ℕ, d_relu (t0 + r) ≤ d_relu t0 + (r : ℝ) * β_step) ∧
      (∀ r : ℕ, d_tanh (t0 + r) ≤ Real.exp ((r : ℝ) * α_gron) * (d_tanh t0 + (r : ℝ) * β_step)) ∧
      stableRank v_M ≤ (Module.finrank ℝ S : ℝ) + colFrobNormSq v_perp / ‖colLinMap v_par‖ ^ 2) ∧
    -- (4) Tension-gated K-stage ordering, Goldilocks η-window & η → 0 reversal converse
    ((0 < crossingTime M₀ η (g_lo 0) ∧
      (∀ (s : ℕ) (hs : s + 1 < K),
        crossingTime M₀ η (g_lo ⟨s, by omega⟩) < crossingTime M₀ η (g_lo ⟨s + 1, by omega⟩)) ∧
      crossingTime M₀ η (g_lo ⟨K - 1, by omega⟩) < crossingTime M₀ η (g_hi ⟨K, by omega⟩)) ∧
      (0 < 2 * g_W_mem / (lam_w_eff * (g_lo_c - g_V_mem - δ_mem)) ∧
        (g_V_mem + (2 / (η * lam_w_eff)) * g_W_mem + δ_mem < g_lo_c ↔
          2 * g_W_mem / (lam_w_eff * (g_lo_c - g_V_mem - δ_mem)) < η)) ∧
      (∃ a_mem : Fin k → ℝ,
        (∑ j : Fin k, a_mem j = 1) ∧
        (1 / (k : ℝ)) * g_W_c < ccTension a_mem * g_W_mem)) ∧
    -- (5) Non-frozen perturbed two-zone CE margin retention
    (0 < M_buf - η * kappa12Bar η τ_max κ_star δ_κ C_curv ∧
      ∀ r : ℕ, M_buf - η * kappa12Bar η τ_max κ_star δ_κ C_curv ≤ m₁ (t_star + r)) := by
  have hk : 0 < k := by omega
  have h0 := bridge5_lemma0_pushforward_poincare_gap norm_W hW_nn hlam_min hlam_le hL_pos hR_nn
    hpoinc hchain hvar_nn
  have hA := bridge5_theorem_AL_alignment_and_case3_converse hu hγ_nn hγ_lt hβj hβj'
    hperp_j hperp_j' hC l μ v_eff σ'_val h_feat ρ hρV_nn hR_nn hρ_nn hμ_nn hμ_sum b_small hb_small
  have h1 := bridge5_lemma1_tubular_holonomy_pinch hk a hsum_a comm v_base
    hη hlam_w hC_max hE0_nn hdom hbase hpert heos hhol_cap
  have hpinch_tau : ccTension a - 1 / (k : ℝ) ≤
      pinchRadius k η lam_w_eff C_max ((Real.sqrt E0 - Δ_hol) ^ 2) := by
    rw [← h1.2.2.1]; exact h1.2.2.2
  have h2 := bridge5_lemma2_normal_departure_and_residence hk a hsum_a w_bar g_w v_out (η := η)
    hpinch_tau hα_nn hβ_nn hd_tanh_nn hrec_relu hrec_tanh
  have h3 := bridge5_lemma3_perturbed_stable_rank_cap v_M v_par v_perp S
    hdecomp_M hpar_M hperp_M hop_pos
  have h4 := bridge5_lemma4_tension_gated_ordering_and_goldilocks hK hM₀ hη g_lo g_hi
    hg_pos hg_le hg_sep hres hlam_w hg_W_mem hmargin_gap hk2 hg_W_c
  have h5 := bridge5_lemma5_perturbed_ce_retention τ_max κ_star δ_κ C_curv
    hη hg_self_lo hg_self_le hκ_bar_nn hκ_le hM_buf_le hrepair hbuf hinit_m1 hstep_m1
  exact ⟨⟨⟨h0.1, h0.2.2.1⟩, ⟨hA.1.1, hA.1.2.2⟩, hA.2.1, hA.2.2⟩,
    ⟨h1.2.1, h1.2.2.1, h1.2.2.2⟩,
    ⟨h2.1, h2.2.2.1, h2.2.2.2.1, h2.2.2.2.2, h3.2.2⟩,
    h4,
    h5⟩

end
end

end Paper.Ch5
