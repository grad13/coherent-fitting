module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5A.1) — Elementary Primitives, Discrete Bihari–LaSalle, and Anisotropic `(B_ℓ, α)`-Bootstrap

Sections 0–2 of Bridge 5A: softmax Hessian bound (`L_CE = 1/2`), uniform discrete
Bihari–LaSalle spectral bounds, and depth-independent `α = 1/L` amplification.
-/

namespace Paper.Math.Bootstrap

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 0: Elementary Primitives (Propositions 0.1–0.2 & Depth-Independent Amplification) -/

/-- Proposition 0.1: Elementary softmax Hessian spectral bound (`L_CE = 1/2`). -/
theorem softmax_hessian_quad_le_half {C : ℕ} (p u : Fin C → ℝ)
    (hp_nonneg : ∀ i, 0 ≤ p i) (hp_sum : ∑ i, p i = 1) :
    ∑ i, p i * (u i) ^ 2 - (∑ i, p i * u i) ^ 2 ≤ (1 / 2 : ℝ) * ∑ i, (u i) ^ 2 := by
  by_cases hle : ∀ i, p i ≤ (1 / 2 : ℝ)
  · have h1 : ∑ i, p i * (u i) ^ 2 ≤ ∑ i, (1 / 2 : ℝ) * (u i) ^ 2 :=
      Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right (hle i) (sq_nonneg (u i))
    rw [← Finset.mul_sum] at h1
    nlinarith [sq_nonneg (∑ i, p i * u i)]
  · push Not at hle
    rcases hle with ⟨k, hk⟩
    set q : ℝ := 1 - p k with hq_def
    have hpk_le1 : p k ≤ 1 := by
      have hsub : p k ≤ ∑ i, p i :=
        Finset.single_le_sum (f := p) (fun i _ => hp_nonneg i) (Finset.mem_univ k)
      linarith
    have hq_sum : ∑ i ∈ Finset.univ.erase k, p i = q := by
      have hadd := Finset.add_sum_erase Finset.univ p (Finset.mem_univ k)
      linarith
    have hq_nonneg : 0 ≤ q := by linarith
    by_cases hq0 : q = 0
    · have hzero : ∀ i ∈ Finset.univ.erase k, p i = 0 := by
        intro i hi
        have hle_q : p i ≤ ∑ j ∈ Finset.univ.erase k, p j :=
          Finset.single_le_sum (f := p) (fun j _ => hp_nonneg j) hi
        linarith [hp_nonneg i]
      have hpk1 : p k = 1 := by linarith
      have hsum_sq : ∑ i, p i * (u i) ^ 2 = (u k) ^ 2 := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), hpk1, one_mul]
        have : ∑ i ∈ Finset.univ.erase k, p i * (u i) ^ 2 = 0 :=
          Finset.sum_eq_zero fun i hi => by rw [hzero i hi, zero_mul]
        linarith
      have hsum_lin : ∑ i, p i * u i = u k := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), hpk1, one_mul]
        have : ∑ i ∈ Finset.univ.erase k, p i * u i = 0 :=
          Finset.sum_eq_zero fun i hi => by rw [hzero i hi, zero_mul]
        linarith
      have hnonneg : 0 ≤ (1 / 2 : ℝ) * ∑ i, (u i) ^ 2 :=
        mul_nonneg (by norm_num) (Finset.sum_nonneg fun i _ => sq_nonneg (u i))
      rw [hsum_sq, hsum_lin, sub_self]
      exact hnonneg
    · have hq_pos : 0 < q := lt_of_le_of_ne hq_nonneg (Ne.symm hq0)
      set S_lin : ℝ := ∑ i ∈ Finset.univ.erase k, p i * u i
      set S_sq : ℝ := ∑ i ∈ Finset.univ.erase k, p i * (u i) ^ 2
      set ubar : ℝ := S_lin / q
      have hSlin : S_lin = q * ubar := by
        dsimp [ubar]; field_simp [hq_pos.ne']
      have hsplit_sq : ∑ i, p i * (u i) ^ 2 = p k * (u k) ^ 2 + S_sq :=
        (Finset.add_sum_erase Finset.univ (fun i => p i * (u i) ^ 2) (Finset.mem_univ k)).symm
      have hsplit_lin : ∑ i, p i * u i = p k * u k + S_lin :=
        (Finset.add_sum_erase Finset.univ (fun i => p i * u i) (Finset.mem_univ k)).symm
      have hid : ∑ i, p i * (u i) ^ 2 - (∑ i, p i * u i) ^ 2 =
          p k * q * (u k - ubar) ^ 2 + S_sq - q * ubar ^ 2 := by
        rw [hsplit_sq, hsplit_lin, hSlin, hq_def]; ring
      have hcs : q * ubar ^ 2 ≤ S_sq := by
        have hnn : 0 ≤ ∑ i ∈ Finset.univ.erase k, p i * (u i - ubar) ^ 2 :=
          Finset.sum_nonneg fun i _ => mul_nonneg (hp_nonneg i) (sq_nonneg _)
        have hexp : ∑ i ∈ Finset.univ.erase k, p i * (u i - ubar) ^ 2 =
            S_sq - 2 * ubar * S_lin + ubar ^ 2 * ∑ i ∈ Finset.univ.erase k, p i := by
          have : ∀ i, p i * (u i - ubar) ^ 2 =
              p i * (u i) ^ 2 - 2 * ubar * (p i * u i) + ubar ^ 2 * p i := fun i => by ring
          simp_rw [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
          rfl
        rw [hexp, hq_sum, hSlin] at hnn
        nlinarith
      have hSsq_le : S_sq ≤ q * ∑ i ∈ Finset.univ.erase k, (u i) ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_le_sum fun i hi => ?_
        have hpi_le : p i ≤ q := by
          rw [← hq_sum]
          exact Finset.single_le_sum (f := p) (fun j _ => hp_nonneg j) hi
        exact mul_le_mul_of_nonneg_right hpi_le (sq_nonneg (u i))
      have hpk_q : 2 * p k * q ≤ (1 / 2 : ℝ) := by
        rw [hq_def]; nlinarith [sq_nonneg (p k - 1 / 2)]
      have hstep1 : p k * q * (u k - ubar) ^ 2 + S_sq - q * ubar ^ 2 ≤
          2 * p k * q * (u k) ^ 2 + (2 * p k - 1) * (q * ubar ^ 2) + S_sq := by
        have h2 : (u k - ubar) ^ 2 ≤ 2 * (u k) ^ 2 + 2 * ubar ^ 2 := by
          nlinarith [sq_nonneg (u k + ubar)]
        have hpkq_nn : 0 ≤ p k * q := mul_nonneg (hp_nonneg k) hq_nonneg
        nlinarith [mul_le_mul_of_nonneg_left h2 hpkq_nn]
      have hstep2 : 2 * p k * q * (u k) ^ 2 + (2 * p k - 1) * (q * ubar ^ 2) + S_sq ≤
          2 * p k * q * (u k) ^ 2 + 2 * p k * S_sq := by
        nlinarith [mul_le_mul_of_nonneg_left hcs (show 0 ≤ 2 * p k - 1 by linarith)]
      have hstep3 : 2 * p k * q * (u k) ^ 2 + 2 * p k * S_sq ≤
          2 * p k * q * ∑ i, (u i) ^ 2 := by
        rw [← Finset.add_sum_erase Finset.univ (fun i => (u i) ^ 2) (Finset.mem_univ k)]
        nlinarith [mul_le_mul_of_nonneg_left hSsq_le (show 0 ≤ 2 * p k by linarith [hp_nonneg k])]
      have hstep4 : 2 * p k * q * ∑ i, (u i) ^ 2 ≤ (1 / 2 : ℝ) * ∑ i, (u i) ^ 2 :=
        mul_le_mul_of_nonneg_right hpk_q (Finset.sum_nonneg fun i _ => sq_nonneg (u i))
      linarith

/-- Proposition 0.2: Bernoulli reciprocal inequality `(1 + u)^{-p} ≥ 1 - p * u`
for every integer `p ≥ 1` and real `u ≥ 0`. -/
theorem one_sub_mul_le_one_add_pow_inv {p : ℕ} (hp : 1 ≤ p) {u : ℝ} (hu : 0 ≤ u) :
    1 - (p : ℝ) * u ≤ ((1 + u) ^ p)⁻¹ := by
  by_cases hu1 : 1 ≤ u
  · have h1 : 1 - (p : ℝ) * u ≤ 0 := by
      have hp1 : (1 : ℝ) ≤ (p : ℝ) := by exact_mod_cast hp
      nlinarith
    have h2 : 0 ≤ ((1 + u) ^ p)⁻¹ := inv_nonneg.mpr (pow_nonneg (by linarith) p)
    linarith
  · push Not at hu1
    have h1u_pos : 0 < 1 - u := by linarith
    have h1pu_pos : 0 < 1 + u := by linarith
    have hinv : 1 - u ≤ (1 + u)⁻¹ := by
      rw [le_inv_comm₀ h1u_pos h1pu_pos, ← one_div, le_div_iff₀ h1u_pos]
      nlinarith [sq_nonneg u]
    have hpow : (1 - u) ^ p ≤ ((1 + u)⁻¹) ^ p :=
      pow_le_pow_left₀ h1u_pos.le hinv p
    rw [inv_pow] at hpow
    have hbern : 1 - (p : ℝ) * u ≤ (1 - u) ^ p := by
      simpa [sub_eq_add_neg, mul_neg] using
        one_add_mul_le_pow (by linarith : (-2 : ℝ) ≤ -u) p
    linarith

/-- Depth-independent amplification bound `(1 + 1/L)^L ≤ exp 1` for all `L ≥ 1`. -/
theorem depth_independent_amplification_le_exp {L : ℕ} (hL : 1 ≤ L) :
    (1 + ((L : ℝ)⁻¹)) ^ L ≤ Real.exp 1 := by
  have hL_pos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr (by omega)
  have h1 : 1 + (L : ℝ)⁻¹ ≤ Real.exp ((L : ℝ)⁻¹) := by
    linarith [Real.add_one_le_exp ((L : ℝ)⁻¹)]
  have h2 : (1 + (L : ℝ)⁻¹) ^ L ≤ (Real.exp ((L : ℝ)⁻¹)) ^ L :=
    pow_le_pow_left₀ (by positivity) h1 L
  rw [← Real.exp_nat_mul] at h2
  have hmul : (L : ℝ) * (L : ℝ)⁻¹ = 1 := mul_inv_cancel₀ hL_pos.ne'
  rw [hmul] at h2
  exact h2

/-- Any power `(1 + 1/L)^k` with `k ≤ L` is uniformly bounded by `exp 1`. -/
lemma depth_independent_amplification_pow_le_exp {L k : ℕ} (hL : 1 ≤ L) (hk : k ≤ L) :
    (1 + ((L : ℝ)⁻¹)) ^ k ≤ Real.exp 1 := by
  have hbase : (1 : ℝ) ≤ 1 + (L : ℝ)⁻¹ := by
    linarith [inv_nonneg.mpr (Nat.cast_nonneg (α := ℝ) L)]
  calc (1 + (L : ℝ)⁻¹) ^ k ≤ (1 + (L : ℝ)⁻¹) ^ L := pow_le_pow_right₀ hbase hk
    _ ≤ Real.exp 1 := depth_independent_amplification_le_exp hL

lemma prod_le_prod_of_nonneg {ι : Type*} (S : Finset ι) {f g : ι → ℝ}
    (hf : ∀ i ∈ S, 0 ≤ f i) (hfg : ∀ i ∈ S, f i ≤ g i) :
    ∏ i ∈ S, f i ≤ ∏ i ∈ S, g i := by
  induction S using Finset.cons_induction with
  | empty => simp
  | cons a s ha ih =>
    rw [Finset.prod_cons, Finset.prod_cons]
    exact mul_le_mul (hfg a (Finset.mem_cons_self a s))
      (ih (fun i hi => hf i (Finset.mem_cons_of_mem hi))
          (fun i hi => hfg i (Finset.mem_cons_of_mem hi)))
      (Finset.prod_nonneg fun i hi => hf i (Finset.mem_cons_of_mem hi))
      (le_trans (hf a (Finset.mem_cons_self a s)) (hfg a (Finset.mem_cons_self a s)))

/-! ## Section 1: Theorem 1.2 (Uniform Discrete Bihari–LaSalle Spectral Bound) -/

/-- Scalar upper envelope `M̄(0) = ρ0`, `M̄(τ+1) = M̄(τ) + c * M̄(τ)^L`. -/
def bihariEnvelope (L : ℕ) (c ρ0 : ℝ) : ℕ → ℝ
  | 0 => ρ0
  | τ + 1 => bihariEnvelope L c ρ0 τ + c * (bihariEnvelope L c ρ0 τ) ^ L

lemma bihariEnvelope_ge_init {L : ℕ} {c ρ0 : ℝ} (hc : 0 ≤ c) (hρ : 0 < ρ0) :
    ∀ t, ρ0 ≤ bihariEnvelope L c ρ0 t := by
  intro t
  induction t with
  | zero => exact le_rfl
  | succ t ih =>
    have hpos : 0 ≤ bihariEnvelope L c ρ0 t := le_trans hρ.le ih
    have hterm : 0 ≤ c * (bihariEnvelope L c ρ0 t) ^ L := mul_nonneg hc (pow_nonneg hpos L)
    dsimp [bihariEnvelope]
    linarith

lemma sequence_le_bihariEnvelope {L : ℕ} {c ρ0 : ℝ} (hc : 0 ≤ c)
    (M : ℕ → ℝ) (hM0 : 0 ≤ M 0 ∧ M 0 ≤ ρ0)
    (hstep : ∀ τ, 0 ≤ M (τ + 1) ∧ M (τ + 1) ≤ M τ + c * (M τ) ^ L) :
    ∀ t, M t ≤ bihariEnvelope L c ρ0 t := by
  intro t
  induction t with
  | zero => exact hM0.2
  | succ t ih =>
    have hMt_nn : 0 ≤ M t := by
      cases t with
      | zero => exact hM0.1
      | succ k => exact (hstep k).1
    have hpow : (M t) ^ L ≤ (bihariEnvelope L c ρ0 t) ^ L :=
      pow_le_pow_left₀ hMt_nn ih L
    have hmul : c * (M t) ^ L ≤ c * (bihariEnvelope L c ρ0 t) ^ L :=
      mul_le_mul_of_nonneg_left hpow hc
    have hst := (hstep t).2
    dsimp [bihariEnvelope]
    linarith

/-- Theorem 1.2 (Depth `L = 1`): explicit all-time exponential bound for `t ≥ 0`. -/
theorem discrete_bihari_lasalle_L1 {c ρ0 : ℝ} (hc : 0 ≤ c) (hρ : 0 < ρ0)
    (M : ℕ → ℝ) (hM0 : 0 ≤ M 0 ∧ M 0 ≤ ρ0)
    (hstep : ∀ τ, 0 ≤ M (τ + 1) ∧ M (τ + 1) ≤ M τ + c * M τ) (t : ℕ) :
    M t ≤ ρ0 * (1 + c) ^ t ∧ ρ0 * (1 + c) ^ t ≤ ρ0 * Real.exp (c * (t : ℝ)) := by
  have hstep1 : ∀ τ, 0 ≤ M (τ + 1) ∧ M (τ + 1) ≤ M τ + c * (M τ) ^ 1 := by
    intro τ; simpa [pow_one] using hstep τ
  have hle_env : M t ≤ bihariEnvelope 1 c ρ0 t :=
    sequence_le_bihariEnvelope hc M hM0 hstep1 t
  have henv_eq : ∀ n, bihariEnvelope 1 c ρ0 n = ρ0 * (1 + c) ^ n := by
    intro n
    induction n with
    | zero => simp [bihariEnvelope]
    | succ n ih =>
      simp only [bihariEnvelope, ih, pow_succ]
      ring
  rw [henv_eq t] at hle_env
  have hexp : (1 + c) ^ t ≤ Real.exp (c * (t : ℝ)) := by
    have h1 : 1 + c ≤ Real.exp c := by linarith [Real.add_one_le_exp c]
    have h2 : (1 + c) ^ t ≤ (Real.exp c) ^ t := pow_le_pow_left₀ (by linarith) h1 t
    rw [← Real.exp_nat_mul] at h2
    simpa [mul_comm] using h2
  exact ⟨hle_env, mul_le_mul_of_nonneg_left hexp hρ.le⟩

/-- Theorem 1.2 (Arbitrary depth `L ≥ 2`): closed-form discrete Bihari–LaSalle bound. -/
theorem discrete_bihari_lasalle_bound {L : ℕ} (hL : 2 ≤ L) {c ρ0 : ℝ}
    (hc : 0 ≤ c) (hρ : 0 < ρ0) (M : ℕ → ℝ)
    (hM0 : 0 ≤ M 0 ∧ M 0 ≤ ρ0)
    (hstep : ∀ τ, 0 ≤ M (τ + 1) ∧ M (τ + 1) ≤ M τ + c * (M τ) ^ L)
    (t : ℕ) (ht : ((L - 1 : ℕ) : ℝ) * c * (t : ℝ) * ρ0 ^ (L - 1) < 1) :
    M t ≤ ρ0 * (1 - ((L - 1 : ℕ) : ℝ) * c * (t : ℝ) * ρ0 ^ (L - 1)) ^
      (-(((L - 1 : ℕ) : ℝ)⁻¹)) := by
  set p : ℕ := L - 1 with hp_def
  have hp1 : 1 ≤ p := by omega
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr (by omega)
  have hL_eq : L = p + 1 := by omega
  have hle_env : M t ≤ bihariEnvelope L c ρ0 t :=
    sequence_le_bihariEnvelope hc M hM0 hstep t
  have hrec : ∀ n : ℕ, (ρ0 ^ p)⁻¹ - (p : ℝ) * c * (n : ℝ) ≤
      ((bihariEnvelope L c ρ0 n) ^ p)⁻¹ := by
    intro n
    induction n with
    | zero => simp [bihariEnvelope]
    | succ n ih =>
      set m : ℝ := bihariEnvelope L c ρ0 n
      have hm_pos : 0 < m := lt_of_lt_of_le hρ (bihariEnvelope_ge_init hc hρ n)
      set u : ℝ := c * m ^ p
      have hu_nn : 0 ≤ u := mul_nonneg hc (pow_nonneg hm_pos.le p)
      have hm_succ : bihariEnvelope L c ρ0 (n + 1) = m * (1 + u) := by
        dsimp [bihariEnvelope, m, u]
        rw [hL_eq, pow_succ]
        ring
      have hbern := one_sub_mul_le_one_add_pow_inv hp1 hu_nn
      have hmp_pos : 0 < m ^ p := pow_pos hm_pos p
      have hmp_inv_pos : 0 < (m ^ p)⁻¹ := inv_pos.mpr hmp_pos
      have hmul : (m ^ p)⁻¹ * (1 - (p : ℝ) * u) ≤ (m ^ p)⁻¹ * ((1 + u) ^ p)⁻¹ :=
        mul_le_mul_of_nonneg_left hbern hmp_inv_pos.le
      have hlhs : (m ^ p)⁻¹ * (1 - (p : ℝ) * u) = (m ^ p)⁻¹ - (p : ℝ) * c := by
        dsimp [u]
        have hne : m ^ p ≠ 0 := hmp_pos.ne'
        field_simp [hne]
      have hrhs : (m ^ p)⁻¹ * ((1 + u) ^ p)⁻¹ = ((bihariEnvelope L c ρ0 (n + 1)) ^ p)⁻¹ := by
        rw [hm_succ, mul_pow, mul_inv]
      rw [hlhs, hrhs] at hmul
      push_cast
      linarith
  have hrec_t := hrec t
  set D : ℝ := 1 - (p : ℝ) * c * (t : ℝ) * ρ0 ^ p
  have hD_pos : 0 < D := by dsimp [D]; linarith
  have hρp_pos : 0 < ρ0 ^ p := pow_pos hρ p
  have hmt_pos : 0 < bihariEnvelope L c ρ0 t :=
    lt_of_lt_of_le hρ (bihariEnvelope_ge_init hc hρ t)
  have hfactor : (ρ0 ^ p)⁻¹ - (p : ℝ) * c * (t : ℝ) = (ρ0 ^ p)⁻¹ * D := by
    dsimp [D]
    have hne : ρ0 ^ p ≠ 0 := hρp_pos.ne'
    field_simp [hne]
  rw [hfactor] at hrec_t
  have hlhs_pos : 0 < (ρ0 ^ p)⁻¹ * D := mul_pos (inv_pos.mpr hρp_pos) hD_pos
  have hpow_le : (bihariEnvelope L c ρ0 t) ^ p ≤ ρ0 ^ p * D⁻¹ := by
    have hanti := inv_anti₀ hlhs_pos hrec_t
    rw [inv_inv, mul_inv, inv_inv] at hanti
    exact hanti
  have hrpow := Real.rpow_le_rpow (pow_nonneg hmt_pos.le p) hpow_le (inv_nonneg.mpr hp_pos.le)
  have hlhs_rpow : ((bihariEnvelope L c ρ0 t) ^ p) ^ ((p : ℝ)⁻¹) = bihariEnvelope L c ρ0 t := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hmt_pos.le, mul_inv_cancel₀ hp_pos.ne', Real.rpow_one]
  have hrhs_rpow : (ρ0 ^ p * D⁻¹) ^ ((p : ℝ)⁻¹) = ρ0 * D ^ (-((p : ℝ)⁻¹)) := by
    rw [Real.mul_rpow (pow_nonneg hρ.le p) (inv_nonneg.mpr hD_pos.le)]
    have h1 : (ρ0 ^ p) ^ ((p : ℝ)⁻¹) = ρ0 := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul hρ.le, mul_inv_cancel₀ hp_pos.ne', Real.rpow_one]
    have h2 : (D⁻¹) ^ ((p : ℝ)⁻¹) = D ^ (-((p : ℝ)⁻¹)) := by
      rw [Real.inv_rpow hD_pos.le, Real.rpow_neg hD_pos.le]
    rw [h1, h2]
  rw [hlhs_rpow, hrhs_rpow] at hrpow
  exact le_trans hle_env hrpow

/-- Combined Theorem 1.2 statement for a coupled layerwise norm recursion
`W_norm (τ + 1) s ≤ W_norm τ s + η * D_CE * R * ∏_{r ≠ s} W_norm τ r`. -/
theorem theorem_1_2_discrete_bihari_lasalle {L : ℕ} (hL : 1 ≤ L)
    {η D_CE R ρmax : ℝ} (hη : 0 ≤ η) (hD : 0 ≤ D_CE) (hR : 0 ≤ R) (hρmax : 0 < ρmax)
    (W_norm : ℕ → Fin (L + 1) → ℝ)
    (hW_nonneg : ∀ τ s, 0 ≤ W_norm τ s)
    (h0 : ∀ s, W_norm 0 s ≤ ρmax)
    (hstep : ∀ τ s,
      W_norm (τ + 1) s ≤
        W_norm τ s + η * D_CE * R * ∏ r ∈ Finset.univ.erase s, W_norm τ r) :
    let c : ℝ := η * D_CE * R
    (L = 1 → ∀ t s,
      W_norm t s ≤ ρmax * (1 + c) ^ t ∧ ρmax * (1 + c) ^ t ≤ ρmax * Real.exp (c * (t : ℝ))) ∧
    (2 ≤ L → ∀ t : ℕ, ((L - 1 : ℕ) : ℝ) * c * (t : ℝ) * ρmax ^ (L - 1) < 1 → ∀ s,
      W_norm t s ≤ ρmax * (1 - ((L - 1 : ℕ) : ℝ) * c * (t : ℝ) * ρmax ^ (L - 1)) ^
        (-(((L - 1 : ℕ) : ℝ)⁻¹))) := by
  set c : ℝ := η * D_CE * R
  have hc : 0 ≤ c := mul_nonneg (mul_nonneg hη hD) hR
  have huniv_ne : (Finset.univ : Finset (Fin (L + 1))).Nonempty :=
    ⟨⟨0, by omega⟩, Finset.mem_univ _⟩
  let M : ℕ → ℝ := fun τ => Finset.univ.sup' huniv_ne (fun s => W_norm τ s)
  have hW_le_M : ∀ τ s, W_norm τ s ≤ M τ := fun τ s =>
    Finset.le_sup' (fun r => W_norm τ r) (Finset.mem_univ s)
  have hM_nn : ∀ τ, 0 ≤ M τ := fun τ =>
    le_trans (hW_nonneg τ ⟨0, by omega⟩) (hW_le_M τ ⟨0, by omega⟩)
  have hM0 : 0 ≤ M 0 ∧ M 0 ≤ ρmax :=
    ⟨hM_nn 0, Finset.sup'_le _ _ fun s _ => h0 s⟩
  have hM_step : ∀ τ, 0 ≤ M (τ + 1) ∧ M (τ + 1) ≤ M τ + c * (M τ) ^ L := by
    intro τ
    refine ⟨hM_nn (τ + 1), Finset.sup'_le _ _ fun s _ => ?_⟩
    have hprod : ∏ r ∈ Finset.univ.erase s, W_norm τ r ≤ (M τ) ^ L := by
      calc ∏ r ∈ Finset.univ.erase s, W_norm τ r
          ≤ ∏ _r ∈ Finset.univ.erase s, M τ :=
            prod_le_prod_of_nonneg _ (fun r _ => hW_nonneg τ r) (fun r _ => hW_le_M τ r)
        _ = (M τ) ^ (Finset.univ.erase s).card := Finset.prod_const (M τ)
        _ = (M τ) ^ L := by
            rw [Finset.card_erase_of_mem (Finset.mem_univ s), Finset.card_univ, Fintype.card_fin]
            simp
    have hst := hstep τ s
    have hle1 : W_norm τ s ≤ M τ := hW_le_M τ s
    have hle2 : c * ∏ r ∈ Finset.univ.erase s, W_norm τ r ≤ c * (M τ) ^ L :=
      mul_le_mul_of_nonneg_left hprod hc
    linarith
  refine ⟨?_, ?_⟩
  · intro hL1 t s
    subst hL1
    have hstep1 : ∀ τ, 0 ≤ M (τ + 1) ∧ M (τ + 1) ≤ M τ + c * M τ := fun τ => by
      simpa [pow_one] using hM_step τ
    have h := discrete_bihari_lasalle_L1 hc hρmax M hM0 hstep1 t
    exact ⟨le_trans (hW_le_M t s) h.1, h.2⟩
  · intro hL2 t ht s
    exact le_trans (hW_le_M t s) (discrete_bihari_lasalle_bound hL2 hc hρmax M hM0 hM_step t ht)

end
end
end Paper.Math.Bootstrap
