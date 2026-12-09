module

public import Paper.Shared
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5A.1) — Elementary Primitives, Discrete Bihari–LaSalle, and Anisotropic `(B_ℓ, α)`-Bootstrap

Sections 0–2 of Bridge 5A: softmax Hessian bound (`L_CE = 1/2`), uniform discrete
Bihari–LaSalle spectral bounds, and depth-independent `α = 1/L` amplification.
-/

namespace Paper.Ch5Bridge5A

open Paper.Shared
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

/-- Theorem 1.2 (Depth `L = 1`): unconditional exponential bound for all `t ≥ 0`. -/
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

/-! ## Section 2: Theorem 1.3 (Anisotropic `(B_ℓ, α)`-Bootstrap & Canonical `α = 1/L`) -/

lemma erase_nonempty {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1)) :
    (Finset.univ.erase ℓ : Finset (Fin (L + 1))).Nonempty := by
  have hcard : 0 < (Finset.univ.erase ℓ : Finset (Fin (L + 1))).card := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ ℓ), Finset.card_univ, Fintype.card_fin]
    omega
  exact Finset.card_pos.mp hcard

/-- Off-target initialization spectral product `P_{0, -ℓ} = ∏_{r ≠ ℓ} ρ_r`. -/
def P0_excl {L : ℕ} (ℓ : Fin (L + 1)) (ρ : Fin (L + 1) → ℝ) : ℝ :=
  ∏ r ∈ Finset.univ.erase ℓ, ρ r

lemma P0_excl_pos {L : ℕ} (ℓ : Fin (L + 1)) {ρ : Fin (L + 1) → ℝ} (hρ : ∀ s, 0 < ρ s) :
    0 < P0_excl ℓ ρ :=
  Finset.prod_pos fun r _ => hρ r

/-- Explicit spectral horizon `T_spec^{(ℓ)}(B_ℓ, α)`. -/
def T_spec {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1)) (D_CE R B_ℓ α : ℝ)
    (ρ : Fin (L + 1) → ℝ) : ℝ :=
  min ((B_ℓ - ρ ℓ) / ((1 + α) ^ L * D_CE * R * P0_excl ℓ ρ))
    ((Finset.univ.erase ℓ).inf' (erase_nonempty hL ℓ) fun s =>
      (α * ρ s ^ 2) / ((1 + α) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ))

lemma T_spec_pos {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1))
    {D_CE R B_ℓ α : ℝ} (hD : 0 < D_CE) (hR : 0 < R) (hα : 0 < α)
    {ρ : Fin (L + 1) → ℝ} (hρ : ∀ s, 0 < ρ s) (hB : ρ ℓ < B_ℓ) :
    0 < T_spec hL ℓ D_CE R B_ℓ α ρ := by
  have hP0 : 0 < P0_excl ℓ ρ := P0_excl_pos ℓ hρ
  have hB_pos : 0 < B_ℓ := lt_trans (hρ ℓ) hB
  have h1α : 0 < 1 + α := by linarith
  unfold T_spec
  rw [lt_min_iff]
  refine ⟨div_pos (by linarith) (by positivity), ?_⟩
  rw [Finset.lt_inf'_iff]
  intro s _
  have hρs : 0 < ρ s := hρ s
  exact div_pos (by positivity) (by positivity)

/-- Linear-in-`t` layerwise displacement envelope `Δ_s(t)`. -/
def Δ_env {L : ℕ} (ℓ : Fin (L + 1)) (η D_CE R B_ℓ α : ℝ)
    (ρ : Fin (L + 1) → ℝ) (t : ℕ) (s : Fin (L + 1)) : ℝ :=
  if s = ℓ then
    η * (t : ℝ) * D_CE * R * (1 + α) ^ L * P0_excl ℓ ρ
  else
    η * (t : ℝ) * D_CE * R * B_ℓ * (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s)

/-- Linear-in-`t` layerwise spectral envelope `Λ_s(t) = ρ_s + Δ_s(t)`. -/
def Λ_env {L : ℕ} (ℓ : Fin (L + 1)) (η D_CE R B_ℓ α : ℝ)
    (ρ : Fin (L + 1) → ℝ) (t : ℕ) (s : Fin (L + 1)) : ℝ :=
  ρ s + Δ_env ℓ η D_CE R B_ℓ α ρ t s

/-- Static spectral box ceiling `Λ_s^{max}` (`B_ℓ` for `s = ℓ`, `(1 + α) ρ_s` for `s ≠ ℓ`). -/
def Λ_max {L : ℕ} (ℓ : Fin (L + 1)) (B_ℓ α : ℝ) (ρ : Fin (L + 1) → ℝ) (s : Fin (L + 1)) : ℝ :=
  if s = ℓ then B_ℓ else (1 + α) * ρ s

/-- Upstream spectral product `Λ_{up, ℓ}(t) = ∏_{s < ℓ} Λ_s(t)`. -/
def Λ_up_env {L : ℕ} (ℓ : Fin (L + 1)) (η D_CE R B_ℓ α : ℝ)
    (ρ : Fin (L + 1) → ℝ) (t : ℕ) : ℝ :=
  ∏ s ∈ Finset.univ.filter (fun s : Fin (L + 1) => s.val < ℓ.val),
    Λ_env ℓ η D_CE R B_ℓ α ρ t s

/-- Downstream Jacobian spectral product `Λ_{down, ℓ}(t) = ∏_{s > ℓ + 1} Λ_s(t)`. -/
def Λ_down_env {L : ℕ} (ℓ : Fin (L + 1)) (η D_CE R B_ℓ α : ℝ)
    (ρ : Fin (L + 1) → ℝ) (t : ℕ) : ℝ :=
  ∏ s ∈ Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val + 1 < s.val),
    Λ_env ℓ η D_CE R B_ℓ α ρ t s

/-- Effective readout downstream product `Λ̃_{down, ℓ}(t) = ∏_{s > ℓ} Λ_s(t)`. -/
def Λ_down_tilde_env {L : ℕ} (ℓ : Fin (L + 1)) (η D_CE R B_ℓ α : ℝ)
    (ρ : Fin (L + 1) → ℝ) (t : ℕ) : ℝ :=
  ∏ s ∈ Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val < s.val),
    Λ_env ℓ η D_CE R B_ℓ α ρ t s

/-- Theorem 1.3(1): Anisotropic `(B_ℓ, α)`-bootstrap for arbitrary depth `L ≥ 1`. -/
theorem anisotropic_multilayer_spectral_bootstrap {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1))
    {η D_CE R B_ℓ α : ℝ} (hη : 0 < η) (hD : 0 < D_CE) (hR : 0 < R) (hα : 0 < α)
    (ρ : Fin (L + 1) → ℝ) (hρ : ∀ s, 0 < ρ s) (hB : ρ ℓ < B_ℓ)
    (W_norm Δ_norm : ℕ → Fin (L + 1) → ℝ)
    (hW_nonneg : ∀ τ s, 0 ≤ W_norm τ s)
    (h0 : ∀ s, W_norm 0 s ≤ ρ s ∧ Δ_norm 0 s = 0)
    (hstep : ∀ τ s,
      let g_bound := D_CE * R * ∏ r ∈ Finset.univ.erase s, W_norm τ r
      W_norm (τ + 1) s ≤ W_norm τ s + η * g_bound ∧
      Δ_norm (τ + 1) s ≤ Δ_norm τ s + η * g_bound)
    (t : ℕ) (ht : η * (t : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ α ρ) :
    (∀ s, Δ_norm t s ≤ Δ_env ℓ η D_CE R B_ℓ α ρ t s) ∧
    (∀ s, W_norm t s ≤ Λ_env ℓ η D_CE R B_ℓ α ρ t s) ∧
    (∀ s, Λ_env ℓ η D_CE R B_ℓ α ρ t s ≤ Λ_max ℓ B_ℓ α ρ s) ∧
    (W_norm t ℓ ≤ B_ℓ) ∧
    (∀ s, s ≠ ℓ → W_norm t s ≤ (1 + α) * ρ s) := by
  have hP0 : 0 < P0_excl ℓ ρ := P0_excl_pos ℓ hρ
  have hB_pos : 0 < B_ℓ := lt_trans (hρ ℓ) hB
  have h1α_pos : 0 < 1 + α := by linarith
  have hΛ_le_max : ∀ τ : ℕ, η * (τ : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ α ρ →
      ∀ s, Λ_env ℓ η D_CE R B_ℓ α ρ τ s ≤ Λ_max ℓ B_ℓ α ρ s := by
    intro τ hτ s
    unfold Λ_env Δ_env Λ_max
    by_cases hs : s = ℓ
    · subst hs
      simp only [↓reduceIte]
      have h1 : η * (τ : ℝ) ≤ (B_ℓ - ρ s) / ((1 + α) ^ L * D_CE * R * P0_excl s ρ) :=
        le_trans hτ (min_le_left _ _)
      have hden : 0 < (1 + α) ^ L * D_CE * R * P0_excl s ρ := by positivity
      have hmul := (le_div_iff₀ hden).mp h1
      linarith
    · simp only [hs, ↓reduceIte]
      have hs_mem : s ∈ Finset.univ.erase ℓ := Finset.mem_erase.mpr ⟨hs, Finset.mem_univ s⟩
      have h1 : η * (τ : ℝ) ≤
          (α * ρ s ^ 2) / ((1 + α) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ) :=
        le_trans hτ (le_trans (min_le_right _ _) (Finset.inf'_le _ hs_mem))
      have hden : 0 < (1 + α) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ := by positivity
      have hmul := (le_div_iff₀ hden).mp h1
      have hρs : 0 < ρ s := hρ s
      have hΔ : η * (τ : ℝ) * D_CE * R * B_ℓ * (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s) ≤
          α * ρ s := by
        rw [show η * (τ : ℝ) * D_CE * R * B_ℓ * (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s) =
            (η * (τ : ℝ) * ((1 + α) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ)) / ρ s by ring]
        rw [div_le_iff₀ hρs]
        nlinarith
      linarith
  have hmain : ∀ τ : ℕ, η * (τ : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ α ρ →
      (∀ s, Δ_norm τ s ≤ Δ_env ℓ η D_CE R B_ℓ α ρ τ s) ∧
      (∀ s, W_norm τ s ≤ Λ_env ℓ η D_CE R B_ℓ α ρ τ s) := by
    intro τ
    induction τ with
    | zero =>
      intro _
      refine ⟨fun s => ?_, fun s => ?_⟩
      · rw [(h0 s).2]; unfold Δ_env; split_ifs <;> simp
      · unfold Λ_env Δ_env; split_ifs <;> simpa using (h0 s).1
    | succ τ ih =>
      intro hτ1
      have hτ : η * (τ : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ α ρ := by
        have hle : (τ : ℝ) ≤ ((τ + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.le_succ τ
        exact le_trans (mul_le_mul_of_nonneg_left hle hη.le) hτ1
      obtain ⟨ihΔ, ihW⟩ := ih hτ
      have hW_max : ∀ r, W_norm τ r ≤ Λ_max ℓ B_ℓ α ρ r := fun r =>
        le_trans (ihW r) (hΛ_le_max τ hτ r)
      have hg_bound : ∀ s,
          η * (D_CE * R * ∏ r ∈ Finset.univ.erase s, W_norm τ r) ≤
            Δ_env ℓ η D_CE R B_ℓ α ρ (τ + 1) s - Δ_env ℓ η D_CE R B_ℓ α ρ τ s := by
        intro s
        by_cases hs : s = ℓ
        · subst hs
          have hprod : ∏ r ∈ Finset.univ.erase s, W_norm τ r ≤
              (1 + α) ^ L * P0_excl s ρ := by
            calc ∏ r ∈ Finset.univ.erase s, W_norm τ r
                ≤ ∏ r ∈ Finset.univ.erase s, ((1 + α) * ρ r) :=
                  prod_le_prod_of_nonneg _ (fun r _ => hW_nonneg τ r) fun r hr => by
                    have hr_ne : r ≠ s := (Finset.mem_erase.mp hr).1
                    simpa [Λ_max, hr_ne] using hW_max r
              _ = (1 + α) ^ (Finset.univ.erase s).card * ∏ r ∈ Finset.univ.erase s, ρ r := by
                  rw [Finset.prod_mul_distrib, Finset.prod_const]
              _ = (1 + α) ^ L * P0_excl s ρ := by
                  rw [Finset.card_erase_of_mem (Finset.mem_univ s), Finset.card_univ,
                    Fintype.card_fin]
                  rfl
          have hdiff : Δ_env s η D_CE R B_ℓ α ρ (τ + 1) s - Δ_env s η D_CE R B_ℓ α ρ τ s =
              η * (D_CE * R * ((1 + α) ^ L * P0_excl s ρ)) := by
            unfold Δ_env; simp only [↓reduceIte]; push_cast; ring
          rw [hdiff]
          exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hprod (by positivity)) hη.le
        · have hℓ_mem : ℓ ∈ Finset.univ.erase s := Finset.mem_erase.mpr ⟨Ne.symm hs, Finset.mem_univ ℓ⟩
          have hs_mem : s ∈ Finset.univ.erase ℓ := Finset.mem_erase.mpr ⟨hs, Finset.mem_univ s⟩
          have herase_comm : (Finset.univ.erase s).erase ℓ = (Finset.univ.erase ℓ).erase s :=
            Finset.erase_right_comm
          have hcard2 : ((Finset.univ.erase s).erase ℓ).card = L - 1 := by
            rw [Finset.card_erase_of_mem hℓ_mem, Finset.card_erase_of_mem (Finset.mem_univ s),
              Finset.card_univ, Fintype.card_fin]
            omega
          have hP0_div : ∏ r ∈ (Finset.univ.erase s).erase ℓ, ρ r = P0_excl ℓ ρ / ρ s := by
            rw [herase_comm]
            have hmul_eq := Finset.mul_prod_erase (Finset.univ.erase ℓ) ρ hs_mem
            have hρs_ne : ρ s ≠ 0 := (hρ s).ne'
            dsimp [P0_excl]
            rw [← hmul_eq, mul_div_cancel_left₀ _ hρs_ne]
          have hprod : ∏ r ∈ Finset.univ.erase s, W_norm τ r ≤
              B_ℓ * (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s) := by
            rw [← Finset.mul_prod_erase (Finset.univ.erase s) (W_norm τ) hℓ_mem]
            have hℓ_le : W_norm τ ℓ ≤ B_ℓ := by simpa [Λ_max] using hW_max ℓ
            have hrest : ∏ r ∈ (Finset.univ.erase s).erase ℓ, W_norm τ r ≤
                (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s) := by
              calc ∏ r ∈ (Finset.univ.erase s).erase ℓ, W_norm τ r
                  ≤ ∏ r ∈ (Finset.univ.erase s).erase ℓ, ((1 + α) * ρ r) :=
                    prod_le_prod_of_nonneg _ (fun r _ => hW_nonneg τ r) fun r hr => by
                      have hr_ne : r ≠ ℓ := (Finset.mem_erase.mp hr).1
                      simpa [Λ_max, hr_ne] using hW_max r
                _ = (1 + α) ^ ((Finset.univ.erase s).erase ℓ).card *
                      ∏ r ∈ (Finset.univ.erase s).erase ℓ, ρ r := by
                    rw [Finset.prod_mul_distrib, Finset.prod_const]
                _ = (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s) := by
                    rw [hcard2, hP0_div]
            have hrest_nn : 0 ≤ ∏ r ∈ (Finset.univ.erase s).erase ℓ, W_norm τ r :=
              Finset.prod_nonneg fun r _ => hW_nonneg τ r
            calc W_norm τ ℓ * ∏ r ∈ (Finset.univ.erase s).erase ℓ, W_norm τ r
                ≤ B_ℓ * ((1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s)) :=
                  mul_le_mul hℓ_le hrest hrest_nn hB_pos.le
              _ = B_ℓ * (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s) := by ring
          have hdiff : Δ_env ℓ η D_CE R B_ℓ α ρ (τ + 1) s - Δ_env ℓ η D_CE R B_ℓ α ρ τ s =
              η * (D_CE * R * (B_ℓ * (1 + α) ^ (L - 1) * (P0_excl ℓ ρ / ρ s))) := by
            unfold Δ_env; simp only [hs, ↓reduceIte]; push_cast; ring
          rw [hdiff]
          exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hprod (by positivity)) hη.le
      refine ⟨fun s => ?_, fun s => ?_⟩
      · have hst := (hstep τ s).2
        have hgb := hg_bound s
        linarith [ihΔ s]
      · have hst := (hstep τ s).1
        have hgb := hg_bound s
        have hW := ihW s
        unfold Λ_env at hW ⊢
        linarith
  obtain ⟨hΔ, hW⟩ := hmain t ht
  have hmax := hΛ_le_max t ht
  refine ⟨hΔ, hW, hmax, ?_, ?_⟩
  · simpa [Λ_max] using le_trans (hW ℓ) (hmax ℓ)
  · intro s hs
    simpa [Λ_max, hs] using le_trans (hW s) (hmax s)

/-- Auxiliary lemma: for any subset `S ⊆ univ.erase ℓ`, the product of `W_norm t s` over `S`
is bounded by the product of `Λ_env` and by `(1 + 1/L)^|S| * ∏ ρ ≤ exp 1 * ∏ ρ`. -/
lemma prod_subset_erase_le_exp {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1))
    {η D_CE R B_ℓ : ℝ} (hη : 0 < η) (hD : 0 < D_CE) (hR : 0 < R)
    (ρ : Fin (L + 1) → ℝ) (hρ : ∀ s, 0 < ρ s) (hB : ρ ℓ < B_ℓ)
    (W_norm Δ_norm : ℕ → Fin (L + 1) → ℝ)
    (hW_nonneg : ∀ τ s, 0 ≤ W_norm τ s)
    (h0 : ∀ s, W_norm 0 s ≤ ρ s ∧ Δ_norm 0 s = 0)
    (hstep : ∀ τ s,
      let g_bound := D_CE * R * ∏ r ∈ Finset.univ.erase s, W_norm τ r
      W_norm (τ + 1) s ≤ W_norm τ s + η * g_bound ∧
      Δ_norm (τ + 1) s ≤ Δ_norm τ s + η * g_bound)
    (t : ℕ) (ht : η * (t : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ ((L : ℝ)⁻¹) ρ)
    (S : Finset (Fin (L + 1))) (hS : ℓ ∉ S) :
    (∏ s ∈ S, W_norm t s ≤ ∏ s ∈ S, Λ_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t s) ∧
    (∏ s ∈ S, Λ_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t s ≤
      (1 + (L : ℝ)⁻¹) ^ S.card * ∏ s ∈ S, ρ s) ∧
    ((1 + (L : ℝ)⁻¹) ^ S.card * ∏ s ∈ S, ρ s ≤ Real.exp 1 * ∏ s ∈ S, ρ s) := by
  have hα : (0 : ℝ) < (L : ℝ)⁻¹ := inv_pos.mpr (Nat.cast_pos.mpr (by omega))
  have hboot := anisotropic_multilayer_spectral_bootstrap hL ℓ hη hD hR hα ρ hρ hB
    W_norm Δ_norm hW_nonneg h0 hstep t ht
  obtain ⟨_, hW, hΛmax, _, _⟩ := hboot
  have hΛ_nn : ∀ s, 0 ≤ Λ_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t s := fun s =>
    le_trans (hW_nonneg t s) (hW s)
  have h1 : ∏ s ∈ S, W_norm t s ≤ ∏ s ∈ S, Λ_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t s :=
    prod_le_prod_of_nonneg S (fun s _ => hW_nonneg t s) (fun s _ => hW s)
  have h2 : ∏ s ∈ S, Λ_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t s ≤
      (1 + (L : ℝ)⁻¹) ^ S.card * ∏ s ∈ S, ρ s := by
    calc ∏ s ∈ S, Λ_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t s
        ≤ ∏ s ∈ S, ((1 + (L : ℝ)⁻¹) * ρ s) :=
          prod_le_prod_of_nonneg S (fun s _ => hΛ_nn s) fun s hs => by
            have hne : s ≠ ℓ := fun h => hS (h ▸ hs)
            simpa [Λ_max, hne] using hΛmax s
      _ = (1 + (L : ℝ)⁻¹) ^ S.card * ∏ s ∈ S, ρ s := by
          rw [Finset.prod_mul_distrib, Finset.prod_const]
  have hcard : S.card ≤ L := by
    have hsub : S ⊆ Finset.univ.erase ℓ := fun s hs =>
      Finset.mem_erase.mpr ⟨fun h => hS (h ▸ hs), Finset.mem_univ s⟩
    calc S.card ≤ (Finset.univ.erase ℓ).card := Finset.card_le_card hsub
      _ = L := by
          rw [Finset.card_erase_of_mem (Finset.mem_univ ℓ), Finset.card_univ, Fintype.card_fin]
          simp
  have h3 : (1 + (L : ℝ)⁻¹) ^ S.card * ∏ s ∈ S, ρ s ≤ Real.exp 1 * ∏ s ∈ S, ρ s :=
    mul_le_mul_of_nonneg_right (depth_independent_amplification_pow_le_exp hL hcard)
      (Finset.prod_nonneg fun s _ => (hρ s).le)
  exact ⟨h1, h2, h3⟩

/-- Theorem 1.3(2)–(3): Canonical `α = 1/L` bootstrap with depth-independent `exp 1`
upstream and downstream spectral product bounds, plus the explicit lower bound on
`T_spec(B_ℓ, 1/L)`. -/
theorem theorem_1_3_anisotropic_bootstrap_canonical {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1))
    {η D_CE R B_ℓ : ℝ} (hη : 0 < η) (hD : 0 < D_CE) (hR : 0 < R)
    (ρ : Fin (L + 1) → ℝ) (hρ : ∀ s, 0 < ρ s) (hB : ρ ℓ < B_ℓ)
    (W_norm Δ_norm : ℕ → Fin (L + 1) → ℝ)
    (hW_nonneg : ∀ τ s, 0 ≤ W_norm τ s)
    (h0 : ∀ s, W_norm 0 s ≤ ρ s ∧ Δ_norm 0 s = 0)
    (hstep : ∀ τ s,
      let g_bound := D_CE * R * ∏ r ∈ Finset.univ.erase s, W_norm τ r
      W_norm (τ + 1) s ≤ W_norm τ s + η * g_bound ∧
      Δ_norm (τ + 1) s ≤ Δ_norm τ s + η * g_bound)
    (t : ℕ) (ht : η * (t : ℝ) ≤ T_spec hL ℓ D_CE R B_ℓ ((L : ℝ)⁻¹) ρ) :
    let S_up := Finset.univ.filter (fun s : Fin (L + 1) => s.val < ℓ.val)
    let S_down := Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val + 1 < s.val)
    let S_down_tilde := Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val < s.val)
    (∏ s ∈ S_up, W_norm t s ≤ Λ_up_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t ∧
      Λ_up_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t ≤ Real.exp 1 * ∏ s ∈ S_up, ρ s) ∧
    (∏ s ∈ S_down, W_norm t s ≤ Λ_down_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t ∧
      Λ_down_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t ≤ Real.exp 1 * ∏ s ∈ S_down, ρ s) ∧
    (∏ s ∈ S_down_tilde, W_norm t s ≤ Λ_down_tilde_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t ∧
      Λ_down_tilde_env ℓ η D_CE R B_ℓ ((L : ℝ)⁻¹) ρ t ≤
        Real.exp 1 * ∏ s ∈ S_down_tilde, ρ s) := by
  have hup_nmem : ℓ ∉ Finset.univ.filter (fun s : Fin (L + 1) => s.val < ℓ.val) := by
    simp
  have hdown_nmem : ℓ ∉ Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val + 1 < s.val) := by
    simp
  have hdt_nmem : ℓ ∉ Finset.univ.filter (fun s : Fin (L + 1) => ℓ.val < s.val) := by
    simp
  have hup := prod_subset_erase_le_exp hL ℓ hη hD hR ρ hρ hB W_norm Δ_norm hW_nonneg h0 hstep
    t ht _ hup_nmem
  have hdown := prod_subset_erase_le_exp hL ℓ hη hD hR ρ hρ hB W_norm Δ_norm hW_nonneg h0 hstep
    t ht _ hdown_nmem
  have hdt := prod_subset_erase_le_exp hL ℓ hη hD hR ρ hρ hB W_norm Δ_norm hW_nonneg h0 hstep
    t ht _ hdt_nmem
  exact ⟨⟨hup.1, le_trans hup.2.1 hup.2.2⟩,
         ⟨hdown.1, le_trans hdown.2.1 hdown.2.2⟩,
         ⟨hdt.1, le_trans hdt.2.1 hdt.2.2⟩⟩

/-- Explicit lower bound on the canonical spectral horizon `T_spec(B_ℓ, 1/L)` (Theorem 1.3(3)). -/
lemma T_spec_canonical_lower_bound {L : ℕ} (hL : 1 ≤ L) (ℓ : Fin (L + 1))
    {D_CE R B_ℓ ρmin : ℝ} (hD : 0 < D_CE) (hR : 0 < R)
    (ρ : Fin (L + 1) → ℝ) (hρ : ∀ s, 0 < ρ s) (hB : ρ ℓ < B_ℓ)
    (hρmin_pos : 0 < ρmin) (hρmin : ∀ s, s ≠ ℓ → ρmin ≤ ρ s) :
    (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ * min (B_ℓ - ρ ℓ) (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) ≤
      T_spec hL ℓ D_CE R B_ℓ ((L : ℝ)⁻¹) ρ := by
  have hL_pos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr (by omega)
  have hP0 : 0 < P0_excl ℓ ρ := P0_excl_pos ℓ hρ
  have hB_pos : 0 < B_ℓ := lt_trans (hρ ℓ) hB
  have hampL : (1 + (L : ℝ)⁻¹) ^ L ≤ Real.exp 1 := depth_independent_amplification_le_exp hL
  have hampL1 : (1 + (L : ℝ)⁻¹) ^ (L - 1) ≤ Real.exp 1 :=
    depth_independent_amplification_pow_le_exp hL (Nat.sub_le L 1)
  have h1L_pos : 0 < 1 + (L : ℝ)⁻¹ := by positivity
  have hinv_nn : 0 ≤ (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ := by positivity
  unfold T_spec
  rw [le_min_iff]
  refine ⟨?_, ?_⟩
  · have h1 : (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ *
        min (B_ℓ - ρ ℓ) (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) ≤
        (B_ℓ - ρ ℓ) / (Real.exp 1 * D_CE * R * P0_excl ℓ ρ) := by
      rw [div_eq_inv_mul (B_ℓ - ρ ℓ)]
      exact mul_le_mul_of_nonneg_left (min_le_left _ _) hinv_nn
    have h2 : (B_ℓ - ρ ℓ) / (Real.exp 1 * D_CE * R * P0_excl ℓ ρ) ≤
        (B_ℓ - ρ ℓ) / ((1 + (L : ℝ)⁻¹) ^ L * D_CE * R * P0_excl ℓ ρ) := by
      refine div_le_div_of_nonneg_left (by linarith) (by positivity) ?_
      have hfac : 0 ≤ D_CE * R * P0_excl ℓ ρ := by positivity
      calc (1 + (L : ℝ)⁻¹) ^ L * D_CE * R * P0_excl ℓ ρ
          = (1 + (L : ℝ)⁻¹) ^ L * (D_CE * R * P0_excl ℓ ρ) := by ring
        _ ≤ Real.exp 1 * (D_CE * R * P0_excl ℓ ρ) := mul_le_mul_of_nonneg_right hampL hfac
        _ = Real.exp 1 * D_CE * R * P0_excl ℓ ρ := by ring
    exact le_trans h1 h2
  · rw [Finset.le_inf'_iff]
    intro s hs
    have hs_ne : s ≠ ℓ := (Finset.mem_erase.mp hs).1
    have hsq : ρmin ^ 2 ≤ ρ s ^ 2 := pow_le_pow_left₀ hρmin_pos.le (hρmin s hs_ne) 2
    have h1 : (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ *
        min (B_ℓ - ρ ℓ) (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) ≤
        (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ * (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) :=
      mul_le_mul_of_nonneg_left (min_le_right _ _)
        (inv_nonneg.mpr (by positivity))
    have h2 : (Real.exp 1 * D_CE * R * P0_excl ℓ ρ)⁻¹ * (ρmin ^ 2 / ((L : ℝ) * B_ℓ)) =
        ((L : ℝ)⁻¹ * ρmin ^ 2) / (Real.exp 1 * D_CE * R * B_ℓ * P0_excl ℓ ρ) := by
      field_simp [hL_pos.ne', hD.ne', hR.ne', hB_pos.ne', hP0.ne', (Real.exp_pos 1).ne']
    have h3 : ((L : ℝ)⁻¹ * ρmin ^ 2) / (Real.exp 1 * D_CE * R * B_ℓ * P0_excl ℓ ρ) ≤
        ((L : ℝ)⁻¹ * ρ s ^ 2) / ((1 + (L : ℝ)⁻¹) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ) := by
      calc ((L : ℝ)⁻¹ * ρmin ^ 2) / (Real.exp 1 * D_CE * R * B_ℓ * P0_excl ℓ ρ)
          ≤ ((L : ℝ)⁻¹ * ρ s ^ 2) / (Real.exp 1 * D_CE * R * B_ℓ * P0_excl ℓ ρ) :=
            div_le_div_of_nonneg_right
              (mul_le_mul_of_nonneg_left hsq (inv_nonneg.mpr hL_pos.le)) (by positivity)
        _ ≤ ((L : ℝ)⁻¹ * ρ s ^ 2) /
              ((1 + (L : ℝ)⁻¹) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ) := by
            refine div_le_div_of_nonneg_left (by positivity) (by positivity) ?_
            have hfac : 0 ≤ D_CE * R * B_ℓ * P0_excl ℓ ρ := by positivity
            calc (1 + (L : ℝ)⁻¹) ^ (L - 1) * D_CE * R * B_ℓ * P0_excl ℓ ρ
                = (1 + (L : ℝ)⁻¹) ^ (L - 1) * (D_CE * R * B_ℓ * P0_excl ℓ ρ) := by ring
              _ ≤ Real.exp 1 * (D_CE * R * B_ℓ * P0_excl ℓ ρ) :=
                  mul_le_mul_of_nonneg_right hampL1 hfac
              _ = Real.exp 1 * D_CE * R * B_ℓ * P0_excl ℓ ρ := by ring
    linarith

end
end
end Paper.Ch5Bridge5A
