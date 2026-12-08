module

public import Paper.Shared
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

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
