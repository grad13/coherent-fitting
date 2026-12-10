module

public import Paper.Math.Splitting.MinibatchDoubleSuppression
import Mathlib.Tactic

/-!
# Chapter 5 — Near-Zero Softmax Lipschitz Bound & Small-Scale Coherent Signal
-/

namespace Paper.Ch5

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Near-Zero Multiclass Softmax `1/2`-Lipschitz Bound (`softmax_near_zero_lipschitz_bound`)**:
For `0 < C` and any logit vector `z : Fin C → ℝ` with softmax probabilities
`p c = exp (z c) / ∑ k, exp (z k)`:
1. `|∑ c, u c * (p c - 1 / C)| ≤ (1 / 2) * √(∑ c, (u c)²) * √(∑ c, (z c)²)` for all `u : Fin C → ℝ`;
2. `∑ c, (p c - 1 / C)² ≤ (1 / 4) * ∑ c, (z c)²` and
   `√(∑ c, (p c - 1 / C)²) ≤ (1 / 2) * √(∑ c, (z c)²)`;
3. Whenever `∀ c, |z c| ≤ B_z` (`0 ≤ B_z`), every class probability satisfies
   `|p c - 1 / C| ≤ (1 / 2) * √C * B_z`. -/
theorem softmax_near_zero_lipschitz_bound
    {C : ℕ} (hC : 0 < C) (z : Fin C → ℝ) :
    let p : Fin C → ℝ := fun c => Real.exp (z c) / ∑ k : Fin C, Real.exp (z k)
    (∀ u : Fin C → ℝ,
      |∑ c : Fin C, u c * (p c - 1 / (C : ℝ))| ≤
        (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
          Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ∧
    (∑ c : Fin C, (p c - 1 / (C : ℝ)) ^ 2 ≤ (1 / 4 : ℝ) * ∑ c : Fin C, (z c) ^ 2) ∧
    (Real.sqrt (∑ c : Fin C, (p c - 1 / (C : ℝ)) ^ 2) ≤
      (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ∧
    (∀ {B_z : ℝ}, 0 ≤ B_z → (∀ c : Fin C, |z c| ≤ B_z) →
      ∀ c : Fin C, |p c - 1 / (C : ℝ)| ≤ (1 / 2 : ℝ) * Real.sqrt (C : ℝ) * B_z) := by
  intro p
  let c0 : Fin C := ⟨0, hC⟩
  have hZ_pos : ∀ t : ℝ, 0 < ∑ k : Fin C, Real.exp (t * z k) := fun t => by
    have hle := Finset.single_le_sum (f := fun k : Fin C => Real.exp (t * z k))
      (fun k _ => (Real.exp_pos _).le) (Finset.mem_univ c0)
    exact lt_of_lt_of_le (Real.exp_pos _) hle
  -- Directional Mean-Value bound along t ∈ [0, 1]
  have hdir : ∀ u : Fin C → ℝ,
      |∑ c : Fin C, u c * (p c - 1 / (C : ℝ))| ≤
        (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
          Real.sqrt (∑ c : Fin C, (z c) ^ 2) := by
    intro u
    let Z_fn : ℝ → ℝ := fun t => ∑ k : Fin C, Real.exp (t * z k)
    let p_t : ℝ → Fin C → ℝ := fun t c => Real.exp (t * z c) / Z_fn t
    let f : ℝ → ℝ := fun t => ∑ c : Fin C, u c * p_t t c
    let f' : ℝ → ℝ := fun t =>
      ∑ c : Fin C, u c * (p_t t c * (z c - ∑ k : Fin C, p_t t k * z k))
    have hf_deriv : ∀ t ∈ (Set.univ : Set ℝ), HasDerivWithinAt f (f' t) Set.univ t := by
      intro t _
      have hZt_pos : 0 < Z_fn t := hZ_pos t
      have hexp_d : ∀ k : Fin C,
          HasDerivAt (fun τ : ℝ => Real.exp (τ * z k)) (Real.exp (t * z k) * z k) t := by
        intro k
        have hlin : HasDerivAt (fun τ : ℝ => τ * z k) (1 * z k) t :=
          (hasDerivAt_id t).mul_const (z k)
        simpa [one_mul] using hlin.exp
      have hZ_d : HasDerivAt Z_fn (∑ k : Fin C, Real.exp (t * z k) * z k) t := by
        have hZ_eq : Z_fn = ∑ k : Fin C, fun τ : ℝ => Real.exp (τ * z k) := by
          funext τ; simp [Z_fn, Finset.sum_apply]
        rw [hZ_eq]
        exact HasDerivAt.sum fun k _ => hexp_d k
      have hp_d : ∀ c : Fin C,
          HasDerivAt (fun τ : ℝ => p_t τ c)
            (p_t t c * (z c - ∑ k : Fin C, p_t t k * z k)) t := by
        intro c
        have hdiv := HasDerivAt.div (hexp_d c) hZ_d hZt_pos.ne'
        convert hdiv using 1
        dsimp [p_t]
        have hsum_div :
            (∑ k : Fin C, (Real.exp (t * z k) / Z_fn t) * z k) =
              (∑ k : Fin C, Real.exp (t * z k) * z k) / Z_fn t := by
          rw [Finset.sum_div]
          exact Finset.sum_congr rfl fun k _ => div_mul_eq_mul_div _ _ _
        rw [hsum_div]
        field_simp [hZt_pos.ne']
      have hf_d : HasDerivAt f (f' t) t := by
        have hf_eq : f = ∑ c : Fin C, fun τ : ℝ => u c * p_t τ c := by
          funext τ; simp [f, Finset.sum_apply]
        rw [hf_eq]
        exact HasDerivAt.sum fun c _ => (hp_d c).const_mul (u c)
      exact hf_d.hasDerivWithinAt
    have hf'_bound : ∀ t ∈ (Set.univ : Set ℝ),
        ‖f' t‖ ≤ (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
          Real.sqrt (∑ c : Fin C, (z c) ^ 2) := by
      intro t _
      have hZt_pos : 0 < Z_fn t := hZ_pos t
      have hpt_nn : ∀ c : Fin C, 0 ≤ p_t t c :=
        fun c => div_nonneg (Real.exp_pos _).le hZt_pos.le
      have hpt_sum : ∑ c : Fin C, p_t t c = 1 := by
        dsimp [p_t]
        rw [← Finset.sum_div]
        exact div_self hZt_pos.ne'
      have hjac := softmax_jacobian_vec_norm_sq_le_quarter (p_t t) z hpt_nn hpt_sum
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin C))
        u (fun c => p_t t c * (z c - ∑ k : Fin C, p_t t k * z k))
      have hsq_le :
          (f' t) ^ 2 ≤
            ((1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
              Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ^ 2 := by
        have hu_nn : 0 ≤ ∑ c : Fin C, (u c) ^ 2 := Finset.sum_nonneg fun c _ => sq_nonneg _
        have hz_nn : 0 ≤ ∑ c : Fin C, (z c) ^ 2 := Finset.sum_nonneg fun c _ => sq_nonneg _
        have hrhs :
            ((1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
              Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ^ 2 =
              (∑ c : Fin C, (u c) ^ 2) * ((1 / 4 : ℝ) * ∑ c : Fin C, (z c) ^ 2) := by
          rw [mul_pow, mul_pow, Real.sq_sqrt hu_nn, Real.sq_sqrt hz_nn]
          ring
        rw [hrhs]
        exact hcs.trans (mul_le_mul_of_nonneg_left hjac hu_nn)
      rw [Real.norm_eq_abs]
      have habs_sq : |f' t| ^ 2 ≤
          ((1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
            Real.sqrt (∑ c : Fin C, (z c) ^ 2)) ^ 2 := by
        simpa [sq_abs] using hsq_le
      have hrhs_nn : 0 ≤ (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (u c) ^ 2) *
          Real.sqrt (∑ c : Fin C, (z c) ^ 2) := by positivity
      nlinarith [abs_nonneg (f' t)]
    have hmvt := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      hf_deriv hf'_bound convex_univ (Set.mem_univ (0 : ℝ)) (Set.mem_univ (1 : ℝ))
    have hf1_sub_f0 : f 1 - f 0 = ∑ c : Fin C, u c * (p c - 1 / (C : ℝ)) := by
      dsimp [f, p_t, Z_fn, p]
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun c _ => ?_
      simp only [one_mul, zero_mul, Real.exp_zero, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, nsmul_eq_mul, mul_one]
      ring
    rw [hf1_sub_f0, Real.norm_eq_abs, sub_zero, Real.norm_eq_abs, abs_one, mul_one] at hmvt
    exact hmvt
  -- L² bound by testing u c := p c - 1 / C
  set D : ℝ := ∑ c : Fin C, (p c - 1 / (C : ℝ)) ^ 2
  have hD_nn : 0 ≤ D := Finset.sum_nonneg fun c _ => sq_nonneg _
  have hself := hdir (fun c => p c - 1 / (C : ℝ))
  have hself_eq :
      ∑ c : Fin C, (p c - 1 / (C : ℝ)) * (p c - 1 / (C : ℝ)) = D := by
    dsimp [D]
    exact Finset.sum_congr rfl fun c _ => (sq _).symm
  rw [hself_eq, abs_of_nonneg hD_nn] at hself
  have hsqrt_le : Real.sqrt D ≤ (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (z c) ^ 2) := by
    rcases eq_or_lt_of_le (Real.sqrt_nonneg D) with h0 | hpos
    · rw [← h0]; positivity
    · have hD_sq : D = Real.sqrt D * Real.sqrt D := (Real.mul_self_sqrt hD_nn).symm
      rw [hD_sq] at hself
      nlinarith
  have hsq_le : D ≤ (1 / 4 : ℝ) * ∑ c : Fin C, (z c) ^ 2 := by
    have hz_nn : 0 ≤ ∑ c : Fin C, (z c) ^ 2 := Finset.sum_nonneg fun c _ => sq_nonneg _
    have hp2 := pow_le_pow_left₀ (Real.sqrt_nonneg D) hsqrt_le 2
    rw [Real.sq_sqrt hD_nn, mul_pow, Real.sq_sqrt hz_nn] at hp2
    linarith
  refine ⟨hdir, hsq_le, hsqrt_le, ?_⟩
  intro B_z hBz_nn hz_bd c
  have hpc_sq : (p c - 1 / (C : ℝ)) ^ 2 ≤ D :=
    Finset.single_le_sum (f := fun k : Fin C => (p k - 1 / (C : ℝ)) ^ 2)
      (fun k _ => sq_nonneg _) (Finset.mem_univ c)
  have hz_sum : ∑ k : Fin C, (z k) ^ 2 ≤ (C : ℝ) * B_z ^ 2 := by
    calc ∑ k : Fin C, (z k) ^ 2
        ≤ ∑ _k : Fin C, B_z ^ 2 := Finset.sum_le_sum fun k _ => by
            have := pow_le_pow_left₀ (abs_nonneg (z k)) (hz_bd k) 2
            simpa [sq_abs] using this
      _ = (C : ℝ) * B_z ^ 2 := by
          simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  have hsqrt_z : Real.sqrt (∑ k : Fin C, (z k) ^ 2) ≤ Real.sqrt (C : ℝ) * B_z := by
    calc Real.sqrt (∑ k : Fin C, (z k) ^ 2)
        ≤ Real.sqrt ((C : ℝ) * B_z ^ 2) := Real.sqrt_le_sqrt hz_sum
      _ = Real.sqrt (C : ℝ) * Real.sqrt (B_z ^ 2) := Real.sqrt_mul (Nat.cast_nonneg C) _
      _ = Real.sqrt (C : ℝ) * B_z := by rw [Real.sqrt_sq hBz_nn]
  calc |p c - 1 / (C : ℝ)|
      = Real.sqrt ((p c - 1 / (C : ℝ)) ^ 2) := (Real.sqrt_sq_eq_abs _).symm
    _ ≤ Real.sqrt D := Real.sqrt_le_sqrt hpc_sq
    _ ≤ (1 / 2 : ℝ) * Real.sqrt (∑ k : Fin C, (z k) ^ 2) := hsqrt_le
    _ ≤ (1 / 2 : ℝ) * (Real.sqrt (C : ℝ) * B_z) :=
        mul_le_mul_of_nonneg_left hsqrt_z (by norm_num)
    _ = (1 / 2 : ℝ) * Real.sqrt (C : ℝ) * B_z := by ring

/-- **First-Principles Small-Scale Case-3 `b_small` Bound from Layer Operator Norms
(`small_scale_coherent_signal_bound_from_softmax_lipschitz`)**:
Discharges the external `hb_small` hypothesis of
`bridge5_theorem_AL_alignment_and_case3_converse` and `theorem_5_5_tubular_e2e_coherent_fitting`
directly from `softmax_near_zero_lipschitz_bound` and the layer operator norms `ρ_V`, `ρ : Fin L → ℝ`,
and input radius `R`. -/
theorem small_scale_coherent_signal_bound_from_softmax_lipschitz
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {C n L : ℕ} (hC : 0 < C) (l : Fin L)
    (μ : Fin n → ℝ) (z v_eff : Fin n → Fin C → ℝ)
    (σ'_val : Fin n → ℝ) (h_feat : Fin n → E)
    {ρ_V R : ℝ} (ρ : Fin L → ℝ)
    (hρV_nn : 0 ≤ ρ_V) (hR_nn : 0 ≤ R) (hρ_nn : ∀ s : Fin L, 0 ≤ ρ s)
    (hμ_nn : ∀ i : Fin n, 0 ≤ μ i) (hμ_sum : ∑ i : Fin n, μ i = 1)
    (hz_norm : ∀ i : Fin n,
      Real.sqrt (∑ c : Fin C, (z i c) ^ 2) ≤ ρ_V * (∏ s : Fin L, ρ s) * R)
    (hv_norm : ∀ i : Fin n,
      Real.sqrt (∑ c : Fin C, (v_eff i c) ^ 2) ≤
        ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s)
    (hσ'_bd : ∀ i : Fin n, |σ'_val i| ≤ 1)
    (hh_norm : ∀ i : Fin n,
      ‖h_feat i‖ ≤ (∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R) :
    let p : Fin n → Fin C → ℝ :=
      fun i c => Real.exp (z i c) / ∑ k : Fin C, Real.exp (z i k)
    let b_small : E :=
      - ∑ i : Fin n, μ i •
          ((1 / (C : ℝ)) • ∑ y : Fin C,
            layerIncomingGrad (ceDeltaVec (p i) y) (v_eff i) (σ'_val i) (h_feat i))
    (‖b_small‖ ≤ ∑ i : Fin n, μ i *
      (((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
        (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
        ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R))) ∧
    (‖b_small‖ ≤ (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l *
      (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2) := by
  intro p b_small
  have hC_ne : (C : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hC.ne'
  have havg_sample : ∀ i : Fin n,
      (1 / (C : ℝ)) • ∑ y : Fin C,
          layerIncomingGrad (ceDeltaVec (p i) y) (v_eff i) (σ'_val i) (h_feat i) =
        ((∑ c : Fin C, (p i c - 1 / (C : ℝ)) * v_eff i c) * σ'_val i) • h_feat i := by
    intro i
    unfold layerIncomingGrad
    rw [← Finset.sum_smul, smul_smul, ← Finset.sum_mul]
    congr 1
    have hsum_y :
        (1 / (C : ℝ)) * (∑ y : Fin C, ∑ c : Fin C, ceDeltaVec (p i) y c * v_eff i c) =
          ∑ c : Fin C, (p i c - 1 / (C : ℝ)) * v_eff i c := by
      rw [Finset.sum_comm, Finset.mul_sum]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [← Finset.sum_mul]
      have hy : (1 / (C : ℝ)) * (∑ y : Fin C, ceDeltaVec (p i) y c) = p i c - 1 / (C : ℝ) := by
        unfold ceDeltaVec
        rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, Finset.sum_ite_eq Finset.univ c (fun _ => (1 : ℝ))]
        simp only [Finset.mem_univ, ↓reduceIte]
        field_simp [hC_ne]
      rw [← mul_assoc, hy]
    rw [← mul_assoc, hsum_y]
  have hb_small_ineq :
      ‖b_small‖ ≤ ∑ i : Fin n, μ i *
        (((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
          (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
          ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R)) := by
    dsimp [b_small]
    rw [norm_neg]
    refine (norm_sum_le _ _).trans ?_
    refine Finset.sum_le_sum fun i _ => ?_
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (hμ_nn i), havg_sample i,
      norm_smul, Real.norm_eq_abs, abs_mul]
    apply mul_le_mul_of_nonneg_left _ (hμ_nn i)
    have hdir := (softmax_near_zero_lipschitz_bound hC (z i)).1 (v_eff i)
    have hcomm_sum :
        ∑ c : Fin C, (p i c - 1 / (C : ℝ)) * v_eff i c =
          ∑ c : Fin C, v_eff i c * (p i c - 1 / (C : ℝ)) :=
      Finset.sum_congr rfl fun c _ => mul_comm _ _
    rw [hcomm_sum]
    have hfac1 :
        |∑ c : Fin C, v_eff i c * (p i c - 1 / (C : ℝ))| ≤
          ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
            (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) := by
      have hm1 :
          (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (v_eff i c) ^ 2) *
              Real.sqrt (∑ c : Fin C, (z i c) ^ 2) ≤
            (1 / 2 : ℝ) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
              (ρ_V * (∏ s : Fin L, ρ s) * R) := by
        have hv_i := hv_norm i
        have hz_i := hz_norm i
        have h1 := mul_le_mul hv_i hz_i (Real.sqrt_nonneg _)
          (mul_nonneg hρV_nn (Finset.prod_nonneg fun s _ => hρ_nn s))
        nlinarith
      calc |∑ c : Fin C, v_eff i c * (p i c - 1 / (C : ℝ))|
          ≤ (1 / 2 : ℝ) * Real.sqrt (∑ c : Fin C, (v_eff i c) ^ 2) *
              Real.sqrt (∑ c : Fin C, (z i c) ^ 2) := hdir
        _ ≤ (1 / 2 : ℝ) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
              (ρ_V * (∏ s : Fin L, ρ s) * R) := hm1
        _ = ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) := by ring
    have hfac1_rhs_nn :
        0 ≤ ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
          (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) :=
      mul_nonneg
        (mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) hρV_nn)
          (Finset.prod_nonneg fun s _ => hρ_nn s)) hR_nn)
        (mul_nonneg hρV_nn (Finset.prod_nonneg fun s _ => hρ_nn s))
    have hfac12 :
        |∑ c : Fin C, v_eff i c * (p i c - 1 / (C : ℝ))| * |σ'_val i| ≤
          ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
            (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) := by
      calc |∑ c : Fin C, v_eff i c * (p i c - 1 / (C : ℝ))| * |σ'_val i|
          ≤ (((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s)) * 1 :=
            mul_le_mul hfac1 (hσ'_bd i) (abs_nonneg _) hfac1_rhs_nn
        _ = ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) := mul_one _
    exact mul_le_mul hfac12 (hh_norm i) (norm_nonneg _) hfac1_rhs_nn
  -- Collapse the upstream/downstream product factors
  have hdisj : Disjoint (Finset.univ.filter (fun s : Fin L => s.1 < l.1))
      (Finset.univ.filter (fun s : Fin L => l.1 < s.1)) := by
    rw [Finset.disjoint_filter]; intro s _ h1 h2; omega
  have hunion : Finset.univ.filter (fun s : Fin L => s.1 < l.1) ∪
      Finset.univ.filter (fun s : Fin L => l.1 < s.1) = Finset.univ.erase l := by
    ext s
    simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and,
      Finset.mem_erase, and_true]
    constructor
    · rintro (h | h) <;> exact fun heq => by subst heq; omega
    · intro hne
      have hne' : s.1 ≠ l.1 := fun h => hne (Fin.ext h)
      omega
  have hprod_split : (∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
      (∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) =
      ∏ s ∈ Finset.univ.erase l, ρ s := by
    rw [mul_comm, ← Finset.prod_union hdisj, hunion]
  have hprod_all : (∏ s : Fin L, ρ s) = ρ l * ∏ s ∈ Finset.univ.erase l, ρ s := by
    rw [← Finset.mul_prod_erase Finset.univ ρ (Finset.mem_univ l)]
  have hprod_sq : (∏ s ∈ Finset.univ.erase l, ρ s) * (∏ s ∈ Finset.univ.erase l, ρ s) =
      ∏ s ∈ Finset.univ.erase l, ρ s ^ 2 := by
    rw [← Finset.prod_mul_distrib]
    exact Finset.prod_congr rfl fun s _ => (sq (ρ s)).symm
  have hconst_eq :
      ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
        (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
        ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R) =
      (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l * (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2 := by
    calc ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
          (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
          ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R)
        = (1 / 2 : ℝ) * ρ_V ^ 2 * (∏ s : Fin L, ρ s) *
          ((∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
            (∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s)) * R ^ 2 := by ring
      _ = (1 / 2 : ℝ) * ρ_V ^ 2 * (ρ l * ∏ s ∈ Finset.univ.erase l, ρ s) *
          (∏ s ∈ Finset.univ.erase l, ρ s) * R ^ 2 := by rw [hprod_split, hprod_all]
      _ = (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l *
          ((∏ s ∈ Finset.univ.erase l, ρ s) * (∏ s ∈ Finset.univ.erase l, ρ s)) * R ^ 2 := by ring
      _ = (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l * (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2 := by
          rw [hprod_sq]
  have hb_closed :
      ‖b_small‖ ≤ (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l *
        (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2 := by
    calc ‖b_small‖
        ≤ ∑ i : Fin n, μ i *
            (((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
              ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R)) := hb_small_ineq
      _ = (∑ i : Fin n, μ i) *
            ((1 / 2 : ℝ) * ρ_V ^ 2 * ρ l * (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2) := by
            rw [hconst_eq, ← Finset.sum_mul]
      _ = (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l * (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2 := by
            rw [hμ_sum, one_mul]
  exact ⟨hb_small_ineq, hb_closed⟩

end
end
end Paper.Ch5
