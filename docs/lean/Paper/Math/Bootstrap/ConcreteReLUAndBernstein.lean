module

public import Paper.Math.Bootstrap.ConcreteReLUEuler
import Mathlib.Tactic

/-!
# Chapter 5 — Marginal Density Slab Flip & First-Principles Bernoulli Bernstein Tail
-/

namespace Paper.Math.Bootstrap

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Bounded 1D Marginal Density Implies `O(η / ‖w‖)` Slab Gate-Flip Bound
(`marginal_density_implies_slab_flip_bound`, Eradicates `hslab`)**:
From bounded 1D marginal slab mass `∀ (u : W) (r : ℝ), ‖u‖ = 1 → 0 ≤ r → slabMass u r ≤ 2 * M_dens * r`
and `‖Δw‖ ≤ G_w`, `‖x‖ ≤ R`, `0 < ‖w‖` (`0 ≤ M_dens`, `0 ≤ R`, `0 ≤ η`):
1. `‖(‖w‖⁻¹) • w‖ = 1`,
2. Any sample `x` (`‖x‖ ≤ R`) whose pre-activation flips sign across `w ↦ w - η • Δw`
   (`⟨w, x⟩ * ⟨w - η • Δw, x⟩ ≤ 0`) falls inside the unit-normal slab
   `|⟨(‖w‖⁻¹) • w, x⟩| ≤ η * ‖Δw‖ * R / ‖w‖`, and
3. `slabMass ((‖w‖⁻¹) • w) (η * ‖Δw‖ * R / ‖w‖) ≤ (2 * M_dens * G_w * R) * η / ‖w‖`. -/
theorem marginal_density_implies_slab_flip_bound
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (slabMass : W → ℝ → ℝ)
    {M_dens G_w R η : ℝ}
    (hM : 0 ≤ M_dens) (hR : 0 ≤ R) (hη : 0 ≤ η)
    (hdens : ∀ (u : W) (r : ℝ), ‖u‖ = 1 → 0 ≤ r → slabMass u r ≤ 2 * M_dens * r)
    (w Δw : W) (hw : 0 < ‖w‖) (hΔw : ‖Δw‖ ≤ G_w) :
    ‖(‖w‖⁻¹) • w‖ = 1 ∧
    (∀ x : W, ‖x‖ ≤ R → inner ℝ w x * inner ℝ (w - η • Δw) x ≤ 0 →
      |inner ℝ ((‖w‖⁻¹) • w) x| ≤ η * ‖Δw‖ * R / ‖w‖) ∧
    slabMass ((‖w‖⁻¹) • w) (η * ‖Δw‖ * R / ‖w‖) ≤ (2 * M_dens * G_w * R) * η / ‖w‖ := by
  have hunit : ‖(‖w‖⁻¹) • w‖ = 1 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hw.le),
      inv_mul_cancel₀ hw.ne']
  have hflip_in_slab : ∀ x : W, ‖x‖ ≤ R → inner ℝ w x * inner ℝ (w - η • Δw) x ≤ 0 →
      |inner ℝ ((‖w‖⁻¹) • w) x| ≤ η * ‖Δw‖ * R / ‖w‖ := by
    intro x hx hflip
    have hlin : inner ℝ (w - η • Δw) x = inner ℝ w x + (-η * inner ℝ Δw x) := by
      rw [inner_sub_left, inner_smul_left]
      simp
      ring
    rw [hlin] at hflip
    have hstep_abs : |-η * inner ℝ Δw x| ≤ η * ‖Δw‖ * R := by
      rw [abs_mul, abs_neg, abs_of_nonneg hη]
      calc
        η * |inner ℝ Δw x|
          ≤ η * (‖Δw‖ * ‖x‖) := mul_le_mul_of_nonneg_left (abs_real_inner_le_norm Δw x) hη
        _ ≤ η * (‖Δw‖ * R) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hx (norm_nonneg Δw)) hη
        _ = η * ‖Δw‖ * R := by ring
    have hlip0 : |inner ℝ w x - inner ℝ w x| ≤ (0 : ℝ) * 0 := by simp
    have hzw := witness_net_lipschitz_slab_inflation hlip0 hstep_abs hflip
    rw [mul_zero, add_zero] at hzw
    rw [inner_smul_left]
    simp only [conj_trivial]
    rw [abs_mul, abs_of_nonneg (inv_nonneg.mpr hw.le), inv_mul_eq_div]
    exact div_le_div_of_nonneg_right hzw hw.le
  have hr_nn : 0 ≤ η * ‖Δw‖ * R / ‖w‖ :=
    div_nonneg (mul_nonneg (mul_nonneg hη (norm_nonneg Δw)) hR) hw.le
  have hmass :
      slabMass ((‖w‖⁻¹) • w) (η * ‖Δw‖ * R / ‖w‖) ≤ (2 * M_dens * G_w * R) * η / ‖w‖ := by
    have h1 := hdens ((‖w‖⁻¹) • w) (η * ‖Δw‖ * R / ‖w‖) hunit hr_nn
    have hr_le : η * ‖Δw‖ * R / ‖w‖ ≤ η * G_w * R / ‖w‖ := by
      refine div_le_div_of_nonneg_right ?_ hw.le
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hΔw hη) hR
    have h2 : 2 * M_dens * (η * ‖Δw‖ * R / ‖w‖) ≤ 2 * M_dens * (η * G_w * R / ‖w‖) :=
      mul_le_mul_of_nonneg_left hr_le (by linarith)
    have h3 : 2 * M_dens * (η * G_w * R / ‖w‖) = (2 * M_dens * G_w * R) * η / ‖w‖ := by ring
    linarith
  exact ⟨hunit, hflip_in_slab, hmass⟩

/-- **Hypothesis-Discharged Dual-Gram `ε_dead = η^(1/3)` Small-Norm / Large-Norm Kink Tradeoff
(`marginal_density_dual_gram_eta_one_third_tradeoff`, Discharges `hslab` in
`dual_gram_eta_one_third_small_norm_tradeoff`)**:
Plugs `marginal_density_implies_slab_flip_bound` directly into
`dual_gram_eta_one_third_small_norm_tradeoff` for **any** `w : W` (including `w = 0`, since
`0 < η^(1/3) < ‖w‖` automatically implies `0 < ‖w‖` on the large-norm branch!). -/
theorem marginal_density_dual_gram_eta_one_third_tradeoff
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (slabMass : W → ℝ → ℝ)
    {η u_sq Δ_bal ρ_flip M_dens G_w R U_max_sq : ℝ}
    (hη : 0 < η)
    (hM : 0 ≤ M_dens) (hR : 0 ≤ R)
    (hdens : ∀ (u : W) (r : ℝ), ‖u‖ = 1 → 0 ≤ r → slabMass u r ≤ 2 * M_dens * r)
    (w Δw : W) (hΔw : ‖Δw‖ ≤ G_w)
    (hu_bal : u_sq ≤ ‖w‖ ^ 2 + Δ_bal) (hΔ_nn : 0 ≤ Δ_bal)
    (hρ_nn : 0 ≤ ρ_flip) (hρ_le1 : ρ_flip ≤ 1)
    (hρ_le_slab : 0 < ‖w‖ → ρ_flip ≤ slabMass ((‖w‖⁻¹) • w) (η * ‖Δw‖ * R / ‖w‖))
    (hu_max : u_sq ≤ U_max_sq) (hU_nn : 0 ≤ U_max_sq) :
    let ε_dead := η ^ ((1 : ℝ) / 3)
    let C_slab := 2 * M_dens * G_w * R
    (ε_dead ^ 2 = η ^ ((2 : ℝ) / 3) ∧ η / ε_dead = η ^ ((2 : ℝ) / 3)) ∧
    u_sq * ρ_flip ≤
      max (η ^ ((2 : ℝ) / 3) + Δ_bal) (U_max_sq * C_slab * η ^ ((2 : ℝ) / 3)) := by
  dsimp only
  have hG_nn : 0 ≤ G_w := le_trans (norm_nonneg Δw) hΔw
  have hC_nn : 0 ≤ 2 * M_dens * G_w * R := by positivity
  have hslab : η ^ ((1 : ℝ) / 3) < ‖w‖ →
      ρ_flip ≤ (2 * M_dens * G_w * R) * η / ‖w‖ := by
    intro hw_gt
    have hw_pos : 0 < ‖w‖ := lt_trans (Real.rpow_pos_of_pos hη ((1 : ℝ) / 3)) hw_gt
    exact le_trans (hρ_le_slab hw_pos)
      (marginal_density_implies_slab_flip_bound slabMass hM hR hη.le hdens w Δw hw_pos hΔw).2.2
  exact dual_gram_eta_one_third_small_norm_tradeoff hη (norm_nonneg w) hu_bal hΔ_nn hρ_nn hρ_le1
    hC_nn hslab hu_max hU_nn

/-- Elementary Bennett/Bernstein exponential rational majorant:
for `0 ≤ lam < 3`, `exp lam - 1 - lam ≤ lam² / (2 * (1 - lam / 3))`, proved via the derivative
bound `|d/dx [(1 + (2/3) x + (1/6) x²) exp(-x)]| = (1/3) (1 + x + x²/2) exp(-x) ≤ 1/3` on `[0, ∞)`. -/
lemma exp_sub_one_sub_le_quad_div_one_sub_third
    {lam : ℝ} (hlam_nn : 0 ≤ lam) (hlam_lt : lam < 3) :
    Real.exp lam - 1 - lam ≤ lam ^ 2 / (2 * (1 - lam / 3)) := by
  let f : ℝ → ℝ := fun x => (1 + (2 / 3 : ℝ) * x + (1 / 6 : ℝ) * (x * x)) * Real.exp (-x)
  let f' : ℝ → ℝ := fun x => -((1 / 3 : ℝ) * ((1 + x + x ^ 2 / 2) * Real.exp (-x)))
  have hderiv : ∀ x ∈ Set.Ici (0 : ℝ), HasDerivWithinAt f (f' x) (Set.Ici 0) x := by
    intro x _
    have hxx : HasDerivAt (fun t : ℝ => t * t) (x + x) x := by
      refine ((hasDerivAt_id x).mul (hasDerivAt_id x)).congr_deriv ?_
      dsimp [id]
      ring
    have hp : HasDerivAt (fun t : ℝ => 1 + (2 / 3 : ℝ) * t + (1 / 6 : ℝ) * (t * t))
        ((2 / 3 : ℝ) + (1 / 3 : ℝ) * x) x := by
      refine (((hasDerivAt_const x (1 : ℝ)).add
        ((hasDerivAt_id x).const_mul (2 / 3 : ℝ))).add
        (hxx.const_mul (1 / 6 : ℝ))).congr_deriv ?_
      ring
    have hq : HasDerivAt (fun t : ℝ => Real.exp (-t)) (-Real.exp (-x)) x :=
      ((hasDerivAt_neg x).exp).congr_deriv (by ring)
    exact ((hp.mul hq).congr_deriv (by dsimp [f']; ring)).hasDerivWithinAt
  have hbound : ∀ x ∈ Set.Ici (0 : ℝ), ‖f' x‖ ≤ (1 / 3 : ℝ) := by
    intro x hx
    change 0 ≤ x at hx
    have hquad_le : 1 + x + x ^ 2 / 2 ≤ Real.exp x := by
      have hsum := Real.sum_le_exp_of_nonneg hx 3
      rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
        Finset.sum_range_zero] at hsum
      norm_num [Nat.factorial] at hsum
      linarith
    have hprod_nn : 0 ≤ (1 + x + x ^ 2 / 2) * Real.exp (-x) :=
      mul_nonneg (by positivity) (Real.exp_pos (-x)).le
    have hprod_le1 : (1 + x + x ^ 2 / 2) * Real.exp (-x) ≤ 1 := by
      calc
        (1 + x + x ^ 2 / 2) * Real.exp (-x)
          ≤ Real.exp x * Real.exp (-x) :=
            mul_le_mul_of_nonneg_right hquad_le (Real.exp_pos (-x)).le
        _ = Real.exp (x + -x) := (Real.exp_add x (-x)).symm
        _ = 1 := by simp
    rw [Real.norm_eq_abs]
    dsimp [f']
    rw [abs_neg, abs_of_nonneg (mul_nonneg (by norm_num) hprod_nn)]
    linarith
  have h0_mem : (0 : ℝ) ∈ Set.Ici (0 : ℝ) := le_rfl
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hderiv hbound (convex_Ici (0 : ℝ)) h0_mem hlam_nn
  have hf0 : f 0 = 1 := by
    dsimp [f]
    simp
  simp only [hf0, Real.norm_eq_abs, sub_zero, abs_of_nonneg hlam_nn] at hmv
  have hflam_ge : 1 - lam / 3 ≤ f lam := by
    have habs := (abs_le.mp hmv).1
    linarith
  have hmul_exp :
      (1 - lam / 3) * Real.exp lam ≤ 1 + (2 / 3 : ℝ) * lam + (1 / 6 : ℝ) * lam ^ 2 := by
    calc
      (1 - lam / 3) * Real.exp lam
        ≤ f lam * Real.exp lam :=
          mul_le_mul_of_nonneg_right hflam_ge (Real.exp_pos lam).le
      _ = (1 + (2 / 3 : ℝ) * lam + (1 / 6 : ℝ) * lam ^ 2) *
            (Real.exp (-lam) * Real.exp lam) := by
          dsimp [f]
          ring
      _ = 1 + (2 / 3 : ℝ) * lam + (1 / 6 : ℝ) * lam ^ 2 := by
          rw [← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one]
  have hden_pos : 0 < 2 * (1 - lam / 3) := by linarith
  rw [le_div_iff₀ hden_pos]
  linarith

/-- **First-Principles Finite-Space i.i.d. Bernoulli Bennett / Bernstein Concentration
(`bernoulli_iid_bernstein_tail_from_first_principles`, Eradicates `hbern`)**:
On the finite product probability space `Ω := Fin n → Fin N` (`1 ≤ n`, `1 ≤ N`) with uniform
measure (`|Ω| = N^n`) and any `{0, 1}`-valued indicator `I : Fin N → ℝ` (`∀ s, I s = 0 ∨ I s = 1`)
whose population mean `p := (∑ s, I s) / N` satisfies `p ≤ p_slab` (`0 ≤ p_slab`):
1. **Single-draw Bennett/Bernstein MGF bound**: for `0 ≤ lam < 3`,
   `(∑ s : Fin N, exp (lam * (I s - p))) / N ≤ exp (lam² * p_slab / (2 * (1 - lam / 3)))`;
2. **Product expectation factorization**: for any `a : Fin N → ℝ`,
   `∑ ω : Fin n → Fin N, ∏ r : Fin n, a (ω r) = (∑ s : Fin N, a s) ^ n`;
3. **Bernstein upper-tail inequality**: for all `0 ≤ t`,
   `((Finset.univ.filter (fun ω : Fin n → Fin N => p_slab + t ≤ (∑ r, I (ω r)) / n)).card : ℝ) / N^n`
   `≤ exp (-(n * t² / (2 * (p_slab + t / 3))))`. -/
theorem bernoulli_iid_bernstein_tail_from_first_principles
    {n N : ℕ} (hn : 1 ≤ n) (hN : 1 ≤ N)
    (I : Fin N → ℝ) (hI : ∀ s : Fin N, I s = 0 ∨ I s = 1)
    {p_slab : ℝ} (hp_slab : 0 ≤ p_slab)
    (hp_le : (∑ s : Fin N, I s) / (N : ℝ) ≤ p_slab) :
    let p : ℝ := (∑ s : Fin N, I s) / (N : ℝ)
    (∀ {lam : ℝ}, 0 ≤ lam → lam < 3 →
      (∑ s : Fin N, Real.exp (lam * (I s - p))) / (N : ℝ) ≤
        Real.exp (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) ∧
    (∀ a : Fin N → ℝ,
      (∑ ω : Fin n → Fin N, ∏ r : Fin n, a (ω r)) = (∑ s : Fin N, a s) ^ n) ∧
    (∀ {t : ℝ}, 0 ≤ t →
      ((Finset.univ.filter (fun ω : Fin n → Fin N =>
          p_slab + t ≤ (∑ r : Fin n, I (ω r)) / (n : ℝ))).card : ℝ) /
        ((N ^ n : ℕ) : ℝ) ≤
        Real.exp (-((n : ℝ) * t ^ 2 / (2 * (p_slab + t / 3))))) := by
  dsimp only
  set p : ℝ := (∑ s : Fin N, I s) / (N : ℝ) with hp_def
  have hn_pos : (0 : ℝ) < (n : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn)
  have hN_pos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN)
  have hNn_cast : ((N ^ n : ℕ) : ℝ) = (N : ℝ) ^ n := Nat.cast_pow N n
  have hNn_pos : (0 : ℝ) < ((N ^ n : ℕ) : ℝ) := by
    rw [hNn_cast]
    exact pow_pos hN_pos n
  have hmgf : ∀ {lam : ℝ}, 0 ≤ lam → lam < 3 →
      (∑ s : Fin N, Real.exp (lam * (I s - p))) / (N : ℝ) ≤
        Real.exp (lam ^ 2 * p_slab / (2 * (1 - lam / 3))) := by
    intro lam hlam_nn hlam_lt
    have hpt : ∀ s : Fin N,
        Real.exp (lam * (I s - p)) =
          Real.exp (-lam * p) * (1 + (Real.exp lam - 1) * I s) := by
      intro s
      have hsplit : lam * (I s - p) = -lam * p + lam * I s := by ring
      rw [hsplit, Real.exp_add]
      rcases hI s with h0 | h1
      · rw [h0]; simp
      · rw [h1]; simp
    have havg :
        (∑ s : Fin N, Real.exp (lam * (I s - p))) / (N : ℝ) =
          Real.exp (-lam * p) * (1 + (Real.exp lam - 1) * p) := by
      simp_rw [hpt, ← Finset.mul_sum]
      have hsum_lin :
          ∑ s : Fin N, (1 + (Real.exp lam - 1) * I s) =
            (N : ℝ) + (Real.exp lam - 1) * ∑ s : Fin N, I s := by
        rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, ← Finset.mul_sum]
        ring
      rw [hsum_lin, hp_def]
      field_simp [hN_pos.ne']
    rw [havg]
    have hexp_1 :
        Real.exp (-lam * p) * (1 + (Real.exp lam - 1) * p) ≤
          Real.exp (p * (Real.exp lam - 1 - lam)) := by
      have h1u : 1 + (Real.exp lam - 1) * p ≤ Real.exp ((Real.exp lam - 1) * p) := by
        have h := Real.add_one_le_exp ((Real.exp lam - 1) * p)
        linarith
      calc
        Real.exp (-lam * p) * (1 + (Real.exp lam - 1) * p)
          ≤ Real.exp (-lam * p) * Real.exp ((Real.exp lam - 1) * p) :=
            mul_le_mul_of_nonneg_left h1u (Real.exp_pos (-lam * p)).le
        _ = Real.exp (-lam * p + (Real.exp lam - 1) * p) := (Real.exp_add _ _).symm
        _ = Real.exp (p * (Real.exp lam - 1 - lam)) := by ring_nf
    have hphi_nn : 0 ≤ Real.exp lam - 1 - lam := by
      have h := Real.add_one_le_exp lam
      linarith
    have hphi_bound := exp_sub_one_sub_le_quad_div_one_sub_third hlam_nn hlam_lt
    have hexp_arg :
        p * (Real.exp lam - 1 - lam) ≤ lam ^ 2 * p_slab / (2 * (1 - lam / 3)) := by
      calc
        p * (Real.exp lam - 1 - lam)
          ≤ p_slab * (Real.exp lam - 1 - lam) :=
            mul_le_mul_of_nonneg_right hp_le hphi_nn
        _ ≤ p_slab * (lam ^ 2 / (2 * (1 - lam / 3))) :=
            mul_le_mul_of_nonneg_left hphi_bound hp_slab
        _ = lam ^ 2 * p_slab / (2 * (1 - lam / 3)) := by ring
    exact le_trans hexp_1 (Real.exp_le_exp.mpr hexp_arg)
  have hprod_fact : ∀ a : Fin N → ℝ,
      (∑ ω : Fin n → Fin N, ∏ r : Fin n, a (ω r)) = (∑ s : Fin N, a s) ^ n := by
    intro a
    rw [← Fintype.prod_sum, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  refine ⟨hmgf, hprod_fact, ?_⟩
  intro t ht_nn
  set E : Finset (Fin n → Fin N) :=
    Finset.univ.filter (fun ω : Fin n → Fin N =>
      p_slab + t ≤ (∑ r : Fin n, I (ω r)) / (n : ℝ)) with hE_def
  rcases eq_or_lt_of_le ht_nn with ht0 | ht_pos
  · subst ht0
    have hcard_le : (E.card : ℝ) ≤ ((N ^ n : ℕ) : ℝ) := by
      have hle_univ : E.card ≤ (Finset.univ : Finset (Fin n → Fin N)).card :=
        Finset.card_filter_le _ _
      have huniv : (Finset.univ : Finset (Fin n → Fin N)).card = N ^ n := by simp
      rw [huniv] at hle_univ
      exact_mod_cast hle_univ
    have hdiv_le1 : (E.card : ℝ) / ((N ^ n : ℕ) : ℝ) ≤ 1 :=
      (div_le_one hNn_pos).mpr hcard_le
    simpa using hdiv_le1
  · rcases eq_or_lt_of_le hp_slab with hp0 | hp_pos
    · have hp_slab0 : p_slab = 0 := hp0.symm
      have hI_nn : ∀ s : Fin N, 0 ≤ I s := by
        intro s
        rcases hI s with h0 | h1 <;> linarith
      have hsum_le0 : ∑ s : Fin N, I s ≤ 0 := by
        have hp0' : (∑ s : Fin N, I s) / (N : ℝ) ≤ 0 := by linarith
        exact (div_nonpos_iff.mp hp0').resolve_left (fun h => by linarith [h.2]) |>.1
      have hI_zero : ∀ s : Fin N, I s = 0 := by
        intro s
        have hle : I s ≤ ∑ k : Fin N, I k :=
          Finset.single_le_sum (fun k _ => hI_nn k) (Finset.mem_univ s)
        linarith [hI_nn s]
      have hE_empty : E = ∅ := by
        rw [Finset.eq_empty_iff_forall_notMem]
        intro ω hω
        rw [hE_def, Finset.mem_filter] at hω
        have hsum_ω : (∑ r : Fin n, I (ω r)) / (n : ℝ) = 0 := by
          simp [hI_zero]
        linarith [hω.2]
      rw [hE_empty]
      simp only [Finset.card_empty, Nat.cast_zero, zero_div]
      exact (Real.exp_pos _).le
    · set den : ℝ := p_slab + t / 3 with hden_def
      have hden_pos : 0 < den := by linarith
      set lam : ℝ := t / den with hlam_def
      have hlam_nn : 0 ≤ lam := (div_pos ht_pos hden_pos).le
      have hlam_lt : lam < 3 := by
        rw [hlam_def, div_lt_iff₀ hden_pos, hden_def]
        linarith
      have hmarkov_pt : ∀ ω ∈ E,
          Real.exp (lam * (n : ℝ) * t) ≤
            ∏ r : Fin n, Real.exp (lam * (I (ω r) - p)) := by
        intro ω hω
        rw [hE_def, Finset.mem_filter] at hω
        have hpt_ge : p + t ≤ (∑ r : Fin n, I (ω r)) / (n : ℝ) := by
          linarith [hp_le, hω.2]
        have hmul_n : (p + t) * (n : ℝ) ≤ ∑ r : Fin n, I (ω r) :=
          (le_div_iff₀ hn_pos).mp hpt_ge
        have hcentered :
            (n : ℝ) * t ≤ ∑ r : Fin n, (I (ω r) - p) := by
          rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
            nsmul_eq_mul]
          linarith
        have hscaled :
            lam * ((n : ℝ) * t) ≤ ∑ r : Fin n, lam * (I (ω r) - p) := by
          rw [← Finset.mul_sum]
          exact mul_le_mul_of_nonneg_left hcentered hlam_nn
        rw [← Real.exp_sum]
        exact Real.exp_le_exp.mpr (by linarith)
      have hmarkov_sum :
          (E.card : ℝ) * Real.exp (lam * (n : ℝ) * t) ≤
            ∑ ω : Fin n → Fin N, ∏ r : Fin n, Real.exp (lam * (I (ω r) - p)) := by
        calc
          (E.card : ℝ) * Real.exp (lam * (n : ℝ) * t)
            = ∑ _ω ∈ E, Real.exp (lam * (n : ℝ) * t) := by
                rw [Finset.sum_const, nsmul_eq_mul]
          _ ≤ ∑ ω ∈ E, ∏ r : Fin n, Real.exp (lam * (I (ω r) - p)) :=
                Finset.sum_le_sum hmarkov_pt
          _ ≤ ∑ ω : Fin n → Fin N, ∏ r : Fin n, Real.exp (lam * (I (ω r) - p)) :=
                Finset.sum_le_univ_sum_of_nonneg fun ω =>
                  Finset.prod_nonneg fun r _ => (Real.exp_pos _).le
      have hprod_mgf :
          (∑ ω : Fin n → Fin N, ∏ r : Fin n, Real.exp (lam * (I (ω r) - p))) /
              ((N ^ n : ℕ) : ℝ) ≤
            Real.exp ((n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) := by
        rw [hprod_fact (fun s => Real.exp (lam * (I s - p))), hNn_cast, ← div_pow]
        have hsingle := hmgf hlam_nn hlam_lt
        have hsingle_nn : 0 ≤ (∑ s : Fin N, Real.exp (lam * (I s - p))) / (N : ℝ) :=
          div_nonneg (Finset.sum_nonneg fun s _ => (Real.exp_pos _).le) hN_pos.le
        calc
          ((∑ s : Fin N, Real.exp (lam * (I s - p))) / (N : ℝ)) ^ n
            ≤ (Real.exp (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) ^ n :=
              pow_le_pow_left₀ hsingle_nn hsingle n
          _ = Real.exp ((n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) :=
              (Real.exp_nat_mul _ n).symm
      have hdiv_markov :
          ((E.card : ℝ) / ((N ^ n : ℕ) : ℝ)) * Real.exp (lam * (n : ℝ) * t) ≤
            Real.exp ((n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) := by
        have h1 :
            ((E.card : ℝ) * Real.exp (lam * (n : ℝ) * t)) / ((N ^ n : ℕ) : ℝ) ≤
              (∑ ω : Fin n → Fin N, ∏ r : Fin n, Real.exp (lam * (I (ω r) - p))) /
                ((N ^ n : ℕ) : ℝ) :=
          div_le_div_of_nonneg_right hmarkov_sum hNn_pos.le
        rw [mul_div_right_comm] at h1
        exact le_trans h1 hprod_mgf
      have h1mlam : 1 - lam / 3 = p_slab / den := by
        rw [hlam_def, hden_def]
        field_simp [hden_pos.ne']
        ring
      have hexponent_eq :
          (n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3))) - lam * (n : ℝ) * t =
            -((n : ℝ) * t ^ 2 / (2 * (p_slab + t / 3))) := by
        rw [h1mlam, hlam_def, hden_def]
        field_simp [hden_pos.ne', hp_pos.ne']
        ring
      have hmul_neg :
          (E.card : ℝ) / ((N ^ n : ℕ) : ℝ) ≤
            Real.exp ((n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) *
              Real.exp (-(lam * (n : ℝ) * t)) := by
        have h2 := mul_le_mul_of_nonneg_right hdiv_markov (Real.exp_pos (-(lam * (n : ℝ) * t))).le
        rw [mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one] at h2
        exact h2
      calc
        (E.card : ℝ) / ((N ^ n : ℕ) : ℝ)
          ≤ Real.exp ((n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) *
              Real.exp (-(lam * (n : ℝ) * t)) := hmul_neg
        _ = Real.exp ((n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3))) -
              lam * (n : ℝ) * t) := by
              rw [← Real.exp_add]
              congr 1
        _ = Real.exp (-((n : ℝ) * t ^ 2 / (2 * (p_slab + t / 3)))) := by
              rw [hexponent_eq]

/-- **First-Principles Stage-Local Intrinsic-Dimension Bernstein Gate-Flip Closure
(`stage_local_intrinsic_dimension_bernstein_flip_bound_from_first_principles`,
Discharges `hbern` in `stage_local_intrinsic_dimension_bernstein_flip_bound`)**:
On the uniform `n`-sample i.i.d. product space `Ω = Fin n → Fin N` (`1 ≤ n`, `1 ≤ N`) drawn from
an `N`-point data pool where every deterministic grid witness `g ∈ GridNet` has population
inflated-slab mass at most `p_slab`, `bernoulli_iid_bernstein_tail_from_first_principles`
discharges `hbern` of `stage_local_intrinsic_dimension_bernstein_flip_bound` from first principles,
proving both the union-bound failure probability ceiling `≤ ζ` on `Ω` and the uniform empirical
in-sample sign-flip rate bound across all data-dependent parameters `(c_θ, z_θ, Δz_θ)`. -/
theorem stage_local_intrinsic_dimension_bernstein_flip_bound_from_first_principles
    {p_s n N : ℕ} (hp : 1 ≤ p_s) (hn : 1 ≤ n) (hN : 1 ≤ N)
    {R ε_net ε_tube ζ L_z Δ_step p_slab : ℝ}
    (hR : 0 < R) (hε : 0 < ε_net)
    (hζ : 0 < ζ) (hζ_le : ζ ≤ 1)
    (hL : 0 ≤ L_z) (hp_slab : 0 ≤ p_slab)
    (z_pool : (Fin p_s → ℝ) → Fin N → ℝ)
    (hp_pool :
      let GridNet := explicitEuclideanGridNet p_s R ε_net
      ∀ g ∈ GridNet,
        ((Finset.univ.filter (fun s : Fin N =>
            |z_pool g s| ≤ Δ_step + L_z * (ε_tube + ε_net))).card : ℝ) / (N : ℝ) ≤ p_slab) :
    let GridNet := explicitEuclideanGridNet p_s R ε_net
    let L_log := Real.log ((GridNet.card : ℝ) / ζ)
    let t_grid :=
      Real.sqrt (2 * p_slab * L_log / (n : ℝ)) + (2 / 3 : ℝ) * L_log / (n : ℝ)
    let r_infl := Δ_step + L_z * (ε_tube + ε_net)
    let failEvent : (Fin p_s → ℝ) → Finset (Fin n → Fin N) := fun g =>
      Finset.univ.filter (fun ω : Fin n → Fin N =>
        p_slab + t_grid <
          ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) / (n : ℝ))
    let badUnion : Finset (Fin n → Fin N) :=
      Finset.univ.filter (fun ω : Fin n → Fin N =>
        ¬ ∀ g ∈ GridNet,
          ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) / (n : ℝ) ≤
            p_slab + t_grid)
    (L_log ≤
      (p_s : ℝ) * Real.log (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) + Real.log (1 / ζ)) ∧
    (∑ g ∈ GridNet, ((failEvent g).card : ℝ) / ((N ^ n : ℕ) : ℝ) ≤ ζ) ∧
    ((badUnion.card : ℝ) / ((N ^ n : ℕ) : ℝ) ≤ ζ) ∧
    (∀ ω : Fin n → Fin N, ω ∉ badUnion →
      ∀ (c_θ : Fin p_s → ℝ) (z_θ Δz_θ : Fin n → ℝ),
        (∑ k : Fin p_s, (c_θ k) ^ 2 ≤ R ^ 2) →
        (∀ (g : Fin p_s → ℝ) (i : Fin n),
          |z_θ i - z_pool g (ω i)| ≤
            L_z * (ε_tube + Real.sqrt (∑ k : Fin p_s, (c_θ k - g k) ^ 2))) →
        (∀ i : Fin n, |Δz_θ i| ≤ Δ_step) →
        ((Finset.univ.filter (fun i : Fin n =>
            z_θ i * (z_θ i + Δz_θ i) ≤ 0)).card : ℝ) / (n : ℝ) ≤
          (3 / 2 : ℝ) * p_slab +
            (5 / 3 : ℝ) *
              ((p_s : ℝ) * Real.log (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) +
                Real.log (1 / ζ)) / (n : ℝ)) := by
  dsimp only at hp_pool ⊢
  set GridNet : Finset (Fin p_s → ℝ) := explicitEuclideanGridNet p_s R ε_net
  set L_log : ℝ := Real.log ((GridNet.card : ℝ) / ζ)
  set t_grid : ℝ :=
    Real.sqrt (2 * p_slab * L_log / (n : ℝ)) + (2 / 3 : ℝ) * L_log / (n : ℝ)
  set r_infl : ℝ := Δ_step + L_z * (ε_tube + ε_net)
  let failEvent : (Fin p_s → ℝ) → Finset (Fin n → Fin N) := fun g =>
    Finset.univ.filter (fun ω : Fin n → Fin N =>
      p_slab + t_grid <
        ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) / (n : ℝ))
  let failProb : (Fin p_s → ℝ) → ℝ := fun g => ((failEvent g).card : ℝ) / ((N ^ n : ℕ) : ℝ)
  obtain ⟨hcard_ge1, _, _, _⟩ := euclidean_subspace_explicit_grid_eps_net hp hR hε
  have hn_pos : (0 : ℝ) < (n : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn)
  have hN_pos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN)
  have hNn_pos : (0 : ℝ) < ((N ^ n : ℕ) : ℝ) := by
    rw [Nat.cast_pow]
    exact pow_pos hN_pos n
  have hζ_le_card : ζ ≤ (GridNet.card : ℝ) :=
    le_trans hζ_le (by exact_mod_cast hcard_ge1)
  have hL_nn : 0 ≤ L_log := Real.log_nonneg ((one_le_div hζ).mpr hζ_le_card)
  have ht_nn : 0 ≤ t_grid :=
    add_nonneg (Real.sqrt_nonneg _) (div_nonneg (mul_nonneg (by norm_num) hL_nn) hn_pos.le)
  have hbern_discharged : ∀ g ∈ GridNet,
      failProb g ≤ Real.exp (-((n : ℝ) * t_grid ^ 2 / (2 * (p_slab + t_grid / 3)))) := by
    intro g hg
    let I_g : Fin N → ℝ := fun s => if |z_pool g s| ≤ r_infl then 1 else 0
    have hI_g : ∀ s : Fin N, I_g s = 0 ∨ I_g s = 1 := by
      intro s
      dsimp [I_g]
      split_ifs <;> simp
    have hsum_pool :
        ∑ s : Fin N, I_g s =
          ((Finset.univ.filter (fun s : Fin N => |z_pool g s| ≤ r_infl)).card : ℝ) := by
      dsimp [I_g]
      simp [Finset.sum_boole]
    have hp_g : (∑ s : Fin N, I_g s) / (N : ℝ) ≤ p_slab := by
      rw [hsum_pool]
      exact hp_pool g hg
    have htail :=
      (bernoulli_iid_bernstein_tail_from_first_principles hn hN I_g hI_g hp_slab hp_g).2.2 ht_nn
    have hsub_fail :
        failEvent g ⊆
          Finset.univ.filter (fun ω : Fin n → Fin N =>
            p_slab + t_grid ≤ (∑ r : Fin n, I_g (ω r)) / (n : ℝ)) := by
      intro ω hω
      rw [Finset.mem_filter] at hω ⊢
      have hsum_ω :
          ∑ r : Fin n, I_g (ω r) =
            ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) := by
        dsimp [I_g]
        simp [Finset.sum_boole]
      rw [hsum_ω]
      exact ⟨hω.1, hω.2.le⟩
    have hcard_le :
        ((failEvent g).card : ℝ) ≤
          ((Finset.univ.filter (fun ω : Fin n → Fin N =>
            p_slab + t_grid ≤ (∑ r : Fin n, I_g (ω r)) / (n : ℝ))).card : ℝ) := by
      exact_mod_cast Finset.card_le_card hsub_fail
    exact le_trans (div_le_div_of_nonneg_right hcard_le hNn_pos.le) htail
  have hgrid_union :=
    stage_local_grid_log_and_union_bound hp hn hR hε hζ hζ_le hp_slab failProb hbern_discharged
  set badUnion : Finset (Fin n → Fin N) :=
    Finset.univ.filter (fun ω : Fin n → Fin N =>
      ¬ ∀ g ∈ GridNet,
        ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) / (n : ℝ) ≤
          p_slab + t_grid)
  have hbad_sub : badUnion ⊆ GridNet.biUnion failEvent := by
    intro ω hω
    rw [Finset.mem_filter] at hω
    have hex : ∃ g ∈ GridNet,
        p_slab + t_grid <
          ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) / (n : ℝ) := by
      by_contra hno
      apply hω.2
      intro g hg
      by_contra hlt
      exact hno ⟨g, hg, lt_of_not_ge hlt⟩
    rcases hex with ⟨g, hg, hgt⟩
    exact Finset.mem_biUnion.mpr ⟨g, hg, Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hgt⟩⟩
  have hbad_prob : (badUnion.card : ℝ) / ((N ^ n : ℕ) : ℝ) ≤ ζ := by
    have hcard_nat : badUnion.card ≤ ∑ g ∈ GridNet, (failEvent g).card :=
      le_trans (Finset.card_le_card hbad_sub) Finset.card_biUnion_le
    have hcard_real : (badUnion.card : ℝ) ≤ ∑ g ∈ GridNet, ((failEvent g).card : ℝ) := by
      exact_mod_cast hcard_nat
    calc
      (badUnion.card : ℝ) / ((N ^ n : ℕ) : ℝ)
        ≤ (∑ g ∈ GridNet, ((failEvent g).card : ℝ)) / ((N ^ n : ℕ) : ℝ) :=
          div_le_div_of_nonneg_right hcard_real hNn_pos.le
      _ = ∑ g ∈ GridNet, failProb g := by
          rw [Finset.sum_div]
      _ ≤ ζ := hgrid_union.2
  refine ⟨hgrid_union.1, hgrid_union.2, hbad_prob, ?_⟩
  intro ω hω_good
  have hgood_ω : ∀ g ∈ GridNet,
      ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) / (n : ℝ) ≤
        p_slab + t_grid := by
    by_contra hnot
    exact hω_good (Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hnot⟩)
  exact (stage_local_intrinsic_dimension_bernstein_flip_bound hp hn hR hε hζ hζ_le hL hp_slab
    (fun g i => z_pool g (ω i)) failProb hbern_discharged).2.2 hgood_ω

end
end
end Paper.Math.Bootstrap
