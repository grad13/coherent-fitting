module

public import Paper.Witnesses.TwoClassTanh.Validate.Corridor.SupremumBounds
public import Paper.Witnesses.Common.Algebra.LogisticExpBounds
public import Paper.Witnesses.Common.Algebra.TanhBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Validate.Dynamics.CorridorBoxBounds

Proves tight `Real.exp` / `Real.tanh` / logistic box bounds, `tanh_second_order_half_sq`,
`tanhTheta0` initial norms & margins, and the corridor tube-coupling bound
`tanh_tube_readout_diff_prod_le`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Elementary `exp` / `tanh` / Logistic Helpers & Box Bounds -/

lemma tanh_exp_div8_bounds {x lo hi : ℝ} (hx0 : 0 ≤ x) (hx8 : x ≤ 8)
    (hlo : lo ≤ (1 + (x / 8) + (x / 8) ^ 2 / 2 + (x / 8) ^ 3 / 6 + (x / 8) ^ 4 / 24 +
      (x / 8) ^ 5 / 120 + (x / 8) ^ 6 / 720) ^ 8)
    (hhi : (1 + (x / 8) + (x / 8) ^ 2 / 2 + (x / 8) ^ 3 / 6 + (x / 8) ^ 4 / 24 +
      (x / 8) ^ 5 / 120 + (x / 8) ^ 6 / 720 + (x / 8) ^ 7 / 4410) ^ 8 ≤ hi) :
    lo ≤ Real.exp x ∧ Real.exp x ≤ hi := by
  set y : ℝ := x / 8
  have hy0 : 0 ≤ y := by dsimp [y]; linarith
  have hy1 : y ≤ 1 := by dsimp [y]; linarith
  have hs := Real.sum_le_exp_of_nonneg hy0 7
  have hb := Real.exp_bound (x := y) (abs_le.mpr ⟨by linarith, hy1⟩) (n := 7) (by norm_num)
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_one] at hs hb
  norm_num [Nat.factorial] at hs hb
  rw [abs_of_nonneg hy0] at hb
  have hpoly_lo : 1 + y + y ^ 2 / 2 + y ^ 3 / 6 + y ^ 4 / 24 + y ^ 5 / 120 + y ^ 6 / 720 ≤
      Real.exp y := by linarith
  have hpoly_hi : Real.exp y ≤ 1 + y + y ^ 2 / 2 + y ^ 3 / 6 + y ^ 4 / 24 + y ^ 5 / 120 +
      y ^ 6 / 720 + y ^ 7 / 4410 := by linarith [(abs_le.mp hb).2]
  have hpoly_nn : 0 ≤ 1 + y + y ^ 2 / 2 + y ^ 3 / 6 + y ^ 4 / 24 + y ^ 5 / 120 + y ^ 6 / 720 := by
    positivity
  have hx_eq : Real.exp x = (Real.exp y) ^ 8 := by
    rw [show x = ((8 : ℕ) : ℝ) * y by dsimp [y]; ring, Real.exp_nat_mul]
  rw [hx_eq]
  exact ⟨hlo.trans (pow_le_pow_left₀ hpoly_nn hpoly_lo 8),
    (pow_le_pow_left₀ (Real.exp_pos y).le hpoly_hi 8).trans hhi⟩

lemma tanh_bounds_of_z_iv {z lo hi : ℝ} (hz0 : 0 ≤ z) (hz4 : z ≤ 4)
    {elo ehi : ℝ} (he_lo : elo ≤ Real.exp (2 * z)) (he_hi : Real.exp (2 * z) ≤ ehi)
    (helo_pos : 0 < elo) (hlo : lo ≤ (elo - 1) / (elo + 1)) (hhi : (ehi - 1) / (ehi + 1) ≤ hi) :
    lo ≤ Real.tanh z ∧ Real.tanh z ≤ hi := by
  have _ := hz0; have _ := hz4
  rw [witness_tanh_eq_exp2]
  have hehi_pos : 0 < ehi := lt_of_lt_of_le (Real.exp_pos _) he_hi
  have h1 : (elo - 1) / (elo + 1) ≤ (Real.exp (2 * z) - 1) / (Real.exp (2 * z) + 1) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
  have h2 : (Real.exp (2 * z) - 1) / (Real.exp (2 * z) + 1) ≤ (ehi - 1) / (ehi + 1) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
  exact ⟨hlo.trans h1, h2.trans hhi⟩

lemma tanh_second_order_half_sq (z z' : ℝ) :
    |(Real.tanh z' - Real.tanh z) - (1 - Real.tanh z ^ 2) * (z' - z)| ≤
      (1 / 2 : ℝ) * (z' - z) ^ 2 := by
  by_cases hz : z ≤ z'
  · set u : ℝ := z' - z
    have hu : 0 ≤ u := sub_nonneg.mpr hz
    let f : ℝ → ℝ := fun t => Real.tanh (z + t) - Real.tanh z - (1 - Real.tanh z ^ 2) * t
    let f' : ℝ → ℝ := fun t => (1 - Real.tanh (z + t) ^ 2) - (1 - Real.tanh z ^ 2)
    have hf0 : f 0 = 0 := by dsimp [f]; simp
    have hderiv : ∀ s : ℝ, 0 ≤ s → HasDerivAt f (f' s) s := fun s _ => by
      have h1 : HasDerivAt (fun t => Real.tanh (z + t)) (1 - Real.tanh (z + s) ^ 2) s := by
        have harg : HasDerivAt (fun t : ℝ => z + t) 1 s :=
          ((hasDerivAt_const s z).add (hasDerivAt_id s)).congr_deriv (by ring)
        have ht : HasDerivAt Real.tanh (1 - Real.tanh (z + s) ^ 2) (z + s) :=
          vanillaActivation_deriv_spec.1 (z + s)
        exact (ht.comp s harg).congr_deriv (by ring)
      have h2 : HasDerivAt (fun t => Real.tanh z + (1 - Real.tanh z ^ 2) * t)
          (1 - Real.tanh z ^ 2) s :=
        ((hasDerivAt_const s (Real.tanh z)).add
          ((hasDerivAt_id s).const_mul (1 - Real.tanh z ^ 2))).congr_deriv (by simp)
      exact (h1.sub h2).congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => by dsimp [f]; ring)
    have hbd : ∀ s : ℝ, 0 ≤ s → |f' s| ≤ 1 * s := fun s hs => by
      dsimp [f']
      refine (Paper.Math.Splitting.Multistage.tanh_deriv_one_lipschitz (z + s) z).trans ?_
      rw [add_sub_cancel_left, abs_of_nonneg hs, one_mul]
    have hres := Paper.Math.Splitting.Multistage.abs_le_half_mul_sq_of_abs_deriv_le
      hf0 hderiv hbd u hu
    have heq : f u = (Real.tanh z' - Real.tanh z) - (1 - Real.tanh z ^ 2) * (z' - z) := by
      dsimp [f, u]; rw [add_sub_cancel]
    rwa [heq] at hres
  · set u : ℝ := z - z'
    have hu : 0 ≤ u := sub_nonneg.mpr (le_of_not_ge hz)
    let f : ℝ → ℝ := fun t => Real.tanh (z - t) - Real.tanh z + (1 - Real.tanh z ^ 2) * t
    let f' : ℝ → ℝ := fun t => -((1 - Real.tanh (z - t) ^ 2) - (1 - Real.tanh z ^ 2))
    have hf0 : f 0 = 0 := by dsimp [f]; simp
    have hderiv : ∀ s : ℝ, 0 ≤ s → HasDerivAt f (f' s) s := fun s _ => by
      have h1 : HasDerivAt (fun t => Real.tanh (z - t)) (-(1 - Real.tanh (z - s) ^ 2)) s := by
        have harg : HasDerivAt (fun t : ℝ => z - t) (-1) s :=
          ((hasDerivAt_const s z).sub (hasDerivAt_id s)).congr_deriv (by ring)
        have ht : HasDerivAt Real.tanh (1 - Real.tanh (z - s) ^ 2) (z - s) :=
          vanillaActivation_deriv_spec.1 (z - s)
        exact (ht.comp s harg).congr_deriv (by ring)
      have h2 : HasDerivAt (fun t => Real.tanh z - (1 - Real.tanh z ^ 2) * t)
          (-(1 - Real.tanh z ^ 2)) s :=
        ((hasDerivAt_const s (Real.tanh z)).sub
          ((hasDerivAt_id s).const_mul (1 - Real.tanh z ^ 2))).congr_deriv (by simp)
      have h12 : HasDerivAt f (-(1 - Real.tanh (z - s) ^ 2) - -(1 - Real.tanh z ^ 2)) s :=
        (h1.sub h2).congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => by dsimp [f]; ring)
      exact h12.congr_deriv (by dsimp [f']; ring)
    have hbd : ∀ s : ℝ, 0 ≤ s → |f' s| ≤ 1 * s := fun s hs => by
      dsimp [f']; rw [abs_neg]
      refine (Paper.Math.Splitting.Multistage.tanh_deriv_one_lipschitz (z - s) z).trans ?_
      rw [sub_sub_cancel_left, abs_neg, abs_of_nonneg hs, one_mul]
    have hres := Paper.Math.Splitting.Multistage.abs_le_half_mul_sq_of_abs_deriv_le
      hf0 hderiv hbd u hu
    have heq : f u = (Real.tanh z' - Real.tanh z) - (1 - Real.tanh z ^ 2) * (z' - z) := by
      dsimp [f, u]; rw [sub_sub_cancel]; ring
    have hsq : u ^ 2 = (z' - z) ^ 2 := by dsimp [u]; ring
    rwa [heq, hsq] at hres

lemma tanh_box_protoH0_bounds {θ : VanillaParams tanhSetting.model} (hb : TanhBoxBounds θ)
    (j : Fin 2) :
    (10097 / 100000 ≤ tanhProtoH0 θ j 0 ∧ tanhProtoH0 θ j 0 ≤ 3573 / 4000) ∧
    (2669 / 25000 ≤ tanhProtoH0 θ j 1 ∧ tanhProtoH0 θ j 1 ≤ 92411 / 100000) ∧
    tanhProtoH0 θ j 2 = tanhProtoH0 θ j 0 := by
  have hz := tanh_box_protoZ0 hb j
  have he := tanh_exp_bounds
  have he0_lo := he.1
  have he0_hi := he.2.2.1
  have he1_lo := he.2.1
  have he1_hi := he.2.2.2.1
  have h0 := tanh_bounds_of_z_iv (z := tanhProtoZ0 θ j 0) (lo := 10097 / 100000) (hi := 3573 / 4000)
    (by linarith [hz.1.1]) (by linarith [hz.1.2])
    (he0_lo.trans (Real.exp_le_exp.mpr (by linarith [hz.1.1])))
    ((Real.exp_le_exp.mpr (by linarith [hz.1.2])).trans he0_hi)
    (by norm_num) (by norm_num) (by norm_num)
  have h1 := tanh_bounds_of_z_iv (z := tanhProtoZ0 θ j 1) (lo := 2669 / 25000) (hi := 92411 / 100000)
    (by linarith [hz.2.1.1]) (by linarith [hz.2.1.2])
    (he1_lo.trans (Real.exp_le_exp.mpr (by linarith [hz.2.1.1])))
    ((Real.exp_le_exp.mpr (by linarith [hz.2.1.2])).trans he1_hi)
    (by norm_num) (by norm_num) (by norm_num)
  have h2 : tanhProtoH0 θ j 2 = tanhProtoH0 θ j 0 := by
    dsimp [tanhProtoH0]; rw [hz.2.2]
  exact ⟨h0, h1, h2⟩

lemma tanh_box_protoS0_bounds {θ : VanillaParams tanhSetting.model} (hb : TanhBoxBounds θ)
    (j : Fin 2) :
    (2021 / 10000 ≤ tanhProtoS0 θ j 0 ∧ tanhProtoS0 θ j 0 ≤ 98981 / 100000) ∧
    (7301 / 50000 ≤ tanhProtoS0 θ j 1 ∧ tanhProtoS0 θ j 1 ≤ 98861 / 100000) ∧
    tanhProtoS0 θ j 2 = tanhProtoS0 θ j 0 := by
  have hh := tanh_box_protoH0_bounds hb j
  dsimp [tanhProtoS0]
  refine ⟨⟨by nlinarith [hh.1.2], by nlinarith [hh.1.1]⟩,
    ⟨by nlinarith [hh.2.1.2], by nlinarith [hh.2.1.1]⟩, ?_⟩
  rw [hh.2.2]

lemma tanh_box_protoMargin_tight {θ : VanillaParams tanhSetting.model} (hb : TanhBoxBounds θ) :
    (12681 / 100000 ≤ tanhProtoMargin θ 0 ∧ tanhProtoMargin θ 0 ≤ 368651 / 100000) ∧
    (13767 / 100000 ≤ tanhProtoMargin θ 1 ∧ tanhProtoMargin θ 1 ≤ 378391 / 100000) ∧
    tanhProtoMargin θ 2 = tanhProtoMargin θ 0 := by
  have hd0 := tanh_box_readoutDiff hb 0; have hd1 := tanh_box_readoutDiff hb 1
  have hh0 := tanh_box_protoH0_bounds hb 0; have hh1 := tanh_box_protoH0_bounds hb 1
  have hb10 := hb.hb1_0; have hb11 := hb.hb1_1; have hdiff := hb.hb1_diff
  have hm2 := (tanh_box_protoMargin hb).2.2.2
  dsimp [tanhProtoMargin]
  refine ⟨⟨by nlinarith [hh0.1.1, hh1.1.1], by nlinarith [hh0.1.2, hh1.1.2]⟩,
    ⟨by nlinarith [hh0.2.1.1, hh1.2.1.1], by nlinarith [hh0.2.1.2, hh1.2.1.2]⟩, hm2⟩

lemma tanh_box_protoQ_bounds {θ : VanillaParams tanhSetting.model} (hb : TanhBoxBounds θ) :
    (611 / 25000 ≤ tanhProtoQ θ 0 ∧ tanhProtoQ θ 0 ≤ 23417 / 50000) ∧
    (1111 / 50000 ≤ tanhProtoQ θ 1 ∧ tanhProtoQ θ 1 ≤ 11641 / 25000) ∧
    (26583 / 50000 ≤ tanhProtoQ θ 2 ∧ tanhProtoQ θ 2 ≤ 24389 / 25000) := by
  have hm := tanh_box_protoMargin_tight hb
  have he0_lo := (tanh_exp_div8_bounds (x := 12681 / 100000) (by norm_num) (by norm_num)
    (lo := 1135201 / 1000000) (hi := 2) (by norm_num) (by norm_num)).1
  have he0_hi := (tanh_exp_div8_bounds (x := 368651 / 100000) (by norm_num) (by norm_num)
    (lo := 1) (hi := 39906 / 1000) (by norm_num) (by norm_num)).2
  have he1_lo := (tanh_exp_div8_bounds (x := 13767 / 100000) (by norm_num) (by norm_num)
    (lo := 114759 / 100000) (hi := 2) (by norm_num) (by norm_num)).1
  have he1_hi := (tanh_exp_div8_bounds (x := 378391 / 100000) (by norm_num) (by norm_num)
    (lo := 1) (hi := 43988 / 1000) (by norm_num) (by norm_num)).2
  have hq0_lo : 611 / 25000 ≤ tanhProtoQ θ 0 := by
    dsimp [tanhProtoQ, tanhProtoY]
    have hden : 1 + Real.exp (tanhProtoMargin θ 0) ≤ 1 + 39906 / 1000 := by
      linarith [(Real.exp_le_exp.mpr hm.1.2).trans he0_hi]
    exact (by norm_num : (611 / 25000 : ℝ) ≤ (1 + 39906 / 1000)⁻¹).trans
      (inv_anti₀ (by positivity) hden)
  have hq0_hi : tanhProtoQ θ 0 ≤ 23417 / 50000 := by
    dsimp [tanhProtoQ, tanhProtoY]
    have hden : 1 + 1135201 / 1000000 ≤ 1 + Real.exp (tanhProtoMargin θ 0) := by
      linarith [he0_lo.trans (Real.exp_le_exp.mpr hm.1.1)]
    exact (inv_anti₀ (by norm_num) hden).trans (by norm_num)
  have hq1_lo : 1111 / 50000 ≤ tanhProtoQ θ 1 := by
    dsimp [tanhProtoQ, tanhProtoY]
    have hden : 1 + Real.exp (tanhProtoMargin θ 1) ≤ 1 + 43988 / 1000 := by
      linarith [(Real.exp_le_exp.mpr hm.2.1.2).trans he1_hi]
    exact (by norm_num : (1111 / 50000 : ℝ) ≤ (1 + 43988 / 1000)⁻¹).trans
      (inv_anti₀ (by positivity) hden)
  have hq1_hi : tanhProtoQ θ 1 ≤ 11641 / 25000 := by
    dsimp [tanhProtoQ, tanhProtoY]
    have hden : 1 + 114759 / 100000 ≤ 1 + Real.exp (tanhProtoMargin θ 1) := by
      linarith [he1_lo.trans (Real.exp_le_exp.mpr hm.2.1.1)]
    exact (inv_anti₀ (by norm_num) hden).trans (by norm_num)
  have hq2_eq : tanhProtoQ θ 2 = 1 - tanhProtoQ θ 0 := by
    dsimp [tanhProtoQ, tanhProtoY]; rw [hm.2.2, Real.exp_neg]
    have hep : 0 < Real.exp (tanhProtoMargin θ 0) := Real.exp_pos _
    field_simp [hep.ne']; ring
  exact ⟨⟨hq0_lo, hq0_hi⟩, ⟨hq1_lo, hq1_hi⟩, ⟨by linarith, by linarith⟩⟩

lemma tanh_theta0_margins_and_norms :
    tanhArch.stageMarginObs 0 tanhTheta0 ≤ 386 / 1000 ∧
    tanhArch.m_noisy_of tanhTheta0 ≤ -37 / 100 ∧
    tanhArch.r_loc tanhTheta0 ≤ 9 / 100 ∧
    ‖vanillaParamsToEuclid tanhTheta0‖ ≤ 51 / 50 ∧
    tanhSeedEps ≤ tanhArch.s_pos_of 0 tanhTheta0 ∧
    tanhArch.s_pos_of 0 tanhTheta0 ≤ 1 / 10 ^ 11 := by
  have heps : 0 < tanhSeedEps ∧ tanhSeedEps ≤ 1 / 10 ^ 12 := by
    dsimp [tanhSeedEps]; constructor <;> norm_num
  have hW0 : ∀ j c : Fin 2, (tanhTheta0 0).W j c =
      if c.val = 0 then (1 / 16 : ℝ) + (if j.val = 0 then tanhSeedEps else -tanhSeedEps) else 0 :=
    fun _ _ => rfl
  have hb0 : ∀ j : Fin 2, (tanhTheta0 0).b j = 1 / 8 := fun _ => rfl
  have hW1 : ∀ c j : Fin 2, (tanhTheta0 1).W c j =
      if c.val = 0 then (1 / 2 : ℝ) else -1 / 2 := fun _ _ => rfl
  have hb1 : ∀ c : Fin 2, (tanhTheta0 1).b c = 0 := fun _ => rfl
  have hW0s : ∀ j c : Fin 2, (tanhThetaSym 0).W j c =
      if c.val = 0 then (1 / 16 : ℝ) else 0 := fun _ _ => rfl
  have hb0s : ∀ j : Fin 2, (tanhThetaSym 0).b j = 1 / 8 := fun _ => rfl
  have hW1s : ∀ c j : Fin 2, (tanhThetaSym 1).W c j =
      if c.val = 0 then (1 / 2 : ℝ) else -1 / 2 := fun _ _ => rfl
  have hb1s : ∀ c : Fin 2, (tanhThetaSym 1).b c = 0 := fun _ => rfl
  have hz0 : ∀ j : Fin 2, tanhProtoZ0 tanhTheta0 j 0 ≤ 3 / 16 + 1 / 10 ^ 12 ∧
      3 / 16 - 1 / 10 ^ 12 ≤ tanhProtoZ0 tanhTheta0 j 0 := fun j => by
    dsimp [tanhProtoZ0, tanhProtoX]; rw [hW0, hW0, hb0]
    fin_cases j <;> norm_num <;> constructor <;> linarith [heps.1, heps.2]
  have hz1 : ∀ j : Fin 2, tanhProtoZ0 tanhTheta0 j 1 ≤ 13 / 64 + 2 / 10 ^ 12 := fun j => by
    dsimp [tanhProtoZ0, tanhProtoX]; rw [hW0, hW0, hb0]
    fin_cases j <;> norm_num <;> linarith [heps.1, heps.2]
  have he00_lo := (tanh_exp_div8_bounds (x := 2 * (3 / 16 - 1 / 10 ^ 12 : ℝ)) (by norm_num)
    (by norm_num) (lo := 14549 / 10000) (hi := 2) (by norm_num) (by norm_num)).1
  have he00_hi := (tanh_exp_div8_bounds (x := 2 * (3 / 16 + 1 / 10 ^ 12 : ℝ)) (by norm_num)
    (by norm_num) (lo := 1) (hi := 14551 / 10000) (by norm_num) (by norm_num)).2
  have he01_hi := (tanh_exp_div8_bounds (x := 2 * (13 / 64 + 2 / 10 ^ 12 : ℝ)) (by norm_num)
    (by norm_num) (lo := 1) (hi := 15013 / 10000) (by norm_num) (by norm_num)).2
  have hh0 : ∀ j : Fin 2, 1853 / 10000 ≤ tanhProtoH0 tanhTheta0 j 0 ∧
      tanhProtoH0 tanhTheta0 j 0 ≤ 1854 / 10000 := fun j =>
    tanh_bounds_of_z_iv (by linarith [(hz0 j).2]) (by linarith [(hz0 j).1])
      (he00_lo.trans (Real.exp_le_exp.mpr (by linarith [(hz0 j).2])))
      ((Real.exp_le_exp.mpr (by linarith [(hz0 j).1])).trans he00_hi)
      (by norm_num) (by norm_num) (by norm_num)
  have hh1 : ∀ j : Fin 2, tanhProtoH0 tanhTheta0 j 1 ≤ 2005 / 10000 := fun j => by
    have hz1_pos : 0 ≤ tanhProtoZ0 tanhTheta0 j 1 := by
      dsimp [tanhProtoZ0, tanhProtoX]; rw [hW0, hW0, hb0]
      fin_cases j <;> norm_num <;> linarith [heps.1, heps.2]
    exact (tanh_bounds_of_z_iv (lo := 0) hz1_pos (by linarith [hz1 j])
      (Real.one_le_exp (by linarith : 0 ≤ 2 * tanhProtoZ0 tanhTheta0 j 1))
      ((Real.exp_le_exp.mpr (by linarith [hz1 j])).trans he01_hi)
      zero_lt_one (by norm_num) (by norm_num)).2
  have hd : ∀ j : Fin 2, tanhReadoutDiff tanhTheta0 j = 1 := fun j => by
    dsimp [tanhReadoutDiff]; rw [hW1, hW1]; norm_num
  have hm0_lo : 3706 / 10000 ≤ tanhProtoMargin tanhTheta0 0 := by
    dsimp [tanhProtoMargin]; rw [hd 0, hd 1, hb1, hb1]; linarith [(hh0 0).1, (hh0 1).1]
  have hm0_hi : tanhProtoMargin tanhTheta0 0 ≤ 3708 / 10000 := by
    dsimp [tanhProtoMargin]; rw [hd 0, hd 1, hb1, hb1]; linarith [(hh0 0).2, (hh0 1).2]
  have hm1_hi : tanhProtoMargin tanhTheta0 1 ≤ 401 / 1000 := by
    dsimp [tanhProtoMargin]; rw [hd 0, hd 1, hb1, hb1]; linarith [hh1 0, hh1 1]
  have hr_loc : tanhArch.r_loc tanhTheta0 ≤ 9 / 100 := by
    dsimp [VanillaStageArchitecture.r_loc, vanillaWeightSubFrobNorm, tanhArch]
    rw [Finset.sum_singleton, Real.sqrt_le_left (by norm_num)]
    simp only [Fin.sum_univ_two]
    change (tanhTheta0 0).W 0 0 ^ 2 + (tanhTheta0 0).W 0 1 ^ 2 +
      ((tanhTheta0 0).W 1 0 ^ 2 + (tanhTheta0 0).W 1 1 ^ 2) ≤ (9 / 100) ^ 2
    rw [hW0, hW0, hW0, hW0]
    norm_num; nlinarith [heps.1, heps.2]
  have hnorm0 : ‖vanillaParamsToEuclid tanhTheta0‖ ≤ 51 / 50 := by
    rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), tanh_euclid_norm_sq_eq, tanh_sum_fin12]
    dsimp [vanillaParamsToEuclid, tanhConeIdx]
    change (tanhTheta0 0).W 0 0 ^ 2 + (tanhTheta0 0).W 1 0 ^ 2 + (tanhTheta0 0).W 0 1 ^ 2 +
      (tanhTheta0 0).W 1 1 ^ 2 + (tanhTheta0 0).b 0 ^ 2 + (tanhTheta0 0).b 1 ^ 2 +
      (tanhTheta0 1).W 0 0 ^ 2 + (tanhTheta0 1).W 0 1 ^ 2 + (tanhTheta0 1).W 1 0 ^ 2 +
      (tanhTheta0 1).W 1 1 ^ 2 + (tanhTheta0 1).b 0 ^ 2 + (tanhTheta0 1).b 1 ^ 2 ≤ (51 / 50) ^ 2
    rw [hW0, hW0, hW0, hW0, hb0, hb0, hW1, hW1, hW1, hW1, hb1, hb1]
    norm_num; nlinarith [heps.1, heps.2]
  have hs_pos_lb : tanhSeedEps ≤ tanhArch.s_pos_of 0 tanhTheta0 := by
    dsimp [VanillaStageArchitecture.s_pos_of]; simp only [tanh_arch_U0_eq]
    have hzd := (tanh_tube_z_diff_sq_le tanhTheta0 0).1
    dsimp only at hzd
    have hδ : ((tanhTheta0 0).W 0 0 - (tanhTheta0 0).W 1 0) / 2 = tanhSeedEps := by
      rw [hW0, hW0]; norm_num
    rw [hδ] at hzd
    have hsq : tanhSeedEps ^ 2 ≤
        ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid tanhTheta0)‖ ^ 2 := by
      nlinarith [sq_nonneg (((tanhTheta0 0).W 0 1 - (tanhTheta0 0).W 1 1) / 2),
        sq_nonneg (((tanhTheta0 0).b 0 - (tanhTheta0 0).b 1) / 2),
        sq_nonneg (((tanhTheta0 1).W 0 0 - (tanhTheta0 1).W 0 1) / 2),
        sq_nonneg (((tanhTheta0 1).W 1 0 - (tanhTheta0 1).W 1 1) / 2),
        sq_nonneg tanhSeedEps]
    have hrt := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq heps.1.le, Real.sqrt_sq (norm_nonneg _)] at hrt
  have hs_pos_ub : tanhArch.s_pos_of 0 tanhTheta0 ≤ 1 / 10 ^ 11 := by
    dsimp [VanillaStageArchitecture.s_pos_of]; simp only [tanh_arch_U0_eq]
    have hsym : vanillaParamsToEuclid tanhThetaSym ∈ tanhU0 := ⟨fun _ => rfl, rfl, fun _ => rfl⟩
    refine (starProjection_nearest_mem tanhU0 _ _ hsym).trans ?_
    rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), tanh_euclid_norm_sq_eq, tanh_sum_fin12]
    simp only [PiLp.sub_apply]
    dsimp [vanillaParamsToEuclid, tanhConeIdx]
    change ((tanhTheta0 0).W 0 0 - (tanhThetaSym 0).W 0 0) ^ 2 +
      ((tanhTheta0 0).W 1 0 - (tanhThetaSym 0).W 1 0) ^ 2 +
      ((tanhTheta0 0).W 0 1 - (tanhThetaSym 0).W 0 1) ^ 2 +
      ((tanhTheta0 0).W 1 1 - (tanhThetaSym 0).W 1 1) ^ 2 +
      ((tanhTheta0 0).b 0 - (tanhThetaSym 0).b 0) ^ 2 +
      ((tanhTheta0 0).b 1 - (tanhThetaSym 0).b 1) ^ 2 +
      ((tanhTheta0 1).W 0 0 - (tanhThetaSym 1).W 0 0) ^ 2 +
      ((tanhTheta0 1).W 0 1 - (tanhThetaSym 1).W 0 1) ^ 2 +
      ((tanhTheta0 1).W 1 0 - (tanhThetaSym 1).W 1 0) ^ 2 +
      ((tanhTheta0 1).W 1 1 - (tanhThetaSym 1).W 1 1) ^ 2 +
      ((tanhTheta0 1).b 0 - (tanhThetaSym 1).b 0) ^ 2 +
      ((tanhTheta0 1).b 1 - (tanhThetaSym 1).b 1) ^ 2 ≤ (1 / 10 ^ 11) ^ 2
    rw [hW0, hW0, hW0, hW0, hb0, hb0, hW1, hW1, hW1, hW1, hb1, hb1,
      hW0s, hW0s, hW0s, hW0s, hb0s, hb0s, hW1s, hW1s, hW1s, hW1s, hb1s, hb1s]
    norm_num; nlinarith [heps.1, heps.2]
  refine ⟨?_, ?_, hr_loc, hnorm0, hs_pos_lb, hs_pos_ub⟩
  · rw [tanh_stageMarginObs_eq]; linarith
  · rw [tanh_m_noisy_eq]; linarith

/-! ## Section 2: Saturation Bounds (`stageMarginObs 0 θ < 1 / 2`) -/

lemma tanh_tube_readout_diff_prod_le {θ : VanillaParams tanhSetting.model}
    (hcorr : tanhArch.StageCorridor 0 θ) (p : Fin 3) :
    |tanhReadoutDiff θ 0 * tanhProtoH0 θ 0 p - tanhReadoutDiff θ 1 * tanhProtoH0 θ 1 p| ≤
      57 / 1000 := by
  have hb := tanh_boxBounds_of_inBoxCone hcorr.2.2
  have hd0 := tanh_box_readoutDiff hb 0
  set Δ := Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid θ)
  set P := tanhU0.starProjection (vanillaParamsToEuclid θ)
  have hsym : P ∈ tanhU0 := tanhU0.starProjection_apply_mem _
  have hΔ_tube : ‖Δ‖ ≤ 1 / 100 := by
    have ht : ‖Paper.Math.DynamicEoS.orthComplProj (tanhArch.U 0) (vanillaParamsToEuclid θ)‖ ≤ 1 / 100 :=
      hcorr.2.1
    rwa [tanh_arch_U0_eq] at ht
  have hz_diff : |tanhProtoZ0 θ 0 p - tanhProtoZ0 θ 1 p| ≤ 23 / 1000 := by
    have hz_eq : tanhProtoZ0 θ 0 p - tanhProtoZ0 θ 1 p =
        (Δ ⟨0, Sum.inl (0, 0)⟩ - Δ ⟨0, Sum.inl (1, 0)⟩) * tanhProtoX p 0 +
        (Δ ⟨0, Sum.inl (0, 1)⟩ - Δ ⟨0, Sum.inl (1, 1)⟩) * tanhProtoX p 1 +
        (Δ ⟨0, Sum.inr 0⟩ - Δ ⟨0, Sum.inr 1⟩) := by
      have hw0 : P ⟨0, Sum.inl (0, 0)⟩ = P ⟨0, Sum.inl (1, 0)⟩ := hsym.1 0
      have hw1 : P ⟨0, Sum.inl (0, 1)⟩ = P ⟨0, Sum.inl (1, 1)⟩ := hsym.1 1
      have hb0 : P ⟨0, Sum.inr 0⟩ = P ⟨0, Sum.inr 1⟩ := hsym.2.1
      have hΔc : ∀ idx, Δ idx = vanillaParamsToEuclid θ idx - P idx := fun _ => rfl
      rw [hΔc, hΔc, hΔc, hΔc, hΔc, hΔc]
      change ((θ 0).W 0 0 * tanhProtoX p 0 + (θ 0).W 0 1 * tanhProtoX p 1 + (θ 0).b 0) -
          ((θ 0).W 1 0 * tanhProtoX p 0 + (θ 0).W 1 1 * tanhProtoX p 1 + (θ 0).b 1) =
        (((θ 0).W 0 0 - P ⟨0, Sum.inl (0, 0)⟩) - ((θ 0).W 1 0 - P ⟨0, Sum.inl (1, 0)⟩)) * tanhProtoX p 0 +
        (((θ 0).W 0 1 - P ⟨0, Sum.inl (0, 1)⟩) - ((θ 0).W 1 1 - P ⟨0, Sum.inl (1, 1)⟩)) * tanhProtoX p 1 +
        (((θ 0).b 0 - P ⟨0, Sum.inr 0⟩) - ((θ 0).b 1 - P ⟨0, Sum.inr 1⟩))
      rw [hw0, hw1, hb0]; ring
    have hx_sq : tanhProtoX p 0 ^ 2 + tanhProtoX p 1 ^ 2 + 1 ≤ 260 / 100 := by
      dsimp [tanhProtoX]; split_ifs <;> simp only [Matrix.cons_val_zero, Matrix.cons_val_one] <;> norm_num
    have hΔ_sq : Δ ⟨0, Sum.inl (0, 0)⟩ ^ 2 + Δ ⟨0, Sum.inl (1, 0)⟩ ^ 2 +
        Δ ⟨0, Sum.inl (0, 1)⟩ ^ 2 + Δ ⟨0, Sum.inl (1, 1)⟩ ^ 2 +
        Δ ⟨0, Sum.inr 0⟩ ^ 2 + Δ ⟨0, Sum.inr 1⟩ ^ 2 ≤ ‖Δ‖ ^ 2 := by
      rw [tanh_euclid_norm_sq_eq]; simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero]
      dsimp [tanhConeIdx]
      have htail : 0 ≤ Δ ⟨1, Sum.inl (0, 0)⟩ ^ 2 + Δ ⟨1, Sum.inl (0, 1)⟩ ^ 2 +
          Δ ⟨1, Sum.inl (1, 0)⟩ ^ 2 + Δ ⟨1, Sum.inl (1, 1)⟩ ^ 2 +
          Δ ⟨1, Sum.inr 0⟩ ^ 2 + Δ ⟨1, Sum.inr 1⟩ ^ 2 := by positivity
      linarith
    have hcs : (tanhProtoZ0 θ 0 p - tanhProtoZ0 θ 1 p) ^ 2 ≤ (23 / 10 : ℝ) ^ 2 * ‖Δ‖ ^ 2 := by
      rw [hz_eq]
      have hsq : ((Δ ⟨0, Sum.inl (0, 0)⟩ - Δ ⟨0, Sum.inl (1, 0)⟩) * tanhProtoX p 0 +
          (Δ ⟨0, Sum.inl (0, 1)⟩ - Δ ⟨0, Sum.inl (1, 1)⟩) * tanhProtoX p 1 +
          (Δ ⟨0, Sum.inr 0⟩ - Δ ⟨0, Sum.inr 1⟩)) ^ 2 ≤
          2 * (tanhProtoX p 0 ^ 2 + tanhProtoX p 1 ^ 2 + 1) *
            (Δ ⟨0, Sum.inl (0, 0)⟩ ^ 2 + Δ ⟨0, Sum.inl (1, 0)⟩ ^ 2 +
             Δ ⟨0, Sum.inl (0, 1)⟩ ^ 2 + Δ ⟨0, Sum.inl (1, 1)⟩ ^ 2 +
             Δ ⟨0, Sum.inr 0⟩ ^ 2 + Δ ⟨0, Sum.inr 1⟩ ^ 2) := by
        nlinarith [sq_nonneg ((Δ ⟨0, Sum.inl (0, 0)⟩ + Δ ⟨0, Sum.inl (1, 0)⟩)),
          sq_nonneg ((Δ ⟨0, Sum.inl (0, 1)⟩ + Δ ⟨0, Sum.inl (1, 1)⟩)),
          sq_nonneg ((Δ ⟨0, Sum.inr 0⟩ + Δ ⟨0, Sum.inr 1⟩)),
          sq_nonneg ((Δ ⟨0, Sum.inl (0, 0)⟩ - Δ ⟨0, Sum.inl (1, 0)⟩) * tanhProtoX p 1 -
            (Δ ⟨0, Sum.inl (0, 1)⟩ - Δ ⟨0, Sum.inl (1, 1)⟩) * tanhProtoX p 0),
          sq_nonneg ((Δ ⟨0, Sum.inl (0, 0)⟩ - Δ ⟨0, Sum.inl (1, 0)⟩) -
            (Δ ⟨0, Sum.inr 0⟩ - Δ ⟨0, Sum.inr 1⟩) * tanhProtoX p 0),
          sq_nonneg ((Δ ⟨0, Sum.inl (0, 1)⟩ - Δ ⟨0, Sum.inl (1, 1)⟩) -
            (Δ ⟨0, Sum.inr 0⟩ - Δ ⟨0, Sum.inr 1⟩) * tanhProtoX p 1)]
      nlinarith [sq_nonneg ‖Δ‖]
    have hrt := Real.sqrt_le_sqrt hcs
    rw [Real.sqrt_sq_eq_abs, show (23 / 10 : ℝ) ^ 2 * ‖Δ‖ ^ 2 = (23 / 10 * ‖Δ‖) ^ 2 by ring,
      Real.sqrt_sq (by positivity)] at hrt
    linarith
  have hd_diff : |tanhReadoutDiff θ 0 - tanhReadoutDiff θ 1| ≤ 1 / 50 := by
    have hd_eq : tanhReadoutDiff θ 0 - tanhReadoutDiff θ 1 =
        Δ ⟨1, Sum.inl (0, 0)⟩ - Δ ⟨1, Sum.inl (0, 1)⟩ - Δ ⟨1, Sum.inl (1, 0)⟩ + Δ ⟨1, Sum.inl (1, 1)⟩ := by
      have hw0 : P ⟨1, Sum.inl (0, 0)⟩ = P ⟨1, Sum.inl (0, 1)⟩ := hsym.2.2 0
      have hw1 : P ⟨1, Sum.inl (1, 0)⟩ = P ⟨1, Sum.inl (1, 1)⟩ := hsym.2.2 1
      have hΔc : ∀ idx, Δ idx = vanillaParamsToEuclid θ idx - P idx := fun _ => rfl
      rw [hΔc, hΔc, hΔc, hΔc]
      change ((θ 1).W 0 0 - (θ 1).W 1 0) - ((θ 1).W 0 1 - (θ 1).W 1 1) =
        ((θ 1).W 0 0 - P ⟨1, Sum.inl (0, 0)⟩) - ((θ 1).W 0 1 - P ⟨1, Sum.inl (0, 1)⟩) -
          ((θ 1).W 1 0 - P ⟨1, Sum.inl (1, 0)⟩) + ((θ 1).W 1 1 - P ⟨1, Sum.inl (1, 1)⟩)
      rw [hw0, hw1]; ring
    have hsum_sq : (tanhReadoutDiff θ 0 - tanhReadoutDiff θ 1) ^ 2 ≤ 4 * ‖Δ‖ ^ 2 := by
      rw [hd_eq, tanh_euclid_norm_sq_eq]; simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, add_zero]
      dsimp [tanhConeIdx]
      nlinarith [sq_nonneg (Δ ⟨1, Sum.inl (0, 0)⟩ + Δ ⟨1, Sum.inl (0, 1)⟩),
        sq_nonneg (Δ ⟨1, Sum.inl (1, 0)⟩ + Δ ⟨1, Sum.inl (1, 1)⟩),
        sq_nonneg ((Δ ⟨1, Sum.inl (0, 0)⟩ - Δ ⟨1, Sum.inl (0, 1)⟩) +
          (Δ ⟨1, Sum.inl (1, 0)⟩ - Δ ⟨1, Sum.inl (1, 1)⟩))]
    have hrt := Real.sqrt_le_sqrt hsum_sq
    rw [Real.sqrt_sq_eq_abs, show (4 : ℝ) * ‖Δ‖ ^ 2 = (2 * ‖Δ‖) ^ 2 by ring,
      Real.sqrt_sq (by positivity)] at hrt
    linarith
  have hh_lip : |tanhProtoH0 θ 0 p - tanhProtoH0 θ 1 p| ≤ 23 / 1000 :=
    (witness_tanh_one_lip _ _).trans hz_diff
  have hh1_abs : |tanhProtoH0 θ 1 p| ≤ 1 := (witness_tanh_abs_lt_one _).le
  have hd0_abs : |tanhReadoutDiff θ 0| ≤ 101 / 64 := abs_le.mpr ⟨by linarith [hd0.1], hd0.2⟩
  rw [show tanhReadoutDiff θ 0 * tanhProtoH0 θ 0 p - tanhReadoutDiff θ 1 * tanhProtoH0 θ 1 p =
      tanhReadoutDiff θ 0 * (tanhProtoH0 θ 0 p - tanhProtoH0 θ 1 p) +
      (tanhReadoutDiff θ 0 - tanhReadoutDiff θ 1) * tanhProtoH0 θ 1 p by ring]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul]
  nlinarith [mul_le_mul hd0_abs hh_lip (abs_nonneg _) (by norm_num),
    mul_le_mul hd_diff hh1_abs (abs_nonneg _) (by norm_num)]

end
end
end Paper.CoherentFitting
