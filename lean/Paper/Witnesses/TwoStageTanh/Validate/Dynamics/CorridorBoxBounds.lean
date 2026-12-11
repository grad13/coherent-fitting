module

public import Paper.Witnesses.TwoStageTanh.Validate.Corridor.CorridorAnalyticBounds
public import Paper.Witnesses.Common.Algebra.TanhBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Validate.Dynamics.CorridorBoxBounds

Proves tight `Real.exp` / `Real.tanh` helpers, `ts_tanh_second_order_half_sq`,
`ts_theta0_margins`, the corridor stage entry margin floor `ts_hm_entry`, and the
pre-saturation hidden activation/derivative bounds `ts_sat_h01_s01_bounds` for `tsArch`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Elementary `exp` / `tanh` Helpers & Second-Order Bound -/

lemma ts_dyn_exp_lb10 {x : ℝ} (hx : 0 ≤ x) :
    1 + x + x ^ 2 / 2 + x ^ 3 / 6 + x ^ 4 / 24 + x ^ 5 / 120 + x ^ 6 / 720 +
      x ^ 7 / 5040 + x ^ 8 / 40320 + x ^ 9 / 362880 ≤ Real.exp x := by
  have hs := Real.sum_le_exp_of_nonneg hx 10
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_one] at hs
  norm_num [Nat.factorial] at hs
  linarith

lemma ts_dyn_exp_ub6 {x : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1) :
    Real.exp x ≤ 1 + x + x ^ 2 / 2 + x ^ 3 / 6 + x ^ 4 / 24 + x ^ 5 / 120 +
      7 * x ^ 6 / 4320 := by
  have hb := Real.exp_bound (x := x) (by rw [abs_of_nonneg hx0]; exact hx1) (n := 6) (by norm_num)
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_one] at hb
  have hhb := (abs_le.mp hb).2
  rw [abs_of_nonneg hx0] at hhb
  norm_num [Nat.factorial] at hhb
  linarith

lemma ts_dyn_exp_ub16 {z mid cap : ℝ} (hz0 : 0 ≤ z) (hz1 : z / 16 ≤ 1)
    (hmid : 1 + (z / 16) + (z / 16) ^ 2 / 2 + (z / 16) ^ 3 / 6 + (z / 16) ^ 4 / 24 +
      (z / 16) ^ 5 / 120 + (z / 16) ^ 6 / 720 + (z / 16) ^ 7 / 5040 +
      (z / 16) ^ 8 / 35840 ≤ mid)
    (hcap : mid ^ 16 ≤ cap) : Real.exp z ≤ cap := by
  have hx0 : 0 ≤ z / 16 := by positivity
  have hb := Real.exp_bound (x := z / 16) (by rw [abs_of_nonneg hx0]; exact hz1) (n := 8) (by norm_num)
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_one] at hb
  have hhb := (abs_le.mp hb).2
  rw [abs_of_nonneg hx0] at hhb
  norm_num [Nat.factorial] at hhb
  have hexp : Real.exp (z / 16) ≤ mid := by linarith
  rw [show z = (16 : ℕ) * (z / 16) by ring, Real.exp_nat_mul]
  exact (pow_le_pow_left₀ (Real.exp_pos _).le hexp 16).trans hcap

lemma ts_dyn_tanh_bounds_of_z_iv {z lo hi elo ehi : ℝ}
    (he_lo : elo ≤ Real.exp (2 * z)) (he_hi : Real.exp (2 * z) ≤ ehi)
    (helo_pos : 0 < elo) (hlo : lo ≤ (elo - 1) / (elo + 1)) (hhi : (ehi - 1) / (ehi + 1) ≤ hi) :
    lo ≤ Real.tanh z ∧ Real.tanh z ≤ hi := by
  rw [witness_tanh_eq_exp2]
  have hehi_pos : 0 < ehi := lt_of_lt_of_le (Real.exp_pos _) he_hi
  have h1 : (elo - 1) / (elo + 1) ≤ (Real.exp (2 * z) - 1) / (Real.exp (2 * z) + 1) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
  have h2 : (Real.exp (2 * z) - 1) / (Real.exp (2 * z) + 1) ≤ (ehi - 1) / (ehi + 1) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
  exact ⟨hlo.trans h1, h2.trans hhi⟩

lemma ts_tanh_second_order_half_sq (z z' : ℝ) :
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

/-! ## Section 2: Initial Margins (`tsTheta0`) -/

lemma ts_theta0_margins :
    tsArch.stageMarginObs 0 tsTheta0 ≤ 88 / 100 ∧
    tsArch.stageMarginObs 1 tsTheta0 ≤ 88 / 100 ∧
    tsArch.m_noisy_of tsTheta0 ≤ -698844909 / 800000000 := by
  have heps : 0 < tsSeedEps ∧ tsSeedEps ≤ 1 / 10 ^ 12 := by
    dsimp [tsSeedEps]; constructor <;> norm_num
  have hz0 : ∀ j : Fin 4, j.val < 2 →
      243 / 1024 - (81 / 64 : ℝ) * (1 / 10 ^ 12) ≤ tsProtoZ0 tsTheta0 j 0 ∧
      tsProtoZ0 tsTheta0 j 0 ≤ 243 / 1024 + (81 / 64 : ℝ) * (1 / 10 ^ 12) := by
    intro j hj
    fin_cases j
    · dsimp [tsProtoZ0, tsProtoX, tsTheta0]
      norm_num; constructor <;> linarith [heps.1, heps.2]
    · dsimp [tsProtoZ0, tsProtoX, tsTheta0]
      norm_num; constructor <;> linarith [heps.1, heps.2]
    · exact absurd hj (by decide)
    · exact absurd hj (by decide)
  have he0_lo : (16073861894 / 10000000000 : ℝ) ≤
      Real.exp (2 * (243 / 1024 - (81 / 64 : ℝ) * (1 / 10 ^ 12))) :=
    le_trans (by norm_num) (ts_dyn_exp_lb10 (by norm_num))
  have he0_hi : Real.exp (2 * (243 / 1024 + (81 / 64 : ℝ) * (1 / 10 ^ 12))) ≤
      (160739 / 100000 : ℝ) :=
    (ts_dyn_exp_ub6 (by norm_num) (by norm_num)).trans (by norm_num)
  have hh0 : ∀ j : Fin 4, j.val < 2 →
      (2329483035 / 10000000000 : ℝ) ≤ tsProtoH0 tsTheta0 j 0 ∧
      tsProtoH0 tsTheta0 j 0 ≤ (233 / 1000 : ℝ) := fun j hj =>
    ts_dyn_tanh_bounds_of_z_iv
      (he0_lo.trans (Real.exp_le_exp.mpr (by linarith [(hz0 j hj).1])))
      ((Real.exp_le_exp.mpr (by linarith [(hz0 j hj).2])).trans he0_hi)
      (by norm_num) (by norm_num) (by norm_num)
  have hm_eq : tsProtoMargin tsTheta0 0 2 0 =
      (15 / 8 : ℝ) * (tsProtoH0 tsTheta0 0 0 + tsProtoH0 tsTheta0 1 0) := by
    dsimp [tsProtoMargin, tsReadoutDiff, tsTheta0]
    rw [Fin.sum_univ_four]
    norm_num; ring
  have hm1_eq : tsProtoMargin tsTheta0 0 1 0 = tsProtoMargin tsTheta0 0 2 0 := by
    dsimp [tsProtoMargin, tsReadoutDiff, tsTheta0]
  have h00 := hh0 0 (by decide)
  have h01 := hh0 1 (by decide)
  have habs0 := (abs_le.mp (ts_stageMarginObs_0_sub_abs_le (ts_hθ0_corridor 0).2.1)).2
  refine ⟨?_, ?_, ?_⟩
  · linarith [habs0, h00.2, h01.2]
  · rw [ts_stageMarginObs_1_eq, hm1_eq, hm_eq]; linarith [h00.2, h01.2]
  · rw [(ts_m_noisy_eq tsTheta0).2, hm_eq]; linarith [h00.1, h01.1]

/-! ## Section 3: Box Entry Margins (`ts_hm_entry`) & Saturation Bounds (`ts_sat_h01_s01_bounds`) -/

private lemma ts_box_h01_p0_lb {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ)
    (j : Fin 4) (hj : j.val < 2) :
    (1675192204 / 10000000000 : ℝ) ≤ tsProtoH0 θ j 0 := by
  have hzj := (ts_box_protoZ0 hb j).1
  simp only [hj, ↓reduceIte] at hzj
  have he_lo : (14024578694 / 10000000000 : ℝ) ≤ Real.exp (2 * (11083 / 65536)) :=
    le_trans (by norm_num) (ts_dyn_exp_lb10 (by norm_num))
  have he_exp : (14024578694 / 10000000000 : ℝ) ≤ Real.exp (2 * tsProtoZ0 θ j 0) :=
    he_lo.trans (Real.exp_le_exp.mpr (by linarith [hzj.1.1]))
  dsimp [tsProtoH0]; rw [witness_tanh_eq_exp2]
  have h1 : (14024578694 / 10000000000 - 1 : ℝ) / (14024578694 / 10000000000 + 1) ≤
      (Real.exp (2 * tsProtoZ0 θ j 0) - 1) / (Real.exp (2 * tsProtoZ0 θ j 0) + 1) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
  exact le_trans (by norm_num) h1

private lemma ts_box_h23_p0_bounds {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ)
    (j : Fin 4) (hj : 2 ≤ j.val) :
    (0 : ℝ) ≤ tsProtoH0 θ j 0 ∧ tsProtoH0 θ j 0 ≤ (48906317 / 100000000 : ℝ) := by
  have hzj := (ts_box_protoZ0 hb j).1
  simp only [show ¬j.val < 2 by omega, ↓reduceIte] at hzj
  have he_hi : Real.exp (2 * (70101 / 131072 : ℝ)) ≤ 291437819 / 100000000 :=
    ts_dyn_exp_ub16 (mid := 106913887 / 100000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hbd : (0 : ℝ) ≤ tsProtoH0 θ j 0 ∧ tsProtoH0 θ j 0 ≤ 48906317 / 100000000 :=
    ts_dyn_tanh_bounds_of_z_iv
      (Real.one_le_exp (by linarith [hzj.1.1] : 0 ≤ 2 * tsProtoZ0 θ j 0))
      ((Real.exp_le_exp.mpr (by linarith [hzj.1.2])).trans he_hi)
      zero_lt_one (by norm_num) (by norm_num)
  exact hbd

private lemma ts_neg_mul_pos_lb {d h d_lo h_hi : ℝ}
    (hd : d_lo ≤ d) (hh0 : 0 ≤ h) (hh1 : h ≤ h_hi) (hd0 : d_lo ≤ 0) :
    d_lo * h_hi ≤ d * h := by
  nlinarith

private lemma ts_protoMargin_p0_lb_of_bounds {θ : VanillaParams tsSetting.model}
    (hb : TsBoxBounds θ) (neg : Fin 3) {d01_lo d23_lo db1_lo : ℝ}
    (hd01 : ∀ j : Fin 4, j.val < 2 → d01_lo ≤ tsReadoutDiff θ 0 neg j)
    (hd23 : ∀ j : Fin 4, 2 ≤ j.val → d23_lo ≤ tsReadoutDiff θ 0 neg j)
    (hd23_np : d23_lo ≤ 0) (hdb1 : db1_lo ≤ (θ 1).b 0 - (θ 1).b neg) :
    d01_lo * (tsProtoH0 θ 0 0 + tsProtoH0 θ 1 0) +
      2 * d23_lo * (48906317 / 100000000 : ℝ) + db1_lo ≤ tsProtoMargin θ 0 neg 0 := by
  have hh0 := ts_box_h01_p0_lb hb 0 (by decide)
  have hh1 := ts_box_h01_p0_lb hb 1 (by decide)
  have hh2 := ts_box_h23_p0_bounds hb 2 (by decide)
  have hh3 := ts_box_h23_p0_bounds hb 3 (by decide)
  have h0 : d01_lo * tsProtoH0 θ 0 0 ≤ tsReadoutDiff θ 0 neg 0 * tsProtoH0 θ 0 0 :=
    mul_le_mul_of_nonneg_right (hd01 0 (by decide)) (by linarith)
  have h1 : d01_lo * tsProtoH0 θ 1 0 ≤ tsReadoutDiff θ 0 neg 1 * tsProtoH0 θ 1 0 :=
    mul_le_mul_of_nonneg_right (hd01 1 (by decide)) (by linarith)
  have h2 : d23_lo * (48906317 / 100000000 : ℝ) ≤ tsReadoutDiff θ 0 neg 2 * tsProtoH0 θ 2 0 :=
    ts_neg_mul_pos_lb (hd23 2 (by decide)) hh2.1 hh2.2 hd23_np
  have h3 : d23_lo * (48906317 / 100000000 : ℝ) ≤ tsReadoutDiff θ 0 neg 3 * tsProtoH0 θ 3 0 :=
    ts_neg_mul_pos_lb (hd23 3 (by decide)) hh3.1 hh3.2 hd23_np
  dsimp [tsProtoMargin]; rw [Fin.sum_univ_four]
  linarith

lemma ts_hm_entry (s : Fin 2) (θ : VanillaParams tsSetting.model)
    (hcorr : tsArch.StageCorridor s θ) :
    (if s.val = 0 then (148140067 / 250000000 : ℝ) else (148061749 / 250000000 : ℝ)) ≤
      tsArch.stageMarginObs s θ := by
  have hb := ts_boxBounds_of_inBoxCone hcorr.2.2
  have hh0 := ts_box_h01_p0_lb hb 0 (by decide)
  have hh1 := ts_box_h01_p0_lb hb 1 (by decide)
  rcases witness_fin2_cases s with rfl | rfl
  · simp only [Fin.val_zero, ↓reduceIte]
    have hm_lb := ts_protoMargin_p0_lb_of_bounds hb 2 (d01_lo := 3797 / 2048) (d23_lo := -5 / 512)
      (db1_lo := -39 / 4096 - 39 / 4096)
      (fun k hk => by dsimp [tsReadoutDiff]; linarith [hb.hW1_0_01 k hk, hb.hW1_2_01 k hk])
      (fun k hk => by dsimp [tsReadoutDiff]; linarith [hb.hW1_0_23 k hk, hb.hW1_2_23 k hk])
      (by norm_num) (by linarith [hb.hb1_0, hb.hb1_2])
    have habs := (abs_le.mp (ts_stageMarginObs_0_sub_abs_le hcorr.2.1)).1
    linarith
  · simp only [Fin.val_one, one_ne_zero, ↓reduceIte]
    have hm_lb := ts_protoMargin_p0_lb_of_bounds hb 1 (d01_lo := 7593 / 4096) (d23_lo := -41 / 4096)
      (db1_lo := -39 / 4096 - 39 / 4096)
      (fun k hk => by dsimp [tsReadoutDiff]; linarith [hb.hW1_0_01 k hk, hb.hW1_1_01 k hk])
      (fun k hk => by dsimp [tsReadoutDiff]; linarith [hb.hW1_0_23 k hk, hb.hW1_1_23 k hk])
      (by norm_num) (by linarith [hb.hb1_0, hb.hb1_1])
    rw [ts_stageMarginObs_1_eq]
    linarith

lemma ts_sat_h01_s01_bounds (s : Fin 2) {θ : VanillaParams tsSetting.model}
    (hcorr : tsArch.StageCorridor s θ) (hm : tsArch.stageMarginObs s θ < 39 / 40)
    (j : Fin 4) (hj : j.val < 2) :
    (8375961 / 50000000 : ℝ) ≤ tsProtoH0 θ j 0 ∧
    tsProtoH0 θ j 0 ≤ (if s.val = 0 then (373797 / 1000000 : ℝ) else (186997 / 500000 : ℝ)) ∧
    (if s.val = 0 then (860275802791 / 1000000000000 : ℝ) else (215032121991 / 250000000000 : ℝ)) ≤
      tsProtoS0 θ j 0 := by
  have hb := ts_boxBounds_of_inBoxCone hcorr.2.2
  have hh0 := ts_box_h01_p0_lb hb 0 (by decide)
  have hh1 := ts_box_h01_p0_lb hb 1 (by decide)
  have hlo : (8375961 / 50000000 : ℝ) ≤ tsProtoH0 θ j 0 :=
    (by norm_num : (8375961 / 50000000 : ℝ) ≤ 1675192204 / 10000000000).trans (ts_box_h01_p0_lb hb j hj)
  have hj01 : j = 0 ∨ j = 1 := by fin_cases j <;> simp_all
  rcases witness_fin2_cases s with rfl | rfl
  · simp only [Fin.val_zero, ↓reduceIte]
    have hm_lb := ts_protoMargin_p0_lb_of_bounds hb 2 (d01_lo := 3797 / 2048) (d23_lo := -5 / 512)
      (db1_lo := -39 / 4096 - 39 / 4096)
      (fun k hk => by dsimp [tsReadoutDiff]; linarith [hb.hW1_0_01 k hk, hb.hW1_2_01 k hk])
      (fun k hk => by dsimp [tsReadoutDiff]; linarith [hb.hW1_0_23 k hk, hb.hW1_2_23 k hk])
      (by norm_num) (by linarith [hb.hb1_0, hb.hb1_2])
    have habs := (abs_le.mp (ts_stageMarginObs_0_sub_abs_le hcorr.2.1)).1
    have hhi : tsProtoH0 θ j 0 ≤ 373797 / 1000000 := by
      rcases hj01 with rfl | rfl <;> linarith
    refine ⟨hlo, hhi, ?_⟩
    have hsq : (tsProtoH0 θ j 0) ^ 2 ≤ (373797 / 1000000 : ℝ) ^ 2 := sq_le_sq' (by linarith) hhi
    dsimp [tsProtoS0]; linarith
  · simp only [Fin.val_one, one_ne_zero, ↓reduceIte]
    have hm_lb := ts_protoMargin_p0_lb_of_bounds hb 1 (d01_lo := 7593 / 4096) (d23_lo := -41 / 4096)
      (db1_lo := -39 / 4096 - 39 / 4096)
      (fun k hk => by dsimp [tsReadoutDiff]; linarith [hb.hW1_0_01 k hk, hb.hW1_1_01 k hk])
      (fun k hk => by dsimp [tsReadoutDiff]; linarith [hb.hW1_0_23 k hk, hb.hW1_1_23 k hk])
      (by norm_num) (by linarith [hb.hb1_0, hb.hb1_1])
    rw [ts_stageMarginObs_1_eq] at hm
    have hhi : tsProtoH0 θ j 0 ≤ 186997 / 500000 := by
      rcases hj01 with rfl | rfl <;> linarith
    refine ⟨hlo, hhi, ?_⟩
    have hsq : (tsProtoH0 θ j 0) ^ 2 ≤ (186997 / 500000 : ℝ) ^ 2 := sq_le_sq' (by linarith) hhi
    dsimp [tsProtoS0]; linarith

end
end
end Paper.CoherentFitting
