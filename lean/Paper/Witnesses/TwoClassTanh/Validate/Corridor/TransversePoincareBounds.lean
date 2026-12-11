module

public import Paper.Witnesses.TwoClassTanh.Validate.Corridor.CorridorAnalyticBounds
public import Paper.Witnesses.Common.TwoLayer.CompleteGraphPoincare
public import Paper.Witnesses.Common.Smoothness.LogitDerivatives
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Validate.Corridor.TransversePoincareBounds — Transverse & Prototype-Pair Bounds

Helper lemmas for `SupremumBounds`: transverse projection Lipschitz bound on `StageCorridor`
(`tanh_orthCompl_grad_mul_bound`) and clean prototype-pair difference bound (`tanh_proto01_grad_diff_le`)
for double-suppression Poincaré caps.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma tanh_tube_z_diff_sq_le (θ : VanillaParams tanhSetting.model) (p : Fin 3) :
    let Δ := Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid θ)
    let δW0 := ((θ 0).W 0 0 - (θ 0).W 1 0) / 2
    let δW1 := ((θ 0).W 0 1 - (θ 0).W 1 1) / 2
    let δb0 := ((θ 0).b 0 - (θ 0).b 1) / 2
    let δd0 := ((θ 1).W 0 0 - (θ 1).W 0 1) / 2
    let δd1 := ((θ 1).W 1 0 - (θ 1).W 1 1) / 2
    2 * (δW0 ^ 2 + δW1 ^ 2 + δb0 ^ 2 + δd0 ^ 2 + δd1 ^ 2) ≤ ‖Δ‖ ^ 2 ∧
    (tanhProtoZ0 θ 0 p - tanhProtoZ0 θ 1 p) ^ 2 ≤
      4 * (1 + (tanhProtoX p 0) ^ 2 + (tanhProtoX p 1) ^ 2) * (δW0 ^ 2 + δW1 ^ 2 + δb0 ^ 2) := by
  intro Δ δW0 δW1 δb0 δd0 δd1
  have hu := tanhU0.starProjection_apply_mem (vanillaParamsToEuclid θ)
  have h2ab : ∀ a b : ℝ, 2 * ((a - b) / 2) ^ 2 ≤ a ^ 2 + b ^ 2 := fun a b => by nlinarith [sq_nonneg (a + b)]
  have hΔ_sq : 2 * (δW0 ^ 2 + δW1 ^ 2 + δb0 ^ 2 + δd0 ^ 2 + δd1 ^ 2) ≤ ‖Δ‖ ^ 2 := by
    set P : VanillaParamSpace tanhSetting.model := tanhU0.starProjection (vanillaParamsToEuclid θ)
    have hΔc : ∀ idx, Δ idx = vanillaParamsToEuclid θ idx - P idx := fun _ => rfl
    have heq : δW0 = (Δ ⟨0, Sum.inl (0, 0)⟩ - Δ ⟨0, Sum.inl (1, 0)⟩) / 2 ∧
        δW1 = (Δ ⟨0, Sum.inl (0, 1)⟩ - Δ ⟨0, Sum.inl (1, 1)⟩) / 2 ∧
        δb0 = (Δ ⟨0, Sum.inr 0⟩ - Δ ⟨0, Sum.inr 1⟩) / 2 ∧
        δd0 = (Δ ⟨1, Sum.inl (0, 0)⟩ - Δ ⟨1, Sum.inl (0, 1)⟩) / 2 ∧
        δd1 = (Δ ⟨1, Sum.inl (1, 0)⟩ - Δ ⟨1, Sum.inl (1, 1)⟩) / 2 := by
      refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [hΔc]
      · have hp : P ⟨0, Sum.inl (0, 0)⟩ = P ⟨0, Sum.inl (1, 0)⟩ := hu.1 0
        have ha : vanillaParamsToEuclid θ ⟨0, Sum.inl (0, 0)⟩ = (θ 0).W 0 0 := rfl
        have hb : vanillaParamsToEuclid θ ⟨0, Sum.inl (1, 0)⟩ = (θ 0).W 1 0 := rfl
        rw [ha, hb, hp]; dsimp [δW0]; ring
      · have hp : P ⟨0, Sum.inl (0, 1)⟩ = P ⟨0, Sum.inl (1, 1)⟩ := hu.1 1
        have ha : vanillaParamsToEuclid θ ⟨0, Sum.inl (0, 1)⟩ = (θ 0).W 0 1 := rfl
        have hb : vanillaParamsToEuclid θ ⟨0, Sum.inl (1, 1)⟩ = (θ 0).W 1 1 := rfl
        rw [ha, hb, hp]; dsimp [δW1]; ring
      · have hp : P ⟨0, Sum.inr 0⟩ = P ⟨0, Sum.inr 1⟩ := hu.2.1
        have ha : vanillaParamsToEuclid θ ⟨0, Sum.inr 0⟩ = (θ 0).b 0 := rfl
        have hb : vanillaParamsToEuclid θ ⟨0, Sum.inr 1⟩ = (θ 0).b 1 := rfl
        rw [ha, hb, hp]; dsimp [δb0]; ring
      · have hp : P ⟨1, Sum.inl (0, 0)⟩ = P ⟨1, Sum.inl (0, 1)⟩ := hu.2.2 0
        have ha : vanillaParamsToEuclid θ ⟨1, Sum.inl (0, 0)⟩ = (θ 1).W 0 0 := rfl
        have hb : vanillaParamsToEuclid θ ⟨1, Sum.inl (0, 1)⟩ = (θ 1).W 0 1 := rfl
        rw [ha, hb, hp]; dsimp [δd0]; ring
      · have hp : P ⟨1, Sum.inl (1, 0)⟩ = P ⟨1, Sum.inl (1, 1)⟩ := hu.2.2 1
        have ha : vanillaParamsToEuclid θ ⟨1, Sum.inl (1, 0)⟩ = (θ 1).W 1 0 := rfl
        have hb : vanillaParamsToEuclid θ ⟨1, Sum.inl (1, 1)⟩ = (θ 1).W 1 1 := rfl
        rw [ha, hb, hp]; dsimp [δd1]; ring
    rw [heq.1, heq.2.1, heq.2.2.1, heq.2.2.2.1, heq.2.2.2.2, tanh_euclid_norm_sq_eq, tanh_sum_fin12]
    dsimp [tanhConeIdx]
    nlinarith [h2ab (Δ ⟨0, Sum.inl (0, 0)⟩) (Δ ⟨0, Sum.inl (1, 0)⟩),
      h2ab (Δ ⟨0, Sum.inl (0, 1)⟩) (Δ ⟨0, Sum.inl (1, 1)⟩),
      h2ab (Δ ⟨0, Sum.inr 0⟩) (Δ ⟨0, Sum.inr 1⟩),
      h2ab (Δ ⟨1, Sum.inl (0, 0)⟩) (Δ ⟨1, Sum.inl (0, 1)⟩),
      h2ab (Δ ⟨1, Sum.inl (1, 0)⟩) (Δ ⟨1, Sum.inl (1, 1)⟩),
      sq_nonneg (Δ ⟨1, Sum.inr 0⟩), sq_nonneg (Δ ⟨1, Sum.inr 1⟩)]
  refine ⟨hΔ_sq, ?_⟩
  rw [show tanhProtoZ0 θ 0 p - tanhProtoZ0 θ 1 p = 2 * (δW0 * tanhProtoX p 0 + δW1 * tanhProtoX p 1 + δb0) by
    dsimp [tanhProtoZ0, δW0, δW1, δb0]; ring]
  nlinarith [sq_nonneg (δW0 * tanhProtoX p 1 - δW1 * tanhProtoX p 0),
    sq_nonneg (δW0 - δb0 * tanhProtoX p 0), sq_nonneg (δW1 - δb0 * tanhProtoX p 1)]

private lemma tanh_lip_on_ge {z_lo d a b : ℝ} (hz_pos : 0 ≤ z_lo) (ha : z_lo ≤ a) (hb : z_lo ≤ b)
    (hd : 1 - Real.tanh z_lo ^ 2 ≤ d) : |Real.tanh a - Real.tanh b| ≤ d * |a - b| := by
  have hbd : ∀ z, z_lo ≤ z → 1 - Real.tanh z ^ 2 ≤ d := fun z hz => by
    have ht0 : 0 ≤ Real.tanh z_lo := by
      rcases eq_or_lt_of_le hz_pos with rfl | hlt <;> [simp; exact (witness_tanh_pos_of_pos hlt).le]
    have := witness_tanh_mono hz; nlinarith
  rcases le_total a b with hab | hba
  · rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr (witness_tanh_mono hab)),
      abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr hab)]
    exact witness_tanh_deriv_mvt_ub hab fun z hz => hbd z (ha.trans hz.1)
  · rw [abs_of_nonneg (sub_nonneg.mpr (witness_tanh_mono hba)),
      abs_of_nonneg (sub_nonneg.mpr hba)]
    exact witness_tanh_deriv_mvt_ub hba fun z hz => hbd z (hb.trans hz.1)

private lemma tanh_orthCompl_proto_norm_sq_le {θ : VanillaParams tanhSetting.model}
    (ha : TanhBoxAnalytic θ) (p : Fin 3) {s_hi h_hi xsq : ℝ}
    (hs_pos : 0 < s_hi) (hh_pos : 0 < h_hi) (hx_pos : 0 < xsq)
    (hs_le : ∀ j, tanhProtoS0 θ j p ≤ s_hi) (hh_le : ∀ j, tanhProtoH0 θ j p ≤ h_hi)
    (hx_eq : 1 + (tanhProtoX p 0) ^ 2 + (tanhProtoX p 1) ^ 2 = xsq)
    (hlip : |tanhProtoH0 θ 0 p - tanhProtoH0 θ 1 p| ≤ s_hi * |tanhProtoZ0 θ 0 p - tanhProtoZ0 θ 1 p|) :
    ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (tanhProtoMarginGrad θ p)‖ ^ 2 ≤
      4 * s_hi ^ 2 * xsq * (1 + (101 / 64 : ℝ) ^ 2 * h_hi ^ 2 * xsq) *
        ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid θ)‖ ^ 2 := by
  set Δ := Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid θ)
  let w : VanillaParamSpace tanhSetting.model := WithLp.toLp 2 fun ⟨i, s⟩ =>
    if i.val = 0 then
      match s with
      | Sum.inl (_, k) => ((tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p + tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p) / 2) * tanhProtoX p k
      | Sum.inr _ => (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p + tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p) / 2
    else
      match s with
      | Sum.inl (c, _) => if c = 0 then (tanhProtoH0 θ 0 p + tanhProtoH0 θ 1 p) / 2 else -((tanhProtoH0 θ 0 p + tanhProtoH0 θ 1 p) / 2)
      | Sum.inr c => if c = 0 then (1 : ℝ) else (-1 : ℝ)
  have hnear := starProjection_nearest_mem tanhU0 (tanhProtoMarginGrad θ p) w ⟨fun _ => rfl, rfl, fun _ => rfl⟩
  have hmw_sq : ‖tanhProtoMarginGrad θ p - w‖ ^ 2 =
      (1 / 2 : ℝ) * xsq * (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p - tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p) ^ 2 +
        (tanhProtoH0 θ 0 p - tanhProtoH0 θ 1 p) ^ 2 := by
    have hmg : ∀ k : Fin 12, tanhProtoMarginGrad θ p (tanhConeIdx k) =
        if k.val = 0 then tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p * tanhProtoX p 0
        else if k.val = 1 then tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p * tanhProtoX p 0
        else if k.val = 2 then tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p * tanhProtoX p 1
        else if k.val = 3 then tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p * tanhProtoX p 1
        else if k.val = 4 then tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p
        else if k.val = 5 then tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p
        else if k.val = 6 then tanhProtoH0 θ 0 p
        else if k.val = 7 then tanhProtoH0 θ 1 p
        else if k.val = 8 then -tanhProtoH0 θ 0 p
        else if k.val = 9 then -tanhProtoH0 θ 1 p
        else if k.val = 10 then 1 else -1 := fun k => by fin_cases k <;> rfl
    have hw : ∀ k : Fin 12, w (tanhConeIdx k) =
        if k.val = 0 ∨ k.val = 1 then ((tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p + tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p) / 2) * tanhProtoX p 0
        else if k.val = 2 ∨ k.val = 3 then ((tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p + tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p) / 2) * tanhProtoX p 1
        else if k.val = 4 ∨ k.val = 5 then (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p + tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p) / 2
        else if k.val = 6 ∨ k.val = 7 then (tanhProtoH0 θ 0 p + tanhProtoH0 θ 1 p) / 2
        else if k.val = 8 ∨ k.val = 9 then -((tanhProtoH0 θ 0 p + tanhProtoH0 θ 1 p) / 2)
        else if k.val = 10 then 1 else -1 := fun k => by fin_cases k <;> rfl
    rw [← hx_eq, tanh_euclid_norm_sq_eq, tanh_sum_fin12]
    simp only [PiLp.sub_apply]
    simp_rw [hmg, hw]
    norm_num; ring
  have hzd := tanh_tube_z_diff_sq_le θ p
  set r0sq := (((θ 0).W 0 0 - (θ 0).W 1 0) / 2) ^ 2 + (((θ 0).W 0 1 - (θ 0).W 1 1) / 2) ^ 2 +
    (((θ 0).b 0 - (θ 0).b 1) / 2) ^ 2
  set r1sq := (((θ 1).W 0 0 - (θ 1).W 0 1) / 2) ^ 2 + (((θ 1).W 1 0 - (θ 1).W 1 1) / 2) ^ 2
  have hh_sq : (tanhProtoH0 θ 0 p - tanhProtoH0 θ 1 p) ^ 2 ≤ 4 * s_hi ^ 2 * xsq * r0sq := by
    have h1 := pow_le_pow_left₀ (abs_nonneg _) hlip 2
    rw [mul_pow, sq_abs, sq_abs] at h1
    have hzd2 : (tanhProtoZ0 θ 0 p - tanhProtoZ0 θ 1 p) ^ 2 ≤ 4 * xsq * r0sq := by rw [← hx_eq]; exact hzd.2
    calc (tanhProtoH0 θ 0 p - tanhProtoH0 θ 1 p) ^ 2
        ≤ s_hi ^ 2 * (tanhProtoZ0 θ 0 p - tanhProtoZ0 θ 1 p) ^ 2 := h1
      _ ≤ s_hi ^ 2 * (4 * xsq * r0sq) := mul_le_mul_of_nonneg_left hzd2 (sq_nonneg s_hi)
      _ = 4 * s_hi ^ 2 * xsq * r0sq := by ring
  have hX2 : ((tanhReadoutDiff θ 0 - tanhReadoutDiff θ 1) * tanhProtoS0 θ 0 p) ^ 2 ≤ (8 * s_hi ^ 2) * r1sq := by
    have hd2 : (tanhReadoutDiff θ 0 - tanhReadoutDiff θ 1) ^ 2 ≤ 8 * r1sq := by
      dsimp [tanhReadoutDiff, r1sq]; nlinarith [sq_nonneg (((θ 1).W 0 0 - (θ 1).W 0 1) + ((θ 1).W 1 0 - (θ 1).W 1 1))]
    have hs02 : tanhProtoS0 θ 0 p ^ 2 ≤ s_hi ^ 2 := pow_le_pow_left₀ (ha.hs_nn 0 p) (hs_le 0) 2
    rw [mul_pow]
    calc (tanhReadoutDiff θ 0 - tanhReadoutDiff θ 1) ^ 2 * tanhProtoS0 θ 0 p ^ 2
        ≤ (8 * r1sq) * s_hi ^ 2 := mul_le_mul hd2 hs02 (sq_nonneg _) (by positivity)
      _ = (8 * s_hi ^ 2) * r1sq := by ring
  have hY2 : (tanhReadoutDiff θ 1 * (tanhProtoS0 θ 0 p - tanhProtoS0 θ 1 p)) ^ 2 ≤
      (16 * (101 / 64 : ℝ) ^ 2 * h_hi ^ 2 * s_hi ^ 2 * xsq) * r0sq := by
    have hsum2 : (tanhProtoH0 θ 1 p + tanhProtoH0 θ 0 p) ^ 2 ≤ (2 * h_hi) ^ 2 :=
      pow_le_pow_left₀ (add_nonneg (ha.hh_nn 1 p) (ha.hh_nn 0 p)) (by linarith [hh_le 1, hh_le 0]) 2
    have hs_diff : (tanhProtoS0 θ 0 p - tanhProtoS0 θ 1 p) ^ 2 ≤ 4 * h_hi ^ 2 * (4 * s_hi ^ 2 * xsq * r0sq) := by
      rw [show tanhProtoS0 θ 0 p - tanhProtoS0 θ 1 p =
          (tanhProtoH0 θ 1 p + tanhProtoH0 θ 0 p) * (tanhProtoH0 θ 1 p - tanhProtoH0 θ 0 p) by
            dsimp [tanhProtoS0]; ring, mul_pow]
      calc (tanhProtoH0 θ 1 p + tanhProtoH0 θ 0 p) ^ 2 * (tanhProtoH0 θ 1 p - tanhProtoH0 θ 0 p) ^ 2
          ≤ (2 * h_hi) ^ 2 * (4 * s_hi ^ 2 * xsq * r0sq) :=
            mul_le_mul hsum2 (by rw [show (tanhProtoH0 θ 1 p - tanhProtoH0 θ 0 p) ^ 2 =
              (tanhProtoH0 θ 0 p - tanhProtoH0 θ 1 p) ^ 2 by ring]; exact hh_sq)
              (sq_nonneg _) (by positivity)
        _ = 4 * h_hi ^ 2 * (4 * s_hi ^ 2 * xsq * r0sq) := by ring
    have hd12 := pow_le_pow_left₀ (ha.hd_pos 1).le (ha.hd_le 1) 2
    rw [mul_pow]
    calc tanhReadoutDiff θ 1 ^ 2 * (tanhProtoS0 θ 0 p - tanhProtoS0 θ 1 p) ^ 2
        ≤ (101 / 64 : ℝ) ^ 2 * (4 * h_hi ^ 2 * (4 * s_hi ^ 2 * xsq * r0sq)) :=
          mul_le_mul hd12 hs_diff (sq_nonneg _) (by positivity)
      _ = (16 * (101 / 64 : ℝ) ^ 2 * h_hi ^ 2 * s_hi ^ 2 * xsq) * r0sq := by ring
  set α := 8 * s_hi ^ 2
  set β := 16 * (101 / 64 : ℝ) ^ 2 * h_hi ^ 2 * s_hi ^ 2 * xsq
  have hα_pos : 0 < α := by positivity
  have hβ_pos : 0 < β := by positivity
  set X := (tanhReadoutDiff θ 0 - tanhReadoutDiff θ 1) * tanhProtoS0 θ 0 p
  set Y := tanhReadoutDiff θ 1 * (tanhProtoS0 θ 0 p - tanhProtoS0 θ 1 p)
  have hds_sq : (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p - tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p) ^ 2 ≤
      (α + β) * (r0sq + r1sq) := by
    rw [show tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p - tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p = X + Y by
      dsimp [X, Y]; ring]
    have hsum_xy : β * X ^ 2 + α * Y ^ 2 ≤ α * β * (r0sq + r1sq) :=
      (add_le_add (mul_le_mul_of_nonneg_left hX2 hβ_pos.le)
        (mul_le_mul_of_nonneg_left hY2 hα_pos.le)).trans_eq (by ring)
    have hstep1 : α * β * (X + Y) ^ 2 ≤ (α + β) * (β * X ^ 2 + α * Y ^ 2) := by
      linarith [sq_nonneg (β * X - α * Y),
        show α * β * (X + Y) ^ 2 + (β * X - α * Y) ^ 2 = (α + β) * (β * X ^ 2 + α * Y ^ 2) by ring]
    have hmul : α * β * (X + Y) ^ 2 ≤ α * β * ((α + β) * (r0sq + r1sq)) :=
      calc α * β * (X + Y) ^ 2 ≤ (α + β) * (β * X ^ 2 + α * Y ^ 2) := hstep1
        _ ≤ (α + β) * (α * β * (r0sq + r1sq)) := mul_le_mul_of_nonneg_left hsum_xy (add_pos hα_pos hβ_pos).le
        _ = α * β * ((α + β) * (r0sq + r1sq)) := by ring
    exact le_of_mul_le_mul_left hmul (mul_pos hα_pos hβ_pos)
  have hr_sum : r0sq + r1sq ≤ (1 / 2 : ℝ) * ‖Δ‖ ^ 2 := by
    have hz1 := hzd.1; dsimp only at hz1; dsimp only [r0sq, r1sq, Δ]; linarith
  have hds_step := mul_le_mul_of_nonneg_left hds_sq (by positivity : (0 : ℝ) ≤ (1 / 2 : ℝ) * xsq)
  have hmain : (1 / 2 : ℝ) * xsq *
      (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p - tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p) ^ 2 +
      (tanhProtoH0 θ 0 p - tanhProtoH0 θ 1 p) ^ 2 ≤
      4 * s_hi ^ 2 * xsq * (1 + (101 / 64 : ℝ) ^ 2 * h_hi ^ 2 * xsq) * ‖Δ‖ ^ 2 := by
    calc (1 / 2 : ℝ) * xsq *
          (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p - tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p) ^ 2 +
          (tanhProtoH0 θ 0 p - tanhProtoH0 θ 1 p) ^ 2
        ≤ (1 / 2 : ℝ) * xsq * ((α + β) * (r0sq + r1sq)) + 4 * s_hi ^ 2 * xsq * r0sq :=
          add_le_add hds_step hh_sq
      _ ≤ (1 / 2 : ℝ) * xsq * ((α + β) * (r0sq + r1sq)) + 4 * s_hi ^ 2 * xsq * (r0sq + r1sq) := by
          linarith [mul_le_mul_of_nonneg_left (show 0 ≤ r1sq by positivity) (by positivity : 0 ≤ 4 * s_hi ^ 2 * xsq)]
      _ = 8 * s_hi ^ 2 * xsq * (1 + (101 / 64 : ℝ) ^ 2 * h_hi ^ 2 * xsq) * (r0sq + r1sq) := by
          dsimp [α, β]; ring
      _ ≤ 8 * s_hi ^ 2 * xsq * (1 + (101 / 64 : ℝ) ^ 2 * h_hi ^ 2 * xsq) * ((1 / 2 : ℝ) * ‖Δ‖ ^ 2) :=
          mul_le_mul_of_nonneg_left hr_sum (by positivity)
      _ = 4 * s_hi ^ 2 * xsq * (1 + (101 / 64 : ℝ) ^ 2 * h_hi ^ 2 * xsq) * ‖Δ‖ ^ 2 := by ring
  exact ((pow_le_pow_left₀ (norm_nonneg _) hnear 2).trans_eq hmw_sq).trans hmain

private lemma tanh_orthCompl_sample_bound {θ : VanillaParams tanhSetting.model}
    (hb : TanhBoxBounds θ) (ha : TanhBoxAnalytic θ) (u : Fin 256) :
    ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ))‖ ≤
      (1523 / 250 : ℝ) * ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid θ)‖ := by
  rw [tanh_sampleCEGrad_eq_smul_protoGrad,
    (by unfold Paper.Math.DynamicEoS.orthComplProj; rw [map_smul, smul_sub] :
      Paper.Math.DynamicEoS.orthComplProj tanhU0 (tanhProtoSignedQ θ (tanhProto u) • tanhProtoMarginGrad θ (tanhProto u)) =
        tanhProtoSignedQ θ (tanhProto u) • Paper.Math.DynamicEoS.orthComplProj tanhU0 (tanhProtoMarginGrad θ (tanhProto u))),
    norm_smul, Real.norm_eq_abs,
    ← sq_le_sq₀ (mul_nonneg (abs_nonneg _) (norm_nonneg _)) (mul_nonneg (by norm_num) (norm_nonneg _)),
    mul_pow]
  have he := tanh_exp_bounds; have hz := fun j => tanh_box_protoZ0 hb j
  have hth0 : (2524327 / 25000000 : ℝ) ≤ Real.tanh (415 / 4096) :=
    (by norm_num : (2524327 / 25000000 : ℝ) ≤
      ((1224627503 / 1000000000 : ℝ) - 1) / ((1224627503 / 1000000000 : ℝ) + 1)).trans (le_tanh_of_le_exp (by norm_num) he.1)
  have hth1 : (5338461 / 50000000 : ℝ) ≤ Real.tanh (439 / 4096) :=
    (by norm_num : (5338461 / 50000000 : ℝ) ≤
      ((77441439 / 62500000 : ℝ) - 1) / ((77441439 / 62500000 : ℝ) + 1)).trans (le_tanh_of_le_exp (by norm_num) he.2.1)
  generalize tanhProto u = p
  rcases tanh_fin3_cases p with rfl | rfl | rfl
  · have hnorm := tanh_orthCompl_proto_norm_sq_le ha 0 (s_hi := 24745111 / 25000000) (h_hi := 8932427 / 10000000)
      (xsq := 8193 / 4096) (by norm_num) (by norm_num) (by norm_num)
      (fun j => by have h := ha.hs_le j 0; norm_num at h; exact h)
      (fun j => by have h := ha.hh_le j 0; norm_num at h; exact h)
      (by dsimp [tanhProtoX]; norm_num)
      (tanh_lip_on_ge (z_lo := 415 / 4096) (by norm_num) (hz 0).1.1 (hz 1).1.1 (by nlinarith))
    have hq := pow_le_pow_left₀ (abs_nonneg _) (by have h := ha.hq_abs 0; norm_num at h; exact h) 2
    have hm := mul_le_mul hq hnorm (sq_nonneg _) (by norm_num)
    refine hm.trans ?_; norm_num; nlinarith [sq_nonneg ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid θ)‖]
  · have hnorm := tanh_orthCompl_proto_norm_sq_le ha 1 (s_hi := 49430017 / 50000000) (h_hi := 92410827 / 100000000)
      (xsq := 10497 / 4096) (by norm_num) (by norm_num) (by norm_num)
      (fun j => by have h := ha.hs_le j 1; norm_num at h; exact h)
      (fun j => by have h := ha.hh_le j 1; norm_num at h; exact h)
      (by dsimp [tanhProtoX]; norm_num)
      (tanh_lip_on_ge (z_lo := 439 / 4096) (by norm_num) (hz 0).2.1.1 (hz 1).2.1.1 (by nlinarith))
    have hq := pow_le_pow_left₀ (abs_nonneg _) (by have h := ha.hq_abs 1; norm_num at h; exact h) 2
    have hm := mul_le_mul hq hnorm (sq_nonneg _) (by norm_num)
    refine hm.trans ?_; norm_num; nlinarith [sq_nonneg ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid θ)‖]
  · have hnorm := tanh_orthCompl_proto_norm_sq_le ha 2 (s_hi := 24745111 / 25000000) (h_hi := 8932427 / 10000000)
      (xsq := 8193 / 4096) (by norm_num) (by norm_num) (by norm_num)
      (fun j => by have h := ha.hs_le j 2; norm_num at h; exact h)
      (fun j => by have h := ha.hh_le j 2; norm_num at h; exact h)
      (by dsimp [tanhProtoX]; norm_num)
      (tanh_lip_on_ge (z_lo := 415 / 4096) (by norm_num) (by rw [(hz 0).2.2]; exact (hz 0).1.1)
        (by rw [(hz 1).2.2]; exact (hz 1).1.1) (by nlinarith))
    have hq := pow_le_pow_left₀ (abs_nonneg _) (by have h := ha.hq_abs 2; norm_num at h; exact h) 2
    have hm := mul_le_mul hq hnorm (sq_nonneg _) (by norm_num)
    refine hm.trans ?_; norm_num; nlinarith [sq_nonneg ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid θ)‖]

lemma tanh_orthCompl_grad_mul_bound :
    ∀ θ B, tanhArch.StageCorridor 0 θ → 0 < tanhArch.s_pos_of 0 θ →
      ‖Paper.Math.DynamicEoS.orthComplProj (tanhArch.U (0 : Fin 1).castSucc)
          (vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ))‖ ≤
        (1523 / 250 : ℝ) * tanhArch.s_pos_of 0 θ := by
  intro θ B hcorr _; have hb := tanh_boxBounds_of_inBoxCone hcorr.2.2; have ha := tanh_box_analytic hb
  change _ ≤ (1523 / 250 : ℝ) * ‖Paper.Math.DynamicEoS.orthComplProj (tanhArch.U 0) (vanillaParamsToEuclid θ)‖
  rw [Fin.castSucc_zero, tanh_arch_U0_eq]
  let w_avg : VanillaParamSpace tanhSetting.model :=
    (64 : ℝ)⁻¹ • ∑ m : Fin 64,
      (tanhU0.starProjection (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B m) θ)) :
        VanillaParamSpace tanhSetting.model)
  refine (starProjection_nearest_mem tanhU0 _ w_avg
    (tanhU0.smul_mem _ (tanhU0.sum_mem fun m _ => tanhU0.starProjection_apply_mem _))).trans ?_
  rw [show vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) - w_avg =
      (64 : ℝ)⁻¹ • ∑ m : Fin 64,
        Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B m) θ)) by
    rw [tanh_euclidMiniBatchCEGrad_eq_avg]
    dsimp [w_avg, Paper.Math.DynamicEoS.orthComplProj]
    rw [← smul_sub, ← Finset.sum_sub_distrib]]
  exact tanh_avg_euclid_norm_le
    (fun u => Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ)))
    B (tanh_orthCompl_sample_bound hb ha)

lemma tanh_proto01_grad_diff_le (θ : VanillaParams tanhSetting.model)
    (hb : TanhBoxBounds θ) (ha : TanhBoxAnalytic θ) :
    ‖tanhProtoSignedQ θ 0 • tanhProtoMarginGrad θ 0 -
      tanhProtoSignedQ θ 1 • tanhProtoMarginGrad θ 1‖ ≤ 5 / 3 := by
  have hzdiff : ∀ j, 0 ≤ tanhProtoZ0 θ j 1 - tanhProtoZ0 θ j 0 ∧
      tanhProtoZ0 θ j 1 - tanhProtoZ0 θ j 0 ≤ 1 / 5 := fun j => by
    dsimp [tanhProtoZ0, tanhProtoX]; norm_num
    constructor <;> linarith [(hb.hW0_0 j).1, (hb.hW0_0 j).2, (hb.hW0_1 j).1, (hb.hW0_1 j).2]
  have hhdiff : ∀ j, 0 ≤ tanhProtoH0 θ j 1 - tanhProtoH0 θ j 0 ∧
      tanhProtoH0 θ j 1 - tanhProtoH0 θ j 0 ≤ 1 / 5 := fun j =>
    ⟨sub_nonneg.mpr (witness_tanh_mono (by linarith [(hzdiff j).1])),
     (abs_le.mp ((witness_tanh_one_lip (tanhProtoZ0 θ j 1) (tanhProtoZ0 θ j 0)).trans
       (by rw [abs_of_nonneg (hzdiff j).1]; exact (hzdiff j).2))).2⟩
  have hqdiff : |tanhProtoSignedQ θ 0 - tanhProtoSignedQ θ 1| ≤ 101 / 640 := by
    simp only [tanhProtoSignedQ, tanhProtoQ, tanhProtoY]
    norm_num
    rw [show -(1 + Real.exp (tanhProtoMargin θ 0))⁻¹ + (1 + Real.exp (tanhProtoMargin θ 1))⁻¹ =
        (1 + Real.exp (tanhProtoMargin θ 1))⁻¹ - (1 + Real.exp (tanhProtoMargin θ 0))⁻¹ by ring]
    refine (witness_logistic_quarter_lip _ _).trans ?_
    rw [abs_of_nonneg (sub_nonneg.mpr (tanh_box_protoMargin hb).2.2.1),
      show tanhProtoMargin θ 1 - tanhProtoMargin θ 0 =
        tanhReadoutDiff θ 0 * (tanhProtoH0 θ 0 1 - tanhProtoH0 θ 0 0) +
          tanhReadoutDiff θ 1 * (tanhProtoH0 θ 1 1 - tanhProtoH0 θ 1 0) by dsimp [tanhProtoMargin]; ring]
    nlinarith [ha.hd_le 0, ha.hd_le 1, (hhdiff 0).1, (hhdiff 0).2, (hhdiff 1).1, (hhdiff 1).2]
  have hm0_norm : ‖tanhProtoMarginGrad θ 0‖ ≤ 4 := by
    rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), ← real_inner_self_eq_norm_sq, tanh_protoMarginGrad_inner_eq]
    dsimp [tanhProtoX]; norm_num
    have hh0 := ha.hh_le 0 0; have hh1 := ha.hh_le 1 0
    have hs0 := ha.hs_le 0 0; have hs1 := ha.hs_le 1 0; norm_num at hh0 hh1 hs0 hs1
    have hds0 := pow_le_pow_left₀ (mul_nonneg (ha.hd_pos 0).le (ha.hs_nn 0 0))
      (mul_le_mul (ha.hd_le 0) hs0 (ha.hs_nn 0 0) (by norm_num)) 2
    have hds1 := pow_le_pow_left₀ (mul_nonneg (ha.hd_pos 1).le (ha.hs_nn 1 0))
      (mul_le_mul (ha.hd_le 1) hs1 (ha.hs_nn 1 0) (by norm_num)) 2
    nlinarith [ha.hh_nn 0 0, ha.hh_nn 1 0,
      show tanhReadoutDiff θ 0 * tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 0 * tanhProtoS0 θ 0 0 =
        (tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 0) ^ 2 by ring,
      show tanhReadoutDiff θ 1 * tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 0 * tanhProtoS0 θ 1 0 =
        (tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 0) ^ 2 by ring]
  have hm_diff : ‖tanhProtoMarginGrad θ 0 - tanhProtoMarginGrad θ 1‖ ≤ 2 := by
    have hmg : ∀ (q : Fin 3) (k : Fin 12), tanhProtoMarginGrad θ q (tanhConeIdx k) =
        if k.val = 0 then tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 q * tanhProtoX q 0
        else if k.val = 1 then tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 q * tanhProtoX q 0
        else if k.val = 2 then tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 q * tanhProtoX q 1
        else if k.val = 3 then tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 q * tanhProtoX q 1
        else if k.val = 4 then tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 q
        else if k.val = 5 then tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 q
        else if k.val = 6 then tanhProtoH0 θ 0 q
        else if k.val = 7 then tanhProtoH0 θ 1 q
        else if k.val = 8 then -tanhProtoH0 θ 0 q
        else if k.val = 9 then -tanhProtoH0 θ 1 q
        else if k.val = 10 then 1 else -1 := fun q k => by fin_cases k <;> rfl
    rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), tanh_euclid_norm_sq_eq, tanh_sum_fin12]
    simp only [PiLp.sub_apply]
    simp_rw [hmg]
    dsimp [tanhProtoX]
    norm_num
    have hsdiff : ∀ j, |tanhProtoS0 θ j 0 - tanhProtoS0 θ j 1| ≤ 2 / 5 := fun j => by
      have hh0 := ha.hh_le j 0; have hh1 := ha.hh_le j 1; norm_num at hh0 hh1
      rw [show tanhProtoS0 θ j 0 - tanhProtoS0 θ j 1 =
          (tanhProtoH0 θ j 1 + tanhProtoH0 θ j 0) * (tanhProtoH0 θ j 1 - tanhProtoH0 θ j 0) by
            dsimp [tanhProtoS0]; ring,
        abs_mul, abs_of_nonneg (add_nonneg (ha.hh_nn j 1) (ha.hh_nn j 0)), abs_of_nonneg (hhdiff j).1]
      nlinarith [hh0, hh1, ha.hh_nn j 0, ha.hh_nn j 1, (hhdiff j).1, (hhdiff j).2]
    have hs0_le : ∀ j, tanhProtoS0 θ j 0 ≤ 24745111 / 25000000 := fun j => by
      have h := ha.hs_le j 0; norm_num at h; exact h
    have hs1_le : ∀ j, tanhProtoS0 θ j 1 ≤ 49430017 / 50000000 := fun j => by
      have h := ha.hs_le j 1; norm_num at h; exact h
    have hdsx0 : ∀ j, (tanhReadoutDiff θ j * tanhProtoS0 θ j 0 * 1 -
        tanhReadoutDiff θ j * tanhProtoS0 θ j 1 * (5 / 4)) ^ 2 ≤ (11 / 10) ^ 2 := fun j => by
      have hd_nn : 0 ≤ tanhReadoutDiff θ j := (ha.hd_pos j).le
      rw [← sq_abs, show tanhReadoutDiff θ j * tanhProtoS0 θ j 0 * 1 -
          tanhReadoutDiff θ j * tanhProtoS0 θ j 1 * (5 / 4) =
          tanhReadoutDiff θ j * ((tanhProtoS0 θ j 0 - tanhProtoS0 θ j 1) - (1 / 4) * tanhProtoS0 θ j 1) by ring,
        abs_mul, abs_of_pos (ha.hd_pos j)]
      have htri : |tanhProtoS0 θ j 0 - tanhProtoS0 θ j 1 - (1 / 4 : ℝ) * tanhProtoS0 θ j 1| ≤ 13 / 20 :=
        (abs_sub _ _).trans (by
          rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 4), abs_of_nonneg (ha.hs_nn j 1)]
          linarith [hsdiff j, hs1_le j])
      exact pow_le_pow_left₀ (by positivity)
        (by nlinarith [hd_nn, ha.hd_le j, htri, abs_nonneg (tanhProtoS0 θ j 0 - tanhProtoS0 θ j 1 - (1 / 4 : ℝ) * tanhProtoS0 θ j 1)]) 2
    have hdsx1 : ∀ j, (tanhReadoutDiff θ j * tanhProtoS0 θ j 0 * (1 / 64) -
        tanhReadoutDiff θ j * tanhProtoS0 θ j 1 * (-1 / 64)) ^ 2 ≤ (1 / 20 : ℝ) ^ 2 := fun j => by
      have hd_nn : 0 ≤ tanhReadoutDiff θ j := (ha.hd_pos j).le
      have hs0_nn : 0 ≤ tanhProtoS0 θ j 0 := ha.hs_nn j 0
      have hs1_nn : 0 ≤ tanhProtoS0 θ j 1 := ha.hs_nn j 1
      rw [← sq_abs, show tanhReadoutDiff θ j * tanhProtoS0 θ j 0 * (1 / 64) -
          tanhReadoutDiff θ j * tanhProtoS0 θ j 1 * (-1 / 64) =
          tanhReadoutDiff θ j * (1 / 64) * (tanhProtoS0 θ j 0 + tanhProtoS0 θ j 1) by ring,
        abs_mul, abs_mul, abs_of_pos (ha.hd_pos j), abs_of_pos (by norm_num : (0 : ℝ) < 1 / 64),
        abs_of_nonneg (add_nonneg hs0_nn hs1_nn)]
      exact pow_le_pow_left₀ (by positivity) (by nlinarith [hd_nn, ha.hd_le j, hs0_nn, hs1_nn, hs0_le j, hs1_le j]) 2
    have hdsb : ∀ j, (tanhReadoutDiff θ j * tanhProtoS0 θ j 0 -
        tanhReadoutDiff θ j * tanhProtoS0 θ j 1) ^ 2 ≤ (16 / 25 : ℝ) ^ 2 := fun j => by
      have hd_nn : 0 ≤ tanhReadoutDiff θ j := (ha.hd_pos j).le
      rw [← sq_abs, ← mul_sub, abs_mul, abs_of_pos (ha.hd_pos j)]
      exact pow_le_pow_left₀ (by positivity)
        (by nlinarith [hd_nn, ha.hd_le j, hsdiff j, abs_nonneg (tanhProtoS0 θ j 0 - tanhProtoS0 θ j 1)]) 2
    have hhsq : ∀ j, (tanhProtoH0 θ j 0 - tanhProtoH0 θ j 1) ^ 2 ≤ (1 / 5 : ℝ) ^ 2 := fun j => by
      rw [← sq_abs, abs_sub_comm, abs_of_nonneg (hhdiff j).1]
      exact pow_le_pow_left₀ (hhdiff j).1 (hhdiff j).2 2
    nlinarith [hdsx0 0, hdsx0 1, hdsx1 0, hdsx1 1, hdsb 0, hdsb 1, hhsq 0, hhsq 1]
  rw [show tanhProtoSignedQ θ 0 • tanhProtoMarginGrad θ 0 -
      tanhProtoSignedQ θ 1 • tanhProtoMarginGrad θ 1 =
      (tanhProtoSignedQ θ 0 - tanhProtoSignedQ θ 1) • tanhProtoMarginGrad θ 0 +
        tanhProtoSignedQ θ 1 • (tanhProtoMarginGrad θ 0 - tanhProtoMarginGrad θ 1) by module]
  refine (norm_add_le _ _).trans ?_
  rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs]
  have hq1_le : |tanhProtoSignedQ θ 1| ≤ 11640781 / 25000000 := by
    have h := ha.hq_abs 1; norm_num at h; exact h
  have hp1 := mul_le_mul hqdiff hm0_norm (norm_nonneg _) (by norm_num)
  have hp2 := mul_le_mul hq1_le hm_diff (norm_nonneg _) (by norm_num)
  linarith

end
end
end Paper.CoherentFitting
