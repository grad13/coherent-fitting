module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Helpers
public import Paper.Witnesses.TwoClassTanh.Commutator
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.LipAndTaylor — `.tanh` Jacobian Lipschitz & Sub-EoS Taylor Bounds

Proves `tanh_hv_M_lip` (with `L_M = 20`) and `tanh_subEoS_taylor_proof`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma tanh_backpropCol_lip_on_ball
    (θ θ' : VanillaParams tanhSetting.model)
    (j u : Fin 2)
    (h1 : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 6)
    (h2 : ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 6) :
    ‖vanillaParamsToEuclid (vanillaBackpropGrad tanhSetting.model θ' (tanhX u) (Pi.single j 1)) -
      vanillaParamsToEuclid (vanillaBackpropGrad tanhSetting.model θ (tanhX u) (Pi.single j 1))‖ ≤
      20 * ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖ := by
  set r := ‖vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ‖
  have hr_nn : 0 ≤ r := norm_nonneg _
  have p1 := tanh_ball_bounds θ h1
  have p2 := tanh_ball_bounds θ' h2
  have hcoord : ∀ idx, |(vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ) idx| ≤ r :=
    tanhParam_coord_abs_le le_rfl
  have hx_abs : |tanhX u 0| ≤ 11 / 10 := by
    fin_cases u <;> dsimp [tanhX] <;> rw [abs_le] <;> norm_num
  have hh_diff : ∀ k : Fin 2, |tanhH0 θ' k u - tanhH0 θ k u| ≤ 3 * r := fun k => by
    have hz : |tanhZ0 θ' k u - tanhZ0 θ k u| ≤ 3 * r := by
      calc |tanhZ0 θ' k u - tanhZ0 θ k u|
          = |((θ' 0).W k 0 - (θ 0).W k 0) * tanhX u 0 + ((θ' 0).b k - (θ 0).b k)| := by
            dsimp [tanhZ0]; ring_nf
        _ ≤ |((θ' 0).W k 0 - (θ 0).W k 0) * tanhX u 0| + |(θ' 0).b k - (θ 0).b k| := abs_add_le _ _
        _ ≤ r * (11 / 10) + r := add_le_add
            (witness_abs_mul_le (hcoord ⟨0, Sum.inl (k, 0)⟩) hx_abs hr_nn) (hcoord ⟨0, Sum.inr k⟩)
        _ ≤ 3 * r := by linarith only [hr_nn]
    exact (vanillaActivation_eval_one_lipschitz .tanh (tanhZ0 θ' k u) (tanhZ0 θ k u)).trans hz
  have hs_diff : ∀ k : Fin 2, |tanhS0 θ' k u - tanhS0 θ k u| ≤ 6 * r := fun k => by
    have hsum : |tanhH0 θ' k u + tanhH0 θ k u| ≤ 2 := by
      rw [abs_le]; constructor <;> linarith only [(p1.hh0_bd k u).1, (p1.hh0_bd k u).2,
        (p2.hh0_bd k u).1, (p2.hh0_bd k u).2]
    calc |tanhS0 θ' k u - tanhS0 θ k u|
        = |-(tanhH0 θ' k u + tanhH0 θ k u) * (tanhH0 θ' k u - tanhH0 θ k u)| := by
          dsimp [tanhS0]; ring_nf
      _ = |tanhH0 θ' k u + tanhH0 θ k u| * |tanhH0 θ' k u - tanhH0 θ k u| := by
          rw [abs_mul, abs_neg]
      _ ≤ 2 * (3 * r) := mul_le_mul hsum (hh_diff k) (abs_nonneg _) (by norm_num)
      _ = 6 * r := by ring
  have hpre : ∀ (ϑ : VanillaParams tanhSetting.model) (k : Fin 2),
      vanillaPreactivations tanhSetting.model ϑ (tanhX u) 0 k = tanhZ0 ϑ k u := by
    intro ϑ k; dsimp [vanillaPreactivations, tanhZ0]
    change ∑ i : Fin 1, (ϑ 0).W k i * vanillaActivations tanhSetting.model ϑ (tanhX u) 0 i +
      (ϑ 0).b k = _
    rw [Fin.sum_univ_one, tanh_activations_0]
  have hact1 : ∀ (ϑ : VanillaParams tanhSetting.model) (k : Fin 2),
      vanillaActivations tanhSetting.model ϑ (tanhX u) 1 k = tanhH0 ϑ k u := by
    intro ϑ k; rw [tanh_activations_1]
    have hz_eq : ((ϑ 0).W k ⬝ᵥ tanhX u) + (ϑ 0).b k = tanhZ0 ϑ k u := by
      change ∑ i : Fin 1, (ϑ 0).W k i * tanhX u i + (ϑ 0).b k = _
      rw [Fin.sum_univ_one]; rfl
    rw [hz_eq]; rfl
  have hsens1 : ∀ (ϑ : VanillaParams tanhSetting.model) (c : Fin 2),
      vanillaBackpropSensitivities tanhSetting.model ϑ (tanhX u) (Pi.single j 1) 1 c =
        (Pi.single (M := fun _ => ℝ) j 1 c) := fun ϑ c => tanh_backprop_1 ϑ (tanhX u) (Pi.single j 1) c
  have hsens0 : ∀ (ϑ : VanillaParams tanhSetting.model) (k : Fin 2),
      vanillaBackpropSensitivities tanhSetting.model ϑ (tanhX u) (Pi.single j 1) 0 k =
        tanhS0 ϑ k u * (ϑ 1).W j k := by
    intro ϑ k
    rw [tanh_backprop_0, hpre ϑ k]
    have hderiv : tanhSetting.model.activation.deriv (tanhZ0 ϑ k u) = tanhS0 ϑ k u := rfl
    rw [hderiv, Matrix.mulVec_apply]
    dsimp [dotProduct]
    rw [Fin.sum_univ_two, hsens1 ϑ 0, hsens1 ϑ 1]
    fin_cases j <;> simp
  have hb0_abs : ∀ k : Fin 2,
      |(vanillaBackpropGrad tanhSetting.model θ' (tanhX u) (Pi.single j 1) 0).b k -
        (vanillaBackpropGrad tanhSetting.model θ (tanhX u) (Pi.single j 1) 0).b k| ≤ 9 * r := by
    intro k
    change |vanillaBackpropSensitivities tanhSetting.model θ' (tanhX u) (Pi.single j 1) 0 k -
      vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) (Pi.single j 1) 0 k| ≤ 9 * r
    rw [hsens0 θ' k, hsens0 θ k]
    have hw_a : |(θ 1).W j k| ≤ 6 / 5 := by
      rcases witness_fin2_cases j with rfl | rfl
      · rw [abs_le]; constructor <;> linarith only [(p1.hw1_0_bd k).1, (p1.hw1_0_bd k).2]
      · exact (p1.hw1_1_bd k).trans (by norm_num)
    have hs_a : |tanhS0 θ' k u| ≤ 1 :=
      abs_le.mpr ⟨by linarith only [(p2.hs0_bd k u).1], (p2.hs0_bd k u).2⟩
    have hw_d : |(θ' 1).W j k - (θ 1).W j k| ≤ 1 * r := by
      rw [one_mul]; exact hcoord ⟨1, Sum.inl (j, k)⟩
    have hw_a' : |(θ' 1).W j k| ≤ 6 / 5 := by
      rcases witness_fin2_cases j with rfl | rfl
      · rw [abs_le]; constructor <;> linarith only [(p2.hw1_0_bd k).1, (p2.hw1_0_bd k).2]
      · exact (p2.hw1_1_bd k).trans (by norm_num)
    have hprod := witness_prod_lip hr_nn (tanhS0 θ' k u) (tanhS0 θ k u) ((θ' 1).W j k) ((θ 1).W j k)
      1 (6 / 5) 6 1 (by norm_num)
      (abs_le.mpr ⟨by linarith only [(p1.hs0_bd k u).1], (p1.hs0_bd k u).2⟩)
      hw_a' (hs_diff k) hw_d
    exact hprod.trans (by linarith only [hr_nn])
  have hw0_sq : ∀ k : Fin 2,
      ((vanillaBackpropGrad tanhSetting.model θ' (tanhX u) (Pi.single j 1) 0).W k 0 -
        (vanillaBackpropGrad tanhSetting.model θ (tanhX u) (Pi.single j 1) 0).W k 0) ^ 2 ≤
        (10 * r) ^ 2 := fun k => by
    change (vanillaBackpropSensitivities tanhSetting.model θ' (tanhX u) (Pi.single j 1) 0 k *
        vanillaActivations tanhSetting.model θ' (tanhX u) 0 0 -
      vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) (Pi.single j 1) 0 k *
        vanillaActivations tanhSetting.model θ (tanhX u) 0 0) ^ 2 ≤ (10 * r) ^ 2
    rw [tanh_activations_0, tanh_activations_0, ← sub_mul]
    have habs :
        |(vanillaBackpropSensitivities tanhSetting.model θ' (tanhX u) (Pi.single j 1) 0 k -
          vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) (Pi.single j 1) 0 k) *
          tanhX u 0| ≤ 10 * r :=
      (witness_abs_mul_le (hb0_abs k) hx_abs (by positivity)).trans (by linarith only [hr_nn])
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hb0_sq : ∀ k : Fin 2,
      ((vanillaBackpropGrad tanhSetting.model θ' (tanhX u) (Pi.single j 1) 0).b k -
        (vanillaBackpropGrad tanhSetting.model θ (tanhX u) (Pi.single j 1) 0).b k) ^ 2 ≤
        (9 * r) ^ 2 := fun k => by
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) (hb0_abs k) 2
  have hw1_sq : ∀ c k : Fin 2,
      ((vanillaBackpropGrad tanhSetting.model θ' (tanhX u) (Pi.single j 1) 1).W c k -
        (vanillaBackpropGrad tanhSetting.model θ (tanhX u) (Pi.single j 1) 1).W c k) ^ 2 ≤
        (3 * r) ^ 2 := fun c k => by
    change (vanillaBackpropSensitivities tanhSetting.model θ' (tanhX u) (Pi.single j 1) 1 c *
        vanillaActivations tanhSetting.model θ' (tanhX u) 1 k -
      vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) (Pi.single j 1) 1 c *
        vanillaActivations tanhSetting.model θ (tanhX u) 1 k) ^ 2 ≤ (3 * r) ^ 2
    rw [hsens1 θ' c, hsens1 θ c, hact1 θ' k, hact1 θ k, ← mul_sub]
    have hpc : |(Pi.single (M := fun _ => ℝ) j (1 : ℝ) c)| ≤ 1 := by
      simp only [Pi.single_apply]; split_ifs <;> norm_num
    have habs : |(Pi.single (M := fun _ => ℝ) j (1 : ℝ) c) * (tanhH0 θ' k u - tanhH0 θ k u)| ≤ 3 * r :=
      (witness_abs_mul_le hpc (hh_diff k) (by norm_num)).trans (by linarith only [hr_nn])
    simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) habs 2
  have hb1_sq : ∀ c : Fin 2,
      ((vanillaBackpropGrad tanhSetting.model θ' (tanhX u) (Pi.single j 1) 1).b c -
        (vanillaBackpropGrad tanhSetting.model θ (tanhX u) (Pi.single j 1) 1).b c) ^ 2 = 0 := fun c => by
    change (vanillaBackpropSensitivities tanhSetting.model θ' (tanhX u) (Pi.single j 1) 1 c -
      vanillaBackpropSensitivities tanhSetting.model θ (tanhX u) (Pi.single j 1) 1 c) ^ 2 = 0
    rw [hsens1 θ' c, hsens1 θ c, sub_self, sq, mul_zero]
  have hnorm_sq :
      ‖vanillaParamsToEuclid (vanillaBackpropGrad tanhSetting.model θ' (tanhX u) (Pi.single j 1)) -
        vanillaParamsToEuclid (vanillaBackpropGrad tanhSetting.model θ (tanhX u) (Pi.single j 1))‖ ^ 2 ≤
        (20 * r) ^ 2 := by
    rw [tanh_euclid_norm_sq_eq]
    simp only [PiLp.sub_apply]
    let g' := vanillaBackpropGrad tanhSetting.model θ' (tanhX u) (Pi.single j 1)
    let g := vanillaBackpropGrad tanhSetting.model θ (tanhX u) (Pi.single j 1)
    change (((g' 0).W 0 0 - (g 0).W 0 0) ^ 2 + ((g' 0).W 1 0 - (g 0).W 1 0) ^ 2 +
        ((g' 0).b 0 - (g 0).b 0) ^ 2 + ((g' 0).b 1 - (g 0).b 1) ^ 2) +
      (((g' 1).W 0 0 - (g 1).W 0 0) ^ 2 + ((g' 1).W 0 1 - (g 1).W 0 1) ^ 2 +
        ((g' 1).W 1 0 - (g 1).W 1 0) ^ 2 + ((g' 1).W 1 1 - (g 1).W 1 1) ^ 2 +
        ((g' 1).b 0 - (g 1).b 0) ^ 2 + ((g' 1).b 1 - (g 1).b 1) ^ 2) ≤ (20 * r) ^ 2
    dsimp only [g', g]
    have hsum : 2 * (10 * r) ^ 2 + 2 * (9 * r) ^ 2 + 4 * (3 * r) ^ 2 ≤ (20 * r) ^ 2 := by
      nlinarith only [sq_nonneg r]
    linarith only [hsum, hw0_sq 0, hw0_sq 1, hb0_sq 0, hb0_sq 1,
      hw1_sq 0 0, hw1_sq 0 1, hw1_sq 1 0, hw1_sq 1 1, hb1_sq 0, hb1_sq 1]
  exact le_of_sq_le_sq hnorm_sq (by positivity)

lemma tanh_hv_M_lip
    (m : Fin 2) (θ : VanillaParams tanhSetting.model) (j : Fin 2)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10) :
    ‖vanillaLogitJacobianCol tanhSetting θ j -
        ((if m = 0 then tanhU0 else ⊤).starProjection
          (vanillaLogitJacobianCol tanhSetting θ j) :
          VanillaParamSpace tanhSetting.model)‖ ≤
      20 * ‖Paper.Math.DynamicEoS.orthComplProj
        (if m = 0 then tanhU0 else ⊤) (vanillaParamsToEuclid θ)‖ := by
  rcases witness_fin2_cases m with rfl | rfl
  · simp only [↓reduceIte]
    set θp := euclidToVanillaParams
      ((tanhU0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace tanhSetting.model))
    have hθp_eu : vanillaParamsToEuclid θp =
        (tanhU0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace tanhSetting.model) := by
      ext ⟨i, idx⟩; cases idx <;> rfl
    have hmem_v : vanillaLogitJacobianCol tanhSetting θp j ∈ tanhU0 := by
      rw [twoLayer_swapU0_perm_iff tanhSetting.model rfl rfl]
      have hperm_θp :
          paramPermEquiv (twoLayer_swapPerm tanhSetting.model rfl rfl) (vanillaParamsToEuclid θp) =
            vanillaParamsToEuclid θp := by
        rw [← twoLayer_swapU0_perm_iff tanhSetting.model rfl rfl, hθp_eu]
        exact tanhU0.starProjection_apply_mem _
      have hperm_eq := vanillaLogitJacobianCol_perm_equivariant tanhSetting
        (twoLayer_swapPerm tanhSetting.model rfl rfl) θp j
      have hrt : euclidToVanillaParams (vanillaParamsToEuclid θp) = θp := by ext i; rfl
      rw [hperm_θp, hrt] at hperm_eq
      exact hperm_eq.symm
    have hnear := starProjection_nearest_mem tanhU0
      (vanillaLogitJacobianCol tanhSetting θ j)
      (vanillaLogitJacobianCol tanhSetting θp j) hmem_v
    have hball_p : ‖vanillaParamsToEuclid θp - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 6 := by
      have hsplit : vanillaParamsToEuclid θp - vanillaParamsToEuclid tanhTheta0 =
          (tanhU0.starProjection (vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0) :
            VanillaParamSpace tanhSetting.model) -
          Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid tanhTheta0) := by
        rw [hθp_eu]
        unfold Paper.Math.DynamicEoS.orthComplProj
        rw [map_sub]
        module
      have hproj_norm :
          ‖(tanhU0.starProjection (vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0) :
              VanillaParamSpace tanhSetting.model)‖ ≤
            ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ := by
        have hpy := (Paper.Math.DynamicEoS.orthComplProj_properties tanhU0).2.1
          (vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0)
        have hsq : ‖(tanhU0.starProjection (vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0) :
              VanillaParamSpace tanhSetting.model)‖ ^ 2 ≤
            ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ^ 2 := by
          linarith only [hpy, sq_nonneg ‖Paper.Math.DynamicEoS.orthComplProj tanhU0
            (vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0)‖]
        exact le_of_sq_le_sq hsq (norm_nonneg _)
      rw [hsplit]
      calc ‖(tanhU0.starProjection (vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0) :
              VanillaParamSpace tanhSetting.model) -
            Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid tanhTheta0)‖
          ≤ ‖(tanhU0.starProjection (vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0) :
                VanillaParamSpace tanhSetting.model)‖ +
              ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid tanhTheta0)‖ :=
            norm_sub_le _ _
        _ ≤ 1 / 10 + 1 / 50 := add_le_add (hproj_norm.trans hball) tanh_theta0_orthCompl_le
        _ ≤ 1 / 6 := by norm_num
    have hlip_col :
        ‖vanillaLogitJacobianCol tanhSetting θ j - vanillaLogitJacobianCol tanhSetting θp j‖ ≤
          20 * ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θp‖ := by
      dsimp [vanillaLogitJacobianCol, tanhSetting, tanhData]
      rw [← smul_sub, ← Finset.sum_sub_distrib, Fin.sum_univ_two, norm_smul,
        Real.norm_eq_abs, abs_of_pos (by norm_num)]
      have h0 := tanh_backpropCol_lip_on_ball θp θ j 0 hball_p (hball.trans (by norm_num))
      have h1 := tanh_backpropCol_lip_on_ball θp θ j 1 hball_p (hball.trans (by norm_num))
      let d0 := vanillaParamsToEuclid (vanillaBackpropGrad tanhSetting.model θ (tanhX 0) (Pi.single j 1)) -
        vanillaParamsToEuclid (vanillaBackpropGrad tanhSetting.model θp (tanhX 0) (Pi.single j 1))
      let d1 := vanillaParamsToEuclid (vanillaBackpropGrad tanhSetting.model θ (tanhX 1) (Pi.single j 1)) -
        vanillaParamsToEuclid (vanillaBackpropGrad tanhSetting.model θp (tanhX 1) (Pi.single j 1))
      have htri : ‖d0 + d1‖ ≤ ‖d0‖ + ‖d1‖ := norm_add_le d0 d1
      have h0' : ‖d0‖ ≤ 20 * ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θp‖ := h0
      have h1' : ‖d1‖ ≤ 20 * ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θp‖ := h1
      change (2 : ℝ)⁻¹ * ‖d0 + d1‖ ≤ 20 * ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θp‖
      exact (mul_le_mul_of_nonneg_left (htri.trans (add_le_add h0' h1')) (by norm_num)).trans_eq (by ring)
    have hsub_eq : vanillaParamsToEuclid θ - vanillaParamsToEuclid θp =
        Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid θ) := by
      rw [hθp_eu]; rfl
    calc ‖vanillaLogitJacobianCol tanhSetting θ j -
            (tanhU0.starProjection (vanillaLogitJacobianCol tanhSetting θ j) :
              VanillaParamSpace tanhSetting.model)‖
        ≤ ‖vanillaLogitJacobianCol tanhSetting θ j - vanillaLogitJacobianCol tanhSetting θp j‖ := hnear
      _ ≤ 20 * ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θp‖ := hlip_col
      _ = 20 * ‖Paper.Math.DynamicEoS.orthComplProj tanhU0 (vanillaParamsToEuclid θ)‖ := by rw [hsub_eq]
  · simp only [Fin.reduceEq, ↓reduceIte,
      Submodule.starProjection_eq_self_iff.mpr Submodule.mem_top, sub_self, norm_zero]
    exact mul_nonneg (by norm_num) (norm_nonneg _)

lemma tanh_subEoS_taylor_proof
    (θ : VanillaParams tanhSetting.model)
    (B₁ B₂ : Fin 1 → Fin 2)
    (hsub : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid tanhTheta0‖ ≤ 1 / 10 ^ 22)
    (hact : B₁ 0 = 0 ∧ B₂ 0 = 1) :
    let u_hol : EuclideanSpace ℝ (Fin (tanhSetting.model.widths 0)) :=
      EuclideanSpace.single (0 : Fin 1) (4 * (10 : ℝ) ^ 12)
    let a := vanillaCCAlloc tanhSetting tanhLayout 0 θ 0
    let err := vanillaErrTaylor tanhSetting (vanillaCCAlloc tanhSetting tanhLayout)
      (fun _ _ _ => u_hol)
      (vanillaCommPerp tanhSetting (tanhLayout.layer0CopyIdx tanhLayout_ℓ0)) 0 θ B₁ B₂ 0
    Real.sqrt (∑ j : Fin 2, ‖err j‖ ^ 2) ≤
      tanhSetting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
        Real.sqrt (Paper.Ch1.cancellationTension a - 1 / ((2 : ℕ) : ℝ)) *
        ((1 / 2 : ℝ) * Real.sqrt (16 * (10 : ℝ) ^ 24)) := by
  intro u_hol a err
  have hbd := tanh_comm_perp_bounds θ B₁ B₂ hsub hact
  dsimp only at hbd
  set p := vanillaCommPerp tanhSetting (tanhLayout.layer0CopyIdx tanhLayout_ℓ0) 0 θ B₁ B₂ 0
  have ha_sum := vanillaCCAlloc_sum_eq_one tanhSetting (by decide) tanhLayout 0 θ 0
  have ha_sum' : a 0 + a 1 = 1 := by rwa [Fin.sum_univ_two] at ha_sum
  have hτ_eq : Paper.Ch1.cancellationTension a = 1 / 2 + 2 * (a 0 - 1 / 2) ^ 2 := by
    dsimp [Paper.Ch1.cancellationTension, Paper.Ch1.sqNorm]
    rw [Fin.sum_univ_two]
    linarith only [show a 0 ^ 2 + a 1 ^ 2 = 1 / 2 + 2 * (a 0 - 1 / 2) ^ 2 by
      rw [show a 1 = 1 - a 0 by linarith only [ha_sum']]; ring]
  have hsqrt_E0 : Real.sqrt (16 * (10 : ℝ) ^ 24) = 4 * (10 : ℝ) ^ 12 := by
    have hsq : (4 * (10 : ℝ) ^ 12) ^ 2 = 16 * (10 : ℝ) ^ 24 := by ring
    rw [← hsq, Real.sqrt_sq (by positivity)]
  have hcoord_eq := witness_errTaylor_k2_coord tanhSetting
    (vanillaCCAlloc tanhSetting tanhLayout) (fun _ _ _ => u_hol)
    (vanillaCommPerp tanhSetting (tanhLayout.layer0CopyIdx tanhLayout_ℓ0)) θ B₁ B₂ 0 ha_sum'
  have hp_sym := witness_commPerp_k2_sum_zero tanhSetting
    (tanhLayout.layer0CopyIdx tanhLayout_ℓ0) θ B₁ B₂ 0
  have herr_sym : err 1 0 = -err 0 0 := by
    dsimp only [err]; rw [hcoord_eq.1, hcoord_eq.2, hp_sym]; ring
  have herr0_eq :
      err 0 0 = p 0 0 - tanhSetting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
        (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 12) := by
    dsimp only [err, p, Paper.Ch1.cancellationTension, Paper.Ch1.sqNorm]
    rw [Fin.sum_univ_two, hcoord_eq.1]
    dsimp only [u_hol]
    rw [witness_single_coord_apply, ite_eq_left rfl]
  have hcg0_bd :
      (412 / 10 ^ 9 : ℝ) * tanhSetting.opt.η ^ 2 ≤
        tanhSetting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
          (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 12) ∧
      tanhSetting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
          (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 12) ≤
        (430 / 10 ^ 9 : ℝ) * tanhSetting.opt.η ^ 2 := by
    have hτ_lo : 1 / 2 ≤ Paper.Ch1.cancellationTension a := by
      rw [hτ_eq]; linarith only [sq_nonneg (a 0 - 1 / 2)]
    have hτ_hi : Paper.Ch1.cancellationTension a ≤ 51 / 100 := by
      rw [hτ_eq]
      have hsq : (a 0 - 1 / 2) ^ 2 ≤ (210 / 10 ^ 21 : ℝ) ^ 2 := by
        have h1 := hbd.1; have h2 := hbd.2.1; nlinarith only [h1, h2]
      norm_num at hsq
      linarith only [hsq]
    have hτa_lo : (1 / 2 : ℝ) * (206 / 10 ^ 21) ≤ Paper.Ch1.cancellationTension a * (a 0 - 1 / 2) :=
      mul_le_mul hτ_lo hbd.1 (by norm_num) (by linarith only [hτ_lo])
    have hτa_hi : Paper.Ch1.cancellationTension a * (a 0 - 1 / 2) ≤ (51 / 100 : ℝ) * (210 / 10 ^ 21) :=
      mul_le_mul hτ_hi hbd.2.1 (by linarith only [hbd.1]) (by norm_num)
    have h4_lo : (412 / 10 ^ 9 : ℝ) ≤
        Paper.Ch1.cancellationTension a * (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 12) := by linarith only [hτa_lo]
    have h4_hi : Paper.Ch1.cancellationTension a * (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 12) ≤
        (430 / 10 ^ 9 : ℝ) := by linarith only [hτa_hi]
    have hη2 := sq_nonneg tanhSetting.opt.η
    constructor
    · calc (412 / 10 ^ 9 : ℝ) * tanhSetting.opt.η ^ 2
          ≤ (Paper.Ch1.cancellationTension a * (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 12)) *
              tanhSetting.opt.η ^ 2 := mul_le_mul_of_nonneg_right h4_lo hη2
        _ = tanhSetting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
              (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 12) := by ring
    · calc tanhSetting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
            (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 12)
          = (Paper.Ch1.cancellationTension a * (a 0 - 1 / 2) * (4 * (10 : ℝ) ^ 12)) *
              tanhSetting.opt.η ^ 2 := by ring
        _ ≤ (430 / 10 ^ 9 : ℝ) * tanhSetting.opt.η ^ 2 := mul_le_mul_of_nonneg_right h4_hi hη2
  have herr0_abs : |err 0 0| ≤ (108 / 10 ^ 9 : ℝ) * tanhSetting.opt.η ^ 2 := by
    rw [herr0_eq, abs_le]
    constructor <;> linarith only [hbd.2.2.1, hbd.2.2.2, hcg0_bd.1, hcg0_bd.2]
  have herr_sq :
      ∑ j : Fin 2, ‖err j‖ ^ 2 ≤ 2 * ((108 / 10 ^ 9 : ℝ) * tanhSetting.opt.η ^ 2) ^ 2 := by
    rw [Fin.sum_univ_two, witnessEuclid_norm_sq, witnessEuclid_norm_sq]
    change (∑ i : Fin 1, (err 0).ofLp i ^ 2) + (∑ i : Fin 1, (err 1).ofLp i ^ 2) ≤ _
    rw [Fin.sum_univ_one, Fin.sum_univ_one, herr_sym]
    have hsq : err 0 0 ^ 2 ≤ ((108 / 10 ^ 9 : ℝ) * tanhSetting.opt.η ^ 2) ^ 2 := by
      simpa only [sq_abs] using pow_le_pow_left₀ (abs_nonneg _) herr0_abs 2
    linarith only [hsq]
  have hτ_diff : Paper.Ch1.cancellationTension a - 1 / ((2 : ℕ) : ℝ) = 2 * (a 0 - 1 / 2) ^ 2 := by
    rw [hτ_eq]; norm_num
  have hdiff_nn : 0 ≤ Paper.Ch1.cancellationTension a - 1 / ((2 : ℕ) : ℝ) := by
    rw [hτ_diff]; positivity
  have hrhs_sq :
      2 * ((108 / 10 ^ 9 : ℝ) * tanhSetting.opt.η ^ 2) ^ 2 ≤
        (tanhSetting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
          Real.sqrt (Paper.Ch1.cancellationTension a - 1 / ((2 : ℕ) : ℝ)) *
          ((1 / 2 : ℝ) * Real.sqrt (16 * (10 : ℝ) ^ 24))) ^ 2 := by
    have hτ_lo : 1 / 2 ≤ Paper.Ch1.cancellationTension a := by
      rw [hτ_eq]; linarith only [sq_nonneg (a 0 - 1 / 2)]
    rw [hsqrt_E0, show (1 / 2 : ℝ) * (4 * (10 : ℝ) ^ 12) = 2 * (10 : ℝ) ^ 12 by ring,
      mul_pow, mul_pow, mul_pow, Real.sq_sqrt hdiff_nn, hτ_diff]
    have h1 : (206 / 10 ^ 21 : ℝ) ^ 2 ≤ (a 0 - 1 / 2) ^ 2 := by have ha := hbd.1; nlinarith only [ha]
    have h2 : (1 / 4 : ℝ) ≤ (Paper.Ch1.cancellationTension a) ^ 2 := by nlinarith only [hτ_lo]
    have h3 : (2 * (108 / 10 ^ 9 : ℝ) ^ 2) ≤ (1 / 4 : ℝ) * (2 * (206 / 10 ^ 21 : ℝ) ^ 2) *
        (2 * (10 : ℝ) ^ 12) ^ 2 := by norm_num
    have h4a : (1 / 4 : ℝ) * (2 * (206 / 10 ^ 21 : ℝ) ^ 2) * (2 * (10 : ℝ) ^ 12) ^ 2 ≤
        (Paper.Ch1.cancellationTension a) ^ 2 * (2 * (a 0 - 1 / 2) ^ 2) *
          (2 * (10 : ℝ) ^ 12) ^ 2 := by gcongr
    have h4 : (2 * (108 / 10 ^ 9 : ℝ) ^ 2) * (tanhSetting.opt.η ^ 2) ^ 2 ≤
        (Paper.Ch1.cancellationTension a) ^ 2 * (2 * (a 0 - 1 / 2) ^ 2) *
          (2 * (10 : ℝ) ^ 12) ^ 2 * (tanhSetting.opt.η ^ 2) ^ 2 :=
      mul_le_mul_of_nonneg_right (h3.trans h4a) (sq_nonneg _)
    linarith only [h4, show 2 * ((108 / 10 ^ 9 : ℝ) * tanhSetting.opt.η ^ 2) ^ 2 =
        (2 * (108 / 10 ^ 9 : ℝ) ^ 2) * (tanhSetting.opt.η ^ 2) ^ 2 by ring,
      show (tanhSetting.opt.η ^ 2) ^ 2 * Paper.Ch1.cancellationTension a ^ 2 *
          (2 * (a 0 - 1 / 2) ^ 2) * (2 * (10 : ℝ) ^ 12) ^ 2 =
        (Paper.Ch1.cancellationTension a) ^ 2 * (2 * (a 0 - 1 / 2) ^ 2) *
          (2 * (10 : ℝ) ^ 12) ^ 2 * (tanhSetting.opt.η ^ 2) ^ 2 by ring]
  exact (Real.sqrt_le_sqrt herr_sq).trans ((Real.sqrt_le_sqrt hrhs_sq).trans_eq
    (Real.sqrt_sq (by
      have hτ_nn : 0 ≤ Paper.Ch1.cancellationTension a := by
        rw [hτ_eq]; linarith only [sq_nonneg (a 0 - 1 / 2)]
      positivity)))

end
end
end Paper.CoherentFitting
