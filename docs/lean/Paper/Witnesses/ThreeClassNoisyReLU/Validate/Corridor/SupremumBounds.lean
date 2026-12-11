module

public import Paper.Witnesses.ThreeClassNoisyReLU.Validate.Corridor.SampleGradBounds
public import Paper.Witnesses.Common.TwoLayer.CompleteGraphPoincare
public import Paper.Witnesses.Common.Smoothness.LogitDerivatives
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.Validate.Corridor.SupremumBounds — Noisy, Transverse & Poincaré Corridor Bounds

Re-exports `SampleGradBounds` (`witness2_G_corridor_sup_le`, `witness2_kappa_hit_sup_le`,
`witness2_kappa_pre_sup_le`) and proves `witness2_L_noisy_sup_le`, `witness2_hL_trans_bdd`,
`witness2_L_trans_sup_le`, and `witness2_double_supp_cap` for `witness2Arch`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Segment Noisy-Margin Directional Derivative Bound (`L_noisy_sup`) -/

lemma witness2_L_noisy_sup_le : witness2Arch.L_noisy_sup ≤ 3559 / 1000 := by
  refine witness2Arch.L_noisy_sup_le (by norm_num) fun θ B t hcorr ht0 ht1 => ?_
  have hseg := w2_seg_coords (hcorr 0) B ht0 ht1; set θt := stepSegmentPoint witness2Setting θ B t
  dsimp [witness2Arch]; rw [witness2_corridorSubsetMarginGrad_noisy_eq θt (fun j => by linarith [hseg.2.2.2.2 j 2])]
  have hm_norm : ‖witness2GradMNoisy θt‖ ≤ 209 / 100 := by
    rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), witness2_euclid_norm_sq_eq, w2_sum_fin13]
    have hd : ∀ j : Fin 2, |witness2ReadoutDiff θt 2 0 j| ≤ 645 / 1000 := fun j => by
      dsimp [witness2ReadoutDiff]; rw [abs_le]; have h := hseg.2.2.2.1 j; dsimp [witness2ReadoutDiff] at h; constructor <;> linarith [h.1, h.2]
    have hz : ∀ j : Fin 2, |(θt 0).W j 0 * (1 / 2 : ℝ) + (θt 0).b j| ≤ (3375 / 10000 : ℝ) * (1 / 2) + 3825 / 10000 := fun j => by
      rw [abs_le]; constructor <;> linarith [(hseg.1 j).1, (hseg.1 j).2, (hseg.2.1 j).1, (hseg.2.1 j).2]
    have hdx : ∀ j : Fin 2, (witness2ReadoutDiff θt 2 0 j * (1 / 2 : ℝ)) ^ 2 ≤ ((645 / 1000 : ℝ) * (1 / 2)) ^ 2 := fun j => by
      rw [← sq_abs (_ * _), abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
      exact pow_le_pow_left₀ (mul_nonneg (abs_nonneg _) (by norm_num)) (mul_le_mul_of_nonneg_right (hd j) (by norm_num)) 2
    have hd2 : ∀ j : Fin 2, (witness2ReadoutDiff θt 2 0 j) ^ 2 ≤ (645 / 1000 : ℝ) ^ 2 := fun j => by
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hd j) 2
    have hz2 : ∀ j : Fin 2, ((θt 0).W j 0 * (1 / 2 : ℝ) + (θt 0).b j) ^ 2 ≤ ((3375 / 10000 : ℝ) * (1 / 2) + 3825 / 10000) ^ 2 := fun j => by
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hz j) 2
    dsimp [witness2ConeIdx, witness2GradMNoisy, witness2LinearMarginGrad]
    have ha0 := hdx 0; have ha1 := hdx 1; have hb0 := hd2 0; have hb1 := hd2 1; have hc0 := hz2 0; have hc1 := hz2 1
    norm_num; linarith
  have hg : ‖-vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)‖ ≤ 17 / 10 := by
    rw [norm_neg]; exact w2_miniBatchCEGrad_norm_le_of_sample θ B (w2_box_sampleGrad_norm_le (w2_box_of_inBoxCone (hcorr 0).2.2))
  exact (abs_real_inner_le_norm _ _).trans ((mul_le_mul hm_norm hg (norm_nonneg _) (by norm_num)).trans (by norm_num))

/-! ## Section 2: Transverse Lipschitz `L_trans_sup 0 ≤ 1463 / 250` & Double-Suppression Poincaré Cap -/

private lemma w2_swapU0_proj_layer1 (θ : VanillaParams witness2Model) :
    let v_sym : VanillaParamSpace witness2Model :=
      (witness2U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witness2Model)
    let θ_sym := euclidToVanillaParams v_sym
    (∀ (c : Fin 3) (j : Fin 2), (θ_sym 1).W c j = ((θ 1).W c 0 + (θ 1).W c 1) / 2) ∧
    (∀ c : Fin 3, (θ_sym 1).b c = (θ 1).b c) := by
  intro v_sym θ_sym
  have hp_mem : v_sym ∈ witness2U0 := witness2U0.starProjection_apply_mem _
  have hne_l : ∀ {i₀ i₁ : Fin 2} {s₀ s₁}, i₀ ≠ i₁ →
      (⟨i₀, s₀⟩ : VanillaParamIdx witness2Model) ≠ ⟨i₁, s₁⟩ := fun hi h => hi (congrArg (fun q => q.1) h)
  have hW_sum : ∀ c : Fin 3, v_sym ⟨1, Sum.inl (c, 0)⟩ + v_sym ⟨1, Sum.inl (c, 1)⟩ = (θ 1).W c 0 + (θ 1).W c 1 := fun c => by
    let e : VanillaParamSpace witness2Model :=
      EuclideanSpace.single (⟨1, Sum.inl (c, 0)⟩ : VanillaParamIdx witness2Model) (1 : ℝ) +
        EuclideanSpace.single (⟨1, Sum.inl (c, 1)⟩ : VanillaParamIdx witness2Model) (1 : ℝ)
    have he_apply : ∀ idx : VanillaParamIdx witness2Model,
        e idx = (if idx = (⟨1, Sum.inl (c, 0)⟩ : VanillaParamIdx witness2Model) then (1 : ℝ) else 0) +
          (if idx = (⟨1, Sum.inl (c, 1)⟩ : VanillaParamIdx witness2Model) then (1 : ℝ) else 0) := fun idx => by
      dsimp only [e]; rw [PiLp.add_apply, witness_single_coord_apply, witness_single_coord_apply]
    have he_mem : e ∈ witness2U0 := by
      refine ⟨fun c' => ?_, ?_, fun c' => ?_⟩ <;> rw [he_apply, he_apply]
      · simp only [hne_l (by decide : (0 : Fin 2) ≠ 1), ↓reduceIte]
      · simp only [hne_l (by decide : (0 : Fin 2) ≠ 1), ↓reduceIte]
      · change ((if (⟨1, Sum.inl (c', 0)⟩ : VanillaParamIdx witness2Model) = ⟨1, Sum.inl (c, 0)⟩ then (1 : ℝ) else 0) +
            (if (⟨1, Sum.inl (c', 0)⟩ : VanillaParamIdx witness2Model) = ⟨1, Sum.inl (c, 1)⟩ then (1 : ℝ) else 0)) =
          ((if (⟨1, Sum.inl (c', 1)⟩ : VanillaParamIdx witness2Model) = ⟨1, Sum.inl (c, 0)⟩ then (1 : ℝ) else 0) +
            (if (⟨1, Sum.inl (c', 1)⟩ : VanillaParamIdx witness2Model) = ⟨1, Sum.inl (c, 1)⟩ then (1 : ℝ) else 0))
        by_cases hc : c' = c
        · subst hc
          have h01 : (⟨1, Sum.inl (c', 0)⟩ : VanillaParamIdx witness2Model) ≠ ⟨1, Sum.inl (c', 1)⟩ := fun h => by
            have := congrArg (fun q : VanillaParamIdx witness2Model => match q.2 with | Sum.inl (_, b) => b.val | Sum.inr _ => 0) h; simp at this
          rw [ite_eq_left rfl, ite_eq_right h01, ite_eq_right h01.symm, ite_eq_left rfl]; ring
        · have hne : ∀ j₀ j₁ : Fin 2, (⟨1, Sum.inl (c', j₀)⟩ : VanillaParamIdx witness2Model) ≠ ⟨1, Sum.inl (c, j₁)⟩ :=
            fun j₀ j₁ h => hc (Fin.ext (congrArg (fun q : VanillaParamIdx witness2Model => match q.2 with | Sum.inl (a, _) => a.val | Sum.inr _ => 0) h))
          rw [ite_eq_right (hne 0 0), ite_eq_right (hne 0 1), ite_eq_right (hne 1 0), ite_eq_right (hne 1 1)]
    have h0 := witness2U0.starProjection_inner_eq_zero (vanillaParamsToEuclid θ) e he_mem
    have hin : inner ℝ (vanillaParamsToEuclid θ - v_sym) e =
        ((θ 1).W c 0 - v_sym ⟨1, Sum.inl (c, 0)⟩) + ((θ 1).W c 1 - v_sym ⟨1, Sum.inl (c, 1)⟩) := by
      dsimp [e]; erw [inner_add_right, witness_inner_single_right, witness_inner_single_right, PiLp.sub_apply, PiLp.sub_apply]; rfl
    linarith
  refine ⟨fun c j => ?_, fun c => ?_⟩
  · have heq : v_sym ⟨1, Sum.inl (c, 0)⟩ = v_sym ⟨1, Sum.inl (c, 1)⟩ := hp_mem.2.2 c
    have hsum := hW_sum c
    rcases witness_fin2_cases j with rfl | rfl <;> [change v_sym ⟨1, Sum.inl (c, 0)⟩ = _; change v_sym ⟨1, Sum.inl (c, 1)⟩ = _] <;> linarith
  · let eb : VanillaParamSpace witness2Model := EuclideanSpace.single (⟨1, Sum.inr c⟩ : VanillaParamIdx witness2Model) (1 : ℝ)
    have heb_apply : ∀ idx : VanillaParamIdx witness2Model,
        eb idx = if idx = (⟨1, Sum.inr c⟩ : VanillaParamIdx witness2Model) then (1 : ℝ) else 0 := fun idx => by
      dsimp only [eb]; rw [witness_single_coord_apply]
    have heb_mem : eb ∈ witness2U0 := by
      refine ⟨fun c' => ?_, ?_, fun c' => ?_⟩ <;> rw [heb_apply, heb_apply]
      · simp only [hne_l (by decide : (0 : Fin 2) ≠ 1), ↓reduceIte]
      · simp only [hne_l (by decide : (0 : Fin 2) ≠ 1), ↓reduceIte]
      · have hne : ∀ j : Fin 2, (⟨1, Sum.inl (c', j)⟩ : VanillaParamIdx witness2Model) ≠ ⟨1, Sum.inr c⟩ :=
          fun j h => by cases eq_of_heq (Sigma.mk.inj_iff.mp h).2
        change (if (⟨1, Sum.inl (c', 0)⟩ : VanillaParamIdx witness2Model) = ⟨1, Sum.inr c⟩ then (1 : ℝ) else 0) =
          (if (⟨1, Sum.inl (c', 1)⟩ : VanillaParamIdx witness2Model) = ⟨1, Sum.inr c⟩ then (1 : ℝ) else 0)
        rw [ite_eq_right (hne 0), ite_eq_right (hne 1)]
    have h0 := witness2U0.starProjection_inner_eq_zero (vanillaParamsToEuclid θ) eb heb_mem
    have hin : inner ℝ (vanillaParamsToEuclid θ - v_sym) eb = (θ 1).b c - v_sym ⟨1, Sum.inr c⟩ := by
      dsimp [eb]; erw [witness_inner_single_right, PiLp.sub_apply]; rfl
    change v_sym ⟨1, Sum.inr c⟩ = (θ 1).b c; linarith

private lemma w2_orthCompl_norm_sq_eq (θ : VanillaParams witness2Setting.model) :
    let Δ := Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid θ)
    let d0W : ℝ := ((θ 0).W 0 0 - (θ 0).W 1 0) / 2
    let d0b : ℝ := ((θ 0).b 0 - (θ 0).b 1) / 2
    let d1W : Fin 3 → ℝ := fun c => ((θ 1).W c 0 - (θ 1).W c 1) / 2
    ‖Δ‖ ^ 2 = 2 * (d0W ^ 2 + d0b ^ 2 + d1W 0 ^ 2 + d1W 1 ^ 2 + d1W 2 ^ 2) := by
  intro Δ d0W d0b d1W
  have hp0 := twoLayer_swapU0_proj_layer0 witness2Model rfl rfl θ
  have hp1 := w2_swapU0_proj_layer1 θ
  set v_sym : VanillaParamSpace witness2Model := (witness2U0.starProjection (vanillaParamsToEuclid θ) : _)
  set θ_sym := euclidToVanillaParams v_sym
  rw [witness2_euclid_norm_sq_eq, w2_sum_fin13]
  dsimp [Δ, Paper.Math.DynamicEoS.orthComplProj, witness2ConeIdx, d0W, d0b, d1W]
  change ((θ 0).W 0 0 - (θ_sym 0).W 0 0) ^ 2 + ((θ 0).W 1 0 - (θ_sym 0).W 1 0) ^ 2 +
      ((θ 0).b 0 - (θ_sym 0).b 0) ^ 2 + ((θ 0).b 1 - (θ_sym 0).b 1) ^ 2 +
      ((θ 1).W 0 0 - (θ_sym 1).W 0 0) ^ 2 + ((θ 1).W 0 1 - (θ_sym 1).W 0 1) ^ 2 +
      ((θ 1).W 1 0 - (θ_sym 1).W 1 0) ^ 2 + ((θ 1).W 1 1 - (θ_sym 1).W 1 1) ^ 2 +
      ((θ 1).W 2 0 - (θ_sym 1).W 2 0) ^ 2 + ((θ 1).W 2 1 - (θ_sym 1).W 2 1) ^ 2 +
      ((θ 1).b 0 - (θ_sym 1).b 0) ^ 2 + ((θ 1).b 1 - (θ_sym 1).b 1) ^ 2 +
      ((θ 1).b 2 - (θ_sym 1).b 2) ^ 2 = _
  rw [hp0.1 0 0, hp0.1 1 0, hp0.2 0, hp0.2 1,
    hp1.1 0 0, hp1.1 0 1, hp1.1 1 0, hp1.1 1 1, hp1.1 2 0, hp1.1 2 1,
    hp1.2 0, hp1.2 1, hp1.2 2]
  change (((θ 0).W 0 0 - ((θ 0).W 0 0 + (θ 0).W 1 0) / 2) ^ 2 + ((θ 0).W 1 0 - ((θ 0).W 0 0 + (θ 0).W 1 0) / 2) ^ 2 +
      ((θ 0).b 0 - ((θ 0).b 0 + (θ 0).b 1) / 2) ^ 2 + ((θ 0).b 1 - ((θ 0).b 0 + (θ 0).b 1) / 2) ^ 2 +
      ((θ 1).W 0 0 - ((θ 1).W 0 0 + (θ 1).W 0 1) / 2) ^ 2 + ((θ 1).W 0 1 - ((θ 1).W 0 0 + (θ 1).W 0 1) / 2) ^ 2 +
      ((θ 1).W 1 0 - ((θ 1).W 1 0 + (θ 1).W 1 1) / 2) ^ 2 + ((θ 1).W 1 1 - ((θ 1).W 1 0 + (θ 1).W 1 1) / 2) ^ 2 +
      ((θ 1).W 2 0 - ((θ 1).W 2 0 + (θ 1).W 2 1) / 2) ^ 2 + ((θ 1).W 2 1 - ((θ 1).W 2 0 + (θ 1).W 2 1) / 2) ^ 2 +
      ((θ 1).b 0 - (θ 1).b 0) ^ 2 + ((θ 1).b 1 - (θ 1).b 1) ^ 2 + ((θ 1).b 2 - (θ 1).b 2) ^ 2) = _
  ring

private lemma w2_orthCompl_margin_diff
    {θ : VanillaParams witness2Setting.model} (p k c' : Fin 3) :
    let v_sym : VanillaParamSpace witness2Setting.model :=
      (witness2U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witness2Setting.model)
    let θ_sym := euclidToVanillaParams v_sym
    let Δ := Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid θ)
    |witness2ProtoMargin θ k c' p - witness2ProtoMargin θ_sym k c' p| ≤ ‖Δ‖ ^ 2 := by
  intro v_sym θ_sym Δ
  have hp0 := twoLayer_swapU0_proj_layer0 witness2Model rfl rfl θ; have hp1 := w2_swapU0_proj_layer1 θ
  let d0W : ℝ := ((θ 0).W 0 0 - (θ 0).W 1 0) / 2; let d0b : ℝ := ((θ 0).b 0 - (θ 0).b 1) / 2
  let d1W : Fin 3 → ℝ := fun c => ((θ 1).W c 0 - (θ 1).W c 1) / 2
  have hΔ_sq := w2_orthCompl_norm_sq_eq θ
  set x := witness2ProtoX p 0
  have hx_sq : x ^ 2 ≤ 9 / 16 := by dsimp [x, witness2ProtoX]; split_ifs <;> norm_num
  have hdiff_eq : witness2ProtoMargin θ k c' p - witness2ProtoMargin θ_sym k c' p = 2 * (d1W k - d1W c') * (d0W * x + d0b) := by
    dsimp [witness2ProtoMargin, witness2ReadoutDiff, witness2ProtoZ0, d0W, d0b, d1W, x]
    rw [hp0.1 0 0, hp0.1 1 0, hp0.2 0, hp0.2 1, hp1.1 k 0, hp1.1 k 1, hp1.1 c' 0, hp1.1 c' 1, hp1.2 k, hp1.2 c']
    rw [show (⟨0, by decide⟩ : Fin 2) = 0 from rfl, show (⟨1, by decide⟩ : Fin 2) = 1 from rfl]
    change _ = 2 * (((θ 1).W k 0 - (θ 1).W k 1) / 2 - ((θ 1).W c' 0 - (θ 1).W c' 1) / 2) *
      (((θ 0).W 0 0 - (θ 0).W 1 0) / 2 * witness2ProtoX p 0 + ((θ 0).b 0 - (θ 0).b 1) / 2)
    ring
  have hd1 : (d1W k - d1W c') ^ 2 ≤ 2 * (d1W 0 ^ 2 + d1W 1 ^ 2 + d1W 2 ^ 2) := by
    by_cases hkc : k = c'
    · subst hkc; rw [sub_self, zero_pow two_ne_zero]; positivity
    · have hsum_le : d1W k ^ 2 + d1W c' ^ 2 ≤ d1W 0 ^ 2 + d1W 1 ^ 2 + d1W 2 ^ 2 := by
        have h0 : d1W 0 ^ 2 + d1W 1 ^ 2 + d1W 2 ^ 2 = ∑ i : Fin 3, d1W i ^ 2 := by rw [Fin.sum_univ_three]
        rw [h0, ← Finset.add_sum_erase _ _ (Finset.mem_univ k),
          ← Finset.add_sum_erase (Finset.univ.erase k) _ (Finset.mem_erase.mpr ⟨Ne.symm hkc, Finset.mem_univ c'⟩)]
        linarith [Finset.sum_nonneg (s := (Finset.univ.erase k).erase c') (f := fun i : Fin 3 => d1W i ^ 2) fun i _ => sq_nonneg (d1W i)]
      nlinarith [sq_nonneg (d1W k + d1W c')]
  have hd0 : (d0W * x + d0b) ^ 2 ≤ 2 * (d0W ^ 2 + d0b ^ 2) := by nlinarith [sq_nonneg (d0W * x - d0b), sq_nonneg d0W, hx_sq]
  rw [hdiff_eq, hΔ_sq, abs_le]
  dsimp only [d0W, d0b, d1W] at hd1 hd0 ⊢
  constructor <;> nlinarith [sq_nonneg ((((θ 1).W k 0 - (θ 1).W k 1) / 2 - ((θ 1).W c' 0 - (θ 1).W c' 1) / 2) +
      (((θ 0).W 0 0 - (θ 0).W 1 0) / 2 * x + ((θ 0).b 0 - (θ 0).b 1) / 2)),
    sq_nonneg ((((θ 1).W k 0 - (θ 1).W k 1) / 2 - ((θ 1).W c' 0 - (θ 1).W c' 1) / 2) -
      (((θ 0).W 0 0 - (θ 0).W 1 0) / 2 * x + ((θ 0).b 0 - (θ 0).b 1) / 2))]

private lemma w2_orthCompl_prob_diff
    {θ : VanillaParams witness2Setting.model} (hcorr : witness2Arch.StageCorridor 0 θ) (p c : Fin 3) :
    let v_sym : VanillaParamSpace witness2Setting.model :=
      (witness2U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witness2Setting.model)
    let θ_sym := euclidToVanillaParams v_sym
    let Δ := Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid θ)
    |witness2ProtoProb θ c p - witness2ProtoProb θ_sym c p| ≤ (1 / 50 : ℝ) * ‖Δ‖ := by
  intro v_sym θ_sym Δ
  have hΔ_tube : ‖Δ‖ ≤ 1 / 100 := by
    have ht := hcorr.2.1; dsimp [VanillaStageArchitecture.InStageTube] at ht
    have hU : Paper.Math.DynamicEoS.orthComplProj (witness2Arch.U 0) (vanillaParamsToEuclid θ) = Δ := by
      simp [Δ, witness2_arch_U0_eq]
    rwa [hU] at ht
  have hΔ_sq_le : ‖Δ‖ ^ 2 ≤ 1 / 10000 := by
    rw [← sq_abs ‖Δ‖, abs_of_nonneg (norm_nonneg _)]
    exact (pow_le_pow_left₀ (norm_nonneg _) hΔ_tube 2).trans (by norm_num)
  have hmargin_diff : ∀ k c' : Fin 3, |witness2ProtoMargin θ k c' p - witness2ProtoMargin θ_sym k c' p| ≤ ‖Δ‖ ^ 2 :=
    fun k c' => w2_orthCompl_margin_diff p k c'
  set S := ∑ k : Fin 3, Real.exp (witness2ProtoMargin θ k c p); set S' := ∑ k : Fin 3, Real.exp (witness2ProtoMargin θ_sym k c p)
  have hS_ge : 1 ≤ S := by
    have hmcc : witness2ProtoMargin θ c c p = 0 := by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
    rw [← Real.exp_zero, ← hmcc]
    exact Finset.single_le_sum (f := fun k => Real.exp (witness2ProtoMargin θ k c p)) (fun k _ => (Real.exp_pos _).le) (Finset.mem_univ c)
  have hS_pos : 0 < S := by linarith
  have hS'_pos : 0 < S' := Finset.sum_pos (fun k _ => Real.exp_pos _) ⟨c, Finset.mem_univ c⟩
  have hS_diff : |S' - S| ≤ S' * (2 * ‖Δ‖ ^ 2) := by
    rw [show S' - S = ∑ k : Fin 3, (Real.exp (witness2ProtoMargin θ_sym k c p) - Real.exp (witness2ProtoMargin θ k c p))
      by simp [S, S', Finset.sum_sub_distrib]]
    refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun k _ => ?_).trans_eq (by rw [← Finset.sum_mul]))
    set δ := witness2ProtoMargin θ k c p - witness2ProtoMargin θ_sym k c p
    have hδ := hmargin_diff k c; have hexp_err := witness_exp_linear_error (hδ.trans (by nlinarith [norm_nonneg Δ]))
    have hδ_sq : δ ^ 2 ≤ (1 / 10000 : ℝ) * ‖Δ‖ ^ 2 := by
      rw [← sq_abs δ]; exact (pow_le_pow_left₀ (abs_nonneg _) hδ 2).trans (by nlinarith [norm_nonneg Δ, hΔ_sq_le])
    have h1e : |1 - Real.exp δ| ≤ 2 * ‖Δ‖ ^ 2 := by
      rw [show 1 - Real.exp δ = -(Real.exp δ - (1 + δ)) - δ by ring]
      exact (abs_sub _ _).trans (by rw [abs_neg]; linarith [(abs_le.mp hexp_err).1, (abs_le.mp hexp_err).2])
    rw [show witness2ProtoMargin θ k c p = witness2ProtoMargin θ_sym k c p + δ by ring, Real.exp_add,
      show Real.exp (witness2ProtoMargin θ_sym k c p) - Real.exp (witness2ProtoMargin θ_sym k c p) * Real.exp δ =
        Real.exp (witness2ProtoMargin θ_sym k c p) * (1 - Real.exp δ) by ring, abs_mul, abs_of_pos (Real.exp_pos _)]
    exact mul_le_mul_of_nonneg_left h1e (Real.exp_pos _).le
  change |S⁻¹ - S'⁻¹| ≤ _
  rw [show S⁻¹ - S'⁻¹ = S⁻¹ * (S' - S) * S'⁻¹ by
      rw [mul_sub, sub_mul, mul_assoc S⁻¹ S' S'⁻¹, mul_inv_cancel₀ hS'_pos.ne', mul_one,
        inv_mul_cancel₀ hS_pos.ne', one_mul],
    abs_mul, abs_mul, abs_of_pos (inv_pos.mpr hS_pos), abs_of_pos (inv_pos.mpr hS'_pos)]
  have h1 : S⁻¹ * |S' - S| * S'⁻¹ ≤ 1 * (S' * (2 * ‖Δ‖ ^ 2)) * S'⁻¹ := by gcongr; exact inv_le_one_of_one_le₀ hS_ge
  rw [one_mul, mul_right_comm S' (2 * ‖Δ‖ ^ 2) S'⁻¹, mul_inv_cancel₀ hS'_pos.ne', one_mul] at h1
  exact h1.trans (by nlinarith [norm_nonneg Δ, hΔ_tube])

private lemma w2_orthCompl_part1
    {θ : VanillaParams witness2Setting.model} (hb : W2Box θ)
    (p : Fin 3) (α α_sym : Fin 3 → ℝ) (Δ : VanillaParamSpace witness2Setting.model)
    (hx_abs : |witness2ProtoX p 0| ≤ 3 / 4)
    (hα_diff : ∀ c : Fin 3, |α c - α_sym c| ≤ (1 / 25 : ℝ) * ‖Δ‖) :
    ‖witness2LinearComboGrad θ (witness2ProtoX p 0) α -
        witness2LinearComboGrad θ (witness2ProtoX p 0) α_sym‖ ≤ (4 / 25 : ℝ) * ‖Δ‖ := by
  set x := witness2ProtoX p 0
  refine (w2_norm_le_of_coord _ (C := (1 / 25 : ℝ) * ‖Δ‖) (by positivity) fun k => ?_).trans_eq (by ring)
  have hS : ∀ j : Fin 2, |∑ c : Fin 3, (α c - α_sym c) * (θ 1).W c j| ≤ (1 / 25 : ℝ) * ‖Δ‖ := fun j => by
    rw [Fin.sum_univ_three]; have h0 := hb.hW1_0 j; have h1 := hb.hW1_1 j; have h2 := hb.hW1_2 j
    have hw0 : |(θ 1).W 0 j| ≤ 59 / 100 := abs_le.mpr ⟨by linarith, by linarith⟩
    have hw1 : |(θ 1).W 1 j| ≤ 309 / 1000 := abs_le.mpr ⟨by linarith, by linarith⟩
    have hw2 : |(θ 1).W 2 j| ≤ 38 / 1000 := abs_le.mpr ⟨by linarith, by linarith⟩
    have hadd : |(α 0 - α_sym 0) * (θ 1).W 0 j + (α 1 - α_sym 1) * (θ 1).W 1 j + (α 2 - α_sym 2) * (θ 1).W 2 j| ≤
        |(α 0 - α_sym 0) * (θ 1).W 0 j| + |(α 1 - α_sym 1) * (θ 1).W 1 j| + |(α 2 - α_sym 2) * (θ 1).W 2 j| :=
      (abs_add_le _ _).trans (add_le_add (abs_add_le _ _) (le_refl _))
    have hm0 := mul_le_mul (hα_diff 0) hw0 (abs_nonneg _) (by positivity)
    have hm1 := mul_le_mul (hα_diff 1) hw1 (abs_nonneg _) (by positivity)
    have hm2 := mul_le_mul (hα_diff 2) hw2 (abs_nonneg _) (by positivity)
    rw [← abs_mul] at hm0 hm1 hm2
    linarith [norm_nonneg Δ]
  have hz : ∀ j : Fin 2, |(θ 0).W j 0 * x + (θ 0).b j| ≤ 3 / 4 := fun j => by
    have hz0 := w2_box_protoZ0 hb 0; have hz1 := w2_box_protoZ0 hb 1; change |witness2ProtoZ0 θ j p| ≤ _
    rw [abs_le]
    rcases witness_fin2_cases j with rfl | rfl <;>
    · rcases (by have := p.isLt; omega : p.val = 0 ∨ p.val = 1 ∨ p.val = 2) with hp | hp | hp <;>
        [have hp' : p = 0 := Fin.ext hp; have hp' : p = 1 := Fin.ext hp; have hp' : p = 2 := Fin.ext hp] <;>
        rw [hp'] <;> constructor <;>
        linarith [hz0.1.1, hz0.1.2, hz0.2.1.1, hz0.2.1.2, hz0.2.2, hz1.1.1, hz1.1.2, hz1.2.1.1, hz1.2.1.2, hz1.2.2]
  have hSx : ∀ j : Fin 2,
      |(∑ c : Fin 3, α c * (θ 1).W c j) * x - (∑ c : Fin 3, α_sym c * (θ 1).W c j) * x| ≤ (1 / 25 : ℝ) * ‖Δ‖ := fun j => by
    rw [← sub_mul, ← Finset.sum_sub_distrib]; simp_rw [← sub_mul]; rw [abs_mul]
    exact (mul_le_mul (hS j) hx_abs (abs_nonneg _) (by positivity)).trans (by linarith [norm_nonneg Δ])
  have hS0 : ∀ j : Fin 2,
      |(∑ c : Fin 3, α c * (θ 1).W c j) - (∑ c : Fin 3, α_sym c * (θ 1).W c j)| ≤ (1 / 25 : ℝ) * ‖Δ‖ := fun j => by
    rw [← Finset.sum_sub_distrib]; simp_rw [← sub_mul]; exact hS j
  have hαz : ∀ (c : Fin 3) (j : Fin 2),
      |α c * ((θ 0).W j 0 * x + (θ 0).b j) - α_sym c * ((θ 0).W j 0 * x + (θ 0).b j)| ≤ (1 / 25 : ℝ) * ‖Δ‖ := fun c j => by
    rw [← sub_mul, abs_mul]
    exact (mul_le_mul (hα_diff c) (hz j) (abs_nonneg _) (by positivity)).trans (by linarith [norm_nonneg Δ])
  fin_cases k <;> simp only [PiLp.sub_apply] <;> dsimp [witness2ConeIdx, witness2LinearComboGrad]
  · exact hSx 0
  · exact hSx 1
  · exact hS0 0
  · exact hS0 1
  · exact hαz 0 0
  · exact hαz 0 1
  · exact hαz 1 0
  · exact hαz 1 1
  · exact hαz 2 0
  · exact hαz 2 1
  · exact hα_diff 0
  · exact hα_diff 1
  · exact hα_diff 2

private lemma w2_orthCompl_part2
    {θ : VanillaParams witness2Setting.model} (p : Fin 3)
    (hx_sq : witness2ProtoX p 0 ^ 2 ≤ 9 / 16) (hx_abs : |witness2ProtoX p 0| ≤ 3 / 4) :
    let v_sym : VanillaParamSpace witness2Setting.model :=
      (witness2U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witness2Setting.model)
    let θ_sym := euclidToVanillaParams v_sym
    let Δ := Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid θ)
    ‖witness2LinearComboGrad θ (witness2ProtoX p 0) (witness2ProtoCEOutGrad θ_sym p) -
        witness2LinearComboGrad θ_sym (witness2ProtoX p 0) (witness2ProtoCEOutGrad θ_sym p)‖ ≤ 4 * ‖Δ‖ := by
  intro v_sym θ_sym Δ
  have hp0 := twoLayer_swapU0_proj_layer0 witness2Model rfl rfl θ; have hp1 := w2_swapU0_proj_layer1 θ
  let d0W : ℝ := ((θ 0).W 0 0 - (θ 0).W 1 0) / 2; let d0b : ℝ := ((θ 0).b 0 - (θ 0).b 1) / 2
  let d1W : Fin 3 → ℝ := fun c => ((θ 1).W c 0 - (θ 1).W c 1) / 2
  have hΔ_sq := w2_orthCompl_norm_sq_eq θ
  set x := witness2ProtoX p 0; set α_sym := witness2ProtoCEOutGrad θ_sym p
  have hα_sym_sq : α_sym 0 ^ 2 + α_sym 1 ^ 2 + α_sym 2 ^ 2 ≤ 2 := by
    have hp_sum := witness2_prob_sum_one θ_sym p; have hp2_sum := witness2_prob_sum_one θ_sym 2
    have hp_pos := witness2_prob_pos_lt_one θ_sym p; have hp2_pos := witness2_prob_pos_lt_one θ_sym 2
    dsimp [α_sym, witness2ProtoCEOutGrad, witness2ProtoQ, witness2ProtoNoisyQ]
    split_ifs <;> nlinarith [(hp2_pos.1 0).1, (hp2_pos.1 1).1, (hp2_pos.1 2).1, (hp_pos.1 0).1, (hp_pos.1 1).1, (hp_pos.1 2).1]
  have hd1_sum : |∑ c : Fin 3, α_sym c * d1W c| ≤ ‖Δ‖ := by
    rw [← sq_le_sq₀ (abs_nonneg _) (norm_nonneg _), sq_abs, Fin.sum_univ_three, hΔ_sq]
    dsimp only [d0W, d0b, d1W]
    have h1 : (α_sym 0 * (((θ 1).W 0 0 - (θ 1).W 0 1) / 2) + α_sym 1 * (((θ 1).W 1 0 - (θ 1).W 1 1) / 2) +
          α_sym 2 * (((θ 1).W 2 0 - (θ 1).W 2 1) / 2)) ^ 2 ≤
        (α_sym 0 ^ 2 + α_sym 1 ^ 2 + α_sym 2 ^ 2) *
          ((((θ 1).W 0 0 - (θ 1).W 0 1) / 2) ^ 2 + (((θ 1).W 1 0 - (θ 1).W 1 1) / 2) ^ 2 +
            (((θ 1).W 2 0 - (θ 1).W 2 1) / 2) ^ 2) := by
      nlinarith [sq_nonneg (α_sym 0 * (((θ 1).W 1 0 - (θ 1).W 1 1) / 2) - α_sym 1 * (((θ 1).W 0 0 - (θ 1).W 0 1) / 2)),
        sq_nonneg (α_sym 0 * (((θ 1).W 2 0 - (θ 1).W 2 1) / 2) - α_sym 2 * (((θ 1).W 0 0 - (θ 1).W 0 1) / 2)),
        sq_nonneg (α_sym 1 * (((θ 1).W 2 0 - (θ 1).W 2 1) / 2) - α_sym 2 * (((θ 1).W 1 0 - (θ 1).W 1 1) / 2))]
    have h2 : (α_sym 0 ^ 2 + α_sym 1 ^ 2 + α_sym 2 ^ 2) *
          ((((θ 1).W 0 0 - (θ 1).W 0 1) / 2) ^ 2 + (((θ 1).W 1 0 - (θ 1).W 1 1) / 2) ^ 2 +
            (((θ 1).W 2 0 - (θ 1).W 2 1) / 2) ^ 2) ≤
        2 * ((((θ 0).W 0 0 - (θ 0).W 1 0) / 2) ^ 2 + (((θ 0).b 0 - (θ 0).b 1) / 2) ^ 2 +
          (((θ 1).W 0 0 - (θ 1).W 0 1) / 2) ^ 2 + (((θ 1).W 1 0 - (θ 1).W 1 1) / 2) ^ 2 +
          (((θ 1).W 2 0 - (θ 1).W 2 1) / 2) ^ 2) :=
      (mul_le_mul_of_nonneg_right hα_sym_sq (by positivity)).trans (by
        linarith [sq_nonneg (((θ 0).W 0 0 - (θ 0).W 1 0) / 2), sq_nonneg (((θ 0).b 0 - (θ 0).b 1) / 2)])
    exact h1.trans h2
  have hd0_z : |d0W * x + d0b| ≤ ‖Δ‖ := by
    rw [← sq_le_sq₀ (abs_nonneg _) (norm_nonneg _), sq_abs, hΔ_sq]
    dsimp only [d0W, d0b, d1W]
    nlinarith [sq_nonneg (((θ 0).W 0 0 - (θ 0).W 1 0) / 2 - ((θ 0).b 0 - (θ 0).b 1) / 2 * x),
      sq_nonneg (((θ 0).W 0 0 - (θ 0).W 1 0) / 2), sq_nonneg (((θ 0).b 0 - (θ 0).b 1) / 2), hx_sq,
      sq_nonneg (((θ 1).W 0 0 - (θ 1).W 0 1) / 2), sq_nonneg (((θ 1).W 1 0 - (θ 1).W 1 1) / 2), sq_nonneg (((θ 1).W 2 0 - (θ 1).W 2 1) / 2)]
  have h0_l0 : ∀ (c : Fin 3) (j : Fin 2),
      |α_sym c * ((θ 0).W j 0 * x + (θ 0).b j) - α_sym c * ((θ_sym 0).W j 0 * x + (θ_sym 0).b j)| ≤ ‖Δ‖ := fun c j => by
    rw [hp0.1 j 0, hp0.2 j, show (⟨0, by decide⟩ : Fin 2) = 0 from rfl, show (⟨1, by decide⟩ : Fin 2) = 1 from rfl]
    rcases witness_fin2_cases j with rfl | rfl
    · rw [show α_sym c * ((θ 0).W 0 0 * x + (θ 0).b 0) -
          α_sym c * (((θ 0).W 0 0 + (θ 0).W 1 0) / 2 * x + ((θ 0).b 0 + (θ 0).b 1) / 2) = α_sym c * (d0W * x + d0b) by
        dsimp [d0W, d0b]; ring, abs_mul]
      exact (mul_le_mul (witness2_ceOutGrad_abs_le_one θ_sym p c) hd0_z (abs_nonneg _) zero_le_one).trans (by linarith)
    · rw [show α_sym c * ((θ 0).W 1 0 * x + (θ 0).b 1) -
          α_sym c * (((θ 0).W 0 0 + (θ 0).W 1 0) / 2 * x + ((θ 0).b 0 + (θ 0).b 1) / 2) = -(α_sym c * (d0W * x + d0b)) by
        dsimp [d0W, d0b]; ring, abs_neg, abs_mul]
      exact (mul_le_mul (witness2_ceOutGrad_abs_le_one θ_sym p c) hd0_z (abs_nonneg _) zero_le_one).trans (by linarith)
  refine w2_norm_le_of_coord _ (norm_nonneg _) fun k => ?_
  fin_cases k <;> simp only [PiLp.sub_apply] <;> dsimp [witness2ConeIdx, witness2LinearComboGrad]
  · rw [Fin.sum_univ_three, Fin.sum_univ_three, hp1.1 0 0, hp1.1 1 0, hp1.1 2 0,
      show ((α_sym 0 * (θ 1).W 0 0 + α_sym 1 * (θ 1).W 1 0 + α_sym 2 * (θ 1).W 2 0) * x -
        (α_sym 0 * (((θ 1).W 0 0 + (θ 1).W 0 1) / 2) + α_sym 1 * (((θ 1).W 1 0 + (θ 1).W 1 1) / 2) +
          α_sym 2 * (((θ 1).W 2 0 + (θ 1).W 2 1) / 2)) * x) = (∑ c : Fin 3, α_sym c * d1W c) * x by
        rw [Fin.sum_univ_three]; dsimp [d1W]; ring, abs_mul]
    exact (mul_le_mul hd1_sum hx_abs (abs_nonneg _) (norm_nonneg _)).trans (by linarith [norm_nonneg Δ])
  · rw [Fin.sum_univ_three, Fin.sum_univ_three, hp1.1 0 1, hp1.1 1 1, hp1.1 2 1,
      show ((α_sym 0 * (θ 1).W 0 1 + α_sym 1 * (θ 1).W 1 1 + α_sym 2 * (θ 1).W 2 1) * x -
        (α_sym 0 * (((θ 1).W 0 0 + (θ 1).W 0 1) / 2) + α_sym 1 * (((θ 1).W 1 0 + (θ 1).W 1 1) / 2) +
          α_sym 2 * (((θ 1).W 2 0 + (θ 1).W 2 1) / 2)) * x) = -((∑ c : Fin 3, α_sym c * d1W c) * x) by
        rw [Fin.sum_univ_three]; dsimp [d1W]; ring, abs_neg, abs_mul]
    exact (mul_le_mul hd1_sum hx_abs (abs_nonneg _) (norm_nonneg _)).trans (by linarith [norm_nonneg Δ])
  · rw [Fin.sum_univ_three, Fin.sum_univ_three, hp1.1 0 0, hp1.1 1 0, hp1.1 2 0,
      show (α_sym 0 * (θ 1).W 0 0 + α_sym 1 * (θ 1).W 1 0 + α_sym 2 * (θ 1).W 2 0) -
        (α_sym 0 * (((θ 1).W 0 0 + (θ 1).W 0 1) / 2) + α_sym 1 * (((θ 1).W 1 0 + (θ 1).W 1 1) / 2) +
          α_sym 2 * (((θ 1).W 2 0 + (θ 1).W 2 1) / 2)) = ∑ c : Fin 3, α_sym c * d1W c by
        rw [Fin.sum_univ_three]; dsimp [d1W]; ring]; exact hd1_sum
  · rw [Fin.sum_univ_three, Fin.sum_univ_three, hp1.1 0 1, hp1.1 1 1, hp1.1 2 1,
      show (α_sym 0 * (θ 1).W 0 1 + α_sym 1 * (θ 1).W 1 1 + α_sym 2 * (θ 1).W 2 1) -
        (α_sym 0 * (((θ 1).W 0 0 + (θ 1).W 0 1) / 2) + α_sym 1 * (((θ 1).W 1 0 + (θ 1).W 1 1) / 2) +
          α_sym 2 * (((θ 1).W 2 0 + (θ 1).W 2 1) / 2)) = -(∑ c : Fin 3, α_sym c * d1W c) by
        rw [Fin.sum_univ_three]; dsimp [d1W]; ring, abs_neg]; exact hd1_sum
  · exact h0_l0 0 0
  · exact h0_l0 0 1
  · exact h0_l0 1 0
  · exact h0_l0 1 1
  · exact h0_l0 2 0
  · exact h0_l0 2 1
  all_goals (rw [sub_self, abs_zero]; exact norm_nonneg _)

private lemma w2_orthCompl_sample_lip
    {θ : VanillaParams witness2Setting.model} (hcorr : witness2Arch.StageCorridor 0 θ) :
    let v_sym : VanillaParamSpace witness2Setting.model :=
      (witness2U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witness2Setting.model)
    let θ_sym := euclidToVanillaParams v_sym
    let Δ := Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid θ)
    ∀ u : Fin 256,
      ‖vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ) -
          vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ_sym)‖ ≤ (104 / 25 : ℝ) * ‖Δ‖ := by
  intro v_sym θ_sym Δ u
  have hb := w2_box_of_inBoxCone hcorr.2.2; have hp0 := twoLayer_swapU0_proj_layer0 witness2Model rfl rfl θ
  have hz_sym : ∀ (j : Fin 2) (p : Fin 3), 0 < witness2ProtoZ0 θ_sym j p := fun j p => by
    dsimp [witness2ProtoZ0]; rw [hp0.1 j 0, hp0.2 j]
    have h0 := w2_box_protoZ0_pos hb 0 p; have h1 := w2_box_protoZ0_pos hb 1 p; dsimp [witness2ProtoZ0] at h0 h1
    change 0 < ((θ 0).W 0 0 + (θ 0).W 1 0) / 2 * witness2ProtoX p 0 + ((θ 0).b 0 + (θ 0).b 1) / 2; linarith
  set p := witness2Proto u; set x := witness2ProtoX p 0
  have hx_sq : x ^ 2 ≤ 9 / 16 := by dsimp [x, witness2ProtoX]; split_ifs <;> norm_num
  have hx_abs : |x| ≤ 3 / 4 := by dsimp [x, witness2ProtoX]; split_ifs <;> rw [abs_le] <;> constructor <;> norm_num
  have hprob_diff : ∀ c : Fin 3, |witness2ProtoProb θ c p - witness2ProtoProb θ_sym c p| ≤ (1 / 50 : ℝ) * ‖Δ‖ :=
    fun c => w2_orthCompl_prob_diff hcorr p c
  set α := witness2ProtoCEOutGrad θ p; set α_sym := witness2ProtoCEOutGrad θ_sym p
  have hα_diff : ∀ c : Fin 3, |α c - α_sym c| ≤ (1 / 25 : ℝ) * ‖Δ‖ := fun c => by
    dsimp [α, α_sym, witness2ProtoCEOutGrad, witness2ProtoQ, witness2ProtoNoisyQ]
    by_cases hp2 : p.val = 2
    · have hp2' : p = 2 := Fin.ext hp2
      simp only [hp2, ↓reduceIte]; split_ifs
      · rw [show -(witness2ProtoProb θ 0 2 + witness2ProtoProb θ 1 2) - -(witness2ProtoProb θ_sym 0 2 + witness2ProtoProb θ_sym 1 2) =
            (witness2ProtoProb θ_sym 0 2 - witness2ProtoProb θ 0 2) + (witness2ProtoProb θ_sym 1 2 - witness2ProtoProb θ 1 2) by ring]
        exact (abs_add_le _ _).trans (by rw [abs_sub_comm (witness2ProtoProb θ_sym 0 2), abs_sub_comm (witness2ProtoProb θ_sym 1 2)]; linarith [hp2' ▸ hprob_diff 0, hp2' ▸ hprob_diff 1])
      · exact (hp2' ▸ hprob_diff c).trans (by linarith [norm_nonneg Δ])
    · simp only [hp2, ↓reduceIte]; split_ifs
      · rw [show -(witness2ProtoProb θ 1 p + witness2ProtoProb θ 2 p) - -(witness2ProtoProb θ_sym 1 p + witness2ProtoProb θ_sym 2 p) =
            (witness2ProtoProb θ_sym 1 p - witness2ProtoProb θ 1 p) + (witness2ProtoProb θ_sym 2 p - witness2ProtoProb θ 2 p) by ring]
        exact (abs_add_le _ _).trans (by rw [abs_sub_comm (witness2ProtoProb θ_sym 1 p), abs_sub_comm (witness2ProtoProb θ_sym 2 p)]; linarith [hprob_diff 1, hprob_diff 2])
      · exact (hprob_diff c).trans (by linarith [norm_nonneg Δ])
  have hpart1 := w2_orthCompl_part1 hb p α α_sym Δ hx_abs hα_diff
  have hpart2 := w2_orthCompl_part2 (θ := θ) p hx_sq hx_abs
  rw [witness2_sampleCEGrad_eq θ u (fun j => w2_box_protoZ0_pos hb j p),
    witness2_sampleCEGrad_eq θ_sym u (fun j => hz_sym j p)]
  change ‖witness2LinearComboGrad θ x α - witness2LinearComboGrad θ_sym x α_sym‖ ≤ _
  rw [show witness2LinearComboGrad θ x α - witness2LinearComboGrad θ_sym x α_sym =
      (witness2LinearComboGrad θ x α - witness2LinearComboGrad θ x α_sym) +
      (witness2LinearComboGrad θ x α_sym - witness2LinearComboGrad θ_sym x α_sym) by abel]
  exact (norm_add_le _ _).trans (by linarith)

private lemma w2_orthCompl_grad_mul_bound :
    ∀ θ B, witness2Arch.StageCorridor 0 θ → 0 < witness2Arch.s_pos_of 0 θ →
      ‖Paper.Math.DynamicEoS.orthComplProj (witness2Arch.U (0 : Fin 1).castSucc)
          (vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ))‖ ≤
        (104 / 25 : ℝ) * witness2Arch.s_pos_of 0 θ := by
  intro θ B hcorr _
  set v_sym : VanillaParamSpace witness2Setting.model :=
    (witness2U0.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace witness2Setting.model)
  set θ_sym := euclidToVanillaParams v_sym
  have hzero := witness2Arch.arch_orthComplProj_grad_proj_eq_zero (0 : Fin 1).castSucc B (vanillaParamsToEuclid θ)
  have hprop := Paper.Math.DynamicEoS.orthComplProj_properties (witness2Arch.U (0 : Fin 1).castSucc)
  rw [Fin.castSucc_zero, witness2_arch_U0_eq] at hzero hprop ⊢
  rw [← sub_zero (Paper.Math.DynamicEoS.orthComplProj _ _), ← hzero, ← hprop.1]; refine (hprop.2.2 _).trans ?_
  have hsamp := w2_orthCompl_sample_lip hcorr
  change _ ≤ (104 / 25 : ℝ) * ‖Paper.Math.DynamicEoS.orthComplProj (witness2Arch.U 0) (vanillaParamsToEuclid θ)‖
  rw [witness2_arch_U0_eq, w2_euclidMiniBatchCEGrad_eq_avg, w2_euclidMiniBatchCEGrad_eq_avg,
    show euclidToVanillaParams (vanillaParamsToEuclid θ) = θ from by ext i; rfl,
    ← smul_sub, ← Finset.sum_sub_distrib, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < (64 : ℝ)⁻¹)]
  have htri : ∀ t : Finset (Fin 64),
      ‖∑ m ∈ t, (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ) -
          vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ_sym))‖ ≤
        ∑ m ∈ t, ‖vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ) -
          vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ_sym)‖ := fun t => by
    induction t using Finset.induction with
    | empty => simp
    | @insert a t ha ih =>
      rw [Finset.sum_insert ha, Finset.sum_insert ha]
      exact (norm_add_le _ _).trans (add_le_add (le_refl _) ih)
  have h1 := mul_le_mul_of_nonneg_left (htri Finset.univ) (by norm_num : (0 : ℝ) ≤ (64 : ℝ)⁻¹)
  have h2 : (64 : ℝ)⁻¹ * ∑ m : Fin 64, ‖vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ) -
        vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ_sym)‖ ≤
      (64 : ℝ)⁻¹ * ∑ _m : Fin 64, (104 / 25 : ℝ) * ‖Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid θ)‖ :=
    mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hsamp (B m)) (by norm_num)
  have h3 : (64 : ℝ)⁻¹ * ∑ _m : Fin 64, (104 / 25 : ℝ) * ‖Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid θ)‖ =
      (104 / 25 : ℝ) * ‖Paper.Math.DynamicEoS.orthComplProj witness2U0 (vanillaParamsToEuclid θ)‖ := by simp
  linarith

lemma witness2_hL_trans_bdd :
    ∀ s : Fin 1, BddAbove {x : ℝ | x = 0 ∨ ∃ θ B, witness2Arch.StageCorridor s θ ∧ 0 < witness2Arch.s_pos_of s θ ∧
      x = ‖Paper.Math.DynamicEoS.orthComplProj (witness2Arch.U s.castSucc)
          (vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ))‖ / witness2Arch.s_pos_of s θ} := fun s => by
  obtain rfl : s = 0 := Subsingleton.elim s 0
  exact witness2Arch.L_trans_sup_bddAbove_of_bound 0 (by norm_num) w2_orthCompl_grad_mul_bound

lemma witness2_L_trans_sup_le : witness2Arch.L_trans_sup 0 ≤ 1463 / 250 :=
  (witness2Arch.L_trans_sup_le_of_mul 0 (by norm_num) w2_orthCompl_grad_mul_bound).trans (by norm_num)

lemma witness2_double_supp_cap :
    ∃ M_cap : ℝ, witness2Arch.M_frob_sq_sup (completeGraphMatrix 256) 0 ≤ M_cap ∧
      2 * Real.sqrt (M_cap / ((256 : ℝ) ^ 2 * 64)) ≤ 1269 / 1000 := by
  refine ⟨1610000, ?_, ?_⟩
  · have hle := witness_M_frob_sq_sup_completeGraph_le_of_norm witness2Arch 0 (G := 323 / 100) fun θ u hcorr => by
      dsimp [VanillaStageArchitecture.g_pool_of]; rw [witness2_featProj_norm, norm_neg]
      exact (mul_le_mul_of_nonneg_left (w2_box_sampleGrad_norm_le (w2_box_of_inBoxCone hcorr.2.2) u) (by norm_num)).trans (by norm_num)
    exact hle.trans (by norm_num)
  · rw [show (1269 / 1000 : ℝ) = 2 * (1269 / 2000) by norm_num]
    exact mul_le_mul_of_nonneg_left (Real.sqrt_le_iff.mpr ⟨by norm_num, by norm_num⟩) (by norm_num)

end
end
end Paper.CoherentFitting
