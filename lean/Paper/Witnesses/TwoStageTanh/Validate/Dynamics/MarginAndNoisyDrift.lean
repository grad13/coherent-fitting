module

public import Paper.Witnesses.TwoStageTanh.Validate.Dynamics.PoincareSignal
public import Paper.Witnesses.Common.TwoLayer.LinearConeDrift
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Validate.Dynamics.MarginAndNoisyDrift

Derives explicit 2nd-order `.tanh` step curvature remainders (`c_curv_clean = [2588459/10^9,
319301/125000000]`, `c_curv_noisy = 510863419/10^9`), and proves `ts_hm_dir_affine_lb`,
`ts_hm_self_affine_lb` (`M_buf = 39/40`, `μ_ret = [399/100, 4]`), and `ts_hnoisy_affine_ub`
(`noisy_support = tsNoisySupport` of card `3`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Second-Order `.tanh` Step Curvature Remainder -/

private lemma ts_tanh_second_order_77 (z z' : ℝ) :
    |(Real.tanh z' - Real.tanh z) - (1 - Real.tanh z ^ 2) * (z' - z)| ≤ (77 / 200 : ℝ) * (z' - z) ^ 2 := by
  have hd2 : ∀ t : ℝ, |2 * Real.tanh t * (1 - Real.tanh t ^ 2)| ≤ 77 / 100 := fun t => by
    have hlt := abs_lt.mp (witness_tanh_abs_lt_one t)
    have h4 : 0 ≤ 4 - 3 * Real.tanh t ^ 2 := by nlinarith [hlt.1, hlt.2]
    have hid : (77 / 100 : ℝ) ^ 2 - (2 * Real.tanh t * (1 - Real.tanh t ^ 2)) ^ 2 =
        ((77 / 100 : ℝ) ^ 2 - 16 / 27) + 4 / 27 * (1 - 3 * Real.tanh t ^ 2) ^ 2 * (4 - 3 * Real.tanh t ^ 2) := by ring
    rw [← sq_le_sq₀ (abs_nonneg _) (by norm_num), sq_abs]; nlinarith [sq_nonneg (1 - 3 * Real.tanh t ^ 2)]
  have hlip : ∀ z₁ z₂ : ℝ, |(1 - Real.tanh z₁ ^ 2) - (1 - Real.tanh z₂ ^ 2)| ≤ (77 / 100) * |z₁ - z₂| := fun z₁ z₂ => by
    have hder : ∀ t : ℝ, HasDerivAt (fun x => 1 - Real.tanh x ^ 2) (-(2 * Real.tanh t * (1 - Real.tanh t ^ 2))) t := fun t =>
      ((hasDerivAt_const t (1 : ℝ)).sub ((Paper.Math.Splitting.Multistage.hasDerivAt_tanh_real t).pow 2)).congr_deriv (by ring)
    simpa [Real.norm_eq_abs] using Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun t _ => (hder t).hasDerivWithinAt)
      (fun t _ => by rw [Real.norm_eq_abs, abs_neg]; exact hd2 t) convex_univ (Set.mem_univ z₂) (Set.mem_univ z₁)
  have hnn : ∀ a b : ℝ, a ≤ b → |(Real.tanh b - Real.tanh a) - (1 - Real.tanh a ^ 2) * (b - a)| ≤ (77 / 200 : ℝ) * (b - a) ^ 2 := fun a b hab => by
    let f : ℝ → ℝ := fun t => Real.tanh (a + t) - Real.tanh a - (1 - Real.tanh a ^ 2) * t
    let f' : ℝ → ℝ := fun t => (1 - Real.tanh (a + t) ^ 2) - (1 - Real.tanh a ^ 2)
    have hderiv : ∀ s : ℝ, 0 ≤ s → HasDerivAt f (f' s) s := fun s _ => by
      have harg : HasDerivAt (fun t : ℝ => a + t) 1 s := ((hasDerivAt_const s a).add (hasDerivAt_id s)).congr_deriv (by ring)
      have h1 : HasDerivAt (fun t => Real.tanh (a + t)) (1 - Real.tanh (a + s) ^ 2) s :=
        ((Paper.Math.Splitting.Multistage.hasDerivAt_tanh_real (a + s)).comp s harg).congr_deriv (by ring)
      have h2 : HasDerivAt (fun t => Real.tanh a + (1 - Real.tanh a ^ 2) * t) (1 - Real.tanh a ^ 2) s :=
        ((hasDerivAt_const s (Real.tanh a)).add ((hasDerivAt_id s).const_mul (1 - Real.tanh a ^ 2))).congr_deriv (by simp)
      exact (h1.sub h2).congr_of_eventuallyEq (Filter.Eventually.of_forall fun t => by dsimp [f]; ring)
    have hres := Paper.Math.Splitting.Multistage.abs_le_half_mul_sq_of_abs_deriv_le (f := f) (f' := f') (by dsimp [f]; simp) hderiv
      (fun s hs => (hlip (a + s) a).trans (by rw [add_sub_cancel_left, abs_of_nonneg hs])) (b - a) (sub_nonneg.mpr hab)
    rw [show f (b - a) = (Real.tanh b - Real.tanh a) - (1 - Real.tanh a ^ 2) * (b - a) from by dsimp [f]; rw [add_sub_cancel]] at hres
    linarith
  rcases le_total z z' with h | h
  · exact hnn z z' h
  · have hn := hnn (-z) (-z') (neg_le_neg h); rw [Real.tanh_neg, Real.tanh_neg, neg_sq] at hn
    rw [show (-Real.tanh z' - -Real.tanh z) - (1 - Real.tanh z ^ 2) * (-z' - -z) =
        -((Real.tanh z' - Real.tanh z) - (1 - Real.tanh z ^ 2) * (z' - z)) by ring, abs_neg, show (-z' - -z) ^ 2 = (z' - z) ^ 2 by ring] at hn
    exact hn

private lemma ts_tanh_lip_seg0 {z z' : ℝ} (hz : 141125683 / 1024000000 ≤ z) (hz' : 141125683 / 1024000000 ≤ z') :
    |Real.tanh z' - Real.tanh z| ≤ (9813 / 10000 : ℝ) * |z' - z| := by
  have he_lo : (13173683859 / 10000000000 : ℝ) ≤ Real.exp (2 * (141125683 / 1024000000)) :=
    le_trans (by norm_num) (ts_dyn_exp_lb10 (by norm_num))
  have hth_lo : (1369 / 10000 : ℝ) ≤ Real.tanh (141125683 / 1024000000) :=
    (ts_dyn_tanh_bounds_of_z_iv he_lo le_rfl (by norm_num) (by norm_num) le_rfl).1
  have hs_ub : ∀ w : ℝ, 141125683 / 1024000000 ≤ w → 1 - Real.tanh w ^ 2 ≤ 9813 / 10000 :=
    fun w hw => by have hwth := hth_lo.trans (witness_tanh_mono hw); nlinarith
  rcases le_total z z' with h | h
  · rw [abs_of_nonneg (sub_nonneg.mpr (witness_tanh_mono h)), abs_of_nonneg (sub_nonneg.mpr h)]
    exact witness_tanh_deriv_mvt_ub h fun w hw => hs_ub w (hz.trans hw.1)
  · rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr (witness_tanh_mono h)), abs_sub_comm z' z, abs_of_nonneg (sub_nonneg.mpr h)]
    exact witness_tanh_deriv_mvt_ub h fun w hw => hs_ub w (hz'.trans hw.1)

private lemma ts_step_sub_eq (θ : VanillaParams tsSetting.model) (B : Fin 512 → Fin 1024)
    (idx : VanillaParamIdx tsSetting.model) :
    vanillaParamsToEuclid (vanillaCESGDStep tsSetting B θ) idx - vanillaParamsToEuclid θ idx =
      -(1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ) idx := by
  have h := congrArg (fun v : VanillaParamSpace tsSetting.model => v idx) (witness_euclid_step_eq tsSetting B θ)
  rw [PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul] at h
  have hη : tsSetting.opt.η = 1 / 200 := rfl
  rw [hη] at h; linarith

private lemma ts_gB_coord_bd {θ : VanillaParams tsSetting.model}
    (hb : TsBoxBounds θ) (hs : TsBoxHS θ) (hp : TsBoxProbs θ)
    (B : Fin 512 → Fin 1024) (idx : VanillaParamIdx tsSetting.model) :
    |vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ) idx| ≤ tsConeGradCap (tsParamIdxToFin idx) := by
  rw [ts_euclidMiniBatchCEGrad_eq_avg, PiLp.smul_apply, euclid_sum_apply, smul_eq_mul]
  refine ts_avg_abs_le (fun u => vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ) idx) B fun u => ?_
  have h := ts_box_sampleGrad_coord_le hb hs hp u (tsParamIdxToFin idx)
  change |(vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)) (tsParamIdxEquiv.symm (tsParamIdxEquiv idx))| ≤ _ at h
  rwa [tsParamIdxEquiv.symm_apply_apply] at h

private lemma ts_protoMargin_step_hid (θ : VanillaParams tsSetting.model)
    (B : Fin 512 → Fin 1024) (cp cn : Fin 3) (p : Fin 4) :
    let θ' := vanillaCESGDStep tsSetting B θ
    let g_B := vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ)
    (tsProtoMargin θ' cp cn p - tsProtoMargin θ cp cn p) -
        inner ℝ (tsProtoMarginGrad θ cp cn p) (-tsSetting.opt.η • g_B) =
      ∑ j : Fin 4, ((tsReadoutDiff θ' cp cn j - tsReadoutDiff θ cp cn j) * (tsProtoH0 θ' j p - tsProtoH0 θ j p) +
        tsReadoutDiff θ cp cn j * ((tsProtoH0 θ' j p - tsProtoH0 θ j p) - tsProtoS0 θ j p * (tsProtoZ0 θ' j p - tsProtoZ0 θ j p))) := by
  intro θ' g_B
  have hstep : vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ = -tsSetting.opt.η • g_B := by
    rw [witness_euclid_step_eq, sub_sub_cancel_left]; exact (neg_smul tsSetting.opt.η g_B).symm
  have hsel : ∀ f : Fin 3 → ℝ, ∑ c : Fin 3, ((if c = cp then (1 : ℝ) else 0) - (if c = cn then (1 : ℝ) else 0)) * f c = f cp - f cn :=
    fun f => by fin_cases cp <;> fin_cases cn <;> simp [Fin.sum_univ_three] <;> ring
  have hin : inner ℝ (tsProtoMarginGrad θ cp cn p) (-tsSetting.opt.η • g_B) =
      (∑ j : Fin 4, tsReadoutDiff θ cp cn j * tsProtoS0 θ j p * (tsProtoZ0 θ' j p - tsProtoZ0 θ j p)) +
        (∑ j : Fin 4, (tsReadoutDiff θ' cp cn j - tsReadoutDiff θ cp cn j) * tsProtoH0 θ j p) +
        (((θ' 1).b cp - (θ' 1).b cn) - ((θ 1).b cp - (θ 1).b cn)) := by
    rw [← hstep, PiLp.inner_apply, Fintype.sum_sigma, Fin.sum_univ_two]
    simp only [RCLike.inner_apply, conj_trivial, Fintype.sum_sum_type, Fintype.sum_prod_type, PiLp.sub_apply]
    have h0 : (∑ j : Fin 4, ∑ c : Fin 2, (vanillaParamsToEuclid θ' ⟨0, Sum.inl (j, c)⟩ - vanillaParamsToEuclid θ ⟨0, Sum.inl (j, c)⟩) *
          tsProtoMarginGrad θ cp cn p ⟨0, Sum.inl (j, c)⟩) +
        (∑ j : Fin 4, (vanillaParamsToEuclid θ' ⟨0, Sum.inr j⟩ - vanillaParamsToEuclid θ ⟨0, Sum.inr j⟩) * tsProtoMarginGrad θ cp cn p ⟨0, Sum.inr j⟩) =
        ∑ j : Fin 4, tsReadoutDiff θ cp cn j * tsProtoS0 θ j p * (tsProtoZ0 θ' j p - tsProtoZ0 θ j p) := by
      rw [← Finset.sum_add_distrib]; refine Finset.sum_congr rfl fun j _ => ?_; rw [Fin.sum_univ_two]
      change ((θ' 0).W j 0 - (θ 0).W j 0) * (tsReadoutDiff θ cp cn j * tsProtoS0 θ j p * tsProtoX p 0) +
          ((θ' 0).W j 1 - (θ 0).W j 1) * (tsReadoutDiff θ cp cn j * tsProtoS0 θ j p * tsProtoX p 1) +
          ((θ' 0).b j - (θ 0).b j) * (tsReadoutDiff θ cp cn j * tsProtoS0 θ j p) = _
      dsimp [tsProtoZ0]; ring
    have h1_inl : (∑ c : Fin 3, ∑ j : Fin 4, (vanillaParamsToEuclid θ' ⟨1, Sum.inl (c, j)⟩ - vanillaParamsToEuclid θ ⟨1, Sum.inl (c, j)⟩) *
          tsProtoMarginGrad θ cp cn p ⟨1, Sum.inl (c, j)⟩) = ∑ j : Fin 4, (tsReadoutDiff θ' cp cn j - tsReadoutDiff θ cp cn j) * tsProtoH0 θ j p := by
      rw [Finset.sum_comm]; refine Finset.sum_congr rfl fun j _ => ?_
      simp_rw [show ∀ c : Fin 3, (vanillaParamsToEuclid θ' ⟨1, Sum.inl (c, j)⟩ - vanillaParamsToEuclid θ ⟨1, Sum.inl (c, j)⟩) *
          tsProtoMarginGrad θ cp cn p ⟨1, Sum.inl (c, j)⟩ = ((if c = cp then (1 : ℝ) else 0) - (if c = cn then (1 : ℝ) else 0)) *
            (((θ' 1).W c j - (θ 1).W c j) * tsProtoH0 θ j p) from fun c => by
        change ((θ' 1).W c j - (θ 1).W c j) * (((if c = cp then (1 : ℝ) else 0) - (if c = cn then (1 : ℝ) else 0)) * tsProtoH0 θ j p) = _; ring]
      rw [hsel]; dsimp [tsReadoutDiff]; ring
    have h1_inr : (∑ c : Fin 3, (vanillaParamsToEuclid θ' ⟨1, Sum.inr c⟩ - vanillaParamsToEuclid θ ⟨1, Sum.inr c⟩) *
          tsProtoMarginGrad θ cp cn p ⟨1, Sum.inr c⟩) = ((θ' 1).b cp - (θ' 1).b cn) - ((θ 1).b cp - (θ 1).b cn) := by
      simp_rw [show ∀ c : Fin 3, (vanillaParamsToEuclid θ' ⟨1, Sum.inr c⟩ - vanillaParamsToEuclid θ ⟨1, Sum.inr c⟩) *
          tsProtoMarginGrad θ cp cn p ⟨1, Sum.inr c⟩ = ((if c = cp then (1 : ℝ) else 0) - (if c = cn then (1 : ℝ) else 0)) * ((θ' 1).b c - (θ 1).b c) from
        fun c => by change ((θ' 1).b c - (θ 1).b c) * ((if c = cp then (1 : ℝ) else 0) - (if c = cn then (1 : ℝ) else 0)) = _; ring]
      rw [hsel]; ring
    change _ = _; erw [h0, h1_inl, h1_inr]; ring
  rw [hin]; dsimp [tsProtoMargin]
  rw [show ((∑ j : Fin 4, tsReadoutDiff θ' cp cn j * tsProtoH0 θ' j p) + ((θ' 1).b cp - (θ' 1).b cn) -
      ((∑ j : Fin 4, tsReadoutDiff θ cp cn j * tsProtoH0 θ j p) + ((θ 1).b cp - (θ 1).b cn))) -
      ((∑ j : Fin 4, tsReadoutDiff θ cp cn j * tsProtoS0 θ j p * (tsProtoZ0 θ' j p - tsProtoZ0 θ j p)) +
        (∑ j : Fin 4, (tsReadoutDiff θ' cp cn j - tsReadoutDiff θ cp cn j) * tsProtoH0 θ j p) +
        (((θ' 1).b cp - (θ' 1).b cn) - ((θ 1).b cp - (θ 1).b cn))) =
      ∑ j : Fin 4, (tsReadoutDiff θ' cp cn j * tsProtoH0 θ' j p - tsReadoutDiff θ cp cn j * tsProtoH0 θ j p -
        tsReadoutDiff θ cp cn j * tsProtoS0 θ j p * (tsProtoZ0 θ' j p - tsProtoZ0 θ j p) -
        (tsReadoutDiff θ' cp cn j - tsReadoutDiff θ cp cn j) * tsProtoH0 θ j p) by simp only [Finset.sum_sub_distrib]; ring]
  refine Finset.sum_congr rfl fun j _ => ?_; ring

private lemma ts_protoMargin_step_rem_le {θ : VanillaParams tsSetting.model}
    (hb : TsBoxBounds θ) (hs : TsBoxHS θ) (hp : TsBoxProbs θ)
    (B : Fin 512 → Fin 1024) (cp cn : Fin 3) {p : Fin 4} (hp_eq : p = 0 ∨ p = 3)
    (hpair : (cp = 0 ∧ cn = 2) ∨ (cp = 0 ∧ cn = 1) ∨ (cp = 2 ∧ cn = 0)) :
    |(tsProtoMargin (vanillaCESGDStep tsSetting B θ) cp cn p - tsProtoMargin θ cp cn p) -
        inner ℝ (tsProtoMarginGrad θ cp cn p)
          (-tsSetting.opt.η • vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ))| ≤ 2551 / 1000000 := by
  set θ' := vanillaCESGDStep tsSetting B θ
  set g_B := vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ)
  have hg_bd := fun idx => ts_gB_coord_bd hb hs hp B idx
  rw [ts_protoMargin_step_hid θ B cp cn p]
  have hterm : ∀ j : Fin 4,
      |(tsReadoutDiff θ' cp cn j - tsReadoutDiff θ cp cn j) * (tsProtoH0 θ' j p - tsProtoH0 θ j p) +
        tsReadoutDiff θ cp cn j * ((tsProtoH0 θ' j p - tsProtoH0 θ j p) - tsProtoS0 θ j p * (tsProtoZ0 θ' j p - tsProtoZ0 θ j p))| ≤
      if j.val < 2 then (12542 / 10000000 : ℝ) else 21 / 1000000 := fun j => by
    have hdd : |tsReadoutDiff θ' cp cn j - tsReadoutDiff θ cp cn j| ≤
        (1 / 200 : ℝ) * (if j.val < 2 then (19787 / 10000 : ℝ) else 9833 / 10000) := by
      have hcp := ts_step_sub_eq θ B ⟨1, Sum.inl (cp, j)⟩; have hcn := ts_step_sub_eq θ B ⟨1, Sum.inl (cn, j)⟩
      change (θ' 1).W cp j - (θ 1).W cp j = _ at hcp; change (θ' 1).W cn j - (θ 1).W cn j = _ at hcn
      rw [show tsReadoutDiff θ' cp cn j - tsReadoutDiff θ cp cn j = -(1 / 200 : ℝ) * (g_B ⟨1, Sum.inl (cp, j)⟩ - g_B ⟨1, Sum.inl (cn, j)⟩)
          from by dsimp [tsReadoutDiff, g_B] at hcp hcn ⊢; linarith, abs_mul, abs_neg, abs_of_pos (by norm_num)]
      refine mul_le_mul_of_nonneg_left ((abs_sub _ _).trans ?_) (by norm_num)
      have g_cp := hg_bd ⟨1, Sum.inl (cp, j)⟩; have g_cn := hg_bd ⟨1, Sum.inl (cn, j)⟩
      rcases hpair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> fin_cases j <;>
        dsimp [tsParamIdxToFin, tsConeGradCap] at g_cp g_cn ⊢ <;> norm_num at g_cp g_cn ⊢ <;> linarith
    have hdz : |tsProtoZ0 θ' j p - tsProtoZ0 θ j p| ≤ (1 / 200 : ℝ) * (if j.val < 2 then (2002887 / 320000 : ℝ) else 7788 / 10000) := by
      have hx : tsProtoX p 0 = 5 / 4 ∧ tsProtoX p 1 = 1 / 64 := by rcases hp_eq with rfl | rfl <;> dsimp [tsProtoX] <;> norm_num
      have hw0 := ts_step_sub_eq θ B ⟨0, Sum.inl (j, 0)⟩; have hw1 := ts_step_sub_eq θ B ⟨0, Sum.inl (j, 1)⟩; have hb0 := ts_step_sub_eq θ B ⟨0, Sum.inr j⟩
      change (θ' 0).W j 0 - (θ 0).W j 0 = _ at hw0; change (θ' 0).W j 1 - (θ 0).W j 1 = _ at hw1; change (θ' 0).b j - (θ 0).b j = _ at hb0
      rw [show tsProtoZ0 θ' j p - tsProtoZ0 θ j p = -(1 / 200 : ℝ) * (g_B ⟨0, Sum.inl (j, 0)⟩ * (5 / 4) +
            g_B ⟨0, Sum.inl (j, 1)⟩ * (1 / 64) + g_B ⟨0, Sum.inr j⟩) from by dsimp [tsProtoZ0, g_B] at hw0 hw1 hb0 ⊢; rw [hx.1, hx.2]; linarith,
        abs_mul, abs_neg, abs_of_pos (by norm_num)]
      refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
      have g_w0 := hg_bd ⟨0, Sum.inl (j, 0)⟩; have g_w1 := hg_bd ⟨0, Sum.inl (j, 1)⟩; have g_b0 := hg_bd ⟨0, Sum.inr j⟩
      have h1 := abs_add_le (g_B ⟨0, Sum.inl (j, 0)⟩ * (5 / 4) + g_B ⟨0, Sum.inl (j, 1)⟩ * (1 / 64)) (g_B ⟨0, Sum.inr j⟩)
      have h2 := abs_add_le (g_B ⟨0, Sum.inl (j, 0)⟩ * (5 / 4)) (g_B ⟨0, Sum.inl (j, 1)⟩ * (1 / 64))
      rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 5 / 4), abs_of_pos (by norm_num : (0 : ℝ) < 1 / 64)] at h2
      fin_cases j <;> (dsimp [tsParamIdxToFin, tsConeGradCap, g_B] at g_w0 g_w1 g_b0 h1 h2 ⊢; norm_num at g_w0 g_w1 g_b0 h1 h2 ⊢; linarith)
    have hdj : |tsReadoutDiff θ cp cn j| ≤ if j.val < 2 then (10323 / 4096 : ℝ) else 1275 / 4096 := by
      by_cases hj : j.val < 2
      · simp only [hj, ↓reduceIte]; dsimp [tsReadoutDiff]; rw [abs_le]
        rcases hpair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> constructor <;>
          linarith [(hb.hW1_0_01 j hj).1, (hb.hW1_0_01 j hj).2, (hb.hW1_1_01 j hj).1, (hb.hW1_1_01 j hj).2, (hb.hW1_2_01 j hj).1, (hb.hW1_2_01 j hj).2]
      · have hj' : 2 ≤ j.val := by omega
        simp only [hj, ↓reduceIte]; dsimp [tsReadoutDiff]; rw [abs_le]
        rcases hpair with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> constructor <;>
          linarith [(hb.hW1_0_23 j hj').1, (hb.hW1_0_23 j hj').2, (hb.hW1_1_23 j hj').1, (hb.hW1_1_23 j hj').2, (hb.hW1_2_23 j hj').1, (hb.hW1_2_23 j hj').2]
    have h2 : |tsProtoH0 θ' j p - tsProtoH0 θ j p - tsProtoS0 θ j p * (tsProtoZ0 θ' j p - tsProtoZ0 θ j p)| ≤
        (77 / 200 : ℝ) * (tsProtoZ0 θ' j p - tsProtoZ0 θ j p) ^ 2 := ts_tanh_second_order_77 _ _
    have hdz_sq : (tsProtoZ0 θ' j p - tsProtoZ0 θ j p) ^ 2 ≤ ((1 / 200 : ℝ) * (if j.val < 2 then (2002887 / 320000 : ℝ) else 7788 / 10000)) ^ 2 := by
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hdz 2
    refine (abs_add_le _ _).trans ?_; rw [abs_mul, abs_mul]
    by_cases hj : j.val < 2
    · simp only [hj, ↓reduceIte] at hdd hdz hdj hdz_sq ⊢
      have hz0 : 11083 / 65536 ≤ tsProtoZ0 θ j p := by
        rw [show tsProtoZ0 θ j p = tsProtoZ0 θ j 0 from by rcases hp_eq with rfl | rfl <;> rfl]
        dsimp [tsProtoZ0, tsProtoX]; linarith [(hb.hW0_01_0 j hj).1, (hb.hW0_01_1 j hj).1, (hb.hb0_01 j hj).1]
      have h1 : |tsProtoH0 θ' j p - tsProtoH0 θ j p| ≤ (9813 / 10000 : ℝ) * ((1 / 200 : ℝ) * (2002887 / 320000)) :=
        (ts_tanh_lip_seg0 (hz0.trans' (by norm_num)) (by linarith [(abs_le.mp hdz).1])).trans (mul_le_mul_of_nonneg_left hdz (by norm_num))
      have hm1 := mul_le_mul hdd h1 (abs_nonneg _) (by norm_num)
      have hm2 := mul_le_mul hdj (h2.trans (mul_le_mul_of_nonneg_left hdz_sq (by norm_num))) (abs_nonneg _) (by norm_num)
      norm_num at hm1 hm2; linarith
    · simp only [hj, ↓reduceIte] at hdd hdz hdj hdz_sq ⊢
      have hm1 := mul_le_mul hdd ((witness_tanh_one_lip (tsProtoZ0 θ' j p) (tsProtoZ0 θ j p)).trans hdz) (abs_nonneg _) (by norm_num)
      have hm2 := mul_le_mul hdj (h2.trans (mul_le_mul_of_nonneg_left hdz_sq (by norm_num))) (abs_nonneg _) (by norm_num)
      dsimp [tsProtoH0] at hm1 hm2 ⊢; norm_num at hm1 hm2; linarith
  refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun j _ => hterm j).trans ?_); rw [Fin.sum_univ_four]; norm_num

private lemma ts_coarse_step_rem_le {θ : VanillaParams tsSetting.model}
    (hcorr : tsArch.StageCorridor 0 θ) (hb : TsBoxBounds θ) (hs : TsBoxHS θ) (hp : TsBoxProbs θ)
    (B : Fin 512 → Fin 1024) (p : Fin 4) :
    |(tsCoarsePerturbProto (vanillaCESGDStep tsSetting B θ) p - tsCoarsePerturbProto θ p) -
        inner ℝ (tsCoarseGradProto θ p)
          (-tsSetting.opt.η • vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ))| ≤ 263 / 10000000 := by
  set θ' := vanillaCESGDStep tsSetting B θ; set g_B := vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ)
  have hstep : vanillaParamsToEuclid θ' - vanillaParamsToEuclid θ = -tsSetting.opt.η • g_B := by
    rw [witness_euclid_step_eq, sub_sub_cancel_left]; exact (neg_smul tsSetting.opt.η g_B).symm
  have hdw : tsArch.Δw_of 0 θ' - tsArch.Δw_of 0 θ = -tsSetting.opt.η • tsArch.g_Δw_of 0 θ B := by
    rw [tsArch.hΔw_step_loc 0 θ B hcorr.1 hcorr.2.1, sub_sub_cancel_left, neg_smul]
  set x_p : VanillaInputEuclid tsSetting := WithLp.toLp 2 (tsProtoX p)
  set δ : ℝ := inner ℝ (tsArch.Δw_of 0 θ' - tsArch.Δw_of 0 θ) x_p
  have hg_unit : ∀ (j : Fin 4) (c : Fin 2), vanillaFirstLayerUnitGrad tsSetting j B θ c =
      g_B ⟨0, Sum.inl (j, c)⟩ := fun j c => by
    change (vanillaMiniBatchCEGrad tsSetting B θ 0).W j c = (vanillaMiniBatchCEGrad tsSetting B (euclidToVanillaParams (vanillaParamsToEuclid θ)) 0).W j c
    rw [show euclidToVanillaParams (vanillaParamsToEuclid θ) = θ from by ext i; rfl]
  have hδ_lin : δ = -(1 / 200 : ℝ) * ((1 / 2 : ℝ) * ((g_B ⟨0, Sum.inl (0, 0)⟩ * tsProtoX p 0 + g_B ⟨0, Sum.inl (0, 1)⟩ * tsProtoX p 1) -
      (g_B ⟨0, Sum.inl (1, 0)⟩ * tsProtoX p 0 + g_B ⟨0, Sum.inl (1, 1)⟩ * tsProtoX p 1))) := by
    have hsp : tsArch.splitPair 0 = (⟨0, by dsimp [tsSetting, tsModel]; decide⟩, ⟨1, by dsimp [tsSetting, tsModel]; decide⟩) := rfl
    dsimp only [δ]; rw [hdw]; dsimp only [VanillaStageArchitecture.g_Δw_of, x_p]
    rw [hsp, real_inner_smul_left, PiLp.inner_apply]; erw [Fin.sum_univ_two]
    simp only [RCLike.inner_apply, conj_trivial, PiLp.smul_apply, PiLp.sub_apply, smul_eq_mul]
    change -tsSetting.opt.η * (tsProtoX p 0 * ((1 / 2 : ℝ) * (vanillaFirstLayerUnitGrad tsSetting 0 B θ 0 - vanillaFirstLayerUnitGrad tsSetting 1 B θ 0)) +
        tsProtoX p 1 * ((1 / 2 : ℝ) * (vanillaFirstLayerUnitGrad tsSetting 0 B θ 1 - vanillaFirstLayerUnitGrad tsSetting 1 B θ 1))) = _
    rw [hg_unit 0 0, hg_unit 1 0, hg_unit 0 1, hg_unit 1 1, show tsSetting.opt.η = (1 / 200 : ℝ) from rfl]; ring
  have hinner_eq : inner ℝ (tsCoarseGradProto θ p) (-tsSetting.opt.η • g_B) = tsCoarseGradScalar θ p * (2 * δ) := by
    rw [← hstep, PiLp.inner_apply, Fintype.sum_sigma, Fin.sum_univ_two]
    simp only [RCLike.inner_apply, conj_trivial, Fintype.sum_sum_type, Fintype.sum_prod_type, PiLp.sub_apply]
    have hz : ∀ x, tsCoarseGradProto θ p ⟨1, x⟩ = 0 := fun _ => by simp [tsCoarseGradProto]
    have hzr : ∀ x, tsCoarseGradProto θ p ⟨0, Sum.inr x⟩ = 0 := fun _ => by simp [tsCoarseGradProto]
    simp only [hz, hzr, mul_zero, Finset.sum_const_zero, add_zero]
    change (∑ j : Fin 4, ∑ c : Fin 2,
      ((vanillaParamsToEuclid θ').ofLp ⟨0, Sum.inl (j, c)⟩ - (vanillaParamsToEuclid θ).ofLp ⟨0, Sum.inl (j, c)⟩) *
        (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inl (j, c)⟩) = _
    rw [Fin.sum_univ_four]; simp only [Fin.sum_univ_two]
    have hc00 : (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inl (0, 0)⟩ = tsCoarseGradScalar θ p * tsProtoX p 0 := rfl
    have hc01 : (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inl (0, 1)⟩ = tsCoarseGradScalar θ p * tsProtoX p 1 := rfl
    have hc10 : (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inl (1, 0)⟩ = -(tsCoarseGradScalar θ p * tsProtoX p 0) := rfl
    have hc11 : (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inl (1, 1)⟩ = -(tsCoarseGradScalar θ p * tsProtoX p 1) := rfl
    have hc2 : ∀ c, (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inl (2, c)⟩ = 0 := fun _ => rfl
    have hc3 : ∀ c, (tsCoarseGradProto θ p).ofLp ⟨0, Sum.inl (3, c)⟩ = 0 := fun _ => rfl
    rw [hc00, hc01, hc10, hc11, hc2 0, hc2 1, hc3 0, hc3 1]
    rw [ts_step_sub_eq θ B ⟨0, Sum.inl (0, 0)⟩, ts_step_sub_eq θ B ⟨0, Sum.inl (1, 0)⟩,
      ts_step_sub_eq θ B ⟨0, Sum.inl (0, 1)⟩, ts_step_sub_eq θ B ⟨0, Sum.inl (1, 1)⟩, hδ_lin]; ring
  have hrem_bd : |(tsCoarsePerturbProto θ' p - tsCoarsePerturbProto θ p) - inner ℝ (tsCoarseGradProto θ p) (-tsSetting.opt.η • g_B)| ≤
      (3 / 32 : ℝ) * (77 / 100) * δ ^ 2 := by
    rw [show (tsCoarsePerturbProto θ' p - tsCoarsePerturbProto θ p) - inner ℝ (tsCoarseGradProto θ p) (-tsSetting.opt.η • g_B) =
        (3 / 32 : ℝ) * (((Real.tanh (inner ℝ (tsArch.w_bar 0 + tsArch.Δw_of 0 θ') x_p) - Real.tanh (inner ℝ (tsArch.w_bar 0 + tsArch.Δw_of 0 θ) x_p)) -
            (1 - Real.tanh (inner ℝ (tsArch.w_bar 0 + tsArch.Δw_of 0 θ) x_p) ^ 2) * δ) +
          ((Real.tanh (inner ℝ (tsArch.w_bar 0 - tsArch.Δw_of 0 θ') x_p) - Real.tanh (inner ℝ (tsArch.w_bar 0 - tsArch.Δw_of 0 θ) x_p)) -
            (1 - Real.tanh (inner ℝ (tsArch.w_bar 0 - tsArch.Δw_of 0 θ) x_p) ^ 2) * (-δ))) from by rw [hinner_eq]; dsimp [tsCoarsePerturbProto, tsCoarseGradScalar]; simp only [inner_add_left, inner_sub_left]; ring,
      abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 3 / 32)]
    have t1 := ts_tanh_second_order_77 (inner ℝ (tsArch.w_bar 0 + tsArch.Δw_of 0 θ) x_p) (inner ℝ (tsArch.w_bar 0 + tsArch.Δw_of 0 θ') x_p)
    have t2 := ts_tanh_second_order_77 (inner ℝ (tsArch.w_bar 0 - tsArch.Δw_of 0 θ) x_p) (inner ℝ (tsArch.w_bar 0 - tsArch.Δw_of 0 θ') x_p)
    rw [show inner ℝ (tsArch.w_bar 0 + tsArch.Δw_of 0 θ') x_p - inner ℝ (tsArch.w_bar 0 + tsArch.Δw_of 0 θ) x_p = δ from by rw [← inner_sub_left]; dsimp [δ]; congr 1; abel] at t1
    rw [show inner ℝ (tsArch.w_bar 0 - tsArch.Δw_of 0 θ') x_p - inner ℝ (tsArch.w_bar 0 - tsArch.Δw_of 0 θ) x_p = -δ from by rw [← inner_sub_left]; dsimp [δ]; rw [← inner_neg_left]; congr 1; abel, neg_sq] at t2
    have h12 := (abs_add_le _ _).trans (add_le_add t1 t2)
    nlinarith
  have hδ_bd : |δ| ≤ (1 / 200 : ℝ) * (3817 / 1000) := by
    have g0 : |g_B.ofLp ⟨0, Sum.inl (0, 0)⟩| ≤ 30529 / 10000 :=
      (ts_gB_coord_bd hb hs hp B ⟨0, Sum.inl (0, 0)⟩).trans (by dsimp [tsParamIdxToFin, tsConeGradCap]; norm_num)
    have g1 : |g_B.ofLp ⟨0, Sum.inl (0, 1)⟩| ≤ 191 / 5000 :=
      (ts_gB_coord_bd hb hs hp B ⟨0, Sum.inl (0, 1)⟩).trans (by dsimp [tsParamIdxToFin, tsConeGradCap]; norm_num)
    have g2 : |g_B.ofLp ⟨0, Sum.inl (1, 0)⟩| ≤ 30529 / 10000 :=
      (ts_gB_coord_bd hb hs hp B ⟨0, Sum.inl (1, 0)⟩).trans (by dsimp [tsParamIdxToFin, tsConeGradCap]; norm_num)
    have g3 : |g_B.ofLp ⟨0, Sum.inl (1, 1)⟩| ≤ 191 / 5000 :=
      (ts_gB_coord_bd hb hs hp B ⟨0, Sum.inl (1, 1)⟩).trans (by dsimp [tsParamIdxToFin, tsConeGradCap]; norm_num)
    have hx0 : |tsProtoX p 0| ≤ 5 / 4 := by fin_cases p <;> dsimp [tsProtoX] <;> norm_num
    have hx1 : |tsProtoX p 1| ≤ 1 / 64 := by fin_cases p <;> dsimp [tsProtoX] <;> norm_num
    rw [hδ_lin, abs_mul, abs_neg, abs_of_pos (by norm_num)]; refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
    rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
    have hj : ∀ a b : ℝ, |a| ≤ 30529 / 10000 → |b| ≤ 191 / 5000 → |a * tsProtoX p 0 + b * tsProtoX p 1| ≤ 3817 / 1000 := fun a b ha hb' =>
      (abs_add_le _ _).trans (by rw [abs_mul, abs_mul]; nlinarith [mul_le_mul ha hx0 (abs_nonneg _) (by norm_num), mul_le_mul hb' hx1 (abs_nonneg _) (by norm_num)])
    have hsub := (abs_sub _ _).trans (add_le_add (hj _ _ g0 g1) (hj _ _ g2 g3))
    linarith
  have hδ_sq : δ ^ 2 ≤ ((1 / 200 : ℝ) * (3817 / 1000)) ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hδ_bd 2
  exact (hrem_bd.trans (mul_le_mul_of_nonneg_left hδ_sq (by norm_num))).trans (by norm_num)

private lemma ts_stageMarginObs_step_rem_le (s : Fin 2) {θ : VanillaParams tsSetting.model}
    (hcorr : tsArch.StageCorridor s θ) (B : Fin 512 → Fin 1024) :
    |(tsArch.stageMarginObs s (vanillaCESGDStep tsSetting B θ) - tsArch.stageMarginObs s θ) -
        inner ℝ (corridorStageMarginGrad tsArch s θ) (-tsSetting.opt.η • vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ))| ≤
      if s.val = 0 then (2588459 / 1000000000 : ℝ) else 319301 / 125000000 := by
  have hb := ts_boxBounds_of_inBoxCone hcorr.2.2; have hs := ts_box_hs hb; have hp := ts_box_probs hb hs
  set θ' := vanillaCESGDStep tsSetting B θ
  rcases witness_fin2_cases s with rfl | rfl
  · simp only [Fin.val_zero, ↓reduceIte]; rw [ts_corridorStageMarginGrad_0_eq, ts_stageMarginObs_0_eq θ', ts_stageMarginObs_0_eq θ]; dsimp [tsGradM0]
    rw [inner_add_left, real_inner_smul_left, inner_add_left, inner_add_left, inner_add_left, real_inner_smul_left]
    have hm := abs_le.mp (ts_protoMargin_step_rem_le hb hs hp B 0 2 (Or.inl rfl) (Or.inl ⟨rfl, rfl⟩))
    have h0 := abs_le.mp (ts_coarse_step_rem_le hcorr hb hs hp B 0); have h1 := abs_le.mp (ts_coarse_step_rem_le hcorr hb hs hp B 1)
    have h2 := abs_le.mp (ts_coarse_step_rem_le hcorr hb hs hp B 2); have h3 := abs_le.mp (ts_coarse_step_rem_le hcorr hb hs hp B 3)
    rw [abs_le]; constructor <;> linarith
  · simp only [Fin.val_one, one_ne_zero, ↓reduceIte]; rw [ts_corridorStageMarginGrad_1_eq, ts_stageMarginObs_1_eq θ', ts_stageMarginObs_1_eq θ]
    exact (ts_protoMargin_step_rem_le hb hs hp B 0 1 (Or.inl rfl) (Or.inr (Or.inl ⟨rfl, rfl⟩))).trans (by norm_num)

/-! ## Section 2: Clean Stage Drift (`ts_hm_dir_affine_lb`, `ts_hm_self_affine_lb`) -/

private lemma ts_avg_inner_eq (v : VanillaParamSpace tsSetting.model) (θ : VanillaParams tsSetting.model) (B : Fin 512 → Fin 1024) :
    (512 : ℝ)⁻¹ * ∑ i : Fin 512, tsSetting.opt.η * inner ℝ v (-vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting (B i) θ)) =
      inner ℝ v (-tsSetting.opt.η • vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ)) := by
  rw [← tsParamToFeat_inner, ts_euclidMiniBatchCEGrad_eq_avg, map_smul, map_smul, map_sum,
    real_inner_smul_right, real_inner_smul_right, inner_sum, Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← tsParamToFeat_inner, map_neg, inner_neg_right]; ring

private lemma ts_clean_X_props (s : Fin 2) {θ : VanillaParams tsSetting.model}
    (hcorr : tsArch.StageCorridor s θ) (hm : tsArch.stageMarginObs s θ < 39 / 40) :
    let X : Fin 1024 → ℝ := fun u => tsSetting.opt.η * inner ℝ (corridorStageMarginGrad tsArch s θ) (-vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ))
    (∀ u : Fin 1024, |X u| ≤ tsSetting.opt.η * max 1 (tsArch.κ_hit_sup s)) ∧
    ((1024 : ℝ)⁻¹ * ∑ u : Fin 1024, X u = tsSetting.opt.η * inner ℝ (corridorStageMarginGrad tsArch s θ) (-vanillaEuclidPoolCEGrad tsSetting (vanillaParamsToEuclid θ))) ∧
    ∀ B : Fin 512 → Fin 1024, ((512 : ℝ)⁻¹ * ∑ i : Fin 512, X (B i)) - (if s.val = 0 then (2588459 / 1000000000 : ℝ) else 319301 / 125000000) ≤
        tsArch.stageMarginObs s (vanillaCESGDStep tsSetting B θ) - tsArch.stageMarginObs s θ := by
  intro X; have hη : 0 ≤ tsSetting.opt.η := by dsimp [tsSetting, tsOpt]; norm_num
  have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  refine ⟨fun u => ?_, ?_, fun B => ?_⟩
  · dsimp [X]; rw [abs_mul, abs_of_nonneg hη]; refine mul_le_mul_of_nonneg_left ?_ hη
    have hle := tsArch.le_κ_hit_sup s θ (fun _ => u) 0 hcorr hm le_rfl zero_le_one
    have hseg0 : stepSegmentPoint tsSetting θ (fun _ => u) 0 = θ := by dsimp [stepSegmentPoint]; rw [zero_mul, zero_smul, sub_zero]; ext i; rfl
    have hmb : vanillaEuclidMiniBatchCEGrad tsSetting (fun _ => u) (vanillaParamsToEuclid θ) = vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ) := by
      rw [ts_euclidMiniBatchCEGrad_eq_avg, Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
      rw [show (512 : ℝ)⁻¹ * ((512 : ℕ) : ℝ) = 1 by norm_num, one_smul]
    rw [hseg0, hmb] at hle; exact hle.trans (le_max_right _ _)
  · dsimp [X, vanillaEuclidPoolCEGrad]; rw [hrt, ← Finset.mul_sum, inner_neg_right, real_inner_smul_right, inner_sum]; simp_rw [inner_neg_right, Finset.sum_neg_distrib]; ring
  · rw [ts_avg_inner_eq]; linarith [(abs_le.mp (ts_stageMarginObs_step_rem_le s hcorr B)).1]

private lemma ts_vecMean_g_pool_eq (s : Fin 2) (θ : VanillaParams tsSetting.model) :
    vecMean (uniformPoolProb 1024) (tsArch.g_pool_of s θ) =
      (1473 / 500 : ℝ) • tsParamToFeat (-vanillaEuclidPoolCEGrad tsSetting (vanillaParamsToEuclid θ)) := by
  dsimp [vecMean, uniformPoolProb, VanillaStageArchitecture.g_pool_of, tsArch, vanillaEuclidPoolCEGrad]
  simp_rw [show ∀ u : Fin 1024, (1024 : ℝ)⁻¹ • ((1473 / 500 : ℝ) • tsParamToFeat (-vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ))) =
      (-((1024 : ℝ)⁻¹ * (1473 / 500 : ℝ))) • tsParamToFeat (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)) from
    fun u => by rw [map_neg, smul_neg, smul_neg, smul_smul, neg_smul], ← Finset.smul_sum]
  rw [show euclidToVanillaParams (vanillaParamsToEuclid θ) = θ from by ext i; rfl, map_neg, map_smul, map_sum, smul_neg, smul_smul, ← neg_smul, mul_comm]

private lemma ts_sat_norm_and_drift (s : Fin 2) (θ : VanillaParams tsSetting.model)
    (hcorr : tsArch.StageCorridor s θ) (hm : tsArch.stageMarginObs s θ < 39 / 40) :
    ‖tsParamToFeat (corridorStageMarginGrad tsArch s θ)‖ ≤ (if s.val = 0 then (29469 / 5000 : ℝ) else 29461 / 5000) ∧
      (if s.val = 0 then (22563 / 5000 : ℝ) else 5651 / 1250) ≤
        inner ℝ (corridorStageMarginGrad tsArch s θ) (-vanillaEuclidPoolCEGrad tsSetting (vanillaParamsToEuclid θ)) :=
  ⟨by rw [tsParamToFeat_norm]; exact ts_sat_marginGrad_norm_le s hcorr hm, ts_corr_margin_drift_lb s hcorr hm⟩

lemma ts_hm_dir_affine_lb (s : Fin 2) (θ : VanillaParams tsSetting.model)
    (hcorr : tsArch.StageCorridor s θ) (_hs_pos : 0 < tsArch.s_pos_of s θ) (hm : tsArch.stageMarginObs s θ < tsArch.γ₀) :
    ∃ (X : Fin 1024 → ℝ) (c_curv : ℝ),
      (∀ u : Fin 1024, |X u| ≤ tsSetting.opt.η * max 1 (tsArch.κ_hit_sup s)) ∧
      tsSetting.opt.η * inner ℝ (tsUDir s θ) (vecMean (uniformPoolProb 1024) (tsArch.g_pool_of s θ)) ≤ ((1024 : ℝ)⁻¹ * ∑ u : Fin 1024, X u) - c_curv ∧
      ∀ B : Fin 512 → Fin 1024, ((512 : ℝ)⁻¹ * ∑ i : Fin 512, X (B i)) - c_curv ≤
          tsArch.stageMarginObs s (vanillaCESGDStep tsSetting B θ) - tsArch.stageMarginObs s θ := by
  have hp := ts_clean_X_props s hcorr hm
  refine ⟨_, if s.val = 0 then (2588459 / 1000000000 : ℝ) else 319301 / 125000000, hp.1, ?_, hp.2.2⟩
  rw [hp.2.1]; erw [ts_vecMean_g_pool_eq]; obtain ⟨hgn, hlb⟩ := ts_sat_norm_and_drift s θ hcorr hm
  have hu : tsUDir s θ = (if s.val = 0 then (29469 / 5000 : ℝ)⁻¹ else (29461 / 5000)⁻¹) • tsParamToFeat (corridorStageMarginGrad tsArch s θ) := by
    dsimp [tsUDir]; rcases witness_fin2_cases s with rfl | rfl
    · simp only [Fin.val_zero, ↓reduceIte] at hgn ⊢; split_ifs with h; rfl; exact absurd hgn h
    · simp only [Fin.val_one, one_ne_zero, ↓reduceIte] at hgn ⊢; split_ifs with h; rfl; exact absurd hgn h
  rw [hu, real_inner_smul_left, real_inner_smul_right, tsParamToFeat_inner, show tsSetting.opt.η = (1 / 200 : ℝ) from rfl]
  rcases witness_fin2_cases s with rfl | rfl
  · simp only [Fin.val_zero, ↓reduceIte] at hlb ⊢; linarith
  · simp only [Fin.val_one, one_ne_zero, ↓reduceIte] at hlb ⊢; linarith

lemma ts_hm_self_affine_lb (s : Fin 2) (θ : VanillaParams tsSetting.model)
    (hcorr : tsArch.StageCorridor s θ) (hm : tsArch.stageMarginObs s θ < 39 / 40) :
    ∃ (X : Fin 1024 → ℝ) (c_curv : ℝ),
      (∀ u : Fin 1024, |X u| ≤ tsSetting.opt.η * max 1 (tsArch.κ_hit_sup s)) ∧
      tsSetting.opt.η * (if s.val = 0 then (399 / 100 : ℝ) else 4) ≤ ((1024 : ℝ)⁻¹ * ∑ u : Fin 1024, X u) - c_curv ∧
      ∀ B : Fin 512 → Fin 1024, ((512 : ℝ)⁻¹ * ∑ i : Fin 512, X (B i)) - c_curv ≤
          tsArch.stageMarginObs s (vanillaCESGDStep tsSetting B θ) - tsArch.stageMarginObs s θ := by
  have hp := ts_clean_X_props s hcorr hm
  refine ⟨_, if s.val = 0 then (2588459 / 1000000000 : ℝ) else 319301 / 125000000, hp.1, ?_, hp.2.2⟩
  rw [hp.2.1, show tsSetting.opt.η = (1 / 200 : ℝ) from rfl]; have hlb := (ts_sat_norm_and_drift s θ hcorr hm).2
  rcases witness_fin2_cases s with rfl | rfl
  · simp only [Fin.val_zero, ↓reduceIte] at hlb ⊢; linarith
  · simp only [Fin.val_one, one_ne_zero, ↓reduceIte] at hlb ⊢; linarith

/-! ## Section 3: Noisy-Margin Affine Dilution (`tsNoisySupport`, card `3`) -/

private lemma ts_protoMarginGrad_02_01_inner_nonneg {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) :
    0 ≤ inner ℝ (tsProtoMarginGrad θ 0 2 0) (tsProtoMarginGrad θ 0 1 0) := by
  rw [PiLp.inner_apply, Fintype.sum_sigma, Fin.sum_univ_two]
  simp only [RCLike.inner_apply, conj_trivial, Fintype.sum_sum_type, Fintype.sum_prod_type]
  have h0_eq : (∑ j : Fin 4, ∑ c : Fin 2, tsProtoMarginGrad θ 0 1 0 ⟨0, Sum.inl (j, c)⟩ * tsProtoMarginGrad θ 0 2 0 ⟨0, Sum.inl (j, c)⟩) +
      (∑ j : Fin 4, tsProtoMarginGrad θ 0 1 0 ⟨0, Sum.inr j⟩ * tsProtoMarginGrad θ 0 2 0 ⟨0, Sum.inr j⟩) =
      (10497 / 4096 : ℝ) * ∑ j : Fin 4, tsReadoutDiff θ 0 2 j * tsReadoutDiff θ 0 1 j * tsProtoS0 θ j 0 ^ 2 := by
    rw [← Finset.sum_add_distrib, Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => ?_; rw [Fin.sum_univ_two]
    change (tsReadoutDiff θ 0 1 j * tsProtoS0 θ j 0 * tsProtoX 0 0) * (tsReadoutDiff θ 0 2 j * tsProtoS0 θ j 0 * tsProtoX 0 0) +
      (tsReadoutDiff θ 0 1 j * tsProtoS0 θ j 0 * tsProtoX 0 1) * (tsReadoutDiff θ 0 2 j * tsProtoS0 θ j 0 * tsProtoX 0 1) +
      (tsReadoutDiff θ 0 1 j * tsProtoS0 θ j 0) * (tsReadoutDiff θ 0 2 j * tsProtoS0 θ j 0) = _
    dsimp [tsProtoX]; ring
  have h1_eq : (∑ c : Fin 3, ∑ j : Fin 4, tsProtoMarginGrad θ 0 1 0 ⟨1, Sum.inl (c, j)⟩ * tsProtoMarginGrad θ 0 2 0 ⟨1, Sum.inl (c, j)⟩) +
      (∑ c : Fin 3, tsProtoMarginGrad θ 0 1 0 ⟨1, Sum.inr c⟩ * tsProtoMarginGrad θ 0 2 0 ⟨1, Sum.inr c⟩) = (∑ j : Fin 4, tsProtoH0 θ j 0 ^ 2) + 1 := by
    simp only [Fin.sum_univ_three, Fin.sum_univ_four]; dsimp [tsProtoMarginGrad]; norm_num; ring
  have hw0_term : -(2 * (1 / 256 : ℝ)) ≤ ∑ j : Fin 4, tsReadoutDiff θ 0 2 j * tsReadoutDiff θ 0 1 j * tsProtoS0 θ j 0 ^ 2 := by
    rw [Fin.sum_univ_four]
    have ht01 : ∀ j : Fin 4, j.val < 2 → 0 ≤ tsReadoutDiff θ 0 2 j * tsReadoutDiff θ 0 1 j * tsProtoS0 θ j 0 ^ 2 :=
      fun j hj => mul_nonneg (mul_nonneg (by dsimp [tsReadoutDiff]; linarith [(hb.hW1_0_01 j hj).1, (hb.hW1_2_01 j hj).2])
        (by dsimp [tsReadoutDiff]; linarith [(hb.hW1_0_01 j hj).1, (hb.hW1_1_01 j hj).2])) (sq_nonneg _)
    have ht23 : ∀ j : Fin 4, 2 ≤ j.val → -(1 / 256 : ℝ) ≤ tsReadoutDiff θ 0 2 j * tsReadoutDiff θ 0 1 j * tsProtoS0 θ j 0 ^ 2 := fun j hj => by
      have hd12 : -63 / 512 ≤ (θ 1).W 1 j - (θ 1).W 2 j ∧ (θ 1).W 1 j - (θ 1).W 2 j ≤ 253 / 2048 :=
        ⟨by linarith [(hb.hW1_1_23 j hj).1, (hb.hW1_2_23 j hj).2], by linarith [(hb.hW1_1_23 j hj).2, (hb.hW1_2_23 j hj).1]⟩
      have hprod : -(1 / 256 : ℝ) ≤ tsReadoutDiff θ 0 2 j * tsReadoutDiff θ 0 1 j := by
        dsimp [tsReadoutDiff]
        nlinarith [sq_nonneg ((θ 1).W 0 j - ((θ 1).W 1 j + (θ 1).W 2 j) / 2), hd12.1, hd12.2]
      have hr := witness_tanh_deriv_range (tsProtoZ0 θ j 0); change 0 < tsProtoS0 θ j 0 ∧ tsProtoS0 θ j 0 ≤ 1 at hr
      have hs_sq : tsProtoS0 θ j 0 ^ 2 ≤ 1 := by nlinarith [hr.1, hr.2]
      nlinarith [sq_nonneg (tsProtoS0 θ j 0), hprod, hs_sq]
    linarith [ht01 0 (by decide), ht01 1 (by decide), ht23 2 (by decide), ht23 3 (by decide)]
  have hh_nn : 0 ≤ ∑ j : Fin 4, tsProtoH0 θ j 0 ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  dsimp [tsSetting, tsModel] at *; rw [h0_eq, h1_eq]; linarith [mul_le_mul_of_nonneg_left hw0_term (by norm_num : (0 : ℝ) ≤ 10497 / 4096)]

lemma ts_hnoisy_affine_ub (θ : VanillaParams tsSetting.model) (hcorr : tsArch.InAllCorridors θ) :
    ∃ X : Fin 1024 → ℝ,
      (∀ u : Fin 1024, |X u| ≤ tsSetting.opt.η * max 1 tsArch.L_noisy_sup) ∧
      (∀ u : Fin 1024, u ∉ tsNoisySupport → X u ≤ 0) ∧
      ∀ B : Fin 512 → Fin 1024, tsArch.m_noisy_of (vanillaCESGDStep tsSetting B θ) - tsArch.m_noisy_of θ ≤
          ((512 : ℝ)⁻¹ * ∑ i : Fin 512, X (B i)) + tsSetting.opt.η * (510863419 / 1000000000) := by
  have hb := ts_boxBounds_of_inBoxCone (hcorr 0).2.2; have hs := ts_box_hs hb; have hp := ts_box_probs hb hs
  have hη : 0 ≤ tsSetting.opt.η := by dsimp [tsSetting, tsOpt]; norm_num
  refine ⟨fun u => tsSetting.opt.η * inner ℝ (tsGradMNoisy θ) (-vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)),
    fun u => ?_, fun u hu => ?_, fun B => ?_⟩
  · rw [abs_mul, abs_of_nonneg hη]; refine mul_le_mul_of_nonneg_left ?_ hη
    have hle := tsArch.le_L_noisy_sup Nat.zero_lt_two θ (fun _ => u) 0 hcorr le_rfl zero_le_one
    have hseg0 : stepSegmentPoint tsSetting θ (fun _ => u) 0 = θ := by dsimp [stepSegmentPoint]; rw [zero_mul, zero_smul, sub_zero]; ext i; rfl
    have hmb : vanillaEuclidMiniBatchCEGrad tsSetting (fun _ => u) (vanillaParamsToEuclid θ) = vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ) := by
      rw [ts_euclidMiniBatchCEGrad_eq_avg, Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul]
      rw [show (512 : ℝ)⁻¹ * ((512 : ℕ) : ℝ) = 1 by norm_num, one_smul]
    rw [hseg0] at hle
    change |inner ℝ (corridorSubsetMarginGrad tsSetting tsNoisyPool 2 0 θ) (-vanillaEuclidMiniBatchCEGrad tsSetting (fun _ => u) (vanillaParamsToEuclid θ))| ≤ _ at hle
    rw [ts_corridorSubsetMarginGrad_noisy_eq, hmb] at hle; exact hle.trans (le_max_right _ _)
  · have hp0 : tsProto u = 0 := by by_contra hne; exact hu (Finset.mem_filter.mpr ⟨Finset.mem_univ u, hne⟩)
    have hneg_samp : -vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ) =
        tsProtoSoftmax θ 1 0 • tsProtoMarginGrad θ 0 1 0 + tsProtoSoftmax θ 2 0 • tsProtoMarginGrad θ 0 2 0 := by
      rw [ts_sampleCEGrad_eq, hp0]; have hsum := ts_protoSoftmax_sum_one θ 0
      have hce0 : tsProtoCEOutGrad θ 0 0 = -(tsProtoSoftmax θ 1 0 + tsProtoSoftmax θ 2 0) := by dsimp [tsProtoCEOutGrad, tsProtoY]; norm_num; linarith
      have hce1 : tsProtoCEOutGrad θ 0 1 = tsProtoSoftmax θ 1 0 := by dsimp [tsProtoCEOutGrad, tsProtoY]; norm_num
      have hce2 : tsProtoCEOutGrad θ 0 2 = tsProtoSoftmax θ 2 0 := by dsimp [tsProtoCEOutGrad, tsProtoY]; norm_num
      ext ⟨i, s'⟩; rcases witness_fin2_cases i with rfl | rfl
      · rcases s' with ⟨j, c⟩ | j <;>
          · simp only [PiLp.neg_apply, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
            dsimp [tsProtoComboGrad, tsProtoMarginGrad, tsReadoutDiff]; rw [Fin.sum_univ_three, hce0, hce1, hce2]; ring
      · rcases s' with ⟨c, j⟩ | c <;>
          · simp only [PiLp.neg_apply, PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
            dsimp [tsProtoComboGrad, tsProtoMarginGrad]; fin_cases c <;> (dsimp; simp only [hce0, hce1, hce2]; ring)
    have hgrad_neg : tsGradMNoisy θ = -tsProtoMarginGrad θ 0 2 0 := by
      ext ⟨i, s'⟩; rcases witness_fin2_cases i with rfl | rfl
      · rcases s' with ⟨j, c⟩ | j
        · simp only [PiLp.neg_apply]; dsimp [tsGradMNoisy, tsProtoMarginGrad, tsReadoutDiff]
          rw [show tsProtoS0 θ j 3 = tsProtoS0 θ j 0 from rfl, show tsProtoX 3 c = tsProtoX 0 c from rfl]; ring
        · simp only [PiLp.neg_apply]; dsimp [tsGradMNoisy, tsProtoMarginGrad, tsReadoutDiff]
          rw [show tsProtoS0 θ j 3 = tsProtoS0 θ j 0 from rfl]; ring
      · rcases s' with ⟨c, j⟩ | c
        · simp only [PiLp.neg_apply]; dsimp [tsGradMNoisy, tsProtoMarginGrad]
          rw [show tsProtoH0 θ j 3 = tsProtoH0 θ j 0 from rfl]; ring
        · simp only [PiLp.neg_apply]; dsimp [tsGradMNoisy, tsProtoMarginGrad]; ring
    dsimp only; rw [hneg_samp, hgrad_neg, inner_neg_left, inner_add_right, real_inner_smul_right, real_inner_smul_right, real_inner_self_eq_norm_sq]
    exact mul_nonpos_of_nonneg_of_nonpos hη (neg_nonpos.mpr (add_nonneg
      (mul_nonneg (ts_protoSoftmax_pos_lt_one θ 1 0).1.le (ts_protoMarginGrad_02_01_inner_nonneg hb))
      (mul_nonneg (ts_protoSoftmax_pos_lt_one θ 2 0).1.le (sq_nonneg _))))
  · rw [ts_avg_inner_eq, (ts_m_noisy_eq (vanillaCESGDStep tsSetting B θ)).1, (ts_m_noisy_eq θ).1]
    have hrem := (abs_le.mp (ts_protoMargin_step_rem_le hb hs hp B 2 0 (Or.inr rfl) (Or.inr (Or.inr ⟨rfl, rfl⟩)))).2
    have hη_eq : tsSetting.opt.η = 1 / 200 := rfl
    dsimp [tsGradMNoisy] at *; rw [hη_eq]; linarith

end
end
end Paper.CoherentFitting
