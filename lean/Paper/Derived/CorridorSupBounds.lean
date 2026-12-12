module

public import Paper.Math.VanillaBounds.CorridorSupDefs
public import Paper.Derived.EquivariantTube
import Mathlib.Tactic

/-!
# Paper.Derived.CorridorSupBounds — Tight Corridor Supremum Bounds (`Real.sSup`)

Proves nonnegativity, `BddAbove`, `le_..._sup`, and `..._sup_le` for the 8 tight corridor supremum
constants defined in `Paper.Math.VanillaBounds.CorridorSupDefs` (`G_corridor_sup`, `G_stage_sup`,
`M_frob_sq_sup`, `G_Δ_sup`, `L_trans_sup`, `κ_pre_sup`, `κ_hit_sup`, `L_noisy_sup`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Private Ball & Norm Helpers for `BddAbove` -/

private lemma stepGradCap_nn {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) : 0 ≤ arch.derivedStepGradCap :=
  vanillaBallGradBound_nonneg setting (euclidToVanillaParams 0) arch.R_par setting.R_x

private lemma stepGrad_norm_le {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) (hball : arch.InParamBall θ) :
    ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤ arch.derivedStepGradCap :=
  vanillaEuclidMiniBatchCEGrad_norm_le_on_ball setting (euclidToVanillaParams 0)
    setting.dataset_input_norm_le_R_x θ B (by rwa [toEuclid_ofEuclid, sub_zero])

private lemma euclidToVanilla_vanillaToEuclid {cfg : VanillaModelConfig} (θ : VanillaParams cfg) :
    euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by
  funext i; cases hθ : θ i with
  | mk _ _ =>
    dsimp [euclidToVanillaParams, vanillaParamsToEuclid]
    congr 1; · ext r c; simp [hθ]
    · ext r; simp [hθ]

private lemma sampleCEGrad_norm_le {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (θ : VanillaParams setting.model)
    (u : Fin setting.data.n_samples) (hball : arch.InParamBall θ) :
    ‖vanillaParamsToEuclid (vanillaSampleCEGrad setting u θ)‖ ≤ arch.derivedStepGradCap := by
  have hm : (0 : ℝ) < (setting.opt.batchSize : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one setting.opt.hbatchSize)
  have hconst : vanillaEuclidMiniBatchCEGrad setting (fun _ => u) (vanillaParamsToEuclid θ) =
      vanillaParamsToEuclid (vanillaSampleCEGrad setting u θ) := by
    unfold vanillaEuclidMiniBatchCEGrad; rw [euclidToVanilla_vanillaToEuclid]; ext ⟨i, s⟩; cases s with
    | inl rc => change (setting.opt.batchSize : ℝ)⁻¹ * ∑ _m, (vanillaSampleCEGrad setting u θ i).W rc.1 rc.2 = _
                rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, inv_mul_cancel_left₀ hm.ne']; rfl
    | inr r => change (setting.opt.batchSize : ℝ)⁻¹ * ∑ _m, (vanillaSampleCEGrad setting u θ i).b r = _
               rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, inv_mul_cancel_left₀ hm.ne']; rfl
  rw [← hconst]; exact stepGrad_norm_le arch θ (fun _ => u) hball

private lemma unitGrad_norm_le {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (j : Fin (setting.model.widths 1))
    (θ : VanillaParams setting.model) (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hball : arch.InParamBall θ) : ‖vanillaFirstLayerUnitGrad setting j B θ‖ ≤ arch.derivedStepGradCap := by
  have hrow : ‖vanillaFirstLayerUnitGrad setting j B θ‖ ≤ ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ := by
    rw [← Real.sqrt_sq (norm_nonneg (vanillaFirstLayerUnitGrad setting j B θ)),
      ← Real.sqrt_sq (norm_nonneg (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)))]
    refine Real.sqrt_le_sqrt ?_
    rw [euclidSpace_norm_sq_eq_sum, euclidSpace_norm_sq_eq_sum]
    have hdef : ∀ c, vanillaFirstLayerUnitGrad setting j B θ c =
        vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, c)⟩ := fun c => by
      change (vanillaMiniBatchCEGrad setting B θ 0).W j c = (vanillaMiniBatchCEGrad setting B (euclidToVanillaParams (vanillaParamsToEuclid θ)) 0).W j c
      rw [euclidToVanilla_vanillaToEuclid]
    simp_rw [hdef]
    have hinj : Function.Injective (fun c : Fin (setting.model.widths 0) => (⟨0, Sum.inl (j, c)⟩ : VanillaParamIdx setting.model)) :=
      fun _ _ h => (Prod.ext_iff.mp (Sum.inl.inj (eq_of_heq (Sigma.mk.inj h).2))).2
    rw [← Finset.sum_image (f := fun idx => (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) idx) ^ 2) (fun _ _ _ _ h => hinj h)]
    exact Finset.sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _
  exact hrow.trans (stepGrad_norm_le arch θ B hball)

private lemma stepSegmentPoint_norm_le {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1)
    (hball : arch.InParamBall θ) :
    ‖vanillaParamsToEuclid (stepSegmentPoint setting θ B t)‖ ≤ arch.R_par + |setting.opt.η| * arch.derivedStepGradCap := by
  unfold stepSegmentPoint; rw [toEuclid_ofEuclid]
  have hstep : ‖(t * setting.opt.η) • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤ |setting.opt.η| * arch.derivedStepGradCap := by
    rw [norm_smul, Real.norm_eq_abs, abs_mul]
    exact (mul_le_mul (mul_le_mul_of_nonneg_right (abs_le.mpr ⟨by linarith, ht1⟩) (abs_nonneg _))
      (stepGrad_norm_le arch θ B hball) (norm_nonneg _) (by positivity)).trans_eq (by ring)
  exact (norm_sub_le _ _).trans (add_le_add hball hstep)

private lemma corridorSubsetMarginGrad_norm_le (setting : VanillaSetting)
    (pool : Finset (Fin setting.data.n_samples)) (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    {R_par : ℝ} (θ : VanillaParams setting.model) (hθ : ‖vanillaParamsToEuclid θ‖ ≤ R_par) :
    ‖corridorSubsetMarginGrad setting pool c_pos c_neg θ‖ ≤
      2 * Real.sqrt (∑ i : Fin (setting.model.depth + 1), (R_par ^ (setting.model.depth - i.val)) ^ 2 * (vanillaFwdSqBound R_par setting.R_x i.val + 1)) := by
  set B_bd := Real.sqrt (∑ i : Fin (setting.model.depth + 1), (R_par ^ (setting.model.depth - i.val)) ^ 2 * (vanillaFwdSqBound R_par setting.R_x i.val + 1))
  have hlog : ∀ u c, ‖corridorLogitGrad setting.model θ (setting.data.X u) c‖ ≤ B_bd := fun u c => by
    unfold corridorLogitGrad; refine euclid_norm_le_of_sq_sum _ (Real.sqrt_nonneg _) ?_
    rw [Real.sq_sqrt (Finset.sum_nonneg fun i _ => mul_nonneg (sq_nonneg _) (add_nonneg (vanillaFwdSqBound_nonneg _ _ _) zero_le_one)), Fintype.sum_sigma]
    refine Finset.sum_le_sum fun i _ => ?_; rw [Fintype.sum_sum_type, Fintype.sum_prod_type]
    have hδ : ∑ k, (Pi.single c (1 : ℝ) k) ^ 2 ≤ (1 : ℝ) ^ 2 := by
      rw [Finset.sum_eq_single c]; · simp
      · intro k _ hk; simp [Pi.single_eq_of_ne hk]
      · intro hc; exact absurd (Finset.mem_univ c) hc
    have hx : ∑ col : Fin (setting.model.widths 0), (setting.data.X u col) ^ 2 ≤ setting.R_x ^ 2 := by
      have hsq := pow_le_pow_left₀ (norm_nonneg _) (setting.dataset_input_norm_le_R_x u) 2
      rwa [vanillaDatasetInputEuclid, euclidSpace_norm_sq_eq_sum] at hsq
    have hsens := vanillaBackpropSensitivities_sq_sum_le_general θ hθ zero_le_one (setting.data.X u) (Pi.single c 1) hδ i
    have hact := vanillaActivations_sq_sum_le θ hθ (setting.data.X u) hx i.castSucc
    have hW : (∑ r, ∑ col, (vanillaParamsToEuclid (vanillaBackpropGrad setting.model θ (setting.data.X u) (Pi.single c 1)) ⟨i, Sum.inl (r, col)⟩) ^ 2) =
        (∑ r, (vanillaBackpropSensitivities setting.model θ (setting.data.X u) (Pi.single c 1) i r) ^ 2) *
          ∑ col, (vanillaActivations setting.model θ (setting.data.X u) i.castSucc col) ^ 2 := by
      have hpt : ∀ r, (∑ col, (vanillaParamsToEuclid (vanillaBackpropGrad setting.model θ (setting.data.X u) (Pi.single c 1)) ⟨i, Sum.inl (r, col)⟩) ^ 2) =
          (vanillaBackpropSensitivities setting.model θ (setting.data.X u) (Pi.single c 1) i r) ^ 2 *
            ∑ col, (vanillaActivations setting.model θ (setting.data.X u) i.castSucc col) ^ 2 := fun r => by
        rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun col _ => ?_
        change (vanillaBackpropSensitivities setting.model θ (setting.data.X u) (Pi.single c 1) i r *
          vanillaActivations setting.model θ (setting.data.X u) i.castSucc col) ^ 2 = _; ring
      simp_rw [hpt, ← Finset.sum_mul]
    have hb : (∑ r, (vanillaParamsToEuclid (vanillaBackpropGrad setting.model θ (setting.data.X u) (Pi.single c 1)) ⟨i, Sum.inr r⟩) ^ 2) ≤
        ∑ r, (vanillaBackpropSensitivities setting.model θ (setting.data.X u) (Pi.single c 1) i r) ^ 2 :=
      Finset.sum_le_sum fun r _ => by
        change (biasFactor setting.model * vanillaBackpropSensitivities setting.model θ (setting.data.X u) (Pi.single c 1) i r) ^ 2 ≤ _
        rw [mul_pow]; exact mul_le_of_le_one_left (sq_nonneg _) (biasFactor_sq_le_one setting.model)
    have hsum_le := add_le_add (le_of_eq hW) hb
    rw [show ∀ a b : ℝ, a * b + a = a * (b + 1) from fun _ _ => by ring] at hsum_le
    exact hsum_le.trans (mul_le_mul (by simpa [mul_one] using hsens) (by simpa using add_le_add_right hact 1)
      (add_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) zero_le_one) (sq_nonneg _))
  unfold corridorSubsetMarginGrad; by_cases hp : pool = ∅
  · subst hp; simp only [Finset.sum_empty, smul_zero, norm_zero]; dsimp [B_bd]; positivity
  · have hc : (0 : ℝ) < (pool.card : ℝ) := Nat.cast_pos.mpr (Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr hp))
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hc)]
    have hpt : ∀ u ∈ pool, ‖corridorLogitGrad setting.model θ (setting.data.X u) c_pos -
        corridorLogitGrad setting.model θ (setting.data.X u) c_neg‖ ≤ 2 * B_bd := fun u _ =>
      (norm_sub_le _ _).trans (by linarith [hlog u c_pos, hlog u c_neg])
    exact (mul_le_mul_of_nonneg_left ((norm_sum_le _ _).trans (Finset.sum_le_sum hpt)) (inv_nonneg.mpr hc.le)).trans_eq
      (by rw [Finset.sum_const, nsmul_eq_mul, inv_mul_cancel_left₀ hc.ne'])

private lemma corridorStageMarginGrad_norm_le {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) {R_par : ℝ}
    (θ : VanillaParams setting.model) (hθ : ‖vanillaParamsToEuclid θ‖ ≤ R_par) :
    ‖corridorStageMarginGrad arch s θ‖ ≤
      2 * Real.sqrt (∑ i : Fin (setting.model.depth + 1), (R_par ^ (setting.model.depth - i.val)) ^ 2 * (vanillaFwdSqBound R_par setting.R_x i.val + 1)) +
      (|inner ℝ (arch.u_coarse s) ((1 / 2 : ℝ) • arch.v₀ s + arch.Δv s)| + |inner ℝ (arch.u_coarse s) ((1 / 2 : ℝ) • arch.v₀ s - arch.Δv s)|) * setting.R_x := by
  let B_c := (|inner ℝ (arch.u_coarse s) ((1 / 2 : ℝ) • arch.v₀ s + arch.Δv s)| + |inner ℝ (arch.u_coarse s) ((1 / 2 : ℝ) • arch.v₀ s - arch.Δv s)|) * setting.R_x
  have h1 := corridorSubsetMarginGrad_norm_le setting (arch.cleanPool s) (arch.posClass s) (arch.negClass s) θ hθ
  have hn : (0 : ℝ) < (setting.data.n_samples : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples)
  have h2 : ‖(setting.data.n_samples : ℝ)⁻¹ • ∑ u : Fin setting.data.n_samples, pairHalfDiffLift setting (arch.splitPair s).1 (arch.splitPair s).2
      (corridorCoarsePerturbGradW setting.model.activation (arch.w_bar s) (arch.u_coarse s) (arch.v₀ s) (arch.Δv s)
        (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u))‖ ≤ B_c := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hn)]
    have hpt : ∀ u : Fin setting.data.n_samples, ‖pairHalfDiffLift setting (arch.splitPair s).1 (arch.splitPair s).2
        (corridorCoarsePerturbGradW setting.model.activation (arch.w_bar s) (arch.u_coarse s) (arch.v₀ s) (arch.Δv s)
          (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u))‖ ≤ B_c := fun u => by
      refine (pairHalfDiffLift_norm_le _ _ _ _).trans ?_
      dsimp [corridorCoarsePerturbGradW]; rw [norm_smul, Real.norm_eq_abs]
      refine mul_le_mul ?_ (setting.dataset_input_norm_le_R_x u) (norm_nonneg _) (by positivity)
      refine (abs_sub _ _).trans ?_; rw [abs_mul, abs_mul]
      exact add_le_add (mul_le_of_le_one_right (abs_nonneg _) (vanillaActivation_abs_deriv_le_one _ _))
        (mul_le_of_le_one_right (abs_nonneg _) (vanillaActivation_abs_deriv_le_one _ _))
    refine (mul_le_mul_of_nonneg_left (norm_sum_le _ _) (inv_nonneg.mpr hn.le)).trans ?_
    refine (mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun u _ => hpt u) (inv_nonneg.mpr hn.le)).trans_eq ?_
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, inv_mul_cancel_left₀ hn.ne']
  exact (norm_add_le _ _).trans (add_le_add h1 h2)

/-! ## Section 2: `G_corridor_sup`, `G_stage_sup`, `M_frob_sq_sup`, `G_Δ_sup` -/

lemma VanillaStageArchitecture.G_corridor_sup_nonneg {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) :
    0 ≤ arch.G_corridor_sup := by apply Real.sSup_nonneg; rintro x (rfl | ⟨_, _, _, rfl⟩); exacts [le_rfl, norm_nonneg _]
lemma VanillaStageArchitecture.le_G_corridor_sup {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (hK : 0 < K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) (hcorr : arch.InAllCorridors θ) :
    ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤ arch.G_corridor_sup :=
  le_csSup ⟨arch.derivedStepGradCap, by rintro x (rfl | ⟨θ', B', h', rfl⟩); exacts [stepGradCap_nn arch, stepGrad_norm_le arch θ' B' (h' ⟨0, hK⟩).1]⟩
    (Or.inr ⟨θ, B, hcorr, rfl⟩)
lemma VanillaStageArchitecture.G_corridor_sup_le {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) {C : ℝ} (hC : 0 ≤ C)
    (hbd : ∀ θ B, arch.InAllCorridors θ → ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤ C) : arch.G_corridor_sup ≤ C :=
  csSup_le ⟨0, Or.inl rfl⟩ (by rintro x (rfl | ⟨θ, B, hcorr, rfl⟩); exacts [hC, hbd θ B hcorr])

lemma VanillaStageArchitecture.G_stage_sup_nonneg {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K) :
    0 ≤ arch.G_stage_sup s := by apply Real.sSup_nonneg; rintro x (rfl | ⟨_, _, _, rfl⟩); exacts [le_rfl, norm_nonneg _]
lemma VanillaStageArchitecture.le_G_stage_sup {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) (θ : VanillaParams setting.model)
    (u : Fin setting.data.n_samples) (hcorr : arch.StageCorridor s θ) : ‖arch.g_pool_of s θ u‖ ≤ arch.G_stage_sup s := by
  refine le_csSup ⟨‖(arch.featProj s).toContinuousLinearMap‖ * arch.derivedStepGradCap, ?_⟩ (Or.inr ⟨θ, u, hcorr, rfl⟩)
  rintro x (rfl | ⟨θ', u', h', rfl⟩); · exact mul_nonneg (norm_nonneg _) (stepGradCap_nn arch)
  · unfold VanillaStageArchitecture.g_pool_of
    exact ((arch.featProj s).toContinuousLinearMap.le_opNorm _).trans (by rw [norm_neg]; exact mul_le_mul_of_nonneg_left (sampleCEGrad_norm_le arch θ' u' h'.1) (norm_nonneg _))
lemma VanillaStageArchitecture.G_stage_sup_le {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) {C : ℝ} (hC : 0 ≤ C)
    (hbd : ∀ θ u, arch.StageCorridor s θ → ‖arch.g_pool_of s θ u‖ ≤ C) : arch.G_stage_sup s ≤ C :=
  csSup_le ⟨0, Or.inl rfl⟩ (by rintro x (rfl | ⟨θ, u, hcorr, rfl⟩); exacts [hC, hbd θ u hcorr])

private lemma M_frob_sq_sup_bddAbove {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K)
    (W_graph : Matrix (Fin setting.data.n_samples) (Fin setting.data.n_samples) ℝ) (s : Fin K) :
    BddAbove {x : ℝ | x = 0 ∨ ∃ θ, arch.StageCorridor s θ ∧ x = Paper.Ch4.weightedVecDirichlet W_graph (arch.g_pool_of s θ)} := by
  let C := arch.G_stage_sup s
  refine ⟨(1 / 2 : ℝ) * (∑ i, ∑ j, |W_graph i j|) * (2 * C) ^ 2, ?_⟩; rintro x (rfl | ⟨θ, hcorr, rfl⟩)
  · exact mul_nonneg (mul_nonneg (by norm_num) (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _)) (sq_nonneg _)
  · unfold Paper.Ch4.weightedVecDirichlet; rw [mul_assoc]; refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
    rw [Finset.sum_mul]; refine Finset.sum_le_sum fun i _ => ?_; rw [Finset.sum_mul]; refine Finset.sum_le_sum fun j _ => ?_
    have hdiff : ‖arch.g_pool_of s θ i - arch.g_pool_of s θ j‖ ^ 2 ≤ (2 * C) ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) ((norm_sub_le _ _).trans (by linarith [arch.le_G_stage_sup s θ i hcorr, arch.le_G_stage_sup s θ j hcorr])) 2
    exact (le_abs_self _).trans (by rw [abs_mul, abs_of_nonneg (sq_nonneg ‖arch.g_pool_of s θ i - arch.g_pool_of s θ j‖)]; exact mul_le_mul_of_nonneg_left hdiff (abs_nonneg _))
lemma VanillaStageArchitecture.M_frob_sq_sup_nonneg {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K)
    (W_graph : Matrix (Fin setting.data.n_samples) (Fin setting.data.n_samples) ℝ) (s : Fin K) :
    0 ≤ arch.M_frob_sq_sup W_graph s := le_csSup (M_frob_sq_sup_bddAbove arch W_graph s) (Or.inl rfl)
lemma VanillaStageArchitecture.le_M_frob_sq_sup {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K)
    (W_graph : Matrix (Fin setting.data.n_samples) (Fin setting.data.n_samples) ℝ) (s : Fin K)
    (θ : VanillaParams setting.model) (hcorr : arch.StageCorridor s θ) :
    Paper.Ch4.weightedVecDirichlet W_graph (arch.g_pool_of s θ) ≤ arch.M_frob_sq_sup W_graph s :=
  le_csSup (M_frob_sq_sup_bddAbove arch W_graph s) (Or.inr ⟨θ, hcorr, rfl⟩)
lemma VanillaStageArchitecture.M_frob_sq_sup_le {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K)
    (W_graph : Matrix (Fin setting.data.n_samples) (Fin setting.data.n_samples) ℝ) (s : Fin K) {C : ℝ} (hC : 0 ≤ C)
    (hbd : ∀ θ, arch.StageCorridor s θ → Paper.Ch4.weightedVecDirichlet W_graph (arch.g_pool_of s θ) ≤ C) :
    arch.M_frob_sq_sup W_graph s ≤ C := csSup_le ⟨0, Or.inl rfl⟩ (by rintro x (rfl | ⟨θ, hcorr, rfl⟩); exacts [hC, hbd θ hcorr])

lemma VanillaStageArchitecture.G_Δ_sup_nonneg {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K) :
    0 ≤ arch.G_Δ_sup s := by apply Real.sSup_nonneg; rintro x (rfl | ⟨_, _, _, rfl⟩); exacts [le_rfl, norm_nonneg _]
lemma VanillaStageArchitecture.le_G_Δ_sup {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K)
    (θ : VanillaParams setting.model) (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) (hcorr : arch.StageCorridor s θ) :
    ‖arch.g_Δw_of s θ B‖ ≤ arch.G_Δ_sup s := by
  refine le_csSup ⟨arch.derivedStepGradCap, ?_⟩ (Or.inr ⟨θ, B, hcorr, rfl⟩)
  rintro x (rfl | ⟨θ', B', h', rfl⟩); · exact stepGradCap_nn arch
  · dsimp [VanillaStageArchitecture.g_Δw_of]; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
    linarith [(norm_sub_le _ _).trans (add_le_add (unitGrad_norm_le arch (arch.splitPair s).1 θ' B' h'.1) (unitGrad_norm_le arch (arch.splitPair s).2 θ' B' h'.1))]
lemma VanillaStageArchitecture.G_Δ_sup_le {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K)
    {C : ℝ} (hC : 0 ≤ C) (hbd : ∀ θ B, arch.StageCorridor s θ → ‖arch.g_Δw_of s θ B‖ ≤ C) : arch.G_Δ_sup s ≤ C :=
  csSup_le ⟨0, Or.inl rfl⟩ (by rintro x (rfl | ⟨θ, B, hcorr, rfl⟩); exacts [hC, hbd θ B hcorr])

/-! ## Section 3: `L_trans_sup`, `κ_pre_sup`, and `L_noisy_sup` -/

lemma VanillaStageArchitecture.L_trans_sup_nonneg {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K) :
    0 ≤ arch.L_trans_sup s := by apply Real.sSup_nonneg; rintro x (rfl | ⟨_, _, _, hs_pos, rfl⟩); exacts [le_rfl, div_nonneg (norm_nonneg _) hs_pos.le]
lemma VanillaStageArchitecture.L_trans_sup_bddAbove_of_bound {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K)
    {C : ℝ} (hC : 0 ≤ C) (hbd : ∀ θ B, arch.StageCorridor s θ → 0 < arch.s_pos_of s θ →
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ ≤ C * arch.s_pos_of s θ) :
    BddAbove {x : ℝ | x = 0 ∨ ∃ θ B, arch.StageCorridor s θ ∧ 0 < arch.s_pos_of s θ ∧
      x = ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ / arch.s_pos_of s θ} :=
  ⟨C, by rintro x (rfl | ⟨θ, B, hcorr, hs_pos, rfl⟩); exacts [hC, (div_le_iff₀ hs_pos).mpr (hbd θ B hcorr hs_pos)]⟩
lemma VanillaStageArchitecture.L_trans_sup_bddAbove_of_lip {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K)
    {L : ℝ} (hL : 0 ≤ L) (hLip : ∀ θ B, arch.StageCorridor s θ → 0 < arch.s_pos_of s θ →
      ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) -
        vanillaEuclidMiniBatchCEGrad setting B ((arch.U s.castSucc).starProjection (vanillaParamsToEuclid θ))‖ ≤ L * arch.s_pos_of s θ) :
    BddAbove {x : ℝ | x = 0 ∨ ∃ θ B, arch.StageCorridor s θ ∧ 0 < arch.s_pos_of s θ ∧
      x = ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ / arch.s_pos_of s θ} := by
  refine arch.L_trans_sup_bddAbove_of_bound s hL fun θ B hcorr hs_pos => ?_
  have hzero := arch.arch_orthComplProj_grad_proj_eq_zero s.castSucc B (vanillaParamsToEuclid θ)
  have hprop := Paper.Math.DynamicEoS.orthComplProj_properties (arch.U s.castSucc)
  rw [← sub_zero (Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) _), ← hzero, ← hprop.1]; exact (hprop.2.2 _).trans (hLip θ B hcorr hs_pos)
lemma VanillaStageArchitecture.L_trans_sup_bddAbove_tanh {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (htanh : setting.model.activation = .tanh) (s : Fin K) :
    BddAbove {x : ℝ | x = 0 ∨ ∃ θ B, arch.StageCorridor s θ ∧ 0 < arch.s_pos_of s θ ∧
      x = ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ / arch.s_pos_of s θ} :=
  arch.L_trans_sup_bddAbove_of_bound s (Real.sqrt_nonneg _) fun θ B hcorr _ => derived_orthComplProj_grad_le_tanh arch htanh s B θ hcorr.1
lemma VanillaStageArchitecture.le_L_trans_sup {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K)
    (hbdd : BddAbove {x : ℝ | x = 0 ∨ ∃ θ B, arch.StageCorridor s θ ∧ 0 < arch.s_pos_of s θ ∧
      x = ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ / arch.s_pos_of s θ})
    (θ : VanillaParams setting.model) (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) (hcorr : arch.StageCorridor s θ) (hs_pos : 0 < arch.s_pos_of s θ) :
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ / arch.s_pos_of s θ ≤
      arch.L_trans_sup s := le_csSup hbdd (Or.inr ⟨θ, B, hcorr, hs_pos, rfl⟩)
lemma VanillaStageArchitecture.L_trans_sup_le {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K)
    {C : ℝ} (hC : 0 ≤ C) (hbd : ∀ θ B, arch.StageCorridor s θ → 0 < arch.s_pos_of s θ →
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ / arch.s_pos_of s θ ≤ C) :
    arch.L_trans_sup s ≤ C := csSup_le ⟨0, Or.inl rfl⟩ (by rintro x (rfl | ⟨θ, B, hcorr, hs_pos, rfl⟩); exacts [hC, hbd θ B hcorr hs_pos])
lemma VanillaStageArchitecture.L_trans_sup_le_of_mul {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K)
    {C : ℝ} (hC : 0 ≤ C) (hbd : ∀ θ B, arch.StageCorridor s θ → 0 < arch.s_pos_of s θ →
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ ≤ C * arch.s_pos_of s θ) :
    arch.L_trans_sup s ≤ C := arch.L_trans_sup_le s hC fun θ B hcorr hs_pos => (div_le_iff₀ hs_pos).mpr (hbd θ B hcorr hs_pos)

lemma VanillaStageArchitecture.κ_pre_sup_nonneg {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K) :
    0 ≤ arch.κ_pre_sup s := by apply Real.sSup_nonneg; rintro x (rfl | ⟨_, _, _, _, _, _, rfl⟩); exacts [le_rfl, abs_nonneg _]
lemma VanillaStageArchitecture.le_κ_pre_sup {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K)
    (θ : VanillaParams setting.model) (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) (t : ℝ)
    (hcorr : arch.StageCorridor s θ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    |inner ℝ (corridorStageMarginGrad arch s (stepSegmentPoint setting θ B t)) (-vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))| ≤
      arch.κ_pre_sup s := by
  let R_seg := arch.R_par + |setting.opt.η| * arch.derivedStepGradCap
  let B_stg := 2 * Real.sqrt (∑ i : Fin (setting.model.depth + 1), (R_seg ^ (setting.model.depth - i.val)) ^ 2 * (vanillaFwdSqBound R_seg setting.R_x i.val + 1)) +
    (|inner ℝ (arch.u_coarse s) ((1 / 2 : ℝ) • arch.v₀ s + arch.Δv s)| + |inner ℝ (arch.u_coarse s) ((1 / 2 : ℝ) • arch.v₀ s - arch.Δv s)|) * setting.R_x
  have hB_stg : 0 ≤ B_stg := add_nonneg (mul_nonneg (by norm_num) (Real.sqrt_nonneg _))
    (mul_nonneg (add_nonneg (abs_nonneg _) (abs_nonneg _)) arch.hR_x_nn)
  refine le_csSup ⟨B_stg * arch.derivedStepGradCap, ?_⟩ (Or.inr ⟨θ, B, t, hcorr, ht0, ht1, rfl⟩)
  rintro x (rfl | ⟨θ', B', t', h', ht0', ht1', rfl⟩)
  · exact mul_nonneg hB_stg (stepGradCap_nn arch)
  · have hm := corridorStageMarginGrad_norm_le arch s (stepSegmentPoint setting θ' B' t') (stepSegmentPoint_norm_le arch θ' B' ht0' ht1' h'.1)
    exact (abs_real_inner_le_norm _ _).trans (by rw [norm_neg]; exact mul_le_mul hm (stepGrad_norm_le arch θ' B' h'.1) (norm_nonneg _) hB_stg)
lemma VanillaStageArchitecture.κ_pre_sup_le {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K)
    {C : ℝ} (hC : 0 ≤ C) (hbd : ∀ θ B t, arch.StageCorridor s θ → 0 ≤ t → t ≤ 1 →
      |inner ℝ (corridorStageMarginGrad arch s (stepSegmentPoint setting θ B t)) (-vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))| ≤ C) :
    arch.κ_pre_sup s ≤ C := csSup_le ⟨0, Or.inl rfl⟩ (by rintro x (rfl | ⟨θ, B, t, hcorr, ht0, ht1, rfl⟩); exacts [hC, hbd θ B t hcorr ht0 ht1])

lemma VanillaStageArchitecture.κ_hit_sup_nonneg {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K) :
    0 ≤ arch.κ_hit_sup s := by apply Real.sSup_nonneg; rintro x (rfl | ⟨_, _, _, _, _, _, _, rfl⟩); exacts [le_rfl, abs_nonneg _]
lemma VanillaStageArchitecture.le_κ_hit_sup {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K)
    (θ : VanillaParams setting.model) (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) (t : ℝ)
    (hcorr : arch.StageCorridor s θ) (hm : arch.stageMarginObs s θ < arch.γ₀) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    |inner ℝ (corridorStageMarginGrad arch s (stepSegmentPoint setting θ B t)) (-vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))| ≤
      arch.κ_hit_sup s := by
  let R_seg := arch.R_par + |setting.opt.η| * arch.derivedStepGradCap
  let B_stg := 2 * Real.sqrt (∑ i : Fin (setting.model.depth + 1), (R_seg ^ (setting.model.depth - i.val)) ^ 2 * (vanillaFwdSqBound R_seg setting.R_x i.val + 1)) +
    (|inner ℝ (arch.u_coarse s) ((1 / 2 : ℝ) • arch.v₀ s + arch.Δv s)| + |inner ℝ (arch.u_coarse s) ((1 / 2 : ℝ) • arch.v₀ s - arch.Δv s)|) * setting.R_x
  have hB_stg : 0 ≤ B_stg := add_nonneg (mul_nonneg (by norm_num) (Real.sqrt_nonneg _))
    (mul_nonneg (add_nonneg (abs_nonneg _) (abs_nonneg _)) arch.hR_x_nn)
  refine le_csSup ⟨B_stg * arch.derivedStepGradCap, ?_⟩ (Or.inr ⟨θ, B, t, hcorr, hm, ht0, ht1, rfl⟩)
  rintro x (rfl | ⟨θ', B', t', h', _, ht0', ht1', rfl⟩)
  · exact mul_nonneg hB_stg (stepGradCap_nn arch)
  · have hm' := corridorStageMarginGrad_norm_le arch s (stepSegmentPoint setting θ' B' t') (stepSegmentPoint_norm_le arch θ' B' ht0' ht1' h'.1)
    exact (abs_real_inner_le_norm _ _).trans (by rw [norm_neg]; exact mul_le_mul hm' (stepGrad_norm_le arch θ' B' h'.1) (norm_nonneg _) hB_stg)
lemma VanillaStageArchitecture.κ_hit_sup_le {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (s : Fin K)
    {C : ℝ} (hC : 0 ≤ C) (hbd : ∀ θ B t, arch.StageCorridor s θ → arch.stageMarginObs s θ < arch.γ₀ → 0 ≤ t → t ≤ 1 →
      |inner ℝ (corridorStageMarginGrad arch s (stepSegmentPoint setting θ B t)) (-vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))| ≤ C) :
    arch.κ_hit_sup s ≤ C := csSup_le ⟨0, Or.inl rfl⟩ (by rintro x (rfl | ⟨θ, B, t, hcorr, hm, ht0, ht1, rfl⟩); exacts [hC, hbd θ B t hcorr hm ht0 ht1])

lemma VanillaStageArchitecture.L_noisy_sup_nonneg {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) :
    0 ≤ arch.L_noisy_sup := by apply Real.sSup_nonneg; rintro x (rfl | ⟨_, _, _, _, _, _, rfl⟩); exacts [le_rfl, abs_nonneg _]
lemma VanillaStageArchitecture.le_L_noisy_sup {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) (hK : 0 < K)
    (θ : VanillaParams setting.model) (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) (t : ℝ)
    (hcorr : arch.InAllCorridors θ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    |inner ℝ (corridorSubsetMarginGrad setting arch.noisyPool arch.noisyPosClass arch.noisyNegClass (stepSegmentPoint setting θ B t))
      (-vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))| ≤ arch.L_noisy_sup := by
  let R_seg := arch.R_par + |setting.opt.η| * arch.derivedStepGradCap
  let B_sub := 2 * Real.sqrt (∑ i : Fin (setting.model.depth + 1), (R_seg ^ (setting.model.depth - i.val)) ^ 2 * (vanillaFwdSqBound R_seg setting.R_x i.val + 1))
  refine le_csSup ⟨B_sub * arch.derivedStepGradCap, ?_⟩ (Or.inr ⟨θ, B, t, hcorr, ht0, ht1, rfl⟩)
  rintro x (rfl | ⟨θ', B', t', h', ht0', ht1', rfl⟩)
  · exact mul_nonneg (mul_nonneg (by norm_num) (Real.sqrt_nonneg _)) (stepGradCap_nn arch)
  · have hball := (h' ⟨0, hK⟩).1
    have hsub := corridorSubsetMarginGrad_norm_le setting arch.noisyPool arch.noisyPosClass arch.noisyNegClass
      (stepSegmentPoint setting θ' B' t') (stepSegmentPoint_norm_le arch θ' B' ht0' ht1' hball)
    exact (abs_real_inner_le_norm _ _).trans (by rw [norm_neg]; exact mul_le_mul hsub (stepGrad_norm_le arch θ' B' hball) (norm_nonneg _) (mul_nonneg (by norm_num) (Real.sqrt_nonneg _)))
lemma VanillaStageArchitecture.L_noisy_sup_le {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K) {C : ℝ} (hC : 0 ≤ C)
    (hbd : ∀ θ B t, arch.InAllCorridors θ → 0 ≤ t → t ≤ 1 →
      |inner ℝ (corridorSubsetMarginGrad setting arch.noisyPool arch.noisyPosClass arch.noisyNegClass (stepSegmentPoint setting θ B t))
        (-vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))| ≤ C) :
    arch.L_noisy_sup ≤ C := csSup_le ⟨0, Or.inl rfl⟩ (by rintro x (rfl | ⟨θ, B, t, hcorr, ht0, ht1, rfl⟩); exacts [hC, hbd θ B t hcorr ht0 ht1])

end
end
end Paper.CoherentFitting
