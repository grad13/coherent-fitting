module

public import Paper.Derived.ModelRegularity
import Mathlib.Tactic

/-!
# Paper.Derived.BackpropLipschitz — Arbitrary-Depth Backprop Lipschitz Engine & Regularity Constants

Lifts `BallGradBounds` and `LipschitzBounds` to Layer-2 arbitrary-depth ball Lipschitzness on
`‖v‖ ≤ R_par` (unconditional for `.tanh`; under `VanillaPairSmooth` / segment `VanillaSmoothAt`
for `.relu`):
1. Softmax `L2`-Lipschitzness and arbitrary-depth backward-sensitivity & backprop Lipschitz engine
   (`vanillaSoftmax_l2_lip`, `vanillaBackpropGrad_lip_on_ball`).
2. Closed-form regularity constants (`derivedSampleGradBound`, `derivedBackpropLip`,
   `derivedLogitJacobianLip`, `derivedGradLip`, `derivedMarginGradLip`, `derivedStageMarginGradLip`),
   ball Lipschitz corollaries, and `ContinuousOn` for `vanillaEuclidMiniBatchCEGrad`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Softmax & Arbitrary-Depth Backprop Lipschitz Engine -/

private lemma input_sq_sum_le (setting : VanillaSetting) {R_x : ℝ}
    (hX : ∀ u, ‖vanillaDatasetInputEuclid setting u‖ ≤ R_x) (u : Fin setting.data.n_samples) :
    ∑ k, (setting.data.X u k) ^ 2 ≤ R_x ^ 2 := by
  have := pow_le_pow_left₀ (norm_nonneg _) (hX u) 2
  rwa [vanillaDatasetInputEuclid, euclidSpace_norm_sq_eq_sum] at this

private lemma transpose_mulVec_sq_sum_le {m n : ℕ} (W : Matrix (Fin m) (Fin n) ℝ) (v : Fin m → ℝ)
    {CW Cv : ℝ} (hW : ∑ k, ∑ r, W k r ^ 2 ≤ CW ^ 2) (hv : ∑ k, v k ^ 2 ≤ Cv ^ 2) :
    ∑ r, ((Wᵀ *ᵥ v) r) ^ 2 ≤ (CW * Cv) ^ 2 := by
  have hcs : ∑ r, ((Wᵀ *ᵥ v) r) ^ 2 ≤ (∑ k, ∑ r, W k r ^ 2) * ∑ k, v k ^ 2 := by
    rw [Finset.sum_comm, Finset.sum_mul]
    exact Finset.sum_le_sum fun r _ => by
      simpa [Matrix.mulVec, dotProduct] using Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun k => W k r) v
  exact hcs.trans ((mul_le_mul hW hv (Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)).trans_eq (by ring))

private lemma actDeriv_mulVec_norm_le {m n : ℕ} (act : VanillaActivation) (z : Fin n → ℝ)
    (W : Matrix (Fin m) (Fin n) ℝ) (v : Fin m → ℝ) {CW Cv : ℝ} (hCW : 0 ≤ CW) (hCv : 0 ≤ Cv)
    (hW : ∑ k, ∑ r, W k r ^ 2 ≤ CW ^ 2) (hv : ∑ k, v k ^ 2 ≤ Cv ^ 2) :
    ‖(WithLp.toLp 2 fun r => act.deriv (z r) * (Wᵀ *ᵥ v) r : EuclideanSpace ℝ (Fin n))‖ ≤ CW * Cv := by
  refine euclid_norm_le_of_sq_sum _ (mul_nonneg hCW hCv) ?_
  have h1 : ∑ r, (act.deriv (z r) * (Wᵀ *ᵥ v) r) ^ 2 ≤ ∑ r, ((Wᵀ *ᵥ v) r) ^ 2 :=
    Finset.sum_le_sum fun r _ => by
      rw [mul_pow]; refine mul_le_of_le_one_left (sq_nonneg _) ?_
      rw [← sq_abs]; exact (pow_le_pow_left₀ (abs_nonneg _) (vanillaActivation_abs_deriv_le_one act _) 2).trans_eq (one_pow 2)
  exact h1.trans (transpose_mulVec_sq_sum_le W v hW hv)

theorem vanillaSoftmax_l2_lip {C : ℕ} (z₁ z₂ : Fin C → ℝ) :
    ∑ c : Fin C, (vanillaSoftmax z₁ c - vanillaSoftmax z₂ c) ^ 2 ≤ ∑ c : Fin C, (z₁ c - z₂ c) ^ 2 := by
  by_cases hC : C = 0
  · subst hC; simp
  · have : Nonempty (Fin C) := ⟨⟨0, Nat.pos_of_ne_zero hC⟩⟩
    let dz := fun c => z₁ c - z₂ c; let γ := fun (t : ℝ) c => z₂ c + t * dz c
    let φ : ℝ → EuclideanSpace ℝ (Fin C) := fun t => WithLp.toLp 2 (vanillaSoftmax (γ t))
    let dφ : ℝ → EuclideanSpace ℝ (Fin C) := fun t =>
      WithLp.toLp 2 fun c => vanillaSoftmax (γ t) c * (dz c - ∑ k, vanillaSoftmax (γ t) k * dz k)
    have hderiv : ∀ t ∈ Set.Icc (0 : ℝ) 1, HasDerivWithinAt φ (dφ t) (Set.Icc 0 1) t := fun t _ => by
      have hZ : 0 < ∑ k : Fin C, Real.exp (γ t k) := Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
      have hc : ∀ c, HasDerivAt (fun s => vanillaSoftmax (γ s) c) (dφ t c) t := fun c => by
        have he : ∀ k, HasDerivAt (fun s => Real.exp (γ s k)) (Real.exp (γ t k) * dz k) t := fun k =>
          (by simpa [γ] using ((hasDerivAt_id t).mul_const (dz k)).const_add (z₂ k) : HasDerivAt (fun s => γ s k) (dz k) t).exp
        refine ((he c).div (HasDerivAt.fun_sum (u := Finset.univ) fun k _ => he k) hZ.ne').congr_deriv ?_
        dsimp [dφ, vanillaSoftmax]
        have hm : ∑ k, Real.exp (γ t k) / (∑ j, Real.exp (γ t j)) * dz k =
            (∑ k, Real.exp (γ t k) * dz k) / (∑ j, Real.exp (γ t j)) := by
          rw [Finset.sum_div]; exact Finset.sum_congr rfl fun _ _ => by ring
        rw [hm]; field_simp [hZ.ne']
      rw [show φ = fun s => ∑ c : Fin C, (vanillaSoftmax (γ s) c) • euclidBasis c from funext fun s => euclid_eq_sum_smul_basis _,
        euclid_eq_sum_smul_basis (dφ t)]
      exact (HasDerivAt.fun_sum (u := Finset.univ) fun c _ => (hc c).smul_const (euclidBasis c)).hasDerivWithinAt
    have hbd : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖dφ t‖ ≤ ‖(WithLp.toLp 2 dz : EuclideanSpace ℝ (Fin C))‖ := fun t _ => by
      have ⟨_, ⟨hp_pos, hp_sum⟩, _⟩ := vanillaCELoss_properties (γ t) (Classical.arbitrary (Fin C))
      set μ := ∑ k, vanillaSoftmax (γ t) k * dz k
      refine euclid_norm_le_of_sq_sum (dφ t) (norm_nonneg _) ?_; rw [euclidSpace_norm_sq_eq_sum]
      have hp1 : ∀ c, vanillaSoftmax (γ t) c ≤ 1 := fun c =>
        (Finset.single_le_sum (fun k _ => (hp_pos k).le) (Finset.mem_univ c)).trans hp_sum.le
      have h1 : ∑ c, (dφ t c) ^ 2 ≤ ∑ c, vanillaSoftmax (γ t) c * (dz c - μ) ^ 2 :=
        Finset.sum_le_sum fun c _ => by
          change (vanillaSoftmax (γ t) c * (dz c - μ)) ^ 2 ≤ _; rw [mul_pow]
          exact mul_le_mul_of_nonneg_right (by nlinarith [hp_pos c, hp1 c]) (sq_nonneg _)
      have h2 : ∑ c, vanillaSoftmax (γ t) c * (dz c - μ) ^ 2 = (∑ c, vanillaSoftmax (γ t) c * dz c ^ 2) - μ ^ 2 := by
        have : ∀ c, vanillaSoftmax (γ t) c * (dz c - μ) ^ 2 =
            vanillaSoftmax (γ t) c * dz c ^ 2 - 2 * μ * (vanillaSoftmax (γ t) c * dz c) +
              μ ^ 2 * vanillaSoftmax (γ t) c := fun c => by ring
        simp_rw [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hp_sum]; dsimp [μ]; ring
      linarith [sq_nonneg μ, Finset.sum_le_sum (s := Finset.univ) fun c _ =>
        mul_le_of_le_one_left (sq_nonneg (dz c)) (hp1 c)]
    have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
      hderiv hbd (convex_Icc 0 1) ⟨le_rfl, zero_le_one⟩ ⟨zero_le_one, le_rfl⟩
    rw [show φ 1 = WithLp.toLp 2 (vanillaSoftmax z₁) by ext c; simp [φ, γ, dz],
      show φ 0 = WithLp.toLp 2 (vanillaSoftmax z₂) by ext c; simp [φ, γ],
      Real.norm_eq_abs, sub_zero, abs_one, mul_one] at hmv
    have hsq := pow_le_pow_left₀ (norm_nonneg _) hmv 2
    rwa [euclidSpace_norm_sq_eq_sum, euclidSpace_norm_sq_eq_sum] at hsq

lemma vanillaBackpropSensitivities_sq_sum_le_general {cfg : VanillaModelConfig}
    (θ : VanillaParams cfg) {R_par D : ℝ} (hθ : ‖vanillaParamsToEuclid θ‖ ≤ R_par) (hD : 0 ≤ D)
    (x : Fin (cfg.widths 0) → ℝ) (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (hδ_out : ∑ c, δ_out c ^ 2 ≤ D ^ 2) (i : Fin (cfg.depth + 1)) :
    ∑ r, (vanillaBackpropSensitivities cfg θ x δ_out i r) ^ 2 ≤ (R_par ^ (cfg.depth - i.val) * D) ^ 2 := by
  have hRp : 0 ≤ R_par := (norm_nonneg _).trans hθ
  induction i using Fin.reverseInduction with
  | last => simpa [vanillaBackpropSensitivities] using hδ_out
  | cast i ih =>
    have hsub : cfg.depth - i.castSucc.val = (cfg.depth - i.succ.val) + 1 := by
      have := i.isLt; change cfg.depth - i.val = (cfg.depth - (i.val + 1)) + 1; omega
    rw [hsub]
    have hsq := pow_le_pow_left₀ (norm_nonneg _) (actDeriv_mulVec_norm_le cfg.activation
      (vanillaPreactivations cfg θ x i.castSucc) (θ i.succ).W
      (vanillaBackpropSensitivities cfg θ x δ_out i.succ) hRp (by positivity)
      (vanillaParamsToEuclid_layer_sq_le θ hθ i.succ).1 ih) 2
    rw [euclidSpace_norm_sq_eq_sum] at hsq
    refine (le_of_eq (Finset.sum_congr rfl fun r _ => ?_)).trans (hsq.trans_eq (by ring))
    unfold vanillaBackpropSensitivities; rw [Fin.reverseInduction_castSucc]

def vanillaBwdLipCoeff (depth : ℕ) (L_d R_par R_x D L_out : ℝ) : ℕ → ℝ
  | 0 => L_out
  | m + 1 => R_par * vanillaBwdLipCoeff depth L_d R_par R_x D L_out m +
      (R_par ^ m * D) * (1 + L_d * R_par * vanillaActLipCoeff R_par R_x (depth - m))

lemma vanillaBwdLipCoeff_nonneg (depth : ℕ) {L_d R_par R_x D L_out : ℝ}
    (hLd : 0 ≤ L_d) (hRp : 0 ≤ R_par) (hD : 0 ≤ D) (hLo : 0 ≤ L_out) (m : ℕ) :
    0 ≤ vanillaBwdLipCoeff depth L_d R_par R_x D L_out m := by
  induction m with
  | zero => exact hLo
  | succ m ih => dsimp [vanillaBwdLipCoeff]; have := vanillaActLipCoeff_nonneg (R_x := R_x) hRp (depth - m); positivity

lemma vanillaBackpropSensitivities_diff_sq_sum_le {cfg : VanillaModelConfig}
    (θ₁ θ₂ : VanillaParams cfg) {R_par R_x D L_out : ℝ}
    (hθ₁ : ‖vanillaParamsToEuclid θ₁‖ ≤ R_par) (hθ₂ : ‖vanillaParamsToEuclid θ₂‖ ≤ R_par)
    (hD : 0 ≤ D) (hLo : 0 ≤ L_out) (x : Fin (cfg.widths 0) → ℝ) (hx : ∑ c, x c ^ 2 ≤ R_x ^ 2)
    (hs : VanillaPairSmooth cfg θ₁ θ₂ x)
    (δ_out₁ δ_out₂ : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (hδ₁ : ∑ c, δ_out₁ c ^ 2 ≤ D ^ 2)
    (hδ_diff : ∑ c, (δ_out₁ c - δ_out₂ c) ^ 2 ≤ (L_out * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖) ^ 2)
    (i : Fin (cfg.depth + 1)) :
    ∑ r, (vanillaBackpropSensitivities cfg θ₁ x δ_out₁ i r - vanillaBackpropSensitivities cfg θ₂ x δ_out₂ i r) ^ 2 ≤
      (vanillaBwdLipCoeff cfg.depth (vanillaActDerivLip cfg.activation) R_par R_x D L_out (cfg.depth - i.val) *
        ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖) ^ 2 := by
  have hRp : 0 ≤ R_par := (norm_nonneg _).trans hθ₁; have hLd := vanillaActDerivLip_nonneg cfg.activation
  let Δ := ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖
  induction i using Fin.reverseInduction with
  | last => simpa [vanillaBackpropSensitivities, vanillaBwdLipCoeff] using hδ_diff
  | cast i ih =>
    let δ₁ := vanillaBackpropSensitivities cfg θ₁ x δ_out₁; let δ₂ := vanillaBackpropSensitivities cfg θ₂ x δ_out₂
    let u₁ := (θ₁ i.succ).Wᵀ *ᵥ δ₁ i.succ
    let v1 : EuclideanSpace ℝ (Fin (cfg.widths i.castSucc.succ)) := WithLp.toLp 2 fun r =>
      (cfg.activation.deriv (vanillaPreactivations cfg θ₁ x i.castSucc r) -
        cfg.activation.deriv (vanillaPreactivations cfg θ₂ x i.castSucc r)) * u₁ r
    let v2 : EuclideanSpace ℝ (Fin (cfg.widths i.castSucc.succ)) := WithLp.toLp 2 fun r =>
      cfg.activation.deriv (vanillaPreactivations cfg θ₂ x i.castSucc r) *
        (((θ₁ i.succ).W - (θ₂ i.succ).W)ᵀ *ᵥ δ₁ i.succ) r
    let v3 : EuclideanSpace ℝ (Fin (cfg.widths i.castSucc.succ)) := WithLp.toLp 2 fun r =>
      cfg.activation.deriv (vanillaPreactivations cfg θ₂ x i.castSucc r) * ((θ₂ i.succ).Wᵀ *ᵥ (δ₁ i.succ - δ₂ i.succ)) r
    have hδ₁_bd := vanillaBackpropSensitivities_sq_sum_le_general θ₁ hθ₁ hD x δ_out₁ hδ₁ i.succ
    have hidx : i.castSucc.val + 1 = cfg.depth - (cfg.depth - i.succ.val) := by
      have := i.isLt; change i.val + 1 = cfg.depth - (cfg.depth - (i.val + 1)); omega
    have hT1 : ‖v1‖ ≤ vanillaActDerivLip cfg.activation *
        (vanillaActLipCoeff R_par R_x (cfg.depth - (cfg.depth - i.succ.val)) * Δ) *
        (R_par * (R_par ^ (cfg.depth - i.succ.val) * D)) := by
      have := vanillaActLipCoeff_nonneg (R_x := R_x) hRp (cfg.depth - (cfg.depth - i.succ.val))
      refine euclid_norm_le_of_sq_sum v1 (by positivity) ?_
      have hu₁ := transpose_mulVec_sq_sum_le (θ₁ i.succ).W (δ₁ i.succ) (vanillaParamsToEuclid_layer_sq_le θ₁ hθ₁ i.succ).1 hδ₁_bd
      have hprod : ∑ r, (vanillaPreactivations cfg θ₁ x i.castSucc r - vanillaPreactivations cfg θ₂ x i.castSucc r) ^ 2 * u₁ r ^ 2 ≤
          (∑ r, (vanillaPreactivations cfg θ₁ x i.castSucc r - vanillaPreactivations cfg θ₂ x i.castSucc r) ^ 2) * ∑ r, u₁ r ^ 2 :=
        (Finset.sum_le_sum fun r _ => mul_le_mul_of_nonneg_right
          (Finset.single_le_sum (f := fun r => (vanillaPreactivations cfg θ₁ x i.castSucc r - vanillaPreactivations cfg θ₂ x i.castSucc r) ^ 2)
            (fun _ _ => sq_nonneg _) (Finset.mem_univ r)) (sq_nonneg _)).trans_eq (Finset.mul_sum _ _ _).symm
      calc ∑ r, v1 r ^ 2 ≤ vanillaActDerivLip cfg.activation ^ 2 * ∑ r,
            (vanillaPreactivations cfg θ₁ x i.castSucc r - vanillaPreactivations cfg θ₂ x i.castSucc r) ^ 2 * u₁ r ^ 2 := by
            rw [Finset.mul_sum]; refine Finset.sum_le_sum fun r _ => ?_
            have hl := vanillaActivation_deriv_lip cfg.activation _ _ (hs.imp id fun h => h i.castSucc i.isLt r)
            have hd : (cfg.activation.deriv (vanillaPreactivations cfg θ₁ x i.castSucc r) -
                cfg.activation.deriv (vanillaPreactivations cfg θ₂ x i.castSucc r)) ^ 2 ≤
                vanillaActDerivLip cfg.activation ^ 2 * (vanillaPreactivations cfg θ₁ x i.castSucc r -
                  vanillaPreactivations cfg θ₂ x i.castSucc r) ^ 2 := by
              rw [← sq_abs, ← sq_abs (vanillaPreactivations _ _ _ _ _ - _), ← mul_pow]
              exact pow_le_pow_left₀ (abs_nonneg _) hl 2
            change (_ * u₁ r) ^ 2 ≤ _; rw [mul_pow, ← mul_assoc]; exact mul_le_mul_of_nonneg_right hd (sq_nonneg _)
        _ ≤ _ := by
            rw [← hidx]
            exact (mul_le_mul_of_nonneg_left (hprod.trans (mul_le_mul
              (vanillaPreactivations_diff_sq_sum_le θ₁ θ₂ hθ₁ hθ₂ x hx i.castSucc) hu₁
              (Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _))) (sq_nonneg _)).trans_eq (by ring)
    have hT2 : ‖v2‖ ≤ Δ * (R_par ^ (cfg.depth - i.succ.val) * D) :=
      actDeriv_mulVec_norm_le cfg.activation _ ((θ₁ i.succ).W - (θ₂ i.succ).W) (δ₁ i.succ)
        (norm_nonneg _) (by positivity) (vanillaParamsToEuclid_layer_sq_le
          (euclidToVanillaParams (vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂)) (by rw [toEuclid_ofEuclid]) i.succ).1 hδ₁_bd
    have hT3 : ‖v3‖ ≤ R_par * (vanillaBwdLipCoeff cfg.depth (vanillaActDerivLip cfg.activation)
        R_par R_x D L_out (cfg.depth - i.succ.val) * Δ) :=
      actDeriv_mulVec_norm_le cfg.activation _ (θ₂ i.succ).W (δ₁ i.succ - δ₂ i.succ) hRp
        (mul_nonneg (vanillaBwdLipCoeff_nonneg cfg.depth hLd hRp hD hLo _) (norm_nonneg _))
        (vanillaParamsToEuclid_layer_sq_le θ₂ hθ₂ i.succ).1 ih
    have hsub : cfg.depth - i.castSucc.val = (cfg.depth - i.succ.val) + 1 := by
      have := i.isLt; change cfg.depth - i.val = (cfg.depth - (i.val + 1)) + 1; omega
    rw [hsub]
    have htot_le : ‖(v1 + v2) + v3‖ ≤
        vanillaBwdLipCoeff cfg.depth (vanillaActDerivLip cfg.activation) R_par R_x D L_out ((cfg.depth - i.succ.val) + 1) * Δ :=
      ((norm_add_le (v1 + v2) v3).trans (add_le_add (norm_add_le v1 v2) le_rfl)).trans
        ((add_le_add (add_le_add hT1 hT2) hT3).trans_eq (by dsimp [vanillaBwdLipCoeff]; ring))
    have hsq := pow_le_pow_left₀ (norm_nonneg _) htot_le 2
    rw [euclidSpace_norm_sq_eq_sum] at hsq
    refine (le_of_eq (Finset.sum_congr rfl fun r _ => ?_)).trans hsq
    have hlin : (((θ₁ i.succ).W - (θ₂ i.succ).W)ᵀ *ᵥ δ₁ i.succ) r + ((θ₂ i.succ).Wᵀ *ᵥ (δ₁ i.succ - δ₂ i.succ)) r =
        ((θ₁ i.succ).Wᵀ *ᵥ δ₁ i.succ) r - ((θ₂ i.succ).Wᵀ *ᵥ δ₂ i.succ) r := by
      simp [Matrix.transpose_sub, Matrix.sub_mulVec, Matrix.mulVec_sub]
    congr 1
    have hd1 : vanillaBackpropSensitivities cfg θ₁ x δ_out₁ i.castSucc r = cfg.activation.deriv (vanillaPreactivations cfg θ₁ x i.castSucc r) * u₁ r := by unfold vanillaBackpropSensitivities; rw [Fin.reverseInduction_castSucc]; rfl
    have hd2 : vanillaBackpropSensitivities cfg θ₂ x δ_out₂ i.castSucc r = cfg.activation.deriv (vanillaPreactivations cfg θ₂ x i.castSucc r) * ((θ₂ i.succ).Wᵀ *ᵥ δ₂ i.succ) r := by unfold vanillaBackpropSensitivities; rw [Fin.reverseInduction_castSucc]; rfl
    rw [hd1, hd2]; change _ = (cfg.activation.deriv (vanillaPreactivations cfg θ₁ x i.castSucc r) - cfg.activation.deriv (vanillaPreactivations cfg θ₂ x i.castSucc r)) * u₁ r + cfg.activation.deriv (vanillaPreactivations cfg θ₂ x i.castSucc r) * (((θ₁ i.succ).W - (θ₂ i.succ).W)ᵀ *ᵥ δ₁ i.succ) r + cfg.activation.deriv (vanillaPreactivations cfg θ₂ x i.castSucc r) * ((θ₂ i.succ).Wᵀ *ᵥ (δ₁ i.succ - δ₂ i.succ)) r
    linarith [congrArg (cfg.activation.deriv (vanillaPreactivations cfg θ₂ x i.castSucc r) * ·) hlin]

def derivedBackpropLip (cfg : VanillaModelConfig) (R_par R_x D L_out : ℝ) : ℝ :=
  Real.sqrt (∑ i : Fin (cfg.depth + 1),
    let B_i := vanillaBwdLipCoeff cfg.depth (vanillaActDerivLip cfg.activation) R_par R_x D L_out (cfg.depth - i.val)
    let D_i := R_par ^ (cfg.depth - i.val) * D
    (B_i * Real.sqrt (vanillaFwdSqBound R_par R_x i.val) + D_i * vanillaActLipCoeff R_par R_x i.val) ^ 2 + B_i ^ 2)

private lemma outer_norm_le {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) {Ca Cb : ℝ}
    (hCa : 0 ≤ Ca) (hCb : 0 ≤ Cb) (ha : ∑ r, a r ^ 2 ≤ Ca ^ 2) (hb : ∑ c, b c ^ 2 ≤ Cb ^ 2) :
    ‖(WithLp.toLp 2 fun p : Fin m × Fin n => a p.1 * b p.2 : EuclideanSpace ℝ (Fin m × Fin n))‖ ≤ Ca * Cb := by
  refine euclid_norm_le_of_sq_sum _ (mul_nonneg hCa hCb) ?_; rw [Fintype.sum_prod_type]
  have hfac : ∑ r, ∑ c, (a r * b c) ^ 2 = (∑ r, a r ^ 2) * ∑ c, b c ^ 2 := by
    rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun r _ => ?_
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun c _ => by ring
  rw [hfac]; exact (mul_le_mul ha hb (Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)).trans_eq (by ring)

theorem vanillaBackpropGrad_lip_on_ball {cfg : VanillaModelConfig}
    (θ₁ θ₂ : VanillaParams cfg) {R_par R_x D L_out : ℝ}
    (hθ₁ : ‖vanillaParamsToEuclid θ₁‖ ≤ R_par) (hθ₂ : ‖vanillaParamsToEuclid θ₂‖ ≤ R_par)
    (hD : 0 ≤ D) (hLo : 0 ≤ L_out) (x : Fin (cfg.widths 0) → ℝ) (hx : ∑ c, x c ^ 2 ≤ R_x ^ 2)
    (hs : VanillaPairSmooth cfg θ₁ θ₂ x)
    (δ_out₁ δ_out₂ : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (hδ₁ : ∑ c, δ_out₁ c ^ 2 ≤ D ^ 2) (hδ₂ : ∑ c, δ_out₂ c ^ 2 ≤ D ^ 2)
    (hδ_diff : ∑ c, (δ_out₁ c - δ_out₂ c) ^ 2 ≤ (L_out * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖) ^ 2) :
    ‖vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₁ x δ_out₁) -
        vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₂ x δ_out₂)‖ ≤
      derivedBackpropLip cfg R_par R_x D L_out * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ := by
  have hRp : 0 ≤ R_par := (norm_nonneg _).trans hθ₁; have hLd := vanillaActDerivLip_nonneg cfg.activation
  let Δ := ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖
  refine euclid_norm_le_of_sq_sum _ (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)) ?_
  rw [mul_pow, derivedBackpropLip, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => by positivity),
    Finset.sum_mul, Fintype.sum_sigma]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [Fintype.sum_sum_type, Fintype.sum_prod_type]
  set B_i := vanillaBwdLipCoeff cfg.depth (vanillaActDerivLip cfg.activation) R_par R_x D L_out (cfg.depth - i.val)
  set D_i := R_par ^ (cfg.depth - i.val) * D
  set F_i := Real.sqrt (vanillaFwdSqBound R_par R_x i.val)
  set A_i := vanillaActLipCoeff R_par R_x i.val
  have hB_nn := vanillaBwdLipCoeff_nonneg (R_x := R_x) cfg.depth hLd hRp hD hLo (cfg.depth - i.val)
  have hA_nn := vanillaActLipCoeff_nonneg (R_x := R_x) hRp i.val
  have hδ_d := vanillaBackpropSensitivities_diff_sq_sum_le θ₁ θ₂ hθ₁ hθ₂ hD hLo x hx hs δ_out₁ δ_out₂ hδ₁ hδ_diff i
  have hU := outer_norm_le (fun r => vanillaBackpropSensitivities cfg θ₁ x δ_out₁ i r -
      vanillaBackpropSensitivities cfg θ₂ x δ_out₂ i r) (vanillaActivations cfg θ₁ x i.castSucc)
    (mul_nonneg hB_nn (norm_nonneg _)) (Real.sqrt_nonneg _) hδ_d
    ((vanillaActivations_sq_sum_le θ₁ hθ₁ x hx i.castSucc).trans_eq (Real.sq_sqrt (vanillaFwdSqBound_nonneg _ _ _)).symm)
  have hV := outer_norm_le (vanillaBackpropSensitivities cfg θ₂ x δ_out₂ i)
    (fun c => vanillaActivations cfg θ₁ x i.castSucc c - vanillaActivations cfg θ₂ x i.castSucc c)
    (by positivity) (mul_nonneg hA_nn (norm_nonneg _))
    (vanillaBackpropSensitivities_sq_sum_le_general θ₂ hθ₂ hD x δ_out₂ hδ₂ i)
    (vanillaActivations_diff_sq_sum_le θ₁ θ₂ hθ₁ hθ₂ x hx i.castSucc)
  have hW_le : ∑ r, ∑ c, ((vanillaBackpropGrad cfg θ₁ x δ_out₁ i).W r c -
      (vanillaBackpropGrad cfg θ₂ x δ_out₂ i).W r c) ^ 2 ≤ ((B_i * F_i + D_i * A_i) * Δ) ^ 2 := by
    have hUV : ‖(WithLp.toLp 2 fun p : Fin (cfg.widths i.succ) × Fin (cfg.widths i.castSucc) =>
        (vanillaBackpropSensitivities cfg θ₁ x δ_out₁ i p.1 - vanillaBackpropSensitivities cfg θ₂ x δ_out₂ i p.1) *
          vanillaActivations cfg θ₁ x i.castSucc p.2 : EuclideanSpace ℝ _) +
        WithLp.toLp 2 fun p => vanillaBackpropSensitivities cfg θ₂ x δ_out₂ i p.1 *
          (vanillaActivations cfg θ₁ x i.castSucc p.2 - vanillaActivations cfg θ₂ x i.castSucc p.2)‖ ≤
        (B_i * F_i + D_i * A_i) * Δ :=
      (norm_add_le _ _).trans ((add_le_add hU hV).trans_eq (by dsimp [B_i, D_i, F_i, A_i, Δ]; ring))
    have hsq := pow_le_pow_left₀ (norm_nonneg _) hUV 2
    rw [euclidSpace_norm_sq_eq_sum, Fintype.sum_prod_type] at hsq
    refine (le_of_eq (Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun c _ => ?_)).trans hsq
    dsimp [vanillaBackpropGrad]; ring
  have hb_le : ∑ r, ((vanillaBackpropGrad cfg θ₁ x δ_out₁ i).b r -
      (vanillaBackpropGrad cfg θ₂ x δ_out₂ i).b r) ^ 2 ≤ (B_i * Δ) ^ 2 := by
    refine (Finset.sum_le_sum fun r _ => ?_).trans hδ_d
    change (biasFactor cfg * vanillaBackpropSensitivities cfg θ₁ x δ_out₁ i r -
      biasFactor cfg * vanillaBackpropSensitivities cfg θ₂ x δ_out₂ i r) ^ 2 ≤ _
    rw [← mul_sub, mul_pow]
    exact mul_le_of_le_one_left (sq_nonneg _) (biasFactor_sq_le_one cfg)
  convert add_le_add hW_le hb_le using 1; · rfl
  · dsimp [B_i, D_i, Δ]; ring

/-! ## Section 2: Closed-Form Regularity Constants, Corollaries & Continuity -/

def derivedSampleGradBound (cfg : VanillaModelConfig) (R_par R_x : ℝ) : ℝ :=
  Real.sqrt (∑ i : Fin (cfg.depth + 1),
    vanillaBwdSqBound R_par (cfg.depth - i.val) * (vanillaFwdSqBound R_par R_x i.val + 1))

def derivedLogitJacobianLip (cfg : VanillaModelConfig) (R_par R_x : ℝ) : ℝ := derivedBackpropLip cfg R_par R_x 1 0
def derivedGradLip (cfg : VanillaModelConfig) (R_par R_x : ℝ) : ℝ := derivedBackpropLip cfg R_par R_x (Real.sqrt 2) (vanillaLogitLipBound cfg R_par R_x)
def derivedMarginGradLip (cfg : VanillaModelConfig) (R_par R_x : ℝ) : ℝ := 2 * derivedLogitJacobianLip cfg R_par R_x

def derivedStageMarginGradLip (setting : VanillaSetting) (R_par R_x : ℝ)
    (u_coarse v₀ Δv : VanillaOutputEuclid setting) : ℝ :=
  derivedMarginGradLip setting.model R_par R_x +
    (|inner ℝ u_coarse ((1 / 2 : ℝ) • v₀ + Δv)| + |inner ℝ u_coarse ((1 / 2 : ℝ) • v₀ - Δv)|) *
      vanillaActDerivLip setting.model.activation * R_x ^ 2

private lemma finset_avg_norm_le {ι E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (s : Finset ι) (f : ι → E) {C : ℝ} (hC : 0 ≤ C) (hf : ∀ i ∈ s, ‖f i‖ ≤ C) :
    ‖(s.card : ℝ)⁻¹ • ∑ i ∈ s, f i‖ ≤ C := by
  by_cases hs : s = ∅
  · subst hs; simp [hC]
  · have hc : (0 : ℝ) < (s.card : ℝ) := Nat.cast_pos.mpr (Finset.card_pos.mpr (Finset.nonempty_iff_ne_empty.mpr hs))
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hc)]
    calc (s.card : ℝ)⁻¹ * ‖∑ i ∈ s, f i‖ ≤ (s.card : ℝ)⁻¹ * ∑ i ∈ s, ‖f i‖ :=
          mul_le_mul_of_nonneg_left (norm_sum_le _ _) (inv_nonneg.mpr hc.le)
      _ ≤ (s.card : ℝ)⁻¹ * ∑ _i ∈ s, C := mul_le_mul_of_nonneg_left (Finset.sum_le_sum hf) (inv_nonneg.mpr hc.le)
      _ = C := by rw [Finset.sum_const, nsmul_eq_mul, inv_mul_cancel_left₀ hc.ne']

private lemma fin_avg_norm_le {n : ℕ} {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (f : Fin n → E) {C : ℝ} (hC : 0 ≤ C) (hf : ∀ i : Fin n, ‖f i‖ ≤ C) : ‖(n : ℝ)⁻¹ • ∑ i : Fin n, f i‖ ≤ C := by
  simpa [Fintype.card_fin] using finset_avg_norm_le Finset.univ f hC (fun i _ => hf i)
private lemma pi_single_sq_sum_le {C : ℕ} (c : Fin C) : ∑ k : Fin C, (Pi.single c (1 : ℝ) k) ^ 2 ≤ (1 : ℝ) ^ 2 := by
  rw [Finset.sum_eq_single c]; · simp
  · intro k _ hk; simp [Pi.single_eq_of_ne hk]
  · intro hc; exact absurd (Finset.mem_univ c) hc

theorem vanillaEuclidMiniBatchCEGrad_norm_le_on_origin_ball (setting : VanillaSetting)
    {R_par R_x : ℝ} (hX : ∀ u, ‖vanillaDatasetInputEuclid setting u‖ ≤ R_x)
    (v : VanillaParamSpace setting.model) (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hv : ‖v‖ ≤ R_par) :
    ‖vanillaEuclidMiniBatchCEGrad setting B v‖ ≤ derivedSampleGradBound setting.model R_par R_x := by
  simpa [vanillaBallGradBound, derivedSampleGradBound, toEuclid_ofEuclid] using
    vanillaEuclidMiniBatchCEGrad_norm_le_on_ball setting (euclidToVanillaParams 0) hX
      (euclidToVanillaParams v) B (by simpa [toEuclid_ofEuclid] using hv)

theorem vanillaLogitJacobianCol_lip_on_ball (setting : VanillaSetting) {R_par R_x : ℝ}
    (hX : ∀ u, ‖vanillaDatasetInputEuclid setting u‖ ≤ R_x)
    (θ₁ θ₂ : VanillaParams setting.model)
    (hθ₁ : ‖vanillaParamsToEuclid θ₁‖ ≤ R_par) (hθ₂ : ‖vanillaParamsToEuclid θ₂‖ ≤ R_par)
    (hs : ∀ u, VanillaPairSmooth setting.model θ₁ θ₂ (setting.data.X u))
    (c : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))) :
    ‖vanillaLogitJacobianCol setting θ₁ c - vanillaLogitJacobianCol setting θ₂ c‖ ≤
      derivedLogitJacobianLip setting.model R_par R_x * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ := by
  unfold vanillaLogitJacobianCol
  rw [← smul_sub, ← Finset.sum_sub_distrib]
  refine fin_avg_norm_le _ (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)) fun u =>
    vanillaBackpropGrad_lip_on_ball θ₁ θ₂ hθ₁ hθ₂ zero_le_one le_rfl (setting.data.X u)
      (input_sq_sum_le setting hX u) (hs u) (Pi.single c 1) (Pi.single c 1)
      (pi_single_sq_sum_le c) (pi_single_sq_sum_le c) (by simp)

theorem vanillaEuclidMiniBatchCEGrad_lip_on_ball (setting : VanillaSetting) {R_par R_x : ℝ}
    (hX : ∀ u, ‖vanillaDatasetInputEuclid setting u‖ ≤ R_x)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (v₁ v₂ : VanillaParamSpace setting.model) (hv₁ : ‖v₁‖ ≤ R_par) (hv₂ : ‖v₂‖ ≤ R_par)
    (hs : ∀ m, VanillaPairSmooth setting.model (euclidToVanillaParams v₁)
      (euclidToVanillaParams v₂) (setting.data.X (B m))) :
    ‖vanillaEuclidMiniBatchCEGrad setting B v₁ - vanillaEuclidMiniBatchCEGrad setting B v₂‖ ≤
      derivedGradLip setting.model R_par R_x * ‖v₁ - v₂‖ := by
  have hRp : 0 ≤ R_par := (norm_nonneg _).trans hv₁
  have havg : ∀ v, vanillaEuclidMiniBatchCEGrad setting B v = (setting.opt.batchSize : ℝ)⁻¹ • ∑ m,
      vanillaParamsToEuclid (vanillaSampleCEGrad setting (B m) (euclidToVanillaParams v)) := fun v => by
    ext ⟨i, s⟩; cases s with
    | inl rc => change (vanillaMiniBatchCEGrad setting B (euclidToVanillaParams v) i).W rc.1 rc.2 = (setting.opt.batchSize : ℝ)⁻¹ * (∑ m, vanillaParamsToEuclid (vanillaSampleCEGrad setting (B m) (euclidToVanillaParams v))) ⟨i, Sum.inl rc⟩; rw [euclid_sum_apply]; rfl
    | inr r => change (vanillaMiniBatchCEGrad setting B (euclidToVanillaParams v) i).b r = (setting.opt.batchSize : ℝ)⁻¹ * (∑ m, vanillaParamsToEuclid (vanillaSampleCEGrad setting (B m) (euclidToVanillaParams v))) ⟨i, Sum.inr r⟩; rw [euclid_sum_apply]; rfl
  rw [havg v₁, havg v₂, ← smul_sub, ← Finset.sum_sub_distrib]
  refine fin_avg_norm_le _ (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)) fun m => ?_
  have hx := input_sq_sum_le setting hX (B m)
  have hδ_diff : ∑ c, (vanillaCELogitGrad (vanillaLogits setting.model (euclidToVanillaParams v₁) (setting.data.X (B m)))
      (setting.data.Y (B m)) c - vanillaCELogitGrad (vanillaLogits setting.model (euclidToVanillaParams v₂)
      (setting.data.X (B m))) (setting.data.Y (B m)) c) ^ 2 ≤ (vanillaLogitLipBound setting.model R_par R_x * ‖v₁ - v₂‖) ^ 2 := by
    have hsub : ∀ c, vanillaCELogitGrad (vanillaLogits setting.model (euclidToVanillaParams v₁) (setting.data.X (B m)))
        (setting.data.Y (B m)) c - vanillaCELogitGrad (vanillaLogits setting.model (euclidToVanillaParams v₂)
        (setting.data.X (B m))) (setting.data.Y (B m)) c =
      vanillaSoftmax (vanillaLogits setting.model (euclidToVanillaParams v₁) (setting.data.X (B m))) c -
        vanillaSoftmax (vanillaLogits setting.model (euclidToVanillaParams v₂) (setting.data.X (B m))) c :=
      fun c => by dsimp [vanillaCELogitGrad]; ring
    simp_rw [hsub]; refine (vanillaSoftmax_l2_lip _ _).trans ?_
    simpa [vanillaLogits, vanillaLogitLipBound, toEuclid_ofEuclid] using vanillaActivations_diff_sq_sum_le
      (euclidToVanillaParams v₁) (euclidToVanillaParams v₂) (by simpa [toEuclid_ofEuclid] using hv₁)
      (by simpa [toEuclid_ofEuclid] using hv₂) (setting.data.X (B m)) hx (Fin.last (setting.model.depth + 1))
  simpa [vanillaSampleCEGrad, derivedGradLip, toEuclid_ofEuclid] using vanillaBackpropGrad_lip_on_ball (euclidToVanillaParams v₁)
    (euclidToVanillaParams v₂) (by simpa [toEuclid_ofEuclid] using hv₁) (by simpa [toEuclid_ofEuclid] using hv₂)
    (Real.sqrt_nonneg 2) (vanillaLogitLipBound_nonneg setting.model hRp) (setting.data.X (B m)) hx (hs m) _ _
    ((vanillaCELogitGrad_sq_sum_le_two _ _).trans_eq (Real.sq_sqrt (by norm_num)).symm)
    ((vanillaCELogitGrad_sq_sum_le_two _ _).trans_eq (Real.sq_sqrt (by norm_num)).symm)
    (by simpa [toEuclid_ofEuclid] using hδ_diff)

theorem continuousOn_vanillaEuclidMiniBatchCEGrad (setting : VanillaSetting) {R_par R_x : ℝ}
    (hX : ∀ u, ‖vanillaDatasetInputEuclid setting u‖ ≤ R_x)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (S : Set (VanillaParamSpace setting.model)) (hS_ball : ∀ v ∈ S, ‖v‖ ≤ R_par)
    (hS_smooth : ∀ v₁ ∈ S, ∀ v₂ ∈ S, ∀ m, VanillaPairSmooth setting.model
      (euclidToVanillaParams v₁) (euclidToVanillaParams v₂) (setting.data.X (B m))) :
    ContinuousOn (vanillaEuclidMiniBatchCEGrad setting B) S :=
  (lipschitzOnWith_iff_dist_le_mul (K := ⟨derivedGradLip setting.model R_par R_x, Real.sqrt_nonneg _⟩).mpr
    fun v₁ hv₁ v₂ hv₂ => by
      rw [dist_eq_norm, dist_eq_norm]
      exact vanillaEuclidMiniBatchCEGrad_lip_on_ball setting hX B v₁ v₂
        (hS_ball v₁ hv₁) (hS_ball v₂ hv₂) (hS_smooth v₁ hv₁ v₂ hv₂)).continuousOn

theorem vanillaSubsetMarginGrad_lip_on_ball (setting : VanillaSetting)
    (pool : Finset (Fin setting.data.n_samples))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    {R_par R_x : ℝ} (hX : ∀ u, ‖vanillaDatasetInputEuclid setting u‖ ≤ R_x)
    (v₁ v₂ : VanillaParamSpace setting.model) (hv₁ : ‖v₁‖ ≤ R_par) (hv₂ : ‖v₂‖ ≤ R_par)
    (hs : ∀ u ∈ pool, VanillaPairSmooth setting.model (euclidToVanillaParams v₁)
      (euclidToVanillaParams v₂) (setting.data.X u)) :
    ‖vanillaSubsetMarginGrad setting pool c_pos c_neg (euclidToVanillaParams v₁) -
        vanillaSubsetMarginGrad setting pool c_pos c_neg (euclidToVanillaParams v₂)‖ ≤
      derivedMarginGradLip setting.model R_par R_x * ‖v₁ - v₂‖ := by
  unfold vanillaSubsetMarginGrad; rw [← smul_sub, ← Finset.sum_sub_distrib]
  refine finset_avg_norm_le pool _ (mul_nonneg (mul_nonneg (by norm_num) (Real.sqrt_nonneg _)) (norm_nonneg _)) fun u hu => ?_
  have hl : ∀ c, ‖vanillaLogitGrad setting.model (euclidToVanillaParams v₁) (setting.data.X u) c -
      vanillaLogitGrad setting.model (euclidToVanillaParams v₂) (setting.data.X u) c‖ ≤
      derivedLogitJacobianLip setting.model R_par R_x * ‖v₁ - v₂‖ := fun c => by
    simpa [vanillaLogitGrad, derivedLogitJacobianLip, toEuclid_ofEuclid] using vanillaBackpropGrad_lip_on_ball (euclidToVanillaParams v₁)
      (euclidToVanillaParams v₂) (by simpa [toEuclid_ofEuclid] using hv₁) (by simpa [toEuclid_ofEuclid] using hv₂)
      zero_le_one le_rfl (setting.data.X u) (input_sq_sum_le setting hX u) (hs u hu)
      (Pi.single c 1) (Pi.single c 1) (pi_single_sq_sum_le c) (pi_single_sq_sum_le c) (by simp)
  rw [show (vanillaLogitGrad setting.model (euclidToVanillaParams v₁) (setting.data.X u) c_pos -
      vanillaLogitGrad setting.model (euclidToVanillaParams v₁) (setting.data.X u) c_neg) -
    (vanillaLogitGrad setting.model (euclidToVanillaParams v₂) (setting.data.X u) c_pos -
      vanillaLogitGrad setting.model (euclidToVanillaParams v₂) (setting.data.X u) c_neg) =
    (vanillaLogitGrad setting.model (euclidToVanillaParams v₁) (setting.data.X u) c_pos -
      vanillaLogitGrad setting.model (euclidToVanillaParams v₂) (setting.data.X u) c_pos) -
    (vanillaLogitGrad setting.model (euclidToVanillaParams v₁) (setting.data.X u) c_neg -
      vanillaLogitGrad setting.model (euclidToVanillaParams v₂) (setting.data.X u) c_neg) by abel]
  exact (norm_sub_le _ _).trans ((add_le_add (hl c_pos) (hl c_neg)).trans_eq (by unfold derivedMarginGradLip; ring))

theorem stageMarginObsRawGrad_lip_on_ball (setting : VanillaSetting)
    (pool : Finset (Fin setting.data.n_samples))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (w_bar : VanillaInputEuclid setting) (u_coarse v₀ Δv : VanillaOutputEuclid setting)
    (j₁ j₂ : Fin (setting.model.widths 1)) {R_par R_x : ℝ}
    (hX : ∀ u, ‖vanillaDatasetInputEuclid setting u‖ ≤ R_x)
    (v₁ v₂ : VanillaParamSpace setting.model) (hv₁ : ‖v₁‖ ≤ R_par) (hv₂ : ‖v₂‖ ≤ R_par)
    (hs_pool : ∀ u ∈ pool, VanillaPairSmooth setting.model (euclidToVanillaParams v₁)
      (euclidToVanillaParams v₂) (setting.data.X u))
    (hs_coarse : ∀ u, setting.model.activation = .tanh ∨
      (0 < inner ℝ (w_bar + vanillaFirstLayerPairHalfDiff setting j₁ j₂ (euclidToVanillaParams v₁))
            (vanillaDatasetInputEuclid setting u) *
          inner ℝ (w_bar + vanillaFirstLayerPairHalfDiff setting j₁ j₂ (euclidToVanillaParams v₂))
            (vanillaDatasetInputEuclid setting u) ∧
        0 < inner ℝ (w_bar - vanillaFirstLayerPairHalfDiff setting j₁ j₂ (euclidToVanillaParams v₁))
            (vanillaDatasetInputEuclid setting u) *
          inner ℝ (w_bar - vanillaFirstLayerPairHalfDiff setting j₁ j₂ (euclidToVanillaParams v₂))
            (vanillaDatasetInputEuclid setting u))) :
    ‖stageMarginObsRawGrad setting pool c_pos c_neg w_bar u_coarse v₀ Δv j₁ j₂ (euclidToVanillaParams v₁) -
        stageMarginObsRawGrad setting pool c_pos c_neg w_bar u_coarse v₀ Δv j₁ j₂ (euclidToVanillaParams v₂)‖ ≤
      derivedStageMarginGradLip setting R_par R_x u_coarse v₀ Δv * ‖v₁ - v₂‖ := by
  have hself := vanillaSubsetMarginGrad_lip_on_ball setting pool c_pos c_neg hX v₁ v₂ hv₁ hv₂ hs_pool
  let dw₁ := vanillaFirstLayerPairHalfDiff setting j₁ j₂ (euclidToVanillaParams v₁)
  let dw₂ := vanillaFirstLayerPairHalfDiff setting j₁ j₂ (euclidToVanillaParams v₂)
  let cg := fun dw u => coarsePerturbGradW setting.model.activation w_bar u_coarse v₀ Δv dw (vanillaDatasetInputEuclid setting u)
  have hdw_le : ‖dw₁ - dw₂‖ ≤ ‖v₁ - v₂‖ := by
    have : dw₁ - dw₂ = vanillaFirstLayerPairHalfDiff setting j₁ j₂ (euclidToVanillaParams (v₁ - v₂)) := by
      ext c; change (1 / 2 : ℝ) * (v₁ ⟨0, Sum.inl (j₁, c)⟩ - v₁ ⟨0, Sum.inl (j₂, c)⟩) - (1 / 2 : ℝ) * (v₂ ⟨0, Sum.inl (j₁, c)⟩ - v₂ ⟨0, Sum.inl (j₂, c)⟩) = (1 / 2 : ℝ) * ((v₁ ⟨0, Sum.inl (j₁, c)⟩ - v₂ ⟨0, Sum.inl (j₁, c)⟩) - (v₁ ⟨0, Sum.inl (j₂, c)⟩ - v₂ ⟨0, Sum.inl (j₂, c)⟩)); ring
    rw [this]; exact pairHalfDiff_norm_le setting j₁ j₂ (v₁ - v₂)
  have hlift_sub : ∀ y₁ y₂ : VanillaInputEuclid setting,
      pairHalfDiffLift setting j₁ j₂ y₁ - pairHalfDiffLift setting j₁ j₂ y₂ = pairHalfDiffLift setting j₁ j₂ (y₁ - y₂) :=
    fun y₁ y₂ => by unfold pairHalfDiffLift; rw [← smul_sub, ← Finset.sum_sub_distrib]; congr 1; exact Finset.sum_congr rfl fun _ _ => by rw [← sub_smul]; rfl
  have hcoarse : ‖(setting.data.n_samples : ℝ)⁻¹ • ∑ u : Fin setting.data.n_samples,
      (pairHalfDiffLift setting j₁ j₂ (cg dw₁ u) - pairHalfDiffLift setting j₁ j₂ (cg dw₂ u))‖ ≤
      (|inner ℝ u_coarse ((1 / 2 : ℝ) • v₀ + Δv)| + |inner ℝ u_coarse ((1 / 2 : ℝ) • v₀ - Δv)|) *
        vanillaActDerivLip setting.model.activation * R_x ^ 2 * ‖v₁ - v₂‖ := by
    have hLd := vanillaActDerivLip_nonneg setting.model.activation
    refine fin_avg_norm_le _ (by positivity) fun u => ?_
    rw [hlift_sub]; refine (pairHalfDiffLift_norm_le setting j₁ j₂ _).trans ?_
    let x := vanillaDatasetInputEuclid setting u
    let α₁ := inner ℝ u_coarse ((1 / 2 : ℝ) • v₀ + Δv); let α₂ := inner ℝ u_coarse ((1 / 2 : ℝ) • v₀ - Δv)
    have hsub : cg dw₁ u - cg dw₂ u =
        (α₁ * (setting.model.activation.deriv (inner ℝ (w_bar + dw₁) x) - setting.model.activation.deriv (inner ℝ (w_bar + dw₂) x)) -
          α₂ * (setting.model.activation.deriv (inner ℝ (w_bar - dw₁) x) - setting.model.activation.deriv (inner ℝ (w_bar - dw₂) x))) • x := by
      dsimp [cg, coarsePerturbGradW, α₁, α₂]; rw [← sub_smul]; congr 1; ring
    rw [hsub, norm_smul, Real.norm_eq_abs]
    have ha1 : |inner ℝ (w_bar + dw₁) x - inner ℝ (w_bar + dw₂) x| ≤ ‖dw₁ - dw₂‖ * ‖x‖ := by
      rw [← inner_sub_left, show w_bar + dw₁ - (w_bar + dw₂) = dw₁ - dw₂ by abel]; exact abs_real_inner_le_norm _ _
    have ha2 : |inner ℝ (w_bar - dw₁) x - inner ℝ (w_bar - dw₂) x| ≤ ‖dw₁ - dw₂‖ * ‖x‖ := by
      rw [← inner_sub_left, show w_bar - dw₁ - (w_bar - dw₂) = -(dw₁ - dw₂) by abel, inner_neg_left, abs_neg]
      exact abs_real_inner_le_norm _ _
    have h1 := (vanillaActivation_deriv_lip setting.model.activation _ _ ((hs_coarse u).imp id And.left)).trans (mul_le_mul_of_nonneg_left ha1 hLd)
    have h2 := (vanillaActivation_deriv_lip setting.model.activation _ _ ((hs_coarse u).imp id And.right)).trans (mul_le_mul_of_nonneg_left ha2 hLd)
    have hcoef : |α₁ * (setting.model.activation.deriv (inner ℝ (w_bar + dw₁) x) - setting.model.activation.deriv (inner ℝ (w_bar + dw₂) x)) -
        α₂ * (setting.model.activation.deriv (inner ℝ (w_bar - dw₁) x) - setting.model.activation.deriv (inner ℝ (w_bar - dw₂) x))| ≤
        (|α₁| + |α₂|) * vanillaActDerivLip setting.model.activation * (‖dw₁ - dw₂‖ * ‖x‖) := by
      refine (abs_sub _ _).trans ?_; rw [abs_mul, abs_mul]
      linarith [mul_le_mul_of_nonneg_left h1 (abs_nonneg α₁), mul_le_mul_of_nonneg_left h2 (abs_nonneg α₂)]
    exact (mul_le_mul_of_nonneg_right hcoef (norm_nonneg x)).trans
      ((le_of_eq (by ring)).trans (mul_le_mul (mul_le_mul_of_nonneg_left
        (pow_le_pow_left₀ (norm_nonneg x) (hX u) 2) (by positivity)) hdw_le (norm_nonneg _) (by positivity)))
  unfold stageMarginObsRawGrad
  rw [show (vanillaSubsetMarginGrad setting pool c_pos c_neg (euclidToVanillaParams v₁) +
      (setting.data.n_samples : ℝ)⁻¹ • ∑ u, pairHalfDiffLift setting j₁ j₂ (cg dw₁ u)) -
    (vanillaSubsetMarginGrad setting pool c_pos c_neg (euclidToVanillaParams v₂) +
      (setting.data.n_samples : ℝ)⁻¹ • ∑ u, pairHalfDiffLift setting j₁ j₂ (cg dw₂ u)) =
    (vanillaSubsetMarginGrad setting pool c_pos c_neg (euclidToVanillaParams v₁) -
      vanillaSubsetMarginGrad setting pool c_pos c_neg (euclidToVanillaParams v₂)) +
    (setting.data.n_samples : ℝ)⁻¹ • ∑ u,
      (pairHalfDiffLift setting j₁ j₂ (cg dw₁ u) - pairHalfDiffLift setting j₁ j₂ (cg dw₂ u)) by
    rw [Finset.sum_sub_distrib, smul_sub]; abel]
  exact (norm_add_le _ _).trans ((add_le_add hself hcoarse).trans_eq (by unfold derivedStageMarginGradLip; ring))

end
end
end Paper.CoherentFitting
