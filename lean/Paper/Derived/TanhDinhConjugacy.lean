module

public import Paper.Derived.BackpropLipschitz
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic

/-!
# Paper.Derived.TanhDinhConjugacy — Lifting Dinh Scaling Conjugacy & Converses to `tanh`

Self-contained Layer-2 formalization (`0 sorry`, `0 admit`): `tanhScaled` Lipschitz/cubic bounds (`Lem 1.3a`),
`oddSignGauge` equivariance (`Prop 1.1`), `dinhScaleParams` layerwise-LR pullback (`Thm 1.2`),
2-layer `c`-uniform Grönwall bound (`Thm 1.3`), and input-heavy `sech²` saturation converse (`Thm 1.5`).
-/

namespace Paper.CoherentFitting
open Matrix Paper.Vanilla
open scoped BigOperators
@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Scaled Odd Activation `tanhScaled` & Singularity-Free Bounds (`Lemma 1.3a`) -/
def tanhScaled (c z : ℝ) : ℝ := if c = 0 then z else c⁻¹ * Real.tanh (c * z)
def tanhScaledDeriv (c z : ℝ) : ℝ := 1 - (Real.tanh (c * z)) ^ 2
private lemma hasDerivAt_real_tanh (w : ℝ) : HasDerivAt Real.tanh (1 - (Real.tanh w) ^ 2) w := vanillaActivation_deriv_spec.1 w
lemma tanhScaled_neg (c z : ℝ) : tanhScaled c (-z) = -tanhScaled c z := by unfold tanhScaled; split_ifs <;> [rfl; (rw [mul_neg, Real.tanh_neg]; ring)]
lemma tanhScaled_hasDerivAt (c z : ℝ) : HasDerivAt (tanhScaled c) (tanhScaledDeriv c z) z := by
  unfold tanhScaled tanhScaledDeriv; by_cases hc : c = 0
  · subst hc; simpa [Real.tanh_zero] using hasDerivAt_id' z
  · have hfun : (fun t => if c = 0 then t else c⁻¹ * Real.tanh (c * t)) = fun t => c⁻¹ * Real.tanh (c * t) := funext fun t => ite_eq_right_iff.mpr fun h => absurd h hc
    rw [hfun]; exact (((hasDerivAt_real_tanh (c * z)).comp z (((hasDerivAt_id' z).const_mul c).congr_deriv (mul_one c))).const_mul c⁻¹).congr_deriv (by field_simp [hc])
lemma tanhScaled_deriv_eq (c z : ℝ) : deriv (tanhScaled c) z = tanhScaledDeriv c z := (tanhScaled_hasDerivAt c z).deriv

lemma tanhScaledDeriv_pos_and_le_one (c z : ℝ) : 0 < tanhScaledDeriv c z ∧ tanhScaledDeriv c z ≤ 1 := by
  unfold tanhScaledDeriv; have hsech : 1 - (Real.tanh (c * z)) ^ 2 = 1 / (Real.cosh (c * z)) ^ 2 := by
    have hc : Real.cosh (c * z) ≠ 0 := (Real.cosh_pos _).ne'; rw [Real.tanh_eq_sinh_div_cosh, div_pow, one_sub_div (pow_ne_zero 2 hc)]; congr 1; linarith [Real.cosh_sq_sub_sinh_sq (c * z)]
  exact ⟨by rw [hsech]; exact div_pos one_pos (sq_pos_of_pos (Real.cosh_pos _)), by linarith [sq_nonneg (Real.tanh (c * z))]⟩

private lemma abs_tanh_le_one (z : ℝ) : |Real.tanh z| ≤ 1 := by
  have hpos := (tanhScaledDeriv_pos_and_le_one 1 z).1; unfold tanhScaledDeriv at hpos; rw [one_mul] at hpos; exact le_of_sq_le_sq (by rw [sq_abs]; linarith) zero_le_one
lemma abs_tanhScaled_le (c z : ℝ) : |tanhScaled c z| ≤ |z| := by
  unfold tanhScaled; split_ifs with hc
  · exact le_rfl
  · rw [abs_mul, abs_inv]; exact (mul_le_mul_of_nonneg_left ((vanillaActivation_abs_eval_le .tanh (c * z)).trans_eq (abs_mul c z)) (inv_nonneg.mpr (abs_nonneg c))).trans_eq (by rw [← mul_assoc, inv_mul_cancel₀ (abs_ne_zero.mpr hc), one_mul])
lemma abs_tanhScaled_sub_le_lip (c z₁ z₂ : ℝ) : |tanhScaled c z₁ - tanhScaled c z₂| ≤ |z₁ - z₂| := by
  have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (fun t _ => (tanhScaled_hasDerivAt c t).hasDerivWithinAt) (fun t _ => by rw [Real.norm_eq_abs, abs_of_pos (tanhScaledDeriv_pos_and_le_one c t).1]; exact (tanhScaledDeriv_pos_and_le_one c t).2) convex_univ (Set.mem_univ z₂) (Set.mem_univ z₁)
  simp only [Real.norm_eq_abs, one_mul] at h; exact h

private lemma abs_sub_le_of_deriv_on_Ici {f f' M M' : ℝ → ℝ} (hf : ∀ t, HasDerivAt f (f' t) t) (hM : ∀ t, HasDerivAt M (M' t) t)
    (hbd : ∀ t, 0 ≤ t → |f' t| ≤ M' t) {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) : |f b - f a| ≤ M b - M a := by
  have h1 := (monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici (0 : ℝ)) (fun t _ => ((hM t).sub (hf t)).continuousAt.continuousWithinAt) (fun t _ => ((hM t).sub (hf t)).hasDerivWithinAt) (fun t ht => by linarith [(abs_le.mp (hbd t (interior_subset ht))).2])) ha (ha.trans hab) hab
  have h2 := (monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici (0 : ℝ)) (fun t _ => ((hM t).add (hf t)).continuousAt.continuousWithinAt) (fun t _ => ((hM t).add (hf t)).hasDerivWithinAt) (fun t ht => by linarith [(abs_le.mp (hbd t (interior_subset ht))).1])) ha (ha.trans hab) hab
  simp only [Pi.sub_apply, Pi.add_apply] at h1 h2; rw [abs_le]; constructor <;> linarith

theorem abs_deriv_tanhScaled_sub_le (c₁ c₂ z : ℝ) : |deriv (tanhScaled c₁) z - deriv (tanhScaled c₂) z| ≤ |c₁ ^ 2 - c₂ ^ 2| * z ^ 2 := by
  rw [tanhScaled_deriv_eq, tanhScaled_deriv_eq]
  have heven : ∀ c : ℝ, tanhScaledDeriv c z = tanhScaledDeriv |c| z := fun c => by unfold tanhScaledDeriv; rcases le_total 0 c with hc | hc <;> [rw [abs_of_nonneg hc]; (rw [abs_of_nonpos hc, neg_mul, Real.tanh_neg]; ring)]
  have hband : ∀ {a b : ℝ}, 0 ≤ a → a ≤ b → |tanhScaledDeriv b z - tanhScaledDeriv a z| ≤ (b ^ 2 - a ^ 2) * z ^ 2 := fun {a b} ha hab => by
    have hψd : ∀ c : ℝ, HasDerivAt (fun t => tanhScaledDeriv t z) (-2 * z * Real.tanh (c * z) * (1 - (Real.tanh (c * z)) ^ 2)) c := fun c => by
      unfold tanhScaledDeriv
      have hfn : (fun t : ℝ => Real.tanh (t * z)) = fun t : ℝ => Real.tanh (z * t) := funext fun t => by rw [mul_comm]
      have h1 : HasDerivAt (fun t : ℝ => Real.tanh (t * z)) ((1 - (Real.tanh (c * z)) ^ 2) * z) c := by
        rw [hfn, mul_comm c z]; exact (((hasDerivAt_real_tanh (z * c)).comp c (((hasDerivAt_id' c).const_mul z).congr_deriv (mul_one z)))).congr_deriv (by ring)
      exact ((h1.pow 2).const_sub 1).congr_deriv (by ring)
    have hbd : ∀ c, 0 ≤ c → |-2 * z * Real.tanh (c * z) * (1 - (Real.tanh (c * z)) ^ 2)| ≤ 2 * c * z ^ 2 := fun c hc => by
      rw [abs_mul, abs_mul, abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      have ht : |Real.tanh (c * z)| ≤ c * |z| := (vanillaActivation_abs_eval_le .tanh (c * z)).trans_eq (by rw [abs_mul, abs_of_nonneg hc])
      have hs1 : |1 - (Real.tanh (c * z)) ^ 2| ≤ 1 := by have hs := tanhScaledDeriv_pos_and_le_one c z; dsimp [tanhScaledDeriv] at hs; rw [abs_of_pos hs.1]; exact hs.2
      calc _ ≤ 2 * |z| * (c * |z|) * 1 := by gcongr
        _ = 2 * c * z ^ 2 := by rw [mul_one, show 2 * |z| * (c * |z|) = 2 * c * |z| ^ 2 by ring, sq_abs]
    simpa [sub_mul] using abs_sub_le_of_deriv_on_Ici hψd (fun c => ((hasDerivAt_pow 2 c).mul_const (z ^ 2)).congr_deriv (by ring)) hbd ha hab
  rw [heven c₁, heven c₂]; rcases le_total |c₁| |c₂| with hle | hle
  · have h := hband (abs_nonneg c₁) hle; rw [abs_sub_comm, sq_abs, sq_abs] at h; have hsq : c₁ ^ 2 ≤ c₂ ^ 2 := by rw [← sq_abs c₁, ← sq_abs c₂]; exact pow_le_pow_left₀ (abs_nonneg _) hle 2
    rw [abs_of_nonpos (sub_nonpos.mpr hsq), neg_sub]; exact h
  · have h := hband (abs_nonneg c₂) hle; rw [sq_abs, sq_abs] at h; have hsq : c₂ ^ 2 ≤ c₁ ^ 2 := by rw [← sq_abs c₁, ← sq_abs c₂]; exact pow_le_pow_left₀ (abs_nonneg _) hle 2
    rw [abs_of_nonneg (sub_nonneg.mpr hsq)]; exact h

theorem abs_tanhScaled_sub_le (c₁ c₂ z : ℝ) : |tanhScaled c₁ z - tanhScaled c₂ z| ≤ (|c₁ ^ 2 - c₂ ^ 2| / 3) * |z| ^ 3 := by
  let Δ := |c₁ ^ 2 - c₂ ^ 2|; let φ : ℝ → ℝ := fun s => tanhScaled c₁ s - tanhScaled c₂ s; have hφ0 : φ 0 = 0 := by simp [φ, tanhScaled, Real.tanh_zero]
  have hnn : ∀ s : ℝ, 0 ≤ s → |φ s| ≤ (Δ / 3) * s ^ 3 := fun s hs => by
    have hM : ∀ x : ℝ, HasDerivAt (fun t : ℝ => (Δ / 3) * t ^ 3) (Δ * x ^ 2) x := fun x => ((hasDerivAt_pow 3 x).const_mul (Δ / 3)).congr_deriv (by ring)
    have hbd : ∀ t : ℝ, 0 ≤ t → |tanhScaledDeriv c₁ t - tanhScaledDeriv c₂ t| ≤ Δ * t ^ 2 := fun t _ => by rw [← tanhScaled_deriv_eq, ← tanhScaled_deriv_eq]; exact abs_deriv_tanhScaled_sub_le c₁ c₂ t
    simpa [φ, hφ0] using abs_sub_le_of_deriv_on_Ici (fun t => (tanhScaled_hasDerivAt c₁ t).sub (tanhScaled_hasDerivAt c₂ t)) hM hbd le_rfl hs
  rcases le_total 0 z with hz | hz
  · rw [abs_of_nonneg hz]; exact hnn z hz
  · rw [abs_of_nonpos hz]; have h := hnn (-z) (neg_nonneg.mpr hz); dsimp [φ] at h; rwa [tanhScaled_neg, tanhScaled_neg, show -tanhScaled c₁ z - -tanhScaled c₂ z = -(tanhScaled c₁ z - tanhScaled c₂ z) by ring, abs_neg] at h

theorem abs_deriv_tanhScaled_sub_arg_le (c z₁ z₂ M : ℝ) (hz₁ : |z₁| ≤ M) (hz₂ : |z₂| ≤ M) :
    |deriv (tanhScaled c) z₁ - deriv (tanhScaled c) z₂| ≤ min (2 * |c|) (2 * c ^ 2 * M) * |z₁ - z₂| := by
  have _ : 0 ≤ M := (abs_nonneg z₁).trans hz₁; rw [tanhScaled_deriv_eq, tanhScaled_deriv_eq]; let g' : ℝ → ℝ := fun z => -2 * c * Real.tanh (c * z) * (1 - (Real.tanh (c * z)) ^ 2)
  have hgd : ∀ z ∈ Set.Icc (-M) M, HasDerivWithinAt (tanhScaledDeriv c) (g' z) (Set.Icc (-M) M) z := fun z _ => by
    unfold tanhScaledDeriv; have h1 : HasDerivAt (fun t : ℝ => Real.tanh (c * t)) ((1 - (Real.tanh (c * z)) ^ 2) * c) z := (hasDerivAt_real_tanh (c * z)).comp z (((hasDerivAt_id' z).const_mul c).congr_deriv (mul_one c))
    exact (((h1.pow 2).const_sub 1).congr_deriv (by dsimp [g']; ring)).hasDerivWithinAt
  have hbd : ∀ z ∈ Set.Icc (-M) M, ‖g' z‖ ≤ min (2 * |c|) (2 * c ^ 2 * M) := fun z hz => by
    have hs1 : |1 - (Real.tanh (c * z)) ^ 2| ≤ 1 := by have hs := tanhScaledDeriv_pos_and_le_one c z; dsimp [tanhScaledDeriv] at hs; rw [abs_of_pos hs.1]; exact hs.2
    rw [Real.norm_eq_abs]; dsimp [g']; rw [abs_mul, abs_mul, abs_mul, abs_neg, abs_of_pos (by norm_num : (0 : ℝ) < 2), le_min_iff]; constructor
    · have ht : |Real.tanh (c * z)| ≤ 1 := abs_tanh_le_one (c * z); calc 2 * |c| * |Real.tanh (c * z)| * |1 - (Real.tanh (c * z)) ^ 2| ≤ 2 * |c| * 1 * 1 := by gcongr
        _ = 2 * |c| := by ring
    · have ht : |Real.tanh (c * z)| ≤ |c| * M := (vanillaActivation_abs_eval_le .tanh (c * z)).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (abs_le.mpr hz) (abs_nonneg c))
      calc 2 * |c| * |Real.tanh (c * z)| * |1 - (Real.tanh (c * z)) ^ 2| ≤ 2 * |c| * (|c| * M) * 1 := by gcongr
        _ = 2 * c ^ 2 * M := by rw [mul_one, show 2 * |c| * (|c| * M) = 2 * |c| ^ 2 * M by ring, sq_abs]
  simpa [Real.norm_eq_abs] using Convex.norm_image_sub_le_of_norm_hasDerivWithin_le hgd hbd (convex_Icc (-M) M) (abs_le.mp hz₂) (abs_le.mp hz₁)

/-! ## Section 2: Arbitrary-Depth `.tanh` Odd-Sign Gauge Equivariance (`Proposition 1.1`) -/

def oddSignGauge (cfg : VanillaModelConfig) (ε : ∀ k : Fin (cfg.depth + 2), Fin (cfg.widths k) → ℝ) (θ : VanillaParams cfg) : VanillaParams cfg :=
  fun i => { W := fun r c => ε i.succ r * ε i.castSucc c * (θ i).W r c, b := fun r => ε i.succ r * (θ i).b r }

private lemma tanh_sign_mul {s z : ℝ} (hs : s ^ 2 = 1) : Real.tanh (s * z) = s * Real.tanh z := by
  rcases mul_eq_zero.mp (by linarith : (s - 1) * (s + 1) = 0) with h | h <;> [rw [sub_eq_zero.mp h, one_mul, one_mul]; rw [eq_neg_of_add_eq_zero_left h, neg_one_mul, neg_one_mul, Real.tanh_neg]]

private lemma oddSignGauge_activations (cfg : VanillaModelConfig) (hact : cfg.activation = .tanh)
    (ε : ∀ k : Fin (cfg.depth + 2), Fin (cfg.widths k) → ℝ) (hε0 : ∀ r, ε 0 r = 1) (hε_sq : ∀ k r, (ε k r) ^ 2 = 1) (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) :
    (∀ t r, vanillaActivations cfg (oddSignGauge cfg ε θ) x t r = ε t r * vanillaActivations cfg θ x t r) ∧
    (∀ i r, vanillaPreactivations cfg (oddSignGauge cfg ε θ) x i r = ε i.succ r * vanillaPreactivations cfg θ x i r) := by
  have hpre : ∀ (i : Fin (cfg.depth + 1)) (ih : ∀ c, vanillaActivations cfg (oddSignGauge cfg ε θ) x i.castSucc c = ε i.castSucc c * vanillaActivations cfg θ x i.castSucc c) r,
      vanillaPreactivations cfg (oddSignGauge cfg ε θ) x i r = ε i.succ r * vanillaPreactivations cfg θ x i r := fun i ih r => by
    change (∑ c, (ε i.succ r * ε i.castSucc c * (θ i).W r c) * vanillaActivations cfg (oddSignGauge cfg ε θ) x i.castSucc c) + biasFactor cfg * (ε i.succ r * (θ i).b r) = ε i.succ r * ((∑ c, (θ i).W r c * vanillaActivations cfg θ x i.castSucc c) + biasFactor cfg * (θ i).b r); rw [mul_add, Finset.mul_sum]; congr 1
    · exact Finset.sum_congr rfl fun c _ => by rw [ih c]; calc _ = ε i.succ r * (ε i.castSucc c) ^ 2 * ((θ i).W r c * vanillaActivations cfg θ x i.castSucc c) := by ring
        _ = _ := by rw [hε_sq, mul_one]
    · ring
  have hact_f : ∀ t r, vanillaActivations cfg (oddSignGauge cfg ε θ) x t r = ε t r * vanillaActivations cfg θ x t r := fun t => by
    induction t using Fin.induction with
    | zero => intro r; unfold vanillaActivations; simp [Fin.induction_zero, hε0 r]
    | succ i ih => intro r; rw [vanillaActivations_succ_eq, vanillaActivations_succ_eq, hpre i ih r]; split_ifs <;> [rw [hact]; rfl]; exact tanh_sign_mul (hε_sq i.succ r)
  exact ⟨hact_f, fun i r => hpre i (fun c => hact_f i.castSucc c) r⟩

theorem oddSignGauge_vanillaLogits_and_traj_equivariant (setting : VanillaSetting) (hact : setting.model.activation = .tanh)
    (ε : ∀ k : Fin (setting.model.depth + 2), Fin (setting.model.widths k) → ℝ) (hε0 : ∀ r, ε 0 r = 1)
    (hεL : ∀ r, ε (Fin.last (setting.model.depth + 1)) r = 1) (hε_sq : ∀ k r, (ε k r) ^ 2 = 1) (θ₀ : VanillaParams setting.model) :
    (∀ θ x, vanillaLogits setting.model (oddSignGauge setting.model ε θ) x = vanillaLogits setting.model θ x) ∧
    (∀ B θ, vanillaMiniBatchCEGrad setting B (oddSignGauge setting.model ε θ) = oddSignGauge setting.model ε (vanillaMiniBatchCEGrad setting B θ)) ∧
    (∀ t, vanillaCESGDTraj setting (oddSignGauge setting.model ε θ₀) t = oddSignGauge setting.model ε (vanillaCESGDTraj setting θ₀ t)) := by
  have hlog : ∀ θ x, vanillaLogits setting.model (oddSignGauge setting.model ε θ) x = vanillaLogits setting.model θ x := fun θ x => by
    funext r; unfold vanillaLogits; rw [(oddSignGauge_activations setting.model hact ε hε0 hε_sq θ x).1 _ r, hεL r, one_mul]
  have hgrad : ∀ B θ, vanillaMiniBatchCEGrad setting B (oddSignGauge setting.model ε θ) = oddSignGauge setting.model ε (vanillaMiniBatchCEGrad setting B θ) := fun B θ => by
    have hsens : ∀ x δ_out i r, vanillaBackpropSensitivities setting.model (oddSignGauge setting.model ε θ) x δ_out i r = ε i.succ r * vanillaBackpropSensitivities setting.model θ x δ_out i r := fun x δ_out i => by
      induction i using Fin.reverseInduction with
      | last => intro r; unfold vanillaBackpropSensitivities; rw [Fin.reverseInduction_last, Fin.reverseInduction_last]; change δ_out r = ε (Fin.last (setting.model.depth + 1)) r * δ_out r; rw [hεL r, one_mul]
      | cast i ih =>
        intro r; unfold vanillaBackpropSensitivities; rw [Fin.reverseInduction_castSucc, Fin.reverseInduction_castSucc]
        change setting.model.activation.deriv (vanillaPreactivations setting.model (oddSignGauge setting.model ε θ) x i.castSucc r) * (((oddSignGauge setting.model ε θ i.succ).Wᵀ *ᵥ vanillaBackpropSensitivities setting.model (oddSignGauge setting.model ε θ) x δ_out i.succ) r) = ε i.castSucc.succ r * (setting.model.activation.deriv (vanillaPreactivations setting.model θ x i.castSucc r) * (((θ i.succ).Wᵀ *ᵥ vanillaBackpropSensitivities setting.model θ x δ_out i.succ) r))
        rw [(oddSignGauge_activations setting.model hact ε hε0 hε_sq θ x).2 i.castSucc r, hact]
        have hd : VanillaActivation.tanh.deriv (ε i.castSucc.succ r * vanillaPreactivations setting.model θ x i.castSucc r) = VanillaActivation.tanh.deriv (vanillaPreactivations setting.model θ x i.castSucc r) := by
          dsimp [VanillaActivation.deriv]; rw [tanh_sign_mul (hε_sq i.castSucc.succ r), mul_pow, hε_sq, one_mul]
        have hm : (((oddSignGauge setting.model ε θ i.succ).Wᵀ *ᵥ vanillaBackpropSensitivities setting.model (oddSignGauge setting.model ε θ) x δ_out i.succ) r) = ε i.castSucc.succ r * (((θ i.succ).Wᵀ *ᵥ vanillaBackpropSensitivities setting.model θ x δ_out i.succ) r) := by
          change ∑ k, (ε i.succ.succ k * ε i.succ.castSucc r * (θ i.succ).W k r) * vanillaBackpropSensitivities setting.model (oddSignGauge setting.model ε θ) x δ_out i.succ k = ε i.castSucc.succ r * ∑ k, (θ i.succ).W k r * vanillaBackpropSensitivities setting.model θ x δ_out i.succ k
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ => ?_; rw [ih k]; have hcs : ε i.succ.castSucc r = ε i.castSucc.succ r := rfl
          calc _ = ε i.castSucc.succ r * (ε i.succ.succ k) ^ 2 * ((θ i.succ).W k r * vanillaBackpropSensitivities setting.model θ x δ_out i.succ k) := by rw [hcs]; ring
            _ = _ := by rw [hε_sq, mul_one]
        rw [hd, hm]; ring
    funext i; refine congrArg₂ VanillaLayer.mk ?_ ?_
    · ext r col; change (setting.opt.batchSize : ℝ)⁻¹ * ∑ m, vanillaBackpropSensitivities setting.model (oddSignGauge setting.model ε θ) (setting.data.X (B m)) (vanillaCELogitGrad (vanillaLogits setting.model (oddSignGauge setting.model ε θ) (setting.data.X (B m))) (setting.data.Y (B m))) i r * vanillaActivations setting.model (oddSignGauge setting.model ε θ) (setting.data.X (B m)) i.castSucc col = ε i.succ r * ε i.castSucc col * ((setting.opt.batchSize : ℝ)⁻¹ * ∑ m, vanillaBackpropSensitivities setting.model θ (setting.data.X (B m)) (vanillaCELogitGrad (vanillaLogits setting.model θ (setting.data.X (B m))) (setting.data.Y (B m))) i r * vanillaActivations setting.model θ (setting.data.X (B m)) i.castSucc col); rw [mul_left_comm (ε i.succ r * ε i.castSucc col) (setting.opt.batchSize : ℝ)⁻¹]; congr 1; rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun m _ => ?_; rw [hlog θ (setting.data.X (B m)), hsens (setting.data.X (B m)) _ i r, (oddSignGauge_activations setting.model hact ε hε0 hε_sq θ (setting.data.X (B m))).1 i.castSucc col]; ring
    · ext r; change (setting.opt.batchSize : ℝ)⁻¹ * ∑ m, biasFactor setting.model * vanillaBackpropSensitivities setting.model (oddSignGauge setting.model ε θ) (setting.data.X (B m)) (vanillaCELogitGrad (vanillaLogits setting.model (oddSignGauge setting.model ε θ) (setting.data.X (B m))) (setting.data.Y (B m))) i r = ε i.succ r * ((setting.opt.batchSize : ℝ)⁻¹ * ∑ m, biasFactor setting.model * vanillaBackpropSensitivities setting.model θ (setting.data.X (B m)) (vanillaCELogitGrad (vanillaLogits setting.model θ (setting.data.X (B m))) (setting.data.Y (B m))) i r); rw [mul_left_comm (ε i.succ r) (setting.opt.batchSize : ℝ)⁻¹]; congr 1; rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun m _ => ?_; rw [hlog θ (setting.data.X (B m)), hsens (setting.data.X (B m)) _ i r]; ring
  refine ⟨hlog, hgrad, fun t => ?_⟩; induction t with | zero => rfl | succ t ih =>
    dsimp [vanillaCESGDTraj, vanillaCESGDStep]; rw [ih, hgrad]; funext i; refine congrArg₂ VanillaLayer.mk ?_ ?_
    · ext r col; change ε i.succ r * ε i.castSucc col * (vanillaCESGDTraj setting θ₀ t i).W r col - setting.opt.η * (ε i.succ r * ε i.castSucc col * (vanillaMiniBatchCEGrad setting (setting.opt.batches t) (vanillaCESGDTraj setting θ₀ t) i).W r col) = ε i.succ r * ε i.castSucc col * ((vanillaCESGDTraj setting θ₀ t i).W r col - setting.opt.η * (vanillaMiniBatchCEGrad setting (setting.opt.batches t) (vanillaCESGDTraj setting θ₀ t) i).W r col); ring
    · ext r; change ε i.succ r * (vanillaCESGDTraj setting θ₀ t i).b r - setting.opt.η * (ε i.succ r * (vanillaMiniBatchCEGrad setting (setting.opt.batches t) (vanillaCESGDTraj setting θ₀ t) i).b r) = ε i.succ r * ((vanillaCESGDTraj setting θ₀ t i).b r - setting.opt.η * (vanillaMiniBatchCEGrad setting (setting.opt.batches t) (vanillaCESGDTraj setting θ₀ t) i).b r); ring

/-! ## Section 3: Exact Arbitrary-Depth `tanh` Dinh Pullback Identity (`Theorem 1.2`) -/

def customActivations (cfg : VanillaModelConfig) (σ : Fin (cfg.depth + 1) → ℝ → ℝ) (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) : (t : Fin (cfg.depth + 2)) → Fin (cfg.widths t) → ℝ :=
  Fin.induction x fun i a => let aff := fun r => ((θ i).W r ⬝ᵥ a) + biasFactor cfg * (θ i).b r; if i.val < cfg.depth then fun r => σ i (aff r) else aff
def customPreactivations (cfg : VanillaModelConfig) (σ : Fin (cfg.depth + 1) → ℝ → ℝ) (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) (i : Fin (cfg.depth + 1)) : Fin (cfg.widths i.succ) → ℝ :=
  fun r => ((θ i).W r ⬝ᵥ customActivations cfg σ θ x i.castSucc) + biasFactor cfg * (θ i).b r
def customLogits (cfg : VanillaModelConfig) (σ : Fin (cfg.depth + 1) → ℝ → ℝ) (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ := customActivations cfg σ θ x (Fin.last (cfg.depth + 1))
def customBackpropSensitivities (cfg : VanillaModelConfig) (σ σ' : Fin (cfg.depth + 1) → ℝ → ℝ) (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ) : (i : Fin (cfg.depth + 1)) → Fin (cfg.widths i.succ) → ℝ :=
  Fin.reverseInduction δ_out fun i δ_next r => σ' i.castSucc (customPreactivations cfg σ θ x i.castSucc r) * (((θ i.succ).Wᵀ *ᵥ δ_next) r)
def customSampleCEGrad (setting : VanillaSetting) (σ σ' : Fin (setting.model.depth + 1) → ℝ → ℝ) (idx : Fin setting.data.n_samples) (θ : VanillaParams setting.model) : VanillaParams setting.model :=
  let δ := customBackpropSensitivities setting.model σ σ' θ (setting.data.X idx) (vanillaCELogitGrad (customLogits setting.model σ θ (setting.data.X idx)) (setting.data.Y idx)); let h := customActivations setting.model σ θ (setting.data.X idx)
  fun i => { W := fun r col => δ i r * h i.castSucc col, b := fun r => biasFactor setting.model * δ i r }
def customMiniBatchCEGrad (setting : VanillaSetting) (σ σ' : Fin (setting.model.depth + 1) → ℝ → ℝ) (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) (θ : VanillaParams setting.model) : VanillaParams setting.model :=
  fun i => { W := fun r col => (setting.opt.batchSize : ℝ)⁻¹ * ∑ m, (customSampleCEGrad setting σ σ' (B m) θ i).W r col, b := fun r => (setting.opt.batchSize : ℝ)⁻¹ * ∑ m, (customSampleCEGrad setting σ σ' (B m) θ i).b r }
def customCESGDTraj (setting : VanillaSetting) (σ σ' : Fin (setting.model.depth + 1) → ℝ → ℝ) (θ₀ : VanillaParams setting.model) : ℕ → VanillaParams setting.model
  | 0 => θ₀ | t + 1 => let ϑ := customCESGDTraj setting σ σ' θ₀ t; let g := customMiniBatchCEGrad setting σ σ' (setting.opt.batches t) ϑ; fun i => { W := (ϑ i).W - setting.opt.η • (g i).W, b := (ϑ i).b - setting.opt.η • (g i).b }
lemma customActivations_succ_eq (cfg : VanillaModelConfig) (σ : Fin (cfg.depth + 1) → ℝ → ℝ) (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ)) :
    customActivations cfg σ θ x i.succ r = if i.val < cfg.depth then σ i (customPreactivations cfg σ θ x i r) else customPreactivations cfg σ θ x i r := by unfold customActivations; rw [Fin.induction_succ]; split_ifs <;> rfl
def dinhScaleParams (cfg : VanillaModelConfig) (c : Fin (cfg.depth + 2) → ℝ) (θ : VanillaParams cfg) : VanillaParams cfg := fun i => { W := fun r col => (c i.succ / c i.castSucc) * (θ i).W r col, b := fun r => c i.succ * (θ i).b r }
def tanhLayerwiseCESGDTraj (setting : VanillaSetting) (c : Fin (setting.model.depth + 2) → ℝ) (θ₀ : VanillaParams setting.model) : ℕ → VanillaParams setting.model
  | 0 => θ₀ | t + 1 => let ϑ := tanhLayerwiseCESGDTraj setting c θ₀ t; let g := vanillaMiniBatchCEGrad setting (setting.opt.batches t) ϑ; fun i => { W := (ϑ i).W - ((c i.succ / c i.castSucc) ^ 2 * setting.opt.η) • (g i).W, b := (ϑ i).b - ((c i.succ) ^ 2 * setting.opt.η) • (g i).b }

private lemma dinhScaleParams_tanh_fwd_bwd (cfg : VanillaModelConfig) (hact : cfg.activation = .tanh)
    (c : Fin (cfg.depth + 2) → ℝ) (hc_ne : ∀ k, c k ≠ 0) (hc0 : c 0 = 1) (hcL : c (Fin.last (cfg.depth + 1)) = 1) (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) :
    (∀ t r, vanillaActivations cfg (dinhScaleParams cfg c θ) x t r = c t * customActivations cfg (fun i => tanhScaled (c i.succ)) θ x t r) ∧
    (vanillaLogits cfg (dinhScaleParams cfg c θ) x = customLogits cfg (fun i => tanhScaled (c i.succ)) θ x) ∧
    (∀ δ_out i r, vanillaBackpropSensitivities cfg (dinhScaleParams cfg c θ) x δ_out i r =
      (c i.succ)⁻¹ * customBackpropSensitivities cfg (fun i => tanhScaled (c i.succ)) (fun i => tanhScaledDeriv (c i.succ)) θ x δ_out i r) := by
  let σ := fun i : Fin (cfg.depth + 1) => tanhScaled (c i.succ); let σ' := fun i : Fin (cfg.depth + 1) => tanhScaledDeriv (c i.succ)
  have hpre : ∀ (i : Fin (cfg.depth + 1)) (ih : ∀ col, vanillaActivations cfg (dinhScaleParams cfg c θ) x i.castSucc col = c i.castSucc * customActivations cfg σ θ x i.castSucc col) r,
      vanillaPreactivations cfg (dinhScaleParams cfg c θ) x i r = c i.succ * customPreactivations cfg σ θ x i r := fun i ih r => by
    dsimp [vanillaPreactivations, customPreactivations, dotProduct, dinhScaleParams]; rw [mul_add, Finset.mul_sum]; congr 1
    · refine Finset.sum_congr rfl fun col _ => ?_; rw [ih col]; field_simp [hc_ne i.castSucc]
    · ring
  have hact_f : ∀ t r, vanillaActivations cfg (dinhScaleParams cfg c θ) x t r = c t * customActivations cfg σ θ x t r := fun t => by
    induction t using Fin.induction with
    | zero => intro r; unfold vanillaActivations customActivations; simp [Fin.induction_zero, hc0]
    | succ i ih => intro r; rw [vanillaActivations_succ_eq, customActivations_succ_eq, hpre i ih r]; split_ifs
                   · rw [hact]; change Real.tanh (c i.succ * _) = c i.succ * tanhScaled (c i.succ) _; unfold tanhScaled; rw [ite_eq_right_iff.mpr fun h => absurd h (hc_ne i.succ)]; field_simp [hc_ne i.succ]
                   · rfl
  have hlog : vanillaLogits cfg (dinhScaleParams cfg c θ) x = customLogits cfg σ θ x := by funext r; unfold vanillaLogits customLogits; rw [hact_f _ r, hcL, one_mul]
  refine ⟨hact_f, hlog, fun δ_out i => ?_⟩; induction i using Fin.reverseInduction with
  | last => intro r; unfold vanillaBackpropSensitivities customBackpropSensitivities; rw [Fin.reverseInduction_last, Fin.reverseInduction_last]; change δ_out r = (c (Fin.last (cfg.depth + 1)))⁻¹ * δ_out r; rw [hcL, inv_one, one_mul]
  | cast i ih =>
    intro r; unfold vanillaBackpropSensitivities customBackpropSensitivities; rw [Fin.reverseInduction_castSucc, Fin.reverseInduction_castSucc]
    change cfg.activation.deriv (vanillaPreactivations cfg (dinhScaleParams cfg c θ) x i.castSucc r) * (((dinhScaleParams cfg c θ i.succ).Wᵀ *ᵥ vanillaBackpropSensitivities cfg (dinhScaleParams cfg c θ) x δ_out i.succ) r) = (c i.castSucc.succ)⁻¹ * (σ' i.castSucc (customPreactivations cfg σ θ x i.castSucc r) * (((θ i.succ).Wᵀ *ᵥ customBackpropSensitivities cfg σ σ' θ x δ_out i.succ) r)); rw [hpre i.castSucc (fun col => hact_f _ col) r, hact]
    have hmv : (((dinhScaleParams cfg c θ i.succ).Wᵀ *ᵥ vanillaBackpropSensitivities cfg (dinhScaleParams cfg c θ) x δ_out i.succ) r) = (c i.castSucc.succ)⁻¹ * (((θ i.succ).Wᵀ *ᵥ customBackpropSensitivities cfg σ σ' θ x δ_out i.succ) r) := by
      change ∑ k, (c i.succ.succ / c i.succ.castSucc * (θ i.succ).W k r) * vanillaBackpropSensitivities cfg (dinhScaleParams cfg c θ) x δ_out i.succ k = (c i.castSucc.succ)⁻¹ * ∑ k, (θ i.succ).W k r * customBackpropSensitivities cfg σ σ' θ x δ_out i.succ k
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ => ?_; rw [ih k]; have heq : c i.succ.castSucc = c i.castSucc.succ := rfl; rw [heq]; field_simp [hc_ne i.succ.succ, hc_ne i.castSucc.succ]; rfl
    rw [hmv]; change tanhScaledDeriv (c i.castSucc.succ) _ * _ = (c i.castSucc.succ)⁻¹ * (tanhScaledDeriv (c i.castSucc.succ) _ * _); ring

/-- **Exact Arbitrary-Depth `tanh` Dinh Layerwise-LR Pullback Conjugacy (`Theorem 1.2`)**. -/
theorem dinhScaleParams_tanh_layerwise_conj (setting : VanillaSetting) (hact : setting.model.activation = .tanh)
    (c : Fin (setting.model.depth + 2) → ℝ) (hc_ne : ∀ k, c k ≠ 0) (hc0 : c 0 = 1) (hcL : c (Fin.last (setting.model.depth + 1)) = 1) (θ₀ : VanillaParams setting.model) (t : ℕ) :
    let σ := fun i : Fin (setting.model.depth + 1) => tanhScaled (c i.succ); let σ' := fun i : Fin (setting.model.depth + 1) => tanhScaledDeriv (c i.succ)
    tanhLayerwiseCESGDTraj setting c (dinhScaleParams setting.model c θ₀) t = dinhScaleParams setting.model c (customCESGDTraj setting σ σ' θ₀ t) ∧
    (∀ x, vanillaLogits setting.model (tanhLayerwiseCESGDTraj setting c (dinhScaleParams setting.model c θ₀) t) x = customLogits setting.model σ (customCESGDTraj setting σ σ' θ₀ t) x) := by
  intro σ σ'
  have htraj : ∀ n : ℕ, tanhLayerwiseCESGDTraj setting c (dinhScaleParams setting.model c θ₀) n = dinhScaleParams setting.model c (customCESGDTraj setting σ σ' θ₀ n) := fun n => by
    induction n with | zero => rfl | succ k ih =>
      dsimp [tanhLayerwiseCESGDTraj, customCESGDTraj]; rw [ih]; funext i; set ϑ := customCESGDTraj setting σ σ' θ₀ k
      have hfwd := fun m => dinhScaleParams_tanh_fwd_bwd setting.model hact c hc_ne hc0 hcL ϑ (setting.data.X (setting.opt.batches k m)); dsimp [dinhScaleParams]; congr 1
      · ext r col; change (c i.succ / c i.castSucc) * _ - ((c i.succ / c i.castSucc) ^ 2 * setting.opt.η) * ((setting.opt.batchSize : ℝ)⁻¹ * ∑ m, _) = (c i.succ / c i.castSucc) * (_ - setting.opt.η * _)
        have hgW : ∀ m, (vanillaSampleCEGrad setting (setting.opt.batches k m) (dinhScaleParams setting.model c ϑ) i).W r col = (c i.castSucc / c i.succ) * (customSampleCEGrad setting σ σ' (setting.opt.batches k m) ϑ i).W r col := fun m => by
          obtain ⟨ha, hl, hs⟩ := hfwd m; dsimp [vanillaSampleCEGrad, customSampleCEGrad, vanillaBackpropGrad]; rw [hl, hs _ i r, ha i.castSucc col]; field_simp [hc_ne i.succ, hc_ne i.castSucc]; ring
        simp_rw [hgW, ← Finset.mul_sum]; dsimp [customMiniBatchCEGrad]; field_simp [hc_ne i.succ, hc_ne i.castSucc]
      · ext r; change c i.succ * _ - ((c i.succ) ^ 2 * setting.opt.η) * ((setting.opt.batchSize : ℝ)⁻¹ * ∑ m, _) = c i.succ * (_ - setting.opt.η * _)
        have hgb : ∀ m, (vanillaSampleCEGrad setting (setting.opt.batches k m) (dinhScaleParams setting.model c ϑ) i).b r = (c i.succ)⁻¹ * (customSampleCEGrad setting σ σ' (setting.opt.batches k m) ϑ i).b r := fun m => by
          obtain ⟨_, hl, hs⟩ := hfwd m; dsimp [vanillaSampleCEGrad, customSampleCEGrad, vanillaBackpropGrad]; rw [hl, hs _ i r]; ring
        simp_rw [hgb, ← Finset.mul_sum]; dsimp [customMiniBatchCEGrad]; field_simp [hc_ne i.succ]
  refine ⟨htraj t, fun x => ?_⟩; rw [htraj t]; exact (dinhScaleParams_tanh_fwd_bwd setting.model hact c hc_ne hc0 hcL _ x).2.1

/-! ## Section 4: Readout-Heavy Wing Envelope & Discrete Grönwall (`Theorem 1.3`) -/

def augOne {n : ℕ} (x : Fin n → ℝ) : Fin (n + 1) → ℝ := Fin.cases 1 x
private lemma augOne_sq_sum {n : ℕ} (x : Fin n → ℝ) : ∑ k, augOne x k ^ 2 = (∑ k, x k ^ 2) + 1 := by rw [Fin.sum_univ_succ]; simp [augOne]; ring
private lemma augOne_sub_sq_sum {n : ℕ} (x y : Fin n → ℝ) : ∑ k, (augOne x k - augOne y k) ^ 2 = ∑ k, (x k - y k) ^ 2 := by rw [Fin.sum_univ_succ]; simp [augOne]

abbrev Tanh2LParamSpace (d m C : ℕ) := EuclideanSpace ℝ ((Fin m × Fin (d + 1)) ⊕ (Fin C × Fin (m + 1)))
def tanh2LPre {d m C : ℕ} (θ : Tanh2LParamSpace d m C) (x : Fin d → ℝ) (j : Fin m) : ℝ := ∑ k, θ (Sum.inl (j, k)) * augOne x k
def tanh2LHid {d m C : ℕ} (c : ℝ) (θ : Tanh2LParamSpace d m C) (x : Fin d → ℝ) (j : Fin m) : ℝ := tanhScaled c (tanh2LPre θ x j)
def tanh2LLogits {d m C : ℕ} (c : ℝ) (θ : Tanh2LParamSpace d m C) (x : Fin d → ℝ) (o : Fin C) : ℝ := ∑ j, θ (Sum.inr (o, j)) * augOne (tanh2LHid c θ x) j
def tanh2LSampleGrad {d m C : ℕ} (c : ℝ) (x : Fin d → ℝ) (y : Fin C) (θ : Tanh2LParamSpace d m C) : Tanh2LParamSpace d m C :=
  let δo := vanillaCELogitGrad (tanh2LLogits c θ x) y
  let δ0 : Fin m → ℝ := fun j => tanhScaledDeriv c (tanh2LPre θ x j) * ∑ o, θ (Sum.inr (o, j.succ)) * δo o
  WithLp.toLp 2 fun idx => match idx with | Sum.inl (j, k) => δ0 j * augOne x k | Sum.inr (o, j) => δo o * augOne (tanh2LHid c θ x) j
def tanh2LTraj {d m C n_s m_b : ℕ} (X : Fin n_s → Fin d → ℝ) (Y : Fin n_s → Fin C) (batches : ℕ → Fin m_b → Fin n_s) (η c : ℝ) (θ₀ : Tanh2LParamSpace d m C) : ℕ → Tanh2LParamSpace d m C
  | 0 => θ₀ | t + 1 => let ϑ := tanh2LTraj X Y batches η c θ₀ t; ϑ - η • ((m_b : ℝ)⁻¹ • ∑ k, tanh2LSampleGrad c (X (batches t k)) (Y (batches t k)) ϑ)
def tanhUniformEnvelope (R₀ R_x η : ℝ) (t : ℕ) : ℝ := let Rx_tilde := Real.sqrt (R_x ^ 2 + 1); (R₀ + Rx_tilde⁻¹) * (1 + η * Real.sqrt 2 * Rx_tilde) ^ t - Rx_tilde⁻¹
def tanhGronwallCAct (R Rx_tilde : ℝ) : ℝ := Real.sqrt ((80 / 9 : ℝ) * R ^ 6 * Rx_tilde ^ 6 + (16 / 9 : ℝ) * R ^ 10 * Rx_tilde ^ 8 + (8 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6 * (R ^ 2 * Rx_tilde ^ 2 + 1))
def tanhGronwallLGrad (R c Rx_tilde : ℝ) : ℝ :=
  let L_d := min (2 * |c|) (2 * c ^ 2 * (R * Rx_tilde))
  Real.sqrt (Rx_tilde ^ 2 * (8 * L_d ^ 2 * R ^ 2 * Rx_tilde ^ 2 + 8 + 4 * R ^ 2 * (6 * R ^ 2 * Rx_tilde ^ 2 + 2)) + 2 * (R ^ 2 * Rx_tilde ^ 2 + 1) * (6 * R ^ 2 * Rx_tilde ^ 2 + 2) + 8 * Rx_tilde ^ 2)

private lemma discrete_affine_gronwall (T : ℕ) (d : ℕ → ℝ) {R₀ a b c : ℝ} (ha : 0 ≤ a) (hb : 0 < b) (_hc : 0 ≤ c) (hd0 : d 0 ≤ R₀) (hstep : ∀ t, t < T → d (t + 1) ≤ (1 + a * b) * d t + a * c) : ∀ t, t ≤ T → d t ≤ (R₀ + c / b) * (1 + a * b) ^ t - c / b := by
  intro t; induction t with | zero => intro _; simpa using hd0 | succ t ih =>
    intro ht; have h1 := (hstep t (Nat.lt_of_succ_le ht)).trans (add_le_add (mul_le_mul_of_nonneg_left (ih (Nat.le_of_succ_le ht)) (by positivity)) le_rfl); refine h1.trans_eq ?_; have hne : b ≠ 0 := hb.ne'; field_simp [hne]; rw [pow_succ]; ring
private lemma sum_two_sq_le {ι : Type*} (s : Finset ι) (a b : ι → ℝ) {A B : ℝ} (ha : ∑ i ∈ s, a i ^ 2 ≤ A) (hb : ∑ i ∈ s, b i ^ 2 ≤ B) : ∑ i ∈ s, (a i + b i) ^ 2 ≤ 2 * A + 2 * B :=
  (Finset.sum_le_sum fun i _ => by nlinarith [sq_nonneg (a i - b i)] : ∑ i ∈ s, (a i + b i) ^ 2 ≤ ∑ i ∈ s, (2 * a i ^ 2 + 2 * b i ^ 2)).trans (by rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]; linarith)
private lemma sum_four_sq_le {ι : Type*} (s : Finset ι) (a b c d : ι → ℝ) {A B C D : ℝ} (ha : ∑ i ∈ s, a i ^ 2 ≤ A) (hb : ∑ i ∈ s, b i ^ 2 ≤ B) (hc : ∑ i ∈ s, c i ^ 2 ≤ C) (hd : ∑ i ∈ s, d i ^ 2 ≤ D) : ∑ i ∈ s, (a i + b i + c i + d i) ^ 2 ≤ 4 * A + 4 * B + 4 * C + 4 * D :=
  (Finset.sum_le_sum fun i _ => le_of_eq (by ring : (a i + b i + c i + d i) ^ 2 = ((a i + b i) + (c i + d i)) ^ 2)).trans (by linarith [sum_two_sq_le s (fun i => a i + b i) (fun i => c i + d i) (sum_two_sq_le s a b ha hb) (sum_two_sq_le s c d hc hd)])
private lemma outer_sq_le {m n : ℕ} (a : Fin m → ℝ) (b : Fin n → ℝ) {A B : ℝ} (ha : ∑ r, a r ^ 2 ≤ A) (hb : ∑ c, b c ^ 2 ≤ B) (_hB : 0 ≤ B) : ∑ r, ∑ c, (a r * b c) ^ 2 ≤ A * B :=
  (show ∑ r, ∑ c, (a r * b c) ^ 2 = (∑ r, a r ^ 2) * ∑ c, b c ^ 2 by rw [Finset.sum_mul]; refine Finset.sum_congr rfl fun r _ => ?_; rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring) ▸ mul_le_mul ha hb (Finset.sum_nonneg fun _ _ => sq_nonneg _) ((Finset.sum_nonneg fun _ _ => sq_nonneg _).trans ha)
private lemma matVecT_sq_le {m n : ℕ} (W : Fin m → Fin n → ℝ) (v : Fin m → ℝ) {CW Cv : ℝ} (hW : ∑ r, ∑ c, W r c ^ 2 ≤ CW) (hv : ∑ r, v r ^ 2 ≤ Cv) (_hCv : 0 ≤ Cv) : ∑ c, (∑ r, W r c * v r) ^ 2 ≤ CW * Cv :=
  ((Finset.sum_le_sum fun c _ => Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun r => W r c) v).trans_eq (by rw [← Finset.sum_mul, Finset.sum_comm])).trans (mul_le_mul hW hv (Finset.sum_nonneg fun _ _ => sq_nonneg _) ((Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _).trans hW))
private lemma matVec_sq_le {m n : ℕ} (W : Fin m → Fin n → ℝ) (v : Fin n → ℝ) {CW Cv : ℝ} (hW : ∑ r, ∑ c, W r c ^ 2 ≤ CW) (hv : ∑ c, v c ^ 2 ≤ Cv) (hCv : 0 ≤ Cv) : ∑ r, (∑ c, W r c * v c) ^ 2 ≤ CW * Cv := matVecT_sq_le (fun c r => W r c) v (by rw [Finset.sum_comm]; exact hW) hv hCv
private lemma batchAvg_norm_le {ι : Type*} [Fintype ι] {m_b : ℕ} (hm : 0 < m_b) (g : Fin m_b → EuclideanSpace ℝ ι) {K : ℝ} (_hK : 0 ≤ K) (hg : ∀ k, ‖g k‖ ≤ K) : ‖(m_b : ℝ)⁻¹ • ∑ k, g k‖ ≤ K := by
  have hm_pos : (0 : ℝ) < (m_b : ℝ) := Nat.cast_pos.mpr hm; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hm_pos)]
  calc _ ≤ (m_b : ℝ)⁻¹ * ∑ k, K := mul_le_mul_of_nonneg_left ((norm_sum_le _ _).trans (Finset.sum_le_sum fun k _ => hg k)) (inv_nonneg.mpr hm_pos.le)
    _ = K := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, inv_mul_cancel_left₀ hm_pos.ne']
private lemma tanh2L_norm_sq {d m C : ℕ} (θ : Tanh2LParamSpace d m C) : ‖θ‖ ^ 2 = (∑ r, ∑ k, θ (Sum.inl (r, k)) ^ 2) + ∑ o, ∑ j, θ (Sum.inr (o, j)) ^ 2 := by rw [euclidSpace_norm_sq_eq_sum, Fintype.sum_sum_type, Fintype.sum_prod_type, Fintype.sum_prod_type]
private lemma tanh2L_blocks_sq {d m C : ℕ} (θ : Tanh2LParamSpace d m C) {R : ℝ} (hθ : ‖θ‖ ≤ R) : (∑ j, ∑ k, θ (Sum.inl (j, k)) ^ 2 ≤ R ^ 2) ∧ (∑ o, ∑ j, θ (Sum.inr (o, j)) ^ 2 ≤ R ^ 2) ∧ (∑ o, ∑ j : Fin m, θ (Sum.inr (o, j.succ)) ^ 2 ≤ R ^ 2) := by
  have hs := tanh2L_norm_sq θ; have hns := pow_le_pow_left₀ (norm_nonneg _) hθ 2; have h1 : ∑ j, ∑ k, θ (Sum.inl (j, k)) ^ 2 ≤ R ^ 2 := by linarith [show 0 ≤ ∑ o, ∑ j, θ (Sum.inr (o, j)) ^ 2 by positivity]
  have h2 : ∑ o, ∑ j, θ (Sum.inr (o, j)) ^ 2 ≤ R ^ 2 := by linarith [show 0 ≤ ∑ j, ∑ k, θ (Sum.inl (j, k)) ^ 2 by positivity]
  exact ⟨h1, h2, (Finset.sum_le_sum fun o _ => by rw [Fin.sum_univ_succ]; linarith [sq_nonneg (θ (Sum.inr (o, 0)))]).trans h2⟩
private lemma vanillaCELogitGrad_sub_eq {C : ℕ} (z₁ z₂ : Fin C → ℝ) (y c : Fin C) : vanillaCELogitGrad z₁ y c - vanillaCELogitGrad z₂ y c = vanillaSoftmax z₁ c - vanillaSoftmax z₂ c := sub_sub_sub_cancel_right _ _ _

private lemma tanh2L_poly_eq (R Rx L_d Δc Δv : ℝ) :
    Rx ^ 2 * ((8 * R ^ 6 * Rx ^ 4 + (16 / 9 : ℝ) * R ^ 10 * Rx ^ 6) * Δc ^ 2 + (8 * L_d ^ 2 * R ^ 2 * Rx ^ 2 + 8 + 4 * R ^ 2 * (6 * R ^ 2 * Rx ^ 2 + 2)) * Δv ^ 2) +
      (2 * (R ^ 2 * Rx ^ 2 + 1) * ((4 / 9 : ℝ) * R ^ 8 * Rx ^ 6 * Δc ^ 2 + (6 * R ^ 2 * Rx ^ 2 + 2) * Δv ^ 2) + 4 * ((2 / 9 : ℝ) * R ^ 6 * Rx ^ 6 * Δc ^ 2 + 2 * Rx ^ 2 * Δv ^ 2)) =
    (Rx ^ 2 * (8 * L_d ^ 2 * R ^ 2 * Rx ^ 2 + 8 + 4 * R ^ 2 * (6 * R ^ 2 * Rx ^ 2 + 2)) + 2 * (R ^ 2 * Rx ^ 2 + 1) * (6 * R ^ 2 * Rx ^ 2 + 2) + 8 * Rx ^ 2) * Δv ^ 2 +
      ((80 / 9 : ℝ) * R ^ 6 * Rx ^ 6 + (16 / 9 : ℝ) * R ^ 10 * Rx ^ 8 + (8 / 9 : ℝ) * R ^ 8 * Rx ^ 6 * (R ^ 2 * Rx ^ 2 + 1)) * Δc ^ 2 := by ring

private lemma tanh2L_sub_apply {d m C : ℕ} (ϑ₁ ϑ₂ : Tanh2LParamSpace d m C) (idx : (Fin m × Fin (d + 1)) ⊕ (Fin C × Fin (m + 1))) : (ϑ₁ - ϑ₂).ofLp idx = ϑ₁.ofLp idx - ϑ₂.ofLp idx := congrFun (WithLp.ofLp_sub 2 ϑ₁ ϑ₂) idx

private lemma tanh2L_fwd_diff {d m C : ℕ} {R_x R Rx_tilde : ℝ} (c₁ c₂ : ℝ)
    (haug_x : ∀ x : Fin d → ℝ, ∑ k, x k ^ 2 ≤ R_x ^ 2 → ∑ k, augOne x k ^ 2 ≤ Rx_tilde ^ 2)
    (hz_ball : ∀ (θ : Tanh2LParamSpace d m C) {B : ℝ}, ∑ j, ∑ k, θ (Sum.inl (j, k)) ^ 2 ≤ B ^ 2 → ∀ x, ∑ k, x k ^ 2 ≤ R_x ^ 2 → ∑ j, tanh2LPre θ x j ^ 2 ≤ B ^ 2 * Rx_tilde ^ 2)
    (hh_ball : ∀ (θ : Tanh2LParamSpace d m C) {B : ℝ}, ∑ j, ∑ k, θ (Sum.inl (j, k)) ^ 2 ≤ B ^ 2 → ∀ c x, ∑ k, x k ^ 2 ≤ R_x ^ 2 → ∑ j, tanh2LHid c θ x j ^ 2 ≤ B ^ 2 * Rx_tilde ^ 2)
    (ϑ₁ ϑ₂ : Tanh2LParamSpace d m C) (hϑ₁ : ‖ϑ₁‖ ≤ R) (hϑ₂ : ‖ϑ₂‖ ≤ R) (x : Fin d → ℝ) (hx : ∑ k, x k ^ 2 ≤ R_x ^ 2) :
    let Δc := |c₁ ^ 2 - c₂ ^ 2|; let Δv := ‖ϑ₁ - ϑ₂‖
    let Dh := (2 / 9 : ℝ) * R ^ 6 * Rx_tilde ^ 6 * Δc ^ 2 + 2 * Rx_tilde ^ 2 * Δv ^ 2
    let Df := (4 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6 * Δc ^ 2 + (6 * R ^ 2 * Rx_tilde ^ 2 + 2) * Δv ^ 2
    ∑ j, (tanh2LPre ϑ₁ x j - tanh2LPre ϑ₂ x j) ^ 2 ≤ Rx_tilde ^ 2 * Δv ^ 2 ∧
    ∑ j, (tanh2LHid c₁ ϑ₁ x j - tanh2LHid c₂ ϑ₂ x j) ^ 2 ≤ Dh ∧ ∑ o, (tanh2LLogits c₁ ϑ₁ x o - tanh2LLogits c₂ ϑ₂ x o) ^ 2 ≤ Df := by
  intro Δc Δv Dh Df; obtain ⟨hB1₁, hB2₁, _⟩ := tanh2L_blocks_sq ϑ₁ hϑ₁; obtain ⟨hB1₂, _, _⟩ := tanh2L_blocks_sq ϑ₂ hϑ₂; obtain ⟨hd1, hd2, _⟩ := tanh2L_blocks_sq (ϑ₁ - ϑ₂) le_rfl
  let z₁ := tanh2LPre ϑ₁ x; let z₂ := tanh2LPre ϑ₂ x; let h₁ := tanh2LHid c₁ ϑ₁ x; let h₂ := tanh2LHid c₂ ϑ₂ x
  have hz_d : ∑ j, (z₁ j - z₂ j) ^ 2 ≤ Rx_tilde ^ 2 * Δv ^ 2 := by
    refine le_trans (Finset.sum_le_sum fun j _ => le_of_eq ?_) ((matVec_sq_le (CW := Δv ^ 2) (Cv := Rx_tilde ^ 2) (fun j k => (ϑ₁ - ϑ₂) (Sum.inl (j, k))) (augOne x) hd1 (haug_x x hx) (sq_nonneg _)).trans_eq (mul_comm _ _))
    dsimp only [z₁, z₂, tanh2LPre]; change (∑ k, ϑ₁.ofLp (Sum.inl (j, k)) * augOne x k - ∑ k, ϑ₂.ofLp (Sum.inl (j, k)) * augOne x k) ^ 2 = (∑ k, (ϑ₁ - ϑ₂).ofLp (Sum.inl (j, k)) * augOne x k) ^ 2
    simp only [tanh2L_sub_apply, sub_mul, Finset.sum_sub_distrib]
  have hz₁ := hz_ball ϑ₁ hB1₁ x hx; have hsum6 : ∑ j, (z₁ j ^ 2) ^ 3 ≤ (∑ j, z₁ j ^ 2) ^ 3 := by
    calc ∑ j, (z₁ j ^ 2) ^ 3 ≤ ∑ j, z₁ j ^ 2 * (∑ i, z₁ i ^ 2) ^ 2 := Finset.sum_le_sum fun j _ => by rw [pow_succ']; exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (sq_nonneg _) (Finset.single_le_sum (f := fun i => z₁ i ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ j)) 2) (sq_nonneg _)
      _ = (∑ j, z₁ j ^ 2) ^ 3 := by rw [← Finset.sum_mul, ← pow_succ']
  have hh_c : ∑ j, (tanhScaled c₁ (z₁ j) - tanhScaled c₂ (z₁ j)) ^ 2 ≤ (R ^ 6 * Rx_tilde ^ 6 / 9) * Δc ^ 2 := by
    have hc1 : ∑ j, (tanhScaled c₁ (z₁ j) - tanhScaled c₂ (z₁ j)) ^ 2 ≤ ∑ j, (|c₁ ^ 2 - c₂ ^ 2| / 3) ^ 2 * ((z₁ j ^ 2) ^ 3) :=
      Finset.sum_le_sum fun j _ => by rw [← sq_abs]; have h := pow_le_pow_left₀ (abs_nonneg _) (abs_tanhScaled_sub_le c₁ c₂ (z₁ j)) 2; rw [mul_pow, ← pow_mul, show (3 * 2 : ℕ) = 2 * 3 by decide, pow_mul, sq_abs (z₁ j)] at h; exact h
    exact (hc1.trans_eq (Finset.mul_sum Finset.univ (fun j => (z₁ j ^ 2) ^ 3) ((|c₁ ^ 2 - c₂ ^ 2| / 3) ^ 2)).symm).trans ((mul_le_mul_of_nonneg_left (hsum6.trans (pow_le_pow_left₀ (Finset.sum_nonneg fun _ _ => sq_nonneg _) hz₁ 3)) (sq_nonneg _)).trans_eq (by dsimp only [Δc]; ring))
  have hh_lip : ∑ j, (tanhScaled c₂ (z₁ j) - tanhScaled c₂ (z₂ j)) ^ 2 ≤ Rx_tilde ^ 2 * Δv ^ 2 :=
    (Finset.sum_le_sum fun j _ => by rw [← sq_abs, ← sq_abs (z₁ j - z₂ j)]; exact pow_le_pow_left₀ (abs_nonneg _) (abs_tanhScaled_sub_le_lip c₂ _ _) 2).trans hz_d
  have hh_2sq := sum_two_sq_le (A := (R ^ 6 * Rx_tilde ^ 6 / 9) * Δc ^ 2) (B := Rx_tilde ^ 2 * Δv ^ 2) Finset.univ (fun j => tanhScaled c₁ (z₁ j) - tanhScaled c₂ (z₁ j)) (fun j => tanhScaled c₂ (z₁ j) - tanhScaled c₂ (z₂ j)) hh_c hh_lip
  have hh_d : ∑ j, (h₁ j - h₂ j) ^ 2 ≤ Dh := (Finset.sum_le_sum fun j _ => le_of_eq (by dsimp only [h₁, h₂, tanh2LHid]; ring)).trans (hh_2sq.trans_eq (by dsimp only [Dh]; ring))
  have hu1 := matVec_sq_le (CW := R ^ 2) (Cv := Dh) (fun o j => ϑ₁ (Sum.inr (o, j))) (fun j => augOne h₁ j - augOne h₂ j) hB2₁ (by rw [augOne_sub_sq_sum]; exact hh_d) ((Finset.sum_nonneg fun _ _ => sq_nonneg _).trans hh_d)
  have hu2 := matVec_sq_le (CW := Δv ^ 2) (Cv := R ^ 2 * Rx_tilde ^ 2 + 1) (fun o j => (ϑ₁ - ϑ₂) (Sum.inr (o, j))) (augOne h₂) hd2 (by rw [augOne_sq_sum]; exact add_le_add (hh_ball ϑ₂ hB1₂ c₂ x hx) le_rfl) (by positivity)
  have hf_2sq := sum_two_sq_le (A := R ^ 2 * Dh) (B := Δv ^ 2 * (R ^ 2 * Rx_tilde ^ 2 + 1)) Finset.univ (fun o => ∑ j, ϑ₁ (Sum.inr (o, j)) * (augOne h₁ j - augOne h₂ j)) (fun o => ∑ j, (ϑ₁ - ϑ₂) (Sum.inr (o, j)) * augOne h₂ j) hu1 hu2
  have hf_d : ∑ o, (tanh2LLogits c₁ ϑ₁ x o - tanh2LLogits c₂ ϑ₂ x o) ^ 2 ≤ Df := (Finset.sum_le_sum fun o _ => le_of_eq (by dsimp only [tanh2LLogits]; change (∑ j, ϑ₁.ofLp (Sum.inr (o, j)) * augOne h₁ j - ∑ j, ϑ₂.ofLp (Sum.inr (o, j)) * augOne h₂ j) ^ 2 = _; simp only [tanh2L_sub_apply, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]; exact congrArg (· ^ 2) (Finset.sum_congr rfl fun j _ => by ring))).trans (hf_2sq.trans_eq (by dsimp only [Df, Dh]; ring))
  exact ⟨hz_d, hh_d, hf_d⟩

private lemma tanh2L_bwd_diff {d m C : ℕ} {R_x R Rx_tilde : ℝ} (hRx_pos : 0 < Rx_tilde) (hR_nn : 0 ≤ R)
    (hz_ball : ∀ (θ : Tanh2LParamSpace d m C) {B : ℝ}, ∑ j, ∑ k, θ (Sum.inl (j, k)) ^ 2 ≤ B ^ 2 → ∀ x, ∑ k, x k ^ 2 ≤ R_x ^ 2 → ∑ j, tanh2LPre θ x j ^ 2 ≤ B ^ 2 * Rx_tilde ^ 2)
    (c₁ c₂ : ℝ) (ϑ₁ ϑ₂ : Tanh2LParamSpace d m C) (hϑ₁ : ‖ϑ₁‖ ≤ R) (hϑ₂ : ‖ϑ₂‖ ≤ R) (x : Fin d → ℝ) (hx : ∑ k, x k ^ 2 ≤ R_x ^ 2) (y : Fin C)
    (hz_d : ∑ j, (tanh2LPre ϑ₁ x j - tanh2LPre ϑ₂ x j) ^ 2 ≤ Rx_tilde ^ 2 * ‖ϑ₁ - ϑ₂‖ ^ 2)
    (hf_d : ∑ o, (tanh2LLogits c₁ ϑ₁ x o - tanh2LLogits c₂ ϑ₂ x o) ^ 2 ≤ (4 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6 * |c₁ ^ 2 - c₂ ^ 2| ^ 2 + (6 * R ^ 2 * Rx_tilde ^ 2 + 2) * ‖ϑ₁ - ϑ₂‖ ^ 2) :
    let Δc := |c₁ ^ 2 - c₂ ^ 2|; let Δv := ‖ϑ₁ - ϑ₂‖; let L_d := min (2 * |c₂|) (2 * c₂ ^ 2 * (R * Rx_tilde))
    ∑ j, (tanhScaledDeriv c₁ (tanh2LPre ϑ₁ x j) * (∑ o, ϑ₁ (Sum.inr (o, j.succ)) * vanillaCELogitGrad (tanh2LLogits c₁ ϑ₁ x) y o) -
      tanhScaledDeriv c₂ (tanh2LPre ϑ₂ x j) * (∑ o, ϑ₂ (Sum.inr (o, j.succ)) * vanillaCELogitGrad (tanh2LLogits c₂ ϑ₂ x) y o)) ^ 2 ≤
      (8 * R ^ 6 * Rx_tilde ^ 4 + (16 / 9 : ℝ) * R ^ 10 * Rx_tilde ^ 6) * Δc ^ 2 + (8 * L_d ^ 2 * R ^ 2 * Rx_tilde ^ 2 + 8 + 4 * R ^ 2 * (6 * R ^ 2 * Rx_tilde ^ 2 + 2)) * Δv ^ 2 := by
  intro Δc Δv L_d; obtain ⟨hB1₁, _, hW2₁⟩ := tanh2L_blocks_sq ϑ₁ hϑ₁; obtain ⟨hB1₂, _, hW2₂⟩ := tanh2L_blocks_sq ϑ₂ hϑ₂; obtain ⟨_, _, hdW2⟩ := tanh2L_blocks_sq (ϑ₁ - ϑ₂) le_rfl
  let z₁ := tanh2LPre ϑ₁ x; let z₂ := tanh2LPre ϑ₂ x; let δo₁ := vanillaCELogitGrad (tanh2LLogits c₁ ϑ₁ x) y; let δo₂ := vanillaCELogitGrad (tanh2LLogits c₂ ϑ₂ x) y; let u₁ : Fin m → ℝ := fun j => ∑ o, ϑ₁ (Sum.inr (o, j.succ)) * δo₁ o
  have hδo_d : ∑ o, (δo₁ o - δo₂ o) ^ 2 ≤ (4 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6 * Δc ^ 2 + (6 * R ^ 2 * Rx_tilde ^ 2 + 2) * Δv ^ 2 := by
    simp_rw [δo₁, δo₂, vanillaCELogitGrad_sub_eq]; exact (vanillaSoftmax_l2_lip (tanh2LLogits c₁ ϑ₁ x) (tanh2LLogits c₂ ϑ₂ x)).trans hf_d
  have hu1 := matVecT_sq_le (fun o (j : Fin m) => ϑ₁ (Sum.inr (o, j.succ))) δo₁ hW2₁ (vanillaCELogitGrad_sq_sum_le_two _ _) (by norm_num)
  have ht1 : ∑ j, ((tanhScaledDeriv c₁ (z₁ j) - tanhScaledDeriv c₂ (z₁ j)) * u₁ j) ^ 2 ≤ 2 * R ^ 6 * Rx_tilde ^ 4 * Δc ^ 2 :=
    ((Finset.sum_le_sum fun j _ => by rw [mul_pow]; refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _); have h1 := abs_deriv_tanhScaled_sub_le c₁ c₂ (z₁ j); rw [tanhScaled_deriv_eq, tanhScaled_deriv_eq] at h1; have hzj := (Finset.single_le_sum (fun _ _ => sq_nonneg _) (Finset.mem_univ j)).trans (hz_ball ϑ₁ hB1₁ x hx); rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (h1.trans (mul_le_mul_of_nonneg_left hzj (abs_nonneg _))) 2).trans_eq (Finset.mul_sum _ _ _).symm).trans ((mul_le_mul_of_nonneg_left hu1 (sq_nonneg _)).trans_eq (by dsimp [Δc]; ring))
  have ht2 : ∑ j, ((tanhScaledDeriv c₂ (z₁ j) - tanhScaledDeriv c₂ (z₂ j)) * u₁ j) ^ 2 ≤ 2 * L_d ^ 2 * R ^ 2 * Rx_tilde ^ 2 * Δv ^ 2 := by
    have ht2a : ∑ j, ((tanhScaledDeriv c₂ (z₁ j) - tanhScaledDeriv c₂ (z₂ j)) * u₁ j) ^ 2 ≤ ∑ j, (L_d ^ 2 * (z₁ j - z₂ j) ^ 2) * u₁ j ^ 2 :=
      Finset.sum_le_sum fun j _ => by
        rw [mul_pow]; refine mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
        have hz1 : |z₁ j| ≤ R * Rx_tilde := le_of_sq_le_sq ((by rw [sq_abs]; exact ((Finset.single_le_sum (fun _ _ => sq_nonneg _) (Finset.mem_univ j)).trans (hz_ball ϑ₁ hB1₁ x hx)).trans_eq (by ring) : |z₁ j| ^ 2 ≤ (R * Rx_tilde) ^ 2)) (by positivity)
        have hz2 : |z₂ j| ≤ R * Rx_tilde := le_of_sq_le_sq ((by rw [sq_abs]; exact ((Finset.single_le_sum (fun _ _ => sq_nonneg _) (Finset.mem_univ j)).trans (hz_ball ϑ₂ hB1₂ x hx)).trans_eq (by ring) : |z₂ j| ^ 2 ≤ (R * Rx_tilde) ^ 2)) (by positivity)
        have h1 := abs_deriv_tanhScaled_sub_arg_le c₂ (z₁ j) (z₂ j) (R * Rx_tilde) hz1 hz2; rw [tanhScaled_deriv_eq, tanhScaled_deriv_eq] at h1
        have h2 := pow_le_pow_left₀ (abs_nonneg _) h1 2; rw [sq_abs, mul_pow, sq_abs] at h2; exact h2
    have ht2b : ∑ j, (L_d ^ 2 * (z₁ j - z₂ j) ^ 2) * u₁ j ^ 2 ≤ (L_d ^ 2 * ∑ i, (z₁ i - z₂ i) ^ 2) * ∑ j, u₁ j ^ 2 := by
      rw [Finset.mul_sum]; exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (Finset.single_le_sum (f := fun i => (z₁ i - z₂ i) ^ 2) (fun _ _ => sq_nonneg _) (Finset.mem_univ j)) (sq_nonneg L_d)) (sq_nonneg _)
    exact (ht2a.trans ht2b).trans ((mul_le_mul (mul_le_mul_of_nonneg_left hz_d (sq_nonneg L_d)) hu1 (Finset.sum_nonneg fun _ _ => sq_nonneg _) (by positivity)).trans_eq (by dsimp [Δv]; ring))
  have ht3 : ∑ j, (tanhScaledDeriv c₂ (z₂ j) * ∑ o, (ϑ₁ - ϑ₂) (Sum.inr (o, j.succ)) * δo₁ o) ^ 2 ≤ 2 * Δv ^ 2 :=
    ((Finset.sum_le_sum fun j _ => by rw [mul_pow]; have hs := tanhScaledDeriv_pos_and_le_one c₂ (z₂ j); exact mul_le_of_le_one_left (sq_nonneg _) (by nlinarith [hs.1, hs.2])).trans (matVecT_sq_le _ δo₁ hdW2 (vanillaCELogitGrad_sq_sum_le_two _ _) (by norm_num))).trans_eq (by ring)
  have ht4 : ∑ j, (tanhScaledDeriv c₂ (z₂ j) * ∑ o, ϑ₂ (Sum.inr (o, j.succ)) * (δo₁ o - δo₂ o)) ^ 2 ≤ R ^ 2 * ((4 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6 * Δc ^ 2 + (6 * R ^ 2 * Rx_tilde ^ 2 + 2) * Δv ^ 2) :=
    (Finset.sum_le_sum fun j _ => by rw [mul_pow]; have hs := tanhScaledDeriv_pos_and_le_one c₂ (z₂ j); exact mul_le_of_le_one_left (sq_nonneg _) (by nlinarith [hs.1, hs.2])).trans (matVecT_sq_le _ (fun o => δo₁ o - δo₂ o) hW2₂ hδo_d (by positivity))
  have h4sq := sum_four_sq_le Finset.univ
    (fun j => (tanhScaledDeriv c₁ (z₁ j) - tanhScaledDeriv c₂ (z₁ j)) * u₁ j)
    (fun j => (tanhScaledDeriv c₂ (z₁ j) - tanhScaledDeriv c₂ (z₂ j)) * u₁ j)
    (fun j => tanhScaledDeriv c₂ (z₂ j) * ∑ o, (ϑ₁ - ϑ₂) (Sum.inr (o, j.succ)) * δo₁ o)
    (fun j => tanhScaledDeriv c₂ (z₂ j) * ∑ o, ϑ₂ (Sum.inr (o, j.succ)) * (δo₁ o - δo₂ o)) ht1 ht2 ht3 ht4
  refine le_trans (Finset.sum_le_sum fun j _ => le_of_eq ?_) (h4sq.trans_eq (by ring))
  change (tanhScaledDeriv c₁ (z₁ j) * u₁ j - tanhScaledDeriv c₂ (z₂ j) * ∑ o, ϑ₂ (Sum.inr (o, j.succ)) * δo₂ o) ^ 2 = _
  have hsum_u : u₁ j - ∑ o, ϑ₂ (Sum.inr (o, j.succ)) * δo₂ o = (∑ o, (ϑ₁ - ϑ₂) (Sum.inr (o, j.succ)) * δo₁ o) + ∑ o, ϑ₂ (Sum.inr (o, j.succ)) * (δo₁ o - δo₂ o) := by
    dsimp only [u₁]; simp only [tanh2L_sub_apply, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun o _ => by ring
  calc (tanhScaledDeriv c₁ (z₁ j) * u₁ j - tanhScaledDeriv c₂ (z₂ j) * ∑ o, ϑ₂ (Sum.inr (o, j.succ)) * δo₂ o) ^ 2
      = ((tanhScaledDeriv c₁ (z₁ j) - tanhScaledDeriv c₂ (z₁ j)) * u₁ j + (tanhScaledDeriv c₂ (z₁ j) - tanhScaledDeriv c₂ (z₂ j)) * u₁ j + tanhScaledDeriv c₂ (z₂ j) * (u₁ j - ∑ o, ϑ₂ (Sum.inr (o, j.succ)) * δo₂ o)) ^ 2 := by ring
    _ = _ := by rw [hsum_u]; ring

private lemma tanh2L_pair_diff {d m C n_s : ℕ} (X : Fin n_s → Fin d → ℝ) (Y : Fin n_s → Fin C)
    {R_x R Rx_tilde C_act L_grad : ℝ} (hRx_pos : 0 < Rx_tilde) (hR_nn : 0 ≤ R) (hX : ∀ u, ∑ k, X u k ^ 2 ≤ R_x ^ 2)
    (haug_x : ∀ x : Fin d → ℝ, ∑ k, x k ^ 2 ≤ R_x ^ 2 → ∑ k, augOne x k ^ 2 ≤ Rx_tilde ^ 2)
    (hz_ball : ∀ (θ : Tanh2LParamSpace d m C) {B : ℝ}, ∑ j, ∑ k, θ (Sum.inl (j, k)) ^ 2 ≤ B ^ 2 → ∀ x, ∑ k, x k ^ 2 ≤ R_x ^ 2 → ∑ j, tanh2LPre θ x j ^ 2 ≤ B ^ 2 * Rx_tilde ^ 2)
    (hh_ball : ∀ (θ : Tanh2LParamSpace d m C) {B : ℝ}, ∑ j, ∑ k, θ (Sum.inl (j, k)) ^ 2 ≤ B ^ 2 → ∀ c x, ∑ k, x k ^ 2 ≤ R_x ^ 2 → ∑ j, tanh2LHid c θ x j ^ 2 ≤ B ^ 2 * Rx_tilde ^ 2)
    (c₁ c₂ : ℝ) (hL_sq : L_grad ^ 2 = Rx_tilde ^ 2 * (8 * (min (2 * |c₂|) (2 * c₂ ^ 2 * (R * Rx_tilde))) ^ 2 * R ^ 2 * Rx_tilde ^ 2 + 8 + 4 * R ^ 2 * (6 * R ^ 2 * Rx_tilde ^ 2 + 2)) + 2 * (R ^ 2 * Rx_tilde ^ 2 + 1) * (6 * R ^ 2 * Rx_tilde ^ 2 + 2) + 8 * Rx_tilde ^ 2)
    (hC_sq : C_act ^ 2 = (80 / 9 : ℝ) * R ^ 6 * Rx_tilde ^ 6 + (16 / 9 : ℝ) * R ^ 10 * Rx_tilde ^ 8 + (8 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6 * (R ^ 2 * Rx_tilde ^ 2 + 1))
    (hL_nn : 0 ≤ L_grad) (hC_nn : 0 ≤ C_act) (ϑ₁ ϑ₂ : Tanh2LParamSpace d m C) (hϑ₁ : ‖ϑ₁‖ ≤ R) (hϑ₂ : ‖ϑ₂‖ ≤ R) :
    (∀ x, ∑ k, x k ^ 2 ≤ R_x ^ 2 → ∑ o, (tanh2LLogits c₁ ϑ₁ x o - tanh2LLogits c₂ ϑ₂ x o) ^ 2 ≤ ((4 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6) * (c₁ ^ 2 - c₂ ^ 2) ^ 2 + (6 * R ^ 2 * Rx_tilde ^ 2 + 2) * ‖ϑ₁ - ϑ₂‖ ^ 2) ∧
    ∀ u, ‖tanh2LSampleGrad c₁ (X u) (Y u) ϑ₁ - tanh2LSampleGrad c₂ (X u) (Y u) ϑ₂‖ ≤ L_grad * ‖ϑ₁ - ϑ₂‖ + C_act * |c₁ ^ 2 - c₂ ^ 2| := by
  have hfwd := fun x hx => tanh2L_fwd_diff c₁ c₂ haug_x hz_ball hh_ball ϑ₁ ϑ₂ hϑ₁ hϑ₂ x hx
  refine ⟨fun x hx => by have h := (hfwd x hx).2.2; rwa [sq_abs] at h, fun u => ?_⟩
  set x := X u; set y := Y u; obtain ⟨hz_d, hh_d, hf_d⟩ := hfwd x (hX u); obtain ⟨hB1₁, _, _⟩ := tanh2L_blocks_sq ϑ₁ hϑ₁
  let Δc := |c₁ ^ 2 - c₂ ^ 2|; let Δv := ‖ϑ₁ - ϑ₂‖; let L_d := min (2 * |c₂|) (2 * c₂ ^ 2 * (R * Rx_tilde))
  let Dh := (2 / 9 : ℝ) * R ^ 6 * Rx_tilde ^ 6 * Δc ^ 2 + 2 * Rx_tilde ^ 2 * Δv ^ 2
  let Df := (4 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6 * Δc ^ 2 + (6 * R ^ 2 * Rx_tilde ^ 2 + 2) * Δv ^ 2
  let D0 := (8 * R ^ 6 * Rx_tilde ^ 4 + (16 / 9 : ℝ) * R ^ 10 * Rx_tilde ^ 6) * Δc ^ 2 + (8 * L_d ^ 2 * R ^ 2 * Rx_tilde ^ 2 + 8 + 4 * R ^ 2 * (6 * R ^ 2 * Rx_tilde ^ 2 + 2)) * Δv ^ 2
  have hδ0_d := tanh2L_bwd_diff hRx_pos hR_nn hz_ball c₁ c₂ ϑ₁ ϑ₂ hϑ₁ hϑ₂ x (hX u) y hz_d hf_d
  have hS1 : ∑ j, ∑ k, (tanh2LSampleGrad c₁ x y ϑ₁ - tanh2LSampleGrad c₂ x y ϑ₂) (Sum.inl (j, k)) ^ 2 ≤ Rx_tilde ^ 2 * D0 := by
    simp_rw [tanh2L_sub_apply]; dsimp [tanh2LSampleGrad]; simp_rw [← sub_mul]; exact (outer_sq_le _ _ hδ0_d (haug_x x (hX u)) (sq_nonneg _)).trans_eq (mul_comm _ _)
  have hS2 : ∑ o, ∑ j, (tanh2LSampleGrad c₁ x y ϑ₁ - tanh2LSampleGrad c₂ x y ϑ₂) (Sum.inr (o, j)) ^ 2 ≤ 2 * (R ^ 2 * Rx_tilde ^ 2 + 1) * Df + 4 * Dh := by
    rw [show (∑ o, ∑ j, (tanh2LSampleGrad c₁ x y ϑ₁ - tanh2LSampleGrad c₂ x y ϑ₂) (Sum.inr (o, j)) ^ 2) = ∑ p : Fin C × Fin (m + 1), (tanh2LSampleGrad c₁ x y ϑ₁ - tanh2LSampleGrad c₂ x y ϑ₂) (Sum.inr p) ^ 2 from (Fintype.sum_prod_type (fun p : Fin C × Fin (m + 1) => (tanh2LSampleGrad c₁ x y ϑ₁ - tanh2LSampleGrad c₂ x y ϑ₂) (Sum.inr p) ^ 2)).symm]
    let δo₁ := vanillaCELogitGrad (tanh2LLogits c₁ ϑ₁ x) y; let δo₂ := vanillaCELogitGrad (tanh2LLogits c₂ ϑ₂ x) y
    have hδo : ∑ o, (δo₁ o - δo₂ o) ^ 2 ≤ Df := by simp_rw [δo₁, δo₂, vanillaCELogitGrad_sub_eq]; exact (vanillaSoftmax_l2_lip (tanh2LLogits c₁ ϑ₁ x) (tanh2LLogits c₂ ϑ₂ x)).trans hf_d
    have hA := outer_sq_le (A := Df) (B := R ^ 2 * Rx_tilde ^ 2 + 1) _ (augOne (tanh2LHid c₁ ϑ₁ x)) hδo (by rw [augOne_sq_sum]; linarith [hh_ball ϑ₁ hB1₁ c₁ x (hX u)]) (by positivity)
    have hB := outer_sq_le (A := 2) (B := Dh) δo₂ (fun j => augOne (tanh2LHid c₁ ϑ₁ x) j - augOne (tanh2LHid c₂ ϑ₂ x) j) (vanillaCELogitGrad_sq_sum_le_two _ _) (by rw [augOne_sub_sq_sum]; exact hh_d) (by positivity)
    have hsum := sum_two_sq_le (A := Df * (R ^ 2 * Rx_tilde ^ 2 + 1)) (B := 2 * Dh) Finset.univ (fun p : Fin C × Fin (m + 1) => (δo₁ p.1 - δo₂ p.1) * augOne (tanh2LHid c₁ ϑ₁ x) p.2) (fun p => δo₂ p.1 * (augOne (tanh2LHid c₁ ϑ₁ x) p.2 - augOne (tanh2LHid c₂ ϑ₂ x) p.2)) (by rw [Fintype.sum_prod_type]; exact hA) (by rw [Fintype.sum_prod_type]; exact hB)
    refine le_trans (Finset.sum_le_sum fun p _ => le_of_eq ?_) (hsum.trans_eq (by ring))
    rw [tanh2L_sub_apply]; dsimp [tanh2LSampleGrad]; ring
  have hsq_sum : ‖tanh2LSampleGrad c₁ x y ϑ₁ - tanh2LSampleGrad c₂ x y ϑ₂‖ ^ 2 ≤ L_grad ^ 2 * Δv ^ 2 + C_act ^ 2 * Δc ^ 2 := by
    rw [tanh2L_norm_sq]; refine (add_le_add hS1 hS2).trans_eq ?_; rw [hL_sq, hC_sq]; exact tanh2L_poly_eq R Rx_tilde L_d Δc Δv
  have hcross : 0 ≤ 2 * (L_grad * Δv) * (C_act * Δc) := by positivity
  exact le_of_sq_le_sq (hsq_sum.trans (by rw [add_sq, mul_pow, mul_pow]; linarith)) (add_nonneg (mul_nonneg hL_nn (norm_nonneg _)) (mul_nonneg hC_nn (abs_nonneg _)))

private lemma tanh2L_gronwall_of_lip {d m C n_s m_b : ℕ} (hm_b : 0 < m_b) (X : Fin n_s → Fin d → ℝ) (Y : Fin n_s → Fin C)
    (batches : ℕ → Fin m_b → Fin n_s) {η R_x R Rx_tilde C_act L_grad : ℝ} (hη : 0 ≤ η) (hL_pos : 0 < L_grad) (hC_nn : 0 ≤ C_act)
    (θ₀ : Tanh2LParamSpace d m C) (c₁ c₂ : ℝ) (T : ℕ) (htraj_bd : ∀ c t, t ≤ T → ‖tanh2LTraj X Y batches η c θ₀ t‖ ≤ R)
    (hpair_diff : ∀ (ϑ₁ ϑ₂ : Tanh2LParamSpace d m C), ‖ϑ₁‖ ≤ R → ‖ϑ₂‖ ≤ R → (∀ x, ∑ k, x k ^ 2 ≤ R_x ^ 2 → ∑ o, (tanh2LLogits c₁ ϑ₁ x o - tanh2LLogits c₂ ϑ₂ x o) ^ 2 ≤ ((4 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6) * (c₁ ^ 2 - c₂ ^ 2) ^ 2 + (6 * R ^ 2 * Rx_tilde ^ 2 + 2) * ‖ϑ₁ - ϑ₂‖ ^ 2) ∧ ∀ u, ‖tanh2LSampleGrad c₁ (X u) (Y u) ϑ₁ - tanh2LSampleGrad c₂ (X u) (Y u) ϑ₂‖ ≤ L_grad * ‖ϑ₁ - ϑ₂‖ + C_act * |c₁ ^ 2 - c₂ ^ 2|) :
    ∀ t, t ≤ T → ‖tanh2LTraj X Y batches η c₁ θ₀ t - tanh2LTraj X Y batches η c₂ θ₀ t‖ ≤ ((C_act / L_grad) * ((1 + η * L_grad) ^ t - 1)) * |c₁ ^ 2 - c₂ ^ 2| ∧
      ∀ x, ∑ k, x k ^ 2 ≤ R_x ^ 2 → Real.sqrt (∑ o, (tanh2LLogits c₁ (tanh2LTraj X Y batches η c₁ θ₀ t) x o - tanh2LLogits c₂ (tanh2LTraj X Y batches η c₂ θ₀ t) x o) ^ 2) ≤
        Real.sqrt ((4 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6 + (6 * R ^ 2 * Rx_tilde ^ 2 + 2) * ((C_act / L_grad) * ((1 + η * L_grad) ^ t - 1)) ^ 2) * |c₁ ^ 2 - c₂ ^ 2| := by
  let traj := fun c => tanh2LTraj X Y batches η c θ₀; let K_t := fun t : ℕ => (C_act / L_grad) * ((1 + η * L_grad) ^ t - 1); have hC_prod : 0 ≤ C_act * |c₁ ^ 2 - c₂ ^ 2| := mul_nonneg hC_nn (abs_nonneg _)
  have hgron : ∀ t, t ≤ T → ‖traj c₁ t - traj c₂ t‖ ≤ K_t t * |c₁ ^ 2 - c₂ ^ 2| := fun t ht => by
    refine (discrete_affine_gronwall T (fun k => ‖traj c₁ k - traj c₂ k‖) hη hL_pos hC_prod (by simp [traj, tanh2LTraj] : ‖traj c₁ 0 - traj c₂ 0‖ ≤ 0) (fun k hk => ?_) t ht).trans_eq (by dsimp [K_t]; ring)
    set ϑ₁ := traj c₁ k; set ϑ₂ := traj c₂ k; set B := batches k
    have havg : ‖(m_b : ℝ)⁻¹ • ∑ m, tanh2LSampleGrad c₁ (X (B m)) (Y (B m)) ϑ₁ - (m_b : ℝ)⁻¹ • ∑ m, tanh2LSampleGrad c₂ (X (B m)) (Y (B m)) ϑ₂‖ ≤ L_grad * ‖ϑ₁ - ϑ₂‖ + C_act * |c₁ ^ 2 - c₂ ^ 2| := by
      rw [← smul_sub, ← Finset.sum_sub_distrib]; exact batchAvg_norm_le hm_b _ (add_nonneg (mul_nonneg hL_pos.le (norm_nonneg _)) hC_prod) fun m => (hpair_diff ϑ₁ ϑ₂ (htraj_bd c₁ k hk.le) (htraj_bd c₂ k hk.le)).2 (B m)
    have htri : ‖traj c₁ (k + 1) - traj c₂ (k + 1)‖ ≤ ‖ϑ₁ - ϑ₂‖ + η * (L_grad * ‖ϑ₁ - ϑ₂‖ + C_act * |c₁ ^ 2 - c₂ ^ 2|) := by
      rw [show traj c₁ (k + 1) - traj c₂ (k + 1) = (ϑ₁ - ϑ₂) - η • ((m_b : ℝ)⁻¹ • ∑ m, tanh2LSampleGrad c₁ (X (B m)) (Y (B m)) ϑ₁ - (m_b : ℝ)⁻¹ • ∑ m, tanh2LSampleGrad c₂ (X (B m)) (Y (B m)) ϑ₂) by dsimp [traj, tanh2LTraj]; rw [smul_sub]; abel]
      refine (norm_sub_le _ _).trans (add_le_add le_rfl ?_); rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]; exact mul_le_mul_of_nonneg_left havg hη
    linarith [show ‖ϑ₁ - ϑ₂‖ + η * (L_grad * ‖ϑ₁ - ϑ₂‖ + C_act * |c₁ ^ 2 - c₂ ^ 2|) = (1 + η * L_grad) * ‖ϑ₁ - ϑ₂‖ + η * (C_act * |c₁ ^ 2 - c₂ ^ 2|) by ring]
  refine fun t ht => ⟨hgron t ht, fun x hx => ?_⟩
  have hgr : (6 * R ^ 2 * Rx_tilde ^ 2 + 2) * ‖traj c₁ t - traj c₂ t‖ ^ 2 ≤ (6 * R ^ 2 * Rx_tilde ^ 2 + 2) * (K_t t ^ 2 * (c₁ ^ 2 - c₂ ^ 2) ^ 2) := by
    have hp := pow_le_pow_left₀ (norm_nonneg _) (hgron t ht) 2; rw [mul_pow, sq_abs] at hp; exact mul_le_mul_of_nonneg_left hp (by positivity)
  have hsq : ∑ o, (tanh2LLogits c₁ (traj c₁ t) x o - tanh2LLogits c₂ (traj c₂ t) x o) ^ 2 ≤ ((4 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6 + (6 * R ^ 2 * Rx_tilde ^ 2 + 2) * K_t t ^ 2) * |c₁ ^ 2 - c₂ ^ 2| ^ 2 :=
    ((hpair_diff (traj c₁ t) (traj c₂ t) (htraj_bd c₁ t ht) (htraj_bd c₂ t ht)).1 x hx).trans ((add_le_add le_rfl hgr).trans_eq (by rw [sq_abs]; ring))
  exact (Real.sqrt_le_sqrt hsq).trans_eq (by rw [Real.sqrt_mul (by positivity), Real.sqrt_sq (abs_nonneg _)])

/-- **2-Layer `c`-Uniform Envelope & Discrete Grönwall Conjugacy (`Theorem 1.3`)**. -/
theorem dinhTanh_2L_uniform_envelope_and_gronwall {d m C n_s m_b : ℕ} (hm_b : 0 < m_b) (X : Fin n_s → Fin d → ℝ) (Y : Fin n_s → Fin C)
    (batches : ℕ → Fin m_b → Fin n_s) {η R_x : ℝ} (hη : 0 ≤ η) (_hRx : 0 ≤ R_x) (hX : ∀ u, ∑ k, X u k ^ 2 ≤ R_x ^ 2) (θ₀ : Tanh2LParamSpace d m C) (c₁ c₂ : ℝ) (T : ℕ) :
    let Rx_tilde := Real.sqrt (R_x ^ 2 + 1); let R := tanhUniformEnvelope ‖θ₀‖ R_x η T
    let K_t := fun t : ℕ => (tanhGronwallCAct R Rx_tilde / tanhGronwallLGrad R c₂ Rx_tilde) * ((1 + η * tanhGronwallLGrad R c₂ Rx_tilde) ^ t - 1)
    let traj := fun c => tanh2LTraj X Y batches η c θ₀
    (∀ c t, t ≤ T → ‖traj c t‖ ≤ tanhUniformEnvelope ‖θ₀‖ R_x η t ∧ tanhUniformEnvelope ‖θ₀‖ R_x η t ≤ R) ∧
    (∀ t, t ≤ T → ‖traj c₁ t - traj c₂ t‖ ≤ K_t t * |c₁ ^ 2 - c₂ ^ 2| ∧
      ∀ x, ∑ k, x k ^ 2 ≤ R_x ^ 2 → Real.sqrt (∑ o, (tanh2LLogits c₁ (traj c₁ t) x o - tanh2LLogits c₂ (traj c₂ t) x o) ^ 2) ≤
        Real.sqrt ((4 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6 + (6 * R ^ 2 * Rx_tilde ^ 2 + 2) * K_t t ^ 2) * |c₁ ^ 2 - c₂ ^ 2|) := by
  intro Rx_tilde R K_t traj; set C_act := tanhGronwallCAct R Rx_tilde; set L_grad := tanhGronwallLGrad R c₂ Rx_tilde
  have hRx_sq : Rx_tilde ^ 2 = R_x ^ 2 + 1 := Real.sq_sqrt (by positivity); have hRx_pos : 0 < Rx_tilde := Real.sqrt_pos.mpr (by positivity)
  have haug_x : ∀ x : Fin d → ℝ, ∑ k, x k ^ 2 ≤ R_x ^ 2 → ∑ k, augOne x k ^ 2 ≤ Rx_tilde ^ 2 := fun x hx => by rw [augOne_sq_sum, hRx_sq]; linarith
  have hz_ball : ∀ (θ : Tanh2LParamSpace d m C) {B : ℝ}, ∑ j, ∑ k, θ (Sum.inl (j, k)) ^ 2 ≤ B ^ 2 → ∀ x, ∑ k, x k ^ 2 ≤ R_x ^ 2 → ∑ j, tanh2LPre θ x j ^ 2 ≤ B ^ 2 * Rx_tilde ^ 2 := fun θ {_} hθ x hx => matVec_sq_le _ _ hθ (haug_x x hx) (sq_nonneg Rx_tilde)
  have hh_ball : ∀ (θ : Tanh2LParamSpace d m C) {B : ℝ}, ∑ j, ∑ k, θ (Sum.inl (j, k)) ^ 2 ≤ B ^ 2 → ∀ c x, ∑ k, x k ^ 2 ≤ R_x ^ 2 → ∑ j, tanh2LHid c θ x j ^ 2 ≤ B ^ 2 * Rx_tilde ^ 2 := fun θ {_} hθ c x hx => (Finset.sum_le_sum fun j _ => by dsimp [tanh2LHid]; rw [← sq_abs, ← sq_abs (tanh2LPre θ x j)]; exact pow_le_pow_left₀ (abs_nonneg _) (abs_tanhScaled_le c _) 2).trans (hz_ball θ hθ x hx)
  have henv_mono : Monotone (tanhUniformEnvelope ‖θ₀‖ R_x η) := monotone_nat_of_le_succ fun t => by
    have h1 : (1 : ℝ) ≤ 1 + η * Real.sqrt 2 * Rx_tilde := by linarith [mul_nonneg (mul_nonneg hη (Real.sqrt_nonneg 2)) hRx_pos.le]
    have hpow : (1 + η * Real.sqrt 2 * Rx_tilde) ^ t ≤ (1 + η * Real.sqrt 2 * Rx_tilde) ^ (t + 1) := by rw [pow_succ]; exact le_mul_of_one_le_right (pow_nonneg (by linarith) t) h1
    have hmul := mul_le_mul_of_nonneg_left hpow (by positivity : 0 ≤ ‖θ₀‖ + Rx_tilde⁻¹); dsimp [tanhUniformEnvelope, Rx_tilde] at hmul ⊢; linarith
  have htraj_env : ∀ c t, ‖traj c t‖ ≤ tanhUniformEnvelope ‖θ₀‖ R_x η t := fun c t => by
    refine (discrete_affine_gronwall t (fun k => ‖traj c k‖) hη (by positivity : 0 < Real.sqrt 2 * Rx_tilde) (Real.sqrt_nonneg 2) le_rfl (fun k _ => ?_) t le_rfl).trans_eq ?_
    · set ϑ := traj c k
      have hstep : ∀ u, ‖tanh2LSampleGrad c (X u) (Y u) ϑ‖ ≤ Real.sqrt 2 * Rx_tilde * ‖ϑ‖ + Real.sqrt 2 := fun u => by
        set B1 := ∑ j, ∑ k, ϑ (Sum.inl (j, k)) ^ 2; set B2w := ∑ o, ∑ j : Fin m, ϑ (Sum.inr (o, j.succ)) ^ 2
        have hB12 : B1 + B2w ≤ ‖ϑ‖ ^ 2 := by have hs := tanh2L_norm_sq ϑ; have h2le : B2w ≤ ∑ o, ∑ j, ϑ (Sum.inr (o, j)) ^ 2 := Finset.sum_le_sum fun o _ => (by rw [Fin.sum_univ_succ]; linarith [sq_nonneg (ϑ (Sum.inr (o, 0)))]); linarith
        have hB1_sq : (Real.sqrt B1) ^ 2 = B1 := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
        have hδ0 : ∑ j, (tanhScaledDeriv c (tanh2LPre ϑ (X u) j) * ∑ o, ϑ (Sum.inr (o, j.succ)) * vanillaCELogitGrad (tanh2LLogits c ϑ (X u)) (Y u) o) ^ 2 ≤ B2w * 2 :=
          (Finset.sum_le_sum fun j _ => by rw [mul_pow]; have hs := tanhScaledDeriv_pos_and_le_one c (tanh2LPre ϑ (X u) j); exact mul_le_of_le_one_left (sq_nonneg _) (by nlinarith [hs.1, hs.2])).trans (matVecT_sq_le _ (vanillaCELogitGrad (tanh2LLogits c ϑ (X u)) (Y u)) (le_rfl : B2w ≤ B2w) (vanillaCELogitGrad_sq_sum_le_two _ _) (by norm_num))
        have hgl1 : ∑ j, ∑ k, (tanh2LSampleGrad c (X u) (Y u) ϑ (Sum.inl (j, k))) ^ 2 ≤ B2w * 2 * Rx_tilde ^ 2 := by dsimp [tanh2LSampleGrad]; exact outer_sq_le _ _ hδ0 (haug_x (X u) (hX u)) (sq_nonneg _)
        have hgl2 : ∑ o, ∑ j, (tanh2LSampleGrad c (X u) (Y u) ϑ (Sum.inr (o, j))) ^ 2 ≤ 2 * (B1 * Rx_tilde ^ 2 + 1) := by dsimp [tanh2LSampleGrad]; exact outer_sq_le _ _ (vanillaCELogitGrad_sq_sum_le_two _ _) (by rw [augOne_sq_sum]; have hb := hh_ball ϑ hB1_sq.symm.le c (X u) (hX u); rw [hB1_sq] at hb; linarith) (by positivity)
        refine euclid_norm_le_of_sq_sum _ (by positivity) ?_; rw [← euclidSpace_norm_sq_eq_sum, tanh2L_norm_sq]
        have hmul : (B1 + B2w) * Rx_tilde ^ 2 ≤ ‖ϑ‖ ^ 2 * Rx_tilde ^ 2 := mul_le_mul_of_nonneg_right hB12 (sq_nonneg _)
        rw [add_mul] at hmul; have hsq2 : (Real.sqrt 2 : ℝ) ^ 2 = 2 := Real.sq_sqrt (by norm_num); have hcross : 0 ≤ 2 * (Real.sqrt 2 * Rx_tilde * ‖ϑ‖) * Real.sqrt 2 := by positivity
        have hexp : (Real.sqrt 2 * Rx_tilde * ‖ϑ‖ + Real.sqrt 2) ^ 2 = 2 * ‖ϑ‖ ^ 2 * Rx_tilde ^ 2 + 2 + 2 * (Real.sqrt 2 * Rx_tilde * ‖ϑ‖) * Real.sqrt 2 := by rw [show (Real.sqrt 2 * Rx_tilde * ‖ϑ‖ + Real.sqrt 2) ^ 2 = (Real.sqrt 2) ^ 2 * ‖ϑ‖ ^ 2 * Rx_tilde ^ 2 + (Real.sqrt 2) ^ 2 + 2 * (Real.sqrt 2 * Rx_tilde * ‖ϑ‖) * Real.sqrt 2 by ring, hsq2]
        linarith
      have havg : ‖η • ((m_b : ℝ)⁻¹ • ∑ m, tanh2LSampleGrad c (X (batches k m)) (Y (batches k m)) ϑ)‖ ≤ η * (Real.sqrt 2 * Rx_tilde * ‖ϑ‖ + Real.sqrt 2) := by rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]; exact mul_le_mul_of_nonneg_left (batchAvg_norm_le hm_b (fun m => tanh2LSampleGrad c (X (batches k m)) (Y (batches k m)) ϑ) (by positivity) fun m => hstep (batches k m)) hη
      change ‖ϑ - η • _‖ ≤ _; exact (norm_sub_le _ _).trans (by linarith)
    · dsimp [tanhUniformEnvelope, traj, tanh2LTraj, Rx_tilde]; have h2 : (Real.sqrt 2 : ℝ) ≠ 0 := (Real.sqrt_pos.mpr (by norm_num)).ne'; field_simp [h2, hRx_pos.ne']
  have hpart1 : ∀ c t, t ≤ T → ‖traj c t‖ ≤ tanhUniformEnvelope ‖θ₀‖ R_x η t ∧ tanhUniformEnvelope ‖θ₀‖ R_x η t ≤ R := fun c t ht => ⟨htraj_env c t, henv_mono ht⟩
  have hR_nn : 0 ≤ R := (norm_nonneg _).trans ((hpart1 c₂ 0 (Nat.zero_le T)).1.trans (hpart1 c₂ 0 (Nat.zero_le T)).2)
  have hL_pos : 0 < L_grad := Real.sqrt_pos.mpr (by positivity); have hC_nn : 0 ≤ C_act := Real.sqrt_nonneg _
  have hL_sq : L_grad ^ 2 = Rx_tilde ^ 2 * (8 * (min (2 * |c₂|) (2 * c₂ ^ 2 * (R * Rx_tilde))) ^ 2 * R ^ 2 * Rx_tilde ^ 2 + 8 + 4 * R ^ 2 * (6 * R ^ 2 * Rx_tilde ^ 2 + 2)) + 2 * (R ^ 2 * Rx_tilde ^ 2 + 1) * (6 * R ^ 2 * Rx_tilde ^ 2 + 2) + 8 * Rx_tilde ^ 2 := by dsimp [L_grad, tanhGronwallLGrad]; exact Real.sq_sqrt (by positivity)
  have hC_sq : C_act ^ 2 = (80 / 9 : ℝ) * R ^ 6 * Rx_tilde ^ 6 + (16 / 9 : ℝ) * R ^ 10 * Rx_tilde ^ 8 + (8 / 9 : ℝ) * R ^ 8 * Rx_tilde ^ 6 * (R ^ 2 * Rx_tilde ^ 2 + 1) := by dsimp [C_act, tanhGronwallCAct]; exact Real.sq_sqrt (by positivity)
  exact ⟨hpart1, tanh2L_gronwall_of_lip hm_b X Y batches hη hL_pos hC_nn θ₀ c₁ c₂ T (fun c t ht => (hpart1 c t ht).1.trans (hpart1 c t ht).2) (tanh2L_pair_diff X Y hRx_pos hR_nn hX haug_x hz_ball hh_ball c₁ c₂ hL_sq hC_sq hL_pos.le hC_nn)⟩

/-! ## Section 5: Input-Heavy Saturation Converse (`Theorem 1.5`) -/

theorem tanhScaledDeriv_exp_decay {c : ℝ} (_hc : 0 ≤ c) (z : ℝ) : tanhScaledDeriv c z = (Real.cosh (c * z))⁻¹ ^ 2 ∧ (Real.cosh (c * z))⁻¹ ^ 2 ≤ 4 * Real.exp (-2 * c * |z|) := by
  have hcosh_eq : tanhScaledDeriv c z = (Real.cosh (c * z))⁻¹ ^ 2 := by unfold tanhScaledDeriv; have hne : Real.cosh (c * z) ≠ 0 := (Real.cosh_pos _).ne'; rw [Real.tanh_eq_sinh_div_cosh, div_pow, inv_pow, ← one_div, one_sub_div (pow_ne_zero 2 hne)]; congr 1; linarith [Real.cosh_sq_sub_sinh_sq (c * z)]
  have hhalf : (1 / 2 : ℝ) * Real.exp (c * |z|) ≤ Real.cosh (c * z) := by rw [Real.cosh_eq]; rcases le_total 0 z with hz | hz <;> [rw [abs_of_nonneg hz]; rw [abs_of_nonpos hz, mul_neg]] <;> linarith [Real.exp_pos (c * z), Real.exp_pos (-(c * z))]
  refine ⟨hcosh_eq, (pow_le_pow_left₀ (inv_nonneg.mpr (Real.cosh_pos _).le) (inv_anti₀ (by positivity) hhalf) 2).trans_eq ?_⟩; rw [mul_inv, mul_pow, show ((1 / 2 : ℝ)⁻¹) ^ 2 = 4 by norm_num, inv_pow, ← Real.exp_nat_mul, ← Real.exp_neg]; congr 2; ring

theorem tanh_input_heavy_saturation_converse (setting : VanillaSetting) (hdepth : setting.model.depth = 1) (hact : setting.model.activation = .tanh)
    (hm : 0 < setting.model.widths 1) (hη : 0 ≤ setting.opt.η) {c : ℝ} (hc : 0 < c) (θ_ref : VanillaParams setting.model)
    (u₁ u₂ : Fin setting.data.n_samples) (hy : setting.data.Y u₁ ≠ setting.data.Y u₂) (t : ℕ) :
    let m := setting.model.widths 1; let cFun : Fin (setting.model.depth + 2) → ℝ := fun k => if k.val = 1 then c else 1
    let θ_t := tanhLayerwiseCESGDTraj setting cFun (dinhScaleParams setting.model cFun θ_ref) t
    let f₁ := vanillaLogits setting.model θ_t (setting.data.X u₁); let f₂ := vanillaLogits setting.model θ_t (setting.data.X u₂)
    let m₁ := f₁ (setting.data.Y u₁) - f₁ (setting.data.Y u₂); let m₂ := f₂ (setting.data.Y u₂) - f₂ (setting.data.Y u₁)
    let normW₂_ref := Real.sqrt (∑ o, ∑ r, (θ_ref (Fin.last setting.model.depth)).W o r ^ 2)
    min m₁ m₂ ≤ 2 * Real.sqrt (m : ℝ) * normW₂_ref / c + 2 * Real.sqrt 2 * (m : ℝ) * setting.opt.η * (t : ℝ) / c ^ 2 ∧
    ∀ {γ₀ : ℝ}, 0 < setting.opt.η → γ₀ ≤ m₁ → γ₀ ≤ m₂ → (c ^ 2 * γ₀ - 2 * c * Real.sqrt (m : ℝ) * normW₂_ref) / (2 * Real.sqrt 2 * (m : ℝ) * setting.opt.η) ≤ (t : ℝ) := by
  intro m cFun θ_t f₁ f₂ m₁ m₂ normW₂_ref; let cfg := setting.model; have hcd : cfg.depth = 1 := hdepth
  let l0 : Fin (cfg.depth + 1) := 0; let l1 : Fin (cfg.depth + 1) := Fin.last cfg.depth; let X := setting.data.X; let Y := setting.data.Y
  have hm_pos : 0 < setting.opt.batchSize := lt_of_lt_of_le Nat.zero_lt_one setting.opt.hbatchSize
  have hc_ne : ∀ k, cFun k ≠ 0 := fun k => by dsimp [cFun]; split_ifs <;> linarith
  have hc0 : cFun 0 = 1 := by simp [cFun]
  have hcL : cFun (Fin.last (cfg.depth + 1)) = 1 := by simp [cFun, hcd]
  have hc1 : cFun l0.succ = c := by simp [cFun, l0]
  let σ := fun i : Fin (cfg.depth + 1) => tanhScaled (cFun i.succ); let σ' := fun i : Fin (cfg.depth + 1) => tanhScaledDeriv (cFun i.succ)
  set θ_tilde := customCESGDTraj setting σ σ' θ_ref t; obtain ⟨_, hlog_t⟩ := dinhScaleParams_tanh_layerwise_conj setting hact cFun hc_ne hc0 hcL θ_ref t
  have hh_cap : ∀ θ x, ∑ r : Fin (cfg.widths l1.castSucc), (customActivations cfg σ θ x l1.castSucc r) ^ 2 ≤ (m : ℝ) * c⁻¹ ^ 2 := fun θ x => by
    have hl0_s : l0.succ = l1.castSucc := Fin.ext (by simp [l0, l1, hcd]); have hl1_idx : l1.castSucc = 1 := Fin.ext (by simp [l1, hcd]); have hcard : (cfg.widths l1.castSucc : ℝ) = (m : ℝ) := by rw [hl1_idx]
    refine (Finset.sum_le_sum fun r _ => ?_).trans_eq (by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hcard])
    revert r; rw [← hl0_s]; intro r _; rw [customActivations_succ_eq]; simp only [show l0.val < cfg.depth by simp [l0, hcd], ↓reduceIte, σ, hc1]; unfold tanhScaled
    rw [ite_eq_right_iff.mpr fun h => absurd h hc.ne', ← sq_abs, abs_mul, abs_inv, abs_of_pos hc]; exact pow_le_pow_left₀ (by positivity) (mul_le_of_le_one_right (inv_pos.mpr hc).le (abs_tanh_le_one _)) 2
  have hW_step : ∀ n : ℕ, Real.sqrt (∑ o, ∑ r, (customCESGDTraj setting σ σ' θ_ref n l1).W o r ^ 2) ≤ normW₂_ref + (n : ℝ) * setting.opt.η * Real.sqrt (2 * (m : ℝ)) * c⁻¹ := fun n => by
    let w : ℕ → EuclideanSpace ℝ (Fin (cfg.widths l1.succ) × Fin (cfg.widths l1.castSucc)) := fun k => WithLp.toLp 2 fun p => (customCESGDTraj setting σ σ' θ_ref k l1).W p.1 p.2
    have hw_norm : ∀ k, ‖w k‖ = Real.sqrt (∑ o, ∑ r, (customCESGDTraj setting σ σ' θ_ref k l1).W o r ^ 2) := fun k => by rw [← Real.sqrt_sq (norm_nonneg _), euclidSpace_norm_sq_eq_sum, Fintype.sum_prod_type]
    rw [← hw_norm n]; induction n with | zero => rw [hw_norm 0]; simp [cfg, customCESGDTraj, normW₂_ref, l1] | succ k ih =>
      set ϑ := customCESGDTraj setting σ σ' θ_ref k; set B := setting.opt.batches k
      let gE : Fin setting.opt.batchSize → EuclideanSpace ℝ (Fin (cfg.widths l1.succ) × Fin (cfg.widths l1.castSucc)) := fun j => WithLp.toLp 2 fun p => (customSampleCEGrad setting σ σ' (B j) ϑ l1).W p.1 p.2
      have hgk : ∀ j, ‖gE j‖ ≤ Real.sqrt (2 * (m : ℝ)) * c⁻¹ := fun j => euclid_norm_le_of_sq_sum (gE j) (by positivity) (by
        rw [Fintype.sum_prod_type]; dsimp [gE, customSampleCEGrad, cfg, X, Y]
        have hs1 : ∀ o, customBackpropSensitivities setting.model σ σ' ϑ (setting.data.X (B j)) (vanillaCELogitGrad (customLogits setting.model σ ϑ (setting.data.X (B j))) (setting.data.Y (B j))) l1 o = vanillaCELogitGrad (customLogits setting.model σ ϑ (setting.data.X (B j))) (setting.data.Y (B j)) o := fun _ => by unfold customBackpropSensitivities; rw [Fin.reverseInduction_last]
        simp_rw [hs1]; exact (outer_sq_le _ _ (vanillaCELogitGrad_sq_sum_le_two _ _) (hh_cap ϑ (X (B j))) (by positivity)).trans_eq (by rw [mul_pow, Real.sq_sqrt (by positivity)]; ring))
      have hw_rec : w (k + 1) = w k - setting.opt.η • ((setting.opt.batchSize : ℝ)⁻¹ • ∑ j, gE j) := by ext ⟨o, r⟩; simp only [w, gE, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul, euclid_sum_apply]; rfl
      have hη_avg : ‖setting.opt.η • ((setting.opt.batchSize : ℝ)⁻¹ • ∑ j, gE j)‖ ≤ setting.opt.η * (Real.sqrt (2 * (m : ℝ)) * c⁻¹) := by rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]; exact mul_le_mul_of_nonneg_left (batchAvg_norm_le hm_pos gE (by positivity) hgk) hη
      rw [hw_rec]; exact ((norm_sub_le (w k) _).trans (add_le_add ih hη_avg)).trans_eq (by push_cast; ring)
  have hdiff_row : ∀ o, |f₁ o - f₂ o| ≤ 2 * Real.sqrt (m : ℝ) * c⁻¹ * Real.sqrt (∑ r, (θ_tilde l1).W o r ^ 2) := fun o => by
    have hlog : ∀ x, customLogits cfg σ θ_tilde x o = ((θ_tilde l1).W o ⬝ᵥ customActivations cfg σ θ_tilde x l1.castSucc) + biasFactor cfg * (θ_tilde l1).b o := fun x => by unfold customLogits; change customActivations cfg σ θ_tilde x l1.succ o = _; rw [customActivations_succ_eq]; simp [show ¬ l1.val < cfg.depth by simp [l1], customPreactivations]
    have hf1 : f₁ o = vanillaLogits setting.model (tanhLayerwiseCESGDTraj setting cFun (dinhScaleParams setting.model cFun θ_ref) t) (X u₁) o := rfl; have hf2 : f₂ o = vanillaLogits setting.model (tanhLayerwiseCESGDTraj setting cFun (dinhScaleParams setting.model cFun θ_ref) t) (X u₂) o := rfl
    rw [hf1, hf2, hlog_t (X u₁), hlog_t (X u₂), hlog, hlog, show ((θ_tilde l1).W o ⬝ᵥ customActivations cfg σ θ_tilde (X u₁) l1.castSucc) + biasFactor cfg * (θ_tilde l1).b o - (((θ_tilde l1).W o ⬝ᵥ customActivations cfg σ θ_tilde (X u₂) l1.castSucc) + biasFactor cfg * (θ_tilde l1).b o) = ∑ r, (θ_tilde l1).W o r * (customActivations cfg σ θ_tilde (X u₁) l1.castSucc r - customActivations cfg σ θ_tilde (X u₂) l1.castSucc r) by dsimp [dotProduct]; simp_rw [mul_sub, Finset.sum_sub_distrib]; ring]
    have hh_diff : ∑ r, (customActivations cfg σ θ_tilde (X u₁) l1.castSucc r - customActivations cfg σ θ_tilde (X u₂) l1.castSucc r) ^ 2 ≤ 4 * (m : ℝ) * c⁻¹ ^ 2 :=
      (Finset.sum_le_sum fun r _ => le_of_eq (by ring : (customActivations cfg σ θ_tilde (X u₁) l1.castSucc r - customActivations cfg σ θ_tilde (X u₂) l1.castSucc r) ^ 2 = (customActivations cfg σ θ_tilde (X u₁) l1.castSucc r + (-customActivations cfg σ θ_tilde (X u₂) l1.castSucc r)) ^ 2)).trans ((sum_two_sq_le Finset.univ _ _ (hh_cap θ_tilde (X u₁)) (by simpa using hh_cap θ_tilde (X u₂))).trans_eq (by ring))
    have hcs := (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun r => (θ_tilde l1).W o r) (fun r => customActivations cfg σ θ_tilde (X u₁) l1.castSucc r - customActivations cfg σ θ_tilde (X u₂) l1.castSucc r)).trans (mul_le_mul_of_nonneg_left hh_diff (Finset.sum_nonneg fun _ _ => sq_nonneg _))
    have hrt := Real.sqrt_le_sqrt hcs; rw [Real.sqrt_sq_eq_abs, Real.sqrt_mul (Finset.sum_nonneg fun _ _ => sq_nonneg _), Real.sqrt_mul (by positivity), Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 4), show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num), Real.sqrt_sq (inv_pos.mpr hc).le] at hrt; exact hrt.trans_eq (by ring)
  have hsum_rows : Real.sqrt (∑ r, (θ_tilde l1).W (Y u₁) r ^ 2) + Real.sqrt (∑ r, (θ_tilde l1).W (Y u₂) r ^ 2) ≤ Real.sqrt 2 * Real.sqrt (∑ o, ∑ r, (θ_tilde l1).W o r ^ 2) := by
    have hdisj : ∑ o ∈ ({Y u₁, Y u₂} : Finset _), ∑ r, (θ_tilde l1).W o r ^ 2 ≤ ∑ o, ∑ r, (θ_tilde l1).W o r ^ 2 := Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun o _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    rw [Finset.sum_pair hy] at hdisj; set a := Real.sqrt (∑ r, (θ_tilde l1).W (Y u₁) r ^ 2); set b := Real.sqrt (∑ r, (θ_tilde l1).W (Y u₂) r ^ 2); set S := Real.sqrt (∑ o, ∑ r, (θ_tilde l1).W o r ^ 2)
    have ha : a ^ 2 = ∑ r, (θ_tilde l1).W (Y u₁) r ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    have hb : b ^ 2 = ∑ r, (θ_tilde l1).W (Y u₂) r ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)
    have hS : S ^ 2 = ∑ o, ∑ r, (θ_tilde l1).W o r ^ 2 := Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
    refine le_of_sq_le_sq ?_ (by positivity); rw [mul_pow, Real.sq_sqrt (by norm_num), hS]; nlinarith [sq_nonneg (a - b)]
  have hsq2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have h2m : Real.sqrt (m : ℝ) * Real.sqrt 2 * Real.sqrt (2 * (m : ℝ)) = 2 * (m : ℝ) := by rw [Real.sqrt_mul (by norm_num)]; calc Real.sqrt (m : ℝ) * Real.sqrt 2 * (Real.sqrt 2 * Real.sqrt (m : ℝ)) = (Real.sqrt 2 * Real.sqrt 2) * (Real.sqrt (m : ℝ) * Real.sqrt (m : ℝ)) := by ring
      _ = 2 * (m : ℝ) := by rw [hsq2, Real.mul_self_sqrt (Nat.cast_nonneg m)]
  have hm_sum : m₁ + m₂ ≤ 2 * Real.sqrt (m : ℝ) * c⁻¹ * Real.sqrt 2 * (normW₂_ref + (t : ℝ) * setting.opt.η * Real.sqrt (2 * (m : ℝ)) * c⁻¹) :=
    calc m₁ + m₂ = (f₁ (Y u₁) - f₂ (Y u₁)) - (f₁ (Y u₂) - f₂ (Y u₂)) := by dsimp [m₁, m₂]; ring
      _ ≤ |f₁ (Y u₁) - f₂ (Y u₁)| + |f₁ (Y u₂) - f₂ (Y u₂)| := by linarith [le_abs_self (f₁ (Y u₁) - f₂ (Y u₁)), neg_le_abs (f₁ (Y u₂) - f₂ (Y u₂))]
      _ ≤ 2 * Real.sqrt (m : ℝ) * c⁻¹ * (Real.sqrt (∑ r, (θ_tilde l1).W (Y u₁) r ^ 2) + Real.sqrt (∑ r, (θ_tilde l1).W (Y u₂) r ^ 2)) := by linarith [hdiff_row (Y u₁), hdiff_row (Y u₂)]
      _ ≤ 2 * Real.sqrt (m : ℝ) * c⁻¹ * (Real.sqrt 2 * Real.sqrt (∑ o, ∑ r, (θ_tilde l1).W o r ^ 2)) := mul_le_mul_of_nonneg_left hsum_rows (by positivity)
      _ ≤ 2 * Real.sqrt (m : ℝ) * c⁻¹ * Real.sqrt 2 * (normW₂_ref + (t : ℝ) * setting.opt.η * Real.sqrt (2 * (m : ℝ)) * c⁻¹) := (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (hW_step t) (Real.sqrt_nonneg 2)) (by positivity)).trans_eq (by ring)
  have hceil : min m₁ m₂ ≤ 2 * Real.sqrt (m : ℝ) * normW₂_ref / c + 2 * Real.sqrt 2 * (m : ℝ) * setting.opt.η * (t : ℝ) / c ^ 2 := by
    have h1 := div_le_div_of_nonneg_right ((by linarith [min_le_left m₁ m₂, min_le_right m₁ m₂] : 2 * min m₁ m₂ ≤ m₁ + m₂).trans hm_sum) (by norm_num : (0 : ℝ) ≤ 2)
    have heq : 2 * Real.sqrt (m : ℝ) * c⁻¹ * Real.sqrt 2 * (normW₂_ref + (t : ℝ) * setting.opt.η * Real.sqrt (2 * (m : ℝ)) * c⁻¹) / 2 = Real.sqrt 2 * (Real.sqrt (m : ℝ) * normW₂_ref / c) + 2 * ((m : ℝ) * setting.opt.η * (t : ℝ) / c ^ 2) := by
      rw [show 2 * Real.sqrt (m : ℝ) * c⁻¹ * Real.sqrt 2 * (normW₂_ref + (t : ℝ) * setting.opt.η * Real.sqrt (2 * (m : ℝ)) * c⁻¹) / 2 = (Real.sqrt (m : ℝ) * Real.sqrt 2 * normW₂_ref) * c⁻¹ + (t : ℝ) * setting.opt.η * (Real.sqrt (m : ℝ) * Real.sqrt 2 * Real.sqrt (2 * (m : ℝ))) * c⁻¹ ^ 2 by ring, h2m, inv_pow]; ring
    rw [heq] at h1; have hrt2_1 : (1 : ℝ) ≤ Real.sqrt 2 := by rw [← Real.sqrt_one]; exact Real.sqrt_le_sqrt (by norm_num)
    have hrt2_2 : Real.sqrt 2 ≤ 2 := by nlinarith [Real.sqrt_nonneg 2, hsq2]
    have h_a : Real.sqrt 2 * (Real.sqrt (m : ℝ) * normW₂_ref / c) ≤ 2 * Real.sqrt (m : ℝ) * normW₂_ref / c := (mul_le_mul_of_nonneg_right hrt2_2 (by positivity)).trans_eq (by ring)
    have h_b : 2 * ((m : ℝ) * setting.opt.η * (t : ℝ) / c ^ 2) ≤ 2 * Real.sqrt 2 * (m : ℝ) * setting.opt.η * (t : ℝ) / c ^ 2 := (mul_le_mul_of_nonneg_right (by linarith : (2 : ℝ) ≤ 2 * Real.sqrt 2) (by positivity)).trans_eq (by ring)
    linarith
  refine ⟨hceil, fun {γ₀} hη_pos hm₁ hm₂ => ?_⟩; have hm_pos_r : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm; have hden : 0 < 2 * Real.sqrt 2 * (m : ℝ) * setting.opt.η := by positivity
  have hmul := mul_le_mul_of_nonneg_right ((le_min hm₁ hm₂).trans hceil) (sq_nonneg c)
  rw [show (2 * Real.sqrt (m : ℝ) * normW₂_ref / c + 2 * Real.sqrt 2 * (m : ℝ) * setting.opt.η * (t : ℝ) / c ^ 2) * c ^ 2 = 2 * c * Real.sqrt (m : ℝ) * normW₂_ref + (2 * Real.sqrt 2 * (m : ℝ) * setting.opt.η) * (t : ℝ) by field_simp [hc.ne']] at hmul
  rw [div_le_iff₀ hden]; linarith

end
end
end Paper.CoherentFitting
