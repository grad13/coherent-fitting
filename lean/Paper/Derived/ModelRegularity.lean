module

public import Paper.Math.Core.Base
public import Paper.Math.VanillaBounds.SubspaceGeometry
public import Mathlib.Analysis.InnerProductSpace.Calculus
import Mathlib.Tactic

/-!
# Paper.Derived.ModelRegularity — Layer-2 MLP Fréchet Differentiability & Smoothness Preliminaries

Lifts `BackpropCorrectness` and `LipschitzBounds` to Layer-2 regularity on `VanillaParamSpace`
(unconditional for `.tanh`; under `VanillaSmoothAt` / `VanillaPairSmooth` for `.relu`):
1. Coordinate-to-Fréchet lift (`euclidBasis`, `hasFDerivAt_innerSL_of_differentiableAt_and_coord_deriv`).
2. Exact `HasFDerivAt` & gradients for `vanillaLogits`, `vanillaSubsetMargin`,
   `symmetricSplitCoarsePerturb`, and `stageMarginObsRaw`.
3. Activation-derivative Lipschitzness, `VanillaPairSmooth`, preactivation ball Lipschitzness,
   and segment-to-pair smoothness lift (`vanillaPairSmooth_of_segment_smooth`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Euclidean Basis & Coordinate-to-Fréchet Lifting -/

def euclidBasis {ι : Type*} [Fintype ι] [DecidableEq ι] (i : ι) : EuclideanSpace ℝ ι :=
  WithLp.toLp 2 (Pi.single i (1 : ℝ))

lemma euclid_sum_apply {ι κ : Type*} [Fintype ι] (s : Finset κ)
    (f : κ → EuclideanSpace ℝ ι) (i : ι) : (∑ k ∈ s, f k) i = ∑ k ∈ s, f k i := by
  induction s using Finset.cons_induction with
  | empty => simp
  | cons a s _ ih => rw [Finset.sum_cons, PiLp.add_apply, ih, Finset.sum_cons]

lemma inner_euclidBasis_left {ι : Type*} [Fintype ι] [DecidableEq ι] (i : ι)
    (v : EuclideanSpace ℝ ι) : inner ℝ (euclidBasis i) v = v i := by
  rw [PiLp.inner_apply, Finset.sum_eq_single i]
  · change v i * (Pi.single (M := fun _ => ℝ) i (1 : ℝ) i) = v i; simp
  · intro j _ hj; change v j * (Pi.single (M := fun _ => ℝ) i (1 : ℝ) j) = 0
    simp [Pi.single_eq_of_ne hj]
  · intro hi; exact absurd (Finset.mem_univ i) hi

lemma euclid_eq_sum_smul_basis {ι : Type*} [Fintype ι] [DecidableEq ι]
    (v : EuclideanSpace ℝ ι) : v = ∑ i : ι, (v i) • euclidBasis i := by
  ext j; rw [euclid_sum_apply, Finset.sum_eq_single j]
  · change v j = v j * (Pi.single (M := fun _ => ℝ) j (1 : ℝ) j); simp
  · intro i _ hij; change v i * (Pi.single (M := fun _ => ℝ) i (1 : ℝ) j) = 0
    simp [Pi.single_eq_of_ne (Ne.symm hij)]
  · intro hj; exact absurd (Finset.mem_univ j) hj

lemma hasFDerivAt_coord {ι : Type*} [Fintype ι] [DecidableEq ι] (i : ι)
    (v : EuclideanSpace ℝ ι) :
    HasFDerivAt (fun w : EuclideanSpace ℝ ι => w i) (innerSL ℝ (euclidBasis i)) v := by
  have h : (fun w : EuclideanSpace ℝ ι => w i) = ⇑(innerSL ℝ (euclidBasis i)) := by
    ext w; exact (inner_euclidBasis_left i w).symm
  rw [h]; exact (innerSL ℝ (euclidBasis i)).hasFDerivAt

theorem hasFDerivAt_innerSL_of_differentiableAt_and_coord_deriv
    {ι : Type*} [Fintype ι] [DecidableEq ι] {f : EuclideanSpace ℝ ι → ℝ} {v g : EuclideanSpace ℝ ι}
    (hdiff : DifferentiableAt ℝ f v)
    (hcoord : ∀ i : ι, HasDerivAt (fun t : ℝ => f (v + t • euclidBasis i)) (g i) 0) :
    HasFDerivAt f (innerSL ℝ g) v := by
  obtain ⟨L, hL⟩ := hdiff
  have hLeq : L = innerSL ℝ g := by
    ext w
    have hLi : ∀ i : ι, L (euclidBasis i) = g i := fun i =>
      ((by simpa using hL : HasFDerivAt f L (v + (0 : ℝ) • euclidBasis i)).comp_hasDerivAt (0 : ℝ)
        (by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (euclidBasis i)).const_add v)).unique (hcoord i)
    calc L w = L (∑ i : ι, (w i) • euclidBasis i) := by rw [← euclid_eq_sum_smul_basis w]
      _ = ∑ i : ι, w i * g i := by
          rw [map_sum]; exact Finset.sum_congr rfl fun i _ => by rw [map_smul, smul_eq_mul, hLi]
      _ = innerSL ℝ g w := by rw [innerSL_apply_apply, PiLp.inner_apply]; exact Finset.sum_congr rfl fun _ _ => rfl
  rwa [hLeq] at hL

lemma euclidToVanillaParams_add_smul_basis {cfg : VanillaModelConfig}
    (v : VanillaParamSpace cfg) (coord : VanillaParamIdx cfg) (t : ℝ) :
    euclidToVanillaParams (v + t • euclidBasis coord) =
      vanillaPerturbParam (euclidToVanillaParams v) coord t := by
  funext i; dsimp [euclidToVanillaParams, vanillaPerturbParam, euclidBasis]; congr 1
  · ext r c
    change v ⟨i, Sum.inl (r, c)⟩ + t * (Pi.single (M := fun _ => ℝ) coord (1 : ℝ) ⟨i, Sum.inl (r, c)⟩) =
      v ⟨i, Sum.inl (r, c)⟩ + if coord = ⟨i, Sum.inl (r, c)⟩ then t else 0
    rw [Pi.single_apply]; split_ifs <;> simp_all
  · ext r
    change v ⟨i, Sum.inr r⟩ + t * (Pi.single (M := fun _ => ℝ) coord (1 : ℝ) ⟨i, Sum.inr r⟩) =
      v ⟨i, Sum.inr r⟩ + if coord = ⟨i, Sum.inr r⟩ then t else 0
    rw [Pi.single_apply]; split_ifs <;> simp_all

/-! ## Section 2: `HasFDerivAt` & Explicit Gradients for Logits, Margins & Coarse Perturbation -/

def vanillaLogitGrad (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) (c : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) :
    VanillaParamSpace cfg :=
  vanillaParamsToEuclid (vanillaBackpropGrad cfg θ x (Pi.single c 1))

def vanillaSubsetMarginGrad (setting : VanillaSetting)
    (pool : Finset (Fin setting.data.n_samples))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (θ : VanillaParams setting.model) : VanillaParamSpace setting.model :=
  (pool.card : ℝ)⁻¹ • ∑ u ∈ pool,
    (vanillaLogitGrad setting.model θ (setting.data.X u) c_pos -
      vanillaLogitGrad setting.model θ (setting.data.X u) c_neg)

theorem differentiableAt_vanillaActivations {cfg : VanillaModelConfig}
    (v : VanillaParamSpace cfg) (x : Fin (cfg.widths 0) → ℝ)
    (hs : VanillaSmoothAt cfg (euclidToVanillaParams v) x) :
    ∀ (k : Fin (cfg.depth + 2)) (r : Fin (cfg.widths k)),
      DifferentiableAt ℝ
        (fun w : VanillaParamSpace cfg => vanillaActivations cfg (euclidToVanillaParams w) x k r) v := by
  intro k; refine Fin.induction (fun r => differentiableAt_const (x r)) (fun i ih r => ?_) k
  have hpre : DifferentiableAt ℝ
      (fun w : VanillaParamSpace cfg => vanillaPreactivations cfg (euclidToVanillaParams w) x i r) v := by
    have hW : ∀ c, DifferentiableAt ℝ (fun w : VanillaParamSpace cfg => (euclidToVanillaParams w i).W r c) v :=
      fun c => by convert (hasFDerivAt_coord ⟨i, Sum.inl (r, c)⟩ v).differentiableAt using 1; rfl
    have hb₀ : DifferentiableAt ℝ (fun w : VanillaParamSpace cfg => (euclidToVanillaParams w i).b r) v := by
      convert (hasFDerivAt_coord ⟨i, Sum.inr r⟩ v).differentiableAt using 1; rfl
    have hb : DifferentiableAt ℝ (fun w : VanillaParamSpace cfg => biasFactor cfg * (euclidToVanillaParams w i).b r) v :=
      hb₀.const_mul (biasFactor cfg)
    exact (DifferentiableAt.fun_sum fun c _ => (hW c).mul (ih c)).add hb
  have hfun : (fun w : VanillaParamSpace cfg =>
      vanillaActivations cfg (euclidToVanillaParams w) x i.succ r) =
    fun w => if i.val < cfg.depth then
        cfg.activation.eval (vanillaPreactivations cfg (euclidToVanillaParams w) x i r)
      else vanillaPreactivations cfg (euclidToVanillaParams w) x i r := by
    funext w; exact vanillaActivations_succ_eq cfg (euclidToVanillaParams w) x i r
  rw [hfun]; split_ifs with hi
  · exact (hasDerivAt_vanillaAct_of_smooth hs i hi r).differentiableAt.comp v hpre
  · exact hpre

theorem hasFDerivAt_vanillaLogits (cfg : VanillaModelConfig)
    (v : VanillaParamSpace cfg) (x : Fin (cfg.widths 0) → ℝ)
    (c : Fin (cfg.widths (Fin.last (cfg.depth + 1))))
    (hs : VanillaSmoothAt cfg (euclidToVanillaParams v) x) :
    HasFDerivAt (fun w => vanillaLogits cfg (euclidToVanillaParams w) x c)
      (innerSL ℝ (vanillaLogitGrad cfg (euclidToVanillaParams v) x c)) v := by
  refine hasFDerivAt_innerSL_of_differentiableAt_and_coord_deriv
    (differentiableAt_vanillaActivations v x hs (Fin.last (cfg.depth + 1)) c) fun coord => ?_
  have hfun : (fun t : ℝ => vanillaLogits cfg (euclidToVanillaParams (v + t • euclidBasis coord)) x c) =
      fun t => vanillaActivations cfg (vanillaPerturbParam (euclidToVanillaParams v) coord t)
        x (Fin.last (cfg.depth + 1)) c := by
    funext t; rw [euclidToVanillaParams_add_smul_basis]; rfl
  rw [hfun]
  refine (hasDerivAt_vanillaActivations_perturb cfg (euclidToVanillaParams v) x coord hs
    (Fin.last (cfg.depth + 1)) c).congr_deriv ?_
  have hadj := vanillaBackpropGrad_adjoint_eq cfg (euclidToVanillaParams v) x (Pi.single c 1) coord
  rw [Finset.sum_eq_single c] at hadj
  · simpa [vanillaLogitGrad] using hadj
  · intro c' _ hc'; simp [Pi.single_eq_of_ne hc']
  · intro hc; exact absurd (Finset.mem_univ c) hc

theorem hasFDerivAt_vanillaSubsetMargin (setting : VanillaSetting)
    (pool : Finset (Fin setting.data.n_samples))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (v : VanillaParamSpace setting.model)
    (hs : ∀ u ∈ pool, VanillaSmoothAt setting.model (euclidToVanillaParams v) (setting.data.X u)) :
    HasFDerivAt (fun w => vanillaSubsetMargin setting pool c_pos c_neg (euclidToVanillaParams w))
      (innerSL ℝ (vanillaSubsetMarginGrad setting pool c_pos c_neg (euclidToVanillaParams v))) v := by
  have hmul := (HasFDerivAt.fun_sum fun u hu =>
    (hasFDerivAt_vanillaLogits setting.model v (setting.data.X u) c_pos (hs u hu)).sub
      (hasFDerivAt_vanillaLogits setting.model v (setting.data.X u) c_neg (hs u hu))).const_mul (pool.card : ℝ)⁻¹
  have hfun : (fun w => vanillaSubsetMargin setting pool c_pos c_neg (euclidToVanillaParams w)) =
      fun w => (pool.card : ℝ)⁻¹ * ∑ u ∈ pool,
        (vanillaLogits setting.model (euclidToVanillaParams w) (setting.data.X u) c_pos -
          vanillaLogits setting.model (euclidToVanillaParams w) (setting.data.X u) c_neg) := by
    funext w; unfold vanillaSubsetMargin; rw [div_eq_inv_mul]
  rw [hfun]; convert hmul using 1; ext h
  simp only [innerSL_apply_apply, vanillaSubsetMarginGrad, _root_.smul_apply, _root_.sum_apply,
    _root_.sub_apply, inner_smul_left, sum_inner, inner_sub_left, starRingEnd_apply, star_trivial,
    smul_eq_mul]

def coarsePerturbGradW {W V : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (act : VanillaActivation) (w_bar : W) (u_coarse v₀ Δv : V) (dw x : W) : W :=
  (inner ℝ u_coarse ((1 / 2 : ℝ) • v₀ + Δv) * act.deriv (inner ℝ (w_bar + dw) x) -
    inner ℝ u_coarse ((1 / 2 : ℝ) • v₀ - Δv) * act.deriv (inner ℝ (w_bar - dw) x)) • x

theorem hasFDerivAt_symmetricSplitCoarsePerturb {W V : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W] [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (act : VanillaActivation) (w_bar : W) (u_coarse v₀ Δv : V) (dw x : W)
    (hs : act = .tanh ∨ (inner ℝ (w_bar + dw) x ≠ 0 ∧ inner ℝ (w_bar - dw) x ≠ 0)) :
    HasFDerivAt (fun d => symmetricSplitCoarsePerturb act w_bar u_coarse v₀ Δv d x)
      (innerSL ℝ (coarsePerturbGradW act w_bar u_coarse v₀ Δv dw x)) dw := by
  let α₁ := inner ℝ u_coarse ((1 / 2 : ℝ) • v₀ + Δv)
  let α₂ := inner ℝ u_coarse ((1 / 2 : ℝ) • v₀ - Δv)
  have hfun : (fun d => symmetricSplitCoarsePerturb act w_bar u_coarse v₀ Δv d x) = fun d =>
      α₁ * act.eval (inner ℝ (w_bar + d) x) + α₂ * act.eval (inner ℝ (w_bar - d) x) -
        inner ℝ u_coarse v₀ * act.eval (inner ℝ w_bar x) := by
    funext d; dsimp only [symmetricSplitCoarsePerturb, α₁, α₂]
    rw [inner_sub_right, inner_add_right, inner_smul_right, inner_smul_right, inner_smul_right]; ring
  have hact_d : ∀ z : ℝ, (act = .tanh ∨ z ≠ 0) → HasDerivAt act.eval (act.deriv z) z := by
    intro z hz
    cases act with
    | tanh => exact vanillaActivation_deriv_spec.1 z
    | relu =>
      rcases hz with h | hne
      · exact absurd h (by decide)
      · exact vanillaActivation_deriv_spec.2 z hne
  have h1 : HasFDerivAt (fun d => inner ℝ (w_bar + d) x) (innerSL ℝ x) dw := by
    have : (fun d => inner ℝ (w_bar + d) x) = fun d => inner ℝ w_bar x + innerSL ℝ x d := by
      funext d; rw [inner_add_left, innerSL_apply_apply, real_inner_comm d x]
    rw [this]; exact (innerSL ℝ x).hasFDerivAt.const_add _
  have h2 : HasFDerivAt (fun d => inner ℝ (w_bar - d) x) (-innerSL ℝ x) dw := by
    have : (fun d => inner ℝ (w_bar - d) x) = fun d => inner ℝ w_bar x + -(innerSL ℝ x d) := by
      funext d; rw [inner_sub_left, innerSL_apply_apply, real_inner_comm d x, sub_eq_add_neg]
    rw [this]; exact (innerSL ℝ x).hasFDerivAt.neg.const_add (inner ℝ w_bar x)
  have htot := (((hact_d _ (hs.imp id And.left)).comp_hasFDerivAt dw h1).const_mul α₁).add
    (((hact_d _ (hs.imp id And.right)).comp_hasFDerivAt dw h2).const_mul α₂) |>.sub
    (hasFDerivAt_const (inner ℝ u_coarse v₀ * act.eval (inner ℝ w_bar x)) dw)
  rw [hfun]; convert htot using 1
  · rfl
  · ext h; simp only [coarsePerturbGradW, α₁, α₂, innerSL_apply_apply, _root_.sub_apply,
      _root_.add_apply, _root_.smul_apply, _root_.neg_apply, _root_.zero_apply,
      inner_smul_left, starRingEnd_apply, star_trivial, smul_eq_mul]; ring

def pairHalfDiffLift (setting : VanillaSetting) (j₁ j₂ : Fin (setting.model.widths 1))
    (y : VanillaInputEuclid setting) : VanillaParamSpace setting.model :=
  (1 / 2 : ℝ) • ∑ c : Fin (setting.model.widths 0),
    (y c) • (euclidBasis ⟨0, Sum.inl (j₁, c)⟩ - euclidBasis ⟨0, Sum.inl (j₂, c)⟩)

lemma inner_pairHalfDiffLift (setting : VanillaSetting) (j₁ j₂ : Fin (setting.model.widths 1))
    (y : VanillaInputEuclid setting) (v : VanillaParamSpace setting.model) :
    inner ℝ (pairHalfDiffLift setting j₁ j₂ y) v =
      inner ℝ y (vanillaFirstLayerPairHalfDiff setting j₁ j₂ (euclidToVanillaParams v)) := by
  unfold pairHalfDiffLift; rw [inner_smul_left, sum_inner]
  simp only [starRingEnd_apply, star_trivial, inner_smul_left, inner_sub_left, inner_euclidBasis_left]
  rw [PiLp.inner_apply, Finset.mul_sum]; refine Finset.sum_congr rfl fun c _ => ?_
  change (1 / 2 : ℝ) * (y c * (v ⟨0, Sum.inl (j₁, c)⟩ - v ⟨0, Sum.inl (j₂, c)⟩)) =
    (1 / 2 : ℝ) * (v ⟨0, Sum.inl (j₁, c)⟩ - v ⟨0, Sum.inl (j₂, c)⟩) * y c; ring

lemma pairHalfDiff_norm_le (setting : VanillaSetting) (j₁ j₂ : Fin (setting.model.widths 1))
    (w : VanillaParamSpace setting.model) :
    ‖vanillaFirstLayerPairHalfDiff setting j₁ j₂ (euclidToVanillaParams w)‖ ≤ ‖w‖ := by
  have hrow : ∀ j : Fin (setting.model.widths 1),
      ‖vanillaFirstLayerUnitWeight setting j (euclidToVanillaParams w)‖ ≤ ‖w‖ := fun j => by
    rw [← Real.sqrt_sq (norm_nonneg _), ← Real.sqrt_sq (norm_nonneg w)]
    refine Real.sqrt_le_sqrt ?_; rw [euclidSpace_norm_sq_eq_sum, euclidSpace_norm_sq_eq_sum]
    have hdef : ∀ c : Fin (setting.model.widths 0),
        (vanillaFirstLayerUnitWeight setting j (euclidToVanillaParams w)) c = w ⟨0, Sum.inl (j, c)⟩ :=
      fun _ => rfl
    simp_rw [hdef]
    have hinj : Function.Injective (fun c : Fin (setting.model.widths 0) =>
        (⟨0, Sum.inl (j, c)⟩ : VanillaParamIdx setting.model)) := fun _ _ h =>
      (Prod.ext_iff.mp (Sum.inl.inj (eq_of_heq (Sigma.mk.inj h).2))).2
    rw [← Finset.sum_image (f := fun idx => (w idx) ^ 2) (fun _ _ _ _ h => hinj h)]
    exact Finset.sum_le_univ_sum_of_nonneg fun _ => sq_nonneg _
  unfold vanillaFirstLayerPairHalfDiff
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
  linarith [(norm_sub_le _ _).trans (add_le_add (hrow j₁) (hrow j₂))]

lemma pairHalfDiffLift_norm_le (setting : VanillaSetting) (j₁ j₂ : Fin (setting.model.widths 1))
    (y : VanillaInputEuclid setting) : ‖pairHalfDiffLift setting j₁ j₂ y‖ ≤ ‖y‖ := by
  have hsq : ‖pairHalfDiffLift setting j₁ j₂ y‖ ^ 2 ≤ ‖y‖ * ‖pairHalfDiffLift setting j₁ j₂ y‖ := by
    rw [← real_inner_self_eq_norm_sq, inner_pairHalfDiffLift]
    exact (le_abs_self _).trans ((abs_real_inner_le_norm _ _).trans
      (mul_le_mul_of_nonneg_left (pairHalfDiff_norm_le setting j₁ j₂ _) (norm_nonneg y)))
  by_cases h0 : ‖pairHalfDiffLift setting j₁ j₂ y‖ = 0
  · rw [h0]; exact norm_nonneg y
  · have hpos : 0 < ‖pairHalfDiffLift setting j₁ j₂ y‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0)
    nlinarith

/-- Raw stage margin observable (definitionally equal to `arch.stageMarginObs s θ`). -/
def stageMarginObsRaw (setting : VanillaSetting) (pool : Finset (Fin setting.data.n_samples))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (w_bar : VanillaInputEuclid setting) (u_coarse v₀ Δv : VanillaOutputEuclid setting)
    (j₁ j₂ : Fin (setting.model.widths 1)) (θ : VanillaParams setting.model) : ℝ :=
  vanillaSubsetMargin setting pool c_pos c_neg θ +
    (∑ u : Fin setting.data.n_samples, symmetricSplitCoarsePerturb setting.model.activation w_bar
      u_coarse v₀ Δv (vanillaFirstLayerPairHalfDiff setting j₁ j₂ θ)
      (vanillaDatasetInputEuclid setting u)) / (setting.data.n_samples : ℝ)

def stageMarginObsRawGrad (setting : VanillaSetting) (pool : Finset (Fin setting.data.n_samples))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (w_bar : VanillaInputEuclid setting) (u_coarse v₀ Δv : VanillaOutputEuclid setting)
    (j₁ j₂ : Fin (setting.model.widths 1)) (θ : VanillaParams setting.model) :
    VanillaParamSpace setting.model :=
  vanillaSubsetMarginGrad setting pool c_pos c_neg θ +
    (setting.data.n_samples : ℝ)⁻¹ • ∑ u : Fin setting.data.n_samples,
      pairHalfDiffLift setting j₁ j₂ (coarsePerturbGradW setting.model.activation w_bar
        u_coarse v₀ Δv (vanillaFirstLayerPairHalfDiff setting j₁ j₂ θ)
        (vanillaDatasetInputEuclid setting u))

theorem hasFDerivAt_stageMarginObsRaw (setting : VanillaSetting)
    (pool : Finset (Fin setting.data.n_samples))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (w_bar : VanillaInputEuclid setting) (u_coarse v₀ Δv : VanillaOutputEuclid setting)
    (j₁ j₂ : Fin (setting.model.widths 1)) (v : VanillaParamSpace setting.model)
    (hs_pool : ∀ u ∈ pool, VanillaSmoothAt setting.model (euclidToVanillaParams v) (setting.data.X u))
    (hs_coarse : ∀ u : Fin setting.data.n_samples, setting.model.activation = .tanh ∨
      (inner ℝ (w_bar + vanillaFirstLayerPairHalfDiff setting j₁ j₂ (euclidToVanillaParams v))
          (vanillaDatasetInputEuclid setting u) ≠ 0 ∧
        inner ℝ (w_bar - vanillaFirstLayerPairHalfDiff setting j₁ j₂ (euclidToVanillaParams v))
          (vanillaDatasetInputEuclid setting u) ≠ 0)) :
    HasFDerivAt (fun w => stageMarginObsRaw setting pool c_pos c_neg w_bar u_coarse v₀ Δv j₁ j₂
        (euclidToVanillaParams w))
      (innerSL ℝ (stageMarginObsRawGrad setting pool c_pos c_neg w_bar u_coarse v₀ Δv j₁ j₂
        (euclidToVanillaParams v))) v := by
  let ΔwCLM : VanillaParamSpace setting.model →L[ℝ] VanillaInputEuclid setting :=
    LinearMap.toContinuousLinearMap
      { toFun := fun w => vanillaFirstLayerPairHalfDiff setting j₁ j₂ (euclidToVanillaParams w)
        map_add' := fun w₁ w₂ => by ext c; change (1 / 2 : ℝ) * ((w₁ ⟨0, Sum.inl (j₁, c)⟩ + w₂ ⟨0, Sum.inl (j₁, c)⟩) - (w₁ ⟨0, Sum.inl (j₂, c)⟩ + w₂ ⟨0, Sum.inl (j₂, c)⟩)) = (1 / 2 : ℝ) * (w₁ ⟨0, Sum.inl (j₁, c)⟩ - w₁ ⟨0, Sum.inl (j₂, c)⟩) + (1 / 2 : ℝ) * (w₂ ⟨0, Sum.inl (j₁, c)⟩ - w₂ ⟨0, Sum.inl (j₂, c)⟩); ring
        map_smul' := fun r w => by ext c; change (1 / 2 : ℝ) * (r * w ⟨0, Sum.inl (j₁, c)⟩ - r * w ⟨0, Sum.inl (j₂, c)⟩) = r * ((1 / 2 : ℝ) * (w ⟨0, Sum.inl (j₁, c)⟩ - w ⟨0, Sum.inl (j₂, c)⟩)); ring }
  have hcoarse : ∀ u, HasFDerivAt (fun w => symmetricSplitCoarsePerturb setting.model.activation
      w_bar u_coarse v₀ Δv (ΔwCLM w) (vanillaDatasetInputEuclid setting u))
      (innerSL ℝ (pairHalfDiffLift setting j₁ j₂ (coarsePerturbGradW setting.model.activation
        w_bar u_coarse v₀ Δv (ΔwCLM v) (vanillaDatasetInputEuclid setting u)))) v := fun u => by
    have hc := (hasFDerivAt_symmetricSplitCoarsePerturb setting.model.activation w_bar u_coarse v₀ Δv
      (ΔwCLM v) (vanillaDatasetInputEuclid setting u) (hs_coarse u)).comp v ΔwCLM.hasFDerivAt
    have hL : (innerSL ℝ (coarsePerturbGradW setting.model.activation w_bar u_coarse v₀ Δv (ΔwCLM v)
        (vanillaDatasetInputEuclid setting u))).comp ΔwCLM =
      innerSL ℝ (pairHalfDiffLift setting j₁ j₂ (coarsePerturbGradW setting.model.activation
        w_bar u_coarse v₀ Δv (ΔwCLM v) (vanillaDatasetInputEuclid setting u))) := by
      ext h; exact (inner_pairHalfDiffLift setting j₁ j₂ _ h).symm
    rwa [hL] at hc
  have htot := (hasFDerivAt_vanillaSubsetMargin setting pool c_pos c_neg v hs_pool).add
    ((HasFDerivAt.fun_sum (u := Finset.univ) fun u _ => hcoarse u).const_mul (setting.data.n_samples : ℝ)⁻¹)
  have hfun : (fun w => stageMarginObsRaw setting pool c_pos c_neg w_bar u_coarse v₀ Δv j₁ j₂
      (euclidToVanillaParams w)) = fun w => vanillaSubsetMargin setting pool c_pos c_neg
      (euclidToVanillaParams w) + (setting.data.n_samples : ℝ)⁻¹ * ∑ u,
      symmetricSplitCoarsePerturb setting.model.activation w_bar u_coarse v₀ Δv (ΔwCLM w)
        (vanillaDatasetInputEuclid setting u) := by
    funext w; unfold stageMarginObsRaw; rw [div_eq_inv_mul]; rfl
  rw [hfun]; convert htot using 1; ext h
  simp only [stageMarginObsRawGrad, innerSL_apply_apply, _root_.add_apply, _root_.smul_apply,
    _root_.sum_apply, inner_add_left, inner_smul_left, sum_inner, starRingEnd_apply, star_trivial,
    smul_eq_mul]; rfl

/-! ## Section 3: Activation-Derivative Lipschitzness & Segment-to-Pair Smoothness -/

def vanillaActDerivLip : VanillaActivation → ℝ | .relu => 0 | .tanh => 2

lemma vanillaActDerivLip_nonneg (act : VanillaActivation) : 0 ≤ vanillaActDerivLip act := by
  cases act <;> norm_num [vanillaActDerivLip]

def VanillaPairSmooth (cfg : VanillaModelConfig) (θ₁ θ₂ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) : Prop :=
  cfg.activation = .tanh ∨ ∀ (i : Fin (cfg.depth + 1)), i.val < cfg.depth →
    ∀ r : Fin (cfg.widths i.succ),
      0 < vanillaPreactivations cfg θ₁ x i r * vanillaPreactivations cfg θ₂ x i r

lemma vanillaPairSmooth_tanh (cfg : VanillaModelConfig) (h : cfg.activation = .tanh)
    (θ₁ θ₂ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) :
    VanillaPairSmooth cfg θ₁ θ₂ x := Or.inl h

lemma vanillaActivation_deriv_lip (act : VanillaActivation) (a b : ℝ)
    (hs : act = .tanh ∨ 0 < a * b) :
    |act.deriv a - act.deriv b| ≤ vanillaActDerivLip act * |a - b| := by
  cases act with
  | relu =>
    rcases hs with h | hab
    · exact absurd h (by decide)
    · dsimp [VanillaActivation.deriv, vanillaActDerivLip]
      rcases lt_or_gt_of_ne (left_ne_zero_of_mul hab.ne') with ha | ha
      · simp [not_lt.mpr ha.le, not_lt.mpr (by nlinarith : b < 0).le]
      · simp [ha, (by nlinarith : 0 < b)]
  | tanh =>
    have hbd : ∀ t : ℝ, |Real.tanh t| ≤ 1 := fun t => by
      have hc : Real.cosh t ≠ 0 := (Real.cosh_pos t).ne'
      have hpos : 0 < 1 - Real.tanh t ^ 2 := by
        rw [Real.tanh_eq_sinh_div_cosh, div_pow, one_sub_div (pow_ne_zero 2 hc)]
        exact div_pos (by linarith [Real.cosh_sq_sub_sinh_sq t]) (sq_pos_of_pos (Real.cosh_pos t))
      rw [abs_le]; constructor <;> nlinarith
    dsimp [VanillaActivation.deriv, vanillaActDerivLip]
    calc |(1 - Real.tanh a ^ 2) - (1 - Real.tanh b ^ 2)|
        = |Real.tanh b - Real.tanh a| * |Real.tanh b + Real.tanh a| := by rw [← abs_mul]; congr 1; ring
      _ ≤ |b - a| * 2 := mul_le_mul (vanillaActivation_eval_one_lipschitz .tanh b a)
          ((abs_add_le _ _).trans (by linarith [hbd b, hbd a])) (abs_nonneg _) (abs_nonneg _)
      _ = 2 * |a - b| := by rw [abs_sub_comm]; ring

lemma euclid_norm_le_of_sq_sum {ι : Type*} [Fintype ι]
    (v : EuclideanSpace ℝ ι) {C : ℝ} (hC : 0 ≤ C) (h : ∑ i, v i ^ 2 ≤ C ^ 2) : ‖v‖ ≤ C := by
  rw [← Real.sqrt_sq (norm_nonneg v), euclidSpace_norm_sq_eq_sum]
  exact (Real.sqrt_le_sqrt h).trans_eq (Real.sqrt_sq hC)

lemma toEuclid_ofEuclid {cfg : VanillaModelConfig} (v : VanillaParamSpace cfg) :
    vanillaParamsToEuclid (euclidToVanillaParams v) = v := by
  ext ⟨i, s⟩; cases s <;> rfl

lemma vanillaActLipCoeff_nonneg {R_par R_x : ℝ} (hRp : 0 ≤ R_par) (k : ℕ) :
    0 ≤ vanillaActLipCoeff R_par R_x k := by
  induction k with | zero => exact le_rfl | succ k ih => dsimp [vanillaActLipCoeff]; positivity

private lemma matVec_sq_sum_le {m n : ℕ} (W : Matrix (Fin m) (Fin n) ℝ) (v : Fin n → ℝ)
    {CW Cv : ℝ} (hW : ∑ r, ∑ c, W r c ^ 2 ≤ CW ^ 2) (hv : ∑ c, v c ^ 2 ≤ Cv ^ 2) :
    ∑ r, (∑ c, W r c * v c) ^ 2 ≤ (CW * Cv) ^ 2 :=
  ((Finset.sum_le_sum fun r _ => Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun c => W r c) v).trans_eq
    (Finset.sum_mul _ _ _).symm).trans
    ((mul_le_mul hW hv (Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg _)).trans_eq (by ring))

lemma vanillaPreactivations_diff_sq_sum_le {cfg : VanillaModelConfig}
    (θ₁ θ₂ : VanillaParams cfg) {R_par R_x : ℝ}
    (hθ₁ : ‖vanillaParamsToEuclid θ₁‖ ≤ R_par) (hθ₂ : ‖vanillaParamsToEuclid θ₂‖ ≤ R_par)
    (x : Fin (cfg.widths 0) → ℝ) (hx : ∑ c, x c ^ 2 ≤ R_x ^ 2) (i : Fin (cfg.depth + 1)) :
    ∑ r, (vanillaPreactivations cfg θ₁ x i r - vanillaPreactivations cfg θ₂ x i r) ^ 2 ≤
      (vanillaActLipCoeff R_par R_x (i.val + 1) * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖) ^ 2 := by
  have hRp : 0 ≤ R_par := (norm_nonneg _).trans hθ₁
  let Δ := ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖
  let h₁ := vanillaActivations cfg θ₁ x i.castSucc; let h₂ := vanillaActivations cfg θ₂ x i.castSucc
  let vA : EuclideanSpace ℝ (Fin (cfg.widths i.succ)) := WithLp.toLp 2 fun r => ∑ c, (θ₁ i).W r c * (h₁ c - h₂ c)
  let vW : EuclideanSpace ℝ (Fin (cfg.widths i.succ)) := WithLp.toLp 2 fun r => ∑ c, ((θ₁ i).W r c - (θ₂ i).W r c) * h₂ c
  let vb : EuclideanSpace ℝ (Fin (cfg.widths i.succ)) :=
    WithLp.toLp 2 fun r => biasFactor cfg * ((θ₁ i).b r - (θ₂ i).b r)
  have hA : ‖vA‖ ≤ R_par * (vanillaActLipCoeff R_par R_x i.val * Δ) := by
    have := vanillaActLipCoeff_nonneg (R_x := R_x) hRp i.val
    exact euclid_norm_le_of_sq_sum vA (by positivity)
      (matVec_sq_sum_le (θ₁ i).W (fun c => h₁ c - h₂ c) (vanillaParamsToEuclid_layer_sq_le θ₁ hθ₁ i).1
        (vanillaActivations_diff_sq_sum_le θ₁ θ₂ hθ₁ hθ₂ x hx i.castSucc))
  have hWb : ‖vW + vb‖ ≤ Δ * Real.sqrt (vanillaFwdSqBound R_par R_x i.val + 1) := by
    set dW := Real.sqrt (∑ r, ∑ c, ((θ₁ i).W r c - (θ₂ i).W r c) ^ 2)
    set db := Real.sqrt (∑ r, ((θ₁ i).b r - (θ₂ i).b r) ^ 2)
    have hdW_b : dW ^ 2 + db ^ 2 ≤ Δ ^ 2 := by
      rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _),
        Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
      have hfull : Δ ^ 2 = ∑ k : Fin (cfg.depth + 1),
          ((∑ r, ∑ c, ((θ₁ k).W r c - (θ₂ k).W r c) ^ 2) + ∑ r, ((θ₁ k).b r - (θ₂ k).b r) ^ 2) := by
        rw [euclidSpace_norm_sq_eq_sum, Fintype.sum_sigma]
        exact Finset.sum_congr rfl fun k _ => by rw [Fintype.sum_sum_type, Fintype.sum_prod_type]; rfl
      rw [hfull]
      exact Finset.single_le_sum (f := fun k => (∑ r, ∑ c, ((θ₁ k).W r c - (θ₂ k).W r c) ^ 2) +
        ∑ r, ((θ₁ k).b r - (θ₂ k).b r) ^ 2) (fun _ _ => by positivity) (Finset.mem_univ i)
    have hvW : ‖vW‖ ≤ dW * Real.sqrt (vanillaFwdSqBound R_par R_x i.val) :=
      euclid_norm_le_of_sq_sum vW (by positivity)
        (matVec_sq_sum_le ((θ₁ i).W - (θ₂ i).W) h₂
          (le_of_eq (Real.sq_sqrt (by positivity)).symm)
          ((vanillaActivations_sq_sum_le θ₂ hθ₂ x hx i.castSucc).trans_eq
            (Real.sq_sqrt (vanillaFwdSqBound_nonneg _ _ _)).symm))
    have hvb : ‖vb‖ ≤ db := euclid_norm_le_of_sq_sum vb (Real.sqrt_nonneg _) (by
      rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
      refine Finset.sum_le_sum fun r _ => ?_
      change (biasFactor cfg * ((θ₁ i).b r - (θ₂ i).b r)) ^ 2 ≤ _
      rw [mul_pow]; exact mul_le_of_le_one_left (sq_nonneg _) (biasFactor_sq_le_one cfg))
    have hcs : (dW * Real.sqrt (vanillaFwdSqBound R_par R_x i.val) + db) ^ 2 ≤
        (Δ * Real.sqrt (vanillaFwdSqBound R_par R_x i.val + 1)) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (add_nonneg (vanillaFwdSqBound_nonneg _ _ _) zero_le_one)]
      have hF := Real.sq_sqrt (vanillaFwdSqBound_nonneg R_par R_x i.val)
      nlinarith [sq_nonneg (dW - db * Real.sqrt (vanillaFwdSqBound R_par R_x i.val)),
        vanillaFwdSqBound_nonneg R_par R_x i.val]
    have hsum_le := (Real.sqrt_le_sqrt hcs).trans_eq (Real.sqrt_sq (by positivity))
    rw [Real.sqrt_sq (by positivity)] at hsum_le
    exact (norm_add_le vW vb).trans ((add_le_add hvW hvb).trans hsum_le)
  have htot_le : ‖vA + (vW + vb)‖ ≤ vanillaActLipCoeff R_par R_x (i.val + 1) * Δ :=
    (norm_add_le vA (vW + vb)).trans ((add_le_add hA hWb).trans_eq (by dsimp [vanillaActLipCoeff]; ring))
  have hsq := pow_le_pow_left₀ (norm_nonneg _) htot_le 2
  rw [euclidSpace_norm_sq_eq_sum] at hsq
  refine le_trans (le_of_eq (Finset.sum_congr rfl fun r _ => ?_)) hsq
  change (vanillaPreactivations cfg θ₁ x i r - vanillaPreactivations cfg θ₂ x i r) ^ 2 = (vA r + (vW r + vb r)) ^ 2
  dsimp [vanillaPreactivations, dotProduct, vA, vW, vb, h₁, h₂]
  simp only [mul_sub, sub_mul, Finset.sum_sub_distrib]; ring

theorem vanillaPairSmooth_of_segment_smooth {cfg : VanillaModelConfig}
    (v₁ v₂ : VanillaParamSpace cfg) (x : Fin (cfg.widths 0) → ℝ)
    (hseg : ∀ t ∈ Set.Icc (0 : ℝ) 1,
      VanillaSmoothAt cfg (euclidToVanillaParams ((1 - t) • v₁ + t • v₂)) x) :
    VanillaPairSmooth cfg (euclidToVanillaParams v₁) (euclidToVanillaParams v₂) x := by
  cases hact : cfg.activation with
  | tanh => exact Or.inl hact
  | relu =>
    right; intro i hi r
    let R_par := max ‖v₁‖ ‖v₂‖; let R_x := Real.sqrt (∑ c, x c ^ 2)
    let γ : ℝ → VanillaParamSpace cfg := fun t => (1 - t) • v₁ + t • v₂
    let f : ℝ → ℝ := fun t => vanillaPreactivations cfg (euclidToVanillaParams (γ t)) x i r
    have hγ_bd : ∀ t ∈ Set.Icc (0 : ℝ) 1, ‖γ t‖ ≤ R_par := fun t ht => by
      calc ‖γ t‖ ≤ ‖(1 - t) • v₁‖ + ‖t • v₂‖ := norm_add_le _ _
        _ = (1 - t) * ‖v₁‖ + t * ‖v₂‖ := by
            rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
              abs_of_nonneg (sub_nonneg.mpr ht.2), abs_of_nonneg ht.1]
        _ ≤ (1 - t) * R_par + t * R_par := add_le_add
            (mul_le_mul_of_nonneg_left (le_max_left _ _) (sub_nonneg.mpr ht.2))
            (mul_le_mul_of_nonneg_left (le_max_right _ _) ht.1)
        _ = R_par := by ring
    have hf_cont : ContinuousOn f (Set.Icc 0 1) := by
      have hRp : 0 ≤ R_par := (norm_nonneg v₁).trans (le_max_left _ _)
      let L := vanillaActLipCoeff R_par R_x (i.val + 1) * ‖v₂ - v₁‖
      have hL : 0 ≤ L := mul_nonneg (vanillaActLipCoeff_nonneg hRp _) (norm_nonneg _)
      refine (lipschitzOnWith_iff_dist_le_mul (K := ⟨L, hL⟩).mpr fun t₁ ht₁ t₂ ht₂ => ?_).continuousOn
      have hdiff := vanillaPreactivations_diff_sq_sum_le (euclidToVanillaParams (γ t₁))
        (euclidToVanillaParams (γ t₂)) (by simpa [toEuclid_ofEuclid] using hγ_bd t₁ ht₁)
        (by simpa [toEuclid_ofEuclid] using hγ_bd t₂ ht₂) x
        (by rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]) i
      have hpt := (Finset.single_le_sum (fun _ _ => sq_nonneg _) (Finset.mem_univ r)).trans hdiff
      have hγ_sub : γ t₁ - γ t₂ = (t₁ - t₂) • (v₂ - v₁) := by dsimp [γ]; module
      rw [toEuclid_ofEuclid, toEuclid_ofEuclid, hγ_sub, norm_smul, Real.norm_eq_abs] at hpt
      have hsqrt := Real.sqrt_le_sqrt hpt
      rw [Real.sqrt_sq_eq_abs, Real.sqrt_sq (mul_nonneg (vanillaActLipCoeff_nonneg hRp _)
        (mul_nonneg (abs_nonneg _) (norm_nonneg _)))] at hsqrt
      rw [Real.dist_eq, Real.dist_eq]; change |f t₁ - f t₂| ≤ L * |t₁ - t₂|; dsimp [f, L, R_x]; linarith
    have hne : ∀ t ∈ Set.Icc (0 : ℝ) 1, f t ≠ 0 := fun t ht => by
      rcases hseg t ht with htanh | hrel
      · rw [hact] at htanh; exact absurd htanh (by decide)
      · exact hrel i hi r
    have hf0 : f 0 = vanillaPreactivations cfg (euclidToVanillaParams v₁) x i r := by simp [f, γ]
    have hf1 : f 1 = vanillaPreactivations cfg (euclidToVanillaParams v₂) x i r := by simp [f, γ]
    rw [← hf0, ← hf1]
    rcases lt_or_gt_of_ne (hne 0 ⟨le_rfl, zero_le_one⟩) with h0 | h0 <;>
    rcases lt_or_gt_of_ne (hne 1 ⟨zero_le_one, le_rfl⟩) with h1 | h1
    · exact mul_pos_of_neg_of_neg h0 h1
    · obtain ⟨t, ht, hft⟩ := intermediate_value_Icc zero_le_one hf_cont ⟨h0.le, h1.le⟩; exact absurd hft (hne t ht)
    · obtain ⟨t, ht, hft⟩ := intermediate_value_Icc' zero_le_one hf_cont ⟨h1.le, h0.le⟩; exact absurd hft (hne t ht)
    · exact mul_pos h0 h1

end
end
end Paper.CoherentFitting
