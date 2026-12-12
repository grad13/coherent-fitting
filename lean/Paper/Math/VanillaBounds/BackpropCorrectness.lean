module

public import Paper.Vanilla.Optimizer
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic

/-!
# Paper.Math.VanillaBounds.BackpropCorrectness — Arbitrary-Depth Backpropagation Chain Rule

Proves that `vanillaBackpropGrad`, `vanillaSampleCEGrad`, and `vanillaMiniBatchCEGrad` compute
the **exact** coordinate partial derivatives (`HasDerivAt`) of the arbitrary-depth MLP forward
pass and multiclass softmax cross-entropy loss (`vanillaCELoss`), closing the Layer-0 trusted
computing base (TCB) for both `.tanh` (unconditionally everywhere) and `.relu` (at every
parameter point whose hidden pre-activations avoid the zero kink).
-/

namespace Paper.Vanilla

open Matrix
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Single-coordinate perturbation of `θ : VanillaParams cfg` along `coord : VanillaParamIdx cfg`
by scalar `t : ℝ` (`vanillaPerturbParam θ coord 0 = θ`). -/
def vanillaPerturbParam {cfg : VanillaModelConfig} (θ : VanillaParams cfg)
    (coord : VanillaParamIdx cfg) (t : ℝ) : VanillaParams cfg :=
  fun i =>
    { W := Matrix.of fun r c =>
        (θ i).W r c + if coord = ⟨i, Sum.inl (r, c)⟩ then t else 0
      b := fun r =>
        (θ i).b r + if coord = ⟨i, Sum.inr r⟩ then t else 0 }

@[simp] lemma vanillaPerturbParam_zero {cfg : VanillaModelConfig} (θ : VanillaParams cfg)
    (coord : VanillaParamIdx cfg) :
    vanillaPerturbParam θ coord 0 = θ := by
  funext i
  cases hθ : θ i with
  | mk W b =>
    dsimp [vanillaPerturbParam]
    congr 1
    · ext r c; simp [hθ]
    · ext r; simp [hθ]

lemma hasDerivAt_vanillaPerturbParam_W {cfg : VanillaModelConfig} (θ : VanillaParams cfg)
    (coord : VanillaParamIdx cfg) (i : Fin (cfg.depth + 1))
    (r : Fin (cfg.widths i.succ)) (c : Fin (cfg.widths i.castSucc)) :
    HasDerivAt (fun t : ℝ => (vanillaPerturbParam θ coord t i).W r c)
      (if coord = ⟨i, Sum.inl (r, c)⟩ then (1 : ℝ) else 0) 0 := by
  dsimp [vanillaPerturbParam]
  split_ifs
  · exact (hasDerivAt_id (0 : ℝ)).const_add ((θ i).W r c)
  · simpa using hasDerivAt_const (0 : ℝ) ((θ i).W r c)

lemma hasDerivAt_vanillaPerturbParam_b {cfg : VanillaModelConfig} (θ : VanillaParams cfg)
    (coord : VanillaParamIdx cfg) (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ)) :
    HasDerivAt (fun t : ℝ => (vanillaPerturbParam θ coord t i).b r)
      (if coord = ⟨i, Sum.inr r⟩ then (1 : ℝ) else 0) 0 := by
  dsimp [vanillaPerturbParam]
  split_ifs
  · exact (hasDerivAt_id (0 : ℝ)).const_add ((θ i).b r)
  · simpa using hasDerivAt_const (0 : ℝ) ((θ i).b r)

/-- Hidden-layer smoothness predicate at `(θ, x)`: holds unconditionally for `.tanh`, and
requires nonzero hidden pre-activations `vanillaPreactivations cfg θ x i r ≠ 0` (`i < cfg.depth`)
for `.relu`. -/
def VanillaSmoothAt (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) : Prop :=
  cfg.activation = .tanh ∨
    ∀ (i : Fin (cfg.depth + 1)), i.val < cfg.depth →
      ∀ r : Fin (cfg.widths i.succ), vanillaPreactivations cfg θ x i r ≠ 0

lemma vanillaSmoothAt_tanh (cfg : VanillaModelConfig) (h : cfg.activation = .tanh)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) :
    VanillaSmoothAt cfg θ x :=
  Or.inl h

lemma hasDerivAt_vanillaAct_of_smooth {cfg : VanillaModelConfig} {θ : VanillaParams cfg}
    {x : Fin (cfg.widths 0) → ℝ} (hs : VanillaSmoothAt cfg θ x)
    (i : Fin (cfg.depth + 1)) (hi : i.val < cfg.depth) (r : Fin (cfg.widths i.succ)) :
    HasDerivAt cfg.activation.eval
      (cfg.activation.deriv (vanillaPreactivations cfg θ x i r))
      (vanillaPreactivations cfg θ x i r) := by
  cases hact : cfg.activation with
  | tanh => exact vanillaActivation_deriv_spec.1 _
  | relu =>
    rcases hs with ht | hne
    · rw [hact] at ht; exact absurd ht (by decide)
    · exact vanillaActivation_deriv_spec.2 _ (hne i hi r)

/-- Forward-mode directional derivative `∂ h_k(x) / ∂ θ_{coord}` computed by forward recursion. -/
def vanillaForwardActDeriv (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) (coord : VanillaParamIdx cfg) :
    (k : Fin (cfg.depth + 2)) → Fin (cfg.widths k) → ℝ :=
  Fin.induction (fun _ => (0 : ℝ)) fun i dh_prev =>
    let daff : Fin (cfg.widths i.succ) → ℝ := fun r =>
      (∑ c : Fin (cfg.widths i.castSucc),
        ((θ i).W r c * dh_prev c +
          (if coord = ⟨i, Sum.inl (r, c)⟩ then (1 : ℝ) else 0) *
            vanillaActivations cfg θ x i.castSucc c)) +
      biasFactor cfg * (if coord = ⟨i, Sum.inr r⟩ then (1 : ℝ) else 0)
    if i.val < cfg.depth then
      fun r => cfg.activation.deriv (vanillaPreactivations cfg θ x i r) * daff r
    else daff

/-- Forward-mode pre-activation derivative `∂ z_i(x) / ∂ θ_{coord}`. -/
def vanillaForwardPreDeriv (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) (coord : VanillaParamIdx cfg)
    (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ)) : ℝ :=
  (∑ c : Fin (cfg.widths i.castSucc),
    ((θ i).W r c * vanillaForwardActDeriv cfg θ x coord i.castSucc c +
      (if coord = ⟨i, Sum.inl (r, c)⟩ then (1 : ℝ) else 0) *
        vanillaActivations cfg θ x i.castSucc c)) +
  biasFactor cfg * (if coord = ⟨i, Sum.inr r⟩ then (1 : ℝ) else 0)

lemma vanillaActivations_succ_eq (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ)) :
    vanillaActivations cfg θ x i.succ r =
      if i.val < cfg.depth then
        cfg.activation.eval (vanillaPreactivations cfg θ x i r)
      else vanillaPreactivations cfg θ x i r := by
  unfold vanillaActivations
  rw [Fin.induction_succ]
  split_ifs <;> rfl

lemma vanillaForwardActDeriv_succ_eq (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) (coord : VanillaParamIdx cfg)
    (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ)) :
    vanillaForwardActDeriv cfg θ x coord i.succ r =
      if i.val < cfg.depth then
        cfg.activation.deriv (vanillaPreactivations cfg θ x i r) *
          vanillaForwardPreDeriv cfg θ x coord i r
      else vanillaForwardPreDeriv cfg θ x coord i r := by
  unfold vanillaForwardActDeriv
  rw [Fin.induction_succ]
  split_ifs <;> rfl

/-- Exact forward-mode derivative of every layer activation along `vanillaPerturbParam θ coord t`
at `t = 0`. -/
theorem hasDerivAt_vanillaActivations_perturb (cfg : VanillaModelConfig)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) (coord : VanillaParamIdx cfg)
    (hs : VanillaSmoothAt cfg θ x) :
    ∀ (k : Fin (cfg.depth + 2)) (r : Fin (cfg.widths k)),
      HasDerivAt (fun t : ℝ => vanillaActivations cfg (vanillaPerturbParam θ coord t) x k r)
        (vanillaForwardActDeriv cfg θ x coord k r) 0 := by
  intro k
  refine Fin.induction ?_ ?_ k
  · intro r
    have hconst : (fun t : ℝ => vanillaActivations cfg (vanillaPerturbParam θ coord t) x 0 r) =
        fun _ => x r := by
      funext t; unfold vanillaActivations; simp
    rw [hconst]
    have h0 : vanillaForwardActDeriv cfg θ x coord 0 r = 0 := by
      unfold vanillaForwardActDeriv; simp
    rw [h0]
    exact hasDerivAt_const (0 : ℝ) (x r)
  · intro i ih r
    have hpre_deriv :
        HasDerivAt (fun t : ℝ => vanillaPreactivations cfg (vanillaPerturbParam θ coord t) x i r)
          (vanillaForwardPreDeriv cfg θ x coord i r) 0 := by
      have hterm : ∀ c : Fin (cfg.widths i.castSucc),
          HasDerivAt
            (fun t : ℝ =>
              (vanillaPerturbParam θ coord t i).W r c *
                vanillaActivations cfg (vanillaPerturbParam θ coord t) x i.castSucc c)
            ((θ i).W r c * vanillaForwardActDeriv cfg θ x coord i.castSucc c +
              (if coord = ⟨i, Sum.inl (r, c)⟩ then (1 : ℝ) else 0) *
                vanillaActivations cfg θ x i.castSucc c) 0 := by
        intro c
        have hmul := (hasDerivAt_vanillaPerturbParam_W θ coord i r c).mul (ih c)
        simp only [vanillaPerturbParam_zero] at hmul
        exact hmul.congr_deriv (by ring)
      have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun c _ => hterm c
      have htot := hsum.add ((hasDerivAt_vanillaPerturbParam_b θ coord i r).const_mul (biasFactor cfg))
      have hfun : (fun t : ℝ => vanillaPreactivations cfg (vanillaPerturbParam θ coord t) x i r) =
          fun t =>
            (∑ c : Fin (cfg.widths i.castSucc),
              (vanillaPerturbParam θ coord t i).W r c *
                vanillaActivations cfg (vanillaPerturbParam θ coord t) x i.castSucc c) +
            biasFactor cfg * (vanillaPerturbParam θ coord t i).b r := by
        funext t; rfl
      rw [hfun]
      exact htot
    have hfun_succ :
        (fun t : ℝ => vanillaActivations cfg (vanillaPerturbParam θ coord t) x i.succ r) =
          fun t =>
            if i.val < cfg.depth then
              cfg.activation.eval (vanillaPreactivations cfg (vanillaPerturbParam θ coord t) x i r)
            else vanillaPreactivations cfg (vanillaPerturbParam θ coord t) x i r := by
      funext t; exact vanillaActivations_succ_eq cfg (vanillaPerturbParam θ coord t) x i r
    rw [hfun_succ, vanillaForwardActDeriv_succ_eq]
    split_ifs with hi
    · have hact := hasDerivAt_vanillaAct_of_smooth hs i hi r
      have h0 : vanillaPreactivations cfg (vanillaPerturbParam θ coord 0) x i r =
          vanillaPreactivations cfg θ x i r := by rw [vanillaPerturbParam_zero]
      have hcomp : HasDerivAt
          (fun t : ℝ => cfg.activation.eval (vanillaPreactivations cfg (vanillaPerturbParam θ coord t) x i r))
          (cfg.activation.deriv (vanillaPreactivations cfg θ x i r) *
            vanillaForwardPreDeriv cfg θ x coord i r) 0 := by
        have hact' : HasDerivAt cfg.activation.eval
            (cfg.activation.deriv (vanillaPreactivations cfg θ x i r))
            (vanillaPreactivations cfg (vanillaPerturbParam θ coord 0) x i r) := by
          rw [h0]; exact hact
        exact hact'.comp (0 : ℝ) hpre_deriv
      exact hcomp
    · exact hpre_deriv

/-- Direct coordinate contribution of layer `i` to the reverse-mode inner product. -/
private def layerCoordContrib (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ)
    (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (coord : VanillaParamIdx cfg) (i : Fin (cfg.depth + 1)) : ℝ :=
  let δ := vanillaBackpropSensitivities cfg θ x δ_out
  let h := vanillaActivations cfg θ x
  (∑ r : Fin (cfg.widths i.succ),
    δ i r * ∑ c : Fin (cfg.widths i.castSucc),
      (if coord = ⟨i, Sum.inl (r, c)⟩ then (1 : ℝ) else 0) * h i.castSucc c) +
  (∑ r : Fin (cfg.widths i.succ),
    δ i r * (biasFactor cfg * if coord = ⟨i, Sum.inr r⟩ then (1 : ℝ) else 0))

/-- Reverse-mode adjoint identity: the linear functional `∑_c δ_out c * ∂(logits c)/∂θ_{coord}`
equals the `coord` entry of `vanillaBackpropGrad cfg θ x δ_out`. -/
theorem vanillaBackpropGrad_adjoint_eq (cfg : VanillaModelConfig)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (coord : VanillaParamIdx cfg) :
    ∑ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
      δ_out c * vanillaForwardActDeriv cfg θ x coord (Fin.last (cfg.depth + 1)) c =
    vanillaParamsToEuclid (vanillaBackpropGrad cfg θ x δ_out) coord := by
  let δ := vanillaBackpropSensitivities cfg θ x δ_out
  let h := vanillaActivations cfg θ x
  let dh := vanillaForwardActDeriv cfg θ x coord
  let dz := vanillaForwardPreDeriv cfg θ x coord
  have hstep : ∀ i : Fin cfg.depth,
      ∑ r : Fin (cfg.widths i.succ.succ), δ i.succ r * dz i.succ r =
        (∑ c : Fin (cfg.widths i.castSucc.succ), δ i.castSucc c * dz i.castSucc c) +
          layerCoordContrib cfg θ x δ_out coord i.succ := by
    intro i
    have hsplit :
        ∑ r : Fin (cfg.widths i.succ.succ), δ i.succ r * dz i.succ r =
          (∑ r : Fin (cfg.widths i.succ.succ),
            δ i.succ r * ∑ c : Fin (cfg.widths i.succ.castSucc),
              (θ i.succ).W r c * dh i.succ.castSucc c) +
          layerCoordContrib cfg θ x δ_out coord i.succ := by
      dsimp [dz, vanillaForwardPreDeriv, layerCoordContrib, δ, h, dh]
      simp_rw [Finset.sum_add_distrib, mul_add, Finset.sum_add_distrib]
      ring
    rw [hsplit]
    congr 1
    have hswap :
        ∑ r : Fin (cfg.widths i.succ.succ),
          δ i.succ r * ∑ c : Fin (cfg.widths i.succ.castSucc),
            (θ i.succ).W r c * dh i.succ.castSucc c =
        ∑ c : Fin (cfg.widths i.succ.castSucc),
          (((θ i.succ).Wᵀ *ᵥ δ i.succ) c) * dh i.succ.castSucc c := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun c _ => ?_
      dsimp [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun r _ => by ring
    rw [hswap]
    refine Finset.sum_congr rfl fun c _ => ?_
    have hdh_c : dh i.succ.castSucc c =
        cfg.activation.deriv (vanillaPreactivations cfg θ x i.castSucc c) * dz i.castSucc c := by
      change dh i.castSucc.succ c = _
      dsimp [dh, dz]
      rw [vanillaForwardActDeriv_succ_eq]
      simp only [Fin.val_castSucc, i.isLt, ↓reduceIte]
    have hδ_c : δ i.castSucc c =
        cfg.activation.deriv (vanillaPreactivations cfg θ x i.castSucc c) *
          (((θ i.succ).Wᵀ *ᵥ δ i.succ) c) := by
      dsimp [δ, vanillaBackpropSensitivities]
      rw [Fin.reverseInduction_castSucc]
    rw [hdh_c, hδ_c]
    ring
  have hbase :
      ∑ r : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ),
        δ 0 r * dz 0 r = layerCoordContrib cfg θ x δ_out coord 0 := by
    have hdh0 : ∀ c : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).castSucc), dh (0 : Fin (cfg.depth + 1)).castSucc c = 0 := by
      intro c; change vanillaForwardActDeriv cfg θ x coord 0 c = 0; unfold vanillaForwardActDeriv; simp
    change ∑ r : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ),
        δ 0 r * ((∑ c : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).castSucc),
          ((θ 0).W r c * dh (0 : Fin (cfg.depth + 1)).castSucc c +
            (if coord = ⟨0, Sum.inl (r, c)⟩ then (1 : ℝ) else 0) * h (0 : Fin (cfg.depth + 1)).castSucc c)) +
          biasFactor cfg * (if coord = ⟨0, Sum.inr r⟩ then (1 : ℝ) else 0)) =
      (∑ r : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ),
        δ 0 r * ∑ c : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).castSucc),
          (if coord = ⟨0, Sum.inl (r, c)⟩ then (1 : ℝ) else 0) * h (0 : Fin (cfg.depth + 1)).castSucc c) +
      (∑ r : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ),
        δ 0 r * (biasFactor cfg * (if coord = ⟨0, Sum.inr r⟩ then (1 : ℝ) else 0)))
    simp_rw [hdh0, mul_zero, zero_add, mul_add, Finset.sum_add_distrib]
  have htelescope : ∀ k : Fin (cfg.depth + 1),
      ∑ r : Fin (cfg.widths k.succ), δ k r * dz k r =
        ∑ j : Fin (cfg.depth + 1),
          if j.val ≤ k.val then layerCoordContrib cfg θ x δ_out coord j else 0 := by
    intro k
    refine Fin.induction ?_ ?_ k
    · rw [hbase]
      rw [Finset.sum_eq_single (0 : Fin (cfg.depth + 1))]
      · simp only [le_refl, ↓reduceIte]
      · intro j _ hj
        have hne : ¬ j.val ≤ (0 : Fin (cfg.depth + 1)).val := by
          intro hle; apply hj; ext; exact Nat.eq_zero_of_le_zero hle
        exact ite_eq_right_iff.mpr fun h => absurd h hne
      · intro h0; exact absurd (Finset.mem_univ 0) h0
    · intro i ih
      rw [hstep i, ih]
      have hsplit_sum :
          (∑ j : Fin (cfg.depth + 1),
            if j.val ≤ i.succ.val then layerCoordContrib cfg θ x δ_out coord j else 0) =
          (∑ j : Fin (cfg.depth + 1),
            if j.val ≤ i.castSucc.val then layerCoordContrib cfg θ x δ_out coord j else 0) +
          layerCoordContrib cfg θ x δ_out coord i.succ := by
        rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ i.succ)]
        simp only [le_refl, ↓reduceIte]
        rw [add_comm]
        congr 1
        rw [← Finset.add_sum_erase Finset.univ
          (fun j : Fin (cfg.depth + 1) =>
            if j.val ≤ i.castSucc.val then layerCoordContrib cfg θ x δ_out coord j else 0)
          (Finset.mem_univ i.succ)]
        have hnot : ¬ i.succ.val ≤ i.castSucc.val := by simp
        simp only [hnot, ↓reduceIte, zero_add]
        refine Finset.sum_congr rfl fun j hj => ?_
        have hne : j ≠ i.succ := (Finset.mem_erase.mp hj).1
        have hiff : j.val ≤ i.succ.val ↔ j.val ≤ i.castSucc.val := by
          constructor
          · intro hle
            have hne_val : j.val ≠ i.val + 1 := fun heq => hne (Fin.ext heq)
            simp only [Fin.val_succ] at hle
            simp only [Fin.val_castSucc]
            omega
          · intro hle
            simp only [Fin.val_castSucc] at hle
            simp only [Fin.val_succ]
            omega
        simp only [hiff]
      rw [hsplit_sum]
  have hlast := htelescope (Fin.last cfg.depth)
  have hδ_last : δ (Fin.last cfg.depth) = δ_out := by
    dsimp [δ, vanillaBackpropSensitivities]; rw [Fin.reverseInduction_last]
  have hdh_last : ∀ c : Fin (cfg.widths (Fin.last cfg.depth).succ),
      dh (Fin.last cfg.depth).succ c = dz (Fin.last cfg.depth) c := by
    intro c
    have h := vanillaForwardActDeriv_succ_eq cfg θ x coord (Fin.last cfg.depth) c
    simp only [Fin.val_last, lt_self_iff_false, ↓reduceIte] at h
    exact h
  have hsum_all :
      ∑ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
        δ_out c * dh (Fin.last (cfg.depth + 1)) c =
      ∑ j : Fin (cfg.depth + 1), layerCoordContrib cfg θ x δ_out coord j := by
    have h1 :
        ∑ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
          δ_out c * dh (Fin.last (cfg.depth + 1)) c =
        ∑ r : Fin (cfg.widths (Fin.last cfg.depth).succ),
          δ (Fin.last cfg.depth) r * dz (Fin.last cfg.depth) r := by
      change ∑ c : Fin (cfg.widths (Fin.last cfg.depth).succ),
          δ_out c * dh (Fin.last cfg.depth).succ c = _
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [hδ_last, hdh_last c]
    rw [h1, hlast]
    refine Finset.sum_congr rfl fun j _ => ?_
    have hle : j.val ≤ (Fin.last cfg.depth).val := Nat.le_of_lt_succ j.isLt
    exact ite_eq_left_iff.mpr fun h => absurd hle h
  rw [hsum_all]
  rcases coord with ⟨i₀, s⟩
  rw [Finset.sum_eq_single i₀]
  · cases s with
    | inl rc =>
      rcases rc with ⟨r₀, c₀⟩
      dsimp [layerCoordContrib, vanillaParamsToEuclid, vanillaBackpropGrad, δ, h]
      have hb0 : ∑ r : Fin (cfg.widths i₀.succ),
          vanillaBackpropSensitivities cfg θ x δ_out i₀ r *
            (biasFactor cfg * (if (⟨i₀, Sum.inl (r₀, c₀)⟩ : VanillaParamIdx cfg) = ⟨i₀, Sum.inr r⟩ then (1 : ℝ) else 0)) = 0 := by
        refine Finset.sum_eq_zero fun r _ => ?_; simp
      rw [hb0, add_zero]
      rw [Finset.sum_eq_single r₀]
      · rw [Finset.sum_eq_single c₀]
        · simp
        · intro c _ hc; simp [hc.symm]
        · intro hc0; exact absurd (Finset.mem_univ c₀) hc0
      · intro r _ hr
        have : ∑ c : Fin (cfg.widths i₀.castSucc),
            (if (⟨i₀, Sum.inl (r₀, c₀)⟩ : VanillaParamIdx cfg) = ⟨i₀, Sum.inl (r, c)⟩ then (1 : ℝ) else 0) *
              vanillaActivations cfg θ x i₀.castSucc c = 0 := by
          refine Finset.sum_eq_zero fun c _ => ?_; simp [hr.symm]
        rw [this, mul_zero]
      · intro hr0; exact absurd (Finset.mem_univ r₀) hr0
    | inr r₀ =>
      dsimp [layerCoordContrib, vanillaParamsToEuclid, vanillaBackpropGrad, δ, h]
      have hW0 : ∑ r : Fin (cfg.widths i₀.succ),
          vanillaBackpropSensitivities cfg θ x δ_out i₀ r *
            ∑ c : Fin (cfg.widths i₀.castSucc),
              (if (⟨i₀, Sum.inr r₀⟩ : VanillaParamIdx cfg) = ⟨i₀, Sum.inl (r, c)⟩ then (1 : ℝ) else 0) *
                vanillaActivations cfg θ x i₀.castSucc c = 0 := by
        refine Finset.sum_eq_zero fun r _ => ?_; simp
      rw [hW0, zero_add]
      rw [Finset.sum_eq_single r₀]
      · simp; ring
      · intro r _ hr; simp [hr.symm]
      · intro hr0; exact absurd (Finset.mem_univ r₀) hr0
  · intro j _ hj
    dsimp [layerCoordContrib]
    have h1 : ∀ r c, ¬ (⟨i₀, s⟩ : VanillaParamIdx cfg) = ⟨j, Sum.inl (r, c)⟩ := by
      intro r c heq; apply hj; exact (Sigma.mk.inj heq).1.symm
    have h2 : ∀ r, ¬ (⟨i₀, s⟩ : VanillaParamIdx cfg) = ⟨j, Sum.inr r⟩ := by
      intro r heq; apply hj; exact (Sigma.mk.inj heq).1.symm
    simp [h1, h2]
  · intro hi0; exact absurd (Finset.mem_univ i₀) hi0

/-- Chain rule for `t ↦ vanillaCELoss (z t) y`: if each coordinate `z · c` has derivative `dz c`
at `t₀`, then `t ↦ vanillaCELoss (z t) y` has derivative `∑ c, vanillaCELogitGrad (z t₀) y c * dz c`. -/
lemma hasDerivAt_vanillaCELoss_comp {C : ℕ} (z : ℝ → Fin C → ℝ) (dz : Fin C → ℝ)
    (y : Fin C) (t₀ : ℝ)
    (hz : ∀ c : Fin C, HasDerivAt (fun t => z t c) (dz c) t₀) :
    HasDerivAt (fun t => vanillaCELoss (z t) y)
      (∑ c : Fin C, vanillaCELogitGrad (z t₀) y c * dz c) t₀ := by
  have hsingle : Real.exp (z t₀ y) ≤ ∑ k : Fin C, Real.exp (z t₀ k) :=
    Finset.single_le_sum (fun k _ => (Real.exp_pos (z t₀ k)).le) (Finset.mem_univ y)
  have hZ_pos : 0 < ∑ k : Fin C, Real.exp (z t₀ k) :=
    lt_of_lt_of_le (Real.exp_pos (z t₀ y)) hsingle
  have hexp : ∀ k : Fin C,
      HasDerivAt (fun t => Real.exp (z t k)) (Real.exp (z t₀ k) * dz k) t₀ :=
    fun k => (hz k).exp
  have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun k _ => hexp k
  have hlog := hsum.log hZ_pos.ne'
  have htot := (hz y).neg.add hlog
  refine htot.congr_deriv ?_
  dsimp [vanillaCELogitGrad, vanillaSoftmax]
  simp_rw [sub_mul, Finset.sum_sub_distrib, Finset.sum_div]
  have hkr : ∑ c : Fin C, (if c = y then (1 : ℝ) else 0) * dz c = dz y := by
    rw [Finset.sum_eq_single y]
    · simp
    · intro c _ hc; simp [hc]
    · intro hy; exact absurd (Finset.mem_univ y) hy
  rw [hkr]
  have hsm : ∑ c : Fin C, Real.exp (z t₀ c) / (∑ k : Fin C, Real.exp (z t₀ k)) * dz c =
      ∑ c : Fin C, Real.exp (z t₀ c) * dz c / (∑ k : Fin C, Real.exp (z t₀ k)) := by
    refine Finset.sum_congr rfl fun c _ => by ring
  rw [hsm]
  ring

/-- **Per-Sample Arbitrary-Depth Backpropagation Correctness (`vanillaSampleCEGrad_eq_coord_deriv`)**:
For any depth `setting.model.depth : ℕ`, any widths, any sample `idx`, and any coordinate `coord`,
if `VanillaSmoothAt setting.model θ (setting.data.X idx)` holds (unconditional for `.tanh`;
nonzero hidden pre-activations for `.relu`), then `vanillaSampleCEGrad setting idx θ` equals the
exact coordinate partial derivative `∂/∂θ_{coord} L_CE(f_θ(x_idx), y_idx)`. -/
theorem vanillaSampleCEGrad_eq_coord_deriv (setting : VanillaSetting)
    (idx : Fin setting.data.n_samples) (θ : VanillaParams setting.model)
    (coord : VanillaParamIdx setting.model)
    (hs : VanillaSmoothAt setting.model θ (setting.data.X idx)) :
    HasDerivAt
      (fun t : ℝ =>
        vanillaCELoss
          (vanillaLogits setting.model (vanillaPerturbParam θ coord t) (setting.data.X idx))
          (setting.data.Y idx))
      (vanillaParamsToEuclid (vanillaSampleCEGrad setting idx θ) coord) 0 := by
  have hlogits := fun c =>
    hasDerivAt_vanillaActivations_perturb setting.model θ (setting.data.X idx) coord hs
      (Fin.last (setting.model.depth + 1)) c
  have hce := hasDerivAt_vanillaCELoss_comp
    (fun t => vanillaLogits setting.model (vanillaPerturbParam θ coord t) (setting.data.X idx))
    (fun c => vanillaForwardActDeriv setting.model θ (setting.data.X idx) coord
      (Fin.last (setting.model.depth + 1)) c)
    (setting.data.Y idx) 0 hlogits
  refine hce.congr_deriv ?_
  simp only [vanillaPerturbParam_zero]
  exact vanillaBackpropGrad_adjoint_eq setting.model θ (setting.data.X idx)
    (vanillaCELogitGrad (vanillaLogits setting.model θ (setting.data.X idx)) (setting.data.Y idx))
    coord

/-- **Mini-Batch Arbitrary-Depth Backpropagation Correctness (`vanillaMiniBatchCEGrad_eq_coord_deriv`)**:
For any mini-batch `B`, `vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) coord`
equals the exact coordinate partial derivative of the mini-batch averaged cross-entropy loss. -/
theorem vanillaMiniBatchCEGrad_eq_coord_deriv (setting : VanillaSetting)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (coord : VanillaParamIdx setting.model)
    (hs : ∀ m : Fin setting.opt.batchSize,
      VanillaSmoothAt setting.model θ (setting.data.X (B m))) :
    HasDerivAt
      (fun t : ℝ =>
        (setting.opt.batchSize : ℝ)⁻¹ *
          ∑ m : Fin setting.opt.batchSize,
            vanillaCELoss
              (vanillaLogits setting.model (vanillaPerturbParam θ coord t) (setting.data.X (B m)))
              (setting.data.Y (B m)))
      (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) coord) 0 := by
  have hsum := HasDerivAt.fun_sum (u := Finset.univ) fun m _ =>
    vanillaSampleCEGrad_eq_coord_deriv setting (B m) θ coord (hs m)
  have hmul := hsum.const_mul (setting.opt.batchSize : ℝ)⁻¹
  refine hmul.congr_deriv ?_
  have hinv : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by
    funext i
    cases hθ : θ i with
    | mk W b =>
      dsimp [euclidToVanillaParams, vanillaParamsToEuclid]
      congr 1
      · ext r c; simp [hθ]
      · ext r; simp [hθ]
  dsimp [vanillaEuclidMiniBatchCEGrad]
  rw [hinv]
  rcases coord with ⟨i, s⟩
  cases s with
  | inl rc => rfl
  | inr r => rfl

end
end
end Paper.Vanilla
