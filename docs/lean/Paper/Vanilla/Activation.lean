module

public import Paper.Math.Core.Primitives
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic

/-! # Paper.Vanilla.Activation — Canonical Activation Family (`relu` / `tanh`) & Exact Derivative Spec -/

namespace Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Canonical activation family (`relu` or `tanh`). -/
inductive VanillaActivation where
  | relu : VanillaActivation
  | tanh : VanillaActivation
  deriving DecidableEq, Repr

/-- Pointwise evaluation of a `VanillaActivation`. -/
def VanillaActivation.eval : VanillaActivation → (ℝ → ℝ)
  | .relu => Paper.Vanilla.relu
  | .tanh => Real.tanh

/-- Pointwise derivative / subderivative of a `VanillaActivation` (`1_{x > 0}` for `relu`, `1 - tanh(x)²` for `tanh`). -/
def VanillaActivation.deriv : VanillaActivation → (ℝ → ℝ)
  | .relu => fun x => if 0 < x then 1 else 0
  | .tanh => fun x => 1 - (Real.tanh x) ^ 2

/-- Exact derivative specification for `VanillaActivation`: `tanh` is everywhere differentiable
with derivative `1 - tanh(x)²`, and `relu` is differentiable on `x ≠ 0` with derivative `1_{x > 0}`. -/
theorem vanillaActivation_deriv_spec :
    (∀ x : ℝ, HasDerivAt VanillaActivation.tanh.eval (VanillaActivation.tanh.deriv x) x) ∧
    (∀ x : ℝ, x ≠ 0 → HasDerivAt VanillaActivation.relu.eval (VanillaActivation.relu.deriv x) x) := by
  refine ⟨fun x => ?_, fun x hx => ?_⟩
  · change HasDerivAt Real.tanh (1 - (Real.tanh x) ^ 2) x
    have hdef : Real.tanh = fun t => Real.sinh t / Real.cosh t := by
      ext t; exact Real.tanh_eq_sinh_div_cosh t
    have hc : Real.cosh x ≠ 0 := (Real.cosh_pos x).ne'
    have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) hc
    rw [hdef]
    refine h.congr_deriv ?_
    dsimp only
    field_simp [hc]
  · change HasDerivAt Paper.Vanilla.relu (if 0 < x then 1 else 0) x
    rcases lt_or_gt_of_ne hx with hlt | hgt
    · have hneg : ¬ (0 < x) := not_lt.mpr hlt.le
      simp only [hneg, ↓reduceIte]
      have hev : Filter.EventuallyEq (nhds x) Paper.Vanilla.relu (fun _ : ℝ => (0 : ℝ)) := by
        filter_upwards [isOpen_Iio.mem_nhds hlt] with y (hy : y < 0)
        exact max_eq_right hy.le
      exact (hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq hev
    · simp only [hgt, ↓reduceIte]
      have hev : Filter.EventuallyEq (nhds x) Paper.Vanilla.relu (fun y : ℝ => y) := by
        filter_upwards [isOpen_Ioi.mem_nhds hgt] with y (hy : 0 < y)
        exact max_eq_left hy.le
      exact (hasDerivAt_id x).congr_of_eventuallyEq hev

end
end
end Paper.Vanilla
