module

public import Paper.Vanilla.Activation
public import Paper.Math.VanillaBounds.LipschitzBounds
import Mathlib.Tactic

/-!
# Paper.Math.VanillaBounds.DiscreteSecant — Kink-Free Exact Discrete Secant Calculus

Establishes the limit-free, exact discrete secant (divided-difference) calculus for
`VanillaActivation` (`.relu` and `.tanh`):
- `vanillaActSecant act z z'` satisfies the **exact** zero-error identity
  `act.eval z' - act.eval z = vanillaActSecant act z z' * (z' - z)` for **all** `z, z' : ℝ`
  (including across the ReLU kink `z < 0 < z'` or `z' < 0 < z`),
- `0 ≤ vanillaActSecant act z z' ≤ 1` unconditionally for both `.relu` and `.tanh`, and
- for `.relu`, convexity yields the exact kink-crossing lower bound
  `relu z' - relu z ≥ (if 0 < z then 1 else 0) * (z' - z)` for **all** `z, z' : ℝ`.
-/

namespace Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Exact discrete secant (divided-difference) slope between `z` and `z'` for `VanillaActivation`. -/
def vanillaActSecant (act : VanillaActivation) (z z' : ℝ) : ℝ :=
  if z' = z then act.deriv z else (act.eval z' - act.eval z) / (z' - z)

/-- **Exact Zero-Error Discrete Secant Identity (`vanillaAct_sub_eq_secant_mul`)**:
Holds unconditionally for every `act ∈ {.relu, .tanh}` and every `z, z' : ℝ` (including across
ReLU kinks). -/
theorem vanillaAct_sub_eq_secant_mul (act : VanillaActivation) (z z' : ℝ) :
    act.eval z' - act.eval z = vanillaActSecant act z z' * (z' - z) := by
  unfold vanillaActSecant
  by_cases h : z' = z
  · subst h; simp
  · simp only [h, ↓reduceIte]
    have hne : z' - z ≠ 0 := sub_ne_zero.mpr h
    exact (div_mul_cancel₀ (act.eval z' - act.eval z) hne).symm

private lemma tanh_sq_le_one (x : ℝ) : (Real.tanh x) ^ 2 ≤ 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, div_pow, div_le_one (pow_pos (Real.cosh_pos x) 2)]
  have h := Real.cosh_sq_sub_sinh_sq x
  linarith

/-- Monotonicity of `VanillaActivation.eval`: `z ≤ z' → act.eval z ≤ act.eval z'`. -/
lemma vanillaAct_mono (act : VanillaActivation) {z z' : ℝ} (h : z ≤ z') :
    act.eval z ≤ act.eval z' := by
  cases act with
  | relu =>
    change max z 0 ≤ max z' 0
    exact max_le_max_right 0 h
  | tanh =>
    change Real.tanh z ≤ Real.tanh z'
    have hmono : Monotone Real.tanh :=
      monotone_of_deriv_nonneg (fun x => (vanillaActivation_deriv_spec.1 x).differentiableAt)
        (fun x => by
          have hd : deriv Real.tanh x = 1 - (Real.tanh x) ^ 2 :=
            (vanillaActivation_deriv_spec.1 x).deriv
          rw [hd]
          linarith [tanh_sq_le_one x])
    exact hmono h

/-- **Unconditional `[0, 1]` Secant Bounds (`vanillaActSecant_mem_Icc`)**:
For every `act ∈ {.relu, .tanh}` and every `z, z' : ℝ` (no kink avoidance required),
`0 ≤ vanillaActSecant act z z' ∧ vanillaActSecant act z z' ≤ 1`. -/
theorem vanillaActSecant_mem_Icc (act : VanillaActivation) (z z' : ℝ) :
    0 ≤ vanillaActSecant act z z' ∧ vanillaActSecant act z z' ≤ 1 := by
  unfold vanillaActSecant
  by_cases h : z' = z
  · subst h
    simp only [↓reduceIte]
    cases act with
    | relu =>
      dsimp [VanillaActivation.deriv]
      split_ifs <;> norm_num
    | tanh =>
      dsimp [VanillaActivation.deriv]
      exact ⟨by linarith [tanh_sq_le_one z'], by linarith [sq_nonneg (Real.tanh z')]⟩
  · simp only [h, ↓reduceIte]
    have hlip := vanillaActivation_eval_one_lipschitz act z' z
    rcases lt_or_gt_of_ne h with hlt | hgt
    · have hneg : z' - z < 0 := sub_neg.mpr hlt
      have hnum_le : act.eval z' - act.eval z ≤ 0 := sub_nonpos.mpr (vanillaAct_mono act hlt.le)
      refine ⟨div_nonneg_of_nonpos hnum_le hneg.le, ?_⟩
      rw [div_le_iff_of_neg hneg, one_mul]
      have habs := abs_le.mp hlip
      rw [abs_of_neg hneg] at habs
      linarith
    · have hpos : 0 < z' - z := sub_pos.mpr hgt
      have hnum_nn : 0 ≤ act.eval z' - act.eval z := sub_nonneg.mpr (vanillaAct_mono act hgt.le)
      refine ⟨div_nonneg hnum_nn hpos.le, ?_⟩
      rw [div_le_one hpos]
      have habs := abs_le.mp hlip
      rw [abs_of_pos hpos] at habs
      linarith

/-- **Exact Kink-Crossing ReLU Convexity Bonus (`relu_sub_ge_subgrad_mul`)**:
For **all** `z, z' : ℝ` (including when `z` and `z'` lie on opposite sides of the kink `0`),
`relu z' - relu z ≥ VanillaActivation.relu.deriv z * (z' - z)`. -/
theorem relu_sub_ge_subgrad_mul (z z' : ℝ) :
    VanillaActivation.relu.deriv z * (z' - z) ≤
      VanillaActivation.relu.eval z' - VanillaActivation.relu.eval z := by
  change (if 0 < z then (1 : ℝ) else 0) * (z' - z) ≤ max z' 0 - max z 0
  split_ifs with hz
  · rw [one_mul, max_eq_left hz.le]
    linarith [le_max_left z' (0 : ℝ)]
  · rw [zero_mul, max_eq_right (not_lt.mp hz)]
    linarith [le_max_right z' (0 : ℝ)]

end
end
end Paper.Vanilla
