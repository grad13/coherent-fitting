module

public import Paper.Vanilla.Model
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Comp
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic

/-! # Paper.Vanilla.Loss — Finite Classification Dataset, Softmax & Multiclass Cross-Entropy Loss -/

namespace Paper.Vanilla

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Finite labeled classification dataset (`n_samples ≥ 2`). -/
structure VanillaDataset (d_in d_out : ℕ) where
  n_samples : ℕ
  hn_samples : 2 ≤ n_samples
  X : Fin n_samples → Fin d_in → ℝ
  Y : Fin n_samples → Fin d_out

/-- Softmax probability `p_c(z) = exp(z_c) / ∑_k exp(z_k)` on `Fin C`. -/
def vanillaSoftmax {C : ℕ} (z : Fin C → ℝ) (c : Fin C) : ℝ :=
  Real.exp (z c) / ∑ k : Fin C, Real.exp (z k)

/-- Multiclass cross-entropy loss `L_CE(z, y) = -z_y + log (∑_k exp(z_k))`. -/
def vanillaCELoss {C : ℕ} (z : Fin C → ℝ) (y : Fin C) : ℝ :=
  -z y + Real.log (∑ k : Fin C, Real.exp (z k))

/-- Exact cross-entropy logit gradient `p(z) - e_y`. -/
def vanillaCELogitGrad {C : ℕ} (z : Fin C → ℝ) (y : Fin C) : Fin C → ℝ :=
  fun c => vanillaSoftmax z c - (if c = y then 1 else 0)

/-- Fundamental properties of multiclass cross-entropy loss and softmax:
(1) `0 ≤ vanillaCELoss z y`, (2) positive normalized softmax probabilities, and
(3) `vanillaCELogitGrad z y c` is the exact partial derivative `∂ L_CE(z, y) / ∂ z_c`. -/
theorem vanillaCELoss_properties {C : ℕ} (z : Fin C → ℝ) (y : Fin C) :
    0 ≤ vanillaCELoss z y ∧
    ((∀ c : Fin C, 0 < vanillaSoftmax z c) ∧ ∑ c : Fin C, vanillaSoftmax z c = 1) ∧
    (∀ c : Fin C,
      HasDerivAt (fun t : ℝ => vanillaCELoss (Function.update z c t) y)
        (vanillaCELogitGrad z y c) (z c)) := by
  have hsingle : Real.exp (z y) ≤ ∑ k : Fin C, Real.exp (z k) :=
    Finset.single_le_sum (fun k _ => (Real.exp_pos (z k)).le) (Finset.mem_univ y)
  have hZ_pos : 0 < ∑ k : Fin C, Real.exp (z k) :=
    lt_of_lt_of_le (Real.exp_pos (z y)) hsingle
  have hce_nn : 0 ≤ vanillaCELoss z y := by
    unfold vanillaCELoss
    have hlog : z y ≤ Real.log (∑ k : Fin C, Real.exp (z k)) := by
      calc z y = Real.log (Real.exp (z y)) := (Real.log_exp (z y)).symm
        _ ≤ Real.log (∑ k : Fin C, Real.exp (z k)) :=
            Real.log_le_log (Real.exp_pos (z y)) hsingle
    linarith
  have hsm_pos : ∀ c : Fin C, 0 < vanillaSoftmax z c :=
    fun c => div_pos (Real.exp_pos (z c)) hZ_pos
  have hsm_sum : ∑ c : Fin C, vanillaSoftmax z c = 1 := by
    unfold vanillaSoftmax
    rw [← Finset.sum_div, div_self hZ_pos.ne']
  have hderiv : ∀ c : Fin C,
      HasDerivAt (fun t : ℝ => vanillaCELoss (Function.update z c t) y)
        (vanillaCELogitGrad z y c) (z c) := by
    intro c
    set Z_rest : ℝ := ∑ k ∈ Finset.univ.erase c, Real.exp (z k)
    have hZ_rest_nn : 0 ≤ Z_rest :=
      Finset.sum_nonneg fun k _ => (Real.exp_pos (z k)).le
    have hsum_eq : ∀ t : ℝ,
        (∑ k : Fin C, Real.exp (Function.update z c t k)) = Real.exp t + Z_rest := by
      intro t
      rw [← Finset.add_sum_erase Finset.univ (fun k => Real.exp (Function.update z c t k))
        (Finset.mem_univ c)]
      simp only [Function.update_self]
      congr 1
      refine Finset.sum_congr rfl fun k hk => ?_
      have hkc : k ≠ c := (Finset.mem_erase.mp hk).1
      simp [Function.update_of_ne hkc]
    have hZ_eq : Real.exp (z c) + Z_rest = ∑ k : Fin C, Real.exp (z k) :=
      Finset.add_sum_erase Finset.univ (fun k => Real.exp (z k)) (Finset.mem_univ c)
    have hsum_pos : 0 < Real.exp (z c) + Z_rest :=
      add_pos_of_pos_of_nonneg (Real.exp_pos (z c)) hZ_rest_nn
    have hlog_deriv :
        HasDerivAt (fun t : ℝ => Real.log (Real.exp t + Z_rest))
          (Real.exp (z c) / (Real.exp (z c) + Z_rest)) (z c) :=
      ((Real.hasDerivAt_exp (z c)).add_const Z_rest).log hsum_pos.ne'
    have hlog_deriv' :
        HasDerivAt (fun t : ℝ => Real.log (∑ k : Fin C, Real.exp (Function.update z c t k)))
          (vanillaSoftmax z c) (z c) := by
      have hcongr :
          (fun t : ℝ => Real.log (∑ k : Fin C, Real.exp (Function.update z c t k))) =
            fun t : ℝ => Real.log (Real.exp t + Z_rest) := by
        funext t
        rw [hsum_eq t]
      rw [hcongr]
      refine hlog_deriv.congr_deriv ?_
      dsimp [vanillaSoftmax]
      rw [hZ_eq]
    have hlin_deriv :
        HasDerivAt (fun t : ℝ => -(Function.update z c t y))
          (-(if c = y then (1 : ℝ) else 0)) (z c) := by
      by_cases hcy : c = y
      · subst hcy
        have hfun : (fun t : ℝ => -(Function.update z c t c)) = fun t : ℝ => -t := by
          funext t
          simp [Function.update_self]
        rw [hfun]
        simp only [↓reduceIte]
        exact (hasDerivAt_id' (z c)).neg
      · have hfun : (fun t : ℝ => -(Function.update z c t y)) = fun _ => -(z y) := by
          funext t
          simp [Function.update_of_ne (Ne.symm hcy)]
        rw [hfun]
        simp only [hcy, ↓reduceIte, neg_zero]
        exact hasDerivAt_const (z c) (-z y)
    have htot := hlin_deriv.add hlog_deriv'
    refine htot.congr_deriv ?_
    dsimp [vanillaCELogitGrad]
    ring
  exact ⟨hce_nn, ⟨hsm_pos, hsm_sum⟩, hderiv⟩

end
end
end Paper.Vanilla
