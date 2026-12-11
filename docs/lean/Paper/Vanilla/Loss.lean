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

/-! ## Finite 4-Stratum Dataset Partition & Hierarchical Prototype Helpers -/

/-- Number of dataset samples in partition stratum `k : Fin 4`
(`0, 1, 2` = clean classes `D₀, D₁, D₂`; `3` = mislabeled subset `D_noisy`). -/
def classCount (n : ℕ) (part : Fin n → Fin 4) (k : Fin 4) : ℕ :=
  (Finset.univ.filter fun i : Fin n => part i = k).card

/-- Empirical fraction `n_c / n` of clean class `c : Fin 3`. -/
def cleanFrac (n : ℕ) (part : Fin n → Fin 4) (c : Fin 3) : ℝ :=
  (classCount n part c.castSucc : ℝ) / (n : ℝ)

/-- Minimum clean class fraction `p_min = min_{c ∈ {0, 1, 2}} n_c / n`. -/
def pMin (n : ℕ) (part : Fin n → Fin 4) : ℝ :=
  min (cleanFrac n part 0) (min (cleanFrac n part 1) (cleanFrac n part 2))

/-- Mislabeling fraction `ρ = n_noisy / n`. -/
def noiseRate (n : ℕ) (part : Fin n → Fin 4) : ℝ :=
  (classCount n part 3 : ℝ) / (n : ℝ)

/-- Four mutually orthogonal unit vectors `e₁, e₂, e₃, e₄ ∈ ℝ^d` (0-indexed as `e 0, e 1, e 2, e 3`). -/
def IsOrthonormalFrame {d : ℕ} (e : Fin 4 → EuclideanSpace ℝ (Fin d)) : Prop :=
  (∀ k : Fin 4, ‖e k‖ = 1) ∧ ∀ k l : Fin 4, k ≠ l → inner ℝ (e k) (e l) = 0

/-- Prototype vector for partition stratum `k : Fin 4` in frame `e = (e₁, e₂, e₃, e₄)`
with hierarchical fine-to-coarse ratio `α` and idiosyncratic noise amplitude `r_id`. -/
def hierarchyPrototype {d : ℕ}
    (e : Fin 4 → EuclideanSpace ℝ (Fin d)) (α r_id : ℝ) (k : Fin 4) :
    EuclideanSpace ℝ (Fin d) :=
  match k.val with
  | 0 => (1 / 2 : ℝ) • e 0 + (1 / 2 : ℝ) • e 2
  | 1 => (-(1 / 2) : ℝ) • e 0 + (α / 2) • e 1 + (1 / 2 : ℝ) • e 2
  | 2 => (-(1 / 2) : ℝ) • e 0 - (α / 2) • e 1 + (1 / 2 : ℝ) • e 2
  | _ => (1 / 2 : ℝ) • e 0 + (1 / 2 : ℝ) • e 2 + r_id • e 3

/-- Canonical class label for partition stratum `k : Fin 4`
(clean classes `0, 1, 2`, and mislabeled stratum `3` carrying label `1`). -/
def hierarchyLabel (k : Fin 4) : Fin 3 :=
  match k.val with
  | 0 => 0
  | 1 => 1
  | 2 => 2
  | _ => 1

end
end
end Paper.Vanilla
