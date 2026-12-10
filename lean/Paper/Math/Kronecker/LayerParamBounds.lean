module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Paper.Math.Kronecker.Parseval
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 3: Arbitrary-Depth Spectral Truncation and Function-Space Converse (Theorem 1.3) -/

/-- One affine layer `W ∈ ℝ^{d_out × d_in}`, `b ∈ ℝ^{d_out}`. -/
structure Layer (d_in d_out : ℕ) where
  W : Matrix (Fin d_out) (Fin d_in) ℝ
  b : Fin d_out → ℝ

/-- Arbitrary-depth `L` sequential neural network parameters with widths `n : Fin (L + 2) → ℕ`. -/
abbrev Params {L : ℕ} (n : Fin (L + 2) → ℕ) :=
  (i : Fin (L + 1)) → Layer (n i.castSucc) (n i.succ)

/-- Layer-by-layer activations of a depth-`L` MLP (activation `σ` applied at hidden layers
`i < L`, linear readout at the final layer `i = L`). -/
def activations {L : ℕ} {n : Fin (L + 2) → ℕ} (σ : ℝ → ℝ) (θ : Params n)
    (x : Fin (n 0) → ℝ) : (t : Fin (L + 2)) → Fin (n t) → ℝ :=
  Fin.induction x fun i a =>
    let aff : Fin (n i.succ) → ℝ := fun r => ((θ i).W r ⬝ᵥ a) + (θ i).b r
    if i.val < L then fun r => σ (aff r) else aff

/-- Network output logits `eval σ θ x = activations σ θ x (Fin.last (L + 1))`. -/
def eval {L : ℕ} {n : Fin (L + 2) → ℕ} (σ : ℝ → ℝ) (θ : Params n)
    (x : Fin (n 0) → ℝ) : Fin (n (Fin.last (L + 1))) → ℝ :=
  activations σ θ x (Fin.last (L + 1))

lemma activations_succ {L : ℕ} {n : Fin (L + 2) → ℕ} (σ : ℝ → ℝ) (θ : Params n)
    (x : Fin (n 0) → ℝ) (i : Fin (L + 1)) (r : Fin (n i.succ)) :
    activations σ θ x i.succ r =
      let aff := ((θ i).W r ⬝ᵥ activations σ θ x i.castSucc) + (θ i).b r
      if i.val < L then σ aff else aff := by
  simp only [activations, Fin.induction_succ]
  split_ifs <;> rfl

/-- Layer-`i` squared Euclidean parameter norm `‖W_i‖_F² + ‖b_i‖₂²`. -/
def layerParamSq {L : ℕ} {n : Fin (L + 2) → ℕ} (θ : Params n) (i : Fin (L + 1)) : ℝ :=
  frobSq (θ i).W + sqNorm (θ i).b

/-- Total squared Euclidean parameter norm `‖θ‖₂² = ∑_i (‖W_i‖_F² + ‖b_i‖₂²)`. -/
def paramSqNorm {L : ℕ} {n : Fin (L + 2) → ℕ} (θ : Params n) : ℝ :=
  ∑ i : Fin (L + 1), layerParamSq θ i

/-- Componentwise parameter difference `θ - θ'`. -/
def paramSub {L : ℕ} {n : Fin (L + 2) → ℕ} (θ θ' : Params n) : Params n :=
  fun i => ⟨(θ i).W - (θ' i).W, (θ i).b - (θ' i).b⟩

def prefixParamSq {L : ℕ} {n : Fin (L + 2) → ℕ} (φ : Params n) (k : ℕ) : ℝ :=
  ∑ i : Fin (L + 1), if i.val < k then layerParamSq φ i else 0

private lemma layerParamSq_nonneg {L : ℕ} {n : Fin (L + 2) → ℕ}
    (θ : Params n) (i : Fin (L + 1)) : 0 ≤ layerParamSq θ i :=
  add_nonneg (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
    (sqNorm_nonneg _)

lemma paramSqNorm_nonneg {L : ℕ} {n : Fin (L + 2) → ℕ} (θ : Params n) :
    0 ≤ paramSqNorm θ :=
  Finset.sum_nonneg fun i _ => layerParamSq_nonneg θ i

private lemma prefixParamSq_nonneg {L : ℕ} {n : Fin (L + 2) → ℕ} (φ : Params n) (k : ℕ) :
    0 ≤ prefixParamSq φ k :=
  Finset.sum_nonneg fun i _ => by split_ifs; exact layerParamSq_nonneg φ i; exact le_rfl

private lemma prefixParamSq_succ {L : ℕ} {n : Fin (L + 2) → ℕ} (φ : Params n) (i : Fin (L + 1)) :
    prefixParamSq φ (i.val + 1) = prefixParamSq φ i.val + layerParamSq φ i := by
  unfold prefixParamSq
  have hsplit : ∀ j : Fin (L + 1),
      (if j.val < i.val + 1 then layerParamSq φ j else 0) =
        (if j.val < i.val then layerParamSq φ j else 0) +
          (if j = i then layerParamSq φ j else 0) := by
    intro j
    by_cases hlt : j.val < i.val
    · have hne : j ≠ i := fun h => by subst h; omega
      rw [ite_eq_left (by omega), ite_eq_left hlt, ite_eq_right hne, add_zero]
    · by_cases heq : j = i
      · subst heq; rw [ite_eq_left (Nat.lt_succ_self _), ite_eq_right hlt, ite_eq_left rfl, zero_add]
      · have hnot : ¬ j.val < i.val + 1 := by
          intro h
          have : j.val = i.val := by omega
          exact heq (Fin.ext this)
        rw [ite_eq_right hnot, ite_eq_right hlt, ite_eq_right heq, add_zero]
  simp_rw [hsplit, Finset.sum_add_distrib]
  rw [Finset.sum_ite_eq' Finset.univ i (fun j => layerParamSq φ j), ite_eq_left (Finset.mem_univ _)]

lemma prefixParamSq_le_paramSqNorm {L : ℕ} {n : Fin (L + 2) → ℕ}
    (φ : Params n) (k : ℕ) : prefixParamSq φ k ≤ paramSqNorm φ := by
  unfold prefixParamSq paramSqNorm
  refine Finset.sum_le_sum fun i _ => ?_
  split_ifs
  · exact le_rfl
  · exact layerParamSq_nonneg φ i

private lemma affine_cauchy_schwarz {d : ℕ} (w a : Fin d → ℝ) (b : ℝ) :
    ((w ⬝ᵥ a) + b) ^ 2 ≤ ((∑ j : Fin d, (w j) ^ 2) + b ^ 2) * (sqNorm a + 1) := by
  let f : Option (Fin d) → ℝ := fun o => match o with | none => b | some j => w j
  let g : Option (Fin d) → ℝ := fun o => match o with | none => 1 | some j => a j
  have hcs := sum_mul_sq_le (Finset.univ : Finset (Option (Fin d))) f g
  have h1 : ∑ o : Option (Fin d), f o * g o = (w ⬝ᵥ a) + b := by
    rw [Fintype.sum_option]; change b * 1 + ∑ j, w j * a j = _; unfold dotProduct; ring
  have h2 : ∑ o : Option (Fin d), (f o) ^ 2 = (∑ j : Fin d, (w j) ^ 2) + b ^ 2 := by
    rw [Fintype.sum_option]; change b ^ 2 + ∑ j, (w j) ^ 2 = _; ring
  have h3 : ∑ o : Option (Fin d), (g o) ^ 2 = sqNorm a + 1 := by
    rw [Fintype.sum_option]; change (1 : ℝ) ^ 2 + sqNorm a = _; ring
  rwa [h1, h2, h3] at hcs

private lemma activations_sqNorm_bound {L : ℕ} {n : Fin (L + 2) → ℕ} {σ : ℝ → ℝ}
    (hLip : ∀ a b : ℝ, |σ a - σ b| ≤ |a - b|) (hZero : σ 0 = 0)
    (θ' : Params n) (x : Fin (n 0) → ℝ) :
    ∀ t : Fin (L + 2),
      sqNorm (activations σ θ' x t) + 1 ≤
        (paramSqNorm θ' + 1) ^ t.val * (sqNorm x + 1) := by
  set P' := paramSqNorm θ'
  have hP'_nn : 0 ≤ P' := paramSqNorm_nonneg θ'
  intro t
  induction t using Fin.induction with
  | zero =>
    change sqNorm x + 1 ≤ (P' + 1) ^ 0 * (sqNorm x + 1)
    rw [pow_zero, one_mul]
  | succ i ih =>
    have hstep_sq : ∀ r : Fin (n i.succ),
        (activations σ θ' x i.succ r) ^ 2 ≤
          (((θ' i).W r ⬝ᵥ activations σ θ' x i.castSucc) + (θ' i).b r) ^ 2 := by
      intro r
      rw [activations_succ]
      by_cases hi : i.val < L
      · rw [ite_eq_left hi]
        have h0 : |σ (((θ' i).W r ⬝ᵥ activations σ θ' x i.castSucc) + (θ' i).b r)| ≤
            |((θ' i).W r ⬝ᵥ activations σ θ' x i.castSucc) + (θ' i).b r| := by
          simpa [hZero] using hLip (((θ' i).W r ⬝ᵥ activations σ θ' x i.castSucc) + (θ' i).b r) 0
        exact sq_le_sq.mpr h0
      · rw [ite_eq_right hi]
    have hlayer_sq : sqNorm (activations σ θ' x i.succ) ≤
        layerParamSq θ' i * (sqNorm (activations σ θ' x i.castSucc) + 1) := by
      calc sqNorm (activations σ θ' x i.succ)
          ≤ ∑ r : Fin (n i.succ),
              (((θ' i).W r ⬝ᵥ activations σ θ' x i.castSucc) + (θ' i).b r) ^ 2 :=
            Finset.sum_le_sum fun r _ => hstep_sq r
        _ ≤ ∑ r : Fin (n i.succ),
              ((∑ j : Fin (n i.castSucc), (θ' i).W r j ^ 2) + (θ' i).b r ^ 2) *
                (sqNorm (activations σ θ' x i.castSucc) + 1) :=
            Finset.sum_le_sum fun r _ =>
              affine_cauchy_schwarz ((θ' i).W r) (activations σ θ' x i.castSucc) ((θ' i).b r)
        _ = layerParamSq θ' i * (sqNorm (activations σ θ' x i.castSucc) + 1) := by
            rw [← Finset.sum_mul, Finset.sum_add_distrib]; rfl
    have hle_P' : layerParamSq θ' i ≤ P' :=
      Finset.single_le_sum (fun m _ => layerParamSq_nonneg θ' m) (Finset.mem_univ i)
    have hpos_a : 0 ≤ sqNorm (activations σ θ' x i.castSucc) + 1 :=
      add_nonneg (sqNorm_nonneg _) zero_le_one
    have h1_le : 1 ≤ sqNorm (activations σ θ' x i.castSucc) + 1 := by
      linarith [sqNorm_nonneg (activations σ θ' x i.castSucc)]
    calc sqNorm (activations σ θ' x i.succ) + 1
        ≤ layerParamSq θ' i * (sqNorm (activations σ θ' x i.castSucc) + 1) + 1 := by linarith
      _ ≤ P' * (sqNorm (activations σ θ' x i.castSucc) + 1) +
            (sqNorm (activations σ θ' x i.castSucc) + 1) := by
          have := mul_le_mul_of_nonneg_right hle_P' hpos_a
          linarith
      _ = (P' + 1) * (sqNorm (activations σ θ' x i.castSucc) + 1) := by ring
      _ ≤ (P' + 1) * ((P' + 1) ^ i.val * (sqNorm x + 1)) :=
          mul_le_mul_of_nonneg_left ih (by linarith)
      _ = (P' + 1) ^ i.succ.val * (sqNorm x + 1) := by
          change (P' + 1) * ((P' + 1) ^ i.val * (sqNorm x + 1)) =
            (P' + 1) ^ (i.val + 1) * (sqNorm x + 1)
          rw [pow_succ']; ring

lemma activations_diff_sqNorm_bound {L : ℕ} {n : Fin (L + 2) → ℕ} {σ : ℝ → ℝ}
    (hLip : ∀ a b : ℝ, |σ a - σ b| ≤ |a - b|) (hZero : σ 0 = 0)
    (θ θ' : Params n) (hnorm : paramSqNorm θ' ≤ paramSqNorm θ)
    (x : Fin (n 0) → ℝ) :
    ∀ t : Fin (L + 2),
      sqNorm (activations σ θ x t - activations σ θ' x t) ≤
        ((paramSqNorm θ + 1) ^ t.val - (paramSqNorm θ) ^ t.val) *
          (sqNorm x + 1) * prefixParamSq (paramSub θ θ') t.val := by
  set P := paramSqNorm θ
  set φ := paramSub θ θ'
  have hP_nn : 0 ≤ P := paramSqNorm_nonneg θ
  have hX_nn : 0 ≤ sqNorm x + 1 := add_nonneg (sqNorm_nonneg x) zero_le_one
  intro t
  induction t using Fin.induction with
  | zero =>
    have h0 : activations σ θ x 0 - activations σ θ' x 0 = 0 := by
      change x - x = 0; simp
    rw [h0, sqNorm_zero]; simp
  | succ i ih =>
    let a := activations σ θ x i.castSucc
    let a' := activations σ θ' x i.castSucc
    let E := sqNorm (a - a')
    let W := frobSq (θ i).W
    let Δ := layerParamSq φ i
    let R := sqNorm a' + 1
    let S := prefixParamSq φ i.val
    let A := ((P + 1) ^ i.val - P ^ i.val) * (sqNorm x + 1)
    have hA_nn : 0 ≤ A :=
      mul_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ hP_nn (by linarith) _)) hX_nn
    have hR_nn : 0 ≤ R := add_nonneg (sqNorm_nonneg a') zero_le_one
    have hS_nn : 0 ≤ S := prefixParamSq_nonneg φ i.val
    have hΔ_nn : 0 ≤ Δ := layerParamSq_nonneg φ i
    have hE_nn : 0 ≤ E := sqNorm_nonneg _
    have hW_nn : 0 ≤ W := Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
    let u : Fin (n i.succ) → ℝ := fun r => |(θ i).W r ⬝ᵥ (a - a')|
    let v : Fin (n i.succ) → ℝ := fun r =>
      |(((θ i).W r - (θ' i).W r) ⬝ᵥ a') + ((θ i).b r - (θ' i).b r)|
    have hdiff_r : ∀ r : Fin (n i.succ),
        (activations σ θ x i.succ r - activations σ θ' x i.succ r) ^ 2 ≤ (u r + v r) ^ 2 := by
      intro r
      have hact : (activations σ θ x i.succ r - activations σ θ' x i.succ r) ^ 2 ≤
          ((((θ i).W r ⬝ᵥ a) + (θ i).b r) - (((θ' i).W r ⬝ᵥ a') + (θ' i).b r)) ^ 2 := by
        rw [activations_succ, activations_succ]
        by_cases hi : i.val < L
        · rw [ite_eq_left hi, ite_eq_left hi]; exact sq_le_sq.mpr (hLip _ _)
        · rw [ite_eq_right hi, ite_eq_right hi]
      have hsplit : |(((θ i).W r ⬝ᵥ a) + (θ i).b r) - (((θ' i).W r ⬝ᵥ a') + (θ' i).b r)| ≤
          u r + v r := by
        have hdecomp : (((θ i).W r ⬝ᵥ a) + (θ i).b r) - (((θ' i).W r ⬝ᵥ a') + (θ' i).b r) =
            ((θ i).W r ⬝ᵥ (a - a')) +
              ((((θ i).W r - (θ' i).W r) ⬝ᵥ a') + ((θ i).b r - (θ' i).b r)) := by
          simp only [dotProduct, Pi.sub_apply]
          calc (∑ j, (θ i).W r j * a j) + (θ i).b r - ((∑ j, (θ' i).W r j * a' j) + (θ' i).b r)
              = (∑ j, ((θ i).W r j * a j - (θ' i).W r j * a' j)) + ((θ i).b r - (θ' i).b r) := by
                rw [Finset.sum_sub_distrib]; ring
            _ = (∑ j, ((θ i).W r j * (a j - a' j) + ((θ i).W r j - (θ' i).W r j) * a' j)) +
                  ((θ i).b r - (θ' i).b r) := by
                congr 1; exact Finset.sum_congr rfl fun j _ => by ring
            _ = _ := by rw [Finset.sum_add_distrib, add_assoc]
        rw [hdecomp]; exact abs_add_le _ _
      have huv_nn : 0 ≤ u r + v r := add_nonneg (abs_nonneg _) (abs_nonneg _)
      exact le_trans hact (sq_le_sq.mpr (by rw [abs_of_nonneg huv_nn]; exact hsplit))
    let U := ∑ r : Fin (n i.succ), (u r) ^ 2
    let V := ∑ r : Fin (n i.succ), (v r) ^ 2
    let C := ∑ r : Fin (n i.succ), u r * v r
    have hsum_uv : sqNorm (activations σ θ x i.succ - activations σ θ' x i.succ) ≤ U + 2 * C + V := by
      calc sqNorm (activations σ θ x i.succ - activations σ θ' x i.succ)
          ≤ ∑ r : Fin (n i.succ), (u r + v r) ^ 2 := Finset.sum_le_sum fun r _ => hdiff_r r
        _ = ∑ r : Fin (n i.succ), ((u r) ^ 2 + 2 * (u r * v r) + (v r) ^ 2) :=
            Finset.sum_congr rfl fun r _ => by ring
        _ = U + 2 * C + V := by rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    have hU_le : U ≤ W * E := by
      have hterm : ∀ r : Fin (n i.succ), (u r) ^ 2 ≤ (∑ j : Fin (n i.castSucc), (θ i).W r j ^ 2) * E := by
        intro r; dsimp only [u]; rw [sq_abs]; exact sum_mul_sq_le Finset.univ ((θ i).W r) (a - a')
      calc U ≤ ∑ r : Fin (n i.succ), (∑ j : Fin (n i.castSucc), (θ i).W r j ^ 2) * E :=
            Finset.sum_le_sum fun r _ => hterm r
        _ = W * E := by rw [← Finset.sum_mul]; rfl
    have hV_le : V ≤ Δ * R := by
      have hterm : ∀ r : Fin (n i.succ),
          (v r) ^ 2 ≤ ((∑ j : Fin (n i.castSucc), (φ i).W r j ^ 2) + (φ i).b r ^ 2) * R := by
        intro r; dsimp only [v]; rw [sq_abs]
        exact affine_cauchy_schwarz ((φ i).W r) a' ((φ i).b r)
      calc V ≤ ∑ r : Fin (n i.succ),
              ((∑ j : Fin (n i.castSucc), (φ i).W r j ^ 2) + (φ i).b r ^ 2) * R :=
            Finset.sum_le_sum fun r _ => hterm r
        _ = Δ * R := by rw [← Finset.sum_mul, Finset.sum_add_distrib]; rfl
    have hC_sq : C ^ 2 ≤ U * V := sum_mul_sq_le Finset.univ u v
    have hU_nn : 0 ≤ U := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hV_nn : 0 ≤ V := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hW_le_P : W ≤ P := by
      have h1 : W ≤ layerParamSq θ i := le_add_of_nonneg_right (sqNorm_nonneg _)
      exact le_trans h1 (Finset.single_le_sum (fun m _ => layerParamSq_nonneg θ m) (Finset.mem_univ i))
    have hR_le : R ≤ (P + 1) ^ i.val * (sqNorm x + 1) := by
      have h1 := activations_sqNorm_bound hLip hZero θ' x i.castSucc
      have h2 : (paramSqNorm θ' + 1) ^ i.val ≤ (P + 1) ^ i.val :=
        pow_le_pow_left₀ (add_nonneg (paramSqNorm_nonneg θ') zero_le_one) (by linarith) _
      exact le_trans h1 (mul_le_mul_of_nonneg_right h2 hX_nn)
    have hU_bound : U ≤ P * A * S := by
      calc U ≤ W * E := hU_le
        _ ≤ P * E := mul_le_mul_of_nonneg_right hW_le_P hE_nn
        _ ≤ P * (A * S) := mul_le_mul_of_nonneg_left ih hP_nn
        _ = P * A * S := by ring
    have hV_bound : V ≤ ((P + 1) ^ i.val * (sqNorm x + 1)) * Δ := by
      calc V ≤ Δ * R := hV_le
        _ ≤ Δ * ((P + 1) ^ i.val * (sqNorm x + 1)) := mul_le_mul_of_nonneg_left hR_le hΔ_nn
        _ = ((P + 1) ^ i.val * (sqNorm x + 1)) * Δ := by ring
    set B := (P + 1) ^ i.val * (sqNorm x + 1)
    have hB_nn : 0 ≤ B := mul_nonneg (pow_nonneg (by linarith) _) hX_nn
    have hcoeff_eq : P * A + B = ((P + 1) ^ (i.val + 1) - P ^ (i.val + 1)) * (sqNorm x + 1) := by
      dsimp only [A, B]; rw [pow_succ', pow_succ']; ring
    have hmain : U + 2 * C + V ≤ (P * A + B) * (S + Δ) := by
      have hUV_sq : (Real.sqrt U + Real.sqrt V) ^ 2 = U + 2 * (Real.sqrt U * Real.sqrt V) + V := by
        rw [add_sq, Real.sq_sqrt hU_nn, Real.sq_sqrt hV_nn]; ring
      have hC_le_sqrt : C ≤ Real.sqrt U * Real.sqrt V := by
        have h1 : C ≤ Real.sqrt (C ^ 2) := by
          rw [Real.sqrt_sq_eq_abs]; exact le_abs_self C
        exact le_trans h1 (by rw [← Real.sqrt_mul hU_nn]; exact Real.sqrt_le_sqrt hC_sq)
      have h1 : U + 2 * C + V ≤ (Real.sqrt (P * A * S) + Real.sqrt (B * Δ)) ^ 2 := by
        have hle_s : Real.sqrt U + Real.sqrt V ≤ Real.sqrt (P * A * S) + Real.sqrt (B * Δ) :=
          add_le_add (Real.sqrt_le_sqrt hU_bound) (Real.sqrt_le_sqrt hV_bound)
        have hsq := mul_self_le_mul_self (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)) hle_s
        rw [← sq, ← sq, hUV_sq] at hsq
        linarith
      have hcs2 : (Real.sqrt (P * A * S) + Real.sqrt (B * Δ)) ^ 2 ≤ (P * A + B) * (S + Δ) := by
        rw [add_sq, Real.sq_sqrt (mul_nonneg (mul_nonneg hP_nn hA_nn) hS_nn),
          Real.sq_sqrt (mul_nonneg hB_nn hΔ_nn)]
        have h2 : 2 * Real.sqrt (P * A * S) * Real.sqrt (B * Δ) ≤ P * A * Δ + B * S := by
          have hsq_nn : 0 ≤ (Real.sqrt (P * A * Δ) - Real.sqrt (B * S)) ^ 2 := sq_nonneg _
          rw [sub_sq, Real.sq_sqrt (mul_nonneg (mul_nonneg hP_nn hA_nn) hΔ_nn),
            Real.sq_sqrt (mul_nonneg hB_nn hS_nn)] at hsq_nn
          have heq_r : Real.sqrt (P * A * S) * Real.sqrt (B * Δ) =
              Real.sqrt (P * A * Δ) * Real.sqrt (B * S) := by
            rw [← Real.sqrt_mul (mul_nonneg (mul_nonneg hP_nn hA_nn) hS_nn),
              ← Real.sqrt_mul (mul_nonneg (mul_nonneg hP_nn hA_nn) hΔ_nn)]
            congr 1; ring
          linarith
        linarith
      exact le_trans h1 hcs2
    calc sqNorm (activations σ θ x i.succ - activations σ θ' x i.succ)
        ≤ U + 2 * C + V := hsum_uv
      _ ≤ (P * A + B) * (S + Δ) := hmain
      _ = ((P + 1) ^ i.succ.val - P ^ i.succ.val) * (sqNorm x + 1) *
            prefixParamSq φ i.succ.val := by
          change (P * A + B) * (S + Δ) =
            ((P + 1) ^ (i.val + 1) - P ^ (i.val + 1)) * (sqNorm x + 1) *
              prefixParamSq φ (i.val + 1)
          rw [hcoeff_eq, prefixParamSq_succ]

end
end
end Paper.Ch1
