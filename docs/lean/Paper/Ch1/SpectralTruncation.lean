module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Paper.Ch1.Parseval
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Shared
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

private lemma tanh_abs_sub_le : ∀ a b : ℝ, |Real.tanh a - Real.tanh b| ≤ |a - b| := by
  have hderiv : ∀ x : ℝ, HasDerivAt Real.tanh ((Real.cosh x) ^ 2)⁻¹ x := by
    intro x
    have hcosh : Real.cosh x ≠ 0 := (Real.cosh_pos x).ne'
    have h := (Real.hasDerivAt_sinh x).div (Real.hasDerivAt_cosh x) hcosh
    have hid : (Real.cosh x * Real.cosh x - Real.sinh x * Real.sinh x) / Real.cosh x ^ 2 =
        (Real.cosh x ^ 2)⁻¹ := by
      have hcs : Real.cosh x ^ 2 - Real.sinh x ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq x
      rw [show Real.cosh x * Real.cosh x - Real.sinh x * Real.sinh x = 1 by nlinarith [hcs]]
      rw [one_div]
    rw [hid] at h
    exact h.congr_of_eventuallyEq (Filter.Eventually.of_forall fun y => Real.tanh_eq_sinh_div_cosh y)
  intro a b
  have hbound : ∀ x ∈ (Set.univ : Set ℝ), ‖((Real.cosh x) ^ 2)⁻¹‖ ≤ (1 : ℝ) := by
    intro x _
    rw [Real.norm_eq_abs, abs_of_nonneg (by positivity)]
    have hc1 : 1 ≤ Real.cosh x := Real.one_le_cosh x
    exact inv_le_one_of_one_le₀ (by nlinarith)
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := Real.tanh) (f' := fun x => ((Real.cosh x) ^ 2)⁻¹)
    (fun x _ => (hderiv x).hasDerivWithinAt) hbound convex_univ (Set.mem_univ b) (Set.mem_univ a)
  simpa [Real.norm_eq_abs, one_mul] using hmv

private lemma relu_abs_sub_le : ∀ a b : ℝ, |relu a - relu b| ≤ |a - b| := by
  intro a b
  unfold relu
  rcases le_total a 0 with ha | ha <;> rcases le_total b 0 with hb | hb
  · rw [max_eq_right ha, max_eq_right hb, sub_self, abs_zero]; exact abs_nonneg _
  · rw [max_eq_right ha, max_eq_left hb, zero_sub, abs_neg, abs_of_nonneg hb, abs_sub_comm a b]
    exact le_trans (by linarith) (le_abs_self (b - a))
  · rw [max_eq_left ha, max_eq_right hb, sub_zero, abs_of_nonneg ha]
    exact le_trans (by linarith) (le_abs_self (a - b))
  · rw [max_eq_left ha, max_eq_left hb]

/-- Three-point bump error on `x ∈ {-1, 0, 1}` with targets `(0, 1, 0)`. -/
def threePointBumpErr (f : ℝ → ℝ) : ℝ :=
  max (|f (-1) - 0|) (max (|f 0 - 1|) (|f 1 - 0|))

private lemma monotone_one_unit_bump_ge_half {σ : ℝ → ℝ} (hmono : Monotone σ)
    (v w b c : ℝ) :
    (1 / 2 : ℝ) ≤ threePointBumpErr (fun x => v * σ (w * x + b) + c) := by
  set f : ℝ → ℝ := fun x => v * σ (w * x + b) + c
  have hbet : min (f (-1)) (f 1) ≤ f 0 ∧ f 0 ≤ max (f (-1)) (f 1) := by
    rcases le_total 0 w with hw | hw
    · have h1 : σ (w * (-1) + b) ≤ σ (w * 0 + b) := hmono (by linarith)
      have h2 : σ (w * 0 + b) ≤ σ (w * 1 + b) := hmono (by linarith)
      rcases le_total 0 v with hv | hv
      · have hf1 : f (-1) ≤ f 0 := by dsimp [f]; nlinarith
        have hf2 : f 0 ≤ f 1 := by dsimp [f]; nlinarith
        exact ⟨le_trans (min_le_left _ _) hf1, le_trans hf2 (le_max_right _ _)⟩
      · have hf1 : f 0 ≤ f (-1) := by dsimp [f]; nlinarith
        have hf2 : f 1 ≤ f 0 := by dsimp [f]; nlinarith
        exact ⟨le_trans (min_le_right _ _) hf2, le_trans hf1 (le_max_left _ _)⟩
    · have h1 : σ (w * 1 + b) ≤ σ (w * 0 + b) := hmono (by linarith)
      have h2 : σ (w * 0 + b) ≤ σ (w * (-1) + b) := hmono (by linarith)
      rcases le_total 0 v with hv | hv
      · have hf1 : f 1 ≤ f 0 := by dsimp [f]; nlinarith
        have hf2 : f 0 ≤ f (-1) := by dsimp [f]; nlinarith
        exact ⟨le_trans (min_le_right _ _) hf1, le_trans hf2 (le_max_left _ _)⟩
      · have hf1 : f 0 ≤ f 1 := by dsimp [f]; nlinarith
        have hf2 : f (-1) ≤ f 0 := by dsimp [f]; nlinarith
        exact ⟨le_trans (min_le_left _ _) hf2, le_trans hf1 (le_max_right _ _)⟩
  have hle_max : f 0 ≤ max (|f (-1)|) (|f 1|) :=
    le_trans hbet.2 (max_le_max (le_abs_self _) (le_abs_self _))
  unfold threePointBumpErr
  rcases le_total (f 0) (1 / 2) with h | h
  · have h1 : 1 / 2 ≤ |f 0 - 1| := by rw [abs_of_nonpos (by linarith)]; linarith
    exact le_trans h1 (le_trans (le_max_left _ _) (le_max_right _ _))
  · rcases le_total (|f (-1)|) (|f 1|) with hm | hm
    · rw [max_eq_right hm] at hle_max
      have h1 : 1 / 2 ≤ |f 1 - 0| := by simpa using le_trans h hle_max
      exact le_trans h1 (le_trans (le_max_right _ _) (le_max_right _ _))
    · rw [max_eq_left hm] at hle_max
      have h1 : 1 / 2 ≤ |f (-1) - 0| := by simpa using le_trans h hle_max
      exact le_trans h1 (le_max_left _ _)

private lemma tanh_three_gt : 31 / 32 < Real.tanh 3 := by
  have hexp3 : (10 : ℝ) ≤ Real.exp 3 := by
    have h1 := Real.sum_le_exp_of_nonneg (show (0 : ℝ) ≤ 3 by norm_num) 4
    simp [Finset.sum_range_succ, Nat.factorial] at h1
    linarith
  have hexp6 : (100 : ℝ) ≤ Real.exp 6 := by
    have hsq : Real.exp 6 = Real.exp 3 * Real.exp 3 := by
      rw [← Real.exp_add]; norm_num
    rw [hsq]; nlinarith
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hpos : 0 < Real.exp 3 + Real.exp (-3) := by positivity
  have hneg : Real.exp (-3) = (Real.exp 3)⁻¹ := Real.exp_neg 3
  have hexp3_pos : 0 < Real.exp 3 := Real.exp_pos 3
  have hmul : (Real.exp 3 - Real.exp (-3)) / 2 / ((Real.exp 3 + Real.exp (-3)) / 2) =
      (Real.exp 6 - 1) / (Real.exp 6 + 1) := by
    have h6 : Real.exp 6 = Real.exp 3 * Real.exp 3 := by rw [← Real.exp_add]; norm_num
    rw [hneg, h6]; field_simp [hexp3_pos.ne']
  rw [hmul, lt_div_iff₀ (by positivity : (0 : ℝ) < Real.exp 6 + 1)]
  linarith

/-- **Theorem 1.3 (Arbitrary-Depth Spectral Truncation and Function-Space Converse)**:
1. **Activation Scope**: Both `Real.tanh` and `relu` are 1-Lipschitz with `σ 0 = 0`, whereas the
   Gaussian bump `exp(-z²)` fails `σ 0 = 0`.
2. **(A) Direct Arbitrary-Depth Bound**: For any 1-Lipschitz `σ` with `σ 0 = 0`, any depth `L`,
   and any truncation `θ'` with `paramSqNorm θ' ≤ paramSqNorm θ` (in particular any orthogonal
   projection `θ' = P_{U_m}(θ)`), every input `x` and output coordinate `o` satisfy
   `(eval σ θ x o - eval σ θ' x o)² ≤ ((‖θ‖² + 1)^{L+1} - (‖θ‖²)^{L+1}) (‖x‖² + 1) ‖θ - θ'‖²`.
3. **(B) Function-Space Converse (`M₀ ⊂neq_{fn} M₁`)**:
   - Every monotone 1-unit network (`tanh` or `relu`) incurs `≥ 1/2` error on the 3-point bump.
   - Two-unit networks (`M₁`) achieve exact `0` error for `relu` and `< 1/32` error for `Real.tanh`.
   - Quantitative tail lower bound: if `θ'` lies in the 1-unit monotone family (`err(θ') ≥ 1/2`)
     and `θ` achieves `err < 1/2` at depth `L = 1` with `paramSqNorm θ' ≤ paramSqNorm θ`, then
     `(1/2 - err)² ≤ 2 * (2 * paramSqNorm θ + 1) * paramSqNorm (paramSub θ θ')`.
   - Non-monotone Gaussian bump achieves `0` error inside `M₀`. -/
theorem theorem_1_3_spectral_truncation_and_converse :
    -- 1. Activation scope
    ((∀ a b, |Real.tanh a - Real.tanh b| ≤ |a - b|) ∧ Real.tanh 0 = 0 ∧
     (∀ a b, |relu a - relu b| ≤ |a - b|) ∧ relu 0 = 0 ∧
     Real.exp (-(0 : ℝ) ^ 2) ≠ 0) ∧
    -- 2. (A) Direct arbitrary-depth L spectral truncation bound
    (∀ {L : ℕ} {n : Fin (L + 2) → ℕ} {σ : ℝ → ℝ},
      (∀ a b, |σ a - σ b| ≤ |a - b|) → σ 0 = 0 →
      ∀ (θ θ' : Params n), paramSqNorm θ' ≤ paramSqNorm θ →
      ∀ (x : Fin (n 0) → ℝ) (o : Fin (n (Fin.last (L + 1)))),
        (eval σ θ x o - eval σ θ' x o) ^ 2 ≤
          ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
            (sqNorm x + 1) * paramSqNorm (paramSub θ θ')) ∧
    -- 3. (B) Function-space separation converse (monotone M₀ vs M₁, tail lower bound, Gaussian exclusion)
    ((∀ {σ : ℝ → ℝ}, Monotone σ → ∀ v w b c,
        (1 / 2 : ℝ) ≤ threePointBumpErr (fun x => v * σ (w * x + b) + c)) ∧
     (∃ v₁ w₁ b₁ v₂ w₂ b₂ c : ℝ,
        threePointBumpErr (fun x => v₁ * relu (w₁ * x + b₁) + v₂ * relu (w₂ * x + b₂) + c) = 0) ∧
     (∃ v₁ w₁ b₁ v₂ w₂ b₂ c : ℝ,
        threePointBumpErr
          (fun x => v₁ * Real.tanh (w₁ * x + b₁) + v₂ * Real.tanh (w₂ * x + b₂) + c) < 1 / 32) ∧
     (∀ {n : Fin 3 → ℕ} {σ : ℝ → ℝ} (_hn0 : n 0 = 1) (hn2 : n (Fin.last 2) = 1),
        (∀ a b, |σ a - σ b| ≤ |a - b|) → σ 0 = 0 →
        ∀ (θ θ' : Params n), paramSqNorm θ' ≤ paramSqNorm θ →
        let f : ℝ → ℝ := fun a => eval σ θ (fun _ => a) ⟨0, by rw [hn2]; exact Nat.zero_lt_one⟩
        let f' : ℝ → ℝ := fun a => eval σ θ' (fun _ => a) ⟨0, by rw [hn2]; exact Nat.zero_lt_one⟩
        (1 / 2 : ℝ) ≤ threePointBumpErr f' →
        threePointBumpErr f < 1 / 2 →
          (1 / 2 - threePointBumpErr f) ^ 2 ≤
            2 * (2 * paramSqNorm θ + 1) * paramSqNorm (paramSub θ θ')) ∧
     threePointBumpErr (fun x => Real.exp (-(x ^ 2))) < 1 / 2) := by
  have hdirect : ∀ {L : ℕ} {n : Fin (L + 2) → ℕ} {σ : ℝ → ℝ},
      (∀ a b, |σ a - σ b| ≤ |a - b|) → σ 0 = 0 →
      ∀ (θ θ' : Params n), paramSqNorm θ' ≤ paramSqNorm θ →
      ∀ (x : Fin (n 0) → ℝ) (o : Fin (n (Fin.last (L + 1)))),
        (eval σ θ x o - eval σ θ' x o) ^ 2 ≤
          ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
            (sqNorm x + 1) * paramSqNorm (paramSub θ θ') := by
    intro L n σ hLip hZero θ θ' hnorm x o
    have h1 := activations_diff_sqNorm_bound hLip hZero θ θ' hnorm x (Fin.last (L + 1))
    have hcoord : (eval σ θ x o - eval σ θ' x o) ^ 2 ≤
        sqNorm (activations σ θ x (Fin.last (L + 1)) - activations σ θ' x (Fin.last (L + 1))) := by
      simpa [eval, sqNorm, Pi.sub_apply] using
        Finset.single_le_sum
          (f := fun r => (activations σ θ x (Fin.last (L + 1)) r -
            activations σ θ' x (Fin.last (L + 1)) r) ^ 2)
          (fun r _ => sq_nonneg _) (Finset.mem_univ o)
    have hpref : prefixParamSq (paramSub θ θ') (Fin.last (L + 1)).val ≤
        paramSqNorm (paramSub θ θ') :=
      prefixParamSq_le_paramSqNorm _ _
    have hcoeff_nn : 0 ≤ ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) * (sqNorm x + 1) :=
      mul_nonneg (sub_nonneg.mpr (pow_le_pow_left₀ (paramSqNorm_nonneg θ) (by linarith) _))
        (add_nonneg (sqNorm_nonneg x) zero_le_one)
    calc (eval σ θ x o - eval σ θ' x o) ^ 2
        ≤ ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
            (sqNorm x + 1) * prefixParamSq (paramSub θ θ') (L + 1) := le_trans hcoord h1
      _ ≤ ((paramSqNorm θ + 1) ^ (L + 1) - (paramSqNorm θ) ^ (L + 1)) *
            (sqNorm x + 1) * paramSqNorm (paramSub θ θ') :=
          mul_le_mul_of_nonneg_left hpref hcoeff_nn
  refine ⟨⟨tanh_abs_sub_le, Real.tanh_zero, relu_abs_sub_le, by simp [relu], by simp⟩,
    hdirect, ⟨fun hmono v w b c => monotone_one_unit_bump_ge_half hmono v w b c, ?_, ?_, ?_, ?_⟩⟩
  · -- ReLU 2-unit exact bump: 1 - relu(x) - relu(-x)
    refine ⟨-1, 1, 0, -1, -1, 0, 1, ?_⟩
    unfold threePointBumpErr relu
    norm_num
  · -- tanh 2-unit near-exact bump: (1/2) (tanh(6x + 3) - tanh(6x - 3))
    refine ⟨1 / 2, 6, 3, -1 / 2, 6, -3, 0, ?_⟩
    have h3 : 31 / 32 < Real.tanh 3 := tanh_three_gt
    have h9 : Real.tanh 3 < Real.tanh 9 := by
      have hsub : Real.tanh 9 - Real.tanh 3 =
          Real.sinh 6 / (Real.cosh 9 * Real.cosh 3) := by
        rw [Real.tanh_eq_sinh_div_cosh, Real.tanh_eq_sinh_div_cosh]
        have h1 : Real.cosh 9 ≠ 0 := (Real.cosh_pos 9).ne'
        have h2 : Real.cosh 3 ≠ 0 := (Real.cosh_pos 3).ne'
        rw [div_sub_div _ _ h1 h2]
        have hs : Real.sinh 9 * Real.cosh 3 - Real.cosh 9 * Real.sinh 3 = Real.sinh 6 := by
          have := Real.sinh_sub 9 3
          norm_num at this; linarith
        rw [hs]
      have hsinh6 : 0 < Real.sinh 6 := by
        rw [Real.sinh_eq]
        have : Real.exp (-6) < Real.exp 6 := Real.exp_lt_exp.mpr (by norm_num)
        linarith
      have hpos : 0 < Real.sinh 6 / (Real.cosh 9 * Real.cosh 3) :=
        div_pos hsinh6 (mul_pos (Real.cosh_pos 9) (Real.cosh_pos 3))
      linarith
    have hlt1 : Real.tanh 9 < 1 := by
      rw [Real.tanh_eq_sinh_div_cosh, div_lt_one (Real.cosh_pos 9)]
      rw [Real.sinh_eq, Real.cosh_eq]
      have : 0 < Real.exp (-9) := Real.exp_pos (-9)
      linarith
    have h3lt1 : Real.tanh 3 < 1 := lt_trans h9 hlt1
    unfold threePointBumpErr
    refine max_lt ?_ (max_lt ?_ ?_)
    · dsimp only
      have hv : (1 / 2 : ℝ) * Real.tanh (6 * (-1) + 3) + (-1 / 2) * Real.tanh (6 * (-1) + -3) + 0 =
          (1 / 2) * (Real.tanh 9 - Real.tanh 3) := by
        have hm3 : Real.tanh (6 * (-1) + 3) = -Real.tanh 3 := by
          rw [show (6 * (-1) + 3 : ℝ) = -3 by norm_num, Real.tanh_neg]
        have hm9 : Real.tanh (6 * (-1) + -3) = -Real.tanh 9 := by
          rw [show (6 * (-1) + -3 : ℝ) = -9 by norm_num, Real.tanh_neg]
        rw [hm3, hm9]; ring
      rw [hv, sub_zero, abs_of_pos (by linarith)]; linarith
    · dsimp only
      have hv : (1 / 2 : ℝ) * Real.tanh (6 * 0 + 3) + (-1 / 2) * Real.tanh (6 * 0 + -3) + 0 =
          Real.tanh 3 := by
        have hm3 : Real.tanh (6 * 0 + -3) = -Real.tanh 3 := by
          rw [show (6 * 0 + -3 : ℝ) = -3 by norm_num, Real.tanh_neg]
        have hp3 : Real.tanh (6 * 0 + 3) = Real.tanh 3 := by norm_num
        rw [hp3, hm3]; ring
      rw [hv, abs_of_neg (by linarith)]; linarith
    · dsimp only
      have hv : (1 / 2 : ℝ) * Real.tanh (6 * 1 + 3) + (-1 / 2) * Real.tanh (6 * 1 + -3) + 0 =
          (1 / 2) * (Real.tanh 9 - Real.tanh 3) := by
        have hp9 : Real.tanh (6 * 1 + 3) = Real.tanh 9 := by norm_num
        have hp3 : Real.tanh (6 * 1 + -3) = Real.tanh 3 := by norm_num
        rw [hp9, hp3]; ring
      rw [hv, sub_zero, abs_of_pos (by linarith)]; linarith
  · -- Quantitative Parseval tail lower bound at depth L = 1
    intro n σ hn0 hn2 hLip hZero θ θ' hnorm f f' hf' hf
    have hpt : ∀ a ∈ ({-1, 0, 1} : Finset ℝ),
        (f a - f' a) ^ 2 ≤ 2 * (2 * paramSqNorm θ + 1) * paramSqNorm (paramSub θ θ') := by
      intro a ha
      have hsq : sqNorm (fun _ : Fin (n 0) => a) ≤ 1 := by
        unfold sqNorm
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, hn0, one_nsmul]
        simp only [Finset.mem_insert, Finset.mem_singleton] at ha
        rcases ha with rfl | rfl | rfl <;> norm_num
      have hbd := hdirect hLip hZero θ θ' hnorm (fun _ => a) ⟨0, by rw [hn2]; exact Nat.zero_lt_one⟩
      have hpoly : (paramSqNorm θ + 1) ^ (1 + 1) - (paramSqNorm θ) ^ (1 + 1) =
          2 * paramSqNorm θ + 1 := by ring
      rw [hpoly] at hbd
      have hmul : (2 * paramSqNorm θ + 1) * (sqNorm (fun _ : Fin (n 0) => a) + 1) ≤
          2 * (2 * paramSqNorm θ + 1) := by
        have hnn : 0 ≤ 2 * paramSqNorm θ + 1 := by linarith [paramSqNorm_nonneg θ]
        nlinarith
      exact le_trans hbd (mul_le_mul_of_nonneg_right hmul (paramSqNorm_nonneg _))
    have hdiff_le : ∀ a y : ℝ, a ∈ ({-1, 0, 1} : Finset ℝ) →
        |f' a - y| - |f a - y| ≤ |f a - f' a| := by
      intro a y _
      have htri : |f' a - y| ≤ |f' a - f a| + |f a - y| := by
        simpa [sub_add_sub_cancel] using abs_add_le (f' a - f a) (f a - y)
      rw [abs_sub_comm (f' a) (f a)] at htri
      linarith
    have hex : ∃ a ∈ ({-1, 0, 1} : Finset ℝ), 1 / 2 - threePointBumpErr f ≤ |f a - f' a| := by
      unfold threePointBumpErr at hf' ⊢
      rcases le_max_iff.mp hf' with h1 | h23
      · refine ⟨-1, by simp, ?_⟩
        have hle := hdiff_le (-1) 0 (by simp)
        have hfm : |f (-1) - 0| ≤ max (|f (-1) - 0|) (max (|f 0 - 1|) (|f 1 - 0|)) := le_max_left _ _
        linarith
      · rcases le_max_iff.mp h23 with h2 | h3
        · refine ⟨0, by simp, ?_⟩
          have hle := hdiff_le 0 1 (by simp)
          have hfm : |f 0 - 1| ≤ max (|f (-1) - 0|) (max (|f 0 - 1|) (|f 1 - 0|)) :=
            le_trans (le_max_left _ _) (le_max_right _ _)
          linarith
        · refine ⟨1, by simp, ?_⟩
          have hle := hdiff_le 1 0 (by simp)
          have hfm : |f 1 - 0| ≤ max (|f (-1) - 0|) (max (|f 0 - 1|) (|f 1 - 0|)) :=
            le_trans (le_max_right _ _) (le_max_right _ _)
          linarith
    rcases hex with ⟨a, ha, hgap⟩
    have hsq := mul_self_le_mul_self (by linarith) hgap
    rw [← sq, ← sq, sq_abs] at hsq
    exact le_trans hsq (hpt a ha)
  · -- Gaussian bump counterexample: exp(-x²) achieves < 1/2 error (at x = ±1, exp(-1) < 1/2)
    have hexp1 : (2 : ℝ) < Real.exp 1 := by
      have h1 := Real.sum_le_exp_of_nonneg (show (0 : ℝ) ≤ 1 by norm_num) 3
      simp [Finset.sum_range_succ, Nat.factorial] at h1
      linarith
    have hexp_neg : Real.exp (-1) < 1 / 2 := by
      rw [Real.exp_neg, inv_lt_comm₀ (Real.exp_pos 1) (by norm_num)]
      linarith
    unfold threePointBumpErr
    refine max_lt ?_ (max_lt ?_ ?_)
    · dsimp only
      rw [show -((-1 : ℝ) ^ 2) = -1 by norm_num, sub_zero, abs_of_pos (Real.exp_pos (-1))]
      exact hexp_neg
    · norm_num
    · dsimp only
      rw [show -((1 : ℝ) ^ 2) = -1 by norm_num, sub_zero, abs_of_pos (Real.exp_pos (-1))]
      exact hexp_neg

end
end
end Paper.Ch1
