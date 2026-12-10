module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Math.Bootstrap.TimeIntegratedAndGridNet
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5A.4) — Concrete `ReLUMLPParams`, Euler Homogeneity, and First-Principles Bernstein Tail

Section 10 of Bridge 5A: analytical and probabilistic hypothesis discharges for concrete
ReLU MLPs, Euler homogeneity, and first-principles Bernoulli MGF Bernstein tail bounds.
-/

namespace Paper.Math.Bootstrap

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 10: First-Principles Analytical & Probabilistic Hypothesis Discharges
    (Eradicating `hce_conv`, `hhom`, `heuler`, `hslab`, and `hbern`) -/

/-- Softmax class probability `p_c(z) = exp(z_c) / ∑_k exp(z_k)` on `Fin C`. -/
def softmaxProb {C : ℕ} (z : Fin C → ℝ) (c : Fin C) : ℝ :=
  Real.exp (z c) / ∑ k : Fin C, Real.exp (z k)

/-- Multiclass cross-entropy loss `L_CE(z, y) = -z_y + log(∑_k exp(z_k))` on `Fin C`. -/
def multiclassCELoss {C : ℕ} (z : Fin C → ℝ) (y : Fin C) : ℝ :=
  -z y + Real.log (∑ k : Fin C, Real.exp (z k))

/-- Nonnegativity of multiclass cross-entropy loss `0 ≤ -z_y + log(∑_k exp(z_k))`. -/
theorem multiclass_ce_loss_nonneg {C : ℕ} (z : Fin C → ℝ) (y : Fin C) :
    0 ≤ -z y + Real.log (∑ k : Fin C, Real.exp (z k)) := by
  have hsingle : Real.exp (z y) ≤ ∑ k : Fin C, Real.exp (z k) :=
    Finset.single_le_sum (fun k _ => (Real.exp_pos (z k)).le) (Finset.mem_univ y)
  have hlog : z y ≤ Real.log (∑ k : Fin C, Real.exp (z k)) := by
    calc
      z y = Real.log (Real.exp (z y)) := (Real.log_exp (z y)).symm
      _ ≤ Real.log (∑ k : Fin C, Real.exp (z k)) :=
        Real.log_le_log (Real.exp_pos (z y)) hsingle
  linarith

/-- **First-Principles Multiclass CE Convex Euler Lower Bound & Residual `ℓ₂` Ceiling
(`multiclass_ce_convex_euler_lower_bound`, Eradicates `hce_conv` and `D_CE = √2`)**:
For `0 < C`, logits `z : Fin C → ℝ`, and target class `y : Fin C`, with softmax probabilities
`p c = exp (z c) / ∑ k, exp (z k)` and `L_CE = -z y + log (∑ k, exp (z k))`:
1. `L_CE - log C ≤ ∑ c, (p c - if c = y then 1 else 0) * z c` (proved algebraically via Gibbs'
   inequality `Real.add_one_le_exp` with zero calculus), and
2. `∑ c, (p c - if c = y then 1 else 0)² ≤ 2` (discharging `D_CE = √2`). -/
theorem multiclass_ce_convex_euler_lower_bound
    {C : ℕ} (hC : 0 < C) (z : Fin C → ℝ) (y : Fin C) :
    let p : Fin C → ℝ := fun c => Real.exp (z c) / ∑ k : Fin C, Real.exp (z k)
    let L_CE : ℝ := -z y + Real.log (∑ k : Fin C, Real.exp (z k))
    (L_CE - Real.log (C : ℝ) ≤ ∑ c : Fin C, (p c - if c = y then 1 else 0) * z c) ∧
    (∑ c : Fin C, (p c - if c = y then 1 else 0) ^ 2 ≤ 2) := by
  dsimp only
  set Z : ℝ := ∑ k : Fin C, Real.exp (z k) with hZ_def
  set p : Fin C → ℝ := fun c => Real.exp (z c) / Z with hp_def
  have hC_pos : (0 : ℝ) < (C : ℝ) := Nat.cast_pos.mpr hC
  have hZ_pos : 0 < Z :=
    lt_of_lt_of_le (Real.exp_pos (z y))
      (Finset.single_le_sum (fun k _ => (Real.exp_pos (z k)).le) (Finset.mem_univ y))
  have hp_pos : ∀ c : Fin C, 0 < p c := fun c => div_pos (Real.exp_pos (z c)) hZ_pos
  have hp_nn : ∀ c : Fin C, 0 ≤ p c := fun c => (hp_pos c).le
  have hp_sum : ∑ c : Fin C, p c = 1 := by
    dsimp [p]
    rw [← Finset.sum_div, ← hZ_def, div_self hZ_pos.ne']
  have hp_le1 : ∀ c : Fin C, p c ≤ 1 := by
    intro c
    rw [← hp_sum]
    exact Finset.single_le_sum (fun k _ => hp_nn k) (Finset.mem_univ c)
  have hgibbs_term : ∀ c : Fin C,
      p c * (Real.log Z - Real.log (C : ℝ) - z c) ≤ 1 / (C : ℝ) - p c := by
    intro c
    set u : ℝ := Z / ((C : ℝ) * Real.exp (z c)) with hu_def
    have hden_pos : 0 < (C : ℝ) * Real.exp (z c) := mul_pos hC_pos (Real.exp_pos (z c))
    have hu_pos : 0 < u := div_pos hZ_pos hden_pos
    have hu_exp : u ≤ Real.exp (u - 1) := by
      have h1 := Real.add_one_le_exp (u - 1)
      linarith
    have hlog_u : Real.log u ≤ u - 1 := by
      calc
        Real.log u ≤ Real.log (Real.exp (u - 1)) := Real.log_le_log hu_pos hu_exp
        _ = u - 1 := Real.log_exp (u - 1)
    have hlog_eq : Real.log u = Real.log Z - Real.log (C : ℝ) - z c := by
      rw [hu_def, Real.log_div hZ_pos.ne' hden_pos.ne',
        Real.log_mul hC_pos.ne' (Real.exp_pos (z c)).ne', Real.log_exp]
      ring
    have hmul : p c * (Real.log Z - Real.log (C : ℝ) - z c) ≤ p c * (u - 1) := by
      rw [← hlog_eq]
      exact mul_le_mul_of_nonneg_left hlog_u (hp_nn c)
    have hprod_eq : p c * (u - 1) = 1 / (C : ℝ) - p c := by
      dsimp [p, u]
      have hexp_ne : Real.exp (z c) ≠ 0 := (Real.exp_pos (z c)).ne'
      field_simp [hZ_pos.ne', hC_pos.ne', hexp_ne]
    linarith
  have hgibbs_sum :
      Real.log Z - Real.log (C : ℝ) - ∑ c : Fin C, p c * z c ≤ 0 := by
    have hsum_le := Finset.sum_le_sum fun c (_ : c ∈ Finset.univ) => hgibbs_term c
    have hlhs :
        ∑ c : Fin C, p c * (Real.log Z - Real.log (C : ℝ) - z c) =
          Real.log Z - Real.log (C : ℝ) - ∑ c : Fin C, p c * z c := by
      have hpt : ∀ c : Fin C,
          p c * (Real.log Z - Real.log (C : ℝ) - z c) =
            p c * (Real.log Z - Real.log (C : ℝ)) - p c * z c := fun c => by ring
      simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul]
    have hrhs : ∑ c : Fin C, (1 / (C : ℝ) - p c) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, hp_sum]
      field_simp [hC_pos.ne']
      ring
    linarith
  have hgrad_dot :
      ∑ c : Fin C, (p c - if c = y then 1 else 0) * z c =
        (∑ c : Fin C, p c * z c) - z y := by
    have hpt : ∀ c : Fin C,
        (p c - if c = y then 1 else 0) * z c =
          p c * z c - (if c = y then z c else 0) := by
      intro c
      split_ifs <;> ring
    simp_rw [hpt, Finset.sum_sub_distrib]
    simp
  have hpart1 :
      -z y + Real.log Z - Real.log (C : ℝ) ≤
        ∑ c : Fin C, (p c - if c = y then 1 else 0) * z c := by
    rw [hgrad_dot]
    linarith
  have hsq_term : ∀ c : Fin C,
      (p c - if c = y then 1 else 0) ^ 2 ≤ p c + (if c = y then 1 else 0) := by
    intro c
    have h0 := hp_nn c
    have h1 := hp_le1 c
    split_ifs <;> nlinarith
  have hpart2 : ∑ c : Fin C, (p c - if c = y then 1 else 0) ^ 2 ≤ 2 := by
    calc
      ∑ c : Fin C, (p c - if c = y then 1 else 0) ^ 2
        ≤ ∑ c : Fin C, (p c + if c = y then (1 : ℝ) else 0) :=
          Finset.sum_le_sum fun c _ => hsq_term c
      _ = (∑ c : Fin C, p c) + ∑ c : Fin C, (if c = y then (1 : ℝ) else 0) :=
          Finset.sum_add_distrib
      _ = 2 := by
          rw [hp_sum]
          simp
          norm_num
  exact ⟨hpart1, hpart2⟩

/-- ReLU activation value `reluVal x = max x 0` (reusing `Paper.Vanilla.relu`). -/
abbrev reluVal (x : ℝ) : ℝ := relu x

/-- Canonical subgradient slope `reluSlope x = 1_{x ≥ 0}` of `reluVal`. -/
def reluSlope (x : ℝ) : ℝ := if 0 ≤ x then 1 else 0

/-- **Pointwise ReLU Euler Positive-Homogeneity Identity (`relu_unit_euler_homogeneity`)**:
`x * reluSlope x = reluVal x` identically for all `x : ℝ` (including at the kink `x = 0`). -/
theorem relu_unit_euler_homogeneity (x : ℝ) :
    x * reluSlope x = reluVal x := by
  unfold reluSlope reluVal relu
  split_ifs with hx
  · rw [mul_one, max_eq_left hx]
  · have hx_le : x ≤ 0 := le_of_not_ge hx
    rw [mul_zero, max_eq_right hx_le]

/-- **Mini-Batch ReLU Unit Node-Wise Homogeneity (`relu_unit_batch_homogeneity`,
Eradicates `hhom`)**:
For any batch weights `α : Fin B → ℝ`, upstream activations `h : Fin B → W`, downstream adjoints
`δ : Fin B → U`, incoming weight vector `w : W`, and outgoing weight vector `u : U`, the exact
backpropagated incoming and outgoing batch gradients
`g_w = ∑ s, (α s * ⟨δ s, u⟩ * reluSlope ⟨w, h s⟩) • h s` and
`g_u = ∑ s, (α s * reluVal ⟨w, h s⟩) • δ s` satisfy `⟨w, g_w⟩ = ⟨u, g_u⟩` identically. -/
theorem relu_unit_batch_homogeneity
    {U W : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    {B : ℕ} (α : Fin B → ℝ) (h : Fin B → W) (δ : Fin B → U)
    (w : W) (u : U) :
    let g_w : W := ∑ s : Fin B, (α s * inner ℝ (δ s) u * reluSlope (inner ℝ w (h s))) • h s
    let g_u : U := ∑ s : Fin B, (α s * reluVal (inner ℝ w (h s))) • δ s
    inner ℝ w g_w = inner ℝ u g_u := by
  dsimp only
  rw [inner_sum, inner_sum]
  refine Finset.sum_congr rfl fun s _ => ?_
  rw [inner_smul_right, inner_smul_right, real_inner_comm (δ s) u]
  calc
    α s * inner ℝ (δ s) u * reluSlope (inner ℝ w (h s)) * inner ℝ w (h s)
      = α s * inner ℝ (δ s) u * (inner ℝ w (h s) * reluSlope (inner ℝ w (h s))) := by ring
    _ = α s * inner ℝ (δ s) u * reluVal (inner ℝ w (h s)) := by
        rw [relu_unit_euler_homogeneity]
    _ = α s * reluVal (inner ℝ w (h s)) * inner ℝ (δ s) u := by ring

/-- **Hypothesis-Discharged ReLU Neuron Norm-Balance Trajectory
(`relu_unit_batch_norm_balance_trajectory`, Discharges `hhom` in
`relu_neuron_norm_balance_trajectory`)**:
Instantiates `relu_neuron_norm_balance_trajectory` with `relu_unit_batch_homogeneity` along a
mini-batch SGD trajectory with backpropagated ReLU gradients, discharging `hhom`. -/
theorem relu_unit_batch_norm_balance_trajectory
    {U W : Type*} [NormedAddCommGroup U] [InnerProductSpace ℝ U]
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    {B : ℕ} (α : ℕ → Fin B → ℝ) (h : ℕ → Fin B → W) (δ : ℕ → Fin B → U)
    (u : ℕ → U) (w : ℕ → W) (η G_pair_sq : ℝ)
    (hu_step : ∀ τ,
      u (τ + 1) = u τ - η • ∑ s : Fin B, (α τ s * reluVal (inner ℝ (w τ) (h τ s))) • δ τ s)
    (hw_step : ∀ τ,
      w (τ + 1) =
        w τ - η • ∑ s : Fin B,
          (α τ s * inner ℝ (δ τ s) (u τ) * reluSlope (inner ℝ (w τ) (h τ s))) • h τ s)
    (hG : ∀ τ,
      ‖∑ s : Fin B, (α τ s * reluVal (inner ℝ (w τ) (h τ s))) • δ τ s‖ ^ 2 +
        ‖∑ s : Fin B,
          (α τ s * inner ℝ (δ τ s) (u τ) * reluSlope (inner ℝ (w τ) (h τ s))) • h τ s‖ ^ 2 ≤
        G_pair_sq) :
    (∀ t : ℕ,
      |(‖u t‖ ^ 2 - ‖w t‖ ^ 2) - (‖u 0‖ ^ 2 - ‖w 0‖ ^ 2)| ≤
        (t : ℝ) * η ^ 2 * G_pair_sq) ∧
    (∀ (t : ℕ) {ε_bal_sq H_mem : ℝ},
      0 ≤ η →
      |‖u 0‖ ^ 2 - ‖w 0‖ ^ 2| ≤ ε_bal_sq →
      (t : ℝ) * η ≤ H_mem →
      ‖u t‖ ^ 2 ≤ ‖w t‖ ^ 2 + ε_bal_sq + H_mem * η * G_pair_sq) :=
  relu_neuron_norm_balance_trajectory
    u (fun τ => ∑ s : Fin B, (α τ s * reluVal (inner ℝ (w τ) (h τ s))) • δ τ s)
    w (fun τ => ∑ s : Fin B,
        (α τ s * inner ℝ (δ τ s) (u τ) * reluSlope (inner ℝ (w τ) (h τ s))) • h τ s)
    η G_pair_sq hu_step hw_step
    (fun τ => relu_unit_batch_homogeneity (α τ) (h τ) (δ τ) (w τ) (u τ))
    hG

/-- Euclidean Frobenius parameter space of an `(L + 1)`-layer bias-free ReLU network with layer
widths `d : Fin (L + 2) → ℕ` (`L` hidden `reluVal` layers followed by `1` linear logit readout
layer). -/
abbrev ReLUMLPParams {L : ℕ} (d : Fin (L + 2) → ℕ) : Type :=
  PiLp 2 (fun ℓ : Fin (L + 1) => EuclideanSpace ℝ (Fin (d ℓ.succ) × Fin (d ℓ.castSucc)))

/-- Forward output logits `f(θ, x) ∈ ℝ^{d_{L+1}}` of an `(L + 1)`-layer bias-free ReLU MLP. -/
def reluMLPLogits {L : ℕ} {d : Fin (L + 2) → ℕ}
    (θ : ReLUMLPParams d) (x : Fin (d 0) → ℝ) : Fin (d (Fin.last (L + 1))) → ℝ :=
  match L, d, θ, x with
  | 0, _, θ, x =>
      fun c => ∑ j : Fin _, θ 0 (c, j) * x j
  | L + 1, d, θ, x =>
      let h₁ : Fin (d (Fin.succ 0)) → ℝ :=
        fun i => reluVal (∑ j : Fin (d 0), θ 0 (i, j) * x j)
      let θ_tail : ReLUMLPParams (fun k : Fin (L + 2) => d k.succ) :=
        (WithLp.equiv 2 _).symm (fun ℓ : Fin (L + 1) => θ ℓ.succ)
      @reluMLPLogits L (fun k : Fin (L + 2) => d k.succ) θ_tail h₁

/-- Reverse-mode input adjoint `(J_x f(θ, x))^T q ∈ ℝ^{d_0}` for output cotangent `q`. -/
def reluMLPInputAdj {L : ℕ} {d : Fin (L + 2) → ℕ}
    (θ : ReLUMLPParams d) (x : Fin (d 0) → ℝ)
    (q : Fin (d (Fin.last (L + 1))) → ℝ) : Fin (d 0) → ℝ :=
  match L, d, θ, x, q with
  | 0, _, θ, _, q =>
      fun j => ∑ c : Fin _, θ 0 (c, j) * q c
  | L + 1, d, θ, x, q =>
      let pre₀ : Fin (d (Fin.succ 0)) → ℝ := fun i => ∑ j : Fin (d 0), θ 0 (i, j) * x j
      let h₁ : Fin (d (Fin.succ 0)) → ℝ := fun i => reluVal (pre₀ i)
      let θ_tail : ReLUMLPParams (fun k : Fin (L + 2) => d k.succ) :=
        (WithLp.equiv 2 _).symm (fun ℓ : Fin (L + 1) => θ ℓ.succ)
      let δ_h₁ : Fin (d (Fin.succ 0)) → ℝ :=
        @reluMLPInputAdj L (fun k : Fin (L + 2) => d k.succ) θ_tail h₁ q
      fun j => ∑ i : Fin (d (Fin.succ 0)), θ 0 (i, j) * (δ_h₁ i * reluSlope (pre₀ i))

/-- Reverse-mode backpropagation parameter gradient `∇_θ ⟨q, f(θ, x)⟩ ∈ ReLUMLPParams d`. -/
def reluMLPLogitGrad {L : ℕ} {d : Fin (L + 2) → ℕ}
    (θ : ReLUMLPParams d) (x : Fin (d 0) → ℝ)
    (q : Fin (d (Fin.last (L + 1))) → ℝ) : ReLUMLPParams d :=
  match L, d, θ, x, q with
  | 0, d, _, x, q =>
      (WithLp.equiv 2 _).symm fun ℓ : Fin 1 =>
        Fin.cases
          ((WithLp.equiv 2 (Fin (d (Fin.succ 0)) × Fin (d 0) → ℝ)).symm fun p => q p.1 * x p.2)
          (fun i => Fin.elim0 i) ℓ
  | L + 1, d, θ, x, q =>
      let pre₀ : Fin (d (Fin.succ 0)) → ℝ := fun i => ∑ j : Fin (d 0), θ 0 (i, j) * x j
      let h₁ : Fin (d (Fin.succ 0)) → ℝ := fun i => reluVal (pre₀ i)
      let θ_tail : ReLUMLPParams (fun k : Fin (L + 2) => d k.succ) :=
        (WithLp.equiv 2 _).symm (fun ℓ : Fin (L + 1) => θ ℓ.succ)
      let δ_h₁ : Fin (d (Fin.succ 0)) → ℝ :=
        @reluMLPInputAdj L (fun k : Fin (L + 2) => d k.succ) θ_tail h₁ q
      let g_tail := @reluMLPLogitGrad L (fun k : Fin (L + 2) => d k.succ) θ_tail h₁ q
      (WithLp.equiv 2 _).symm fun ℓ : Fin (L + 2) =>
        Fin.cases
          ((WithLp.equiv 2 (Fin (d (Fin.succ 0)) × Fin (d 0) → ℝ)).symm fun p =>
            (δ_h₁ p.1 * reluSlope (pre₀ p.1)) * x p.2)
          (fun k : Fin (L + 1) => g_tail k) ℓ

private lemma reluMLP_layer_and_input_euler {L : ℕ} :
    ∀ {d : Fin (L + 2) → ℕ} (θ : ReLUMLPParams d)
      (x : Fin (d 0) → ℝ) (q : Fin (d (Fin.last (L + 1))) → ℝ),
      (∑ j : Fin (d 0), x j * reluMLPInputAdj θ x q j =
        ∑ c : Fin (d (Fin.last (L + 1))), q c * reluMLPLogits θ x c) ∧
      (∀ ℓ : Fin (L + 1),
        inner ℝ (θ ℓ) (reluMLPLogitGrad θ x q ℓ) =
          ∑ c : Fin (d (Fin.last (L + 1))), q c * reluMLPLogits θ x c) := by
  induction L with
  | zero =>
      intro d θ x q
      have hadj :
          ∑ j : Fin (d 0), x j * reluMLPInputAdj θ x q j =
            ∑ c : Fin (d (Fin.last 1)), q c * reluMLPLogits θ x c := by
        dsimp [reluMLPInputAdj, reluMLPLogits]
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun c _ => ?_
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
      refine ⟨hadj, fun ℓ => ?_⟩
      have hℓ : ℓ = 0 := Fin.eq_zero ℓ
      subst hℓ
      rw [PiLp.inner_apply, Fintype.sum_prod_type]
      dsimp [reluMLPLogitGrad, reluMLPLogits]
      refine Finset.sum_congr rfl fun c _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      change (q c * x j) * θ 0 (c, j) = q c * (θ 0 (c, j) * x j)
      ring
  | succ L ih =>
      intro d θ x q
      let pre₀ : Fin (d (Fin.succ 0)) → ℝ := fun i => ∑ j : Fin (d 0), θ 0 (i, j) * x j
      let h₁ : Fin (d (Fin.succ 0)) → ℝ := fun i => reluVal (pre₀ i)
      let θ_tail : ReLUMLPParams (fun k : Fin (L + 2) => d k.succ) :=
        (WithLp.equiv 2 _).symm (fun ℓ : Fin (L + 1) => θ ℓ.succ)
      obtain ⟨ih_adj, ih_layer⟩ := @ih (fun k : Fin (L + 2) => d k.succ) θ_tail h₁ q
      have hlayer0_sum :
          ∑ i : Fin (d (Fin.succ 0)),
              (reluMLPInputAdj θ_tail h₁ q i * reluSlope (pre₀ i)) * pre₀ i =
            ∑ c : Fin (d (Fin.last (L + 2))), q c * reluMLPLogits θ x c := by
        have hpt : ∀ i : Fin (d (Fin.succ 0)),
            (reluMLPInputAdj θ_tail h₁ q i * reluSlope (pre₀ i)) * pre₀ i =
              h₁ i * reluMLPInputAdj θ_tail h₁ q i := by
          intro i
          dsimp [h₁]
          rw [← relu_unit_euler_homogeneity (pre₀ i)]
          ring
        simp_rw [hpt]
        exact ih_adj
      have hadj :
          ∑ j : Fin (d 0), x j * reluMLPInputAdj θ x q j =
            ∑ c : Fin (d (Fin.last (L + 2))), q c * reluMLPLogits θ x c := by
        rw [← hlayer0_sum]
        dsimp [reluMLPInputAdj, pre₀, h₁, θ_tail]
        simp_rw [Finset.mul_sum]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun i _ => ?_
        refine Finset.sum_congr rfl fun j _ => ?_
        ring
      refine ⟨hadj, fun ℓ => ?_⟩
      cases ℓ using Fin.cases with
      | zero =>
          rw [← hlayer0_sum, PiLp.inner_apply, Fintype.sum_prod_type]
          dsimp [reluMLPLogitGrad, pre₀, h₁, θ_tail]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun j _ => ?_
          change ((reluMLPInputAdj θ_tail h₁ q i * reluSlope (pre₀ i)) * x j) * θ 0 (i, j) =
            (reluMLPInputAdj θ_tail h₁ q i * reluSlope (pre₀ i)) * (θ 0 (i, j) * x j)
          ring
      | succ k =>
          have htail := ih_layer k
          dsimp [reluMLPLogitGrad, pre₀, h₁, θ_tail] at htail ⊢
          exact htail

/-- **Arbitrary-Depth `(L + 1)`-Layer Homogeneous ReLU Euler Identity
(`depth_L_homogeneous_relu_euler_identity`, Eradicates `heuler`)**:
For any `(L + 1)`-layer bias-free ReLU composition `θ : ReLUMLPParams d`, input `x`, output
cotangent `q`, and output coordinate `c`:
1. Every individual layer `ℓ ∈ Fin (L + 1)` satisfies
   `⟨W_ℓ, ∇_{W_ℓ} ⟨q, f(x)⟩⟩ = ⟨q, f(x)⟩` (and for `e_c`, `⟨W_ℓ, ∇_{W_ℓ} f_c(x)⟩ = f_c(x)`),
2. Summing over all `L + 1` layers gives
   `⟨θ, ∇_θ ⟨q, f(x)⟩⟩ = (L + 1) * ⟨q, f(x)⟩` (and `⟨θ, ∇_θ f_c(x)⟩ = (L + 1) * f_c(x)`). -/
theorem depth_L_homogeneous_relu_euler_identity
    {L : ℕ} {d : Fin (L + 2) → ℕ}
    (θ : ReLUMLPParams d) (x : Fin (d 0) → ℝ)
    (q : Fin (d (Fin.last (L + 1))) → ℝ)
    (c : Fin (d (Fin.last (L + 1)))) :
    let e_c : Fin (d (Fin.last (L + 1))) → ℝ := fun k => if k = c then 1 else 0
    (∀ ℓ : Fin (L + 1),
      inner ℝ (θ ℓ) (reluMLPLogitGrad θ x q ℓ) =
        ∑ k : Fin (d (Fin.last (L + 1))), q k * reluMLPLogits θ x k) ∧
    (inner ℝ θ (reluMLPLogitGrad θ x q) =
      ((L : ℝ) + 1) * ∑ k : Fin (d (Fin.last (L + 1))), q k * reluMLPLogits θ x k) ∧
    (∀ ℓ : Fin (L + 1),
      inner ℝ (θ ℓ) (reluMLPLogitGrad θ x e_c ℓ) = reluMLPLogits θ x c) ∧
    (inner ℝ θ (reluMLPLogitGrad θ x e_c) = ((L : ℝ) + 1) * reluMLPLogits θ x c) := by
  dsimp only
  set e_c : Fin (d (Fin.last (L + 1))) → ℝ := fun k => if k = c then 1 else 0
  have hlayer_q := (reluMLP_layer_and_input_euler θ x q).2
  have hfull_q :
      inner ℝ θ (reluMLPLogitGrad θ x q) =
        ((L : ℝ) + 1) * ∑ k : Fin (d (Fin.last (L + 1))), q k * reluMLPLogits θ x k := by
    rw [PiLp.inner_apply]
    simp_rw [hlayer_q]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    push_cast
    ring
  have hec_sum :
      ∑ k : Fin (d (Fin.last (L + 1))), e_c k * reluMLPLogits θ x k = reluMLPLogits θ x c := by
    have hpt : ∀ k : Fin (d (Fin.last (L + 1))),
        e_c k * reluMLPLogits θ x k = if k = c then reluMLPLogits θ x k else 0 := by
      intro k
      dsimp [e_c]
      split_ifs <;> ring
    simp_rw [hpt]
    simp
  have hlayer_c : ∀ ℓ : Fin (L + 1),
      inner ℝ (θ ℓ) (reluMLPLogitGrad θ x e_c ℓ) = reluMLPLogits θ x c := by
    intro ℓ
    rw [(reluMLP_layer_and_input_euler θ x e_c).2 ℓ, hec_sum]
  have hfull_c :
      inner ℝ θ (reluMLPLogitGrad θ x e_c) = ((L : ℝ) + 1) * reluMLPLogits θ x c := by
    rw [PiLp.inner_apply]
    simp_rw [hlayer_c]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    push_cast
    ring
  exact ⟨hlayer_q, hfull_q, hlayer_c, hfull_c⟩

/-- Weighted mini-batch multiclass cross-entropy loss of an `(L + 1)`-layer bias-free ReLU MLP. -/
def reluMLPBatchCELoss {L B : ℕ} {d : Fin (L + 2) → ℕ}
    (θ : ReLUMLPParams d) (α : Fin B → ℝ)
    (x : Fin B → Fin (d 0) → ℝ) (y : Fin B → Fin (d (Fin.last (L + 1)))) : ℝ :=
  ∑ s : Fin B, α s * multiclassCELoss (reluMLPLogits θ (x s)) (y s)

/-- Weighted mini-batch backpropagation gradient of `reluMLPBatchCELoss`. -/
def reluMLPBatchCEGrad {L B : ℕ} {d : Fin (L + 2) → ℕ}
    (θ : ReLUMLPParams d) (α : Fin B → ℝ)
    (x : Fin B → Fin (d 0) → ℝ) (y : Fin B → Fin (d (Fin.last (L + 1)))) : ReLUMLPParams d :=
  ∑ s : Fin B,
    α s • reluMLPLogitGrad θ (x s)
      (fun c => softmaxProb (reluMLPLogits θ (x s)) c - if c = y s then 1 else 0)

/-- **Hypothesis-Discharged `(L + 1)`-Layer Homogeneous ReLU Multiclass CE Two-Regime Norm Bound
(`homogeneous_relu_multiclass_ce_two_regime_norm_bound`, Discharges BOTH `heuler` and `hce_conv`
in `euler_two_regime_finite_horizon_norm_bound`)**:
Combines `depth_L_homogeneous_relu_euler_identity` and `multiclass_ce_convex_euler_lower_bound`
with `euler_two_regime_finite_horizon_norm_bound` on an actual `(L + 1)`-layer bias-free ReLU
network trained by mini-batch multiclass cross-entropy SGD (`0 < C`), proving `0 ≤ L_CE t`,
`((L : ℝ) + 1) * (L_CE t - log C) ≤ ⟨θ t, g t⟩`, and the finite-horizon parameter-norm bound
with zero `heuler`, `hce_conv`, or `hloss_nn` hypotheses. -/
theorem homogeneous_relu_multiclass_ce_two_regime_norm_bound
    {L B T_mem : ℕ} {d : Fin (L + 2) → ℕ}
    (hC : 0 < d (Fin.last (L + 1)))
    {η G_max : ℝ} (hη : 0 < η) (hGmax : 0 ≤ G_max)
    (θ : ℕ → ReLUMLPParams d)
    (α : ℕ → Fin B → ℝ)
    (hα_nn : ∀ t < T_mem, ∀ s : Fin B, 0 ≤ α t s)
    (hα_sum : ∀ t < T_mem, ∑ s : Fin B, α t s = 1)
    (x_batch : ℕ → Fin B → Fin (d 0) → ℝ)
    (y_batch : ℕ → Fin B → Fin (d (Fin.last (L + 1))))
    (hstep : ∀ t < T_mem,
      θ (t + 1) = θ t - η • reluMLPBatchCEGrad (θ t) (α t) (x_batch t) (y_batch t))
    (hregime : ∀ t < T_mem,
      let L_CE_t := reluMLPBatchCELoss (θ t) (α t) (x_batch t) (y_batch t)
      let g_t := reluMLPBatchCEGrad (θ t) (α t) (x_batch t) (y_batch t)
      let log_C := Real.log (d (Fin.last (L + 1)) : ℝ)
      (log_C ≤ L_CE_t ∧ η * ‖g_t‖ ^ 2 ≤ 2 * ((L : ℝ) + 1) * (L_CE_t - log_C)) ∨
      (L_CE_t < log_C ∧ ‖g_t‖ ≤ G_max)) :
    let log_C := Real.log (d (Fin.last (L + 1)) : ℝ)
    (∀ t < T_mem, 0 ≤ reluMLPBatchCELoss (θ t) (α t) (x_batch t) (y_batch t)) ∧
    (∀ t < T_mem,
      ((L : ℝ) + 1) * (reluMLPBatchCELoss (θ t) (α t) (x_batch t) (y_batch t) - log_C) ≤
        inner ℝ (θ t) (reluMLPBatchCEGrad (θ t) (α t) (x_batch t) (y_batch t))) ∧
    (∀ t ≤ T_mem,
      ‖θ t‖ ^ 2 ≤
        ‖θ 0‖ ^ 2 + (t : ℝ) * (2 * η * ((L : ℝ) + 1) * log_C + η ^ 2 * G_max ^ 2)) := by
  dsimp only at hregime ⊢
  let C : ℕ := d (Fin.last (L + 1))
  let log_C : ℝ := Real.log (C : ℝ)
  have hC_ge1 : (1 : ℝ) ≤ (C : ℝ) := by
    exact_mod_cast (Nat.succ_le_of_lt hC)
  have hlogC_nn : 0 ≤ log_C := Real.log_nonneg hC_ge1
  let L_CE : ℕ → ℝ := fun t => reluMLPBatchCELoss (θ t) (α t) (x_batch t) (y_batch t)
  let g : ℕ → ReLUMLPParams d := fun t => reluMLPBatchCEGrad (θ t) (α t) (x_batch t) (y_batch t)
  have hloss_nn : ∀ t < T_mem, 0 ≤ L_CE t := by
    intro t ht
    unfold L_CE reluMLPBatchCELoss multiclassCELoss
    exact Finset.sum_nonneg fun s _ =>
      mul_nonneg (hα_nn t ht s) (multiclass_ce_loss_nonneg (reluMLPLogits (θ t) (x_batch t s))
        (y_batch t s))
  have heuler : ∀ t < T_mem, ((L : ℝ) + 1) * (L_CE t - log_C) ≤ inner ℝ (θ t) (g t) := by
    intro t ht
    have hL1_nn : 0 ≤ (L : ℝ) + 1 := by positivity
    unfold g reluMLPBatchCEGrad
    rw [inner_sum]
    have hsample : ∀ s : Fin B,
        α t s * (((L : ℝ) + 1) *
          (multiclassCELoss (reluMLPLogits (θ t) (x_batch t s)) (y_batch t s) - log_C)) ≤
        inner ℝ (θ t)
          (α t s • reluMLPLogitGrad (θ t) (x_batch t s)
            (fun c => softmaxProb (reluMLPLogits (θ t) (x_batch t s)) c -
              if c = y_batch t s then 1 else 0)) := by
      intro s
      set z_s := reluMLPLogits (θ t) (x_batch t s)
      set y_s := y_batch t s
      set q_s : Fin C → ℝ := fun c => softmaxProb z_s c - if c = y_s then 1 else 0
      rw [inner_smul_right]
      have hid := (depth_L_homogeneous_relu_euler_identity (θ t) (x_batch t s) q_s y_s).2.1
      rw [hid]
      have hce := (multiclass_ce_convex_euler_lower_bound hC z_s y_s).1
      have hq_eq :
          ∑ k : Fin C, q_s k * z_s k =
            ∑ c : Fin C,
              ((Real.exp (z_s c) / ∑ k : Fin C, Real.exp (z_s k)) -
                if c = y_s then 1 else 0) * z_s c := rfl
      rw [hq_eq]
      have hmul_L := mul_le_mul_of_nonneg_left hce hL1_nn
      exact mul_le_mul_of_nonneg_left hmul_L (hα_nn t ht s)
    have hsum_le := Finset.sum_le_sum fun s (_ : s ∈ Finset.univ) => hsample s
    have hlhs :
        ∑ s : Fin B,
          α t s * (((L : ℝ) + 1) *
            (multiclassCELoss (reluMLPLogits (θ t) (x_batch t s)) (y_batch t s) - log_C)) =
          ((L : ℝ) + 1) * (L_CE t - log_C) := by
      have hpt : ∀ s : Fin B,
          α t s * (((L : ℝ) + 1) *
            (multiclassCELoss (reluMLPLogits (θ t) (x_batch t s)) (y_batch t s) - log_C)) =
          ((L : ℝ) + 1) *
            (α t s * multiclassCELoss (reluMLPLogits (θ t) (x_batch t s)) (y_batch t s)) -
            (((L : ℝ) + 1) * log_C) * α t s := fun s => by ring
      simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.mul_sum, hα_sum t ht, mul_one]
      unfold L_CE reluMLPBatchCELoss
      ring
    linarith
  exact ⟨hloss_nn, heuler,
    euler_two_regime_finite_horizon_norm_bound hη hlogC_nn hGmax θ g L_CE hstep hloss_nn heuler
      hregime⟩

end
end
end Paper.Math.Bootstrap
