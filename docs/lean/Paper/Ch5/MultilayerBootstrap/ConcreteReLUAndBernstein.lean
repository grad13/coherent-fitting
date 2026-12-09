module

public import Paper.Shared
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Ch5.MultilayerBootstrap.TimeIntegratedAndGridNet
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5A.4) — Concrete `ReLUMLPParams`, Euler Homogeneity, and First-Principles Bernstein Tail

Section 10 of Bridge 5A: analytical and probabilistic hypothesis discharges for concrete
ReLU MLPs, Euler homogeneity, and first-principles Bernoulli MGF Bernstein tail bounds.
-/

namespace Paper.Ch5Bridge5A

open Paper.Shared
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

/-- ReLU activation value `reluVal x = max x 0` (reusing `Paper.Shared.relu`). -/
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
Plugs `relu_unit_batch_homogeneity` directly into `relu_neuron_norm_balance_trajectory` along any
mini-batch SGD trajectory with backpropagated ReLU gradients, eliminating `hhom` completely. -/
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

/-- **Bounded 1D Marginal Density Implies `O(η / ‖w‖)` Slab Gate-Flip Bound
(`marginal_density_implies_slab_flip_bound`, Eradicates `hslab`)**:
From bounded 1D marginal slab mass `∀ (u : W) (r : ℝ), ‖u‖ = 1 → 0 ≤ r → slabMass u r ≤ 2 * M_dens * r`
and `‖Δw‖ ≤ G_w`, `‖x‖ ≤ R`, `0 < ‖w‖` (`0 ≤ M_dens`, `0 ≤ R`, `0 ≤ η`):
1. `‖(‖w‖⁻¹) • w‖ = 1`,
2. Any sample `x` (`‖x‖ ≤ R`) whose pre-activation flips sign across `w ↦ w - η • Δw`
   (`⟨w, x⟩ * ⟨w - η • Δw, x⟩ ≤ 0`) falls inside the unit-normal slab
   `|⟨(‖w‖⁻¹) • w, x⟩| ≤ η * ‖Δw‖ * R / ‖w‖`, and
3. `slabMass ((‖w‖⁻¹) • w) (η * ‖Δw‖ * R / ‖w‖) ≤ (2 * M_dens * G_w * R) * η / ‖w‖`. -/
theorem marginal_density_implies_slab_flip_bound
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (slabMass : W → ℝ → ℝ)
    {M_dens G_w R η : ℝ}
    (hM : 0 ≤ M_dens) (hR : 0 ≤ R) (hη : 0 ≤ η)
    (hdens : ∀ (u : W) (r : ℝ), ‖u‖ = 1 → 0 ≤ r → slabMass u r ≤ 2 * M_dens * r)
    (w Δw : W) (hw : 0 < ‖w‖) (hΔw : ‖Δw‖ ≤ G_w) :
    ‖(‖w‖⁻¹) • w‖ = 1 ∧
    (∀ x : W, ‖x‖ ≤ R → inner ℝ w x * inner ℝ (w - η • Δw) x ≤ 0 →
      |inner ℝ ((‖w‖⁻¹) • w) x| ≤ η * ‖Δw‖ * R / ‖w‖) ∧
    slabMass ((‖w‖⁻¹) • w) (η * ‖Δw‖ * R / ‖w‖) ≤ (2 * M_dens * G_w * R) * η / ‖w‖ := by
  have hunit : ‖(‖w‖⁻¹) • w‖ = 1 := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hw.le),
      inv_mul_cancel₀ hw.ne']
  have hflip_in_slab : ∀ x : W, ‖x‖ ≤ R → inner ℝ w x * inner ℝ (w - η • Δw) x ≤ 0 →
      |inner ℝ ((‖w‖⁻¹) • w) x| ≤ η * ‖Δw‖ * R / ‖w‖ := by
    intro x hx hflip
    have hlin : inner ℝ (w - η • Δw) x = inner ℝ w x + (-η * inner ℝ Δw x) := by
      rw [inner_sub_left, inner_smul_left]
      simp
      ring
    rw [hlin] at hflip
    have hstep_abs : |-η * inner ℝ Δw x| ≤ η * ‖Δw‖ * R := by
      rw [abs_mul, abs_neg, abs_of_nonneg hη]
      calc
        η * |inner ℝ Δw x|
          ≤ η * (‖Δw‖ * ‖x‖) := mul_le_mul_of_nonneg_left (abs_real_inner_le_norm Δw x) hη
        _ ≤ η * (‖Δw‖ * R) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hx (norm_nonneg Δw)) hη
        _ = η * ‖Δw‖ * R := by ring
    have hlip0 : |inner ℝ w x - inner ℝ w x| ≤ (0 : ℝ) * 0 := by simp
    have hzw := witness_net_lipschitz_slab_inflation hlip0 hstep_abs hflip
    rw [mul_zero, add_zero] at hzw
    rw [inner_smul_left]
    simp only [conj_trivial]
    rw [abs_mul, abs_of_nonneg (inv_nonneg.mpr hw.le), inv_mul_eq_div]
    exact div_le_div_of_nonneg_right hzw hw.le
  have hr_nn : 0 ≤ η * ‖Δw‖ * R / ‖w‖ :=
    div_nonneg (mul_nonneg (mul_nonneg hη (norm_nonneg Δw)) hR) hw.le
  have hmass :
      slabMass ((‖w‖⁻¹) • w) (η * ‖Δw‖ * R / ‖w‖) ≤ (2 * M_dens * G_w * R) * η / ‖w‖ := by
    have h1 := hdens ((‖w‖⁻¹) • w) (η * ‖Δw‖ * R / ‖w‖) hunit hr_nn
    have hr_le : η * ‖Δw‖ * R / ‖w‖ ≤ η * G_w * R / ‖w‖ := by
      refine div_le_div_of_nonneg_right ?_ hw.le
      exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hΔw hη) hR
    have h2 : 2 * M_dens * (η * ‖Δw‖ * R / ‖w‖) ≤ 2 * M_dens * (η * G_w * R / ‖w‖) :=
      mul_le_mul_of_nonneg_left hr_le (by linarith)
    have h3 : 2 * M_dens * (η * G_w * R / ‖w‖) = (2 * M_dens * G_w * R) * η / ‖w‖ := by ring
    linarith
  exact ⟨hunit, hflip_in_slab, hmass⟩

/-- **Hypothesis-Discharged Dual-Gram `ε_dead = η^(1/3)` Small-Norm / Large-Norm Kink Tradeoff
(`marginal_density_dual_gram_eta_one_third_tradeoff`, Discharges `hslab` in
`dual_gram_eta_one_third_small_norm_tradeoff`)**:
Plugs `marginal_density_implies_slab_flip_bound` directly into
`dual_gram_eta_one_third_small_norm_tradeoff` for **any** `w : W` (including `w = 0`, since
`0 < η^(1/3) < ‖w‖` automatically implies `0 < ‖w‖` on the large-norm branch!). -/
theorem marginal_density_dual_gram_eta_one_third_tradeoff
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (slabMass : W → ℝ → ℝ)
    {η u_sq Δ_bal ρ_flip M_dens G_w R U_max_sq : ℝ}
    (hη : 0 < η)
    (hM : 0 ≤ M_dens) (hR : 0 ≤ R)
    (hdens : ∀ (u : W) (r : ℝ), ‖u‖ = 1 → 0 ≤ r → slabMass u r ≤ 2 * M_dens * r)
    (w Δw : W) (hΔw : ‖Δw‖ ≤ G_w)
    (hu_bal : u_sq ≤ ‖w‖ ^ 2 + Δ_bal) (hΔ_nn : 0 ≤ Δ_bal)
    (hρ_nn : 0 ≤ ρ_flip) (hρ_le1 : ρ_flip ≤ 1)
    (hρ_le_slab : 0 < ‖w‖ → ρ_flip ≤ slabMass ((‖w‖⁻¹) • w) (η * ‖Δw‖ * R / ‖w‖))
    (hu_max : u_sq ≤ U_max_sq) (hU_nn : 0 ≤ U_max_sq) :
    let ε_dead := η ^ ((1 : ℝ) / 3)
    let C_slab := 2 * M_dens * G_w * R
    (ε_dead ^ 2 = η ^ ((2 : ℝ) / 3) ∧ η / ε_dead = η ^ ((2 : ℝ) / 3)) ∧
    u_sq * ρ_flip ≤
      max (η ^ ((2 : ℝ) / 3) + Δ_bal) (U_max_sq * C_slab * η ^ ((2 : ℝ) / 3)) := by
  dsimp only
  have hG_nn : 0 ≤ G_w := le_trans (norm_nonneg Δw) hΔw
  have hC_nn : 0 ≤ 2 * M_dens * G_w * R := by positivity
  have hslab : η ^ ((1 : ℝ) / 3) < ‖w‖ →
      ρ_flip ≤ (2 * M_dens * G_w * R) * η / ‖w‖ := by
    intro hw_gt
    have hw_pos : 0 < ‖w‖ := lt_trans (Real.rpow_pos_of_pos hη ((1 : ℝ) / 3)) hw_gt
    exact le_trans (hρ_le_slab hw_pos)
      (marginal_density_implies_slab_flip_bound slabMass hM hR hη.le hdens w Δw hw_pos hΔw).2.2
  exact dual_gram_eta_one_third_small_norm_tradeoff hη (norm_nonneg w) hu_bal hΔ_nn hρ_nn hρ_le1
    hC_nn hslab hu_max hU_nn

/-- Elementary Bennett/Bernstein exponential rational majorant:
for `0 ≤ lam < 3`, `exp lam - 1 - lam ≤ lam² / (2 * (1 - lam / 3))`, proved via the derivative
bound `|d/dx [(1 + (2/3) x + (1/6) x²) exp(-x)]| = (1/3) (1 + x + x²/2) exp(-x) ≤ 1/3` on `[0, ∞)`. -/
lemma exp_sub_one_sub_le_quad_div_one_sub_third
    {lam : ℝ} (hlam_nn : 0 ≤ lam) (hlam_lt : lam < 3) :
    Real.exp lam - 1 - lam ≤ lam ^ 2 / (2 * (1 - lam / 3)) := by
  let f : ℝ → ℝ := fun x => (1 + (2 / 3 : ℝ) * x + (1 / 6 : ℝ) * (x * x)) * Real.exp (-x)
  let f' : ℝ → ℝ := fun x => -((1 / 3 : ℝ) * ((1 + x + x ^ 2 / 2) * Real.exp (-x)))
  have hderiv : ∀ x ∈ Set.Ici (0 : ℝ), HasDerivWithinAt f (f' x) (Set.Ici 0) x := by
    intro x _
    have hxx : HasDerivAt (fun t : ℝ => t * t) (x + x) x := by
      refine ((hasDerivAt_id x).mul (hasDerivAt_id x)).congr_deriv ?_
      dsimp [id]
      ring
    have hp : HasDerivAt (fun t : ℝ => 1 + (2 / 3 : ℝ) * t + (1 / 6 : ℝ) * (t * t))
        ((2 / 3 : ℝ) + (1 / 3 : ℝ) * x) x := by
      refine (((hasDerivAt_const x (1 : ℝ)).add
        ((hasDerivAt_id x).const_mul (2 / 3 : ℝ))).add
        (hxx.const_mul (1 / 6 : ℝ))).congr_deriv ?_
      ring
    have hq : HasDerivAt (fun t : ℝ => Real.exp (-t)) (-Real.exp (-x)) x :=
      ((hasDerivAt_neg x).exp).congr_deriv (by ring)
    exact ((hp.mul hq).congr_deriv (by dsimp [f']; ring)).hasDerivWithinAt
  have hbound : ∀ x ∈ Set.Ici (0 : ℝ), ‖f' x‖ ≤ (1 / 3 : ℝ) := by
    intro x hx
    change 0 ≤ x at hx
    have hquad_le : 1 + x + x ^ 2 / 2 ≤ Real.exp x := by
      have hsum := Real.sum_le_exp_of_nonneg hx 3
      rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
        Finset.sum_range_zero] at hsum
      norm_num [Nat.factorial] at hsum
      linarith
    have hprod_nn : 0 ≤ (1 + x + x ^ 2 / 2) * Real.exp (-x) :=
      mul_nonneg (by positivity) (Real.exp_pos (-x)).le
    have hprod_le1 : (1 + x + x ^ 2 / 2) * Real.exp (-x) ≤ 1 := by
      calc
        (1 + x + x ^ 2 / 2) * Real.exp (-x)
          ≤ Real.exp x * Real.exp (-x) :=
            mul_le_mul_of_nonneg_right hquad_le (Real.exp_pos (-x)).le
        _ = Real.exp (x + -x) := (Real.exp_add x (-x)).symm
        _ = 1 := by simp
    rw [Real.norm_eq_abs]
    dsimp [f']
    rw [abs_neg, abs_of_nonneg (mul_nonneg (by norm_num) hprod_nn)]
    linarith
  have h0_mem : (0 : ℝ) ∈ Set.Ici (0 : ℝ) := le_rfl
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hderiv hbound (convex_Ici (0 : ℝ)) h0_mem hlam_nn
  have hf0 : f 0 = 1 := by
    dsimp [f]
    simp
  simp only [hf0, Real.norm_eq_abs, sub_zero, abs_of_nonneg hlam_nn] at hmv
  have hflam_ge : 1 - lam / 3 ≤ f lam := by
    have habs := (abs_le.mp hmv).1
    linarith
  have hmul_exp :
      (1 - lam / 3) * Real.exp lam ≤ 1 + (2 / 3 : ℝ) * lam + (1 / 6 : ℝ) * lam ^ 2 := by
    calc
      (1 - lam / 3) * Real.exp lam
        ≤ f lam * Real.exp lam :=
          mul_le_mul_of_nonneg_right hflam_ge (Real.exp_pos lam).le
      _ = (1 + (2 / 3 : ℝ) * lam + (1 / 6 : ℝ) * lam ^ 2) *
            (Real.exp (-lam) * Real.exp lam) := by
          dsimp [f]
          ring
      _ = 1 + (2 / 3 : ℝ) * lam + (1 / 6 : ℝ) * lam ^ 2 := by
          rw [← Real.exp_add, neg_add_cancel, Real.exp_zero, mul_one]
  have hden_pos : 0 < 2 * (1 - lam / 3) := by linarith
  rw [le_div_iff₀ hden_pos]
  linarith

/-- **First-Principles Finite-Space i.i.d. Bernoulli Bennett / Bernstein Concentration
(`bernoulli_iid_bernstein_tail_from_first_principles`, Eradicates `hbern`)**:
On the finite product probability space `Ω := Fin n → Fin N` (`1 ≤ n`, `1 ≤ N`) with uniform
measure (`|Ω| = N^n`) and any `{0, 1}`-valued indicator `I : Fin N → ℝ` (`∀ s, I s = 0 ∨ I s = 1`)
whose population mean `p := (∑ s, I s) / N` satisfies `p ≤ p_slab` (`0 ≤ p_slab`):
1. **Single-draw Bennett/Bernstein MGF bound**: for `0 ≤ lam < 3`,
   `(∑ s : Fin N, exp (lam * (I s - p))) / N ≤ exp (lam² * p_slab / (2 * (1 - lam / 3)))`;
2. **Product expectation factorization**: for any `a : Fin N → ℝ`,
   `∑ ω : Fin n → Fin N, ∏ r : Fin n, a (ω r) = (∑ s : Fin N, a s) ^ n`;
3. **Bernstein upper-tail inequality**: for all `0 ≤ t`,
   `((Finset.univ.filter (fun ω : Fin n → Fin N => p_slab + t ≤ (∑ r, I (ω r)) / n)).card : ℝ) / N^n`
   `≤ exp (-(n * t² / (2 * (p_slab + t / 3))))`. -/
theorem bernoulli_iid_bernstein_tail_from_first_principles
    {n N : ℕ} (hn : 1 ≤ n) (hN : 1 ≤ N)
    (I : Fin N → ℝ) (hI : ∀ s : Fin N, I s = 0 ∨ I s = 1)
    {p_slab : ℝ} (hp_slab : 0 ≤ p_slab)
    (hp_le : (∑ s : Fin N, I s) / (N : ℝ) ≤ p_slab) :
    let p : ℝ := (∑ s : Fin N, I s) / (N : ℝ)
    (∀ {lam : ℝ}, 0 ≤ lam → lam < 3 →
      (∑ s : Fin N, Real.exp (lam * (I s - p))) / (N : ℝ) ≤
        Real.exp (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) ∧
    (∀ a : Fin N → ℝ,
      (∑ ω : Fin n → Fin N, ∏ r : Fin n, a (ω r)) = (∑ s : Fin N, a s) ^ n) ∧
    (∀ {t : ℝ}, 0 ≤ t →
      ((Finset.univ.filter (fun ω : Fin n → Fin N =>
          p_slab + t ≤ (∑ r : Fin n, I (ω r)) / (n : ℝ))).card : ℝ) /
        ((N ^ n : ℕ) : ℝ) ≤
        Real.exp (-((n : ℝ) * t ^ 2 / (2 * (p_slab + t / 3))))) := by
  dsimp only
  set p : ℝ := (∑ s : Fin N, I s) / (N : ℝ) with hp_def
  have hn_pos : (0 : ℝ) < (n : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn)
  have hN_pos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN)
  have hNn_cast : ((N ^ n : ℕ) : ℝ) = (N : ℝ) ^ n := Nat.cast_pow N n
  have hNn_pos : (0 : ℝ) < ((N ^ n : ℕ) : ℝ) := by
    rw [hNn_cast]
    exact pow_pos hN_pos n
  have hmgf : ∀ {lam : ℝ}, 0 ≤ lam → lam < 3 →
      (∑ s : Fin N, Real.exp (lam * (I s - p))) / (N : ℝ) ≤
        Real.exp (lam ^ 2 * p_slab / (2 * (1 - lam / 3))) := by
    intro lam hlam_nn hlam_lt
    have hpt : ∀ s : Fin N,
        Real.exp (lam * (I s - p)) =
          Real.exp (-lam * p) * (1 + (Real.exp lam - 1) * I s) := by
      intro s
      have hsplit : lam * (I s - p) = -lam * p + lam * I s := by ring
      rw [hsplit, Real.exp_add]
      rcases hI s with h0 | h1
      · rw [h0]; simp
      · rw [h1]; simp
    have havg :
        (∑ s : Fin N, Real.exp (lam * (I s - p))) / (N : ℝ) =
          Real.exp (-lam * p) * (1 + (Real.exp lam - 1) * p) := by
      simp_rw [hpt, ← Finset.mul_sum]
      have hsum_lin :
          ∑ s : Fin N, (1 + (Real.exp lam - 1) * I s) =
            (N : ℝ) + (Real.exp lam - 1) * ∑ s : Fin N, I s := by
        rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          nsmul_eq_mul, ← Finset.mul_sum]
        ring
      rw [hsum_lin, hp_def]
      field_simp [hN_pos.ne']
    rw [havg]
    have hexp_1 :
        Real.exp (-lam * p) * (1 + (Real.exp lam - 1) * p) ≤
          Real.exp (p * (Real.exp lam - 1 - lam)) := by
      have h1u : 1 + (Real.exp lam - 1) * p ≤ Real.exp ((Real.exp lam - 1) * p) := by
        have h := Real.add_one_le_exp ((Real.exp lam - 1) * p)
        linarith
      calc
        Real.exp (-lam * p) * (1 + (Real.exp lam - 1) * p)
          ≤ Real.exp (-lam * p) * Real.exp ((Real.exp lam - 1) * p) :=
            mul_le_mul_of_nonneg_left h1u (Real.exp_pos (-lam * p)).le
        _ = Real.exp (-lam * p + (Real.exp lam - 1) * p) := (Real.exp_add _ _).symm
        _ = Real.exp (p * (Real.exp lam - 1 - lam)) := by ring_nf
    have hphi_nn : 0 ≤ Real.exp lam - 1 - lam := by
      have h := Real.add_one_le_exp lam
      linarith
    have hphi_bound := exp_sub_one_sub_le_quad_div_one_sub_third hlam_nn hlam_lt
    have hexp_arg :
        p * (Real.exp lam - 1 - lam) ≤ lam ^ 2 * p_slab / (2 * (1 - lam / 3)) := by
      calc
        p * (Real.exp lam - 1 - lam)
          ≤ p_slab * (Real.exp lam - 1 - lam) :=
            mul_le_mul_of_nonneg_right hp_le hphi_nn
        _ ≤ p_slab * (lam ^ 2 / (2 * (1 - lam / 3))) :=
            mul_le_mul_of_nonneg_left hphi_bound hp_slab
        _ = lam ^ 2 * p_slab / (2 * (1 - lam / 3)) := by ring
    exact le_trans hexp_1 (Real.exp_le_exp.mpr hexp_arg)
  have hprod_fact : ∀ a : Fin N → ℝ,
      (∑ ω : Fin n → Fin N, ∏ r : Fin n, a (ω r)) = (∑ s : Fin N, a s) ^ n := by
    intro a
    rw [← Fintype.prod_sum, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  refine ⟨hmgf, hprod_fact, ?_⟩
  intro t ht_nn
  set E : Finset (Fin n → Fin N) :=
    Finset.univ.filter (fun ω : Fin n → Fin N =>
      p_slab + t ≤ (∑ r : Fin n, I (ω r)) / (n : ℝ)) with hE_def
  rcases eq_or_lt_of_le ht_nn with ht0 | ht_pos
  · subst ht0
    have hcard_le : (E.card : ℝ) ≤ ((N ^ n : ℕ) : ℝ) := by
      have hle_univ : E.card ≤ (Finset.univ : Finset (Fin n → Fin N)).card :=
        Finset.card_filter_le _ _
      have huniv : (Finset.univ : Finset (Fin n → Fin N)).card = N ^ n := by simp
      rw [huniv] at hle_univ
      exact_mod_cast hle_univ
    have hdiv_le1 : (E.card : ℝ) / ((N ^ n : ℕ) : ℝ) ≤ 1 :=
      (div_le_one hNn_pos).mpr hcard_le
    simpa using hdiv_le1
  · rcases eq_or_lt_of_le hp_slab with hp0 | hp_pos
    · have hp_slab0 : p_slab = 0 := hp0.symm
      have hI_nn : ∀ s : Fin N, 0 ≤ I s := by
        intro s
        rcases hI s with h0 | h1 <;> linarith
      have hsum_le0 : ∑ s : Fin N, I s ≤ 0 := by
        have hp0' : (∑ s : Fin N, I s) / (N : ℝ) ≤ 0 := by linarith
        exact (div_nonpos_iff.mp hp0').resolve_left (fun h => by linarith [h.2]) |>.1
      have hI_zero : ∀ s : Fin N, I s = 0 := by
        intro s
        have hle : I s ≤ ∑ k : Fin N, I k :=
          Finset.single_le_sum (fun k _ => hI_nn k) (Finset.mem_univ s)
        linarith [hI_nn s]
      have hE_empty : E = ∅ := by
        rw [Finset.eq_empty_iff_forall_notMem]
        intro ω hω
        rw [hE_def, Finset.mem_filter] at hω
        have hsum_ω : (∑ r : Fin n, I (ω r)) / (n : ℝ) = 0 := by
          simp [hI_zero]
        linarith [hω.2]
      rw [hE_empty]
      simp only [Finset.card_empty, Nat.cast_zero, zero_div]
      exact (Real.exp_pos _).le
    · set den : ℝ := p_slab + t / 3 with hden_def
      have hden_pos : 0 < den := by linarith
      set lam : ℝ := t / den with hlam_def
      have hlam_nn : 0 ≤ lam := (div_pos ht_pos hden_pos).le
      have hlam_lt : lam < 3 := by
        rw [hlam_def, div_lt_iff₀ hden_pos, hden_def]
        linarith
      have hmarkov_pt : ∀ ω ∈ E,
          Real.exp (lam * (n : ℝ) * t) ≤
            ∏ r : Fin n, Real.exp (lam * (I (ω r) - p)) := by
        intro ω hω
        rw [hE_def, Finset.mem_filter] at hω
        have hpt_ge : p + t ≤ (∑ r : Fin n, I (ω r)) / (n : ℝ) := by
          linarith [hp_le, hω.2]
        have hmul_n : (p + t) * (n : ℝ) ≤ ∑ r : Fin n, I (ω r) :=
          (le_div_iff₀ hn_pos).mp hpt_ge
        have hcentered :
            (n : ℝ) * t ≤ ∑ r : Fin n, (I (ω r) - p) := by
          rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
            nsmul_eq_mul]
          linarith
        have hscaled :
            lam * ((n : ℝ) * t) ≤ ∑ r : Fin n, lam * (I (ω r) - p) := by
          rw [← Finset.mul_sum]
          exact mul_le_mul_of_nonneg_left hcentered hlam_nn
        rw [← Real.exp_sum]
        exact Real.exp_le_exp.mpr (by linarith)
      have hmarkov_sum :
          (E.card : ℝ) * Real.exp (lam * (n : ℝ) * t) ≤
            ∑ ω : Fin n → Fin N, ∏ r : Fin n, Real.exp (lam * (I (ω r) - p)) := by
        calc
          (E.card : ℝ) * Real.exp (lam * (n : ℝ) * t)
            = ∑ _ω ∈ E, Real.exp (lam * (n : ℝ) * t) := by
                rw [Finset.sum_const, nsmul_eq_mul]
          _ ≤ ∑ ω ∈ E, ∏ r : Fin n, Real.exp (lam * (I (ω r) - p)) :=
                Finset.sum_le_sum hmarkov_pt
          _ ≤ ∑ ω : Fin n → Fin N, ∏ r : Fin n, Real.exp (lam * (I (ω r) - p)) :=
                Finset.sum_le_univ_sum_of_nonneg fun ω =>
                  Finset.prod_nonneg fun r _ => (Real.exp_pos _).le
      have hprod_mgf :
          (∑ ω : Fin n → Fin N, ∏ r : Fin n, Real.exp (lam * (I (ω r) - p))) /
              ((N ^ n : ℕ) : ℝ) ≤
            Real.exp ((n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) := by
        rw [hprod_fact (fun s => Real.exp (lam * (I s - p))), hNn_cast, ← div_pow]
        have hsingle := hmgf hlam_nn hlam_lt
        have hsingle_nn : 0 ≤ (∑ s : Fin N, Real.exp (lam * (I s - p))) / (N : ℝ) :=
          div_nonneg (Finset.sum_nonneg fun s _ => (Real.exp_pos _).le) hN_pos.le
        calc
          ((∑ s : Fin N, Real.exp (lam * (I s - p))) / (N : ℝ)) ^ n
            ≤ (Real.exp (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) ^ n :=
              pow_le_pow_left₀ hsingle_nn hsingle n
          _ = Real.exp ((n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) :=
              (Real.exp_nat_mul _ n).symm
      have hdiv_markov :
          ((E.card : ℝ) / ((N ^ n : ℕ) : ℝ)) * Real.exp (lam * (n : ℝ) * t) ≤
            Real.exp ((n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) := by
        have h1 :
            ((E.card : ℝ) * Real.exp (lam * (n : ℝ) * t)) / ((N ^ n : ℕ) : ℝ) ≤
              (∑ ω : Fin n → Fin N, ∏ r : Fin n, Real.exp (lam * (I (ω r) - p))) /
                ((N ^ n : ℕ) : ℝ) :=
          div_le_div_of_nonneg_right hmarkov_sum hNn_pos.le
        rw [mul_div_right_comm] at h1
        exact le_trans h1 hprod_mgf
      have h1mlam : 1 - lam / 3 = p_slab / den := by
        rw [hlam_def, hden_def]
        field_simp [hden_pos.ne']
        ring
      have hexponent_eq :
          (n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3))) - lam * (n : ℝ) * t =
            -((n : ℝ) * t ^ 2 / (2 * (p_slab + t / 3))) := by
        rw [h1mlam, hlam_def, hden_def]
        field_simp [hden_pos.ne', hp_pos.ne']
        ring
      have hmul_neg :
          (E.card : ℝ) / ((N ^ n : ℕ) : ℝ) ≤
            Real.exp ((n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) *
              Real.exp (-(lam * (n : ℝ) * t)) := by
        have h2 := mul_le_mul_of_nonneg_right hdiv_markov (Real.exp_pos (-(lam * (n : ℝ) * t))).le
        rw [mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one] at h2
        exact h2
      calc
        (E.card : ℝ) / ((N ^ n : ℕ) : ℝ)
          ≤ Real.exp ((n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3)))) *
              Real.exp (-(lam * (n : ℝ) * t)) := hmul_neg
        _ = Real.exp ((n : ℝ) * (lam ^ 2 * p_slab / (2 * (1 - lam / 3))) -
              lam * (n : ℝ) * t) := by
              rw [← Real.exp_add]
              congr 1
        _ = Real.exp (-((n : ℝ) * t ^ 2 / (2 * (p_slab + t / 3)))) := by
              rw [hexponent_eq]

/-- **First-Principles Stage-Local Intrinsic-Dimension Bernstein Gate-Flip Closure
(`stage_local_intrinsic_dimension_bernstein_flip_bound_from_first_principles`,
Discharges `hbern` in `stage_local_intrinsic_dimension_bernstein_flip_bound`)**:
On the uniform `n`-sample i.i.d. product space `Ω = Fin n → Fin N` (`1 ≤ n`, `1 ≤ N`) drawn from
an `N`-point data pool where every deterministic grid witness `g ∈ GridNet` has population
inflated-slab mass at most `p_slab`, `bernoulli_iid_bernstein_tail_from_first_principles`
discharges `hbern` of `stage_local_intrinsic_dimension_bernstein_flip_bound` from first principles,
proving both the union-bound failure probability ceiling `≤ ζ` on `Ω` and the uniform empirical
in-sample sign-flip rate bound across all data-dependent parameters `(c_θ, z_θ, Δz_θ)`. -/
theorem stage_local_intrinsic_dimension_bernstein_flip_bound_from_first_principles
    {p_s n N : ℕ} (hp : 1 ≤ p_s) (hn : 1 ≤ n) (hN : 1 ≤ N)
    {R ε_net ε_tube ζ L_z Δ_step p_slab : ℝ}
    (hR : 0 < R) (hε : 0 < ε_net)
    (hζ : 0 < ζ) (hζ_le : ζ ≤ 1)
    (hL : 0 ≤ L_z) (hp_slab : 0 ≤ p_slab)
    (z_pool : (Fin p_s → ℝ) → Fin N → ℝ)
    (hp_pool :
      let GridNet := explicitEuclideanGridNet p_s R ε_net
      ∀ g ∈ GridNet,
        ((Finset.univ.filter (fun s : Fin N =>
            |z_pool g s| ≤ Δ_step + L_z * (ε_tube + ε_net))).card : ℝ) / (N : ℝ) ≤ p_slab) :
    let GridNet := explicitEuclideanGridNet p_s R ε_net
    let L_log := Real.log ((GridNet.card : ℝ) / ζ)
    let t_grid :=
      Real.sqrt (2 * p_slab * L_log / (n : ℝ)) + (2 / 3 : ℝ) * L_log / (n : ℝ)
    let r_infl := Δ_step + L_z * (ε_tube + ε_net)
    let failEvent : (Fin p_s → ℝ) → Finset (Fin n → Fin N) := fun g =>
      Finset.univ.filter (fun ω : Fin n → Fin N =>
        p_slab + t_grid <
          ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) / (n : ℝ))
    let badUnion : Finset (Fin n → Fin N) :=
      Finset.univ.filter (fun ω : Fin n → Fin N =>
        ¬ ∀ g ∈ GridNet,
          ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) / (n : ℝ) ≤
            p_slab + t_grid)
    (L_log ≤
      (p_s : ℝ) * Real.log (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) + Real.log (1 / ζ)) ∧
    (∑ g ∈ GridNet, ((failEvent g).card : ℝ) / ((N ^ n : ℕ) : ℝ) ≤ ζ) ∧
    ((badUnion.card : ℝ) / ((N ^ n : ℕ) : ℝ) ≤ ζ) ∧
    (∀ ω : Fin n → Fin N, ω ∉ badUnion →
      ∀ (c_θ : Fin p_s → ℝ) (z_θ Δz_θ : Fin n → ℝ),
        (∑ k : Fin p_s, (c_θ k) ^ 2 ≤ R ^ 2) →
        (∀ (g : Fin p_s → ℝ) (i : Fin n),
          |z_θ i - z_pool g (ω i)| ≤
            L_z * (ε_tube + Real.sqrt (∑ k : Fin p_s, (c_θ k - g k) ^ 2))) →
        (∀ i : Fin n, |Δz_θ i| ≤ Δ_step) →
        ((Finset.univ.filter (fun i : Fin n =>
            z_θ i * (z_θ i + Δz_θ i) ≤ 0)).card : ℝ) / (n : ℝ) ≤
          (3 / 2 : ℝ) * p_slab +
            (5 / 3 : ℝ) *
              ((p_s : ℝ) * Real.log (2 * Real.sqrt (p_s : ℝ) * R / ε_net + 1) +
                Real.log (1 / ζ)) / (n : ℝ)) := by
  dsimp only at hp_pool ⊢
  set GridNet : Finset (Fin p_s → ℝ) := explicitEuclideanGridNet p_s R ε_net
  set L_log : ℝ := Real.log ((GridNet.card : ℝ) / ζ)
  set t_grid : ℝ :=
    Real.sqrt (2 * p_slab * L_log / (n : ℝ)) + (2 / 3 : ℝ) * L_log / (n : ℝ)
  set r_infl : ℝ := Δ_step + L_z * (ε_tube + ε_net)
  let failEvent : (Fin p_s → ℝ) → Finset (Fin n → Fin N) := fun g =>
    Finset.univ.filter (fun ω : Fin n → Fin N =>
      p_slab + t_grid <
        ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) / (n : ℝ))
  let failProb : (Fin p_s → ℝ) → ℝ := fun g => ((failEvent g).card : ℝ) / ((N ^ n : ℕ) : ℝ)
  obtain ⟨hcard_ge1, _, _, _⟩ := euclidean_subspace_explicit_grid_eps_net hp hR hε
  have hn_pos : (0 : ℝ) < (n : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn)
  have hN_pos : (0 : ℝ) < (N : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hN)
  have hNn_pos : (0 : ℝ) < ((N ^ n : ℕ) : ℝ) := by
    rw [Nat.cast_pow]
    exact pow_pos hN_pos n
  have hζ_le_card : ζ ≤ (GridNet.card : ℝ) :=
    le_trans hζ_le (by exact_mod_cast hcard_ge1)
  have hL_nn : 0 ≤ L_log := Real.log_nonneg ((one_le_div hζ).mpr hζ_le_card)
  have ht_nn : 0 ≤ t_grid :=
    add_nonneg (Real.sqrt_nonneg _) (div_nonneg (mul_nonneg (by norm_num) hL_nn) hn_pos.le)
  have hbern_discharged : ∀ g ∈ GridNet,
      failProb g ≤ Real.exp (-((n : ℝ) * t_grid ^ 2 / (2 * (p_slab + t_grid / 3)))) := by
    intro g hg
    let I_g : Fin N → ℝ := fun s => if |z_pool g s| ≤ r_infl then 1 else 0
    have hI_g : ∀ s : Fin N, I_g s = 0 ∨ I_g s = 1 := by
      intro s
      dsimp [I_g]
      split_ifs <;> simp
    have hsum_pool :
        ∑ s : Fin N, I_g s =
          ((Finset.univ.filter (fun s : Fin N => |z_pool g s| ≤ r_infl)).card : ℝ) := by
      dsimp [I_g]
      simp [Finset.sum_boole]
    have hp_g : (∑ s : Fin N, I_g s) / (N : ℝ) ≤ p_slab := by
      rw [hsum_pool]
      exact hp_pool g hg
    have htail :=
      (bernoulli_iid_bernstein_tail_from_first_principles hn hN I_g hI_g hp_slab hp_g).2.2 ht_nn
    have hsub_fail :
        failEvent g ⊆
          Finset.univ.filter (fun ω : Fin n → Fin N =>
            p_slab + t_grid ≤ (∑ r : Fin n, I_g (ω r)) / (n : ℝ)) := by
      intro ω hω
      rw [Finset.mem_filter] at hω ⊢
      have hsum_ω :
          ∑ r : Fin n, I_g (ω r) =
            ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) := by
        dsimp [I_g]
        simp [Finset.sum_boole]
      rw [hsum_ω]
      exact ⟨hω.1, hω.2.le⟩
    have hcard_le :
        ((failEvent g).card : ℝ) ≤
          ((Finset.univ.filter (fun ω : Fin n → Fin N =>
            p_slab + t_grid ≤ (∑ r : Fin n, I_g (ω r)) / (n : ℝ))).card : ℝ) := by
      exact_mod_cast Finset.card_le_card hsub_fail
    exact le_trans (div_le_div_of_nonneg_right hcard_le hNn_pos.le) htail
  let hdummy : Fin n → ℝ := fun _ => 0
  have hmaster_prob :=
    stage_local_intrinsic_dimension_bernstein_flip_bound
      (ε_tube := ε_tube) (Δ_step := Δ_step)
      hp hn hR hε hζ hζ_le hL hp_slab
      (fun _ => hdummy) failProb hbern_discharged
  set badUnion : Finset (Fin n → Fin N) :=
    Finset.univ.filter (fun ω : Fin n → Fin N =>
      ¬ ∀ g ∈ GridNet,
        ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) / (n : ℝ) ≤
          p_slab + t_grid)
  have hbad_sub : badUnion ⊆ GridNet.biUnion failEvent := by
    intro ω hω
    rw [Finset.mem_filter] at hω
    have hex : ∃ g ∈ GridNet,
        p_slab + t_grid <
          ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) / (n : ℝ) := by
      by_contra hno
      apply hω.2
      intro g hg
      by_contra hlt
      exact hno ⟨g, hg, lt_of_not_ge hlt⟩
    rcases hex with ⟨g, hg, hgt⟩
    exact Finset.mem_biUnion.mpr ⟨g, hg, Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hgt⟩⟩
  have hbad_prob : (badUnion.card : ℝ) / ((N ^ n : ℕ) : ℝ) ≤ ζ := by
    have hcard_nat : badUnion.card ≤ ∑ g ∈ GridNet, (failEvent g).card :=
      le_trans (Finset.card_le_card hbad_sub) Finset.card_biUnion_le
    have hcard_real : (badUnion.card : ℝ) ≤ ∑ g ∈ GridNet, ((failEvent g).card : ℝ) := by
      exact_mod_cast hcard_nat
    calc
      (badUnion.card : ℝ) / ((N ^ n : ℕ) : ℝ)
        ≤ (∑ g ∈ GridNet, ((failEvent g).card : ℝ)) / ((N ^ n : ℕ) : ℝ) :=
          div_le_div_of_nonneg_right hcard_real hNn_pos.le
      _ = ∑ g ∈ GridNet, failProb g := by
          rw [Finset.sum_div]
      _ ≤ ζ := hmaster_prob.2.1
  refine ⟨hmaster_prob.1, hmaster_prob.2.1, hbad_prob, ?_⟩
  intro ω hω_good
  have hgood_ω : ∀ g ∈ GridNet,
      ((Finset.univ.filter (fun i : Fin n => |z_pool g (ω i)| ≤ r_infl)).card : ℝ) / (n : ℝ) ≤
        p_slab + t_grid := by
    by_contra hnot
    exact hω_good (Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hnot⟩)
  exact (stage_local_intrinsic_dimension_bernstein_flip_bound hp hn hR hε hζ hζ_le hL hp_slab
    (fun g i => z_pool g (ω i)) failProb hbern_discharged).2.2 hgood_ω

end
end
end Paper.Ch5Bridge5A
