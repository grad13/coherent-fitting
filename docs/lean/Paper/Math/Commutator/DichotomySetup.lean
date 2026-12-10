module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.FDeriv.Symmetric
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Module.HahnBanach
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Paper.Math.Commutator.CalculusWitnesses
import Mathlib.Tactic

/-!
# Chapter 3.5a — 2-Layer Binary CE MLP Setup & Regimes 1–2 (Section 3)
-/

namespace Paper.Ch3

open Matrix
open Paper.Vanilla hiding sgdStep staleErr sgdComm
open scoped BigOperators InnerProductSpace Topology

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 3: 2-Layer Binary CE MLP, Three-Way Dichotomy & Commutator Staircase (Theorem 3.3) -/

/-- Flat parameter index for a 2-layer MLP `(W0, b0, W1, b1)` of widths `d → m → c`. -/
abbrev MLP2Idx (d m c : ℕ) := (Fin m × Fin d) ⊕ Fin m ⊕ (Fin c × Fin m) ⊕ Fin c

/-- Parameter space of a 2-layer MLP of widths `d → m → c` as a Euclidean space. -/
abbrev MLP2 (d m c : ℕ) := EuclideanSpace ℝ (MLP2Idx d m c)

/-- Accessor for input-to-hidden weight `W0 j k`. -/
def mlpW0 {d m c : ℕ} (θ : MLP2 d m c) (j : Fin m) (k : Fin d) : ℝ :=
  θ (Sum.inl (j, k))

/-- Accessor for hidden bias `b0 j`. -/
def mlpb0 {d m c : ℕ} (θ : MLP2 d m c) (j : Fin m) : ℝ :=
  θ (Sum.inr (Sum.inl j))

/-- Accessor for hidden-to-output weight `W1 o j`. -/
def mlpW1 {d m c : ℕ} (θ : MLP2 d m c) (o : Fin c) (j : Fin m) : ℝ :=
  θ (Sum.inr (Sum.inr (Sum.inl (o, j))))

/-- Accessor for output bias `b1 o`. -/
def mlpb1 {d m c : ℕ} (θ : MLP2 d m c) (o : Fin c) : ℝ :=
  θ (Sum.inr (Sum.inr (Sum.inr o)))

/-- Constructor for `MLP2 d m c` from `(W0, b0, W1, b1)`. -/
def mkMLP2 {d m c : ℕ}
    (W0 : Fin m → Fin d → ℝ) (b0 : Fin m → ℝ)
    (W1 : Fin c → Fin m → ℝ) (b1 : Fin c → ℝ) : MLP2 d m c :=
  (WithLp.linearEquiv 2 ℝ (MLP2Idx d m c → ℝ)).symm fun
    | Sum.inl (j, k) => W0 j k
    | Sum.inr (Sum.inl j) => b0 j
    | Sum.inr (Sum.inr (Sum.inl (o, j))) => W1 o j
    | Sum.inr (Sum.inr (Sum.inr o)) => b1 o

@[simp] lemma mlpW0_mkMLP2 {d m c : ℕ} (W0 b0 W1 b1) (j : Fin m) (k : Fin d) :
    mlpW0 (mkMLP2 (d := d) (m := m) (c := c) W0 b0 W1 b1) j k = W0 j k := rfl
@[simp] lemma mlpb0_mkMLP2 {d m c : ℕ} (W0 b0 W1 b1) (j : Fin m) :
    mlpb0 (mkMLP2 (d := d) (m := m) (c := c) W0 b0 W1 b1) j = b0 j := rfl
@[simp] lemma mlpW1_mkMLP2 {d m c : ℕ} (W0 b0 W1 b1) (o : Fin c) (j : Fin m) :
    mlpW1 (mkMLP2 (d := d) (m := m) (c := c) W0 b0 W1 b1) o j = W1 o j := rfl
@[simp] lemma mlpb1_mkMLP2 {d m c : ℕ} (W0 b0 W1 b1) (o : Fin c) :
    mlpb1 (mkMLP2 (d := d) (m := m) (c := c) W0 b0 W1 b1) o = b1 o := rfl

@[simp] lemma mlpW0_add {d m c : ℕ} (u v : MLP2 d m c) (j : Fin m) (k : Fin d) :
    mlpW0 (u + v) j k = mlpW0 u j k + mlpW0 v j k := rfl
@[simp] lemma mlpb0_add {d m c : ℕ} (u v : MLP2 d m c) (j : Fin m) :
    mlpb0 (u + v) j = mlpb0 u j + mlpb0 v j := rfl
@[simp] lemma mlpW1_add {d m c : ℕ} (u v : MLP2 d m c) (o : Fin c) (j : Fin m) :
    mlpW1 (u + v) o j = mlpW1 u o j + mlpW1 v o j := rfl
@[simp] lemma mlpb1_add {d m c : ℕ} (u v : MLP2 d m c) (o : Fin c) :
    mlpb1 (u + v) o = mlpb1 u o + mlpb1 v o := rfl

@[simp] lemma mlpW0_sub {d m c : ℕ} (u v : MLP2 d m c) (j : Fin m) (k : Fin d) :
    mlpW0 (u - v) j k = mlpW0 u j k - mlpW0 v j k := rfl
@[simp] lemma mlpb0_sub {d m c : ℕ} (u v : MLP2 d m c) (j : Fin m) :
    mlpb0 (u - v) j = mlpb0 u j - mlpb0 v j := rfl
@[simp] lemma mlpW1_sub {d m c : ℕ} (u v : MLP2 d m c) (o : Fin c) (j : Fin m) :
    mlpW1 (u - v) o j = mlpW1 u o j - mlpW1 v o j := rfl
@[simp] lemma mlpb1_sub {d m c : ℕ} (u v : MLP2 d m c) (o : Fin c) :
    mlpb1 (u - v) o = mlpb1 u o - mlpb1 v o := rfl

@[simp] lemma mlpW0_smul {d m c : ℕ} (r : ℝ) (u : MLP2 d m c) (j : Fin m) (k : Fin d) :
    mlpW0 (r • u) j k = r * mlpW0 u j k := rfl
@[simp] lemma mlpb0_smul {d m c : ℕ} (r : ℝ) (u : MLP2 d m c) (j : Fin m) :
    mlpb0 (r • u) j = r * mlpb0 u j := rfl
@[simp] lemma mlpW1_smul {d m c : ℕ} (r : ℝ) (u : MLP2 d m c) (o : Fin c) (j : Fin m) :
    mlpW1 (r • u) o j = r * mlpW1 u o j := rfl
@[simp] lemma mlpb1_smul {d m c : ℕ} (r : ℝ) (u : MLP2 d m c) (o : Fin c) :
    mlpb1 (r • u) o = r * mlpb1 u o := rfl

@[simp] lemma mlpW0_zero {d m c : ℕ} (j : Fin m) (k : Fin d) :
    mlpW0 (0 : MLP2 d m c) j k = 0 := rfl
@[simp] lemma mlpb0_zero {d m c : ℕ} (j : Fin m) :
    mlpb0 (0 : MLP2 d m c) j = 0 := rfl
@[simp] lemma mlpW1_zero {d m c : ℕ} (o : Fin c) (j : Fin m) :
    mlpW1 (0 : MLP2 d m c) o j = 0 := rfl
@[simp] lemma mlpb1_zero {d m c : ℕ} (o : Fin c) :
    mlpb1 (0 : MLP2 d m c) o = 0 := rfl

/-- A Binary Cross-Entropy sample `(x, y, mask)` for `MLP2 d m c`, where `mask o = 1` selects
active output heads (e.g. `mask = fun _ => 1` for full BCE, or `Pi.single b 1` for per-branch BCE). -/
structure BCESample (d c : ℕ) where
  x : Fin d → ℝ
  y : Fin c → ℝ
  mask : Fin c → ℝ

/-- Exact single-sample Binary Cross-Entropy backprop gradient on `MLP2 d m c`. -/
def sampleGrad {d m c : ℕ} (σ slope : ℝ → ℝ) (s : BCESample d c) (θ : MLP2 d m c) :
    MLP2 d m c :=
  let hpre : Fin m → ℝ := fun j => (∑ k : Fin d, mlpW0 θ j k * s.x k) + mlpb0 θ j
  let hact : Fin m → ℝ := fun j => σ (hpre j)
  let logit : Fin c → ℝ := fun o => (∑ j : Fin m, mlpW1 θ o j * hact j) + mlpb1 θ o
  let δ1 : Fin c → ℝ := fun o => s.mask o * (sigmoid (logit o) - s.y o)
  let δ0 : Fin m → ℝ := fun j => (∑ o : Fin c, mlpW1 θ o j * δ1 o) * slope (hpre j)
  mkMLP2 (fun j k => δ0 j * s.x k) (fun j => δ0 j) (fun o j => δ1 o * hact j) (fun o => δ1 o)

/-- Mini-batch average Binary Cross-Entropy gradient for a non-empty batch `B`. -/
def batchGrad {d m c : ℕ} (σ slope : ℝ → ℝ) (B : List (BCESample d c)) (θ : MLP2 d m c) :
    MLP2 d m c :=
  ((B.length : ℝ)⁻¹) • (B.map (fun s => sampleGrad σ slope s θ)).sum

@[simp] lemma batchGrad_singleton {d m c : ℕ} (σ slope : ℝ → ℝ)
    (s : BCESample d c) (θ : MLP2 d m c) :
    batchGrad σ slope [s] θ = sampleGrad σ slope s θ := by
  simp [batchGrad]

@[simp] lemma batchGrad_pair {d m c : ℕ} (σ slope : ℝ → ℝ)
    (s₁ s₂ : BCESample d c) (θ : MLP2 d m c) :
    batchGrad σ slope [s₁, s₂] θ =
      (2 : ℝ)⁻¹ • (sampleGrad σ slope s₁ θ + sampleGrad σ slope s₂ θ) := by
  simp [batchGrad]

private lemma mlp2_ext {d m c : ℕ} {u v : MLP2 d m c}
    (hW0 : ∀ j k, mlpW0 u j k = mlpW0 v j k)
    (hb0 : ∀ j, mlpb0 u j = mlpb0 v j)
    (hW1 : ∀ o j, mlpW1 u o j = mlpW1 v o j)
    (hb1 : ∀ o, mlpb1 u o = mlpb1 v o) : u = v := by
  ext idx
  rcases idx with ⟨j, k⟩ | j | ⟨o, j⟩ | o
  · exact hW0 j k
  · exact hb0 j
  · exact hW1 o j
  · exact hb1 o

/-- Coherent initialization for `MLP2 2 1 1`: `W0 = 0, b0 = 0, W1 = [[a]], b1 = 0`. -/
def symZeroInit (a : ℝ) : MLP2 2 1 1 :=
  mkMLP2 (fun _ _ => 0) (fun _ => 0) (fun _ _ => a) (fun _ => 0)

/-- 2-sample coherent batch `[([x₀, x₁], y), ([x₀, -x₁], y)]`. -/
def coherentBatch (x₀ x₁ y : ℝ) : List (BCESample 2 1) :=
  [⟨![x₀, x₁], fun _ => y, fun _ => 1⟩, ⟨![x₀, -x₁], fun _ => y, fun _ => 1⟩]

/-- 1-sample pure coherent batch `[([x₀, 0], y)]`. -/
def pureCoherentBatch (x₀ y : ℝ) : List (BCESample 2 1) :=
  [⟨![x₀, 0], fun _ => y, fun _ => 1⟩]

/-- Transverse micro-batch `B₁ = [([x₀, x₁], y)]`. -/
def microBatch₁ (x₀ x₁ y : ℝ) : List (BCESample 2 1) :=
  [⟨![x₀, x₁], fun _ => y, fun _ => 1⟩]

/-- Transverse micro-batch `B₂ = [([x₀, -x₁], y)]`. -/
def microBatch₂ (x₀ x₁ y : ℝ) : List (BCESample 2 1) :=
  [⟨![x₀, -x₁], fun _ => y, fun _ => 1⟩]

/-- Decoupled 2-branch initialization for `MLP2 2 2 2`: `W0 = diag(w₀, w₁), b0 = 0, W1 = 0, b1 = 0`. -/
def decoupledInit (w₀ w₁ : ℝ) : MLP2 2 2 2 :=
  mkMLP2 (fun j k => if j = k then (if j = 0 then w₀ else w₁) else 0)
    (fun _ => 0) (fun _ _ => 0) (fun _ => 0)

/-- Single-branch Binary CE batch on branch `b : Fin 2`. -/
def branchBatch (b : Fin 2) (x y : ℝ) : List (BCESample 2 2) :=
  [⟨fun k => if k = b then x else 0, fun _ => y, fun o => if o = b then 1 else 0⟩]

/-- Stage-0 subspace `U₀` in `MLP2 3 4 1`: all 4 hidden units share identical parameters. -/
def stage0Subspace : Submodule ℝ (MLP2 3 4 1) where
  carrier := {θ | ∀ j : Fin 4, (∀ k : Fin 3, mlpW0 θ j k = mlpW0 θ 0 k) ∧
    mlpb0 θ j = mlpb0 θ 0 ∧ mlpW1 θ 0 j = mlpW1 θ 0 0}
  add_mem' ha hb j := ⟨fun k => by simp [(ha j).1 k, (hb j).1 k],
    by simp [(ha j).2.1, (hb j).2.1],
    by simp [(ha j).2.2, (hb j).2.2]⟩
  zero_mem' j := ⟨fun _ => rfl, rfl, rfl⟩
  smul_mem' c _ ha j := ⟨fun k => by simp [(ha j).1 k],
    by simp [(ha j).2.1], by simp [(ha j).2.2]⟩

/-- Stage-1 subspace `U₁` in `MLP2 3 4 1`: pair-symmetric hidden units (`0 = 1` and `2 = 3`). -/
def stage1Subspace : Submodule ℝ (MLP2 3 4 1) where
  carrier := {θ | (∀ k : Fin 3, mlpW0 θ 0 k = mlpW0 θ 1 k ∧ mlpW0 θ 2 k = mlpW0 θ 3 k) ∧
    mlpb0 θ 0 = mlpb0 θ 1 ∧ mlpb0 θ 2 = mlpb0 θ 3 ∧
    mlpW1 θ 0 0 = mlpW1 θ 0 1 ∧ mlpW1 θ 0 2 = mlpW1 θ 0 3}
  add_mem' ha hb := ⟨fun k => ⟨by simp [(ha.1 k).1, (hb.1 k).1],
      by simp [(ha.1 k).2, (hb.1 k).2]⟩,
    by simp [ha.2.1, hb.2.1], by simp [ha.2.2.1, hb.2.2.1],
    by simp [ha.2.2.2.1, hb.2.2.2.1], by simp [ha.2.2.2.2, hb.2.2.2.2]⟩
  zero_mem' := ⟨fun _ => ⟨rfl, rfl⟩, rfl, rfl, rfl, rfl⟩
  smul_mem' c _ ha := ⟨fun k => ⟨by simp [(ha.1 k).1], by simp [(ha.1 k).2]⟩,
    by simp [ha.2.1], by simp [ha.2.2.1],
    by simp [ha.2.2.2.1], by simp [ha.2.2.2.2]⟩

lemma stage0_le_stage1 : stage0Subspace ≤ stage1Subspace := by
  intro θ hθ
  refine ⟨fun k => ⟨((hθ 1).1 k).symm, (hθ 2).1 k |>.trans ((hθ 3).1 k).symm⟩,
    (hθ 1).2.1.symm, (hθ 2).2.1.trans (hθ 3).2.1.symm,
    (hθ 1).2.2.symm, (hθ 2).2.2.trans (hθ 3).2.2.symm⟩

/-- 4-hidden-unit initialization `W0 = 0, b0 = 0, W1 = [[a 0, a 1, a 2, a 3]], b1 = 0`. -/
def stairInit (a : Fin 4 → ℝ) : MLP2 3 4 1 :=
  mkMLP2 (fun _ _ => 0) (fun _ => 0) (fun _ j => a j) (fun _ => 0)

/-- Staircase probe micro-batches on `MLP2 3 4 1`: `([1, ±1, 0], y = 1)`. -/
def stairBatch₁ : List (BCESample 3 1) := [⟨![1, 1, 0], fun _ => 1, fun _ => 1⟩]
def stairBatch₂ : List (BCESample 3 1) := [⟨![1, -1, 0], fun _ => 1, fun _ => 1⟩]

lemma coherent_grad_eq (σ slope : ℝ → ℝ) (x₀ x₁ y : ℝ) (θ : MLP2 2 1 1)
    (h01 : mlpW0 θ 0 1 = 0) :
    batchGrad σ slope (coherentBatch x₀ x₁ y) θ =
      batchGrad σ slope (pureCoherentBatch x₀ y) θ ∧
    mlpW0 (batchGrad σ slope (coherentBatch x₀ x₁ y) θ) 0 1 = 0 := by
  have hEq : batchGrad σ slope (coherentBatch x₀ x₁ y) θ =
      batchGrad σ slope (pureCoherentBatch x₀ y) θ := by
    refine mlp2_ext (fun j k => ?_) (fun j => ?_) (fun o j => ?_) (fun o => ?_)
    · fin_cases j; fin_cases k
      · simp [coherentBatch, pureCoherentBatch, sampleGrad, h01]; ring
      · simp [coherentBatch, pureCoherentBatch, sampleGrad, h01]
    · fin_cases j
      simp [coherentBatch, pureCoherentBatch, sampleGrad, h01]; ring
    · fin_cases o; fin_cases j
      simp [coherentBatch, pureCoherentBatch, sampleGrad, h01]; ring
    · fin_cases o
      simp [coherentBatch, pureCoherentBatch, sampleGrad, h01]; ring
  refine ⟨hEq, ?_⟩
  rw [hEq]
  simp [pureCoherentBatch, sampleGrad]

lemma regime1_shared_coherent (σ slope : ℝ → ℝ) (hσ0 : σ 0 = 0) (hs0 : slope 0 = 1)
    (η a x₀ x₁ : ℝ) (ha : 0 < a) (hx₀ : x₀ ≠ 0) :
    let Bc := coherentBatch x₀ x₁ 1
    let Bs := pureCoherentBatch x₀ 1
    let θ := symZeroInit a
    0 < inner ℝ (batchGrad σ slope Bc θ) (batchGrad σ slope Bs θ) ∧
    sgdComm (batchGrad σ slope) η Bc Bs θ = 0 := by
  intro Bc Bs θ
  have h0 : mlpW0 θ 0 1 = 0 := rfl
  obtain ⟨hg0, hg01⟩ := coherent_grad_eq σ slope x₀ x₁ 1 θ h0
  have hpos : 0 < inner ℝ (batchGrad σ slope Bc θ) (batchGrad σ slope Bs θ) := by
    rw [← hg0, real_inner_self_eq_norm_sq]
    have hne : batchGrad σ slope Bc θ ≠ 0 := by
      intro hzero
      have hcoord : mlpW0 (batchGrad σ slope Bc θ) 0 0 = 0 := by rw [hzero]; rfl
      rw [hg0] at hcoord
      simp only [θ, symZeroInit, pureCoherentBatch, batchGrad_singleton, sampleGrad,
        mlpW0_mkMLP2, mlpb0_mkMLP2, mlpW1_mkMLP2, mlpb1_mkMLP2, Fin.sum_univ_two, Fin.sum_univ_one,
        Matrix.cons_val_zero, zero_mul, add_zero, hσ0, mul_zero,
        sigmoid_zero, one_mul, hs0] at hcoord
      have hax : a * x₀ = 0 := by linarith
      rcases mul_eq_zero.mp hax with ha0 | hx0
      · linarith
      · exact hx₀ hx0
    exact sq_pos_of_pos (norm_pos_iff.mpr hne)
  have hstep_eq : sgdStep (batchGrad σ slope) η Bc θ = sgdStep (batchGrad σ slope) η Bs θ := by
    change θ - η • batchGrad σ slope Bc θ = θ - η • batchGrad σ slope Bs θ
    rw [hg0]
  have h1_01 : mlpW0 (sgdStep (batchGrad σ slope) η Bc θ) 0 1 = 0 := by
    change mlpW0 θ 0 1 - η * mlpW0 (batchGrad σ slope Bc θ) 0 1 = 0
    rw [h0, hg01]; ring
  have hg1 := (coherent_grad_eq σ slope x₀ x₁ 1 (sgdStep (batchGrad σ slope) η Bc θ) h1_01).1
  have hcomm : sgdComm (batchGrad σ slope) η Bc Bs θ = 0 := by
    rw [sgdComm, ← hstep_eq, sgdStep, sgdStep]
    change (sgdStep (batchGrad σ slope) η Bc θ - η • batchGrad σ slope Bs (sgdStep (batchGrad σ slope) η Bc θ)) -
      (sgdStep (batchGrad σ slope) η Bc θ - η • batchGrad σ slope Bc (sgdStep (batchGrad σ slope) η Bc θ)) = 0
    rw [hg1, sub_self]
  exact ⟨hpos, hcomm⟩

lemma branch_grad_eval (σ slope : ℝ → ℝ) (hσ0 : σ 0 = 0)
    (w₀ w₁ : ℝ) (b : Fin 2) (x y : ℝ) (θ : MLP2 2 2 2)
    (hW0 : ∀ j k, mlpW0 θ j k = if j = k then (if j = 0 then w₀ else w₁) else 0)
    (hb0 : ∀ j, mlpb0 θ j = 0)
    (hW1 : ∀ o j, o = b → mlpW1 θ o j = 0)
    (hb1 : mlpb1 θ b = 0) :
    let g := batchGrad σ slope (branchBatch b x y) θ
    (∀ j k, mlpW0 g j k = 0) ∧
    (∀ j, mlpb0 g j = 0) ∧
    (∀ o j, mlpW1 g o j = if o = b ∧ j = b then (1 / 2 - y) * σ ((if b = 0 then w₀ else w₁) * x) else 0) ∧
    (∀ o, mlpb1 g o = if o = b then 1 / 2 - y else 0) := by
  intro g
  have hlogit : (∑ j : Fin 2, mlpW1 θ b j *
      σ ((∑ k : Fin 2, mlpW0 θ j k * (if k = b then x else 0)) + mlpb0 θ j)) + mlpb1 θ b = 0 := by
    simp [hW1 b _ rfl, hb1]
  have hact : ∀ j : Fin 2,
      σ ((∑ k : Fin 2, mlpW0 θ j k * (if k = b then x else 0)) + mlpb0 θ j) =
        if j = b then σ ((if b = 0 then w₀ else w₁) * x) else 0 := fun j => by
    fin_cases b <;> fin_cases j <;>
      simp [hW0, hb0, hσ0]
  have hsum_zero : ∀ j : Fin 2,
      (∑ o : Fin 2, mlpW1 θ o j * ((if o = b then (1 : ℝ) else 0) *
        (sigmoid ((∑ j' : Fin 2, mlpW1 θ o j' *
          σ ((∑ k' : Fin 2, mlpW0 θ j' k' * (if k' = b then x else 0)) + mlpb0 θ j')) +
          mlpb1 θ o) - y))) = 0 := fun j => by
    refine Finset.sum_eq_zero fun o _ => ?_
    by_cases hob : o = b
    · subst hob; simp [hW1 o j rfl]
    · simp [hob]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro j k
    simp only [g, branchBatch, batchGrad_singleton, sampleGrad, mlpW0_mkMLP2, hsum_zero j, zero_mul]
  · intro j
    simp only [g, branchBatch, batchGrad_singleton, sampleGrad, mlpb0_mkMLP2, hsum_zero j, zero_mul]
  · intro o j
    simp only [g, branchBatch, batchGrad_singleton, sampleGrad, mlpW1_mkMLP2]
    by_cases hob : o = b
    · subst hob
      simp only [↓reduceIte, one_mul, true_and, hlogit, sigmoid_zero, hact j]
      by_cases hjb : j = o <;> simp [hjb]
    · simp [hob]
  · intro o
    simp only [g, branchBatch, batchGrad_singleton, sampleGrad, mlpb1_mkMLP2]
    by_cases hob : o = b
    · subst hob; simp only [↓reduceIte, one_mul, hlogit, sigmoid_zero]
    · simp [hob]

lemma regime2_decoupled (σ slope : ℝ → ℝ) (hσ0 : σ 0 = 0)
    (w₀ w₁ x₀ x₁ : ℝ) (hact₀ : 0 < σ (w₀ * x₀)) (hact₁ : 0 < σ (w₁ * x₁)) :
    let P₁ := branchBatch 0 x₀ 1
    let P₂ := branchBatch 1 x₁ 1
    let θ := decoupledInit w₀ w₁
    batchGrad σ slope P₁ θ ≠ 0 ∧
    batchGrad σ slope P₂ θ ≠ 0 ∧
    inner ℝ (batchGrad σ slope P₁ θ) (batchGrad σ slope P₂ θ) = 0 ∧
    (∀ η : ℝ,
      staleErr (batchGrad σ slope) P₂ θ (sgdStep (batchGrad σ slope) η P₁ θ) = 0 ∧
      staleErr (batchGrad σ slope) P₁ θ (sgdStep (batchGrad σ slope) η P₂ θ) = 0 ∧
      sgdComm (batchGrad σ slope) η P₁ P₂ θ = 0) := by
  intro P₁ P₂ θ
  have h1 := branch_grad_eval σ slope hσ0 w₀ w₁ 0 x₀ 1 θ
    (fun _ _ => rfl) (fun _ => rfl) (fun _ _ _ => rfl) rfl
  have h2 := branch_grad_eval σ slope hσ0 w₀ w₁ 1 x₁ 1 θ
    (fun _ _ => rfl) (fun _ => rfl) (fun _ _ _ => rfl) rfl
  have hne1 : batchGrad σ slope P₁ θ ≠ 0 := by
    intro h0
    have hw : mlpW1 (batchGrad σ slope P₁ θ) 0 0 = 0 := by rw [h0]; rfl
    have hval := h1.2.2.1 0 0; simp at hval; nlinarith
  have hne2 : batchGrad σ slope P₂ θ ≠ 0 := by
    intro h0
    have hw : mlpW1 (batchGrad σ slope P₂ θ) 1 1 = 0 := by rw [h0]; rfl
    have hval := h2.2.2.1 1 1; simp at hval; nlinarith
  have horth : inner ℝ (batchGrad σ slope P₁ θ) (batchGrad σ slope P₂ θ) = 0 := by
    rw [PiLp.inner_apply]
    refine Finset.sum_eq_zero fun idx _ => ?_
    rcases idx with ⟨j, k⟩ | j | ⟨o, j⟩ | o
    · change mlpW0 (batchGrad σ slope P₂ θ) j k * mlpW0 (batchGrad σ slope P₁ θ) j k = 0
      rw [h1.1 j k, mul_zero]
    · change mlpb0 (batchGrad σ slope P₂ θ) j * mlpb0 (batchGrad σ slope P₁ θ) j = 0
      rw [h1.2.1 j, mul_zero]
    · change mlpW1 (batchGrad σ slope P₂ θ) o j * mlpW1 (batchGrad σ slope P₁ θ) o j = 0
      rw [h1.2.2.1 o j, h2.2.2.1 o j]
      fin_cases o <;> simp
    · change mlpb1 (batchGrad σ slope P₂ θ) o * mlpb1 (batchGrad σ slope P₁ θ) o = 0
      rw [h1.2.2.2 o, h2.2.2.2 o]
      fin_cases o <;> simp
  refine ⟨hne1, hne2, horth, fun η => ?_⟩
  have h2_after1 := branch_grad_eval σ slope hσ0 w₀ w₁ 1 x₁ 1 (sgdStep (batchGrad σ slope) η P₁ θ)
    (fun j k => by
      change mlpW0 θ j k - η * mlpW0 (batchGrad σ slope P₁ θ) j k = _
      rw [h1.1 j k]; simp [θ, decoupledInit])
    (fun j => by
      change mlpb0 θ j - η * mlpb0 (batchGrad σ slope P₁ θ) j = 0
      rw [h1.2.1 j]; simp [θ, decoupledInit])
    (fun o j ho => by
      subst ho
      change mlpW1 θ 1 j - η * mlpW1 (batchGrad σ slope P₁ θ) 1 j = 0
      rw [h1.2.2.1 1 j]; simp [θ, decoupledInit])
    (by
      change mlpb1 θ 1 - η * mlpb1 (batchGrad σ slope P₁ θ) 1 = 0
      rw [h1.2.2.2 1]; simp [θ, decoupledInit])
  have h1_after2 := branch_grad_eval σ slope hσ0 w₀ w₁ 0 x₀ 1 (sgdStep (batchGrad σ slope) η P₂ θ)
    (fun j k => by
      change mlpW0 θ j k - η * mlpW0 (batchGrad σ slope P₂ θ) j k = _
      rw [h2.1 j k]; simp [θ, decoupledInit])
    (fun j => by
      change mlpb0 θ j - η * mlpb0 (batchGrad σ slope P₂ θ) j = 0
      rw [h2.2.1 j]; simp [θ, decoupledInit])
    (fun o j ho => by
      subst ho
      change mlpW1 θ 0 j - η * mlpW1 (batchGrad σ slope P₂ θ) 0 j = 0
      rw [h2.2.2.1 0 j]; simp [θ, decoupledInit])
    (by
      change mlpb1 θ 0 - η * mlpb1 (batchGrad σ slope P₂ θ) 0 = 0
      rw [h2.2.2.2 0]; simp [θ, decoupledInit])
  have hs2 : staleErr (batchGrad σ slope) P₂ θ (sgdStep (batchGrad σ slope) η P₁ θ) = 0 := by
    rw [staleErr, sub_eq_zero]
    ext idx
    rcases idx with ⟨j, k⟩ | j | ⟨o, j⟩ | o
    · exact (h2.1 j k).trans (h2_after1.1 j k).symm
    · exact (h2.2.1 j).trans (h2_after1.2.1 j).symm
    · exact (h2.2.2.1 o j).trans (h2_after1.2.2.1 o j).symm
    · exact (h2.2.2.2 o).trans (h2_after1.2.2.2 o).symm
  have hs1 : staleErr (batchGrad σ slope) P₁ θ (sgdStep (batchGrad σ slope) η P₂ θ) = 0 := by
    rw [staleErr, sub_eq_zero]
    ext idx
    rcases idx with ⟨j, k⟩ | j | ⟨o, j⟩ | o
    · exact (h1.1 j k).trans (h1_after2.1 j k).symm
    · exact (h1.2.1 j).trans (h1_after2.2.1 j).symm
    · exact (h1.2.2.1 o j).trans (h1_after2.2.2.1 o j).symm
    · exact (h1.2.2.2 o).trans (h1_after2.2.2.2 o).symm
  have hcomm : sgdComm (batchGrad σ slope) η P₁ P₂ θ = 0 := by
    have h := (theorem_3_1_exact_sgd_commutator_and_projection_hierarchy
      (batchGrad σ slope) η P₁ P₂ θ (le_refl (⊥ : Submodule ℝ (MLP2 2 2 2)))).1
    rw [h, hs2, hs1, sub_self, smul_zero]
  exact ⟨hs2, hs1, hcomm⟩

end
end
end Paper.Ch3
