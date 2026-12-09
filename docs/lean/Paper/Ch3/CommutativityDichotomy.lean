module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.FDeriv.Symmetric
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Normed.Module.HahnBanach
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Deriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
public import Paper.Ch3.CalculusWitnesses
import Mathlib.Tactic

/-!
# Chapter 3.5 — 2-Layer Binary CE MLP, Three-Way Dichotomy & Commutator Staircase (Section 3)
-/

namespace Paper.Ch3

open Matrix
open Paper.Shared hiding sgdStep staleErr sgdComm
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

private lemma stage0_le_stage1 : stage0Subspace ≤ stage1Subspace := by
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

private lemma regime1_shared_coherent (σ slope : ℝ → ℝ) (hσ0 : σ 0 = 0) (hs0 : slope 0 = 1)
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

private lemma regime3_interference (σ slope : ℝ → ℝ)
    (hσ0 : σ 0 = 0) (hs0 : slope 0 = 1)
    (hσ_pos : ∀ z, 0 < z → 0 < σ z)
    (hs_bounds : ∀ z, 0 < z → 0 < slope z ∧ slope z ≤ 1)
    (η a x₀ x₁ : ℝ) (hη : 0 < η) (ha : 0 < a) (hx₁ : x₁ ≠ 0) (hdom : x₁ ^ 2 ≤ x₀ ^ 2) :
    let B₁ := microBatch₁ x₀ x₁ 1
    let B₂ := microBatch₂ x₀ x₁ 1
    let θ := symZeroInit a
    0 < inner ℝ (batchGrad σ slope B₁ θ) (batchGrad σ slope B₂ θ) ∧
    mlpW0 (sgdComm (batchGrad σ slope) η B₁ B₂ θ) 0 0 = 0 ∧
    mlpW0 (sgdComm (batchGrad σ slope) η B₁ B₂ θ) 0 1 ≠ 0 ∧
    sgdComm (batchGrad σ slope) η B₁ B₂ θ ≠ 0 := by
  intro B₁ B₂ θ
  have hg_eval : ∀ v : ℝ,
      let Bv := [⟨![x₀, v], fun _ => (1 : ℝ), fun _ => 1⟩]
      mlpW0 (batchGrad σ slope Bv θ) 0 0 = -(1 / 2) * a * x₀ ∧
      mlpW0 (batchGrad σ slope Bv θ) 0 1 = -(1 / 2) * a * v ∧
      mlpb0 (batchGrad σ slope Bv θ) 0 = -(1 / 2) * a ∧
      mlpW1 (batchGrad σ slope Bv θ) 0 0 = 0 ∧
      mlpb1 (batchGrad σ slope Bv θ) 0 = -(1 / 2) := fun v => by
    refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;>
      simp [mlpW0, mlpb0, mlpW1, mlpb1, batchGrad, sampleGrad, mkMLP2, θ, symZeroInit,
        hσ0, hs0, sigmoid_zero] <;> ring
  have h1 : mlpW0 (batchGrad σ slope B₁ θ) 0 0 = -(1 / 2) * a * x₀ ∧
      mlpW0 (batchGrad σ slope B₁ θ) 0 1 = -(1 / 2) * a * x₁ ∧
      mlpb0 (batchGrad σ slope B₁ θ) 0 = -(1 / 2) * a ∧
      mlpW1 (batchGrad σ slope B₁ θ) 0 0 = 0 ∧
      mlpb1 (batchGrad σ slope B₁ θ) 0 = -(1 / 2) := hg_eval x₁
  have h2 : mlpW0 (batchGrad σ slope B₂ θ) 0 0 = -(1 / 2) * a * x₀ ∧
      mlpW0 (batchGrad σ slope B₂ θ) 0 1 = -(1 / 2) * a * (-x₁) ∧
      mlpb0 (batchGrad σ slope B₂ θ) 0 = -(1 / 2) * a ∧
      mlpW1 (batchGrad σ slope B₂ θ) 0 0 = 0 ∧
      mlpb1 (batchGrad σ slope B₂ θ) 0 = -(1 / 2) := hg_eval (-x₁)
  have hinner : inner ℝ (batchGrad σ slope B₁ θ) (batchGrad σ slope B₂ θ) =
      (1 / 4) * a ^ 2 * (x₀ ^ 2 - x₁ ^ 2) + (1 / 4) * a ^ 2 + (1 / 4) := by
    rw [PiLp.inner_apply]
    simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, Fin.sum_univ_one, Fin.sum_univ_two]
    change mlpW0 (batchGrad σ slope B₂ θ) 0 0 * mlpW0 (batchGrad σ slope B₁ θ) 0 0 +
      mlpW0 (batchGrad σ slope B₂ θ) 0 1 * mlpW0 (batchGrad σ slope B₁ θ) 0 1 +
      (mlpb0 (batchGrad σ slope B₂ θ) 0 * mlpb0 (batchGrad σ slope B₁ θ) 0 +
      (mlpW1 (batchGrad σ slope B₂ θ) 0 0 * mlpW1 (batchGrad σ slope B₁ θ) 0 0 +
      mlpb1 (batchGrad σ slope B₂ θ) 0 * mlpb1 (batchGrad σ slope B₁ θ) 0)) = _
    rw [h1.1, h1.2.1, h1.2.2.1, h1.2.2.2.1, h1.2.2.2.2,
      h2.1, h2.2.1, h2.2.2.1, h2.2.2.2.1, h2.2.2.2.2]
    ring
  have hinner_pos : 0 < inner ℝ (batchGrad σ slope B₁ θ) (batchGrad σ slope B₂ θ) := by
    rw [hinner]; nlinarith
  let z0 : ℝ := (1 / 2) * η * a * (x₀ ^ 2 - x₁ ^ 2 + 1)
  have hz0_pos : 0 < z0 := by
    have : 0 < x₀ ^ 2 - x₁ ^ 2 + 1 := by linarith
    positivity
  let z1 : ℝ := a * σ z0 + (1 / 2) * η
  have hz1_pos : 0 < z1 := by
    have hsp := hσ_pos z0 hz0_pos
    positivity
  let δ0' : ℝ := a * (sigmoid z1 - 1) * slope z0
  have hstep1_B2 :
      mlpW0 (batchGrad σ slope B₂ (sgdStep (batchGrad σ slope) η B₁ θ)) 0 0 = δ0' * x₀ ∧
      mlpW0 (batchGrad σ slope B₂ (sgdStep (batchGrad σ slope) η B₁ θ)) 0 1 = δ0' * (-x₁) := by
    have hpre : (∑ k : Fin 2, mlpW0 (sgdStep (batchGrad σ slope) η B₁ θ) 0 k *
        (![x₀, -x₁] : Fin 2 → ℝ) k) + mlpb0 (sgdStep (batchGrad σ slope) η B₁ θ) 0 = z0 := by
      simp only [Fin.sum_univ_two, sgdStep, mlpW0_sub, mlpW0_smul, mlpb0_sub, mlpb0_smul,
        Matrix.cons_val_zero, Matrix.cons_val_one]
      have hθ00 : mlpW0 θ 0 0 = 0 := rfl
      have hθ01 : mlpW0 θ 0 1 = 0 := rfl
      have hθb0 : mlpb0 θ 0 = 0 := rfl
      rw [hθ00, hθ01, hθb0, h1.1, h1.2.1, h1.2.2.1]; simp only [z0]; ring
    have hW1_eq : mlpW1 (sgdStep (batchGrad σ slope) η B₁ θ) 0 0 = a := by
      simp only [sgdStep, mlpW1_sub, mlpW1_smul, h1.2.2.2.1]
      change a - η * 0 = a; ring
    have hb1_eq : mlpb1 (sgdStep (batchGrad σ slope) η B₁ θ) 0 = (1 / 2) * η := by
      simp only [sgdStep, mlpb1_sub, mlpb1_smul, h1.2.2.2.2]
      change 0 - η * -(1 / 2) = _; ring
    constructor
    · simp only [B₂, microBatch₂, batchGrad_singleton, sampleGrad, mlpW0_mkMLP2, hpre,
        Fin.sum_univ_one, hW1_eq, hb1_eq, one_mul, Matrix.cons_val_zero, z1, δ0']
    · simp only [B₂, microBatch₂, batchGrad_singleton, sampleGrad, mlpW0_mkMLP2, hpre,
        Fin.sum_univ_one, hW1_eq, hb1_eq, one_mul, Matrix.cons_val_one, Matrix.cons_val_zero, z1, δ0']
  have hstep2_B1 :
      mlpW0 (batchGrad σ slope B₁ (sgdStep (batchGrad σ slope) η B₂ θ)) 0 0 = δ0' * x₀ ∧
      mlpW0 (batchGrad σ slope B₁ (sgdStep (batchGrad σ slope) η B₂ θ)) 0 1 = δ0' * x₁ := by
    have hpre : (∑ k : Fin 2, mlpW0 (sgdStep (batchGrad σ slope) η B₂ θ) 0 k *
        (![x₀, x₁] : Fin 2 → ℝ) k) + mlpb0 (sgdStep (batchGrad σ slope) η B₂ θ) 0 = z0 := by
      simp only [Fin.sum_univ_two, sgdStep, mlpW0_sub, mlpW0_smul, mlpb0_sub, mlpb0_smul,
        Matrix.cons_val_zero, Matrix.cons_val_one]
      have hθ00 : mlpW0 θ 0 0 = 0 := rfl
      have hθ01 : mlpW0 θ 0 1 = 0 := rfl
      have hθb0 : mlpb0 θ 0 = 0 := rfl
      rw [hθ00, hθ01, hθb0, h2.1, h2.2.1, h2.2.2.1]; simp only [z0]; ring
    have hW1_eq : mlpW1 (sgdStep (batchGrad σ slope) η B₂ θ) 0 0 = a := by
      simp only [sgdStep, mlpW1_sub, mlpW1_smul, h2.2.2.2.1]
      change a - η * 0 = a; ring
    have hb1_eq : mlpb1 (sgdStep (batchGrad σ slope) η B₂ θ) 0 = (1 / 2) * η := by
      simp only [sgdStep, mlpb1_sub, mlpb1_smul, h2.2.2.2.2]
      change 0 - η * -(1 / 2) = _; ring
    constructor
    · simp only [B₁, microBatch₁, batchGrad_singleton, sampleGrad, mlpW0_mkMLP2, hpre,
        Fin.sum_univ_one, hW1_eq, hb1_eq, one_mul, Matrix.cons_val_zero, z1, δ0']
    · simp only [B₁, microBatch₁, batchGrad_singleton, sampleGrad, mlpW0_mkMLP2, hpre,
        Fin.sum_univ_one, hW1_eq, hb1_eq, one_mul, Matrix.cons_val_one, Matrix.cons_val_zero, z1, δ0']
  have hcomm_id := (theorem_3_1_exact_sgd_commutator_and_projection_hierarchy
    (batchGrad σ slope) η B₁ B₂ θ (le_refl (⊥ : Submodule ℝ (MLP2 2 1 1)))).1
  have hc00 : mlpW0 (sgdComm (batchGrad σ slope) η B₁ B₂ θ) 0 0 = 0 := by
    rw [hcomm_id]
    simp only [staleErr, mlpW0_smul, mlpW0_sub]
    rw [h1.1, h2.1, hstep1_B2.1, hstep2_B1.1]; ring
  have hc01 : mlpW0 (sgdComm (batchGrad σ slope) η B₁ B₂ θ) 0 1 =
      2 * η * x₁ * (δ0' + (1 / 2) * a) := by
    rw [hcomm_id]
    simp only [staleErr, mlpW0_smul, mlpW0_sub]
    rw [h1.2.1, h2.2.1, hstep1_B2.2, hstep2_B1.2]; ring
  have hdiff_pos : 0 < δ0' + (1 / 2) * a := by
    have hsig_gt : 1 / 2 < sigmoid z1 := sigmoid_gt_half_of_pos hz1_pos
    have hsig_lt : sigmoid z1 < 1 := sigmoid_lt_one z1
    have hsb := hs_bounds z0 hz0_pos
    have hneg : sigmoid z1 - 1 < 0 := by linarith
    have hge : -(1 / 2 : ℝ) < (sigmoid z1 - 1) * slope z0 := by nlinarith
    dsimp [δ0']
    nlinarith
  have hc01_ne : mlpW0 (sgdComm (batchGrad σ slope) η B₁ B₂ θ) 0 1 ≠ 0 := by
    rw [hc01]
    have h1ne : 2 * η * x₁ ≠ 0 := mul_ne_zero (mul_ne_zero (by norm_num) hη.ne') hx₁
    exact mul_ne_zero h1ne hdiff_pos.ne'
  refine ⟨hinner_pos, hc00, hc01_ne, fun h0 => hc01_ne (by rw [h0]; rfl)⟩

private lemma stair_subspace_preserves (σ slope : ℝ → ℝ) (B : List (BCESample 3 1)) :
    (∀ θ ∈ stage0Subspace, batchGrad σ slope B θ ∈ stage0Subspace) ∧
    (∀ θ ∈ stage1Subspace, batchGrad σ slope B θ ∈ stage1Subspace) := by
  have hsample0 : ∀ s : BCESample 3 1, ∀ θ ∈ stage0Subspace, sampleGrad σ slope s θ ∈ stage0Subspace := by
    intro s θ hθ j
    have hpre : (∑ k : Fin 3, mlpW0 θ j k * s.x k) + mlpb0 θ j =
        (∑ k : Fin 3, mlpW0 θ 0 k * s.x k) + mlpb0 θ 0 := by
      rw [Finset.sum_congr rfl fun k _ => by rw [(hθ j).1 k], (hθ j).2.1]
    refine ⟨fun k => ?_, ?_, ?_⟩ <;>
      simp [sampleGrad, hpre, (hθ j).2.2]
  have hsample1 : ∀ s : BCESample 3 1, ∀ θ ∈ stage1Subspace, sampleGrad σ slope s θ ∈ stage1Subspace := by
    intro s θ hθ
    have hpre01 : (∑ k : Fin 3, mlpW0 θ 0 k * s.x k) + mlpb0 θ 0 =
        (∑ k : Fin 3, mlpW0 θ 1 k * s.x k) + mlpb0 θ 1 := by
      rw [Finset.sum_congr rfl fun k _ => by rw [(hθ.1 k).1], hθ.2.1]
    have hpre23 : (∑ k : Fin 3, mlpW0 θ 2 k * s.x k) + mlpb0 θ 2 =
        (∑ k : Fin 3, mlpW0 θ 3 k * s.x k) + mlpb0 θ 3 := by
      rw [Finset.sum_congr rfl fun k _ => by rw [(hθ.1 k).2], hθ.2.2.1]
    refine ⟨fun k => ⟨?_, ?_⟩, ?_, ?_, ?_, ?_⟩ <;>
      simp [sampleGrad, hpre01, hpre23, hθ.2.2.2.1, hθ.2.2.2.2]
  have hlist : ∀ (U : Submodule ℝ (MLP2 3 4 1)),
      (∀ s θ, θ ∈ U → sampleGrad σ slope s θ ∈ U) →
      ∀ θ ∈ U, batchGrad σ slope B θ ∈ U := fun U hU θ hθ => by
    unfold batchGrad
    refine U.smul_mem _ ?_
    induction B with
    | nil => simp [U.zero_mem]
    | cons s tl ih => simp [U.add_mem (hU s θ hθ) ih]
  exact ⟨hlist stage0Subspace (fun s θ hθ => hsample0 s θ hθ),
    hlist stage1Subspace (fun s θ hθ => hsample1 s θ hθ)⟩

private lemma stair_comm_coord (σ slope : ℝ → ℝ)
    (hσ0 : σ 0 = 0) (hs0 : slope 0 = 1) (hσ_pos : ∀ z, 0 < z → 0 < σ z)
    (η : ℝ) (hη : 0 < η) (a : Fin 4 → ℝ) (ha : ∀ j, 0 < a j) :
    let θ := stairInit a
    let z1 := (∑ r : Fin 4, a r * σ ((1 / 2) * η * a r)) + (1 / 2) * η
    0 < z1 ∧
    ∀ j : Fin 4,
      mlpW0 (sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ θ) j 1 =
        2 * η * a j * ((sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2) := by
  intro θ z1
  have hz1_pos : 0 < z1 := by
    have hsum : 0 ≤ ∑ r : Fin 4, a r * σ ((1 / 2) * η * a r) :=
      Finset.sum_nonneg fun r _ => mul_nonneg (ha r).le (hσ_pos _ (by have := ha r; positivity)).le
    dsimp [z1]; linarith
  have hg_init : ∀ v : ℝ,
      let Bv := [⟨![1, v, 0], fun _ => (1 : ℝ), fun _ => 1⟩]
      (∀ j, mlpW0 (batchGrad σ slope Bv θ) j 0 = -(1 / 2) * a j) ∧
      (∀ j, mlpW0 (batchGrad σ slope Bv θ) j 1 = -(1 / 2) * a j * v) ∧
      (∀ j, mlpW0 (batchGrad σ slope Bv θ) j 2 = 0) ∧
      (∀ j, mlpb0 (batchGrad σ slope Bv θ) j = -(1 / 2) * a j) ∧
      (∀ j, mlpW1 (batchGrad σ slope Bv θ) 0 j = 0) ∧
      mlpb1 (batchGrad σ slope Bv θ) 0 = -(1 / 2) := fun v => by
    refine ⟨fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, ?_⟩ <;>
      simp [mlpW0, mlpb0, mlpW1, mlpb1, batchGrad, sampleGrad, mkMLP2, θ, stairInit,
        hσ0, hs0, sigmoid_zero] <;> ring
  have h1 : (∀ j, mlpW0 (batchGrad σ slope stairBatch₁ θ) j 0 = -(1 / 2) * a j) ∧
      (∀ j, mlpW0 (batchGrad σ slope stairBatch₁ θ) j 1 = -(1 / 2) * a j * 1) ∧
      (∀ j, mlpW0 (batchGrad σ slope stairBatch₁ θ) j 2 = 0) ∧
      (∀ j, mlpb0 (batchGrad σ slope stairBatch₁ θ) j = -(1 / 2) * a j) ∧
      (∀ j, mlpW1 (batchGrad σ slope stairBatch₁ θ) 0 j = 0) ∧
      mlpb1 (batchGrad σ slope stairBatch₁ θ) 0 = -(1 / 2) := hg_init 1
  have h2 : (∀ j, mlpW0 (batchGrad σ slope stairBatch₂ θ) j 0 = -(1 / 2) * a j) ∧
      (∀ j, mlpW0 (batchGrad σ slope stairBatch₂ θ) j 1 = -(1 / 2) * a j * (-1)) ∧
      (∀ j, mlpW0 (batchGrad σ slope stairBatch₂ θ) j 2 = 0) ∧
      (∀ j, mlpb0 (batchGrad σ slope stairBatch₂ θ) j = -(1 / 2) * a j) ∧
      (∀ j, mlpW1 (batchGrad σ slope stairBatch₂ θ) 0 j = 0) ∧
      mlpb1 (batchGrad σ slope stairBatch₂ θ) 0 = -(1 / 2) := hg_init (-1)
  have hpre12 : ∀ j : Fin 4,
      (∑ k : Fin 3, mlpW0 (sgdStep (batchGrad σ slope) η stairBatch₁ θ) j k *
        (![1, -1, 0] : Fin 3 → ℝ) k) + mlpb0 (sgdStep (batchGrad σ slope) η stairBatch₁ θ) j =
      (1 / 2) * η * a j := fun j => by
    simp only [Fin.sum_univ_three, sgdStep, mlpW0_sub, mlpW0_smul, mlpb0_sub, mlpb0_smul,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two]
    have h0 : ∀ k, mlpW0 θ j k = 0 := fun _ => rfl
    have hb : mlpb0 θ j = 0 := rfl
    rw [h0 0, h0 1, h0 2, hb, h1.1 j, h1.2.1 j, h1.2.2.1 j, h1.2.2.2.1 j]; ring
  have hpre21 : ∀ j : Fin 4,
      (∑ k : Fin 3, mlpW0 (sgdStep (batchGrad σ slope) η stairBatch₂ θ) j k *
        (![1, 1, 0] : Fin 3 → ℝ) k) + mlpb0 (sgdStep (batchGrad σ slope) η stairBatch₂ θ) j =
      (1 / 2) * η * a j := fun j => by
    simp only [Fin.sum_univ_three, sgdStep, mlpW0_sub, mlpW0_smul, mlpb0_sub, mlpb0_smul,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two]
    have h0 : ∀ k, mlpW0 θ j k = 0 := fun _ => rfl
    have hb : mlpb0 θ j = 0 := rfl
    rw [h0 0, h0 1, h0 2, hb, h2.1 j, h2.2.1 j, h2.2.2.1 j, h2.2.2.2.1 j]; ring
  have hW1_1 : ∀ j, mlpW1 (sgdStep (batchGrad σ slope) η stairBatch₁ θ) 0 j = a j := fun j => by
    simp only [sgdStep, mlpW1_sub, mlpW1_smul, h1.2.2.2.2.1 j]
    change a j - η * 0 = a j; ring
  have hW1_2 : ∀ j, mlpW1 (sgdStep (batchGrad σ slope) η stairBatch₂ θ) 0 j = a j := fun j => by
    simp only [sgdStep, mlpW1_sub, mlpW1_smul, h2.2.2.2.2.1 j]
    change a j - η * 0 = a j; ring
  have hb1_1 : mlpb1 (sgdStep (batchGrad σ slope) η stairBatch₁ θ) 0 = (1 / 2) * η := by
    simp only [sgdStep, mlpb1_sub, mlpb1_smul, h1.2.2.2.2.2]
    change 0 - η * -(1 / 2) = _; ring
  have hb1_2 : mlpb1 (sgdStep (batchGrad σ slope) η stairBatch₂ θ) 0 = (1 / 2) * η := by
    simp only [sgdStep, mlpb1_sub, mlpb1_smul, h2.2.2.2.2.2]
    change 0 - η * -(1 / 2) = _; ring
  refine ⟨hz1_pos, fun j => ?_⟩
  have hg12 : mlpW0 (batchGrad σ slope stairBatch₂ (sgdStep (batchGrad σ slope) η stairBatch₁ θ)) j 1 =
      -(a j * (sigmoid z1 - 1) * slope ((1 / 2) * η * a j)) := by
    simp [stairBatch₂, sampleGrad, hpre12, hW1_1, hb1_1, z1]
  have hg21 : mlpW0 (batchGrad σ slope stairBatch₁ (sgdStep (batchGrad σ slope) η stairBatch₂ θ)) j 1 =
      a j * (sigmoid z1 - 1) * slope ((1 / 2) * η * a j) := by
    simp [stairBatch₁, sampleGrad, hpre21, hW1_2, hb1_2, z1]
  have hcomm_id := (theorem_3_1_exact_sgd_commutator_and_projection_hierarchy
    (batchGrad σ slope) η stairBatch₁ stairBatch₂ θ stage0_le_stage1).1
  rw [hcomm_id]
  simp only [staleErr, mlpW0_smul, mlpW0_sub]
  rw [h1.2.1 j, h2.2.1 j, hg12, hg21]; ring

private lemma two_stage_staircase (σ slope : ℝ → ℝ)
    (hσ0 : σ 0 = 0) (hs0 : slope 0 = 1)
    (hσ_pos : ∀ z, 0 < z → 0 < σ z)
    (hs_bounds : ∀ z, 0 < z → 0 < slope z ∧ slope z ≤ 1)
    (hs_anti : ∀ a b, 0 < a → a < b → slope b ≤ slope a)
    (η : ℝ) (hη : 0 < η) :
    let θ₀ := stairInit ![1, 1, 1, 1]
    let θ₁ := stairInit ![1, 1, 2, 2]
    let θ₂ := stairInit ![1, 2, 2, 2]
    let C₀ := sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ θ₀
    let C₁ := sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ θ₁
    let C₂ := sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ θ₂
    (C₀ ∈ stage0Subspace ∧ C₀ ≠ 0 ∧ ‖stage0Subspace.starProjection C₀‖ ^ 2 = ‖C₀‖ ^ 2) ∧
    (C₁ ∈ stage1Subspace ∧ C₁ ∉ stage0Subspace ∧
      ‖stage0Subspace.starProjection C₁‖ ^ 2 < ‖stage1Subspace.starProjection C₁‖ ^ 2 ∧
      ‖stage1Subspace.starProjection C₁‖ ^ 2 = ‖C₁‖ ^ 2) ∧
    (C₂ ∉ stage1Subspace ∧ ‖stage1Subspace.starProjection C₂‖ ^ 2 < ‖C₂‖ ^ 2) := by
  intro θ₀ θ₁ θ₂ C₀ C₁ C₂
  have hcomm_mem : ∀ (U : Submodule ℝ (MLP2 3 4 1)),
      (∀ B, ∀ θ ∈ U, batchGrad σ slope B θ ∈ U) →
      ∀ θ ∈ U, sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ θ ∈ U := fun U hU θ hθ => by
    unfold sgdComm sgdStep
    have h1 : θ - η • batchGrad σ slope stairBatch₁ θ ∈ U :=
      U.sub_mem hθ (U.smul_mem _ (hU _ θ hθ))
    have h2 : θ - η • batchGrad σ slope stairBatch₂ θ ∈ U :=
      U.sub_mem hθ (U.smul_mem _ (hU _ θ hθ))
    exact U.sub_mem (U.sub_mem h1 (U.smul_mem _ (hU _ _ h1)))
      (U.sub_mem h2 (U.smul_mem _ (hU _ _ h2)))
  have hθ₀_mem : θ₀ ∈ stage0Subspace := fun j => by
    fin_cases j <;> exact ⟨fun _ => rfl, rfl, rfl⟩
  have hθ₁_mem : θ₁ ∈ stage1Subspace := ⟨fun _ => ⟨rfl, rfl⟩, rfl, rfl, rfl, rfl⟩
  have hC₀_mem : C₀ ∈ stage0Subspace :=
    hcomm_mem stage0Subspace (fun B => (stair_subspace_preserves σ slope B).1) θ₀ hθ₀_mem
  have hC₁_mem : C₁ ∈ stage1Subspace :=
    hcomm_mem stage1Subspace (fun B => (stair_subspace_preserves σ slope B).2) θ₁ hθ₁_mem
  have hsep : ∀ (a : Fin 4 → ℝ) (ha : ∀ j, 0 < a j) (j k : Fin 4),
      a j < a k →
      mlpW0 (sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ (stairInit a)) j 1 <
        mlpW0 (sgdComm (batchGrad σ slope) η stairBatch₁ stairBatch₂ (stairInit a)) k 1 := by
    intro a ha j k hjk
    let z1 := (∑ r : Fin 4, a r * σ ((1 / 2) * η * a r)) + (1 / 2) * η
    obtain ⟨hz1, hcoord⟩ := stair_comm_coord σ slope hσ0 hs0 hσ_pos η hη a ha
    rw [hcoord j, hcoord k]
    have hsig_gt : 1 / 2 < sigmoid z1 := sigmoid_gt_half_of_pos hz1
    have hsig_lt : sigmoid z1 < 1 := sigmoid_lt_one z1
    have hneg : sigmoid z1 - 1 < 0 := by linarith
    have hsj := hs_bounds ((1 / 2) * η * a j) (by have := ha j; positivity)
    have hsk_le : slope ((1 / 2) * η * a k) ≤ slope ((1 / 2) * η * a j) :=
      hs_anti _ _ (by have := ha j; positivity) (by nlinarith)
    have hterm_j_pos : 0 < (sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2 := by nlinarith
    have hterm_le : (sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2 ≤
        (sigmoid z1 - 1) * slope ((1 / 2) * η * a k) + 1 / 2 := by nlinarith
    have h1 : 2 * η * a j * ((sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2) <
        2 * η * a k * ((sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2) := by
      have : 0 < 2 * η * ((sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2) := by positivity
      nlinarith
    have h2 : 2 * η * a k * ((sigmoid z1 - 1) * slope ((1 / 2) * η * a j) + 1 / 2) ≤
        2 * η * a k * ((sigmoid z1 - 1) * slope ((1 / 2) * η * a k) + 1 / 2) := by
      have : 0 < 2 * η * a k := by have := ha k; positivity
      nlinarith
    linarith
  have hC₀_ne : C₀ ≠ 0 := by
    let z1 := (∑ r : Fin 4, (![1, 1, 1, 1] : Fin 4 → ℝ) r *
      σ ((1 / 2) * η * (![1, 1, 1, 1] : Fin 4 → ℝ) r)) + (1 / 2) * η
    obtain ⟨hz1, hcoord⟩ := stair_comm_coord σ slope hσ0 hs0 hσ_pos η hη ![1, 1, 1, 1]
      (fun j => by fin_cases j <;> norm_num)
    intro h0
    have hval : mlpW0 C₀ 0 1 = 0 := by rw [h0]; rfl
    rw [hcoord 0] at hval
    have hsig_gt : 1 / 2 < sigmoid z1 := sigmoid_gt_half_of_pos hz1
    have hsig_lt : sigmoid z1 < 1 := sigmoid_lt_one z1
    have hs0' := hs_bounds ((1 / 2) * η * 1) (by positivity)
    have htp : 0 < (sigmoid z1 - 1) * slope ((1 / 2) * η * 1) + 1 / 2 := by nlinarith
    have hpos : 0 < 2 * η * 1 * ((sigmoid z1 - 1) * slope ((1 / 2) * η * 1) + 1 / 2) := by positivity
    change 2 * η * 1 * ((sigmoid z1 - 1) * slope ((1 / 2) * η * 1) + 1 / 2) = 0 at hval
    linarith
  have hC₁_not0 : C₁ ∉ stage0Subspace := by
    intro hmem
    have heq := (hmem 2).1 1
    have hlt := hsep ![1, 1, 2, 2] (fun j => by fin_cases j <;> norm_num) 0 2 (by norm_num)
    linarith
  have hC₂_not1 : C₂ ∉ stage1Subspace := by
    intro hmem
    have heq := (hmem.1 1).1
    have hlt := hsep ![1, 2, 2, 2] (fun j => by fin_cases j <;> norm_num) 0 1 (by norm_num)
    linarith
  have hC₁_eq : ‖stage1Subspace.starProjection C₁‖ ^ 2 = ‖C₁‖ ^ 2 := by
    rw [starProjection_eq_self_of_mem hC₁_mem]
  refine ⟨⟨hC₀_mem, hC₀_ne, by rw [starProjection_eq_self_of_mem hC₀_mem]⟩,
    ⟨hC₁_mem, hC₁_not0, hC₁_eq.symm ▸ norm_sq_proj_lt_of_not_mem hC₁_not0, hC₁_eq⟩,
    ⟨hC₂_not1, norm_sq_proj_lt_of_not_mem hC₂_not1⟩⟩

/-- **Theorem 3.3 (Three-Way Commutativity Dichotomy & Two-Stage Commutator Staircase; ReLU & `tanh`)**:
Under exact finite-step Binary Cross-Entropy SGD (`η > 0`), BOTH `Real.tanh` and `relu` exhibit:
1. **Three-way commutativity dichotomy**:
   - Regime 1 (Shared coherent features): `⟨g₁, g₂⟩ > 0` and `comm = 0`.
   - Regime 2 (Decoupled parallel-branch memorization): `g₁, g₂ ≠ 0`, `⟨g₁, g₂⟩ = 0`, zero
     cross-staleness, and `comm = 0` for all `η : ℝ`.
   - Regime 3 (Coupled partial-sharing interference): `⟨g₁, g₂⟩ > 0`, coherent coordinate
     commutator `= 0`, transverse coordinate commutator `≠ 0` (`comm ≠ 0`).
2. **Two-stage commutator staircase** along `stage0Subspace ≤ stage1Subspace`:
   - Stage 0: `C₀ ∈ U₀`, `C₀ ≠ 0`, `‖P_{U₀}(C₀)‖² = ‖C₀‖²`.
   - Stage 1: `C₁ ∈ U₁ \ U₀`, `‖P_{U₀}(C₁)‖² < ‖P_{U₁}(C₁)‖² = ‖C₁‖²`.
   - Stage 2: `C₂ ∉ U₁`, `‖P_{U₁}(C₂)‖² < ‖C₂‖²`. -/
theorem theorem_3_3_commutativity_dichotomy_and_staircase
    {η a x₀ x₁ w₀ w₁ x₀' x₁' : ℝ}
    (hη : 0 < η) (ha : 0 < a) (hx₀ : x₀ ≠ 0) (hx₁ : x₁ ≠ 0) (hdom : x₁ ^ 2 ≤ x₀ ^ 2)
    (hwx₀ : 0 < w₀ * x₀') (hwx₁ : 0 < w₁ * x₁') :
    let Bc := coherentBatch x₀ x₁ 1
    let Bs := pureCoherentBatch x₀ 1
    let B₁ := microBatch₁ x₀ x₁ 1
    let B₂ := microBatch₂ x₀ x₁ 1
    let θc := symZeroInit a
    let P₁ := branchBatch 0 x₀' 1
    let P₂ := branchBatch 1 x₁' 1
    let θb := decoupledInit w₀ w₁
    let θ₀ := stairInit ![1, 1, 1, 1]
    let θ₁ := stairInit ![1, 1, 2, 2]
    let θ₂ := stairInit ![1, 2, 2, 2]
    -- Real.tanh
    ((0 < inner ℝ (batchGrad Real.tanh tanhSlope Bc θc) (batchGrad Real.tanh tanhSlope Bs θc) ∧
        sgdComm (batchGrad Real.tanh tanhSlope) η Bc Bs θc = 0) ∧
      (batchGrad Real.tanh tanhSlope P₁ θb ≠ 0 ∧ batchGrad Real.tanh tanhSlope P₂ θb ≠ 0 ∧
        inner ℝ (batchGrad Real.tanh tanhSlope P₁ θb) (batchGrad Real.tanh tanhSlope P₂ θb) = 0 ∧
        ∀ η' : ℝ,
          staleErr (batchGrad Real.tanh tanhSlope) P₂ θb
            (sgdStep (batchGrad Real.tanh tanhSlope) η' P₁ θb) = 0 ∧
          staleErr (batchGrad Real.tanh tanhSlope) P₁ θb
            (sgdStep (batchGrad Real.tanh tanhSlope) η' P₂ θb) = 0 ∧
          sgdComm (batchGrad Real.tanh tanhSlope) η' P₁ P₂ θb = 0) ∧
      (0 < inner ℝ (batchGrad Real.tanh tanhSlope B₁ θc) (batchGrad Real.tanh tanhSlope B₂ θc) ∧
        mlpW0 (sgdComm (batchGrad Real.tanh tanhSlope) η B₁ B₂ θc) 0 0 = 0 ∧
        mlpW0 (sgdComm (batchGrad Real.tanh tanhSlope) η B₁ B₂ θc) 0 1 ≠ 0 ∧
        sgdComm (batchGrad Real.tanh tanhSlope) η B₁ B₂ θc ≠ 0) ∧
      let C₀ := sgdComm (batchGrad Real.tanh tanhSlope) η stairBatch₁ stairBatch₂ θ₀
      let C₁ := sgdComm (batchGrad Real.tanh tanhSlope) η stairBatch₁ stairBatch₂ θ₁
      let C₂ := sgdComm (batchGrad Real.tanh tanhSlope) η stairBatch₁ stairBatch₂ θ₂
      (C₀ ∈ stage0Subspace ∧ C₀ ≠ 0 ∧ ‖stage0Subspace.starProjection C₀‖ ^ 2 = ‖C₀‖ ^ 2) ∧
      (C₁ ∈ stage1Subspace ∧ C₁ ∉ stage0Subspace ∧
        ‖stage0Subspace.starProjection C₁‖ ^ 2 < ‖stage1Subspace.starProjection C₁‖ ^ 2 ∧
        ‖stage1Subspace.starProjection C₁‖ ^ 2 = ‖C₁‖ ^ 2) ∧
      (C₂ ∉ stage1Subspace ∧ ‖stage1Subspace.starProjection C₂‖ ^ 2 < ‖C₂‖ ^ 2)) ∧
    -- relu
    ((0 < inner ℝ (batchGrad relu reluRightSlope Bc θc) (batchGrad relu reluRightSlope Bs θc) ∧
        sgdComm (batchGrad relu reluRightSlope) η Bc Bs θc = 0) ∧
      (batchGrad relu reluRightSlope P₁ θb ≠ 0 ∧ batchGrad relu reluRightSlope P₂ θb ≠ 0 ∧
        inner ℝ (batchGrad relu reluRightSlope P₁ θb) (batchGrad relu reluRightSlope P₂ θb) = 0 ∧
        ∀ η' : ℝ,
          staleErr (batchGrad relu reluRightSlope) P₂ θb
            (sgdStep (batchGrad relu reluRightSlope) η' P₁ θb) = 0 ∧
          staleErr (batchGrad relu reluRightSlope) P₁ θb
            (sgdStep (batchGrad relu reluRightSlope) η' P₂ θb) = 0 ∧
          sgdComm (batchGrad relu reluRightSlope) η' P₁ P₂ θb = 0) ∧
      (0 < inner ℝ (batchGrad relu reluRightSlope B₁ θc) (batchGrad relu reluRightSlope B₂ θc) ∧
        mlpW0 (sgdComm (batchGrad relu reluRightSlope) η B₁ B₂ θc) 0 0 = 0 ∧
        mlpW0 (sgdComm (batchGrad relu reluRightSlope) η B₁ B₂ θc) 0 1 ≠ 0 ∧
        sgdComm (batchGrad relu reluRightSlope) η B₁ B₂ θc ≠ 0) ∧
      let C₀ := sgdComm (batchGrad relu reluRightSlope) η stairBatch₁ stairBatch₂ θ₀
      let C₁ := sgdComm (batchGrad relu reluRightSlope) η stairBatch₁ stairBatch₂ θ₁
      let C₂ := sgdComm (batchGrad relu reluRightSlope) η stairBatch₁ stairBatch₂ θ₂
      (C₀ ∈ stage0Subspace ∧ C₀ ≠ 0 ∧ ‖stage0Subspace.starProjection C₀‖ ^ 2 = ‖C₀‖ ^ 2) ∧
      (C₁ ∈ stage1Subspace ∧ C₁ ∉ stage0Subspace ∧
        ‖stage0Subspace.starProjection C₁‖ ^ 2 < ‖stage1Subspace.starProjection C₁‖ ^ 2 ∧
        ‖stage1Subspace.starProjection C₁‖ ^ 2 = ‖C₁‖ ^ 2) ∧
      (C₂ ∉ stage1Subspace ∧ ‖stage1Subspace.starProjection C₂‖ ^ 2 < ‖C₂‖ ^ 2)) := by
  have htanh_s0 : tanhSlope 0 = 1 := by simp [tanhSlope]
  have htanh_sb : ∀ z, 0 < z → 0 < tanhSlope z ∧ tanhSlope z ≤ 1 := fun z _ =>
    ⟨tanhSlope_pos z, by unfold tanhSlope; nlinarith⟩
  have hrelu_0 : relu 0 = 0 := by simp [relu]
  have hrelu_s0 : reluRightSlope 0 = 1 := by simp [reluRightSlope]
  have hrelu_pos : ∀ z, 0 < z → 0 < relu z := fun z hz => by simp [relu, max_eq_left hz.le, hz]
  have hrelu_sb : ∀ z, 0 < z → 0 < reluRightSlope z ∧ reluRightSlope z ≤ 1 := fun z hz => by
    simp [reluRightSlope, hz.le]
  have hrelu_anti : ∀ a b, 0 < a → a < b → reluRightSlope b ≤ reluRightSlope a := fun a b ha hab => by
    have hb : 0 ≤ b := by linarith
    simp [reluRightSlope, ha.le, hb]
  exact ⟨⟨regime1_shared_coherent Real.tanh tanhSlope Real.tanh_zero htanh_s0 η a x₀ x₁ ha hx₀,
      regime2_decoupled Real.tanh tanhSlope Real.tanh_zero w₀ w₁ x₀' x₁'
        (tanh_pos_of_pos hwx₀) (tanh_pos_of_pos hwx₁),
      regime3_interference Real.tanh tanhSlope Real.tanh_zero htanh_s0
        (fun z hz => tanh_pos_of_pos hz) htanh_sb η a x₀ x₁ hη ha hx₁ hdom,
      two_stage_staircase Real.tanh tanhSlope Real.tanh_zero htanh_s0
        (fun z hz => tanh_pos_of_pos hz) htanh_sb
        (fun u v hu huv => (tanhSlope_lt_of_pos_lt hu huv).le) η hη⟩,
    ⟨regime1_shared_coherent relu reluRightSlope hrelu_0 hrelu_s0 η a x₀ x₁ ha hx₀,
      regime2_decoupled relu reluRightSlope hrelu_0 w₀ w₁ x₀' x₁'
        (hrelu_pos _ hwx₀) (hrelu_pos _ hwx₁),
      regime3_interference relu reluRightSlope hrelu_0 hrelu_s0 hrelu_pos hrelu_sb
        η a x₀ x₁ hη ha hx₁ hdom,
      two_stage_staircase relu reluRightSlope hrelu_0 hrelu_s0 hrelu_pos hrelu_sb
        hrelu_anti η hη⟩⟩

end
end
end Paper.Ch3
