module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Paper.Ch1.RateDuality
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Shared
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 9: Multi-Stage K-FAC Invariance and Isotropic Damping Converse (Proposition 1.10) -/

/-- Kronecker product `A ⊗ B` of two real matrices indexed by product types. -/
def kronMat {m₁ n₁ m₂ n₂ : Type*}
    (A : Matrix m₁ n₁ ℝ) (B : Matrix m₂ n₂ ℝ) :
    Matrix (m₁ × m₂) (n₁ × n₂) ℝ :=
  fun p q => A p.1 q.1 * B p.2 q.2

/-- All-ones `k × k` rank-1 matrix `J_k = 1_k 1_kᵀ`. -/
def onesMat (k : ℕ) : Matrix (Fin k) (Fin k) ℝ :=
  fun _ _ => 1

/-- Exact Moore–Penrose pseudoinverse `J_k⁺ = k⁻² J_k` of `J_k = 1_k 1_kᵀ` (`k ≥ 1`). -/
def onesMatPseudoinv (k : ℕ) : Matrix (Fin k) (Fin k) ℝ :=
  (((k : ℝ) ^ 2)⁻¹) • onesMat k

/-- Rank-1 mixing outer-product matrix `a aᵀ ∈ ℝ^{k × k}`. -/
def outerAllocMat {k : ℕ} (a : Fin k → ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  fun j l => a j * a l

/-- Exact Moore–Penrose pseudoinverse `(a aᵀ)⁺ = ‖a‖₂⁻⁴ (a aᵀ)` (`a ≠ 0`). -/
def outerAllocPseudoinv {k : ℕ} (a : Fin k → ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  ((sqNorm a ^ 2)⁻¹) • outerAllocMat a

/-- Closed-form Sherman–Morrison inverse `(a aᵀ + γ I_k)⁻¹ = γ⁻¹ I_k - (γ (‖a‖₂² + γ))⁻¹ a aᵀ`. -/
def dampedAllocInv {k : ℕ} (a : Fin k → ℝ) (γ : ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  γ⁻¹ • (1 : Matrix (Fin k) (Fin k) ℝ) - (γ * (sqNorm a + γ))⁻¹ • outerAllocMat a

/-- Closed-form Sherman–Morrison inverse `(J_k + γ I_k)⁻¹ = γ⁻¹ I_k - (γ (k + γ))⁻¹ J_k`. -/
def dampedOnesInv (k : ℕ) (γ : ℝ) : Matrix (Fin k) (Fin k) ℝ :=
  dampedAllocInv (fun _ : Fin k => (1 : ℝ)) γ

/-- The four Moore–Penrose pseudoinverse axioms for a square real matrix `A`. -/
structure IsMoorePenroseMat {ι : Type*} [Fintype ι] [DecidableEq ι]
    (A A_pinv : Matrix ι ι ℝ) : Prop where
  apa : A * A_pinv * A = A
  pap : A_pinv * A * A_pinv = A_pinv
  sym_aa : (A * A_pinv)ᵀ = A * A_pinv
  sym_pa : (A_pinv * A)ᵀ = A_pinv * A

/-- `k`-copy synchronized incoming weight matrix `W̃_{(j, r), i} = W_{r, i}`. -/
def kfacLiftW (k : ℕ) {d_h d_in : ℕ} (W : Matrix (Fin d_h) (Fin d_in) ℝ) :
    Matrix (Fin k × Fin d_h) (Fin d_in) ℝ :=
  fun p i => W p.2 i

/-- `k`-copy `a`-mixed outgoing weight matrix `Ṽ_{o, (j, r)} = a_j V_{o, r}`. -/
def kfacLiftV {k d_out d_h : ℕ} (a : Fin k → ℝ) (V : Matrix (Fin d_out) (Fin d_h) ℝ) :
    Matrix (Fin d_out) (Fin k × Fin d_h) ℝ :=
  fun o p => a p.1 * V o p.2

/-- Hidden activation vector `h(x)_r = σ((W x)_r)` of a 2-layer block `(V, W)`. -/
def layerAct {ι : Type*} {d_in : ℕ} (σ : ℝ → ℝ)
    (W : Matrix ι (Fin d_in) ℝ) (x : Fin d_in → ℝ) : ι → ℝ :=
  fun r => σ ((W *ᵥ x) r)

/-- Forward evaluation `f_{(V, W)}(x) = V σ(W x)` of a 2-layer block `(V, W)`. -/
def twoLayerEval {ι : Type*} [Fintype ι] {d_out d_in : ℕ} (σ : ℝ → ℝ)
    (V : Matrix (Fin d_out) ι ℝ) (W : Matrix ι (Fin d_in) ℝ)
    (x : Fin d_in → ℝ) : Fin d_out → ℝ :=
  V *ᵥ layerAct σ W x

/-- Backpropagated pre-activation sensitivity `δ(x)_r = σ'((W x)_r) (Vᵀ δ_out)_r`. -/
def layerSens {ι : Type*} [Fintype ι] {d_out d_in : ℕ} (σ' : ℝ → ℝ)
    (V : Matrix (Fin d_out) ι ℝ) (W : Matrix ι (Fin d_in) ℝ)
    (x : Fin d_in → ℝ) (δ_out : Fin d_out → ℝ) : ι → ℝ :=
  fun r => σ' ((W *ᵥ x) r) * ((Vᵀ *ᵥ δ_out) r)

/-- Weighted empirical/expected incoming gradient `∇_W L = ∑_s p_s δ_s x_sᵀ`. -/
def batchGradW {m d_in : ℕ} {ι : Type*}
    (p : Fin m → ℝ) (δ : Fin m → ι → ℝ) (X : Fin m → Fin d_in → ℝ) :
    Matrix ι (Fin d_in) ℝ :=
  fun r i => ∑ s : Fin m, p s * δ s r * X s i

/-- Weighted empirical/expected outgoing gradient `∇_V L = ∑_s p_s δ_{out, s} h_sᵀ`. -/
def batchGradV {m d_out : ℕ} {ι : Type*}
    (p : Fin m → ℝ) (δ_out : Fin m → Fin d_out → ℝ) (h : Fin m → ι → ℝ) :
    Matrix (Fin d_out) ι ℝ :=
  fun o r => ∑ s : Fin m, p s * δ_out s o * h s r

/-- Weighted empirical/expected second-moment (K-FAC factor) matrix `∑_s p_s u_s u_sᵀ`. -/
def batchCov {m : ℕ} {ι : Type*} (p : Fin m → ℝ) (u : Fin m → ι → ℝ) :
    Matrix ι ι ℝ :=
  fun r₁ r₂ => ∑ s : Fin m, p s * u s r₁ * u s r₂

/-- 1-step K-FAC preconditioned incoming weight update `W - η (G_W⁻¹ ∇_W L A_in⁻¹)`. -/
def kfacStepW {ι : Type*} [Fintype ι] {d_in : ℕ}
    (W : Matrix ι (Fin d_in) ℝ) (G_inv : Matrix ι ι ℝ)
    (gradW : Matrix ι (Fin d_in) ℝ) (A_in_inv : Matrix (Fin d_in) (Fin d_in) ℝ)
    (η : ℝ) : Matrix ι (Fin d_in) ℝ :=
  W - η • (G_inv * gradW * A_in_inv)

/-- 1-step K-FAC preconditioned outgoing weight update `V - η (G_out⁻¹ ∇_V L A_V⁻¹)`. -/
def kfacStepV {ι : Type*} [Fintype ι] {d_out : ℕ}
    (V : Matrix (Fin d_out) ι ℝ) (G_out_inv : Matrix (Fin d_out) (Fin d_out) ℝ)
    (gradV : Matrix (Fin d_out) ι ℝ) (A_V_inv : Matrix ι ι ℝ)
    (η : ℝ) : Matrix (Fin d_out) ι ℝ :=
  V - η • (G_out_inv * gradV * A_V_inv)

private lemma kronMat_mul {m₁ n₁ p₁ m₂ n₂ p₂ : Type*}
    [Fintype n₁] [Fintype n₂]
    (A : Matrix m₁ n₁ ℝ) (B : Matrix m₂ n₂ ℝ)
    (C : Matrix n₁ p₁ ℝ) (D : Matrix n₂ p₂ ℝ) :
    kronMat A B * kronMat C D = kronMat (A * C) (B * D) := by
  ext ⟨i₁, i₂⟩ ⟨k₁, k₂⟩
  simp only [Matrix.mul_apply, kronMat]
  rw [Fintype.sum_prod_type]
  calc ∑ j₁ : n₁, ∑ j₂ : n₂, A i₁ j₁ * B i₂ j₂ * (C j₁ k₁ * D j₂ k₂)
      = ∑ j₁ : n₁, (A i₁ j₁ * C j₁ k₁) * ∑ j₂ : n₂, (B i₂ j₂ * D j₂ k₂) := by
        refine Finset.sum_congr rfl fun j₁ _ => ?_
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j₂ _ => by ring
    _ = (∑ j₁ : n₁, A i₁ j₁ * C j₁ k₁) * (∑ j₂ : n₂, B i₂ j₂ * D j₂ k₂) := by
        rw [← Finset.sum_mul]

private lemma kronMat_transpose {m₁ n₁ m₂ n₂ : Type*}
    (A : Matrix m₁ n₁ ℝ) (B : Matrix m₂ n₂ ℝ) :
    (kronMat A B)ᵀ = kronMat Aᵀ Bᵀ := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩; rfl

private lemma outerAllocMat_mul_self {k : ℕ} (a : Fin k → ℝ) :
    outerAllocMat a * outerAllocMat a = sqNorm a • outerAllocMat a := by
  ext j l
  simp only [Matrix.mul_apply, outerAllocMat, Matrix.smul_apply, smul_eq_mul, sqNorm]
  calc ∑ r : Fin k, a j * a r * (a r * a l)
      = (∑ r : Fin k, (a r) ^ 2) * (a j * a l) := by
        rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun r _ => by ring
    _ = _ := rfl

private lemma outerAllocMat_transpose {k : ℕ} (a : Fin k → ℝ) :
    (outerAllocMat a)ᵀ = outerAllocMat a := by
  ext j l; simp [outerAllocMat, mul_comm]

private lemma outerAllocMat_moorePenrose {k : ℕ} {a : Fin k → ℝ} (ha : a ≠ 0) :
    IsMoorePenroseMat (outerAllocMat a) (outerAllocPseudoinv a) := by
  have hs_pos : 0 < sqNorm a := (sqNorm_pos_iff a).mpr ha
  have hs_ne : sqNorm a ≠ 0 := hs_pos.ne'
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold outerAllocPseudoinv
    rw [Matrix.mul_smul, outerAllocMat_mul_self, Matrix.smul_mul, Matrix.smul_mul,
      outerAllocMat_mul_self, smul_smul, smul_smul]
    have hc : (sqNorm a ^ 2)⁻¹ * sqNorm a * sqNorm a = 1 := by field_simp [hs_ne]
    rw [hc, one_smul]
  · unfold outerAllocPseudoinv
    rw [Matrix.smul_mul, Matrix.mul_smul, outerAllocMat_mul_self, Matrix.smul_mul,
      Matrix.smul_mul, outerAllocMat_mul_self, smul_smul, smul_smul, smul_smul]
    have hc : (sqNorm a ^ 2)⁻¹ * (sqNorm a ^ 2)⁻¹ * sqNorm a * sqNorm a =
        (sqNorm a ^ 2)⁻¹ := by field_simp [hs_ne]
    rw [hc]
  · unfold outerAllocPseudoinv
    rw [Matrix.mul_smul, outerAllocMat_mul_self, Matrix.transpose_smul, Matrix.transpose_smul,
      outerAllocMat_transpose]
  · unfold outerAllocPseudoinv
    rw [Matrix.smul_mul, outerAllocMat_mul_self, Matrix.transpose_smul, Matrix.transpose_smul,
      outerAllocMat_transpose]

private lemma onesMat_eq_outer {k : ℕ} :
    onesMat k = outerAllocMat (fun _ : Fin k => (1 : ℝ)) := by
  ext _ _; simp [onesMat, outerAllocMat]

private lemma sqNorm_ones (k : ℕ) :
    sqNorm (fun _ : Fin k => (1 : ℝ)) = (k : ℝ) := by
  unfold sqNorm; simp

private lemma onesMat_moorePenrose {k : ℕ} (hk : 0 < k) :
    IsMoorePenroseMat (onesMat k) (onesMatPseudoinv k) := by
  have hne : (fun _ : Fin k => (1 : ℝ)) ≠ 0 := by
    intro h
    have h0 : (1 : ℝ) = 0 := congrFun h ⟨0, hk⟩
    norm_num at h0
  have hmp := outerAllocMat_moorePenrose hne
  have heq : outerAllocPseudoinv (fun _ : Fin k => (1 : ℝ)) = onesMatPseudoinv k := by
    unfold outerAllocPseudoinv onesMatPseudoinv
    rw [sqNorm_ones, onesMat_eq_outer]
  rwa [← onesMat_eq_outer, heq] at hmp

private lemma kronMat_moorePenrose {ι₁ ι₂ : Type*}
    [Fintype ι₁] [DecidableEq ι₁] [Fintype ι₂] [DecidableEq ι₂]
    {A A_pinv : Matrix ι₁ ι₁ ℝ} {B B_pinv : Matrix ι₂ ι₂ ℝ}
    (hA : IsMoorePenroseMat A A_pinv) (hB : IsMoorePenroseMat B B_pinv) :
    IsMoorePenroseMat (kronMat A B) (kronMat A_pinv B_pinv) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [kronMat_mul, kronMat_mul, hA.apa, hB.apa]
  · rw [kronMat_mul, kronMat_mul, hA.pap, hB.pap]
  · rw [kronMat_mul, kronMat_transpose, hA.sym_aa, hB.sym_aa]
  · rw [kronMat_mul, kronMat_transpose, hA.sym_pa, hB.sym_pa]

private lemma dampedAllocInv_mul {k : ℕ} (a : Fin k → ℝ) {γ : ℝ} (hγ : 0 < γ) :
    (outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) * dampedAllocInv a γ = 1 ∧
    dampedAllocInv a γ * (outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) = 1 ∧
    dampedAllocInv a γ *ᵥ a = (sqNorm a + γ)⁻¹ • a := by
  have hγ_ne : γ ≠ 0 := hγ.ne'
  have hsγ_pos : 0 < sqNorm a + γ := add_pos_of_nonneg_of_pos (sqNorm_nonneg a) hγ
  have hsγ_ne : sqNorm a + γ ≠ 0 := hsγ_pos.ne'
  have hleft : (outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) * dampedAllocInv a γ = 1 := by
    unfold dampedAllocInv
    rw [Matrix.add_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_one,
      Matrix.mul_smul, outerAllocMat_mul_self, Matrix.smul_mul, Matrix.one_mul,
      Matrix.smul_mul, Matrix.one_mul, smul_smul, smul_smul, smul_smul,
      mul_inv_cancel₀ hγ_ne, one_smul]
    ext j l
    simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
    have hcoeff : γ⁻¹ - (γ * (sqNorm a + γ))⁻¹ * sqNorm a - γ * (γ * (sqNorm a + γ))⁻¹ = 0 := by
      field_simp [hγ_ne, hsγ_ne]; ring
    have hrew : γ⁻¹ * outerAllocMat a j l -
        (γ * (sqNorm a + γ))⁻¹ * sqNorm a * outerAllocMat a j l +
        ((1 : Matrix (Fin k) (Fin k) ℝ) j l - γ * (γ * (sqNorm a + γ))⁻¹ * outerAllocMat a j l) =
      (1 : Matrix (Fin k) (Fin k) ℝ) j l +
        (γ⁻¹ - (γ * (sqNorm a + γ))⁻¹ * sqNorm a - γ * (γ * (sqNorm a + γ))⁻¹) *
          outerAllocMat a j l := by ring
    rw [hrew, hcoeff, zero_mul, add_zero]
  have hright : dampedAllocInv a γ *
      (outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) = 1 := by
    have hsym1 : (outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ))ᵀ =
        outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ) := by
      rw [Matrix.transpose_add, outerAllocMat_transpose, Matrix.transpose_smul, Matrix.transpose_one]
    have hsym2 : (dampedAllocInv a γ)ᵀ = dampedAllocInv a γ := by
      unfold dampedAllocInv
      rw [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_one,
        Matrix.transpose_smul, outerAllocMat_transpose]
    calc dampedAllocInv a γ * (outerAllocMat a + γ • 1)
        = ((outerAllocMat a + γ • 1)ᵀ * (dampedAllocInv a γ)ᵀ)ᵀ := by
          rw [Matrix.transpose_mul, Matrix.transpose_transpose, Matrix.transpose_transpose]
      _ = ((outerAllocMat a + γ • 1) * dampedAllocInv a γ)ᵀ := by rw [hsym1, hsym2]
      _ = 1 := by rw [hleft, Matrix.transpose_one]
  have hvec : dampedAllocInv a γ *ᵥ a = (sqNorm a + γ)⁻¹ • a := by
    have h1 : (outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) *ᵥ
        ((sqNorm a + γ)⁻¹ • a) = a := by
      rw [Matrix.mulVec_smul, Matrix.add_mulVec, Matrix.smul_mulVec, Matrix.one_mulVec]
      have hPa : outerAllocMat a *ᵥ a = sqNorm a • a := by
        ext j
        simp only [Matrix.mulVec, dotProduct, outerAllocMat, Pi.smul_apply, smul_eq_mul, sqNorm]
        rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun l _ => by ring
      rw [hPa, ← add_smul, smul_smul, inv_mul_cancel₀ hsγ_ne, one_smul]
    calc dampedAllocInv a γ *ᵥ a
        = dampedAllocInv a γ *ᵥ
            ((outerAllocMat a + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) *ᵥ ((sqNorm a + γ)⁻¹ • a)) := by
          rw [h1]
      _ = (dampedAllocInv a γ * (outerAllocMat a + γ • 1)) *ᵥ ((sqNorm a + γ)⁻¹ • a) := by
          rw [Matrix.mulVec_mulVec]
      _ = (sqNorm a + γ)⁻¹ • a := by rw [hright, Matrix.one_mulVec]
  exact ⟨hleft, hright, hvec⟩

private lemma twoLayerEval_lift_eq {k d_out d_h d_in : ℕ}
    {a : Fin k → ℝ} (ha : IsCCAlloc a) (σ : ℝ → ℝ)
    (V : Matrix (Fin d_out) (Fin d_h) ℝ) (W : Matrix (Fin d_h) (Fin d_in) ℝ)
    (x : Fin d_in → ℝ) :
    twoLayerEval σ (kfacLiftV a V) (kfacLiftW k W) x = twoLayerEval σ V W x := by
  ext o
  simp only [twoLayerEval, Matrix.mulVec, dotProduct, kfacLiftV, layerAct, kfacLiftW]
  rw [Fintype.sum_prod_type]
  have hact_eq : ∀ j : Fin k, ∀ r : Fin d_h,
      σ ((∑ i : Fin d_in, W r i * x i)) = (layerAct σ W x) r := fun _ _ => rfl
  calc ∑ j : Fin k, ∑ r : Fin d_h, a j * V o r * σ (∑ i : Fin d_in, W r i * x i)
      = (∑ j : Fin k, a j) * ∑ r : Fin d_h, V o r * σ (∑ i : Fin d_in, W r i * x i) := by
        rw [Finset.sum_mul]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun r _ => by ring
    _ = ∑ r : Fin d_h, V o r * σ (∑ i : Fin d_in, W r i * x i) := by
        have ha1 : ∑ j : Fin k, a j = 1 := ha
        rw [ha1, one_mul]

/-- **Proposition 1.10 (`proposition_1_10_multistage_kfac_invariance` — Multi-Stage K-FAC Invariance)**:
Consider a `k`-copy Kronecker-lifted 2-layer block `(Ṽ(a), W̃(a)) = (kfacLiftV a V, kfacLiftW k W)`
with mixing vector `a ∈ 𝒜_k` (`IsCCAlloc a`, `∑ j, a j = 1`, `τ_k(a) = cancellationTension a = ‖a‖₂²`):
- **(a) Exact Kronecker Block Factorization & Copy-Factor Pseudoinverses**:
  - Replicated activations `h^{(k)}_s(j, r) = h_s(r)`, scaled sensitivities `δ^{(k)}_s(j, r) = a_j δ_s(r)`,
    and lifted batch gradients `∇_{W̃_j} L = a_j ∇_W L`, `∇_{Ṽ_j} L = ∇_V L`.
  - Unchanged `A_in` and `G_out`, while `A_V^{(k)} = J_k ⊗ A_h` (`J_k 1_k = k 1_k`) and
    `G_W^{(k)} = (a aᵀ) ⊗ G_δ` (`(a aᵀ) a = ‖a‖₂² a`), with exact 4-axiom Moore–Penrose
    pseudoinverses `J_k⁺ = k⁻² J_k`, `(a aᵀ)⁺ = ‖a‖₂⁻⁴ (a aᵀ)`, `(A_V^{(k)})⁺ = J_k⁺ ⊗ A_h⁺`,
    and `(G_W^{(k)})⁺ = (a aᵀ)⁺ ⊗ G_δ⁺`.
- **(b) Exact K-FAC Preconditioned Step Invariance (Pseudoinverse & Stage-Covariant Damping)**:
  - Undamped block-pseudoinverse K-FAC updates `W̃_j` by `ΔW̃_j = -η (a_j / ‖a‖₂²) (G_δ⁺ ∇_W L A_in⁺)`
    and `Ṽ_j` by `ΔṼ_j = -η (1 / k) (G_out⁺ ∇_V L A_h⁺)`. At uniform `a = a^K` (`a_j = 1/k`,
    `a_j / ‖a‖₂² = 1`), `ΔW̃_j = -η (G_δ⁺ ∇_W L A_in⁺)` identically for all `j`, preserving exact
    row synchronization `W̃'_j = W̃'_l = W'` and exact 1-step functional evaluation equality
    `f_{(Ṽ', W̃')}(x) = f_{(V', W')}(x)` for all `x` and `η`.
  - Stage-covariantly damped K-FAC (`γ_G^{(k)} = ‖a‖₂² γ_G`, `γ_A^{(k)} = k γ_A`) likewise preserves
    exact row synchronization and exact 1-step functional evaluation equality at `a = a^K` for all
    `x` and `η`.
- **(c) Honest Converse (Non-Uniform Allocation & Unscaled Isotropic Euclidean Damping Escape)**:
  - Whenever `k ≥ 2` and `a_{j₁} ≠ a_{j₂}` (`a ≠ 0`, `η ≠ 0`, nonzero base update), K-FAC breaks
    copy row synchronization on step 1 (`W̃'_{j₁} ≠ W̃'_{j₂}`).
  - Whenever `k ≥ 2`, `γ > 0` is unscaled isotropic Euclidean damping, and `η ≠ 0`,
    `(a^K (a^K)ᵀ + γ I_k)⁻¹ a^K ≠ (1 + γ)⁻¹ a^K`, `(J_k + γ I_k)⁻¹ 1_k ≠ (k (1 + γ))⁻¹ 1_k`,
    and 1-step unscaled isotropically damped K-FAC on the uniform `k`-copy lift strictly breaks
    functional evaluation equality for every `σ` with `σ 1 ≠ 0` (including both `Real.tanh` and `relu`). -/
theorem proposition_1_10_multistage_kfac_invariance
    {k m d_out d_h d_in : ℕ} (hk : 0 < k) :
    -- (a) Exact forward/backward lifting, Kronecker Fisher factorization, and MP pseudoinverses
    ((∀ {a : Fin k → ℝ}, IsCCAlloc a → ∀ (σ σ' : ℝ → ℝ)
        (V : Matrix (Fin d_out) (Fin d_h) ℝ) (W : Matrix (Fin d_h) (Fin d_in) ℝ)
        (p : Fin m → ℝ) (X : Fin m → Fin d_in → ℝ) (δ_out : Fin m → Fin d_out → ℝ),
        let W_lift := kfacLiftW k W
        let V_lift := kfacLiftV a V
        let h_base := fun s => layerAct σ W (X s)
        let h_lift := fun s => layerAct σ W_lift (X s)
        let δ_base := fun s => layerSens σ' V W (X s) (δ_out s)
        let δ_lift := fun s => layerSens σ' V_lift W_lift (X s) (δ_out s)
        (∀ x, twoLayerEval σ V_lift W_lift x = twoLayerEval σ V W x) ∧
        (∀ s j r, h_lift s (j, r) = h_base s r) ∧
        (∀ s j r, δ_lift s (j, r) = a j * δ_base s r) ∧
        (∀ j r i, batchGradW p δ_lift X (j, r) i = a j * batchGradW p δ_base X r i) ∧
        (∀ o j r, batchGradV p δ_out h_lift o (j, r) = batchGradV p δ_out h_base o r) ∧
        batchCov p h_lift = kronMat (onesMat k) (batchCov p h_base) ∧
        batchCov p δ_lift = kronMat (outerAllocMat a) (batchCov p δ_base)) ∧
     onesMat k *ᵥ (fun _ : Fin k => (1 : ℝ)) = (k : ℝ) • (fun _ : Fin k => (1 : ℝ)) ∧
     IsMoorePenroseMat (onesMat k) (onesMatPseudoinv k) ∧
     (∀ {a : Fin k → ℝ}, a ≠ 0 →
        outerAllocMat a *ᵥ a = cancellationTension a • a ∧
        IsMoorePenroseMat (outerAllocMat a) (outerAllocPseudoinv a)) ∧
     (∀ {a : Fin k → ℝ} (_ha : a ≠ 0)
        {A_h A_h_pinv G_δ G_δ_pinv : Matrix (Fin d_h) (Fin d_h) ℝ},
        IsMoorePenroseMat A_h A_h_pinv → IsMoorePenroseMat G_δ G_δ_pinv →
        IsMoorePenroseMat (kronMat (onesMat k) A_h) (kronMat (onesMatPseudoinv k) A_h_pinv) ∧
        IsMoorePenroseMat (kronMat (outerAllocMat a) G_δ)
          (kronMat (outerAllocPseudoinv a) G_δ_pinv))) ∧
    -- (b1) Undamped block-pseudoinverse K-FAC step formula & exact invariance at uniform a = a^K
    (∀ {a : Fin k → ℝ} (_ha_cc : IsCCAlloc a) (_ha_ne : a ≠ 0)
      (σ : ℝ → ℝ) (V : Matrix (Fin d_out) (Fin d_h) ℝ) (W : Matrix (Fin d_h) (Fin d_in) ℝ)
      (gradV : Matrix (Fin d_out) (Fin d_h) ℝ) (gradW : Matrix (Fin d_h) (Fin d_in) ℝ)
      (G_δ_pinv A_h_pinv : Matrix (Fin d_h) (Fin d_h) ℝ)
      (A_in_pinv : Matrix (Fin d_in) (Fin d_in) ℝ)
      (G_out_pinv : Matrix (Fin d_out) (Fin d_out) ℝ) (η : ℝ),
      let gradW_lift : Matrix (Fin k × Fin d_h) (Fin d_in) ℝ := fun p i => a p.1 * gradW p.2 i
      let gradV_lift : Matrix (Fin d_out) (Fin k × Fin d_h) ℝ := fun o p => gradV o p.2
      let W'_lift := kfacStepW (kfacLiftW k W)
        (kronMat (outerAllocPseudoinv a) G_δ_pinv) gradW_lift A_in_pinv η
      let V'_lift := kfacStepV (kfacLiftV a V)
        G_out_pinv gradV_lift (kronMat (onesMatPseudoinv k) A_h_pinv) η
      let W'_base := kfacStepW W G_δ_pinv gradW A_in_pinv η
      let V'_base := kfacStepV V G_out_pinv gradV A_h_pinv η
      (∀ j r i, W'_lift (j, r) i - W r i =
          -(η * (a j / cancellationTension a)) * ((G_δ_pinv * gradW * A_in_pinv) r i)) ∧
      (∀ o j r, V'_lift o (j, r) - a j * V o r =
          -(η / (k : ℝ)) * ((G_out_pinv * gradV * A_h_pinv) o r)) ∧
      (a = kroneckerAlloc k →
        (∀ j l r i, W'_lift (j, r) i = W'_lift (l, r) i ∧ W'_lift (j, r) i = W'_base r i) ∧
        V'_lift = kfacLiftV (kroneckerAlloc k) V'_base ∧
        ∀ x, twoLayerEval σ V'_lift W'_lift x = twoLayerEval σ V'_base W'_base x)) ∧
    -- (b2) Stage-covariant damped K-FAC (γ_G^(k) = ‖a‖₂² γ_G, γ_A^(k) = k γ_A) exact step invariance
    (∀ (σ : ℝ → ℝ) (V : Matrix (Fin d_out) (Fin d_h) ℝ) (W : Matrix (Fin d_h) (Fin d_in) ℝ)
      (gradV : Matrix (Fin d_out) (Fin d_h) ℝ) (gradW : Matrix (Fin d_h) (Fin d_in) ℝ)
      (G_δ A_h G_δ_inv A_h_inv : Matrix (Fin d_h) (Fin d_h) ℝ)
      (A_in_inv : Matrix (Fin d_in) (Fin d_in) ℝ)
      (G_out_inv : Matrix (Fin d_out) (Fin d_out) ℝ)
      (G_W_lift_inv A_V_lift_inv : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)
      {γ_G γ_A : ℝ} (_hγG : 0 < γ_G) (_hγA : 0 < γ_A) (η : ℝ),
      let aK := kroneckerAlloc k
      (G_δ + γ_G • (1 : Matrix (Fin d_h) (Fin d_h) ℝ)) * G_δ_inv = 1 →
      A_h_inv * (A_h + γ_A • (1 : Matrix (Fin d_h) (Fin d_h) ℝ)) = 1 →
      G_W_lift_inv * (kronMat (outerAllocMat aK) G_δ +
        (cancellationTension aK * γ_G) • (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)) = 1 →
      (kronMat (onesMat k) A_h +
        ((k : ℝ) * γ_A) • (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)) * A_V_lift_inv = 1 →
      let gradW_lift : Matrix (Fin k × Fin d_h) (Fin d_in) ℝ := fun p i => aK p.1 * gradW p.2 i
      let gradV_lift : Matrix (Fin d_out) (Fin k × Fin d_h) ℝ := fun o p => gradV o p.2
      let W'_lift := kfacStepW (kfacLiftW k W) G_W_lift_inv gradW_lift A_in_inv η
      let V'_lift := kfacStepV (kfacLiftV aK V) G_out_inv gradV_lift A_V_lift_inv η
      let W'_base := kfacStepW W G_δ_inv gradW A_in_inv η
      let V'_base := kfacStepV V G_out_inv gradV A_h_inv η
      (∀ j l r i, W'_lift (j, r) i = W'_lift (l, r) i ∧ W'_lift (j, r) i = W'_base r i) ∧
      V'_lift = kfacLiftV aK V'_base ∧
      ∀ x, twoLayerEval σ V'_lift W'_lift x = twoLayerEval σ V'_base W'_base x) ∧
    -- (c) Honest Converses: non-uniform allocation escape & unscaled isotropic damping escape
    ((∀ {a : Fin k → ℝ} (_ha : a ≠ 0) {j₁ j₂ : Fin k} (_hne : a j₁ ≠ a j₂)
        (W : Matrix (Fin d_h) (Fin d_in) ℝ)
        (gradW : Matrix (Fin d_h) (Fin d_in) ℝ)
        (G_δ_pinv : Matrix (Fin d_h) (Fin d_h) ℝ)
        (A_in_pinv : Matrix (Fin d_in) (Fin d_in) ℝ) {η : ℝ} (_hη : η ≠ 0),
        G_δ_pinv * gradW * A_in_pinv ≠ 0 →
        let gradW_lift : Matrix (Fin k × Fin d_h) (Fin d_in) ℝ := fun p i => a p.1 * gradW p.2 i
        let W'_lift := kfacStepW (kfacLiftW k W)
          (kronMat (outerAllocPseudoinv a) G_δ_pinv) gradW_lift A_in_pinv η
        (fun r i => W'_lift (j₁, r) i) ≠ (fun r i => W'_lift (j₂, r) i)) ∧
     (2 ≤ k → ∀ {γ : ℝ} (_hγ : 0 < γ),
        (outerAllocMat (kroneckerAlloc k) + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) *
          dampedAllocInv (kroneckerAlloc k) γ = 1 ∧
        (onesMat k + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) * dampedOnesInv k γ = 1 ∧
        dampedAllocInv (kroneckerAlloc k) γ *ᵥ kroneckerAlloc k ≠
          (1 + γ)⁻¹ • kroneckerAlloc k ∧
        dampedOnesInv k γ *ᵥ (fun _ : Fin k => (1 : ℝ)) ≠
          ((k : ℝ) * (1 + γ))⁻¹ • (fun _ : Fin k => (1 : ℝ)) ∧
        Real.tanh 1 ≠ 0 ∧ relu 1 ≠ 0 ∧
        ∀ (σ : ℝ → ℝ), σ 1 ≠ 0 → ∀ {η : ℝ}, η ≠ 0 →
          let W1 : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => 1
          let V0 : Matrix (Fin 1) (Fin 1) ℝ := 0
          let x1 : Fin 1 → ℝ := fun _ => 1
          let δ1 : Fin 1 → ℝ := fun _ => 1
          let h1 := layerAct σ W1 x1
          let h1_lift := layerAct σ (kfacLiftW k W1) x1
          let gradV_b := batchGradV (fun _ : Fin 1 => (1 : ℝ)) (fun _ => δ1) (fun _ => h1)
          let gradV_l := batchGradV (fun _ : Fin 1 => (1 : ℝ)) (fun _ => δ1) (fun _ => h1_lift)
          let G_out_inv : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => (1 + γ)⁻¹
          let A_b_inv : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => ((σ 1) ^ 2 + γ)⁻¹
          let A_l_iso_inv : Matrix (Fin k × Fin 1) (Fin k × Fin 1) ℝ :=
            kronMat (γ⁻¹ • (1 : Matrix (Fin k) (Fin k) ℝ) -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) • onesMat k)
              (1 : Matrix (Fin 1) (Fin 1) ℝ)
          (batchCov (fun _ : Fin 1 => (1 : ℝ)) (fun _ => h1_lift) +
            γ • (1 : Matrix (Fin k × Fin 1) (Fin k × Fin 1) ℝ)) * A_l_iso_inv = 1 ∧
          twoLayerEval σ (kfacStepV (kfacLiftV (kroneckerAlloc k) V0)
              G_out_inv gradV_l A_l_iso_inv η) (kfacLiftW k W1) x1 ≠
            twoLayerEval σ (kfacStepV V0 G_out_inv gradV_b A_b_inv η) W1 x1)) := by
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hk_ne : (k : ℝ) ≠ 0 := hk_pos.ne'
  have hK_alloc : IsCCAlloc (kroneckerAlloc k) := by
    unfold IsCCAlloc kroneckerAlloc
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hk_ne]
  have hτK : cancellationTension (kroneckerAlloc k) = (1 : ℝ) / (k : ℝ) := by
    rw [cc_pythagorean hk hK_alloc]
    have h0 : allocDev (kroneckerAlloc k) = 0 := by ext j; simp [allocDev, kroneckerAlloc]
    rw [h0, sqNorm_zero, add_zero]
  refine ⟨⟨?_, ?_, onesMat_moorePenrose hk, ?_, ?_⟩, ?_, ?_, ⟨?_, ?_⟩⟩
  · -- (a1) Forward, activation, sensitivity, gradient, and Kronecker Fisher block identities
    intro a ha σ σ' V W p X δ_out W_lift V_lift h_base h_lift δ_base δ_lift
    have hh : ∀ s j r, h_lift s (j, r) = h_base s r := fun _ _ _ => rfl
    have hδ : ∀ s j r, δ_lift s (j, r) = a j * δ_base s r := by
      intro s j r
      dsimp only [δ_lift, δ_base, layerSens, W_lift, V_lift, kfacLiftW, kfacLiftV,
        Matrix.mulVec, dotProduct, Matrix.transpose_apply]
      have hpull : ∑ o : Fin d_out, a j * V o r * δ_out s o =
          a j * ∑ o : Fin d_out, V o r * δ_out s o := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun o _ => by ring
      rw [hpull]; ring
    refine ⟨fun x => twoLayerEval_lift_eq ha σ V W x, hh, hδ, ?_, ?_, ?_, ?_⟩
    · intro j r i
      simp only [batchGradW, hδ]
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun s _ => by ring
    · intro o j r
      simp only [batchGradV, hh]
    · ext ⟨j₁, r₁⟩ ⟨j₂, r₂⟩
      simp [batchCov, kronMat, onesMat, hh]
    · ext ⟨j₁, r₁⟩ ⟨j₂, r₂⟩
      simp only [batchCov, kronMat, outerAllocMat, hδ]
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun s _ => by ring
  · -- (a2) J_k * 1_k = k * 1_k
    ext j
    simp [Matrix.mulVec, dotProduct, onesMat]
  · -- (a3) (a aᵀ) a = τ_k(a) a & Moore–Penrose of a aᵀ
    intro a ha
    refine ⟨?_, outerAllocMat_moorePenrose ha⟩
    ext j
    simp only [Matrix.mulVec, dotProduct, outerAllocMat, Pi.smul_apply, smul_eq_mul,
      cancellationTension, sqNorm]
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun l _ => by ring
  · -- (a4) Kronecker block Moore–Penrose pseudoinverses
    intro a ha A_h A_h_pinv G_δ G_δ_pinv hAh hGδ
    exact ⟨kronMat_moorePenrose (onesMat_moorePenrose hk) hAh,
      kronMat_moorePenrose (outerAllocMat_moorePenrose ha) hGδ⟩
  · -- (b1) Undamped block-pseudoinverse K-FAC step & invariance at a = a^K
    intro a ha_cc ha_ne σ V W gradV gradW G_δ_pinv A_h_pinv A_in_pinv G_out_pinv η
      gradW_lift gradV_lift W'_lift V'_lift W'_base V'_base
    have hs_pos : 0 < sqNorm a := (sqNorm_pos_iff a).mpr ha_ne
    have hs_ne : sqNorm a ≠ 0 := hs_pos.ne'
    have hGW_prod : ∀ j r i,
        ((kronMat (outerAllocPseudoinv a) G_δ_pinv * gradW_lift * A_in_pinv) (j, r) i) =
          (a j / cancellationTension a) * ((G_δ_pinv * gradW * A_in_pinv) r i) := by
      intro j r i
      let gP : Fin d_h → Fin d_h → ℝ := G_δ_pinv
      let gW : Fin d_h → Fin d_in → ℝ := gradW
      let aP : Fin d_in → Fin d_in → ℝ := A_in_pinv
      have h1 : ∀ j' r' m',
          (kronMat (outerAllocPseudoinv a) G_δ_pinv * gradW_lift) (j', r') m' =
            (a j' / cancellationTension a) * ((G_δ_pinv * gradW) r' m') := by
        intro j' r' m'
        change (∑ p : Fin k × Fin d_h,
            ((sqNorm a ^ 2)⁻¹ * (a j' * a p.1) * gP r' p.2) * (a p.1 * gW p.2 m')) =
          (a j' / sqNorm a) * ∑ q : Fin d_h, gP r' q * gW q m'
        rw [Fintype.sum_prod_type]
        calc ∑ l : Fin k, ∑ q : Fin d_h,
                ((sqNorm a ^ 2)⁻¹ * (a j' * a l) * gP r' q) * (a l * gW q m')
            = (∑ l : Fin k, ((sqNorm a ^ 2)⁻¹ * a j' * (a l) ^ 2)) *
                ∑ q : Fin d_h, gP r' q * gW q m' := by
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun l _ => ?_
              rw [Finset.mul_sum]
              exact Finset.sum_congr rfl fun q _ => by ring
          _ = ((sqNorm a ^ 2)⁻¹ * a j' * ∑ l : Fin k, (a l) ^ 2) *
                ∑ q : Fin d_h, gP r' q * gW q m' := by
              rw [← Finset.mul_sum]
          _ = (a j' / sqNorm a) * ∑ q : Fin d_h, gP r' q * gW q m' := by
              change ((sqNorm a ^ 2)⁻¹ * a j' * sqNorm a) * _ = _
              congr 1; field_simp [hs_ne]
      let m1 : Fin k × Fin d_h → Fin d_in → ℝ :=
        kronMat (outerAllocPseudoinv a) G_δ_pinv * gradW_lift
      let m2 : Fin d_h → Fin d_in → ℝ := G_δ_pinv * gradW
      change (∑ m' : Fin d_in, m1 (j, r) m' * aP m' i) =
        (a j / cancellationTension a) * ∑ m' : Fin d_in, m2 r m' * aP m' i
      calc ∑ m' : Fin d_in, m1 (j, r) m' * aP m' i
          = ∑ m' : Fin d_in,
              (a j / cancellationTension a) * m2 r m' * aP m' i :=
            Finset.sum_congr rfl fun m' _ => by
              have hm' : m1 (j, r) m' = (a j / cancellationTension a) * m2 r m' := h1 j r m'
              rw [hm']
        _ = (a j / cancellationTension a) *
              ∑ m' : Fin d_in, m2 r m' * aP m' i := by
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun m' _ => by ring
    have hAV_prod : ∀ o j r,
        ((G_out_pinv * gradV_lift * kronMat (onesMatPseudoinv k) A_h_pinv) o (j, r)) =
          (1 / (k : ℝ)) * ((G_out_pinv * gradV * A_h_pinv) o r) := by
      intro o j r
      let N1 := G_out_pinv * gradV_lift
      let N2 := G_out_pinv * gradV
      have h1 : ∀ l q, N1 o (l, q) = N2 o q := fun _ _ => rfl
      change (∑ p : Fin k × Fin d_h, N1 o p * ((((k : ℝ) ^ 2)⁻¹ * 1) * A_h_pinv p.2 r)) =
        (1 / (k : ℝ)) * ∑ q : Fin d_h, N2 o q * A_h_pinv q r
      rw [Fintype.sum_prod_type]
      calc ∑ l : Fin k, ∑ q : Fin d_h,
              N1 o (l, q) * ((((k : ℝ) ^ 2)⁻¹ * 1) * A_h_pinv q r)
          = ∑ _l : Fin k, (((k : ℝ) ^ 2)⁻¹ * ∑ q : Fin d_h, N2 o q * A_h_pinv q r) := by
            refine Finset.sum_congr rfl fun l _ => ?_
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun q _ => by rw [h1 l q]; ring
        _ = (1 / (k : ℝ)) * ∑ q : Fin d_h, N2 o q * A_h_pinv q r := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            field_simp [hk_ne]
    refine ⟨?_, ?_, ?_⟩
    · intro j r i
      change (W r i - η * ((kronMat (outerAllocPseudoinv a) G_δ_pinv * gradW_lift * A_in_pinv) (j, r) i)) -
          W r i = _
      rw [hGW_prod j r i]; ring
    · intro o j r
      change (a j * V o r - η * ((G_out_pinv * gradV_lift * kronMat (onesMatPseudoinv k) A_h_pinv) o (j, r))) -
          a j * V o r = _
      rw [hAV_prod o j r]; ring
    · intro haK
      subst haK
      have hratio : ∀ j : Fin k, kroneckerAlloc k j / cancellationTension (kroneckerAlloc k) = 1 := by
        intro j; rw [hτK]; unfold kroneckerAlloc; exact div_self (div_ne_zero one_ne_zero hk_ne)
      have hW_eq : W'_lift = kfacLiftW k W'_base := by
        ext ⟨j, r⟩ i
        change W r i - η * ((kronMat (outerAllocPseudoinv (kroneckerAlloc k)) G_δ_pinv * gradW_lift * A_in_pinv) (j, r) i) =
          W r i - η * ((G_δ_pinv * gradW * A_in_pinv) r i)
        rw [hGW_prod j r i, hratio j, one_mul]
      have hV_eq : V'_lift = kfacLiftV (kroneckerAlloc k) V'_base := by
        ext o ⟨j, r⟩
        change kroneckerAlloc k j * V o r -
            η * ((G_out_pinv * gradV_lift * kronMat (onesMatPseudoinv k) A_h_pinv) o (j, r)) =
          kroneckerAlloc k j * (V o r - η * ((G_out_pinv * gradV * A_h_pinv) o r))
        rw [hAV_prod o j r]; unfold kroneckerAlloc; ring
      refine ⟨?_, hV_eq, ?_⟩
      · intro j l r i
        rw [hW_eq]; exact ⟨rfl, rfl⟩
      · intro x
        rw [hW_eq, hV_eq]
        exact twoLayerEval_lift_eq hK_alloc σ V'_base W'_base x
  · -- (b2) Stage-covariant damped K-FAC exact step invariance
    intro σ V W gradV gradW G_δ A_h G_δ_inv A_h_inv A_in_inv G_out_inv
      G_W_lift_inv A_V_lift_inv γ_G γ_A _ _ η aK hGδ_inv hAh_inv hGW_inv hAV_inv
      gradW_lift gradV_lift W'_lift V'_lift W'_base V'_base
    have hGW_solve : G_W_lift_inv * gradW_lift = kfacLiftW k (G_δ_inv * gradW) := by
      have hfwd : (kronMat (outerAllocMat aK) G_δ +
            (cancellationTension aK * γ_G) • (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)) *
          kfacLiftW k (G_δ_inv * gradW) = gradW_lift := by
        ext ⟨j, r⟩ i
        let U_G := G_δ_inv * gradW
        change (∑ p : Fin k × Fin d_h,
            (aK j * aK p.1 * G_δ r p.2 +
              cancellationTension aK * γ_G *
                (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (j, r) p) *
              U_G p.2 i) = aK j * gradW r i
        rw [Fintype.sum_prod_type]
        have h1 : ∑ l : Fin k, ∑ q : Fin d_h,
            (aK j * aK l * G_δ r q +
              cancellationTension aK * γ_G *
                (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (j, r) (l, q)) *
              U_G q i =
            (∑ l : Fin k, aK j * aK l) * (∑ q : Fin d_h, G_δ r q * U_G q i) +
              cancellationTension aK * γ_G * U_G r i := by
          have hsplit : ∀ l : Fin k, ∀ q : Fin d_h,
              (aK j * aK l * G_δ r q +
                cancellationTension aK * γ_G *
                  (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (j, r) (l, q)) *
                U_G q i =
              (aK j * aK l) * (G_δ r q * U_G q i) +
                (if j = l ∧ r = q then cancellationTension aK * γ_G * U_G r i else 0) := by
            intro l q
            by_cases hl : j = l <;> by_cases hq : r = q
            · subst hl; subst hq; simp; ring
            · simp [Prod.ext_iff, hl, hq]; ring
            · simp [Prod.ext_iff, hl, hq]; ring
            · simp [Prod.ext_iff, hl, hq]; ring
          simp_rw [hsplit, Finset.sum_add_distrib]
          congr 1
          · rw [Finset.sum_mul]
            exact Finset.sum_congr rfl fun l _ => (Finset.mul_sum _ _ _).symm
          · rw [Finset.sum_eq_single j]
            · rw [Finset.sum_eq_single r]
              · simp
              · intro q _ hqr; simp [Ne.symm hqr]
              · intro hr; exact absurd (Finset.mem_univ r) hr
            · intro l _ hlj
              exact Finset.sum_eq_zero fun q _ => by simp [Ne.symm hlj]
            · intro hj; exact absurd (Finset.mem_univ j) hj
        rw [h1]
        have hsum_aK : ∑ l : Fin k, aK j * aK l = aK j := by
          rw [← Finset.mul_sum]; change aK j * ∑ l, kroneckerAlloc k l = _
          have ha1 : ∑ l : Fin k, kroneckerAlloc k l = 1 := hK_alloc
          rw [ha1, mul_one]
        have hτ_aK : cancellationTension aK = aK j := by
          change cancellationTension (kroneckerAlloc k) = kroneckerAlloc k j
          rw [hτK]; rfl
        rw [hsum_aK, hτ_aK]
        have hbase_row : (∑ q : Fin d_h, G_δ r q * (G_δ_inv * gradW) q i) +
            γ_G * (G_δ_inv * gradW) r i = gradW r i := by
          have hmul : ((G_δ + γ_G • (1 : Matrix (Fin d_h) (Fin d_h) ℝ)) * (G_δ_inv * gradW)) r i =
              gradW r i := by
            rw [← Matrix.mul_assoc, hGδ_inv, Matrix.one_mul]
          rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul] at hmul
          simpa [Matrix.add_apply, Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul] using hmul
        calc aK j * ∑ q : Fin d_h, G_δ r q * (G_δ_inv * gradW) q i +
              aK j * γ_G * (G_δ_inv * gradW) r i
            = aK j * ((∑ q : Fin d_h, G_δ r q * (G_δ_inv * gradW) q i) +
                γ_G * (G_δ_inv * gradW) r i) := by ring
          _ = aK j * gradW r i := by rw [hbase_row]
      calc G_W_lift_inv * gradW_lift
          = G_W_lift_inv * ((kronMat (outerAllocMat aK) G_δ +
              (cancellationTension aK * γ_G) • 1) * kfacLiftW k (G_δ_inv * gradW)) := by
            rw [hfwd]
        _ = (G_W_lift_inv * (kronMat (outerAllocMat aK) G_δ +
              (cancellationTension aK * γ_G) • 1)) * kfacLiftW k (G_δ_inv * gradW) := by
            rw [Matrix.mul_assoc]
        _ = kfacLiftW k (G_δ_inv * gradW) := by rw [hGW_inv, Matrix.one_mul]
    have hAV_solve : gradV_lift * A_V_lift_inv = kfacLiftV aK (gradV * A_h_inv) := by
      have hfwd : kfacLiftV aK (gradV * A_h_inv) *
          (kronMat (onesMat k) A_h +
            ((k : ℝ) * γ_A) • (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)) =
          gradV_lift := by
        ext o ⟨j, r⟩
        let U_A := gradV * A_h_inv
        change (∑ p : Fin k × Fin d_h,
            (aK p.1 * U_A o p.2) *
              (1 * A_h p.2 r + (k : ℝ) * γ_A *
                (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) p (j, r))) = gradV o r
        rw [Fintype.sum_prod_type]
        have h1 : ∑ l : Fin k, ∑ q : Fin d_h,
            (aK l * U_A o q) *
              (1 * A_h q r + (k : ℝ) * γ_A *
                (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (l, q) (j, r)) =
            (∑ l : Fin k, aK l) * (∑ q : Fin d_h, U_A o q * A_h q r) +
              aK j * (k : ℝ) * γ_A * U_A o r := by
          have hsplit : ∀ l : Fin k, ∀ q : Fin d_h,
              (aK l * U_A o q) *
                (1 * A_h q r + (k : ℝ) * γ_A *
                  (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (l, q) (j, r)) =
              aK l * (U_A o q * A_h q r) +
                (if l = j ∧ q = r then aK j * (k : ℝ) * γ_A * U_A o r else 0) := by
            intro l q
            by_cases hl : l = j <;> by_cases hq : q = r
            · subst hl; subst hq; simp; ring
            · simp [Prod.ext_iff, hl, hq]; ring
            · simp [Prod.ext_iff, hl, hq]; ring
            · simp [Prod.ext_iff, hl, hq]; ring
          simp_rw [hsplit, Finset.sum_add_distrib]
          congr 1
          · rw [Finset.sum_mul]
            exact Finset.sum_congr rfl fun l _ => (Finset.mul_sum _ _ _).symm
          · rw [Finset.sum_eq_single j]
            · rw [Finset.sum_eq_single r]
              · simp
              · intro q _ hqr; simp [hqr]
              · intro hr; exact absurd (Finset.mem_univ r) hr
            · intro l _ hlj
              exact Finset.sum_eq_zero fun q _ => by simp [hlj]
            · intro hj; exact absurd (Finset.mem_univ j) hj
        rw [h1]
        have ha1 : ∑ l : Fin k, aK l = 1 := hK_alloc
        have haK_k : aK j * (k : ℝ) = 1 := by
          change ((1 : ℝ) / (k : ℝ)) * (k : ℝ) = 1; exact div_mul_cancel₀ 1 hk_ne
        rw [ha1, one_mul, haK_k, one_mul]
        have hbase_col : (∑ q : Fin d_h, (gradV * A_h_inv) o q * A_h q r) +
            γ_A * (gradV * A_h_inv) o r = gradV o r := by
          have hmul : ((gradV * A_h_inv) * (A_h + γ_A • (1 : Matrix (Fin d_h) (Fin d_h) ℝ))) o r =
              gradV o r := by
            rw [Matrix.mul_assoc, hAh_inv, Matrix.mul_one]
          rw [Matrix.mul_add, Matrix.mul_smul, Matrix.mul_one] at hmul
          simpa [Matrix.add_apply, Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul] using hmul
        exact hbase_col
      calc gradV_lift * A_V_lift_inv
          = (kfacLiftV aK (gradV * A_h_inv) *
              (kronMat (onesMat k) A_h + ((k : ℝ) * γ_A) • 1)) * A_V_lift_inv := by
            rw [hfwd]
        _ = kfacLiftV aK (gradV * A_h_inv) *
              ((kronMat (onesMat k) A_h + ((k : ℝ) * γ_A) • 1) * A_V_lift_inv) := by
            rw [Matrix.mul_assoc]
        _ = kfacLiftV aK (gradV * A_h_inv) := by rw [hAV_inv, Matrix.mul_one]
    have hW_eq : W'_lift = kfacLiftW k W'_base := by
      ext ⟨j, r⟩ i
      dsimp only [W'_lift, W'_base, kfacStepW]
      rw [hGW_solve]
      simp [kfacLiftW, Matrix.mul_apply]
    have hV_eq : V'_lift = kfacLiftV aK V'_base := by
      ext o ⟨j, r⟩
      dsimp only [V'_lift, V'_base, kfacStepV]
      have hassoc1 : G_out_inv * gradV_lift * A_V_lift_inv =
          G_out_inv * (gradV_lift * A_V_lift_inv) := Matrix.mul_assoc _ _ _
      have hassoc2 : G_out_inv * gradV * A_h_inv =
          G_out_inv * (gradV * A_h_inv) := Matrix.mul_assoc _ _ _
      rw [hassoc1, hAV_solve, hassoc2]
      let U_A := gradV * A_h_inv
      change aK j * V o r - η * (∑ o' : Fin d_out, G_out_inv o o' * (aK j * U_A o' r)) =
        aK j * (V o r - η * (∑ o' : Fin d_out, G_out_inv o o' * U_A o' r))
      have hpull : ∑ o' : Fin d_out, G_out_inv o o' * (aK j * U_A o' r) =
          aK j * ∑ o' : Fin d_out, G_out_inv o o' * U_A o' r := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun o' _ => by ring
      rw [hpull]; ring
    refine ⟨?_, hV_eq, ?_⟩
    · intro j l r i; rw [hW_eq]; exact ⟨rfl, rfl⟩
    · intro x; rw [hW_eq, hV_eq]; exact twoLayerEval_lift_eq hK_alloc σ V'_base W'_base x
  · -- (c1) Honest converse 1: non-uniform a breaks copy row synchronization on step 1
    intro a ha j₁ j₂ hne W gradW G_δ_pinv A_in_pinv η hη hU_ne gradW_lift W'_lift heq
    have hs_pos : 0 < sqNorm a := (sqNorm_pos_iff a).mpr ha
    have hs_ne : sqNorm a ≠ 0 := hs_pos.ne'
    apply hU_ne
    ext r i
    have hrow : W'_lift (j₁, r) i = W'_lift (j₂, r) i := congrFun (congrFun heq r) i
    let gP : Fin d_h → Fin d_h → ℝ := G_δ_pinv
    let gW : Fin d_h → Fin d_in → ℝ := gradW
    let aP : Fin d_in → Fin d_in → ℝ := A_in_pinv
    have hstep : ∀ j : Fin k,
        W'_lift (j, r) i = W r i -
          (η * (a j / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i) := by
      intro j
      change W r i - η * (∑ m' : Fin d_in,
          (∑ p : Fin k × Fin d_h,
            ((sqNorm a ^ 2)⁻¹ * (a j * a p.1) * gP r p.2) * (a p.1 * gW p.2 m')) *
          aP m' i) =
        W r i - (η * (a j / sqNorm a)) *
          (∑ m' : Fin d_in, (∑ q : Fin d_h, gP r q * gW q m') * aP m' i)
      congr 1
      calc η * ∑ m' : Fin d_in,
              (∑ p : Fin k × Fin d_h,
                ((sqNorm a ^ 2)⁻¹ * (a j * a p.1) * gP r p.2) * (a p.1 * gW p.2 m')) *
              aP m' i
          = η * ∑ m' : Fin d_in,
              ((a j / sqNorm a) * ∑ q : Fin d_h, gP r q * gW q m') * aP m' i := by
            congr 1; refine Finset.sum_congr rfl fun m' _ => ?_
            congr 1
            rw [Fintype.sum_prod_type]
            calc ∑ l : Fin k, ∑ q : Fin d_h,
                    ((sqNorm a ^ 2)⁻¹ * (a j * a l) * gP r q) * (a l * gW q m')
                = (∑ l : Fin k, ((sqNorm a ^ 2)⁻¹ * a j * (a l) ^ 2)) *
                    ∑ q : Fin d_h, gP r q * gW q m' := by
                  rw [Finset.sum_mul]
                  refine Finset.sum_congr rfl fun l _ => ?_
                  rw [Finset.mul_sum]
                  exact Finset.sum_congr rfl fun q _ => by ring
              _ = ((sqNorm a ^ 2)⁻¹ * a j * sqNorm a) *
                    ∑ q : Fin d_h, gP r q * gW q m' := by
                  unfold sqNorm
                  rw [← Finset.mul_sum]
              _ = (a j / sqNorm a) * ∑ q : Fin d_h, gP r q * gW q m' := by
                  congr 1; field_simp [hs_ne]
        _ = (η * (a j / sqNorm a)) * ∑ m' : Fin d_in,
              (∑ q : Fin d_h, gP r q * gW q m') * aP m' i := by
            rw [Finset.mul_sum, Finset.mul_sum]
            exact Finset.sum_congr rfl fun m' _ => by ring
    rw [hstep j₁, hstep j₂] at hrow
    have hcoeff_ne : η * ((a j₁ - a j₂) / sqNorm a) ≠ 0 :=
      mul_ne_zero hη (div_ne_zero (sub_ne_zero.mpr hne) hs_ne)
    have hprod0 : (η * ((a j₁ - a j₂) / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i) = 0 := by
      have hring : (η * ((a j₁ - a j₂) / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i) =
          (W r i - (η * (a j₂ / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i)) -
          (W r i - (η * (a j₁ / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i)) := by ring
      rw [hring, hrow, sub_self]
    exact (mul_eq_zero.mp hprod0).resolve_left hcoeff_ne
  · -- (c2) Honest converse 2: unscaled isotropic Euclidean damping escape (k ≥ 2, γ > 0)
    intro hk2 γ hγ
    have hk_gt1 : (1 : ℝ) < (k : ℝ) := by exact_mod_cast (show 1 < k by omega)
    have hd1 := dampedAllocInv_mul (kroneckerAlloc k) hγ
    have hd2 := dampedAllocInv_mul (fun _ : Fin k => (1 : ℝ)) hγ
    have htanh1 : Real.tanh 1 ≠ 0 := by
      rw [Real.tanh_eq_sinh_div_cosh]
      have hs : 0 < Real.sinh 1 := by
        rw [Real.sinh_eq]
        have : Real.exp (-1) < Real.exp 1 := Real.exp_lt_exp.mpr (by norm_num)
        linarith
      exact (div_pos hs (Real.cosh_pos 1)).ne'
    have hrelu1 : relu 1 ≠ 0 := by simp [relu]
    refine ⟨hd1.1, ?_, ?_, ?_, htanh1, hrelu1, ?_⟩
    · simpa only [dampedOnesInv, onesMat_eq_outer] using hd2.1
    · intro heq
      rw [hd1.2.2] at heq
      have h0 := congrFun heq ⟨0, hk⟩
      simp only [Pi.smul_apply, smul_eq_mul, kroneckerAlloc] at h0
      have hsK : sqNorm (kroneckerAlloc k) = (1 : ℝ) / (k : ℝ) := hτK
      rw [hsK] at h0
      have h1k_ne : (1 : ℝ) / (k : ℝ) ≠ 0 := div_ne_zero one_ne_zero hk_ne
      have hinv_eq : ((1 : ℝ) / (k : ℝ) + γ)⁻¹ = (1 + γ)⁻¹ := mul_right_cancel₀ h1k_ne h0
      have hdenom_eq : (1 : ℝ) / (k : ℝ) + γ = 1 + γ := inv_injective hinv_eq
      have h1k_eq1 : (1 : ℝ) / (k : ℝ) = 1 := by linarith
      have hk_eq1 : (k : ℝ) = 1 := by field_simp [hk_ne] at h1k_eq1; linarith
      linarith
    · intro heq
      change dampedAllocInv (fun _ : Fin k => (1 : ℝ)) γ *ᵥ (fun _ : Fin k => (1 : ℝ)) = _ at heq
      rw [hd2.2.2, sqNorm_ones] at heq
      have h0 := congrFun heq ⟨0, hk⟩
      simp only [Pi.smul_apply, smul_eq_mul, mul_one] at h0
      have hdenom_eq : (k : ℝ) + γ = (k : ℝ) * (1 + γ) := inv_injective h0
      have hmul0 : ((k : ℝ) - 1) * γ = 0 := by linarith
      have : (k : ℝ) - 1 = 0 := (mul_eq_zero.mp hmul0).resolve_right hγ.ne'
      linarith
    · intro σ hσ1 η hη W1 V0 x1 δ1 h1 h1_lift gradV_b gradV_l G_out_inv A_b_inv A_l_iso_inv
      have hσ_sq_pos : 0 < (σ 1) ^ 2 := sq_pos_of_ne_zero hσ1
      have hγ_ne : γ ≠ 0 := hγ.ne'
      have hden1_pos : 0 < (σ 1) ^ 2 + γ := add_pos hσ_sq_pos hγ
      have hdenk_pos : 0 < (k : ℝ) * (σ 1) ^ 2 + γ :=
        add_pos (mul_pos hk_pos hσ_sq_pos) hγ
      have hG_pos : 0 < 1 + γ := by linarith
      have hh1_val : ∀ r : Fin 1, h1 r = σ 1 := by
        intro r; fin_cases r; simp [h1, layerAct, W1, x1, Matrix.mulVec, dotProduct]
      have hh1_lift_val : ∀ p : Fin k × Fin 1, h1_lift p = σ 1 := by
        intro ⟨j, r⟩; fin_cases r; simp [h1_lift, layerAct, kfacLiftW, W1, x1, Matrix.mulVec, dotProduct]
      have hcov_eq : batchCov (fun _ : Fin 1 => (1 : ℝ)) (fun _ => h1_lift) +
            γ • (1 : Matrix (Fin k × Fin 1) (Fin k × Fin 1) ℝ) =
          kronMat ((σ 1) ^ 2 • onesMat k + γ • (1 : Matrix (Fin k) (Fin k) ℝ))
            (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
        ext ⟨j₁, r₁⟩ ⟨j₂, r₂⟩
        fin_cases r₁; fin_cases r₂
        simp only [Matrix.add_apply, batchCov, Fin.sum_univ_one, one_mul, hh1_lift_val,
          Matrix.smul_apply, smul_eq_mul, kronMat, onesMat, mul_one]
        by_cases hj : j₁ = j₂
        · subst hj; simp [sq]
        · simp [Prod.ext_iff, hj, sq]
      have hinv_ok : (batchCov (fun _ : Fin 1 => (1 : ℝ)) (fun _ => h1_lift) +
            γ • (1 : Matrix (Fin k × Fin 1) (Fin k × Fin 1) ℝ)) * A_l_iso_inv = 1 := by
        dsimp only [A_l_iso_inv]
        rw [hcov_eq, kronMat_mul, Matrix.mul_one]
        have hJ2 : onesMat k * onesMat k = (k : ℝ) • onesMat k := by
          rw [onesMat_eq_outer, outerAllocMat_mul_self, sqNorm_ones]
        have hk_inv : ((σ 1) ^ 2 • onesMat k + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) *
            (γ⁻¹ • (1 : Matrix (Fin k) (Fin k) ℝ) -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) • onesMat k) = 1 := by
          rw [Matrix.add_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_one,
            Matrix.mul_smul, Matrix.smul_mul, hJ2, Matrix.smul_mul, Matrix.one_mul,
            Matrix.smul_mul, Matrix.one_mul, smul_smul, smul_smul, smul_smul, smul_smul,
            mul_inv_cancel₀ hγ_ne, one_smul]
          ext j₁ j₂
          let oM : Fin k → Fin k → ℝ := onesMat k
          let iM : Fin k → Fin k → ℝ := (1 : Matrix (Fin k) (Fin k) ℝ)
          change (γ⁻¹ * (σ 1) ^ 2) * oM j₁ j₂ -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹ * (σ 1) ^ 2 * (k : ℝ)) * oM j₁ j₂ +
              (iM j₁ j₂ -
                γ * (((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) * oM j₁ j₂)) =
            iM j₁ j₂
          have hc0 : γ⁻¹ * (σ 1) ^ 2 -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹ * (σ 1) ^ 2 * (k : ℝ)) -
              γ * ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) = 0 := by
            field_simp [hγ_ne, hdenk_pos.ne']; ring
          have hid : (γ⁻¹ * (σ 1) ^ 2) * oM j₁ j₂ -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹ * (σ 1) ^ 2 * (k : ℝ)) * oM j₁ j₂ +
              (iM j₁ j₂ -
                γ * (((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) * oM j₁ j₂)) =
            iM j₁ j₂ +
              (γ⁻¹ * (σ 1) ^ 2 -
                ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹ * (σ 1) ^ 2 * (k : ℝ)) -
                γ * ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹)) * oM j₁ j₂ := by ring
          rw [hid, hc0, zero_mul, add_zero]
        rw [hk_inv]
        ext ⟨j₁, r₁⟩ ⟨j₂, r₂⟩
        fin_cases r₁; fin_cases r₂
        simp [kronMat, Matrix.one_apply, Prod.ext_iff]
      refine ⟨hinv_ok, ?_⟩
      intro heval
      have heval0 := congrFun heval 0
      have hbase_val : twoLayerEval σ (kfacStepV V0 G_out_inv gradV_b A_b_inv η) W1 x1 0 =
          -η * (1 + γ)⁻¹ * ((σ 1) ^ 2 + γ)⁻¹ * (σ 1) ^ 2 := by
        change ∑ r : Fin 1,
            (0 - η * (∑ u : Fin 1, (∑ v : Fin 1, G_out_inv 0 v * gradV_b v u) * A_b_inv u r)) *
              h1 r = _
        simp only [Fin.sum_univ_one, hh1_val 0, G_out_inv, A_b_inv, gradV_b, batchGradV, δ1]
        ring
      have hlift_entry : ∀ j : Fin k,
          (kfacStepV (kfacLiftV (kroneckerAlloc k) V0) G_out_inv gradV_l A_l_iso_inv η) 0 (j, 0) =
            -η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * σ 1 := by
        intro j
        have hgl : ∀ l : Fin k, (G_out_inv * gradV_l) 0 (l, 0) = (1 + γ)⁻¹ * σ 1 := by
          intro l
          change ∑ u : Fin 1, G_out_inv 0 u * gradV_l u (l, 0) = _
          simp only [Fin.sum_univ_one, G_out_inv, gradV_l, batchGradV, δ1]
          rw [hh1_lift_val (l, 0)]
          ring
        change kroneckerAlloc k j * 0 - η * (∑ p : Fin k × Fin 1,
            (G_out_inv * gradV_l) 0 p * A_l_iso_inv p (j, 0)) = _
        rw [Fintype.sum_prod_type]
        simp only [Fin.sum_univ_one]
        have hterm_l : ∀ l : Fin k,
            (G_out_inv * gradV_l) 0 (l, 0) * A_l_iso_inv (l, 0) (j, 0) =
              (1 + γ)⁻¹ * σ 1 *
                (γ⁻¹ * (1 : Matrix (Fin k) (Fin k) ℝ) l j -
                  (σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) := by
          intro l
          rw [hgl l]
          change (1 + γ)⁻¹ * σ 1 *
              ((γ⁻¹ * (1 : Matrix (Fin k) (Fin k) ℝ) l j -
                ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) * 1) * 1) = _
          ring
        simp_rw [hterm_l]
        have hsum_j : ∑ l : Fin k,
            (1 + γ)⁻¹ * σ 1 *
              (γ⁻¹ * (1 : Matrix (Fin k) (Fin k) ℝ) l j -
                (σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) =
            (1 + γ)⁻¹ * σ 1 * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ := by
          rw [← Finset.mul_sum, Finset.sum_sub_distrib]
          have h1s : ∑ l : Fin k, γ⁻¹ * (1 : Matrix (Fin k) (Fin k) ℝ) l j = γ⁻¹ := by
            rw [Finset.sum_eq_single j]
            · simp
            · intro l _ hlj; simp [hlj]
            · intro hj; exact absurd (Finset.mem_univ j) hj
          rw [h1s, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          congr 1
          field_simp [hγ_ne, hdenk_pos.ne']; ring
        rw [hsum_j]; ring
      have hlift_val : twoLayerEval σ (kfacStepV (kfacLiftV (kroneckerAlloc k) V0)
            G_out_inv gradV_l A_l_iso_inv η) (kfacLiftW k W1) x1 0 =
          -η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2) := by
        simp only [twoLayerEval, Matrix.mulVec, dotProduct]
        rw [Fintype.sum_prod_type]
        simp only [Fin.sum_univ_one]
        have hterm : ∀ j : Fin k,
            (kfacStepV (kfacLiftV (kroneckerAlloc k) V0) G_out_inv gradV_l A_l_iso_inv η) 0 (j, 0) *
              layerAct σ (kfacLiftW k W1) x1 (j, 0) =
            (-η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * σ 1) * σ 1 := by
          intro j; rw [hlift_entry j]; exact congrArg _ (hh1_lift_val (j, 0))
        simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
      rw [hlift_val, hbase_val] at heval0
      have hdiff0 : (-η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2)) -
          (-η * (1 + γ)⁻¹ * ((σ 1) ^ 2 + γ)⁻¹ * (σ 1) ^ 2) = 0 := sub_eq_zero.mpr heval0
      have hfac : (-η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2)) -
          (-η * (1 + γ)⁻¹ * ((σ 1) ^ 2 + γ)⁻¹ * (σ 1) ^ 2) =
          -η * (1 + γ)⁻¹ * (σ 1) ^ 2 *
            (((k : ℝ) * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹) - ((σ 1) ^ 2 + γ)⁻¹) := by ring
      rw [hfac] at hdiff0
      have hpre_ne : -η * (1 + γ)⁻¹ * (σ 1) ^ 2 ≠ 0 :=
        mul_ne_zero (mul_ne_zero (neg_ne_zero.mpr hη) (inv_ne_zero hG_pos.ne')) hσ_sq_pos.ne'
      have hfrac0 : (k : ℝ) * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ - ((σ 1) ^ 2 + γ)⁻¹ = 0 :=
        (mul_eq_zero.mp hdiff0).resolve_left hpre_ne
      have hnum : (k : ℝ) * ((σ 1) ^ 2 + γ) = (k : ℝ) * (σ 1) ^ 2 + γ := by
        have h1 : (k : ℝ) / ((k : ℝ) * (σ 1) ^ 2 + γ) = 1 / ((σ 1) ^ 2 + γ) := by
          simpa [div_eq_mul_inv] using sub_eq_zero.mp hfrac0
        have := (div_eq_div_iff hdenk_pos.ne' hden1_pos.ne').mp h1
        linarith
      have hkm1 : ((k : ℝ) - 1) * γ = 0 := by linarith
      have : (k : ℝ) - 1 = 0 := (mul_eq_zero.mp hkm1).resolve_right hγ_ne
      linarith

end
end
end Paper.Ch1
