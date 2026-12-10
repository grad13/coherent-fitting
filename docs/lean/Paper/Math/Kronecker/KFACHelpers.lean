module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Paper.Math.Kronecker.RateDuality
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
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

lemma kronMat_mul {m₁ n₁ p₁ m₂ n₂ p₂ : Type*}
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

lemma kronMat_transpose {m₁ n₁ m₂ n₂ : Type*}
    (A : Matrix m₁ n₁ ℝ) (B : Matrix m₂ n₂ ℝ) :
    (kronMat A B)ᵀ = kronMat Aᵀ Bᵀ := by
  ext ⟨i₁, i₂⟩ ⟨j₁, j₂⟩; rfl

lemma outerAllocMat_mul_self {k : ℕ} (a : Fin k → ℝ) :
    outerAllocMat a * outerAllocMat a = sqNorm a • outerAllocMat a := by
  ext j l
  simp only [Matrix.mul_apply, outerAllocMat, Matrix.smul_apply, smul_eq_mul, sqNorm]
  calc ∑ r : Fin k, a j * a r * (a r * a l)
      = (∑ r : Fin k, (a r) ^ 2) * (a j * a l) := by
        rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun r _ => by ring
    _ = _ := rfl

lemma outerAllocMat_transpose {k : ℕ} (a : Fin k → ℝ) :
    (outerAllocMat a)ᵀ = outerAllocMat a := by
  ext j l; simp [outerAllocMat, mul_comm]

lemma outerAllocMat_moorePenrose {k : ℕ} {a : Fin k → ℝ} (ha : a ≠ 0) :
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

lemma onesMat_eq_outer {k : ℕ} :
    onesMat k = outerAllocMat (fun _ : Fin k => (1 : ℝ)) := by
  ext _ _; simp [onesMat, outerAllocMat]

lemma sqNorm_ones (k : ℕ) :
    sqNorm (fun _ : Fin k => (1 : ℝ)) = (k : ℝ) := by
  unfold sqNorm; simp

lemma onesMat_moorePenrose {k : ℕ} (hk : 0 < k) :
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

lemma kronMat_moorePenrose {ι₁ ι₂ : Type*}
    [Fintype ι₁] [DecidableEq ι₁] [Fintype ι₂] [DecidableEq ι₂]
    {A A_pinv : Matrix ι₁ ι₁ ℝ} {B B_pinv : Matrix ι₂ ι₂ ℝ}
    (hA : IsMoorePenroseMat A A_pinv) (hB : IsMoorePenroseMat B B_pinv) :
    IsMoorePenroseMat (kronMat A B) (kronMat A_pinv B_pinv) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [kronMat_mul, kronMat_mul, hA.apa, hB.apa]
  · rw [kronMat_mul, kronMat_mul, hA.pap, hB.pap]
  · rw [kronMat_mul, kronMat_transpose, hA.sym_aa, hB.sym_aa]
  · rw [kronMat_mul, kronMat_transpose, hA.sym_pa, hB.sym_pa]

lemma dampedAllocInv_mul {k : ℕ} (a : Fin k → ℝ) {γ : ℝ} (hγ : 0 < γ) :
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

lemma twoLayerEval_lift_eq {k d_out d_h d_in : ℕ}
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

end
end
end Paper.Ch1
