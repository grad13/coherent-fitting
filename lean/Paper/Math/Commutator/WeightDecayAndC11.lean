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
public import Paper.Math.Commutator.CommutativityDichotomy
import Mathlib.Tactic

/-!
# Chapter 3.6 — Weight-Decayed Commutator Separation & `C^{1,1}` Banach Taylor Remainder (Sections 4–5)
-/

namespace Paper.Ch3

open Matrix
open Paper.Vanilla hiding sgdStep staleErr sgdComm
open scoped BigOperators InnerProductSpace Topology

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 4: Weight-Decayed Commutator Identity & Grokking Separation (Theorem 3.4) -/

/-- Weight-decayed finite-step SGD update `T_b^λ(θ) = (1 - λ η) θ - η g(b, θ)`. -/
def sgdStepDecay {E B : Type*} [AddCommGroup E] [Module ℝ E]
    (g : B → E → E) (η lam : ℝ) (b : B) (θ : E) : E :=
  (1 - lam * η) • θ - η • g b θ

/-- Exact two-step weight-decayed SGD commutator `T_{b₂}^λ(T_{b₁}^λ θ) - T_{b₁}^λ(T_{b₂}^λ θ)`. -/
def sgdCommDecay {E B : Type*} [AddCommGroup E] [Module ℝ E]
    (g : B → E → E) (η lam : ℝ) (b₁ b₂ : B) (θ : E) : E :=
  sgdStepDecay g η lam b₂ (sgdStepDecay g η lam b₁ θ) -
    sgdStepDecay g η lam b₁ (sgdStepDecay g η lam b₂ θ)

private lemma regime1_decay_comm (σ slope : ℝ → ℝ) (a x₀ x₁ : ℝ) (η lam : ℝ) :
    let Bc := coherentBatch x₀ x₁ 1
    let Bs := pureCoherentBatch x₀ 1
    let θ := symZeroInit a
    sgdCommDecay (batchGrad σ slope) η lam Bc Bs θ = 0 := by
  intro Bc Bs θ
  have h0 : mlpW0 θ 0 1 = 0 := rfl
  obtain ⟨hg0, hg01⟩ := coherent_grad_eq σ slope x₀ x₁ 1 θ h0
  have hstep_eq : sgdStepDecay (batchGrad σ slope) η lam Bc θ =
      sgdStepDecay (batchGrad σ slope) η lam Bs θ := by
    change (1 - lam * η) • θ - η • batchGrad σ slope Bc θ =
      (1 - lam * η) • θ - η • batchGrad σ slope Bs θ
    rw [hg0]
  have h1_01 : mlpW0 (sgdStepDecay (batchGrad σ slope) η lam Bc θ) 0 1 = 0 := by
    change (1 - lam * η) * mlpW0 θ 0 1 - η * mlpW0 (batchGrad σ slope Bc θ) 0 1 = 0
    rw [h0, hg01]; ring
  have hg1 := (coherent_grad_eq σ slope x₀ x₁ 1
    (sgdStepDecay (batchGrad σ slope) η lam Bc θ) h1_01).1
  rw [sgdCommDecay, ← hstep_eq, sgdStepDecay, sgdStepDecay]
  change ((1 - lam * η) • sgdStepDecay (batchGrad σ slope) η lam Bc θ -
      η • batchGrad σ slope Bs (sgdStepDecay (batchGrad σ slope) η lam Bc θ)) -
    ((1 - lam * η) • sgdStepDecay (batchGrad σ slope) η lam Bc θ -
      η • batchGrad σ slope Bc (sgdStepDecay (batchGrad σ slope) η lam Bc θ)) = 0
  rw [hg1, sub_self]

private lemma regime2_decay_separation (σ slope : ℝ → ℝ) (hσ0 : σ 0 = 0)
    (w₀ w₁ x₀ x₁ : ℝ) (hact₀ : 0 < σ (w₀ * x₀)) (hact₁ : 0 < σ (w₁ * x₁)) :
    let P₁ := branchBatch 0 x₀ 1
    let P₂ := branchBatch 1 x₁ 1
    let θ := decoupledInit w₀ w₁
    (∀ η : ℝ, sgdCommDecay (batchGrad σ slope) η 0 P₁ P₂ θ = 0) ∧
    (∀ η lam : ℝ, lam ≠ 0 → η ≠ 0 →
      mlpb1 (sgdCommDecay (batchGrad σ slope) η lam P₁ P₂ θ) 0 = -(1 / 2) * lam * η ^ 2 ∧
      sgdCommDecay (batchGrad σ slope) η lam P₁ P₂ θ ≠ 0) := by
  intro P₁ P₂ θ
  have hreg2 := regime2_decoupled σ slope hσ0 w₀ w₁ x₀ x₁ hact₀ hact₁
  have h1 := branch_grad_eval σ slope hσ0 w₀ w₁ 0 x₀ 1 θ
    (fun _ _ => rfl) (fun _ => rfl) (fun _ _ _ => rfl) rfl
  have h2 := branch_grad_eval σ slope hσ0 w₀ w₁ 1 x₁ 1 θ
    (fun _ _ => rfl) (fun _ => rfl) (fun _ _ _ => rfl) rfl
  constructor
  · intro η
    have hstep0 : ∀ (b : List (BCESample 2 2)) (θ' : MLP2 2 2 2),
        sgdStepDecay (batchGrad σ slope) η 0 b θ' =
        sgdStep (batchGrad σ slope) η b θ' := fun b θ' => by
      simp [sgdStepDecay, sgdStep]
    simp only [sgdCommDecay, hstep0]
    exact (hreg2.2.2.2 η).2.2
  · intro η lam hlam hη
    have h2_after1 := branch_grad_eval σ slope hσ0 ((1 - lam * η) * w₀) ((1 - lam * η) * w₁)
      1 x₁ 1 (sgdStepDecay (batchGrad σ slope) η lam P₁ θ)
      (fun j k => by
        change (1 - lam * η) * mlpW0 θ j k - η * mlpW0 (batchGrad σ slope P₁ θ) j k = _
        rw [h1.1 j k]; fin_cases j <;> fin_cases k <;> simp [θ, decoupledInit])
      (fun j => by
        change (1 - lam * η) * mlpb0 θ j - η * mlpb0 (batchGrad σ slope P₁ θ) j = 0
        rw [h1.2.1 j]; simp [θ, decoupledInit])
      (fun o j ho => by
        subst ho
        change (1 - lam * η) * mlpW1 θ 1 j - η * mlpW1 (batchGrad σ slope P₁ θ) 1 j = 0
        rw [h1.2.2.1 1 j]; simp [θ, decoupledInit])
      (by
        change (1 - lam * η) * mlpb1 θ 1 - η * mlpb1 (batchGrad σ slope P₁ θ) 1 = 0
        rw [h1.2.2.2 1]; simp [θ, decoupledInit])
    have h1_after2 := branch_grad_eval σ slope hσ0 ((1 - lam * η) * w₀) ((1 - lam * η) * w₁)
      0 x₀ 1 (sgdStepDecay (batchGrad σ slope) η lam P₂ θ)
      (fun j k => by
        change (1 - lam * η) * mlpW0 θ j k - η * mlpW0 (batchGrad σ slope P₂ θ) j k = _
        rw [h2.1 j k]; fin_cases j <;> fin_cases k <;> simp [θ, decoupledInit])
      (fun j => by
        change (1 - lam * η) * mlpb0 θ j - η * mlpb0 (batchGrad σ slope P₂ θ) j = 0
        rw [h2.2.1 j]; simp [θ, decoupledInit])
      (fun o j ho => by
        subst ho
        change (1 - lam * η) * mlpW1 θ 0 j - η * mlpW1 (batchGrad σ slope P₂ θ) 0 j = 0
        rw [h2.2.2.1 0 j]; simp [θ, decoupledInit])
      (by
        change (1 - lam * η) * mlpb1 θ 0 - η * mlpb1 (batchGrad σ slope P₂ θ) 0 = 0
        rw [h2.2.2.2 0]; simp [θ, decoupledInit])
    have hb1_0 : mlpb1 (sgdCommDecay (batchGrad σ slope) η lam P₁ P₂ θ) 0 =
        -(1 / 2) * lam * η ^ 2 := by
      change ((1 - lam * η) * ((1 - lam * η) * mlpb1 θ 0 - η * mlpb1 (batchGrad σ slope P₁ θ) 0) -
          η * mlpb1 (batchGrad σ slope P₂ (sgdStepDecay (batchGrad σ slope) η lam P₁ θ)) 0) -
        ((1 - lam * η) * ((1 - lam * η) * mlpb1 θ 0 - η * mlpb1 (batchGrad σ slope P₂ θ) 0) -
          η * mlpb1 (batchGrad σ slope P₁ (sgdStepDecay (batchGrad σ slope) η lam P₂ θ)) 0) = _
      have hθb : mlpb1 θ 0 = 0 := rfl
      rw [hθb, h1.2.2.2 0, h2.2.2.2 0, h2_after1.2.2.2 0, h1_after2.2.2.2 0]
      simp only [↓reduceIte, zero_ne_one]
      ring
    refine ⟨hb1_0, fun h0 => ?_⟩
    have hval : mlpb1 (sgdCommDecay (batchGrad σ slope) η lam P₁ P₂ θ) 0 = 0 := by rw [h0]; rfl
    rw [hb1_0] at hval
    have hne : -(1 / 2 : ℝ) * lam * η ^ 2 ≠ 0 :=
      mul_ne_zero (mul_ne_zero (by norm_num) hlam) (pow_ne_zero 2 hη)
    exact hne hval

/-- **Theorem 3.4 (Weight-Decayed Commutator Identity & Grokking Separation; ReLU & `tanh`)**:
1. Activation-independent exact identity:
   `[T_{b₁}^λ, T_{b₂}^λ](θ) = η (Δ_stale(b₂, θ, T_{b₁}^λ θ) - Δ_stale(b₁, θ, T_{b₂}^λ θ)) + (λ η²) (g(b₁, θ) - g(b₂, θ))`,
   and zero-offset linear subspaces `U` closed under `g` remain invariant under `T_b^λ` and `[T_{b₁}^λ, T_{b₂}^λ]`.
2. For BOTH `Real.tanh` and `relu` under exact finite-step Binary Cross-Entropy SGD:
   - Regime 1 (Shared coherent features) remains identically commutative (`= 0`) for ALL `η, λ : ℝ`.
   - Regime 2 (Decoupled parallel-branch memorization) commutes at `λ = 0` (`= 0`) yet strictly
     breaks commutativity (`≠ 0`) for EVERY `λ ≠ 0, η ≠ 0`. -/
theorem theorem_3_4_weight_decay_commutator_and_grokking_separation
    {E B : Type*} [AddCommGroup E] [Module ℝ E]
    (g : B → E → E) (η lam : ℝ) (b₁ b₂ : B) (θ : E)
    (U : Submodule ℝ E) (hU : ∀ b x, x ∈ U → g b x ∈ U)
    {a x₀ x₁ w₀ w₁ x₀' x₁' : ℝ}
    (hwx₀ : 0 < w₀ * x₀') (hwx₁ : 0 < w₁ * x₁') :
    let Bc := coherentBatch x₀ x₁ 1
    let Bs := pureCoherentBatch x₀ 1
    let θc := symZeroInit a
    let P₁ := branchBatch 0 x₀' 1
    let P₂ := branchBatch 1 x₁' 1
    let θb := decoupledInit w₀ w₁
    -- Part 1: Exact weight-decayed commutator identity & zero-offset subspace invariance
    (sgdCommDecay g η lam b₁ b₂ θ =
        η • (staleErr g b₂ θ (sgdStepDecay g η lam b₁ θ) -
              staleErr g b₁ θ (sgdStepDecay g η lam b₂ θ)) +
          (lam * η ^ 2) • (g b₁ θ - g b₂ θ)) ∧
    (θ ∈ U →
      sgdStepDecay g η lam b₁ θ ∈ U ∧
      sgdCommDecay g η lam b₁ b₂ θ ∈ U) ∧
    -- Part 2: Grokking separation for Real.tanh
    ((∀ η' lam' : ℝ, sgdCommDecay (batchGrad Real.tanh tanhSlope) η' lam' Bc Bs θc = 0) ∧
      (∀ η' : ℝ, sgdCommDecay (batchGrad Real.tanh tanhSlope) η' 0 P₁ P₂ θb = 0) ∧
      (∀ η' lam' : ℝ, lam' ≠ 0 → η' ≠ 0 →
        sgdCommDecay (batchGrad Real.tanh tanhSlope) η' lam' P₁ P₂ θb ≠ 0)) ∧
    -- Part 3: Grokking separation for relu
    ((∀ η' lam' : ℝ, sgdCommDecay (batchGrad relu reluRightSlope) η' lam' Bc Bs θc = 0) ∧
      (∀ η' : ℝ, sgdCommDecay (batchGrad relu reluRightSlope) η' 0 P₁ P₂ θb = 0) ∧
      (∀ η' lam' : ℝ, lam' ≠ 0 → η' ≠ 0 →
        sgdCommDecay (batchGrad relu reluRightSlope) η' lam' P₁ P₂ θb ≠ 0)) := by
  have hid : sgdCommDecay g η lam b₁ b₂ θ =
      η • (staleErr g b₂ θ (sgdStepDecay g η lam b₁ θ) -
            staleErr g b₁ θ (sgdStepDecay g η lam b₂ θ)) +
        (lam * η ^ 2) • (g b₁ θ - g b₂ θ) := by
    simp only [sgdCommDecay, sgdStepDecay, staleErr]
    module
  have hinv : θ ∈ U → sgdStepDecay g η lam b₁ θ ∈ U ∧ sgdCommDecay g η lam b₁ b₂ θ ∈ U := by
    intro hθ
    have hs : ∀ b x, x ∈ U → sgdStepDecay g η lam b x ∈ U := fun b x hx =>
      U.sub_mem (U.smul_mem _ hx) (U.smul_mem _ (hU b x hx))
    have h1 := hs b₁ θ hθ
    have h2 := hs b₂ θ hθ
    exact ⟨h1, U.sub_mem (hs b₂ _ h1) (hs b₁ _ h2)⟩
  have hrelu_0 : relu 0 = 0 := by simp [relu]
  have hrelu_pos : ∀ z, 0 < z → 0 < relu z := fun z hz => by simp [relu, max_eq_left hz.le, hz]
  have htanh2 := regime2_decay_separation Real.tanh tanhSlope Real.tanh_zero w₀ w₁ x₀' x₁'
    (tanh_pos_of_pos hwx₀) (tanh_pos_of_pos hwx₁)
  have hrelu2 := regime2_decay_separation relu reluRightSlope hrelu_0 w₀ w₁ x₀' x₁'
    (hrelu_pos _ hwx₀) (hrelu_pos _ hwx₁)
  exact ⟨hid, hinv,
    ⟨fun η' lam' => regime1_decay_comm Real.tanh tanhSlope a x₀ x₁ η' lam',
      htanh2.1, fun η' lam' hl hη' => (htanh2.2 η' lam' hl hη').2⟩,
    ⟨fun η' lam' => regime1_decay_comm relu reluRightSlope a x₀ x₁ η' lam',
      hrelu2.1, fun η' lam' hl hη' => (hrelu2.2 η' lam' hl hη').2⟩⟩

/-! ## Section 5: Constructive `C^{1,1}` Banach-Space Taylor Remainder, Hypothesis-Free Open-Set `SymZero` Potential, and First-Principles Binary CE `fsHHd` Wrapper -/

/-- **First-Principles Vector Line-Segment `C^{1,1}` Taylor Remainder Bound
(`lipschitz_fderiv_segment_remainder_bound`)**:
For any map `g : E → E` on a real normed space `E` whose Fréchet derivative `H : E → (E →L[ℝ] E)`
exists and is `L_H`-Lipschitz along `segment ℝ θ (θ + δ)`, Hahn–Banach dual pairing (`exists_dual_vector''`)
and scalar 1D fundamental theorem of calculus on `[0, 1]` prove
`‖g (θ + δ) - g θ - H θ δ‖ ≤ (L_H / 2) * ‖δ‖ ^ 2` (with zero `[CompleteSpace E]` or Bochner
integrability assumptions). -/
theorem lipschitz_fderiv_segment_remainder_bound
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (g : E → E) (H : E → (E →L[ℝ] E)) (θ δ : E) (L_H : ℝ)
    (hg : ∀ z ∈ segment ℝ θ (θ + δ), HasFDerivAt g (H z) z)
    (hLip : ∀ z₁ ∈ segment ℝ θ (θ + δ), ∀ z₂ ∈ segment ℝ θ (θ + δ),
      ‖H z₁ - H z₂‖ ≤ L_H * ‖z₁ - z₂‖) :
    ‖g (θ + δ) - g θ - H θ δ‖ ≤ (L_H / 2) * ‖δ‖ ^ 2 := by
  by_cases hδ0 : δ = 0
  · subst hδ0; simp
  · have hδ_pos : 0 < ‖δ‖ := norm_pos_iff.mpr hδ0
    have hLH_nn : 0 ≤ L_H := by
      have h1 := hLip (θ + δ) (right_mem_segment ℝ θ (θ + δ)) θ (left_mem_segment ℝ θ (θ + δ))
      rw [add_sub_cancel_left] at h1
      have hnn : 0 ≤ L_H * ‖δ‖ := (norm_nonneg _).trans h1
      exact nonneg_of_mul_nonneg_left hnn hδ_pos
    have hseg_mem : ∀ t ∈ Set.Icc (0 : ℝ) 1, θ + t • δ ∈ segment ℝ θ (θ + δ) := by
      intro t ht
      have hm := Convex.add_smul_sub_mem (convex_segment θ (θ + δ))
        (left_mem_segment ℝ θ (θ + δ)) (right_mem_segment ℝ θ (θ + δ)) ht
      rwa [add_sub_cancel_left] at hm
    let v : E := g (θ + δ) - g θ - H θ δ
    obtain ⟨φ, hφ_norm, hφ_v⟩ := exists_dual_vector'' ℝ v
    let f : ℝ → ℝ := fun t => φ (g (θ + t • δ) - g θ - t • H θ δ)
    let f' : ℝ → ℝ := fun t => φ ((H (θ + t • δ) - H θ) δ)
    have hdf : ∀ t ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt f (f' t) t := by
      intro t ht
      rw [Set.uIcc_of_le zero_le_one] at ht
      have hline : HasDerivAt (fun s : ℝ => θ + s • δ) δ t := by
        simpa using ((hasDerivAt_id t).smul_const δ).const_add θ
      have hgt : HasDerivAt (fun s : ℝ => g (θ + s • δ)) (H (θ + t • δ) δ) t :=
        (hg (θ + t • δ) (hseg_mem t ht)).comp_hasDerivAt t hline
      have hlin_H : HasDerivAt (fun s : ℝ => s • H θ δ) (H θ δ) t := by
        simpa using (hasDerivAt_id t).smul_const (H θ δ)
      have hvec : HasDerivAt (fun s : ℝ => g (θ + s • δ) - g θ - s • H θ δ)
          ((H (θ + t • δ) - H θ) δ) t := by
        refine ((hgt.sub_const (g θ)).sub hlin_H).congr_deriv ?_
        simp
      exact (φ.hasFDerivAt.comp_hasDerivAt t hvec).congr_deriv rfl
    have hf'_cont : ContinuousOn f' (Set.Icc (0 : ℝ) 1) := by
      rw [Metric.continuousOn_iff]
      intro t₁ ht₁ ε hε
      let C : ℝ := L_H * ‖δ‖ ^ 2 + 1
      have hC_pos : 0 < C := by positivity
      refine ⟨ε / C, div_pos hε hC_pos, fun t₂ ht₂ hdist => ?_⟩
      rw [Real.dist_eq] at hdist ⊢
      have hdiff : f' t₂ - f' t₁ = φ ((H (θ + t₂ • δ) - H (θ + t₁ • δ)) δ) := by
        dsimp only [f']
        rw [← map_sub]
        congr 1
        simp only [_root_.sub_apply]
        abel
      rw [hdiff]
      have hnorm_phi : |φ ((H (θ + t₂ • δ) - H (θ + t₁ • δ)) δ)| ≤
          ‖(H (θ + t₂ • δ) - H (θ + t₁ • δ)) δ‖ := by
        calc |φ ((H (θ + t₂ • δ) - H (θ + t₁ • δ)) δ)|
            = ‖φ ((H (θ + t₂ • δ) - H (θ + t₁ • δ)) δ)‖ := (Real.norm_eq_abs _).symm
          _ ≤ ‖φ‖ * ‖(H (θ + t₂ • δ) - H (θ + t₁ • δ)) δ‖ := φ.le_opNorm _
          _ ≤ 1 * ‖(H (θ + t₂ • δ) - H (θ + t₁ • δ)) δ‖ :=
              mul_le_mul_of_nonneg_right hφ_norm (norm_nonneg _)
          _ = ‖(H (θ + t₂ • δ) - H (θ + t₁ • δ)) δ‖ := one_mul _
      have hH_diff : ‖(H (θ + t₂ • δ) - H (θ + t₁ • δ)) δ‖ ≤
          (L_H * ‖δ‖ ^ 2) * |t₂ - t₁| := by
        calc ‖(H (θ + t₂ • δ) - H (θ + t₁ • δ)) δ‖
            ≤ ‖H (θ + t₂ • δ) - H (θ + t₁ • δ)‖ * ‖δ‖ := ContinuousLinearMap.le_opNorm _ _
          _ ≤ (L_H * ‖(θ + t₂ • δ) - (θ + t₁ • δ)‖) * ‖δ‖ :=
              mul_le_mul_of_nonneg_right
                (hLip _ (hseg_mem t₂ ht₂) _ (hseg_mem t₁ ht₁)) (norm_nonneg δ)
          _ = (L_H * ‖δ‖ ^ 2) * |t₂ - t₁| := by
              have hsub_t : (θ + t₂ • δ) - (θ + t₁ • δ) = (t₂ - t₁) • δ := by module
              rw [hsub_t, norm_smul, Real.norm_eq_abs]
              ring
      calc |φ ((H (θ + t₂ • δ) - H (θ + t₁ • δ)) δ)|
          ≤ (L_H * ‖δ‖ ^ 2) * |t₂ - t₁| := hnorm_phi.trans hH_diff
        _ ≤ C * |t₂ - t₁| :=
            mul_le_mul_of_nonneg_right (by dsimp [C]; linarith) (abs_nonneg _)
        _ < C * (ε / C) := mul_lt_mul_of_pos_left hdist hC_pos
        _ = ε := mul_div_cancel₀ ε hC_pos.ne'
    have hi_f' : IntervalIntegrable f' MeasureTheory.volume 0 1 :=
      hf'_cont.intervalIntegrable_of_Icc zero_le_one
    have hftc_f := intervalIntegral.integral_eq_sub_of_hasDerivAt hdf hi_f'
    have hf0 : f 0 = 0 := by simp [f]
    have hf1 : f 1 = ‖v‖ := by
      dsimp only [f]
      rw [one_smul, one_smul]
      exact hφ_v
    rw [hf1, hf0, sub_zero] at hftc_f
    let q : ℝ → ℝ := fun t => (L_H / 2) * ‖δ‖ ^ 2 * t ^ 2
    let q' : ℝ → ℝ := fun t => L_H * ‖δ‖ ^ 2 * t
    have hdq : ∀ t ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt q (q' t) t := by
      intro t _
      have hp : HasDerivAt (fun s : ℝ => s ^ 2) (2 * t) t := by
        simpa using (hasDerivAt_pow 2 t)
      exact (hp.const_mul ((L_H / 2) * ‖δ‖ ^ 2)).congr_deriv (by dsimp [q']; ring)
    have hi_q' : IntervalIntegrable q' MeasureTheory.volume 0 1 :=
      (continuous_const.mul continuous_id).continuousOn.intervalIntegrable_of_Icc zero_le_one
    have hftc_q := intervalIntegral.integral_eq_sub_of_hasDerivAt hdq hi_q'
    have hq_val : q 1 - q 0 = (L_H / 2) * ‖δ‖ ^ 2 := by dsimp [q]; ring
    rw [hq_val] at hftc_q
    have hpt_le : ∀ t ∈ Set.Icc (0 : ℝ) 1, f' t ≤ q' t := by
      intro t ht
      calc f' t
          ≤ |f' t| := le_abs_self _
        _ = ‖φ ((H (θ + t • δ) - H θ) δ)‖ := (Real.norm_eq_abs _).symm
        _ ≤ ‖φ‖ * ‖(H (θ + t • δ) - H θ) δ‖ := φ.le_opNorm _
        _ ≤ 1 * (‖H (θ + t • δ) - H θ‖ * ‖δ‖) :=
            mul_le_mul hφ_norm (ContinuousLinearMap.le_opNorm _ _) (norm_nonneg _) zero_le_one
        _ ≤ 1 * ((L_H * ‖(θ + t • δ) - θ‖) * ‖δ‖) :=
            mul_le_mul_of_nonneg_left
              (mul_le_mul_of_nonneg_right
                (hLip _ (hseg_mem t ht) θ (left_mem_segment ℝ θ (θ + δ))) (norm_nonneg δ))
              zero_le_one
        _ = q' t := by
            rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_nonneg ht.1]
            dsimp [q']; ring
    have hmono_int := intervalIntegral.integral_mono_on zero_le_one hi_f' hi_q' hpt_le
    rwa [hftc_f, hftc_q] at hmono_int

/-- **2-Step `sgdStep` BEA & Commutator Remainder Bounds Directly from `L_H`-Lipschitz Hessian
(`sgdTwoStep_c2_bea_from_lipschitz_hessian`)**:
Eliminates the pre-assumed Taylor remainder bound `hTay₁₂` / `hTay₂₁` in
`sgdTwoStep_c2_bea_remainder_bound` by deriving it from `L_H`-Lipschitz Fréchet derivatives
`H₁, H₂` via `lipschitz_fderiv_segment_remainder_bound`. -/
theorem sgdTwoStep_c2_bea_from_lipschitz_hessian
    {E B : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (g : B → E → E) (η L_H : ℝ) (b₁ b₂ : B)
    (H₁ H₂ : E → (E →L[ℝ] E)) (θ : E)
    (hg₂ : ∀ z ∈ segment ℝ θ (sgdStep g η b₁ θ), HasFDerivAt (g b₂) (H₂ z) z)
    (hLip₂ : ∀ z₁ ∈ segment ℝ θ (sgdStep g η b₁ θ), ∀ z₂ ∈ segment ℝ θ (sgdStep g η b₁ θ),
      ‖H₂ z₁ - H₂ z₂‖ ≤ L_H * ‖z₁ - z₂‖) :
    let g₁ := g b₁
    let g₂ := g b₂
    let H₁_lin : E → (E →ₗ[ℝ] E) := fun x => (H₁ x).toLinearMap
    let H₂_lin : E → (E →ₗ[ℝ] E) := fun x => (H₂ x).toLinearMap
    ‖g₂ (sgdStep g η b₁ θ) - g₂ θ + η • H₂ θ (g₁ θ)‖ ≤
      (L_H / 2) * η ^ 2 * ‖g₁ θ‖ ^ 2 ∧
    ‖(sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        (η • beaModField21 η g₁ g₂ H₁_lin H₂_lin θ +
          ((1 / 2 : ℝ) * η ^ 2) • ((H₁_lin θ + H₂_lin θ) (g₁ θ + g₂ θ)))‖ ≤
      (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 ∧
    ‖(sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        (η • modField21 η g₁ g₂ H₁_lin H₂_lin θ -
          ((1 / 2 : ℝ) * η ^ 2) • (H₁_lin θ (g₁ θ) + H₂_lin θ (g₂ θ)))‖ ≤
      (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 ∧
    ‖(sgdStep g η b₂ (sgdStep g η b₁ θ) - θ) -
        η • modField21 η g₁ g₂ H₁_lin H₂_lin θ‖ ≤
      (1 / 2 : ℝ) * η ^ 2 * ‖H₁_lin θ (g₁ θ) + H₂_lin θ (g₂ θ)‖ +
        (L_H / 2) * |η| ^ 3 * ‖g₁ θ‖ ^ 2 ∧
    ((∀ z ∈ segment ℝ θ (sgdStep g η b₂ θ), HasFDerivAt (g b₁) (H₁ z) z) →
      (∀ z₁ ∈ segment ℝ θ (sgdStep g η b₂ θ), ∀ z₂ ∈ segment ℝ θ (sgdStep g η b₂ θ),
        ‖H₁ z₁ - H₁ z₂‖ ≤ L_H * ‖z₁ - z₂‖) →
      ‖sgdComm g η b₁ b₂ θ - (2 * η) • modFieldCurl η g₁ g₂ H₁_lin H₂_lin θ‖ ≤
        (L_H / 2) * |η| ^ 3 * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2)) := by
  intro g₁ g₂ H₁_lin H₂_lin
  have hstep1_eq : θ + (-(η • g₁ θ)) = sgdStep g η b₁ θ := by
    unfold sgdStep; dsimp only [g₁]; abel
  have hTay₁₂ : ‖g₂ (sgdStep g η b₁ θ) - g₂ θ + η • H₂ θ (g₁ θ)‖ ≤
      (L_H / 2) * η ^ 2 * ‖g₁ θ‖ ^ 2 := by
    have hrem := lipschitz_fderiv_segment_remainder_bound g₂ H₂ θ (-(η • g₁ θ)) L_H
      (by rwa [hstep1_eq]) (by rwa [hstep1_eq])
    have hlhs : g₂ (θ + (-(η • g₁ θ))) - g₂ θ - H₂ θ (-(η • g₁ θ)) =
        g₂ (sgdStep g η b₁ θ) - g₂ θ + η • H₂ θ (g₁ θ) := by
      rw [hstep1_eq, map_neg, map_smul, sub_neg_eq_add]
    have hrhs : (L_H / 2) * ‖-(η • g₁ θ)‖ ^ 2 = (L_H / 2) * η ^ 2 * ‖g₁ θ‖ ^ 2 := by
      rw [norm_neg, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]; ring
    rwa [hlhs, hrhs] at hrem
  obtain ⟨hb1, hb2, hb3, hb4⟩ :=
    sgdTwoStep_c2_bea_remainder_bound g η L_H b₁ b₂ H₁_lin H₂_lin θ hTay₁₂
  refine ⟨hTay₁₂, hb1, hb2, hb3, fun hg₁ hLip₁ => hb4 ?_⟩
  have hstep2_eq : θ + (-(η • g₂ θ)) = sgdStep g η b₂ θ := by
    unfold sgdStep; dsimp only [g₂]; abel
  have hrem := lipschitz_fderiv_segment_remainder_bound g₁ H₁ θ (-(η • g₂ θ)) L_H
    (by rwa [hstep2_eq]) (by rwa [hstep2_eq])
  have hlhs : g₁ (θ + (-(η • g₂ θ))) - g₁ θ - H₁ θ (-(η • g₂ θ)) =
      g₁ (sgdStep g η b₂ θ) - g₁ θ + η • H₁_lin θ (g₂ θ) := by
    rw [hstep2_eq, map_neg, map_smul, sub_neg_eq_add]; rfl
  have hrhs : (L_H / 2) * ‖-(η • g₂ θ)‖ ^ 2 = (L_H / 2) * η ^ 2 * ‖g₂ θ‖ ^ 2 := by
    rw [norm_neg, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]; ring
  rwa [hlhs, hrhs] at hrem

/-- **Open-Set `SymZero` Potential Theorem Without Pre-Assumed Hessian Symmetry
(`hasFDerivAt_symZeroPotential_on_open`)**:
Connects `isSymmCLM_of_grad_on_open` directly into `hasFDerivAt_symZeroPotential`: for any `C²`
losses `L₁, L₂` on an open set `s`, Hessian symmetry `IsSymmCLM (H₁ θ)` and `IsSymmCLM (H₂ θ)`
is proved automatically from Schwarz symmetry rather than assumed. -/
theorem hasFDerivAt_symZeroPotential_on_open
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (η : ℝ) {L₁ L₂ : E → ℝ} {g₁ g₂ : E → E} {H₁ H₂ : E → (E →L[ℝ] E)} {s : Set E}
    (hs : IsOpen s)
    (hL₁ : ∀ θ ∈ s, HasFDerivAt L₁ (innerSL ℝ (g₁ θ)) θ)
    (hL₂ : ∀ θ ∈ s, HasFDerivAt L₂ (innerSL ℝ (g₂ θ)) θ)
    (hg₁ : ∀ θ ∈ s, HasFDerivAt g₁ (H₁ θ) θ)
    (hg₂ : ∀ θ ∈ s, HasFDerivAt g₂ (H₂ θ) θ) :
    (∀ θ ∈ s, IsSymmCLM (H₁ θ) ∧ IsSymmCLM (H₂ θ)) ∧
    IsNegGradOn
      (modFieldSymZero η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
      (symZeroPotential η L₁ L₂ g₁ g₂) s ∧
    IsNegGradOn
      (beaModFieldSymZero η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
      (beaSymZeroPotential η L₁ L₂ g₁ g₂) s := by
  have hSym₁ : ∀ θ ∈ s, IsSymmCLM (H₁ θ) :=
    fun θ hθ => isSymmCLM_of_grad_on_open hs hθ hL₁ (hg₁ θ hθ)
  have hSym₂ : ∀ θ ∈ s, IsSymmCLM (H₂ θ) :=
    fun θ hθ => isSymmCLM_of_grad_on_open hs hθ hL₂ (hg₂ θ hθ)
  exact ⟨fun θ hθ => ⟨hSym₁ θ hθ, hSym₂ θ hθ⟩,
    hasFDerivAt_symZeroPotential η hL₁ hL₂ hg₁ hg₂ hSym₁ hSym₂⟩

/-- **Theorem 3.2 First-Principles Binary CE Wrapper (`theorem_3_2_bce_tanh_and_relu_fsHHd`)**:
Connects the genuine differentiated Binary Cross-Entropy `C³` calculus witnesses
(`bce_tanh_and_relu_calculus_witnesses`) directly into `theorem_3_2_helmholtz_hodge_and_magnus_drift`
for both `tanh2dBceLoss` (at `θ_tanh = ![0, 1]`) and `relu2dBceLoss` (on `activeHalfSpace2d` at
`θ_relu = ![1, 0]`), requiring **zero external `g₁, g₂, H₁, H₂, DH₁, DH₂` hypotheses**. -/
theorem theorem_3_2_bce_tanh_and_relu_fsHHd
    {η : ℝ} (hη : 0 < η) {N : ℕ} (hN : 2 ≤ N) :
    let θ_tanh : EuclideanSpace ℝ (Fin 2) :=
      (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![0, 1]
    let θ_relu : EuclideanSpace ℝ (Fin 2) :=
      (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![1, 0]
    let x_seq : Fin N → ℝ := fun k => 1 + (k : ℝ)
    -- (A) Genuine differentiated Binary CE Real.tanh fsHHd + non-potential + Θ(N²) Magnus drift
    (∃ (g₁ g₂ : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
        (H₁ H₂ : EuclideanSpace ℝ (Fin 2) →
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)))
        (J_sym J_curl : EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)),
      (∀ θ, HasFDerivAt (tanh2dBceLoss 1) (innerSL ℝ (g₁ θ)) θ) ∧
      (∀ θ, HasFDerivAt (tanh2dBceLoss 2) (innerSL ℝ (g₂ θ)) θ) ∧
      (∀ θ, HasFDerivAt g₁ (H₁ θ) θ) ∧
      (∀ θ, HasFDerivAt g₂ (H₂ θ) θ) ∧
      HasFDerivAt (beaSymZeroPotential η (tanh2dBceLoss 1) (tanh2dBceLoss 2) g₁ g₂)
        (-innerSL ℝ (beaModFieldSymZero η g₁ g₂
          (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap) θ_tanh)) θ_tanh ∧
      HasFDerivAt
        (beaModField21 η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
        (J_sym + J_curl) θ_tanh ∧
      skewPart (clmToMatrix (J_sym + J_curl)) =
        ((1 / 2 : ℝ) * η) • (tanh2dHess0 2 * tanh2dHess0 1 - tanh2dHess0 1 * tanh2dHess0 2) ∧
      skewPart (clmToMatrix (J_sym + J_curl)) ≠ 0 ∧
      frobInner (symPart (clmToMatrix (J_sym + J_curl)))
        (skewPart (clmToMatrix (J_sym + J_curl))) = 0 ∧
      Matrix.trace (skewPart (clmToMatrix (J_sym + J_curl))) = 0 ∧
      (∀ s ∈ 𝓝 θ_tanh, ¬ ∃ Φ : EuclideanSpace ℝ (Fin 2) → ℝ,
        ∀ θ ∈ s, HasFDerivAt Φ
          (-innerSL ℝ (beaModField21 η g₁ g₂
            (fun v => (H₁ v).toLinearMap) (fun v => (H₂ v).toLinearMap) θ)) θ)) ∧
    -- (B) Genuine differentiated Binary CE relu fsHHd + non-potential + Θ(N²) Magnus drift
    (∃ (g₁ g₂ : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2))
        (H₁ H₂ : EuclideanSpace ℝ (Fin 2) →
          (EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)))
        (J_sym J_curl : EuclideanSpace ℝ (Fin 2) →L[ℝ] EuclideanSpace ℝ (Fin 2)),
      (∀ θ ∈ activeHalfSpace2d, HasFDerivAt (relu2dBceLoss 1) (innerSL ℝ (g₁ θ)) θ) ∧
      (∀ θ ∈ activeHalfSpace2d, HasFDerivAt (relu2dBceLoss 2) (innerSL ℝ (g₂ θ)) θ) ∧
      (∀ θ ∈ activeHalfSpace2d, HasFDerivAt g₁ (H₁ θ) θ) ∧
      (∀ θ ∈ activeHalfSpace2d, HasFDerivAt g₂ (H₂ θ) θ) ∧
      HasFDerivAt (beaSymZeroPotential η (relu2dBceLoss 1) (relu2dBceLoss 2) g₁ g₂)
        (-innerSL ℝ (beaModFieldSymZero η g₁ g₂
          (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap) θ_relu)) θ_relu ∧
      HasFDerivAt
        (beaModField21 η g₁ g₂ (fun θ => (H₁ θ).toLinearMap) (fun θ => (H₂ θ).toLinearMap))
        (J_sym + J_curl) θ_relu ∧
      skewPart (clmToMatrix (J_sym + J_curl)) =
        ((1 / 2 : ℝ) * η) • (relu2dHess0 2 * relu2dHess0 1 - relu2dHess0 1 * relu2dHess0 2) ∧
      skewPart (clmToMatrix (J_sym + J_curl)) ≠ 0 ∧
      frobInner (symPart (clmToMatrix (J_sym + J_curl)))
        (skewPart (clmToMatrix (J_sym + J_curl))) = 0 ∧
      Matrix.trace (skewPart (clmToMatrix (J_sym + J_curl))) = 0 ∧
      (∀ s ∈ 𝓝 θ_relu, ¬ ∃ Φ : EuclideanSpace ℝ (Fin 2) → ℝ,
        ∀ θ ∈ (s ∩ activeHalfSpace2d), HasFDerivAt Φ
          (-innerSL ℝ (beaModField21 η g₁ g₂
            (fun v => (H₁ v).toLinearMap) (fun v => (H₂ v).toLinearMap) θ)) θ)) ∧
    -- (C) Epoch Magnus drift lower bound for both differentiated witnesses
    ((1 / 8 : ℝ) * ((N : ℝ) * ((N : ℝ) ^ 2 - 1) / 6) ≤
        magnusEpochCurl x_seq tanh2dGrad0 (fun t => matToLin2 (tanh2dHess0 t)) 0 ∧
      (1 / 8 : ℝ) * ((N : ℝ) * ((N : ℝ) ^ 2 - 1) / 6) ≤
        magnusEpochCurl x_seq relu2dGrad0 (fun t => matToLin2 (relu2dHess0 t)) 1) := by
  intro θ_tanh θ_relu x_seq
  obtain ⟨htanh_all, ⟨hopen_relu, hmem_relu, hrelu_all⟩, _⟩ := bce_tanh_and_relu_calculus_witnesses
  -- Instantiate tanh witnesses at x = 1 and x = 2
  obtain ⟨g₁_t, H₁_t, DH₁_t, hL₁_t, hg₁_t, hH₁_t, _, hM₁_t⟩ := htanh_all 1
  obtain ⟨g₂_t, H₂_t, DH₂_t, hL₂_t, hg₂_t, hH₂_t, _, hM₂_t⟩ := htanh_all 2
  have h32_t := theorem_3_2_helmholtz_hodge_and_magnus_drift η
    (s := Set.univ) Filter.univ_mem
    (fun θ _ => hL₁_t θ) (fun θ _ => hL₂_t θ)
    (fun θ _ => hg₁_t θ) (fun θ _ => hg₂_t θ)
    hH₁_t hH₂_t
    x_seq tanh2dGrad0 (fun t => matToLin2 (tanh2dHess0 t)) θ_tanh
  obtain ⟨⟨hpot_t, J_sym_t, J_curl_t, _, _, hF21_t, _, hskew_t, horth_t, htr_t, _⟩, _, hpart3⟩ := h32_t
  obtain ⟨⟨hskew_t_ne, hmag_t, _⟩, ⟨hskew_r_ne, hmag_r, _⟩⟩ := hpart3 hη hN
  rw [hM₁_t, hM₂_t] at hskew_t
  have hHcomm_t : (H₂_t θ_tanh).comp (H₁_t θ_tanh) ≠ (H₁_t θ_tanh).comp (H₂_t θ_tanh) := by
    intro heq
    have hmat := congrArg clmToMatrix heq
    rw [clmToMatrix_comp, clmToMatrix_comp, hM₁_t, hM₂_t] at hmat
    apply hskew_t_ne
    rw [hmat, sub_self, smul_zero]
  have hnopot_t : ∀ s ∈ 𝓝 θ_tanh, ¬ ∃ Φ : EuclideanSpace ℝ (Fin 2) → ℝ,
      ∀ θ ∈ s, HasFDerivAt Φ
        (-innerSL ℝ (beaModField21 η g₁_t g₂_t
          (fun v => (H₁_t v).toLinearMap) (fun v => (H₂_t v).toLinearMap) θ)) θ := by
    intro s hs ⟨Φ, hΦ⟩
    exact (no_scalar_potential_of_noncommuting_hessians_c3 hη.ne' hs
      (fun θ _ => hL₁_t θ) (fun θ _ => hL₂_t θ)
      (fun θ _ => hg₁_t θ) (fun θ _ => hg₂_t θ)
      hH₁_t hH₂_t hHcomm_t).1 ⟨Φ, hΦ⟩
  -- Instantiate relu witnesses at x = 1 and x = 2 on activeHalfSpace2d
  obtain ⟨g₁_r, H₁_r, DH₁_r, hL₁_r, hg₁_r, hH₁_r, _, hM₁_r⟩ := hrelu_all (by norm_num : (0 : ℝ) < 1)
  obtain ⟨g₂_r, H₂_r, DH₂_r, hL₂_r, hg₂_r, hH₂_r, _, hM₂_r⟩ := hrelu_all (by norm_num : (0 : ℝ) < 2)
  have hnhds_r : activeHalfSpace2d ∈ 𝓝 θ_relu := hopen_relu.mem_nhds hmem_relu
  have h32_r := theorem_3_2_helmholtz_hodge_and_magnus_drift η
    hnhds_r hL₁_r hL₂_r hg₁_r hg₂_r hH₁_r hH₂_r
    x_seq relu2dGrad0 (fun t => matToLin2 (relu2dHess0 t)) θ_relu
  obtain ⟨⟨hpot_r, J_sym_r, J_curl_r, _, _, hF21_r, _, hskew_r, horth_r, htr_r, _⟩, _, _⟩ := h32_r
  rw [hM₁_r, hM₂_r] at hskew_r
  have hHcomm_r : (H₂_r θ_relu).comp (H₁_r θ_relu) ≠ (H₁_r θ_relu).comp (H₂_r θ_relu) := by
    intro heq
    have hmat := congrArg clmToMatrix heq
    rw [clmToMatrix_comp, clmToMatrix_comp, hM₁_r, hM₂_r] at hmat
    apply hskew_r_ne
    rw [hmat, sub_self, smul_zero]
  have hnopot_r : ∀ s ∈ 𝓝 θ_relu, ¬ ∃ Φ : EuclideanSpace ℝ (Fin 2) → ℝ,
      ∀ θ ∈ (s ∩ activeHalfSpace2d), HasFDerivAt Φ
        (-innerSL ℝ (beaModField21 η g₁_r g₂_r
          (fun v => (H₁_r v).toLinearMap) (fun v => (H₂_r v).toLinearMap) θ)) θ := by
    intro s hs ⟨Φ, hΦ⟩
    have hs_inter : s ∩ activeHalfSpace2d ∈ 𝓝 θ_relu := Filter.inter_mem hs hnhds_r
    exact (no_scalar_potential_of_noncommuting_hessians_c3 hη.ne' hs_inter
      (fun θ hθ => hL₁_r θ hθ.2) (fun θ hθ => hL₂_r θ hθ.2)
      (fun θ hθ => hg₁_r θ hθ.2) (fun θ hθ => hg₂_r θ hθ.2)
      hH₁_r hH₂_r hHcomm_r).1 ⟨Φ, hΦ⟩
  exact ⟨⟨g₁_t, g₂_t, H₁_t, H₂_t, J_sym_t, J_curl_t,
      hL₁_t, hL₂_t, hg₁_t, hg₂_t, hpot_t, hF21_t, hskew_t,
      by rwa [hskew_t], horth_t, htr_t, hnopot_t⟩,
    ⟨g₁_r, g₂_r, H₁_r, H₂_r, J_sym_r, J_curl_r,
      hL₁_r, hL₂_r, hg₁_r, hg₂_r, hpot_r, hF21_r, hskew_r,
      by rwa [hskew_r], horth_r, htr_r, hnopot_r⟩,
    ⟨hmag_t, hmag_r⟩⟩

end
end
end Paper.Ch3
