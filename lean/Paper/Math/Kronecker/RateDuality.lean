module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Paper.Math.Kronecker.BackpropRates
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 8: Stage Rate Duality and Exact Rescaled-SGD Step Commutativity (Corollary A.1(2)) -/

/-- Single-active-copy corner allocation `e_m ∈ 𝒜_k` (`a_m = 1`, `a_j = 0` for `j ≠ m`). -/
def cornerAlloc {k : ℕ} (m : Fin k) : Fin k → ℝ :=
  fun j => if j = m then 1 else 0

/-- Effective outgoing learning rate `η_eff(V) = k η` of a `k`-copy lifted stage. -/
def stageOutgoingEffRate (k : ℕ) (η : ℝ) : ℝ := (k : ℝ) * η

/-- Effective incoming learning rate `η_eff(W) = τ_k(a) η` of a `k`-copy lifted stage. -/
def stageIncomingEffRate {k : ℕ} (a : Fin k → ℝ) (η : ℝ) : ℝ :=
  cancellationTension a * η

/-- Layerwise learning-rate rescaled 1-step finite-`η` SGD update on a `k`-copy stage-lifted
network (`η_V = η / k` on stage-`(ℓ+1)` outgoing weights, `η_W = (1 / τ_k(a^K)) η = k η` on
stage-`ℓ` incoming weights & biases, and `η` on all remaining layers/biases). -/
def stageRescaledSgdStep {L : ℕ} {n : Fin (L + 2) → ℕ}
    (ℓ : Fin L) {k : ℕ} (_hk : 0 < k)
    (σ σ' : ℝ → ℝ) (θ_lift : Params (stageWidths n ℓ k))
    (x_lift : Fin (stageWidths n ℓ k 0) → ℝ)
    (δ_lift : Fin (stageWidths n ℓ k (Fin.last (L + 1))) → ℝ) (η : ℝ) :
    Params (stageWidths n ℓ k) :=
  mlpRateSgdStep
    (fun i => (kroneckerWeightRate (stageMult ℓ k) i)⁻¹)
    (fun i => (kroneckerBiasRate (stageMult ℓ k) i)⁻¹)
    σ σ' θ_lift x_lift δ_lift η

/-- Right-derivative gate `1_{z > 0}` of `relu`. -/
def reluRightDeriv (z : ℝ) : ℝ := if 0 < z then 1 else 0

/-- Positive-homogeneity `(α, 1/α)` rescaling `(W₀, b₀, W₁, b₁) ↦ (α W₀, α b₀, α⁻¹ W₁, b₁)`
on a 1-hidden-layer (`L = 1`) MLP. -/
def reluAlphaRescale {n : Fin 3 → ℕ} (α : ℝ) (θ : Params n) : Params n :=
  Fin.cases
    { W := α • (θ 0).W, b := α • (θ 0).b }
    (fun j => Fin.cases
      { W := α⁻¹ • (θ 1).W, b := (θ 1).b }
      (fun k => Fin.elim0 k) j)

private lemma relu_pos_homog {α : ℝ} (hα : 0 < α) (z : ℝ) :
    relu (α * z) = α * relu z := by
  unfold relu
  rcases le_total z 0 with hz | hz
  · rw [max_eq_right (mul_nonpos_of_nonneg_of_nonpos hα.le hz), max_eq_right hz, mul_zero]
  · rw [max_eq_left (mul_nonneg hα.le hz), max_eq_left hz]

private lemma reluRightDeriv_pos_homog {α : ℝ} (hα : 0 < α) (z : ℝ) :
    reluRightDeriv (α * z) = reluRightDeriv z := by
  unfold reluRightDeriv
  have hiff : 0 < α * z ↔ 0 < z := mul_pos_iff_of_pos_left hα
  by_cases hz : 0 < z
  · rw [ite_eq_left (hiff.mpr hz), ite_eq_left hz]
  · rw [ite_eq_right (mt hiff.mp hz), ite_eq_right hz]

private lemma reluAlphaRescale_eval {n : Fin 3 → ℕ} {α : ℝ} (hα : 0 < α)
    (θ : Params n) (x : Fin (n 0) → ℝ) :
    eval relu (reluAlphaRescale α θ) x = eval relu θ x := by
  have hact1 : ∀ r : Fin (n 1),
      activations relu (reluAlphaRescale α θ) x 1 r = α * activations relu θ x 1 r := by
    intro r
    change activations relu (reluAlphaRescale α θ) x (0 : Fin 2).succ r =
      α * activations relu θ x (0 : Fin 2).succ r
    rw [activations_succ, activations_succ]
    simp only [show (0 : Fin 2).val < 1 by decide, ↓reduceIte]
    have haff : ((reluAlphaRescale α θ 0).W r ⬝ᵥ x) + (reluAlphaRescale α θ 0).b r =
        α * (((θ 0).W r ⬝ᵥ x) + (θ 0).b r) := by
      unfold dotProduct
      change (∑ j : Fin (n 0), (α * (θ 0).W r j) * x j) + α * (θ 0).b r =
        α * ((∑ j : Fin (n 0), (θ 0).W r j * x j) + (θ 0).b r)
      rw [mul_add, Finset.mul_sum]
      congr 1; exact Finset.sum_congr rfl fun _ _ => by ring
    change relu (((reluAlphaRescale α θ 0).W r ⬝ᵥ x) + (reluAlphaRescale α θ 0).b r) =
      α * relu (((θ 0).W r ⬝ᵥ x) + (θ 0).b r)
    rw [haff, relu_pos_homog hα]
  ext o
  change activations relu (reluAlphaRescale α θ) x (1 : Fin 2).succ o =
    activations relu θ x (1 : Fin 2).succ o
  rw [activations_succ, activations_succ]
  simp only [show ¬ ((1 : Fin 2).val < 1) by decide, ↓reduceIte]
  change ((α⁻¹ • (θ 1).W) o ⬝ᵥ activations relu (reluAlphaRescale α θ) x 1) + (θ 1).b o =
    ((θ 1).W o ⬝ᵥ activations relu θ x 1) + (θ 1).b o
  congr 1
  unfold dotProduct
  refine Finset.sum_congr rfl fun r _ => ?_
  rw [hact1 r]
  simp only [Matrix.smul_apply, smul_eq_mul]
  field_simp [hα.ne']

private lemma reluAlphaRescale_mlpSgdStep {n : Fin 3 → ℕ} {k : ℕ} (hk : 0 < k)
    (θ : Params n) (x : Fin (n 0) → ℝ) (δ_out : Fin (n (Fin.last 2)) → ℝ) (η : ℝ) :
    let α := Real.sqrt (k : ℝ)
    mlpSgdStep relu reluRightDeriv (reluAlphaRescale α θ) x δ_out η =
      reluAlphaRescale α
        (mlpRateSgdStep (kroneckerWeightRate ![1, k, 1]) (kroneckerBiasRate ![1, k, 1])
          relu reluRightDeriv θ x δ_out η) := by
  intro α
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hα : 0 < α := Real.sqrt_pos.mpr hk_pos
  have hα_sq : α ^ 2 = (k : ℝ) := Real.sq_sqrt hk_pos.le
  have hpre0 : ∀ r : Fin (n 1),
      preactivations relu (reluAlphaRescale α θ) x 0 r = α * preactivations relu θ x 0 r := by
    intro r
    unfold preactivations dotProduct
    change (∑ j : Fin (n 0), (α * (θ 0).W r j) * x j) + α * (θ 0).b r =
      α * ((∑ j : Fin (n 0), (θ 0).W r j * x j) + (θ 0).b r)
    rw [mul_add, Finset.mul_sum]
    congr 1; exact Finset.sum_congr rfl fun _ _ => by ring
  have hact1 : ∀ r : Fin (n 1),
      activations relu (reluAlphaRescale α θ) x 1 r = α * activations relu θ x 1 r := by
    intro r
    change activations relu (reluAlphaRescale α θ) x (0 : Fin 2).succ r =
      α * activations relu θ x (0 : Fin 2).succ r
    rw [activations_succ, activations_succ]
    simp only [show (0 : Fin 2).val < 1 by decide, ↓reduceIte]
    exact (congrArg relu (hpre0 r)).trans (relu_pos_homog hα _)
  have hsens0 : ∀ r : Fin (n 1),
      backpropSensitivities relu reluRightDeriv (reluAlphaRescale α θ) x δ_out 0 r =
        α⁻¹ * backpropSensitivities relu reluRightDeriv θ x δ_out 0 r := by
    intro r
    change backpropSensitivities relu reluRightDeriv (reluAlphaRescale α θ) x δ_out
      (0 : Fin 1).castSucc r =
      α⁻¹ * backpropSensitivities relu reluRightDeriv θ x δ_out (0 : Fin 1).castSucc r
    rw [backpropSensitivities_castSucc, backpropSensitivities_castSucc]
    have hlast1 : backpropSensitivities relu reluRightDeriv (reluAlphaRescale α θ) x δ_out
        (0 : Fin 1).succ = δ_out := backpropSensitivities_last _ _ _ _ _
    have hlast2 : backpropSensitivities relu reluRightDeriv θ x δ_out (0 : Fin 1).succ = δ_out :=
      backpropSensitivities_last _ _ _ _ _
    rw [hlast1, hlast2]
    have hpre_eq : preactivations relu (reluAlphaRescale α θ) x (0 : Fin 1).castSucc r =
        α * preactivations relu θ x (0 : Fin 1).castSucc r := hpre0 r
    rw [hpre_eq, reluRightDeriv_pos_homog hα]
    have hW1 : (((reluAlphaRescale α θ (0 : Fin 1).succ).Wᵀ *ᵥ δ_out) r) =
        α⁻¹ * (((θ (0 : Fin 1).succ).Wᵀ *ᵥ δ_out) r) := by
      unfold Matrix.mulVec dotProduct
      change ∑ o : Fin (n 2), (α⁻¹ * (θ 1).W o r) * δ_out o =
        α⁻¹ * ∑ o : Fin (n 2), (θ 1).W o r * δ_out o
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun _ _ => by ring
    rw [hW1]; ring
  funext i; apply Layer.ext
  · ext r col
    fin_cases i
    · have hr0 : kroneckerWeightRate ![1, k, 1] 0 = (1 : ℝ) / (k : ℝ) := by
        simp [kroneckerWeightRate]
      change (α * (θ 0).W r col) -
          η * (backpropSensitivities relu reluRightDeriv (reluAlphaRescale α θ) x δ_out 0 r * x col) =
        α * ((θ 0).W r col - (kroneckerWeightRate ![1, k, 1] 0 * η) *
          (backpropSensitivities relu reluRightDeriv θ x δ_out 0 r * x col))
      rw [hsens0 r, hr0, ← hα_sq]
      field_simp [hα.ne']
    · have hr1 : kroneckerWeightRate ![1, k, 1] 1 = (k : ℝ) / (1 : ℝ) := by
        simp [kroneckerWeightRate]
      change (α⁻¹ * (θ 1).W r col) -
          η * (δ_out r * activations relu (reluAlphaRescale α θ) x 1 col) =
        α⁻¹ * ((θ 1).W r col - (kroneckerWeightRate ![1, k, 1] 1 * η) *
          (δ_out r * activations relu θ x 1 col))
      rw [hact1 col, hr1, ← hα_sq]
      field_simp [hα.ne']
  · ext r
    fin_cases i
    · have hb0 : kroneckerBiasRate ![1, k, 1] 0 = (1 : ℝ) / (k : ℝ) := by
        simp [kroneckerBiasRate]
      change (α * (θ 0).b r) -
          η * backpropSensitivities relu reluRightDeriv (reluAlphaRescale α θ) x δ_out 0 r =
        α * ((θ 0).b r - (kroneckerBiasRate ![1, k, 1] 0 * η) *
          backpropSensitivities relu reluRightDeriv θ x δ_out 0 r)
      rw [hsens0 r, hb0, ← hα_sq]
      field_simp [hα.ne']
    · change (θ 1).b r - η * δ_out r =
        (θ 1).b r - (kroneckerBiasRate ![1, k, 1] 1 * η) * δ_out r
      simp [kroneckerBiasRate]

/-- **Corollary A.1(2) (`corollary_A_1_2_stage_rate_duality_and_exact_step_preservation`)**:
1. **Effective learning-rate anisotropy ratio**: At any `k`-copy lifted stage with `a ∈ 𝒜_k`
   (`τ_k(a) = cancellationTension a = ∑ j, (a j)²`), the outgoing-to-incoming effective
   learning-rate ratio satisfies `η_eff(V) / η_eff(W) = k / τ_k(a)` (equivalently
   `k² / (k τ_k(a))` in normalized tension `k τ_k(a) ∈ [1, ∞)`), attaining its unique global
   maximum `k²` on `𝒜_k` at the uniform Kronecker point `a = a^K` (`τ_k(a^K) = 1/k`) and
   reducing to `k` at every single-active-copy corner `a = e_m` (`τ_k(e_m) = 1`).
2. **Exact 1-step rescaled-SGD commutativity with `k`-copy stage lifting**: Rescaling layerwise
   learning rates by `(η_V, η_W) = (η / k, (1 / τ_k(a^K)) η) = (η / k, k η)` at uniform
   `a_j = 1/k` makes finite-`η` SGD commute **identically** with `liftStage` (both at the
   parameter level and in `eval σ` for all inputs `x`, any forward activation `σ`, explicit derivative map `σ'` coinciding with the true derivative everywhere for `Real.tanh` and off kinks `z ≠ 0` for `relu`, and all `η ∈ ℝ`),
   and for `relu` at `L = 1` matches `α = √k` positive-homogeneity rescaling across all `t : ℕ`. -/
theorem corollary_A_1_2_stage_rate_duality_and_exact_step_preservation
    {k : ℕ} (hk : 0 < k) :
    -- (1) Effective learning-rate anisotropy ratio on 𝒜_k: maximum k² at a^K, value k at corners
    ((∀ {a : Fin k → ℝ}, IsCCAlloc a → ∀ {η : ℝ}, η ≠ 0 →
        stageOutgoingEffRate k η / stageIncomingEffRate a η =
          (k : ℝ) / cancellationTension a ∧
        (k : ℝ) / cancellationTension a ≤ (k : ℝ) ^ 2 ∧
        ((k : ℝ) / cancellationTension a = (k : ℝ) ^ 2 ↔ a = kroneckerAlloc k)) ∧
     cancellationTension (kroneckerAlloc k) = (1 : ℝ) / (k : ℝ) ∧
     (k : ℝ) / cancellationTension (kroneckerAlloc k) = (k : ℝ) ^ 2 ∧
     (∀ m : Fin k,
        IsCCAlloc (cornerAlloc m) ∧
        cancellationTension (cornerAlloc m) = 1 ∧
        (k : ℝ) / cancellationTension (cornerAlloc m) = (k : ℝ))) ∧
    -- (2a) Layerwise LR rescaling (η_V, η_W) = (η / k, k η) makes 1-step finite-η SGD commute
    --      identically with arbitrary-depth k-copy stage lifting for ALL inputs x and ALL η ∈ ℝ
    (∀ {L : ℕ} {n : Fin (L + 2) → ℕ} (ℓ : Fin L) (σ σ' : ℝ → ℝ)
      (θ : ArbitraryDepthNet n) (x_grad x_eval : Fin (n 0) → ℝ)
      (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) (η : ℝ),
      have hL_ne : Fin.last (L + 1) ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp [Fin.last] at hv; omega
      (kroneckerWeightRate (stageMult ℓ k) ℓ.succ)⁻¹ * η = η / (k : ℝ) ∧
      (kroneckerWeightRate (stageMult ℓ k) ℓ.castSucc)⁻¹ * η =
        (1 / cancellationTension (kroneckerAlloc k)) * η ∧
      (1 / cancellationTension (kroneckerAlloc k)) * η = (k : ℝ) * η ∧
      stageRescaledSgdStep ℓ hk σ σ'
        (liftStage θ ℓ hk (kroneckerAlloc k))
        (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) η =
        liftStage (mlpSgdStep σ σ' θ x_grad δ_out η) ℓ hk (kroneckerAlloc k) ∧
      ∀ o : Fin (n (Fin.last (L + 1))),
        eval σ (stageRescaledSgdStep ℓ hk σ σ'
            (liftStage θ ℓ hk (kroneckerAlloc k))
            (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) η)
          (stageInputLift ℓ k x_eval) (unliftedIdx hL_ne o) =
          eval σ (mlpSgdStep σ σ' θ x_grad δ_out η) x_eval o) ∧
    -- (2b) All-step (∀ t ∈ ℕ) equivalence between k-fold Kronecker copying and ReLU α = √k rescaling
    (∀ {n : Fin 3 → ℕ} (θ₀ : Params n) (x_seq : ℕ → Fin (n 0) → ℝ)
      (δ_seq : ℕ → Fin (n (Fin.last 2)) → ℝ) (η_seq : ℕ → ℝ) (t : ℕ)
      (x_eval : Fin (n 0) → ℝ) (o : Fin (n (Fin.last 2))),
      have hc1 : ∀ i : Fin 3, 0 < (![1, k, 1] : Fin 3 → ℕ) i := by
        intro i; fin_cases i <;> simp [hk]
      let φ_t := mlpRateSgdTraj (kroneckerWeightRate ![1, k, 1]) (kroneckerBiasRate ![1, k, 1])
        relu reluRightDeriv x_seq δ_seq η_seq θ₀ t
      mlpSgdTraj relu reluRightDeriv x_seq δ_seq η_seq
        (reluAlphaRescale (Real.sqrt (k : ℝ)) θ₀) t =
        reluAlphaRescale (Real.sqrt (k : ℝ)) φ_t ∧
      eval relu (mlpSgdTraj relu reluRightDeriv x_seq δ_seq η_seq
          (reluAlphaRescale (Real.sqrt (k : ℝ)) θ₀) t) x_eval o =
        eval relu (mlpSgdTraj (m := fun i => (![1, k, 1] : Fin 3 → ℕ) i * n i) relu reluRightDeriv
          (fun s j => x_seq s ⟨j.val, by have hj := j.isLt; simp at hj; exact hj⟩)
          (fun s r => δ_seq s ⟨r.val, by have hr := r.isLt; simp [Fin.last] at hr; exact hr⟩)
          η_seq (kroneckerEmbed ![1, k, 1] hc1 θ₀) t)
          (fun j => x_eval ⟨j.val, by have hj := j.isLt; simp at hj; exact hj⟩)
          ⟨o.val, by have ho := o.isLt; simp [Fin.last] at ho ⊢⟩) := by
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
  refine ⟨⟨?_, hτK, by rw [hτK]; field_simp [hk_ne], ?_⟩, ?_, ?_⟩
  · -- (1a) Ratio identity, upper bound k², and equality iff a = a^K
    intro a ha η hη
    have hpyth := cc_pythagorean hk ha
    have hτ_ge : (1 : ℝ) / (k : ℝ) ≤ cancellationTension a := by
      rw [hpyth]; linarith [sqNorm_nonneg (allocDev a)]
    have hτ_pos : 0 < cancellationTension a :=
      lt_of_lt_of_le (div_pos zero_lt_one hk_pos) hτ_ge
    refine ⟨?_, ?_, ?_⟩
    · unfold stageOutgoingEffRate stageIncomingEffRate
      field_simp [hη, hτ_pos.ne']
    · rw [div_le_iff₀ hτ_pos]
      have hmul := mul_le_mul_of_nonneg_left hτ_ge (sq_nonneg (k : ℝ))
      have hsimp : (k : ℝ) ^ 2 * ((1 : ℝ) / (k : ℝ)) = (k : ℝ) := by field_simp [hk_ne]
      linarith
    · constructor
      · intro heq
        have hτ_eq : cancellationTension a = (1 : ℝ) / (k : ℝ) := by
          have h1 : (k : ℝ) = (k : ℝ) ^ 2 * cancellationTension a :=
            (div_eq_iff hτ_pos.ne').mp heq
          field_simp [hk_ne] at h1 ⊢
          nlinarith
        have hdev0 : sqNorm (allocDev a) = 0 := by linarith
        have ha0 : allocDev a = 0 := (sqNorm_eq_zero_iff _).mp hdev0
        ext j
        have hj := congrFun ha0 j
        simp only [allocDev, kroneckerAlloc, Pi.zero_apply] at hj ⊢
        linarith
      · rintro rfl
        rw [hτK]; field_simp [hk_ne]
  · -- (1b) Single-active-copy corner e_m
    intro m
    have hcc : IsCCAlloc (cornerAlloc m) := by
      unfold IsCCAlloc cornerAlloc; simp
    have hτ1 : cancellationTension (cornerAlloc m) = 1 := by
      unfold cancellationTension sqNorm cornerAlloc
      rw [Finset.sum_eq_single m]
      · simp
      · intro j _ hjm; simp [hjm]
      · intro hm; exact absurd (Finset.mem_univ m) hm
    exact ⟨hcc, hτ1, by rw [hτ1, div_one]⟩
  · -- (2a) Layerwise LR rescaling commutes identically with liftStage and eval
    intro L n ℓ σ σ' θ x_grad x_eval δ_out η hL_ne
    let c := stageMult ℓ k
    have hc : ∀ t, 0 < c t := fun t => by unfold c stageMult; split_ifs; exact hk; exact Nat.zero_lt_one
    have hc0 : c 0 = 1 := by
      have h0 : (0 : Fin (L + 2)) ≠ ℓ.castSucc.succ := (Fin.succ_ne_zero _).symm
      simp [c, stageMult, h0]
    have hcL : c (Fin.last (L + 1)) = 1 := by simp [c, stageMult, hL_ne]
    have hℓ_in_ne : ℓ.castSucc.castSucc ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv
    have hℓ_out_ne : ℓ.succ.succ ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv
    have hrate_V : (kroneckerWeightRate c ℓ.succ)⁻¹ * η = η / (k : ℝ) := by
      unfold kroneckerWeightRate
      have h1 : c ℓ.succ.castSucc = k := by change c ℓ.castSucc.succ = k; simp [c, stageMult]
      have h2 : c ℓ.succ.succ = 1 := by simp [c, stageMult, hℓ_out_ne]
      rw [h1, h2]; simp [div_eq_inv_mul]
    have hrate_W : (kroneckerWeightRate c ℓ.castSucc)⁻¹ * η =
        (1 / cancellationTension (kroneckerAlloc k)) * η := by
      unfold kroneckerWeightRate
      have h1 : c ℓ.castSucc.castSucc = 1 := by simp [c, stageMult, hℓ_in_ne]
      have h2 : c ℓ.castSucc.succ = k := by simp [c, stageMult]
      rw [h1, h2, hτK]; simp
    have hτK_inv : (1 / cancellationTension (kroneckerAlloc k)) * η = (k : ℝ) * η := by
      rw [hτK]; field_simp [hk_ne]
    have hcomm : stageRescaledSgdStep ℓ hk σ σ'
        (liftStage θ ℓ hk (kroneckerAlloc k))
        (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) η =
        liftStage (mlpSgdStep σ σ' θ x_grad δ_out η) ℓ hk (kroneckerAlloc k) := by
      rw [liftStage_kroneckerAlloc_eq, liftStage_kroneckerAlloc_eq]
      have ha_inv : ∀ t, ∑ _q : Fin (c t), (c t : ℝ)⁻¹ = 1 := by
        intro t
        have hne : (c t : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc t).ne'
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_inv_cancel₀ hne]
      funext i; apply Layer.ext
      · ext r col
        have hW := (mixedKroneckerEmbed_grad c hc hc0 hcL (fun t _ => (c t : ℝ)⁻¹) ha_inv
          σ σ' θ x_grad δ_out i).1 r col
        rw [← kroneckerEmbed_eq_mixed] at hW
        have hci : (c i.castSucc : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.castSucc).ne'
        have hcs : (c i.succ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.succ).ne'
        simp only [stageRescaledSgdStep, mlpRateSgdStep, mlpSgdStep, kroneckerEmbed,
          kroneckerWeightRate, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
        have hW' : (backpropGrad σ σ' (kroneckerEmbed c hc θ)
            (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) i).W r col =
            (c i.succ : ℝ)⁻¹ * (backpropGrad σ σ' θ x_grad δ_out i).W
              ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
              ⟨col.val / c i.castSucc, Nat.div_lt_of_lt_mul col.isLt⟩ := hW
        change (c i.castSucc : ℝ)⁻¹ * (θ i).W _ _ -
            (((c i.castSucc : ℝ) / (c i.succ : ℝ))⁻¹ * η) *
              (backpropGrad σ σ' (kroneckerEmbed c hc θ)
                (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) i).W r col =
          (c i.castSucc : ℝ)⁻¹ * ((θ i).W _ _ - η * (backpropGrad σ σ' θ x_grad δ_out i).W _ _)
        rw [hW']
        dsimp only [c] at hci hcs ⊢
        field_simp [hci, hcs]
      · ext r
        have hb := (mixedKroneckerEmbed_grad c hc hc0 hcL (fun t _ => (c t : ℝ)⁻¹) ha_inv
          σ σ' θ x_grad δ_out i).2 r
        rw [← kroneckerEmbed_eq_mixed] at hb
        have hcs : (c i.succ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.succ).ne'
        simp only [stageRescaledSgdStep, mlpRateSgdStep, mlpSgdStep, kroneckerEmbed,
          kroneckerBiasRate, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
        have hb' : (backpropGrad σ σ' (kroneckerEmbed c hc θ)
            (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) i).b r =
            (c i.succ : ℝ)⁻¹ * (backpropGrad σ σ' θ x_grad δ_out i).b
              ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ := hb
        change (θ i).b _ - (((1 : ℝ) / (c i.succ : ℝ))⁻¹ * η) *
            (backpropGrad σ σ' (kroneckerEmbed c hc θ)
              (stageInputLift ℓ k x_grad) (stageOutputLift ℓ k δ_out) i).b r =
          (θ i).b _ - η * (backpropGrad σ σ' θ x_grad δ_out i).b _
        rw [hb']
        dsimp only [c] at hcs ⊢
        field_simp [hcs]
    refine ⟨hrate_V, hrate_W, hτK_inv, hcomm, ?_⟩
    intro o
    rw [hcomm]
    exact (theorem_1_4_arbitrary_depth_backprop_and_sgd_rates σ σ'
      (mlpSgdStep σ σ' θ x_grad δ_out η) ℓ hk hK_alloc x_eval δ_out η).1 o
  · -- (2b) All-step ReLU α = √k equivalence
    intro n θ₀ x_seq δ_seq η_seq t x_eval o hc1 φ_t
    have hα_pos : 0 < Real.sqrt (k : ℝ) := Real.sqrt_pos.mpr hk_pos
    have htraj_α : mlpSgdTraj relu reluRightDeriv x_seq δ_seq η_seq
        (reluAlphaRescale (Real.sqrt (k : ℝ)) θ₀) t =
        reluAlphaRescale (Real.sqrt (k : ℝ)) φ_t := by
      dsimp only [φ_t]
      induction t with
      | zero => rfl
      | succ s ih =>
        simp only [mlpSgdTraj, mlpRateSgdTraj, ih]
        exact reluAlphaRescale_mlpSgdStep hk _ (x_seq s) (δ_seq s) (η_seq s)
    refine ⟨htraj_α, ?_⟩
    rw [htraj_α, congrFun (reluAlphaRescale_eval hα_pos φ_t x_eval) o]
    have htraj_k := kroneckerEmbed_mlpSgdTraj (![1, k, 1] : Fin 3 → ℕ) hc1 rfl rfl
      relu reluRightDeriv x_seq δ_seq η_seq θ₀ t
    rw [htraj_k]
    exact (theorem_1_4_rational_effective_rate_law.1 (![1, k, 1] : Fin 3 → ℕ) hc1 rfl rfl
      relu φ_t x_eval ⟨o.val, by have ho := o.isLt; simp [Fin.last] at ho ⊢⟩).symm

end
end
end Paper.Ch1
