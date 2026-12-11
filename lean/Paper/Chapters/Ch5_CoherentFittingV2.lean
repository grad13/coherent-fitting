module

public import Paper.Derived.TwoStageClusterSpec
public import Paper.Derived.OriginSoftmaxExpansion
public import Paper.Derived.StageDriftDerivation
public import Paper.Derived.ConservationBreaking
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch5_CoherentFittingV2 — Layer 3: Unified Single-Trajectory Theorem II.1

Self-contained Layer-3 formalization of **Theorem II.1** (`unified_single_trajectory_multistage_ce_condensation`)
under `Paper.Derived.TwoStageClusterSpec` (`TwoStageClusterValleySpec`, 4 structural fields
`(hStepSize, hMiniBatch, hInitCone, hDataHierarchy)` with `hd : 4 ≤ d`, `hn : 16 ≤ n`).

Exports:
1. `twoStageClusterSpec_derived_primitives`: finite-pool probability validity, Phase-0 coarse drift
   positivity (`11 / 1152 ≤ μ_P0`), and initial strict readout-heavy imbalance (`‖w₀ c j‖² < (a₀ c j)²`).
2. `JointMultistageTrajectoryPred` & `JointMultistageGoodEvent`: unified single-trajectory good event
   on `Fin N_tot → (Fin m_b → Fin n)` vertically chaining Stage-0 hitting, Stage-0 barrier retention,
   CE coarse saturation release & sibling residual retention, Stage-1 fine hitting, readout-heavy active
   imbalance recovery, and horizon-wide noise non-memorization.
3. `unified_single_trajectory_multistage_ce_condensation`: finite-probability union-bound assembly
   `1 - (δ_S0 + δ_ret + δ_cap + δ_S1 + δ_noise) ≤ ∑ ω ∈ JointMultistageGoodEvent, P_tot ω`.
4. `jointMultistageGoodEvent_realizes_vertical_chain`: crisp single-trajectory implication theorem.
5. `unified_single_trajectory_with_am_gm_retention`: direct specialization discharging `δ_ret` via
   `stage_am_gm_barrier_retention` (`((N_tot : ℝ)² / 2) * exp (-(m_b * μ_ret * M_buf / (2 * η * G_m²)))`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open Paper.Ch5
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

/-! ## Section 1: Primitives Derived Directly from `TwoStageClusterValleySpec` -/

private lemma finitePoolBatchProb_valid {n m_b : ℕ} (hn : 0 < n) :
    (∀ B : Fin m_b → Fin n, 0 ≤ Paper.Ch5.finitePoolBatchProb n m_b B) ∧
    (∑ B : Fin m_b → Fin n, Paper.Ch5.finitePoolBatchProb n m_b B = 1) := by
  have hnm : (0 : ℝ) < (n : ℝ) ^ m_b := pow_pos (Nat.cast_pos.mpr hn) m_b
  refine ⟨fun _ => inv_nonneg.mpr hnm.le, ?_⟩
  dsimp [Paper.Ch5.finitePoolBatchProb]
  simp [Finset.sum_const, Fintype.card_pi, Fintype.card_fin, nsmul_eq_mul,
    Nat.cast_pow, mul_inv_cancel₀ hnm.ne']

/-- **Derived Structural Primitives from `TwoStageClusterValleySpec`**:
Directly from the 4 pure structural specification fields (`hStepSize`, `hMiniBatch`, `hInitCone`,
`hDataHierarchy`), derives finite-pool validity, Phase-0 coarse drift positivity (`11 / 1152 ≤ μ_P0`),
strict initial readout-heavy imbalance (`‖w₀ c j‖² < (a₀ c j)²`), and validity of
`prodProb (finitePoolBatchProb n m_b) N_tot`. -/
theorem twoStageClusterSpec_derived_primitives
    {d n m_b N_tot : ℕ} {hd : 4 ≤ d} {hn : 16 ≤ n}
    {x : Fin n → EuclideanSpace ℝ (Fin d)} {y : Fin n → Fin 3}
    {part : Fin n → Fin 4} {e : Fin 4 → EuclideanSpace ℝ (Fin d)}
    {w₀ : Fin 3 → Fin 2 → EuclideanSpace ℝ (Fin d)} {a₀ : Fin 3 → Fin 2 → ℝ}
    {R_x α ε_cl r_id γ₀ σ_a σ_w η : ℝ}
    (hSpec : TwoStageClusterValleySpec d n m_b hd hn x y part e w₀ a₀ R_x α ε_cl r_id γ₀ σ_a σ_w η) :
    (0 < n ∧ 1 ≤ m_b ∧ 0 < η) ∧
    ((11 / 1152 : ℝ) ≤ (7 / 24) * pMin n part - (1 / 2) * (1 / 16) - ε_cl) ∧
    (∀ (c : Fin 3) (j : Fin 2), ‖w₀ c j‖ ^ 2 < (a₀ c j) ^ 2) ∧
    ((∀ ω : Fin N_tot → (Fin m_b → Fin n),
        0 ≤ prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot ω) ∧
      (∑ ω : Fin N_tot → (Fin m_b → Fin n),
        prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot ω = 1)) := by
  have hn_pos : 0 < n := by omega
  have hm : 1 ≤ m_b := hSpec.hMiniBatch.1
  have hη : 0 < η := hSpec.hStepSize.1
  rcases hSpec.hDataHierarchy with
    ⟨⟨hpMin, _⟩, _, ⟨_, _, hα_hi, _, hε_hi, _, _⟩, _, ⟨_, _, _, hρ_hi⟩⟩
  have hε128 : ε_cl ≤ 1 / 128 := by linarith
  have hdrift := (phase0_coarse_drift_pos hpMin hρ_hi (le_refl (1 / 16 : ℝ)) hε128).1
  have hheavy : ∀ (c : Fin 3) (j : Fin 2), ‖w₀ c j‖ ^ 2 < (a₀ c j) ^ 2 := by
    intro c j
    obtain ⟨hσw_pos, hσw_le, _, hunit, _⟩ := hSpec.hInitCone
    obtain ⟨_, hw_hi, _, _, _, ha_lo, _⟩ := hunit c j
    have hlt : ‖w₀ c j‖ < |a₀ c j| := by linarith
    have hnn : 0 ≤ ‖w₀ c j‖ := norm_nonneg (w₀ c j)
    nlinarith [sq_abs (a₀ c j)]
  obtain ⟨hP_nn, hP_sum⟩ := finitePoolBatchProb_valid (m_b := m_b) hn_pos
  refine ⟨⟨hn_pos, hm, hη⟩, hdrift, hheavy,
    fun ω => prodProb_nonneg hP_nn N_tot ω, prodProb_sum_eq_one hP_sum N_tot⟩

/-! ## Section 2: Finite-Probability Union-Bound Engine -/

private lemma sum_union_le_of_nonneg {ι : Type*} [DecidableEq ι]
    (P : ι → ℝ) (hP : ∀ ω, 0 ≤ P ω) (A B : Finset ι) :
    ∑ ω ∈ A ∪ B, P ω ≤ ∑ ω ∈ A, P ω + ∑ ω ∈ B, P ω := by
  have h := Finset.sum_union_inter (s₁ := A) (s₂ := B) (f := P)
  have hinter : 0 ≤ ∑ ω ∈ A ∩ B, P ω := Finset.sum_nonneg fun ω _ => hP ω
  linarith

private lemma prob_good_ge_one_sub_five_tails {ι : Type*} [Fintype ι] [DecidableEq ι]
    (P : ι → ℝ) (hP_nn : ∀ ω, 0 ≤ P ω) (hP_sum : ∑ ω : ι, P ω = 1)
    (G E₁ E₂ E₃ E₄ E₅ : Finset ι) {δ₁ δ₂ δ₃ δ₄ δ₅ : ℝ}
    (h1 : ∑ ω ∈ E₁, P ω ≤ δ₁) (h2 : ∑ ω ∈ E₂, P ω ≤ δ₂) (h3 : ∑ ω ∈ E₃, P ω ≤ δ₃)
    (h4 : ∑ ω ∈ E₄, P ω ≤ δ₄) (h5 : ∑ ω ∈ E₅, P ω ≤ δ₅)
    (hgood : ∀ ω : ι, ω ∉ E₁ → ω ∉ E₂ → ω ∉ E₃ → ω ∉ E₄ → ω ∉ E₅ → ω ∈ G) :
    1 - (δ₁ + δ₂ + δ₃ + δ₄ + δ₅) ≤ ∑ ω ∈ G, P ω := by
  have hsub : Gᶜ ⊆ E₁ ∪ (E₂ ∪ (E₃ ∪ (E₄ ∪ E₅))) := by
    intro ω hω
    have hnotG : ω ∉ G := Finset.mem_compl.mp hω
    by_contra hnotU
    simp only [Finset.mem_union, not_or] at hnotU
    exact hnotG (hgood ω hnotU.1 hnotU.2.1 hnotU.2.2.1 hnotU.2.2.2.1 hnotU.2.2.2.2)
  have hcompl_le : ∑ ω ∈ Gᶜ, P ω ≤ δ₁ + δ₂ + δ₃ + δ₄ + δ₅ := by
    calc ∑ ω ∈ Gᶜ, P ω
        ≤ ∑ ω ∈ E₁ ∪ (E₂ ∪ (E₃ ∪ (E₄ ∪ E₅))), P ω :=
          Finset.sum_le_sum_of_subset_of_nonneg hsub fun ω _ _ => hP_nn ω
      _ ≤ ∑ ω ∈ E₁, P ω + ∑ ω ∈ E₂ ∪ (E₃ ∪ (E₄ ∪ E₅)), P ω :=
          sum_union_le_of_nonneg P hP_nn E₁ _
      _ ≤ ∑ ω ∈ E₁, P ω + (∑ ω ∈ E₂, P ω + ∑ ω ∈ E₃ ∪ (E₄ ∪ E₅), P ω) := by
          linarith [sum_union_le_of_nonneg P hP_nn E₂ (E₃ ∪ (E₄ ∪ E₅))]
      _ ≤ ∑ ω ∈ E₁, P ω + (∑ ω ∈ E₂, P ω + (∑ ω ∈ E₃, P ω + ∑ ω ∈ E₄ ∪ E₅, P ω)) := by
          linarith [sum_union_le_of_nonneg P hP_nn E₃ (E₄ ∪ E₅)]
      _ ≤ ∑ ω ∈ E₁, P ω + (∑ ω ∈ E₂, P ω + (∑ ω ∈ E₃, P ω + (∑ ω ∈ E₄, P ω + ∑ ω ∈ E₅, P ω))) := by
          linarith [sum_union_le_of_nonneg P hP_nn E₄ E₅]
      _ ≤ δ₁ + δ₂ + δ₃ + δ₄ + δ₅ := by linarith
  have hdisj : Disjoint G Gᶜ := Finset.disjoint_left.mpr fun _ hx hxc => (Finset.mem_compl.mp hxc) hx
  have hunion : G ∪ Gᶜ = Finset.univ := by ext x; simp
  have htot : ∑ ω ∈ G, P ω + ∑ ω ∈ Gᶜ, P ω = 1 := by
    rw [← Finset.sum_union hdisj, hunion, hP_sum]
  linarith

/-! ## Section 3: Unified Single-Trajectory Predicate, Good Event, and Failure Events -/

/-- **Unified Single-Trajectory Multistage CE Condensation Predicate**:
Simultaneously requires along ONE stochastic trajectory `ω : Fin N_tot → (Fin m_b → Fin n)`:
1. Phase 0 → Stage 0 hitting (`∃ τ₀ ≤ T₀, γ₀ ≤ coarseMargin (traj ω τ₀)`);
2. Stage 0 barrier retention across `[τ₀, N_tot]` (`γ_lo ≤ coarseMargin (traj ω t)`);
3. CE coarse saturation release & `O(1)` sibling residual at every `t ∈ [τ₀, N_tot]`;
4. Stage 1 fine hitting after Stage 0 (`∃ τ₁ ∈ [τ₀, N_tot], γ₁ ≤ fineMargin (traj ω τ₁)`);
5. Readout-heavy active imbalance recovery along every active readout-heavy step `t < N_tot`;
6. Noise non-memorization across the entire horizon `[0, N_tot]` (`noisyMargin (traj ω t) < 0`). -/
def JointMultistageTrajectoryPred
    {Θ E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n m_b C T₀ N_tot : ℕ} (hT₀ : T₀ ≤ N_tot)
    (step : ℕ → Θ → (Fin m_b → Fin n) → Θ) (θ₀ : Θ)
    (S : Finset (Fin C)) (y y' : Fin C)
    (logits : Θ → Fin C → ℝ) (coarseMargin fineMargin noisyMargin : Θ → ℝ)
    (unitW : Θ → E) (unitA : Θ → ℝ) (unitQ : ℕ → Θ → (Fin m_b → Fin n) → E)
    (η γ₀ γ_lo γ₁ : ℝ) (ω : Fin N_tot → (Fin m_b → Fin n)) : Prop :=
  (∃ (τ₀ : ℕ) (hτ₀ : τ₀ ≤ T₀),
    γ₀ ≤ coarseMargin (prefixStochTraj step θ₀ ω τ₀ (le_trans hτ₀ hT₀)) ∧
    (∀ (t : ℕ) (ht : t ≤ N_tot), τ₀ ≤ t →
      γ_lo ≤ coarseMargin (prefixStochTraj step θ₀ ω t ht)) ∧
    (∀ (t : ℕ) (ht : t ≤ N_tot), τ₀ ≤ t →
      ∑ k ∈ Sᶜ, vanillaSoftmax (logits (prefixStochTraj step θ₀ ω t ht)) k ≤
        (((C - S.card : ℕ) : ℝ) / (S.card : ℝ)) * Real.exp (-γ_lo) ∧
      (logits (prefixStochTraj step θ₀ ω t ht) y -
          logits (prefixStochTraj step θ₀ ω t ht) y' ≤ γ₁ →
        1 / (1 + Real.exp γ₁) ≤
          1 - vanillaSoftmax (logits (prefixStochTraj step θ₀ ω t ht)) y)) ∧
    (∃ (τ₁ : ℕ) (hτ₁ : τ₁ ≤ N_tot),
      τ₀ ≤ τ₁ ∧ γ₁ ≤ fineMargin (prefixStochTraj step θ₀ ω τ₁ hτ₁))) ∧
  (∀ (t : ℕ) (ht : t < N_tot),
    let θ_t := prefixStochTraj step θ₀ ω t (Nat.le_of_lt ht)
    let θ_next := prefixStochTraj step θ₀ ω (t + 1) (Nat.succ_le_of_lt ht)
    let q_t := unitQ t θ_t (ω ⟨t, ht⟩)
    ‖unitW θ_t‖ ^ 2 < (unitA θ_t) ^ 2 → q_t ≠ 0 →
      η ^ 2 * ((unitA θ_t) ^ 2 - ‖unitW θ_t‖ ^ 2) * ‖q_t‖ ^ 2 ≤
        unitImbalance (unitW θ_next) (unitA θ_next) - unitImbalance (unitW θ_t) (unitA θ_t) ∧
      0 < unitImbalance (unitW θ_next) (unitA θ_next) - unitImbalance (unitW θ_t) (unitA θ_t)) ∧
  (∀ (t : ℕ) (ht : t ≤ N_tot), noisyMargin (prefixStochTraj step θ₀ ω t ht) < 0)

/-- The unified single-trajectory good event `JointMultistageGoodEvent` as a `Finset`. -/
def JointMultistageGoodEvent
    {Θ E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n m_b C T₀ N_tot : ℕ} (hT₀ : T₀ ≤ N_tot)
    (step : ℕ → Θ → (Fin m_b → Fin n) → Θ) (θ₀ : Θ)
    (S : Finset (Fin C)) (y y' : Fin C)
    (logits : Θ → Fin C → ℝ) (coarseMargin fineMargin noisyMargin : Θ → ℝ)
    (unitW : Θ → E) (unitA : Θ → ℝ) (unitQ : ℕ → Θ → (Fin m_b → Fin n) → E)
    (η γ₀ γ_lo γ₁ : ℝ) : Finset (Fin N_tot → (Fin m_b → Fin n)) :=
  Finset.univ.filter (JointMultistageTrajectoryPred hT₀ step θ₀ S y y' logits
    coarseMargin fineMargin noisyMargin unitW unitA unitQ η γ₀ γ_lo γ₁)

/-- Phase 0 → Stage 0 hitting failure event on `Fin N_tot → (Fin m_b → Fin n)`. -/
def Stage0HitFailEvent {Θ : Type*} {n m_b T₀ N_tot : ℕ} (hT₀ : T₀ ≤ N_tot)
    (step : ℕ → Θ → (Fin m_b → Fin n) → Θ) (θ₀ : Θ) (coarseMargin : Θ → ℝ) (γ₀ : ℝ) :
    Finset (Fin N_tot → (Fin m_b → Fin n)) :=
  Finset.univ.filter fun ω =>
    ¬ ∃ (τ₀ : ℕ) (hτ₀ : τ₀ ≤ T₀),
      γ₀ ≤ coarseMargin (prefixStochTraj step θ₀ ω τ₀ (le_trans hτ₀ hT₀))

/-- Stage 0 barrier retention breach event on `[τ₀, N_tot]` outside `E_cap`. -/
def Stage0RetentionFailEvent {Θ : Type*} {n m_b T₀ N_tot : ℕ} (hT₀ : T₀ ≤ N_tot)
    (step : ℕ → Θ → (Fin m_b → Fin n) → Θ) (θ₀ : Θ) (coarseMargin : Θ → ℝ)
    (γ₀ γ_lo : ℝ) (E_cap : Finset (Fin N_tot → (Fin m_b → Fin n))) :
    Finset (Fin N_tot → (Fin m_b → Fin n)) :=
  Finset.univ.filter fun ω =>
    ω ∉ E_cap ∧ ∃ (τ₀ : ℕ) (hτ₀ : τ₀ ≤ T₀),
      γ₀ ≤ coarseMargin (prefixStochTraj step θ₀ ω τ₀ (le_trans hτ₀ hT₀)) ∧
      ∃ (t : ℕ) (ht : t ≤ N_tot), τ₀ ≤ t ∧
        coarseMargin (prefixStochTraj step θ₀ ω t ht) < γ_lo

/-- Stage 1 fine hitting failure event after Stage 0 retention outside `E_cap`. -/
def Stage1HitFailEvent {Θ : Type*} {n m_b T₀ N_tot : ℕ} (hT₀ : T₀ ≤ N_tot)
    (step : ℕ → Θ → (Fin m_b → Fin n) → Θ) (θ₀ : Θ)
    (coarseMargin fineMargin : Θ → ℝ) (γ₀ γ_lo γ₁ : ℝ)
    (E_cap : Finset (Fin N_tot → (Fin m_b → Fin n))) :
    Finset (Fin N_tot → (Fin m_b → Fin n)) :=
  Finset.univ.filter fun ω =>
    ω ∉ E_cap ∧ ∃ (τ₀ : ℕ) (hτ₀ : τ₀ ≤ T₀),
      γ₀ ≤ coarseMargin (prefixStochTraj step θ₀ ω τ₀ (le_trans hτ₀ hT₀)) ∧
      (∀ (t : ℕ) (ht : t ≤ N_tot), τ₀ ≤ t →
        γ_lo ≤ coarseMargin (prefixStochTraj step θ₀ ω t ht)) ∧
      ¬ ∃ (τ₁ : ℕ) (hτ₁ : τ₁ ≤ N_tot),
        τ₀ ≤ τ₁ ∧ γ₁ ≤ fineMargin (prefixStochTraj step θ₀ ω τ₁ hτ₁)

/-- Horizon-wide noise memorization failure event on `[0, N_tot]` outside `E_cap`. -/
def NoisyMemFailEvent {Θ : Type*} {n m_b N_tot : ℕ}
    (step : ℕ → Θ → (Fin m_b → Fin n) → Θ) (θ₀ : Θ) (noisyMargin : Θ → ℝ)
    (E_cap : Finset (Fin N_tot → (Fin m_b → Fin n))) :
    Finset (Fin N_tot → (Fin m_b → Fin n)) :=
  Finset.univ.filter fun ω =>
    ω ∉ E_cap ∧ ∃ (t : ℕ) (ht : t ≤ N_tot), 0 ≤ noisyMargin (prefixStochTraj step θ₀ ω t ht)

/-! ## Section 4: Theorem II.1 — Unified Single-Trajectory Multistage CE Condensation -/

/-- **Theorem II.1 (`unified_single_trajectory_multistage_ce_condensation`)**:
Under `TwoStageClusterValleySpec`, vertically chains Phase 0 → Stage 0 hitting, Stage 0 barrier
retention, CE coarse saturation release, Stage 1 fine hitting, readout-heavy active imbalance recovery,
and noise non-memorization along ONE stochastic trajectory `ω : Fin N_tot → (Fin m_b → Fin n)`,
proving:
1. `1 - (δ_S0 + δ_ret + δ_cap + δ_S1 + δ_noise) ≤ ∑ ω ∈ JointMultistageGoodEvent ..., P_tot ω`,
2. Derived Phase-0 coarse drift positivity `11 / 1152 ≤ μ_P0`,
3. Derived initial readout-heavy recovery readiness `∀ c j, ‖w₀ c j‖² < (a₀ c j)²`. -/
theorem unified_single_trajectory_multistage_ce_condensation
    {Θ E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {d n m_b C T₀ N_tot : ℕ} {hd : 4 ≤ d} {hn : 16 ≤ n} (hT₀ : T₀ ≤ N_tot)
    {x : Fin n → EuclideanSpace ℝ (Fin d)} {y_dat : Fin n → Fin 3}
    {part : Fin n → Fin 4} {e : Fin 4 → EuclideanSpace ℝ (Fin d)}
    {w₀ : Fin 3 → Fin 2 → EuclideanSpace ℝ (Fin d)} {a₀ : Fin 3 → Fin 2 → ℝ}
    {R_x α ε_cl r_id γ₀ σ_a σ_w η γ_lo γ₁ : ℝ}
    (hSpec : TwoStageClusterValleySpec d n m_b hd hn x y_dat part e w₀ a₀ R_x α ε_cl r_id γ₀ σ_a σ_w η)
    (step : ℕ → Θ → (Fin m_b → Fin n) → Θ) (θ₀ : Θ)
    (S : Finset (Fin C)) (hS_ne : S.Nonempty) (y y' : Fin C) (hy_ne : y' ≠ y)
    (logits : Θ → Fin C → ℝ) (coarseMargin fineMargin noisyMargin : Θ → ℝ)
    (unitW : Θ → E) (unitA : Θ → ℝ) (unitQ : ℕ → Θ → (Fin m_b → Fin n) → E)
    (hcoarse_to_logits : ∀ θ : Θ, γ_lo ≤ coarseMargin θ →
      ∀ c ∈ S, ∀ k ∉ S, γ_lo ≤ logits θ c - logits θ k)
    (hStepActive : ∀ (t : ℕ) (θ : Θ) (B : Fin m_b → Fin n),
      t < N_tot → ‖unitW θ‖ ^ 2 < (unitA θ) ^ 2 → unitQ t θ B ≠ 0 →
        unitW (step t θ B) = unitW θ - η • (unitA θ • unitQ t θ B) ∧
        unitA (step t θ B) = unitA θ - η * inner ℝ (unitW θ) (unitQ t θ B))
    (E_cap : Finset (Fin N_tot → (Fin m_b → Fin n)))
    {δ_S0 δ_ret δ_cap δ_S1 δ_noise : ℝ}
    (hδ_S0 : ∑ ω ∈ Stage0HitFailEvent hT₀ step θ₀ coarseMargin γ₀,
      prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot ω ≤ δ_S0)
    (hδ_ret : ∑ ω ∈ Stage0RetentionFailEvent hT₀ step θ₀ coarseMargin γ₀ γ_lo E_cap,
      prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot ω ≤ δ_ret)
    (hδ_cap : ∑ ω ∈ E_cap, prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot ω ≤ δ_cap)
    (hδ_S1 : ∑ ω ∈ Stage1HitFailEvent hT₀ step θ₀ coarseMargin fineMargin γ₀ γ_lo γ₁ E_cap,
      prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot ω ≤ δ_S1)
    (hδ_noise : ∑ ω ∈ NoisyMemFailEvent step θ₀ noisyMargin E_cap,
      prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot ω ≤ δ_noise) :
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot
    let G := JointMultistageGoodEvent hT₀ step θ₀ S y y' logits
      coarseMargin fineMargin noisyMargin unitW unitA unitQ η γ₀ γ_lo γ₁
    (1 - (δ_S0 + δ_ret + δ_cap + δ_S1 + δ_noise) ≤ ∑ ω ∈ G, P_tot ω) ∧
    ((11 / 1152 : ℝ) ≤ (7 / 24) * pMin n part - (1 / 2) * (1 / 16) - ε_cl) ∧
    (∀ (c : Fin 3) (j : Fin 2), ‖w₀ c j‖ ^ 2 < (a₀ c j) ^ 2) := by
  intro P_tot G
  obtain ⟨⟨_, _, hη⟩, hdrift, hheavy, hP_nn, hP_sum⟩ :=
    twoStageClusterSpec_derived_primitives (N_tot := N_tot) hSpec
  refine ⟨?_, hdrift, hheavy⟩
  apply prob_good_ge_one_sub_five_tails P_tot hP_nn hP_sum G _ _ E_cap _ _
    hδ_S0 hδ_ret hδ_cap hδ_S1 hδ_noise
  intro ω hnotS0 hnotRet hnotCap hnotS1 hnotNoise
  dsimp only [G, JointMultistageGoodEvent, JointMultistageTrajectoryPred]
  rw [Finset.mem_filter]
  refine ⟨Finset.mem_univ ω, ?_, ?_, ?_⟩
  · have hhit0 : ∃ (τ₀ : ℕ) (hτ₀ : τ₀ ≤ T₀),
        γ₀ ≤ coarseMargin (prefixStochTraj step θ₀ ω τ₀ (le_trans hτ₀ hT₀)) := by
      by_contra hno
      exact hnotS0 (Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hno⟩)
    obtain ⟨τ₀, hτ₀, hγ₀⟩ := hhit0
    have hret : ∀ (t : ℕ) (ht : t ≤ N_tot), τ₀ ≤ t →
        γ_lo ≤ coarseMargin (prefixStochTraj step θ₀ ω t ht) := by
      intro t ht hle
      by_contra hlt
      exact hnotRet (Finset.mem_filter.mpr
        ⟨Finset.mem_univ ω, hnotCap, τ₀, hτ₀, hγ₀, t, ht, hle, not_le.mp hlt⟩)
    have hce : ∀ (t : ℕ) (ht : t ≤ N_tot), τ₀ ≤ t →
        ∑ k ∈ Sᶜ, vanillaSoftmax (logits (prefixStochTraj step θ₀ ω t ht)) k ≤
          (((C - S.card : ℕ) : ℝ) / (S.card : ℝ)) * Real.exp (-γ_lo) ∧
        (logits (prefixStochTraj step θ₀ ω t ht) y -
            logits (prefixStochTraj step θ₀ ω t ht) y' ≤ γ₁ →
          1 / (1 + Real.exp γ₁) ≤
            1 - vanillaSoftmax (logits (prefixStochTraj step θ₀ ω t ht)) y) := by
      intro t ht hle
      have hlog_margin := hcoarse_to_logits (prefixStochTraj step θ₀ ω t ht) (hret t ht hle)
      exact ⟨ce_coarse_saturation_tail_superclass S _ hS_ne hlog_margin,
        fun hfine => ce_unsplit_sibling_residual_ge _ hy_ne hfine⟩
    have hhit1 : ∃ (τ₁ : ℕ) (hτ₁ : τ₁ ≤ N_tot),
        τ₀ ≤ τ₁ ∧ γ₁ ≤ fineMargin (prefixStochTraj step θ₀ ω τ₁ hτ₁) := by
      by_contra hno1
      exact hnotS1 (Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hnotCap, τ₀, hτ₀, hγ₀, hret, hno1⟩)
    exact ⟨τ₀, hτ₀, hγ₀, hret, hce, hhit1⟩
  · intro t ht
    dsimp only
    intro hrh hq
    set θ_t := prefixStochTraj step θ₀ ω t (Nat.le_of_lt ht)
    set B_t := ω ⟨t, ht⟩
    obtain ⟨hW_step, hA_step⟩ := hStepActive t θ_t B_t ht hrh hq
    have hnext_eq : prefixStochTraj step θ₀ ω (t + 1) (Nat.succ_le_of_lt ht) = step t θ_t B_t := rfl
    rw [hnext_eq, hW_step, hA_step]
    unfold unitImbalance
    exact ⟨relu_readout_heavy_uniform_recovery (unitW θ_t) (unitQ t θ_t B_t) (unitA θ_t) η,
      relu_readout_heavy_strict_recovery (unitW θ_t) (unitQ t θ_t B_t) (unitA θ_t) η hrh hη.ne' hq⟩
  · intro t ht
    by_contra hmem
    exact hnotNoise (Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hnotCap, t, ht, not_lt.mp hmem⟩)

/-! ## Section 5: Crisp Single-Trajectory Implication & AM-GM Retention Specialization -/

/-- **Crisp Single-Trajectory Implication (`jointMultistageGoodEvent_realizes_vertical_chain`)**:
Every `ω ∈ JointMultistageGoodEvent` simultaneously realizes the full vertical chain
`0 ≤ τ₀ ≤ τ₁ ≤ N_tot` with CE release, Stage-0 retention, readout-heavy active recovery, and
horizon-wide noise non-memorization. -/
theorem jointMultistageGoodEvent_realizes_vertical_chain
    {Θ E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n m_b C T₀ N_tot : ℕ} (hT₀ : T₀ ≤ N_tot)
    (step : ℕ → Θ → (Fin m_b → Fin n) → Θ) (θ₀ : Θ)
    (S : Finset (Fin C)) (y y' : Fin C)
    (logits : Θ → Fin C → ℝ) (coarseMargin fineMargin noisyMargin : Θ → ℝ)
    (unitW : Θ → E) (unitA : Θ → ℝ) (unitQ : ℕ → Θ → (Fin m_b → Fin n) → E)
    (η γ₀ γ_lo γ₁ : ℝ) (ω : Fin N_tot → (Fin m_b → Fin n))
    (hω : ω ∈ JointMultistageGoodEvent hT₀ step θ₀ S y y' logits
      coarseMargin fineMargin noisyMargin unitW unitA unitQ η γ₀ γ_lo γ₁) :
    ∃ (τ₀ τ₁ : ℕ) (hτ₀ : τ₀ ≤ T₀) (hτ₁ : τ₁ ≤ N_tot),
      0 ≤ τ₀ ∧ τ₀ ≤ τ₁ ∧
      γ₀ ≤ coarseMargin (prefixStochTraj step θ₀ ω τ₀ (le_trans hτ₀ hT₀)) ∧
      γ₁ ≤ fineMargin (prefixStochTraj step θ₀ ω τ₁ hτ₁) ∧
      (∀ (t : ℕ) (ht : t ≤ N_tot), τ₀ ≤ t →
        γ_lo ≤ coarseMargin (prefixStochTraj step θ₀ ω t ht) ∧
        ∑ k ∈ Sᶜ, vanillaSoftmax (logits (prefixStochTraj step θ₀ ω t ht)) k ≤
          (((C - S.card : ℕ) : ℝ) / (S.card : ℝ)) * Real.exp (-γ_lo) ∧
        (logits (prefixStochTraj step θ₀ ω t ht) y -
            logits (prefixStochTraj step θ₀ ω t ht) y' ≤ γ₁ →
          1 / (1 + Real.exp γ₁) ≤
            1 - vanillaSoftmax (logits (prefixStochTraj step θ₀ ω t ht)) y)) ∧
      (∀ (t : ℕ) (ht : t < N_tot),
        let θ_t := prefixStochTraj step θ₀ ω t (Nat.le_of_lt ht)
        let θ_next := prefixStochTraj step θ₀ ω (t + 1) (Nat.succ_le_of_lt ht)
        let q_t := unitQ t θ_t (ω ⟨t, ht⟩)
        ‖unitW θ_t‖ ^ 2 < (unitA θ_t) ^ 2 → q_t ≠ 0 →
          η ^ 2 * ((unitA θ_t) ^ 2 - ‖unitW θ_t‖ ^ 2) * ‖q_t‖ ^ 2 ≤
            unitImbalance (unitW θ_next) (unitA θ_next) - unitImbalance (unitW θ_t) (unitA θ_t) ∧
          0 < unitImbalance (unitW θ_next) (unitA θ_next) - unitImbalance (unitW θ_t) (unitA θ_t)) ∧
      (∀ (t : ℕ) (ht : t ≤ N_tot), noisyMargin (prefixStochTraj step θ₀ ω t ht) < 0) := by
  dsimp only [JointMultistageGoodEvent, JointMultistageTrajectoryPred] at hω
  rcases (Finset.mem_filter.mp hω).2 with ⟨⟨τ₀, hτ₀, hγ₀, hret, hce, ⟨τ₁, hτ₁, hτ₀₁, hγ₁⟩⟩, hEngB, hnoise⟩
  exact ⟨τ₀, τ₁, hτ₀, hτ₁, Nat.zero_le τ₀, hτ₀₁, hγ₀, hγ₁,
    fun t ht hle => ⟨hret t ht hle, (hce t ht hle).1, (hce t ht hle).2⟩, hEngB, hnoise⟩

/-- **AM-GM Barrier-Retention Specialization of Theorem II.1**:
Discharges `δ_ret` directly from `stage_am_gm_barrier_retention` (`Paper.Derived.StageDriftDerivation`)
with buffer level `γ_lo = M_buf / 2`. -/
theorem unified_single_trajectory_with_am_gm_retention
    {Θ E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {d n m_b C T₀ N_tot : ℕ} {hd : 4 ≤ d} {hn : 16 ≤ n} (hT₀ : T₀ ≤ N_tot)
    {x : Fin n → EuclideanSpace ℝ (Fin d)} {y_dat : Fin n → Fin 3}
    {part : Fin n → Fin 4} {e : Fin 4 → EuclideanSpace ℝ (Fin d)}
    {w₀ : Fin 3 → Fin 2 → EuclideanSpace ℝ (Fin d)} {a₀ : Fin 3 → Fin 2 → ℝ}
    {R_x α ε_cl r_id γ₀ σ_a σ_w η M_buf μ_ret G_m G_step γ₁ : ℝ}
    (hSpec : TwoStageClusterValleySpec d n m_b hd hn x y_dat part e w₀ a₀ R_x α ε_cl r_id γ₀ σ_a σ_w η)
    (step : ℕ → Θ → (Fin m_b → Fin n) → Θ) (θ₀ : Θ)
    (S : Finset (Fin C)) (hS_ne : S.Nonempty) (y y' : Fin C) (hy_ne : y' ≠ y)
    (logits : Θ → Fin C → ℝ) (coarseMargin fineMargin noisyMargin : Θ → ℝ)
    (InReg : Θ → Prop)
    (unitW : Θ → E) (unitA : Θ → ℝ) (unitQ : ℕ → Θ → (Fin m_b → Fin n) → E)
    (hM : 0 < M_buf) (hM_le_γ₀ : M_buf ≤ γ₀) (hμ : 0 < μ_ret) (hG_m : 0 < G_m)
    (hstep_quarter : η * G_step ≤ M_buf / 4)
    (hcross_lb : ∀ (k : ℕ) (θ : Θ) (B : Fin m_b → Fin n),
      k < N_tot → InReg θ → M_buf ≤ coarseMargin θ → coarseMargin (step k θ B) < M_buf →
        M_buf - η * G_step ≤ coarseMargin (step k θ B))
    (haffine_lb : ∀ (k : ℕ) (θ : Θ), k < N_tot → InReg θ → coarseMargin θ < M_buf →
      ∃ (X : Fin n → ℝ) (c_curv : ℝ), (∀ u : Fin n, |X u| ≤ η * G_m) ∧
        (∀ B : Fin m_b → Fin n,
          (m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r) - c_curv ≤ coarseMargin (step k θ B) - coarseMargin θ) ∧
        η * μ_ret ≤ ((n : ℝ)⁻¹ * ∑ u : Fin n, X u) - c_curv)
    (hcoarse_to_logits : ∀ θ : Θ, M_buf / 2 ≤ coarseMargin θ →
      ∀ c ∈ S, ∀ k ∉ S, M_buf / 2 ≤ logits θ c - logits θ k)
    (hStepActive : ∀ (t : ℕ) (θ : Θ) (B : Fin m_b → Fin n),
      t < N_tot → ‖unitW θ‖ ^ 2 < (unitA θ) ^ 2 → unitQ t θ B ≠ 0 →
        unitW (step t θ B) = unitW θ - η • (unitA θ • unitQ t θ B) ∧
        unitA (step t θ B) = unitA θ - η * inner ℝ (unitW θ) (unitQ t θ B))
    {δ_S0 δ_cap δ_S1 δ_noise : ℝ}
    (hδ_S0 : ∑ ω ∈ Stage0HitFailEvent hT₀ step θ₀ coarseMargin γ₀,
      prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot ω ≤ δ_S0)
    (hδ_cap : ∑ ω ∈ Finset.univ.filter (fun ω : Fin N_tot → (Fin m_b → Fin n) =>
        ¬ ∀ (t : ℕ) (ht : t ≤ N_tot), InReg (prefixStochTraj step θ₀ ω t ht)),
      prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot ω ≤ δ_cap)
    (hδ_S1 : ∑ ω ∈ Stage1HitFailEvent hT₀ step θ₀ coarseMargin fineMargin γ₀ (M_buf / 2) γ₁
        (Finset.univ.filter fun ω => ¬ ∀ (t : ℕ) (ht : t ≤ N_tot), InReg (prefixStochTraj step θ₀ ω t ht)),
      prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot ω ≤ δ_S1)
    (hδ_noise : ∑ ω ∈ NoisyMemFailEvent step θ₀ noisyMargin
        (Finset.univ.filter fun ω => ¬ ∀ (t : ℕ) (ht : t ≤ N_tot), InReg (prefixStochTraj step θ₀ ω t ht)),
      prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot ω ≤ δ_noise) :
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n m_b) N_tot
    let δ_ret := ((N_tot : ℝ) ^ 2 / 2) *
      Real.exp (-((m_b : ℝ) * μ_ret * M_buf / (2 * η * G_m ^ 2)))
    let G := JointMultistageGoodEvent hT₀ step θ₀ S y y' logits
      coarseMargin fineMargin noisyMargin unitW unitA unitQ η γ₀ (M_buf / 2) γ₁
    1 - (δ_S0 + δ_ret + δ_cap + δ_S1 + δ_noise) ≤ ∑ ω ∈ G, P_tot ω := by
  intro P_tot δ_ret G
  obtain ⟨⟨hn_pos, hm, hη⟩, _, _, hP_nn, _⟩ :=
    twoStageClusterSpec_derived_primitives (N_tot := N_tot) hSpec
  let E_cap : Finset (Fin N_tot → (Fin m_b → Fin n)) :=
    Finset.univ.filter fun ω => ¬ ∀ (t : ℕ) (ht : t ≤ N_tot), InReg (prefixStochTraj step θ₀ ω t ht)
  have hret_bound := stage_am_gm_barrier_retention hn_pos hm step θ₀ coarseMargin InReg
    hM hM_le_γ₀ hμ hη hG_m hstep_quarter hcross_lb haffine_lb
  dsimp only at hret_bound
  have hδ_ret : ∑ ω ∈ Stage0RetentionFailEvent hT₀ step θ₀ coarseMargin γ₀ (M_buf / 2) E_cap,
      P_tot ω ≤ δ_ret := by
    refine le_trans (Finset.sum_le_sum_of_subset_of_nonneg ?_ fun ω _ _ => hP_nn ω) hret_bound
    intro ω hω
    dsimp only [Stage0RetentionFailEvent] at hω
    rcases (Finset.mem_filter.mp hω).2 with ⟨hnc, τ₀, hτ₀, hγ₀, t, ht, hle, hlt⟩
    have hreg : ∀ (u : ℕ) (hu : u ≤ N_tot), InReg (prefixStochTraj step θ₀ ω u hu) := by
      simpa [E_cap] using hnc
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hreg,
      τ₀, le_trans hτ₀ hT₀, hγ₀, t, ht, hle, le_of_lt hlt⟩
  exact (unified_single_trajectory_multistage_ce_condensation hT₀ hSpec step θ₀ S hS_ne y y' hy_ne
    logits coarseMargin fineMargin noisyMargin unitW unitA unitQ hcoarse_to_logits hStepActive
    E_cap hδ_S0 hδ_ret hδ_cap hδ_S1 hδ_noise).1

end
end
end
end Paper.CoherentFitting
