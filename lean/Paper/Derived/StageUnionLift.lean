module

public import Paper.Derived.NoisyAzumaTail
import Mathlib.Tactic

/-!
# Paper.Derived.StageUnionLift — Layer 2b.3a: Coordinate-Slice Lifts & Joint Union Bound

Coordinate-slice product-measure lifts, stage hitting and retention bounds, and the joint
K-stage trajectory residence and non-memorization union bound.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Coordinate-slice equivalence decomposing `[0, T_tot)` into stage-`s` prefix `[0, T_s)`,
active stage `[T_s, T_s + N_s)`, and tail `[T_s + N_s, T_tot)`. -/
private def splitStageEquiv (Ω : Type*) {T_s N_s T_tot : ℕ} (hle : T_s + N_s ≤ T_tot) :
    (Fin T_s → Ω) × (Fin N_s → Ω) × (Fin (T_tot - (T_s + N_s)) → Ω) ≃ (Fin T_tot → Ω) where
  toFun x i :=
    if h1 : i.val < T_s then x.1 ⟨i.val, h1⟩
    else if h2 : i.val < T_s + N_s then x.2.1 ⟨i.val - T_s, by omega⟩
    else x.2.2 ⟨i.val - (T_s + N_s), by omega⟩
  invFun ω :=
    (fun i => ω ⟨i.val, by omega⟩,
      fun k => ω ⟨T_s + k.val, by omega⟩,
      fun r => ω ⟨T_s + N_s + r.val, by omega⟩)
  left_inv := by
    rintro ⟨ω_pre, ω_mid, ω_post⟩
    ext i
    · simp only [Fin.isLt, ↓reduceDIte, Fin.eta]
    · have h1 : ¬ T_s + i.val < T_s := by omega
      have h2 : T_s + i.val < T_s + N_s := by omega
      simp only [h1, h2, ↓reduceDIte, Nat.add_sub_cancel_left, Fin.eta]
    · have h1 : ¬ T_s + N_s + i.val < T_s := by omega
      have h2 : ¬ T_s + N_s + i.val < T_s + N_s := by omega
      simp only [h1, h2, ↓reduceDIte, Nat.add_sub_cancel_left, Fin.eta]
  right_inv := by
    intro ω
    funext i
    by_cases h1 : i.val < T_s
    · simp only [h1, ↓reduceDIte]
    · by_cases h2 : i.val < T_s + N_s
      · simp only [h1, h2, ↓reduceDIte]
        congr 1; ext; dsimp; omega
      · simp only [h1, h2, ↓reduceDIte]
        congr 1; ext; dsimp; omega

private lemma prefixStochTraj_splitStageEquiv_pre
    {setting : VanillaSetting} {T_s N_s T_tot : ℕ} (hle : T_s + N_s ≤ T_tot)
    (θ₀ : VanillaParams setting.model)
    (ω_pre : Fin T_s → (Fin setting.opt.batchSize → Fin setting.data.n_samples))
    (ω_mid : Fin N_s → (Fin setting.opt.batchSize → Fin setting.data.n_samples))
    (ω_post : Fin (T_tot - (T_s + N_s)) → (Fin setting.opt.batchSize → Fin setting.data.n_samples)) :
    ∀ (t : ℕ) (ht : t ≤ T_s),
      prefixStochTraj (vanillaStochStep setting) θ₀
        (splitStageEquiv _ hle (ω_pre, ω_mid, ω_post)) t (le_trans ht (by omega)) =
        prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht := by
  intro t
  induction t with
  | zero =>
    intro _
    rfl
  | succ t ih =>
    intro ht1
    have ht_le : t ≤ T_s := Nat.le_of_succ_le ht1
    have ht_lt : t < T_s := Nat.lt_of_succ_le ht1
    dsimp [prefixStochTraj]
    rw [ih ht_le]
    dsimp [splitStageEquiv]
    simp only [ht_lt, ↓reduceDIte]

private lemma prefixStochTraj_splitStageEquiv_mid
    {setting : VanillaSetting} {T_s N_s T_tot : ℕ} (hle : T_s + N_s ≤ T_tot)
    (θ₀ : VanillaParams setting.model)
    (ω_pre : Fin T_s → (Fin setting.opt.batchSize → Fin setting.data.n_samples))
    (ω_mid : Fin N_s → (Fin setting.opt.batchSize → Fin setting.data.n_samples))
    (ω_post : Fin (T_tot - (T_s + N_s)) → (Fin setting.opt.batchSize → Fin setting.data.n_samples)) :
    ∀ (k : ℕ) (hk : k ≤ N_s),
      prefixStochTraj (vanillaStochStep setting) θ₀
        (splitStageEquiv _ hle (ω_pre, ω_mid, ω_post)) (T_s + k) (by omega) =
        prefixStochTraj (vanillaStochStep setting)
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre T_s le_rfl) ω_mid k hk := by
  intro k
  induction k with
  | zero =>
    intro _
    exact prefixStochTraj_splitStageEquiv_pre hle θ₀ ω_pre ω_mid ω_post T_s le_rfl
  | succ k ih =>
    intro hk1
    have hk_le : k ≤ N_s := Nat.le_of_succ_le hk1
    have ihk := ih hk_le
    dsimp [prefixStochTraj]
    have hprev :
        prefixStochTraj (vanillaStochStep setting) θ₀
          (splitStageEquiv _ hle (ω_pre, ω_mid, ω_post)) (T_s + k)
          (Nat.le_of_succ_le (by omega : T_s + (k + 1) ≤ T_tot)) =
          prefixStochTraj (vanillaStochStep setting)
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre T_s le_rfl) ω_mid k hk_le :=
      ihk
    have h1 : ¬ T_s + k < T_s := by omega
    have h2 : T_s + k < T_s + N_s := by omega
    have hbatch :
        splitStageEquiv _ hle (ω_pre, ω_mid, ω_post)
          ⟨T_s + k, Nat.lt_of_succ_le (by omega : T_s + (k + 1) ≤ T_tot)⟩ =
          ω_mid ⟨k, Nat.lt_of_succ_le hk1⟩ := by
      dsimp [splitStageEquiv]
      simp only [h1, h2, ↓reduceDIte, Nat.add_sub_cancel_left]
    change vanillaCESGDStep setting _ _ = vanillaCESGDStep setting _ _
    rw [hprev, hbatch]

/-- Finite-probability `K`-stage + noisy union bound over an arbitrary finite event space. -/
lemma finite_prob_joint_union_bound
    {Ω_tot : Type*} [Fintype Ω_tot] [DecidableEq Ω_tot]
    {K : ℕ} (P : Ω_tot → ℝ)
    (hP_nn : ∀ ω : Ω_tot, 0 ≤ P ω)
    (hP_sum : ∑ ω : Ω_tot, P ω = 1)
    (fail_stage : Fin K → Finset Ω_tot)
    (fail_noisy : Finset Ω_tot)
    {δ_stage δ_noisy : ℝ}
    (hfail_stage : ∀ s : Fin K, ∑ ω ∈ fail_stage s, P ω ≤ δ_stage)
    (hfail_noisy : ∑ ω ∈ fail_noisy, P ω ≤ δ_noisy) :
    1 - ((K : ℝ) * δ_stage + δ_noisy) ≤
      ∑ ω ∈ Finset.univ \ (fail_noisy ∪ Finset.univ.biUnion fail_stage), P ω := by
  let bad := fail_noisy ∪ Finset.univ.biUnion fail_stage
  let good := Finset.univ \ bad
  have hpt : ∀ ω ∈ bad,
      P ω ≤ (if ω ∈ fail_noisy then P ω else 0) +
        ∑ s : Fin K, (if ω ∈ fail_stage s then P ω else 0) := by
    intro ω hω
    have hsum_nn : 0 ≤ ∑ s : Fin K, (if ω ∈ fail_stage s then P ω else 0) :=
      Finset.sum_nonneg fun s _ => by split_ifs <;> [exact hP_nn ω; norm_num]
    rcases Finset.mem_union.mp hω with h_n | h_st
    · simp only [h_n, ↓reduceIte]
      linarith
    · obtain ⟨s, _, hωs⟩ := Finset.mem_biUnion.mp h_st
      have hsingle : P ω ≤ ∑ s' : Fin K, (if ω ∈ fail_stage s' then P ω else 0) := by
        calc P ω
            = (if ω ∈ fail_stage s then P ω else 0) := by simp [hωs]
          _ ≤ ∑ s' : Fin K, (if ω ∈ fail_stage s' then P ω else 0) :=
              Finset.single_le_sum
                (f := fun s' : Fin K => if ω ∈ fail_stage s' then P ω else 0)
                (fun s' _ => by split_ifs <;> [exact hP_nn ω; norm_num]) (Finset.mem_univ s)
      have hn_nn : 0 ≤ (if ω ∈ fail_noisy then P ω else 0) := by
        split_ifs <;> [exact hP_nn ω; norm_num]
      linarith
  have hbad_le : ∑ ω ∈ bad, P ω ≤ (K : ℝ) * δ_stage + δ_noisy := by
    have h1 : ∑ ω ∈ bad, P ω ≤
        ∑ ω : Ω_tot, ((if ω ∈ fail_noisy then P ω else 0) +
          ∑ s : Fin K, (if ω ∈ fail_stage s then P ω else 0)) := by
      calc ∑ ω ∈ bad, P ω
          ≤ ∑ ω ∈ bad, ((if ω ∈ fail_noisy then P ω else 0) +
              ∑ s : Fin K, (if ω ∈ fail_stage s then P ω else 0)) :=
            Finset.sum_le_sum hpt
        _ ≤ ∑ ω : Ω_tot, ((if ω ∈ fail_noisy then P ω else 0) +
              ∑ s : Fin K, (if ω ∈ fail_stage s then P ω else 0)) :=
            Finset.sum_le_univ_sum_of_nonneg fun ω => by
              have h_a : 0 ≤ (if ω ∈ fail_noisy then P ω else 0) := by
                split_ifs <;> [exact hP_nn ω; norm_num]
              have h_b : 0 ≤ ∑ s : Fin K, (if ω ∈ fail_stage s then P ω else 0) :=
                Finset.sum_nonneg fun s _ => by split_ifs <;> [exact hP_nn ω; norm_num]
              linarith
    rw [Finset.sum_add_distrib, Finset.sum_comm] at h1
    have h_noisy_eq :
        (∑ ω : Ω_tot, if ω ∈ fail_noisy then P ω else 0) = ∑ ω ∈ fail_noisy, P ω := by
      rw [← Finset.sum_filter]
      congr 1
      ext ω; simp
    have h_stage_eq : ∀ s : Fin K,
        (∑ ω : Ω_tot, if ω ∈ fail_stage s then P ω else 0) = ∑ ω ∈ fail_stage s, P ω := by
      intro s
      rw [← Finset.sum_filter]
      congr 1
      ext ω; simp
    simp_rw [h_noisy_eq, h_stage_eq] at h1
    have h_stages_le : (∑ s : Fin K, ∑ ω ∈ fail_stage s, P ω) ≤ (K : ℝ) * δ_stage := by
      calc (∑ s : Fin K, ∑ ω ∈ fail_stage s, P ω)
          ≤ ∑ _s : Fin K, δ_stage := Finset.sum_le_sum fun s _ => hfail_stage s
        _ = (K : ℝ) * δ_stage := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    linarith
  have hsplit_sum : ∑ ω ∈ good, P ω + ∑ ω ∈ bad, P ω = 1 := by
    dsimp [good]
    rw [Finset.sum_sdiff (Finset.subset_univ bad), hP_sum]
  linarith

/-- **Trajectory First-Exit Tube Residence (`N_s` Horizon) & Joint `K`-Stage + Noisy Union Bound**:
1. **Non-collapsing first-exit tube propagation (`∀ t ≤ N_s`)**: when initial orthogonal-complement
   distance satisfies `‖orthComplProj U_s (θ_seq 0)‖ ≤ δ₀`, tube-conditioned 1-step transverse
   leakage satisfies `‖orthComplProj U_s (θ_seq (t + 1))‖ ≤ ‖orthComplProj U_s (θ_seq t)‖ + η_leak`
   whenever `‖orthComplProj U_s (θ_seq t)‖ ≤ δ_tube`, and `δ₀ + (N_s : ℝ) * η_leak ≤ δ_tube`
   (`0 ≤ η_leak`), the trajectory `θ_seq t` stays inside `Tube(U_s, δ_tube)` for **all** `t ≤ N_s`
   (so the tube first-exit horizon satisfies `N_s ≤ τ_exit` and cannot collapse to `0`).
2. **Joint `K`-stage + stochastic noisy-channel union bound**: over any finite probability space
   `(Ω_tot, P)` (`0 ≤ P ω`, `∑ ω, P ω = 1`), if each stage failure event `fail_stage s` has measure
   `≤ δ_stage` and the stochastic noisy-memorization failure event `fail_noisy` has measure
   `≤ δ_noisy`, then the joint success event `Finset.univ \ (fail_noisy ∪ Finset.univ.biUnion fail_stage)`
   has probability at least `1 - ((K : ℝ) * δ_stage + δ_noisy)`. -/
theorem trajectory_tube_residence_and_joint_union_bound
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U_s : Submodule ℝ E) [U_s.HasOrthogonalProjection]
    (θ_seq : ℕ → E) {N_s : ℕ} {δ₀ η_leak δ_tube : ℝ}
    (hη_leak_nn : 0 ≤ η_leak)
    (h0 : ‖Paper.Math.DynamicEoS.orthComplProj U_s (θ_seq 0)‖ ≤ δ₀)
    (hleak : ∀ t : ℕ, t < N_s →
      ‖Paper.Math.DynamicEoS.orthComplProj U_s (θ_seq t)‖ ≤ δ_tube →
      ‖Paper.Math.DynamicEoS.orthComplProj U_s (θ_seq (t + 1))‖ ≤
        ‖Paper.Math.DynamicEoS.orthComplProj U_s (θ_seq t)‖ + η_leak)
    (hbudget : δ₀ + (N_s : ℝ) * η_leak ≤ δ_tube)
    {Ω_tot : Type*} [Fintype Ω_tot] [DecidableEq Ω_tot]
    {K : ℕ} (P : Ω_tot → ℝ)
    (hP_nn : ∀ ω : Ω_tot, 0 ≤ P ω)
    (hP_sum : ∑ ω : Ω_tot, P ω = 1)
    (fail_stage : Fin K → Finset Ω_tot)
    (fail_noisy : Finset Ω_tot)
    {δ_stage δ_noisy : ℝ}
    (hfail_stage : ∀ s : Fin K, ∑ ω ∈ fail_stage s, P ω ≤ δ_stage)
    (hfail_noisy : ∑ ω ∈ fail_noisy, P ω ≤ δ_noisy) :
    (∀ t : ℕ, t ≤ N_s →
      ‖Paper.Math.DynamicEoS.orthComplProj U_s (θ_seq t)‖ ≤ δ₀ + (t : ℝ) * η_leak ∧
      ‖Paper.Math.DynamicEoS.orthComplProj U_s (θ_seq t)‖ ≤ δ_tube) ∧
    (1 - ((K : ℝ) * δ_stage + δ_noisy) ≤
      ∑ ω ∈ Finset.univ \ (fail_noisy ∪ Finset.univ.biUnion fail_stage), P ω) := by
  have htraj : ∀ t : ℕ, t ≤ N_s →
      ‖Paper.Math.DynamicEoS.orthComplProj U_s (θ_seq t)‖ ≤ δ₀ + (t : ℝ) * η_leak := by
    intro t
    induction t with
    | zero =>
      intro _
      simpa using h0
    | succ t ih =>
      intro ht1
      have ht_lt : t < N_s := Nat.lt_of_succ_le ht1
      have ht_le : t ≤ N_s := Nat.le_of_lt ht_lt
      have hprev := ih ht_le
      have ht_cast : (t : ℝ) ≤ (N_s : ℝ) := Nat.cast_le.mpr ht_le
      have hprev_tube : ‖Paper.Math.DynamicEoS.orthComplProj U_s (θ_seq t)‖ ≤ δ_tube := by
        nlinarith
      have hstep := hleak t ht_lt hprev_tube
      push_cast
      linarith
  refine ⟨fun t ht => ⟨htraj t ht, ?_⟩, ?_⟩
  · have ht_cast : (t : ℝ) ≤ (N_s : ℝ) := Nat.cast_le.mpr ht
    have h1 := htraj t ht
    nlinarith
  · exact finite_prob_joint_union_bound P hP_nn hP_sum fail_stage fail_noisy hfail_stage hfail_noisy

section
open Classical

/-- Coordinate-slice probability lift of stage-`s` Azuma–Hoeffding failure event
from `(Fin (A4.N_stage s) → Ω)` to the full `T_tot = A4.totalSteps` product measure. -/
lemma stage_noHit_lift_prob_le
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hcumK : A4.cumSteps K = A4.totalSteps)
    (hcum_succ : ∀ s : Fin K, A4.cumSteps (s.val + 1) = A4.cumSteps s.val + A4.N_stage s)
    (hcum_mono : ∀ {a b : ℕ}, a ≤ b → A4.cumSteps a ≤ A4.cumSteps b)
    (hbatch_prob_nn : ∀ B : (Fin setting.opt.batchSize → Fin setting.data.n_samples),
      0 ≤ Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B)
    (hbatch_prob_sum : ∑ B : (Fin setting.opt.batchSize → Fin setting.data.n_samples),
      Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B = 1)
    (hper_stage_prob : ∀ (s : Fin K) (ω_pre : Fin (A4.cumSteps s.val) →
        (Fin setting.opt.batchSize → Fin setting.data.n_samples)),
      let θ_start :=
        prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre (A4.cumSteps s.val) le_rfl
      let N_s := A4.N_stage s
      let P_N := prodProb (Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize) N_s
      let noHitEvent : Finset (Fin N_s → (Fin setting.opt.batchSize → Fin setting.data.n_samples)) :=
        Finset.univ.filter (fun ω =>
          ∀ (k : ℕ) (hk : k ≤ N_s),
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk) < arch.γ₀)
      ∑ ω ∈ noHitEvent, P_N ω ≤ A4.δ_stage)
    (s : Fin K) :
    let Ω := Fin setting.opt.batchSize → Fin setting.data.n_samples
    let T_tot := A4.totalSteps
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize) T_tot
    let fail_stage_s : Finset (Fin T_tot → Ω) :=
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        ∀ (k : ℕ) (hk : k ≤ A4.N_stage s),
          arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω
              (A4.cumSteps s.val + k)
              (by
                have h1 : A4.cumSteps (s.val + 1) ≤ T_tot := by
                  dsimp [T_tot]; rw [← hcumK]; exact hcum_mono (Nat.succ_le_of_lt s.isLt)
                have h2 := hcum_succ s
                omega)) < arch.γ₀)
    ∑ ω ∈ fail_stage_s, P_tot ω ≤ A4.δ_stage := by
  intro Ω T_tot P_tot fail_stage_s
  set T_s := A4.cumSteps s.val
  set N_s := A4.N_stage s
  have hTnext_le : T_s + N_s ≤ T_tot := by
    have h1 : A4.cumSteps (s.val + 1) ≤ T_tot := by
      dsimp [T_tot]; rw [← hcumK]; exact hcum_mono (Nat.succ_le_of_lt s.isLt)
    rw [← hcum_succ s]
    exact h1
  let e := splitStageEquiv Ω hTnext_le
  let P_pre := prodProb (Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize) T_s
  let P_mid := prodProb (Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize) N_s
  let P_post := prodProb (Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize) (T_tot - (T_s + N_s))
  have hP_pre_sum : ∑ ω_pre : Fin T_s → Ω, P_pre ω_pre = 1 :=
    prodProb_sum_eq_one hbatch_prob_sum T_s
  have hP_post_sum : ∑ ω_post : Fin (T_tot - (T_s + N_s)) → Ω, P_post ω_post = 1 :=
    prodProb_sum_eq_one hbatch_prob_sum (T_tot - (T_s + N_s))
  have hP_factor : ∀ (ω_pre : Fin T_s → Ω) (ω_mid : Fin N_s → Ω)
      (ω_post : Fin (T_tot - (T_s + N_s)) → Ω),
      P_tot (e (ω_pre, ω_mid, ω_post)) = P_pre ω_pre * P_mid ω_mid * P_post ω_post := by
    intro ω_pre ω_mid ω_post
    dsimp [P_tot, P_pre, P_mid, P_post]
    simp_rw [prodProb_finitePoolBatchProb_eq]
    have hnm_c :
        ∀ M : ℕ, ((((setting.data.n_samples ^ setting.opt.batchSize) ^ M : ℕ) : ℝ))⁻¹ =
          (((setting.data.n_samples ^ setting.opt.batchSize : ℕ) : ℝ)⁻¹) ^ M := fun M => by
      rw [Nat.cast_pow, inv_pow]
    rw [hnm_c T_tot, hnm_c T_s, hnm_c N_s, hnm_c (T_tot - (T_s + N_s)),
      ← pow_add, ← pow_add, Nat.add_sub_of_le hTnext_le]
  let noHit_of : (Fin T_s → Ω) → Finset (Fin N_s → Ω) := fun ω_pre =>
    Finset.univ.filter (fun ω_mid : Fin N_s → Ω =>
      ∀ (k : ℕ) (hk : k ≤ N_s),
        arch.stageMarginObs s
          (prefixStochTraj (vanillaStochStep setting)
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre T_s le_rfl)
            ω_mid k hk) < arch.γ₀)
  have hmem_iff : ∀ (ω_pre : Fin T_s → Ω) (ω_mid : Fin N_s → Ω)
      (ω_post : Fin (T_tot - (T_s + N_s)) → Ω),
      e (ω_pre, ω_mid, ω_post) ∈ fail_stage_s ↔ ω_mid ∈ noHit_of ω_pre := by
    intro ω_pre ω_mid ω_post
    simp only [fail_stage_s, noHit_of, Finset.mem_filter, Finset.mem_univ, true_and]
    constructor <;> intro h k hk
    · have h1 := h k hk
      rwa [prefixStochTraj_splitStageEquiv_mid hTnext_le θ₀ ω_pre ω_mid ω_post k hk] at h1
    · rw [prefixStochTraj_splitStageEquiv_mid hTnext_le θ₀ ω_pre ω_mid ω_post k hk]
      exact h k hk
  have hrew_sum :
      ∑ ω ∈ fail_stage_s, P_tot ω =
        ∑ ω_pre : Fin T_s → Ω, P_pre ω_pre *
          ((∑ ω_mid ∈ noHit_of ω_pre, P_mid ω_mid) *
            (∑ ω_post : Fin (T_tot - (T_s + N_s)) → Ω, P_post ω_post)) := by
    have hflt_univ : fail_stage_s = Finset.univ.filter (fun ω => ω ∈ fail_stage_s) := by
      ext ω; exact (Finset.mem_filter.trans (and_iff_right (Finset.mem_univ ω))).symm
    rw [hflt_univ, Finset.sum_filter]
    have hcomp :
        ∑ ω : Fin T_tot → Ω, (if ω ∈ fail_stage_s then P_tot ω else 0) =
          ∑ x : (Fin T_s → Ω) × (Fin N_s → Ω) × (Fin (T_tot - (T_s + N_s)) → Ω),
            if e x ∈ fail_stage_s then P_tot (e x) else 0 :=
      (Equiv.sum_comp e (fun ω => if ω ∈ fail_stage_s then P_tot ω else 0)).symm
    rw [hcomp, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun ω_pre _ => ?_
    rw [Fintype.sum_prod_type]
    have hinner_mid :
        (∑ ω_mid : Fin N_s → Ω, ∑ ω_post : Fin (T_tot - (T_s + N_s)) → Ω,
          if e (ω_pre, ω_mid, ω_post) ∈ fail_stage_s then
            P_tot (e (ω_pre, ω_mid, ω_post))
          else 0) =
        ∑ ω_mid : Fin N_s → Ω,
          (if ω_mid ∈ noHit_of ω_pre then P_pre ω_pre * P_mid ω_mid else 0) *
            ∑ ω_post : Fin (T_tot - (T_s + N_s)) → Ω, P_post ω_post := by
      refine Finset.sum_congr rfl fun ω_mid _ => ?_
      by_cases hmem : ω_mid ∈ noHit_of ω_pre
      · have he_mem : ∀ ω_post, e (ω_pre, ω_mid, ω_post) ∈ fail_stage_s := fun ω_post =>
          (hmem_iff ω_pre ω_mid ω_post).mpr hmem
        simp only [he_mem, hmem, ↓reduceIte, hP_factor]
        rw [← Finset.mul_sum]
      · have he_nmem : ∀ ω_post, e (ω_pre, ω_mid, ω_post) ∉ fail_stage_s := fun ω_post =>
          mt (hmem_iff ω_pre ω_mid ω_post).mp hmem
        simp only [he_nmem, hmem, ↓reduceIte, Finset.sum_const_zero, zero_mul]
    rw [hinner_mid, ← Finset.sum_mul]
    have hmid_eq :
        (∑ ω_mid : Fin N_s → Ω,
          if ω_mid ∈ noHit_of ω_pre then P_pre ω_pre * P_mid ω_mid else 0) =
          P_pre ω_pre * ∑ ω_mid ∈ noHit_of ω_pre, P_mid ω_mid := by
      have hflt : Finset.univ.filter (fun ω_mid => ω_mid ∈ noHit_of ω_pre) = noHit_of ω_pre := by
        ext x; exact Finset.mem_filter.trans (and_iff_right (Finset.mem_univ x))
      rw [← Finset.sum_filter, hflt, ← Finset.mul_sum]
    rw [hmid_eq]
    ring
  rw [hrew_sum, hP_post_sum]
  simp_rw [mul_one]
  calc ∑ ω_pre : Fin T_s → Ω, P_pre ω_pre * ∑ ω_mid ∈ noHit_of ω_pre, P_mid ω_mid
      ≤ ∑ ω_pre : Fin T_s → Ω, P_pre ω_pre * A4.δ_stage := by
        refine Finset.sum_le_sum fun ω_pre _ => ?_
        exact mul_le_mul_of_nonneg_left (hper_stage_prob s ω_pre)
          (prodProb_nonneg hbatch_prob_nn T_s ω_pre)
    _ = (∑ ω_pre : Fin T_s → Ω, P_pre ω_pre) * A4.δ_stage := (Finset.sum_mul _ _ _).symm
    _ = A4.δ_stage := by rw [hP_pre_sum, one_mul]

end

end
end
end Paper.CoherentFitting
