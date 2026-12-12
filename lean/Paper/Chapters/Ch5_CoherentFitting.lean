module

public import Paper.Chapters.Ch1_KroneckerAndAlignment
public import Paper.Chapters.Ch2_SingularValley
public import Paper.Chapters.Ch3_HolonomyCommutator
public import Paper.Chapters.Ch4_DataPoincare
public import Paper.Chapters.Ch5_CoherentFittingV2
public import Paper.Math.Splitting.KronDoubleSuppression
public import Paper.Derived.StageDriftDerivation
public import Paper.Derived.InterlockingLimitCollapse
public import Paper.Derived.TubeGeneralization
public import Paper.Derived.DinhLayerwiseConjugacy
public import Paper.Derived.TanhDinhConjugacy
public import Paper.Derived.TanhNonlinearityWindow
public import Paper.Derived.MultilayerTrunkRelay
public import Paper.Derived.MultilayerStageSharpening
public import Paper.Derived.StageTubeMemorizationBarrier
public import Paper.Derived.MemorizationTrichotomy
public import Paper.Derived.AnisotropicTestTransfer
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch5_CoherentFitting — Chapter 5 Master Theorem & Unified Exports

Unites:
1. **`ch5_general_four_assumptions_stage_relaxation_and_snr`**: General `(A1)–(A4)` stage relaxation,
   subspace-tube holonomy & non-circular Sub-EoS compression, data-graph Poincaré double-suppression
   SNR, Theorem 5.1 Kron harmonic lifting & CE margin-notch wavefront, general multiclass CE
   `e^{-γ₀}` saturation release & MSE failure counterexample, and AM-GM backward-slicing barrier
   retention (`StageDriftDerivation`).
2. **`unified_single_trajectory_multistage_condensation`**: Re-exports Theorem II.1
   (`unified_single_trajectory_multistage_ce_condensation` from `Ch5_CoherentFittingV2`).
3. **`ch5_interlocking_three_limit_collapse_and_passive_tube_trilemma`**: Re-exports
   `interlocking_three_limit_collapse_and_passive_tube_trilemma` from `InterlockingLimitCollapse`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla Paper.Ch5
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

/-- **Chapter 5 Master Theorem (`ch5_general_four_assumptions_stage_relaxation_and_snr`)**:
Under the four general Standing Assumptions `(A1, A2, A3, A4)` on `VanillaSetting`:
1. **Chapter 1 (`ch1_phase0_cone_alignment_and_pinch`)**: Concrete `VanillaSetting` trajectory &
   microscopic slice laws `(C1)`, small-init activation laws, Phase-0 bounded-horizon cone alignment,
   and Phase-1 `τ_k` pinch `(C2)`;
2. **Chapter 3 (`ch3_subspace_tube_holonomy_and_subEoS_compression`)**: Subspace-tube `orthComplProj`
   holonomy pinch and non-circular Sub-EoS tension compression (`1 / k_copy ≤ τ_k < 1 < 2 / (η * lam_w)`);
3. **Chapter 4 (`ch4_data_graph_poincare_and_double_suppression_snr`)**: Finite-pool batch
   normalization, reversible data-graph Poincaré variance compression, and double-suppression SNR
   expected margin drift `≥ η * (β_s s / 2)`;
4. **Theorem 5.1 (`theorem_5_1_kron_double_suppression_and_ce_margin_notch`)**: Kron harmonic
   lifting, `B_k / A_k` Pythagorean split, `(λ_in * m_k)⁻¹` double suppression, binary CE margin
   notch `p(1 - p) ≤ e^{-γ₀}`, non-frozen two-zone retention, and `ℓ_sq'' ≡ 1` exclusion;
5. **Multiclass CE `e^{-γ₀}` Saturation Release, MSE Failure Counterexample, & AM-GM Barrier Retention
   (`StageDriftDerivation`)**: General `C`-class coarse tail `((C - |S|) / |S|) * e^{-γ₀}`, cross-block
   Hessian mass decay, `1 / (1 + e^{γ₁})` sibling residual floor, explicit `f^(A), f^(B), f^(C)` MSE
   erosion counterexample, and `(N² / 2) * exp (-(m_b * μ_ret * M_buf / (2 * η * G_m²)))` retention tail. -/
theorem ch5_general_four_assumptions_stage_relaxation_and_snr
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    -- (1) Chapter 1: Phase-0 cone alignment & τ_k pinch (key trajectory & alignment laws)
    (0 < Paper.Ch1.warmupHorizon (arch.r_loc θ₀) A3.r_act η
        A4.a_min ‖arch.b_coh‖ A4.ξ_bar A3.γ_target ∧
      A3.M_unpinched + 1 / (arch.k_copy : ℝ) < 2 / (η * A3.lam_w0) ∧
      (∀ (θ : VanillaParams setting.model) (j : Fin arch.k_copy),
        arch.InAllCorridors θ →
        (∀ s : Fin K, arch.stageMarginObs s θ < arch.γ₀) →
        A4.a_min ≤ poolAGainLoc setting arch.unitIdx arch.b_coh j θ ∧
        ‖poolXiLoc setting arch.unitIdx arch.b_coh j θ‖ ≤ A4.ξ_bar)) ∧
    -- (2) Chapter 3: Subspace-tube holonomy pinch & non-circular Sub-EoS compression
    ((∀ (s : Fin K) (θ : VanillaParams setting.model) (B₁ B₂ : Ω),
        A1.InSubEoSRegion s θ →
        A2.ActiveHolonomyPair s B₁ B₂ →
        let g₁ := vanillaEuclidMiniBatchCEGrad setting B₁
        let g₂ := vanillaEuclidMiniBatchCEGrad setting B₂
        let θ_E := vanillaParamsToEuclid θ
        let U_s := arch.U s.castSucc
        ‖sgdStep g₂ η (sgdStep g₁ η θ_E) -
          (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ_E)) :
            VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
        ‖sgdStep g₁ η (sgdStep g₂ η θ_E) -
          (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ_E)) :
            VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
        ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 ≤
          4 * (arch.δ_tube s.castSucc) ^ 2) ∧
      (∀ s : Fin K, 1 < 2 / (η * A1.lam_w s))) ∧
    -- (3) Chapter 4: Data-graph Poincaré variance compression & double-suppression SNR drift
    ((2 ≤ n_pool ∧ 1 ≤ m_b ∧ ∑ ω : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b ω = 1) ∧
      (∀ (s : Fin K) (θ : VanillaParams setting.model),
        arch.InStageActive s θ →
        0 < arch.s_pos_of s θ →
        arch.stageMarginObs s θ < arch.γ₀ →
        vecVar (uniformPoolProb n_pool) (arch.g_pool_of s θ) ≤
          A4.lam_in⁻¹ * Paper.Ch4.weightedVecDirichlet A4.W_graph (arch.g_pool_of s θ) ∧
        vecVar (uniformPoolProb n_pool) (arch.g_pool_of s θ) ≤
          arch.M_frob_sq_sup A4.W_graph s / A4.lam_in ∧
        0 < η * (A4.β_s s / 2) ∧
        η * (A4.β_s s / 2) ≤
          ∑ B : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b B * A4.localMarginIncrement s θ B)) ∧
    -- (4) Theorem 5.1: Kron harmonic lifting, double suppression, & binary CE margin notch vs MSE
    ((∀ {K_B m_k : ℕ} (G : Paper.Ch5.HierarchicalBlockLaplacian K_B m_k)
        (f : Fin K_B × Fin m_k → ℝ),
        G.L_IB *ᵥ (Paper.Ch5.HierarchicalBlockLaplacian.blockAvg f) +
          G.L_II *ᵥ (Paper.Ch5.HierarchicalBlockLaplacian.harmonicBlockLift
            (Paper.Ch5.HierarchicalBlockLaplacian.blockAvg f)) = 0) ∧
      (∀ {γ_i γ_0 : ℝ} (y_sq f_sq : ℝ), γ_0 ≤ γ_i →
        Paper.Ch5.ceFisherWeight γ_i ≤ Real.exp (-γ_0) ∧
        1 - Paper.Ch5.ceProb γ_i ≤ Real.exp (-γ_0) ∧
        deriv (deriv (Paper.Ch5.sqLoss y_sq)) f_sq = 1 ∧
        Paper.Ch5.ceFisherWeight γ_i < deriv (deriv (Paper.Ch5.sqLoss y_sq)) f_sq)) ∧
    -- (5) General multiclass CE e^{-γ₀} release, MSE failure counterexample, & AM-GM barrier retention
    ((∀ {C : ℕ} (S : Finset (Fin C)) (z : Fin C → ℝ) {γ₀ : ℝ},
        S.Nonempty → (∀ c ∈ S, ∀ k ∉ S, γ₀ ≤ z c - z k) →
        ∑ k ∈ Sᶜ, vanillaSoftmax z k ≤ (((C - S.card : ℕ) : ℝ) / (S.card : ℝ)) * Real.exp (-γ₀) ∧
        ∑ c ∈ S, ∑ k ∈ Sᶜ, |-(vanillaSoftmax z c * vanillaSoftmax z k)| ≤
          (((C - S.card : ℕ) : ℝ) / (S.card : ℝ)) * Real.exp (-γ₀)) ∧
      (∀ {C : ℕ} (z : Fin C → ℝ) {y y' : Fin C} {γ₁ : ℝ},
        y' ≠ y → z y - z y' ≤ γ₁ → 1 / (1 + Real.exp γ₁) ≤ 1 - vanillaSoftmax z y) ∧
      (let fA : Fin 3 → ℝ := ![0, 4, 4]
       vanillaSoftmax fA 0 < 1 / 100 ∧
         109 < |vanillaCELogitGrad fA 1 1 - vanillaCELogitGrad fA 1 2| / |vanillaCELogitGrad fA 1 0| ∧
         mseLogitGrad fA 1 1 + mseLogitGrad fA 1 2 = 7 ∧
         |mseLogitGrad fA 1 1 - mseLogitGrad fA 1 2| = 1 ∧
         ∀ {C : ℕ} (f : Fin C → ℝ) (y c : Fin C),
           HasDerivAt (fun t : ℝ => mseLogitGrad (Function.update f c t) y c) 1 (f c)) ∧
      (∀ {N : ℕ} (step : ℕ → VanillaParams setting.model → Ω → VanillaParams setting.model)
        (m_obs : VanillaParams setting.model → ℝ) (InCorridor : VanillaParams setting.model → Prop)
        {γ_hit M_buf μ_ret G_m G_step : ℝ},
        0 < M_buf → M_buf ≤ γ_hit → 0 < μ_ret → 0 < G_m →
        η * G_step ≤ M_buf / 4 →
        (∀ (k : ℕ) (θ : VanillaParams setting.model) (B : Ω),
          k < N → InCorridor θ → M_buf ≤ m_obs θ → m_obs (step k θ B) < M_buf →
          M_buf - η * G_step ≤ m_obs (step k θ B)) →
        (∀ (k : ℕ) (θ : VanillaParams setting.model),
          k < N → InCorridor θ → m_obs θ < M_buf →
          ∃ (X : Fin n_pool → ℝ) (c_curv : ℝ),
            (∀ u : Fin n_pool, |X u| ≤ η * G_m) ∧
            (∀ B : Ω, (m_b : ℝ)⁻¹ * ∑ r : Fin m_b, X (B r) - c_curv ≤ m_obs (step k θ B) - m_obs θ) ∧
            η * μ_ret ≤ ((n_pool : ℝ)⁻¹ * ∑ u : Fin n_pool, X u) - c_curv) →
        let P : Ω → ℝ := Paper.Ch5.finitePoolBatchProb n_pool m_b
        let excursionFailEvent : Finset (Fin N → Ω) := Finset.univ.filter (fun ω : Fin N → Ω =>
          (∀ (t : ℕ) (ht : t ≤ N), InCorridor (prefixStochTraj step θ₀ ω t ht)) ∧
          ∃ (k : ℕ) (hk : k ≤ N), γ_hit ≤ m_obs (prefixStochTraj step θ₀ ω k hk) ∧
            ∃ (t₂ : ℕ) (ht₂ : t₂ ≤ N), k ≤ t₂ ∧ m_obs (prefixStochTraj step θ₀ ω t₂ ht₂) ≤ M_buf / 2)
        ∑ ω ∈ excursionFailEvent, prodProb P N ω ≤
          ((N : ℝ) ^ 2 / 2) * Real.exp (-((m_b : ℝ) * μ_ret * M_buf / (2 * η * G_m ^ 2))))) := by
  intro η n_pool m_b Ω
  have hη : 0 < η := A1.hη_pos
  have hn_pos : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hm_ge1 : 1 ≤ m_b := setting.opt.hbatchSize
  have hch1 := ch1_phase0_cone_alignment_and_pinch setting θ₀ arch A2 A1 A3 A4
  have hch3 := ch3_subspace_tube_holonomy_and_subEoS_compression setting θ₀ arch A2 A1 A3
  have hch4 := ch4_data_graph_poincare_and_double_suppression_snr setting arch A1 A4
  have hsubEoS_η : ∀ s : Fin K, 1 < 2 / (η * A1.lam_w s) := fun s => by
    have hlt : η * A1.lam_w s < 2 :=
      calc η * A1.lam_w s
          < A1.η_cat * A1.lam_w s := mul_lt_mul_of_pos_right A1.hη_lt_cat (A1.hlam_w_pos s)
        _ ≤ 2 := A1.hcat_subEoS s
    exact (one_lt_div (mul_pos hη (A1.hlam_w_pos s))).mpr hlt
  refine ⟨?_, ?_, hch4, ?_, ?_⟩
  · obtain ⟨_, hpinchR, _, ⟨hTwarm, hpool_snr, _⟩, _⟩ := hch1.2
    refine ⟨hTwarm, hpinchR, fun θ j hcorr hpre => ?_⟩
    have hp := hpool_snr θ j hcorr hpre
    exact ⟨hp.1, hp.2.1⟩
  · refine ⟨fun s θ B₁ B₂ hsub hact h12 h21 =>
      (hch3.1 s θ B₁ B₂ hsub hact h12 h21).1, hsubEoS_η⟩
  · refine ⟨fun G f => G.kron_harmonic_eq _, ?_⟩
    intro γ_i γ_0 y_sq f_sq hγ
    have hfish : Paper.Ch5.ceFisherWeight γ_i ≤ Real.exp (-γ_0) :=
      (Paper.Ch5.ceFisherWeight_le_exp_neg γ_i).trans (Real.exp_le_exp.mpr (by linarith))
    have hprob : 1 - Paper.Ch5.ceProb γ_i ≤ Real.exp (-γ_0) := by
      have hden : 0 < 1 + Real.exp (-γ_i) := by positivity
      have h1 : 1 - Paper.Ch5.ceProb γ_i ≤ Real.exp (-γ_i) := by
        unfold Paper.Ch5.ceProb
        have hrew : 1 - (1 + Real.exp (-γ_i))⁻¹ = Real.exp (-γ_i) / (1 + Real.exp (-γ_i)) := by
          field_simp [hden.ne']; ring
        rw [hrew]
        exact div_le_self (Real.exp_pos (-γ_i)).le (by linarith [Real.exp_pos (-γ_i)])
      exact h1.trans (Real.exp_le_exp.mpr (by linarith))
    have hsq := Paper.Ch5.deriv_deriv_sqLoss y_sq f_sq
    exact ⟨hfish, hprob, hsq, by rw [hsq]; exact Paper.Ch5.ceFisherWeight_lt_one γ_i⟩
  · have hmse := mse_failure_counterexample
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro _ S z _ hS_ne hmargin
      exact ⟨ce_coarse_saturation_tail_superclass S z hS_ne hmargin,
        (ce_cross_superclass_hessian_mass_le S z hS_ne hmargin).2⟩
    · intro _ z _ _ _ hy hfine
      exact ce_unsplit_sibling_residual_ge z hy hfine
    · refine ⟨hmse.1.1, hmse.1.2.2.2.1, hmse.1.2.2.2.2.2.1, hmse.1.2.2.2.2.2.2, ?_⟩
      intro _ f y c
      exact mseLogitGrad_hasDerivAt_one f y c
    · intro _ step m_obs InCorridor _ _ _ _ _ hM hM_le hμ hG_m hq hcross haff
      exact stage_am_gm_barrier_retention hn_pos hm_ge1 step θ₀ m_obs InCorridor
        hM hM_le hμ hη hG_m hq hcross haff

/-- Direct Chapter-5 re-export alias of `Ch5_CoherentFittingV2`'s single-trajectory theorem
(`unified_single_trajectory_multistage_ce_condensation`). -/
abbrev unified_single_trajectory_multistage_condensation :=
  @unified_single_trajectory_multistage_ce_condensation

/-- Direct Chapter-5 re-export alias of `InterlockingLimitCollapse`'s master theorem
(`interlocking_three_limit_collapse_and_passive_tube_trilemma`). -/
abbrev ch5_interlocking_three_limit_collapse_and_passive_tube_trilemma :=
  @interlocking_three_limit_collapse_and_passive_tube_trilemma

/-- Direct Chapter-5 re-export of the `a^K`-centered `k → ∞` stage-dissolution theorem
(`infinite_width_k_symmetric_freeze_or_meanfield_stage_dissolution`). -/
abbrev ch5_infinite_width_k_symmetric_freeze_or_meanfield_stage_dissolution :=
  @infinite_width_k_symmetric_freeze_or_meanfield_stage_dissolution

/-- **Tension-Ceiling Lock & Cross-Entropy Unlock Theorem (`ce_saturation_unlocks_tension_gated_split_vs_mse_lock`)**:
Direct causal bridge between the `2 / (η * lam_w)` Cancellation-Tension ceiling and stage unlocking
on the 2-copy CC fiber `𝒜_2 = {a : Fin 2 → ℝ | a 0 + a 1 = 1}`:
1. **Exact 2-copy tension identity**: For every `a ∈ 𝒜_2`,
   `a 0 ^ 2 + a 1 ^ 2 = 1 / 2 + (a 0 - a 1) ^ 2 / 2`.
2. **Pre-saturation lock**: For step size `η` in the gating window
   `2 / (lam_pre * (1 / 2 + δ_split ^ 2 / 2)) < η ≤ 4 / lam_pre`, symmetric sharing
   `a^K = (1/2, 1/2)` is linearly stable (`η * τ_2(a^K) * lam_pre ≤ 2`), whereas **every**
   split allocation with `δ_split ≤ |a 0 - a 1|` is locked above the stability ceiling
   (`2 < η * τ_2(a) * lam_pre`).
3. **Cross-entropy `e^{-γ₀}` unlock**: Once coarse margin `γ₀ > 0` attenuates coarse curvature to
   `lam_post ≤ lam_pre * ceFisherWeight γ₀` (or `lam_post ≤ lam_pre * exp (-γ₀)`) satisfying
   `η * (1 / 2 + δ_split ^ 2 / 2) * lam_pre * exp (-γ₀) ≤ 2`, the split allocation
   `a_split = ((1 + δ_split)/2, (1 - δ_split)/2) ∈ 𝒜_2` achieves `|a_split 0 - a_split 1| = δ_split`
   **and becomes linearly stable** (`η * τ_2(a_split) * lam_post ≤ 2`).
4. **Squared-loss permanent lock**: Under constant squared-loss Hessian weight
   `deriv (deriv (sqLoss y_sq)) f_sq = 1` (`lam_mse = lam_pre * 1`), every split allocation with
   `δ_split ≤ |a 0 - a 1|` remains strictly locked (`2 < η * τ_2(a) * lam_mse`) at every margin `γ₀`. -/
theorem ce_saturation_unlocks_tension_gated_split_vs_mse_lock
    {η lam_pre δ_split : ℝ}
    (hη : 0 < η) (hlam : 0 < lam_pre) (hδ : 0 < δ_split)
    (hη_lo : 2 / (lam_pre * (1 / 2 + δ_split ^ 2 / 2)) < η)
    (hη_hi : η ≤ 4 / lam_pre) :
    let aK : Fin 2 → ℝ := fun _ => 1 / 2
    let aSplit : Fin 2 → ℝ := fun j => if j = 0 then (1 + δ_split) / 2 else (1 - δ_split) / 2
    -- (1) Exact 2-copy CC-fiber tension identity
    (∀ a : Fin 2 → ℝ, a 0 + a 1 = 1 →
      ∑ j : Fin 2, a j ^ 2 = 1 / 2 + (a 0 - a 1) ^ 2 / 2) ∧
    -- (2) Pre-saturation: symmetric sharing is stable while every `≥ δ_split` split is locked
    ((aK 0 + aK 1 = 1 ∧ η * (∑ j : Fin 2, aK j ^ 2) * lam_pre ≤ 2) ∧
      (∀ a : Fin 2 → ℝ, a 0 + a 1 = 1 → δ_split ≤ |a 0 - a 1| →
        2 < η * (∑ j : Fin 2, a j ^ 2) * lam_pre)) ∧
    -- (3) Post-saturation CE `e^{-γ₀}` attenuation unlocks `aSplit`
    (aSplit 0 + aSplit 1 = 1 ∧ |aSplit 0 - aSplit 1| = δ_split ∧
      ∀ {γ₀ lam_post : ℝ}, lam_post ≤ lam_pre * Real.exp (-γ₀) →
        η * (1 / 2 + δ_split ^ 2 / 2) * lam_pre * Real.exp (-γ₀) ≤ 2 →
        η * (∑ j : Fin 2, aSplit j ^ 2) * lam_post ≤ 2) ∧
    -- (4) Squared loss keeps constant unit Hessian weight and never unlocks
    (∀ (y_sq f_sq _γ₀ : ℝ) (a : Fin 2 → ℝ), a 0 + a 1 = 1 → δ_split ≤ |a 0 - a 1| →
      deriv (deriv (Paper.Ch5.sqLoss y_sq)) f_sq = 1 ∧
      2 < η * (∑ j : Fin 2, a j ^ 2) * (lam_pre * deriv (deriv (Paper.Ch5.sqLoss y_sq)) f_sq)) := by
  intro aK aSplit
  have hτ_id : ∀ a : Fin 2 → ℝ, a 0 + a 1 = 1 →
      ∑ j : Fin 2, a j ^ 2 = 1 / 2 + (a 0 - a 1) ^ 2 / 2 := fun a ha => by
    rw [Fin.sum_univ_two]
    have ha1 : a 1 = 1 - a 0 := by linarith
    rw [ha1]; ring
  have hdenom_pos : 0 < lam_pre * (1 / 2 + δ_split ^ 2 / 2) := by positivity
  have hlock_core : 2 < η * (1 / 2 + δ_split ^ 2 / 2) * lam_pre := by
    have h1 := (div_lt_iff₀ hdenom_pos).mp hη_lo
    linarith
  have hlock_any : ∀ a : Fin 2 → ℝ, a 0 + a 1 = 1 → δ_split ≤ |a 0 - a 1| →
      2 < η * (∑ j : Fin 2, a j ^ 2) * lam_pre := fun a ha hsplit => by
    rw [hτ_id a ha]
    have hsq : δ_split ^ 2 ≤ (a 0 - a 1) ^ 2 := by
      have h2 : δ_split ^ 2 ≤ |a 0 - a 1| ^ 2 := sq_le_sq' (by linarith [abs_nonneg (a 0 - a 1)]) hsplit
      simpa [sq_abs] using h2
    have hτ_ge : 1 / 2 + δ_split ^ 2 / 2 ≤ 1 / 2 + (a 0 - a 1) ^ 2 / 2 := by linarith
    have hmul := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hτ_ge hη.le) hlam.le
    linarith
  refine ⟨hτ_id, ⟨⟨by dsimp [aK]; norm_num, ?_⟩, hlock_any⟩, ⟨?_, ?_, ?_⟩, ?_⟩
  · rw [Fin.sum_univ_two]; dsimp [aK]
    have h1 : η * lam_pre ≤ 4 := (le_div_iff₀ hlam).mp hη_hi
    linarith
  · dsimp [aSplit]; ring
  · have hdiff : aSplit 0 - aSplit 1 = δ_split := by dsimp [aSplit]; ring
    rw [hdiff, abs_of_pos hδ]
  · intro γ₀ lam_post hpost hbudget
    have hsum_sp : aSplit 0 + aSplit 1 = 1 := by dsimp [aSplit]; ring
    have hdiff_sp : aSplit 0 - aSplit 1 = δ_split := by dsimp [aSplit]; ring
    rw [hτ_id aSplit hsum_sp, hdiff_sp]
    have hτ_pos : 0 < 1 / 2 + δ_split ^ 2 / 2 := by positivity
    have hmul := mul_le_mul_of_nonneg_left hpost (mul_pos hη hτ_pos).le
    linarith
  · intro y_sq f_sq _γ₀ a ha hsplit
    have hsq := Paper.Ch5.deriv_deriv_sqLoss y_sq f_sq
    refine ⟨hsq, ?_⟩
    rw [hsq, mul_one]
    exact hlock_any a ha hsplit

end
end
end
end Paper.CoherentFitting
