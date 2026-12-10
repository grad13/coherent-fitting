module

public import Paper.Math.Poincare.GraphDirichletPoincare
public import Paper.Math.Poincare.WittenAndKron
public import Paper.Math.Poincare.PositiveDefiniteKron
public import Paper.Math.Poincare.ContinuumBoxPoincare
public import Paper.Assumptions
public import Paper.Derived.PointLocal
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch4_DataPoincare — Chapter 4 (Section 2.4)

Exports the reversible graph Dirichlet Poincaré–Cross-Hessian inequality, Witten/Kron split,
continuum box Poincaré & 1D ReLU kink counterexample over `Paper.Math.Poincare.*` and
`Paper.Assumptions` / `Paper.Derived.*`, and proves
`ch4_data_graph_poincare_and_double_suppression_snr` (the discrete data-graph Poincaré variance
compression and double-suppression SNR drift part of `(C5)`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Chapter 4 Theorem (`ch4_data_graph_poincare_and_double_suppression_snr`)**:
Uniform finite-pool batch normalization, discrete data-graph Poincaré variance compression, and
double-suppression SNR expected margin drift `≥ η * (β_s s / 2)` on `InStageActive` and
pre-saturation `m_obs < γ₀` (`(C5)` of `vanilla_coherent_fitting_strict_four_assumptions`). -/
theorem ch4_data_graph_poincare_and_double_suppression_snr
    (setting : VanillaSetting)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    (2 ≤ n_pool ∧ 1 ≤ m_b ∧
      ∑ ω : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b ω = 1) ∧
    (∀ (s : Fin K) (θ : VanillaParams setting.model),
      arch.InStageActive s θ →
      arch.stageMarginObs s θ < arch.γ₀ →
      vecVar (uniformPoolProb n_pool) (A4.g_pool s θ) ≤
        A4.lam_in⁻¹ * Paper.Ch4.weightedVecDirichlet A4.W_graph (A4.g_pool s θ) ∧
      vecVar (uniformPoolProb n_pool) (A4.g_pool s θ) ≤
        A4.M_frob_sq s / A4.lam_in ∧
      0 < η * (A4.β_s s / 2) ∧
      η * (A4.β_s s / 2) ≤
        ∑ B : Ω,
          Paper.Ch5.finitePoolBatchProb n_pool m_b B *
            A4.localMarginIncrement s θ B) := by
  intro η n_pool m_b Ω
  have hη : 0 < η := A1.hη_pos
  have hn_ge2 : 2 ≤ n_pool := setting.data.hn_samples
  have hn_ge1 : 1 ≤ n_pool := le_trans (by decide : 1 ≤ 2) hn_ge2
  have hn_pos_nat : 0 < n_pool := lt_of_lt_of_le Nat.zero_lt_one hn_ge1
  have hm_ge1 : 1 ≤ m_b := setting.opt.hbatchSize
  have hm_pos_nat : 0 < m_b := lt_of_lt_of_le Nat.zero_lt_one hm_ge1
  have hbatch_prob_sum : ∑ B : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b B = 1 := by
    dsimp [Paper.Ch5.finitePoolBatchProb, Ω]
    have hnm_pos : (0 : ℝ) < (n_pool : ℝ) ^ m_b :=
      pow_pos (Nat.cast_pos.mpr hn_pos_nat) m_b
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp [Nat.cast_pow, mul_inv_cancel₀ hnm_pos.ne']
  refine ⟨⟨hn_ge2, hm_ge1, hbatch_prob_sum⟩, ?_⟩
  intro s θ hact hlt_γ
  obtain ⟨ha_zero, hvar_dir, hvar_eq, hvar_frob⟩ :=
    uniform_graph_poincare_variance_and_centered_fluctuation hn_ge1
      A4.W_graph A4.hW_sym A4.hlam_in_pos A4.hpoincare_gap
      (A4.g_pool s θ) (A4.hdirichlet_frob s θ hact)
  let p_u := uniformPoolProb n_pool
  let B_coh := vecMean p_u (A4.g_pool s θ)
  let a_pool : Fin n_pool → EuclideanSpace ℝ (Fin arch.d_feat) :=
    fun u => A4.g_pool s θ u - B_coh
  have hΔm_cs : ∀ B : Ω,
      η * (inner ℝ (A4.u_dir s) B_coh -
        ‖A4.u_dir s‖ * ‖(1 / (m_b : ℝ)) • ∑ r : Fin m_b, a_pool (B r)‖) ≤
      A4.localMarginIncrement s θ B := by
    intro B
    have hm_ne : (m_b : ℝ) ≠ 0 := (Nat.cast_pos.mpr hm_pos_nat).ne'
    have hdecomp :
        (1 / (m_b : ℝ)) • ∑ r : Fin m_b, A4.g_pool s θ (B r) =
          B_coh + (1 / (m_b : ℝ)) • ∑ r : Fin m_b, a_pool (B r) := by
      dsimp [a_pool]
      rw [Finset.sum_sub_distrib, smul_sub, Finset.sum_const, Finset.card_univ,
        Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, one_div,
        inv_mul_cancel₀ hm_ne, one_smul]
      abel
    dsimp [StandingAssumption4_DataLaplacian.localMarginIncrement]
    rw [hdecomp, inner_add_right]
    have hcs :
        -(‖A4.u_dir s‖ * ‖(1 / (m_b : ℝ)) • ∑ r : Fin m_b, a_pool (B r)‖) ≤
          inner ℝ (A4.u_dir s) ((1 / (m_b : ℝ)) • ∑ r : Fin m_b, a_pool (B r)) :=
      neg_le_of_abs_le (abs_real_inner_le_norm _ _)
    have hmul := mul_le_mul_of_nonneg_left
      (add_le_add_left hcs (inner ℝ (A4.u_dir s) B_coh)) hη.le
    linarith
  have hM_frob_nn : 0 ≤ A4.M_frob_sq s := by
    have hvar_nn : 0 ≤ (∑ u : Fin n_pool, ‖a_pool u‖ ^ 2) / (n_pool : ℝ) :=
      div_nonneg (Finset.sum_nonneg fun _ _ => sq_nonneg _) (Nat.cast_nonneg _)
    have hmul := mul_nonneg (hvar_nn.trans hvar_frob) A4.hlam_in_pos.le
    rwa [div_mul_cancel₀ _ A4.hlam_in_pos.ne'] at hmul
  have hsnr :=
    stochastic_snr_implies_stage_margin_growth hn_pos_nat hm_pos_nat
      a_pool ha_zero hη A4.hlam_in_pos hM_frob_nn
      (A4.hβ_s_pos s) (by norm_num : (0 : ℝ) < 1) hvar_frob
      B_coh (A4.u_dir s) (A4.hu_dir_bd s) (A4.hcoh_sig s θ hact hlt_γ)
      (by simpa using A4.hdouble_supp_snr s) (A4.localMarginIncrement s θ) hΔm_cs
  rw [← hvar_eq]
  exact ⟨by rwa [hvar_eq], hvar_frob, hsnr.2.2.1.2, hsnr.2.2.2⟩

end
end
end Paper.CoherentFitting
