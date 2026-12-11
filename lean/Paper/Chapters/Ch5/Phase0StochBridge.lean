module

public import Paper.Math.Kronecker.AlignmentAndWarmup
public import Paper.Assumptions
public import Paper.Derived.Trajectory
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch5.Phase0StochBridge — Phase-0 Warmup & Pool-Mean Drift on `prefixStochTraj`

Bridges Phase 0 onto corridor-staying stochastic trajectories `prefixStochTraj (vanillaStochStep setting) θ₀ ω`:
- `prefixStochTraj_inParamBall`: parameter-ball stay up to first cone exit via
  `TubeStay.prefixStochTraj_geo_of_prev_corridor`;
- `poolMeanPhase0Drift`: exact finite-pool `𝔼_B` Phase-0 coherent gain & orthogonal residual bounds
  via `PoolMeanExpectation.expect_firstLayerUnitGrad_eq_pool` and `A4.ha_gain_lb` / `A4.hξ_ub`;
- `ch5_phase0_on_prefixStochTraj`: combines `subEoSEnvInvariance` along corridor-staying stochastic
  trajectories with `poolMeanPhase0Drift`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

/-- Any prefix iterate `θ_t` of `prefixStochTraj (vanillaStochStep setting) θ₀ ω` (`t ≤ A4.totalSteps + 2`)
whose strictly prior steps `j < t` stayed in `arch.InAllCorridors` remains inside `arch.InParamBall`
(via `prefixStochTraj_geo_of_prev_corridor`). -/
lemma prefixStochTraj_inParamBall
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hK : 0 < K)
    (ω : Fin (A4.totalSteps + 2) → Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (t : ℕ) (ht : t ≤ A4.totalSteps + 2)
    (hprev_corr : ∀ (j : ℕ) (hj : j < t),
      arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω j (le_trans hj.le ht))) :
    arch.InParamBall (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) :=
  (prefixStochTraj_geo_of_prev_corridor arch A1 A4 hK ω t ht hprev_corr).1

/-- Exact finite-pool expectation Phase-0 coherent gain and orthogonal drift bounds on
`arch.InAllCorridors` via `PoolMeanExpectation.expect_firstLayerUnitGrad_eq_pool`,
`A4.ha_gain_lb`, and `A4.hξ_ub`. -/
lemma poolMeanPhase0Drift
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    let η : ℝ := setting.opt.η
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    let p : Ω → ℝ := Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize
    let u_phase0 : VanillaInputEuclid setting := ‖arch.b_coh‖⁻¹ • arch.b_coh
    ∀ (θ : VanillaParams setting.model),
      arch.InAllCorridors θ →
      (∀ s : Fin K, arch.stageMarginObs s θ < arch.γ₀) →
      ∀ j : Fin arch.k_copy,
        (∑ B : Ω, p B * arch.a_gain_loc j θ B) =
          poolAGainLoc setting arch.unitIdx arch.b_coh j θ ∧
        (∑ B : Ω, p B • arch.ξ_loc j θ B) =
          poolXiLoc setting arch.unitIdx arch.b_coh j θ ∧
        A4.a_min ≤ ∑ B : Ω, p B * arch.a_gain_loc j θ B ∧
        ‖∑ B : Ω, p B • arch.ξ_loc j θ B‖ ≤ A4.ξ_bar ∧
        (∑ B : Ω, p B • (arch.w_unit j (vanillaCESGDStep setting B θ) - arch.w_unit j θ)) =
          η • (-vanillaFirstLayerUnitPoolGrad setting (arch.unitIdx j) θ) ∧
        η * A4.a_min * ‖arch.b_coh‖ ≤
          ∑ B : Ω, p B *
            inner ℝ (arch.w_unit j (vanillaCESGDStep setting B θ) - arch.w_unit j θ) u_phase0 ∧
        A4.ξ_bar < A3.γ_target * A4.a_min * ‖arch.b_coh‖ := by
  intro η Ω p u_phase0 θ hcorr hpre j
  have hη : 0 < η := A1.hη_pos
  have hb_pos : 0 < ‖arch.b_coh‖ := arch.hb_coh_pos
  have ha_mean :
      (∑ B : Ω, p B * arch.a_gain_loc j θ B) =
        poolAGainLoc setting arch.unitIdx arch.b_coh j θ := by
    have hlin :
        (∑ B : Ω, p B * inner ℝ (-vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ) arch.b_coh) =
          inner ℝ (-(∑ B : Ω, p B • vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ)) arch.b_coh := by
      calc ∑ B : Ω, p B * inner ℝ (-vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ) arch.b_coh
          = ∑ B : Ω, -inner ℝ (p B • vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ) arch.b_coh := by
            refine Finset.sum_congr rfl fun B _ => ?_
            rw [inner_neg_left, real_inner_smul_left, mul_neg]
        _ = -∑ B : Ω, inner ℝ (p B • vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ) arch.b_coh := by
            rw [Finset.sum_neg_distrib]
        _ = -inner ℝ (∑ B : Ω, p B • vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ) arch.b_coh := by
            rw [sum_inner]
        _ = inner ℝ (-(∑ B : Ω, p B • vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ)) arch.b_coh := by
            rw [inner_neg_left]
    calc ∑ B : Ω, p B * arch.a_gain_loc j θ B
        = ∑ B : Ω, (p B * inner ℝ (-vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ) arch.b_coh) /
            ‖arch.b_coh‖ ^ 2 := by
          refine Finset.sum_congr rfl fun B _ => ?_
          dsimp [VanillaStageArchitecture.a_gain_loc, vanillaAGainLoc]; ring
      _ = (∑ B : Ω, p B * inner ℝ (-vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ) arch.b_coh) /
            ‖arch.b_coh‖ ^ 2 := (Finset.sum_div _ _ _).symm
      _ = inner ℝ (-(∑ B : Ω, p B • vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ)) arch.b_coh /
            ‖arch.b_coh‖ ^ 2 := by rw [hlin]
      _ = poolAGainLoc setting arch.unitIdx arch.b_coh j θ := by
          dsimp [poolAGainLoc]; rw [expect_firstLayerUnitGrad_eq_pool]
  have hξ_mean :
      (∑ B : Ω, p B • arch.ξ_loc j θ B) =
        poolXiLoc setting arch.unitIdx arch.b_coh j θ := by
    calc ∑ B : Ω, p B • arch.ξ_loc j θ B
        = ∑ B : Ω, (-(p B • vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ) -
            (p B * arch.a_gain_loc j θ B) • arch.b_coh) := by
          refine Finset.sum_congr rfl fun B _ => ?_
          dsimp [VanillaStageArchitecture.ξ_loc, vanillaXiLoc]; rw [smul_sub, smul_neg, smul_smul]
      _ = (∑ B : Ω, -(p B • vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ)) -
            ∑ B : Ω, (p B * arch.a_gain_loc j θ B) • arch.b_coh := by rw [Finset.sum_sub_distrib]
      _ = -(∑ B : Ω, p B • vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ) -
            (∑ B : Ω, p B * arch.a_gain_loc j θ B) • arch.b_coh := by
          rw [Finset.sum_neg_distrib, ← Finset.sum_smul]
      _ = -vanillaFirstLayerUnitPoolGrad setting (arch.unitIdx j) θ -
            poolAGainLoc setting arch.unitIdx arch.b_coh j θ • arch.b_coh := by
          rw [expect_firstLayerUnitGrad_eq_pool, ha_mean]
      _ = poolXiLoc setting arch.unitIdx arch.b_coh j θ := rfl
  have ha_lb : A4.a_min ≤ ∑ B : Ω, p B * arch.a_gain_loc j θ B := by
    rw [ha_mean]; exact A4.ha_gain_lb j θ hcorr hpre
  have hξ_ub : ‖∑ B : Ω, p B • arch.ξ_loc j θ B‖ ≤ A4.ξ_bar := by
    rw [hξ_mean]; exact A4.hξ_ub j θ hcorr
  have hw_mean :
      (∑ B : Ω, p B • (arch.w_unit j (vanillaCESGDStep setting B θ) - arch.w_unit j θ)) =
        η • (-vanillaFirstLayerUnitPoolGrad setting (arch.unitIdx j) θ) := by
    have hstep_diff : ∀ B : Ω,
        arch.w_unit j (vanillaCESGDStep setting B θ) - arch.w_unit j θ =
          -(η • vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ) := fun B => by
      dsimp [VanillaStageArchitecture.w_unit]; rw [vanillaFirstLayerUnitWeight_step_eq]; abel
    calc ∑ B : Ω, p B • (arch.w_unit j (vanillaCESGDStep setting B θ) - arch.w_unit j θ)
        = ∑ B : Ω, -(η • (p B • vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ)) := by
          refine Finset.sum_congr rfl fun B _ => ?_
          rw [hstep_diff B, smul_neg, smul_comm]
      _ = -(η • ∑ B : Ω, p B • vanillaFirstLayerUnitGrad setting (arch.unitIdx j) B θ) := by
          rw [Finset.sum_neg_distrib, ← Finset.smul_sum]
      _ = η • (-vanillaFirstLayerUnitPoolGrad setting (arch.unitIdx j) θ) := by
          rw [expect_firstLayerUnitGrad_eq_pool, ← smul_neg]
  have hξ_orth : inner ℝ (poolXiLoc setting arch.unitIdx arch.b_coh j θ) arch.b_coh = 0 := by
    dsimp [poolXiLoc, poolAGainLoc]
    rw [inner_sub_left, real_inner_smul_left, real_inner_self_eq_norm_sq]
    field_simp [hb_pos.ne']; ring
  have hpool_decomp :
      -vanillaFirstLayerUnitPoolGrad setting (arch.unitIdx j) θ =
        poolAGainLoc setting arch.unitIdx arch.b_coh j θ • arch.b_coh +
          poolXiLoc setting arch.unitIdx arch.b_coh j θ := by dsimp [poolXiLoc]; abel
  have hdrift_inner :
      (∑ B : Ω, p B *
        inner ℝ (arch.w_unit j (vanillaCESGDStep setting B θ) - arch.w_unit j θ) u_phase0) =
        η * poolAGainLoc setting arch.unitIdx arch.b_coh j θ * ‖arch.b_coh‖ := by
    calc ∑ B : Ω, p B *
          inner ℝ (arch.w_unit j (vanillaCESGDStep setting B θ) - arch.w_unit j θ) u_phase0
        = ∑ B : Ω,
            inner ℝ (p B • (arch.w_unit j (vanillaCESGDStep setting B θ) - arch.w_unit j θ))
              u_phase0 := Finset.sum_congr rfl fun B _ => (real_inner_smul_left _ _ _).symm
      _ = inner ℝ (∑ B : Ω, p B • (arch.w_unit j (vanillaCESGDStep setting B θ) - arch.w_unit j θ))
            u_phase0 := by rw [sum_inner]
      _ = inner ℝ (η • (-vanillaFirstLayerUnitPoolGrad setting (arch.unitIdx j) θ)) u_phase0 := by
          rw [hw_mean]
      _ = η * inner ℝ
            (poolAGainLoc setting arch.unitIdx arch.b_coh j θ • arch.b_coh +
              poolXiLoc setting arch.unitIdx arch.b_coh j θ)
            (‖arch.b_coh‖⁻¹ • arch.b_coh) := by rw [real_inner_smul_left, hpool_decomp]
      _ = η * (poolAGainLoc setting arch.unitIdx arch.b_coh j θ *
            (‖arch.b_coh‖⁻¹ * ‖arch.b_coh‖ ^ 2) + ‖arch.b_coh‖⁻¹ * 0) := by
          rw [inner_add_left, real_inner_smul_left, real_inner_smul_right,
            real_inner_smul_right, real_inner_self_eq_norm_sq, hξ_orth]
      _ = η * poolAGainLoc setting arch.unitIdx arch.b_coh j θ * ‖arch.b_coh‖ := by
          field_simp [hb_pos.ne']; ring
  have hdrift_lb :
      η * A4.a_min * ‖arch.b_coh‖ ≤
        ∑ B : Ω, p B *
          inner ℝ (arch.w_unit j (vanillaCESGDStep setting B θ) - arch.w_unit j θ) u_phase0 := by
    rw [hdrift_inner]
    exact mul_le_mul_of_nonneg_right
      (mul_le_mul_of_nonneg_left (A4.ha_gain_lb j θ hcorr hpre) hη.le) hb_pos.le
  exact ⟨ha_mean, hξ_mean, ha_lb, hξ_ub, hw_mean, hdrift_lb, A4.hphase0_snr⟩

/-- **Phase 0 on Stochastic `prefixStochTraj` (`ch5_phase0_on_prefixStochTraj`)**:
1. Along any corridor-staying prefix `∀ j < t, arch.InAllCorridors θ_j` of
   `prefixStochTraj (vanillaStochStep setting) θ₀ ω` (`t ≤ A4.totalSteps + 2`), Sub-EoS envelope
   invariance (`arch.r_loc θ_t ≤ A3.r_EoS ∧ A3.S_loc θ_t ≤ 2 / η`) holds whenever
   `(t : ℝ) * (η * arch.G_env) ≤ A3.r_EoS - arch.r_loc θ₀`;
2. `poolMeanPhase0Drift` holds for all `θ` in `arch.InAllCorridors` (and in particular at `θ_t`). -/
theorem ch5_phase0_on_prefixStochTraj
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hK : 0 < K) :
    let η : ℝ := setting.opt.η
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    let p : Ω → ℝ := Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize
    let u_phase0 : VanillaInputEuclid setting := ‖arch.b_coh‖⁻¹ • arch.b_coh
    (∀ (ω : Fin (A4.totalSteps + 2) → Ω) (t : ℕ) (ht : t ≤ A4.totalSteps + 2),
      (∀ (j : ℕ) (hj : j < t),
        arch.InAllCorridors
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω j (le_trans hj.le ht))) →
      (t : ℝ) * (η * arch.G_env) ≤ A3.r_EoS - arch.r_loc θ₀ →
      let θ_t := prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht
      arch.r_loc θ_t ≤ A3.r_EoS ∧ A3.S_loc θ_t ≤ 2 / η) ∧
    (∀ (θ : VanillaParams setting.model),
      arch.InAllCorridors θ →
      (∀ s : Fin K, arch.stageMarginObs s θ < arch.γ₀) →
      ∀ j : Fin arch.k_copy,
        (∑ B : Ω, p B * arch.a_gain_loc j θ B) =
          poolAGainLoc setting arch.unitIdx arch.b_coh j θ ∧
        (∑ B : Ω, p B • arch.ξ_loc j θ B) =
          poolXiLoc setting arch.unitIdx arch.b_coh j θ ∧
        A4.a_min ≤ ∑ B : Ω, p B * arch.a_gain_loc j θ B ∧
        ‖∑ B : Ω, p B • arch.ξ_loc j θ B‖ ≤ A4.ξ_bar ∧
        (∑ B : Ω, p B • (arch.w_unit j (vanillaCESGDStep setting B θ) - arch.w_unit j θ)) =
          η • (-vanillaFirstLayerUnitPoolGrad setting (arch.unitIdx j) θ) ∧
        η * A4.a_min * ‖arch.b_coh‖ ≤
          ∑ B : Ω, p B *
            inner ℝ (arch.w_unit j (vanillaCESGDStep setting B θ) - arch.w_unit j θ) u_phase0 ∧
        A4.ξ_bar < A3.γ_target * A4.a_min * ‖arch.b_coh‖) := by
  refine ⟨?_, poolMeanPhase0Drift setting θ₀ arch A1 A4⟩
  intro ω t ht hprev_corr ht_eos
  have hη : 0 < setting.opt.η := A1.hη_pos
  have hball_le : ∀ k (hk : k ≤ t),
      arch.InParamBall
        (prefixStochTraj (vanillaStochStep setting) θ₀ ω k (le_trans hk ht)) :=
    fun k hk => prefixStochTraj_inParamBall setting θ₀ arch A1 A4 hK ω k (le_trans hk ht)
      fun j hj => hprev_corr j (lt_of_lt_of_le hj hk)
  have hθ0_ball : arch.InParamBall θ₀ := by
    simpa [prefixStochTraj] using hball_le 0 (Nat.zero_le t)
  have hr_EoS_pos : 0 < A3.r_EoS :=
    lt_of_le_of_lt (arch.hr_loc_nn θ₀ hθ0_ball) A3.hr0_lt_EoS
  have hC_S_pos : 0 < A3.C_S := by unfold SmallInitEnvelope.C_S; positivity
  have hEoS_wall : A3.C_S * A3.r_EoS ^ (2 * setting.model.depth) = 2 / setting.opt.η := by
    unfold SmallInitEnvelope.C_S
    exact div_mul_cancel₀ _ (pow_pos hr_EoS_pos _).ne'
  have hr_lin : ∀ k (hk : k ≤ t),
      arch.r_loc (prefixStochTraj (vanillaStochStep setting) θ₀ ω k (le_trans hk ht)) ≤
        arch.r_loc θ₀ + (k : ℝ) * (setting.opt.η * arch.G_env) := by
    intro k
    induction k with
    | zero => intro _; simp [prefixStochTraj]
    | succ k ih =>
      intro hk1
      have hk : k ≤ t := Nat.le_of_succ_le hk1
      have hstep_r := arch.hr_loc_step
        (prefixStochTraj (vanillaStochStep setting) θ₀ ω k (le_trans hk ht))
        (ω ⟨k, Nat.lt_of_succ_le (le_trans hk1 ht)⟩) hη.le (hball_le k hk)
      have hcast : ((k + 1 : ℕ) : ℝ) = (k : ℝ) + 1 := by push_cast; ring
      have htraj_eq :
          prefixStochTraj (vanillaStochStep setting) θ₀ ω (k + 1) (le_trans hk1 ht) =
            vanillaCESGDStep setting (ω ⟨k, Nat.lt_of_succ_le (le_trans hk1 ht)⟩)
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω k (le_trans hk ht)) := rfl
      rw [htraj_eq, hcast]
      linarith [ih hk]
  have hr_le : arch.r_loc (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) ≤ A3.r_EoS := by
    linarith [hr_lin t le_rfl]
  have hr_nn : 0 ≤ arch.r_loc (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) :=
    arch.hr_loc_nn _ (hball_le t le_rfl)
  have hpow :
      (arch.r_loc (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ^
          (2 * setting.model.depth) ≤
        A3.r_EoS ^ (2 * setting.model.depth) :=
    pow_le_pow_left₀ hr_nn hr_le (2 * setting.model.depth)
  refine ⟨hr_le, ?_⟩
  calc A3.S_loc (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)
      = A3.C_S * (arch.r_loc (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ^
          (2 * setting.model.depth) := rfl
    _ ≤ A3.C_S * A3.r_EoS ^ (2 * setting.model.depth) :=
        mul_le_mul_of_nonneg_left hpow hC_S_pos.le
    _ = 2 / setting.opt.η := hEoS_wall

end

end
end
end Paper.CoherentFitting
