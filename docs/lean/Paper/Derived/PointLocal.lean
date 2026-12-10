module

public import Paper.Derived.PointLocalSlices
import Mathlib.Tactic

/-!
# Paper.Derived.PointLocal — Layer 2a.2: Sub-EoS Holonomy, Leakage & Step-Retention Bounds

Point-local Sub-EoS holonomy, leakage Lipschitz, margin upper bound, and cross-stage retention
lemmas built on top of `Paper.Derived.PointLocalSlices`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma A2_E_min_pos
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (s : Fin K) :
    0 < A2.E_min s := by
  unfold StandingAssumption2_DistinctMiniBatch.E_min
  exact (Finset.lt_inf'_iff _).mpr fun r _ => A2.hE₀_pos s r

lemma A2_E_min_le
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (s : Fin K) (r : Fin arch.p_blk) :
    A2.E_min s ≤ A2.E₀ s r :=
  Finset.inf'_le (A2.E₀ s) (Finset.mem_univ r)

lemma A1_D_max_nn
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (s : Fin K) :
    0 ≤ A1.D_max s := by
  have hn_pos : 0 < setting.data.n_samples :=
    lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hdisp := A1.hsubEoS_disp s θ₀ (fun _ => ⟨0, hn_pos⟩) (A3.hθ0_subEoS s)
  exact (mul_nonneg A1.hη_pos.le (norm_nonneg _)).trans hdisp

lemma A4_G_ball_nn
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    0 ≤ A4.G_ball := by
  have hn_pos : 0 < setting.data.n_samples :=
    lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hball_ref : arch.InHorizonBall arch.θ_ref := by
    dsimp [VanillaStageArchitecture.InHorizonBall]
    rw [sub_self, norm_zero]
    exact arch.hR_horizon_pos.le
  exact (norm_nonneg _).trans
    (A4.hG_ball_bd arch.θ_ref (fun _ => ⟨0, hn_pos⟩) hball_ref)

lemma A4_G_Δ_nn
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) :
    0 ≤ A4.G_Δ s := by
  have hn_pos : 0 < setting.data.n_samples :=
    lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hstep_cap_nn : 0 ≤ ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * A4.G_ball) :=
    mul_nonneg (Nat.cast_nonneg _) (mul_nonneg A1.hη_pos.le (A4_G_ball_nn A4))
  have hball0 : arch.InHorizonBall θ₀ := by
    have hbud : ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
        ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * A4.G_ball) ≤
        arch.R_horizon := A4.hball_horizon_budget
    unfold VanillaStageArchitecture.InHorizonBall
    linarith
  have htube0 : arch.InStageTube s θ₀ := by
    rcases A4.htube_horizon_budget s with ⟨_, h0⟩ | ⟨hGnn, hfin⟩
    · exact h0
    · have hfin_eq :
          ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ +
            ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * A4.G_trans s) ≤
            arch.δ_tube s.castSucc := hfin
      have htrans_nn : 0 ≤ ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * A4.G_trans s) :=
        mul_nonneg (Nat.cast_nonneg _) (mul_nonneg A1.hη_pos.le hGnn)
      unfold VanillaStageArchitecture.InStageTube
      linarith
  exact (norm_nonneg _).trans
    (A4.hg_Δw_bd_loc s θ₀ (fun _ => ⟨0, hn_pos⟩) ⟨hball0, htube0⟩)

lemma A4_hβ_noisy_pos
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    0 < A4.β_noisy := by
  have hn_pos : (0 : ℝ) < (setting.data.n_samples : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples)
  exact div_pos A4.hL_noisy_ball_pos hn_pos

lemma A4_hnoisy_dilution
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    A4.β_noisy ≤ A4.L_noisy_ball / (setting.data.n_samples : ℝ) :=
  le_rfl

lemma A4_hδ_noisy_nn
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    0 ≤ A4.δ_noisy := by
  dsimp [StandingAssumption4_DataLaplacian.δ_noisy]
  split_ifs
  · exact le_rfl
  · exact (Real.exp_pos _).le

/-- Full 4-conjunct Sub-EoS Taylor hypothesis reconstructed unconditionally from
`vanillaCommPerp_sq_sum_le_starProj` and `A1.hsubEoS_taylor`. -/
lemma VanillaStageArchitecture.hsubEoS_taylor_full
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples) (r : Fin arch.p_blk)
    (hsub : A1.InSubEoSRegion s θ)
    (hact : A2.ActiveHolonomyPair s B₁ B₂) :
    let a := arch.a_of s θ r
    let comm_perp := arch.comm_perp_of s θ B₁ B₂ r
    ∃ u_hol : VanillaInputEuclid setting,
      let c_gn : Fin arch.k_copy → VanillaInputEuclid setting :=
        fun j => (setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a * a j) • u_hol
      let c_bar : VanillaInputEuclid setting :=
        (1 / (arch.k_copy : ℝ)) • ∑ i : Fin arch.k_copy, c_gn i
      let err_taylor : Fin arch.k_copy → VanillaInputEuclid setting :=
        fun j => comm_perp j - (c_gn j - c_bar)
      ‖u_hol‖ = Real.sqrt (A2.E₀ s r) ∧
      (∑ j : Fin arch.k_copy, ‖comm_perp j‖ ^ 2 ≤
        ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
          (sgdComm
            (vanillaEuclidMiniBatchCEGrad setting B₁)
            (vanillaEuclidMiniBatchCEGrad setting B₂)
            setting.opt.η (vanillaParamsToEuclid θ))‖ ^ 2) ∧
      (∀ j : Fin arch.k_copy, comm_perp j = (c_gn j - c_bar) + err_taylor j) ∧
      (Real.sqrt (∑ j : Fin arch.k_copy, ‖err_taylor j‖ ^ 2) ≤
        (1 / 2 : ℝ) * setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
          Real.sqrt (Paper.Ch1.cancellationTension a - 1 / (arch.k_copy : ℝ)) *
          Real.sqrt (A2.E₀ s r)) := by
  intro a comm_perp
  obtain ⟨u_hol, hu_norm, herr_raw⟩ := A1.hsubEoS_taylor s θ r hsub
  have herr := herr_raw B₁ B₂ hact
  have ha_sum : ∑ i : Fin arch.k_copy, a i = 1 := arch.ha_cc s θ r hsub
  refine ⟨u_hol, hu_norm, ?_, ?_, ?_⟩
  · exact vanillaCommPerp_sq_sum_le_starProj setting (arch.layout.layer0CopyIdx arch.hlayout_ℓ0)
      (fun s' r' j₁ j₂ hj =>
        (Prod.mk.inj (arch.layout.layer0CopyIdx_inj arch.hlayout_ℓ0 s' hj)).2)
      (arch.U s.castSucc) s r
      (fun v hv j₁ j₂ => arch.hlayout_U_sym s v hv r j₁ j₂) θ B₁ B₂
  · intro j
    dsimp only
    abel
  · have hc_diff : ∀ j : Fin arch.k_copy,
        (setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a * a j) • u_hol -
          (1 / (arch.k_copy : ℝ)) •
            ∑ i : Fin arch.k_copy,
              (setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a * a i) • u_hol =
          (setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
            (a j - 1 / (arch.k_copy : ℝ))) • u_hol := by
      intro j
      have hc_bar :
          (1 / (arch.k_copy : ℝ)) •
              ∑ i : Fin arch.k_copy,
                (setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a * a i) • u_hol =
            ((1 / (arch.k_copy : ℝ)) *
              (setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a)) • u_hol := by
        rw [← Finset.sum_smul, ← Finset.mul_sum, ha_sum, mul_one, smul_smul]
      rw [hc_bar, ← sub_smul]
      congr 1
      ring
    dsimp only
    simp_rw [hc_diff]
    exact herr

/-- Derived multi-block normal-complement holonomy lower bound (with factor `1/4`) proved from
`A1.hsubEoS_taylor` + `vanillaCommPerp_sq_sum_le_starProj_multi` + L2 reverse triangle inequality,
eliminating `hhol_norm` as an independent field. -/
lemma VanillaStageArchitecture.hhol_norm_quarter
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (_hη_nn : 0 ≤ setting.opt.η)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hsub : A1.InSubEoSRegion s θ)
    (hact : A2.ActiveHolonomyPair s B₁ B₂) :
    ∑ r : Fin arch.p_blk,
      setting.opt.η ^ 4 *
        (Paper.Ch1.cancellationTension (arch.a_of s θ r)) ^ 2 *
        (Paper.Ch1.cancellationTension (arch.a_of s θ r) -
          1 / (arch.k_copy : ℝ)) * (A2.E₀ s r / 4) ≤
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
        (sgdComm
          (vanillaEuclidMiniBatchCEGrad setting B₁)
          (vanillaEuclidMiniBatchCEGrad setting B₂)
          setting.opt.η (vanillaParamsToEuclid θ))‖ ^ 2 := by
  have hk1 : 1 ≤ arch.k_copy := by have := arch.hk_copy; omega
  have hper_blk : ∀ r : Fin arch.p_blk,
      setting.opt.η ^ 4 *
        (Paper.Ch1.cancellationTension (arch.a_of s θ r)) ^ 2 *
        (Paper.Ch1.cancellationTension (arch.a_of s θ r) -
          1 / (arch.k_copy : ℝ)) * (A2.E₀ s r / 4) ≤
      ∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ B₁ B₂ r j‖ ^ 2 := by
    intro r
    have hE₀_nn : 0 ≤ A2.E₀ s r := (A2.hE₀_pos s r).le
    obtain ⟨u_hol, hu_norm, _, hdecomp, herr_bd⟩ :=
      arch.hsubEoS_taylor_full A2 A1 s θ B₁ B₂ r hsub hact
    set a := arch.a_of s θ r
    set τ := Paper.Ch1.cancellationTension a
    set comm_perp := arch.comm_perp_of s θ B₁ B₂ r
    set c_gn : Fin arch.k_copy → VanillaInputEuclid setting :=
      fun j => (setting.opt.η ^ 2 * τ * a j) • u_hol
    set c_bar : VanillaInputEuclid setting :=
      (1 / (arch.k_copy : ℝ)) • ∑ i : Fin arch.k_copy, c_gn i
    set err_taylor : Fin arch.k_copy → VanillaInputEuclid setting :=
      fun j => comm_perp j - (c_gn j - c_bar)
    have ha_cc : Paper.Ch1.IsCCAlloc a := arch.ha_cc s θ r hsub
    have hgn_sq :
        ∑ j : Fin arch.k_copy, ‖c_gn j - c_bar‖ ^ 2 =
          setting.opt.η ^ 4 * τ ^ 2 * (τ - 1 / (arch.k_copy : ℝ)) * A2.E₀ s r := by
      have h1 := Paper.Math.DynamicEoS.cc_fiber_normal_projected_commutator_energy_eq
        hk1 ha_cc setting.opt.η u_hol
      have hu_sq : ‖u_hol‖ ^ 2 = A2.E₀ s r := by
        rw [hu_norm, Real.sq_sqrt hE₀_nn]
      simpa [c_gn, c_bar, τ, hu_sq] using h1.2.2
    have hτ_nn : 0 ≤ τ := by dsimp [τ, Paper.Ch1.cancellationTension, Paper.Ch1.sqNorm]; exact Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hτ_diff_nn : 0 ≤ τ - 1 / (arch.k_copy : ℝ) :=
      sub_nonneg.mpr (Paper.Math.DynamicEoS.ccAlloc_normal_tension_inequalities hk1 ha_cc).2.2.1
    have hgn_norm_eq :
        Real.sqrt (∑ j : Fin arch.k_copy, ‖c_gn j - c_bar‖ ^ 2) =
          setting.opt.η ^ 2 * τ * Real.sqrt (τ - 1 / (arch.k_copy : ℝ)) * Real.sqrt (A2.E₀ s r) := by
      rw [hgn_sq]
      have h1 : setting.opt.η ^ 4 * τ ^ 2 * (τ - 1 / (arch.k_copy : ℝ)) * A2.E₀ s r =
          (setting.opt.η ^ 2 * τ) ^ 2 * ((τ - 1 / (arch.k_copy : ℝ)) * A2.E₀ s r) := by ring
      rw [h1, Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq (by positivity),
        Real.sqrt_mul hτ_diff_nn]
      ring
    have herr_half :
        Real.sqrt (∑ j : Fin arch.k_copy, ‖err_taylor j‖ ^ 2) ≤
          (1 / 2 : ℝ) * Real.sqrt (∑ j : Fin arch.k_copy, ‖c_gn j - c_bar‖ ^ 2) := by
      rw [hgn_norm_eq]
      calc Real.sqrt (∑ j : Fin arch.k_copy, ‖err_taylor j‖ ^ 2)
          ≤ (1 / 2 : ℝ) * setting.opt.η ^ 2 * τ * Real.sqrt (τ - 1 / (arch.k_copy : ℝ)) *
              Real.sqrt (A2.E₀ s r) := herr_bd
        _ = (1 / 2 : ℝ) * (setting.opt.η ^ 2 * τ *
              Real.sqrt (τ - 1 / (arch.k_copy : ℝ)) * Real.sqrt (A2.E₀ s r)) := by ring
    -- L2 triangle inequality on `Fin arch.k_copy`
    have htri :
        Real.sqrt (∑ j : Fin arch.k_copy, ‖c_gn j - c_bar‖ ^ 2) ≤
          Real.sqrt (∑ j : Fin arch.k_copy, ‖comm_perp j‖ ^ 2) +
            Real.sqrt (∑ j : Fin arch.k_copy, ‖err_taylor j‖ ^ 2) := by
      let v_cp : EuclideanSpace ℝ (Fin arch.k_copy) := WithLp.toLp 2 (fun j => ‖comm_perp j‖)
      let v_er : EuclideanSpace ℝ (Fin arch.k_copy) := WithLp.toLp 2 (fun j => ‖err_taylor j‖)
      have hv_cp : ‖v_cp‖ = Real.sqrt (∑ j : Fin arch.k_copy, ‖comm_perp j‖ ^ 2) := by
        rw [EuclideanSpace.norm_eq]
        refine congrArg Real.sqrt (Finset.sum_congr rfl fun j _ => ?_)
        simp [v_cp]
      have hv_er : ‖v_er‖ = Real.sqrt (∑ j : Fin arch.k_copy, ‖err_taylor j‖ ^ 2) := by
        rw [EuclideanSpace.norm_eq]
        refine congrArg Real.sqrt (Finset.sum_congr rfl fun j _ => ?_)
        simp [v_er]
      have hpt : ∀ j : Fin arch.k_copy,
          ‖c_gn j - c_bar‖ ^ 2 ≤ (‖comm_perp j‖ + ‖err_taylor j‖) ^ 2 := by
        intro j
        have hsub_eq : c_gn j - c_bar = comm_perp j - err_taylor j :=
          eq_sub_of_add_eq (hdecomp j).symm
        have hle : ‖c_gn j - c_bar‖ ≤ ‖comm_perp j‖ + ‖err_taylor j‖ := by
          rw [hsub_eq]; exact norm_sub_le _ _
        exact pow_le_pow_left₀ (norm_nonneg _) hle 2
      have hsum_le :
          ∑ j : Fin arch.k_copy, ‖c_gn j - c_bar‖ ^ 2 ≤ ‖v_cp + v_er‖ ^ 2 := by
        calc ∑ j : Fin arch.k_copy, ‖c_gn j - c_bar‖ ^ 2
            ≤ ∑ j : Fin arch.k_copy, (‖comm_perp j‖ + ‖err_taylor j‖) ^ 2 :=
              Finset.sum_le_sum fun j _ => hpt j
          _ = ‖v_cp + v_er‖ ^ 2 := by
              rw [EuclideanSpace.norm_eq, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]
              refine Finset.sum_congr rfl fun j _ => ?_
              simp [v_cp, v_er]
      have hsqrt_le : Real.sqrt (∑ j : Fin arch.k_copy, ‖c_gn j - c_bar‖ ^ 2) ≤ ‖v_cp + v_er‖ := by
        calc Real.sqrt (∑ j : Fin arch.k_copy, ‖c_gn j - c_bar‖ ^ 2)
            ≤ Real.sqrt (‖v_cp + v_er‖ ^ 2) := Real.sqrt_le_sqrt hsum_le
          _ = ‖v_cp + v_er‖ := Real.sqrt_sq (norm_nonneg _)
      exact hsqrt_le.trans ((norm_add_le v_cp v_er).trans_eq (by rw [hv_cp, hv_er]))
    have hhalf_le :
        (1 / 2 : ℝ) * Real.sqrt (∑ j : Fin arch.k_copy, ‖c_gn j - c_bar‖ ^ 2) ≤
          Real.sqrt (∑ j : Fin arch.k_copy, ‖comm_perp j‖ ^ 2) := by linarith
    have hsq := pow_le_pow_left₀ (by positivity) hhalf_le 2
    rw [mul_pow, Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _),
      Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _), hgn_sq] at hsq
    linarith
  calc ∑ r : Fin arch.p_blk,
        setting.opt.η ^ 4 *
          (Paper.Ch1.cancellationTension (arch.a_of s θ r)) ^ 2 *
          (Paper.Ch1.cancellationTension (arch.a_of s θ r) -
            1 / (arch.k_copy : ℝ)) * (A2.E₀ s r / 4)
      ≤ ∑ r : Fin arch.p_blk, ∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ B₁ B₂ r j‖ ^ 2 :=
        Finset.sum_le_sum fun r _ => hper_blk r
    _ ≤ ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
          (sgdComm
            (vanillaEuclidMiniBatchCEGrad setting B₁)
            (vanillaEuclidMiniBatchCEGrad setting B₂)
            setting.opt.η (vanillaParamsToEuclid θ))‖ ^ 2 :=
        vanillaCommPerp_sq_sum_le_starProj_multi setting
          (arch.layout.layer0CopyIdx arch.hlayout_ℓ0)
          (arch.layout.layer0CopyIdx_inj arch.hlayout_ℓ0)
          (arch.U s.castSucc) s (arch.hlayout_U_sym s) θ B₁ B₂

/-- Concrete arbitrary-depth 1-step Euclidean CE gradient bound on `InHorizonBall`,
discharged directly from `vanillaEuclidMiniBatchCEGrad_norm_le_on_ball`. -/
lemma VanillaStageArchitecture.arch_step_euclid_bd
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hball : arch.InHorizonBall θ) :
    ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤
      arch.derivedStepGradCap :=
  vanillaEuclidMiniBatchCEGrad_norm_le_on_ball setting arch.θ_ref arch.hX_bd θ B hball

lemma VanillaStageArchitecture.hleak_trans_nn
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) :
    0 ≤ arch.leak_trans s :=
  arch.derivedStepGradCap_nn

/-- Derived 1-step transverse leakage bound on `InHorizonBall`, proved unconditionally from
`orthComplProj_properties` and `arch_step_euclid_bd`. -/
lemma VanillaStageArchitecture.htube_leak_loc
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (hη : 0 ≤ setting.opt.η)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid arch.θ_ref‖ ≤ arch.R_horizon)
    (_ : ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      arch.δ_tube s.castSucc) :
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
      (vanillaParamsToEuclid (vanillaCESGDStep setting B θ))‖ ≤
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ +
        setting.opt.η * arch.leak_trans s := by
  have hstep_eq :
      vanillaParamsToEuclid (vanillaCESGDStep setting B θ) =
        vanillaParamsToEuclid θ -
          setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) := by
    ext ⟨i, idx⟩; cases idx <;> rfl
  have hg_bd := arch.arch_step_euclid_bd θ B hball
  have hprop := Paper.Math.DynamicEoS.orthComplProj_properties (arch.U s.castSucc)
  rw [hstep_eq, hprop.1]
  calc ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ) -
          Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
            (setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖
      ≤ ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ +
          ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
            (setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ :=
        norm_sub_le _ _
    _ ≤ ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ +
          ‖setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ :=
        add_le_add le_rfl (hprop.2.2 _)
    _ ≤ ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ +
          setting.opt.η * arch.leak_trans s := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]
        exact add_le_add le_rfl (mul_le_mul_of_nonneg_left hg_bd hη)

lemma VanillaStageArchitecture.hM_obs_max_ge
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) :
    arch.γ₀ ≤ arch.M_obs_max s :=
  le_max_left _ _

/-- Derived stage-margin upper bound on `InStageActive`, eliminating `hm_obs_ub` as a field. -/
lemma VanillaStageArchitecture.hm_obs_ub
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid arch.θ_ref‖ ≤ arch.R_horizon)
    (htube : ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      arch.δ_tube s.castSucc) :
    arch.stageMarginObs s θ ≤ arch.M_obs_max s := by
  have hself : arch.m_self_of s θ ≤
      2 * Real.sqrt (vanillaFwdSqBound (‖vanillaParamsToEuclid arch.θ_ref‖ + arch.R_horizon)
        arch.R_x (setting.model.depth + 1)) :=
    (le_abs_self _).trans
      (vanillaSubsetMargin_abs_le_on_ball setting (arch.cleanPool s) (arch.posClass s)
        (arch.negClass s) arch.θ_ref arch.hX_bd θ hball)
  have hdw : ‖arch.Δw_of s θ‖ ≤ arch.r_split s := arch.hΔw_bd_loc s θ htube
  have hn_pos : (0 : ℝ) < (setting.data.n_samples : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples)
  have hcoarse :
      (∑ u : Fin setting.data.n_samples,
        symmetricSplitCoarsePerturb setting.model.activation (arch.w_bar s)
          (arch.u_coarse s) (arch.v₀ s) (arch.Δv s)
          (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u)) /
      (setting.data.n_samples : ℝ) ≤
      match setting.model.activation with
      | .tanh => (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * (arch.r_split s) ^ 2 * arch.R_x ^ 2
      | .relu => (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * arch.r_split s * arch.R_x := by
    rw [div_le_iff₀ hn_pos]
    cases hact : setting.model.activation with
    | tanh =>
      have hpt : ∀ u : Fin setting.data.n_samples,
          symmetricSplitCoarsePerturb .tanh (arch.w_bar s) (arch.u_coarse s) (arch.v₀ s) (arch.Δv s)
            (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u) ≤
            (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * (arch.r_split s) ^ 2 * arch.R_x ^ 2 := by
        intro u
        have hb := (Paper.Math.Splitting.Multistage.tanh_symmetric_split_coarse_interference_bound
          (arch.w_bar s) (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u)
          (arch.u_coarse s) (arch.v₀ s) (arch.Δv s) (arch.horth_split s)).1.1
        have h1 : ‖arch.Δw_of s θ‖ ^ 2 ≤ (arch.r_split s) ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) hdw 2
        have h2 : ‖vanillaDatasetInputEuclid setting u‖ ^ 2 ≤ arch.R_x ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) (arch.hX_bd u) 2
        calc symmetricSplitCoarsePerturb .tanh _ _ _ _ _ _
            ≤ |symmetricSplitCoarsePerturb .tanh _ _ _ _ _ _| := le_abs_self _
          _ ≤ (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| *
                ‖arch.Δw_of s θ‖ ^ 2 * ‖vanillaDatasetInputEuclid setting u‖ ^ 2 := hb
          _ ≤ (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| *
                (arch.r_split s) ^ 2 * arch.R_x ^ 2 := by
              have hnn : 0 ≤ (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| := by positivity
              have hm1 := mul_le_mul_of_nonneg_left h1 hnn
              exact mul_le_mul hm1 h2 (sq_nonneg _) (by positivity)
      calc ∑ u : Fin setting.data.n_samples, _
          ≤ ∑ _u : Fin setting.data.n_samples,
              ((1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * (arch.r_split s) ^ 2 * arch.R_x ^ 2) :=
            Finset.sum_le_sum fun u _ => hpt u
        _ = ((1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * (arch.r_split s) ^ 2 * arch.R_x ^ 2) *
              (setting.data.n_samples : ℝ) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]
    | relu =>
      have hpt : ∀ u : Fin setting.data.n_samples,
          symmetricSplitCoarsePerturb .relu (arch.w_bar s) (arch.u_coarse s) (arch.v₀ s) (arch.Δv s)
            (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u) ≤
            (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * arch.r_split s * arch.R_x := by
        intro u
        have hb0 := (Paper.Math.Splitting.Multistage.relu_symmetric_split_coarse_interference_bound
          (arch.w_bar s) (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u)
          (arch.u_coarse s) (arch.v₀ s) (arch.Δv s) (arch.horth_split s)).2.1
        have hind : (if |inner ℝ (arch.w_bar s) (vanillaDatasetInputEuclid setting u)| <
            |inner ℝ (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u)| then (1 : ℝ) else 0) ≤ 1 := by
          split_ifs <;> norm_num
        have hb : |symmetricSplitCoarsePerturb .relu (arch.w_bar s) (arch.u_coarse s) (arch.v₀ s)
            (arch.Δv s) (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u)| ≤
            (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| *
              ‖arch.Δw_of s θ‖ * ‖vanillaDatasetInputEuclid setting u‖ :=
          hb0.trans (mul_le_of_le_one_right (by positivity) hind)
        calc symmetricSplitCoarsePerturb .relu _ _ _ _ _ _
            ≤ |symmetricSplitCoarsePerturb .relu _ _ _ _ _ _| := le_abs_self _
          _ ≤ (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| *
                ‖arch.Δw_of s θ‖ * ‖vanillaDatasetInputEuclid setting u‖ := hb
          _ ≤ (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| *
                arch.r_split s * arch.R_x := by
              have hnn : 0 ≤ (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| := by positivity
              have hm1 := mul_le_mul_of_nonneg_left hdw hnn
              exact mul_le_mul hm1 (arch.hX_bd u) (norm_nonneg _) (mul_nonneg hnn (arch.hr_split_nn s))
      calc ∑ u : Fin setting.data.n_samples, _
          ≤ ∑ _u : Fin setting.data.n_samples,
              ((1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * arch.r_split s * arch.R_x) :=
            Finset.sum_le_sum fun u _ => hpt u
        _ = ((1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * arch.r_split s * arch.R_x) *
              (setting.data.n_samples : ℝ) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]
  exact (add_le_add hself hcoarse).trans (le_max_right _ _)

/-! ## Section 5: Internal Point-to-Trajectory Derivation Lemmas -/

lemma point_local_stageMarginObs_step_retention
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hη_nn : 0 ≤ setting.opt.η)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hact : arch.InStageActive s θ)
    (htube' : arch.InStageTube s (vanillaCESGDStep setting B θ)) :
    0 ≤ A4.concreteKappaRet s ∧
    arch.stageMarginObs s θ +
      setting.opt.η *
        (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (arch.stageMarginObs s θ)) -
          A4.concreteKappaRet s) ≤
      arch.stageMarginObs s (vanillaCESGDStep setting B θ) := by
  have hn1 : 1 ≤ setting.data.n_samples := le_trans (by decide : 1 ≤ 2) setting.data.hn_samples
  let θ' := vanillaCESGDStep setting B θ
  have hdw_eq := arch.hΔw_step_loc s θ B hact.1 hact.2
  have hdw2 : ‖arch.Δw_of s θ - setting.opt.η • arch.g_Δw_of s θ B‖ ≤ arch.r_split s := by
    rw [← hdw_eq]
    exact arch.hΔw_bd_loc s θ' htube'
  have hG_Δ_nn : 0 ≤ A4.G_Δ s :=
    (norm_nonneg _).trans (A4.hg_Δw_bd_loc s θ (fun _ => ⟨0, hn1⟩) hact)
  obtain ⟨hκ_nn, hdiff⟩ :=
    point_local_symmetric_split_step_bound hn1 setting.model.activation
      (arch.w_bar s) (vanillaDatasetInputEuclid setting)
      (arch.u_coarse s) (arch.v₀ s) (arch.Δv s) (arch.horth_split s)
      (arch.Δw_of s θ) (arch.g_Δw_of s θ B)
      hη_nn (arch.hr_split_nn s) hG_Δ_nn arch.hR_x_nn arch.hX_bd
      (arch.hΔw_bd_loc s θ hact.2) hdw2 (A4.hg_Δw_bd_loc s θ B hact)
  refine ⟨hκ_nn, ?_⟩
  rw [← hdw_eq] at hdiff
  have hlow := neg_le_of_abs_le hdiff
  have hself := A4.hm_self_step_loc s θ B hact htube'
  dsimp [VanillaStageArchitecture.stageMarginObs,
    StandingAssumption4_DataLaplacian.concreteKappaRet] at hself ⊢
  linarith

end
end
end Paper.CoherentFitting
