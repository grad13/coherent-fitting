module

public import Paper.Chapters.Ch1_KroneckerAndAlignment
public import Paper.Chapters.Ch2_SingularValley
public import Paper.Chapters.Ch3_HolonomyCommutator
public import Paper.Chapters.Ch4_DataPoincare
public import Paper.Chapters.Ch5.CrossStageRetention
public import Paper.Chapters.Ch5.TrajectoryUnion
public import Paper.Chapters.Ch5.Phase0StochBridge
public import Paper.Chapters.Ch5.ActiveCorridor
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch5_CoherentFitting — Layer 3: End-to-End 4-Assumption Coherent Fitting Theorem

Exports:
- `vanillaTrajAndActivationLaws`: Layer-0 `(C1)` trajectory/slice identities and elementary
  `tanh`/`relu` activation laws (standing-assumption-free);
- `CoherentFittingTheoremResult`: structured `Prop` packaging all 16 theorem outputs of the
  end-to-end Coherent Fitting theorem;
- `vanilla_coherent_fitting_four_assumptions`: flagship master theorem assembled directly from
  `Ch1`–`Ch4` and `Paper.Chapters.Ch5.{CrossStageRetention, TrajectoryUnion}`;
- `vanilla_coherent_fitting_with_active_subEoS`: corridor-staying trajectory-wide active Sub-EoS corollary;
- `vanilla_coherent_fitting_unified_stochastic_trajectory`: unified Phase-0 + Phase-1–K theorem;
- `vanilla_coherent_fitting_population_generalization`: width-independent `p_s`-dimensional tube
  population margin generalization corollary on corridor-staying trajectories.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

/-! ## Layer-0 Concrete Trajectory & Activation Laws -/

/-- Layer-0 concrete `VanillaSetting` finite-step SGD trajectory & first-layer slice update laws
(`(C1)`) together with elementary `tanh` derivative/quadratic-error bounds and `relu` positive
homogeneity (independent of standing assumptions `A1`–`A4`). -/
theorem vanillaTrajAndActivationLaws
    (setting : VanillaSetting) (θ₀ : VanillaParams setting.model) :
    let η : ℝ := setting.opt.η
    let C_out : ℕ := setting.model.widths (Fin.last (setting.model.depth + 1))
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    ((vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ 0) = vanillaParamsToEuclid θ₀ ∧
      ∀ t : ℕ, vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ (t + 1)) =
        sgdStep (vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches t)) η
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ t))) ∧
      (∀ (N k : ℕ) (hk : k ≤ N),
        prefixStochTraj (vanillaStochStep setting) θ₀
          (fun j : Fin N => setting.opt.batches j.val) k hk = vanillaCESGDTraj setting θ₀ k) ∧
      (∀ {N : ℕ} (θ_start : VanillaParams setting.model) (ω : Fin N → Ω) (k : ℕ) (hk : k + 1 ≤ N),
        vanillaParamsToEuclid (prefixStochTraj (vanillaStochStep setting) θ_start ω (k + 1) hk) =
        sgdStep (vanillaEuclidMiniBatchCEGrad setting (ω ⟨k, Nat.lt_of_succ_le hk⟩)) η
          (vanillaParamsToEuclid (prefixStochTraj (vanillaStochStep setting) θ_start ω k
            (Nat.le_of_succ_le hk)))) ∧
      (∀ (z : Fin C_out → ℝ) (y c : Fin C_out), |vanillaCELogitGrad z y c| ≤ 1) ∧
      (∀ (j : Fin (setting.model.widths 1)) (B : Ω) (θ : VanillaParams setting.model),
        vanillaFirstLayerUnitWeight setting j (vanillaCESGDStep setting B θ) =
          vanillaFirstLayerUnitWeight setting j θ - η • vanillaFirstLayerUnitGrad setting j B θ) ∧
      (∀ (j₁ j₂ : Fin (setting.model.widths 1)) (B : Ω) (θ : VanillaParams setting.model),
        vanillaFirstLayerPairHalfDiff setting j₁ j₂ (vanillaCESGDStep setting B θ) =
          vanillaFirstLayerPairHalfDiff setting j₁ j₂ θ -
            η • ((1 / 2 : ℝ) •
              (vanillaFirstLayerUnitGrad setting j₁ B θ - vanillaFirstLayerUnitGrad setting j₂ B θ))) ∧
      (∀ (U : Submodule ℝ (VanillaParamSpace setting.model))
        (j₁ j₂ : Fin (setting.model.widths 1)), j₁ ≠ j₂ →
        (∀ v ∈ U, ∀ c : Fin (setting.model.widths 0),
          (euclidToVanillaParams v 0).W j₁ c = (euclidToVanillaParams v 0).W j₂ c) →
        ∀ θ : VanillaParams setting.model,
          2 * ‖vanillaFirstLayerPairHalfDiff setting j₁ j₂ θ‖ ^ 2 ≤
            ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid θ)‖ ^ 2)) ∧
    ((∀ z : ℝ, HasDerivAt VanillaActivation.tanh.eval (VanillaActivation.tanh.deriv z) z ∧
        |VanillaActivation.tanh.eval z| ≤ |z| ∧ |VanillaActivation.tanh.deriv z - 1| ≤ z ^ 2) ∧
      (∀ {α : ℝ}, 0 ≤ α → ∀ z : ℝ,
        VanillaActivation.relu.eval (α * z) = α * VanillaActivation.relu.eval z)) := by
  refine ⟨⟨vanillaCESGDTraj_euclid_eq_sgdStep setting θ₀,
    (vanilla_prefixStochTraj_bridge setting θ₀).1, (vanilla_prefixStochTraj_bridge setting θ₀).2,
    fun z y c => vanillaCELogitGrad_abs_le_one z y c,
    fun j B θ => vanillaFirstLayerUnitWeight_step_eq setting j B θ,
    fun j₁ j₂ B θ => vanillaFirstLayerPairHalfDiff_step_eq setting j₁ j₂ B θ,
    fun U j₁ j₂ _ hU_sym θ =>
      vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl setting U j₁ j₂ hU_sym θ⟩, ?_⟩
  obtain ⟨_, _, habs_t, hder_t⟩ := Paper.Ch1.real_tanh_small_init_bounds
  refine ⟨fun z => ⟨vanillaActivation_deriv_spec.1 z, ?_, ?_⟩, fun hα z => Paper.Ch1.relu_pos_homog hα z⟩
  · simpa [VanillaActivation.eval] using habs_t z
  · have hd := hder_t z; dsimp [VanillaActivation.deriv]; rw [hd.1]; exact hd.2

/-! ## Flagship 4-Assumption Coherent Fitting Result & Master Theorem -/

/-- Structured `Prop` bundling all 16 Coherent Fitting theorem outputs (`(C2)`–`(C5)`) derived
under `(arch, A2, A1, A3, A4)`. -/
structure CoherentFittingTheoremResult
    (setting : VanillaSetting) (θ₀ : VanillaParams setting.model) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) : Prop where
  unpinchedAtInit :
    A3.M_unpinched <
      Paper.Ch1.pinchRadius arch.k_copy setting.opt.η A3.lam_w0 (4 * (arch.δ_tube 0) ^ 2) A3.E0_init
  subEoSEnvInvariance :
    ∀ t : ℕ, (t : ℝ) * (setting.opt.η * arch.G_env) ≤ A3.r_EoS - arch.r_loc θ₀ →
      (∀ τ < t, arch.InAllCorridors (vanillaCESGDTraj setting θ₀ τ) ∧
        arch.InParamBall (vanillaCESGDTraj setting θ₀ τ)) →
      arch.r_loc (vanillaCESGDTraj setting θ₀ t) ≤ A3.r_EoS ∧
      A3.S_loc (vanillaCESGDTraj setting θ₀ t) ≤ 2 / setting.opt.η
  warmupConeAlignment :
    let η : ℝ := setting.opt.η; let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize; let Ω : Type := Fin m_b → Fin n_pool
    let u_phase0 : VanillaInputEuclid setting := ‖arch.b_coh‖⁻¹ • arch.b_coh
    let T_warm : ℕ :=
      Paper.Ch1.warmupHorizon (arch.r_loc θ₀) A3.r_act η A4.a_min ‖arch.b_coh‖ A4.ξ_bar A3.γ_target
    0 < T_warm ∧ ‖vanillaParamsToEuclid θ₀‖ + (T_warm : ℝ) * (η * A4.G_corridor) ≤ arch.R_par ∧
    (∀ (θ : VanillaParams setting.model) (j : Fin arch.k_copy), arch.InAllCorridors θ →
      (∀ s : Fin K, arch.stageMarginObs s θ < arch.γ₀) →
      A4.a_min ≤ poolAGainLoc setting arch.unitIdx arch.b_coh j θ ∧
      ‖poolXiLoc setting arch.unitIdx arch.b_coh j θ‖ ≤ A4.ξ_bar ∧
      ∑ B : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b B • arch.w_unit j (vanillaCESGDStep setting B θ) =
        arch.w_unit j θ + η • (poolAGainLoc setting arch.unitIdx arch.b_coh j θ • arch.b_coh +
          poolXiLoc setting arch.unitIdx arch.b_coh j θ)) ∧
    ∀ t : ℕ, T_warm ≤ t → (∀ τ < t, arch.InAllCorridors (vanillaCESGDTraj setting θ₀ τ)) →
      (∀ τ < t, ∀ s : Fin K, arch.stageMarginObs s (vanillaCESGDTraj setting θ₀ τ) < arch.γ₀) →
      let w_pool : Fin arch.k_copy → ℕ → VanillaInputEuclid setting := fun j =>
        Paper.Ch1.sgdUnitTraj (arch.w_unit j θ₀) arch.b_coh η
          (fun τ => poolAGainLoc setting arch.unitIdx arch.b_coh j (vanillaCESGDTraj setting θ₀ τ))
          (fun τ => poolXiLoc setting arch.unitIdx arch.b_coh j (vanillaCESGDTraj setting θ₀ τ))
      (∀ j : Fin arch.k_copy, A3.r_act ≤ inner ℝ (w_pool j t) u_phase0 ∧ A3.r_act ≤ ‖w_pool j t‖ ∧
        1 - (inner ℝ (w_pool j t) u_phase0 / ‖w_pool j t‖) ^ 2 ≤ A3.γ_target ^ 2) ∧
      (∀ j l : Fin arch.k_copy, 1 - 2 * A3.γ_target ^ 2 ≤
        inner ℝ (w_pool j t) (w_pool l t) / (‖w_pool j t‖ * ‖w_pool l t‖))
  phase1FisherAndPinch :
    let η : ℝ := setting.opt.η
    ∀ (s : Fin K) (r : Fin arch.p_blk) (θ_act : VanillaParams setting.model),
      A1.InSubEoSRegion s θ_act → |arch.stageMarginObs s θ_act| ≤ A3.γ_warm →
      let g₁ := vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s)
      let g₂ := vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s)
      let θ_E := vanillaParamsToEuclid θ_act; let U_s := arch.U s.castSucc
      ‖sgdStep g₂ η (sgdStep g₁ η θ_E) - (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ_E)) : VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
      ‖sgdStep g₁ η (sgdStep g₂ η θ_E) - (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ_E)) : VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
      ∀ (u_hol : VanillaInputEuclid setting), ‖u_hol‖ = Real.sqrt (A2.E₀ s r) →
        Real.sqrt (∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ_act (A2.b₁ s) (A2.b₂ s) r j -
          (η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ_act r) * (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤ η ^ 2 * A1.R_taylor s →
      0 < Real.exp (-A3.γ_warm) / (1 + Real.exp (-A3.γ_warm)) ^ 2 ∧
      Real.exp (-A3.γ_warm) / (1 + Real.exp (-A3.γ_warm)) ^ 2 ≤
        Paper.Math.Splitting.Multistage.ceFisherWeight (arch.stageMarginObs s θ_act) ∧
      ∑ j : Fin arch.k_copy, (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ)) ^ 2 =
        Paper.Ch1.cancellationTension (arch.a_of s θ_act r) - 1 / (arch.k_copy : ℝ) ∧
      (Paper.Ch1.cancellationTension (arch.a_of s θ_act r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
        max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 6)
          (16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s)) ∧
      ∑ j : Fin arch.k_copy, (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ)) ^ 2 ≤
        max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 2)
          ((16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s)) ^ ((1 : ℝ) / 3)) ∧
      1 < 2 / (η * A1.lam_w s)
  tubeHolonomyPinch :
    let η : ℝ := setting.opt.η
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    ∀ (s : Fin K) (θ : VanillaParams setting.model) (B₁ B₂ : Ω),
      A1.InSubEoSRegion s θ → A2.ActiveHolonomyPair s B₁ B₂ →
      let g₁ := vanillaEuclidMiniBatchCEGrad setting B₁
      let g₂ := vanillaEuclidMiniBatchCEGrad setting B₂
      let θ_E := vanillaParamsToEuclid θ; let U_s := arch.U s.castSucc
      ‖sgdStep g₂ η (sgdStep g₁ η θ_E) - (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ_E)) : VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
      ‖sgdStep g₁ η (sgdStep g₂ η θ_E) - (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ_E)) : VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
      ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 ≤ 4 * (arch.δ_tube s.castSucc) ^ 2 ∧
      (∀ (r : Fin arch.p_blk) (u_hol : VanillaInputEuclid setting), ‖u_hol‖ = Real.sqrt (A2.E₀ s r) →
        Real.sqrt (∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ B₁ B₂ r j -
          (η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ r) * (arch.a_of s θ r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤ η ^ 2 * A1.R_taylor s →
        0 ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ∧
        (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
          max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 6)
            (16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s)) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
          max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 2)
            ((16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s)) ^ ((1 : ℝ) / 3)) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
          max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s)) ^ 2)
            (16 * (arch.k_copy : ℝ) ^ 2 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s)) ∧
        (arch.δ_tube s.castSucc = 0 → A1.R_taylor s = 0 →
          Paper.Ch1.cancellationTension (arch.a_of s θ r) = 1 / (arch.k_copy : ℝ)))
  noncircularSubEoSCompression :
    let η : ℝ := setting.opt.η
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    ∀ (s : Fin K) (θ : VanillaParams setting.model) (B₁ B₂ : Ω),
      arch.InParamBall θ → A1.InSubEoSRegion s θ → A2.ActiveHolonomyPair s B₁ B₂ →
      ∀ {L_seg : ℝ}, 0 ≤ L_seg →
      ‖vanillaEuclidMiniBatchCEGrad setting B₁
          (vanillaParamsToEuclid θ - η • vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)) -
        vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)‖ ≤
        L_seg * ‖η • vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)‖ →
      ‖vanillaEuclidMiniBatchCEGrad setting B₂
          (vanillaParamsToEuclid θ - η • vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)) -
        vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)‖ ≤
        L_seg * ‖η • vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)‖ →
      ∀ (r : Fin arch.p_blk) (u_hol : VanillaInputEuclid setting), ‖u_hol‖ = Real.sqrt (A2.E₀ s r) →
        Real.sqrt (∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ B₁ B₂ r j -
          (η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ r) * (arch.a_of s θ r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤ η ^ 2 * A1.R_taylor s →
        (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
          max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 6)
            (16 * L_seg ^ 2 * A1.D_max ^ 2 / (η ^ 2 * A2.E₀ s r)) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
          max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2)
            (16 * (arch.k_copy : ℝ) ^ 2 * L_seg ^ 2 * A1.D_max ^ 2 / (η ^ 2 * A2.E₀ s r)) ∧
        (16 * (arch.k_copy : ℝ) ^ 2 * L_seg ^ 2 * A1.D_max ^ 2 < (1 - 1 / (arch.k_copy : ℝ)) * (η ^ 2 * A2.E₀ s r) →
          1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) ∧
          Paper.Ch1.cancellationTension (arch.a_of s θ r) < 1) ∧
        1 < 2 / (η * A1.lam_w s)
  initSubEoSCompression :
    let η : ℝ := setting.opt.η
    ∀ (s : Fin K) (r : Fin arch.p_blk) {L_seg : ℝ}, 0 ≤ L_seg →
      ‖vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s)
          (vanillaParamsToEuclid θ₀ - η • vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s) (vanillaParamsToEuclid θ₀)) -
        vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s) (vanillaParamsToEuclid θ₀)‖ ≤
        L_seg * ‖η • vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s) (vanillaParamsToEuclid θ₀)‖ →
      ‖vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s)
          (vanillaParamsToEuclid θ₀ - η • vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s) (vanillaParamsToEuclid θ₀)) -
        vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s) (vanillaParamsToEuclid θ₀)‖ ≤
        L_seg * ‖η • vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s) (vanillaParamsToEuclid θ₀)‖ →
      ∀ (u_hol : VanillaInputEuclid setting), ‖u_hol‖ = Real.sqrt (A2.E₀ s r) →
        Real.sqrt (∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ₀ (A2.b₁ s) (A2.b₂ s) r j -
          (η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ₀ r) * (arch.a_of s θ₀ r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤ η ^ 2 * A1.R_taylor s →
        16 * (arch.k_copy : ℝ) ^ 2 * L_seg ^ 2 * A1.D_max ^ 2 < (1 - 1 / (arch.k_copy : ℝ)) * (η ^ 2 * A2.E₀ s r) →
        1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ₀ r) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ₀ r) < 1 ∧ 1 < 2 / (η * A1.lam_w s)
  crossStageRetention :
    let η : ℝ := setting.opt.η; let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize; let Ω : Type := Fin m_b → Fin n_pool
    let T_tot : ℕ := A4.totalSteps
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_tot
    ∀ s : Fin K,
      0 < A4.M_buf s / 2 ∧
      (let stageRetentionFailEvent : Finset (Fin T_tot → Ω) :=
        Finset.univ.filter (fun ω : Fin T_tot → Ω =>
          (∀ (t : ℕ) (ht : t ≤ T_tot),
            arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
          ∃ (k : ℕ) (hk : k ≤ T_tot),
            arch.γ₀ ≤ arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) ∧
            ∃ (t₂ : ℕ) (ht₂ : t₂ ≤ T_tot), k ≤ t₂ ∧
              arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t₂ ht₂) ≤ A4.M_buf s / 2)
      ∑ ω ∈ stageRetentionFailEvent, P_tot ω ≤ A4.δ_ret s) ∧
      (∀ m : ℝ, A4.M_buf s / 2 ≤ m →
        1 - Paper.Math.Splitting.Multistage.ceProb m ≤ Real.exp (-(A4.M_buf s / 2)) ∧
        Paper.Math.Splitting.Multistage.ceFisherWeight m ≤ Real.exp (-(A4.M_buf s / 2)) ∧
        (2 / A1.η_cat) * Real.exp (A4.M_buf s / 2) <
          2 / (η * Paper.Math.Splitting.Multistage.ceFisherWeight m))
  multiclassSoftmaxAttenuation :
    let n_pool : ℕ := setting.data.n_samples
    let C_out : ℕ := setting.model.widths (Fin.last (setting.model.depth + 1))
    ∀ (θ : VanillaParams setting.model) (idx : Fin n_pool) (S : Finset (Fin C_out)),
      let y := setting.data.Y idx
      let z := vanillaLogits setting.model θ (setting.data.X idx)
      let p := vanillaSoftmax z
      y ∈ S → (∀ c : Fin C_out, c ∉ S → arch.γ₀ ≤ z y - z c) →
      (1 - (∑ s_c ∈ S, p s_c) ≤ (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-arch.γ₀)) ∧
      (∀ (v : Fin C_out → ℝ) (Δ_v : ℝ), 0 ≤ Δ_v →
        (∀ s_c ∈ S, v s_c = v y) → (∀ c : Fin C_out, c ∉ S → |v c - v y| ≤ Δ_v) →
        ∑ c : Fin C_out, p c * (v c) ^ 2 - (∑ c : Fin C_out, p c * v c) ^ 2 ≤
          (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-arch.γ₀) * Δ_v ^ 2) ∧
      (∀ (y' : Fin C_out), y' ∈ S → y' ≠ y → z y' = z y →
        let u_fine : Fin C_out → ℝ := fun c => if c = y then 1 else if c = y' then -1 else 0
        ((1 - p y) - (0 - p y') = 1) ∧
        (∑ c : Fin C_out, p c * (u_fine c) ^ 2 - (∑ c : Fin C_out, p c * u_fine c) ^ 2 = 2 * p y))
  finitePoolBatchNorm :
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    2 ≤ n_pool ∧ 1 ≤ m_b ∧ ∑ ω : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b ω = 1
  dataGraphPoincareSNR :
    let η : ℝ := setting.opt.η; let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize; let Ω : Type := Fin m_b → Fin n_pool
    ∀ (s : Fin K) (θ : VanillaParams setting.model),
      arch.InStageActive s θ → 0 < arch.s_pos_of s θ → arch.stageMarginObs s θ < arch.γ₀ →
      vecVar (uniformPoolProb n_pool) (arch.g_pool_of s θ) ≤
        A4.lam_in⁻¹ * Paper.Ch4.weightedVecDirichlet A4.W_graph (arch.g_pool_of s θ) ∧
      vecVar (uniformPoolProb n_pool) (arch.g_pool_of s θ) ≤ arch.M_frob_sq_sup A4.W_graph s / A4.lam_in ∧
      0 < η * (A4.β_s s / 2) ∧
      η * (A4.β_s s / 2) ≤ ∑ B : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b B * A4.localMarginIncrement s θ B
  stageHittingAndRetention :
    let η : ℝ := setting.opt.η; let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize; let Ω : Type := Fin m_b → Fin n_pool
    ∀ (s : Fin K) (ω_pre : Fin (A4.cumSteps s.val) → Ω),
      (∀ (t : ℕ) (ht : t ≤ A4.cumSteps s.val),
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht)) →
      let θ_start := prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre (A4.cumSteps s.val) le_rfl
      let N_s := A4.N_stage s
      let P_N := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) N_s
      let totalCard : ℝ := (((n_pool ^ m_b) ^ N_s : ℕ) : ℝ)
      let noHitInCorridor : Finset (Fin N_s → Ω) :=
        Finset.univ.filter (fun ω : Fin N_s → Ω =>
          (∀ (k : ℕ) (hk : k ≤ N_s), arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk)) ∧
          ∀ (k : ℕ) (hk : k ≤ N_s), arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk) < arch.γ₀)
      let goodEvent : Finset (Fin N_s → Ω) := Finset.univ \ noHitInCorridor
      ∑ ω : Fin N_s → Ω, P_N ω = 1 ∧ A4.stageEntryFloor s ≤ arch.stageMarginObs s θ_start ∧
      0 < (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
      (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤ arch.s_pos_of s θ_start ∧
      (noHitInCorridor.card : ℝ) / totalCard = ∑ ω ∈ noHitInCorridor, P_N ω ∧
      (noHitInCorridor.card : ℝ) / totalCard ≤
        Real.exp (-((m_b : ℝ) * (N_s : ℝ) * (η * (A4.β_s s / 2)) ^ 2 / (2 * (A4.stepSubGaussianRadius s) ^ 2))) ∧
      (noHitInCorridor.card : ℝ) / totalCard ≤ A4.δ_stage ∧
      1 - A4.δ_stage ≤ (goodEvent.card : ℝ) / totalCard ∧
      (∀ ω ∈ goodEvent,
        (∀ (k : ℕ) (hk : k ≤ N_s), arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk)) →
        ∃ (k_hit : ℕ) (hk : k_hit ≤ N_s),
          arch.γ₀ ≤ arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ_start ω k_hit hk))
  globalHorizonAndSeedSurvival :
    let η : ℝ := setting.opt.η; let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize; let Ω : Type := Fin m_b → Fin n_pool
    let T_mem : ℕ := Nat.ceil ((arch.γ_mem - arch.m_noisy_of θ₀) / (η * A4.β_noisy))
    A4.cumSteps 0 = 0 ∧ (∀ s : Fin K, A4.cumSteps s.val < A4.cumSteps (s.val + 1)) ∧
    0 < T_mem ∧ A4.totalSteps < T_mem ∧
    (∀ (ω_ext : Fin (A4.totalSteps + 2) → Ω),
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps + 2),
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω_ext t ht)) →
      ∀ (t : ℕ) (ht : t ≤ A4.totalSteps + 2) (s : Fin K),
        arch.InStageActive s (prefixStochTraj (vanillaStochStep setting) θ₀ ω_ext t ht) ∧
        A4.TubeStayInv s t (prefixStochTraj (vanillaStochStep setting) θ₀ ω_ext t ht)) ∧
    (∀ (ω : Fin A4.totalSteps → Ω),
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) →
      ∀ (s : Fin K) (t : ℕ) (ht : t ≤ A4.totalSteps),
        0 < (1 - η * A4.L_trans s) ^ t * A3.δ_init s ∧
        (1 - η * A4.L_trans s) ^ t * A3.δ_init s ≤
          arch.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
  jointSuccessEventGuarantee :
    let η : ℝ := setting.opt.η; let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize; let Ω : Type := Fin m_b → Fin n_pool
    let T_tot := A4.totalSteps
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_tot
    let corridorExitEvent : Finset (Fin T_tot → Ω) :=
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        ∃ (t : ℕ) (ht : t ≤ T_tot), ¬ arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
    let noisyFailInCorridorEvent : Finset (Fin T_tot → Ω) :=
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        (∀ (t : ℕ) (ht : t ≤ T_tot), arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
        ∃ (t : ℕ) (ht : t ≤ T_tot), arch.γ_mem ≤ arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
    let jointGoodEvent : Finset (Fin T_tot → Ω) :=
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        (∀ (t : ℕ) (ht : t ≤ T_tot), arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
        (∀ s : Fin K,
          (∃ (t_hit : ℕ) (ht : t_hit ≤ T_tot),
            A4.cumSteps s.val ≤ t_hit ∧ t_hit ≤ A4.cumSteps (s.val + 1) ∧
            arch.γ₀ ≤ arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
          (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ T_tot),
            A4.M_buf s / 2 < arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) ∧
        (∀ (t : ℕ) (ht : t ≤ T_tot), arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem))
    ∑ ω : Fin T_tot → Ω, P_tot ω = 1 ∧
    ∑ ω ∈ corridorExitEvent, P_tot ω ≤ A4.δ_corridor ∧
    ∑ ω ∈ noisyFailInCorridorEvent, P_tot ω ≤ A4.δ_noisy ∧
    (1 - (A4.δ_corridor + (K : ℝ) * A4.δ_stage + (∑ s : Fin K, A4.δ_ret s) + A4.δ_noisy) ≤
      ∑ ω ∈ jointGoodEvent, P_tot ω) ∧
    (∀ ω ∈ jointGoodEvent, ∀ (s : Fin K) (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ T_tot),
      1 - Paper.Math.Splitting.Multistage.ceProb
          (arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) ≤
        Real.exp (-(A4.M_buf s / 2)) ∧
      Paper.Math.Splitting.Multistage.ceFisherWeight
          (arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) ≤
        Real.exp (-(A4.M_buf s / 2)) ∧
      (2 / A1.η_cat) * Real.exp (A4.M_buf s / 2) <
        2 / (η * Paper.Math.Splitting.Multistage.ceFisherWeight
          (arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))))
  pythagoreanTubeHandoff :
    ∀ (s : Fin K) (θ : VanillaParams setting.model),
      let θ_E := vanillaParamsToEuclid θ
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) θ_E‖ ≤ arch.δ_tube s.castSucc →
      arch.ε_split s ≤
        ‖((arch.U s.succ).starProjection θ_E : VanillaParamSpace setting.model) -
          ((arch.U s.castSucc).starProjection θ_E : VanillaParamSpace setting.model)‖ →
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.succ) θ_E‖ ^ 2 ≤
        (arch.δ_tube s.castSucc) ^ 2 - (arch.ε_split s) ^ 2 ∧
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.succ) θ_E‖ < arch.δ_tube s.succ
  stableRankConfinement :
    let C_out : ℕ := setting.model.widths (Fin.last (setting.model.depth + 1))
    let L_M : ℝ := derivedLogitJacobianLip setting.model arch.R_par setting.R_x
    ∀ (m : Fin (K + 1)) (θ : VanillaParams setting.model) {σ_par : ℝ},
      arch.InParamBall θ →
      (∀ u, VanillaPairSmooth setting.model θ
        (euclidToVanillaParams ((arch.U m).starProjection (vanillaParamsToEuclid θ)))
        (setting.data.X u)) →
      0 < σ_par →
      σ_par ≤ ‖Paper.Ch5.colLinMap
        (fun j => ((arch.U m).starProjection (arch.v_M_of θ j) : VanillaParamSpace setting.model))‖ →
      Paper.Ch5.stableRank (arch.v_M_of θ) ≤ (Module.finrank ℝ (arch.U m) : ℝ) +
        (C_out : ℝ) * L_M ^ 2 *
          ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ ^ 2 / σ_par ^ 2

/-- **Master Theorem (`vanilla_coherent_fitting_four_assumptions`)**:
End-to-end Coherent Fitting theorem on canonical `VanillaSetting` and `θ₀` (`0` `sorry`,
standard axioms only), returning `CoherentFittingTheoremResult` assembled directly from
`Ch1`–`Ch4` and Chapter 5 cross-stage / Azuma–Hoeffding / handoff results. -/
theorem vanilla_coherent_fitting_four_assumptions
    (setting : VanillaSetting) (θ₀ : VanillaParams setting.model) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    CoherentFittingTheoremResult setting θ₀ arch A2 A1 A3 A4 := by
  obtain ⟨_, _, h_unpinched, h_env, h_cone, h_phase1⟩ :=
    ch1_phase0_cone_alignment_and_pinch setting θ₀ arch A2 A1 A3 A4
  obtain ⟨h_tube_pinch, h_noncirc, h_init_sub⟩ :=
    ch3_subspace_tube_holonomy_and_subEoS_compression setting θ₀ arch A2 A1 A3
  obtain ⟨hc4_ret, hc4_mc⟩ := ch5_cross_stage_retention_and_multiclass setting arch A1 A4
  obtain ⟨hc5_pool, hc5_snr⟩ := ch4_data_graph_poincare_and_double_suppression_snr setting arch A1 A4
  obtain ⟨hc5_stage, ⟨hc5_global, hc5_joint⟩, hc5_pyth⟩ :=
    ch5_trajectory_hitting_dilution_and_handoff setting θ₀ arch A2 A1 A3 A4
      (fun s => (hc4_ret s).2.2) hc5_pool.2.2
  exact
    { unpinchedAtInit := h_unpinched, subEoSEnvInvariance := h_env
      warmupConeAlignment := h_cone, phase1FisherAndPinch := h_phase1
      tubeHolonomyPinch := h_tube_pinch, noncircularSubEoSCompression := h_noncirc
      initSubEoSCompression := h_init_sub, crossStageRetention := hc4_ret
      multiclassSoftmaxAttenuation := hc4_mc, finitePoolBatchNorm := hc5_pool
      dataGraphPoincareSNR := hc5_snr, stageHittingAndRetention := hc5_stage
      globalHorizonAndSeedSurvival := hc5_global, jointSuccessEventGuarantee := hc5_joint
      pythagoreanTubeHandoff := hc5_pyth
      stableRankConfinement := ch2_stableRank_confinement_on_param_ball setting arch }

/-- Compatibility alias for `vanilla_coherent_fitting_four_assumptions`. -/
abbrev vanilla_coherent_fitting_strict_four_assumptions :=
  @vanilla_coherent_fitting_four_assumptions

/-- **Active-SubEoS Trajectory Corollary (`vanilla_coherent_fitting_with_active_subEoS`)**:
Under `hactive_in_subEoS`, `CoherentFittingTheoremResult` holds together with trajectory-wide
`InParamBall ∧ InSubEoSRegion` along every step `t ≤ A4.totalSteps + 2` of any corridor-staying
`prefixStochTraj`. -/
theorem vanilla_coherent_fitting_with_active_subEoS
    (setting : VanillaSetting) (θ₀ : VanillaParams setting.model) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hactive_in_subEoS : ∀ (s : Fin K) (θ : VanillaParams setting.model),
      arch.InStageActive s θ → A1.InSubEoSRegion s θ) :
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    CoherentFittingTheoremResult setting θ₀ arch A2 A1 A3 A4 ∧
    (∀ (s : Fin K) (ω : Fin (A4.totalSteps + 2) → Ω),
      (∀ (j : ℕ) (hj : j ≤ A4.totalSteps + 2),
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω j hj)) →
      ∀ (t : ℕ) (ht : t ≤ A4.totalSteps + 2),
        let θ_t := prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht
        arch.InParamBall θ_t ∧ A1.InSubEoSRegion s θ_t) := by
  have hres := vanilla_coherent_fitting_four_assumptions setting θ₀ arch A2 A1 A3 A4
  refine ⟨hres, fun s ω hcorr t ht => ?_⟩
  have hact_t := (hres.globalHorizonAndSeedSurvival.2.2.2.2.1 ω hcorr t ht s).1
  exact ⟨hact_t.1, hactive_in_subEoS s _ hact_t⟩

/-- **Unified Single-Trajectory Corollary (`vanilla_coherent_fitting_unified_stochastic_trajectory`)**:
Combines Phase 0 (`ch5_phase0_on_prefixStochTraj`), Phase 1–K (`CoherentFittingTheoremResult`),
and active `InActiveCorridor` (`InStageActive ∧ InSubEoSRegion ∧ 0 < s_pos_of`) along any
corridor-staying **single stochastic trajectory** `prefixStochTraj`. -/
theorem vanilla_coherent_fitting_unified_stochastic_trajectory
    (setting : VanillaSetting) (θ₀ : VanillaParams setting.model) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hK : 0 < K)
    (hactive_in_subEoS : ∀ (s : Fin K) (θ : VanillaParams setting.model),
      arch.InStageActive s θ → A1.InSubEoSRegion s θ) :
    let η : ℝ := setting.opt.η
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    let p : Ω → ℝ := Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize
    let u_phase0 : VanillaInputEuclid setting := ‖arch.b_coh‖⁻¹ • arch.b_coh
    CoherentFittingTheoremResult setting θ₀ arch A2 A1 A3 A4 ∧
    (∀ (ω : Fin (A4.totalSteps + 2) → Ω),
      (∀ (j : ℕ) (hj : j ≤ A4.totalSteps + 2),
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω j hj)) →
      ∀ (t : ℕ) (ht : t ≤ A4.totalSteps + 2),
        let θ_t := prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht
        ((t : ℝ) * (η * arch.G_env) ≤ A3.r_EoS - arch.r_loc θ₀ →
          arch.r_loc θ_t ≤ A3.r_EoS ∧ A3.S_loc θ_t ≤ 2 / η) ∧
        ((∀ s : Fin K, arch.stageMarginObs s θ_t < arch.γ₀) →
          ∀ j : Fin arch.k_copy,
            (∑ B : Ω, p B * arch.a_gain_loc j θ_t B) = poolAGainLoc setting arch.unitIdx arch.b_coh j θ_t ∧
            (∑ B : Ω, p B • arch.ξ_loc j θ_t B) = poolXiLoc setting arch.unitIdx arch.b_coh j θ_t ∧
            A4.a_min ≤ ∑ B : Ω, p B * arch.a_gain_loc j θ_t B ∧
            ‖∑ B : Ω, p B • arch.ξ_loc j θ_t B‖ ≤ A4.ξ_bar ∧
            (∑ B : Ω, p B • (arch.w_unit j (vanillaCESGDStep setting B θ_t) - arch.w_unit j θ_t)) =
              η • (-vanillaFirstLayerUnitPoolGrad setting (arch.unitIdx j) θ_t) ∧
            η * A4.a_min * ‖arch.b_coh‖ ≤
              ∑ B : Ω, p B * inner ℝ (arch.w_unit j (vanillaCESGDStep setting B θ_t) - arch.w_unit j θ_t) u_phase0 ∧
            A4.ξ_bar < A3.γ_target * A4.a_min * ‖arch.b_coh‖) ∧
        (∀ s : Fin K, InActiveCorridor setting arch A1 s θ_t)) := by
  have hres := vanilla_coherent_fitting_four_assumptions setting θ₀ arch A2 A1 A3 A4
  obtain ⟨h_eos, h_drift⟩ := ch5_phase0_on_prefixStochTraj setting θ₀ arch A2 A1 A3 A4 hK
  refine ⟨hres, fun ω hcorr t ht => ?_⟩
  refine ⟨h_eos ω t ht (fun j hj => hcorr j (le_trans hj.le ht)), h_drift _ (hcorr t ht), ?_⟩
  exact prefixStochTraj_inActiveCorridor setting θ₀ arch A2 A1 A3 A4 hactive_in_subEoS
    (A4.totalSteps + 2) ω hcorr t ht

/-- **Width-Independent Tube Population Generalization Corollary
(`vanilla_coherent_fitting_population_generalization`)**:
Connects `(InParamBall ∧ InStageTube)` confinement on corridor-staying trajectories directly to
`tube_effective_dim_population_margin_generalization`. -/
theorem vanilla_coherent_fitting_population_generalization
    (setting : VanillaSetting) (θ₀ : VanillaParams setting.model) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) {p_s : ℕ} (hp : 1 ≤ p_s)
    (b : OrthonormalBasis (Fin p_s) ℝ (arch.U s.castSucc))
    {ε_net L_risk ε_conc : ℝ} (hε : 0 < ε_net) (hL_risk : 0 ≤ L_risk)
    (R_pop R_emp : VanillaParams setting.model → ℝ)
    (hpop_lip : ∀ θ₁ θ₂ : VanillaParams setting.model, ∀ Δ : ℝ,
      (∀ (x : Fin (setting.model.widths 0) → ℝ),
        ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Fin (setting.model.widths 0)))‖ ≤ setting.R_x →
        ∀ c : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))),
          |vanillaLogits setting.model θ₁ x c - vanillaLogits setting.model θ₂ x c| ≤ Δ) →
      |R_pop θ₁ - R_pop θ₂| ≤ L_risk * Δ)
    (hemp_lip : ∀ θ₁ θ₂ : VanillaParams setting.model, ∀ Δ : ℝ,
      (∀ (x : Fin (setting.model.widths 0) → ℝ),
        ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Fin (setting.model.widths 0)))‖ ≤ setting.R_x →
        ∀ c : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))),
          |vanillaLogits setting.model θ₁ x c - vanillaLogits setting.model θ₂ x c| ≤ Δ) →
      |R_emp θ₁ - R_emp θ₂| ≤ L_risk * Δ)
    (hnet_conc : ∀ g ∈ Paper.Math.Bootstrap.explicitEuclideanGridNet p_s arch.R_par ε_net,
      |R_pop (tubeNetParam b g) - R_emp (tubeNetParam b g)| ≤ ε_conc) :
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    let L_lip : ℝ := vanillaLogitLipBound setting.model (arch.R_par + ε_net) setting.R_x
    ((Paper.Math.Bootstrap.explicitEuclideanGridNet p_s arch.R_par ε_net).card : ℝ) ≤
      (2 * Real.sqrt (p_s : ℝ) * arch.R_par / ε_net + 1) ^ p_s ∧
    ∀ (ω : Fin (A4.totalSteps + 2) → Ω),
      (∀ (j : ℕ) (hj : j ≤ A4.totalSteps + 2),
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω j hj)) →
      ∀ (t : ℕ) (ht : t ≤ A4.totalSteps + 2),
        let θ_t := prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht
        R_pop θ_t ≤ R_emp θ_t + ε_conc + 2 * L_risk * L_lip * (arch.δ_tube s.castSucc + ε_net) := by
  intro Ω L_lip
  have hres := vanilla_coherent_fitting_four_assumptions setting θ₀ arch A2 A1 A3 A4
  obtain ⟨hcard, hgen⟩ := tube_effective_dim_population_margin_generalization
    setting.model (arch.U s.castSucc) hp b (R_x := setting.R_x)
    arch.hR_par_pos (arch.hδ_tube_nn s.castSucc) hε hL_risk R_pop R_emp hpop_lip hemp_lip hnet_conc
  refine ⟨hcard, fun ω hcorr t ht => ?_⟩
  have hact := (hres.globalHorizonAndSeedSurvival.2.2.2.2.1 ω hcorr t ht s).1
  exact hgen _ hact.1 hact.2.1

end
end
end
end Paper.CoherentFitting
