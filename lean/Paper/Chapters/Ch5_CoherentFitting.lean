module

public import Paper.Chapters.Ch1_KroneckerAndAlignment
public import Paper.Chapters.Ch2_SingularValley
public import Paper.Chapters.Ch3_HolonomyCommutator
public import Paper.Chapters.Ch4_DataPoincare
public import Paper.Chapters.Ch5.CrossStageRetention
public import Paper.Chapters.Ch5.TrajectoryUnion
public import Paper.Chapters.Ch5.Phase0StochBridge
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch5_CoherentFitting — Layer 3: End-to-End 4-Assumption Coherent Fitting Theorem

Exports:
- `vanillaTrajAndActivationLaws`: Layer-0 `(C1)` trajectory/slice identities and elementary
  `tanh`/`relu` activation laws (standing-assumption-free);
- `CoherentFittingTheoremResult`: structured `Prop` packaging all 16 theorem outputs of the
  end-to-end Coherent Fitting theorem;
- `vanilla_coherent_fitting_strict_four_assumptions`: flagship master theorem assembled directly
  from `Ch1`–`Ch4` and `Paper.Chapters.Ch5.{CrossStageRetention, TrajectoryUnion}`.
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
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model) :
    let η : ℝ := setting.opt.η
    let C_out : ℕ := setting.model.widths (Fin.last (setting.model.depth + 1))
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    ((vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ 0) = vanillaParamsToEuclid θ₀ ∧
      ∀ t : ℕ,
        vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ (t + 1)) =
          sgdStep (vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches t)) η
            (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ t))) ∧
      (∀ (N k : ℕ) (hk : k ≤ N),
        prefixStochTraj (vanillaStochStep setting) θ₀
          (fun j : Fin N => setting.opt.batches j.val) k hk =
          vanillaCESGDTraj setting θ₀ k) ∧
      (∀ {N : ℕ} (θ_start : VanillaParams setting.model) (ω : Fin N → Ω)
        (k : ℕ) (hk : k + 1 ≤ N),
        vanillaParamsToEuclid
          (prefixStochTraj (vanillaStochStep setting) θ_start ω (k + 1) hk) =
        sgdStep (vanillaEuclidMiniBatchCEGrad setting (ω ⟨k, Nat.lt_of_succ_le hk⟩)) η
          (vanillaParamsToEuclid
            (prefixStochTraj (vanillaStochStep setting) θ_start ω k
              (Nat.le_of_succ_le hk)))) ∧
      (∀ (z : Fin C_out → ℝ) (y c : Fin C_out), |vanillaCELogitGrad z y c| ≤ 1) ∧
      (∀ (j : Fin (setting.model.widths 1)) (B : Ω) (θ : VanillaParams setting.model),
        vanillaFirstLayerUnitWeight setting j (vanillaCESGDStep setting B θ) =
          vanillaFirstLayerUnitWeight setting j θ -
            η • vanillaFirstLayerUnitGrad setting j B θ) ∧
      (∀ (j₁ j₂ : Fin (setting.model.widths 1)) (B : Ω) (θ : VanillaParams setting.model),
        vanillaFirstLayerPairHalfDiff setting j₁ j₂ (vanillaCESGDStep setting B θ) =
          vanillaFirstLayerPairHalfDiff setting j₁ j₂ θ -
            η •
              ((1 / 2 : ℝ) •
                (vanillaFirstLayerUnitGrad setting j₁ B θ -
                  vanillaFirstLayerUnitGrad setting j₂ B θ))) ∧
      (∀ (U : Submodule ℝ (VanillaParamSpace setting.model))
        (j₁ j₂ : Fin (setting.model.widths 1)),
        j₁ ≠ j₂ →
        (∀ v ∈ U, ∀ c : Fin (setting.model.widths 0),
          (euclidToVanillaParams v 0).W j₁ c = (euclidToVanillaParams v 0).W j₂ c) →
        ∀ θ : VanillaParams setting.model,
          2 * ‖vanillaFirstLayerPairHalfDiff setting j₁ j₂ θ‖ ^ 2 ≤
            ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid θ)‖ ^ 2)) ∧
    ((∀ z : ℝ, HasDerivAt VanillaActivation.tanh.eval (VanillaActivation.tanh.deriv z) z ∧
        |VanillaActivation.tanh.eval z| ≤ |z| ∧
        |VanillaActivation.tanh.deriv z - 1| ≤ z ^ 2) ∧
      (∀ {α : ℝ}, 0 ≤ α → ∀ z : ℝ,
        VanillaActivation.relu.eval (α * z) = α * VanillaActivation.relu.eval z)) := by
  refine ⟨⟨vanillaCESGDTraj_euclid_eq_sgdStep setting θ₀,
    (vanilla_prefixStochTraj_bridge setting θ₀).1,
    (vanilla_prefixStochTraj_bridge setting θ₀).2,
    fun z y c => vanillaCELogitGrad_abs_le_one z y c,
    fun j B θ => vanillaFirstLayerUnitWeight_step_eq setting j B θ,
    fun j₁ j₂ B θ => vanillaFirstLayerPairHalfDiff_step_eq setting j₁ j₂ B θ,
    fun U j₁ j₂ _ hU_sym θ =>
      vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl setting U j₁ j₂ hU_sym θ⟩, ?_⟩
  obtain ⟨_, _, habs_t, hder_t⟩ := Paper.Ch1.real_tanh_small_init_bounds
  refine ⟨fun z => ⟨vanillaActivation_deriv_spec.1 z, ?_, ?_⟩,
    fun hα z => Paper.Ch1.relu_pos_homog hα z⟩
  · simpa [VanillaActivation.eval] using habs_t z
  · have hd := hder_t z
    dsimp [VanillaActivation.deriv]
    rw [hd.1]
    exact hd.2

/-! ## Flagship 4-Assumption Coherent Fitting Result & Master Theorem -/

/-- Structured `Prop` bundling all 16 Coherent Fitting theorem outputs (`(C2)`–`(C5)`) derived
under `(arch, A2, A1, A3, A4)`. -/
structure CoherentFittingTheoremResult
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) : Prop where
  unpinchedAtInit :
    A3.M_unpinched <
      Paper.Ch1.pinchRadius arch.k_copy setting.opt.η A3.lam_w0
        (4 * (arch.δ_tube 0) ^ 2) A3.E0_init
  subEoSEnvInvariance :
    ∀ t : ℕ, (t : ℝ) * (setting.opt.η * arch.G_env) ≤ A3.r_EoS - arch.r_loc θ₀ →
      ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
        (t : ℝ) * (setting.opt.η * A4.G_ball) ≤ arch.R_horizon →
      arch.r_loc (vanillaCESGDTraj setting θ₀ t) ≤ A3.r_EoS ∧
      A3.S_loc (vanillaCESGDTraj setting θ₀ t) ≤ 2 / setting.opt.η
  warmupConeAlignment :
    let η : ℝ := setting.opt.η
    let u_phase0 : VanillaInputEuclid setting := ‖arch.b_coh‖⁻¹ • arch.b_coh
    let T_warm : ℕ :=
      Paper.Ch1.warmupHorizon (arch.r_loc θ₀) A3.r_act η
        A4.a_min ‖arch.b_coh‖ A4.ξ_bar A3.γ_target
    0 < T_warm ∧
    ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
      (T_warm : ℝ) * (η * A4.G_ball) ≤ arch.R_horizon ∧
    ∀ t : ℕ, T_warm ≤ t →
      ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ +
        (t : ℝ) * (η * A4.G_ball) ≤ arch.R_horizon →
      let θ_t := vanillaCESGDTraj setting θ₀ t
      (∀ j : Fin arch.k_copy,
        A3.r_act ≤ inner ℝ (arch.w_unit j θ_t) u_phase0 ∧
        A3.r_act ≤ ‖arch.w_unit j θ_t‖ ∧
        1 - (inner ℝ (arch.w_unit j θ_t) u_phase0 / ‖arch.w_unit j θ_t‖) ^ 2 ≤
          A3.γ_target ^ 2) ∧
      (∀ j l : Fin arch.k_copy,
        1 - 2 * A3.γ_target ^ 2 ≤
          inner ℝ (arch.w_unit j θ_t) (arch.w_unit l θ_t) /
            (‖arch.w_unit j θ_t‖ * ‖arch.w_unit l θ_t‖))
  phase1FisherAndPinch :
    let η : ℝ := setting.opt.η
    ∀ (s : Fin K) (r : Fin arch.p_blk) (θ_act : VanillaParams setting.model),
      A1.InSubEoSRegion s θ_act →
      |arch.stageMarginObs s θ_act| ≤ A3.γ_warm →
      let g₁ := vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s)
      let g₂ := vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s)
      let θ_E := vanillaParamsToEuclid θ_act
      let U_s := arch.U s.castSucc
      let C_max_act : ℝ :=
        48 * (arch.δ_tube s.castSucc) ^ 2 + η ^ 4 * (1 / (arch.k_copy : ℝ)) ^ 3 * A2.E_min s
      ‖sgdStep g₂ η (sgdStep g₁ η θ_E) -
        (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ_E)) :
          VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
      ‖sgdStep g₁ η (sgdStep g₂ η θ_E) -
        (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ_E)) :
          VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
      0 < Real.exp (-A3.γ_warm) / (1 + Real.exp (-A3.γ_warm)) ^ 2 ∧
      Real.exp (-A3.γ_warm) / (1 + Real.exp (-A3.γ_warm)) ^ 2 ≤
        Paper.Math.Splitting.Multistage.ceFisherWeight (arch.stageMarginObs s θ_act) ∧
      ∑ j : Fin arch.k_copy, (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ)) ^ 2 =
        Paper.Ch1.cancellationTension (arch.a_of s θ_act r) - 1 / (arch.k_copy : ℝ) ∧
      ∑ j : Fin arch.k_copy, (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ)) ^ 2 ≤
        Paper.Ch1.dynamicPinchRadius arch.k_copy η A1.C_ov
          (A1.lam_w s) C_max_act (A2.E_min s)
  tubeHolonomyPinch :
    let η : ℝ := setting.opt.η
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    ∀ (s : Fin K) (θ : VanillaParams setting.model) (B₁ B₂ : Ω),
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
        4 * (arch.δ_tube s.castSucc) ^ 2 ∧
      (∀ r : Fin arch.p_blk,
        (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
          16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
          16 * (arch.k_copy : ℝ) ^ 2 * (arch.δ_tube s.castSucc) ^ 2 /
            (η ^ 4 * A2.E_min s)) ∧
      (arch.δ_tube s.castSucc = 0 →
        ∀ r : Fin arch.p_blk,
          Paper.Ch1.cancellationTension (arch.a_of s θ r) = 1 / (arch.k_copy : ℝ))
  noncircularSubEoSCompression :
    let η : ℝ := setting.opt.η
    ∀ (s : Fin K) (θ : VanillaParams setting.model),
      A1.InSubEoSRegion s θ →
      ∀ r : Fin arch.p_blk,
        (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
          16 * (A1.L_seg s * A1.D_max s) ^ 2 / (η ^ 2 * A2.E₀ s r) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
          16 * (arch.k_copy : ℝ) ^ 2 * (A1.L_seg s * A1.D_max s) ^ 2 / (η ^ 2 * A2.E₀ s r) ∧
        1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) < 1 ∧
        1 < 2 / (η * A1.lam_w s)
  initSubEoSCompression :
    let η : ℝ := setting.opt.η
    ∀ (s : Fin K) (r : Fin arch.p_blk),
      1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ₀ r) ∧
      Paper.Ch1.cancellationTension (arch.a_of s θ₀ r) < 1 ∧
      1 < 2 / (η * A1.lam_w s)
  crossStageRetention :
    let η : ℝ := setting.opt.η
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    ∀ s : Fin K,
      0 ≤ A4.concreteKappaRet s ∧
      0 < A4.M_buf s - η * A4.concreteKappaRet s ∧
      (∀ (θ : VanillaParams setting.model) (B : Ω),
        arch.InStageActive s θ →
        arch.InStageTube s (vanillaCESGDStep setting B θ) →
        arch.stageMarginObs s θ +
          η * (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (arch.stageMarginObs s θ)) -
            A4.concreteKappaRet s) ≤
          arch.stageMarginObs s (vanillaCESGDStep setting B θ)) ∧
      (∀ (θ_seq : ℕ → VanillaParams setting.model) (B_seq : ℕ → Ω) (t_hit R_post : ℕ),
        (∀ t : ℕ, t_hit ≤ t → t < t_hit + R_post →
          θ_seq (t + 1) = vanillaCESGDStep setting (B_seq t) (θ_seq t)) →
        (∀ t : ℕ, t_hit ≤ t → t ≤ t_hit + R_post → arch.InStageActive s (θ_seq t)) →
        arch.γ₀ ≤ arch.stageMarginObs s (θ_seq t_hit) →
        ∀ r : ℕ, r ≤ R_post →
          A4.M_buf s - η * A4.concreteKappaRet s ≤
            arch.stageMarginObs s (θ_seq (t_hit + r)) ∧
          1 - Paper.Math.Splitting.Multistage.ceProb (arch.stageMarginObs s (θ_seq (t_hit + r))) ≤
            Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s)) ∧
          Paper.Math.Splitting.Multistage.ceFisherWeight (arch.stageMarginObs s (θ_seq (t_hit + r))) ≤
            Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s)) ∧
          (2 / A1.η_cat) * Real.exp (A4.M_buf s - η * A4.concreteKappaRet s) <
            2 / (η *
              Paper.Math.Splitting.Multistage.ceFisherWeight (arch.stageMarginObs s (θ_seq (t_hit + r)))))
  multiclassSoftmaxAttenuation :
    let n_pool : ℕ := setting.data.n_samples
    let C_out : ℕ := setting.model.widths (Fin.last (setting.model.depth + 1))
    ∀ (θ : VanillaParams setting.model) (idx : Fin n_pool) (S : Finset (Fin C_out)),
      let y := setting.data.Y idx
      let z := vanillaLogits setting.model θ (setting.data.X idx)
      let p := vanillaSoftmax z
      y ∈ S →
      (∀ c : Fin C_out, c ∉ S → arch.γ₀ ≤ z y - z c) →
      (1 - (∑ s_c ∈ S, p s_c) ≤ (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-arch.γ₀)) ∧
      (∀ (v : Fin C_out → ℝ) (Δ_v : ℝ),
        0 ≤ Δ_v →
        (∀ s_c ∈ S, v s_c = v y) →
        (∀ c : Fin C_out, c ∉ S → |v c - v y| ≤ Δ_v) →
        ∑ c : Fin C_out, p c * (v c) ^ 2 - (∑ c : Fin C_out, p c * v c) ^ 2 ≤
          (((Finset.univ \ S).card : ℕ) : ℝ) * Real.exp (-arch.γ₀) * Δ_v ^ 2) ∧
      (∀ (y' : Fin C_out), y' ∈ S → y' ≠ y → z y' = z y →
        let u_fine : Fin C_out → ℝ := fun c => if c = y then 1 else if c = y' then -1 else 0
        ((1 - p y) - (0 - p y') = 1) ∧
        (∑ c : Fin C_out, p c * (u_fine c) ^ 2 -
          (∑ c : Fin C_out, p c * u_fine c) ^ 2 = 2 * p y))
  finitePoolBatchNorm :
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    2 ≤ n_pool ∧ 1 ≤ m_b ∧
      ∑ ω : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b ω = 1
  dataGraphPoincareSNR :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    ∀ (s : Fin K) (θ : VanillaParams setting.model),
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
            A4.localMarginIncrement s θ B
  stageHittingAndRetention :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    ∀ (s : Fin K) (ω_pre : Fin (A4.cumSteps s.val) → Ω),
      let θ_start :=
        prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre (A4.cumSteps s.val) le_rfl
      let N_s := A4.N_stage s
      let P_N := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) N_s
      let totalCard : ℝ := (((n_pool ^ m_b) ^ N_s : ℕ) : ℝ)
      let noHitEvent : Finset (Fin N_s → Ω) :=
        Finset.univ.filter (fun ω : Fin N_s → Ω =>
          ∀ (k : ℕ) (hk : k ≤ N_s),
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk) < arch.γ₀)
      let goodEvent : Finset (Fin N_s → Ω) := Finset.univ \ noHitEvent
      ∑ ω : Fin N_s → Ω, P_N ω = 1 ∧
      A4.stageEntryFloor s ≤ arch.stageMarginObs s θ_start ∧
      0 < (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
      (1 - η * A4.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤
        A3.s_pos_of s θ_start ∧
      (noHitEvent.card : ℝ) / totalCard = ∑ ω ∈ noHitEvent, P_N ω ∧
      (noHitEvent.card : ℝ) / totalCard ≤
        Real.exp (-((N_s : ℝ) * (η * (A4.β_s s / 4)) ^ 2 /
          (2 * (A4.stepSubGaussianRadius s) ^ 2))) ∧
      (noHitEvent.card : ℝ) / totalCard ≤ A4.δ_stage ∧
      1 - A4.δ_stage ≤ (goodEvent.card : ℝ) / totalCard ∧
      (∀ ω ∈ goodEvent,
        (∃ (k_hit : ℕ) (hk : k_hit ≤ N_s),
          arch.γ₀ ≤
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ_start ω k_hit hk)) ∧
        A4.M_buf s - η * A4.concreteKappaRet s ≤
          arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ_start ω N_s le_rfl) ∧
        1 - Paper.Math.Splitting.Multistage.ceProb
            (arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ_start ω N_s le_rfl)) ≤
          Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s)))
  globalHorizonAndSeedSurvival :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    let T_mem : ℕ :=
      Nat.ceil ((arch.γ_mem - arch.m_noisy_of θ₀) / (η * A4.β_noisy))
    A4.cumSteps 0 = 0 ∧
    (∀ s : Fin K, A4.cumSteps s.val < A4.cumSteps (s.val + 1)) ∧
    0 < T_mem ∧
    A4.totalSteps < T_mem ∧
    (∀ (ω_ext : Fin (A4.totalSteps + 2) → Ω) (t : ℕ) (ht : t ≤ A4.totalSteps + 2) (s : Fin K),
      arch.InStageActive s (prefixStochTraj (vanillaStochStep setting) θ₀ ω_ext t ht)) ∧
    (∀ (ω : Fin A4.totalSteps → Ω) (s : Fin K) (t : ℕ) (ht : t ≤ A4.totalSteps),
      0 < (1 - η * A4.L_trans s) ^ t * A3.δ_init s ∧
      (1 - η * A4.L_trans s) ^ t * A3.δ_init s ≤
        A3.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
  jointSuccessEventGuarantee :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) A4.totalSteps
    let noisyFailEvent : Finset (Fin A4.totalSteps → Ω) :=
      Finset.univ.filter (fun ω : Fin A4.totalSteps → Ω =>
        ∃ (t : ℕ) (ht : t ≤ A4.totalSteps),
          arch.γ_mem ≤
            arch.m_noisy_of
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
    let jointGoodEvent : Finset (Fin A4.totalSteps → Ω) :=
      Finset.univ.filter (fun ω : Fin A4.totalSteps → Ω =>
        (∀ s : Fin K,
          (∃ (t_hit : ℕ) (ht : t_hit ≤ A4.totalSteps),
            A4.cumSteps s.val ≤ t_hit ∧
            t_hit ≤ A4.cumSteps (s.val + 1) ∧
            arch.γ₀ ≤
              arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
          (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ A4.totalSteps),
            A4.M_buf s - η * A4.concreteKappaRet s ≤
              arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) ∧
        (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
          arch.m_noisy_of
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem) ∧
        (∀ (t : ℕ) (ht : t ≤ A4.totalSteps) (s : Fin K),
          arch.InStageActive s
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)))
    ∑ ω : Fin A4.totalSteps → Ω, P_tot ω = 1 ∧
    ∑ ω ∈ noisyFailEvent, P_tot ω ≤ A4.δ_noisy ∧
    (1 - ((K : ℝ) * A4.δ_stage + A4.δ_noisy) ≤ ∑ ω ∈ jointGoodEvent, P_tot ω) ∧
    (∀ ω ∈ jointGoodEvent, ∀ (s : Fin K) (t : ℕ),
      A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ A4.totalSteps),
      1 - Paper.Math.Splitting.Multistage.ceProb
          (arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) ≤
        Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s)) ∧
      Paper.Math.Splitting.Multistage.ceFisherWeight
          (arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) ≤
        Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s)) ∧
      (2 / A1.η_cat) * Real.exp (A4.M_buf s - η * A4.concreteKappaRet s) <
        2 / (η *
          Paper.Math.Splitting.Multistage.ceFisherWeight
            (arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))))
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
    ∀ (m : Fin (K + 1)) (θ : VanillaParams setting.model) {σ_par : ℝ},
      arch.InHorizonBall θ →
      0 < σ_par →
      σ_par ≤
        ‖Paper.Ch5.colLinMap
          (fun j =>
            ((arch.U m).starProjection (arch.v_M_of θ j) :
              VanillaParamSpace setting.model))‖ →
      Paper.Ch5.stableRank (arch.v_M_of θ) ≤
        (Module.finrank ℝ (arch.U m) : ℝ) +
          (C_out : ℝ) * A4.L_M ^ 2 *
            ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ ^ 2 /
            σ_par ^ 2

/-- **Master Theorem (`vanilla_coherent_fitting_strict_four_assumptions`)**:
End-to-end Coherent Fitting theorem on canonical `VanillaSetting` and
`θ₀ : VanillaParams setting.model` (`0` `sorry`, standard axioms only), returning
`CoherentFittingTheoremResult` assembled directly from `Ch1`–`Ch4` and Chapter 5 cross-stage /
Azuma–Hoeffding / handoff results. -/
theorem vanilla_coherent_fitting_strict_four_assumptions
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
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
      hc4_ret hc5_pool.2.2 (fun s θ hact hlt => (hc5_snr s θ hact hlt).2.2.2)
  have hc5_sr := ch2_stableRank_confinement_on_horizon_ball setting arch A4
  exact
    { unpinchedAtInit := h_unpinched
      subEoSEnvInvariance := h_env
      warmupConeAlignment := h_cone
      phase1FisherAndPinch := h_phase1
      tubeHolonomyPinch := h_tube_pinch
      noncircularSubEoSCompression := h_noncirc
      initSubEoSCompression := h_init_sub
      crossStageRetention := hc4_ret
      multiclassSoftmaxAttenuation := hc4_mc
      finitePoolBatchNorm := hc5_pool
      dataGraphPoincareSNR := hc5_snr
      stageHittingAndRetention := hc5_stage
      globalHorizonAndSeedSurvival := hc5_global
      jointSuccessEventGuarantee := hc5_joint
      pythagoreanTubeHandoff := hc5_pyth
      stableRankConfinement := hc5_sr }

/-- **Active-SubEoS Trajectory Corollary (`vanilla_coherent_fitting_with_active_subEoS`)**:
Under the single mild bridge `hactive_in_subEoS` linking `arch.InStageActive s θ` to
`A1.InSubEoSRegion s θ`, `CoherentFittingTheoremResult` implies that `(C3)` subspace-tube
holonomy pinch and non-circular Sub-EoS tension compression
(`1 / k_copy ≤ τ_k(a) < 1 < 2 / (η * lam_w)`) hold along **every** step `t ≤ A4.totalSteps + 2`
of **every** stochastic trajectory `prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht`. -/
theorem vanilla_coherent_fitting_with_active_subEoS
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hactive_in_subEoS :
      ∀ (s : Fin K) (θ : VanillaParams setting.model),
        arch.InStageActive s θ → A1.InSubEoSRegion s θ) :
    CoherentFittingTheoremResult setting θ₀ arch A2 A1 A3 A4 ∧
    (let η : ℝ := setting.opt.η
     let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
     ∀ (s : Fin K) (ω : Fin (A4.totalSteps + 2) → Ω) (t : ℕ) (ht : t ≤ A4.totalSteps + 2),
       let θ_t := prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht
       A1.InSubEoSRegion s θ_t ∧
       (∀ r : Fin arch.p_blk,
         (Paper.Ch1.cancellationTension (arch.a_of s θ_t r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
           16 * (A1.L_seg s * A1.D_max s) ^ 2 / (η ^ 2 * A2.E₀ s r) ∧
         Paper.Ch1.cancellationTension (arch.a_of s θ_t r) - 1 / (arch.k_copy : ℝ) ≤
           16 * (arch.k_copy : ℝ) ^ 2 * (A1.L_seg s * A1.D_max s) ^ 2 / (η ^ 2 * A2.E₀ s r) ∧
         1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ_t r) ∧
         Paper.Ch1.cancellationTension (arch.a_of s θ_t r) < 1 ∧
         1 < 2 / (η * A1.lam_w s)) ∧
       (∀ (B₁ B₂ : Ω),
         A2.ActiveHolonomyPair s B₁ B₂ →
         let g₁ := vanillaEuclidMiniBatchCEGrad setting B₁
         let g₂ := vanillaEuclidMiniBatchCEGrad setting B₂
         let θ_E := vanillaParamsToEuclid θ_t
         let U_s := arch.U s.castSucc
         ‖sgdStep g₂ η (sgdStep g₁ η θ_E) -
           (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ_E)) :
             VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
         ‖sgdStep g₁ η (sgdStep g₂ η θ_E) -
           (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ_E)) :
             VanillaParamSpace setting.model)‖ ≤ arch.δ_tube s.castSucc →
         ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 ≤
           4 * (arch.δ_tube s.castSucc) ^ 2 ∧
         (∀ r : Fin arch.p_blk,
           (Paper.Ch1.cancellationTension (arch.a_of s θ_t r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
             16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s) ∧
           Paper.Ch1.cancellationTension (arch.a_of s θ_t r) - 1 / (arch.k_copy : ℝ) ≤
             16 * (arch.k_copy : ℝ) ^ 2 * (arch.δ_tube s.castSucc) ^ 2 /
               (η ^ 4 * A2.E_min s)) ∧
         (arch.δ_tube s.castSucc = 0 →
           ∀ r : Fin arch.p_blk,
             Paper.Ch1.cancellationTension (arch.a_of s θ_t r) = 1 / (arch.k_copy : ℝ)))) := by
  have hres := vanilla_coherent_fitting_strict_four_assumptions setting θ₀ arch A2 A1 A3 A4
  refine ⟨hres, ?_⟩
  intro η Ω s ω t ht θ_t
  have hact_t : arch.InStageActive s θ_t :=
    hres.globalHorizonAndSeedSurvival.2.2.2.2.1 ω t ht s
  have hsub_t : A1.InSubEoSRegion s θ_t := hactive_in_subEoS s θ_t hact_t
  refine ⟨hsub_t, hres.noncircularSubEoSCompression s θ_t hsub_t, ?_⟩
  intro B₁ B₂ hact g₁ g₂ θ_E U_s h12 h21
  exact hres.tubeHolonomyPinch s θ_t B₁ B₂ hsub_t hact h12 h21

/-- **Unified Single-Trajectory Corollary (`vanilla_coherent_fitting_unified_stochastic_trajectory`)**:
Combines Phase 0 (`ch5_phase0_on_prefixStochTraj`: Sub-EoS envelope invariance and cone alignment
for every `T_warm ≤ t ≤ A4.totalSteps + 2`), Phase 1–K (`CoherentFittingTheoremResult`: stage
hitting, retention, noisy non-memorization, and joint union bound), and active Sub-EoS holonomy
pinch (`vanilla_coherent_fitting_with_active_subEoS`) on the **single stochastic trajectory**
`prefixStochTraj (vanillaStochStep setting) θ₀ ω` for **every** realization `ω`. -/
theorem vanilla_coherent_fitting_unified_stochastic_trajectory
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (hactive_in_subEoS :
      ∀ (s : Fin K) (θ : VanillaParams setting.model),
        arch.InStageActive s θ → A1.InSubEoSRegion s θ) :
    let η : ℝ := setting.opt.η
    let Ω : Type := Fin setting.opt.batchSize → Fin setting.data.n_samples
    let u_phase0 : VanillaInputEuclid setting := ‖arch.b_coh‖⁻¹ • arch.b_coh
    let T_warm : ℕ :=
      Paper.Ch1.warmupHorizon (arch.r_loc θ₀) A3.r_act η
        A4.a_min ‖arch.b_coh‖ A4.ξ_bar A3.γ_target
    CoherentFittingTheoremResult setting θ₀ arch A2 A1 A3 A4 ∧
    (∀ (ω : Fin (A4.totalSteps + 2) → Ω) (t : ℕ) (ht : t ≤ A4.totalSteps + 2),
      let θ_t := prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht
      ((t : ℝ) * (η * arch.G_env) ≤ A3.r_EoS - arch.r_loc θ₀ →
        arch.r_loc θ_t ≤ A3.r_EoS ∧ A3.S_loc θ_t ≤ 2 / η) ∧
      (T_warm ≤ t →
        (∀ j : Fin arch.k_copy,
          A3.r_act ≤ inner ℝ (arch.w_unit j θ_t) u_phase0 ∧
          A3.r_act ≤ ‖arch.w_unit j θ_t‖ ∧
          1 - (inner ℝ (arch.w_unit j θ_t) u_phase0 / ‖arch.w_unit j θ_t‖) ^ 2 ≤
            A3.γ_target ^ 2) ∧
        (∀ j l : Fin arch.k_copy,
          1 - 2 * A3.γ_target ^ 2 ≤
            inner ℝ (arch.w_unit j θ_t) (arch.w_unit l θ_t) /
              (‖arch.w_unit j θ_t‖ * ‖arch.w_unit l θ_t‖))) ∧
      (∀ s : Fin K, A1.InSubEoSRegion s θ_t)) := by
  obtain ⟨hres, hsub_all⟩ :=
    vanilla_coherent_fitting_with_active_subEoS setting θ₀ arch A2 A1 A3 A4 hactive_in_subEoS
  have hphase0 := ch5_phase0_on_prefixStochTraj setting θ₀ arch A2 A1 A3 A4
  refine ⟨hres, fun ω t ht => ?_⟩
  exact ⟨(hphase0 ω t ht).1, (hphase0 ω t ht).2, fun s => (hsub_all s ω t ht).1⟩

end

end
end
end Paper.CoherentFitting
