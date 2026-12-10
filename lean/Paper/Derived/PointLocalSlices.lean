module

public import Paper.Assumptions
public import Paper.Math.Ratchet.PythagorasAndBootstrap
public import Paper.Math.Ratchet.SnrAndMultiBlockTension
public import Paper.Math.Ratchet.MartingaleConcentration
public import Paper.Math.Ratchet.MasterRatchet
import Mathlib.Tactic

/-!
# Paper.Derived.PointLocalSlices — Layer 2a.1: Core Point-Local & 1-Step Slice Bounds

Shared point-local lemmas derived strictly from `Paper.Assumptions` and Layer 0 (`Paper.Math.*`,
`Paper.Vanilla.*`).
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 2: Point-Local Helper Lemmas (Zero Trajectory Recurrence Assumptions) -/

/-- Exact agreement between `prefixStochTraj (vanillaStochStep setting)` on the realized batch
schedule `setting.opt.batches` and `vanillaCESGDTraj setting θ₀`, plus Euclidean `sgdStep` update
law along any stochastic sample path `ω`. -/
lemma vanilla_prefixStochTraj_bridge
    (setting : VanillaSetting) (θ₀ : VanillaParams setting.model) :
    (∀ (N k : ℕ) (hk : k ≤ N),
      prefixStochTraj (vanillaStochStep setting) θ₀
        (fun j : Fin N => setting.opt.batches j.val) k hk =
        vanillaCESGDTraj setting θ₀ k) ∧
    (∀ {N : ℕ} (θ_start : VanillaParams setting.model)
      (ω : Fin N → (Fin setting.opt.batchSize → Fin setting.data.n_samples))
      (k : ℕ) (hk : k + 1 ≤ N),
      vanillaParamsToEuclid
        (prefixStochTraj (vanillaStochStep setting) θ_start ω (k + 1) hk) =
      sgdStep (vanillaEuclidMiniBatchCEGrad setting (ω ⟨k, Nat.lt_of_succ_le hk⟩))
        setting.opt.η
        (vanillaParamsToEuclid
          (prefixStochTraj (vanillaStochStep setting) θ_start ω k (Nat.le_of_succ_le hk)))) := by
  refine ⟨?_, ?_⟩
  · intro N k
    induction k with
    | zero =>
      intro _
      rfl
    | succ k ih =>
      intro hk
      dsimp [prefixStochTraj, vanillaStochStep, vanillaCESGDTraj]
      rw [ih (Nat.le_of_succ_le hk)]
  · intro N θ_start ω k hk
    dsimp [prefixStochTraj, vanillaStochStep]
    ext ⟨i, s⟩
    cases s with
    | inl rc => rfl
    | inr r => rfl

/-- Point-local 1-step cross-stage coarse interference bound for `VanillaActivation` (`.relu` and
`.tanh`), deriving the `concreteCrossStageKappaRet` Lipschitz step bound at a single `(Δw, g_Δw)`. -/
lemma point_local_symmetric_split_step_bound
    {W V : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    {n_pool : ℕ} (hn_pool : 1 ≤ n_pool)
    (act : VanillaActivation)
    (w_bar : W) (X : Fin n_pool → W)
    (u_coarse v₀ Δv : V) (horth : inner ℝ u_coarse Δv = 0)
    (Δw g_Δw : W)
    {η r_split G_Δ R_x : ℝ}
    (hη : 0 ≤ η) (hr_split : 0 ≤ r_split) (hG_Δ : 0 ≤ G_Δ) (hR_x : 0 ≤ R_x)
    (hX : ∀ u : Fin n_pool, ‖X u‖ ≤ R_x)
    (hdw1 : ‖Δw‖ ≤ r_split) (hdw2 : ‖Δw - η • g_Δw‖ ≤ r_split)
    (hg : ‖g_Δw‖ ≤ G_Δ) :
    let κ_ret :=
      Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet act w_bar X
        (inner ℝ u_coarse v₀) r_split G_Δ R_x
    0 ≤ κ_ret ∧
    |((∑ u : Fin n_pool,
          symmetricSplitCoarsePerturb act w_bar u_coarse v₀ Δv (Δw - η • g_Δw) (X u)) /
        (n_pool : ℝ)) -
      ((∑ u : Fin n_pool,
          symmetricSplitCoarsePerturb act w_bar u_coarse v₀ Δv Δw (X u)) /
        (n_pool : ℝ))| ≤ η * κ_ret := by
  intro κ_ret
  have hn_pos : (0 : ℝ) < (n_pool : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn_pool)
  have hκ_nn : 0 ≤ κ_ret := by
    dsimp [κ_ret, Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet]
    cases act with
    | tanh => positivity
    | relu => positivity
  refine ⟨hκ_nn, ?_⟩
  rw [← sub_div, ← Finset.sum_sub_distrib, abs_div, abs_of_pos hn_pos, div_le_iff₀ hn_pos]
  calc |∑ u : Fin n_pool,
          (symmetricSplitCoarsePerturb act w_bar u_coarse v₀ Δv (Δw - η • g_Δw) (X u) -
            symmetricSplitCoarsePerturb act w_bar u_coarse v₀ Δv Δw (X u))|
      ≤ ∑ u : Fin n_pool,
          |symmetricSplitCoarsePerturb act w_bar u_coarse v₀ Δv (Δw - η • g_Δw) (X u) -
            symmetricSplitCoarsePerturb act w_bar u_coarse v₀ Δv Δw (X u)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ (η * κ_ret) * (n_pool : ℝ) := by
        cases act with
        | tanh =>
          have hpt : ∀ u : Fin n_pool,
              |symmetricSplitCoarsePerturb .tanh w_bar u_coarse v₀ Δv (Δw - η • g_Δw) (X u) -
                symmetricSplitCoarsePerturb .tanh w_bar u_coarse v₀ Δv Δw (X u)| ≤
                η * (|inner ℝ u_coarse v₀| * r_split * G_Δ * R_x ^ 2) := fun u =>
            (Paper.Math.Splitting.Multistage.tanh_symmetric_split_coarse_interference_bound
              w_bar Δw (X u) u_coarse v₀ Δv horth).2
              g_Δw hη hr_split hR_x hdw1 hdw2 hg (hX u)
          calc ∑ u : Fin n_pool,
                |symmetricSplitCoarsePerturb .tanh w_bar u_coarse v₀ Δv (Δw - η • g_Δw) (X u) -
                  symmetricSplitCoarsePerturb .tanh w_bar u_coarse v₀ Δv Δw (X u)|
              ≤ ∑ _u : Fin n_pool, η * (|inner ℝ u_coarse v₀| * r_split * G_Δ * R_x ^ 2) :=
                Finset.sum_le_sum fun u _ => hpt u
            _ = (η * κ_ret) * (n_pool : ℝ) := by
                rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
                dsimp [κ_ret, Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet]
                ring
        | relu =>
          have hpt : ∀ u : Fin n_pool,
              |symmetricSplitCoarsePerturb .relu w_bar u_coarse v₀ Δv (Δw - η • g_Δw) (X u) -
                symmetricSplitCoarsePerturb .relu w_bar u_coarse v₀ Δv Δw (X u)| ≤
                η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x *
                  (if |inner ℝ w_bar (X u)| < r_split * R_x then 1 else 0)) := fun u =>
            (Paper.Math.Splitting.Multistage.relu_symmetric_split_coarse_interference_bound
              w_bar Δw (X u) u_coarse v₀ Δv horth).2.2
              g_Δw hη hr_split hR_x hdw1 hdw2 hg (hX u)
          have hcard :
              (∑ u : Fin n_pool,
                (if |inner ℝ w_bar (X u)| < r_split * R_x then (1 : ℝ) else 0)) =
              ((Finset.univ.filter (fun u : Fin n_pool =>
                  |inner ℝ w_bar (X u)| < r_split * R_x)).card : ℝ) := by
            simp [Finset.sum_boole]
          calc ∑ u : Fin n_pool,
                |symmetricSplitCoarsePerturb .relu w_bar u_coarse v₀ Δv (Δw - η • g_Δw) (X u) -
                  symmetricSplitCoarsePerturb .relu w_bar u_coarse v₀ Δv Δw (X u)|
              ≤ ∑ u : Fin n_pool,
                  η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x *
                    (if |inner ℝ w_bar (X u)| < r_split * R_x then 1 else 0)) :=
                Finset.sum_le_sum fun u _ => hpt u
            _ = η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x) *
                  ∑ u : Fin n_pool,
                    (if |inner ℝ w_bar (X u)| < r_split * R_x then (1 : ℝ) else 0) := by
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun u _ => by ring
            _ = (η * κ_ret) * (n_pool : ℝ) := by
                rw [hcard]
                dsimp [κ_ret, Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet]
                field_simp [hn_pos.ne']

/-- Discrete data-graph Dirichlet-to-variance Poincaré bound on the uniform `n`-sample pool,
requiring zero continuum smoothness (valid across both `VanillaActivation.relu` kinks and
`VanillaActivation.tanh`). -/
lemma uniform_graph_poincare_variance_and_centered_fluctuation
    {n P : ℕ} (hn : 1 ≤ n)
    (W : Matrix (Fin n) (Fin n) ℝ) (hW_sym : Wᵀ = W)
    {lam_in M_frob_sq : ℝ} (hlam_in : 0 < lam_in)
    (hgap :
      Paper.Ch4.MeanZeroSpectralGap (uniformPoolProb n)
        (Paper.Ch4.reversibleLaplacianLin (uniformPoolProb n) W) lam_in)
    (g : Fin n → EuclideanSpace ℝ (Fin P))
    (hdir : Paper.Ch4.weightedVecDirichlet W g ≤ M_frob_sq) :
    let p := uniformPoolProb n
    let B_coh := vecMean p g
    let a_pool : Fin n → EuclideanSpace ℝ (Fin P) := fun u => g u - B_coh
    ∑ u : Fin n, a_pool u = 0 ∧
    vecVar p g ≤ lam_in⁻¹ * Paper.Ch4.weightedVecDirichlet W g ∧
    (∑ u : Fin n, ‖a_pool u‖ ^ 2) / (n : ℝ) = vecVar p g ∧
    (∑ u : Fin n, ‖a_pool u‖ ^ 2) / (n : ℝ) ≤ M_frob_sq / lam_in := by
  intro p B_coh a_pool
  have hn_pos : (0 : ℝ) < (n : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn)
  have hp_pos : ∀ i : Fin n, 0 < p i := fun _ => inv_pos.mpr hn_pos
  have hp_sum : ∑ i : Fin n, p i = 1 := by
    dsimp [p, uniformPoolProb]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      mul_inv_cancel₀ hn_pos.ne']
  have ha_zero : ∑ u : Fin n, a_pool u = 0 := by
    dsimp [a_pool, B_coh, vecMean, p, uniformPoolProb]
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      ← Nat.cast_smul_eq_nsmul ℝ, ← Finset.smul_sum, smul_smul,
      mul_inv_cancel₀ hn_pos.ne', one_smul, sub_self]
  obtain ⟨hconst, _, hsym, hquad⟩ :=
    Paper.Ch4.reversibleLaplacian_dirichlet_identity p hp_pos W hW_sym
  obtain ⟨_, _, hvar_sum⟩ :=
    Paper.Ch4.theorem_4_1_laplacian_poincare_vector p hp_sum
      (Paper.Ch4.reversibleLaplacianLin p W) hconst hsym hlam_in hgap g
  have hsum_dir :
      (∑ r : Fin P,
        Paper.Ch4.l2Inner p (fun i => g i r)
          (Paper.Ch4.reversibleLaplacianLin p W (fun i => g i r))) =
      Paper.Ch4.weightedVecDirichlet W g := by
    simp_rw [hquad]
    unfold Paper.Ch4.weightedDirichletForm Paper.Ch4.weightedVecDirichlet
    rw [← Finset.mul_sum]
    refine congrArg ((1 / 2 : ℝ) * ·) ?_
    calc ∑ r : Fin P, ∑ i : Fin n, ∑ j : Fin n, W i j * (g i r - g j r) ^ 2
        = ∑ i : Fin n, ∑ r : Fin P, ∑ j : Fin n, W i j * (g i r - g j r) ^ 2 :=
            Finset.sum_comm
      _ = ∑ i : Fin n, ∑ j : Fin n, ∑ r : Fin P, W i j * (g i r - g j r) ^ 2 :=
            Finset.sum_congr rfl fun _ _ => Finset.sum_comm
      _ = ∑ i : Fin n, ∑ j : Fin n, W i j * ‖g i - g j‖ ^ 2 := by
            refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
            rw [← Finset.mul_sum, euclid_normSq_eq_sum_sq]
            rfl
  rw [hsum_dir] at hvar_sum
  have hvar_eq : (∑ u : Fin n, ‖a_pool u‖ ^ 2) / (n : ℝ) = vecVar p g := by
    dsimp [vecVar, p, uniformPoolProb, a_pool, B_coh]
    rw [div_eq_inv_mul, Finset.mul_sum]
  have hvar_frob : (∑ u : Fin n, ‖a_pool u‖ ^ 2) / (n : ℝ) ≤ M_frob_sq / lam_in := by
    rw [hvar_eq]
    calc vecVar p g
        ≤ lam_in⁻¹ * Paper.Ch4.weightedVecDirichlet W g := hvar_sum
      _ ≤ lam_in⁻¹ * M_frob_sq :=
          mul_le_mul_of_nonneg_left hdir (inv_nonneg.mpr hlam_in.le)
      _ = M_frob_sq / lam_in := by rw [inv_mul_eq_div]
  exact ⟨ha_zero, hvar_sum, hvar_eq, hvar_frob⟩

/-- Derived 1-step decomposition law for `arch.w_unit`, proved unconditionally from
`vanillaWUnit_step_eq`. -/
lemma VanillaStageArchitecture.hw_unit_step
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (j : Fin arch.k_copy) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (_hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid arch.θ_ref‖ ≤ arch.R_horizon) :
    arch.w_unit j (vanillaCESGDStep setting B θ) =
      arch.w_unit j θ +
        setting.opt.η • (arch.a_gain_loc j θ B • arch.b_coh + arch.ξ_loc j θ B) :=
  vanillaWUnit_step_eq setting arch.unitIdx arch.b_coh j θ B

/-- Derived 1-step linear update law for `arch.Δw_of` via `vanillaFirstLayerPairHalfDiff_step_eq`. -/
lemma VanillaStageArchitecture.hΔw_step_loc
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (_ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid arch.θ_ref‖ ≤ arch.R_horizon)
    (_ : ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      arch.δ_tube s.castSucc) :
    arch.Δw_of s (vanillaCESGDStep setting B θ) =
      arch.Δw_of s θ - setting.opt.η • arch.g_Δw_of s θ B :=
  vanillaFirstLayerPairHalfDiff_step_eq setting (arch.splitPair s).1 (arch.splitPair s).2 B θ

/-- Derived stage-tube bound `‖arch.Δw_of s θ‖ ≤ arch.r_split s`, proved directly from
`vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl`, `arch.hsplitPair_sym`, and `arch.hδ_tube_split`. -/
lemma VanillaStageArchitecture.hΔw_bd_loc
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model)
    (htube : ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      arch.δ_tube s.castSucc) :
    ‖arch.Δw_of s θ‖ ≤ arch.r_split s := by
  have horth :=
    vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl setting (arch.U s.castSucc)
      (arch.splitPair s).1 (arch.splitPair s).2 (arch.hsplitPair_sym s) θ
  have hsq_tube :
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ ^ 2 ≤
        arch.δ_tube s.castSucc ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) htube 2
  have h2 : 2 * ‖arch.Δw_of s θ‖ ^ 2 ≤ 2 * arch.r_split s ^ 2 :=
    horth.trans (hsq_tube.trans (arch.hδ_tube_split s))
  exact le_of_sq_le_sq (by linarith) (arch.hr_split_nn s)

lemma VanillaStageArchitecture.derivedStepGradCap_nn
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) :
    0 ≤ arch.derivedStepGradCap :=
  vanillaBallGradBound_nonneg setting arch.θ_ref arch.R_horizon arch.R_x

lemma VanillaStageArchitecture.hG_env_pos
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) :
    0 < arch.G_env :=
  vanillaBallGradBound_pos setting arch.θ_ref arch.R_horizon arch.R_x

lemma VanillaStageArchitecture.hr_loc_nn
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ : VanillaParams setting.model)
    (_ : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid arch.θ_ref‖ ≤ arch.R_horizon) :
    0 ≤ arch.r_loc θ :=
  vanillaWeightSubFrobNorm_nonneg setting.model arch.rLocLayers θ

lemma VanillaStageArchitecture.hr_loc_step
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hη : 0 ≤ setting.opt.η)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid arch.θ_ref‖ ≤ arch.R_horizon) :
    arch.r_loc (vanillaCESGDStep setting B θ) ≤ arch.r_loc θ + setting.opt.η * arch.G_env :=
  vanillaWeightSubFrobNorm_step_le_on_ball setting arch.rLocLayers arch.θ_ref arch.hX_bd θ B hη hball

lemma VanillaStageArchitecture.hw_unit_norm_le_r_loc
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (j : Fin arch.k_copy) (θ : VanillaParams setting.model) :
    ‖arch.w_unit j θ‖ ≤ arch.r_loc θ :=
  vanillaFirstLayerUnitWeight_norm_le_subFrobNorm setting arch.rLocLayers arch.h0_mem_rLocLayers
    (arch.unitIdx j) θ

/-- Unconditional `IsCCAlloc` for `arch.a_of` on all `θ` and both activations. -/
lemma VanillaStageArchitecture.ha_cc
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    (s : Fin K) (θ : VanillaParams setting.model) (r : Fin arch.p_blk)
    (_ : A1.InSubEoSRegion s θ) :
    Paper.Ch1.IsCCAlloc (arch.a_of s θ r) :=
  vanillaCCAlloc_sum_eq_one setting (Nat.le_trans (by decide) arch.hk_copy) arch.layout s θ r

end
end
end Paper.CoherentFitting
