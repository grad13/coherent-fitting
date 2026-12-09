module

public import Paper.Shared
public import Paper.Vanilla.MicroscopicSlices
public import Paper.Ch1
public import Paper.Ch4
public import Paper.Ch5
public import Paper.Ch5Bridge5B
public import Paper.Ch5Bridge5C
public import Paper.Ch5.Ratchet.PythagorasAndBootstrap
public import Paper.Ch5.Ratchet.SnrAndMultiBlockTension
public import Paper.Ch5.Ratchet.MartingaleConcentration
public import Paper.Ch5.Ratchet.MasterRatchet
import Mathlib.Tactic

/-!
# Paper.Ch5.Ratchet.FourAssumptionMaster — Zero-Loophole 4-Assumption Coherent Fitting Theorem

Flagship synthesis module proving `vanilla_coherent_fitting_strict_four_assumptions` directly on
canonical `(setting : VanillaSetting)` and `(θ₀ : VanillaParams setting.model)` under:
- a **purely static structural & point-local coupling record** `(arch : VanillaStageArchitecture setting K)`
  containing **zero** trajectory recurrence postulates over `t : ℕ`, **zero** `hm_grow`,
  **zero** `hm_ret`, **zero** `hsep_mem`, **zero** fake ball-center `c : E`, and **zero** dummy
  `∀ τ_k : ℝ`;
- **strictly four independent standing assumptions**:
  1. `StandingAssumption1_StepSize` (`0 < setting.opt.η < η_cat` below explicit non-catapult
     Sub-EoS, transverse-contraction, and `concreteCrossStageKappaRet` buffer cutoffs);
  2. `StandingAssumption2_DistinctMiniBatch` (`2 ≤ setting.data.n_samples`, `1 ≤ setting.opt.batchSize`,
     uniform finite-pool mini-batch product measure `prodProb`, distinct holonomy-active mini-batch
     pairs, and positive block holonomy floor `0 < E_min s ≤ E₀ s r`);
  3. `StandingAssumption3_SmallFullRankInit` (`t = 0` small initialization `θ₀` inside the initial
     orthogonal-projection tube with active positive-drift seeds `δ_init s > 0` and unmemorized
     `t = 0` margins);
  4. `StandingAssumption4_DataLaplacian` (discrete data-graph `L_U` Dirichlet/Poincaré gap
     `0 < lam_in` bounding finite-pool fluctuation variance via Cross-Hessian Frobenius energy on
     `InStageActive` — valid across both `VanillaActivation.relu` kinks and `VanillaActivation.tanh`
     — coherent stage signals `β_s s > 0` satisfying double-suppression SNR, concrete cross-stage
     self-repair dominance, explicit operational-ball & stage-tube stay budgets, stochastic
     `1 / setting.data.n_samples` batch-expectation noisy-gradient dilution, and the full
     `K`-stage + noisy joint union bound).
-/

namespace Paper.Ch5Bridge5D

open Matrix
open Paper.Shared
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Concrete `VanillaSetting` Euclidean & Stochastic-Step Primitives -/

/-- First-layer input Euclidean space `ℝ^{d_in}` of `setting.model`. -/
abbrev VanillaInputEuclid (setting : VanillaSetting) : Type :=
  EuclideanSpace ℝ (Fin (setting.model.widths 0))

/-- Output logit Euclidean space `ℝ^{d_out}` of `setting.model`. -/
abbrev VanillaOutputEuclid (setting : VanillaSetting) : Type :=
  EuclideanSpace ℝ (Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))

/-- Finite dataset inputs `setting.data.X` lifted to `VanillaInputEuclid setting`. -/
def vanillaDatasetInputEuclid (setting : VanillaSetting)
    (u : Fin setting.data.n_samples) : VanillaInputEuclid setting :=
  WithLp.toLp 2 (setting.data.X u)

/-- Uniform empirical probability measure `p_i = 1 / n` on an `n`-sample dataset pool. -/
def uniformPoolProb (n : ℕ) : Fin n → ℝ :=
  fun _ => (n : ℝ)⁻¹

/-- Canonical stochastic 1-step operator wrapping `vanillaCESGDStep` for `prefixStochTraj`. -/
def vanillaStochStep (setting : VanillaSetting) :
    ℕ → VanillaParams setting.model →
      (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
      VanillaParams setting.model :=
  fun _ θ B => vanillaCESGDStep setting B θ

/-- Nonlinear symmetric 2-copy split coarse-logit perturbation for `act : VanillaActivation`
(`.relu` or `.tanh`) at split offset `dw` and input `x`. -/
def symmetricSplitCoarsePerturb
    {W V : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (act : VanillaActivation) (w_bar : W) (u_coarse v₀ Δv : V) (dw x : W) : ℝ :=
  let v₁ : V := (1 / 2 : ℝ) • v₀ + Δv
  let v₂ : V := (1 / 2 : ℝ) • v₀ - Δv
  inner ℝ u_coarse
    (act.eval (inner ℝ (w_bar + dw) x) • v₁ +
      act.eval (inner ℝ (w_bar - dw) x) • v₂ -
      act.eval (inner ℝ w_bar x) • v₀)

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
      Paper.Ch5Bridge5C.concreteCrossStageKappaRet act w_bar X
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
    dsimp [κ_ret, Paper.Ch5Bridge5C.concreteCrossStageKappaRet]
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
            (Paper.Ch5Bridge5C.tanh_symmetric_split_coarse_interference_bound
              w_bar Δw (X u) u_coarse v₀ Δv horth).2
              g_Δw hη hr_split hR_x hdw1 hdw2 hg (hX u)
          calc ∑ u : Fin n_pool,
                |symmetricSplitCoarsePerturb .tanh w_bar u_coarse v₀ Δv (Δw - η • g_Δw) (X u) -
                  symmetricSplitCoarsePerturb .tanh w_bar u_coarse v₀ Δv Δw (X u)|
              ≤ ∑ _u : Fin n_pool, η * (|inner ℝ u_coarse v₀| * r_split * G_Δ * R_x ^ 2) :=
                Finset.sum_le_sum fun u _ => hpt u
            _ = (η * κ_ret) * (n_pool : ℝ) := by
                rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
                dsimp [κ_ret, Paper.Ch5Bridge5C.concreteCrossStageKappaRet]
                ring
        | relu =>
          have hpt : ∀ u : Fin n_pool,
              |symmetricSplitCoarsePerturb .relu w_bar u_coarse v₀ Δv (Δw - η • g_Δw) (X u) -
                symmetricSplitCoarsePerturb .relu w_bar u_coarse v₀ Δv Δw (X u)| ≤
                η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x *
                  (if |inner ℝ w_bar (X u)| < r_split * R_x then 1 else 0)) := fun u =>
            (Paper.Ch5Bridge5C.relu_symmetric_split_coarse_interference_bound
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
                dsimp [κ_ret, Paper.Ch5Bridge5C.concreteCrossStageKappaRet]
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

/-! ## Section 3: Purely Static & Point-Local Stage Architecture (`VanillaStageArchitecture`) -/

/-- **Purely Static Structural & Point-Local Coupling Record (`VanillaStageArchitecture`)**:
Captures the nested Kronecker subspaces `U 0 ≤ U 1 ≤ ... ≤ U K` in `VanillaParamSpace setting.model`,
copy multiplicity `2 ≤ k_copy`, compact operational horizon ball `B(θ_ref, R_horizon)`,
initial stay envelopes (`r_ball_init`, `δ_tube_init`, `r_loc0_max`), local 1-step gradient/leakage
caps (`G_step_euclid`, `leak_trans`), Lipschitz/structural constants of the fixed network
architecture on `setting.data`, and genuinely point-local `(θ, B)` 1-step observable couplings
strictly scoped to `InHorizonBall`, `InStageTube`, `InStageActive`, `InSubEoSRegion`, and
pre-saturation (`m_cur < γ₀`) regimes. Contains **zero** multi-step trajectory recurrences over
`t : ℕ`, **zero** global `∀ θ : VanillaParams` bounds, **zero** `hm_grow`, **zero** `hm_ret`,
**zero** `hsep_mem`, **zero** fake ball-center `c : E`, and **zero** dummy `∀ τ_k : ℝ`. -/
structure VanillaStageArchitecture (setting : VanillaSetting) (K : ℕ) where
  /-- Nested stage Kronecker subspaces `U 0 ≤ U 1 ≤ ... ≤ U K`. -/
  U : Fin (K + 1) → Submodule ℝ (VanillaParamSpace setting.model)
  h_nested : ∀ s : Fin K, U s.castSucc ≤ U s.succ
  /-- Number of replicated weight blocks per stage and copy multiplicity `2 ≤ k_copy`. -/
  p_blk : ℕ
  k_copy : ℕ
  hk_copy : 2 ≤ k_copy
  /-- Stage gradient-feature dimension for discrete data-graph Poincaré analysis. -/
  d_feat : ℕ
  /-- Compact operational Euclidean horizon ball `B(θ_ref, R_horizon)` and initial stay bounds. -/
  θ_ref : VanillaParams setting.model
  R_horizon : ℝ
  hR_horizon_pos : 0 < R_horizon
  r_ball_init : ℝ
  hr_ball_init_nn : 0 ≤ r_ball_init
  δ_tube_init : Fin K → ℝ
  hδ_tube_init_nn : ∀ s : Fin K, 0 ≤ δ_tube_init s
  r_loc0_max : ℝ
  hr_loc0_max_nn : 0 ≤ r_loc0_max
  G_step_euclid : ℝ
  hG_step_euclid_nn : 0 ≤ G_step_euclid
  leak_trans : Fin K → ℝ
  hleak_trans_nn : ∀ s : Fin K, 0 ≤ leak_trans s
  /-- Subspace-tube radii (`0 < δ_tube 0`, non-decreasing across nested stages) & splitting floor. -/
  δ_tube : Fin (K + 1) → ℝ
  hδ_tube0_pos : 0 < δ_tube 0
  hδ_tube_nn : ∀ m : Fin (K + 1), 0 ≤ δ_tube m
  hδ_tube_mono : ∀ s : Fin K, δ_tube s.castSucc ≤ δ_tube s.succ
  ε_split : Fin K → ℝ
  hε_split_pos : ∀ s : Fin K, 0 < ε_split s
  /-- Stage saturation margin `γ₀ > 0`, active observable ceiling `M_obs_max ≥ γ₀`,
  reference noisy ceiling `m_noisy0 < γ_mem`, and `t = 0` stage floors. -/
  γ₀ : ℝ
  hγ₀_pos : 0 < γ₀
  M_obs_max : Fin K → ℝ
  hM_obs_max_ge : ∀ s : Fin K, γ₀ ≤ M_obs_max s
  m_init : Fin K → ℝ
  m_noisy0 : ℝ
  γ_mem : ℝ
  hm_noisy0_lt : m_noisy0 < γ_mem
  /-- Local 1-step bounded Euclidean gradient on `InHorizonBall` & transverse leakage on `InStageActive`. -/
  hstep_euclid_bd : ∀ (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤ G_step_euclid
  htube_leak_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      δ_tube s.castSucc →
    ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc)
      (vanillaParamsToEuclid (vanillaCESGDStep setting B θ))‖ ≤
      ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc) (vanillaParamsToEuclid θ)‖ +
        setting.opt.η * leak_trans s
  /-- Phase-0 / small-init point-local polynomial scaling observables & static envelope constants. -/
  r_loc : VanillaParams setting.model → ℝ
  lam_w_loc : VanillaParams setting.model → ℝ
  E0_init_loc : VanillaParams setting.model → ℝ
  S_loc : VanillaParams setting.model → ℝ
  C_lam : ℝ
  C_E : ℝ
  C_S : ℝ
  G_env : ℝ
  M_unpinched : ℝ
  C_ov : ℝ
  r_act : ℝ
  γ_target : ℝ
  γ_warm : ℝ
  hC_lam_pos : 0 < C_lam
  hC_E_pos : 0 < C_E
  hC_S_pos : 0 < C_S
  hG_env_pos : 0 < G_env
  hM_unpinched_nn : 0 ≤ M_unpinched
  hC_ov_nn : 0 ≤ C_ov
  hr_act_pos : 0 < r_act
  hγ_target_pos : 0 < γ_target
  hγ_target_lt1 : γ_target < 1
  hγ_warm_nn : 0 ≤ γ_warm
  hr_loc_nn : ∀ θ : VanillaParams setting.model,
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon → 0 ≤ r_loc θ
  hr_loc_step : ∀ (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    r_loc (vanillaCESGDStep setting B θ) ≤ r_loc θ + setting.opt.η * G_env
  hlam_loc_ub : ∀ θ : VanillaParams setting.model,
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    lam_w_loc θ ≤ C_lam * (r_loc θ) ^ (2 * setting.model.depth)
  hE0_loc_ub : ∀ θ : VanillaParams setting.model,
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    E0_init_loc θ ≤ C_E * (r_loc θ) ^ (6 * setting.model.depth)
  hS_loc_ub : ∀ θ : VanillaParams setting.model,
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    S_loc θ ≤ C_S * (r_loc θ) ^ (2 * setting.model.depth)
  /-- Point-local first-layer unit slice & 1-step decomposition on `InHorizonBall` into `b_coh` + residual. -/
  w_unit : Fin k_copy → VanillaParams setting.model → VanillaInputEuclid setting
  b_coh : VanillaInputEuclid setting
  hb_coh_pos : 0 < ‖b_coh‖
  a_gain_loc : Fin k_copy → VanillaParams setting.model →
    (Fin setting.opt.batchSize → Fin setting.data.n_samples) → ℝ
  ξ_loc : Fin k_copy → VanillaParams setting.model →
    (Fin setting.opt.batchSize → Fin setting.data.n_samples) → VanillaInputEuclid setting
  hw_unit_step : ∀ (j : Fin k_copy) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    w_unit j (vanillaCESGDStep setting B θ) =
      w_unit j θ + setting.opt.η • (a_gain_loc j θ B • b_coh + ξ_loc j θ B)
  /-- Point-local CC allocation & centered normal-complement holonomy / Sub-EoS `C^{1,1}` structure. -/
  a_of : Fin K → VanillaParams setting.model → Fin p_blk → Fin k_copy → ℝ
  E₀ : Fin K → Fin p_blk → ℝ
  lam_w : Fin K → ℝ
  D_max : Fin K → ℝ
  Δ_res : Fin K → ℝ
  C_T : Fin K → ℝ
  G_w : Fin K → ℝ
  hlam_w_pos : ∀ s : Fin K, 0 < lam_w s
  hD_max_pos : ∀ s : Fin K, 0 < D_max s
  ActiveHolonomyPair : Fin K →
    (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
    (Fin setting.opt.batchSize → Fin setting.data.n_samples) → Prop
  InSubEoSRegion : Fin K → VanillaParams setting.model → Prop
  ha_cc : ∀ (s : Fin K) (θ : VanillaParams setting.model) (r : Fin p_blk),
    InSubEoSRegion s θ → Paper.Ch1.IsCCAlloc (a_of s θ r)
  hhol_norm : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    InSubEoSRegion s θ →
    ActiveHolonomyPair s B₁ B₂ →
    ∑ r : Fin p_blk,
      setting.opt.η ^ 4 * (Paper.Ch1.cancellationTension (a_of s θ r)) ^ 2 *
        (Paper.Ch1.cancellationTension (a_of s θ r) - 1 / (k_copy : ℝ)) * E₀ s r ≤
      ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc)
        (sgdComm
          (vanillaEuclidMiniBatchCEGrad setting B₁)
          (vanillaEuclidMiniBatchCEGrad setting B₂)
          setting.opt.η (vanillaParamsToEuclid θ))‖ ^ 2
  u_hol_of : Fin K → VanillaParams setting.model → Fin p_blk → VanillaInputEuclid setting
  comm_perp_of : Fin K → VanillaParams setting.model →
    (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
    (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
    Fin p_blk → Fin k_copy → VanillaInputEuclid setting
  err_taylor_of : Fin K → VanillaParams setting.model →
    (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
    (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
    Fin p_blk → Fin k_copy → VanillaInputEuclid setting
  hsubEoS_disp : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    InSubEoSRegion s θ →
    setting.opt.η * ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤ D_max s
  hsubEoS_seg_lip : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    InSubEoSRegion s θ →
    let g₁ := vanillaEuclidMiniBatchCEGrad setting B₁
    let g₂ := vanillaEuclidMiniBatchCEGrad setting B₂
    let θ_E := vanillaParamsToEuclid θ
    ‖g₁ (θ_E - setting.opt.η • g₂ θ_E) - g₁ θ_E‖ ≤
      (2 / setting.opt.η) * ‖setting.opt.η • g₂ θ_E‖
  hsubEoS_dyn_eos : ∀ (s : Fin K) (θ : VanillaParams setting.model) (r : Fin p_blk),
    InSubEoSRegion s θ →
    Paper.Ch1.cancellationTension (a_of s θ r) * lam_w s ≤ 2 / setting.opt.η + C_ov
  hsubEoS_taylor : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples) (r : Fin p_blk),
    InSubEoSRegion s θ →
    ActiveHolonomyPair s B₁ B₂ →
    let a := a_of s θ r
    let u_hol := u_hol_of s θ r
    let comm_perp := comm_perp_of s θ B₁ B₂ r
    let err_taylor := err_taylor_of s θ B₁ B₂ r
    let c_gn : Fin k_copy → VanillaInputEuclid setting :=
      fun j => (setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a * a j) • u_hol
    let c_bar : VanillaInputEuclid setting :=
      (1 / (k_copy : ℝ)) • ∑ i : Fin k_copy, c_gn i
    ‖u_hol‖ = Real.sqrt (E₀ s r) ∧
    (∑ j : Fin k_copy, ‖comm_perp j‖ ^ 2 ≤
      ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc)
        (sgdComm
          (vanillaEuclidMiniBatchCEGrad setting B₁)
          (vanillaEuclidMiniBatchCEGrad setting B₂)
          setting.opt.η (vanillaParamsToEuclid θ))‖ ^ 2) ∧
    (∀ j : Fin k_copy, comm_perp j = (c_gn j - c_bar) + err_taylor j) ∧
    (Real.sqrt (∑ j : Fin k_copy, ‖err_taylor j‖ ^ 2) ≤
      setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
        Real.sqrt (Paper.Ch1.cancellationTension a - 1 / (k_copy : ℝ)) *
        (Δ_res s + C_T s * setting.opt.η * Paper.Ch1.cancellationTension a * (G_w s) ^ 2)) ∧
    (Δ_res s + C_T s * setting.opt.η * Paper.Ch1.cancellationTension a * (G_w s) ^ 2 ≤
      (1 / 2 : ℝ) * Real.sqrt (E₀ s r))
  /-- Concrete `VanillaActivation` (`setting.model.activation`) symmetric-split cross-stage geometry. -/
  R_x : ℝ
  hR_x_nn : 0 ≤ R_x
  hX_bd : ∀ u : Fin setting.data.n_samples, ‖vanillaDatasetInputEuclid setting u‖ ≤ R_x
  w_bar : Fin K → VanillaInputEuclid setting
  u_coarse : Fin K → VanillaOutputEuclid setting
  v₀ : Fin K → VanillaOutputEuclid setting
  Δv : Fin K → VanillaOutputEuclid setting
  horth_split : ∀ s : Fin K, inner ℝ (u_coarse s) (Δv s) = 0
  r_split : Fin K → ℝ
  G_Δ : Fin K → ℝ
  g_self : Fin K → ℝ
  M_buf : Fin K → ℝ
  κ_pre : Fin K → ℝ
  hr_split_nn : ∀ s : Fin K, 0 ≤ r_split s
  hG_Δ_nn : ∀ s : Fin K, 0 ≤ G_Δ s
  hg_self_pos : ∀ s : Fin K, 0 < g_self s
  hM_buf_le : ∀ s : Fin K, M_buf s ≤ γ₀
  hκ_pre_nn : ∀ s : Fin K, 0 ≤ κ_pre s
  Δw_of : Fin K → VanillaParams setting.model → VanillaInputEuclid setting
  g_Δw_of : Fin K → VanillaParams setting.model →
    (Fin setting.opt.batchSize → Fin setting.data.n_samples) → VanillaInputEuclid setting
  m_self_of : Fin K → VanillaParams setting.model → ℝ
  hΔw_step_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      δ_tube s.castSucc →
    Δw_of s (vanillaCESGDStep setting B θ) = Δw_of s θ - setting.opt.η • g_Δw_of s θ B
  hΔw_bd_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      δ_tube s.castSucc →
    ‖Δw_of s θ‖ ≤ r_split s
  hg_Δw_bd_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      δ_tube s.castSucc →
    ‖g_Δw_of s θ B‖ ≤ G_Δ s
  hm_self_step_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      δ_tube s.castSucc →
    ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc)
      (vanillaParamsToEuclid (vanillaCESGDStep setting B θ))‖ ≤ δ_tube s.castSucc →
    let m_cur :=
      m_self_of s θ +
        (∑ u : Fin setting.data.n_samples,
          symmetricSplitCoarsePerturb setting.model.activation (w_bar s)
            (u_coarse s) (v₀ s) (Δv s) (Δw_of s θ) (vanillaDatasetInputEuclid setting u)) /
        (setting.data.n_samples : ℝ)
    m_self_of s θ + setting.opt.η * (g_self s * (1 - Paper.Ch5Bridge5C.ceProb m_cur)) ≤
      m_self_of s (vanillaCESGDStep setting B θ)
  hm_pre_step_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      δ_tube s.castSucc →
    let m_cur :=
      m_self_of s θ +
        (∑ u : Fin setting.data.n_samples,
          symmetricSplitCoarsePerturb setting.model.activation (w_bar s)
            (u_coarse s) (v₀ s) (Δv s) (Δw_of s θ) (vanillaDatasetInputEuclid setting u)) /
        (setting.data.n_samples : ℝ)
    let θ' := vanillaCESGDStep setting B θ
    let m_next :=
      m_self_of s θ' +
        (∑ u : Fin setting.data.n_samples,
          symmetricSplitCoarsePerturb setting.model.activation (w_bar s)
            (u_coarse s) (v₀ s) (Δv s) (Δw_of s θ') (vanillaDatasetInputEuclid setting u)) /
        (setting.data.n_samples : ℝ)
    m_cur - setting.opt.η * κ_pre s ≤ m_next
  hm_obs_ub : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      δ_tube s.castSucc →
    let m_cur :=
      m_self_of s θ +
        (∑ u : Fin setting.data.n_samples,
          symmetricSplitCoarsePerturb setting.model.activation (w_bar s)
            (u_coarse s) (v₀ s) (Δv s) (Δw_of s θ) (vanillaDatasetInputEuclid setting u)) /
        (setting.data.n_samples : ℝ)
    m_cur ≤ M_obs_max s
  /-- Point-local per-sample stage gradient field & 1-step directional margin step on `InStageActive` & pre-saturation. -/
  C_dir : ℝ
  hC_dir_pos : 0 < C_dir
  u_dir : Fin K → EuclideanSpace ℝ (Fin d_feat)
  hu_dir_bd : ∀ s : Fin K, ‖u_dir s‖ ≤ C_dir
  G_stage : Fin K → ℝ
  hG_stage_pos : ∀ s : Fin K, 0 < G_stage s
  g_pool : Fin K → VanillaParams setting.model →
    Fin setting.data.n_samples → EuclideanSpace ℝ (Fin d_feat)
  hg_pool_bd : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (u : Fin setting.data.n_samples),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      δ_tube s.castSucc →
    ‖g_pool s θ u‖ ≤ G_stage s
  hm_dir_step_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      δ_tube s.castSucc →
    let m_cur :=
      m_self_of s θ +
        (∑ u : Fin setting.data.n_samples,
          symmetricSplitCoarsePerturb setting.model.activation (w_bar s)
            (u_coarse s) (v₀ s) (Δv s) (Δw_of s θ) (vanillaDatasetInputEuclid setting u)) /
        (setting.data.n_samples : ℝ)
    let θ' := vanillaCESGDStep setting B θ
    let m_next :=
      m_self_of s θ' +
        (∑ u : Fin setting.data.n_samples,
          symmetricSplitCoarsePerturb setting.model.activation (w_bar s)
            (u_coarse s) (v₀ s) (Δv s) (Δw_of s θ') (vanillaDatasetInputEuclid setting u)) /
        (setting.data.n_samples : ℝ)
    m_cur < γ₀ →
    m_cur +
      setting.opt.η *
        inner ℝ (u_dir s)
          ((1 / (setting.opt.batchSize : ℝ)) •
            ∑ r : Fin setting.opt.batchSize, g_pool s θ (B r)) ≤
      m_next
  /-- Point-local transverse symmetry-breaking seed observable, noisy margin, & Cross-Hessian columns. -/
  L_trans : Fin K → ℝ
  hL_trans_nn : ∀ s : Fin K, 0 ≤ L_trans s
  s_pos_of : Fin K → VanillaParams setting.model → ℝ
  hs_surv_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    ‖Paper.Ch5Bridge5B.orthComplProj (U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
      δ_tube s.castSucc →
    (1 - setting.opt.η * L_trans s) * s_pos_of s θ ≤
      s_pos_of s (vanillaCESGDStep setting B θ)
  m_noisy_of : VanillaParams setting.model → ℝ
  v_M_of : VanillaParams setting.model →
    Fin (setting.model.widths (Fin.last (setting.model.depth + 1))) →
    VanillaParamSpace setting.model
  L_M : ℝ
  hL_M_nn : 0 ≤ L_M
  hv_M_lip : ∀ (m : Fin (K + 1)) (θ : VanillaParams setting.model)
      (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))),
    ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon →
    ‖v_M_of θ j - ((U m).starProjection (v_M_of θ j) : VanillaParamSpace setting.model)‖ ≤
      L_M * ‖Paper.Ch5Bridge5B.orthComplProj (U m) (vanillaParamsToEuclid θ)‖

/-- Operational Euclidean horizon ball `‖θ_E - θ_ref_E‖ ≤ R_horizon`. -/
def VanillaStageArchitecture.InHorizonBall
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ : VanillaParams setting.model) : Prop :=
  ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid arch.θ_ref‖ ≤ arch.R_horizon

/-- Stage-`s` subspace orthogonal-complement tube
`‖orthComplProj (U s.castSucc) θ_E‖ ≤ δ_tube s.castSucc`. -/
def VanillaStageArchitecture.InStageTube
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) : Prop :=
  ‖Paper.Ch5Bridge5B.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ ≤
    arch.δ_tube s.castSucc

/-- Combined stage-`s` active operational domain `InHorizonBall θ ∧ InStageTube s θ`. -/
def VanillaStageArchitecture.InStageActive
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) : Prop :=
  arch.InHorizonBall θ ∧ arch.InStageTube s θ

/-- Point-local stage margin observable `m_self_of s θ + avg_u Δf_coarse(Δw_of s θ, X u)`. -/
def VanillaStageArchitecture.stageMarginObs
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model) : ℝ :=
  arch.m_self_of s θ +
    (∑ u : Fin setting.data.n_samples,
      symmetricSplitCoarsePerturb setting.model.activation (arch.w_bar s)
        (arch.u_coarse s) (arch.v₀ s) (arch.Δv s)
        (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u)) /
    (setting.data.n_samples : ℝ)

/-- Concrete `VanillaActivation` (`.relu` or `.tanh`) cross-stage interference rate `κ_ret`
evaluated directly on `setting.data.X`. -/
def VanillaStageArchitecture.concreteKappaRet
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) : ℝ :=
  Paper.Ch5Bridge5C.concreteCrossStageKappaRet setting.model.activation
    (arch.w_bar s) (vanillaDatasetInputEuclid setting)
    (inner ℝ (arch.u_coarse s) (arch.v₀ s))
    (arch.r_split s) (arch.G_Δ s) arch.R_x

/-- Point-local 1-step directional mini-batch margin increment at `(θ, B)`. -/
def VanillaStageArchitecture.localMarginIncrement
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) : ℝ :=
  setting.opt.η *
    inner ℝ (arch.u_dir s)
      ((1 / (setting.opt.batchSize : ℝ)) •
        ∑ r : Fin setting.opt.batchSize, arch.g_pool s θ (B r))

/-- Derived 1-step sub-Gaussian half-width `R_step s = η * C_dir * G_stage s > 0`. -/
def VanillaStageArchitecture.stepSubGaussianRadius
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) : ℝ :=
  setting.opt.η * (arch.C_dir * arch.G_stage s)

/-! ## Section 4: Strictly Four Independent Standing Assumptions (A1)–(A4) -/

/-- **Standing Assumption (A1): Non-Catapult Step Size (`0 < η < η_cat`)**:
`setting.opt.η` lies strictly inside `(0, η_cat)` below explicit Sub-EoS, transverse seed
contraction, and `concreteCrossStageKappaRet` CE retention cutoffs. -/
structure StandingAssumption1_StepSize
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K) where
  η_cat : ℝ
  hη_pos : 0 < setting.opt.η
  hη_lt_cat : setting.opt.η < η_cat
  hcat_subEoS : ∀ s : Fin K, η_cat * arch.lam_w s ≤ 2
  hcat_trans : ∀ s : Fin K, η_cat * arch.L_trans s ≤ 1
  hM_buf_pos : ∀ s : Fin K, 0 < arch.M_buf s
  hcat_buf : ∀ s : Fin K, η_cat * arch.concreteKappaRet s ≤ arch.M_buf s

/-- **Standing Assumption (A2): Distinct Mini-Batch Holonomy & Uniform Finite-Pool Sampling**:
`2 ≤ setting.data.n_samples` and `1 ≤ setting.opt.batchSize` (from `setting.data` / `setting.opt`),
distinct holonomy-active mini-batch pairs `b₁ s ≠ b₂ s`, uniform finite-pool mini-batch product
measure `prodProb`, and positive block holonomy floor `0 < E_min s ≤ E₀ s r` dominating Sub-EoS
step displacement. -/
structure StandingAssumption2_DistinctMiniBatch
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K) where
  E_min : Fin K → ℝ
  hE_min_pos : ∀ s : Fin K, 0 < E_min s
  hE_min_le : ∀ (s : Fin K) (r : Fin arch.p_blk), E_min s ≤ arch.E₀ s r
  b₁ : Fin K → (Fin setting.opt.batchSize → Fin setting.data.n_samples)
  b₂ : Fin K → (Fin setting.opt.batchSize → Fin setting.data.n_samples)
  hb_distinct : ∀ s : Fin K, b₁ s ≠ b₂ s
  hb_active : ∀ s : Fin K, arch.ActiveHolonomyPair s (b₁ s) (b₂ s)
  hhol_dom : ∀ s : Fin K,
    64 * (arch.k_copy : ℝ) ^ 2 * (arch.D_max s) ^ 2 <
      (1 - 1 / (arch.k_copy : ℝ)) * (setting.opt.η ^ 4 * E_min s)

/-- **Standing Assumption (A3): Small Full-Rank Initialization (`t = 0`)**:
Purely `t = 0` properties of `θ₀ : VanillaParams setting.model`: small initial radius below the
Sub-EoS wall `r_EoS`, unpinched `t = 0` sharpness/holonomy scale, operational ball & stage tube
residence (`r_ball_init`, `δ_tube_init s`, `r_loc0_max`), positive transverse symmetry-breaking
seeds `δ_init s > 0`, and unmemorized `t = 0` margins. -/
structure StandingAssumption3_SmallFullRankInit
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ₀ : VanillaParams setting.model) where
  r_EoS : ℝ
  hr0_lt_EoS : arch.r_loc θ₀ < r_EoS
  hr0_le_max : arch.r_loc θ₀ ≤ arch.r_loc0_max
  hEoS_wall : arch.C_S * r_EoS ^ (2 * setting.model.depth) = 2 / setting.opt.η
  hθ0_ball_init :
    ‖vanillaParamsToEuclid θ₀ - vanillaParamsToEuclid arch.θ_ref‖ ≤ arch.r_ball_init
  hθ0_tube :
    ‖Paper.Ch5Bridge5B.orthComplProj (arch.U 0) (vanillaParamsToEuclid θ₀)‖ ≤ arch.δ_tube 0
  hθ0_tube_all : ∀ s : Fin K,
    ‖Paper.Ch5Bridge5B.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ₀)‖ ≤
      arch.δ_tube_init s
  hθ0_subEoS : ∀ s : Fin K, arch.InSubEoSRegion s θ₀
  hlam0_pos : 0 < arch.lam_w_loc θ₀
  hE0_init_pos : 0 < arch.E0_init_loc θ₀
  hsmall_eos :
    setting.opt.η *
      (arch.C_lam * (arch.r_loc θ₀) ^ (2 * setting.model.depth)) *
      (arch.M_unpinched + 1 / (arch.k_copy : ℝ)) < 2
  hsmall_hol :
    setting.opt.η ^ 4 *
      (arch.C_E * (arch.r_loc θ₀) ^ (6 * setting.model.depth)) *
      (arch.M_unpinched + 1 / (arch.k_copy : ℝ)) ^ 3 < 4 * (arch.δ_tube 0) ^ 2
  hw0_bd : ∀ j : Fin arch.k_copy, ‖arch.w_unit j θ₀‖ ≤ arch.r_loc θ₀
  δ_init : Fin K → ℝ
  hδ_init_pos : ∀ s : Fin K, 0 < δ_init s
  hseed0 : ∀ s : Fin K, δ_init s ≤ arch.s_pos_of s θ₀
  hm_stage0 : ∀ s : Fin K, arch.m_init s ≤ arch.stageMarginObs s θ₀
  hm_noisy0 : arch.m_noisy_of θ₀ ≤ arch.m_noisy0

/-- **Standing Assumption (A4): Discrete Data-Graph Laplacian Gap, Double-Suppression SNR &
Stochastic `1 / n_samples` Private Dilution**:
Symmetric non-negative data affinity graph `W_graph` on `Fin setting.data.n_samples` with positive
discrete Witten/Markov Laplacian spectral gap `0 < lam_in` (valid across both `.relu` and `.tanh`),
local Cross-Hessian Dirichlet Frobenius bound `M_frob_sq s` on `InStageActive`, coherent stage
signals `β_s s > 0` on `InStageActive` & pre-saturation `m_obs < γ₀`, concrete cross-stage
self-repair dominance, high-probability (`1 - δ_stage`) stage budgets with explicit stay budgets
(`hTwarm_ball_budget`, `hball_horizon_budget`, `htube_horizon_budget`), and stochastic
batch-expectation `1 / setting.data.n_samples` noisy-gradient dilution (`δ_noisy` upper tail). -/
structure StandingAssumption4_DataLaplacian
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K) where
  W_graph : Matrix (Fin setting.data.n_samples) (Fin setting.data.n_samples) ℝ
  hW_sym : W_graphᵀ = W_graph
  hW_nn : ∀ i j : Fin setting.data.n_samples, 0 ≤ W_graph i j
  lam_in : ℝ
  hlam_in_pos : 0 < lam_in
  hpoincare_gap :
    Paper.Ch4.MeanZeroSpectralGap
      (uniformPoolProb setting.data.n_samples)
      (Paper.Ch4.reversibleLaplacianLin (uniformPoolProb setting.data.n_samples) W_graph)
      lam_in
  M_frob_sq : Fin K → ℝ
  hM_frob_nn : ∀ s : Fin K, 0 ≤ M_frob_sq s
  hdirichlet_frob : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    arch.InStageActive s θ →
    Paper.Ch4.weightedVecDirichlet W_graph (arch.g_pool s θ) ≤ M_frob_sq s
  /-- Phase-0 directional alignment signal-to-noise parameters (scoped to `InHorizonBall`). -/
  a_min : ℝ
  ξ_bar : ℝ
  ha_min_pos : 0 < a_min
  hξ_bar_nn : 0 ≤ ξ_bar
  hphase0_snr : ξ_bar < arch.γ_target * a_min * ‖arch.b_coh‖
  ha_gain_lb : ∀ (j : Fin arch.k_copy) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InHorizonBall θ → a_min ≤ arch.a_gain_loc j θ B
  hξ_ub : ∀ (j : Fin arch.k_copy) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InHorizonBall θ → ‖arch.ξ_loc j θ B‖ ≤ ξ_bar
  /-- Coherent stage signals `β_s s > 0` (on `InStageActive` & pre-saturation) and SNR condition. -/
  β_s : Fin K → ℝ
  hβ_s_pos : ∀ s : Fin K, 0 < β_s s
  hcoh_sig : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    arch.InStageActive s θ →
    arch.stageMarginObs s θ < arch.γ₀ →
    β_s s ≤
      inner ℝ (arch.u_dir s)
        (vecMean (uniformPoolProb setting.data.n_samples) (arch.g_pool s θ))
  hdouble_supp_snr : ∀ s : Fin K,
    2 * arch.C_dir *
      Real.sqrt (M_frob_sq s / (lam_in * (setting.opt.batchSize : ℝ))) ≤ β_s s
  /-- Concrete `VanillaActivation` cross-stage self-repair dominance (`hrepair`). -/
  hrepair : ∀ s : Fin K,
    arch.concreteKappaRet s ≤ arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb (arch.M_buf s))
  /-- Stage step budgets `N_stage s` & Azuma–Hoeffding failure budget `δ_stage ∈ (0, 1]`. -/
  δ_stage : ℝ
  hδ_stage_pos : 0 < δ_stage
  hδ_stage_le1 : δ_stage ≤ 1
  N_stage : Fin K → ℕ
  hN_drift : ∀ s : Fin K,
    let T_prev : ℕ :=
      ∑ j ∈ Finset.univ.filter (fun j : Fin K => j.val < s.val), N_stage j
    let m_low : ℝ := arch.m_init s - (T_prev : ℝ) * (setting.opt.η * arch.κ_pre s)
    Paper.Ch5Bridge5C.discreteStageStepCount arch.γ₀ setting.opt.η m_low (β_s s / 4) ≤ N_stage s
  hN_conf : ∀ s : Fin K,
    2 * (arch.stepSubGaussianRadius s) ^ 2 * Real.log (1 / δ_stage) /
      (setting.opt.η * (β_s s / 4)) ^ 2 ≤ (N_stage s : ℝ)
  /-- Explicit operational-ball & stage-tube horizon stay budgets (ensuring `totalSteps + 2 ≤ τ_exit`). -/
  hTwarm_ball_budget :
    let T_warm_max : ℕ :=
      Paper.Ch1.warmupHorizon arch.r_loc0_max arch.r_act setting.opt.η
        a_min ‖arch.b_coh‖ ξ_bar arch.γ_target
    arch.r_ball_init + (T_warm_max : ℝ) * (setting.opt.η * arch.G_step_euclid) ≤ arch.R_horizon
  hball_horizon_budget :
    arch.r_ball_init +
      (((∑ s : Fin K, N_stage s) + 2 : ℕ) : ℝ) * (setting.opt.η * arch.G_step_euclid) ≤
      arch.R_horizon
  htube_horizon_budget : ∀ s : Fin K,
    arch.δ_tube_init s +
      (((∑ j : Fin K, N_stage j) + 2 : ℕ) : ℝ) * (setting.opt.η * arch.leak_trans s) ≤
      arch.δ_tube s.castSucc
  /-- Stochastic `1 / setting.data.n_samples` batch-expectation private dilution & Azuma–Hoeffding tail. -/
  β_noisy : ℝ
  G_priv : ℝ
  δ_noisy : ℝ
  hβ_noisy_pos : 0 < β_noisy
  hG_priv_pos : 0 < G_priv
  hδ_noisy_pos : 0 < δ_noisy
  hδ_noisy_le1 : δ_noisy ≤ 1
  Δm_noisy_loc : VanillaParams setting.model →
    (Fin setting.opt.batchSize → Fin setting.data.n_samples) → ℝ
  hnoisy_step_loc : ∀ (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InHorizonBall θ →
    arch.m_noisy_of (vanillaCESGDStep setting B θ) ≤ arch.m_noisy_of θ + Δm_noisy_loc θ B
  hnoisy_step_abs : ∀ (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InHorizonBall θ → |Δm_noisy_loc θ B| ≤ setting.opt.η * G_priv
  hnoisy_exp_dilution : ∀ (θ : VanillaParams setting.model),
    arch.InHorizonBall θ →
    (∑ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B *
        Δm_noisy_loc θ B) ≤ setting.opt.η * β_noisy
  hnoisy_dilution : β_noisy ≤ G_priv / (setting.data.n_samples : ℝ)
  hpool_capacity :
    2 * ((∑ s : Fin K, N_stage s : ℕ) : ℝ) * (setting.opt.η * G_priv) <
      (setting.data.n_samples : ℝ) * (arch.γ_mem - arch.m_noisy0)
  hnoisy_conf :
    let T_tot : ℕ := ∑ s : Fin K, N_stage s
    let Δ_noisy : ℝ := (arch.γ_mem - arch.m_noisy0) - (T_tot : ℝ) * (setting.opt.η * β_noisy)
    Real.exp (-(Δ_noisy ^ 2 / (2 * (T_tot : ℝ) * (setting.opt.η * G_priv) ^ 2))) ≤ δ_noisy

/-- Cumulative stage boundary step index `T_cum k = ∑_{s < k} N_stage s`. -/
def StandingAssumption4_DataLaplacian.cumSteps
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (A4 : StandingAssumption4_DataLaplacian setting arch) (k : ℕ) : ℕ :=
  ∑ s ∈ Finset.univ.filter (fun s : Fin K => s.val < k), A4.N_stage s

/-- Total `K`-stage coherent-fitting horizon `T_total = ∑_{s : Fin K} N_stage s`. -/
def StandingAssumption4_DataLaplacian.totalSteps
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (A4 : StandingAssumption4_DataLaplacian setting arch) : ℕ :=
  ∑ s : Fin K, A4.N_stage s

/-- Stage-`s` guaranteed entry margin floor `m_init s - T_cum(s) * η * κ_pre s`. -/
def StandingAssumption4_DataLaplacian.stageEntryFloor
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (A4 : StandingAssumption4_DataLaplacian setting arch) (s : Fin K) : ℝ :=
  arch.m_init s - (A4.cumSteps s.val : ℝ) * (setting.opt.η * arch.κ_pre s)

/-! ## Section 5: Internal Point-to-Trajectory Derivation Lemmas -/

private lemma point_local_stageMarginObs_step_retention
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (hη_nn : 0 ≤ setting.opt.η)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hact : arch.InStageActive s θ)
    (htube' : arch.InStageTube s (vanillaCESGDStep setting B θ)) :
    0 ≤ arch.concreteKappaRet s ∧
    arch.stageMarginObs s θ +
      setting.opt.η *
        (arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb (arch.stageMarginObs s θ)) -
          arch.concreteKappaRet s) ≤
      arch.stageMarginObs s (vanillaCESGDStep setting B θ) := by
  have hn1 : 1 ≤ setting.data.n_samples := le_trans (by decide : 1 ≤ 2) setting.data.hn_samples
  let θ' := vanillaCESGDStep setting B θ
  have hdw_eq := arch.hΔw_step_loc s θ B hact.1 hact.2
  have hdw2 : ‖arch.Δw_of s θ - setting.opt.η • arch.g_Δw_of s θ B‖ ≤ arch.r_split s := by
    rw [← hdw_eq]
    exact arch.hΔw_bd_loc s θ' htube'
  obtain ⟨hκ_nn, hdiff⟩ :=
    point_local_symmetric_split_step_bound hn1 setting.model.activation
      (arch.w_bar s) (vanillaDatasetInputEuclid setting)
      (arch.u_coarse s) (arch.v₀ s) (arch.Δv s) (arch.horth_split s)
      (arch.Δw_of s θ) (arch.g_Δw_of s θ B)
      hη_nn (arch.hr_split_nn s) (arch.hG_Δ_nn s) arch.hR_x_nn arch.hX_bd
      (arch.hΔw_bd_loc s θ hact.2) hdw2 (arch.hg_Δw_bd_loc s θ B hact.1 hact.2)
  refine ⟨hκ_nn, ?_⟩
  rw [← hdw_eq] at hdiff
  have hlow := neg_le_of_abs_le hdiff
  have hself := arch.hm_self_step_loc s θ B hact.1 hact.2 htube'
  dsimp [VanillaStageArchitecture.stageMarginObs,
    VanillaStageArchitecture.concreteKappaRet] at hself ⊢
  linarith

private lemma cumSteps_properties
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (A4 : StandingAssumption4_DataLaplacian setting arch) :
    A4.cumSteps 0 = 0 ∧
    A4.cumSteps K = A4.totalSteps ∧
    (∀ s : Fin K, 1 ≤ A4.N_stage s) ∧
    (∀ s : Fin K, A4.cumSteps (s.val + 1) = A4.cumSteps s.val + A4.N_stage s) ∧
    (∀ s : Fin K, A4.cumSteps s.val < A4.cumSteps (s.val + 1)) ∧
    (∀ {a b : ℕ}, a ≤ b → A4.cumSteps a ≤ A4.cumSteps b) := by
  have h0 : A4.cumSteps 0 = 0 := by
    simp [StandingAssumption4_DataLaplacian.cumSteps]
  have hK : A4.cumSteps K = A4.totalSteps := by
    dsimp [StandingAssumption4_DataLaplacian.cumSteps, StandingAssumption4_DataLaplacian.totalSteps]
    have hfilter : Finset.univ.filter (fun s : Fin K => s.val < K) = Finset.univ := by
      ext s; simp
    rw [hfilter]
  have hN1 : ∀ s : Fin K, 1 ≤ A4.N_stage s := fun s =>
    le_trans (le_max_left 1 _) (A4.hN_drift s)
  have hsucc : ∀ s : Fin K, A4.cumSteps (s.val + 1) = A4.cumSteps s.val + A4.N_stage s := by
    intro s
    dsimp [StandingAssumption4_DataLaplacian.cumSteps]
    have hsplit :
        Finset.univ.filter (fun j : Fin K => j.val < s.val + 1) =
          insert s (Finset.univ.filter (fun j : Fin K => j.val < s.val)) := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
      constructor
      · intro hj
        by_cases hlt : j.val < s.val
        · exact Or.inr hlt
        · exact Or.inl (Fin.ext (by omega))
      · rintro (rfl | hlt)
        · omega
        · omega
    have hnotmem : s ∉ Finset.univ.filter (fun j : Fin K => j.val < s.val) := by
      simp
    rw [hsplit, Finset.sum_insert hnotmem, add_comm]
  have hlt : ∀ s : Fin K, A4.cumSteps s.val < A4.cumSteps (s.val + 1) := fun s => by
    rw [hsucc s]
    have := hN1 s
    omega
  have hmono : ∀ {a b : ℕ}, a ≤ b → A4.cumSteps a ≤ A4.cumSteps b := by
    intro a b hab
    dsimp [StandingAssumption4_DataLaplacian.cumSteps]
    refine Finset.sum_le_sum_of_subset ?_
    intro s hs
    simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hs ⊢
    omega
  exact ⟨h0, hK, hN1, hsucc, hlt, hmono⟩

/-- First-exit horizon tube propagation (`totalSteps + 2 ≤ τ_exit`) along any stochastic prefix
trajectory starting at `start_step` inside the step-`start_step` ball/tube budgets. -/
private lemma prefixStochTraj_inStageActive
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A1 : StandingAssumption1_StepSize setting arch)
    (A4 : StandingAssumption4_DataLaplacian setting arch)
    {start_step N : ℕ} (hN_budget : start_step + N ≤ A4.totalSteps + 2)
    (θ_start : VanillaParams setting.model)
    (hball0 :
      ‖vanillaParamsToEuclid θ_start - vanillaParamsToEuclid arch.θ_ref‖ ≤
        arch.r_ball_init + (start_step : ℝ) * (setting.opt.η * arch.G_step_euclid))
    (htube0 : ∀ s : Fin K,
      ‖Paper.Ch5Bridge5B.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ_start)‖ ≤
        arch.δ_tube_init s + (start_step : ℝ) * (setting.opt.η * arch.leak_trans s))
    (ω : Fin N → (Fin setting.opt.batchSize → Fin setting.data.n_samples)) :
    ∀ (k : ℕ) (hk : k ≤ N),
      let θ_k := prefixStochTraj (vanillaStochStep setting) θ_start ω k hk
      ‖vanillaParamsToEuclid θ_k - vanillaParamsToEuclid arch.θ_ref‖ ≤
        arch.r_ball_init + ((start_step + k : ℕ) : ℝ) * (setting.opt.η * arch.G_step_euclid) ∧
      arch.InHorizonBall θ_k ∧
      (∀ s : Fin K,
        ‖Paper.Ch5Bridge5B.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ_k)‖ ≤
          arch.δ_tube_init s + ((start_step + k : ℕ) : ℝ) * (setting.opt.η * arch.leak_trans s) ∧
        arch.InStageActive s θ_k) := by
  have hη_pos : 0 < setting.opt.η := A1.hη_pos
  have hη_nn : 0 ≤ setting.opt.η := hη_pos.le
  have hG_step_nn : 0 ≤ setting.opt.η * arch.G_step_euclid :=
    mul_nonneg hη_nn arch.hG_step_euclid_nn
  have hleak_nn : ∀ s : Fin K, 0 ≤ setting.opt.η * arch.leak_trans s := fun s =>
    mul_nonneg hη_nn (arch.hleak_trans_nn s)
  have hball_cap : ∀ (m : ℕ), m ≤ N →
      arch.r_ball_init + ((start_step + m : ℕ) : ℝ) * (setting.opt.η * arch.G_step_euclid) ≤
        arch.R_horizon := by
    intro m hm
    have hm_le : ((start_step + m : ℕ) : ℝ) ≤ ((A4.totalSteps + 2 : ℕ) : ℝ) := by
      exact_mod_cast (le_trans (Nat.add_le_add_left hm start_step) hN_budget)
    have hmul :
        ((start_step + m : ℕ) : ℝ) * (setting.opt.η * arch.G_step_euclid) ≤
          ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * arch.G_step_euclid) :=
      mul_le_mul_of_nonneg_right hm_le hG_step_nn
    have hbud :
        arch.r_ball_init +
          ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * arch.G_step_euclid) ≤
          arch.R_horizon := A4.hball_horizon_budget
    linarith
  have htube_cap : ∀ (s : Fin K) (m : ℕ), m ≤ N →
      arch.δ_tube_init s + ((start_step + m : ℕ) : ℝ) * (setting.opt.η * arch.leak_trans s) ≤
        arch.δ_tube s.castSucc := by
    intro s m hm
    have hm_le : ((start_step + m : ℕ) : ℝ) ≤ ((A4.totalSteps + 2 : ℕ) : ℝ) := by
      exact_mod_cast (le_trans (Nat.add_le_add_left hm start_step) hN_budget)
    have hmul :
        ((start_step + m : ℕ) : ℝ) * (setting.opt.η * arch.leak_trans s) ≤
          ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * arch.leak_trans s) :=
      mul_le_mul_of_nonneg_right hm_le (hleak_nn s)
    have hbud :
        arch.δ_tube_init s +
          ((A4.totalSteps + 2 : ℕ) : ℝ) * (setting.opt.η * arch.leak_trans s) ≤
          arch.δ_tube s.castSucc := A4.htube_horizon_budget s
    linarith
  intro k
  induction k with
  | zero =>
    intro hk
    have hball_lin :
        ‖vanillaParamsToEuclid θ_start - vanillaParamsToEuclid arch.θ_ref‖ ≤
          arch.r_ball_init + ((start_step + 0 : ℕ) : ℝ) * (setting.opt.η * arch.G_step_euclid) := by
      simpa using hball0
    have hball_in : arch.InHorizonBall θ_start :=
      hball_lin.trans (hball_cap 0 hk)
    refine ⟨hball_lin, hball_in, fun s => ?_⟩
    have htube_lin :
        ‖Paper.Ch5Bridge5B.orthComplProj (arch.U s.castSucc)
          (vanillaParamsToEuclid θ_start)‖ ≤
          arch.δ_tube_init s + ((start_step + 0 : ℕ) : ℝ) * (setting.opt.η * arch.leak_trans s) := by
      simpa using htube0 s
    exact ⟨htube_lin, hball_in, htube_lin.trans (htube_cap s 0 hk)⟩
  | succ k ih =>
    intro hk1
    have hk_le : k ≤ N := Nat.le_of_succ_le hk1
    obtain ⟨hball_prev_lin, hball_prev, htube_prev⟩ := ih hk_le
    let θ_k := prefixStochTraj (vanillaStochStep setting) θ_start ω k hk_le
    let B_k := ω ⟨k, Nat.lt_of_succ_le hk1⟩
    have hstep_euclid := (vanilla_prefixStochTraj_bridge setting θ_start).2 θ_start ω k hk1
    have hg_bd := arch.hstep_euclid_bd θ_k B_k hball_prev
    have hball_next_lin :
        ‖vanillaParamsToEuclid (prefixStochTraj (vanillaStochStep setting) θ_start ω (k + 1) hk1) -
          vanillaParamsToEuclid arch.θ_ref‖ ≤
          arch.r_ball_init +
            ((start_step + (k + 1) : ℕ) : ℝ) * (setting.opt.η * arch.G_step_euclid) := by
      rw [hstep_euclid]
      dsimp [sgdStep]
      have hrearr :
          (vanillaParamsToEuclid θ_k -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)) -
            vanillaParamsToEuclid arch.θ_ref =
          (vanillaParamsToEuclid θ_k - vanillaParamsToEuclid arch.θ_ref) -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k) := by
        abel
      have htri :
          ‖(vanillaParamsToEuclid θ_k - vanillaParamsToEuclid arch.θ_ref) -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ ≤
          ‖vanillaParamsToEuclid θ_k - vanillaParamsToEuclid arch.θ_ref‖ +
            setting.opt.η * ‖vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ := by
        have hns :
            ‖setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ =
              setting.opt.η *
                ‖vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ := by
          rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη_pos]
        linarith [norm_sub_le (vanillaParamsToEuclid θ_k - vanillaParamsToEuclid arch.θ_ref)
          (setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k))]
      rw [hrearr]
      have hmul_η :
          setting.opt.η * ‖vanillaEuclidMiniBatchCEGrad setting B_k (vanillaParamsToEuclid θ_k)‖ ≤
            setting.opt.η * arch.G_step_euclid :=
        mul_le_mul_of_nonneg_left hg_bd hη_nn
      have hcast :
          ((start_step + (k + 1) : ℕ) : ℝ) = ((start_step + k : ℕ) : ℝ) + 1 := by
        push_cast; ring
      rw [hcast]
      linarith
    have hball_next :
        arch.InHorizonBall (prefixStochTraj (vanillaStochStep setting) θ_start ω (k + 1) hk1) :=
      hball_next_lin.trans (hball_cap (k + 1) hk1)
    refine ⟨hball_next_lin, hball_next, fun s => ?_⟩
    have hleak := arch.htube_leak_loc s θ_k B_k hball_prev (htube_prev s).2.2
    have htube_next_lin :
        ‖Paper.Ch5Bridge5B.orthComplProj (arch.U s.castSucc)
          (vanillaParamsToEuclid
            (prefixStochTraj (vanillaStochStep setting) θ_start ω (k + 1) hk1))‖ ≤
          arch.δ_tube_init s +
            ((start_step + (k + 1) : ℕ) : ℝ) * (setting.opt.η * arch.leak_trans s) := by
      have hprev_eq := (htube_prev s).1
      have hcast :
          ((start_step + (k + 1) : ℕ) : ℝ) = ((start_step + k : ℕ) : ℝ) + 1 := by
        push_cast; ring
      rw [hcast]
      change ‖Paper.Ch5Bridge5B.orthComplProj (arch.U s.castSucc)
          (vanillaParamsToEuclid (vanillaCESGDStep setting B_k θ_k))‖ ≤ _
      linarith
    exact ⟨htube_next_lin, hball_next, htube_next_lin.trans (htube_cap s (k + 1) hk1)⟩

/-- Deterministic trajectory stay inside `InHorizonBall` along `vanillaCESGDTraj setting θ₀`
up to any horizon `t` within the Euclidean operational ball budget. -/
private lemma detTraj_inHorizonBall_of_budget
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A1 : StandingAssumption1_StepSize setting arch)
    {θ₀ : VanillaParams setting.model}
    (A3 : StandingAssumption3_SmallFullRankInit setting arch θ₀)
    {t : ℕ}
    (ht_budget :
      arch.r_ball_init + (t : ℝ) * (setting.opt.η * arch.G_step_euclid) ≤ arch.R_horizon) :
    ∀ k : ℕ, k ≤ t → arch.InHorizonBall (vanillaCESGDTraj setting θ₀ k) := by
  have hη_pos : 0 < setting.opt.η := A1.hη_pos
  have hη_nn : 0 ≤ setting.opt.η := hη_pos.le
  have hG_step_nn : 0 ≤ setting.opt.η * arch.G_step_euclid :=
    mul_nonneg hη_nn arch.hG_step_euclid_nn
  have hlin : ∀ k : ℕ, k ≤ t →
      ‖vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k) - vanillaParamsToEuclid arch.θ_ref‖ ≤
        arch.r_ball_init + (k : ℝ) * (setting.opt.η * arch.G_step_euclid) := by
    intro k
    induction k with
    | zero =>
      intro _
      simpa [vanillaCESGDTraj] using A3.hθ0_ball_init
    | succ k ih =>
      intro hk1
      have hk_le : k ≤ t := Nat.le_of_succ_le hk1
      have hk_r : (k : ℝ) ≤ (t : ℝ) := Nat.cast_le.mpr hk_le
      have hprev_lin := ih hk_le
      have hprev_ball : arch.InHorizonBall (vanillaCESGDTraj setting θ₀ k) := by
        have hmul : (k : ℝ) * (setting.opt.η * arch.G_step_euclid) ≤
            (t : ℝ) * (setting.opt.η * arch.G_step_euclid) :=
          mul_le_mul_of_nonneg_right hk_r hG_step_nn
        exact hprev_lin.trans (by linarith)
      have hstep_e := (vanillaCESGDTraj_euclid_eq_sgdStep setting θ₀).2 k
      have hg_bd := arch.hstep_euclid_bd (vanillaCESGDTraj setting θ₀ k) (setting.opt.batches k) hprev_ball
      rw [hstep_e]
      dsimp [sgdStep]
      have hrearr :
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k) -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
              (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k))) -
            vanillaParamsToEuclid arch.θ_ref =
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k) -
            vanillaParamsToEuclid arch.θ_ref) -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
              (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k)) := by
        abel
      have hns :
          ‖setting.opt.η • vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
              (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k))‖ =
            setting.opt.η *
              ‖vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
                (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k))‖ := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos hη_pos]
      have htri :
          ‖(vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k) -
              vanillaParamsToEuclid arch.θ_ref) -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
              (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k))‖ ≤
          ‖vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k) -
              vanillaParamsToEuclid arch.θ_ref‖ +
            setting.opt.η *
              ‖vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
                (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k))‖ := by
        linarith [norm_sub_le
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k) - vanillaParamsToEuclid arch.θ_ref)
          (setting.opt.η • vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches k)
            (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ k)))]
      rw [hrearr]
      have hmul_η := mul_le_mul_of_nonneg_left hg_bd hη_nn
      push_cast
      linarith
  intro k hk
  have hkr : (k : ℝ) ≤ (t : ℝ) := Nat.cast_le.mpr hk
  have hmul : (k : ℝ) * (setting.opt.η * arch.G_step_euclid) ≤
      (t : ℝ) * (setting.opt.η * arch.G_step_euclid) :=
    mul_le_mul_of_nonneg_right hkr hG_step_nn
  exact (hlin k hk).trans (by linarith)

/-- Stopped Azuma–Hoeffding upper tail for stochastic noisy-channel memorization over the full
`T_tot = A4.totalSteps` product measure under `1 / setting.data.n_samples` batch-expectation dilution. -/
private lemma noisy_azuma_hoeffding_fail_prob_le
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A1 : StandingAssumption1_StepSize setting arch)
    {θ₀ : VanillaParams setting.model}
    (A3 : StandingAssumption3_SmallFullRankInit setting arch θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch) :
    let n_pool := setting.data.n_samples
    let m_b := setting.opt.batchSize
    let Ω := Fin m_b → Fin n_pool
    let T_tot := A4.totalSteps
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_tot
    let noisyFailEvent : Finset (Fin T_tot → Ω) :=
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        ∃ (t : ℕ) (ht : t ≤ T_tot),
          arch.γ_mem ≤
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
    ∑ ω ∈ noisyFailEvent, P_tot ω ≤ A4.δ_noisy := by
  classical
  intro n_pool m_b Ω T_tot P_tot noisyFailEvent
  have hη : 0 < setting.opt.η := A1.hη_pos
  have hn_pos_nat : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hn_pos : (0 : ℝ) < (n_pool : ℝ) := Nat.cast_pos.mpr hn_pos_nat
  have hnm_pos : (0 : ℝ) < (n_pool : ℝ) ^ m_b := pow_pos hn_pos m_b
  let p : Ω → ℝ := Paper.Ch5.finitePoolBatchProb n_pool m_b
  have hp_nn : ∀ u : Ω, 0 ≤ p u := fun _ => inv_nonneg.mpr hnm_pos.le
  have hp_sum : ∑ u : Ω, p u = 1 := by
    dsimp [p, Paper.Ch5.finitePoolBatchProb, Ω]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp [Nat.cast_pow, mul_inv_cancel₀ hnm_pos.ne']
  have hm_noisy_θ0_lt : arch.m_noisy_of θ₀ < arch.γ_mem :=
    lt_of_le_of_lt A3.hm_noisy0 arch.hm_noisy0_lt
  by_cases hT0 : T_tot = 0
  · have hempty : noisyFailEvent = ∅ := by
      rw [Finset.eq_empty_iff_forall_notMem]
      intro ω hω
      rcases (Finset.mem_filter.mp hω).2 with ⟨t, ht, hge⟩
      have ht0 : t = 0 := by omega
      subst ht0
      simp only [prefixStochTraj] at hge
      linarith
    rw [hempty, Finset.sum_empty]
    exact A4.hδ_noisy_pos.le
  · have hT_pos : 1 ≤ T_tot := Nat.pos_of_ne_zero hT0
    set Δ_noisy : ℝ := (arch.γ_mem - arch.m_noisy0) - (T_tot : ℝ) * (setting.opt.η * A4.β_noisy)
    have hΔ_nn : 0 ≤ Δ_noisy := by
      have hβ_mul : (n_pool : ℝ) * A4.β_noisy ≤ A4.G_priv := by
        have h1 : A4.β_noisy * (n_pool : ℝ) ≤ A4.G_priv := (le_div_iff₀ hn_pos).mp A4.hnoisy_dilution
        linarith
      have hT_dil :
          (n_pool : ℝ) * (2 * (T_tot : ℝ) * (setting.opt.η * A4.β_noisy)) ≤
            2 * (T_tot : ℝ) * (setting.opt.η * A4.G_priv) := by
        have hfac : 0 ≤ 2 * (T_tot : ℝ) * setting.opt.η := by positivity
        have hmul := mul_le_mul_of_nonneg_left hβ_mul hfac
        linarith
      have hcap : 2 * (T_tot : ℝ) * (setting.opt.η * A4.G_priv) <
          (n_pool : ℝ) * (arch.γ_mem - arch.m_noisy0) := A4.hpool_capacity
      have hstep_lt : 2 * (T_tot : ℝ) * (setting.opt.η * A4.β_noisy) <
          arch.γ_mem - arch.m_noisy0 :=
        lt_of_mul_lt_mul_left (lt_of_le_of_lt hT_dil hcap) hn_pos.le
      have hhalf_nn : 0 ≤ (T_tot : ℝ) * (setting.opt.η * A4.β_noisy) := by
        have := A4.hβ_noisy_pos; positivity
      dsimp [Δ_noisy]
      linarith
    set R_noisy : ℝ := setting.opt.η * A4.G_priv
    have hR_pos : 0 < R_noisy := mul_pos hη A4.hG_priv_pos
    let Y_neg : Fin T_tot → (Fin T_tot → Ω) → ℝ := fun k ω =>
      if ∀ (j : ℕ) (hj : j ≤ k.val),
          arch.m_noisy_of
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem
      then
        -A4.Δm_noisy_loc
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω k.val (Nat.le_of_lt k.isLt))
          (ω k)
      else -(setting.opt.η * A4.β_noisy)
    have hadapt : ∀ (k : Fin T_tot) (ω₁ ω₂ : Fin T_tot → Ω),
        (∀ j : Fin T_tot, j.val ≤ k.val → ω₁ j = ω₂ j) → Y_neg k ω₁ = Y_neg k ω₂ := by
      intro k ω₁ ω₂ hEq
      dsimp [Y_neg]
      have hpref : ∀ (j : ℕ) (hj : j ≤ k.val),
          prefixStochTraj (vanillaStochStep setting) θ₀ ω₁ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)) =
            prefixStochTraj (vanillaStochStep setting) θ₀ ω₂ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)) := by
        intro j hj
        apply prefixStochTraj_congr
        intro r hr
        exact hEq r (le_trans (Nat.le_of_lt hr) hj)
      have hcur : ω₁ k = ω₂ k := hEq k le_rfl
      have hiff :
          (∀ (j : ℕ) (hj : j ≤ k.val),
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω₁ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem) ↔
          (∀ (j : ℕ) (hj : j ≤ k.val),
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω₂ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem) := by
        constructor <;> intro h j hj
        · rw [← hpref j hj]; exact h j hj
        · rw [hpref j hj]; exact h j hj
      by_cases h1 : ∀ (j : ℕ) (hj : j ≤ k.val),
          arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω₁ j
            (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem
      · have h2 := hiff.mp h1
        split_ifs
        rw [hpref k.val le_rfl, hcur]
      · have h2 : ¬ ∀ (j : ℕ) (hj : j ≤ k.val),
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω₂ j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem :=
          fun h => h1 (hiff.mpr h)
        split_ifs
        rfl
    have hcond : ∀ (k : Fin T_tot) (ω_pre : Fin T_tot → Ω),
        ∃ a b : ℝ, b - a ≤ 2 * R_noisy ∧
          (∀ u : Ω, a ≤ Y_neg k (Function.update ω_pre k u) ∧
            Y_neg k (Function.update ω_pre k u) ≤ b) ∧
          -(setting.opt.η * A4.β_noisy) ≤
            ∑ u : Ω, p u * Y_neg k (Function.update ω_pre k u) := by
      intro k ω_pre
      have hupd_eq : ∀ (u : Ω) (j : ℕ) (hj : j ≤ k.val),
          prefixStochTraj (vanillaStochStep setting) θ₀ (Function.update ω_pre k u) j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)) =
            prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt)) := by
        intro u j hj
        apply prefixStochTraj_congr
        intro r hr
        have hrk : r ≠ k := fun h => by
          have : r.val = k.val := congrArg Fin.val h
          omega
        exact Function.update_of_ne hrk u ω_pre
      set θ_k := prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre k.val (Nat.le_of_lt k.isLt)
      have hθ_k_ball : arch.InHorizonBall θ_k :=
        (prefixStochTraj_inStageActive arch A1 A4 (start_step := 0) (N := T_tot) (by omega) θ₀
          (by simpa using A3.hθ0_ball_init) (fun s => by simpa using A3.hθ0_tube_all s)
          ω_pre k.val (Nat.le_of_lt k.isLt)).2.1
      by_cases hok :
          ∀ (j : ℕ) (hj : j ≤ k.val),
            arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre j
              (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem
      · have heval : ∀ u : Ω, Y_neg k (Function.update ω_pre k u) = -A4.Δm_noisy_loc θ_k u := by
          intro u
          have hok_u :
              ∀ (j : ℕ) (hj : j ≤ k.val),
                arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀
                  (Function.update ω_pre k u) j
                  (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem := by
            intro j hj
            rw [hupd_eq u j hj]
            exact hok j hj
          dsimp [Y_neg]
          split_ifs
          · rw [hupd_eq u k.val le_rfl, Function.update_self]
          · contradiction
        refine ⟨-R_noisy, R_noisy, by linarith, fun u => ?_, ?_⟩
        · rw [heval u, ← abs_le, abs_neg]
          exact A4.hnoisy_step_abs θ_k u hθ_k_ball
        · simp_rw [heval, mul_neg, Finset.sum_neg_distrib]
          exact neg_le_neg (A4.hnoisy_exp_dilution θ_k hθ_k_ball)
      · have heval : ∀ u : Ω,
            Y_neg k (Function.update ω_pre k u) = -(setting.opt.η * A4.β_noisy) := by
          intro u
          have hnot_u :
              ¬ ∀ (j : ℕ) (hj : j ≤ k.val),
                arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀
                  (Function.update ω_pre k u) j
                  (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem := by
            intro h
            apply hok
            intro j hj
            rw [← hupd_eq u j hj]
            exact h j hj
          dsimp [Y_neg]
          split_ifs
          · contradiction
          · rfl
        refine ⟨-(setting.opt.η * A4.β_noisy), -(setting.opt.η * A4.β_noisy),
          by linarith [hR_pos], fun u => by rw [heval u]; exact ⟨le_rfl, le_rfl⟩, ?_⟩
        simp_rw [heval, ← Finset.sum_mul, hp_sum, one_mul]
        exact le_rfl
    have hfail_dev : ∀ ω ∈ noisyFailEvent,
        ∑ k : Fin T_tot, Y_neg k ω ≤ (T_tot : ℝ) * (-(setting.opt.η * A4.β_noisy)) - Δ_noisy := by
      intro ω hω
      have hex : ∃ t : ℕ, ∃ ht : t ≤ T_tot,
          arch.γ_mem ≤ arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) :=
        (Finset.mem_filter.mp hω).2
      let t_first : ℕ := Nat.find hex
      have hspec := Nat.find_spec hex
      rcases hspec with ⟨ht_le, ht_ge⟩
      have hbefore : ∀ (j : ℕ) (hj : j < t_first),
          arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
            (le_trans hj.le ht_le)) < arch.γ_mem := by
        intro j hj
        by_contra hnot
        exact Nat.find_min hex hj ⟨le_trans hj.le ht_le, not_lt.mp hnot⟩
      have htele : ∀ (m : ℕ) (hm : m ≤ t_first),
          ∑ k : Fin T_tot, (if k.val < m then Y_neg k ω else 0) ≤
            arch.m_noisy_of θ₀ -
              arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω m
                (le_trans hm ht_le)) := by
        intro m
        induction m with
        | zero =>
          intro _
          simp [prefixStochTraj]
        | succ m ihm =>
          intro hm1
          have hm_le : m ≤ t_first := Nat.le_of_succ_le hm1
          have hprev := ihm hm_le
          have hm_lt_T : m < T_tot := lt_of_lt_of_le hm1 ht_le
          let k_m : Fin T_tot := ⟨m, hm_lt_T⟩
          have hsum_split :
              (∑ k : Fin T_tot, if k.val < m + 1 then Y_neg k ω else 0) =
                (∑ k : Fin T_tot, if k.val < m then Y_neg k ω else 0) + Y_neg k_m ω := by
            have hpt : ∀ k : Fin T_tot,
                (if k.val < m + 1 then Y_neg k ω else 0) =
                  (if k.val < m then Y_neg k ω else 0) +
                    (if k = k_m then Y_neg k ω else 0) := by
              intro k
              by_cases hlt_m : k.val < m
              · have hlt_m1 : k.val < m + 1 := Nat.lt_succ_of_lt hlt_m
                have hne : k ≠ k_m := fun h => Nat.ne_of_lt hlt_m (congrArg Fin.val h)
                simp only [hlt_m, hlt_m1, hne, ↓reduceIte, add_zero]
              · by_cases heq_m : k.val = m
                · have hlt_m1 : k.val < m + 1 := by omega
                  have heq_fin : k = k_m := Fin.ext heq_m
                  simp only [hlt_m, hlt_m1, ↓reduceIte, zero_add]
                  simp only [heq_fin, ↓reduceIte]
                · have hnot1 : ¬ k.val < m + 1 := by omega
                  have hne : k ≠ k_m := fun h => heq_m (congrArg Fin.val h)
                  simp only [hlt_m, hnot1, hne, ↓reduceIte, add_zero]
            simp_rw [hpt]
            rw [Finset.sum_add_distrib, Finset.sum_ite_eq']
            simp only [Finset.mem_univ, ↓reduceIte]
          have hok_m :
              ∀ (j : ℕ) (hj : j ≤ k_m.val),
                arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
                  (Nat.le_trans hj (Nat.le_of_lt k_m.isLt))) < arch.γ_mem := fun j hj =>
            hbefore j (lt_of_le_of_lt hj hm1)
          have hY_km :
              Y_neg k_m ω =
                -A4.Δm_noisy_loc
                  (prefixStochTraj (vanillaStochStep setting) θ₀ ω m (le_trans hm_le ht_le))
                  (ω k_m) := by
            dsimp [Y_neg]
            split_ifs
            rfl
          have hθm_ball :
              arch.InHorizonBall
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω m (le_trans hm_le ht_le)) :=
            (prefixStochTraj_inStageActive arch A1 A4 (start_step := 0) (N := T_tot) (by omega) θ₀
              (by simpa using A3.hθ0_ball_init) (fun s => by simpa using A3.hθ0_tube_all s)
              ω m (le_trans hm_le (le_trans ht_le le_rfl))).2.1
          have hstep_m :=
            A4.hnoisy_step_loc
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω m (le_trans hm_le ht_le))
              (ω k_m) hθm_ball
          rw [hsum_split, hY_km]
          change _ ≤ arch.m_noisy_of θ₀ -
            arch.m_noisy_of
              (vanillaCESGDStep setting (ω k_m)
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω m (le_trans hm_le ht_le)))
          linarith
      have hpre_sum := htele t_first le_rfl
      have hpost_nonpos :
          ∑ k : Fin T_tot, (if t_first ≤ k.val then Y_neg k ω else 0) ≤ 0 := by
        refine Finset.sum_nonpos fun k _ => ?_
        split_ifs with hk_ge
        · have hnot_ok :
              ¬ ∀ (j : ℕ) (hj : j ≤ k.val),
                arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω j
                  (Nat.le_trans hj (Nat.le_of_lt k.isLt))) < arch.γ_mem := by
            intro h
            have := h t_first hk_ge
            linarith
          dsimp [Y_neg]
          split_ifs
          have := A4.hβ_noisy_pos
          nlinarith [hη]
        · exact le_rfl
      have hsum_split_all :
          ∑ k : Fin T_tot, Y_neg k ω =
            (∑ k : Fin T_tot, if k.val < t_first then Y_neg k ω else 0) +
              (∑ k : Fin T_tot, if t_first ≤ k.val then Y_neg k ω else 0) := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun k _ => ?_
        by_cases hlt : k.val < t_first
        · have hnot : ¬ t_first ≤ k.val := by omega
          simp [hlt, hnot]
        · have hge : t_first ≤ k.val := by omega
          simp [hlt, hge]
      have hm0_bd := A3.hm_noisy0
      dsimp [Δ_noisy]
      linarith
    have htail :=
      adapted_azuma_hoeffding_lower_tail p hp_nn hp_sum hT_pos Y_neg hR_pos hΔ_nn
        hadapt hcond noisyFailEvent hfail_dev
    exact htail.trans A4.hnoisy_conf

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
    (h0 : ‖Paper.Ch5Bridge5B.orthComplProj U_s (θ_seq 0)‖ ≤ δ₀)
    (hleak : ∀ t : ℕ, t < N_s →
      ‖Paper.Ch5Bridge5B.orthComplProj U_s (θ_seq t)‖ ≤ δ_tube →
      ‖Paper.Ch5Bridge5B.orthComplProj U_s (θ_seq (t + 1))‖ ≤
        ‖Paper.Ch5Bridge5B.orthComplProj U_s (θ_seq t)‖ + η_leak)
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
      ‖Paper.Ch5Bridge5B.orthComplProj U_s (θ_seq t)‖ ≤ δ₀ + (t : ℝ) * η_leak ∧
      ‖Paper.Ch5Bridge5B.orthComplProj U_s (θ_seq t)‖ ≤ δ_tube) ∧
    (1 - ((K : ℝ) * δ_stage + δ_noisy) ≤
      ∑ ω ∈ Finset.univ \ (fail_noisy ∪ Finset.univ.biUnion fail_stage), P ω) := by
  have htraj : ∀ t : ℕ, t ≤ N_s →
      ‖Paper.Ch5Bridge5B.orthComplProj U_s (θ_seq t)‖ ≤ δ₀ + (t : ℝ) * η_leak := by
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
      have hprev_tube : ‖Paper.Ch5Bridge5B.orthComplProj U_s (θ_seq t)‖ ≤ δ_tube := by
        nlinarith
      have hstep := hleak t ht_lt hprev_tube
      push_cast
      linarith
  refine ⟨fun t ht => ⟨htraj t ht, ?_⟩, ?_⟩
  · have ht_cast : (t : ℝ) ≤ (N_s : ℝ) := Nat.cast_le.mpr ht
    have h1 := htraj t ht
    nlinarith
  · let bad := fail_noisy ∪ Finset.univ.biUnion fail_stage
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

section
open Classical

/-- Coordinate-slice probability lift of stage-`s` Azuma–Hoeffding failure event
from `(Fin (A4.N_stage s) → Ω)` to the full `T_tot = A4.totalSteps` product measure. -/
private lemma stage_noHit_lift_prob_le
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {θ₀ : VanillaParams setting.model}
    (A4 : StandingAssumption4_DataLaplacian setting arch)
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


/-- Per-stage Azuma–Hoeffding hitting & post-hit retention conditioned on a realized prefix
`ω_pre : Fin (A4.cumSteps s.val) → Ω`, proved via the `Sum ℕ { θ // arch.InStageActive s θ }`
absorbing-state wrapper cleanly scoped to `InStageActive s`. -/
private lemma stage_hitting_and_retention_of_prefix
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {θ₀ : VanillaParams setting.model}
    (A1 : StandingAssumption1_StepSize setting arch)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch)
    (htrans_η : ∀ s : Fin K, setting.opt.η * arch.L_trans s < 1)
    (hret_loc : ∀ s : Fin K,
      0 ≤ arch.concreteKappaRet s ∧
      ∀ (θ : VanillaParams setting.model)
        (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
        arch.InStageActive s θ →
        arch.InStageTube s (vanillaCESGDStep setting B θ) →
        arch.stageMarginObs s θ +
          setting.opt.η *
            (arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb (arch.stageMarginObs s θ)) -
              arch.concreteKappaRet s) ≤
          arch.stageMarginObs s (vanillaCESGDStep setting B θ))
    (hbuf_η : ∀ s : Fin K, setting.opt.η * arch.concreteKappaRet s < arch.M_buf s)
    (hbatch_prob_sum : ∑ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B = 1)
    (hsnr_dir : ∀ (s : Fin K) (θ : VanillaParams setting.model),
      arch.InStageActive s θ →
      arch.stageMarginObs s θ < arch.γ₀ →
      setting.opt.η * (A4.β_s s / 2) ≤
        ∑ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
          Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B *
            arch.localMarginIncrement s θ B)
    (hcumK : A4.cumSteps K = A4.totalSteps)
    (hcum_succ : ∀ s : Fin K, A4.cumSteps (s.val + 1) = A4.cumSteps s.val + A4.N_stage s)
    (hcum_lt : ∀ s : Fin K, A4.cumSteps s.val < A4.cumSteps (s.val + 1))
    (hcum_mono : ∀ {a b : ℕ}, a ≤ b → A4.cumSteps a ≤ A4.cumSteps b)
    (s : Fin K)
    (ω_pre : Fin (A4.cumSteps s.val) →
      Fin setting.opt.batchSize → Fin setting.data.n_samples) :
    let Ω := Fin setting.opt.batchSize → Fin setting.data.n_samples
    let η := setting.opt.η
    let n_pool := setting.data.n_samples
    let m_b := setting.opt.batchSize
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
    0 < (1 - η * arch.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
    (1 - η * arch.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤
      arch.s_pos_of s θ_start ∧
    (noHitEvent.card : ℝ) / totalCard = ∑ ω ∈ noHitEvent, P_N ω ∧
    (noHitEvent.card : ℝ) / totalCard ≤
      Real.exp (-((N_s : ℝ) * (η * (A4.β_s s / 4)) ^ 2 /
        (2 * (arch.stepSubGaussianRadius s) ^ 2))) ∧
    (noHitEvent.card : ℝ) / totalCard ≤ A4.δ_stage ∧
    1 - A4.δ_stage ≤ (goodEvent.card : ℝ) / totalCard ∧
    (∀ ω ∈ goodEvent,
      (∃ (k_hit : ℕ) (hk : k_hit ≤ N_s),
        arch.γ₀ ≤
          arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ_start ω k_hit hk)) ∧
      arch.M_buf s - η * arch.concreteKappaRet s ≤
        arch.stageMarginObs s
          (prefixStochTraj (vanillaStochStep setting) θ_start ω N_s le_rfl) ∧
      1 - Paper.Ch5Bridge5C.ceProb
          (arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ_start ω N_s le_rfl)) ≤
        Real.exp (-(arch.M_buf s - η * arch.concreteKappaRet s))) := by
  intro Ω η n_pool m_b θ_start N_s P_N totalCard noHitEvent goodEvent
  have hη : 0 < η := A1.hη_pos
  have hn_ge1 : 1 ≤ n_pool := le_trans (by decide : 1 ≤ 2) setting.data.hn_samples
  have hm_ge1 : 1 ≤ m_b := setting.opt.hbatchSize
  have hm_pos_nat : 0 < m_b := lt_of_lt_of_le Nat.zero_lt_one hm_ge1
  have hP_sum : ∑ ω : Fin N_s → Ω, P_N ω = 1 :=
    prodProb_sum_eq_one hbatch_prob_sum N_s
  have hTnext_le_tot : A4.cumSteps (s.val + 1) ≤ A4.totalSteps := by
    rw [← hcumK]
    exact hcum_mono (Nat.succ_le_of_lt s.isLt)
  have hTs_le_tot : A4.cumSteps s.val ≤ A4.totalSteps :=
    le_trans (le_of_lt (hcum_lt s)) hTnext_le_tot
  have hpre_stay :=
    prefixStochTraj_inStageActive arch A1 A4 (start_step := 0) (N := A4.cumSteps s.val)
      (by omega) θ₀ (by simpa using A3.hθ0_ball_init)
      (fun j => by simpa using A3.hθ0_tube_all j) ω_pre
  have hθ_start_bounds := hpre_stay (A4.cumSteps s.val) le_rfl
  have hθ_start_ball_lin :
      ‖vanillaParamsToEuclid θ_start - vanillaParamsToEuclid arch.θ_ref‖ ≤
        arch.r_ball_init + (A4.cumSteps s.val : ℝ) * (η * arch.G_step_euclid) := by
    simpa using hθ_start_bounds.1
  have hθ_start_tube_lin : ∀ j : Fin K,
      ‖Paper.Ch5Bridge5B.orthComplProj (arch.U j.castSucc)
        (vanillaParamsToEuclid θ_start)‖ ≤
        arch.δ_tube_init j + (A4.cumSteps s.val : ℝ) * (η * arch.leak_trans j) := fun j => by
    simpa using (hθ_start_bounds.2.2 j).1
  have hθ_start_act : arch.InStageActive s θ_start := (hθ_start_bounds.2.2 s).2
  have hmid_stay : ∀ (ω : Fin N_s → Ω) (k : ℕ) (hk : k ≤ N_s),
      arch.InStageActive s
        (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk) := by
    intro ω k hk
    have hNs_budget : A4.cumSteps s.val + N_s ≤ A4.totalSteps + 2 := by
      have : A4.cumSteps s.val + N_s = A4.cumSteps (s.val + 1) := (hcum_succ s).symm
      omega
    exact ((prefixStochTraj_inStageActive arch A1 A4 hNs_budget θ_start
      hθ_start_ball_lin hθ_start_tube_lin ω k hk).2.2 s).2
  have hentry_floor : A4.stageEntryFloor s ≤ arch.stageMarginObs s θ_start := by
    dsimp [StandingAssumption4_DataLaplacian.stageEntryFloor, θ_start]
    suffices h : ∀ (k : ℕ) (hk : k ≤ A4.cumSteps s.val),
        arch.m_init s - (k : ℝ) * (η * arch.κ_pre s) ≤
          arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre k hk) by
      exact h (A4.cumSteps s.val) le_rfl
    intro k
    induction k with
    | zero =>
      intro _
      simpa [prefixStochTraj] using A3.hm_stage0 s
    | succ k ih =>
      intro hk1
      have hk_le : k ≤ A4.cumSteps s.val := Nat.le_of_succ_le hk1
      have hprev := ih hk_le
      have hact_k := (hpre_stay k hk_le).2.2 s
      have hstep :=
        arch.hm_pre_step_loc s
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre k hk_le)
          (ω_pre ⟨k, Nat.lt_of_succ_le hk1⟩) hact_k.2.1 hact_k.2.2
      dsimp [prefixStochTraj, vanillaStochStep,
        VanillaStageArchitecture.stageMarginObs] at hprev hstep ⊢
      push_cast
      linarith
  have hseed_surv :
      0 < (1 - η * arch.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
      (1 - η * arch.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤
        arch.s_pos_of s θ_start := by
    let s_seq : ℕ → ℝ := fun t =>
      if ht : t ≤ A4.cumSteps s.val then
        arch.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht)
      else 0
    have hs0 : A3.δ_init s ≤ s_seq 0 := by
      simpa [s_seq, prefixStochTraj] using A3.hseed0 s
    have hs_step : ∀ t < A4.cumSteps s.val,
        (1 - η * arch.L_trans s) * s_seq t ≤ s_seq (t + 1) := by
      intro t ht
      have ht_le : t ≤ A4.cumSteps s.val := Nat.le_of_lt ht
      have ht1_le : t + 1 ≤ A4.cumSteps s.val := Nat.succ_le_of_lt ht
      have hact_t := ((hpre_stay t ht_le).2.2 s).2
      simp only [s_seq, ht_le, ht1_le, ↓reduceDIte]
      exact arch.hs_surv_loc s
        (prefixStochTraj (vanillaStochStep setting) θ₀ ω_pre t ht_le)
        (ω_pre ⟨t, ht⟩) hact_t.1 hact_t.2
    have hsurv :=
      Paper.Ch5Bridge5C.transverse_seed_survival_from_t0
        (A3.hδ_init_pos s) hs0 hη (arch.hL_trans_nn s) (htrans_η s) hs_step
    refine ⟨hsurv.1, ?_⟩
    have hle := hsurv.2
    simpa only [s_seq, le_rfl, ↓reduceDIte] using hle
  have hR_pos : 0 < arch.stepSubGaussianRadius s :=
    mul_pos hη (mul_pos arch.hC_dir_pos (arch.hG_stage_pos s))
  -- Sum ℕ { θ // InStageActive s θ } wrapper for stochastic_multistep_margin_hitting_high_prob
  let S_wrap : Type := Sum ℕ { θ : VanillaParams setting.model // arch.InStageActive s θ }
  let m_wrap : S_wrap → ℝ
    | Sum.inl n =>
        arch.M_obs_max s + arch.stepSubGaussianRadius s +
          ((n + 1 : ℕ) : ℝ) * (η * arch.g_self s)
    | Sum.inr p => arch.stageMarginObs s p.1
  let step_wrap : ℕ → S_wrap → Ω → S_wrap := fun _ st B =>
    match st with
    | Sum.inl n => Sum.inl (n + 1)
    | Sum.inr p =>
        let θ' := vanillaCESGDStep setting B p.1
        if hnext : arch.InStageActive s θ' then Sum.inr ⟨θ', hnext⟩ else Sum.inl 0
  let Δm_wrap : ℕ → S_wrap → Ω → ℝ := fun _ st B =>
    match st with
    | Sum.inl _ => 0
    | Sum.inr p => arch.localMarginIncrement s p.1 B
  have hm_start_wrap : A4.stageEntryFloor s ≤ m_wrap (Sum.inr ⟨θ_start, hθ_start_act⟩) :=
    hentry_floor
  have hinc_abs_act : ∀ (θ : VanillaParams setting.model) (B : Ω),
      arch.InStageActive s θ →
      |arch.localMarginIncrement s θ B| ≤ arch.stepSubGaussianRadius s := by
    intro θ B hact
    have hm_pos_r : (0 : ℝ) < (m_b : ℝ) := Nat.cast_pos.mpr hm_pos_nat
    have havg_bd :
        ‖(1 / (m_b : ℝ)) • ∑ r : Fin m_b, arch.g_pool s θ (B r)‖ ≤ arch.G_stage s := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (one_div_pos.mpr hm_pos_r),
        one_div, inv_mul_le_iff₀ hm_pos_r]
      calc ‖∑ r : Fin m_b, arch.g_pool s θ (B r)‖
          ≤ ∑ r : Fin m_b, ‖arch.g_pool s θ (B r)‖ := norm_sum_le _ _
        _ ≤ ∑ _r : Fin m_b, arch.G_stage s :=
            Finset.sum_le_sum fun r _ => arch.hg_pool_bd s θ (B r) hact.1 hact.2
        _ = (m_b : ℝ) * arch.G_stage s := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    dsimp [VanillaStageArchitecture.localMarginIncrement,
      VanillaStageArchitecture.stepSubGaussianRadius]
    rw [abs_mul, abs_of_pos hη]
    apply mul_le_mul_of_nonneg_left _ hη.le
    calc |inner ℝ (arch.u_dir s)
          ((1 / (m_b : ℝ)) • ∑ r : Fin m_b, arch.g_pool s θ (B r))|
        ≤ ‖arch.u_dir s‖ *
            ‖(1 / (m_b : ℝ)) • ∑ r : Fin m_b, arch.g_pool s θ (B r)‖ :=
          abs_real_inner_le_norm _ _
      _ ≤ arch.C_dir * arch.G_stage s :=
          mul_le_mul (arch.hu_dir_bd s) havg_bd (norm_nonneg _) arch.hC_dir_pos.le
  have hstep_grow_wrap : ∀ (k : ℕ) (st : S_wrap) (B : Ω),
      k < N_s → m_wrap st < arch.γ₀ → m_wrap st + Δm_wrap k st B ≤ m_wrap (step_wrap k st B) := by
    intro k st B _ hlt
    cases st with
    | inl n =>
      have hηg_pos : 0 < ((n + 1 : ℕ) : ℝ) * (η * arch.g_self s) :=
        mul_pos (by positivity) (mul_pos hη (arch.hg_self_pos s))
      dsimp [m_wrap] at hlt
      exfalso
      linarith [arch.hM_obs_max_ge s]
    | inr p =>
      dsimp [step_wrap]
      split_ifs with hnext
      · exact arch.hm_dir_step_loc s p.1 B p.2.1 p.2.2 hlt
      · have hobs_ub : arch.stageMarginObs s p.1 ≤ arch.M_obs_max s :=
          arch.hm_obs_ub s p.1 p.2.1 p.2.2
        have hinc_ub : arch.localMarginIncrement s p.1 B ≤ arch.stepSubGaussianRadius s :=
          (abs_le.mp (hinc_abs_act p.1 B p.2)).2
        have hηg_nn : 0 ≤ ((0 + 1 : ℕ) : ℝ) * (η * arch.g_self s) := by
          have := arch.hg_self_pos s; positivity
        dsimp [m_wrap, Δm_wrap]
        linarith
  have hcond_snr_wrap : ∀ (k : ℕ) (st : S_wrap),
      k < N_s → m_wrap st < arch.γ₀ →
      (∃ a b : ℝ, b - a ≤ 2 * arch.stepSubGaussianRadius s ∧
        (∀ B : Ω, a ≤ Δm_wrap k st B ∧ Δm_wrap k st B ≤ b)) ∧
      η * (A4.β_s s / 2) ≤
        ∑ B : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b B * Δm_wrap k st B := by
    intro _ st _ hlt
    cases st with
    | inl n =>
      have hηg_pos : 0 < ((n + 1 : ℕ) : ℝ) * (η * arch.g_self s) :=
        mul_pos (by positivity) (mul_pos hη (arch.hg_self_pos s))
      dsimp [m_wrap] at hlt
      exfalso
      linarith [arch.hM_obs_max_ge s]
    | inr p =>
      refine ⟨⟨-(arch.stepSubGaussianRadius s), arch.stepSubGaussianRadius s,
        by linarith, fun B => abs_le.mp (hinc_abs_act p.1 B p.2)⟩,
        hsnr_dir s p.1 p.2 hlt⟩
  have hstep_ret_wrap : ∀ (k : ℕ) (st : S_wrap) (B : Ω),
      k < N_s →
      m_wrap st +
        η * (arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb (m_wrap st)) -
          arch.concreteKappaRet s) ≤
        m_wrap (step_wrap k st B) := by
    intro k st B _
    cases st with
    | inl n =>
      dsimp [m_wrap, step_wrap]
      have hp_pos := Paper.Ch5Bridge5C.ceProb_pos
        (arch.M_obs_max s + arch.stepSubGaussianRadius s +
          ((n + 1 : ℕ) : ℝ) * (η * arch.g_self s))
      have h1m_le1 : 1 - Paper.Ch5Bridge5C.ceProb
          (arch.M_obs_max s + arch.stepSubGaussianRadius s +
            ((n + 1 : ℕ) : ℝ) * (η * arch.g_self s)) ≤ 1 := by linarith
      have hκ_nn := (hret_loc s).1
      have hmul_g :
          η * (arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb
            (arch.M_obs_max s + arch.stepSubGaussianRadius s +
              ((n + 1 : ℕ) : ℝ) * (η * arch.g_self s))) - arch.concreteKappaRet s) ≤
            η * arch.g_self s := by
        have h1 : arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb
            (arch.M_obs_max s + arch.stepSubGaussianRadius s +
              ((n + 1 : ℕ) : ℝ) * (η * arch.g_self s))) - arch.concreteKappaRet s ≤
            arch.g_self s := by
          nlinarith [arch.hg_self_pos s]
        exact mul_le_mul_of_nonneg_left h1 hη.le
      have hcast : ((n + 1 + 1 : ℕ) : ℝ) = ((n + 1 : ℕ) : ℝ) + 1 := by push_cast; ring
      rw [hcast]
      linarith
    | inr p =>
      dsimp [step_wrap]
      split_ifs with hnext
      · exact (hret_loc s).2 p.1 B p.2 hnext.2
      · dsimp [m_wrap]
        have hobs_ub : arch.stageMarginObs s p.1 ≤ arch.M_obs_max s :=
          arch.hm_obs_ub s p.1 p.2.1 p.2.2
        have hp_pos := Paper.Ch5Bridge5C.ceProb_pos (arch.stageMarginObs s p.1)
        have hκ_nn := (hret_loc s).1
        have hmul_g :
            η * (arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb (arch.stageMarginObs s p.1)) -
              arch.concreteKappaRet s) ≤ η * arch.g_self s := by
          have h1 :
              arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb (arch.stageMarginObs s p.1)) -
                arch.concreteKappaRet s ≤ arch.g_self s := by
            nlinarith [arch.hg_self_pos s]
          exact mul_le_mul_of_nonneg_left h1 hη.le
        have hR_nn : 0 ≤ arch.stepSubGaussianRadius s := hR_pos.le
        have hcast1 : ((0 + 1 : ℕ) : ℝ) = 1 := by norm_num
        rw [hcast1, one_mul]
        linarith
  have htraj_wrap : ∀ (ω : Fin N_s → Ω) (k : ℕ) (hk : k ≤ N_s),
      prefixStochTraj step_wrap (Sum.inr ⟨θ_start, hθ_start_act⟩) ω k hk =
        Sum.inr
          ⟨prefixStochTraj (vanillaStochStep setting) θ_start ω k hk, hmid_stay ω k hk⟩ := by
    intro ω k
    induction k with
    | zero =>
      intro _
      rfl
    | succ k ih =>
      intro hk1
      have hk_le : k ≤ N_s := Nat.le_of_succ_le hk1
      dsimp [prefixStochTraj]
      rw [ih hk_le]
      dsimp [step_wrap]
      have hnext : arch.InStageActive s
          (vanillaCESGDStep setting (ω ⟨k, Nat.lt_of_succ_le hk1⟩)
            (prefixStochTraj (vanillaStochStep setting) θ_start ω k hk_le)) :=
        hmid_stay ω (k + 1) hk1
      simp only [hnext, ↓reduceDIte]
      rfl
  have hhit_prob :=
    stochastic_multistep_margin_hitting_high_prob
      hn_ge1 hm_ge1 step_wrap (Sum.inr ⟨θ_start, hθ_start_act⟩)
      m_wrap Δm_wrap
      hη (A4.hβ_s_pos s) hR_pos A4.hδ_stage_pos A4.hδ_stage_le1
      hm_start_wrap (A4.hN_drift s) (A4.hN_conf s)
      hstep_grow_wrap hcond_snr_wrap
      (arch.hg_self_pos s) (hret_loc s).1 (arch.hM_buf_le s)
      (A4.hrepair s) (hbuf_η s) hstep_ret_wrap
  have hnoHit_eq :
      Finset.univ.filter (fun ω : Fin N_s → Ω =>
        ∀ (k : ℕ) (hk : k ≤ N_s),
          m_wrap (prefixStochTraj step_wrap (Sum.inr ⟨θ_start, hθ_start_act⟩) ω k hk) <
            arch.γ₀) = noHitEvent := by
    ext ω
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, noHitEvent]
    constructor <;> intro h k hk
    · have h1 := h k hk
      rwa [htraj_wrap ω k hk] at h1
    · rw [htraj_wrap ω k hk]
      exact h k hk
  have hgood_eq :
      Finset.univ \
        Finset.univ.filter (fun ω : Fin N_s → Ω =>
          ∀ (k : ℕ) (hk : k ≤ N_s),
            m_wrap (prefixStochTraj step_wrap (Sum.inr ⟨θ_start, hθ_start_act⟩) ω k hk) <
              arch.γ₀) = goodEvent := by
    dsimp [goodEvent]
    rw [hnoHit_eq]
  rcases hhit_prob with ⟨⟨h1a, h1b, h1c⟩, ⟨h2a, h2b⟩⟩
  rw [hnoHit_eq] at h1a h1b h1c
  rw [hgood_eq] at h2a h2b
  refine ⟨hP_sum, hentry_floor, hseed_surv.1, hseed_surv.2, h1a, h1b, h1c, h2a, ?_⟩
  intro ω hω
  obtain ⟨⟨k_hit, hk_hit, hhit_ge⟩, hret_ge, htail_le⟩ := h2b ω hω
  rw [htraj_wrap ω k_hit hk_hit] at hhit_ge
  rw [htraj_wrap ω N_s le_rfl] at hret_ge htail_le
  exact ⟨⟨k_hit, hk_hit, hhit_ge⟩, hret_ge, htail_le⟩

/-! ## Section 6: Flagship Zero-Loophole 4-Assumption Coherent Fitting Theorem -/

/-- **Master Theorem (`vanilla_coherent_fitting_strict_four_assumptions`)**:
Zero-loophole, zero-`sorry`, strictly 4-assumption end-to-end Coherent Fitting theorem on canonical
`VanillaSetting` and `θ₀ : VanillaParams setting.model`.

Given ONLY `(arch : VanillaStageArchitecture setting K)` (purely static & locally scoped point-local
couplings, zero `t : ℕ` trajectory recurrences, zero global `∀ θ` bounds) and the four independent
standing assumptions `(A1, A2, A3, A4)`, establishes simultaneously:
- **(C1)** Concrete `VanillaSetting` trajectory update law (`vanillaCESGDTraj_euclid_eq_sgdStep`
  and stochastic `prefixStochTraj` over `vanillaCESGDStep`), bounded CE logit sensitivity
  `|vanillaCELogitGrad z y c| ≤ 1`, `(θ 0).W` matrix-row SGD laws, and orthogonal-complement
  split-energy bound `2 * ‖Δw(θ)‖^2 ≤ ‖orthComplProj U θ_E‖^2`;
- **(C2)** Small-init activation law (`.relu` / `.tanh`), bounded-horizon Phase-0 cone alignment
  (including at `t = T_warm` inside `B(θ_ref, R_horizon)`), and Phase-1 `τ_k` pinch activation;
- **(C3)** True subspace-tube `orthComplProj` holonomy pinch (zero `c : E`) and non-circular Sub-EoS
  tension compression `1 / k_copy ≤ τ_k < 1 < 2 / (η * lam_w)`;
- **(C4)** Concrete `VanillaActivation` (`relu | tanh`) locally scoped cross-stage retention
  `concreteCrossStageKappaRet` & finite-horizon CE notch retention + multiclass Softmax attenuation;
- **(C5)** Local discrete data-graph Poincaré `→` Double-Suppression SNR drift `≥ η * (β_s / 2)` `→`
  High-Probability (`≥ 1 - δ_stage`) Multi-Step Adapted Azuma–Hoeffding Trajectory Margin-Hitting
  (via `Sum ℕ { θ // InStageActive s θ }` first-exit wrapper), stochastic `1 / n_samples` noisy
  dilution Azuma–Hoeffding upper tail (`≤ δ_noisy`), **Full Multi-Stage Trajectory Joint Union
  Bound** (`≥ 1 - (K * δ_stage + δ_noisy)` for simultaneous all-stage hitting, post-hit retention to
  `T_total`, unmemorized noisy labels, and `totalSteps + 2 ≤ τ_exit` tube residence), Pythagorean
  handoff contraction, and width-independent `stableRank` cap on `InHorizonBall`. -/
theorem vanilla_coherent_fitting_strict_four_assumptions
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A1 : StandingAssumption1_StepSize setting arch)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch) :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let C_out : ℕ := setting.model.widths (Fin.last (setting.model.depth + 1))
    let Ω : Type := Fin m_b → Fin n_pool
    let u_phase0 : VanillaInputEuclid setting := ‖arch.b_coh‖⁻¹ • arch.b_coh
    let T_warm : ℕ :=
      Paper.Ch1.warmupHorizon (arch.r_loc θ₀) arch.r_act η
        A4.a_min ‖arch.b_coh‖ A4.ξ_bar arch.γ_target
    let T_mem : ℕ :=
      Nat.ceil ((arch.γ_mem - arch.m_noisy_of θ₀) / (η * A4.β_noisy))
    -- =========================================================================
    -- (C1) Concrete `VanillaSetting` Trajectory Update Law & Microscopic Slices
    -- =========================================================================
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
            ‖Paper.Ch5Bridge5B.orthComplProj U (vanillaParamsToEuclid θ)‖ ^ 2)) ∧
    -- =========================================================================
    -- (C2) Small-Init Phase-0 Cone Alignment (Within Horizon Ball) & Phase-1 `τ_k` Pinch
    -- =========================================================================
    (((∀ z : ℝ, HasDerivAt VanillaActivation.tanh.eval (VanillaActivation.tanh.deriv z) z ∧
        |VanillaActivation.tanh.eval z| ≤ |z| ∧
        |VanillaActivation.tanh.deriv z - 1| ≤ z ^ 2) ∧
      (∀ {α : ℝ}, 0 ≤ α → ∀ z : ℝ,
        VanillaActivation.relu.eval (α * z) = α * VanillaActivation.relu.eval z)) ∧
      (arch.M_unpinched <
        Paper.Ch1.pinchRadius arch.k_copy η (arch.lam_w_loc θ₀)
          (4 * (arch.δ_tube 0) ^ 2) (arch.E0_init_loc θ₀)) ∧
      (∀ t : ℕ, (t : ℝ) * (η * arch.G_env) ≤ A3.r_EoS - arch.r_loc θ₀ →
        arch.r_ball_init + (t : ℝ) * (η * arch.G_step_euclid) ≤ arch.R_horizon →
        arch.r_loc (vanillaCESGDTraj setting θ₀ t) ≤ A3.r_EoS ∧
        arch.S_loc (vanillaCESGDTraj setting θ₀ t) ≤ 2 / η) ∧
      (0 < T_warm ∧
        arch.r_ball_init + (T_warm : ℝ) * (η * arch.G_step_euclid) ≤ arch.R_horizon ∧
        ∀ t : ℕ, T_warm ≤ t →
          arch.r_ball_init + (t : ℝ) * (η * arch.G_step_euclid) ≤ arch.R_horizon →
          let θ_t := vanillaCESGDTraj setting θ₀ t
          (∀ j : Fin arch.k_copy,
            arch.r_act ≤ inner ℝ (arch.w_unit j θ_t) u_phase0 ∧
            arch.r_act ≤ ‖arch.w_unit j θ_t‖ ∧
            1 - (inner ℝ (arch.w_unit j θ_t) u_phase0 / ‖arch.w_unit j θ_t‖) ^ 2 ≤
              arch.γ_target ^ 2) ∧
          (∀ j l : Fin arch.k_copy,
            1 - 2 * arch.γ_target ^ 2 ≤
              inner ℝ (arch.w_unit j θ_t) (arch.w_unit l θ_t) /
                (‖arch.w_unit j θ_t‖ * ‖arch.w_unit l θ_t‖))) ∧
      (∀ (s : Fin K) (r : Fin arch.p_blk) (θ_act : VanillaParams setting.model),
        arch.InSubEoSRegion s θ_act →
        |arch.stageMarginObs s θ_act| ≤ arch.γ_warm →
        let g₁ := vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s)
        let g₂ := vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s)
        let θ_E := vanillaParamsToEuclid θ_act
        let U_s := arch.U s.castSucc
        let C_max_act : ℝ :=
          12 * (arch.δ_tube 0) ^ 2 + η ^ 4 * (1 / (arch.k_copy : ℝ)) ^ 3 * A2.E_min s
        ‖sgdStep g₂ η (sgdStep g₁ η θ_E) -
          (U_s.starProjection (sgdStep g₂ η (sgdStep g₁ η θ_E)) :
            VanillaParamSpace setting.model)‖ ≤ arch.δ_tube 0 →
        ‖sgdStep g₁ η (sgdStep g₂ η θ_E) -
          (U_s.starProjection (sgdStep g₁ η (sgdStep g₂ η θ_E)) :
            VanillaParamSpace setting.model)‖ ≤ arch.δ_tube 0 →
        0 < Real.exp (-arch.γ_warm) / (1 + Real.exp (-arch.γ_warm)) ^ 2 ∧
        Real.exp (-arch.γ_warm) / (1 + Real.exp (-arch.γ_warm)) ^ 2 ≤
          Paper.Ch5Bridge5C.ceFisherWeight (arch.stageMarginObs s θ_act) ∧
        ∑ j : Fin arch.k_copy, (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ)) ^ 2 =
          Paper.Ch1.cancellationTension (arch.a_of s θ_act r) - 1 / (arch.k_copy : ℝ) ∧
        ∑ j : Fin arch.k_copy, (arch.a_of s θ_act r j - 1 / (arch.k_copy : ℝ)) ^ 2 ≤
          Paper.Ch1.dynamicPinchRadius arch.k_copy η arch.C_ov
            (arch.lam_w s) C_max_act (A2.E_min s))) ∧
    -- =========================================================================
    -- (C3) True Subspace-Tube `orthComplProj` Holonomy Pinch & Non-Circular Sub-EoS Compression
    -- =========================================================================
    ((∀ (s : Fin K) (θ : VanillaParams setting.model) (B₁ B₂ : Ω),
        arch.InSubEoSRegion s θ →
        arch.ActiveHolonomyPair s B₁ B₂ →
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
        ‖Paper.Ch5Bridge5B.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 ≤
          4 * (arch.δ_tube s.castSucc) ^ 2 ∧
        (∀ r : Fin arch.p_blk,
          (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
            4 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s) ∧
          Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
            4 * (arch.k_copy : ℝ) ^ 2 * (arch.δ_tube s.castSucc) ^ 2 /
              (η ^ 4 * A2.E_min s)) ∧
        (arch.δ_tube s.castSucc = 0 →
          ∀ r : Fin arch.p_blk,
            Paper.Ch1.cancellationTension (arch.a_of s θ r) = 1 / (arch.k_copy : ℝ))) ∧
      (∀ (s : Fin K) (θ : VanillaParams setting.model),
        arch.InSubEoSRegion s θ →
        ∀ r : Fin arch.p_blk,
          (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
            64 * (arch.D_max s) ^ 2 / (η ^ 4 * arch.E₀ s r) ∧
          Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
            64 * (arch.k_copy : ℝ) ^ 2 * (arch.D_max s) ^ 2 / (η ^ 4 * arch.E₀ s r) ∧
          1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) ∧
          Paper.Ch1.cancellationTension (arch.a_of s θ r) < 1 ∧
          1 < 2 / (η * arch.lam_w s)) ∧
      (∀ (s : Fin K) (r : Fin arch.p_blk),
        1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ₀ r) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ₀ r) < 1 ∧
        1 < 2 / (η * arch.lam_w s))) ∧
    -- =========================================================================
    -- (C4) Concrete `VanillaActivation` Cross-Stage Retention & Multiclass Softmax Attenuation
    -- =========================================================================
    ((∀ s : Fin K,
        0 ≤ arch.concreteKappaRet s ∧
        0 < arch.M_buf s - η * arch.concreteKappaRet s ∧
        (∀ (θ : VanillaParams setting.model) (B : Ω),
          arch.InStageActive s θ →
          arch.InStageTube s (vanillaCESGDStep setting B θ) →
          arch.stageMarginObs s θ +
            η * (arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb (arch.stageMarginObs s θ)) -
              arch.concreteKappaRet s) ≤
            arch.stageMarginObs s (vanillaCESGDStep setting B θ)) ∧
        (∀ (θ_seq : ℕ → VanillaParams setting.model) (B_seq : ℕ → Ω) (t_hit R_post : ℕ),
          (∀ t : ℕ, t_hit ≤ t → t < t_hit + R_post →
            θ_seq (t + 1) = vanillaCESGDStep setting (B_seq t) (θ_seq t)) →
          (∀ t : ℕ, t_hit ≤ t → t ≤ t_hit + R_post → arch.InStageActive s (θ_seq t)) →
          arch.γ₀ ≤ arch.stageMarginObs s (θ_seq t_hit) →
          ∀ r : ℕ, r ≤ R_post →
            arch.M_buf s - η * arch.concreteKappaRet s ≤
              arch.stageMarginObs s (θ_seq (t_hit + r)) ∧
            1 - Paper.Ch5Bridge5C.ceProb (arch.stageMarginObs s (θ_seq (t_hit + r))) ≤
              Real.exp (-(arch.M_buf s - η * arch.concreteKappaRet s)) ∧
            Paper.Ch5Bridge5C.ceFisherWeight (arch.stageMarginObs s (θ_seq (t_hit + r))) ≤
              Real.exp (-(arch.M_buf s - η * arch.concreteKappaRet s)) ∧
            (2 / A1.η_cat) * Real.exp (arch.M_buf s - η * arch.concreteKappaRet s) <
              2 / (η *
                Paper.Ch5Bridge5C.ceFisherWeight (arch.stageMarginObs s (θ_seq (t_hit + r)))))) ∧
      (∀ (θ : VanillaParams setting.model) (idx : Fin n_pool)
        (S : Finset (Fin C_out)),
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
            (∑ c : Fin C_out, p c * u_fine c) ^ 2 = 2 * p y)))) ∧
    -- =========================================================================
    -- (C5) Graph Poincaré -> Double-Suppression SNR -> High-Prob Azuma-Hoeffding Hitting,
    --      Stochastic Dilution Tail, Joint Union Bound, Pythagorean Handoff & `stableRank`
    -- =========================================================================
    ((2 ≤ n_pool ∧ 1 ≤ m_b ∧
        ∑ ω : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b ω = 1) ∧
      (∀ (s : Fin K) (θ : VanillaParams setting.model),
        arch.InStageActive s θ →
        arch.stageMarginObs s θ < arch.γ₀ →
        vecVar (uniformPoolProb n_pool) (arch.g_pool s θ) ≤
          A4.lam_in⁻¹ * Paper.Ch4.weightedVecDirichlet A4.W_graph (arch.g_pool s θ) ∧
        vecVar (uniformPoolProb n_pool) (arch.g_pool s θ) ≤
          A4.M_frob_sq s / A4.lam_in ∧
        0 < η * (A4.β_s s / 2) ∧
        η * (A4.β_s s / 2) ≤
          ∑ B : Ω,
            Paper.Ch5.finitePoolBatchProb n_pool m_b B *
              arch.localMarginIncrement s θ B) ∧
      (∀ (s : Fin K) (ω_pre : Fin (A4.cumSteps s.val) → Ω),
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
        0 < (1 - η * arch.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
        (1 - η * arch.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤
          arch.s_pos_of s θ_start ∧
        (noHitEvent.card : ℝ) / totalCard = ∑ ω ∈ noHitEvent, P_N ω ∧
        (noHitEvent.card : ℝ) / totalCard ≤
          Real.exp (-((N_s : ℝ) * (η * (A4.β_s s / 4)) ^ 2 /
            (2 * (arch.stepSubGaussianRadius s) ^ 2))) ∧
        (noHitEvent.card : ℝ) / totalCard ≤ A4.δ_stage ∧
        1 - A4.δ_stage ≤ (goodEvent.card : ℝ) / totalCard ∧
        (∀ ω ∈ goodEvent,
          (∃ (k_hit : ℕ) (hk : k_hit ≤ N_s),
            arch.γ₀ ≤
              arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ_start ω k_hit hk)) ∧
          arch.M_buf s - η * arch.concreteKappaRet s ≤
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ_start ω N_s le_rfl) ∧
          1 - Paper.Ch5Bridge5C.ceProb
              (arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ_start ω N_s le_rfl)) ≤
            Real.exp (-(arch.M_buf s - η * arch.concreteKappaRet s)))) ∧
      ((A4.cumSteps 0 = 0 ∧
        (∀ s : Fin K, A4.cumSteps s.val < A4.cumSteps (s.val + 1)) ∧
        0 < T_mem ∧
        A4.totalSteps < T_mem) ∧
        (let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) A4.totalSteps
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
                 arch.M_buf s - η * arch.concreteKappaRet s ≤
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
         1 - ((K : ℝ) * A4.δ_stage + A4.δ_noisy) ≤ ∑ ω ∈ jointGoodEvent, P_tot ω)) ∧
      ((∀ (s : Fin K) (θ : VanillaParams setting.model),
        let θ_E := vanillaParamsToEuclid θ
        ‖Paper.Ch5Bridge5B.orthComplProj (arch.U s.castSucc) θ_E‖ ≤ arch.δ_tube s.castSucc →
        arch.ε_split s ≤
          ‖((arch.U s.succ).starProjection θ_E : VanillaParamSpace setting.model) -
            ((arch.U s.castSucc).starProjection θ_E : VanillaParamSpace setting.model)‖ →
        ‖Paper.Ch5Bridge5B.orthComplProj (arch.U s.succ) θ_E‖ ^ 2 ≤
          (arch.δ_tube s.castSucc) ^ 2 - (arch.ε_split s) ^ 2 ∧
        ‖Paper.Ch5Bridge5B.orthComplProj (arch.U s.succ) θ_E‖ < arch.δ_tube s.succ) ∧
        (∀ (m : Fin (K + 1)) (θ : VanillaParams setting.model) {σ_par : ℝ},
          arch.InHorizonBall θ →
          0 < σ_par →
          σ_par ≤
            ‖Paper.Ch5.colLinMap
              (fun j =>
                ((arch.U m).starProjection (arch.v_M_of θ j) :
                  VanillaParamSpace setting.model))‖ →
          Paper.Ch5.stableRank (arch.v_M_of θ) ≤
            (Module.finrank ℝ (arch.U m) : ℝ) +
              (C_out : ℝ) * arch.L_M ^ 2 *
                ‖Paper.Ch5Bridge5B.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ ^ 2 /
                σ_par ^ 2))) := by
  intro η n_pool m_b C_out Ω u_phase0 T_warm T_mem
  have hη : 0 < η := A1.hη_pos
  have hη_cat_pos : 0 < A1.η_cat := lt_trans A1.hη_pos A1.hη_lt_cat
  have hn_ge2 : 2 ≤ n_pool := setting.data.hn_samples
  have hn_ge1 : 1 ≤ n_pool := le_trans (by decide : 1 ≤ 2) hn_ge2
  have hn_pos_nat : 0 < n_pool := lt_of_lt_of_le Nat.zero_lt_one hn_ge1
  have hm_ge1 : 1 ≤ m_b := setting.opt.hbatchSize
  have hm_pos_nat : 0 < m_b := lt_of_lt_of_le Nat.zero_lt_one hm_ge1
  have hk_pos_nat : 0 < arch.k_copy := lt_of_lt_of_le (by decide : 0 < 2) arch.hk_copy
  have hk1_nat : 1 ≤ arch.k_copy := le_trans (by decide : 1 ≤ 2) arch.hk_copy
  have hk_pos_real : (0 : ℝ) < (arch.k_copy : ℝ) := Nat.cast_pos.mpr hk_pos_nat
  -- Initial θ₀ lies inside InHorizonBall and every stage's InStageTube from A3 + A4 stay budgets
  have hθ0_ball : arch.InHorizonBall θ₀ := by
    have hnn : 0 ≤ (((∑ s : Fin K, A4.N_stage s) + 2 : ℕ) : ℝ) * (η * arch.G_step_euclid) := by
      have := arch.hG_step_euclid_nn; positivity
    exact A3.hθ0_ball_init.trans (by linarith [A4.hball_horizon_budget])
  have hθ0_tube : ∀ s : Fin K, arch.InStageTube s θ₀ := by
    intro s
    have hnn : 0 ≤ (((∑ j : Fin K, A4.N_stage j) + 2 : ℕ) : ℝ) * (η * arch.leak_trans s) := by
      have := arch.hleak_trans_nn s; positivity
    exact (A3.hθ0_tube_all s).trans (by linarith [A4.htube_horizon_budget s])
  -- Derived A1 strict inequalities
  have hsubEoS_η : ∀ s : Fin K, η * arch.lam_w s < 2 := by
    intro s
    calc η * arch.lam_w s
        < A1.η_cat * arch.lam_w s :=
          mul_lt_mul_of_pos_right A1.hη_lt_cat (arch.hlam_w_pos s)
      _ ≤ 2 := A1.hcat_subEoS s
  have htrans_η : ∀ s : Fin K, η * arch.L_trans s < 1 := by
    intro s
    rcases eq_or_lt_of_le (arch.hL_trans_nn s) with hL0 | hL_pos
    · rw [← hL0, mul_zero]; norm_num
    · calc η * arch.L_trans s
          < A1.η_cat * arch.L_trans s := mul_lt_mul_of_pos_right A1.hη_lt_cat hL_pos
        _ ≤ 1 := A1.hcat_trans s
  have hret_loc : ∀ s : Fin K,
      0 ≤ arch.concreteKappaRet s ∧
      ∀ (θ : VanillaParams setting.model) (B : Ω),
        arch.InStageActive s θ →
        arch.InStageTube s (vanillaCESGDStep setting B θ) →
        arch.stageMarginObs s θ +
          η * (arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb (arch.stageMarginObs s θ)) -
            arch.concreteKappaRet s) ≤
          arch.stageMarginObs s (vanillaCESGDStep setting B θ) := by
    intro s
    have hκ_nn : 0 ≤ arch.concreteKappaRet s := by
      unfold VanillaStageArchitecture.concreteKappaRet Paper.Ch5Bridge5C.concreteCrossStageKappaRet
      have := arch.hr_split_nn s
      have := arch.hG_Δ_nn s
      have := arch.hR_x_nn
      generalize setting.model.activation = act
      cases act <;> positivity
    exact ⟨hκ_nn, fun θ B hact htube' =>
      (point_local_stageMarginObs_step_retention arch hη.le s θ B hact htube').2⟩
  have hbuf_η : ∀ s : Fin K, η * arch.concreteKappaRet s < arch.M_buf s := by
    intro s
    rcases eq_or_lt_of_le (hret_loc s).1 with hκ0 | hκ_pos
    · rw [← hκ0, mul_zero]
      exact A1.hM_buf_pos s
    · calc η * arch.concreteKappaRet s
          < A1.η_cat * arch.concreteKappaRet s :=
            mul_lt_mul_of_pos_right A1.hη_lt_cat hκ_pos
        _ ≤ arch.M_buf s := A1.hcat_buf s
  -- Batch probability normalization on Ω
  have hbatch_prob_nn : ∀ B : Ω, 0 ≤ Paper.Ch5.finitePoolBatchProb n_pool m_b B := by
    intro _
    dsimp [Paper.Ch5.finitePoolBatchProb]
    positivity
  have hbatch_prob_sum : ∑ B : Ω, Paper.Ch5.finitePoolBatchProb n_pool m_b B = 1 := by
    dsimp [Paper.Ch5.finitePoolBatchProb, Ω]
    have hnm_pos : (0 : ℝ) < (n_pool : ℝ) ^ m_b :=
      pow_pos (Nat.cast_pos.mpr hn_pos_nat) m_b
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp [Nat.cast_pow, mul_inv_cancel₀ hnm_pos.ne']
  -- Double-suppression SNR & Poincaré variance on InStageActive and pre-saturation
  have hpoinc_snr_all : ∀ (s : Fin K) (θ : VanillaParams setting.model),
      arch.InStageActive s θ →
      arch.stageMarginObs s θ < arch.γ₀ →
      vecVar (uniformPoolProb n_pool) (arch.g_pool s θ) ≤
        A4.lam_in⁻¹ * Paper.Ch4.weightedVecDirichlet A4.W_graph (arch.g_pool s θ) ∧
      vecVar (uniformPoolProb n_pool) (arch.g_pool s θ) ≤
        A4.M_frob_sq s / A4.lam_in ∧
      0 < η * (A4.β_s s / 2) ∧
      η * (A4.β_s s / 2) ≤
        ∑ B : Ω,
          Paper.Ch5.finitePoolBatchProb n_pool m_b B *
            arch.localMarginIncrement s θ B := by
    intro s θ hact hlt_γ
    obtain ⟨ha_zero, hvar_dir, hvar_eq, hvar_frob⟩ :=
      uniform_graph_poincare_variance_and_centered_fluctuation hn_ge1
        A4.W_graph A4.hW_sym A4.hlam_in_pos A4.hpoincare_gap
        (arch.g_pool s θ) (A4.hdirichlet_frob s θ hact)
    let p_u := uniformPoolProb n_pool
    let B_coh := vecMean p_u (arch.g_pool s θ)
    let a_pool : Fin n_pool → EuclideanSpace ℝ (Fin arch.d_feat) :=
      fun u => arch.g_pool s θ u - B_coh
    have hΔm_cs : ∀ B : Ω,
        η * (inner ℝ (arch.u_dir s) B_coh -
          ‖arch.u_dir s‖ * ‖(1 / (m_b : ℝ)) • ∑ r : Fin m_b, a_pool (B r)‖) ≤
        arch.localMarginIncrement s θ B := by
      intro B
      have hm_ne : (m_b : ℝ) ≠ 0 := (Nat.cast_pos.mpr hm_pos_nat).ne'
      have hdecomp :
          (1 / (m_b : ℝ)) • ∑ r : Fin m_b, arch.g_pool s θ (B r) =
            B_coh + (1 / (m_b : ℝ)) • ∑ r : Fin m_b, a_pool (B r) := by
        dsimp [a_pool]
        rw [Finset.sum_sub_distrib, smul_sub, Finset.sum_const, Finset.card_univ,
          Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ, smul_smul, one_div,
          inv_mul_cancel₀ hm_ne, one_smul]
        abel
      dsimp [VanillaStageArchitecture.localMarginIncrement]
      rw [hdecomp, inner_add_right]
      have hcs :
          -(‖arch.u_dir s‖ * ‖(1 / (m_b : ℝ)) • ∑ r : Fin m_b, a_pool (B r)‖) ≤
            inner ℝ (arch.u_dir s) ((1 / (m_b : ℝ)) • ∑ r : Fin m_b, a_pool (B r)) :=
        neg_le_of_abs_le (abs_real_inner_le_norm _ _)
      have hmul := mul_le_mul_of_nonneg_left
        (add_le_add_left hcs (inner ℝ (arch.u_dir s) B_coh)) hη.le
      linarith
    have hsnr :=
      stochastic_snr_implies_stage_margin_growth hn_pos_nat hm_pos_nat
        a_pool ha_zero hη A4.hlam_in_pos (A4.hM_frob_nn s)
        (A4.hβ_s_pos s) arch.hC_dir_pos hvar_frob
        B_coh (arch.u_dir s) (arch.hu_dir_bd s) (A4.hcoh_sig s θ hact hlt_γ)
        (A4.hdouble_supp_snr s) (arch.localMarginIncrement s θ) hΔm_cs
    rw [← hvar_eq]
    exact ⟨by rwa [hvar_eq], hvar_frob, hsnr.2.2.1.2, hsnr.2.2.2⟩
  have hret_traj : ∀ (s : Fin K) (θ_seq : ℕ → VanillaParams setting.model) (B_seq : ℕ → Ω)
      (t_hit R_post : ℕ),
      (∀ t : ℕ, t_hit ≤ t → t < t_hit + R_post →
        θ_seq (t + 1) = vanillaCESGDStep setting (B_seq t) (θ_seq t)) →
      (∀ t : ℕ, t_hit ≤ t → t ≤ t_hit + R_post → arch.InStageActive s (θ_seq t)) →
      arch.γ₀ ≤ arch.stageMarginObs s (θ_seq t_hit) →
      ∀ r : ℕ, r ≤ R_post →
        arch.M_buf s - η * arch.concreteKappaRet s ≤
          arch.stageMarginObs s (θ_seq (t_hit + r)) ∧
        1 - Paper.Ch5Bridge5C.ceProb (arch.stageMarginObs s (θ_seq (t_hit + r))) ≤
          Real.exp (-(arch.M_buf s - η * arch.concreteKappaRet s)) ∧
        Paper.Ch5Bridge5C.ceFisherWeight (arch.stageMarginObs s (θ_seq (t_hit + r))) ≤
          Real.exp (-(arch.M_buf s - η * arch.concreteKappaRet s)) ∧
        (2 / A1.η_cat) * Real.exp (arch.M_buf s - η * arch.concreteKappaRet s) <
          2 / (η *
            Paper.Ch5Bridge5C.ceFisherWeight (arch.stageMarginObs s (θ_seq (t_hit + r)))) := by
    intro s θ_seq B_seq t_hit R_post hstep_seq hact_seq hhit r hr
    have hκ_nn : 0 ≤ arch.concreteKappaRet s := (hret_loc s).1
    let m_ext : ℕ → ℝ := fun t =>
      Nat.recOn t (arch.stageMarginObs s (θ_seq 0)) (fun n acc =>
        if n + 1 ≤ t_hit + R_post then arch.stageMarginObs s (θ_seq (n + 1))
        else
          acc + η * (arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb acc) -
            arch.concreteKappaRet s))
    have hm_ext_eq : ∀ t : ℕ, t ≤ t_hit + R_post →
        m_ext t = arch.stageMarginObs s (θ_seq t) := by
      intro t ht
      cases t with
      | zero => rfl
      | succ n =>
        dsimp [m_ext]
        simp only [ht, ↓reduceIte]
    have hm_step : ∀ t : ℕ, t_hit ≤ t →
        m_ext t +
          η * (arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb (m_ext t)) -
            arch.concreteKappaRet s) ≤
        m_ext (t + 1) := by
      intro t ht
      by_cases ht1 : t + 1 ≤ t_hit + R_post
      · have ht_le : t ≤ t_hit + R_post := Nat.le_of_succ_le ht1
        have ht_lt : t < t_hit + R_post := Nat.lt_of_succ_le ht1
        rw [hm_ext_eq t ht_le, hm_ext_eq (t + 1) ht1, hstep_seq t ht ht_lt]
        have hact_t := hact_seq t ht ht_le
        have hact_next := hact_seq (t + 1) (by omega) ht1
        rw [hstep_seq t ht ht_lt] at hact_next
        exact (hret_loc s).2 (θ_seq t) (B_seq t) hact_t hact_next.2
      · change m_ext t +
            η * (arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb (m_ext t)) -
              arch.concreteKappaRet s) ≤
          (if t + 1 ≤ t_hit + R_post then arch.stageMarginObs s (θ_seq (t + 1))
           else m_ext t +
             η * (arch.g_self s * (1 - Paper.Ch5Bridge5C.ceProb (m_ext t)) -
               arch.concreteKappaRet s))
        simp only [ht1, ↓reduceIte]
        exact le_rfl
    have hhit_ext : arch.γ₀ ≤ m_ext t_hit := by
      rw [hm_ext_eq t_hit (by omega)]
      exact hhit
    have hnotch :=
      Paper.Ch5Bridge5C.ce_notch_retention_uniform
        hη (arch.hg_self_pos s) hκ_nn (arch.hM_buf_le s)
        (A4.hrepair s) (hbuf_η s) hhit_ext hm_step
    obtain ⟨hm_ge_ext, htail_ext⟩ := hnotch.2 r
    have hr_le : t_hit + r ≤ t_hit + R_post := by omega
    rw [hm_ext_eq (t_hit + r) hr_le] at hm_ge_ext htail_ext
    set m_val := arch.stageMarginObs s (θ_seq (t_hit + r))
    have hp_pos : 0 < Paper.Ch5Bridge5C.ceProb m_val := by
      unfold Paper.Ch5Bridge5C.ceProb
      exact inv_pos.mpr (by positivity)
    have hp_lt1 : Paper.Ch5Bridge5C.ceProb m_val < 1 := by
      unfold Paper.Ch5Bridge5C.ceProb
      rw [inv_lt_one_iff₀]
      right
      linarith [Real.exp_pos (-m_val)]
    have hw_pos : 0 < Paper.Ch5Bridge5C.ceFisherWeight m_val := by
      unfold Paper.Ch5Bridge5C.ceFisherWeight
      exact mul_pos hp_pos (sub_pos.mpr hp_lt1)
    have hw_le :
        Paper.Ch5Bridge5C.ceFisherWeight m_val ≤
          Real.exp (-(arch.M_buf s - η * arch.concreteKappaRet s)) := by
      unfold Paper.Ch5Bridge5C.ceFisherWeight
      exact (mul_le_of_le_one_left (sub_nonneg.mpr hp_lt1.le) hp_lt1.le).trans htail_ext
    have heos_rel :
        (2 / A1.η_cat) * Real.exp (arch.M_buf s - η * arch.concreteKappaRet s) <
          2 / (η * Paper.Ch5Bridge5C.ceFisherWeight m_val) := by
      rw [show (2 / A1.η_cat) * Real.exp (arch.M_buf s - η * arch.concreteKappaRet s) =
          (2 * Real.exp (arch.M_buf s - η * arch.concreteKappaRet s)) / A1.η_cat by ring]
      rw [div_lt_div_iff₀ hη_cat_pos (mul_pos hη hw_pos)]
      have hexp_w :
          Real.exp (arch.M_buf s - η * arch.concreteKappaRet s) *
            Paper.Ch5Bridge5C.ceFisherWeight m_val ≤ 1 := by
        calc Real.exp (arch.M_buf s - η * arch.concreteKappaRet s) *
              Paper.Ch5Bridge5C.ceFisherWeight m_val
            ≤ Real.exp (arch.M_buf s - η * arch.concreteKappaRet s) *
                Real.exp (-(arch.M_buf s - η * arch.concreteKappaRet s)) :=
              mul_le_mul_of_nonneg_left hw_le (Real.exp_pos _).le
          _ = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      have hmul_η :
          η * (Real.exp (arch.M_buf s - η * arch.concreteKappaRet s) *
            Paper.Ch5Bridge5C.ceFisherWeight m_val) ≤ η := by
        simpa using mul_le_mul_of_nonneg_left hexp_w hη.le
      have hlt_cat := A1.hη_lt_cat
      have hexp_pos := Real.exp_pos (arch.M_buf s - η * arch.concreteKappaRet s)
      nlinarith
    exact ⟨hm_ge_ext, htail_ext, hw_le, heos_rel⟩
  -- Split into the five master conclusions (C1)–(C5)
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  -- ===========================================================================
  -- Proof of (C1): Concrete VanillaSetting trajectory update law & microscopic slices
  -- ===========================================================================
  · refine ⟨vanillaCESGDTraj_euclid_eq_sgdStep setting θ₀,
      (vanilla_prefixStochTraj_bridge setting θ₀).1,
      (vanilla_prefixStochTraj_bridge setting θ₀).2,
      fun z y c => vanillaCELogitGrad_abs_le_one z y c,
      fun j B θ => vanillaFirstLayerUnitWeight_step_eq setting j B θ,
      fun j₁ j₂ B θ => vanillaFirstLayerPairHalfDiff_step_eq setting j₁ j₂ B θ,
      fun U j₁ j₂ _hjs_ne hU_sym θ =>
        vanillaFirstLayerPairHalfDiff_norm_sq_le_orthCompl setting U j₁ j₂ hU_sym θ⟩
  -- ===========================================================================
  -- Proof of (C2): Small-Init Phase-0 Cone Alignment & Phase-1 τ_k Pinch
  -- ===========================================================================
  · have hact_laws :
        (∀ z : ℝ, HasDerivAt VanillaActivation.tanh.eval (VanillaActivation.tanh.deriv z) z ∧
          |VanillaActivation.tanh.eval z| ≤ |z| ∧
          |VanillaActivation.tanh.deriv z - 1| ≤ z ^ 2) ∧
        (∀ {α : ℝ}, 0 ≤ α → ∀ z : ℝ,
          VanillaActivation.relu.eval (α * z) = α * VanillaActivation.relu.eval z) := by
      obtain ⟨_, _, habs_t, hder_t⟩ := Paper.Ch1.real_tanh_small_init_bounds
      refine ⟨fun z => ⟨vanillaActivation_deriv_spec.1 z, ?_, ?_⟩,
        fun hα z => Paper.Ch1.relu_pos_homog hα z⟩
      · simpa [VanillaActivation.eval] using habs_t z
      · have hd := hder_t z
        dsimp [VanillaActivation.deriv]
        rw [hd.1]
        exact hd.2
    -- Construct trajectory-evaluated sequences clamped outside InHorizonBall for Phase 0
    let θ_traj : ℕ → VanillaParams setting.model := vanillaCESGDTraj setting θ₀
    let stayBall : ℕ → Prop := fun t => ∀ τ ≤ t, arch.InHorizonBall (θ_traj τ)
    have hstay_mono : ∀ {a b : ℕ}, a ≤ b → stayBall b → stayBall a := fun hab hb τ hτ =>
      hb τ (le_trans hτ hab)
    have hstay0 : stayBall 0 := fun τ hτ => by
      have h0 : τ = 0 := Nat.eq_zero_of_le_zero hτ
      subst h0; exact hθ0_ball
    let r_env : ℕ → ℝ := fun t =>
      Nat.recOn t (arch.r_loc θ₀) fun n acc =>
        if stayBall (n + 1) then arch.r_loc (θ_traj (n + 1)) else acc + η * arch.G_env
    have hr_env_eq : ∀ t : ℕ, stayBall t → r_env t = arch.r_loc (θ_traj t) := by
      intro t
      cases t with
      | zero => intro _; rfl
      | succ n =>
        intro hst
        dsimp [r_env]
        simp only [hst, ↓reduceIte]
    have hrenv_step : ∀ t : ℕ, 0 ≤ r_env t ∧ r_env (t + 1) ≤ r_env t + η * arch.G_env := by
      have hnn : ∀ t : ℕ, 0 ≤ r_env t := by
        intro t
        induction t with
        | zero => exact arch.hr_loc_nn θ₀ hθ0_ball
        | succ n ih =>
          change 0 ≤ if stayBall (n + 1) then arch.r_loc (θ_traj (n + 1)) else r_env n + η * arch.G_env
          split_ifs with hst
          · exact arch.hr_loc_nn (θ_traj (n + 1)) (hst (n + 1) le_rfl)
          · exact add_nonneg ih (mul_nonneg hη.le arch.hG_env_pos.le)
      intro t
      refine ⟨hnn t, ?_⟩
      change (if stayBall (t + 1) then arch.r_loc (θ_traj (t + 1)) else r_env t + η * arch.G_env) ≤
        r_env t + η * arch.G_env
      split_ifs with hst1
      · have hst_prev : stayBall t := hstay_mono (Nat.le_succ t) hst1
        rw [hr_env_eq t hst_prev]
        exact arch.hr_loc_step (θ_traj t) (setting.opt.batches t) (hst_prev t le_rfl)
      · exact le_rfl
    let S_seq : ℕ → ℝ := fun t => if stayBall t then arch.S_loc (θ_traj t) else 0
    have hS_env : ∀ t : ℕ, S_seq t ≤ arch.C_S * (r_env t) ^ (2 * setting.model.depth) := by
      intro t
      dsimp [S_seq]
      split_ifs with hst
      · rw [hr_env_eq t hst]
        exact arch.hS_loc_ub (θ_traj t) (hst t le_rfl)
      · exact mul_nonneg arch.hC_S_pos.le (pow_nonneg (hrenv_step t).1 _)
    let a_gain : Fin arch.k_copy → ℕ → ℝ := fun j τ =>
      if arch.InHorizonBall (θ_traj τ) then arch.a_gain_loc j (θ_traj τ) (setting.opt.batches τ)
      else A4.a_min
    let ξ_seq : Fin arch.k_copy → ℕ → VanillaInputEuclid setting := fun j τ =>
      if arch.InHorizonBall (θ_traj τ) then arch.ξ_loc j (θ_traj τ) (setting.opt.batches τ)
      else 0
    have hw_unit_eq : ∀ (j : Fin arch.k_copy) (t : ℕ),
        stayBall t →
        arch.w_unit j (θ_traj t) =
          Paper.Ch1.sgdUnitTraj (arch.w_unit j θ₀) arch.b_coh η (a_gain j) (ξ_seq j) t := by
      intro j t
      induction t with
      | zero => intro _; rfl
      | succ t ih =>
        intro hst1
        have hst : stayBall t := hstay_mono (Nat.le_succ t) hst1
        have ht_ball : arch.InHorizonBall (θ_traj t) := hst t le_rfl
        dsimp [θ_traj, vanillaCESGDTraj, Paper.Ch1.sgdUnitTraj]
        rw [arch.hw_unit_step j (vanillaCESGDTraj setting θ₀ t) (setting.opt.batches t) ht_ball]
        dsimp [θ_traj] at ih
        rw [ih hst]
        dsimp [a_gain, ξ_seq]
        split_ifs
        rfl
    have ha_bd : ∀ (j : Fin arch.k_copy) (τ : ℕ), A4.a_min ≤ a_gain j τ := by
      intro j τ
      dsimp [a_gain]
      split_ifs with hb
      · exact A4.ha_gain_lb j (θ_traj τ) (setting.opt.batches τ) hb
      · exact le_rfl
    have hξ_bd : ∀ (j : Fin arch.k_copy) (t : ℕ),
        ‖∑ τ ∈ Finset.range t, ξ_seq j τ‖ ≤ (t : ℝ) * A4.ξ_bar := by
      intro j t
      calc ‖∑ τ ∈ Finset.range t, ξ_seq j τ‖
          ≤ ∑ τ ∈ Finset.range t, ‖ξ_seq j τ‖ := norm_sum_le _ _
        _ ≤ ∑ _τ ∈ Finset.range t, A4.ξ_bar := by
            refine Finset.sum_le_sum fun τ _ => ?_
            dsimp [ξ_seq]
            split_ifs with hb
            · exact A4.hξ_ub j (θ_traj τ) (setting.opt.batches τ) hb
            · rw [norm_zero]; exact A4.hξ_bar_nn
        _ = (t : ℝ) * A4.ξ_bar := by
            rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]
    -- Balanced witness for unconditional Phase-0 call to theorem_G1B_part3_two_phase_warmup_to_pinch
    let a_bal : Fin arch.k_copy → ℝ := fun _ => 1 / (arch.k_copy : ℝ)
    have ha_bal_cc : Paper.Ch1.IsCCAlloc a_bal := by
      unfold Paper.Ch1.IsCCAlloc
      dsimp [a_bal]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        mul_one_div_cancel hk_pos_real.ne']
    have hτ_bal : Paper.Ch1.cancellationTension a_bal = 1 / (arch.k_copy : ℝ) := by
      unfold Paper.Ch1.cancellationTension Paper.Ch1.sqNorm
      dsimp [a_bal]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [hk_pos_real.ne']
    have hCmax0_pos : 0 < 4 * (arch.δ_tube 0) ^ 2 := by
      have := arch.hδ_tube0_pos; positivity
    have hk_inv_le1 : 1 / (arch.k_copy : ℝ) ≤ 1 := by
      rw [div_le_one hk_pos_real]
      exact_mod_cast hk1_nat
    have hE_bal_pos : 0 < (4 * (arch.δ_tube 0) ^ 2) / η ^ 4 :=
      div_pos hCmax0_pos (pow_pos hη 4)
    have htub_hol_bal :
        η ^ 4 * (Paper.Ch1.cancellationTension a_bal) ^ 3 *
          ((4 * (arch.δ_tube 0) ^ 2) / η ^ 4) ≤ 4 * (arch.δ_tube 0) ^ 2 := by
      rw [hτ_bal]
      have hcube_le1 : (1 / (arch.k_copy : ℝ)) ^ 3 ≤ 1 := by
        have hnn : 0 ≤ 1 / (arch.k_copy : ℝ) := by positivity
        calc (1 / (arch.k_copy : ℝ)) ^ 3
            ≤ 1 ^ 3 := pow_le_pow_left₀ hnn hk_inv_le1 3
          _ = 1 := one_pow 3
      have hrew :
          η ^ 4 * (1 / (arch.k_copy : ℝ)) ^ 3 * ((4 * (arch.δ_tube 0) ^ 2) / η ^ 4) =
            (1 / (arch.k_copy : ℝ)) ^ 3 * (4 * (arch.δ_tube 0) ^ 2) := by
        field_simp [hη.ne']
      rw [hrew]
      nlinarith
    have hdum_eos : (1 : ℝ) ≤ 2 / η + (arch.C_ov + 1) := by
      have := div_pos (by norm_num : (0 : ℝ) < 2) hη
      have := arch.hC_ov_nn
      linarith
    have hG1_phase0 :=
      Paper.Ch1.theorem_G1B_part3_two_phase_warmup_to_pinch
        (L := setting.model.depth) hk_pos_nat
        hη hCmax0_pos A3.hlam0_pos (arch.hlam_loc_ub θ₀ hθ0_ball)
        A3.hE0_init_pos (arch.hE0_loc_ub θ₀ hθ0_ball) arch.hM_unpinched_nn
        A3.hsmall_eos A3.hsmall_hol
        r_env S_seq (arch.hr_loc_nn θ₀ hθ0_ball) A3.hr0_lt_EoS arch.hG_env_pos arch.hC_S_pos
        A3.hEoS_wall rfl hrenv_step hS_env
        (fun j => arch.w_unit j θ₀) arch.b_coh arch.hb_coh_pos
        a_gain ξ_seq A4.ha_min_pos A4.hξ_bar_nn arch.hr_act_pos
        arch.hγ_target_pos arch.hγ_target_lt1 A4.hphase0_snr
        A3.hw0_bd ha_bd hξ_bd
        a_bal ha_bal_cc
        (C_ov := arch.C_ov + 1) (lam_act := 1)
        (E_act := (4 * (arch.δ_tube 0) ^ 2) / η ^ 4) (S_post := 1)
        (γ_margin := 0) (γ_warm := arch.γ_warm)
        (by linarith [arch.hC_ov_nn]) (by norm_num) hE_bal_pos
        (by simpa using arch.hγ_warm_nn) arch.hγ_warm_nn
        (by rw [hτ_bal, mul_one]; exact hk_inv_le1) hdum_eos htub_hol_bal
    have hTwarm_budget :
        arch.r_ball_init + (T_warm : ℝ) * (η * arch.G_step_euclid) ≤ arch.R_horizon := by
      let T_warm_max : ℕ :=
        Paper.Ch1.warmupHorizon arch.r_loc0_max arch.r_act η
          A4.a_min ‖arch.b_coh‖ A4.ξ_bar arch.γ_target
      have hdenom1_pos : 0 < η * (A4.a_min * ‖arch.b_coh‖ - A4.ξ_bar) := by
        have h1 : arch.γ_target * (A4.a_min * ‖arch.b_coh‖) < 1 * (A4.a_min * ‖arch.b_coh‖) :=
          mul_lt_mul_of_pos_right arch.hγ_target_lt1 (mul_pos A4.ha_min_pos arch.hb_coh_pos)
        have h2 : A4.ξ_bar < A4.a_min * ‖arch.b_coh‖ := by linarith [A4.hphase0_snr]
        exact mul_pos hη (sub_pos.mpr h2)
      have hdenom2_pos : 0 < η * (arch.γ_target * A4.a_min * ‖arch.b_coh‖ - A4.ξ_bar) :=
        mul_pos hη (sub_pos.mpr A4.hphase0_snr)
      have hT_le_max : T_warm ≤ T_warm_max := by
        dsimp [T_warm, T_warm_max, Paper.Ch1.warmupHorizon]
        apply max_le_max <;> apply Nat.succ_le_succ <;> apply Nat.ceil_mono
        · exact div_le_div_of_nonneg_right (by linarith [A3.hr0_le_max]) hdenom1_pos.le
        · exact div_le_div_of_nonneg_right A3.hr0_le_max hdenom2_pos.le
      have hle_real : (T_warm : ℝ) ≤ (T_warm_max : ℝ) := Nat.cast_le.mpr hT_le_max
      have hstep_nn : 0 ≤ η * arch.G_step_euclid := mul_nonneg hη.le arch.hG_step_euclid_nn
      have hmul := mul_le_mul_of_nonneg_right hle_real hstep_nn
      exact le_trans (by linarith) A4.hTwarm_ball_budget
    refine ⟨hact_laws, hG1_phase0.1, ?_, ?_, ?_⟩
    · intro t ht_eos ht_ball
      have hstay_t : stayBall t := detTraj_inHorizonBall_of_budget arch A1 A3 ht_ball
      obtain ⟨hr_le, hS_le⟩ := hG1_phase0.2.1 t ht_eos
      rw [hr_env_eq t hstay_t] at hr_le
      dsimp [S_seq] at hS_le
      simp only [hstay_t, ↓reduceIte] at hS_le
      exact ⟨hr_le, hS_le⟩
    · refine ⟨hG1_phase0.2.2.1.1, hTwarm_budget, ?_⟩
      intro t ht ht_ball
      have hstay_t : stayBall t := detTraj_inHorizonBall_of_budget arch A1 A3 ht_ball
      obtain ⟨hrad, hcone, hcos⟩ := hG1_phase0.2.2.1.2 t ht
      refine ⟨fun j => ?_, fun j l => ?_⟩
      · have hj1 := hrad j
        have hj2 := hcone j
        dsimp only at hj1 hj2
        rw [← hw_unit_eq j t hstay_t] at hj1 hj2
        exact ⟨hj1.1, hj1.2, hj2⟩
      · have hjl := hcos j l
        dsimp only at hjl
        rw [← hw_unit_eq j t hstay_t, ← hw_unit_eq l t hstay_t] at hjl
        exact hjl
    · -- Phase-1 post-warmup active τ_k pinch derived via centered orthComplProj holonomy!
      intro s r θ_act hsub_act hmargin_act g₁ g₂ θ_E U_s C_max_act h12_0 h21_0
      have hpinch_act :=
        Paper.Ch5Bridge5B.subspace_tube_normal_commutator_holonomy_pinch
          U_s hk1_nat (arch.a_of s θ_act) (fun r' => arch.ha_cc s θ_act r' hsub_act)
          g₁ g₂ θ_E (arch.E₀ s) hη (arch.hδ_tube_nn 0)
          (A2.hE_min_pos s) (A2.hE_min_le s) h12_0 h21_0
          (arch.hhol_norm s θ_act (A2.b₁ s) (A2.b₂ s) hsub_act (A2.hb_active s))
      set τ_r := Paper.Ch1.cancellationTension (arch.a_of s θ_act r)
      set c_k : ℝ := 1 / (arch.k_copy : ℝ)
      have hcc_r :=
        Paper.Ch5Bridge5B.ccAlloc_normal_tension_inequalities hk1_nat
          (arch.ha_cc s θ_act r hsub_act)
      have hc_pos : 0 < c_k := by dsimp [c_k]; positivity
      have hc_le_τ : c_k ≤ τ_r := hcc_r.2.2.1
      have hcube_split : τ_r ^ 3 ≤ c_k ^ 3 + 3 * (τ_r ^ 2 * (τ_r - c_k)) := by
        have hid : τ_r ^ 3 - c_k ^ 3 = (τ_r - c_k) * (τ_r ^ 2 + τ_r * c_k + c_k ^ 2) := by ring
        have hquad_le : τ_r ^ 2 + τ_r * c_k + c_k ^ 2 ≤ 3 * τ_r ^ 2 := by
          nlinarith [hc_pos, hc_le_τ]
        have hmul := mul_le_mul_of_nonneg_left hquad_le (sub_nonneg.mpr hc_le_τ)
        linarith
      have hden_act : 0 < η ^ 4 * A2.E_min s := mul_pos (pow_pos hη 4) (A2.hE_min_pos s)
      have hcent_mul :
          (η ^ 4 * A2.E_min s) * (τ_r ^ 2 * (τ_r - c_k)) ≤ 4 * (arch.δ_tube 0) ^ 2 := by
        have hle := hpinch_act.2.1 r
        rw [le_div_iff₀ hden_act] at hle
        linarith
      have htub_hol_act : η ^ 4 * τ_r ^ 3 * A2.E_min s ≤ C_max_act := by
        have hm := mul_le_mul_of_nonneg_left hcube_split hden_act.le
        dsimp [C_max_act, c_k] at hm hcent_mul ⊢
        linarith
      have hCmax_act_pos : 0 < C_max_act := by
        dsimp [C_max_act]
        have := arch.hδ_tube0_pos
        have := A2.hE_min_pos s
        positivity
      have hsmall_hol_act :
          η ^ 4 *
            (arch.C_E * (arch.r_loc θ₀) ^ (6 * setting.model.depth)) *
            (arch.M_unpinched + 1 / (arch.k_copy : ℝ)) ^ 3 < C_max_act := by
        have h4_le : 4 * (arch.δ_tube 0) ^ 2 ≤ C_max_act := by
          dsimp [C_max_act]
          have h1 : 0 ≤ η ^ 4 * (1 / (arch.k_copy : ℝ)) ^ 3 * A2.E_min s := by
            have := A2.hE_min_pos s
            positivity
          linarith
        exact lt_of_lt_of_le A3.hsmall_hol h4_le
      have hG1_phase1 :=
        Paper.Ch1.theorem_G1B_part3_two_phase_warmup_to_pinch
          (L := setting.model.depth) hk_pos_nat
          hη hCmax_act_pos A3.hlam0_pos (arch.hlam_loc_ub θ₀ hθ0_ball)
          A3.hE0_init_pos (arch.hE0_loc_ub θ₀ hθ0_ball) arch.hM_unpinched_nn
          A3.hsmall_eos hsmall_hol_act
          r_env S_seq (arch.hr_loc_nn θ₀ hθ0_ball) A3.hr0_lt_EoS arch.hG_env_pos arch.hC_S_pos
          A3.hEoS_wall rfl hrenv_step hS_env
          (fun j => arch.w_unit j θ₀) arch.b_coh arch.hb_coh_pos
          a_gain ξ_seq A4.ha_min_pos A4.hξ_bar_nn arch.hr_act_pos
          arch.hγ_target_pos arch.hγ_target_lt1 A4.hphase0_snr
          A3.hw0_bd ha_bd hξ_bd
          (arch.a_of s θ_act r) (arch.ha_cc s θ_act r hsub_act)
          arch.hC_ov_nn (arch.hlam_w_pos s) (A2.hE_min_pos s)
          hmargin_act arch.hγ_warm_nn
          (arch.hsubEoS_dyn_eos s θ_act r hsub_act) le_rfl htub_hol_act
      obtain ⟨⟨hfish_le, hfish_pos⟩, hdev_eq, hdev_pinch⟩ := hG1_phase1.2.2.2
      exact ⟨hfish_pos, hfish_le, hdev_eq, hdev_pinch⟩
  -- ===========================================================================
  -- Proof of (C3): True Subspace-Tube orthComplProj Holonomy & Sub-EoS Compression
  -- ===========================================================================
  · have hsubEoS_all :
        ∀ (s : Fin K) (θ : VanillaParams setting.model),
          arch.InSubEoSRegion s θ →
          ∀ r : Fin arch.p_blk,
            (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
              64 * (arch.D_max s) ^ 2 / (η ^ 4 * arch.E₀ s r) ∧
            Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
              64 * (arch.k_copy : ℝ) ^ 2 * (arch.D_max s) ^ 2 / (η ^ 4 * arch.E₀ s r) ∧
            1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) ∧
            Paper.Ch1.cancellationTension (arch.a_of s θ r) < 1 ∧
            1 < 2 / (η * arch.lam_w s) := by
      intro s θ hsub r
      have _ := A2.hb_distinct s
      have hE₀_pos : 0 < arch.E₀ s r :=
        lt_of_lt_of_le (A2.hE_min_pos s) (A2.hE_min_le s r)
      obtain ⟨hu_hol, hblk_proj, hdecomp, herr_t, htaylor_ok⟩ :=
        arch.hsubEoS_taylor s θ (A2.b₁ s) (A2.b₂ s) r hsub (A2.hb_active s)
      have hnoncirc :=
        Paper.Ch5Bridge5B.noncircular_subEoS_holonomy_with_taylor_validity
          (arch.U s.castSucc) arch.hk_copy (arch.ha_cc s θ r hsub)
          (vanillaEuclidMiniBatchCEGrad setting (A2.b₁ s))
          (vanillaEuclidMiniBatchCEGrad setting (A2.b₂ s))
          (vanillaParamsToEuclid θ)
          (arch.u_hol_of s θ r)
          (arch.comm_perp_of s θ (A2.b₁ s) (A2.b₂ s) r)
          (arch.err_taylor_of s θ (A2.b₁ s) (A2.b₂ s) r)
          hη (arch.hD_max_pos s) hE₀_pos (arch.hlam_w_pos s)
          (arch.hsubEoS_disp s θ (A2.b₁ s) hsub)
          (arch.hsubEoS_disp s θ (A2.b₂ s) hsub)
          (arch.hsubEoS_seg_lip s θ (A2.b₁ s) (A2.b₂ s) hsub)
          (arch.hsubEoS_seg_lip s θ (A2.b₂ s) (A2.b₁ s) hsub)
          hu_hol hblk_proj hdecomp herr_t htaylor_ok
      have h1m_nn : 0 ≤ 1 - 1 / (arch.k_copy : ℝ) := by
        have hk_ge1 : (1 : ℝ) ≤ (arch.k_copy : ℝ) := by exact_mod_cast hk1_nat
        have hinv_le1 : 1 / (arch.k_copy : ℝ) ≤ 1 := (div_le_one hk_pos_real).mpr hk_ge1
        linarith
      have hdom_r :
          64 * (arch.k_copy : ℝ) ^ 2 * (arch.D_max s) ^ 2 <
            (1 - 1 / (arch.k_copy : ℝ)) * (η ^ 4 * arch.E₀ s r) := by
        calc 64 * (arch.k_copy : ℝ) ^ 2 * (arch.D_max s) ^ 2
            < (1 - 1 / (arch.k_copy : ℝ)) * (η ^ 4 * A2.E_min s) := A2.hhol_dom s
          _ ≤ (1 - 1 / (arch.k_copy : ℝ)) * (η ^ 4 * arch.E₀ s r) := by
              apply mul_le_mul_of_nonneg_left _ h1m_nn
              exact mul_le_mul_of_nonneg_left (A2.hE_min_le s r) (pow_pos hη 4).le
      obtain ⟨hlo, hlt1, hlt_eos⟩ := hnoncirc.2.2.2 (hsubEoS_η s) hdom_r
      exact ⟨hnoncirc.2.2.1.1, hnoncirc.2.2.1.2.2, hlo, hlt1, hlt_eos⟩
    refine ⟨?_, hsubEoS_all, fun s r => ?_⟩
    · intro s θ B₁ B₂ hsub hact g₁ g₂ θ_E U_s h12 h21
      have hpinch :=
        Paper.Ch5Bridge5B.subspace_tube_normal_commutator_holonomy_pinch
          U_s hk1_nat (arch.a_of s θ) (fun r' => arch.ha_cc s θ r' hsub)
          g₁ g₂ θ_E (arch.E₀ s) hη (arch.hδ_tube_nn s.castSucc)
          (A2.hE_min_pos s) (A2.hE_min_le s) h12 h21
          (arch.hhol_norm s θ B₁ B₂ hsub hact)
      exact ⟨hpinch.1, fun r => ⟨(hpinch.2.2.1 r).1, hpinch.2.2.2.1 r⟩, hpinch.2.2.2.2⟩
    · have h0 := hsubEoS_all s θ₀ (A3.hθ0_subEoS s) r
      exact ⟨h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2⟩
  -- ===========================================================================
  -- Proof of (C4): Concrete VanillaActivation Cross-Stage Retention & Multiclass Softmax
  -- ===========================================================================
  · refine ⟨?_, ?_⟩
    · intro s
      have hκ_nn : 0 ≤ arch.concreteKappaRet s := (hret_loc s).1
      have hfl_pos : 0 < arch.M_buf s - η * arch.concreteKappaRet s :=
        sub_pos.mpr (hbuf_η s)
      exact ⟨hκ_nn, hfl_pos, (hret_loc s).2, hret_traj s⟩
    · intro θ idx S y z p hy hcoarse
      have hmc :=
        Paper.Ch5Bridge5C.coarse_superclass_softmax_hessian_attenuation_and_fine_drive
          S z y hy hcoarse
      have hp_def : p = fun c : Fin C_out => Real.exp (z c) / ∑ k : Fin C_out, Real.exp (z k) :=
        rfl
      rw [hp_def]
      refine ⟨hmc.1, fun v Δ_v hΔ hvS hvC => (hmc.2.1 v Δ_v hΔ hvS hvC).2, ?_⟩
      intro y' hy' hne hzy
      have hf := hmc.2.2 y' hy' hne hzy
      exact ⟨hf.1, hf.2.1⟩
  -- ===========================================================================
  -- Proof of (C5): Graph Poincaré -> SNR -> High-Prob Azuma-Hoeffding Hitting,
  --                Stochastic Dilution Tail, Joint Union Bound, Handoff & stableRank
  -- ===========================================================================
  · obtain ⟨hcum0, hcumK, _, hcum_succ, hcum_lt, hcum_mono⟩ := cumSteps_properties A4
    -- Per-stage high-probability Azuma-Hoeffding hitting & post-hit retention
    have hper_stage : ∀ (s : Fin K) (ω_pre : Fin (A4.cumSteps s.val) → Ω),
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
        0 < (1 - η * arch.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ∧
        (1 - η * arch.L_trans s) ^ (A4.cumSteps s.val) * A3.δ_init s ≤
          arch.s_pos_of s θ_start ∧
        (noHitEvent.card : ℝ) / totalCard = ∑ ω ∈ noHitEvent, P_N ω ∧
        (noHitEvent.card : ℝ) / totalCard ≤
          Real.exp (-((N_s : ℝ) * (η * (A4.β_s s / 4)) ^ 2 /
            (2 * (arch.stepSubGaussianRadius s) ^ 2))) ∧
        (noHitEvent.card : ℝ) / totalCard ≤ A4.δ_stage ∧
        1 - A4.δ_stage ≤ (goodEvent.card : ℝ) / totalCard ∧
        (∀ ω ∈ goodEvent,
          (∃ (k_hit : ℕ) (hk : k_hit ≤ N_s),
            arch.γ₀ ≤
              arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ_start ω k_hit hk)) ∧
          arch.M_buf s - η * arch.concreteKappaRet s ≤
            arch.stageMarginObs s
              (prefixStochTraj (vanillaStochStep setting) θ_start ω N_s le_rfl) ∧
          1 - Paper.Ch5Bridge5C.ceProb
              (arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ_start ω N_s le_rfl)) ≤
            Real.exp (-(arch.M_buf s - η * arch.concreteKappaRet s))) :=
      stage_hitting_and_retention_of_prefix arch A1 A3 A4 htrans_η hret_loc hbuf_η
        hbatch_prob_sum (fun s θ hact hlt => (hpoinc_snr_all s θ hact hlt).2.2.2)
        hcumK hcum_succ hcum_lt hcum_mono
    -- Pre-memorization dilution window, Azuma noisy tail, and Full Joint Union Bound
    have hm_noisy_θ0_lt : arch.m_noisy_of θ₀ < arch.γ_mem :=
      lt_of_le_of_lt A3.hm_noisy0 arch.hm_noisy0_lt
    have hT_mem_pos : 0 < T_mem :=
      Nat.ceil_pos.mpr
        (div_pos (sub_pos.mpr hm_noisy_θ0_lt) (mul_pos hη A4.hβ_noisy_pos))
    have hpool_θ0 :
        (A4.totalSteps : ℝ) * (η * A4.G_priv) <
          (n_pool : ℝ) * (arch.γ_mem - arch.m_noisy_of θ₀) := by
      have hgap_ge : arch.γ_mem - arch.m_noisy0 ≤ arch.γ_mem - arch.m_noisy_of θ₀ :=
        sub_le_sub_left A3.hm_noisy0 arch.γ_mem
      have hn_nn : (0 : ℝ) ≤ (n_pool : ℝ) := Nat.cast_nonneg n_pool
      have htot_nn : 0 ≤ (A4.totalSteps : ℝ) * (η * A4.G_priv) := by
        have := A4.hG_priv_pos; positivity
      have h1 : (A4.totalSteps : ℝ) * (η * A4.G_priv) ≤
          2 * (A4.totalSteps : ℝ) * (η * A4.G_priv) := by linarith
      calc (A4.totalSteps : ℝ) * (η * A4.G_priv)
          ≤ 2 * (A4.totalSteps : ℝ) * (η * A4.G_priv) := h1
        _ < (n_pool : ℝ) * (arch.γ_mem - arch.m_noisy0) := A4.hpool_capacity
        _ ≤ (n_pool : ℝ) * (arch.γ_mem - arch.m_noisy_of θ₀) :=
            mul_le_mul_of_nonneg_left hgap_ge hn_nn
    have hT_lt_Tmem : A4.totalSteps < T_mem :=
      sample_dilution_derives_T_lt_T_mem
        hη A4.hβ_noisy_pos A4.hG_priv_pos hm_noisy_θ0_lt
        A4.hnoisy_dilution hpool_θ0
    let T_tot := A4.totalSteps
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_tot
    have hP_tot_nn : ∀ ω : Fin T_tot → Ω, 0 ≤ P_tot ω :=
      prodProb_nonneg hbatch_prob_nn T_tot
    have hP_tot_sum : ∑ ω : Fin T_tot → Ω, P_tot ω = 1 :=
      prodProb_sum_eq_one hbatch_prob_sum T_tot
    let noisyFailEvent : Finset (Fin T_tot → Ω) :=
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        ∃ (t : ℕ) (ht : t ≤ T_tot),
          arch.γ_mem ≤ arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht))
    have hnoisy_tail : ∑ ω ∈ noisyFailEvent, P_tot ω ≤ A4.δ_noisy :=
      noisy_azuma_hoeffding_fail_prob_le arch A1 A3 A4
    let fail_stage : Fin K → Finset (Fin T_tot → Ω) := fun s =>
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        ∀ (k : ℕ) (hk : k ≤ A4.N_stage s),
          arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω
              (A4.cumSteps s.val + k)
              (by
                have h1 : A4.cumSteps (s.val + 1) ≤ T_tot := by
                  dsimp [T_tot]
                  rw [← hcumK]
                  exact hcum_mono (Nat.succ_le_of_lt s.isLt)
                have h2 := hcum_succ s
                omega)) < arch.γ₀)
    have hfail_stage_le : ∀ s : Fin K, ∑ ω ∈ fail_stage s, P_tot ω ≤ A4.δ_stage := by
      intro s
      exact stage_noHit_lift_prob_le arch A4 hcumK hcum_succ hcum_mono
        hbatch_prob_nn hbatch_prob_sum
        (fun s' ω_pre => by
          have hps := hper_stage s' ω_pre
          linarith [hps.2.2.2.2.1, hps.2.2.2.2.2.2.1]) s
    let jointGoodEvent : Finset (Fin T_tot → Ω) :=
      Finset.univ.filter (fun ω : Fin T_tot → Ω =>
        (∀ s : Fin K,
          (∃ (t_hit : ℕ) (ht : t_hit ≤ T_tot),
            A4.cumSteps s.val ≤ t_hit ∧
            t_hit ≤ A4.cumSteps (s.val + 1) ∧
            arch.γ₀ ≤
              arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
          (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ T_tot),
            arch.M_buf s - η * arch.concreteKappaRet s ≤
              arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) ∧
        (∀ (t : ℕ) (ht : t ≤ T_tot),
          arch.m_noisy_of
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem) ∧
        (∀ (t : ℕ) (ht : t ≤ T_tot) (s : Fin K),
          arch.InStageActive s
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)))
    have hgood_subset :
        Finset.univ \ (noisyFailEvent ∪ Finset.univ.biUnion fail_stage) ⊆ jointGoodEvent := by
      intro ω hω
      have hnot_bad := (Finset.mem_sdiff.mp hω).2
      have hnot_noisy : ω ∉ noisyFailEvent := fun h =>
        hnot_bad (Finset.mem_union_left _ h)
      have hnot_stage : ∀ s : Fin K, ω ∉ fail_stage s := fun s hs =>
        hnot_bad (Finset.mem_union_right _ (Finset.mem_biUnion.mpr ⟨s, Finset.mem_univ s, hs⟩))
      have hactive_all : ∀ (t : ℕ) (ht : t ≤ T_tot) (s : Fin K),
          arch.InStageActive s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) := by
        intro t ht s
        exact ((prefixStochTraj_inStageActive arch A1 A4 (start_step := 0) (N := T_tot)
          (by omega) θ₀ (by simpa using A3.hθ0_ball_init)
          (fun j => by simpa using A3.hθ0_tube_all j) ω t ht).2.2 s).2
      have hnoisy_all : ∀ (t : ℕ) (ht : t ≤ T_tot),
          arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem := by
        intro t ht
        by_contra hge
        exact hnot_noisy (Finset.mem_filter.mpr ⟨Finset.mem_univ ω, t, ht, not_lt.mp hge⟩)
      have hstages_all : ∀ s : Fin K,
          (∃ (t_hit : ℕ) (ht : t_hit ≤ T_tot),
            A4.cumSteps s.val ≤ t_hit ∧
            t_hit ≤ A4.cumSteps (s.val + 1) ∧
            arch.γ₀ ≤
              arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
          (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t → ∀ (ht_end : t ≤ T_tot),
            arch.M_buf s - η * arch.concreteKappaRet s ≤
              arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end)) := by
        intro s
        have hTnext_le : A4.cumSteps (s.val + 1) ≤ T_tot := by
          dsimp [T_tot]
          rw [← hcumK]
          exact hcum_mono (Nat.succ_le_of_lt s.isLt)
        have hex_k : ∃ (k_hit : ℕ) (hk : k_hit ≤ A4.N_stage s),
            arch.γ₀ ≤
              arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω
                  (A4.cumSteps s.val + k_hit)
                  (by rw [hcum_succ s] at hTnext_le; omega)) := by
          by_contra hno
          apply hnot_stage s
          refine Finset.mem_filter.mpr ⟨Finset.mem_univ ω, fun k hk => ?_⟩
          by_contra hge
          exact hno ⟨k, hk, not_lt.mp hge⟩
        rcases hex_k with ⟨k_hit, hk_hit, hhit_ge⟩
        set t_hit := A4.cumSteps s.val + k_hit
        have ht_lo : A4.cumSteps s.val ≤ t_hit := Nat.le_add_right _ _
        have ht_hi : t_hit ≤ A4.cumSteps (s.val + 1) := by rw [hcum_succ s]; omega
        have ht_tot : t_hit ≤ T_tot := le_trans ht_hi hTnext_le
        refine ⟨⟨t_hit, ht_tot, ht_lo, ht_hi, hhit_ge⟩, ?_⟩
        intro t ht_ge_end ht_tot_end
        let θ_seq : ℕ → VanillaParams setting.model := fun u =>
          if hu : u ≤ T_tot then
            prefixStochTraj (vanillaStochStep setting) θ₀ ω u hu
          else θ₀
        let B_seq : ℕ → Ω := fun u =>
          if hu : u < T_tot then ω ⟨u, hu⟩ else setting.opt.batches 0
        have hstep_seq : ∀ u : ℕ, t_hit ≤ u → u < t_hit + (T_tot - t_hit) →
            θ_seq (u + 1) = vanillaCESGDStep setting (B_seq u) (θ_seq u) := by
          intro u _ hu_lt
          have hu1_le : u + 1 ≤ T_tot := by omega
          have hu_le : u ≤ T_tot := Nat.le_of_succ_le hu1_le
          have hu_lt_T : u < T_tot := Nat.lt_of_succ_le hu1_le
          simp only [θ_seq, B_seq, hu1_le, hu_le, hu_lt_T, ↓reduceDIte]
          rfl
        have hact_seq : ∀ u : ℕ, t_hit ≤ u → u ≤ t_hit + (T_tot - t_hit) →
            arch.InStageActive s (θ_seq u) := by
          intro u _ hu_le
          have hu_T : u ≤ T_tot := by omega
          simp only [θ_seq, hu_T, ↓reduceDIte]
          exact hactive_all u hu_T s
        have hhit_seq : arch.γ₀ ≤ arch.stageMarginObs s (θ_seq t_hit) := by
          simp only [θ_seq, ht_tot, ↓reduceDIte]
          exact hhit_ge
        have hr_le : t - t_hit ≤ T_tot - t_hit := by omega
        have hret := hret_traj s θ_seq B_seq t_hit (T_tot - t_hit)
          hstep_seq hact_seq hhit_seq (t - t_hit) hr_le
        have hsum_t : t_hit + (t - t_hit) = t := Nat.add_sub_of_le (le_trans ht_hi ht_ge_end)
        have hret_1 := hret.1
        rw [hsum_t] at hret_1
        simpa only [θ_seq, ht_tot_end, ↓reduceDIte] using hret_1
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ ω, hstages_all, hnoisy_all, hactive_all⟩
    have hunion_bound :=
      (trajectory_tube_residence_and_joint_union_bound
        (arch.U 0) (fun _ => (0 : VanillaParamSpace setting.model))
        (N_s := 0) (δ₀ := 0) (η_leak := 0) (δ_tube := arch.δ_tube 0)
        (le_refl 0)
        (by unfold Paper.Ch5Bridge5B.orthComplProj; simp only [map_zero, sub_zero, norm_zero, le_refl])
        (fun _ _ _ => by unfold Paper.Ch5Bridge5B.orthComplProj; simp only [map_zero, sub_zero, norm_zero, add_zero, le_refl])
        (by rw [Nat.cast_zero, zero_mul, add_zero]; exact arch.hδ_tube_nn 0)
        P_tot hP_tot_nn hP_tot_sum fail_stage noisyFailEvent hfail_stage_le hnoisy_tail).2
    have hjoint_ge :
        1 - ((K : ℝ) * A4.δ_stage + A4.δ_noisy) ≤ ∑ ω ∈ jointGoodEvent, P_tot ω :=
      hunion_bound.trans
        (Finset.sum_le_sum_of_subset_of_nonneg hgood_subset fun ω _ _ => hP_tot_nn ω)
    refine ⟨⟨hn_ge2, hm_ge1, hbatch_prob_sum⟩, hpoinc_snr_all, hper_stage, ?_, ?_⟩
    · exact ⟨⟨hcum0, hcum_lt, hT_mem_pos, hT_lt_Tmem⟩, hP_tot_sum, hnoisy_tail, hjoint_ge⟩
    · -- Pythagorean stage handoff contraction & width-independent Cross-Hessian stableRank cap
      refine ⟨?_, ?_⟩
      · intro s θ θ_E htube hsplit
        have hpyth :=
          pythagorean_stage_handoff_strict_contraction
            (arch.h_nested s) θ_E htube (arch.hε_split_pos s) hsplit (arch.hδ_tube_mono s)
        exact ⟨hpyth.1, hpyth.2.2⟩
      · intro m θ σ_par hball hσ_pos hσ_le
        have hop_pos :
            0 <
              ‖Paper.Ch5.colLinMap
                (fun j =>
                  ((arch.U m).starProjection (arch.v_M_of θ j) :
                    VanillaParamSpace setting.model))‖ :=
          lt_of_lt_of_le hσ_pos hσ_le
        have hsr :=
          (stableRank_bound_near_coherent_subspace (arch.v_M_of θ) (arch.U m) hop_pos).2.2
        have hperp_sq :
            Paper.Ch5.colFrobNormSq
              (fun j =>
                arch.v_M_of θ j -
                  ((arch.U m).starProjection (arch.v_M_of θ j) :
                    VanillaParamSpace setting.model)) ≤
            (C_out : ℝ) * arch.L_M ^ 2 *
              ‖Paper.Ch5Bridge5B.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ ^ 2 := by
          unfold Paper.Ch5.colFrobNormSq
          calc ∑ j : Fin C_out,
                ‖arch.v_M_of θ j -
                  ((arch.U m).starProjection (arch.v_M_of θ j) :
                    VanillaParamSpace setting.model)‖ ^ 2
              ≤ ∑ _j : Fin C_out,
                  (arch.L_M *
                    ‖Paper.Ch5Bridge5B.orthComplProj (arch.U m)
                      (vanillaParamsToEuclid θ)‖) ^ 2 :=
                Finset.sum_le_sum fun j _ =>
                  pow_le_pow_left₀ (norm_nonneg _) (arch.hv_M_lip m θ j hball) 2
            _ = (C_out : ℝ) * arch.L_M ^ 2 *
                  ‖Paper.Ch5Bridge5B.orthComplProj (arch.U m)
                    (vanillaParamsToEuclid θ)‖ ^ 2 := by
                rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
                ring
        have hσ_sq_le :
            σ_par ^ 2 ≤
              ‖Paper.Ch5.colLinMap
                (fun j =>
                  ((arch.U m).starProjection (arch.v_M_of θ j) :
                    VanillaParamSpace setting.model))‖ ^ 2 :=
          pow_le_pow_left₀ hσ_pos.le hσ_le 2
        have hfrob_nn :
            0 ≤
              Paper.Ch5.colFrobNormSq
                (fun j =>
                  arch.v_M_of θ j -
                    ((arch.U m).starProjection (arch.v_M_of θ j) :
                      VanillaParamSpace setting.model)) :=
          Finset.sum_nonneg fun j _ => sq_nonneg _
        have hquot_le :
            Paper.Ch5.colFrobNormSq
              (fun j =>
                arch.v_M_of θ j -
                  ((arch.U m).starProjection (arch.v_M_of θ j) :
                    VanillaParamSpace setting.model)) /
              ‖Paper.Ch5.colLinMap
                (fun j =>
                  ((arch.U m).starProjection (arch.v_M_of θ j) :
                    VanillaParamSpace setting.model))‖ ^ 2 ≤
            (C_out : ℝ) * arch.L_M ^ 2 *
              ‖Paper.Ch5Bridge5B.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ ^ 2 /
              σ_par ^ 2 := by
          calc Paper.Ch5.colFrobNormSq _ / ‖Paper.Ch5.colLinMap _‖ ^ 2
              ≤ Paper.Ch5.colFrobNormSq _ / σ_par ^ 2 :=
                div_le_div_of_nonneg_left hfrob_nn (pow_pos hσ_pos 2) hσ_sq_le
            _ ≤ (C_out : ℝ) * arch.L_M ^ 2 *
                  ‖Paper.Ch5Bridge5B.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ ^ 2 /
                  σ_par ^ 2 :=
                div_le_div_of_nonneg_right hperp_sq (pow_pos hσ_pos 2).le
        linarith

end


end
end
end Paper.Ch5Bridge5D
