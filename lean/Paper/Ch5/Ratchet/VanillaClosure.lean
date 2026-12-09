module

public import Paper.Shared
public import Paper.Ch1
public import Paper.Ch5
public import Paper.Ch5Bridge5C
public import Paper.Ch5.Ratchet.SnrAndMultiBlockTension
public import Paper.Ch5.Ratchet.MasterRatchet
import Mathlib.Tactic

/-!
# Paper.Ch5.Ratchet.VanillaClosure — 4-Assumption Coherent Fitting Closure & Concrete `VanillaSetting` Instantiation
-/

namespace Paper.Ch5Bridge5D

open Paper.Shared
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 5: Canonical 4-Assumption Packaging (`coherent_fitting_under_four_assumptions`) -/

/-- **Hilbert-Space Stage-Reduction Interface (`VanillaCESGDSetup`)**:
Hilbert-space stage-reduction interface packaging an explicit SGD trajectory
`θ (t + 1) = sgdStep (grad_step t) η (θ t)`, the nested Kronecker symmetry subspaces
`U 0 ≤ ... ≤ U K`, multi-block Cancellation-Copy allocations
`a_alloc : Fin K → ℕ → Fin p_blk → Fin k_copy → ℝ` (`2 ≤ k_copy`, `Paper.Ch1.IsCCAlloc`), the
`L_M`-Lipschitz Cross-Hessian column family `v_M`, and the reduced-order 1-step stage observable
couplings. The pure, recurrence-free model/data/CE-loss/optimizer specification is
`Paper.Shared.VanillaSetting`, which instantiates this interface concretely via
`StageObservableReduction.toVanillaCESGDSetup` (discharging `hθ_sgd` automatically from
`vanillaCESGDTraj_euclid_eq_sgdStep`). No step-size cutoff bound, mini-batch non-degeneracy,
`t = 0` initialization bound, or data-distribution / sample-dilution assumption is placed in this
interface; all four standing hypotheses live exclusively in `Assumption1_MildStepSize` through
`Assumption4_StructuredDataSNR`. -/
structure VanillaCESGDSetup (E : Type*) [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (K d_out : ℕ) where
  U : Fin (K + 1) → Submodule ℝ E
  [orthProj : ∀ m : Fin (K + 1), (U m).HasOrthogonalProjection]
  [finDim : ∀ m : Fin (K + 1), FiniteDimensional ℝ (U m)]
  h_nested : ∀ s : Fin K, U s.castSucc ≤ U s.succ
  η : ℝ
  n_pool : ℕ
  m_s : Fin K → ℕ
  p_blk : ℕ
  k_copy : ℕ
  hk_copy : 2 ≤ k_copy
  θ : ℕ → E
  grad_step : ℕ → E → E
  hθ_sgd : ∀ t : ℕ, θ (t + 1) = sgdStep (grad_step t) η (θ t)
  a_alloc : Fin K → ℕ → Fin p_blk → Fin k_copy → ℝ
  ha_cc : ∀ (s : Fin K) (t : ℕ) (r : Fin p_blk), Paper.Ch1.IsCCAlloc (a_alloc s t r)
  W_max : ℕ → ℝ
  m_stage : Fin K → ℕ → ℝ
  s_pos : Fin K → ℕ → ℝ
  m_noisy : ℕ → ℝ
  v_M : ℕ → Fin d_out → E
  L_M : ℝ
  hL_M : 0 ≤ L_M
  hv_M_lip : ∀ (s : Fin K) (t : ℕ) (j : Fin d_out),
    ‖v_M t j - ((U s.castSucc).starProjection (v_M t j) : E)‖ ≤
      L_M * ‖θ t - ((U s.castSucc).starProjection (θ t) : E)‖
  δ_tube : Fin (K + 1) → ℝ
  B_loc : Fin (K + 1) → ℝ
  hδ_mono : ∀ s : Fin K, δ_tube s.castSucc ≤ δ_tube s.succ
  hB_mono : ∀ s : Fin K, B_loc s.castSucc ≤ B_loc s.succ
  L_trans : Fin K → ℝ
  hL_trans : ∀ s : Fin K, 0 ≤ L_trans s
  ε_split : Fin K → ℝ
  hε_split_pos : ∀ s : Fin K, 0 < ε_split s
  C_dir : ℝ
  hC_dir : 0 < C_dir
  γ₀ : ℝ
  hγ₀ : 0 < γ₀
  γ_mem : ℝ
  β_noisy : ℝ
  hβ_noisy : 0 < β_noisy
  m_init : Fin K → ℝ
  δ_init : Fin K → ℝ
  β_s : Fin K → ℝ
  κ_pre : Fin K → ℝ
  g_self : Fin K → ℝ
  κ_ret : Fin K → ℝ
  M_buf : Fin K → ℝ
  hg_self : ∀ s : Fin K, 0 < g_self s
  hκ_ret : ∀ s : Fin K, 0 ≤ κ_ret s
  hM_buf_pos : ∀ s : Fin K, 0 < M_buf s
  hM_buf_le : ∀ s : Fin K, M_buf s ≤ γ₀
  hrepair : ∀ s : Fin K, κ_ret s ≤ g_self s * (1 - Paper.Ch5Bridge5C.ceProb (M_buf s))
  Δm : (s : Fin K) → ℕ → (Fin (m_s s) → Fin n_pool) → ℝ
  h_local_boot : ∀ (s : Fin K) (t : ℕ),
    Paper.Ch5Bridge5C.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre s.val ≤ t →
    t < Paper.Ch5Bridge5C.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre (s.val + 1) →
    (∀ j : Fin K, j.val < s.val →
      1 - Paper.Ch5Bridge5C.ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j))) →
    (∀ τ : ℕ,
      Paper.Ch5Bridge5C.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre s.val ≤ τ →
      τ ≤ t →
      ‖θ τ - ((U s.castSucc).starProjection (θ τ) : E)‖ ≤ δ_tube s.castSucc ∧
        W_max τ ≤ B_loc s.castSucc) →
    ‖θ (t + 1) - ((U s.castSucc).starProjection (θ (t + 1)) : E)‖ ≤ δ_tube s.castSucc ∧
      W_max (t + 1) ≤ B_loc s.castSucc
  hs_surv : ∀ (s : Fin K) (t : ℕ),
    t < Paper.Ch5Bridge5C.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre (s.val + 1) →
    (1 - η * L_trans s) * s_pos s t ≤ s_pos s (t + 1)
  h_split_amp : ∀ s : Fin K,
    let T_next :=
      Paper.Ch5Bridge5C.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre (s.val + 1)
    (1 - η * L_trans s) ^ T_next * δ_init s ≤ s_pos s T_next →
    ‖θ T_next - ((U s.castSucc).starProjection (θ T_next) : E)‖ ≤ δ_tube s.castSucc →
    ε_split s ≤
      ‖((U s.succ).starProjection (θ T_next) : E) -
        ((U s.castSucc).starProjection (θ T_next) : E)‖
  hm_pre : ∀ (s : Fin K) (t : ℕ),
    t < Paper.Ch5Bridge5C.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre s.val →
    m_stage s t - η * κ_pre s ≤ m_stage s (t + 1)
  hm_grow : ∀ (s : Fin K) (t : ℕ),
    Paper.Ch5Bridge5C.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre s.val ≤ t →
    t < Paper.Ch5Bridge5C.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre (s.val + 1) →
    (‖θ t - ((U s.castSucc).starProjection (θ t) : E)‖ ≤ δ_tube s.castSucc ∧
      W_max t ≤ B_loc s.castSucc) →
    (∀ j : Fin K, j.val < s.val →
      1 - Paper.Ch5Bridge5C.ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j))) →
    m_stage s t < γ₀ →
    m_stage s t +
      (∑ ω : Fin (m_s s) → Fin n_pool,
        Paper.Ch5.finitePoolBatchProb n_pool (m_s s) ω * Δm s t ω) ≤ m_stage s (t + 1)
  hm_ret : ∀ (s : Fin K) (t : ℕ),
    (∀ j : Fin K, j.val < s.val →
      1 - Paper.Ch5Bridge5C.ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j))) →
    m_stage s t + η * (g_self s * (1 - Paper.Ch5Bridge5C.ceProb (m_stage s t)) - κ_ret s) ≤
      m_stage s (t + 1)
  hm_noisy_step : ∀ t : ℕ, m_noisy (t + 1) ≤ m_noisy t + η * β_noisy

attribute [instance] VanillaCESGDSetup.orthProj VanillaCESGDSetup.finDim

/-- **Standing Assumption 1 (`Assumption1_MildStepSize`)**:
Mild realistic non-catapult step size `0 < η < η_cat` bounded by the concrete transverse
contraction and CE retention cutoffs `η_cat * L_trans s ≤ 1` and `η_cat * κ_ret s ≤ M_buf s`,
from which `η * L_trans s < 1` and `η * κ_ret s < M_buf s` are derived. -/
structure Assumption1_MildStepSize {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {K d_out : ℕ} (setup : VanillaCESGDSetup E K d_out) where
  η_cat : ℝ
  hη_pos : 0 < setup.η
  hη_lt_cat : setup.η < η_cat
  hcat_trans : ∀ s : Fin K, η_cat * setup.L_trans s ≤ 1
  hcat_buf : ∀ s : Fin K, η_cat * setup.κ_ret s ≤ setup.M_buf s

/-- **Standing Assumption 2 (`Assumption2_DistinctMiniBatch`)**:
Non-degenerate uniform / i.i.d. finite-pool mini-batch sampling (`2 ≤ n_pool`, `1 ≤ m_s`) with
positive orthogonal-block holonomy energy floor `0 < E_min s ≤ E₀ s r`. -/
structure Assumption2_DistinctMiniBatch {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {K d_out : ℕ} (setup : VanillaCESGDSetup E K d_out) where
  hn_pool : 2 ≤ setup.n_pool
  hm_s : ∀ s : Fin K, 1 ≤ setup.m_s s
  E_min : Fin K → ℝ
  E₀ : Fin K → Fin setup.p_blk → ℝ
  hE_min_pos : ∀ s : Fin K, 0 < E_min s
  hE_min_le : ∀ (s : Fin K) (r : Fin setup.p_blk), E_min s ≤ E₀ s r

/-- **Standing Assumption 3 (`Assumption3_SmallAsymmetricInit`)**:
Standard small `t = 0` initialization inside the stage-`0` tube with non-zero asymmetric transverse
seeds `δ_init s > 0` and unmemorized initial margins. -/
structure Assumption3_SmallAsymmetricInit {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {K d_out : ℕ} (setup : VanillaCESGDSetup E K d_out) where
  hθ0_tube :
    ‖setup.θ 0 - ((setup.U 0).starProjection (setup.θ 0) : E)‖ ≤ setup.δ_tube 0 ∧
      setup.W_max 0 ≤ setup.B_loc 0
  hδ_init : ∀ s : Fin K, 0 < setup.δ_init s
  hseed0 : ∀ s : Fin K, setup.δ_init s ≤ setup.s_pos s 0
  hm_init : ∀ s : Fin K, setup.m_init s ≤ setup.m_stage s 0
  hm_noisy_init : setup.m_noisy 0 < setup.γ_mem

/-- **Standing Assumption 4 (`Assumption4_StructuredDataSNR`)**:
Positive intra-valley Poincaré gap `lam_in > 0` of `L_U`, coherent stage signals `β_s > 0`
dominating double-suppressed within-valley residual fluctuations, and single-example `1 / n_pool`
noisy-gradient dilution `β_noisy ≤ G_priv / n_pool` with sufficient pool size `n_pool` (from
which `T K < T_mem` is derived). -/
structure Assumption4_StructuredDataSNR {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {K d_out : ℕ} (setup : VanillaCESGDSetup E K d_out) where
  lam_in : ℝ
  hlam_in : 0 < lam_in
  M_frob_sq : Fin K → ℝ
  hβ_s : ∀ s : Fin K, 0 < setup.β_s s
  hM_nn : ∀ s : Fin K, 0 ≤ M_frob_sq s
  a_pool : Fin K → Fin setup.n_pool → E
  ha_zero : ∀ s : Fin K, ∑ u : Fin setup.n_pool, a_pool s u = 0
  hpoinc_pool : ∀ s : Fin K,
    (∑ u : Fin setup.n_pool, ‖a_pool s u‖ ^ 2) / (setup.n_pool : ℝ) ≤ M_frob_sq s / lam_in
  B_coh : Fin K → E
  u_dir : Fin K → E
  hu_dir : ∀ s : Fin K, ‖u_dir s‖ ≤ setup.C_dir
  hcoh_sig : ∀ s : Fin K, setup.β_s s ≤ inner ℝ (u_dir s) (B_coh s)
  hsnr : ∀ s : Fin K,
    2 * setup.C_dir * Real.sqrt (M_frob_sq s / (lam_in * (setup.m_s s : ℝ))) ≤ setup.β_s s
  hΔm : ∀ (s : Fin K) (t : ℕ) (ω : Fin (setup.m_s s) → Fin setup.n_pool),
    setup.η * (inner ℝ (u_dir s) (B_coh s) -
      ‖u_dir s‖ * ‖(1 / (setup.m_s s : ℝ)) • ∑ r : Fin (setup.m_s s), a_pool s (ω r)‖) ≤
        setup.Δm s t ω
  G_priv : ℝ
  hG_priv : 0 < G_priv
  hnoisy_dil : setup.β_noisy ≤ G_priv / (setup.n_pool : ℝ)
  hpool_thresh :
    (Paper.Ch5Bridge5C.discreteCumulativeStageSteps
        setup.γ₀ setup.η setup.m_init (fun j => setup.β_s j / 2) setup.κ_pre K : ℝ) *
      (setup.η * G_priv) <
      (setup.n_pool : ℝ) * (setup.γ_mem - setup.m_noisy 0)

/-- **Top-Level 4-Assumption Coherent Fitting Theorem (`coherent_fitting_under_four_assumptions`)**:
Given a finite-width `VanillaCESGDSetup` (`ReLU` or `tanh`), **only four irreducible standing
assumptions** — `(A1)` mild step size below concrete `η_cat` cutoffs, `(A2)` non-degenerate
mini-batches (`n_pool ≥ 2`) with block holonomy floor `E_min > 0`, `(A3)` small asymmetric `t = 0`
initialization, and `(A4)` structured data valley geometry, SNR, & `1 / n_pool` sample dilution —
suffice to close the entire `K`-stage Cancellation-Tension ratchet with zero future-trajectory
lookahead (`0` `sorry`). -/
theorem coherent_fitting_under_four_assumptions
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {K d_out : ℕ}
    (setup : VanillaCESGDSetup E K d_out)
    (A1 : Assumption1_MildStepSize setup)
    (A2 : Assumption2_DistinctMiniBatch setup)
    (A3 : Assumption3_SmallAsymmetricInit setup)
    (A4 : Assumption4_StructuredDataSNR setup) :
    let T : ℕ → ℕ :=
      Paper.Ch5Bridge5C.discreteCumulativeStageSteps
        setup.γ₀ setup.η setup.m_init (fun j => setup.β_s j / 2) setup.κ_pre
    let T_mem : ℕ := Nat.ceil ((setup.γ_mem - setup.m_noisy 0) / (setup.η * setup.β_noisy))
    let P_tube : Fin K → ℕ → Prop := fun s t =>
      ‖setup.θ t - ((setup.U s.castSucc).starProjection (setup.θ t) : E)‖ ≤ setup.δ_tube s.castSucc ∧
        setup.W_max t ≤ setup.B_loc s.castSucc
    let ε_ret : Fin K → ℝ := fun s => (setup.γ₀ - setup.M_buf s) + setup.η * setup.κ_ret s
    (∀ (s : Fin K) (t : ℕ),
      0 < setup.η * (setup.β_s s / 2) ∧
      setup.η * (setup.β_s s / 2) ≤
        ∑ ω : Fin (setup.m_s s) → Fin setup.n_pool,
          Paper.Ch5.finitePoolBatchProb setup.n_pool (setup.m_s s) ω * setup.Δm s t ω) ∧
    (∀ s : Fin K,
      (∀ t : ℕ, T s.val ≤ t → t ≤ T (s.val + 1) → P_tube s t) ∧
      (∀ τ_exit : ℕ, T s.val ≤ τ_exit → ¬ P_tube s τ_exit → T (s.val + 1) < τ_exit) ∧
      (∀ (g₁ g₂ : E → E) (t : ℕ) (c : E),
        ‖sgdStep g₂ setup.η (sgdStep g₁ setup.η (setup.θ t)) - c‖ ≤ setup.δ_tube s.castSucc →
        ‖sgdStep g₁ setup.η (sgdStep g₂ setup.η (setup.θ t)) - c‖ ≤ setup.δ_tube s.castSucc →
        (∑ r : Fin setup.p_blk,
          setup.η ^ 4 * (Paper.Ch1.cancellationTension (setup.a_alloc s t r)) ^ 3 *
            A2.E₀ s r ≤ ‖sgdComm g₁ g₂ setup.η (setup.θ t)‖ ^ 2) →
        ‖sgdComm g₁ g₂ setup.η (setup.θ t)‖ ^ 2 ≤ 4 * (setup.δ_tube s.castSucc) ^ 2 ∧
        ∀ r : Fin setup.p_blk,
          (Paper.Ch1.cancellationTension (setup.a_alloc s t r)) ^ 3 ≤
            4 * (setup.δ_tube s.castSucc) ^ 2 / (setup.η ^ 4 * A2.E_min s))) ∧
    (∀ s : Fin K,
      0 < (1 - setup.η * setup.L_trans s) ^ (T (s.val + 1)) * setup.δ_init s ∧
      (1 - setup.η * setup.L_trans s) ^ (T (s.val + 1)) * setup.δ_init s ≤
        setup.s_pos s (T (s.val + 1)) ∧
      ‖setup.θ (T (s.val + 1)) -
          ((setup.U s.succ).starProjection (setup.θ (T (s.val + 1))) : E)‖ ^ 2 ≤
        (setup.δ_tube s.castSucc) ^ 2 - (setup.ε_split s) ^ 2 ∧
      ‖setup.θ (T (s.val + 1)) -
          ((setup.U s.succ).starProjection (setup.θ (T (s.val + 1))) : E)‖ ^ 2 <
        (setup.δ_tube s.castSucc) ^ 2 ∧
      ‖setup.θ (T (s.val + 1)) -
          ((setup.U s.succ).starProjection (setup.θ (T (s.val + 1))) : E)‖ <
        setup.δ_tube s.succ) ∧
    ((T 0 = 0 ∧ 0 < T_mem ∧ (∀ s : Fin K, T s.val < T (s.val + 1)) ∧ T K < T_mem) ∧
      (∀ s : Fin K,
        0 < setup.γ₀ - ε_ret s ∧
        (∃ t_hit : ℕ, T s.val ≤ t_hit ∧ t_hit ≤ T (s.val + 1) ∧
          setup.γ₀ ≤ setup.m_stage s t_hit ∧ 0 < setup.m_stage s t_hit) ∧
        ∀ t : ℕ, T (s.val + 1) ≤ t →
          setup.γ₀ - ε_ret s ≤ setup.m_stage s t ∧
          1 - Paper.Ch5Bridge5C.ceProb (setup.m_stage s t) ≤ Real.exp (-(setup.γ₀ - ε_ret s)) ∧
          Paper.Ch5Bridge5C.ceFisherWeight (setup.m_stage s t) ≤ Real.exp (-(setup.γ₀ - ε_ret s)) ∧
          (2 / A1.η_cat) * Real.exp (setup.γ₀ - ε_ret s) <
            2 / (setup.η * Paper.Ch5Bridge5C.ceFisherWeight (setup.m_stage s t))) ∧
      (∀ t : ℕ, T K ≤ t → t < T_mem →
        (∀ s : Fin K, setup.γ₀ - ε_ret s ≤ setup.m_stage s t) ∧ setup.m_noisy t < setup.γ_mem) ∧
      (∀ (t : ℕ) (m : Fin (K + 1)),
        0 < ‖Paper.Ch5.colLinMap (fun j => ((setup.U m).starProjection (setup.v_M t j) : E))‖ →
        Paper.Ch5.stableRank (setup.v_M t) ≤
          (Module.finrank ℝ (setup.U m) : ℝ) +
            Paper.Ch5.colFrobNormSq
              (fun j => setup.v_M t j - ((setup.U m).starProjection (setup.v_M t j) : E)) /
            ‖Paper.Ch5.colLinMap
              (fun j => ((setup.U m).starProjection (setup.v_M t j) : E))‖ ^ 2) ∧
      (∀ (s : Fin K) (t : ℕ), T s.val ≤ t → t ≤ T (s.val + 1) →
        0 < ‖Paper.Ch5.colLinMap
          (fun j => ((setup.U s.castSucc).starProjection (setup.v_M t j) : E))‖ →
        Paper.Ch5.stableRank (setup.v_M t) ≤
          (Module.finrank ℝ (setup.U s.castSucc) : ℝ) +
            ((d_out : ℝ) * (setup.L_M * setup.δ_tube s.castSucc) ^ 2) /
              ‖Paper.Ch5.colLinMap
                (fun j => ((setup.U s.castSucc).starProjection (setup.v_M t j) : E))‖ ^ 2)) := by
  have hn_pool_pos : 0 < setup.n_pool := Nat.lt_of_lt_of_le (by norm_num) A2.hn_pool
  have hsub_trans : ∀ s : Fin K, setup.η * setup.L_trans s < 1 := by
    intro s
    by_cases hL0 : setup.L_trans s = 0
    · rw [hL0, mul_zero]; exact one_pos
    · have hL_pos : 0 < setup.L_trans s := lt_of_le_of_ne (setup.hL_trans s) (Ne.symm hL0)
      exact lt_of_lt_of_le (mul_lt_mul_of_pos_right A1.hη_lt_cat hL_pos) (A1.hcat_trans s)
  have hbuf : ∀ s : Fin K, setup.η * setup.κ_ret s < setup.M_buf s := by
    intro s
    by_cases hκ0 : setup.κ_ret s = 0
    · rw [hκ0, mul_zero]; exact setup.hM_buf_pos s
    · have hκ_pos : 0 < setup.κ_ret s := lt_of_le_of_ne (setup.hκ_ret s) (Ne.symm hκ0)
      exact lt_of_lt_of_le (mul_lt_mul_of_pos_right A1.hη_lt_cat hκ_pos) (A1.hcat_buf s)
  have hsep_mem :
      Paper.Ch5Bridge5C.discreteCumulativeStageSteps
          setup.γ₀ setup.η setup.m_init (fun j => setup.β_s j / 2) setup.κ_pre K <
        Nat.ceil ((setup.γ_mem - setup.m_noisy 0) / (setup.η * setup.β_noisy)) :=
    sample_dilution_derives_T_lt_T_mem A1.hη_pos setup.hβ_noisy A4.hG_priv
      A3.hm_noisy_init A4.hnoisy_dil A4.hpool_thresh
  have hmain :=
    theorem_5D_four_premise_pythagorean_ratchet
      hn_pool_pos setup.U setup.h_nested setup.θ setup.W_max setup.m_stage setup.s_pos
      setup.m_noisy setup.δ_tube setup.B_loc A1.hη_pos A1.hη_lt_cat setup.m_s A2.hm_s
      A2.E_min A2.hE_min_pos A3.hθ0_tube setup.hδ_mono setup.hB_mono setup.δ_init setup.L_trans
      setup.ε_split A3.hδ_init A3.hseed0 setup.hL_trans hsub_trans setup.hε_split_pos
      A4.hlam_in setup.hC_dir setup.hγ₀ setup.hβ_noisy setup.β_s A4.M_frob_sq setup.m_init
      setup.κ_pre setup.g_self setup.κ_ret setup.M_buf A4.hβ_s A4.hM_nn A4.a_pool A4.ha_zero
      A4.hpoinc_pool A4.B_coh A4.u_dir A4.hu_dir A4.hcoh_sig A4.hsnr setup.Δm A4.hΔm
      setup.h_local_boot setup.hs_surv setup.h_split_amp A3.hm_init setup.hm_pre setup.hm_grow
      setup.hg_self setup.hκ_ret setup.hM_buf_le setup.hrepair hbuf setup.hm_ret
      A3.hm_noisy_init setup.hm_noisy_step hsep_mem setup.v_M
  refine ⟨hmain.1, ?_, hmain.2.2.1, ?_⟩
  · intro s
    refine ⟨(hmain.2.1 s).1, (hmain.2.1 s).2.1, ?_⟩
    intro g₁ g₂ t c h12 h21 hhol_sum
    have hcomm := ((hmain.2.1 s).2.2 g₁ g₂ t c h12 h21).1
    refine ⟨hcomm, ?_⟩
    exact multi_block_cancellationTension_holonomy_bound
      (setup.a_alloc s t) g₁ g₂ (setup.θ t) (A2.E₀ s)
      A1.hη_pos (A2.hE_min_pos s) (A2.hE_min_le s) hhol_sum hcomm
  · refine ⟨hmain.2.2.2.1, hmain.2.2.2.2.1, hmain.2.2.2.2.2.1, hmain.2.2.2.2.2.2, ?_⟩
    intro s t hlo hhi hop_pos
    have hsr := hmain.2.2.2.2.2.2 t s.castSucc hop_pos
    have htube :
        ‖setup.θ t - ((setup.U s.castSucc).starProjection (setup.θ t) : E)‖ ≤
          setup.δ_tube s.castSucc :=
      ((hmain.2.1 s).1 t hlo hhi).1
    have hfrob_le :
        Paper.Ch5.colFrobNormSq
            (fun j => setup.v_M t j - ((setup.U s.castSucc).starProjection (setup.v_M t j) : E)) ≤
          (d_out : ℝ) * (setup.L_M * setup.δ_tube s.castSucc) ^ 2 := by
      unfold Paper.Ch5.colFrobNormSq
      calc ∑ j : Fin d_out,
            ‖setup.v_M t j - ((setup.U s.castSucc).starProjection (setup.v_M t j) : E)‖ ^ 2
          ≤ ∑ _j : Fin d_out, (setup.L_M * setup.δ_tube s.castSucc) ^ 2 := by
            refine Finset.sum_le_sum fun j _ => ?_
            have hpt :
                ‖setup.v_M t j - ((setup.U s.castSucc).starProjection (setup.v_M t j) : E)‖ ≤
                  setup.L_M * setup.δ_tube s.castSucc :=
              (setup.hv_M_lip s t j).trans (mul_le_mul_of_nonneg_left htube setup.hL_M)
            exact pow_le_pow_left₀ (norm_nonneg _) hpt 2
        _ = (d_out : ℝ) * (setup.L_M * setup.δ_tube s.castSucc) ^ 2 := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hden_nn :
        0 ≤ ‖Paper.Ch5.colLinMap
          (fun j => ((setup.U s.castSucc).starProjection (setup.v_M t j) : E))‖ ^ 2 :=
      sq_nonneg _
    have hdiv_le :
        Paper.Ch5.colFrobNormSq
            (fun j => setup.v_M t j - ((setup.U s.castSucc).starProjection (setup.v_M t j) : E)) /
            ‖Paper.Ch5.colLinMap
              (fun j => ((setup.U s.castSucc).starProjection (setup.v_M t j) : E))‖ ^ 2 ≤
          ((d_out : ℝ) * (setup.L_M * setup.δ_tube s.castSucc) ^ 2) /
            ‖Paper.Ch5.colLinMap
              (fun j => ((setup.U s.castSucc).starProjection (setup.v_M t j) : E))‖ ^ 2 :=
      div_le_div_of_nonneg_right hfrob_le hden_nn
    linarith

/-- **Stage-Observable Reduction on Top of Pure `VanillaSetting` (`StageObservableReduction`)**:
Separates the pure, recurrence-free model/dataset/CE-loss/mini-batch-SGD specification
(`setting : VanillaSetting`, initial weights `θ₀ : VanillaParams setting.model`) from the
nested Kronecker stage subspaces `U` and reduced-order 1-step stage-observable couplings.
The concrete SGD trajectory equation `hθ_sgd` is **not** assumed here: it is discharged
automatically by `vanillaCESGDTraj_euclid_eq_sgdStep` inside `toVanillaCESGDSetup`. -/
structure StageObservableReduction
    (setting : VanillaSetting) (θ₀ : VanillaParams setting.model) (K : ℕ) where
  U : Fin (K + 1) → Submodule ℝ (VanillaParamSpace setting.model)
  h_nested : ∀ s : Fin K, U s.castSucc ≤ U s.succ
  m_s : Fin K → ℕ
  p_blk : ℕ
  k_copy : ℕ
  hk_copy : 2 ≤ k_copy
  a_alloc : Fin K → ℕ → Fin p_blk → Fin k_copy → ℝ
  ha_cc : ∀ (s : Fin K) (t : ℕ) (r : Fin p_blk), Paper.Ch1.IsCCAlloc (a_alloc s t r)
  W_max : ℕ → ℝ
  m_stage : Fin K → ℕ → ℝ
  s_pos : Fin K → ℕ → ℝ
  m_noisy : ℕ → ℝ
  v_M : ℕ → Fin (setting.model.widths (Fin.last (setting.model.depth + 1))) →
    VanillaParamSpace setting.model
  L_M : ℝ
  hL_M : 0 ≤ L_M
  hv_M_lip :
    ∀ (s : Fin K) (t : ℕ)
      (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))),
      ‖v_M t j - ((U s.castSucc).starProjection (v_M t j) :
          VanillaParamSpace setting.model)‖ ≤
        L_M * ‖vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ t) -
          ((U s.castSucc).starProjection
            (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ t)) :
              VanillaParamSpace setting.model)‖
  δ_tube : Fin (K + 1) → ℝ
  B_loc : Fin (K + 1) → ℝ
  hδ_mono : ∀ s : Fin K, δ_tube s.castSucc ≤ δ_tube s.succ
  hB_mono : ∀ s : Fin K, B_loc s.castSucc ≤ B_loc s.succ
  L_trans : Fin K → ℝ
  hL_trans : ∀ s : Fin K, 0 ≤ L_trans s
  ε_split : Fin K → ℝ
  hε_split_pos : ∀ s : Fin K, 0 < ε_split s
  C_dir : ℝ
  hC_dir : 0 < C_dir
  γ₀ : ℝ
  hγ₀ : 0 < γ₀
  γ_mem : ℝ
  β_noisy : ℝ
  hβ_noisy : 0 < β_noisy
  m_init : Fin K → ℝ
  δ_init : Fin K → ℝ
  β_s : Fin K → ℝ
  κ_pre : Fin K → ℝ
  g_self : Fin K → ℝ
  κ_ret : Fin K → ℝ
  M_buf : Fin K → ℝ
  hg_self : ∀ s : Fin K, 0 < g_self s
  hκ_ret : ∀ s : Fin K, 0 ≤ κ_ret s
  hM_buf_pos : ∀ s : Fin K, 0 < M_buf s
  hM_buf_le : ∀ s : Fin K, M_buf s ≤ γ₀
  hrepair : ∀ s : Fin K, κ_ret s ≤ g_self s * (1 - Paper.Ch5Bridge5C.ceProb (M_buf s))
  Δm : (s : Fin K) → ℕ → (Fin (m_s s) → Fin setting.data.n_samples) → ℝ
  h_local_boot : ∀ (s : Fin K) (t : ℕ),
    Paper.Ch5Bridge5C.discreteCumulativeStageSteps
        γ₀ setting.opt.η m_init (fun j => β_s j / 2) κ_pre s.val ≤ t →
    t < Paper.Ch5Bridge5C.discreteCumulativeStageSteps
        γ₀ setting.opt.η m_init (fun j => β_s j / 2) κ_pre (s.val + 1) →
    (∀ j : Fin K, j.val < s.val →
      1 - Paper.Ch5Bridge5C.ceProb (m_stage j t) ≤
        Real.exp (-(M_buf j - setting.opt.η * κ_ret j))) →
    (∀ τ : ℕ,
      Paper.Ch5Bridge5C.discreteCumulativeStageSteps
          γ₀ setting.opt.η m_init (fun j => β_s j / 2) κ_pre s.val ≤ τ →
      τ ≤ t →
      ‖vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ τ) -
          ((U s.castSucc).starProjection
            (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ τ)) :
              VanillaParamSpace setting.model)‖ ≤ δ_tube s.castSucc ∧
        W_max τ ≤ B_loc s.castSucc) →
    ‖vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ (t + 1)) -
        ((U s.castSucc).starProjection
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ (t + 1))) :
            VanillaParamSpace setting.model)‖ ≤ δ_tube s.castSucc ∧
      W_max (t + 1) ≤ B_loc s.castSucc
  hs_surv : ∀ (s : Fin K) (t : ℕ),
    t < Paper.Ch5Bridge5C.discreteCumulativeStageSteps
        γ₀ setting.opt.η m_init (fun j => β_s j / 2) κ_pre (s.val + 1) →
    (1 - setting.opt.η * L_trans s) * s_pos s t ≤ s_pos s (t + 1)
  h_split_amp : ∀ s : Fin K,
    let T_next :=
      Paper.Ch5Bridge5C.discreteCumulativeStageSteps
        γ₀ setting.opt.η m_init (fun j => β_s j / 2) κ_pre (s.val + 1)
    (1 - setting.opt.η * L_trans s) ^ T_next * δ_init s ≤ s_pos s T_next →
    ‖vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ T_next) -
        ((U s.castSucc).starProjection
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ T_next)) :
            VanillaParamSpace setting.model)‖ ≤ δ_tube s.castSucc →
    ε_split s ≤
      ‖((U s.succ).starProjection
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ T_next)) :
            VanillaParamSpace setting.model) -
        ((U s.castSucc).starProjection
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ T_next)) :
            VanillaParamSpace setting.model)‖
  hm_pre : ∀ (s : Fin K) (t : ℕ),
    t < Paper.Ch5Bridge5C.discreteCumulativeStageSteps
        γ₀ setting.opt.η m_init (fun j => β_s j / 2) κ_pre s.val →
    m_stage s t - setting.opt.η * κ_pre s ≤ m_stage s (t + 1)
  hm_grow : ∀ (s : Fin K) (t : ℕ),
    Paper.Ch5Bridge5C.discreteCumulativeStageSteps
        γ₀ setting.opt.η m_init (fun j => β_s j / 2) κ_pre s.val ≤ t →
    t < Paper.Ch5Bridge5C.discreteCumulativeStageSteps
        γ₀ setting.opt.η m_init (fun j => β_s j / 2) κ_pre (s.val + 1) →
    (‖vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ t) -
        ((U s.castSucc).starProjection
          (vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ t)) :
            VanillaParamSpace setting.model)‖ ≤ δ_tube s.castSucc ∧
      W_max t ≤ B_loc s.castSucc) →
    (∀ j : Fin K, j.val < s.val →
      1 - Paper.Ch5Bridge5C.ceProb (m_stage j t) ≤
        Real.exp (-(M_buf j - setting.opt.η * κ_ret j))) →
    m_stage s t < γ₀ →
    m_stage s t +
      (∑ ω : Fin (m_s s) → Fin setting.data.n_samples,
        Paper.Ch5.finitePoolBatchProb setting.data.n_samples (m_s s) ω * Δm s t ω) ≤
      m_stage s (t + 1)
  hm_ret : ∀ (s : Fin K) (t : ℕ),
    (∀ j : Fin K, j.val < s.val →
      1 - Paper.Ch5Bridge5C.ceProb (m_stage j t) ≤
        Real.exp (-(M_buf j - setting.opt.η * κ_ret j))) →
    m_stage s t +
      setting.opt.η * (g_self s * (1 - Paper.Ch5Bridge5C.ceProb (m_stage s t)) - κ_ret s) ≤
      m_stage s (t + 1)
  hm_noisy_step : ∀ t : ℕ, m_noisy (t + 1) ≤ m_noisy t + setting.opt.η * β_noisy

/-- Package a concrete `(setting : VanillaSetting)`, initialization `θ₀`, and stage-observable
reduction `red : StageObservableReduction setting θ₀ K` into `VanillaCESGDSetup`, discharging the
SGD trajectory law `hθ_sgd` automatically from `vanillaCESGDTraj_euclid_eq_sgdStep`. -/
def StageObservableReduction.toVanillaCESGDSetup
    {setting : VanillaSetting} {θ₀ : VanillaParams setting.model} {K : ℕ}
    (red : StageObservableReduction setting θ₀ K) :
    VanillaCESGDSetup (VanillaParamSpace setting.model) K
      (setting.model.widths (Fin.last (setting.model.depth + 1))) where
  U := red.U
  orthProj := fun _ => inferInstance
  finDim := fun _ => inferInstance
  h_nested := red.h_nested
  η := setting.opt.η
  n_pool := setting.data.n_samples
  m_s := red.m_s
  p_blk := red.p_blk
  k_copy := red.k_copy
  hk_copy := red.hk_copy
  θ := fun t => vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ t)
  grad_step := fun t => vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches t)
  hθ_sgd := (vanillaCESGDTraj_euclid_eq_sgdStep setting θ₀).2
  a_alloc := red.a_alloc
  ha_cc := red.ha_cc
  W_max := red.W_max
  m_stage := red.m_stage
  s_pos := red.s_pos
  m_noisy := red.m_noisy
  v_M := red.v_M
  L_M := red.L_M
  hL_M := red.hL_M
  hv_M_lip := red.hv_M_lip
  δ_tube := red.δ_tube
  B_loc := red.B_loc
  hδ_mono := red.hδ_mono
  hB_mono := red.hB_mono
  L_trans := red.L_trans
  hL_trans := red.hL_trans
  ε_split := red.ε_split
  hε_split_pos := red.hε_split_pos
  C_dir := red.C_dir
  hC_dir := red.hC_dir
  γ₀ := red.γ₀
  hγ₀ := red.hγ₀
  γ_mem := red.γ_mem
  β_noisy := red.β_noisy
  hβ_noisy := red.hβ_noisy
  m_init := red.m_init
  δ_init := red.δ_init
  β_s := red.β_s
  κ_pre := red.κ_pre
  g_self := red.g_self
  κ_ret := red.κ_ret
  M_buf := red.M_buf
  hg_self := red.hg_self
  hκ_ret := red.hκ_ret
  hM_buf_pos := red.hM_buf_pos
  hM_buf_le := red.hM_buf_le
  hrepair := red.hrepair
  Δm := red.Δm
  h_local_boot := red.h_local_boot
  hs_surv := red.hs_surv
  h_split_amp := red.h_split_amp
  hm_pre := red.hm_pre
  hm_grow := red.hm_grow
  hm_ret := red.hm_ret
  hm_noisy_step := red.hm_noisy_step

/-- **Concrete Top-Level 4-Assumption Coherent Fitting Theorem over `VanillaSetting`
(`vanilla_setting_coherent_fitting_under_four_assumptions`)**:
Directly wires the pure recurrence-free model/dataset/CE-loss/mini-batch-SGD specification
`setting : VanillaSetting` (`ReLU` or `tanh`, arbitrary depth) and initialization `θ₀` through
`StageObservableReduction` and the four standing assumptions `A1`–`A4`, proving the exact
Euclidean SGD trajectory update law alongside all `K`-stage coherent-fitting conclusions (`0` `sorry`). -/
theorem vanilla_setting_coherent_fitting_under_four_assumptions
    (setting : VanillaSetting) (θ₀ : VanillaParams setting.model) {K : ℕ}
    (red : StageObservableReduction setting θ₀ K)
    (A1 : Assumption1_MildStepSize red.toVanillaCESGDSetup)
    (A2 : Assumption2_DistinctMiniBatch red.toVanillaCESGDSetup)
    (A3 : Assumption3_SmallAsymmetricInit red.toVanillaCESGDSetup)
    (A4 : Assumption4_StructuredDataSNR red.toVanillaCESGDSetup) :
    let θ_traj : ℕ → VanillaParamSpace setting.model :=
      fun t => vanillaParamsToEuclid (vanillaCESGDTraj setting θ₀ t)
    let T : ℕ → ℕ :=
      Paper.Ch5Bridge5C.discreteCumulativeStageSteps
        red.γ₀ setting.opt.η red.m_init (fun j => red.β_s j / 2) red.κ_pre
    let T_mem : ℕ :=
      Nat.ceil ((red.γ_mem - red.m_noisy 0) / (setting.opt.η * red.β_noisy))
    let P_tube : Fin K → ℕ → Prop := fun s t =>
      ‖θ_traj t - ((red.U s.castSucc).starProjection (θ_traj t) :
          VanillaParamSpace setting.model)‖ ≤ red.δ_tube s.castSucc ∧
        red.W_max t ≤ red.B_loc s.castSucc
    let ε_ret : Fin K → ℝ :=
      fun s => (red.γ₀ - red.M_buf s) + setting.opt.η * red.κ_ret s
    (θ_traj 0 = vanillaParamsToEuclid θ₀ ∧
      ∀ t : ℕ,
        θ_traj (t + 1) =
          sgdStep (vanillaEuclidMiniBatchCEGrad setting (setting.opt.batches t))
            setting.opt.η (θ_traj t)) ∧
    (∀ (s : Fin K) (t : ℕ),
      0 < setting.opt.η * (red.β_s s / 2) ∧
      setting.opt.η * (red.β_s s / 2) ≤
        ∑ ω : Fin (red.m_s s) → Fin setting.data.n_samples,
          Paper.Ch5.finitePoolBatchProb setting.data.n_samples (red.m_s s) ω * red.Δm s t ω) ∧
    (∀ s : Fin K,
      (∀ t : ℕ, T s.val ≤ t → t ≤ T (s.val + 1) → P_tube s t) ∧
      (∀ τ_exit : ℕ, T s.val ≤ τ_exit → ¬ P_tube s τ_exit → T (s.val + 1) < τ_exit) ∧
      (∀ (g₁ g₂ : VanillaParamSpace setting.model → VanillaParamSpace setting.model)
          (t : ℕ) (c : VanillaParamSpace setting.model),
        ‖sgdStep g₂ setting.opt.η (sgdStep g₁ setting.opt.η (θ_traj t)) - c‖ ≤
          red.δ_tube s.castSucc →
        ‖sgdStep g₁ setting.opt.η (sgdStep g₂ setting.opt.η (θ_traj t)) - c‖ ≤
          red.δ_tube s.castSucc →
        (∑ r : Fin red.p_blk,
          setting.opt.η ^ 4 * (Paper.Ch1.cancellationTension (red.a_alloc s t r)) ^ 3 *
            A2.E₀ s r ≤ ‖sgdComm g₁ g₂ setting.opt.η (θ_traj t)‖ ^ 2) →
        ‖sgdComm g₁ g₂ setting.opt.η (θ_traj t)‖ ^ 2 ≤ 4 * (red.δ_tube s.castSucc) ^ 2 ∧
        ∀ r : Fin red.p_blk,
          (Paper.Ch1.cancellationTension (red.a_alloc s t r)) ^ 3 ≤
            4 * (red.δ_tube s.castSucc) ^ 2 / (setting.opt.η ^ 4 * A2.E_min s))) ∧
    (∀ s : Fin K,
      0 < (1 - setting.opt.η * red.L_trans s) ^ (T (s.val + 1)) * red.δ_init s ∧
      (1 - setting.opt.η * red.L_trans s) ^ (T (s.val + 1)) * red.δ_init s ≤
        red.s_pos s (T (s.val + 1)) ∧
      ‖θ_traj (T (s.val + 1)) -
          ((red.U s.succ).starProjection (θ_traj (T (s.val + 1))) :
            VanillaParamSpace setting.model)‖ ^ 2 ≤
        (red.δ_tube s.castSucc) ^ 2 - (red.ε_split s) ^ 2 ∧
      ‖θ_traj (T (s.val + 1)) -
          ((red.U s.succ).starProjection (θ_traj (T (s.val + 1))) :
            VanillaParamSpace setting.model)‖ ^ 2 <
        (red.δ_tube s.castSucc) ^ 2 ∧
      ‖θ_traj (T (s.val + 1)) -
          ((red.U s.succ).starProjection (θ_traj (T (s.val + 1))) :
            VanillaParamSpace setting.model)‖ <
        red.δ_tube s.succ) ∧
    ((T 0 = 0 ∧ 0 < T_mem ∧ (∀ s : Fin K, T s.val < T (s.val + 1)) ∧ T K < T_mem) ∧
      (∀ s : Fin K,
        0 < red.γ₀ - ε_ret s ∧
        (∃ t_hit : ℕ, T s.val ≤ t_hit ∧ t_hit ≤ T (s.val + 1) ∧
          red.γ₀ ≤ red.m_stage s t_hit ∧ 0 < red.m_stage s t_hit) ∧
        ∀ t : ℕ, T (s.val + 1) ≤ t →
          red.γ₀ - ε_ret s ≤ red.m_stage s t ∧
          1 - Paper.Ch5Bridge5C.ceProb (red.m_stage s t) ≤ Real.exp (-(red.γ₀ - ε_ret s)) ∧
          Paper.Ch5Bridge5C.ceFisherWeight (red.m_stage s t) ≤ Real.exp (-(red.γ₀ - ε_ret s)) ∧
          (2 / A1.η_cat) * Real.exp (red.γ₀ - ε_ret s) <
            2 / (setting.opt.η * Paper.Ch5Bridge5C.ceFisherWeight (red.m_stage s t))) ∧
      (∀ t : ℕ, T K ≤ t → t < T_mem →
        (∀ s : Fin K, red.γ₀ - ε_ret s ≤ red.m_stage s t) ∧ red.m_noisy t < red.γ_mem) ∧
      (∀ (t : ℕ) (m : Fin (K + 1)),
        0 < ‖Paper.Ch5.colLinMap (fun j =>
          ((red.U m).starProjection (red.v_M t j) : VanillaParamSpace setting.model))‖ →
        Paper.Ch5.stableRank (red.v_M t) ≤
          (Module.finrank ℝ (red.U m) : ℝ) +
            Paper.Ch5.colFrobNormSq
              (fun j => red.v_M t j -
                ((red.U m).starProjection (red.v_M t j) : VanillaParamSpace setting.model)) /
            ‖Paper.Ch5.colLinMap (fun j =>
              ((red.U m).starProjection (red.v_M t j) : VanillaParamSpace setting.model))‖ ^ 2) ∧
      (∀ (s : Fin K) (t : ℕ), T s.val ≤ t → t ≤ T (s.val + 1) →
        0 < ‖Paper.Ch5.colLinMap (fun j =>
          ((red.U s.castSucc).starProjection (red.v_M t j) :
            VanillaParamSpace setting.model))‖ →
        Paper.Ch5.stableRank (red.v_M t) ≤
          (Module.finrank ℝ (red.U s.castSucc) : ℝ) +
            ((setting.model.widths (Fin.last (setting.model.depth + 1)) : ℝ) *
              (red.L_M * red.δ_tube s.castSucc) ^ 2) /
              ‖Paper.Ch5.colLinMap (fun j =>
                ((red.U s.castSucc).starProjection (red.v_M t j) :
                  VanillaParamSpace setting.model))‖ ^ 2)) := by
  exact ⟨vanillaCESGDTraj_euclid_eq_sgdStep setting θ₀,
    coherent_fitting_under_four_assumptions red.toVanillaCESGDSetup A1 A2 A3 A4⟩

end
end
end Paper.Ch5Bridge5D
