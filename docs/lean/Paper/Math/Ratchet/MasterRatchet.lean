module

public import Paper.Math.Core.Base
public import Paper.Math.Splitting.KronDoubleSuppression
public import Paper.Math.Splitting.TimescaleAndMainTheorem
public import Paper.Math.Splitting.TubularClosure
public import Paper.Math.Splitting.MicroscopicDischarges
public import Paper.Math.DynamicEoS.SubEoSAndSelfStabilization
public import Paper.Math.DynamicEoS.HolonomyScaling
public import Paper.Math.DynamicEoS.SubspaceTubeHolonomy
public import Paper.Math.Splitting.TwoStageSplitting
public import Paper.Math.Splitting.CapacityRelease
public import Paper.Math.Splitting.DiscreteClosureAndMulticlass
public import Paper.Math.Splitting.CrossStageInterference
public import Paper.Math.Ratchet.PythagorasAndBootstrap
public import Paper.Math.Ratchet.SnrAndMultiBlockTension
import Mathlib.Tactic

/-!
# Paper.Ch5.Ratchet.Core.MasterRatchet — Width-Independent `stableRank` Bound & Master 4-Premise Pythagorean Ratchet
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 4: Master 4-Premise Stopping-Time Pythagorean Ratchet Theorem -/

/-- **Width-Independent Perturbed Cross-Hessian Stable-Rank Bound via Orthogonal Projection
(`stableRank_bound_near_coherent_subspace`)**:
For any column family `v_M : Fin d_out → E` and finite-dimensional subspace `S : Submodule ℝ E`
with `[S.HasOrthogonalProjection]`, decomposing each column orthogonally via `S.starProjection`
yields `stableRank v_M ≤ finrank ℝ S + ‖M_⊥‖_F² / ‖M_∥‖_op²` independently of network width. -/
theorem stableRank_bound_near_coherent_subspace
    {d_out : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (v_M : Fin d_out → E) (S : Submodule ℝ E)
    [S.HasOrthogonalProjection] [FiniteDimensional ℝ S]
    (hop_pos : 0 < ‖Paper.Ch5.colLinMap (fun j => (S.starProjection (v_M j) : E))‖) :
    let v_par : Fin d_out → E := fun j => (S.starProjection (v_M j) : E)
    let v_perp : Fin d_out → E := fun j => v_M j - (S.starProjection (v_M j) : E)
    Paper.Ch5.colFrobNormSq v_M =
      Paper.Ch5.colFrobNormSq v_par + Paper.Ch5.colFrobNormSq v_perp ∧
    ‖Paper.Ch5.colLinMap v_par‖ ≤ ‖Paper.Ch5.colLinMap v_M‖ ∧
    Paper.Ch5.stableRank v_M ≤
      (Module.finrank ℝ S : ℝ) +
        Paper.Ch5.colFrobNormSq v_perp / ‖Paper.Ch5.colLinMap v_par‖ ^ 2 := by
  intro v_par v_perp
  have hdecomp : ∀ j : Fin d_out, v_M j = v_par j + v_perp j := fun j => by
    dsimp [v_par, v_perp]; abel
  have hpar : ∀ j : Fin d_out, v_par j ∈ S :=
    fun j => S.starProjection_apply_mem (v_M j)
  have hperp : ∀ j : Fin d_out, ∀ w ∈ S, @inner ℝ E _ w (v_perp j) = 0 := by
    intro j w hw
    change inner ℝ w (v_M j - (S.starProjection (v_M j) : E)) = 0
    rw [real_inner_comm]
    exact S.starProjection_inner_eq_zero (v_M j) w hw
  exact Paper.Ch5.bridge5_lemma3_perturbed_stable_rank_cap
    v_M v_par v_perp S hdecomp hpar hperp hop_pos

private lemma cumulativeSnrSteps_step_le {K : ℕ} (γ₀ η : ℝ)
    (m_init α κ_pre : Fin K → ℝ) (k : ℕ) :
    Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init α κ_pre k ≤
      Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init α κ_pre (k + 1) := by
  simp only [Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps]
  split_ifs
  · exact Nat.le_add_right _ _
  · exact le_rfl

private lemma cumulativeSnrSteps_mono {K : ℕ} (γ₀ η : ℝ)
    (m_init α κ_pre : Fin K → ℝ) {a b : ℕ} (hab : a ≤ b) :
    Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init α κ_pre a ≤
      Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init α κ_pre b := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hab
  induction d with
  | zero => simp
  | succ d ih =>
    exact le_trans (ih (Nat.le_add_right a d))
      (cumulativeSnrSteps_step_le γ₀ η m_init α κ_pre (a + d))

private lemma cumulativeSnrSteps_lt_succ {K : ℕ} (γ₀ η : ℝ)
    (m_init α κ_pre : Fin K → ℝ) (s : Fin K) :
    Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init α κ_pre s.val <
      Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init α κ_pre (s.val + 1) := by
  simp only [Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps, s.isLt, ↓reduceDIte, Fin.eta]
  have h1 : 1 ≤ Paper.Math.Splitting.Multistage.discreteStageStepCount γ₀ η
      (m_init s -
        (Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init α κ_pre s.val : ℝ) *
          (η * κ_pre s))
      (α s) := le_max_left 1 _
  omega

/-- **Master 4-Premise Stopping-Time Pythagorean Ratchet Theorem
(`theorem_5D_four_premise_pythagorean_ratchet`)**:
Zero-lookahead `K`-stage Coherent Fitting theorem on a real inner-product space `E` with nested
subspaces `U 0 ≤ U 1 ≤ ... ≤ U K`, eliminating `assump:5-2` and deriving every stage's margin
growth rate `β_s s / 2 > 0` directly from finite-pool double suppression:
- **A1**: Non-catapult step size `0 < η < η_cat`;
- **A2**: Mini-batch size `1 ≤ m_s s` and narrow holonomy energy `0 < E₀ s`;
- **A3**: `t = 0` stage-0 tube initialization `‖θ 0 - P_{U 0}(θ 0)‖ ≤ δ_tube 0 ∧ W_max 0 ≤ B_loc 0`
  and `t = 0` transverse seeds `0 < δ_init s ≤ s_pos s 0` surviving to `T (s + 1)` and splitting
  by at least `ε_split s > 0` into `(P_{U (s+1)} - P_{U s})(θ (T (s + 1)))`;
- **A4**: Intra-valley Poincaré gap `0 < lam_in`, coherent signals `0 < β_s s` satisfying the SNR
  bound `2 * C_dir * √(M_frob_sq s / (lam_in * m_s s)) ≤ β_s s`, and `T K < T_mem`.

Proves in a single inductive zero-lookahead ratchet:
1. Expected stage margin growth rate `E_Ω[Δm s t] ≥ η * (β_s s / 2) > 0` from double suppression;
2. Local stage-`s` tube residence `‖θ t - P_{U s}(θ t)‖ ≤ δ_tube s` on `[T s, T (s + 1)]`, strict
   exit-time separation `T (s + 1) < τ_exit`, and smoothness-free `O(η^{-4/3})` holonomy tension
   ceiling `τ_k³ ≤ 4 * δ_tube(s)² / (η⁴ * E₀ s)` inside each stage tube;
3. `t = 0` transverse seed survival and exact **Pythagorean normal-distance strict contraction**
   `‖θ (T (s + 1)) - P_{U (s + 1)}(θ (T (s + 1)))‖ < δ_tube (s + 1)` handing off stage `s` to
   stage `s + 1` without mid-trajectory tube assumptions;
4. Ordered generalization window `0 = T 0 < T 1 < ... < T K < T_mem` with non-frozen prior-stage
   CE margin retention, Fisher attenuation, unmemorized noisy labels, and width-independent
   Cross-Hessian `stableRank` bounds. -/
theorem theorem_5D_four_premise_pythagorean_ratchet
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {K n_pool d_out : ℕ} (hn_pool : 0 < n_pool)
    (U : Fin (K + 1) → Submodule ℝ E)
    [∀ m : Fin (K + 1), (U m).HasOrthogonalProjection]
    [∀ m : Fin (K + 1), FiniteDimensional ℝ (U m)]
    (h_nested : ∀ s : Fin K, U s.castSucc ≤ U s.succ)
    (θ : ℕ → E) (W_max : ℕ → ℝ)
    (m_stage s_pos : Fin K → ℕ → ℝ) (m_noisy : ℕ → ℝ)
    (δ_tube B_loc : Fin (K + 1) → ℝ)
    -- A1: Non-catapult step-size envelope
    {η η_cat : ℝ} (hη : 0 < η) (hη_cat : η < η_cat)
    -- A2: Mini-batch sampling & narrow holonomy energy
    (m_s : Fin K → ℕ) (hm_s : ∀ s : Fin K, 1 ≤ m_s s)
    (E₀ : Fin K → ℝ) (hE₀ : ∀ s : Fin K, 0 < E₀ s)
    -- A3: t = 0 stage-0 tube initialization & transverse symmetry-breaking seeds
    (hθ0_tube : ‖θ 0 - ((U 0).starProjection (θ 0) : E)‖ ≤ δ_tube 0 ∧ W_max 0 ≤ B_loc 0)
    (hδ_mono : ∀ s : Fin K, δ_tube s.castSucc ≤ δ_tube s.succ)
    (hB_mono : ∀ s : Fin K, B_loc s.castSucc ≤ B_loc s.succ)
    (δ_init L_trans ε_split : Fin K → ℝ)
    (hδ_init : ∀ s : Fin K, 0 < δ_init s)
    (hseed0 : ∀ s : Fin K, δ_init s ≤ s_pos s 0)
    (hL_trans : ∀ s : Fin K, 0 ≤ L_trans s)
    (hsub_trans : ∀ s : Fin K, η * L_trans s < 1)
    (hε_split_pos : ∀ s : Fin K, 0 < ε_split s)
    -- A4: Poincaré gap, coherent signal SNR condition, and noisy memorization separation
    {lam_in C_dir γ₀ γ_mem β_noisy : ℝ}
    (hlam_in : 0 < lam_in) (hC_dir : 0 < C_dir) (hγ₀ : 0 < γ₀) (hβ_noisy : 0 < β_noisy)
    (β_s M_frob_sq m_init κ_pre g_self κ_ret M_buf : Fin K → ℝ)
    (hβ_s : ∀ s : Fin K, 0 < β_s s)
    (hM_nn : ∀ s : Fin K, 0 ≤ M_frob_sq s)
    (a_pool : Fin K → Fin n_pool → E)
    (ha_zero : ∀ s : Fin K, ∑ u : Fin n_pool, a_pool s u = 0)
    (hpoinc_pool : ∀ s : Fin K,
      (∑ u : Fin n_pool, ‖a_pool s u‖ ^ 2) / (n_pool : ℝ) ≤ M_frob_sq s / lam_in)
    (B_coh u_dir : Fin K → E) (hu_dir : ∀ s : Fin K, ‖u_dir s‖ ≤ C_dir)
    (hcoh_sig : ∀ s : Fin K, β_s s ≤ inner ℝ (u_dir s) (B_coh s))
    (hsnr : ∀ s : Fin K,
      2 * C_dir * Real.sqrt (M_frob_sq s / (lam_in * (m_s s : ℝ))) ≤ β_s s)
    (Δm : (s : Fin K) → ℕ → (Fin (m_s s) → Fin n_pool) → ℝ)
    (hΔm : ∀ (s : Fin K) (t : ℕ) (ω : Fin (m_s s) → Fin n_pool),
      η * (inner ℝ (u_dir s) (B_coh s) -
        ‖u_dir s‖ * ‖(1 / (m_s s : ℝ)) • ∑ r : Fin (m_s s), a_pool s (ω r)‖) ≤ Δm s t ω)
    -- Purely local causal stage dynamics (conditioned only on prior attenuation & local tube prefix)
    (h_local_boot : ∀ (s : Fin K) (t : ℕ),
      Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre s.val ≤ t →
      t < Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre (s.val + 1) →
      (∀ j : Fin K, j.val < s.val →
        1 - Paper.Math.Splitting.Multistage.ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j))) →
      (∀ τ : ℕ,
        Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre s.val ≤ τ →
        τ ≤ t →
        ‖θ τ - ((U s.castSucc).starProjection (θ τ) : E)‖ ≤ δ_tube s.castSucc ∧
          W_max τ ≤ B_loc s.castSucc) →
      ‖θ (t + 1) - ((U s.castSucc).starProjection (θ (t + 1)) : E)‖ ≤ δ_tube s.castSucc ∧
        W_max (t + 1) ≤ B_loc s.castSucc)
    (hs_surv : ∀ (s : Fin K) (t : ℕ),
      t < Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre (s.val + 1) →
      (1 - η * L_trans s) * s_pos s t ≤ s_pos s (t + 1))
    (h_split_amp : ∀ s : Fin K,
      let T_next :=
        Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre (s.val + 1)
      (1 - η * L_trans s) ^ T_next * δ_init s ≤ s_pos s T_next →
      ‖θ T_next - ((U s.castSucc).starProjection (θ T_next) : E)‖ ≤ δ_tube s.castSucc →
      ε_split s ≤
        ‖((U s.succ).starProjection (θ T_next) : E) -
          ((U s.castSucc).starProjection (θ T_next) : E)‖)
    (hm_init : ∀ s : Fin K, m_init s ≤ m_stage s 0)
    (hm_pre : ∀ (s : Fin K) (t : ℕ),
      t < Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre s.val →
      m_stage s t - η * κ_pre s ≤ m_stage s (t + 1))
    (hm_grow : ∀ (s : Fin K) (t : ℕ),
      Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre s.val ≤ t →
      t < Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre (s.val + 1) →
      (‖θ t - ((U s.castSucc).starProjection (θ t) : E)‖ ≤ δ_tube s.castSucc ∧
        W_max t ≤ B_loc s.castSucc) →
      (∀ j : Fin K, j.val < s.val →
        1 - Paper.Math.Splitting.Multistage.ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j))) →
      m_stage s t < γ₀ →
      m_stage s t +
        (∑ ω : Fin (m_s s) → Fin n_pool,
          Paper.Ch5.finitePoolBatchProb n_pool (m_s s) ω * Δm s t ω) ≤ m_stage s (t + 1))
    (hg_self : ∀ s : Fin K, 0 < g_self s)
    (hκ_ret : ∀ s : Fin K, 0 ≤ κ_ret s)
    (hM_buf_le : ∀ s : Fin K, M_buf s ≤ γ₀)
    (hrepair : ∀ s : Fin K, κ_ret s ≤ g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (M_buf s)))
    (hbuf : ∀ s : Fin K, η * κ_ret s < M_buf s)
    (hm_ret : ∀ (s : Fin K) (t : ℕ),
      (∀ j : Fin K, j.val < s.val →
        1 - Paper.Math.Splitting.Multistage.ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j))) →
      m_stage s t + η * (g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (m_stage s t)) - κ_ret s) ≤
        m_stage s (t + 1))
    (hm_noisy_init : m_noisy 0 < γ_mem)
    (hm_noisy_step : ∀ t : ℕ, m_noisy (t + 1) ≤ m_noisy t + η * β_noisy)
    (hsep_mem :
      Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre K <
        Nat.ceil ((γ_mem - m_noisy 0) / (η * β_noisy)))
    (v_M : ℕ → Fin d_out → E) :
    let T : ℕ → ℕ :=
      Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps γ₀ η m_init (fun j => β_s j / 2) κ_pre
    let T_mem : ℕ := Nat.ceil ((γ_mem - m_noisy 0) / (η * β_noisy))
    let P_tube : Fin K → ℕ → Prop := fun s t =>
      ‖θ t - ((U s.castSucc).starProjection (θ t) : E)‖ ≤ δ_tube s.castSucc ∧
        W_max t ≤ B_loc s.castSucc
    let ε_ret : Fin K → ℝ := fun s => (γ₀ - M_buf s) + η * κ_ret s
    -- (1) Direct SNR-derived expected 1-step margin growth rate ≥ η * (β_s / 2) > 0
    (∀ (s : Fin K) (t : ℕ),
      0 < η * (β_s s / 2) ∧
      η * (β_s s / 2) ≤
        ∑ ω : Fin (m_s s) → Fin n_pool,
          Paper.Ch5.finitePoolBatchProb n_pool (m_s s) ω * Δm s t ω) ∧
    -- (2) Local tube residence, exit stopping-time separation T (s + 1) < τ_exit, & O(η^{-4/3}) holonomy pinch
    (∀ s : Fin K,
      (∀ t : ℕ, T s.val ≤ t → t ≤ T (s.val + 1) → P_tube s t) ∧
      (∀ τ_exit : ℕ, T s.val ≤ τ_exit → ¬ P_tube s τ_exit → T (s.val + 1) < τ_exit) ∧
      (∀ (g₁ g₂ : E → E) (t : ℕ),
        ‖sgdStep g₂ η (sgdStep g₁ η (θ t)) -
          ((U s.castSucc).starProjection (sgdStep g₂ η (sgdStep g₁ η (θ t))) : E)‖ ≤
          δ_tube s.castSucc →
        ‖sgdStep g₁ η (sgdStep g₂ η (θ t)) -
          ((U s.castSucc).starProjection (sgdStep g₁ η (sgdStep g₂ η (θ t))) : E)‖ ≤
          δ_tube s.castSucc →
        ‖Paper.Math.DynamicEoS.orthComplProj (U s.castSucc) (sgdComm g₁ g₂ η (θ t))‖ ^ 2 ≤
          4 * (δ_tube s.castSucc) ^ 2 ∧
        ∀ τ_k : ℝ,
          η ^ 4 * τ_k ^ 3 * E₀ s ≤
            ‖Paper.Math.DynamicEoS.orthComplProj (U s.castSucc) (sgdComm g₁ g₂ η (θ t))‖ ^ 2 →
          τ_k ^ 3 ≤ 4 * (δ_tube s.castSucc) ^ 2 / (η ^ 4 * E₀ s))) ∧
    -- (3) t = 0 seed survival & exact Pythagorean normal-distance strict contraction at every handoff
    (∀ s : Fin K,
      0 < (1 - η * L_trans s) ^ (T (s.val + 1)) * δ_init s ∧
      (1 - η * L_trans s) ^ (T (s.val + 1)) * δ_init s ≤ s_pos s (T (s.val + 1)) ∧
      ‖θ (T (s.val + 1)) - ((U s.succ).starProjection (θ (T (s.val + 1))) : E)‖ ^ 2 ≤
        (δ_tube s.castSucc) ^ 2 - (ε_split s) ^ 2 ∧
      ‖θ (T (s.val + 1)) - ((U s.succ).starProjection (θ (T (s.val + 1))) : E)‖ ^ 2 <
        (δ_tube s.castSucc) ^ 2 ∧
      ‖θ (T (s.val + 1)) - ((U s.succ).starProjection (θ (T (s.val + 1))) : E)‖ <
        δ_tube s.succ) ∧
    -- (4) Ordered generalization window, prior-stage CE margin retention, & width-independent stableRank cap
    ((T 0 = 0 ∧ 0 < T_mem ∧ (∀ s : Fin K, T s.val < T (s.val + 1)) ∧ T K < T_mem) ∧
      (∀ s : Fin K,
        0 < γ₀ - ε_ret s ∧
        (∃ t_hit : ℕ, T s.val ≤ t_hit ∧ t_hit ≤ T (s.val + 1) ∧
          γ₀ ≤ m_stage s t_hit ∧ 0 < m_stage s t_hit) ∧
        ∀ t : ℕ, T (s.val + 1) ≤ t →
          γ₀ - ε_ret s ≤ m_stage s t ∧
          1 - Paper.Math.Splitting.Multistage.ceProb (m_stage s t) ≤ Real.exp (-(γ₀ - ε_ret s)) ∧
          Paper.Math.Splitting.Multistage.ceFisherWeight (m_stage s t) ≤ Real.exp (-(γ₀ - ε_ret s)) ∧
          (2 / η_cat) * Real.exp (γ₀ - ε_ret s) <
            2 / (η * Paper.Math.Splitting.Multistage.ceFisherWeight (m_stage s t))) ∧
      (∀ t : ℕ, T K ≤ t → t < T_mem →
        (∀ s : Fin K, γ₀ - ε_ret s ≤ m_stage s t) ∧ m_noisy t < γ_mem) ∧
      (∀ (t : ℕ) (m : Fin (K + 1)),
        0 < ‖Paper.Ch5.colLinMap (fun j => ((U m).starProjection (v_M t j) : E))‖ →
        Paper.Ch5.stableRank (v_M t) ≤
          (Module.finrank ℝ (U m) : ℝ) +
            Paper.Ch5.colFrobNormSq
              (fun j => v_M t j - ((U m).starProjection (v_M t j) : E)) /
            ‖Paper.Ch5.colLinMap (fun j => ((U m).starProjection (v_M t j) : E))‖ ^ 2)) := by
  intro T T_mem P_tube ε_ret
  have hη_cat_pos : 0 < η_cat := lt_trans hη hη_cat
  have hm_s_pos : ∀ s : Fin K, 0 < m_s s := fun s => Nat.lt_of_lt_of_le Nat.zero_lt_one (hm_s s)
  have hfloor_eq : ∀ s : Fin K, γ₀ - ε_ret s = M_buf s - η * κ_ret s := fun s => by
    dsimp [ε_ret]; ring
  -- Step 1: SNR -> expected 1-step margin growth rate η * (β_s s / 2)
  have hsnr_rate : ∀ (s : Fin K) (t : ℕ),
      0 < η * (β_s s / 2) ∧
      η * (β_s s / 2) ≤
        ∑ ω : Fin (m_s s) → Fin n_pool,
          Paper.Ch5.finitePoolBatchProb n_pool (m_s s) ω * Δm s t ω := by
    intro s t
    have h := stochastic_snr_implies_stage_margin_growth
      hn_pool (hm_s_pos s) (a_pool s) (ha_zero s) hη hlam_in (hM_nn s)
      (hβ_s s) hC_dir (hpoinc_pool s) (B_coh s) (u_dir s) (hu_dir s)
      (hcoh_sig s) (hsnr s) (Δm s t) (hΔm s t)
    exact ⟨h.2.2.1.2, h.2.2.2⟩
  -- Step 2: Pre-stage margin lower bound from t = 0 up to T s.val
  have hpre_floor : ∀ s : Fin K,
      m_init s - (T s.val : ℝ) * (η * κ_pre s) ≤ m_stage s (T s.val) := by
    intro s
    suffices h : ∀ n ≤ T s.val, m_init s - (n : ℝ) * (η * κ_pre s) ≤ m_stage s n by
      exact h (T s.val) le_rfl
    intro n
    induction n with
    | zero =>
      intro _
      simpa using hm_init s
    | succ n ih =>
      intro hn1
      have hn_lt : n < T s.val := Nat.lt_of_succ_le hn1
      have hih := ih (Nat.le_of_lt hn_lt)
      have hstep := hm_pre s n hn_lt
      push_cast
      linarith
  -- Step 3: t = 0 transverse seed survival up to T (s.val + 1)
  have hsurv_all : ∀ s : Fin K,
      0 < (1 - η * L_trans s) ^ (T (s.val + 1)) * δ_init s ∧
      (1 - η * L_trans s) ^ (T (s.val + 1)) * δ_init s ≤ s_pos s (T (s.val + 1)) :=
    fun s => Paper.Math.Splitting.Multistage.transverse_seed_survival_from_t0
      (hδ_init s) (hseed0 s) hη (hL_trans s) (hsub_trans s) (hs_surv s)
  -- Step 4: Zero-lookahead K-stage inductive ratchet (local tube bootstrap + Pythagorean handoff)
  let StageClosed (s : Fin K) : Prop :=
    (∀ t : ℕ, T s.val ≤ t → t ≤ T (s.val + 1) → P_tube s t) ∧
    (∀ τ_exit : ℕ, T s.val ≤ τ_exit → ¬ P_tube s τ_exit → T (s.val + 1) < τ_exit) ∧
    (‖θ (T (s.val + 1)) - ((U s.succ).starProjection (θ (T (s.val + 1))) : E)‖ ^ 2 ≤
        (δ_tube s.castSucc) ^ 2 - (ε_split s) ^ 2 ∧
      ‖θ (T (s.val + 1)) - ((U s.succ).starProjection (θ (T (s.val + 1))) : E)‖ ^ 2 <
        (δ_tube s.castSucc) ^ 2 ∧
      ‖θ (T (s.val + 1)) - ((U s.succ).starProjection (θ (T (s.val + 1))) : E)‖ <
        δ_tube s.succ) ∧
    (0 < M_buf s - η * κ_ret s ∧
      (∃ t_hit : ℕ, T s.val ≤ t_hit ∧ t_hit ≤ T (s.val + 1) ∧ γ₀ ≤ m_stage s t_hit) ∧
      (∀ t : ℕ, T (s.val + 1) ≤ t →
        M_buf s - η * κ_ret s ≤ m_stage s t ∧
        1 - Paper.Math.Splitting.Multistage.ceProb (m_stage s t) ≤ Real.exp (-(M_buf s - η * κ_ret s))))
  have hratchet : ∀ n : ℕ, (hn : n ≤ K) →
      (‖θ (T n) - ((U ⟨n, Nat.lt_succ_of_le hn⟩).starProjection (θ (T n)) : E)‖ ≤
          δ_tube ⟨n, Nat.lt_succ_of_le hn⟩ ∧
        W_max (T n) ≤ B_loc ⟨n, Nat.lt_succ_of_le hn⟩) ∧
      (∀ s : Fin K, s.val < n → StageClosed s) := by
    intro n
    induction n with
    | zero =>
      intro hn
      have h0_fin : (⟨0, Nat.lt_succ_of_le hn⟩ : Fin (K + 1)) = 0 := rfl
      have hT0 : T 0 = 0 := rfl
      rw [h0_fin, hT0]
      exact ⟨hθ0_tube, fun s hs => by omega⟩
    | succ n ih =>
      intro hn1
      have hn_lt : n < K := hn1
      have hn : n ≤ K := Nat.le_of_lt hn_lt
      obtain ⟨h_in_n, h_prev⟩ := ih hn
      let s : Fin K := ⟨n, hn_lt⟩
      have hs_cast : s.castSucc = ⟨n, Nat.lt_succ_of_le hn⟩ := rfl
      have hPs_start : P_tube s (T s.val) := by
        dsimp [P_tube, s]
        simpa [hs_cast] using h_in_n
      have hprior : ∀ t : ℕ, T s.val ≤ t →
          ∀ j : Fin K, j.val < s.val →
            1 - Paper.Math.Splitting.Multistage.ceProb (m_stage j t) ≤
              Real.exp (-(M_buf j - η * κ_ret j)) := by
        intro t ht j hj
        have hj_lt : j.val < n := hj
        have hTj_le : T (j.val + 1) ≤ T s.val :=
          cumulativeSnrSteps_mono γ₀ η m_init (fun i => β_s i / 2) κ_pre (by omega)
        exact ((h_prev j hj_lt).2.2.2.2.2 t (le_trans hTj_le ht)).2
      -- Local stopping-time tube bootstrap on [T s.val, T (s.val + 1)]
      set m_low := m_init s - (T s.val : ℝ) * (η * κ_pre s)
      set ΔN := Paper.Math.Splitting.Multistage.discreteStageStepCount γ₀ η m_low (β_s s / 2)
      have hT_succ : T (s.val + 1) = T s.val + ΔN := by
        dsimp [T, ΔN, m_low]
        simp only [Paper.Math.Splitting.Multistage.discreteCumulativeStageSteps, s.isLt, ↓reduceDIte, Fin.eta]
      have hboot_s : ∀ t : ℕ, T s.val ≤ t → t < T s.val + ΔN →
          (∀ τ : ℕ, T s.val ≤ τ → τ ≤ t → P_tube s τ) → P_tube s (t + 1) := by
        intro t hlo hhi hhist
        rw [← hT_succ] at hhi
        exact h_local_boot s t hlo hhi (hprior t hlo) hhist
      obtain ⟨htub_hor, hexit_hor⟩ := first_exit_horizon_tube_bootstrap hPs_start hboot_s
      have htub_s : ∀ t : ℕ, T s.val ≤ t → t ≤ T (s.val + 1) → P_tube s t := by
        intro t hlo hhi
        rw [hT_succ] at hhi
        exact htub_hor t hlo hhi
      have hexit_s : ∀ τ_exit : ℕ, T s.val ≤ τ_exit → ¬ P_tube s τ_exit →
          T (s.val + 1) < τ_exit := by
        intro τ_exit hlo hnot
        rw [hT_succ]
        exact hexit_hor τ_exit hlo hnot
      -- Margin hitting inside [T s.val, T (s.val + 1)] using proven local tube residence + SNR drift
      have hex_hit : ∃ k ≤ ΔN, γ₀ ≤ m_stage s (T s.val + k) := by
        by_contra hno
        push Not at hno
        have hgrow_k : ∀ k ≤ ΔN,
            m_low + (k : ℝ) * (η * (β_s s / 2)) ≤ m_stage s (T s.val + k) := by
          intro k
          induction k with
          | zero =>
            intro _
            simpa [m_low] using hpre_floor s
          | succ k ihk =>
            intro hk1
            have hk_le : k ≤ ΔN := Nat.le_of_succ_le hk1
            have hihk := ihk hk_le
            have hlt_T : T s.val + k < T (s.val + 1) := by rw [hT_succ]; omega
            have hPt : P_tube s (T s.val + k) :=
              htub_s (T s.val + k) (Nat.le_add_right _ _) (Nat.le_of_lt hlt_T)
            have hlt_γ : m_stage s (T s.val + k) < γ₀ := hno k hk_le
            have hstep_m := hm_grow s (T s.val + k) (Nat.le_add_right _ _) hlt_T hPt
              (hprior (T s.val + k) (Nat.le_add_right _ _)) hlt_γ
            have hrate_s := (hsnr_rate s (T s.val + k)).2
            have hidx : T s.val + (k + 1) = (T s.val + k) + 1 := by omega
            rw [hidx]
            push_cast
            linarith
        set N_ceil := Nat.ceil ((γ₀ - m_low) / (η * (β_s s / 2)))
        have hN_le : N_ceil ≤ ΔN := le_max_right 1 N_ceil
        have hat_ceil := hgrow_k N_ceil hN_le
        have hηα_pos : 0 < η * (β_s s / 2) := (hsnr_rate s 0).1
        have hmul_ge : γ₀ - m_low ≤ (N_ceil : ℝ) * (η * (β_s s / 2)) :=
          (div_le_iff₀ hηα_pos).mp (Nat.le_ceil _)
        have hcontra : m_stage s (T s.val + N_ceil) < γ₀ := hno N_ceil hN_le
        linarith
      rcases hex_hit with ⟨k_hit, hk_le, hk_ge⟩
      set t_hit := T s.val + k_hit
      have ht_hit_lo : T s.val ≤ t_hit := Nat.le_add_right _ _
      have ht_hit_hi : t_hit ≤ T (s.val + 1) := by rw [hT_succ]; omega
      have hret_s := Paper.Math.Splitting.Multistage.ce_notch_retention_uniform
        hη (hg_self s) (hκ_ret s) (hM_buf_le s) (hrepair s) (hbuf s) hk_ge
        (fun t ht => hm_ret s t (hprior t (le_trans ht_hit_lo ht)))
      have hret_post : ∀ t : ℕ, T (s.val + 1) ≤ t →
          M_buf s - η * κ_ret s ≤ m_stage s t ∧
          1 - Paper.Math.Splitting.Multistage.ceProb (m_stage s t) ≤ Real.exp (-(M_buf s - η * κ_ret s)) := by
        intro t ht
        have hge_hit : t_hit ≤ t := le_trans ht_hit_hi ht
        have hshift : t = t_hit + (t - t_hit) := by omega
        rw [hshift]
        exact hret_s.2 (t - t_hit)
      -- Pythagorean strict normal-distance contraction at T (s.val + 1) handing off to stage s + 1
      have hP_end : P_tube s (T (s.val + 1)) :=
        htub_s (T (s.val + 1))
          (Nat.le_of_lt (cumulativeSnrSteps_lt_succ γ₀ η m_init (fun i => β_s i / 2) κ_pre s))
          le_rfl
      have hsplit_end :
          ε_split s ≤
            ‖((U s.succ).starProjection (θ (T (s.val + 1))) : E) -
              ((U s.castSucc).starProjection (θ (T (s.val + 1))) : E)‖ :=
        h_split_amp s (hsurv_all s).2 hP_end.1
      have hpyth_end := pythagorean_stage_handoff_strict_contraction
        (h_nested s) (θ (T (s.val + 1))) hP_end.1 (hε_split_pos s) hsplit_end (hδ_mono s)
      have hs_closed : StageClosed s :=
        ⟨htub_s, hexit_s, hpyth_end, ⟨hret_s.1, ⟨t_hit, ht_hit_lo, ht_hit_hi, hk_ge⟩, hret_post⟩⟩
      have hs_succ_fin : s.succ = (⟨n + 1, Nat.lt_succ_of_le hn1⟩ : Fin (K + 1)) := rfl
      have hnext_tube :
          ‖θ (T (n + 1)) -
              ((U ⟨n + 1, Nat.lt_succ_of_le hn1⟩).starProjection (θ (T (n + 1))) : E)‖ ≤
            δ_tube ⟨n + 1, Nat.lt_succ_of_le hn1⟩ ∧
          W_max (T (n + 1)) ≤ B_loc ⟨n + 1, Nat.lt_succ_of_le hn1⟩ := by
        have hW_next : W_max (T (s.val + 1)) ≤ B_loc s.succ := le_trans hP_end.2 (hB_mono s)
        exact ⟨by simpa [s, hs_succ_fin] using hpyth_end.2.2.le,
          by simpa [s, hs_succ_fin] using hW_next⟩
      refine ⟨hnext_tube, ?_⟩
      intro j hj
      by_cases hlt : j.val < n
      · exact h_prev j hlt
      · have hjeq : j = s := Fin.ext (by dsimp [s]; omega)
        rwa [hjeq]
  have hall_closed : ∀ s : Fin K, StageClosed s := fun s => (hratchet K le_rfl).2 s s.isLt
  -- Step 5: Discrete noisy-label memorization bound
  have hT_mem_pos : 0 < T_mem :=
    Nat.ceil_pos.mpr (div_pos (sub_pos.mpr hm_noisy_init) (mul_pos hη hβ_noisy))
  have hnoisy_lin : ∀ t : ℕ, m_noisy t ≤ m_noisy 0 + (t : ℝ) * (η * β_noisy) := by
    intro t
    induction t with
    | zero => simp
    | succ t ih =>
      have hst := hm_noisy_step t
      push_cast; linarith
  have hnoisy_lt : ∀ t : ℕ, t < T_mem → m_noisy t < γ_mem := by
    intro t ht
    have hηβ_pos : 0 < η * β_noisy := mul_pos hη hβ_noisy
    have hlt_mul : (t : ℝ) * (η * β_noisy) < γ_mem - m_noisy 0 :=
      (lt_div_iff₀ hηβ_pos).mp (Nat.lt_ceil.mp ht)
    linarith [hnoisy_lin t]
  -- Assemble all four conclusions
  refine ⟨hsnr_rate, ?_, ?_, ?_⟩
  · -- (2) Local tube residence, exit separation, and smoothness-free O(η^{-4/3}) holonomy ceiling
    intro s
    obtain ⟨htub_s, hexit_s, _, _⟩ := hall_closed s
    refine ⟨htub_s, hexit_s, ?_⟩
    intro g₁ g₂ t h12 h21
    have hcomm := (Paper.Math.DynamicEoS.subspace_tube_normal_commutator_bound (U s.castSucc)
      g₁ g₂ η (δ_tube s.castSucc) (θ t) h12 h21).2
    refine ⟨hcomm, ?_⟩
    intro τ_k hpinch
    have hden : 0 < η ^ 4 * E₀ s := mul_pos (pow_pos hη 4) (hE₀ s)
    rw [le_div_iff₀ hden]
    have hcomb : η ^ 4 * τ_k ^ 3 * E₀ s ≤ 4 * (δ_tube s.castSucc) ^ 2 :=
      le_trans hpinch hcomm
    linarith
  · -- (3) t = 0 seed survival & exact Pythagorean strict contraction at handoff
    intro s
    obtain ⟨hsurv_pos, hsurv_le⟩ := hsurv_all s
    obtain ⟨_, _, ⟨hp1, hp2, hp3⟩, _⟩ := hall_closed s
    exact ⟨hsurv_pos, hsurv_le, hp1, hp2, hp3⟩
  · -- (4) Generalization window, non-frozen CE retention, and width-independent stableRank bound
    refine ⟨⟨rfl, hT_mem_pos,
      fun s => cumulativeSnrSteps_lt_succ γ₀ η m_init (fun i => β_s i / 2) κ_pre s,
      hsep_mem⟩, ?_, ?_, ?_⟩
    · intro s
      obtain ⟨_, _, _, ⟨hfl_pos, ⟨t_hit, hlo, hhi, hge⟩, hret_all⟩⟩ := hall_closed s
      rw [hfloor_eq s]
      refine ⟨hfl_pos, ⟨t_hit, hlo, hhi, hge, lt_of_lt_of_le hγ₀ hge⟩, ?_⟩
      intro t ht
      obtain ⟨hm_ge, htail⟩ := hret_all t ht
      have hp_pos : 0 < Paper.Math.Splitting.Multistage.ceProb (m_stage s t) := by
        unfold Paper.Math.Splitting.Multistage.ceProb
        exact inv_pos.mpr (by positivity)
      have hp_lt1 : Paper.Math.Splitting.Multistage.ceProb (m_stage s t) < 1 := by
        unfold Paper.Math.Splitting.Multistage.ceProb
        rw [inv_lt_one_iff₀]
        right
        linarith [Real.exp_pos (-(m_stage s t))]
      have hw_pos : 0 < Paper.Math.Splitting.Multistage.ceFisherWeight (m_stage s t) := by
        unfold Paper.Math.Splitting.Multistage.ceFisherWeight
        exact mul_pos hp_pos (sub_pos.mpr hp_lt1)
      have hw_le :
          Paper.Math.Splitting.Multistage.ceFisherWeight (m_stage s t) ≤
            Real.exp (-(M_buf s - η * κ_ret s)) := by
        unfold Paper.Math.Splitting.Multistage.ceFisherWeight
        exact (mul_le_of_le_one_left (sub_nonneg.mpr hp_lt1.le) hp_lt1.le).trans htail
      have heos_cat :
          (2 / η_cat) * Real.exp (M_buf s - η * κ_ret s) <
            2 / (η * Paper.Math.Splitting.Multistage.ceFisherWeight (m_stage s t)) := by
        rw [show (2 / η_cat) * Real.exp (M_buf s - η * κ_ret s) =
            (2 * Real.exp (M_buf s - η * κ_ret s)) / η_cat by ring]
        rw [div_lt_div_iff₀ hη_cat_pos (mul_pos hη hw_pos)]
        have hexp_w :
            Real.exp (M_buf s - η * κ_ret s) *
              Paper.Math.Splitting.Multistage.ceFisherWeight (m_stage s t) ≤ 1 := by
          calc Real.exp (M_buf s - η * κ_ret s) *
                Paper.Math.Splitting.Multistage.ceFisherWeight (m_stage s t)
              ≤ Real.exp (M_buf s - η * κ_ret s) *
                  Real.exp (-(M_buf s - η * κ_ret s)) :=
                mul_le_mul_of_nonneg_left hw_le (Real.exp_pos _).le
            _ = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
        have hmul_η :
            η * (Real.exp (M_buf s - η * κ_ret s) *
              Paper.Math.Splitting.Multistage.ceFisherWeight (m_stage s t)) ≤ η := by
          simpa using mul_le_mul_of_nonneg_left hexp_w hη.le
        nlinarith
      exact ⟨hm_ge, htail, hw_le, heos_cat⟩
    · intro t ht_lo ht_hi
      refine ⟨fun s => ?_, hnoisy_lt t ht_hi⟩
      rw [hfloor_eq s]
      have hTs_le : T (s.val + 1) ≤ T K :=
        cumulativeSnrSteps_mono γ₀ η m_init (fun i => β_s i / 2) κ_pre
          (Nat.succ_le_of_lt s.isLt)
      exact ((hall_closed s).2.2.2.2.2 t (le_trans hTs_le ht_lo)).1
    · intro t m hop_pos
      exact (stableRank_bound_near_coherent_subspace (v_M t) (U m) hop_pos).2.2

end
end
end Paper.CoherentFitting
