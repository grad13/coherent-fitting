module

public import Paper.Math.Core.Base
public import Paper.Math.DynamicEoS.SubEoSAndSelfStabilization
public import Paper.Math.DynamicEoS.HolonomyScaling
public import Paper.Math.DynamicEoS.SubspaceTubeHolonomy
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Math.Splitting.CapacityRelease
import Mathlib.Tactic

/-!
# Chapter 5 (StageSplitting.3) — Discrete K-Stage Sub-EoS Closure and Multiclass Softmax

Section 5 of Bridge 5C: `t = 0` transverse seed survival, discrete-time K-stage sub-EoS
closure, `softmax_hessian_margin_attenuation`, and `coarse_superclass_softmax_hessian_attenuation_and_fine_drive`.
-/

namespace Paper.Math.Splitting.Multistage

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 5: `t = 0` Transverse Seed Survival, Discrete-Time (`t : ℕ`) `K`-Stage Sub-EoS Closure, and Multiclass Softmax Fisher Release -/

/-- **Theorem 5C.12 (`transverse_seed_survival_from_t0`)**:
Eradicates mid-trajectory transverse seed assumptions (`δ_{s+1}(T_s) ≥ ε₀`): if at `t = 0` the
initial transverse asymmetry satisfies `0 < δ_init ≤ s_pos 0` and pre-saturation steps `t < T_k`
obey the contraction lower bound `(1 - η * L_trans) * s_pos t ≤ s_pos (t + 1)` with `0 < η`,
`0 ≤ L_trans`, and `η * L_trans < 1`, then a strictly positive transverse seed
`0 < (1 - η * L_trans) ^ T_k * δ_init ≤ s_pos T_k` survives at step `T_k`. -/
theorem transverse_seed_survival_from_t0
    {s_pos : ℕ → ℝ} {δ_init η L_trans : ℝ} {T_k : ℕ}
    (hδ : 0 < δ_init) (hseed0 : δ_init ≤ s_pos 0)
    (hη : 0 < η) (hL : 0 ≤ L_trans) (hsub : η * L_trans < 1)
    (hstep_pre : ∀ t < T_k, (1 - η * L_trans) * s_pos t ≤ s_pos (t + 1)) :
    0 < (1 - η * L_trans) ^ T_k * δ_init ∧
      (1 - η * L_trans) ^ T_k * δ_init ≤ s_pos T_k := by
  have hηL_nn : 0 ≤ η * L_trans := mul_nonneg hη.le hL
  have hfac_pos : 0 < 1 - η * L_trans := by linarith
  have hfac_le1 : 1 - η * L_trans ≤ 1 := by linarith
  have _ := hfac_le1
  have hsurv : ∀ t ≤ T_k, (1 - η * L_trans) ^ t * δ_init ≤ s_pos t := by
    intro t
    induction t with
    | zero =>
      intro _
      simpa using hseed0
    | succ t ih =>
      intro ht1
      have ht_lt : t < T_k := Nat.lt_of_succ_le ht1
      have hih : (1 - η * L_trans) ^ t * δ_init ≤ s_pos t := ih (Nat.le_of_lt ht_lt)
      calc (1 - η * L_trans) ^ (t + 1) * δ_init
          = (1 - η * L_trans) * ((1 - η * L_trans) ^ t * δ_init) := by rw [pow_succ']; ring
        _ ≤ (1 - η * L_trans) * s_pos t := mul_le_mul_of_nonneg_left hih hfac_pos.le
        _ ≤ s_pos (t + 1) := hstep_pre t ht_lt
  exact ⟨mul_pos (pow_pos hfac_pos T_k) hδ, hsurv T_k le_rfl⟩

/-- **Theorem 5C.13 (`two_stage_dynamic_splitting_from_t0`)**:
Combines `transverse_seed_survival_from_t0` directly with `two_stage_dynamic_splitting` so that
the transverse symmetry-breaking seed is specified purely at initialization `t = 0`
(`0 < δ_init ≤ s_pos 0`) rather than at the mid-trajectory crossing step `T_k`. -/
theorem two_stage_dynamic_splitting_from_t0
    {m_k m_next s_pos : ℕ → ℝ}
    {M₀ η g_k g_next g_next_mac κ_kn κ_nk M_buf δ_init L_trans r_star m_min : ℝ}
    {T_k : ℕ}
    (hM₀ : 0 < M₀) (hη : 0 < η) (hg_k : 0 < g_k) (hg_next : 0 < g_next)
    (hg_mac : 0 < g_next_mac) (hκ_kn : 0 ≤ κ_kn) (hκ_nk : 0 ≤ κ_nk)
    (hM_buf_le : M_buf ≤ M₀)
    (hrepair : κ_nk ≤ g_k * (1 - ceProb M_buf))
    (hbuf : η * κ_nk < M_buf)
    (hmk_init : M₀ ≤ m_k T_k)
    (hmnext_pre : m_next T_k < M₀)
    (hδ_init : 0 < δ_init) (hseed0 : δ_init ≤ s_pos 0)
    (hL_trans : 0 ≤ L_trans) (hsub_trans : η * L_trans < 1)
    (hstep_pre : ∀ t < T_k, (1 - η * L_trans) * s_pos t ≤ s_pos (t + 1))
    (hr_star : 0 < r_star) (hm_min_le : m_min ≤ M₀)
    (hγ_pos : 0 < g_next * (1 - ceProb M₀) - κ_kn * Real.exp (-(M_buf - η * κ_nk)))
    (hγ_mac_pos : 0 < g_next_mac * (1 - ceProb M₀) - κ_kn * Real.exp (-(M_buf - η * κ_nk)))
    (hstep_k : ∀ t : ℕ, T_k ≤ t →
      m_k t + η * (g_k * (1 - ceProb (m_k t)) - κ_nk * (1 - ceProb (m_next t))) ≤ m_k (t + 1))
    (hstep_s : ∀ t : ℕ, T_k ≤ t → m_next t < M₀ →
      (1 + η * (g_next * (1 - ceProb (m_next t)) - κ_kn * (1 - ceProb (m_k t)))) * s_pos t ≤
        s_pos (t + 1))
    (hstep_next : ∀ t : ℕ, T_k ≤ t → m_next t < M₀ → r_star ≤ s_pos t →
      m_min ≤ m_next t ∧
        m_next t + η * (g_next_mac * (1 - ceProb (m_next t)) - κ_kn * (1 - ceProb (m_k t))) ≤
          m_next (t + 1)) :
    let ε_Tk := (1 - η * L_trans) ^ T_k * δ_init
    let M_floor := M_buf - η * κ_nk
    let γ_min := g_next * (1 - ceProb M₀) - κ_kn * Real.exp (-M_floor)
    let γ_min_mac := g_next_mac * (1 - ceProb M₀) - κ_kn * Real.exp (-M_floor)
    let N_amp := ampSteps ε_Tk r_star η γ_min
    let N_lin := Nat.ceil ((M₀ - m_min) / (η * γ_min_mac))
    (0 < ε_Tk ∧ ε_Tk ≤ s_pos T_k) ∧
    (0 < M_floor ∧ ∀ r : ℕ, M_floor ≤ m_k (T_k + r)) ∧
    ∃ T_next : ℕ,
      T_k < T_next ∧
      T_next ≤ T_k + N_amp + N_lin ∧
      M₀ ≤ m_next T_next ∧
      (∀ t : ℕ, T_k ≤ t → t < T_next → m_next t < M₀) ∧
      (1 + η * γ_min) * ε_Tk ≤ s_pos T_next := by
  dsimp only
  obtain ⟨hε_pos, hε_seed⟩ :=
    transverse_seed_survival_from_t0 hδ_init hseed0 hη hL_trans hsub_trans hstep_pre
  have hsplit := two_stage_dynamic_splitting
    hM₀ hη hg_k hg_next hg_mac hκ_kn hκ_nk hM_buf_le hrepair hbuf
    hmk_init hmnext_pre hε_pos hr_star hm_min_le hε_seed
    hγ_pos hγ_mac_pos hstep_k hstep_s hstep_next
  exact ⟨⟨hε_pos, hε_seed⟩, hsplit.1, hsplit.2⟩

/-- Discrete 1-stage step budget `max 1 ⌈(γ₀ - m_low) / (η * α_s)⌉₊` on `ℕ`. -/
def discreteStageStepCount (γ₀ η m_low α_s : ℝ) : ℕ :=
  max 1 (Nat.ceil ((γ₀ - m_low) / (η * α_s)))

/-- Recursive discrete cumulative stage milestones `0 = T 0 < T 1 < ... < T K` on `ℕ`
accounting for `t = 0` initial margins `m_init s` and pre-stage drift `κ_pre s`. -/
def discreteCumulativeStageSteps {K : ℕ} (γ₀ η : ℝ)
    (m_init α κ_pre : Fin K → ℝ) : ℕ → ℕ
  | 0 => 0
  | k + 1 =>
    let T_k := discreteCumulativeStageSteps γ₀ η m_init α κ_pre k
    if hk : k < K then
      let s : Fin K := ⟨k, hk⟩
      T_k + discreteStageStepCount γ₀ η (m_init s - (T_k : ℝ) * (η * κ_pre s)) (α s)
    else
      T_k

private lemma discreteCumulativeStageSteps_step_le {K : ℕ} (γ₀ η : ℝ)
    (m_init α κ_pre : Fin K → ℝ) (k : ℕ) :
    discreteCumulativeStageSteps γ₀ η m_init α κ_pre k ≤
      discreteCumulativeStageSteps γ₀ η m_init α κ_pre (k + 1) := by
  simp only [discreteCumulativeStageSteps]
  split_ifs
  · exact Nat.le_add_right _ _
  · exact le_rfl

private lemma discreteCumulativeStageSteps_mono {K : ℕ} (γ₀ η : ℝ)
    (m_init α κ_pre : Fin K → ℝ) {a b : ℕ} (hab : a ≤ b) :
    discreteCumulativeStageSteps γ₀ η m_init α κ_pre a ≤
      discreteCumulativeStageSteps γ₀ η m_init α κ_pre b := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hab
  induction d with
  | zero => simp
  | succ d ih =>
    exact le_trans (ih (Nat.le_add_right a d))
      (discreteCumulativeStageSteps_step_le γ₀ η m_init α κ_pre (a + d))

private lemma discreteCumulativeStageSteps_lt_succ {K : ℕ} (γ₀ η : ℝ)
    (m_init α κ_pre : Fin K → ℝ) (s : Fin K) :
    discreteCumulativeStageSteps γ₀ η m_init α κ_pre s.val <
      discreteCumulativeStageSteps γ₀ η m_init α κ_pre (s.val + 1) := by
  simp only [discreteCumulativeStageSteps, s.isLt, ↓reduceDIte, Fin.eta]
  have h1 : 1 ≤ discreteStageStepCount γ₀ η
      (m_init s - (discreteCumulativeStageSteps γ₀ η m_init α κ_pre s.val : ℝ) * (η * κ_pre s))
      (α s) := le_max_left 1 _
  omega

/-- **Theorem 5C.14 (`theorem_5C_discrete_subEoS_coherent_fitting_from_t0`)**:
Genuinely inductive discrete-time (`t : ℕ`) `K`-stage coherent-fitting and Regime-I Sub-EoS
closure theorem from `t = 0` with **zero** continuous-time `t : ℝ`, **zero** mid-trajectory
assumptions, and **zero** abstract `hstage_dyn` implications:
1. Chains `K` discrete stages `0 = T 0 < T 1 < ... < T K` on `t : ℕ`, where each stage `s` starts
   from its `t = 0` bound `m_init s ≤ m_stage s 0`, drifts by at most `η * κ_pre s` per step before
   `T s.val`, advances via actual discrete 1-step margin growth
   `m_stage s t + η * α s ≤ m_stage s (t + 1)` while `< γ₀` once prior stages have attenuated, hits
   `γ₀` in `Nat.ceil` steps inside `[T s.val, T (s.val + 1)]`, and retains
   `m_stage s t ≥ γ₀ - ε_ret s > 0` for all `t ≥ T (s.val + 1)` via `ce_notch_retention_uniform`;
2. Bounds discrete noisy-label memorization `m_noisy (t + 1) ≤ m_noisy t + η * β_noisy` from
   `m_noisy 0 < γ_mem`, guaranteeing `m_noisy t < γ_mem` for all `t < T_mem_nat`;
3. Connects on the **same discrete step axis `t : ℕ`** (`T K < T_mem_nat ≤ T_env`) to
   `Paper.Math.DynamicEoS.regimeI_subEoS_invariance_up_to_T_env` (`r t ≤ r_EoS ∧ S t ≤ 2 / η` for all
   `t ∈ [T K, T_mem_nat)`) and `O(η⁻⁴/³)` discrete-holonomy pinching. -/
theorem theorem_5C_discrete_subEoS_coherent_fitting_from_t0
    {K : ℕ} (L : ℕ)
    (η η_cat c_CE c_g R r₀ r_EoS lam_w E₀ D_max γ₀ γ_mem β_noisy : ℝ)
    (r S : ℕ → ℝ)
    (m_stage : Fin K → ℕ → ℝ) (m_noisy : ℕ → ℝ)
    (m_init α g_self κ_pre κ_ret M_buf : Fin K → ℝ)
    (hη : 0 < η) (hη_cat : η < η_cat)
    (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < r_EoS)
    (hEoS_def : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η)
    (hr_init : r 0 = r₀)
    (hr_step : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L)
    (hS_env : ∀ t, S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L))
    (hlam : 0 < lam_w) (hE₀ : 0 < E₀) (hDmax : 0 < D_max)
    (hγ₀ : 0 < γ₀) (hβ_noisy : 0 < β_noisy)
    (hα : ∀ s : Fin K, 0 < α s)
    (hg_self : ∀ s : Fin K, 0 < g_self s)
    (hκ_pre : ∀ s : Fin K, 0 ≤ κ_pre s)
    (hκ_ret : ∀ s : Fin K, 0 ≤ κ_ret s)
    (hM_buf_le : ∀ s : Fin K, M_buf s ≤ γ₀)
    (hrepair : ∀ s : Fin K, κ_ret s ≤ g_self s * (1 - ceProb (M_buf s)))
    (hbuf : ∀ s : Fin K, η * κ_ret s < M_buf s)
    (hm_init : ∀ s : Fin K, m_init s ≤ m_stage s 0)
    (hm_pre : ∀ (s : Fin K) (t : ℕ),
      t < discreteCumulativeStageSteps γ₀ η m_init α κ_pre s.val →
      m_stage s t - η * κ_pre s ≤ m_stage s (t + 1))
    (hm_grow : ∀ (s : Fin K) (t : ℕ),
      (∀ j : Fin K, j.val < s.val →
        1 - ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j))) →
      m_stage s t < γ₀ →
      m_stage s t + η * α s ≤ m_stage s (t + 1))
    (hm_ret : ∀ (s : Fin K) (t : ℕ),
      (∀ j : Fin K, j.val < s.val →
        1 - ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j))) →
      m_stage s t + η * (g_self s * (1 - ceProb (m_stage s t)) - κ_ret s) ≤ m_stage s (t + 1))
    (hm_noisy_init : m_noisy 0 < γ_mem)
    (hm_noisy_step : ∀ t : ℕ, m_noisy (t + 1) ≤ m_noisy t + η * β_noisy)
    (hsep_nat :
      discreteCumulativeStageSteps γ₀ η m_init α κ_pre K <
        Nat.ceil ((γ_mem - m_noisy 0) / (η * β_noisy)))
    (hT_env :
      Nat.ceil ((γ_mem - m_noisy 0) / (η * β_noisy)) ≤
        Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L))) :
    let T : ℕ → ℕ := discreteCumulativeStageSteps γ₀ η m_init α κ_pre
    let T_mem_nat : ℕ := Nat.ceil ((γ_mem - m_noisy 0) / (η * β_noisy))
    let T_env : ℕ := Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L))
    let ε_ret : Fin K → ℝ := fun s => (γ₀ - M_buf s) + η * κ_ret s
    -- (1) Discrete stage milestones 0 = T 0 < T 1 < ... < T K < T_mem_nat ≤ T_env
    (T 0 = 0 ∧
      (∀ s : Fin K, T s.val < T (s.val + 1)) ∧
      T K < T_mem_nat ∧
      T_mem_nat ≤ T_env) ∧
    -- (2) Inductive K-stage discrete hitting & non-frozen CE margin retention
    (∀ s : Fin K,
      0 < γ₀ - ε_ret s ∧
      (∃ t_hit : ℕ, T s.val ≤ t_hit ∧ t_hit ≤ T (s.val + 1) ∧ γ₀ ≤ m_stage s t_hit) ∧
      ∀ t : ℕ, T (s.val + 1) ≤ t →
        γ₀ - ε_ret s ≤ m_stage s t ∧
        1 - ceProb (m_stage s t) ≤ Real.exp (-(γ₀ - ε_ret s)) ∧
        ceFisherWeight (m_stage s t) ≤ Real.exp (-(γ₀ - ε_ret s)) ∧
        (2 / η_cat) * Real.exp (γ₀ - ε_ret s) < 2 / (η * ceFisherWeight (m_stage s t))) ∧
    -- (3) Discrete noisy-label hitting-time lower bound
    ((∀ t : ℕ, t < T_mem_nat → m_noisy t < γ_mem) ∧
      (∀ t : ℕ, γ_mem ≤ m_noisy t → T_mem_nat ≤ t)) ∧
    -- (4) Simultaneous Sub-EoS invariance, coherent window, and O(η⁻⁴/³) holonomy pinch on [T K, T_mem_nat)
    ((∀ t : ℕ, T K ≤ t → t < T_mem_nat →
        (∀ s : Fin K, γ₀ - ε_ret s ≤ m_stage s t) ∧
        m_noisy t < γ_mem ∧
        r t ≤ r_EoS ∧
        S t ≤ 2 / η ∧
        (∀ τ_k : ℝ, 0 < τ_k →
          (τ_k * lam_w ≤ S t → τ_k ≤ 2 / (η * lam_w)) ∧
          (η ^ 4 * τ_k ^ 3 * E₀ ≤ (2 * η ^ 2 * (2 / η) * (D_max / η)) ^ 2 →
            τ_k ^ 3 ≤ 16 * D_max ^ 2 / (η ^ 4 * E₀)))) ∧
      (2 * D_max ^ 2 * lam_w ^ 3 / E₀ < η →
        16 * D_max ^ 2 / (η ^ 4 * E₀) < (2 / (η * lam_w)) ^ 3)) := by
  intro T T_mem_nat T_env ε_ret
  have hη_cat_pos : 0 < η_cat := lt_trans hη hη_cat
  have _ := hγ₀
  have _ := hκ_pre
  have _ := hm_noisy_init
  have hfloor_eq : ∀ s : Fin K, γ₀ - ε_ret s = M_buf s - η * κ_ret s := fun s => by
    dsimp [ε_ret]; ring
  -- Pre-stage margin lower bound from t = 0 up to T s.val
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
  -- Strong induction over the first n ≤ K stages
  have hind : ∀ n : ℕ, n ≤ K →
      ∀ s : Fin K, s.val < n →
        0 < M_buf s - η * κ_ret s ∧
        (∃ t_hit : ℕ, T s.val ≤ t_hit ∧ t_hit ≤ T (s.val + 1) ∧ γ₀ ≤ m_stage s t_hit) ∧
        (∀ t : ℕ, T (s.val + 1) ≤ t →
          M_buf s - η * κ_ret s ≤ m_stage s t ∧
          1 - ceProb (m_stage s t) ≤ Real.exp (-(M_buf s - η * κ_ret s))) := by
    intro n
    induction n with
    | zero =>
      intro _ s hs; omega
    | succ n ih =>
      intro hnK s hs
      by_cases hlt : s.val < n
      · exact ih (by omega) s hlt
      · have hs_eq : s.val = n := by omega
        have hprior : ∀ t : ℕ, T s.val ≤ t →
            ∀ j : Fin K, j.val < s.val →
              1 - ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j)) := by
          intro t ht j hj
          have hj_lt : j.val < n := by omega
          have hTj_le : T (j.val + 1) ≤ T s.val :=
            discreteCumulativeStageSteps_mono γ₀ η m_init α κ_pre (by omega)
          exact ((ih (by omega) j hj_lt).2.2 t (le_trans hTj_le ht)).2
        set m_low := m_init s - (T s.val : ℝ) * (η * κ_pre s)
        set ΔN := discreteStageStepCount γ₀ η m_low (α s)
        have hT_succ : T (s.val + 1) = T s.val + ΔN := by
          dsimp [T, ΔN, m_low]
          simp only [discreteCumulativeStageSteps, s.isLt, ↓reduceDIte]
        have hex_hit : ∃ k ≤ ΔN, γ₀ ≤ m_stage s (T s.val + k) := by
          by_contra hno
          push Not at hno
          have hgrow_k : ∀ k ≤ ΔN, m_low + (k : ℝ) * (η * α s) ≤ m_stage s (T s.val + k) := by
            intro k
            induction k with
            | zero =>
              intro _
              simpa [m_low] using hpre_floor s
            | succ k ihk =>
              intro hk1
              have hk_le : k ≤ ΔN := Nat.le_of_succ_le hk1
              have hihk := ihk hk_le
              have hlt_γ : m_stage s (T s.val + k) < γ₀ := hno k hk_le
              have hstep_g := hm_grow s (T s.val + k)
                (hprior (T s.val + k) (Nat.le_add_right _ _)) hlt_γ
              have hidx : T s.val + (k + 1) = (T s.val + k) + 1 := by omega
              rw [hidx]
              push_cast
              linarith
          set N_ceil := Nat.ceil ((γ₀ - m_low) / (η * α s))
          have hN_le : N_ceil ≤ ΔN := le_max_right 1 N_ceil
          have hat_ceil := hgrow_k N_ceil hN_le
          have hηα_pos : 0 < η * α s := mul_pos hη (hα s)
          have hceil_ge : (γ₀ - m_low) / (η * α s) ≤ (N_ceil : ℝ) := Nat.le_ceil _
          have hmul_ge : γ₀ - m_low ≤ (N_ceil : ℝ) * (η * α s) :=
            (div_le_iff₀ hηα_pos).mp hceil_ge
          have hcontra : m_stage s (T s.val + N_ceil) < γ₀ := hno N_ceil hN_le
          linarith
        rcases hex_hit with ⟨k_hit, hk_le, hk_ge⟩
        set t_hit := T s.val + k_hit
        have ht_hit_lo : T s.val ≤ t_hit := Nat.le_add_right _ _
        have ht_hit_hi : t_hit ≤ T (s.val + 1) := by rw [hT_succ]; omega
        have hstep_ret : ∀ t : ℕ, t_hit ≤ t →
            m_stage s t + η * (g_self s * (1 - ceProb (m_stage s t)) - κ_ret s) ≤
              m_stage s (t + 1) :=
          fun t ht => hm_ret s t (hprior t (le_trans ht_hit_lo ht))
        have hret_s := ce_notch_retention_uniform
          hη (hg_self s) (hκ_ret s) (hM_buf_le s) (hrepair s) (hbuf s) hk_ge hstep_ret
        refine ⟨hret_s.1, ⟨t_hit, ht_hit_lo, ht_hit_hi, hk_ge⟩, ?_⟩
        intro t ht
        have hge_hit : t_hit ≤ t := le_trans ht_hit_hi ht
        have hshift : t = t_hit + (t - t_hit) := by omega
        rw [hshift]
        exact hret_s.2 (t - t_hit)
  have hall_stages := hind K le_rfl
  -- Discrete noisy-label bound
  have hnoisy_lin : ∀ t : ℕ, m_noisy t ≤ m_noisy 0 + (t : ℝ) * (η * β_noisy) := by
    intro t
    induction t with
    | zero => simp
    | succ t ih =>
      have hst := hm_noisy_step t
      push_cast
      linarith
  have hnoisy_lt : ∀ t : ℕ, t < T_mem_nat → m_noisy t < γ_mem := by
    intro t ht
    have hηβ_pos : 0 < η * β_noisy := mul_pos hη hβ_noisy
    have hlt_div : (t : ℝ) < (γ_mem - m_noisy 0) / (η * β_noisy) := Nat.lt_ceil.mp ht
    have hlt_mul : (t : ℝ) * (η * β_noisy) < γ_mem - m_noisy 0 := (lt_div_iff₀ hηβ_pos).mp hlt_div
    linarith [hnoisy_lin t]
  have hnoisy_hit : ∀ t : ℕ, γ_mem ≤ m_noisy t → T_mem_nat ≤ t := by
    intro t hge
    by_contra hlt
    exact absurd (hnoisy_lt t (not_le.mp hlt)) (not_lt.mpr hge)
  -- Regime-I Sub-EoS invariance up to T_env
  have hRegI := Paper.Math.DynamicEoS.regimeI_subEoS_invariance_up_to_T_env
    L η c_CE c_g R r₀ r_EoS r S hη hcCE hcg hR hr₀_nn hr₀_lt hEoS_def hr_init hr_step hS_env
  refine ⟨⟨rfl, fun s => discreteCumulativeStageSteps_lt_succ γ₀ η m_init α κ_pre s,
    hsep_nat, hT_env⟩, ?_, ⟨hnoisy_lt, hnoisy_hit⟩, ?_⟩
  · intro s
    obtain ⟨hfl_pos, hhit, hret_all⟩ := hall_stages s s.isLt
    rw [hfloor_eq s]
    refine ⟨hfl_pos, hhit, ?_⟩
    intro t ht
    obtain ⟨hm_ge, htail⟩ := hret_all t ht
    have hw_pos : 0 < ceFisherWeight (m_stage s t) :=
      mul_pos (ceProb_pos (m_stage s t)) (sub_pos.mpr (ceProb_lt_one (m_stage s t)))
    have hw_le : ceFisherWeight (m_stage s t) ≤ Real.exp (-(M_buf s - η * κ_ret s)) := by
      unfold ceFisherWeight
      have hp_le1 : ceProb (m_stage s t) ≤ 1 := (ceProb_lt_one (m_stage s t)).le
      have h1m_nn : 0 ≤ 1 - ceProb (m_stage s t) := sub_nonneg.mpr hp_le1
      exact (mul_le_of_le_one_left h1m_nn hp_le1).trans htail
    have heos_cat :
        (2 / η_cat) * Real.exp (M_buf s - η * κ_ret s) <
          2 / (η * ceFisherWeight (m_stage s t)) := by
      rw [show (2 / η_cat) * Real.exp (M_buf s - η * κ_ret s) =
          (2 * Real.exp (M_buf s - η * κ_ret s)) / η_cat by ring]
      rw [div_lt_div_iff₀ hη_cat_pos (mul_pos hη hw_pos)]
      have hexp_w : Real.exp (M_buf s - η * κ_ret s) * ceFisherWeight (m_stage s t) ≤ 1 := by
        calc Real.exp (M_buf s - η * κ_ret s) * ceFisherWeight (m_stage s t)
            ≤ Real.exp (M_buf s - η * κ_ret s) * Real.exp (-(M_buf s - η * κ_ret s)) :=
              mul_le_mul_of_nonneg_left hw_le (Real.exp_pos _).le
          _ = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      have hmul_η : η * (Real.exp (M_buf s - η * κ_ret s) * ceFisherWeight (m_stage s t)) ≤ η := by
        simpa using mul_le_mul_of_nonneg_left hexp_w hη.le
      nlinarith
    exact ⟨hm_ge, htail, hw_le, heos_cat⟩
  · refine ⟨?_, ?_⟩
    · intro t ht_lo ht_hi
      have ht_env : t ≤ T_env := le_trans (Nat.le_of_lt ht_hi) hT_env
      obtain ⟨hr_le, hS_le⟩ := hRegI t ht_env
      refine ⟨fun s => ?_, hnoisy_lt t ht_hi, hr_le, hS_le, ?_⟩
      · rw [hfloor_eq s]
        have hTs_le : T (s.val + 1) ≤ T K :=
          discreteCumulativeStageSteps_mono γ₀ η m_init α κ_pre (Nat.succ_le_of_lt s.isLt)
        exact ((hall_stages s s.isLt).2.2 t (le_trans hTs_le ht_lo)).1
      · intro τ_k hτ
        refine ⟨?_, ?_⟩
        · intro htub
          have hceil := Paper.Math.DynamicEoS.dynamic_cancellation_tension_ceiling hlam
            (show S t ≤ 2 / η + 0 by linarith) htub
          simpa [add_zero, div_div] using hceil
        · intro hpinch
          have htax := Paper.Math.DynamicEoS.dynamic_holonomy_eta_scaling_taxonomy
            (η := η) (S_max := 2 / η + 0) (C_ov := 0) (τ := τ_k) (E₀ := E₀) (lam_w := lam_w)
            (G_w := 1) (G_max := 1) (D_max := D_max) (δ_tube := 1)
            hη rfl le_rfl hτ hE₀ hlam one_pos one_pos hDmax
          simpa using htax.2.2.2.1 (by simpa [add_zero] using hpinch)
    · have htax := Paper.Math.DynamicEoS.dynamic_holonomy_eta_scaling_taxonomy
        (η := η) (S_max := 2 / η + 0) (C_ov := 0) (τ := 1) (E₀ := E₀) (lam_w := lam_w)
        (G_w := 1) (G_max := 1) (D_max := D_max) (δ_tube := 1)
        hη rfl le_rfl one_pos hE₀ hlam one_pos one_pos hDmax
      exact htax.2.2.2.2.1

end
end
end Paper.Math.Splitting.Multistage
