module

public import Paper.Math.Splitting.DiscreteSubEoSClosure
import Mathlib.Tactic

/-!
# Chapter 5 — Discrete `K`-Stage Splitting & Sub-EoS Closure from `t = 0`
-/

namespace Paper.Math.Splitting.Multistage

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Recursive discrete cumulative stage-splitting milestones `0 = T 0 < T 1 < ... < T K` on `ℕ`
combining `t = 0` transverse seed survival `(1 - η * L_trans s) ^ T_k * δ_init s`, `ampSteps`
amplification, and `Nat.ceil` margin ascent. -/
def discreteSplittingStageSteps {K : ℕ} (γ₀ η : ℝ)
    (δ_init L_trans r_star γ_trans m_min α : Fin K → ℝ) : ℕ → ℕ
  | 0 => 0
  | k + 1 =>
    let T_k := discreteSplittingStageSteps γ₀ η δ_init L_trans r_star γ_trans m_min α k
    if hk : k < K then
      let s : Fin K := ⟨k, hk⟩
      let ε_surv := (1 - η * L_trans s) ^ T_k * δ_init s
      T_k + ampSteps ε_surv (r_star s) η (γ_trans s) +
        discreteStageStepCount γ₀ η (m_min s) (α s)
    else
      T_k

private lemma discreteSplittingStageSteps_step_le {K : ℕ} (γ₀ η : ℝ)
    (δ_init L_trans r_star γ_trans m_min α : Fin K → ℝ) (k : ℕ) :
    discreteSplittingStageSteps γ₀ η δ_init L_trans r_star γ_trans m_min α k ≤
      discreteSplittingStageSteps γ₀ η δ_init L_trans r_star γ_trans m_min α (k + 1) := by
  simp only [discreteSplittingStageSteps]
  split_ifs
  · omega
  · exact le_rfl

private lemma discreteSplittingStageSteps_mono {K : ℕ} (γ₀ η : ℝ)
    (δ_init L_trans r_star γ_trans m_min α : Fin K → ℝ) {a b : ℕ} (hab : a ≤ b) :
    discreteSplittingStageSteps γ₀ η δ_init L_trans r_star γ_trans m_min α a ≤
      discreteSplittingStageSteps γ₀ η δ_init L_trans r_star γ_trans m_min α b := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hab
  induction d with
  | zero => simp
  | succ d ih =>
    exact le_trans (ih (Nat.le_add_right a d))
      (discreteSplittingStageSteps_step_le γ₀ η δ_init L_trans r_star γ_trans m_min α (a + d))

private lemma discreteSplittingStageSteps_lt_succ {K : ℕ} (γ₀ η : ℝ)
    (δ_init L_trans r_star γ_trans m_min α : Fin K → ℝ) (s : Fin K) :
    discreteSplittingStageSteps γ₀ η δ_init L_trans r_star γ_trans m_min α s.val <
      discreteSplittingStageSteps γ₀ η δ_init L_trans r_star γ_trans m_min α (s.val + 1) := by
  simp only [discreteSplittingStageSteps, s.isLt, ↓reduceDIte, Fin.eta]
  have h1 : 1 ≤ discreteStageStepCount γ₀ η (m_min s) (α s) := le_max_left 1 _
  omega

/-- **Theorem 5C.15 (`k_stage_discrete_splitting_and_subEoS_from_t0`)**:
Inductive discrete-time (`t : ℕ`) `K`-stage symmetry-breaking, stage-splitting, and Sub-EoS
closure from `t = 0` — simultaneously eradicating mid-trajectory `hseed` at `T_k`, abstract
`hstep_chain`, continuous-time `t : ℝ`, and abstract `hstage_dyn`:
- Every stage `s : Fin K` starts from a `t = 0` transverse seed `0 < δ_init s ≤ s_pos s 0`,
  survives `[0, T s.val)` via `transverse_seed_survival_from_t0`, amplifies to `r_star s` in
  `ampSteps` steps, reaches `γ₀` in `Nat.ceil` steps inside `[T s.val, T (s.val + 1)]` with
  strictly positive transverse component `0 < s_pos s t_hit`, and retains
  `m_stage s t ≥ M_buf s - η * κ_ret s > 0` for all `t ≥ T (s.val + 1)` via
  `ce_notch_retention_uniform`, while `m_noisy t < γ_mem`, `r t ≤ r_EoS`, and `S t ≤ 2 / η` hold
  across the discrete generalization window `t ∈ [T K, T_mem_nat)` (`T K < T_mem_nat ≤ T_env`). -/
theorem k_stage_discrete_splitting_and_subEoS_from_t0
    {K : ℕ} (L : ℕ)
    (η c_CE c_g R r₀ r_EoS γ₀ γ_mem β_noisy : ℝ)
    (r S : ℕ → ℝ)
    (m_stage s_pos : Fin K → ℕ → ℝ) (m_noisy : ℕ → ℝ)
    (δ_init L_trans r_star γ_trans m_min α g_self κ_ret M_buf : Fin K → ℝ)
    (hη : 0 < η) (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < r_EoS)
    (hEoS_def : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η)
    (hr_init : r 0 = r₀)
    (hr_step : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L)
    (hS_env : ∀ t, S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L))
    (hγ₀ : 0 < γ₀) (hβ_noisy : 0 < β_noisy)
    (hδ_init : ∀ s : Fin K, 0 < δ_init s)
    (hseed0 : ∀ s : Fin K, δ_init s ≤ s_pos s 0)
    (hL_trans : ∀ s : Fin K, 0 ≤ L_trans s)
    (hsub_trans : ∀ s : Fin K, η * L_trans s < 1)
    (hr_star : ∀ s : Fin K, 0 < r_star s)
    (hγ_trans : ∀ s : Fin K, 0 < γ_trans s)
    (hα : ∀ s : Fin K, 0 < α s)
    (hg_self : ∀ s : Fin K, 0 < g_self s)
    (hκ_ret : ∀ s : Fin K, 0 ≤ κ_ret s)
    (hM_buf_le : ∀ s : Fin K, M_buf s ≤ γ₀)
    (hrepair : ∀ s : Fin K, κ_ret s ≤ g_self s * (1 - ceProb (M_buf s)))
    (hbuf : ∀ s : Fin K, η * κ_ret s < M_buf s)
    (hs_pre : ∀ (s : Fin K) (t : ℕ),
      t < discreteSplittingStageSteps γ₀ η δ_init L_trans r_star γ_trans m_min α s.val →
      (1 - η * L_trans s) * s_pos s t ≤ s_pos s (t + 1))
    (hs_amp : ∀ (s : Fin K) (t : ℕ),
      (∀ j : Fin K, j.val < s.val →
        1 - ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j))) →
      m_stage s t < γ₀ →
      (1 + η * γ_trans s) * s_pos s t ≤ s_pos s (t + 1))
    (hm_ascent : ∀ (s : Fin K) (t : ℕ),
      (∀ j : Fin K, j.val < s.val →
        1 - ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j))) →
      m_stage s t < γ₀ → r_star s ≤ s_pos s t →
      m_min s ≤ m_stage s t ∧ m_stage s t + η * α s ≤ m_stage s (t + 1))
    (hm_ret : ∀ (s : Fin K) (t : ℕ),
      (∀ j : Fin K, j.val < s.val →
        1 - ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j))) →
      m_stage s t + η * (g_self s * (1 - ceProb (m_stage s t)) - κ_ret s) ≤ m_stage s (t + 1))
    (hm_noisy_init : m_noisy 0 < γ_mem)
    (hm_noisy_step : ∀ t : ℕ, m_noisy (t + 1) ≤ m_noisy t + η * β_noisy)
    (hsep_nat :
      discreteSplittingStageSteps γ₀ η δ_init L_trans r_star γ_trans m_min α K <
        Nat.ceil ((γ_mem - m_noisy 0) / (η * β_noisy)))
    (hT_env :
      Nat.ceil ((γ_mem - m_noisy 0) / (η * β_noisy)) ≤
        Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L))) :
    let T : ℕ → ℕ := discreteSplittingStageSteps γ₀ η δ_init L_trans r_star γ_trans m_min α
    let T_mem_nat : ℕ := Nat.ceil ((γ_mem - m_noisy 0) / (η * β_noisy))
    let T_env : ℕ := Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L))
    (T 0 = 0 ∧
      (∀ s : Fin K, T s.val < T (s.val + 1)) ∧
      T K < T_mem_nat ∧
      T_mem_nat ≤ T_env) ∧
    (∀ s : Fin K,
      0 < (1 - η * L_trans s) ^ (T s.val) * δ_init s ∧
      (1 - η * L_trans s) ^ (T s.val) * δ_init s ≤ s_pos s (T s.val) ∧
      (∃ t_hit : ℕ, T s.val ≤ t_hit ∧ t_hit ≤ T (s.val + 1) ∧
        γ₀ ≤ m_stage s t_hit ∧ 0 < s_pos s t_hit) ∧
      (∀ t : ℕ, T (s.val + 1) ≤ t →
        M_buf s - η * κ_ret s ≤ m_stage s t ∧
        1 - ceProb (m_stage s t) ≤ Real.exp (-(M_buf s - η * κ_ret s)))) ∧
    (∀ t : ℕ, T K ≤ t → t < T_mem_nat →
      (∀ s : Fin K, M_buf s - η * κ_ret s ≤ m_stage s t) ∧
      m_noisy t < γ_mem ∧
      r t ≤ r_EoS ∧
      S t ≤ 2 / η) := by
  classical
  intro T T_mem_nat T_env
  have _ := hγ₀
  have _ := hm_noisy_init
  have hsurv_all : ∀ s : Fin K,
      0 < (1 - η * L_trans s) ^ (T s.val) * δ_init s ∧
      (1 - η * L_trans s) ^ (T s.val) * δ_init s ≤ s_pos s (T s.val) :=
    fun s => transverse_seed_survival_from_t0
      (hδ_init s) (hseed0 s) hη (hL_trans s) (hsub_trans s) (hs_pre s)
  have hind : ∀ n : ℕ, n ≤ K →
      ∀ s : Fin K, s.val < n →
        (∃ t_hit : ℕ, T s.val ≤ t_hit ∧ t_hit ≤ T (s.val + 1) ∧
          γ₀ ≤ m_stage s t_hit ∧ 0 < s_pos s t_hit) ∧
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
      · have hprior : ∀ t : ℕ, T s.val ≤ t →
            ∀ j : Fin K, j.val < s.val →
              1 - ceProb (m_stage j t) ≤ Real.exp (-(M_buf j - η * κ_ret j)) := by
          intro t ht j hj
          have hj_lt : j.val < n := by omega
          have hTj_le : T (j.val + 1) ≤ T s.val :=
            discreteSplittingStageSteps_mono γ₀ η δ_init L_trans r_star γ_trans m_min α (by omega)
          exact ((ih (by omega) j hj_lt).2 t (le_trans hTj_le ht)).2
        obtain ⟨hε_pos, hε_seed⟩ := hsurv_all s
        set ε_surv := (1 - η * L_trans s) ^ (T s.val) * δ_init s
        set N_amp := ampSteps ε_surv (r_star s) η (γ_trans s)
        set N_lin := discreteStageStepCount γ₀ η (m_min s) (α s)
        have hT_succ : T (s.val + 1) = T s.val + N_amp + N_lin := by
          dsimp [T, N_amp, N_lin, ε_surv]
          simp only [discreteSplittingStageSteps, s.isLt, ↓reduceDIte]
        have hbase_gt : 1 < 1 + η * γ_trans s := by
          have := mul_pos hη (hγ_trans s); linarith
        have hbase_pos : 0 < 1 + η * γ_trans s := by linarith
        have hs_grow : ∀ M : ℕ,
            (∀ k < M, m_stage s (T s.val + k) < γ₀) →
            ∀ k ≤ M, (1 + η * γ_trans s) ^ k * ε_surv ≤ s_pos s (T s.val + k) := by
          intro M hlt_M k
          induction k with
          | zero =>
            intro _
            simpa using hε_seed
          | succ k ihk =>
            intro hk1
            have hk_lt : k < M := Nat.lt_of_succ_le hk1
            have hihk := ihk (Nat.le_of_lt hk_lt)
            have hstep_a := hs_amp s (T s.val + k)
              (hprior (T s.val + k) (Nat.le_add_right _ _)) (hlt_M k hk_lt)
            have hidx : T s.val + (k + 1) = (T s.val + k) + 1 := by omega
            rw [hidx]
            calc (1 + η * γ_trans s) ^ (k + 1) * ε_surv
                = (1 + η * γ_trans s) * ((1 + η * γ_trans s) ^ k * ε_surv) := by
                    rw [pow_succ']; ring
              _ ≤ (1 + η * γ_trans s) * s_pos s (T s.val + k) :=
                  mul_le_mul_of_nonneg_left hihk hbase_pos.le
              _ ≤ s_pos s ((T s.val + k) + 1) := hstep_a
        have hex_bdd : ∃ k ≤ N_amp + N_lin, γ₀ ≤ m_stage s (T s.val + k) := by
          by_contra hno
          push Not at hno
          have hlt_all : ∀ k < N_amp + N_lin + 1, m_stage s (T s.val + k) < γ₀ :=
            fun k hk => hno k (by omega)
          have hs_ge_r : ∀ j ≤ N_lin, r_star s ≤ s_pos s (T s.val + (N_amp + j)) := by
            intro j hj
            have hs_j := hs_grow (N_amp + N_lin + 1) hlt_all (N_amp + j) (by omega)
            have hamp := ampSteps_spec hε_pos (hr_star s) hη (hγ_trans s)
            have hpow_mono : (1 + η * γ_trans s) ^ N_amp ≤ (1 + η * γ_trans s) ^ (N_amp + j) :=
              pow_le_pow_right₀ hbase_gt.le (Nat.le_add_right N_amp j)
            exact hamp.trans ((mul_le_mul_of_nonneg_right hpow_mono hε_pos.le).trans hs_j)
          have hlin_ascent : ∀ j ≤ N_lin,
              m_min s + (j : ℝ) * (η * α s) ≤ m_stage s (T s.val + (N_amp + j)) := by
            intro j
            induction j with
            | zero =>
              intro hj
              simp only [Nat.cast_zero, zero_mul, add_zero]
              exact (hm_ascent s (T s.val + N_amp)
                (hprior (T s.val + N_amp) (Nat.le_add_right _ _))
                (hno N_amp (by omega)) (hs_ge_r 0 hj)).1
            | succ j ihj =>
              intro hj1
              have hj_le : j ≤ N_lin := Nat.le_of_succ_le hj1
              have hihj := ihj hj_le
              have hrec := (hm_ascent s (T s.val + (N_amp + j))
                (hprior (T s.val + (N_amp + j)) (Nat.le_add_right _ _))
                (hno (N_amp + j) (by omega)) (hs_ge_r j hj_le)).2
              have hidx : T s.val + (N_amp + (j + 1)) = (T s.val + (N_amp + j)) + 1 := by omega
              rw [hidx]
              push_cast
              linarith
          set N_ceil := Nat.ceil ((γ₀ - m_min s) / (η * α s))
          have hN_le : N_ceil ≤ N_lin := le_max_right 1 N_ceil
          have hat_ceil := hlin_ascent N_ceil hN_le
          have hηα_pos : 0 < η * α s := mul_pos hη (hα s)
          have hmul_ge : γ₀ - m_min s ≤ (N_ceil : ℝ) * (η * α s) :=
            (div_le_iff₀ hηα_pos).mp (Nat.le_ceil _)
          have hcontra : m_stage s (T s.val + (N_amp + N_ceil)) < γ₀ :=
            hno (N_amp + N_ceil) (by omega)
          linarith
        have hex : ∃ k : ℕ, γ₀ ≤ m_stage s (T s.val + k) := by
          rcases hex_bdd with ⟨k, _, hk⟩; exact ⟨k, hk⟩
        set k_star := Nat.find hex
        have hk_spec : γ₀ ≤ m_stage s (T s.val + k_star) := Nat.find_spec hex
        have hk_le : k_star ≤ N_amp + N_lin := by
          rcases hex_bdd with ⟨k, hk_le', hk'⟩
          exact (Nat.find_min' hex hk').trans hk_le'
        have hk_min : ∀ k < k_star, m_stage s (T s.val + k) < γ₀ :=
          fun k hk => lt_of_not_ge (Nat.find_min hex hk)
        have hs_at_kstar : (1 + η * γ_trans s) ^ k_star * ε_surv ≤ s_pos s (T s.val + k_star) :=
          hs_grow k_star hk_min k_star le_rfl
        have hs_pos_kstar : 0 < s_pos s (T s.val + k_star) :=
          lt_of_lt_of_le (mul_pos (pow_pos hbase_pos k_star) hε_pos) hs_at_kstar
        set t_hit := T s.val + k_star
        have ht_hit_lo : T s.val ≤ t_hit := Nat.le_add_right _ _
        have ht_hit_hi : t_hit ≤ T (s.val + 1) := by rw [hT_succ]; omega
        have hret_s := ce_notch_retention_uniform
          hη (hg_self s) (hκ_ret s) (hM_buf_le s) (hrepair s) (hbuf s) hk_spec
          (fun t ht => hm_ret s t (hprior t (le_trans ht_hit_lo ht)))
        refine ⟨⟨t_hit, ht_hit_lo, ht_hit_hi, hk_spec, hs_pos_kstar⟩, ?_⟩
        intro t ht
        have hshift : t = t_hit + (t - t_hit) := by omega
        rw [hshift]
        exact hret_s.2 (t - t_hit)
  have hall := hind K le_rfl
  have hnoisy_lin : ∀ t : ℕ, m_noisy t ≤ m_noisy 0 + (t : ℝ) * (η * β_noisy) := by
    intro t
    induction t with
    | zero => simp
    | succ t ih =>
      have hst := hm_noisy_step t
      push_cast; linarith
  have hnoisy_lt : ∀ t : ℕ, t < T_mem_nat → m_noisy t < γ_mem := by
    intro t ht
    have hηβ_pos : 0 < η * β_noisy := mul_pos hη hβ_noisy
    have hlt_mul : (t : ℝ) * (η * β_noisy) < γ_mem - m_noisy 0 :=
      (lt_div_iff₀ hηβ_pos).mp (Nat.lt_ceil.mp ht)
    linarith [hnoisy_lin t]
  have hRegI := Paper.Math.DynamicEoS.regimeI_subEoS_invariance_up_to_T_env
    L η c_CE c_g R r₀ r_EoS r S hη hcCE hcg hR hr₀_nn hr₀_lt hEoS_def hr_init hr_step hS_env
  refine ⟨⟨rfl,
    fun s => discreteSplittingStageSteps_lt_succ γ₀ η δ_init L_trans r_star γ_trans m_min α s,
    hsep_nat, hT_env⟩,
    fun s => ⟨(hsurv_all s).1, (hsurv_all s).2, (hall s s.isLt).1, (hall s s.isLt).2⟩, ?_⟩
  intro t ht_lo ht_hi
  obtain ⟨hr_le, hS_le⟩ := hRegI t (le_trans (Nat.le_of_lt ht_hi) hT_env)
  refine ⟨fun s => ?_, hnoisy_lt t ht_hi, hr_le, hS_le⟩
  have hTs_le : T (s.val + 1) ≤ T K :=
    discreteSplittingStageSteps_mono γ₀ η δ_init L_trans r_star γ_trans m_min α
      (Nat.succ_le_of_lt s.isLt)
  exact ((hall s s.isLt).2 t (le_trans hTs_le ht_lo)).1

end
end
end Paper.Math.Splitting.Multistage
