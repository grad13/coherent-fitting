module

public import Paper.Assumptions.A2.DistinctMiniBatch
public import Paper.Assumptions.A1.StepSize
public import Paper.Assumptions.A3.SmallFullRankInit
public import Paper.Witnesses.Common.Algebra.ClusterPoolSums
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.TwoLayer.WitnessAssumptionBuilders — Shared Macro Witness Builders (A2, A1, A3)

Reusable, zero-boilerplate builders for constructive non-vacuity witnesses:
- `standingAssumption2_E_min_eq_const`: proves `A2.E_min s = E₀_val` for any constant-`E₀` A2 record.
- `witness_mkA2_constE0` & `witness_mkA2_constE0_E_min`: builds `StandingAssumption2_DistinctMiniBatch`
  from constant `E₀_val > 0` and distinct batch functions `b₁ ≠ b₂`, and derives `E_min s = E₀_val`.
- `witness_mkA1_of_bounds`: builds `StandingAssumption1_StepSize` with `C_ov := 0` and automatically
  discharges `hhol_dom` from `A2.E_min s = E₀_val` and a `Real.sqrt`-free polynomial bound.
- `witness_mkA3_of_bounds`: builds `StandingAssumption3_SmallFullRankInit` from `(r_act, γ_target, δ_init)`
  and simple initial-point inequalities, filling canonical unpinched envelope scales internally.
- `witness_mkNonDegenerateGate`: builds `NonDegenerateWitnessGate` for `(setting, arch, θ₀)`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Standing Assumption (A2) Constant-`E₀` Builder -/

/-- For any `StandingAssumption2_DistinctMiniBatch` whose `E₀` is constant `E₀_val`, the derived
per-stage minimum `A2.E_min s` equals `E₀_val`. -/
lemma standingAssumption2_E_min_eq_const
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (E₀_val : ℝ)
    (hconst : ∀ (s : Fin K) (r : Fin arch.p_blk), A2.E₀ s r = E₀_val)
    (s : Fin K) :
    A2.E_min s = E₀_val := by
  dsimp [StandingAssumption2_DistinctMiniBatch.E_min]
  exact le_antisymm
    ((Finset.inf'_le (A2.E₀ s) (Finset.mem_univ ⟨0, arch.hp_blk⟩)).trans_eq
      (hconst s ⟨0, arch.hp_blk⟩))
    (Finset.le_inf' _ _ fun r _ => by rw [hconst s r])

/-- Reusable builder for `StandingAssumption2_DistinctMiniBatch setting arch` from a constant
holonomy scale `E₀_val > 0` and distinct holonomy-active mini-batch functions `b₁ ≠ b₂`. -/
def witness_mkA2_constE0
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (E₀_val : ℝ) (hE₀_pos : 0 < E₀_val)
    (ActiveHolonomyPair : Fin K →
      (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
      (Fin setting.opt.batchSize → Fin setting.data.n_samples) → Prop)
    (b₁ b₂ : Fin K → (Fin setting.opt.batchSize → Fin setting.data.n_samples))
    (hb_distinct : ∀ s : Fin K, b₁ s ≠ b₂ s)
    (hb_active : ∀ s : Fin K, ActiveHolonomyPair s (b₁ s) (b₂ s)) :
    StandingAssumption2_DistinctMiniBatch setting arch where
  E₀ := fun _ _ => E₀_val
  hE₀_pos := fun _ _ => hE₀_pos
  ActiveHolonomyPair := ActiveHolonomyPair
  b₁ := b₁
  b₂ := b₂
  hb_distinct := hb_distinct
  hb_active := hb_active

/-- Automatic `E_min s = E₀_val` identity for records built via `witness_mkA2_constE0`. -/
lemma witness_mkA2_constE0_E_min
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (E₀_val : ℝ) (hE₀_pos : 0 < E₀_val)
    (ActiveHolonomyPair : Fin K →
      (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
      (Fin setting.opt.batchSize → Fin setting.data.n_samples) → Prop)
    (b₁ b₂ : Fin K → (Fin setting.opt.batchSize → Fin setting.data.n_samples))
    (hb_distinct : ∀ s : Fin K, b₁ s ≠ b₂ s)
    (hb_active : ∀ s : Fin K, ActiveHolonomyPair s (b₁ s) (b₂ s))
    (s : Fin K) :
    (witness_mkA2_constE0 setting arch E₀_val hE₀_pos ActiveHolonomyPair b₁ b₂
      hb_distinct hb_active).E_min s = E₀_val :=
  standingAssumption2_E_min_eq_const
    (witness_mkA2_constE0 setting arch E₀_val hE₀_pos ActiveHolonomyPair b₁ b₂
      hb_distinct hb_active)
    E₀_val (fun _ _ => rfl) s

/-! ## Section 2: Standing Assumption (A1) Step-Size Builder -/

/-- Reusable builder for `StandingAssumption1_StepSize setting arch A2` with `C_ov := 0`,
automatically discharging `hhol_dom` from `A2.E_min s = E₀_val` and a `Real.sqrt`-free
polynomial inequality `(2 * k_copy * R_taylor s) ^ 2 < (1 - 1 / k_copy) * E₀_val`. -/
def witness_mkA1_of_bounds
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (InSubEoSRegion : Fin K → VanillaParams setting.model → Prop)
    (η_cat : ℝ)
    (lam_w R_taylor : Fin K → ℝ)
    (E₀_val : ℝ)
    (hE₀_pos : 0 < E₀_val)
    (hE_min : ∀ s : Fin K, A2.E_min s = E₀_val)
    (hη_pos : 0 < setting.opt.η)
    (hη_lt_cat : setting.opt.η < η_cat)
    (hlam_w_pos : ∀ s : Fin K, 0 < lam_w s)
    (hcat_subEoS : ∀ s : Fin K, η_cat * lam_w s ≤ 2)
    (hR_taylor_nn : ∀ s : Fin K, 0 ≤ R_taylor s)
    (hhol_dom_const : ∀ s : Fin K,
      (2 * (arch.k_copy : ℝ) * R_taylor s) ^ 2 < (1 - 1 / (arch.k_copy : ℝ)) * E₀_val) :
    StandingAssumption1_StepSize setting arch A2 where
  InSubEoSRegion := InSubEoSRegion
  lam_w := lam_w
  hlam_w_pos := hlam_w_pos
  C_ov := 0
  hC_ov_nn := le_rfl
  R_taylor := R_taylor
  hR_taylor_nn := hR_taylor_nn
  η_cat := η_cat
  hη_pos := hη_pos
  hη_lt_cat := hη_lt_cat
  hcat_subEoS := hcat_subEoS
  hhol_dom s := by
    rw [hE_min s, div_pow, Real.sq_sqrt hE₀_pos.le, div_lt_iff₀ hE₀_pos]
    exact hhol_dom_const s

/-! ## Section 3: Standing Assumption (A3) Small-Init & Seeds Builder -/

/-- Reusable builder for `StandingAssumption3_SmallFullRankInit setting arch A1 θ₀` from
`(r_act, γ_target, δ_init)` and simple initial-point inequalities (`setting.opt.η < 4 / 3`,
`setting.opt.η ^ 2 ≤ arch.δ_tube 0`), setting canonical unpinched envelope defaults
(`r_EoS := arch.r_loc θ₀ + 1`, `lam_w0 := 1`, `E0_init := 1`, `M_unpinched := 1`, `γ_warm := 1`). -/
def witness_mkA3_of_bounds
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (θ₀ : VanillaParams setting.model)
    (r_act γ_target : ℝ)
    (δ_init : Fin K → ℝ)
    (hθ0_subEoS : ∀ s : Fin K, A1.InSubEoSRegion s θ₀)
    (hr_act_pos : 0 < r_act)
    (hγ_target_pos : 0 < γ_target)
    (hγ_target_lt1 : γ_target < 1)
    (hη_lt : setting.opt.η < 4 / 3)
    (hη_sq_le_tube : setting.opt.η ^ 2 ≤ arch.δ_tube 0)
    (hm_noisy0_lt : arch.m_noisy_of θ₀ < arch.γ_mem)
    (hδ_init_pos : ∀ s : Fin K, 0 < δ_init s)
    (hseed0 : ∀ s : Fin K, δ_init s ≤ arch.s_pos_of s θ₀)
    (hθ0_corridor : ∀ s : Fin K, arch.StageCorridor s θ₀) :
    StandingAssumption3_SmallFullRankInit setting arch A1 θ₀ where
  r_EoS := arch.r_loc θ₀ + 1
  hr0_lt_EoS := by linarith
  hθ0_subEoS := hθ0_subEoS
  lam_w0 := 1
  E0_init := 1
  M_unpinched := 1
  r_act := r_act
  γ_target := γ_target
  γ_warm := 1
  hM_unpinched_nn := zero_le_one
  hr_act_pos := hr_act_pos
  hγ_target_pos := hγ_target_pos
  hγ_target_lt1 := hγ_target_lt1
  hlam0_pos := zero_lt_one
  hE0_init_pos := zero_lt_one
  hsmall_eos := by
    have hk_ge2 : (2 : ℝ) ≤ (arch.k_copy : ℝ) := by exact_mod_cast arch.hk_copy
    have hinv_le : 1 / (arch.k_copy : ℝ) ≤ 1 / 2 :=
      div_le_div_of_nonneg_left zero_le_one (by norm_num) hk_ge2
    have hsum_le : (1 : ℝ) + 1 / (arch.k_copy : ℝ) ≤ 3 / 2 := by linarith
    calc setting.opt.η * 1 * (1 + 1 / (arch.k_copy : ℝ))
        ≤ setting.opt.η * (3 / 2 : ℝ) := by
          rw [mul_one]
          exact mul_le_mul_of_nonneg_left hsum_le A1.hη_pos.le
      _ < (4 / 3 : ℝ) * (3 / 2 : ℝ) := by linarith
      _ = 2 := by norm_num
  hsmall_hol := by
    have hk_ge2 : (2 : ℝ) ≤ (arch.k_copy : ℝ) := by exact_mod_cast arch.hk_copy
    have hinv_le : 1 / (arch.k_copy : ℝ) ≤ 1 / 2 :=
      div_le_div_of_nonneg_left zero_le_one (by norm_num) hk_ge2
    have hinv_nn : 0 ≤ 1 / (arch.k_copy : ℝ) := by positivity
    have hsum_le : (1 : ℝ) + 1 / (arch.k_copy : ℝ) ≤ 3 / 2 := by linarith
    have hcube : ((1 : ℝ) + 1 / (arch.k_copy : ℝ)) ^ 3 ≤ (3 / 2 : ℝ) ^ 3 :=
      pow_le_pow_left₀ (by linarith) hsum_le 3
    have hη4_le : setting.opt.η ^ 4 ≤ (arch.δ_tube 0) ^ 2 := by
      have hsq := pow_le_pow_left₀ (sq_nonneg setting.opt.η) hη_sq_le_tube 2
      linarith [show (setting.opt.η ^ 2) ^ 2 = setting.opt.η ^ 4 by ring]
    have hmul : setting.opt.η ^ 4 * ((1 : ℝ) + 1 / (arch.k_copy : ℝ)) ^ 3 ≤
        (arch.δ_tube 0) ^ 2 * (3 / 2 : ℝ) ^ 3 :=
      mul_le_mul hη4_le hcube (by positivity) (sq_nonneg (arch.δ_tube 0))
    have htube_pos : 0 < (arch.δ_tube 0) ^ 2 := sq_pos_of_pos arch.hδ_tube0_pos
    have hpow_lt : (3 / 2 : ℝ) ^ 3 < 4 := by norm_num
    calc setting.opt.η ^ 4 * 1 * (1 + 1 / (arch.k_copy : ℝ)) ^ 3
        = setting.opt.η ^ 4 * (1 + 1 / (arch.k_copy : ℝ)) ^ 3 := by ring
      _ ≤ (arch.δ_tube 0) ^ 2 * (3 / 2 : ℝ) ^ 3 := hmul
      _ < 4 * (arch.δ_tube 0) ^ 2 := by nlinarith
  hm_noisy0_lt := hm_noisy0_lt
  δ_init := δ_init
  hδ_init_pos := hδ_init_pos
  hseed0 := hseed0
  hθ0_corridor := hθ0_corridor

/-! ## Section 4: Quantitative Non-Degenerate Witness Gate Builder -/

/-- Convenience constructor for `NonDegenerateWitnessGate` specialized to `(setting, arch, θ₀)`. -/
lemma witness_mkNonDegenerateGate
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ₀ : VanillaParams setting.model)
    (hη_macro : (1 / 1000 : ℝ) ≤ setting.opt.η)
    (hΔγ_macro : ∀ s : Fin K, (1 / 10 : ℝ) ≤ arch.γ₀ - arch.stageMarginObs s θ₀)
    (hδ_tube_thin : ∀ s : Fin (K + 1), 0 < arch.δ_tube s ∧ 10 * arch.δ_tube s ≤ arch.R_par)
    (hbatch_ge2 : 2 ≤ setting.opt.batchSize)
    (hnoisy_nonempty : arch.noisyPool.Nonempty)
    (hn_samples_ge16 : 16 ≤ setting.data.n_samples) :
    NonDegenerateWitnessGate setting.opt.η arch.R_par arch.γ₀
      setting.opt.batchSize setting.data.n_samples arch.δ_tube
      (fun s => arch.stageMarginObs s θ₀) arch.noisyPool :=
  ⟨hη_macro, hΔγ_macro, hδ_tube_thin, hbatch_ge2, hnoisy_nonempty, hn_samples_ge16⟩

end
end
end Paper.CoherentFitting
