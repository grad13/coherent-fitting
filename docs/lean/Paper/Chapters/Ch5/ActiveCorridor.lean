module

public import Paper.Assumptions
public import Paper.Derived.Trajectory
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch5.ActiveCorridor — Phase-Indexed Discrete Active Corridor `ℛ_s`

Formalizes the active corridor predicate `InActiveCorridor` combining:
1. Stage active residence (`arch.InStageActive s θ`),
2. Active Sub-EoS regularity (`A1.InSubEoSRegion s θ`), and
3. Positive transverse seed survival (`0 < arch.s_pos_of s θ`),

and proves `prefixStochTraj_inActiveCorridor` for **any** corridor-staying realization `ω`
(`∀ t ≤ T, arch.InAllCorridors θ_t`) across all `t ≤ T` and `s : Fin K`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Discrete Active Corridor (`InActiveCorridor`)**:
Captures the Sub-EoS, seed-alive subset of `InStageActive s θ`. -/
abbrev InActiveCorridor
    (setting : VanillaSetting)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (s : Fin K) (θ : VanillaParams setting.model) : Prop :=
  arch.InStageActive s θ ∧
  A1.InSubEoSRegion s θ ∧
  0 < arch.s_pos_of s θ

/-- **Active Corridor Residence Along Corridor-Staying `prefixStochTraj`
(`prefixStochTraj_inActiveCorridor`)**:
For **any** horizon `T : ℕ` and **any** corridor-staying batch realization `ω : Fin T → Ω`
(`∀ t ≤ T, arch.InAllCorridors θ_t`), every iterate `θ_t` (`t ≤ T`) lies in `InActiveCorridor`
(`InStageActive ∧ InSubEoSRegion ∧ 0 < arch.s_pos_of`) for every stage `s : Fin K`
(under `hactive_in_subEoS`). -/
theorem prefixStochTraj_inActiveCorridor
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
        arch.InStageActive s θ → A1.InSubEoSRegion s θ)
    (T : ℕ)
    (ω : Fin T → Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hcorr : ∀ (t : ℕ) (ht : t ≤ T),
      arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) :
    ∀ (t : ℕ) (ht : t ≤ T) (s : Fin K),
      InActiveCorridor setting arch A1 s
        (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) := by
  intro t ht s
  have hact : arch.InStageActive s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) :=
    hcorr t ht s
  have hsub : A1.InSubEoSRegion s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) :=
    hactive_in_subEoS s _ hact
  have hfac_pos : 0 < 1 - setting.opt.η * A4.L_trans s := by
    rcases eq_or_lt_of_le (A4_L_trans_nn A4 s) with h0 | hpos
    · rw [← h0, mul_zero, sub_zero]; norm_num
    · have : setting.opt.η * A4.L_trans s < A1.η_cat * A4.L_trans s :=
        mul_lt_mul_of_pos_right A1.hη_lt_cat hpos
      have hcat : A1.η_cat * A4.L_trans s ≤ 1 := A4.hcat_trans s
      linarith
  have hseed : ∀ k (hk : k ≤ T),
      0 < arch.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) := by
    intro k
    induction k with
    | zero =>
      intro _
      simpa [prefixStochTraj] using lt_of_lt_of_le (A3.hδ_init_pos s) (A3.hseed0 s)
    | succ k ih =>
      intro hk1
      have hk : k ≤ T := Nat.le_of_succ_le hk1
      have hact_k : arch.InStageActive s (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) :=
        hcorr k hk s
      have hstep := A4_derived_hs_surv_loc A4 s
        (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk)
        (ω ⟨k, Nat.lt_of_succ_le hk1⟩) hact_k
      dsimp [prefixStochTraj, vanillaStochStep]
      exact lt_of_lt_of_le (mul_pos hfac_pos (ih hk)) hstep
  exact ⟨hact, hsub, hseed t ht⟩

end
end
end Paper.CoherentFitting
