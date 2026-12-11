module

public import Paper.Assumptions
public import Paper.Derived.Trajectory
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch5.CrossStageRetention — Stochastic Barrier Retention & Multiclass Softmax Attenuation

Provides:
- `crossStageBarrierRetention`: stochastic Barrier Retention (`stage_retention_fail_prob_le` /
  `A4.δ_ret s`) together with `0 < A4.M_buf s / 2` and exponential tail/Fisher attenuation
  whenever `A4.M_buf s / 2 ≤ m`;
- `ch5_cross_stage_retention_and_multiclass`: combines `crossStageBarrierRetention` with
  `multiclassSoftmaxAttenuation` (`(C4)`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

/-- Stochastic cross-stage Barrier Retention wrapping `stage_retention_fail_prob_le` (`A4.δ_ret s`),
`0 < A4.M_buf s / 2`, and exponential CE tail & Fisher attenuation whenever `A4.M_buf s / 2 ≤ m`. -/
lemma crossStageBarrierRetention
    (setting : VanillaSetting)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    let T_tot : ℕ := A4.totalSteps
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_tot
    ∀ s : Fin K,
      0 < A4.M_buf s / 2 ∧
      (let stageRetentionFailEvent : Finset (Fin T_tot → Ω) :=
        Finset.univ.filter (fun ω : Fin T_tot → Ω =>
          (∀ (t : ℕ) (ht : t ≤ T_tot),
            arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
          ∃ (k : ℕ) (hk : k ≤ T_tot),
            arch.γ₀ ≤
              arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) ∧
            ∃ (t₂ : ℕ) (ht₂ : t₂ ≤ T_tot),
              k ≤ t₂ ∧
              arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t₂ ht₂) ≤
                A4.M_buf s / 2)
      ∑ ω ∈ stageRetentionFailEvent, P_tot ω ≤ A4.δ_ret s) ∧
      (∀ m : ℝ, A4.M_buf s / 2 ≤ m →
        1 - Paper.Math.Splitting.Multistage.ceProb m ≤ Real.exp (-(A4.M_buf s / 2)) ∧
        Paper.Math.Splitting.Multistage.ceFisherWeight m ≤ Real.exp (-(A4.M_buf s / 2)) ∧
        (2 / A1.η_cat) * Real.exp (A4.M_buf s / 2) <
          2 / (η * Paper.Math.Splitting.Multistage.ceFisherWeight m)) := by
  intro η n_pool m_b Ω T_tot P_tot s
  have hη : 0 < η := A1.hη_pos
  have hη_cat_pos : 0 < A1.η_cat := lt_trans A1.hη_pos A1.hη_lt_cat
  have hbuf_half_pos : 0 < A4.M_buf s / 2 := half_pos (A4.hM_buf_pos s)
  have hfail := stage_retention_fail_prob_le arch A1 A3 A4 s
  refine ⟨hbuf_half_pos, hfail, fun m hm => ?_⟩
  have h1m_le : 1 - Paper.Math.Splitting.Multistage.ceProb m ≤ Real.exp (-m) := by
    unfold Paper.Math.Splitting.Multistage.ceProb
    have hpos : 0 < 1 + Real.exp (-m) := by positivity
    have h1 : 1 - (1 + Real.exp (-m))⁻¹ = Real.exp (-m) / (1 + Real.exp (-m)) := by
      field_simp [hpos.ne']
      ring
    rw [h1, div_le_iff₀ hpos]
    nlinarith [Real.exp_pos (-m)]
  have htail :
      1 - Paper.Math.Splitting.Multistage.ceProb m ≤ Real.exp (-(A4.M_buf s / 2)) :=
    h1m_le.trans (Real.exp_le_exp.mpr (by linarith))
  have hp_pos : 0 < Paper.Math.Splitting.Multistage.ceProb m :=
    Paper.Math.Splitting.Multistage.ceProb_pos m
  have hp_lt1 : Paper.Math.Splitting.Multistage.ceProb m < 1 :=
    Paper.Math.Splitting.Multistage.ceProb_lt_one m
  have hw_pos : 0 < Paper.Math.Splitting.Multistage.ceFisherWeight m := by
    unfold Paper.Math.Splitting.Multistage.ceFisherWeight
    exact mul_pos hp_pos (sub_pos.mpr hp_lt1)
  have hw_le :
      Paper.Math.Splitting.Multistage.ceFisherWeight m ≤ Real.exp (-(A4.M_buf s / 2)) := by
    unfold Paper.Math.Splitting.Multistage.ceFisherWeight
    exact (mul_le_of_le_one_left (sub_nonneg.mpr hp_lt1.le) hp_lt1.le).trans htail
  have heos_rel :
      (2 / A1.η_cat) * Real.exp (A4.M_buf s / 2) <
        2 / (η * Paper.Math.Splitting.Multistage.ceFisherWeight m) := by
    rw [show (2 / A1.η_cat) * Real.exp (A4.M_buf s / 2) =
        (2 * Real.exp (A4.M_buf s / 2)) / A1.η_cat by ring]
    rw [div_lt_div_iff₀ hη_cat_pos (mul_pos hη hw_pos)]
    have hexp_w :
        Real.exp (A4.M_buf s / 2) * Paper.Math.Splitting.Multistage.ceFisherWeight m ≤ 1 := by
      calc Real.exp (A4.M_buf s / 2) * Paper.Math.Splitting.Multistage.ceFisherWeight m
          ≤ Real.exp (A4.M_buf s / 2) * Real.exp (-(A4.M_buf s / 2)) :=
            mul_le_mul_of_nonneg_left hw_le (Real.exp_pos _).le
        _ = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    have hmul_η :
        η * (Real.exp (A4.M_buf s / 2) * Paper.Math.Splitting.Multistage.ceFisherWeight m) ≤ η := by
      simpa using mul_le_mul_of_nonneg_left hexp_w hη.le
    have hlt_cat := A1.hη_lt_cat
    have hexp_pos := Real.exp_pos (A4.M_buf s / 2)
    nlinarith
  exact ⟨htail, hw_le, heos_rel⟩

/-- Internal helper combining stochastic Barrier Retention (`crossStageBarrierRetention`) and
multiclass coarse Softmax Hessian attenuation (`(C4)`). -/
lemma ch5_cross_stage_retention_and_multiclass
    (setting : VanillaSetting)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let C_out : ℕ := setting.model.widths (Fin.last (setting.model.depth + 1))
    let Ω : Type := Fin m_b → Fin n_pool
    let T_tot : ℕ := A4.totalSteps
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb n_pool m_b) T_tot
    (∀ s : Fin K,
      0 < A4.M_buf s / 2 ∧
      (let stageRetentionFailEvent : Finset (Fin T_tot → Ω) :=
        Finset.univ.filter (fun ω : Fin T_tot → Ω =>
          (∀ (t : ℕ) (ht : t ≤ T_tot),
            arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
          ∃ (k : ℕ) (hk : k ≤ T_tot),
            arch.γ₀ ≤
              arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk) ∧
            ∃ (t₂ : ℕ) (ht₂ : t₂ ≤ T_tot),
              k ≤ t₂ ∧
              arch.stageMarginObs s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t₂ ht₂) ≤
                A4.M_buf s / 2)
      ∑ ω ∈ stageRetentionFailEvent, P_tot ω ≤ A4.δ_ret s) ∧
      (∀ m : ℝ, A4.M_buf s / 2 ≤ m →
        1 - Paper.Math.Splitting.Multistage.ceProb m ≤ Real.exp (-(A4.M_buf s / 2)) ∧
        Paper.Math.Splitting.Multistage.ceFisherWeight m ≤ Real.exp (-(A4.M_buf s / 2)) ∧
        (2 / A1.η_cat) * Real.exp (A4.M_buf s / 2) <
          2 / (η * Paper.Math.Splitting.Multistage.ceFisherWeight m))) ∧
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
          (∑ c : Fin C_out, p c * u_fine c) ^ 2 = 2 * p y))) := by
  intro η n_pool m_b C_out Ω T_tot P_tot
  refine ⟨crossStageBarrierRetention setting arch A1 A3 A4, ?_⟩
  intro θ idx S y z p hy hcoarse
  have hmc :=
    Paper.Math.Splitting.Multistage.coarse_superclass_softmax_hessian_attenuation_and_fine_drive
      S z y hy hcoarse
  have hp_def : p = fun c : Fin C_out => Real.exp (z c) / ∑ k : Fin C_out, Real.exp (z k) := rfl
  rw [hp_def]
  refine ⟨hmc.1, fun v Δ_v hΔ hvS hvC => (hmc.2.1 v Δ_v hΔ hvS hvC).2, ?_⟩
  intro y' hy' hne hzy
  have hf := hmc.2.2 y' hy' hne hzy
  exact ⟨hf.1, hf.2.1⟩

end

end
end
end Paper.CoherentFitting
