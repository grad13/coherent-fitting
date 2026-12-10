module

public import Paper.Assumptions
public import Paper.Derived.PointLocal
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch5.CrossStageRetention — Cross-Stage Retention & Multiclass Softmax Attenuation

Extracts `ch5_cross_stage_retention_and_multiclass` (`(C4)`) from `Paper.Chapters.Ch5_CoherentFitting`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Internal helper proving cross-stage `VanillaActivation` notch retention and multiclass
coarse Softmax Hessian attenuation `(C4)`. -/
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
    (∀ s : Fin K,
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
              Paper.Math.Splitting.Multistage.ceFisherWeight (arch.stageMarginObs s (θ_seq (t_hit + r)))))) ∧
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
  intro η n_pool m_b C_out Ω
  have hη : 0 < η := A1.hη_pos
  have hη_cat_pos : 0 < A1.η_cat := lt_trans A1.hη_pos A1.hη_lt_cat
  have hn_pos_nat : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hG_ball_nn : 0 ≤ A4.G_ball := by
    have href_ball : arch.InHorizonBall arch.θ_ref := by
      unfold VanillaStageArchitecture.InHorizonBall
      rw [sub_self, norm_zero]
      exact arch.hR_horizon_pos.le
    exact (norm_nonneg _).trans (A4.hG_ball_bd arch.θ_ref (fun _ => ⟨0, hn_pos_nat⟩) href_ball)
  have hθ0_ball : arch.InHorizonBall θ₀ := by
    have hnn :
        0 ≤ ((canonicalCumSteps arch θ₀ A4.G_stage A4.β_s A4.κ_pre A4.δ_stage K + 2 : ℕ) : ℝ) *
          (η * A4.G_ball) := by
      positivity
    unfold VanillaStageArchitecture.InHorizonBall
    linarith [A4.hball_horizon_budget]
  have hret_loc : ∀ s : Fin K,
      0 ≤ A4.concreteKappaRet s ∧
      ∀ (θ : VanillaParams setting.model) (B : Ω),
        arch.InStageActive s θ →
        arch.InStageTube s (vanillaCESGDStep setting B θ) →
        arch.stageMarginObs s θ +
          η * (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (arch.stageMarginObs s θ)) -
            A4.concreteKappaRet s) ≤
          arch.stageMarginObs s (vanillaCESGDStep setting B θ) := by
    intro s
    have hθ0_tube : arch.InStageTube s θ₀ := by
      rcases A4.htube_horizon_budget s with ⟨_, h0⟩ | ⟨hGnn, hfin⟩
      · exact h0
      · have hnn :
            0 ≤ ((canonicalCumSteps arch θ₀ A4.G_stage A4.β_s A4.κ_pre A4.δ_stage K + 2 : ℕ) : ℝ) *
              (η * A4.G_trans s) := by
          positivity
        unfold VanillaStageArchitecture.InStageTube
        linarith
    have hG_Δ_nn : 0 ≤ A4.G_Δ s :=
      (norm_nonneg _).trans
        (A4.hg_Δw_bd_loc s θ₀ (fun _ => ⟨0, hn_pos_nat⟩) ⟨hθ0_ball, hθ0_tube⟩)
    have hκ_nn : 0 ≤ A4.concreteKappaRet s := by
      unfold StandingAssumption4_DataLaplacian.concreteKappaRet
        Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet
      have := arch.hr_split_nn s
      have := arch.hR_x_nn
      generalize setting.model.activation = act
      cases act <;> positivity
    exact ⟨hκ_nn, fun θ B hact htube' =>
      (point_local_stageMarginObs_step_retention arch A4 hη.le s θ B hact htube').2⟩
  have hbuf_η : ∀ s : Fin K, η * A4.concreteKappaRet s < A4.M_buf s := by
    intro s
    rcases eq_or_lt_of_le (hret_loc s).1 with hκ0 | hκ_pos
    · rw [← hκ0, mul_zero]
      exact A4.hM_buf_pos s
    · calc η * A4.concreteKappaRet s
          < A1.η_cat * A4.concreteKappaRet s :=
            mul_lt_mul_of_pos_right A1.hη_lt_cat hκ_pos
        _ ≤ A4.M_buf s := A4.hcat_buf s
  have hret_traj : ∀ (s : Fin K) (θ_seq : ℕ → VanillaParams setting.model) (B_seq : ℕ → Ω)
      (t_hit R_post : ℕ),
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
            Paper.Math.Splitting.Multistage.ceFisherWeight (arch.stageMarginObs s (θ_seq (t_hit + r)))) := by
    intro s θ_seq B_seq t_hit R_post hstep_seq hact_seq hhit r hr
    have hκ_nn : 0 ≤ A4.concreteKappaRet s := (hret_loc s).1
    let m_ext : ℕ → ℝ := fun t =>
      Nat.recOn t (arch.stageMarginObs s (θ_seq 0)) (fun n acc =>
        if n + 1 ≤ t_hit + R_post then arch.stageMarginObs s (θ_seq (n + 1))
        else
          acc + η * (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb acc) -
            A4.concreteKappaRet s))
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
          η * (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (m_ext t)) -
            A4.concreteKappaRet s) ≤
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
            η * (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (m_ext t)) -
              A4.concreteKappaRet s) ≤
          (if t + 1 ≤ t_hit + R_post then arch.stageMarginObs s (θ_seq (t + 1))
           else m_ext t +
             η * (A4.g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (m_ext t)) -
               A4.concreteKappaRet s))
        simp only [ht1, ↓reduceIte]
        exact le_rfl
    have hhit_ext : arch.γ₀ ≤ m_ext t_hit := by
      rw [hm_ext_eq t_hit (by omega)]
      exact hhit
    have hnotch :=
      Paper.Math.Splitting.Multistage.ce_notch_retention_uniform
        hη (A4.hg_self_pos s) hκ_nn (A4.hM_buf_le s)
        (A4.hrepair s) (hbuf_η s) hhit_ext hm_step
    obtain ⟨hm_ge_ext, htail_ext⟩ := hnotch.2 r
    have hr_le : t_hit + r ≤ t_hit + R_post := by omega
    rw [hm_ext_eq (t_hit + r) hr_le] at hm_ge_ext htail_ext
    set m_val := arch.stageMarginObs s (θ_seq (t_hit + r))
    have hp_pos : 0 < Paper.Math.Splitting.Multistage.ceProb m_val := by
      unfold Paper.Math.Splitting.Multistage.ceProb
      exact inv_pos.mpr (by positivity)
    have hp_lt1 : Paper.Math.Splitting.Multistage.ceProb m_val < 1 := by
      unfold Paper.Math.Splitting.Multistage.ceProb
      rw [inv_lt_one_iff₀]
      right
      linarith [Real.exp_pos (-m_val)]
    have hw_pos : 0 < Paper.Math.Splitting.Multistage.ceFisherWeight m_val := by
      unfold Paper.Math.Splitting.Multistage.ceFisherWeight
      exact mul_pos hp_pos (sub_pos.mpr hp_lt1)
    have hw_le :
        Paper.Math.Splitting.Multistage.ceFisherWeight m_val ≤
          Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s)) := by
      unfold Paper.Math.Splitting.Multistage.ceFisherWeight
      exact (mul_le_of_le_one_left (sub_nonneg.mpr hp_lt1.le) hp_lt1.le).trans htail_ext
    have heos_rel :
        (2 / A1.η_cat) * Real.exp (A4.M_buf s - η * A4.concreteKappaRet s) <
          2 / (η * Paper.Math.Splitting.Multistage.ceFisherWeight m_val) := by
      rw [show (2 / A1.η_cat) * Real.exp (A4.M_buf s - η * A4.concreteKappaRet s) =
          (2 * Real.exp (A4.M_buf s - η * A4.concreteKappaRet s)) / A1.η_cat by ring]
      rw [div_lt_div_iff₀ hη_cat_pos (mul_pos hη hw_pos)]
      have hexp_w :
          Real.exp (A4.M_buf s - η * A4.concreteKappaRet s) *
            Paper.Math.Splitting.Multistage.ceFisherWeight m_val ≤ 1 := by
        calc Real.exp (A4.M_buf s - η * A4.concreteKappaRet s) *
              Paper.Math.Splitting.Multistage.ceFisherWeight m_val
            ≤ Real.exp (A4.M_buf s - η * A4.concreteKappaRet s) *
                Real.exp (-(A4.M_buf s - η * A4.concreteKappaRet s)) :=
              mul_le_mul_of_nonneg_left hw_le (Real.exp_pos _).le
          _ = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      have hmul_η :
          η * (Real.exp (A4.M_buf s - η * A4.concreteKappaRet s) *
            Paper.Math.Splitting.Multistage.ceFisherWeight m_val) ≤ η := by
        simpa using mul_le_mul_of_nonneg_left hexp_w hη.le
      have hlt_cat := A1.hη_lt_cat
      have hexp_pos := Real.exp_pos (A4.M_buf s - η * A4.concreteKappaRet s)
      nlinarith
    exact ⟨hm_ge_ext, htail_ext, hw_le, heos_rel⟩
  refine ⟨fun s => ⟨(hret_loc s).1, sub_pos.mpr (hbuf_η s), (hret_loc s).2, hret_traj s⟩, ?_⟩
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
end Paper.CoherentFitting
