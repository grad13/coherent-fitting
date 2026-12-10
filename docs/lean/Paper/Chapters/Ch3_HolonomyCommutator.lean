module

public import Paper.Math.Commutator.ExactCommutator
public import Paper.Math.Commutator.HelmholtzHodge
public import Paper.Math.Commutator.NonPotentialLoopWork
public import Paper.Math.Commutator.CalculusWitnesses
public import Paper.Math.Commutator.CommutativityDichotomy
public import Paper.Math.Commutator.WeightDecayAndC11
public import Paper.Assumptions
public import Paper.Derived.PointLocal
import Mathlib.Tactic

/-!
# Paper.Chapters.Ch3_HolonomyCommutator — Chapter 3 (Section 2.3)

Exports the exact finite-step SGD commutator, local curl decomposition, `C^3` non-potential
theorem, three-way commutativity dichotomy, and weight-decay grokking separation over
`Paper.Math.Commutator.*` and `Paper.Assumptions` / `Paper.Derived.*`, and proves
`ch3_subspace_tube_holonomy_and_subEoS_compression` (`(C3)` of
`vanilla_coherent_fitting_strict_four_assumptions`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Chapter 3 Theorem (`ch3_subspace_tube_holonomy_and_subEoS_compression`)**:
True subspace-tube `orthComplProj` holonomy pinch (factor `16`) and non-circular Sub-EoS
tension compression (`1 / k_copy ≤ τ_k < 1 < 2 / (η * lam_w)`) across `InSubEoSRegion` and at
`θ₀` (`(C3)` of `vanilla_coherent_fitting_strict_four_assumptions`). -/
theorem ch3_subspace_tube_holonomy_and_subEoS_compression
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀) :
    let η : ℝ := setting.opt.η
    let n_pool : ℕ := setting.data.n_samples
    let m_b : ℕ := setting.opt.batchSize
    let Ω : Type := Fin m_b → Fin n_pool
    (∀ (s : Fin K) (θ : VanillaParams setting.model) (B₁ B₂ : Ω),
      A1.InSubEoSRegion s θ →
      A2.ActiveHolonomyPair s B₁ B₂ →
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
      ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 ≤
        4 * (arch.δ_tube s.castSucc) ^ 2 ∧
      (∀ r : Fin arch.p_blk,
        (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
          16 * (arch.δ_tube s.castSucc) ^ 2 / (η ^ 4 * A2.E_min s) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
          16 * (arch.k_copy : ℝ) ^ 2 * (arch.δ_tube s.castSucc) ^ 2 /
            (η ^ 4 * A2.E_min s)) ∧
      (arch.δ_tube s.castSucc = 0 →
        ∀ r : Fin arch.p_blk,
          Paper.Ch1.cancellationTension (arch.a_of s θ r) = 1 / (arch.k_copy : ℝ))) ∧
    (∀ (s : Fin K) (θ : VanillaParams setting.model),
      A1.InSubEoSRegion s θ →
      ∀ r : Fin arch.p_blk,
        (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
          64 * (A1.D_max s) ^ 2 / (η ^ 4 * A2.E₀ s r) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
          64 * (arch.k_copy : ℝ) ^ 2 * (A1.D_max s) ^ 2 / (η ^ 4 * A2.E₀ s r) ∧
        1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) < 1 ∧
        1 < 2 / (η * A1.lam_w s)) ∧
    (∀ (s : Fin K) (r : Fin arch.p_blk),
      1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ₀ r) ∧
      Paper.Ch1.cancellationTension (arch.a_of s θ₀ r) < 1 ∧
      1 < 2 / (η * A1.lam_w s)) := by
  intro η n_pool m_b Ω
  have hη : 0 < η := A1.hη_pos
  have hk_pos_nat : 0 < arch.k_copy := lt_of_lt_of_le (by decide : 0 < 2) arch.hk_copy
  have hk1_nat : 1 ≤ arch.k_copy := le_trans (by decide : 1 ≤ 2) arch.hk_copy
  have hk_pos_real : (0 : ℝ) < (arch.k_copy : ℝ) := Nat.cast_pos.mpr hk_pos_nat
  have hn_pos_nat : 0 < n_pool := lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have hE_min_pos : ∀ s : Fin K, 0 < A2.E_min s := fun s =>
    (Finset.lt_inf'_iff _).mpr fun r _ => A2.hE₀_pos s r
  have hE_min_le : ∀ (s : Fin K) (r : Fin arch.p_blk), A2.E_min s ≤ A2.E₀ s r := fun s r =>
    Finset.inf'_le (A2.E₀ s) (Finset.mem_univ r)
  have hD_max_nn : ∀ s : Fin K, 0 ≤ A1.D_max s := fun s =>
    (mul_nonneg hη.le (norm_nonneg _)).trans
      (A1.hsubEoS_disp s θ₀ (fun _ => ⟨0, hn_pos_nat⟩) (A3.hθ0_subEoS s))
  have hsubEoS_η : ∀ s : Fin K, η * A1.lam_w s < 2 := by
    intro s
    calc η * A1.lam_w s
        < A1.η_cat * A1.lam_w s :=
          mul_lt_mul_of_pos_right A1.hη_lt_cat (A1.hlam_w_pos s)
      _ ≤ 2 := A1.hcat_subEoS s
  have hnoncirc_r :
      ∀ (s : Fin K) (θ : VanillaParams setting.model) (B₁ B₂ : Ω) (r : Fin arch.p_blk),
        A1.InSubEoSRegion s θ →
        A2.ActiveHolonomyPair s B₁ B₂ →
        (1 / 4 : ℝ) * η ^ 4 * (Paper.Ch1.cancellationTension (arch.a_of s θ r)) ^ 2 *
            (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) *
            A2.E₀ s r ≤
          ∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ B₁ B₂ r j‖ ^ 2 ∧
        (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
          64 * (A1.D_max s) ^ 2 / (η ^ 4 * A2.E₀ s r) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
          64 * (arch.k_copy : ℝ) ^ 2 * (A1.D_max s) ^ 2 / (η ^ 4 * A2.E₀ s r) ∧
        (1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) ∧
          Paper.Ch1.cancellationTension (arch.a_of s θ r) < 1 ∧
          1 < 2 / (η * A1.lam_w s)) := by
    intro s θ B₁ B₂ r hsub hact
    have hE₀_pos : 0 < A2.E₀ s r := A2.hE₀_pos s r
    have ha_cc_r : Paper.Ch1.IsCCAlloc (arch.a_of s θ r) :=
      vanillaCCAlloc_sum_eq_one setting hk1_nat arch.layout s θ r
    obtain ⟨u_hol, hu_hol, herr_all⟩ := A1.hsubEoS_taylor s θ r hsub
    have herr := herr_all B₁ B₂ hact
    let a := arch.a_of s θ r
    let err_taylor : Fin arch.k_copy → VanillaInputEuclid setting := fun j =>
      arch.comm_perp_of s θ B₁ B₂ r j -
        (η ^ 2 * Paper.Ch1.cancellationTension a * (a j - 1 / (arch.k_copy : ℝ))) • u_hol
    have hblk_proj :
        ∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ B₁ B₂ r j‖ ^ 2 ≤
          ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
            (sgdComm
              (vanillaEuclidMiniBatchCEGrad setting B₁)
              (vanillaEuclidMiniBatchCEGrad setting B₂)
              η (vanillaParamsToEuclid θ))‖ ^ 2 :=
      vanillaCommPerp_sq_sum_le_starProj setting (arch.layout.layer0CopyIdx arch.hlayout_ℓ0)
        (fun s' r' j₁ j₂ hj =>
          (Prod.mk.inj (arch.layout.layer0CopyIdx_inj arch.hlayout_ℓ0 s' hj)).2)
        (arch.U s.castSucc) s r
        (fun v hv j₁ j₂ => arch.hlayout_U_sym s v hv r j₁ j₂) θ B₁ B₂
    have hdecomp :
        let c_gn : Fin arch.k_copy → VanillaInputEuclid setting :=
          fun j => (η ^ 2 * Paper.Ch1.cancellationTension a * a j) • u_hol
        let c_bar : VanillaInputEuclid setting :=
          (1 / (arch.k_copy : ℝ)) • ∑ i : Fin arch.k_copy, c_gn i
        ∀ j : Fin arch.k_copy,
          arch.comm_perp_of s θ B₁ B₂ r j = (c_gn j - c_bar) + err_taylor j := by
      intro c_gn c_bar j
      have hc_bar_eq :
          c_bar = (η ^ 2 * Paper.Ch1.cancellationTension a * (1 / (arch.k_copy : ℝ))) • u_hol := by
        dsimp [c_bar, c_gn]
        have hsum :
            (∑ i : Fin arch.k_copy, (η ^ 2 * Paper.Ch1.cancellationTension a * a i) • u_hol) =
              (η ^ 2 * Paper.Ch1.cancellationTension a * ∑ i : Fin arch.k_copy, a i) • u_hol := by
          rw [← Finset.sum_smul, Finset.mul_sum]
        have ha1 : ∑ i : Fin arch.k_copy, a i = 1 := ha_cc_r
        rw [hsum, ha1, mul_one, smul_smul]
        congr 1; ring
      have hdiff : c_gn j - c_bar =
          (η ^ 2 * Paper.Ch1.cancellationTension a * (a j - 1 / (arch.k_copy : ℝ))) • u_hol := by
        rw [hc_bar_eq]
        dsimp [c_gn]
        rw [← sub_smul]
        congr 1; ring
      rw [hdiff]
      dsimp [err_taylor]
      abel
    have herr_t :
        Real.sqrt (∑ j : Fin arch.k_copy, ‖err_taylor j‖ ^ 2) ≤
          η ^ 2 * Paper.Ch1.cancellationTension a *
            Real.sqrt (Paper.Ch1.cancellationTension a - 1 / (arch.k_copy : ℝ)) *
            ((1 / 2 : ℝ) * Real.sqrt (A2.E₀ s r) +
              0 * η * Paper.Ch1.cancellationTension a * (0 : ℝ) ^ 2) := by
      calc Real.sqrt (∑ j : Fin arch.k_copy, ‖err_taylor j‖ ^ 2)
          ≤ (1 / 2 : ℝ) * η ^ 2 * Paper.Ch1.cancellationTension a *
              Real.sqrt (Paper.Ch1.cancellationTension a - 1 / (arch.k_copy : ℝ)) *
              Real.sqrt (A2.E₀ s r) := herr
        _ = η ^ 2 * Paper.Ch1.cancellationTension a *
              Real.sqrt (Paper.Ch1.cancellationTension a - 1 / (arch.k_copy : ℝ)) *
              ((1 / 2 : ℝ) * Real.sqrt (A2.E₀ s r) +
                0 * η * Paper.Ch1.cancellationTension a * (0 : ℝ) ^ 2) := by ring
    have hnoncirc :=
      Paper.Math.DynamicEoS.noncircular_subEoS_holonomy_with_taylor_validity
        (arch.U s.castSucc) arch.hk_copy ha_cc_r
        (vanillaEuclidMiniBatchCEGrad setting B₁)
        (vanillaEuclidMiniBatchCEGrad setting B₂)
        (vanillaParamsToEuclid θ)
        u_hol
        (arch.comm_perp_of s θ B₁ B₂ r)
        err_taylor
        (Δ_res := (1 / 2 : ℝ) * Real.sqrt (A2.E₀ s r)) (C_T := 0) (G_w := 0)
        hη (hD_max_nn s) hE₀_pos (A1.hlam_w_pos s)
        (A1.hsubEoS_disp s θ B₁ hsub)
        (A1.hsubEoS_disp s θ B₂ hsub)
        (A1.hsubEoS_seg_lip s θ B₁ B₂ hsub)
        (A1.hsubEoS_seg_lip s θ B₂ B₁ hsub)
        hu_hol hblk_proj hdecomp herr_t (by linarith)
    have h1m_nn : 0 ≤ 1 - 1 / (arch.k_copy : ℝ) := by
      have hk_ge1 : (1 : ℝ) ≤ (arch.k_copy : ℝ) := by exact_mod_cast hk1_nat
      have hinv_le1 : 1 / (arch.k_copy : ℝ) ≤ 1 := (div_le_one hk_pos_real).mpr hk_ge1
      linarith
    have hdom_r :
        64 * (arch.k_copy : ℝ) ^ 2 * (A1.D_max s) ^ 2 <
          (1 - 1 / (arch.k_copy : ℝ)) * (η ^ 4 * A2.E₀ s r) := by
      calc 64 * (arch.k_copy : ℝ) ^ 2 * (A1.D_max s) ^ 2
          < (1 - 1 / (arch.k_copy : ℝ)) * (η ^ 4 * A2.E_min s) := A1.hhol_dom s
        _ ≤ (1 - 1 / (arch.k_copy : ℝ)) * (η ^ 4 * A2.E₀ s r) := by
            apply mul_le_mul_of_nonneg_left _ h1m_nn
            exact mul_le_mul_of_nonneg_left (hE_min_le s r) (pow_pos hη 4).le
    exact ⟨hnoncirc.2.1, hnoncirc.2.2.1.1, hnoncirc.2.2.1.2.2,
      hnoncirc.2.2.2 (hsubEoS_η s) hdom_r⟩
  have hsubEoS_all :
      ∀ (s : Fin K) (θ : VanillaParams setting.model),
        A1.InSubEoSRegion s θ →
        ∀ r : Fin arch.p_blk,
          (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
            64 * (A1.D_max s) ^ 2 / (η ^ 4 * A2.E₀ s r) ∧
          Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
            64 * (arch.k_copy : ℝ) ^ 2 * (A1.D_max s) ^ 2 / (η ^ 4 * A2.E₀ s r) ∧
          1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) ∧
          Paper.Ch1.cancellationTension (arch.a_of s θ r) < 1 ∧
          1 < 2 / (η * A1.lam_w s) := by
    intro s θ hsub r
    have _ := A2.hb_distinct s
    obtain ⟨_, hcub, hlin, hlo, hlt1, hlt_eos⟩ :=
      hnoncirc_r s θ (A2.b₁ s) (A2.b₂ s) r hsub (A2.hb_active s)
    exact ⟨hcub, hlin, hlo, hlt1, hlt_eos⟩
  refine ⟨?_, hsubEoS_all, fun s r => ?_⟩
  · intro s θ B₁ B₂ hsub hact g₁ g₂ θ_E U_s h12 h21
    have hhol_quarter :
        ∑ r' : Fin arch.p_blk,
          η ^ 4 * (Paper.Ch1.cancellationTension (arch.a_of s θ r')) ^ 2 *
            (Paper.Ch1.cancellationTension (arch.a_of s θ r') - 1 / (arch.k_copy : ℝ)) *
            (A2.E₀ s r' / 4) ≤
          ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 := by
      have hper : ∀ r' : Fin arch.p_blk,
          η ^ 4 * (Paper.Ch1.cancellationTension (arch.a_of s θ r')) ^ 2 *
            (Paper.Ch1.cancellationTension (arch.a_of s θ r') - 1 / (arch.k_copy : ℝ)) *
            (A2.E₀ s r' / 4) ≤
          ∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ B₁ B₂ r' j‖ ^ 2 := fun r' => by
        calc η ^ 4 * (Paper.Ch1.cancellationTension (arch.a_of s θ r')) ^ 2 *
              (Paper.Ch1.cancellationTension (arch.a_of s θ r') - 1 / (arch.k_copy : ℝ)) *
              (A2.E₀ s r' / 4)
            = (1 / 4 : ℝ) * η ^ 4 * (Paper.Ch1.cancellationTension (arch.a_of s θ r')) ^ 2 *
                (Paper.Ch1.cancellationTension (arch.a_of s θ r') - 1 / (arch.k_copy : ℝ)) *
                A2.E₀ s r' := by ring
          _ ≤ ∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ B₁ B₂ r' j‖ ^ 2 :=
              (hnoncirc_r s θ B₁ B₂ r' hsub hact).1
      calc ∑ r' : Fin arch.p_blk, _
          ≤ ∑ r' : Fin arch.p_blk,
              ∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ B₁ B₂ r' j‖ ^ 2 :=
            Finset.sum_le_sum fun r' _ => hper r'
        _ ≤ ‖Paper.Math.DynamicEoS.orthComplProj U_s (sgdComm g₁ g₂ η θ_E)‖ ^ 2 :=
            vanillaCommPerp_sq_sum_le_starProj_multi setting
              (arch.layout.layer0CopyIdx arch.hlayout_ℓ0)
              (arch.layout.layer0CopyIdx_inj arch.hlayout_ℓ0)
              U_s s (arch.hlayout_U_sym s) θ B₁ B₂
    have ha_cc_all : ∀ r' : Fin arch.p_blk, Paper.Ch1.IsCCAlloc (arch.a_of s θ r') :=
      fun r' => vanillaCCAlloc_sum_eq_one setting hk1_nat arch.layout s θ r'
    have hpinch :=
      Paper.Math.DynamicEoS.subspace_tube_normal_commutator_holonomy_pinch
        U_s hk1_nat (arch.a_of s θ) ha_cc_all
        g₁ g₂ θ_E (fun r' => A2.E₀ s r' / 4) hη (arch.hδ_tube_nn s.castSucc)
        (div_pos (hE_min_pos s) (by norm_num : (0 : ℝ) < 4))
        (fun r' => div_le_div_of_nonneg_right (hE_min_le s r') (by norm_num))
        h12 h21 hhol_quarter
    have hden_ne : η ^ 4 * A2.E_min s ≠ 0 := (mul_pos (pow_pos hη 4) (hE_min_pos s)).ne'
    refine ⟨hpinch.1, fun r => ⟨?_, ?_⟩, hpinch.2.2.2.2⟩
    · exact (hpinch.2.2.1 r).1.trans_eq (by field_simp [hden_ne]; ring)
    · exact (hpinch.2.2.2.1 r).trans_eq (by field_simp [hden_ne]; ring)
  · have h0 := hsubEoS_all s θ₀ (A3.hθ0_subEoS s) r
    exact ⟨h0.2.2.1, h0.2.2.2.1, h0.2.2.2.2⟩

end
end
end Paper.CoherentFitting
