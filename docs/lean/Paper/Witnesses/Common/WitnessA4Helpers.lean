module

public import Paper.Chapters.Ch5_CoherentFitting
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.WitnessA4Helpers — Shared Witness Analytic & A4 Helpers

Shared `Real.exp` bounds, product Lipschitz inequality, `k_copy = 2` CC-allocation / Taylor
identities, and `derivedNoisyStepLip` bounds used across both witnesses.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma witness_exp1_tight :
    (2718 / 1000 : ℝ) ≤ Real.exp 1 ∧ Real.exp 1 ≤ (2719 / 1000 : ℝ) := by
  have hexp1_le : Real.exp 1 ≤ 2719 / 1000 := by
    have hb := Real.exp_bound (x := (1 : ℝ)) (by norm_num) (n := 7) (by norm_num)
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_one] at hb
    norm_num [Nat.factorial] at hb
    linarith [(abs_le.mp hb).2]
  have hexp1_ge : (2718 / 1000 : ℝ) ≤ Real.exp 1 := by
    have hs := Real.sum_le_exp_of_nonneg (zero_le_one : (0 : ℝ) ≤ 1) 7
    rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
      Finset.sum_range_one] at hs
    norm_num [Nat.factorial] at hs
    linarith
  exact ⟨hexp1_ge, hexp1_le⟩

lemma witness_exp_neg_le_quarter {x : ℝ} (hx : 3 ≤ x) :
    Real.exp (-x) ≤ 1 / 4 := by
  rw [Real.exp_neg]
  have hx1 : (4 : ℝ) ≤ 1 + x := by linarith
  have hexp : 1 + x ≤ Real.exp x := by linarith [Real.add_one_le_exp x]
  have h4_le : (4 : ℝ) ≤ Real.exp x := hx1.trans hexp
  exact (inv_anti₀ (by norm_num) h4_le).trans_eq (by norm_num)

lemma witness_prod_lip {r : ℝ} (hr_nn : 0 ≤ r)
    (a' a b' b Ma Mb Ca Cb : ℝ)
    (hCa : 0 ≤ Ca) (ha : |a| ≤ Ma) (hb' : |b'| ≤ Mb)
    (hda : |a' - a| ≤ Ca * r) (hdb : |b' - b| ≤ Cb * r) :
    |a' * b' - a * b| ≤ (Ma * Cb + Mb * Ca) * r := by
  calc |a' * b' - a * b|
      = |(a' - a) * b' + a * (b' - b)| := by ring_nf
    _ ≤ |(a' - a) * b'| + |a * (b' - b)| := abs_add_le _ _
    _ = |a' - a| * |b'| + |a| * |b' - b| := by rw [abs_mul, abs_mul]
    _ ≤ (Ca * r) * Mb + Ma * (Cb * r) :=
        add_le_add
          (mul_le_mul hda hb' (abs_nonneg b') (mul_nonneg hCa hr_nn))
          (mul_le_mul ha hdb (abs_nonneg (b' - b)) (ha.trans' (abs_nonneg a)))
    _ = (Ma * Cb + Mb * Ca) * r := by ring

lemma witness_k2_ccAlloc_diff_half
    (setting : VanillaSetting)
    (layout : StageCopyLayout setting.model 1 1 2)
    (θ : VanillaParams setting.model)
    (hvsum_ne : ‖vanillaStageBlockOutSum setting layout 0 θ 0‖ ≠ 0) :
    let vsum := vanillaStageBlockOutSum setting layout 0 θ 0
    let a := vanillaCCAlloc setting layout 0 θ 0
    a 0 - 1 / 2 =
      (∑ r : Fin (setting.model.widths (layout.ℓ 0).succ.succ),
        ((θ (layout.ℓ 0).succ).W r (layout.copyIdx 0 0 0) ^ 2 -
          (θ (layout.ℓ 0).succ).W r (layout.copyIdx 0 0 1) ^ 2)) /
        (2 * ‖vsum‖ ^ 2) := by
  intro vsum a
  have h_alloc : ∀ j : Fin 2,
      a j = inner ℝ (vanillaLayerOutCol setting.model (layout.ℓ 0).succ
          (layout.copyIdx 0 0 j) θ) vsum / ‖vsum‖ ^ 2 := fun j => by
    dsimp [a, vanillaCCAlloc]
    split_ifs with h0
    · exfalso; exact absurd (norm_eq_zero.mp h0) (norm_ne_zero_iff.mp hvsum_ne)
    · rfl
  have ha_sum := vanillaCCAlloc_sum_eq_one setting (by decide) layout 0 θ 0
  rw [Fin.sum_univ_two] at ha_sum
  have hnorm0 :
      inner ℝ (vanillaLayerOutCol setting.model (layout.ℓ 0).succ
          (layout.copyIdx 0 0 0) θ) vsum -
        inner ℝ (vanillaLayerOutCol setting.model (layout.ℓ 0).succ
          (layout.copyIdx 0 0 1) θ) vsum =
        ∑ r : Fin (setting.model.widths (layout.ℓ 0).succ.succ),
          ((θ (layout.ℓ 0).succ).W r (layout.copyIdx 0 0 0) ^ 2 -
            (θ (layout.ℓ 0).succ).W r (layout.copyIdx 0 0 1) ^ 2) := by
    dsimp [vsum, vanillaStageBlockOutSum, vanillaLayerOutCol]
    rw [Fin.sum_univ_two]
    erw [PiLp.inner_apply, PiLp.inner_apply]
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun r _ => ?_
    change ((θ (layout.ℓ 0).succ).W r (layout.copyIdx 0 0 0) +
        (θ (layout.ℓ 0).succ).W r (layout.copyIdx 0 0 1)) *
        (θ (layout.ℓ 0).succ).W r (layout.copyIdx 0 0 0) -
      ((θ (layout.ℓ 0).succ).W r (layout.copyIdx 0 0 0) +
        (θ (layout.ℓ 0).succ).W r (layout.copyIdx 0 0 1)) *
        (θ (layout.ℓ 0).succ).W r (layout.copyIdx 0 0 1) = _
    ring
  have ha0_diff : a 0 - 1 / 2 = (a 0 - a 1) / 2 := by linarith
  rw [ha0_diff, h_alloc 0, h_alloc 1, ← sub_div, hnorm0, div_div, mul_comm (‖vsum‖ ^ 2) 2]

lemma witness_k2_errTaylor_eq
    (setting : VanillaSetting)
    (layout : StageCopyLayout setting.model 1 1 2)
    (hℓ0 : ∀ s : Fin 1, (layout.ℓ s).val = 0)
    (u_hol : VanillaInputEuclid setting)
    (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (j : Fin 2) :
    let a := vanillaCCAlloc setting layout 0 θ 0
    vanillaErrTaylor setting (vanillaCCAlloc setting layout) (fun _ _ _ => u_hol)
      (vanillaCommPerp setting (layout.layer0CopyIdx hℓ0)) 0 θ B₁ B₂ 0 j =
    vanillaCommPerp setting (layout.layer0CopyIdx hℓ0) 0 θ B₁ B₂ 0 j -
      (setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
        (a j - 1 / ((2 : ℕ) : ℝ))) • u_hol := by
  intro a
  have hsum : ∑ i : Fin 2, a i = 1 :=
    vanillaCCAlloc_sum_eq_one setting (by decide) layout 0 θ 0
  unfold vanillaErrTaylor Paper.Ch1.cancellationTension Paper.Ch1.sqNorm
  dsimp only
  rw [← Finset.sum_smul, ← Finset.mul_sum, hsum, mul_one, smul_smul, ← sub_smul]
  congr 2
  ring

lemma witness_derivedNoisyStepLip_pos
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) :
    0 < arch.derivedNoisyStepLip :=
  lt_of_lt_of_le zero_lt_one (le_max_left _ _)

lemma witness_derivedNoisyStepLip_ball_bd
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (hη : 0 ≤ setting.opt.η)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hball : arch.InHorizonBall θ) :
    |arch.noisyMarginStepDiff θ B| ≤ setting.opt.η * arch.derivedNoisyStepLip := by
  have hraw := vanillaSubsetMargin_step_abs_diff_le_on_ball setting arch.noisyPool
    arch.noisyPosClass arch.noisyNegClass arch.θ_ref arch.hX_bd θ B hη hball
  dsimp only [VanillaStageArchitecture.noisyMarginStepDiff,
    VanillaStageArchitecture.m_noisy_of,
    VanillaStageArchitecture.derivedNoisyStepLip,
    VanillaStageArchitecture.derivedStepGradCap]
  exact hraw.trans (mul_le_mul_of_nonneg_left (le_max_right _ _) hη)

end
end
end Paper.CoherentFitting
