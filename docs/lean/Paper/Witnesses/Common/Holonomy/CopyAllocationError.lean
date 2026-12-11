module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Algebra.EuclideanNorms
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.Holonomy.CopyAllocationError — Shared `k = 2` Copy-Allocation & Taylor Identities

Shared copy-allocation difference and Taylor error identities for `k_copy = 2` witnesses.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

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


end
end
end Paper.CoherentFitting
