module

public import Paper.Math.Splitting.MinibatchDoubleSuppression
public import Paper.Math.VanillaBounds.SubspaceGeometry
import Mathlib.Tactic

/-!
# Paper.Derived.NoisyDilution — Layer-2 Derivation of `1 / n` Noisy-Label Dilution

Promotes the `1 / n_samples` noisy-margin expected drift dilution from an assumption into a
machine-checked Layer-2 theorem derived strictly from uniform i.i.d. mini-batch sampling
(`finitePoolBatchProb`) and clean-batch non-resonance (any batch disjoint from the noisy subset
`S` yields non-positive noisy-margin increment `≤ 0`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open Paper.Ch5
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Cardinality of batches `B : Fin m → Fin n` hitting a subset `S : Finset (Fin n)` is bounded by
`m * S.card * n ^ (m - 1)` (union bound over the `m` batch slots). -/
lemma card_batches_hitting_subset_le {n m : ℕ} (_hm : 1 ≤ m) (S : Finset (Fin n)) :
    ((Finset.univ.filter fun B : Fin m → Fin n => ∃ i : Fin m, B i ∈ S).card : ℝ) ≤
      (m : ℝ) * (S.card : ℝ) * (n : ℝ) ^ (m - 1) := by
  have hsub :
      (Finset.univ.filter fun B : Fin m → Fin n => ∃ i : Fin m, B i ∈ S) ⊆
        Finset.univ.biUnion fun i : Fin m =>
          Finset.univ.filter fun B : Fin m → Fin n => B i ∈ S := by
    intro B hB
    rw [Finset.mem_filter] at hB
    rcases hB.2 with ⟨i, hi⟩
    exact Finset.mem_biUnion.mpr ⟨i, Finset.mem_univ i, Finset.mem_filter.mpr ⟨Finset.mem_univ B, hi⟩⟩
  have hcard_slot : ∀ i : Fin m,
      (Finset.univ.filter fun B : Fin m → Fin n => B i ∈ S).card = S.card * n ^ (m - 1) := by
    intro i
    let e : (Fin m → Fin n) ≃ Fin n × ({j : Fin m // j ≠ i} → Fin n) :=
      { toFun := fun B => (B i, fun j => B j.val)
        invFun := fun p j => if h : j = i then p.1 else p.2 ⟨j, h⟩
        left_inv := fun B => by
          funext j
          by_cases h : j = i
          · subst h; simp
          · simp [h]
        right_inv := fun p => by
          ext
          · simp
          · rename_i j
            simp [j.property] }
    have hcard_eq :
        (Finset.univ.filter fun B : Fin m → Fin n => B i ∈ S).card =
          (S ×ˢ (Finset.univ : Finset ({j : Fin m // j ≠ i} → Fin n))).card := by
      refine Finset.card_bij (fun B _ => e B) ?_ ?_ ?_
      · intro B hB
        rw [Finset.mem_filter] at hB
        exact Finset.mem_product.mpr ⟨hB.2, Finset.mem_univ _⟩
      · intro B₁ _ B₂ _ h
        exact e.injective h
      · intro p hp
        rw [Finset.mem_product] at hp
        refine ⟨e.symm p, ?_, e.apply_symm_apply p⟩
        rw [Finset.mem_filter]
        refine ⟨Finset.mem_univ _, ?_⟩
        simpa [e] using hp.1
    rw [hcard_eq, Finset.card_product, Finset.card_univ, Fintype.card_fun, Fintype.card_fin]
    have hcard_sub : Fintype.card {j : Fin m // j ≠ i} = m - 1 := by
      rw [Fintype.card_subtype_compl, Fintype.card_fin, Fintype.card_unique]
    rw [hcard_sub]
  have hnat :
      (Finset.univ.filter fun B : Fin m → Fin n => ∃ i : Fin m, B i ∈ S).card ≤
        m * (S.card * n ^ (m - 1)) := by
    calc (Finset.univ.filter fun B : Fin m → Fin n => ∃ i : Fin m, B i ∈ S).card
        ≤ (Finset.univ.biUnion fun i : Fin m =>
            Finset.univ.filter fun B : Fin m → Fin n => B i ∈ S).card :=
          Finset.card_le_card hsub
      _ ≤ ∑ i : Fin m, (Finset.univ.filter fun B : Fin m → Fin n => B i ∈ S).card :=
          Finset.card_biUnion_le
      _ = ∑ _i : Fin m, (S.card * n ^ (m - 1)) :=
          Finset.sum_congr rfl fun i _ => hcard_slot i
      _ = m * (S.card * n ^ (m - 1)) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  have hcast : ((Finset.univ.filter fun B : Fin m → Fin n => ∃ i : Fin m, B i ∈ S).card : ℝ) ≤
      ((m * (S.card * n ^ (m - 1)) : ℕ) : ℝ) := by exact_mod_cast hnat
  push_cast at hcast
  linarith

/-- **Layer-2 Derived `1 / n` Noisy-Margin Expected Dilution (`noisy_exp_dilution_of_nonresonance`)**:
Under uniform i.i.d. mini-batch sampling (`finitePoolBatchProb`), if any mini-batch `B` disjoint
from a noisy subset `S : Finset (Fin n_samples)` produces a non-positive noisy-margin increment
(`≤ 0`) and any mini-batch hitting `S` has increment at most `C ≥ 0`, then the expected 1-step
noisy-margin drift is diluted by `(batchSize * S.card) / n_samples`:
`∑ B, finitePoolBatchProb n m B * Δm(B) ≤ ((m * S.card) / n) * C`. -/
theorem noisy_exp_dilution_of_nonresonance
    {n m : ℕ} (hn : 0 < n) (hm : 1 ≤ m)
    (S : Finset (Fin n)) (Δm : (Fin m → Fin n) → ℝ) (C : ℝ) (hC : 0 ≤ C)
    (hclean : ∀ B : Fin m → Fin n, (∀ i : Fin m, B i ∉ S) → Δm B ≤ 0)
    (hnoisy : ∀ B : Fin m → Fin n, (∃ i : Fin m, B i ∈ S) → Δm B ≤ C) :
    ∑ B : Fin m → Fin n, finitePoolBatchProb n m B * Δm B ≤
      ((m : ℝ) * (S.card : ℝ) / (n : ℝ)) * C := by
  let hit : Finset (Fin m → Fin n) :=
    Finset.univ.filter fun B : Fin m → Fin n => ∃ i : Fin m, B i ∈ S
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hprob_nn : ∀ B, 0 ≤ finitePoolBatchProb n m B := by
    intro B; dsimp [finitePoolBatchProb]; positivity
  have hterm : ∀ B : Fin m → Fin n,
      finitePoolBatchProb n m B * Δm B ≤
        if B ∈ hit then ((n : ℝ) ^ m)⁻¹ * C else 0 := by
    intro B
    by_cases hB : B ∈ hit
    · simp only [hB, ↓reduceIte]
      have hhit : ∃ i : Fin m, B i ∈ S := (Finset.mem_filter.mp hB).2
      exact mul_le_mul_of_nonneg_left (hnoisy B hhit) (hprob_nn B)
    · simp only [hB, ↓reduceIte]
      have hdisj : ∀ i : Fin m, B i ∉ S := by
        intro i hi
        exact hB (Finset.mem_filter.mpr ⟨Finset.mem_univ B, ⟨i, hi⟩⟩)
      exact mul_nonpos_of_nonneg_of_nonpos (hprob_nn B) (hclean B hdisj)
  have hsum_le :
      ∑ B : Fin m → Fin n, finitePoolBatchProb n m B * Δm B ≤
        (hit.card : ℝ) * (((n : ℝ) ^ m)⁻¹ * C) := by
    calc ∑ B : Fin m → Fin n, finitePoolBatchProb n m B * Δm B
        ≤ ∑ B : Fin m → Fin n, (if B ∈ hit then ((n : ℝ) ^ m)⁻¹ * C else 0) :=
          Finset.sum_le_sum fun B _ => hterm B
      _ = ∑ _B ∈ hit, (((n : ℝ) ^ m)⁻¹ * C) := by
          rw [Finset.sum_ite_mem, Finset.univ_inter]
      _ = (hit.card : ℝ) * (((n : ℝ) ^ m)⁻¹ * C) := by
          rw [Finset.sum_const, nsmul_eq_mul]
  have hcard := card_batches_hitting_subset_le hm S
  have hfac_nn : 0 ≤ ((n : ℝ) ^ m)⁻¹ * C := by positivity
  have hpow : (n : ℝ) ^ m = (n : ℝ) * (n : ℝ) ^ (m - 1) := by
    cases m with
    | zero => omega
    | succ m' => simp [pow_succ, mul_comm]
  calc ∑ B : Fin m → Fin n, finitePoolBatchProb n m B * Δm B
      ≤ (hit.card : ℝ) * (((n : ℝ) ^ m)⁻¹ * C) := hsum_le
    _ ≤ ((m : ℝ) * (S.card : ℝ) * (n : ℝ) ^ (m - 1)) * (((n : ℝ) ^ m)⁻¹ * C) :=
        mul_le_mul_of_nonneg_right hcard hfac_nn
    _ = ((m : ℝ) * (S.card : ℝ) / (n : ℝ)) * C := by
        rw [hpow]
        have hnm1 : (n : ℝ) ^ (m - 1) ≠ 0 := (pow_pos hn_pos _).ne'
        field_simp [hn_pos.ne', hnm1]

/-- Specialization of `noisy_exp_dilution_of_nonresonance` to a single noisy sample (`S = {u_noisy}`)
and batch size `m = 1`, directly discharging the `η * L_noisy_ball / n_samples` bound of
`StandingAssumption4_DataLaplacian.hnoisy_exp_dilution`. -/
theorem noisy_exp_dilution_singleton_batch1
    {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K)
    (hm1 : setting.opt.batchSize = 1) (θ : VanillaParams setting.model)
    (u_noisy : Fin setting.data.n_samples) (L_noisy : ℝ) (hηL : 0 ≤ setting.opt.η * L_noisy)
    (hclean : ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      (∀ i, B i ≠ u_noisy) → arch.noisyMarginStepDiff θ B ≤ 0)
    (hnoisy : ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      (∃ i, B i = u_noisy) → arch.noisyMarginStepDiff θ B ≤ setting.opt.η * L_noisy) :
    ∑ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B *
        arch.noisyMarginStepDiff θ B ≤
      setting.opt.η * L_noisy / (setting.data.n_samples : ℝ) := by
  have hn : 0 < setting.data.n_samples :=
    lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have h := noisy_exp_dilution_of_nonresonance hn setting.opt.hbatchSize
    ({u_noisy} : Finset (Fin setting.data.n_samples))
    (fun B => arch.noisyMarginStepDiff θ B) (setting.opt.η * L_noisy) hηL
    (fun B hB => hclean B fun i => by simpa using hB i)
    (fun B ⟨i, hi⟩ => hnoisy B ⟨i, by simpa using hi⟩)
  refine h.trans_eq ?_
  rw [hm1]; simp only [Nat.cast_one, Finset.card_singleton, mul_one]; ring

end
end
end Paper.CoherentFitting
