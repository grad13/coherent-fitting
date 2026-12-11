module

public import Paper.Chapters.Ch5_CoherentFitting
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.TwoLayer.BackpropIdentities — Shared 2-Layer ReLU Forward, Backprop & Batch-1 Helpers

Shared forward-activation, reverse-mode backprop, and `batchSize = 1` mini-batch gradient
reductions for 2-layer (`0 < depth`) models used by both `TwoClassReLU` and `ThreeClassNoisyReLU`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Forward Activations & Reverse-Mode Backprop Identities -/

lemma twoLayer_activations_0 (cfg : VanillaModelConfig)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) (c : Fin (cfg.widths 0)) :
    vanillaActivations cfg θ x 0 c = x c := by
  simp only [vanillaActivations, Fin.induction_zero]

lemma twoLayer_activations_1 (cfg : VanillaModelConfig) (hpos : 0 < cfg.depth)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (j : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ)) :
    vanillaActivations cfg θ x (0 : Fin (cfg.depth + 1)).succ j =
      cfg.activation.eval (((θ 0).W j ⬝ᵥ x) + (θ 0).b j) := by
  have h :
      vanillaActivations cfg θ x (0 : Fin (cfg.depth + 1)).succ j =
        let aff := ((θ 0).W j ⬝ᵥ vanillaActivations cfg θ x 0) + (θ 0).b j
        if (0 : Fin (cfg.depth + 1)).val < cfg.depth then cfg.activation.eval aff else aff := by
    unfold vanillaActivations
    rw [Fin.induction_succ]
    split_ifs <;> rfl
  have hlt : (0 : Fin (cfg.depth + 1)).val < cfg.depth := by simpa using hpos
  simp only [hlt, ↓reduceIte] at h
  rw [h]
  rfl

lemma twoLayer_activations_2 (cfg : VanillaModelConfig)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (c : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) :
    vanillaLogits cfg θ x c =
      ((θ (Fin.last cfg.depth)).W c ⬝ᵥ
        vanillaActivations cfg θ x (Fin.last cfg.depth).castSucc) +
      (θ (Fin.last cfg.depth)).b c := by
  have h :
      vanillaActivations cfg θ x (Fin.last cfg.depth).succ c =
        let aff :=
          ((θ (Fin.last cfg.depth)).W c ⬝ᵥ
            vanillaActivations cfg θ x (Fin.last cfg.depth).castSucc) +
          (θ (Fin.last cfg.depth)).b c
        if (Fin.last cfg.depth).val < cfg.depth then cfg.activation.eval aff else aff := by
    unfold vanillaActivations
    rw [Fin.induction_succ]
    split_ifs <;> rfl
  have hnot : ¬ ((Fin.last cfg.depth).val < cfg.depth) := by simp
  simp only [hnot, ↓reduceIte] at h
  exact h

lemma twoLayer_backprop_1 (cfg : VanillaModelConfig)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (c : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) :
    vanillaBackpropSensitivities cfg θ x δ_out (Fin.last cfg.depth) c = δ_out c := by
  unfold vanillaBackpropSensitivities
  rw [Fin.reverseInduction_last]

lemma twoLayer_backprop_0 (cfg : VanillaModelConfig) (hpos : 0 < cfg.depth)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (j : Fin (cfg.widths (Fin.castSucc (⟨0, hpos⟩ : Fin cfg.depth)).succ)) :
    vanillaBackpropSensitivities cfg θ x δ_out
        (Fin.castSucc (⟨0, hpos⟩ : Fin cfg.depth)) j =
      cfg.activation.deriv
          (vanillaPreactivations cfg θ x (Fin.castSucc (⟨0, hpos⟩ : Fin cfg.depth)) j) *
        (((θ (⟨0, hpos⟩ : Fin cfg.depth).succ).Wᵀ *ᵥ
          vanillaBackpropSensitivities cfg θ x δ_out (⟨0, hpos⟩ : Fin cfg.depth).succ) j) := by
  unfold vanillaBackpropSensitivities
  rw [Fin.reverseInduction_castSucc]

/-! ## Batch-Size-1 Mini-Batch Gradient Reductions -/

private lemma batch1_mb_W (setting : VanillaSetting) (hb : setting.opt.batchSize = 1)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (i : Fin (setting.model.depth + 1))
    (r : Fin (setting.model.widths i.succ))
    (c : Fin (setting.model.widths i.castSucc)) :
    (vanillaMiniBatchCEGrad setting B θ i).W r c =
      (vanillaSampleCEGrad setting (B ⟨0, by omega⟩) θ i).W r c := by
  dsimp [vanillaMiniBatchCEGrad]
  rw [← Equiv.sum_comp (finCongr hb).symm, Fin.sum_univ_one]
  simp [hb]
  congr 2

private lemma batch1_mb_b (setting : VanillaSetting) (hb : setting.opt.batchSize = 1)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (i : Fin (setting.model.depth + 1))
    (r : Fin (setting.model.widths i.succ)) :
    (vanillaMiniBatchCEGrad setting B θ i).b r =
      (vanillaSampleCEGrad setting (B ⟨0, by omega⟩) θ i).b r := by
  dsimp [vanillaMiniBatchCEGrad]
  rw [← Equiv.sum_comp (finCongr hb).symm, Fin.sum_univ_one]
  simp [hb]
  congr 2

lemma batch1_mb_0W (setting : VanillaSetting) (hb : setting.opt.batchSize = 1)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (j : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).succ))
    (c : Fin (setting.model.widths 0)) :
    (vanillaMiniBatchCEGrad setting B θ 0).W j c =
      (vanillaSampleCEGrad setting (B ⟨0, by omega⟩) θ 0).W j c :=
  batch1_mb_W setting hb B θ 0 j c

lemma batch1_mb_0b (setting : VanillaSetting) (hb : setting.opt.batchSize = 1)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (j : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).succ)) :
    (vanillaMiniBatchCEGrad setting B θ 0).b j =
      (vanillaSampleCEGrad setting (B ⟨0, by omega⟩) θ 0).b j :=
  batch1_mb_b setting hb B θ 0 j

lemma batch1_mb_1W (setting : VanillaSetting) (hb : setting.opt.batchSize = 1)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (c : Fin (setting.model.widths (Fin.last setting.model.depth).succ))
    (j : Fin (setting.model.widths (Fin.last setting.model.depth).castSucc)) :
    (vanillaMiniBatchCEGrad setting B θ (Fin.last setting.model.depth)).W c j =
      (vanillaSampleCEGrad setting (B ⟨0, by omega⟩) θ
        (Fin.last setting.model.depth)).W c j :=
  batch1_mb_W setting hb B θ (Fin.last setting.model.depth) c j

lemma batch1_mb_1b (setting : VanillaSetting) (hb : setting.opt.batchSize = 1)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (c : Fin (setting.model.widths (Fin.last setting.model.depth).succ)) :
    (vanillaMiniBatchCEGrad setting B θ (Fin.last setting.model.depth)).b c =
      (vanillaSampleCEGrad setting (B ⟨0, by omega⟩) θ
        (Fin.last setting.model.depth)).b c :=
  batch1_mb_b setting hb B θ (Fin.last setting.model.depth) c

lemma batch1_euclid_mb_0W (setting : VanillaSetting) (hb : setting.opt.batchSize = 1)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (j : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).succ))
    (c : Fin (setting.model.widths 0)) :
    vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, c)⟩ =
      (vanillaSampleCEGrad setting (B ⟨0, by omega⟩) θ 0).W j c := by
  have hθ : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  change (vanillaMiniBatchCEGrad setting B
    (euclidToVanillaParams (vanillaParamsToEuclid θ)) 0).W j c = _
  rw [hθ]
  exact batch1_mb_0W setting hb B θ j c

lemma batch1_euclid_mb_0b (setting : VanillaSetting) (hb : setting.opt.batchSize = 1)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (j : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).succ)) :
    vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) ⟨0, Sum.inr j⟩ =
      (vanillaSampleCEGrad setting (B ⟨0, by omega⟩) θ 0).b j := by
  have hθ : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  change (vanillaMiniBatchCEGrad setting B
    (euclidToVanillaParams (vanillaParamsToEuclid θ)) 0).b j = _
  rw [hθ]
  exact batch1_mb_0b setting hb B θ j

lemma batch1_euclid_mb_1W (setting : VanillaSetting) (hb : setting.opt.batchSize = 1)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (c : Fin (setting.model.widths (Fin.last setting.model.depth).succ))
    (j : Fin (setting.model.widths (Fin.last setting.model.depth).castSucc)) :
    vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)
        ⟨Fin.last setting.model.depth, Sum.inl (c, j)⟩ =
      (vanillaSampleCEGrad setting (B ⟨0, by omega⟩) θ
        (Fin.last setting.model.depth)).W c j := by
  have hθ : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  change (vanillaMiniBatchCEGrad setting B
    (euclidToVanillaParams (vanillaParamsToEuclid θ)) (Fin.last setting.model.depth)).W c j = _
  rw [hθ]
  exact batch1_mb_1W setting hb B θ c j

lemma batch1_euclid_mb_1b (setting : VanillaSetting) (hb : setting.opt.batchSize = 1)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (c : Fin (setting.model.widths (Fin.last setting.model.depth).succ)) :
    vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)
        ⟨Fin.last setting.model.depth, Sum.inr c⟩ =
      (vanillaSampleCEGrad setting (B ⟨0, by omega⟩) θ
        (Fin.last setting.model.depth)).b c := by
  have hθ : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  change (vanillaMiniBatchCEGrad setting B
    (euclidToVanillaParams (vanillaParamsToEuclid θ)) (Fin.last setting.model.depth)).b c = _
  rw [hθ]
  exact batch1_mb_1b setting hb B θ c

end
end
end Paper.CoherentFitting
