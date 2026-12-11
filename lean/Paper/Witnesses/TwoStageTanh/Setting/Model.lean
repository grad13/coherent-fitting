module

public import Paper.Chapters.Ch5_CoherentFitting
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Setting.Model — 2-Stage 3-Class `.tanh` Model & Optimizer Config

Pure `def`/`abbrev` specifications (`0` lemmas/theorems) for the `2 → 4 → 3` `.tanh` model
(`tsModel`) and finite-step SGD optimizer (`tsOpt`, `η = 1 / 200`, `batchSize = 512`, `n = 1024`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Concrete 2-layer (`depth = 1`, `2 → 4 → 3`, `.tanh`) network configuration. -/
abbrev tsModel : VanillaModelConfig where
  depth := 1
  widths := fun i : Fin 3 => if i.val = 0 then 2 else if i.val = 1 then 4 else 3
  activation := .tanh
  hd_in := by decide
  hd_out := by decide

/-- Finite realistic step size `η = 1 / 200` and `batchSize = 512` on `n_samples = 1024`
with deterministic cyclic batch schedule. -/
abbrev tsOpt : VanillaOptimizerConfig 1024 where
  η := (1 : ℝ) / 200
  batchSize := 512
  hbatchSize := by decide
  batches := fun t m => ⟨(512 * t + m.val) % 1024, Nat.mod_lt _ (by decide)⟩

end
end
end Paper.CoherentFitting
