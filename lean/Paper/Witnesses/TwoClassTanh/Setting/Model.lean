module

public import Paper.Chapters.Ch5_CoherentFitting
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Setting.Model — 2-Class `.tanh` Model & Optimizer Config

Pure `def`/`abbrev` specifications (`0` lemmas/theorems) for the `2 → 2 → 2` `.tanh` model
(`tanhModel`) and finite-step SGD optimizer (`tanhOpt`, `η = 1 / 200`, `batchSize = 64`, `n = 256`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Concrete 2-layer (`depth = 1`, `2 → 2 → 2`, `.tanh`) network configuration. -/
abbrev tanhModel : VanillaModelConfig where
  depth := 1
  widths := fun _ : Fin 3 => 2
  activation := .tanh
  hd_in := by decide
  hd_out := by decide

/-- Finite realistic step size `η = 1 / 200` and `batchSize = 64` on `n_samples = 256`
with deterministic cyclic batch schedule. -/
abbrev tanhOpt : VanillaOptimizerConfig 256 where
  η := (1 : ℝ) / 200
  batchSize := 64
  hbatchSize := by decide
  batches := fun t m => ⟨(64 * t + m.val) % 256, Nat.mod_lt _ (by decide)⟩

end
end
end Paper.CoherentFitting
