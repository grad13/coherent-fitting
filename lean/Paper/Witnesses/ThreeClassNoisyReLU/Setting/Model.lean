module

public import Paper.Chapters.Ch5_CoherentFitting
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.Setting.Model — Three-Class Noisy ReLU Model & Optimizer Config

Pure `def`/`abbrev` specifications (`0` lemmas/theorems) for the `1 → 2 → 3` `.relu` model
(`witness2Model`) and finite-step SGD optimizer (`witness2Opt`, `η = 1 / 200`, `batchSize = 64`,
`n_samples = 256`).
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Concrete 2-layer (`depth = 1`, `1 → 2 → 3`, `.relu`) network configuration. -/
abbrev witness2Model : VanillaModelConfig where
  depth := 1
  widths := fun i : Fin 3 => if i.val = 0 then 1 else if i.val = 1 then 2 else 3
  activation := .relu
  hd_in := by decide
  hd_out := by decide

/-- Finite realistic mini-batch CE-SGD optimizer (`η = 1 / 200`, `batchSize = 64`, `n_samples = 256`)
with deterministic cyclic batch schedule. -/
abbrev witness2Opt : VanillaOptimizerConfig 256 where
  η := (1 : ℝ) / 200
  batchSize := 64
  hbatchSize := by decide
  batches := fun t m => ⟨(64 * t + m.val) % 256, Nat.mod_lt _ (by decide)⟩

end
end
end Paper.CoherentFitting
