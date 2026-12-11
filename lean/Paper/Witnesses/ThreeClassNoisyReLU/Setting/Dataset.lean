module

public import Paper.Witnesses.ThreeClassNoisyReLU.Setting.Model
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.Setting.Dataset — 3-Cluster 256-Sample Dataset, Pools & Setting

Pure `def`/`abbrev` specifications (`0` lemmas/theorems) for the 256-sample 3-class 3-cluster
prototype dataset (`witness2Proto`, `witness2ProtoX`, `witness2ProtoY`, `witness2X`, `witness2Y`,
`witness2Data`), canonical `witness2Setting`, and clean/noisy sample pools (`witness2CleanPool`,
`witness2NoisyPool`).
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Prototype cluster assignment on `Fin 256`:
`0..127 ↦ 0` (`128` clean samples), `128..254 ↦ 1` (`127` clean samples),
`255 ↦ 2` (`1` noisy mislabeled sample). -/
def witness2Proto (u : Fin 256) : Fin 3 :=
  if u.val < 128 then 0
  else if u.val < 255 then 1
  else 2

/-- Cluster prototype 1D inputs: `0 ↦ ![1/2]`, `1 ↦ ![3/4]`, `2 ↦ ![1/2]`. -/
def witness2ProtoX (p : Fin 3) : Fin 1 → ℝ :=
  fun _ =>
    if p.val = 0 then (1 / 2 : ℝ)
    else if p.val = 1 then (3 / 4 : ℝ)
    else (1 / 2 : ℝ)

/-- Cluster prototype 3-class labels (`0 ↦ 0`, `1 ↦ 0` clean; `2 ↦ 2` noisy/mislabeled). -/
def witness2ProtoY (p : Fin 3) : Fin 3 :=
  if p.val = 2 then 2 else 0

/-- Dataset input vectors `witness2X u = witness2ProtoX (witness2Proto u)` on `Fin 256`. -/
abbrev witness2X (u : Fin 256) : Fin 1 → ℝ :=
  witness2ProtoX (witness2Proto u)

/-- Dataset labels `witness2Y u = witness2ProtoY (witness2Proto u)` on `Fin 256`. -/
abbrev witness2Y (u : Fin 256) : Fin 3 :=
  witness2ProtoY (witness2Proto u)

/-- Concrete 256-sample 3-class mixed-label dataset (`widths 0 = 1`, `widths 2 = 3`). -/
abbrev witness2Data :
    VanillaDataset (witness2Model.widths 0)
      (witness2Model.widths (Fin.last (witness2Model.depth + 1))) where
  n_samples := 256
  hn_samples := by decide
  X := witness2X
  Y := witness2Y

/-- Canonical `VanillaSetting` for the 3-class mixed-label `.relu` witness. -/
abbrev witness2Setting : VanillaSetting where
  model := witness2Model
  data := witness2Data
  opt := witness2Opt

/-- Clean evaluation sample pool `{u | witness2Proto u = 0 ∨ witness2Proto u = 1}`
(`255` class-`0` samples `0..254`). -/
abbrev witness2CleanPool : Finset (Fin witness2Data.n_samples) :=
  Finset.univ.filter fun u => witness2Proto u = 0 ∨ witness2Proto u = 1

/-- Nonempty noisy sample pool `{255}` (`1` mislabeled sample with `x = 1/2`, `Y = 2`). -/
abbrev witness2NoisyPool : Finset (Fin witness2Data.n_samples) :=
  {⟨255, by decide⟩}

end
end
end Paper.CoherentFitting
