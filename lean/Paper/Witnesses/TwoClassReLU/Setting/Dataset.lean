module

public import Paper.Witnesses.TwoClassReLU.Setting.Model
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassReLU.Setting.Dataset — 3-Cluster 256-Sample Dataset, Pools & Setting

Pure `def`/`abbrev` specifications (`0` lemmas/theorems) for the 256-sample 2-class 3-cluster
prototype dataset (`witnessProto`, `witnessProtoX`, `witnessProtoY`, `witnessX`, `witnessY`,
`witnessData`), canonical `witnessSetting`, and clean/noisy sample pools (`witnessCleanPool`,
`witnessNoisyPool`).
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
def witnessProto (u : Fin 256) : Fin 3 :=
  if u.val < 128 then 0
  else if u.val < 255 then 1
  else 2

/-- Cluster prototype 1D inputs: `0 ↦ ![1/2]`, `1 ↦ ![3/4]`, `2 ↦ ![1/2]`. -/
def witnessProtoX (p : Fin 3) : Fin 1 → ℝ :=
  fun _ =>
    if p.val = 0 then (1 / 2 : ℝ)
    else if p.val = 1 then (3 / 4 : ℝ)
    else (1 / 2 : ℝ)

/-- Cluster prototype 2-class labels (`0 ↦ 0`, `1 ↦ 0` clean; `2 ↦ 1` noisy/mislabeled). -/
def witnessProtoY (p : Fin 3) : Fin 2 :=
  if p.val = 2 then 1 else 0

/-- Dataset input vectors `witnessX u = witnessProtoX (witnessProto u)` on `Fin 256`. -/
abbrev witnessX (u : Fin 256) : Fin 1 → ℝ :=
  witnessProtoX (witnessProto u)

/-- Dataset labels `witnessY u = witnessProtoY (witnessProto u)` on `Fin 256`. -/
abbrev witnessY (u : Fin 256) : Fin 2 :=
  witnessProtoY (witnessProto u)

/-- Concrete 256-sample 2-class labeled dataset (`widths 0 = 1`, `widths 2 = 2`). -/
abbrev witnessData :
    VanillaDataset (witnessModel.widths 0) (witnessModel.widths (Fin.last (witnessModel.depth + 1))) where
  n_samples := 256
  hn_samples := by decide
  X := witnessX
  Y := witnessY

/-- Canonical `VanillaSetting` for the constructive 2-layer `.relu` witness. -/
abbrev witnessSetting : VanillaSetting where
  model := witnessModel
  data := witnessData
  opt := witnessOpt

/-- Clean evaluation sample pool `{u | witnessProto u = 0 ∨ witnessProto u = 1}`
(`255` class-`0` samples `0..254`). -/
abbrev witnessCleanPool : Finset (Fin witnessData.n_samples) :=
  Finset.univ.filter fun u => witnessProto u = 0 ∨ witnessProto u = 1

/-- Nonempty noisy sample pool `{255}` (`1` mislabeled sample with `x = 1/2`, `Y = 1`). -/
abbrev witnessNoisyPool : Finset (Fin witnessData.n_samples) :=
  {⟨255, by decide⟩}

end
end
end Paper.CoherentFitting
