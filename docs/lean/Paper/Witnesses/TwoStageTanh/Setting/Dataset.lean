module

public import Paper.Witnesses.TwoStageTanh.Setting.Model
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Setting.Dataset — 4-Cluster 1024-Sample 3-Class Dataset & Pools

Pure `def`/`abbrev` specifications (`0` lemmas/theorems) for the 1024-sample 3-class 4-cluster
prototype dataset (`tsProto`, `tsProtoX`, `tsProtoY`, `tsX`, `tsY`, `tsData`), combined
`tsSetting`, clean/noisy sample pools (`tsCleanPool`, `tsNoisyPool`), and `tsNoisySupport`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Prototype cluster assignment on `Fin 1024`:
`0..1020 ↦ 0` (`1021`), `1021 ↦ 1` (`1`), `1022 ↦ 2` (`1`), `1023 ↦ 3` (`1` mislabeled copy of `0`). -/
def tsProto (u : Fin 1024) : Fin 4 :=
  if u.val < 1021 then 0
  else if u.val = 1021 then 1
  else if u.val = 1022 then 2
  else 3

/-- Cluster prototype 2D inputs: `0 ↦ ![5/4, 1/64]`, `1 ↦ ![5/4, -1/64]`,
`2 ↦ ![-5/4, 0]`, `3 ↦ ![5/4, 1/64]`. -/
def tsProtoX (p : Fin 4) : Fin 2 → ℝ :=
  if p.val = 0 then ![(5 / 4 : ℝ), (1 / 64 : ℝ)]
  else if p.val = 1 then ![(5 / 4 : ℝ), (-1 / 64 : ℝ)]
  else if p.val = 2 then ![(-5 / 4 : ℝ), (0 : ℝ)]
  else ![(5 / 4 : ℝ), (1 / 64 : ℝ)]

/-- Cluster prototype 3-class labels (`0 ↦ 0`, `1 ↦ 1`, `2 ↦ 2`, `3 ↦ 2` mislabeled copy of `0`). -/
def tsProtoY (p : Fin 4) : Fin 3 :=
  if p.val = 0 then 0
  else if p.val = 1 then 1
  else 2

/-- Dataset input vectors `tsX u = tsProtoX (tsProto u)` on `Fin 1024`. -/
abbrev tsX (u : Fin 1024) : Fin 2 → ℝ := tsProtoX (tsProto u)

/-- Dataset labels `tsY u = tsProtoY (tsProto u)` on `Fin 1024`. -/
abbrev tsY (u : Fin 1024) : Fin 3 := tsProtoY (tsProto u)

/-- Concrete 1024-sample 3-class dataset (`widths 0 = 2`, `widths 2 = 3`). -/
abbrev tsData :
    VanillaDataset (tsModel.widths 0) (tsModel.widths (Fin.last (tsModel.depth + 1))) where
  n_samples := 1024
  hn_samples := by decide
  X := tsX
  Y := tsY

/-- Canonical `VanillaSetting` for the macro 2-stage 3-class `.tanh` witness. -/
abbrev tsSetting : VanillaSetting where
  model := tsModel
  data := tsData
  opt := tsOpt

/-- Clean class-0 majority sample pool `{u | tsProto u = 0}` (`1021` samples `0..1020`). -/
abbrev tsCleanPool : Finset (Fin tsData.n_samples) :=
  Finset.univ.filter fun u => tsProto u = 0

/-- Nonempty noisy sample pool `{1023}` (`1` mislabeled copy of prototype `0` with label `2`). -/
abbrev tsNoisyPool : Finset (Fin tsData.n_samples) := {⟨1023, by decide⟩}

/-- Noisy drift support `{u | tsProto u ≠ 0}` (`{1021, 1022, 1023}`, cardinality `3`). -/
abbrev tsNoisySupport : Finset (Fin tsData.n_samples) :=
  Finset.univ.filter fun u => tsProto u ≠ 0

end
end
end Paper.CoherentFitting
