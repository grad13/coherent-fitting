module

public import Paper.Witnesses.TwoClassTanh.Setting.Model
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Setting.Dataset — 3-Cluster 256-Sample Dataset, Pools & Setting

Pure `def`/`abbrev` specifications (`0` lemmas/theorems) for the 256-sample 2-class 3-cluster
prototype dataset (`tanhProto`, `tanhProtoX`, `tanhProtoY`, `tanhX`, `tanhY`, `tanhData`),
combined `tanhSetting`, and clean/noisy sample pools (`tanhCleanPool`, `tanhNoisyPool`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Prototype cluster assignment on `Fin 256`:
`0..127 ↦ 0` (`128`), `128..254 ↦ 1` (`127`), `255 ↦ 2` (`1` noisy sample). -/
def tanhProto (u : Fin 256) : Fin 3 :=
  if u.val < 128 then 0
  else if u.val < 255 then 1
  else 2

/-- Cluster prototype 2D inputs: `0 ↦ ![1, 1/64]`, `1 ↦ ![5/4, -1/64]`, `2 ↦ ![1, 1/64]`. -/
def tanhProtoX (p : Fin 3) : Fin 2 → ℝ :=
  if p.val = 0 then ![(1 : ℝ), (1 / 64 : ℝ)]
  else if p.val = 1 then ![(5 / 4 : ℝ), (-1 / 64 : ℝ)]
  else ![(1 : ℝ), (1 / 64 : ℝ)]

/-- Cluster prototype 2-class labels (`0 ↦ 0`, `1 ↦ 0`, `2 ↦ 1` noisy label). -/
def tanhProtoY (p : Fin 3) : Fin 2 :=
  if p.val = 2 then 1 else 0

/-- Dataset input vectors `tanhX u = tanhProtoX (tanhProto u)` on `Fin 256`. -/
abbrev tanhX (u : Fin 256) : Fin 2 → ℝ := tanhProtoX (tanhProto u)

/-- Dataset labels `tanhY u = tanhProtoY (tanhProto u)` on `Fin 256`. -/
abbrev tanhY (u : Fin 256) : Fin 2 := tanhProtoY (tanhProto u)

/-- Concrete 256-sample 2-class dataset (`widths 0 = 2`, `widths 2 = 2`). -/
abbrev tanhData :
    VanillaDataset (tanhModel.widths 0) (tanhModel.widths (Fin.last (tanhModel.depth + 1))) where
  n_samples := 256
  hn_samples := by decide
  X := tanhX
  Y := tanhY

/-- Canonical `VanillaSetting` for the macro 2-layer 2-class `.tanh` witness. -/
abbrev tanhSetting : VanillaSetting where
  model := tanhModel
  data := tanhData
  opt := tanhOpt

/-- Clean sample pool `{u | tanhProto u ∈ {0, 1}}` (`255` class-0 samples `0..254`). -/
abbrev tanhCleanPool : Finset (Fin tanhData.n_samples) :=
  Finset.univ.filter fun u => tanhProto u = 0 ∨ tanhProto u = 1

/-- Nonempty noisy sample pool `{255}` (`1` mislabeled sample, `|noisy_support| = 1`). -/
abbrev tanhNoisyPool : Finset (Fin tanhData.n_samples) := {⟨255, by decide⟩}

end
end
end Paper.CoherentFitting
