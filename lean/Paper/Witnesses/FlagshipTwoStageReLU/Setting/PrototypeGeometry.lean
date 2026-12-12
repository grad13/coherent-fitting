module

public import Paper.Derived.TwoStageClusterSpec

/-!
# Paper.Witnesses.FlagshipTwoStageReLU.Setting.PrototypeGeometry — Concrete 256-Sample Geometry

Pure data definitions (`flagshipPart`, `flagshipBasis`, `flagshipX`, `flagshipY`) for the
`n = 256`, `d = 4`, `C = 3` (`84 : 84 : 84 + 4`) balanced hierarchical witness. Contains **zero**
`lemma` or `theorem` declarations.
-/

namespace Paper.Witnesses.FlagshipTwoStageReLU

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

def flagshipPart (i : Fin 256) : Fin 4 :=
  if i.val < 84 then 0 else if i.val < 168 then 1 else if i.val < 252 then 2 else 3

def flagshipBasis (k : Fin 4) : EuclideanSpace ℝ (Fin 4) := EuclideanSpace.single k (1 : ℝ)

def flagshipX (i : Fin 256) : EuclideanSpace ℝ (Fin 4) :=
  hierarchyPrototype flagshipBasis (1 / 8 : ℝ) (1 / 128 : ℝ) (flagshipPart i)

def flagshipY (i : Fin 256) : Fin 3 := hierarchyLabel (flagshipPart i)

end
end
end Paper.Witnesses.FlagshipTwoStageReLU
