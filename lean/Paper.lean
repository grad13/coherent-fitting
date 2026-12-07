import Paper.Shared
import Paper.Ch1
import Paper.Ch2
import Paper.Ch3
import Paper.Ch4
import Paper.Ch5
import Paper.Ch5Bridge5A
import Paper.Ch5Bridge5B
import Paper.Ch5Bridge5C
import Paper.Ch6

/-!
# Paper — Standalone Lean 4 Formalisation of the Monograph Statements

Zero dependency on `research/lean/Statements/` or `StarLib` (depends ONLY on
Mathlib v4.35.0). Each `Paper.ChX` module contains ONLY the statements appearing
in Chapter X of the paper and the minimal definitions/lemmas required to prove
them (22 exported theorems total, 0 `sorry`, standard axioms only).
-/
