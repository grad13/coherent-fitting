import Paper.Shared
import Paper.Ch1
import Paper.Ch2
import Paper.Ch3
import Paper.Ch4
import Paper.Ch5
import Paper.Ch5Bridge5A
import Paper.Ch5Bridge5B
import Paper.Ch5Bridge5C

/-!
# Paper — Standalone Lean 4 Formalisation of the Monograph Statements

Zero dependency on `research/lean/Statements/` or `StarLib` (depends ONLY on
Mathlib v4.35.0). Each `Paper.ChX` module contains ONLY the statements appearing
in Sections 2.1–2.4 (`Ch1`–`Ch5`) of the paper and the minimal definitions/lemmas
required to prove them (19 chapter theorems + 8 Section-2.4 closure theorems,
0 `sorry`, standard axioms only).
-/
