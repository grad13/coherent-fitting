module

public import Paper.Shared
public import Paper.Ch1
public import Paper.Ch2
public import Paper.Ch3
public import Paper.Ch4
public import Paper.Ch5
public import Paper.Ch5Bridge5A
public import Paper.Ch5Bridge5B
public import Paper.Ch5Bridge5C

/-!
# Paper — Standalone Lean 4 Formalisation of the Monograph Statements

Zero dependency on `research/lean/Statements/` or `StarLib` (depends ONLY on
Mathlib v4.35.0). Each `Paper.ChX` module contains ONLY the statements appearing
in Sections 2.1–2.4 (`Ch1`–`Ch5`) of the paper and the minimal definitions/lemmas
required to prove them (19 chapter theorems + 8 Section-2.4 closure theorems,
0 `sorry`, standard axioms only).
-/
