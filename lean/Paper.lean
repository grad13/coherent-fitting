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
public import Paper.Ch5Bridge5D

/-!
# Paper — Standalone Lean 4 Formalisation of the Monograph Statements

Self-contained Lean 4 formalisation depending solely on Mathlib v4.35.0. Each
`Paper.ChX` module formalises the theorems and supporting multi-layer, dynamic-EoS,
and stage-splitting closures of Chapters 1–5 (`Ch1`–`Ch5` and `Ch5Bridge5A`–`Ch5Bridge5D`)
together with the minimal definitions and lemmas required to prove them (`0` `sorry`,
standard axioms `propext`, `Classical.choice`, and `Quot.sound` only).
-/
