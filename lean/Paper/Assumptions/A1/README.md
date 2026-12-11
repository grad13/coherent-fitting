# Standing Assumption (A1): Step-Size Regime & Sub-EoS Regularity

Separates the minimal Sub-EoS region & additive Taylor remainder scale (`LocalSmoothness.lean`,
**7 fields**) from the step-size threshold inequalities (`StepSize.lean`, **5 fields**, extending
`LocalSmoothness`; **12 fields total**, **0 proofs**).

- `LocalSmoothness.lean`: `InSubEoSRegion`, `lam_w > 0`, `C_ov ≥ 0`, `R_taylor ≥ 0`.
- `StepSize.lean`: `0 < η < η_cat`, `η_cat * lam_w ≤ 2`, additive Taylor dominance `hhol_dom`, and
  pure `def` `D_max := setting.opt.η * arch.derivedStepGradCap`.
