# Standing Assumption (A1): Step-Size Regime & Sub-EoS Regularity

This directory separates the minimal Sub-EoS region & additive Taylor remainder scale
(`LocalSmoothness.lean`, **7 fields**) from the step-size threshold inequalities
(`StepSize.lean`, **5 fields**, which `extends LocalSmoothness`; **12 fields total**).

## Structure (12 Fields Total, 0 Proofs)

| File | Field | Mathematical Meaning |
|---|---|---|
| `LocalSmoothness.lean` (7) | `InSubEoSRegion` | Local Sub-EoS operational region (kink-avoidance domain for `.relu`, or `StageCorridor` for `.tanh`) |
| `LocalSmoothness.lean` | `lam_w`, `hlam_w_pos` | Positive stage-local curvature scale $\lambda_{w,s} > 0$ |
| `LocalSmoothness.lean` | `C_ov`, `hC_ov_nn` | Non-negative Sub-EoS overshoot ceiling $C_{\mathrm{ov}} \ge 0$ |
| `LocalSmoothness.lean` | `R_taylor`, `hR_taylor_nn` | Non-negative additive 2-step commutator Taylor remainder cap $\mathcal{R}_{\mathrm{taylor},s} \ge 0$ |
| `StepSize.lean` (5) | `η_cat`, `hη_pos`, `hη_lt_cat` | Non-catapult step size $0 < \eta < \eta_{\mathrm{cat}}$ |
| `StepSize.lean` | `hcat_subEoS` | Sub-EoS curvature cap $\eta_{\mathrm{cat}} \lambda_{w,s} \le 2$ |
| `StepSize.lean` | `hhol_dom` | Additive Taylor dominance $(2 k \mathcal{R}_{\mathrm{taylor},s} / \sqrt{E_{\min,s}})^2 < 1 - 1/k$ |

- **Pure `def`**: `A1.D_max := setting.opt.η * arch.derivedStepGradCap` (1-step displacement ceiling
  on `InParamBall`).

## What Was Removed to Layer 0 / Layer 2

- `D_max`, `hsubEoS_disp`: derived from `arch.derivedStepGradCap`.
- `L_seg`, `hL_seg_nn`, `hsubEoS_seg_lip`, `hcat_L_seg`: derived in Layer 2 `ModelRegularity.lean`.
- `hsubEoS_taylor` and `hsubEoS_dyn_eos`: completely eliminated from Layer 1; the 2-step
  commutator Taylor expansion and dichotomous holonomy pinch are proved unconditionally in Layer 2
  `Paper/Derived/CommutatorTaylor.lean`.
