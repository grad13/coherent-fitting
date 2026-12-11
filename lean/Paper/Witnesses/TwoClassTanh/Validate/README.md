# `Paper/Witnesses/TwoClassTanh/Validate/` — Layer 2: Condition Validation

Validates the standing conditions on `Setting/` for `TwoClassTanh` following the strict one-way DAG [`Corridor/`](Corridor/README.md) → [`Dynamics/`](Dynamics/README.md) (zero generic lemmas; zero imports of `Main.lean` or sibling witnesses).

| Sub-Directory | Files | Responsibility |
|---|---|---|
| [`Corridor/`](Corridor/README.md) | 3 | Layer 2a — Concrete `tanhArch`, `tanhParamToFeat`, closed-form `.tanh` backprop unpacking, segment smoothness (`tanh_hseg_smooth`), and tight `sSup` corridor bounds (`SupremumBounds.lean`). |
| [`Dynamics/`](Dynamics/README.md) | 5 | Layer 2b — Box/saturation bounds, `Phase0SNR`, 25-wall linear box-cone drift (`G_cone = 1`), `tanhUDir` Poincaré signal (`β_s = 1559/1250`), 2nd-order step-curvature affine drift, and `(A1)`–`(A4)` standing record assembly (`tanhWitnessA4`). |
