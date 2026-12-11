# `Paper/Vanilla/` — Layer 0 Canonical Problem Definitions

Defines the exact finite-step discrete-time deep-learning setup (`VanillaSetting`) with **zero**
non-canonical assumptions and **strictly 4 files** (all trajectory/ball bounds live in
[`../Math/VanillaBounds/`](../Math/VanillaBounds/README.md)).

## Files (4)

| File | Key Declarations | Role |
|---|---|---|
| `Activation.lean` | `VanillaActivation` (`.relu`, `.tanh`), `.eval`, `.deriv`, `vanillaActivation_deriv_spec` | Canonical activation class and derivative specification |
| `Model.lean` | `VanillaLayer`, `VanillaModelConfig`, `VanillaParams`, `VanillaParamIdx`, `VanillaParamSpace`, `vanillaParamsToEuclid`, `vanillaLogits` | Arbitrary-depth sequential MLP, Euclidean embedding, and reverse-mode backprop |
| `Loss.lean` | `VanillaDataset`, `vanillaSoftmax`, `vanillaCELoss`, `vanillaCELogitGrad`, `vanillaCELoss_properties` | Finite `n_samples ≥ 2` multiclass dataset, softmax, and CE loss gradient |
| `Optimizer.lean` | `VanillaOptimizerConfig`, `VanillaSetting`, `vanillaMiniBatchCEGrad`, `vanillaEuclidMiniBatchCEGrad`, `vanillaCESGDStep`, `vanillaCESGDTraj` | Pure mini-batch CE-SGD step, `VanillaSetting`, and `sgdStep` trajectory bridge |

All 4 files lie in the `Ch5_CoherentFitting` transitive core (`Layer 0`).
