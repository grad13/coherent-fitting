module

public import Paper.Math.Core.Primitives
public import Paper.Vanilla.Activation
public import Paper.Vanilla.Model
public import Paper.Vanilla.Loss
public import Paper.Vanilla.Optimizer
public import Paper.Math.VanillaBounds.BallGradBounds
public import Paper.Math.VanillaBounds.SubsetMarginAndSlices
public import Paper.Math.VanillaBounds.CCAllocAndCommPerp
public import Paper.Math.VanillaBounds.PermEquivariance
public import Paper.Math.VanillaBounds.LipschitzBounds
public import Paper.Math.VanillaBounds.BackpropCorrectness
public import Paper.Math.VanillaBounds.DiscreteSecant

/-!
# Paper.Math.Base — Layer 0 Base Umbrella

Re-exports pure mathematical primitives (`Paper.Math.Primitives`) and canonical `ReLU`/`tanh`
multilayer network, Softmax CE, finite-step SGD, microscopic slices, and Lipschitz bounds
(`Paper.Vanilla.*`).
-/
