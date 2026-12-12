module

-- Layer 0: Assumption-free canonical Vanilla definitions & Mathematical foundations
public import Paper.Vanilla.Activation
public import Paper.Vanilla.Model
public import Paper.Vanilla.Loss
public import Paper.Vanilla.Optimizer
public import Paper.Math.Core.Base

-- Standalone Layer-0 Mathematical Foundations
public import Paper.Math.Kronecker.Parseval
public import Paper.Math.Kronecker.SpectralTruncation
public import Paper.Math.Kronecker.RationalRates
public import Paper.Math.Kronecker.TensionEoS
public import Paper.Math.Kronecker.BackpropRates
public import Paper.Math.Kronecker.RateDuality
public import Paper.Math.Kronecker.KFAC
public import Paper.Math.Kronecker.ConstructiveUpgrades
public import Paper.Math.Spectral.SchurSingularValley
public import Paper.Math.Spectral.SpectralMoorePenrose
public import Paper.Math.Commutator.HelmholtzHodge
public import Paper.Math.Commutator.NonPotentialLoopWork
public import Paper.Math.Commutator.CalculusWitnesses
public import Paper.Math.Commutator.CommutativityDichotomy
public import Paper.Math.Commutator.WeightDecayAndC11
public import Paper.Math.Poincare.WittenAndKron
public import Paper.Math.Poincare.PositiveDefiniteKron
public import Paper.Math.Poincare.ContinuumBoxPoincare
public import Paper.Math.DynamicEoS.PigeonholeAndRadialBootstrap
public import Paper.Math.DynamicEoS.CubicHermiteClosure
public import Paper.Math.DynamicEoS.TubeTensionAndDAG
public import Paper.Math.Bootstrap.AnisotropicBihari
public import Paper.Math.Bootstrap.SignalAndVariance
public import Paper.Math.Bootstrap.TimeIntegratedAndGridNet
public import Paper.Math.Bootstrap.ConcreteReLUAndBernstein
public import Paper.Math.Bootstrap.MultilayerSlabPullback
public import Paper.Math.Ratchet.VarianceMinibatchMGF

-- Layer 1: Clean Four General Standing Assumptions (A1–A4 on general VanillaSetting)
public import Paper.Assumptions

-- Layer 2: Derived theory modules (Part I & Part II bridges + 2-Stage Cluster Spec)
public import Paper.Derived.ModelRegularity
public import Paper.Derived.BackpropLipschitz
public import Paper.Derived.JacobianOrthogonal
public import Paper.Derived.EquivariantTube
public import Paper.Derived.CorridorSupBounds
public import Paper.Derived.CommutatorTaylor
public import Paper.Derived.PointLocalSlices
public import Paper.Derived.PointLocal
public import Paper.Derived.TwoStageClusterSpec
public import Paper.Derived.ConservationBreaking
public import Paper.Derived.FrameSensitivityBridge
public import Paper.Derived.QuotientValleyDichotomy
public import Paper.Derived.OriginSoftmaxExpansion
public import Paper.Derived.PoolMeanExpectation
public import Paper.Derived.NoisyDilution
public import Paper.Derived.RetentionAzuma
public import Paper.Derived.CorridorAzuma
public import Paper.Derived.MinibatchCorridorAzuma
public import Paper.Derived.StageDriftDerivation
public import Paper.Derived.TubeGeneralization
public import Paper.Derived.InterlockingLimitCollapse
public import Paper.Derived.RelativeDepthOperator
public import Paper.Derived.DinhLayerwiseConjugacy
public import Paper.Derived.TanhDinhConjugacy
public import Paper.Derived.TanhNonlinearityWindow
public import Paper.Derived.MultilayerTrunkRelay
public import Paper.Derived.MultilayerStageSharpening
public import Paper.Derived.StageTubeMemorizationBarrier
public import Paper.Derived.MemorizationTrichotomy
public import Paper.Derived.AnisotropicTestTransfer

-- Layer 3: Chapter Theorems (Ch1–Ch5)
public import Paper.Chapters.Ch1_KroneckerAndAlignment
public import Paper.Chapters.Ch2_SingularValley
public import Paper.Chapters.Ch3_HolonomyCommutator
public import Paper.Chapters.Ch4_DataPoincare
public import Paper.Chapters.Ch5_CoherentFittingV2
public import Paper.Chapters.Ch5_CoherentFitting

-- Layer 4: Shared Witness Builders & Non-degenerate Witnesses
public import Paper.Witnesses.Common.Algebra.ClusterPoolSums
public import Paper.Witnesses.Common.TwoLayer.CompleteGraphPoincare
public import Paper.Witnesses.Common.TwoLayer.ValleyGraphPoincare
public import Paper.Witnesses.Common.NonDegenerateWitnessGateV2
public import Paper.Witnesses.SharedStageReLU.Model.SharedStageModel
public import Paper.Witnesses.SharedStageReLU.Model.SharedStageEnvelope
public import Paper.Witnesses.SharedStageReLU.Model.SharedStageCoordinates
public import Paper.Witnesses.SharedStageReLU.Verifier.SharedStageVerifier
public import Paper.Witnesses.SharedStageReLU.Verifier.SharedStageReadout
public import Paper.Witnesses.SharedStageReLU.Verifier.SharedStageSampleDrift
public import Paper.Witnesses.SharedStageReLU.Verifier.SharedStageRatchet
public import Paper.Witnesses.SharedStageReLU.Validate.BoxLogitBounds
public import Paper.Witnesses.SharedStageReLU.Validate.BoxSignalBounds
public import Paper.Witnesses.SharedStageReLU.Validate.StandingInstantiation
public import Paper.Witnesses.SharedStageReLU.WitnessA
public import Paper.Witnesses.SharedStageReLU.WitnessB
public import Paper.Witnesses.FlagshipTwoStageReLU.Setting.PrototypeGeometry
public import Paper.Witnesses.FlagshipTwoStageReLU.Validate.ValleyDirichletSeparation
public import Paper.Witnesses.FlagshipTwoStageReLU.Main
public import Paper.Witnesses.TanhInterpolationFiber.Main

/-!
# Paper — Standalone Lean 4 Formalization of *Why Does Deep Learning Generalize? Coherent Fitting*

Strict 5-layer one-way architecture (`0` `sorry`, `0` `admit`, standard foundational axioms only):
- **Layer 0 (`Paper/Math/**`, `Paper/Vanilla/**`)**: Assumption-free mathematical foundations and
  canonical `ReLU`/`tanh` multilayer network + Softmax CE + finite-step SGD definitions.
- **Layer 1 (`Paper/Assumptions.lean`)**: Centralized general Standing Assumptions `A1`–`A4` on
  `VanillaSetting` (zero proofs, zero trajectory/corridor/Grönwall stuffing, zero 2-layer toy specs).
- **Layer 2 (`Paper/Derived/**`)**: Part I & Part II derived theorems, point-local slice/holonomy
  bridges, and the 2-stage cluster-valley trajectory specification (`TwoStageClusterSpec`).
- **Layer 3 (`Paper/Chapters/**`)**: Chapter theorems (`Ch1`–`Ch4` + `Ch5_CoherentFittingV2`).
- **Layer 4 (`Paper/Witnesses/**`)**: Complete-graph Poincaré witness builders and non-degenerate
  constructive witnesses (`SharedStageReLU`, `FlagshipTwoStageReLU`, `TanhInterpolationFiber`).
-/
