module

public import Paper.Math.Core.Base
public import Paper.Assumptions
public import Paper.Derived.PointLocal
public import Paper.Derived.Trajectory
public import Paper.Chapters.Ch1_KroneckerAndAlignment
public import Paper.Chapters.Ch2_SingularValley
public import Paper.Chapters.Ch3_HolonomyCommutator
public import Paper.Chapters.Ch4_DataPoincare
public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Chapters.Ch5.ActiveCorridor
public import Paper.Witnesses.Common.Algebra.EuclideanNorms
public import Paper.Witnesses.TwoClassReLU.Main
public import Paper.Witnesses.ThreeClassNoisyReLU.Main
public import Paper.Witnesses.TwoClassTanh.Main
public import Paper.Witnesses.TwoStageTanh.Main

-- Standalone Chapter-Section Theorems (outside the Ch5 master theorem dependency cone)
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

/-!
# Paper — Standalone Lean 4 Formalization of *Why Does Deep Learning Generalize? Coherent Fitting*

Strict 5-layer one-way architecture (`0` `sorry`, `0` `admit`, standard foundational axioms only):
- **Layer 0 (`Paper/Math/**`, `Paper/Vanilla/**`)**: Assumption-free mathematical foundations and
  canonical `ReLU`/`tanh` multilayer network + Softmax CE + finite-step SGD definitions.
- **Layer 1 (`Paper/Assumptions.lean`)**: Single centralized source of assumptions across all
  chapters (four standing assumptions `A1`–`A4`, zero proofs).
- **Layer 2 (`Paper/Derived/**`)**: Chapter-spanning derived lemmas.
- **Layer 3 (`Paper/Chapters/Ch1..Ch5`)**: Chapter theorems (`Ch1`–`Ch5`) and flagship master
  theorem `vanilla_coherent_fitting_strict_four_assumptions`.
- **Layer 4 (`Paper/Witnesses/**`)**: Constructive 2-layer `ReLU` and `tanh` non-vacuity witnesses (`TwoClassReLU`, `ThreeClassNoisyReLU`, `TwoClassTanh`, `TwoStageTanh`).
-/
