module

public import Paper.Ch1.AsyncTransport
public import Paper.Ch1.Parseval
public import Paper.Ch1.SpectralTruncation
public import Paper.Ch1.RationalRates
public import Paper.Ch1.TensionEoS
public import Paper.Ch1.BackpropRates
public import Paper.Ch1.RateDuality
public import Paper.Ch1.KFAC
public import Paper.Ch1.ConstructiveUpgrades
public import Paper.Ch1.AlignmentAndWarmup

/-!
# Chapter 1 — Redundancy Geometry (Umbrella Module)

Thin re-export umbrella for the single-responsibility submodules under `Paper/Ch1/`:
- `Paper.Ch1.AsyncTransport`: Shared Euclidean/Frobenius primitives & multistage/mixed-stage async SGD transport (Theorem 1.1).
- `Paper.Ch1.Parseval`: `K`-stage Parseval spectral band conservation & unbalanced exit (Theorem 1.2).
- `Paper.Ch1.SpectralTruncation`: Arbitrary-depth `Layer`/`Params` & spectral truncation bound/converse (Theorem 1.3).
- `Paper.Ch1.RationalRates`: Arbitrary-depth Kronecker rational effective-rate law (Theorem 1.4).
- `Paper.Ch1.TensionEoS`: Cancellation tension, finite-step EoS compactification, & deriving `k` (Theorems 1.5 & 1.6).
- `Paper.Ch1.BackpropRates`: Genuine arbitrary-depth backpropagation & stage-lifted SGD rates (Theorem 1.4 upgrade).
- `Paper.Ch1.RateDuality`: Stage rate duality & exact rescaled-SGD step commutativity (Corollary A.1(2)).
- `Paper.Ch1.KFAC`: Multi-stage K-FAC invariance & isotropic damping converse (Proposition 1.10).
- `Paper.Ch1.ConstructiveUpgrades`: Hypothesis-free compatible pullback gradient, Reynolds projection, & truncation upgrades.
- `Paper.Ch1.AlignmentAndWarmup`: Multi-step finite-`η` SGD cone alignment, `tanh`/`ReLU` initial drift, & two-phase warm-up-to-pinch transition (Gap ③-1).
-/
