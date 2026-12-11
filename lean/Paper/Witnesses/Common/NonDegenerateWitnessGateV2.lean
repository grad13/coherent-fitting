module

public import Paper.Math.Core.Primitives

/-!
# Paper.Witnesses.Common.NonDegenerateWitnessGateV2 — Type-Level Non-Degenerate Witness Gate

Type-level gate enforced on every constructive witness in `Paper/Witnesses/` to exclude
degenerate class imbalance, near-target initial margins, oversized mini-batches,
measure-zero initializations, and noise-free vacuity. Pure definitions only (zero proofs).
-/

namespace Paper.Witnesses.Common

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Type-level non-degeneracy gate (`NonDegenerateWitnessGate_v2`) for constructive witnesses
across `S` stages and `C` classes on a finite pool of size `n` with mini-batch size `m_b`. -/
structure NonDegenerateWitnessGate_v2
    (S C n m_b : ℕ)
    (initMargin : Fin S → ℝ)
    (p_min ρ γ₀ box_halfwidth : ℝ) : Prop where
  /-- Non-trivial number of classes (`C ≥ 2`). -/
  hC_ge_two : 2 ≤ C
  /-- Initial classification margin near zero (`|m_s(θ₀)| ≤ 1/10`) for every stage `s`. -/
  hInitMarginSmall : ∀ s : Fin S, |initMargin s| ≤ (1 / 10 : ℝ)
  /-- Minimum clean class fraction (`p_min ≥ 1 / (2 * C)`). -/
  hClassBalance : (1 : ℝ) / (2 * (C : ℝ)) ≤ p_min
  /-- Sub-quarter mini-batch size (`1 ≤ m_b ≤ n / 4`). -/
  hMiniBatch : 1 ≤ m_b ∧ m_b ≤ n / 4
  /-- Positive-measure initial parameter box (`0 < box_halfwidth`). -/
  hPositiveMeasureBox : 0 < box_halfwidth
  /-- Non-trivial margin-growth gap (`γ₀ - m_s(θ₀) ≥ 7/8`) for every stage `s`. -/
  hMarginGap : ∀ s : Fin S, (7 / 8 : ℝ) ≤ γ₀ - initMargin s
  /-- Non-empty noisy / mislabeled subset (`0 < ρ`). -/
  hNonemptyNoisy : 0 < ρ

end
end
end Paper.Witnesses.Common
