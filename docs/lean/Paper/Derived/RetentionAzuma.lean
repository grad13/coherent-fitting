module

public import Paper.Math.Ratchet.BarrierRetention
import Mathlib.Tactic

/-!
# Paper.Derived.RetentionAzuma — Thin Re-Export & Specialization Wrapper for Barrier Retention

Re-exports `Paper.Math.Ratchet.BarrierRetention` (`retentionWindowEvent`,
`am_gm_excursion_exponent`, `fixed_window_excursion_azuma_tail`, `barrier_retention_lemma`) and
provides the alias `last_crossing_retention_azuma_tail`.
-/

namespace Paper.CoherentFitting

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

section
open Classical

/-- Thin specialization wrapper for `barrier_retention_lemma` (Lemma C.5). -/
theorem last_crossing_retention_azuma_tail
    {S Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (P : Ω → ℝ) (hP_nn : ∀ u : Ω, 0 ≤ P u) (hP_sum : ∑ u : Ω, P u = 1)
    (step : ℕ → S → Ω → S) (θ₀ : S) (m : S → ℝ) (InCorridor : S → Prop)
    {T : ℕ} {γ₀ M_buf μ_ret η G_m : ℝ}
    (hM : 0 < M_buf) (hM_le_γ₀ : M_buf ≤ γ₀)
    (hμ : 0 < μ_ret) (hη : 0 < η) (hG : 0 < G_m)
    (hstep_quarter : η * G_m ≤ M_buf / 4)
    (hstep_bd : ∀ (k : ℕ) (θ : S) (u : Ω), k < T → InCorridor θ → |m (step k θ u) - m θ| ≤ η * G_m)
    (hdrift : ∀ (k : ℕ) (θ : S), k < T → InCorridor θ → m θ < M_buf →
      η * μ_ret ≤ ∑ u : Ω, P u * (m (step k θ u) - m θ)) :
    let excursionFailEvent : Finset (Fin T → Ω) :=
      Finset.univ.filter (fun ω : Fin T → Ω =>
        (∀ (t : ℕ) (ht : t ≤ T), InCorridor (prefixStochTraj step θ₀ ω t ht)) ∧
        ∃ (k : ℕ) (hk : k ≤ T), γ₀ ≤ m (prefixStochTraj step θ₀ ω k hk) ∧
          ∃ (t₂ : ℕ) (ht₂ : t₂ ≤ T), k ≤ t₂ ∧ m (prefixStochTraj step θ₀ ω t₂ ht₂) ≤ M_buf / 2)
    ∑ ω ∈ excursionFailEvent, prodProb P T ω ≤
      ((T : ℝ) ^ 2 / 2) * Real.exp (-(μ_ret * M_buf / (2 * η * G_m ^ 2))) :=
  barrier_retention_lemma P hP_nn hP_sum step θ₀ m InCorridor
    hM hM_le_γ₀ hμ hη hG hstep_quarter hstep_bd hdrift

end
end
end
end Paper.CoherentFitting
