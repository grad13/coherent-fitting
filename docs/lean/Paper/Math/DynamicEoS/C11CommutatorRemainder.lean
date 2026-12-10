module

public import Paper.Math.DynamicEoS.SubspaceTubeProjection
import Mathlib.Tactic

/-!
# Chapter 5 — `C^{1,1}` Commutator Remainder & `tanh`/`ReLU` Saturation Counterexample
-/

namespace Paper.Math.DynamicEoS

open Paper.Vanilla
open Paper.Ch1 (IsCCAlloc cancellationTension)
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 2: Exact `C^{1,1}` Commutator Taylor Remainder, `tanh`/`ReLU` Saturation, and Non-Circular Sub-EoS Holonomy (Theorem G2-B) -/

/-- General integration-free Hilbert `C^{1,1}` directional line-segment Taylor remainder:
if `g : E → E` has Fréchet derivative `H` along `[θ, θ - v]` and `‖H x - H θ‖ ≤ L₃ * ‖x - θ‖`,
then `‖g (θ - v) - (g θ - H θ v)‖ ≤ (1 / 2) * L₃ * ‖v‖ ^ 2`. -/
lemma c11_directional_step_remainder
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (g : E → E) (H : E → (E →L[ℝ] E)) (θ v : E) {L₃ : ℝ}
    (hL₃ : 0 ≤ L₃)
    (hg : ∀ s ∈ Set.Icc (0 : ℝ) 1, HasFDerivAt g (H (θ - s • v)) (θ - s • v))
    (hLip : ∀ x : E, ‖H x - H θ‖ ≤ L₃ * ‖x - θ‖) :
    ‖g (θ - v) - (g θ - H θ v)‖ ≤ (1 / 2) * L₃ * ‖v‖ ^ 2 := by
  let E_err : E := g (θ - v) - (g θ - H θ v)
  change ‖E_err‖ ≤ (1 / 2) * L₃ * ‖v‖ ^ 2
  by_cases hE0 : ‖E_err‖ = 0
  · rw [hE0]; positivity
  · have hE_pos : 0 < ‖E_err‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm hE0)
    let u : E := (‖E_err‖⁻¹) • E_err
    have hu_norm : ‖u‖ = 1 := by
      dsimp [u]
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hE_pos), inv_mul_cancel₀ hE0]
    have hu_inner : inner ℝ u E_err = ‖E_err‖ := by
      dsimp [u]
      rw [real_inner_smul_left, real_inner_self_eq_norm_sq, sq, ← mul_assoc,
        inv_mul_cancel₀ hE0, one_mul]
    let γ : ℝ → E := fun s => θ - s • v
    let ψ : ℝ → E := fun s => g (γ s) - (g θ - s • H θ v)
    let φ : ℝ → ℝ := fun s => (1 / 2) * s ^ 2 * L₃ * ‖v‖ ^ 2 - inner ℝ u (ψ s)
    let φ' : ℝ → ℝ := fun s => s * L₃ * ‖v‖ ^ 2 + inner ℝ u ((H (γ s) - H θ) v)
    have hφ_deriv : ∀ s ∈ Set.Icc (0 : ℝ) 1, HasDerivAt φ (φ' s) s := by
      intro s hs
      have hγ : HasDerivAt γ (-v) s := by
        dsimp [γ]
        simpa using ((hasDerivAt_id s).smul_const v).const_sub θ
      have hgγ : HasDerivAt (fun t => g (γ t)) (H (γ s) (-v)) s :=
        (hg s hs).comp_hasDerivAt s hγ
      have hlin : HasDerivAt (fun t : ℝ => g θ - t • H θ v) (-(H θ v)) s := by
        simpa using ((hasDerivAt_id s).smul_const (H θ v)).const_sub (g θ)
      have hψ : HasDerivAt ψ (-((H (γ s) - H θ) v)) s := by
        refine (hgγ.sub hlin).congr_deriv ?_
        rw [map_neg, sub_apply]
        abel
      have hinn :
          HasDerivAt (fun t => inner ℝ u (ψ t)) (-inner ℝ u ((H (γ s) - H θ) v)) s := by
        refine (HasDerivAt.inner ℝ (hasDerivAt_const s u) hψ).congr_deriv ?_
        rw [inner_zero_left, add_zero, inner_neg_right]
      have hquad :
          HasDerivAt (fun t : ℝ => (1 / 2) * t ^ 2 * L₃ * ‖v‖ ^ 2)
            (s * L₃ * ‖v‖ ^ 2) s := by
        have hpow : HasDerivAt (fun t : ℝ => t ^ 2) (2 * s ^ (2 - 1)) s := hasDerivAt_pow 2 s
        exact (((hpow.const_mul ((1 : ℝ) / 2)).mul_const L₃).mul_const (‖v‖ ^ 2)).congr_deriv
          (by ring)
      exact (hquad.sub hinn).congr_deriv (by dsimp [φ']; ring)
    have hφ'_nn : ∀ s ∈ Set.Icc (0 : ℝ) 1, 0 ≤ φ' s := by
      intro s hs
      have hdist : ‖γ s - θ‖ = s * ‖v‖ := by
        have hsub : γ s - θ = -(s • v) := by dsimp [γ]; abel
        rw [hsub, norm_neg, norm_smul, Real.norm_eq_abs, abs_of_nonneg hs.1]
      have hop : ‖(H (γ s) - H θ) v‖ ≤ s * L₃ * ‖v‖ ^ 2 := by
        calc ‖(H (γ s) - H θ) v‖
            ≤ ‖H (γ s) - H θ‖ * ‖v‖ := ContinuousLinearMap.le_opNorm _ _
          _ ≤ (L₃ * ‖γ s - θ‖) * ‖v‖ :=
              mul_le_mul_of_nonneg_right (hLip (γ s)) (norm_nonneg _)
          _ = s * L₃ * ‖v‖ ^ 2 := by rw [hdist]; ring
      have hcs : |inner ℝ u ((H (γ s) - H θ) v)| ≤ s * L₃ * ‖v‖ ^ 2 := by
        calc |inner ℝ u ((H (γ s) - H θ) v)|
            ≤ ‖u‖ * ‖(H (γ s) - H θ) v‖ := abs_real_inner_le_norm _ _
          _ = ‖(H (γ s) - H θ) v‖ := by rw [hu_norm, one_mul]
          _ ≤ s * L₃ * ‖v‖ ^ 2 := hop
      have hneg := neg_abs_le (inner ℝ u ((H (γ s) - H θ) v))
      dsimp [φ']
      linarith
    have hdiff_all : DifferentiableOn ℝ φ (Set.Icc (0 : ℝ) 1) :=
      fun s hs => (hφ_deriv s hs).differentiableAt.differentiableWithinAt
    have hmono :=
      monotoneOn_of_deriv_nonneg (convex_Icc (0 : ℝ) 1) hdiff_all.continuousOn
        (hdiff_all.mono interior_subset)
        (fun s hs => by
          rw [(hφ_deriv s (interior_subset hs)).deriv]
          exact hφ'_nn s (interior_subset hs))
    have h01 : φ 0 ≤ φ 1 := hmono (by norm_num) (by norm_num) (by norm_num)
    have hφ0 : φ 0 = 0 := by simp [φ, ψ, γ]
    have hφ1 : φ 1 = (1 / 2) * L₃ * ‖v‖ ^ 2 - ‖E_err‖ := by
      have hψ1 : ψ 1 = E_err := by simp [ψ, γ, E_err]
      dsimp [φ]; rw [hψ1, hu_inner]; ring
    linarith

/-- **Exact `C^{1,1}` SGD Commutator Decomposition & Explicit `O(η^3)` Remainder
(`exact_c11_sgdComm_decomposition_and_remainder`)**:
Proves `[T₁, T₂](θ) = η^2 • (H₂ θ (g₁ θ) - H₁ θ (g₂ θ)) + R_comm` with explicit remainder bound
`‖R_comm‖ ≤ (1 / 2) * η ^ 3 * L₃ * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2)` and normal-projected remainder bound
`‖orthComplProj U_s R_comm‖ ≤ (1 / 2) * η ^ 3 * L₃ * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2)`. -/
theorem exact_c11_sgdComm_decomposition_and_remainder
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U_s : Submodule ℝ E) [U_s.HasOrthogonalProjection]
    (g₁ g₂ : E → E) (H₁ H₂ : E → (E →L[ℝ] E)) (θ : E)
    {η L₃ : ℝ} (hη : 0 ≤ η) (hL₃ : 0 ≤ L₃)
    (hg₁ : ∀ s ∈ Set.Icc (0 : ℝ) 1,
      HasFDerivAt g₁ (H₁ (θ - s • (η • g₂ θ))) (θ - s • (η • g₂ θ)))
    (hg₂ : ∀ s ∈ Set.Icc (0 : ℝ) 1,
      HasFDerivAt g₂ (H₂ (θ - s • (η • g₁ θ))) (θ - s • (η • g₁ θ)))
    (hLip₁ : ∀ x : E, ‖H₁ x - H₁ θ‖ ≤ L₃ * ‖x - θ‖)
    (hLip₂ : ∀ x : E, ‖H₂ x - H₂ θ‖ ≤ L₃ * ‖x - θ‖) :
    let linComm : E := (η ^ 2) • (H₂ θ (g₁ θ) - H₁ θ (g₂ θ))
    let R_comm : E := sgdComm g₁ g₂ η θ - linComm
    sgdComm g₁ g₂ η θ = linComm + R_comm ∧
    ‖R_comm‖ ≤ (1 / 2) * η ^ 3 * L₃ * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2) ∧
    ‖orthComplProj U_s R_comm‖ ≤ (1 / 2) * η ^ 3 * L₃ * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2) := by
  intro linComm R_comm
  let r₁ : E := g₁ (θ - η • g₂ θ) - (g₁ θ - H₁ θ (η • g₂ θ))
  let r₂ : E := g₂ (θ - η • g₁ θ) - (g₂ θ - H₂ θ (η • g₁ θ))
  have hr₁ : ‖r₁‖ ≤ (1 / 2) * L₃ * ‖η • g₂ θ‖ ^ 2 :=
    c11_directional_step_remainder g₁ H₁ θ (η • g₂ θ) hL₃ hg₁ hLip₁
  have hr₂ : ‖r₂‖ ≤ (1 / 2) * L₃ * ‖η • g₁ θ‖ ^ 2 :=
    c11_directional_step_remainder g₂ H₂ θ (η • g₁ θ) hL₃ hg₂ hLip₂
  have hR_eq : R_comm = η • r₁ - η • r₂ := by
    simp only [R_comm, linComm, r₁, r₂, sgdComm_eq_eta_sub_diff, map_smul, sq, mul_smul, smul_sub]
    abel
  have hR_norm : ‖R_comm‖ ≤ (1 / 2) * η ^ 3 * L₃ * (‖g₁ θ‖ ^ 2 + ‖g₂ θ‖ ^ 2) := by
    rw [hR_eq]
    have htri := norm_sub_le (η • r₁) (η • r₂)
    rw [norm_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg hη] at htri
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη, mul_pow] at hr₁ hr₂
    have hm₁ := mul_le_mul_of_nonneg_left hr₁ hη
    have hm₂ := mul_le_mul_of_nonneg_left hr₂ hη
    linarith
  exact ⟨by dsimp [R_comm]; abel, hR_norm,
    ((orthComplProj_properties U_s).2.2 R_comm).trans hR_norm⟩

/-- Exact SOS bound for the normal projection of elementwise-squared CC allocations
(`tanh` residual Hessian coordinate `a^{\odot 2}`):
for `1 ≤ k` and `IsCCAlloc a`,
`Real.sqrt (∑ j : Fin k, (a j ^ 2 - (1 / k) * ∑ i : Fin k, a i ^ 2) ^ 2) ≤
  (2 + Real.sqrt (k : ℝ) / 2) * cancellationTension a *
    Real.sqrt (cancellationTension a - 1 / (k : ℝ))`. -/
lemma ccAlloc_sq_normal_norm_le
    {k : ℕ} (hk : 1 ≤ k) {a : Fin k → ℝ} (ha : IsCCAlloc a) :
    let μ2 : ℝ := (1 / (k : ℝ)) * ∑ i : Fin k, (a i) ^ 2
    ∑ j : Fin k, ((a j) ^ 2 - μ2) ^ 2 ≤
      ((2 + Real.sqrt (k : ℝ) / 2) * cancellationTension a) ^ 2 *
        (cancellationTension a - 1 / (k : ℝ)) := by
  intro μ2
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr (by omega)
  have hk_ne : (k : ℝ) ≠ 0 := hk_pos.ne'
  have hcc := ccAlloc_normal_tension_inequalities hk ha
  set Δ : ℝ := cancellationTension a - 1 / (k : ℝ)
  set τ : ℝ := cancellationTension a
  have hΔ_nn : 0 ≤ Δ := hcc.2.1
  have hτ_eq : τ = 1 / (k : ℝ) + Δ := by dsimp [Δ, τ]; ring
  -- Mean minimizes squared distance: ∑ (a_j^2 - μ2)^2 ≤ ∑ (a_j^2 - 1/k^2)^2
  have hmin : ∑ j : Fin k, ((a j) ^ 2 - μ2) ^ 2 ≤
      ∑ j : Fin k, ((a j) ^ 2 - (1 / (k : ℝ)) ^ 2) ^ 2 := by
    have hmean_zero : ∑ j : Fin k, ((a j) ^ 2 - μ2) = 0 := by
      dsimp [μ2]
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      field_simp [hk_ne]
      ring
    have hexp : ∀ j : Fin k,
        ((a j) ^ 2 - (1 / (k : ℝ)) ^ 2) ^ 2 =
          ((a j) ^ 2 - μ2) ^ 2 +
            2 * (μ2 - (1 / (k : ℝ)) ^ 2) * ((a j) ^ 2 - μ2) +
            (μ2 - (1 / (k : ℝ)) ^ 2) ^ 2 := fun _ => by ring
    simp_rw [hexp, Finset.sum_add_distrib, ← Finset.mul_sum, hmean_zero, mul_zero, add_zero,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hnn : 0 ≤ (k : ℝ) * (μ2 - (1 / (k : ℝ)) ^ 2) ^ 2 := by positivity
    linarith
  -- Pointwise bound: (a_j + 1/k)^2 ≤ (2/k + √Δ)^2
  have hpt : ∀ j : Fin k,
      ((a j) ^ 2 - (1 / (k : ℝ)) ^ 2) ^ 2 ≤
        (2 / (k : ℝ) + Real.sqrt Δ) ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 := by
    intro j
    have hdj_sq : (a j - 1 / (k : ℝ)) ^ 2 ≤ Δ := by
      rw [← hcc.1]
      exact Finset.single_le_sum (fun i _ => sq_nonneg (a i - 1 / (k : ℝ))) (Finset.mem_univ j)
    have hdj_abs : |a j - 1 / (k : ℝ)| ≤ Real.sqrt Δ := by
      rw [← Real.sqrt_sq_eq_abs]
      exact Real.sqrt_le_sqrt hdj_sq
    have hsum_abs : |a j + 1 / (k : ℝ)| ≤ 2 / (k : ℝ) + Real.sqrt Δ := by
      have htri : |a j + 1 / (k : ℝ)| ≤ |a j - 1 / (k : ℝ)| + |2 / (k : ℝ)| := by
        have h := abs_add_le (a j - 1 / (k : ℝ)) (2 / (k : ℝ))
        have heq : (a j - 1 / (k : ℝ)) + 2 / (k : ℝ) = a j + 1 / (k : ℝ) := by ring
        rwa [heq] at h
      rw [abs_of_pos (by positivity : (0 : ℝ) < 2 / (k : ℝ))] at htri
      linarith
    have hsum_sq : (a j + 1 / (k : ℝ)) ^ 2 ≤ (2 / (k : ℝ) + Real.sqrt Δ) ^ 2 := by
      rw [← sq_abs (a j + 1 / (k : ℝ))]
      exact pow_le_pow_left₀ (abs_nonneg _) hsum_abs 2
    calc ((a j) ^ 2 - (1 / (k : ℝ)) ^ 2) ^ 2
        = (a j + 1 / (k : ℝ)) ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 := by ring
      _ ≤ (2 / (k : ℝ) + Real.sqrt Δ) ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 :=
          mul_le_mul_of_nonneg_right hsum_sq (sq_nonneg _)
  -- Exact SOS dominance: 2 / k + √Δ ≤ (2 + √k / 2) * τ
  have hsos : 2 / (k : ℝ) + Real.sqrt Δ ≤ (2 + Real.sqrt (k : ℝ) / 2) * τ := by
    have hsqrt_k_pos : 0 < Real.sqrt (k : ℝ) := Real.sqrt_pos.mpr hk_pos
    have hsq_k : (Real.sqrt (k : ℝ)) ^ 2 = (k : ℝ) := Real.sq_sqrt hk_pos.le
    have hsq_Δ : (Real.sqrt Δ) ^ 2 = Δ := Real.sq_sqrt hΔ_nn
    have hid :
        (2 + Real.sqrt (k : ℝ) / 2) * (1 / (k : ℝ) + Δ) - (2 / (k : ℝ) + Real.sqrt Δ) =
          2 * Δ + (1 / (2 * Real.sqrt (k : ℝ))) *
            (1 - Real.sqrt (k : ℝ) * Real.sqrt Δ) ^ 2 := by
      set sk : ℝ := Real.sqrt (k : ℝ)
      set sΔ : ℝ := Real.sqrt Δ
      have hk_eq : (k : ℝ) = sk ^ 2 := hsq_k.symm
      have hΔ_eq : Δ = sΔ ^ 2 := hsq_Δ.symm
      have hsk_ne : sk ≠ 0 := hsqrt_k_pos.ne'
      rw [hk_eq, hΔ_eq]
      field_simp [hsk_ne]
      ring
    rw [hτ_eq]
    have hnn : 0 ≤ 2 * Δ + (1 / (2 * Real.sqrt (k : ℝ))) *
        (1 - Real.sqrt (k : ℝ) * Real.sqrt Δ) ^ 2 := by positivity
    linarith
  have hfac_sq :
      (2 / (k : ℝ) + Real.sqrt Δ) ^ 2 ≤ ((2 + Real.sqrt (k : ℝ) / 2) * τ) ^ 2 :=
    pow_le_pow_left₀ (by positivity) hsos 2
  calc ∑ j : Fin k, ((a j) ^ 2 - μ2) ^ 2
      ≤ ∑ j : Fin k, ((a j) ^ 2 - (1 / (k : ℝ)) ^ 2) ^ 2 := hmin
    _ ≤ ∑ j : Fin k, (2 / (k : ℝ) + Real.sqrt Δ) ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 :=
        Finset.sum_le_sum fun j _ => hpt j
    _ = (2 / (k : ℝ) + Real.sqrt Δ) ^ 2 * Δ := by
        rw [← Finset.mul_sum, hcc.1]
    _ ≤ ((2 + Real.sqrt (k : ℝ) / 2) * τ) ^ 2 * Δ :=
        mul_le_mul_of_nonneg_right hfac_sq hΔ_nn

/-- **Exact `tanh` Derivative Saturation & Universal Bounded-Slope (`tanh` & `ReLU`) Breakdown
When Taylor Validity Is Omitted (`tanh_saturation_and_taylor_omission_counterexample`)**:
1. **Exponential `tanh'` saturation**: for every `z : ℝ`,
   `0 < deriv Real.tanh z`, `deriv Real.tanh z ≤ 1`, and `deriv Real.tanh z ≤ 4 * Real.exp (-2 * |z|)`
   (so 1-step excursion `w_j^{(1)} = w - η * a_j * g_w` with large `|a_j|` pushes `tanh'` to `0`!).
2. **Global `O(η^2 * τ_k)` ceiling on exact nonlinear incoming commutator**: under bounded CE + slope
   per-unit gradients `‖g_unit_i θ' j‖ ≤ |a j| * M_ce` (holding globally for both `tanh` and `ReLU`
   under Cross-Entropy with `M_ce = ‖v_out‖ * R`), the exact nonlinear incoming commutator satisfies
   `∑ j, ‖([T₁, T₂](θ))_{W, j}‖^2 ≤ 16 * η^2 * τ_k(a) * M_ce^2` for **all** `a`.
3. **Constructive refutation of remainder-free cubic holonomy lower bound**: for any `k ≥ 2`, `η > 0`,
   `E₀ > 0`, `M_ce ≥ 0`, there **explicitly exists** `a ∈ 𝒜_k` (`IsCCAlloc a`) such that
   `16 * η^2 * τ_k(a) * M_ce^2 < η^4 * τ_k(a)^2 * (τ_k(a) - 1 / k) * E₀`, proving that dropping the
   Taylor remainder validity cutoff `η * τ_k(a) ≤ r_Taylor` makes the cubic lower bound false! -/
theorem tanh_saturation_and_taylor_omission_counterexample
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W] :
    -- (1) Exact tanh' global bound & exponential saturation
    (∀ z : ℝ,
      0 < deriv Real.tanh z ∧
      deriv Real.tanh z ≤ 1 ∧
      deriv Real.tanh z ≤ 4 * Real.exp (-2 * |z|)) ∧
    -- (2) Global O(η^2 τ_k) ceiling on exact nonlinear incoming commutator for ReLU & tanh under CE
    (∀ {E : Type*} [AddCommGroup E] [Module ℝ E]
      {k : ℕ} (a : Fin k → ℝ) (g₁ g₂ : E → E) (projW : E → Fin k → W)
      (θ : E) {η M_ce : ℝ},
      (∀ (c : ℝ) (u v : E) (j : Fin k),
        projW (c • u - v) j = c • projW u j - projW v j) →
      0 ≤ η → 0 ≤ M_ce →
      (∀ (θ' : E) (j : Fin k),
        ‖projW (g₁ θ') j‖ ≤ |a j| * M_ce ∧ ‖projW (g₂ θ') j‖ ≤ |a j| * M_ce) →
      ∑ j : Fin k, ‖projW (sgdComm g₁ g₂ η θ) j‖ ^ 2 ≤
        16 * η ^ 2 * cancellationTension a * M_ce ^ 2) ∧
    -- (3) Explicit witness a ∈ 𝒜_k (k ≥ 2) refuting the remainder-free normal/full cubic lower bound
    (∀ {k : ℕ}, 2 ≤ k → ∀ {η E₀ M_ce : ℝ}, 0 < η → 0 < E₀ → 0 ≤ M_ce →
      ∃ a : Fin k → ℝ, IsCCAlloc a ∧
        16 * η ^ 2 * cancellationTension a * M_ce ^ 2 <
          η ^ 4 * (cancellationTension a) ^ 2 * (cancellationTension a - 1 / (k : ℝ)) * E₀) := by
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Exact tanh' bounds: deriv tanh z = 1 / (cosh z)^2 ∈ (0, min(1, 4 e^{-2|z|})]
    intro z
    have hcosh_ge1 : (1 : ℝ) ≤ Real.cosh z := Real.one_le_cosh z
    have hcosh_pos : (0 : ℝ) < Real.cosh z := lt_of_lt_of_le one_pos hcosh_ge1
    have hhas : HasDerivAt Real.tanh (1 / (Real.cosh z) ^ 2) z := by
      have h := (Real.hasDerivAt_sinh z).div (Real.hasDerivAt_cosh z) hcosh_pos.ne'
      have hid :
          (Real.cosh z * Real.cosh z - Real.sinh z * Real.sinh z) / (Real.cosh z) ^ 2 =
            1 / (Real.cosh z) ^ 2 := by
        have hcs : (Real.cosh z) ^ 2 - (Real.sinh z) ^ 2 = 1 := Real.cosh_sq_sub_sinh_sq z
        rw [show Real.cosh z * Real.cosh z - Real.sinh z * Real.sinh z = 1 by nlinarith [hcs]]
      rw [hid] at h
      exact h.congr_of_eventuallyEq
        (Filter.Eventually.of_forall fun y => Real.tanh_eq_sinh_div_cosh y)
    rw [hhas.deriv]
    have hpos : 0 < 1 / (Real.cosh z) ^ 2 := by positivity
    have hle1 : 1 / (Real.cosh z) ^ 2 ≤ 1 := by
      rw [div_le_iff₀ (sq_pos_of_pos hcosh_pos)]
      nlinarith
    have hcosh_exp : Real.exp |z| / 2 ≤ Real.cosh z := by
      rw [Real.cosh_eq]
      rcases le_total 0 z with hz | hz
      · rw [abs_of_nonneg hz]
        linarith [Real.exp_pos (-z)]
      · rw [abs_of_nonpos hz]
        linarith [Real.exp_pos z]
    have hexp_pos : 0 < Real.exp |z| := Real.exp_pos |z|
    have hcosh_sq_lb : Real.exp (2 * |z|) / 4 ≤ (Real.cosh z) ^ 2 := by
      have hpow := pow_le_pow_left₀ (by positivity) hcosh_exp 2
      have hrew : (Real.exp |z| / 2) ^ 2 = Real.exp (2 * |z|) / 4 := by
        rw [div_pow, ← Real.exp_nat_mul]
        norm_num
      rwa [hrew] at hpow
    have hsat : 1 / (Real.cosh z) ^ 2 ≤ 4 * Real.exp (-2 * |z|) := by
      rw [div_le_iff₀ (sq_pos_of_pos hcosh_pos)]
      have hm := mul_le_mul_of_nonneg_left hcosh_sq_lb
        (by positivity : 0 ≤ 4 * Real.exp (-2 * |z|))
      have hcancel :
          (4 * Real.exp (-2 * |z|)) * (Real.exp (2 * |z|) / 4) = 1 := by
        have hexp_mul : Real.exp (-2 * |z|) * Real.exp (2 * |z|) = 1 := by
          rw [← Real.exp_add]
          ring_nf
          exact Real.exp_zero
        linarith
      linarith
    exact ⟨hpos, hle1, hsat⟩
  · -- (2) Global O(η^2 τ_k) ceiling on exact nonlinear incoming commutator
    intro E _ _ k a g₁ g₂ projW θ η M_ce proj_lin hη hM hgrad
    have hpt : ∀ j : Fin k,
        ‖projW (sgdComm g₁ g₂ η θ) j‖ ^ 2 ≤
          (16 * η ^ 2 * M_ce ^ 2) * (a j) ^ 2 := by
      intro j
      rw [sgdComm_eq_eta_sub_diff]
      have hlin1 := proj_lin η (g₁ (θ - η • g₂ θ) - g₁ θ)
        (η • (g₂ (θ - η • g₁ θ) - g₂ θ)) j
      have hsub_zero : ∀ u v : E, projW (u - v) j = projW u j - projW v j := fun u v => by
        simpa [one_smul] using proj_lin 1 u v j
      have hproj_zero : projW 0 j = 0 := by
        have hz := hsub_zero 0 0
        rw [sub_self, sub_self] at hz
        exact hz
      have hsmul_only : ∀ (c : ℝ) (u : E), projW (c • u) j = c • projW u j := fun c u => by
        have hs := proj_lin c u 0 j
        rw [sub_zero, hproj_zero, sub_zero] at hs
        exact hs
      rw [hlin1, hsmul_only, hsub_zero, hsub_zero]
      have htri1 := norm_sub_le (η • (projW (g₁ (θ - η • g₂ θ)) j - projW (g₁ θ) j))
        (η • (projW (g₂ (θ - η • g₁ θ)) j - projW (g₂ θ) j))
      rw [norm_smul, norm_smul, Real.norm_eq_abs, abs_of_nonneg hη] at htri1
      have htri_a := norm_sub_le (projW (g₁ (θ - η • g₂ θ)) j) (projW (g₁ θ) j)
      have htri_b := norm_sub_le (projW (g₂ (θ - η • g₁ θ)) j) (projW (g₂ θ) j)
      have hb1 := (hgrad (θ - η • g₂ θ) j).1
      have hb2 := (hgrad θ j).1
      have hb3 := (hgrad (θ - η • g₁ θ) j).2
      have hb4 := (hgrad θ j).2
      have hnorm_ub :
          ‖η • (projW (g₁ (θ - η • g₂ θ)) j - projW (g₁ θ) j) -
            η • (projW (g₂ (θ - η • g₁ θ)) j - projW (g₂ θ) j)‖ ≤
          4 * η * M_ce * |a j| := by
        have hm1 : η * ‖projW (g₁ (θ - η • g₂ θ)) j - projW (g₁ θ) j‖ ≤
            η * (2 * (|a j| * M_ce)) :=
          mul_le_mul_of_nonneg_left (by linarith) hη
        have hm2 : η * ‖projW (g₂ (θ - η • g₁ θ)) j - projW (g₂ θ) j‖ ≤
            η * (2 * (|a j| * M_ce)) :=
          mul_le_mul_of_nonneg_left (by linarith) hη
        linarith
      have hpow := pow_le_pow_left₀ (norm_nonneg _) hnorm_ub 2
      have hrhs : (4 * η * M_ce * |a j|) ^ 2 = (16 * η ^ 2 * M_ce ^ 2) * (a j) ^ 2 := by
        rw [mul_pow, sq_abs]
        ring
      rwa [hrhs] at hpow
    calc ∑ j : Fin k, ‖projW (sgdComm g₁ g₂ η θ) j‖ ^ 2
        ≤ ∑ j : Fin k, (16 * η ^ 2 * M_ce ^ 2) * (a j) ^ 2 :=
          Finset.sum_le_sum fun j _ => hpt j
      _ = 16 * η ^ 2 * cancellationTension a * M_ce ^ 2 := by
          unfold cancellationTension Paper.Ch1.sqNorm
          rw [← Finset.mul_sum]
          ring
  · -- (3) Explicit witness a = (1 + B, -B, 0, ..., 0) ∈ 𝒜_k (k ≥ 2) refuting remainder-free bound
    intro k hk η E₀ M_ce hη hE₀ hM
    let B : ℝ := 1 + 4 * M_ce / (η * Real.sqrt E₀)
    have hsqrtE : 0 < Real.sqrt E₀ := Real.sqrt_pos.mpr hE₀
    have hB_ge1 : 1 ≤ B := by
      dsimp [B]
      have hdiv_nn : 0 ≤ 4 * M_ce / (η * Real.sqrt E₀) := by positivity
      linarith
    let i0 : Fin k := ⟨0, by omega⟩
    let i1 : Fin k := ⟨1, by omega⟩
    have hi01 : i0 ≠ i1 := by
      intro h
      have hv := congrArg Fin.val h
      norm_num [i0, i1] at hv
    let a : Fin k → ℝ := fun j =>
      if j = i0 then 1 + B else if j = i1 then -B else 0
    have ha_cc : IsCCAlloc a := by
      unfold IsCCAlloc
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i0)]
      have hi1_mem : i1 ∈ Finset.univ.erase i0 :=
        Finset.mem_erase.mpr ⟨hi01.symm, Finset.mem_univ i1⟩
      rw [← Finset.add_sum_erase _ _ hi1_mem]
      have hrest :
          ∑ j ∈ (Finset.univ.erase i0).erase i1, a j = 0 := by
        refine Finset.sum_eq_zero fun j hj => ?_
        have hj1 : j ≠ i1 := (Finset.mem_erase.mp hj).1
        have hj0 : j ≠ i0 := (Finset.mem_erase.mp (Finset.mem_erase.mp hj).2).1
        simp [a, hj0, hj1]
      rw [hrest]
      simp [a, hi01.symm]
    have hτ_eq : cancellationTension a = (1 + B) ^ 2 + B ^ 2 := by
      unfold cancellationTension Paper.Ch1.sqNorm
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i0)]
      have hi1_mem : i1 ∈ Finset.univ.erase i0 :=
        Finset.mem_erase.mpr ⟨hi01.symm, Finset.mem_univ i1⟩
      rw [← Finset.add_sum_erase _ _ hi1_mem]
      have hrest :
          ∑ j ∈ (Finset.univ.erase i0).erase i1, (a j) ^ 2 = 0 := by
        refine Finset.sum_eq_zero fun j hj => ?_
        have hj1 : j ≠ i1 := (Finset.mem_erase.mp hj).1
        have hj0 : j ≠ i0 := (Finset.mem_erase.mp (Finset.mem_erase.mp hj).2).1
        simp [a, hj0, hj1]
      rw [hrest]
      simp [a, hi01.symm]
    have hk_ge2 : (2 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
    have hk_pos : (0 : ℝ) < (k : ℝ) := by linarith
    have hinv_le : 1 / (k : ℝ) ≤ 1 / 2 := by
      rw [div_le_div_iff₀ hk_pos (by norm_num)]
      linarith
    have hΔ_gt : B < cancellationTension a - 1 / (k : ℝ) := by
      rw [hτ_eq]
      nlinarith [hB_ge1, hinv_le]
    have hτ_pos : 0 < cancellationTension a := by
      rw [hτ_eq]; positivity
    have hB_gt_thresh : 4 * M_ce / (η * Real.sqrt E₀) < B := by
      dsimp [B]; linarith
    have hΔ_thresh : 4 * M_ce / (η * Real.sqrt E₀) < cancellationTension a - 1 / (k : ℝ) :=
      lt_trans hB_gt_thresh hΔ_gt
    have hτ_gt_B : B < cancellationTension a := by
      rw [hτ_eq]; nlinarith [hB_ge1]
    have hτ_thresh : 4 * M_ce / (η * Real.sqrt E₀) < cancellationTension a :=
      lt_trans hB_gt_thresh hτ_gt_B
    have h1 : 4 * M_ce < (cancellationTension a - 1 / (k : ℝ)) * (η * Real.sqrt E₀) :=
      (div_lt_iff₀ (mul_pos hη hsqrtE)).mp hΔ_thresh
    have h2 : 4 * M_ce < cancellationTension a * (η * Real.sqrt E₀) :=
      (div_lt_iff₀ (mul_pos hη hsqrtE)).mp hτ_thresh
    have hprod :
        (4 * M_ce) * (4 * M_ce) <
          ((cancellationTension a - 1 / (k : ℝ)) * (η * Real.sqrt E₀)) *
            (cancellationTension a * (η * Real.sqrt E₀)) := by
      by_cases hM0 : M_ce = 0
      · subst hM0
        have hpos1 : 0 < (cancellationTension a - 1 / (k : ℝ)) * (η * Real.sqrt E₀) :=
          mul_pos (by linarith [hB_ge1]) (mul_pos hη hsqrtE)
        have hpos2 : 0 < cancellationTension a * (η * Real.sqrt E₀) :=
          mul_pos hτ_pos (mul_pos hη hsqrtE)
        nlinarith [mul_pos hpos1 hpos2]
      · have hM_pos : 0 < M_ce := lt_of_le_of_ne hM (Ne.symm hM0)
        exact mul_lt_mul'' h1 h2 (by positivity) (by positivity)
    have hrhs_eq :
        ((cancellationTension a - 1 / (k : ℝ)) * (η * Real.sqrt E₀)) *
          (cancellationTension a * (η * Real.sqrt E₀)) =
        η ^ 2 * cancellationTension a * (cancellationTension a - 1 / (k : ℝ)) * E₀ := by
      have hsqE : Real.sqrt E₀ * Real.sqrt E₀ = E₀ := Real.mul_self_sqrt hE₀.le
      calc ((cancellationTension a - 1 / (k : ℝ)) * (η * Real.sqrt E₀)) *
            (cancellationTension a * (η * Real.sqrt E₀))
          = η ^ 2 * cancellationTension a * (cancellationTension a - 1 / (k : ℝ)) *
              (Real.sqrt E₀ * Real.sqrt E₀) := by ring
        _ = η ^ 2 * cancellationTension a * (cancellationTension a - 1 / (k : ℝ)) * E₀ := by
              rw [hsqE]
    rw [hrhs_eq] at hprod
    have hmul_η2τ : 0 < η ^ 2 * cancellationTension a := mul_pos (sq_pos_of_pos hη) hτ_pos
    have hfinal := mul_lt_mul_of_pos_left hprod hmul_η2τ
    refine ⟨a, ha_cc, ?_⟩
    nlinarith

end
end
end Paper.Math.DynamicEoS
