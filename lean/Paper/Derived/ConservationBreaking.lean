module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Calculus.Deriv.Basic
public import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic

/-!
# Paper.Derived.ConservationBreaking — Finite-Step Tension Relaxation, Zero-Mean Curl, & CC-Fiber IGR Descent

Self-contained Layer-2 formalization of **Theorem I.2** (ZERO imports from `Paper.Assumptions.*`):
1. **Theorem I.2(a)**:
   - Exact 1-step ReLU imbalance-gap relaxation identity (`relu_oneStep_conservation_breaking`).
   - Cauchy–Schwarz uniform recovery in the readout-heavy region (`relu_readout_heavy_uniform_recovery`,
     `relu_readout_heavy_strict_recovery`).
   - Explicit incoming-heavy counterexample in `ℝ^2` (`relu_incoming_heavy_counterexample`).
   - Continuous-time gradient flow (`η → 0`) conservation of `‖w(t)‖² - a(t)²`
     (`relu_gradient_flow_imbalance_hasDerivAt_zero`, `relu_gradient_flow_imbalance_const`).
2. **Theorem I.2(b)(c)**:
   - Zero-mean curl under uniform / symmetric batch-pair sampling and off-diagonal RR sampling
     (`antisym_pair_sum_eq_zero`, `antisym_pair_uniform_expectation_eq_zero`,
     `antisym_offdiag_sum_eq_zero`, `hessian_grad_curl_sum_eq_zero`,
     `hessian_grad_curl_uniform_expectation_eq_zero`), plus second-moment curl energy positivity
     (`batchPairCurl_second_moment_pos_iff`).
   - CC-fiber **Redundancy Tension** `τ_k(a)` (`redundancyTension`, alias for `cancellationTension`)
     and **Excess Redundancy Tension** (`excessRedundancyTension`) floor identity, Kronecker midpoint
     stationarity and unique global minimality (`kroneckerMidpoint_stationary_and_unique_global_min`),
     second-moment Rayleigh instability (`cc_fiber_second_moment_rayleigh_instability`), and symmetric
     IGR descent direction strictly decreasing `τ_k(a)` toward `1 / k`
     (`cancellationTension_eq_floor_add_dist_sq`, `cancellationTension_grad_inner_radial`,
     `cancellationTension_grad_inner_radial_pos`, `igr_drift_inner_radial_neg`,
     `igr_tangent_flow_hasDerivAt_tension`).
-/

namespace Paper.CoherentFitting

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Theorem I.2(a) — Exact ReLU Finite-Step Imbalance Relaxation & Gradient-Flow Freezing -/

/-- Squared-norm imbalance `Δ(w, a) := ‖w‖² - a²` of a scalar-readout hidden unit `(w, a)`. -/
def unitImbalance {E : Type*} [NormedAddCommGroup E] (w : E) (a : ℝ) : ℝ :=
  ‖w‖ ^ 2 - a ^ 2

/-- **Exact 1-Step ReLU Finite-Step Imbalance Relaxation Identity**:
Under one plain SGD step `w' = w - η • (a • q)`, `a' = a - η * ⟪w, q⟫`, the `O(η)` terms cancel
identically and the imbalance change equals `η² * (a² * ‖q‖² - ⟪w, q⟫²)`. -/
theorem relu_oneStep_conservation_breaking {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w q : E) (a η : ℝ) :
    ‖w - η • (a • q)‖ ^ 2 - (a - η * inner ℝ w q) ^ 2 - (‖w‖ ^ 2 - a ^ 2) =
      η ^ 2 * (a ^ 2 * ‖q‖ ^ 2 - (inner ℝ w q) ^ 2) := by
  have h1 : ‖w - η • (a • q)‖ ^ 2 =
      ‖w‖ ^ 2 - 2 * (η * a) * inner ℝ w q + η ^ 2 * a ^ 2 * ‖q‖ ^ 2 := by
    rw [norm_sub_sq_real, inner_smul_right, inner_smul_right, norm_smul, norm_smul,
      Real.norm_eq_abs, Real.norm_eq_abs, mul_pow, mul_pow, sq_abs, sq_abs]
    ring
  rw [h1]
  ring

/-- **Theorem I.2(a) (Cauchy–Schwarz Uniform Recovery Lower Bound)**:
For every `(w, a)`, `q`, and `η`,
`η² * (a² - ‖w‖²) * ‖q‖² ≤ (‖w'‖² - (a')²) - (‖w‖² - a²)`. -/
theorem relu_readout_heavy_uniform_recovery {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w q : E) (a η : ℝ) :
    η ^ 2 * (a ^ 2 - ‖w‖ ^ 2) * ‖q‖ ^ 2 ≤
      (‖w - η • (a • q)‖ ^ 2 - (a - η * inner ℝ w q) ^ 2) - (‖w‖ ^ 2 - a ^ 2) := by
  rw [relu_oneStep_conservation_breaking]
  have hcs : (inner ℝ w q) ^ 2 ≤ ‖w‖ ^ 2 * ‖q‖ ^ 2 := by
    have h := abs_real_inner_le_norm w q
    have hsq := pow_le_pow_left₀ (abs_nonneg _) h 2
    rw [sq_abs, mul_pow] at hsq
    exact hsq
  have hη : 0 ≤ η ^ 2 := sq_nonneg η
  nlinarith

/-- **Theorem I.2(a) (Strict Readout-Heavy Recovery)**:
Whenever `‖w‖² < a²` (equivalently `‖w‖ < |a|`), `η ≠ 0`, and `q ≠ 0`, the imbalance strictly
increases toward `0`: `0 < (‖w'‖² - (a')²) - (‖w‖² - a²)`. -/
theorem relu_readout_heavy_strict_recovery {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (w q : E) (a η : ℝ)
    (hheavy : ‖w‖ ^ 2 < a ^ 2) (hη : η ≠ 0) (hq : q ≠ 0) :
    0 < (‖w - η • (a • q)‖ ^ 2 - (a - η * inner ℝ w q) ^ 2) - (‖w‖ ^ 2 - a ^ 2) := by
  have hpos : 0 < η ^ 2 * (a ^ 2 - ‖w‖ ^ 2) * ‖q‖ ^ 2 :=
    mul_pos (mul_pos (sq_pos_of_ne_zero hη) (sub_pos.mpr hheavy))
      (sq_pos_of_ne_zero (norm_ne_zero_iff.mpr hq))
  exact lt_of_lt_of_le hpos (relu_readout_heavy_uniform_recovery w q a η)

/-- **Theorem I.2(a) (Explicit Incoming-Heavy Counterexample)**:
In `ℝ²`, for `w = (2, 0)`, `a = 1`, `q = (0, 1)`, `η = 1/2` (realized by active samples
`x₁ = (1, 1)` with `δ₁ = 1` and `x₂ = (1, -1)` with `δ₂ = -1`), the initial imbalance is `3 > 0`
and one SGD step strictly increases it to `13 / 4 > 3`. -/
theorem relu_incoming_heavy_counterexample :
    let w : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![(2 : ℝ), 0]
    let a : ℝ := 1
    let q : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![(0 : ℝ), 1]
    let η : ℝ := 1 / 2
    let x₁ : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![(1 : ℝ), 1]
    let x₂ : EuclideanSpace ℝ (Fin 2) := WithLp.toLp 2 ![(1 : ℝ), -1]
    (0 < inner ℝ w x₁ ∧ 0 < inner ℝ w x₂ ∧ (1 / 2 : ℝ) • (x₁ - x₂) = q) ∧
    (‖w‖ ^ 2 - a ^ 2 = 3) ∧
    (‖w - η • (a • q)‖ ^ 2 - (a - η * inner ℝ w q) ^ 2 = 13 / 4) ∧
    (‖w‖ ^ 2 - a ^ 2 < ‖w - η • (a • q)‖ ^ 2 - (a - η * inner ℝ w q) ^ 2) := by
  intro w a q η x₁ x₂
  have hwx₁ : inner ℝ w x₁ = 2 := by
    rw [PiLp.inner_apply, Fin.sum_univ_two]
    change (1 : ℝ) * 2 + 1 * 0 = 2
    norm_num
  have hwx₂ : inner ℝ w x₂ = 2 := by
    rw [PiLp.inner_apply, Fin.sum_univ_two]
    change (1 : ℝ) * 2 + (-1) * 0 = 2
    norm_num
  have hq_eq : (1 / 2 : ℝ) • (x₁ - x₂) = q := by
    ext i
    fin_cases i
    · change (1 / 2 : ℝ) * (1 - 1) = 0; norm_num
    · change (1 / 2 : ℝ) * (1 - (-1)) = 1; norm_num
  have hw_sq : ‖w‖ ^ 2 = 4 := by
    rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply, Fin.sum_univ_two]
    change (2 : ℝ) * 2 + 0 * 0 = 4
    norm_num
  have hq_sq : ‖q‖ ^ 2 = 1 := by
    rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply, Fin.sum_univ_two]
    change (0 : ℝ) * 0 + 1 * 1 = 1
    norm_num
  have hwq : inner ℝ w q = 0 := by
    rw [PiLp.inner_apply, Fin.sum_univ_two]
    change (0 : ℝ) * 2 + 1 * 0 = 0
    norm_num
  have hΔ0 : ‖w‖ ^ 2 - a ^ 2 = 3 := by
    rw [hw_sq]; dsimp only [a]; norm_num
  have hΔ1 : ‖w - η • (a • q)‖ ^ 2 - (a - η * inner ℝ w q) ^ 2 = 13 / 4 := by
    have hstep := relu_oneStep_conservation_breaking w q a η
    rw [hΔ0, hq_sq, hwq] at hstep
    rw [hwq]
    dsimp only [a, η] at hstep ⊢
    linarith
  refine ⟨⟨by linarith, by linarith, hq_eq⟩, hΔ0, hΔ1, by rw [hΔ0, hΔ1]; norm_num⟩

/-- **Theorem I.2(a) (Continuous-Time Gradient Flow Instantaneous Conservation)**:
Along any differentiable trajectory satisfying `w'(t) = -a(t) • q(t)` and `a'(t) = -⟪w(t), q(t)⟫`,
the time derivative of `‖w(t)‖² - a(t)²` vanishes identically. -/
theorem relu_gradient_flow_imbalance_hasDerivAt_zero {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {w q : ℝ → E} {a : ℝ → ℝ} {t : ℝ}
    (hw : HasDerivAt w (-(a t) • q t) t)
    (ha : HasDerivAt a (-inner ℝ (w t) (q t)) t) :
    HasDerivAt (fun s => ‖w s‖ ^ 2 - (a s) ^ 2) 0 t := by
  have hfun : (fun s => ‖w s‖ ^ 2 - (a s) ^ 2) = fun s => inner ℝ (w s) (w s) - a s * a s := by
    funext s; rw [← real_inner_self_eq_norm_sq, sq]
  have hd_w : HasDerivAt (fun s => inner ℝ (w s) (w s))
      (inner ℝ (w t) (-(a t) • q t) + inner ℝ (-(a t) • q t) (w t)) t :=
    hw.inner ℝ hw
  have hd_a : HasDerivAt (fun s => a s * a s)
      ((-inner ℝ (w t) (q t)) * a t + a t * (-inner ℝ (w t) (q t))) t :=
    ha.mul ha
  rw [hfun]
  refine (hd_w.sub hd_a).congr_deriv ?_
  rw [inner_smul_right, inner_smul_left, real_inner_comm (q t) (w t)]
  simp only [starRingEnd_apply, star_trivial]
  ring

/-- **Theorem I.2(a) (Continuous-Time Gradient Flow Permanent Freezing on `[0, ∞)`)**:
If `w'(s) = -a(s) • q(s)` and `a'(s) = -⟪w(s), q(s)⟫` for all `s ≥ 0`, then
`‖w(t)‖² - a(t)² = ‖w(0)‖² - a(0)²` for all `t ≥ 0`. -/
theorem relu_gradient_flow_imbalance_const {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {w q : ℝ → E} {a : ℝ → ℝ}
    (hw : ∀ s : ℝ, 0 ≤ s → HasDerivAt w (-(a s) • q s) s)
    (ha : ∀ s : ℝ, 0 ≤ s → HasDerivAt a (-inner ℝ (w s) (q s)) s)
    {t : ℝ} (ht : 0 ≤ t) :
    ‖w t‖ ^ 2 - (a t) ^ 2 = ‖w 0‖ ^ 2 - (a 0) ^ 2 := by
  rcases eq_or_lt_of_le ht with rfl | ht_pos
  · rfl
  · let f : ℝ → ℝ := fun s => ‖w s‖ ^ 2 - (a s) ^ 2
    have hderiv : ∀ s ∈ Set.Icc (0 : ℝ) t, HasDerivAt f 0 s :=
      fun s hs => relu_gradient_flow_imbalance_hasDerivAt_zero (hw s hs.1) (ha s hs.1)
    have hcont : ContinuousOn f (Set.Icc 0 t) :=
      fun s hs => (hderiv s hs).continuousAt.continuousWithinAt
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope f (fun _ => (0 : ℝ)) ht_pos hcont
      (fun s hs => hderiv s ⟨hs.1.le, hs.2.le⟩)
    have hnum : f t - f 0 = 0 := by
      have hne : t - 0 ≠ 0 := by linarith
      exact (div_eq_zero_iff.mp hslope.symm).resolve_right hne
    exact sub_eq_zero.mp hnum

/-! ## Section 2: Theorem I.2(c) — Zero-Mean Curl Under Symmetric Batch-Pair Sampling -/

/-- **Theorem I.2(c) (Antisymmetric Pair Double-Sum Cancellation)**:
For any finite index set `ι` and any antisymmetric map `κ : ι → ι → V` (`κ b₁ b₂ = -κ b₂ b₁`),
the full double sum `∑ b₁, ∑ b₂, κ b₁ b₂` equals `0`. -/
theorem antisym_pair_sum_eq_zero {ι V : Type*} [Fintype ι]
    [AddCommGroup V] [Module ℝ V]
    (κ : ι → ι → V) (hanti : ∀ b₁ b₂ : ι, κ b₁ b₂ = -κ b₂ b₁) :
    ∑ b₁ : ι, ∑ b₂ : ι, κ b₁ b₂ = 0 := by
  set S : V := ∑ b₁ : ι, ∑ b₂ : ι, κ b₁ b₂
  have hneg : S = -S := by
    calc S = ∑ b₂ : ι, ∑ b₁ : ι, κ b₁ b₂ := Finset.sum_comm
      _ = ∑ b₂ : ι, ∑ b₁ : ι, -κ b₂ b₁ := by
          refine Finset.sum_congr rfl fun b₂ _ => Finset.sum_congr rfl fun b₁ _ => hanti b₁ b₂
      _ = -(∑ b₂ : ι, ∑ b₁ : ι, κ b₂ b₁) := by
          simp only [Finset.sum_neg_distrib]
      _ = -S := rfl
  have htwo : (2 : ℝ) • S = 0 := by
    rw [two_smul]
    conv_rhs => rw [← add_neg_cancel S]
    congr 1
  exact (smul_eq_zero.mp htwo).resolve_left (by norm_num)

/-- **Theorem I.2(c) (Zero Uniform Expectation of Antisymmetric Pair Maps)**:
Under uniform i.i.d. batch-pair sampling on a finite index set `ι`, any antisymmetric curl map
has exact expectation `0`. -/
theorem antisym_pair_uniform_expectation_eq_zero {ι V : Type*} [Fintype ι]
    [AddCommGroup V] [Module ℝ V]
    (κ : ι → ι → V) (hanti : ∀ b₁ b₂ : ι, κ b₁ b₂ = -κ b₂ b₁) :
    ((Fintype.card ι : ℝ) ^ 2)⁻¹ • (∑ b₁ : ι, ∑ b₂ : ι, κ b₁ b₂) = 0 := by
  rw [antisym_pair_sum_eq_zero κ hanti, smul_zero]

/-- **Theorem I.2(c) (Without-Replacement Off-Diagonal Cancellation)**:
For any antisymmetric map `κ : ι → ι → V`, the diagonal vanishes (`κ b b = 0`) and the
off-diagonal sum `∑ b₁, ∑ b₂ ≠ b₁, κ b₁ b₂` equals `0`. -/
theorem antisym_offdiag_sum_eq_zero {ι V : Type*} [Fintype ι] [DecidableEq ι]
    [AddCommGroup V] [Module ℝ V]
    (κ : ι → ι → V) (hanti : ∀ b₁ b₂ : ι, κ b₁ b₂ = -κ b₂ b₁) :
    ∑ b₁ : ι, ∑ b₂ ∈ Finset.univ.erase b₁, κ b₁ b₂ = 0 := by
  have hdiag : ∀ b : ι, κ b b = 0 := fun b => by
    have h2 : (2 : ℝ) • κ b b = 0 := by
      rw [two_smul]
      conv_lhs => rhs; rw [hanti b b]
      exact add_neg_cancel (κ b b)
    exact (smul_eq_zero.mp h2).resolve_left (by norm_num)
  have hfull := antisym_pair_sum_eq_zero κ hanti
  have hsplit : ∀ b₁ : ι,
      ∑ b₂ ∈ Finset.univ.erase b₁, κ b₁ b₂ = ∑ b₂ : ι, κ b₁ b₂ := fun b₁ => by
    rw [← Finset.add_sum_erase Finset.univ (fun b₂ => κ b₁ b₂) (Finset.mem_univ b₁),
      hdiag b₁, zero_add]
  simp_rw [hsplit]
  exact hfull

/-- Pairwise second-order Hessian-gradient curl `κ(b₁, b₂) := H(b₂) g(b₁) - H(b₁) g(b₂)`. -/
def batchPairCurl {ι V : Type*} [AddCommGroup V]
    (H : ι → V → V) (g : ι → V) (b₁ b₂ : ι) : V :=
  H b₂ (g b₁) - H b₁ (g b₂)

lemma batchPairCurl_antisym {ι V : Type*} [AddCommGroup V]
    (H : ι → V → V) (g : ι → V) (b₁ b₂ : ι) :
    batchPairCurl H g b₁ b₂ = -batchPairCurl H g b₂ b₁ := by
  unfold batchPairCurl
  abel

/-- **Theorem I.2(c) (Zero Double-Sum of Hessian-Gradient Curl)**:
`∑ b₁, ∑ b₂, (H b₂ (g b₁) - H b₁ (g b₂)) = 0`. -/
theorem hessian_grad_curl_sum_eq_zero {ι V : Type*} [Fintype ι]
    [AddCommGroup V] [Module ℝ V]
    (H : ι → V → V) (g : ι → V) :
    ∑ b₁ : ι, ∑ b₂ : ι, batchPairCurl H g b₁ b₂ = 0 :=
  antisym_pair_sum_eq_zero (batchPairCurl H g) (batchPairCurl_antisym H g)

/-- **Theorem I.2(c) (Zero Uniform Expectation of Hessian-Gradient Curl)**:
Under uniform i.i.d. batch-pair sampling, `𝔼[H_{b₂} g_{b₁} - H_{b₁} g_{b₂}] = 0`. -/
theorem hessian_grad_curl_uniform_expectation_eq_zero {ι V : Type*} [Fintype ι]
    [AddCommGroup V] [Module ℝ V]
    (H : ι → V → V) (g : ι → V) :
    ((Fintype.card ι : ℝ) ^ 2)⁻¹ • (∑ b₁ : ι, ∑ b₂ : ι, batchPairCurl H g b₁ b₂) = 0 :=
  antisym_pair_uniform_expectation_eq_zero (batchPairCurl H g) (batchPairCurl_antisym H g)

/-- **Theorem I.2(c) (Second-Moment Curl Energy)**:
The squared norm sum `∑ b₁, ∑ b₂, ‖batchPairCurl H g b₁ b₂‖²` is always nonnegative and is
strictly positive if and only if some batch pair exhibits non-zero Hessian-gradient curl
`H b₂ (g b₁) ≠ H b₁ (g b₂)`. -/
theorem batchPairCurl_second_moment_pos_iff {ι E : Type*} [Fintype ι] [NormedAddCommGroup E]
    (H : ι → E → E) (g : ι → E) :
    (0 ≤ ∑ b₁ : ι, ∑ b₂ : ι, ‖batchPairCurl H g b₁ b₂‖ ^ 2) ∧
    ((∃ b₁ b₂ : ι, H b₂ (g b₁) ≠ H b₁ (g b₂)) ↔
      0 < ∑ b₁ : ι, ∑ b₂ : ι, ‖batchPairCurl H g b₁ b₂‖ ^ 2) := by
  refine ⟨Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _, ⟨?_, ?_⟩⟩
  · rintro ⟨b₁, b₂, hne⟩
    have hsq : 0 < ‖batchPairCurl H g b₁ b₂‖ ^ 2 :=
      sq_pos_of_ne_zero (norm_ne_zero_iff.mpr (sub_ne_zero.mpr hne))
    have hinner : 0 < ∑ b₂' : ι, ‖batchPairCurl H g b₁ b₂'‖ ^ 2 :=
      lt_of_lt_of_le hsq (Finset.single_le_sum
        (f := fun b₂' : ι => ‖batchPairCurl H g b₁ b₂'‖ ^ 2)
        (fun _ _ => sq_nonneg _) (Finset.mem_univ b₂))
    exact lt_of_lt_of_le hinner (Finset.single_le_sum
      (f := fun b₁' : ι => ∑ b₂' : ι, ‖batchPairCurl H g b₁' b₂'‖ ^ 2)
      (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ b₁))
  · intro hpos; by_contra hnone
    have hzero : ∑ b₁ : ι, ∑ b₂ : ι, ‖batchPairCurl H g b₁ b₂‖ ^ 2 = 0 :=
      Finset.sum_eq_zero fun b₁ _ => Finset.sum_eq_zero fun b₂ _ => by
        have heq : H b₂ (g b₁) = H b₁ (g b₂) := by by_contra hne; exact hnone ⟨b₁, b₂, hne⟩
        simp [batchPairCurl, heq]
    linarith

/-! ## Section 3: Theorem I.2(b) — CC-Fiber Redundancy Tension `τ_k` & Symmetric IGR Descent -/

/-- Cancellation Tension / **Redundancy Tension** `τ_k(a) := ∑ j, a_j²` on `ℝ^k`. -/
def cancellationTension {k : ℕ} (a : Fin k → ℝ) : ℝ :=
  ∑ j : Fin k, a j ^ 2

/-- **Redundancy Tension** `τ_k(a) := ∑ j, a_j²` on `ℝ^k` (paper-facing alias for
`cancellationTension`). -/
abbrev redundancyTension {k : ℕ} (a : Fin k → ℝ) : ℝ :=
  cancellationTension a

/-- **Excess Redundancy Tension** `∑ j, (a_j - 1/k)²` measuring the squared CC-fiber distance from
the Kronecker midpoint `a^K`. -/
def excessRedundancyTension {k : ℕ} (a : Fin k → ℝ) : ℝ :=
  ∑ j : Fin k, (a j - (k : ℝ)⁻¹) ^ 2

/-- The Kronecker midpoint `a^K := (1/k, ..., 1/k) ∈ ℝ^k`. -/
def kroneckerMidpoint (k : ℕ) : Fin k → ℝ :=
  fun _ => (k : ℝ)⁻¹

lemma cancellationTension_nonneg {k : ℕ} (a : Fin k → ℝ) :
    0 ≤ cancellationTension a :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

/-- **CC-Fiber Tension Floor Identity**:
For `k ≠ 0` and any allocation `a` on the CC affine hyperplane `∑ j, a j = 1`,
`τ_k(a) = 1/k + ∑ j, (a_j - 1/k)² ≥ 1/k`. -/
theorem cancellationTension_eq_floor_add_dist_sq {k : ℕ} (hk : k ≠ 0)
    (a : Fin k → ℝ) (hsum : ∑ j : Fin k, a j = 1) :
    cancellationTension a = (k : ℝ)⁻¹ + ∑ j : Fin k, (a j - (k : ℝ)⁻¹) ^ 2 := by
  have hk_ne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk
  have hexp : ∑ j : Fin k, (a j - (k : ℝ)⁻¹) ^ 2 =
      cancellationTension a - 2 * (k : ℝ)⁻¹ * (∑ j : Fin k, a j) +
        (k : ℝ) * ((k : ℝ)⁻¹) ^ 2 := by
    have hterm : ∀ j : Fin k, (a j - (k : ℝ)⁻¹) ^ 2 =
        a j ^ 2 - 2 * (k : ℝ)⁻¹ * a j + ((k : ℝ)⁻¹) ^ 2 := fun j => by ring
    simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rfl
  rw [hsum, mul_one] at hexp
  have hk_cancel : (k : ℝ) * ((k : ℝ)⁻¹) ^ 2 = (k : ℝ)⁻¹ := by
    field_simp
  rw [hk_cancel] at hexp
  linarith

/-- Tension floor inequality: `1/k ≤ τ_k(a)` on `∑ j, a_j = 1`. -/
theorem cancellationTension_ge_inv {k : ℕ} (hk : k ≠ 0)
    (a : Fin k → ℝ) (hsum : ∑ j : Fin k, a j = 1) :
    (k : ℝ)⁻¹ ≤ cancellationTension a := by
  rw [cancellationTension_eq_floor_add_dist_sq hk a hsum]
  linarith [Finset.sum_nonneg (s := Finset.univ) fun (j : Fin k) _ => sq_nonneg (a j - (k : ℝ)⁻¹)]

/-- **Theorem I.2(b) (Gradient of `τ_k` Along the Radial Fiber Vector `a - a^K`)**:
On `∑ j, a_j = 1`, the Euclidean gradient `∇ τ_k(a) = 2 a` paired with `a - a^K` equals
`2 * (τ_k(a) - 1/k) ≥ 0`. -/
theorem cancellationTension_grad_inner_radial {k : ℕ} (hk : k ≠ 0)
    (a : Fin k → ℝ) (hsum : ∑ j : Fin k, a j = 1) :
    (∑ j : Fin k, (2 * a j) * (a j - kroneckerMidpoint k j)) =
      2 * (cancellationTension a - (k : ℝ)⁻¹) ∧
    0 ≤ ∑ j : Fin k, (2 * a j) * (a j - kroneckerMidpoint k j) := by
  have hid : ∑ j : Fin k, (2 * a j) * (a j - kroneckerMidpoint k j) =
      2 * (cancellationTension a - (k : ℝ)⁻¹) := by
    have hterm : ∀ j : Fin k, (2 * a j) * (a j - kroneckerMidpoint k j) =
        2 * a j ^ 2 - 2 * (k : ℝ)⁻¹ * a j := fun j => by
      dsimp [kroneckerMidpoint]; ring
    simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum]
    rw [hsum]
    dsimp [cancellationTension]
    ring
  refine ⟨hid, ?_⟩
  rw [hid]
  linarith [cancellationTension_ge_inv hk a hsum]

/-- Strict positivity of `⟪∇ τ_k(a), a - a^K⟫` off the Kronecker midpoint `a ≠ a^K`. -/
theorem cancellationTension_grad_inner_radial_pos {k : ℕ} (hk : k ≠ 0)
    (a : Fin k → ℝ) (hsum : ∑ j : Fin k, a j = 1) (hne : a ≠ kroneckerMidpoint k) :
    0 < ∑ j : Fin k, (2 * a j) * (a j - kroneckerMidpoint k j) := by
  rw [(cancellationTension_grad_inner_radial hk a hsum).1,
    cancellationTension_eq_floor_add_dist_sq hk a hsum]
  have hne_exists : ∃ j : Fin k, a j ≠ (k : ℝ)⁻¹ := by
    by_contra hall
    push Not at hall
    exact hne (funext hall)
  obtain ⟨j₀, hj₀⟩ := hne_exists
  have hsq_pos : 0 < (a j₀ - (k : ℝ)⁻¹) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hj₀)
  have hsum_pos : 0 < ∑ j : Fin k, (a j - (k : ℝ)⁻¹) ^ 2 :=
    lt_of_lt_of_le hsq_pos (Finset.single_le_sum (fun j _ => sq_nonneg (a j - (k : ℝ)⁻¹))
      (Finset.mem_univ j₀))
  linarith

/-- **Theorem I.2(b) (Symmetric IGR Drift Strictly Descends `τ_k(a)` Toward `1/k`)**:
For `η > 0`, `E_g > 0`, `k ≠ 0`, `∑ j, a_j = 1`, and `a ≠ a^K`, the symmetric IGR drift
`v_igr := -(η / 4) * ∇(τ_k(a) * E_g)` has strictly negative pairing with the outward radial
fiber vector `a - a^K`:
`⟪-(η / 4) * ∇(τ_k(a) * E_g), a - a^K⟫ = -(η / 2) * E_g * (τ_k(a) - 1/k) < 0`. -/
theorem igr_drift_inner_radial_neg {k : ℕ} (hk : k ≠ 0)
    (a : Fin k → ℝ) (hsum : ∑ j : Fin k, a j = 1) (hne : a ≠ kroneckerMidpoint k)
    {η E_g : ℝ} (hη : 0 < η) (hEg : 0 < E_g) :
    (∑ j : Fin k, (-(η / 4) * (2 * a j * E_g)) * (a j - kroneckerMidpoint k j)) =
      -(η / 2) * E_g * (cancellationTension a - (k : ℝ)⁻¹) ∧
    (∑ j : Fin k, (-(η / 4) * (2 * a j * E_g)) * (a j - kroneckerMidpoint k j)) < 0 := by
  have hfactor : ∑ j : Fin k, (-(η / 4) * (2 * a j * E_g)) * (a j - kroneckerMidpoint k j) =
      -(η / 4) * E_g * (∑ j : Fin k, (2 * a j) * (a j - kroneckerMidpoint k j)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hgrad := cancellationTension_grad_inner_radial hk a hsum
  have hpos := cancellationTension_grad_inner_radial_pos hk a hsum hne
  refine ⟨?_, ?_⟩
  · rw [hfactor, hgrad.1]; ring
  · rw [hfactor]
    have hcoeff : -(η / 4) * E_g < 0 := by nlinarith
    exact mul_neg_of_neg_of_pos hcoeff hpos

/-- **Theorem I.2(b) (Instantaneous Decrease of `τ_k` Along the Fiber-Tangent IGR Direction)**:
Moving `a(t) := a + t * d` along the fiber-tangent IGR direction
`d_j := -(η / 4) * (2 * (a_j - 1/k) * E_g)` preserves the CC hyperplane `∑ j, a_j(t) = 1` for
all `t` and satisfies `d/dt|_{t=0} τ_k(a(t)) = -η * E_g * (τ_k(a) - 1/k) < 0` for `a ≠ a^K`. -/
theorem igr_tangent_flow_hasDerivAt_tension {k : ℕ} (hk : k ≠ 0)
    (a : Fin k → ℝ) (hsum : ∑ j : Fin k, a j = 1) (hne : a ≠ kroneckerMidpoint k)
    {η E_g : ℝ} (hη : 0 < η) (hEg : 0 < E_g) :
    let d : Fin k → ℝ := fun j => -(η / 4) * (2 * (a j - kroneckerMidpoint k j) * E_g)
    (∀ t : ℝ, ∑ j : Fin k, (a j + t * d j) = 1) ∧
    HasDerivAt (fun t : ℝ => cancellationTension (fun j => a j + t * d j))
      (-η * E_g * (cancellationTension a - (k : ℝ)⁻¹)) 0 ∧
    (-η * E_g * (cancellationTension a - (k : ℝ)⁻¹) < 0) := by
  intro d
  have hd_sum : ∑ j : Fin k, d j = 0 := by
    have hk_ne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk
    have hdiff : ∑ j : Fin k, (a j - kroneckerMidpoint k j) = 0 := by
      rw [Finset.sum_sub_distrib, hsum]
      dsimp [kroneckerMidpoint]
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        mul_inv_cancel₀ hk_ne, sub_self]
    have hfac : ∑ j : Fin k, d j = (-(η / 4) * (2 * E_g)) * ∑ j : Fin k, (a j - kroneckerMidpoint k j) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by dsimp [d]; ring
    rw [hfac, hdiff, mul_zero]
  have hhyper : ∀ t : ℝ, ∑ j : Fin k, (a j + t * d j) = 1 := fun t => by
    rw [Finset.sum_add_distrib, hsum, ← Finset.mul_sum, hd_sum, mul_zero, add_zero]
  have hderiv : HasDerivAt (fun t : ℝ => cancellationTension (fun j => a j + t * d j))
      (-η * E_g * (cancellationTension a - (k : ℝ)⁻¹)) 0 := by
    have hterm : ∀ j : Fin k, HasDerivAt (fun t : ℝ => (a j + t * d j) ^ 2) (2 * a j * d j) 0 := by
      intro j
      have hlin : HasDerivAt (fun t : ℝ => a j + t * d j) (d j) 0 := by
        simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (d j)).const_add (a j)
      have hsq : (fun t : ℝ => (a j + t * d j) ^ 2) = fun t => (a j + t * d j) * (a j + t * d j) := by
        funext t; exact sq _
      rw [hsq]
      refine (hlin.mul hlin).congr_deriv ?_
      ring
    have htot := HasDerivAt.fun_sum (u := Finset.univ) (fun j _ => hterm j)
    refine htot.congr_deriv ?_
    have hfac : ∑ j : Fin k, 2 * a j * d j =
        -(η / 2) * E_g * ∑ j : Fin k, (2 * a j) * (a j - kroneckerMidpoint k j) := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => by dsimp [d]; ring
    rw [hfac, (cancellationTension_grad_inner_radial hk a hsum).1]
    ring
  have hneg : -η * E_g * (cancellationTension a - (k : ℝ)⁻¹) < 0 := by
    have hpos := cancellationTension_grad_inner_radial_pos hk a hsum hne
    rw [(cancellationTension_grad_inner_radial hk a hsum).1] at hpos
    have hdiff : 0 < cancellationTension a - (k : ℝ)⁻¹ := by linarith
    have hprod : 0 < η * E_g * (cancellationTension a - (k : ℝ)⁻¹) :=
      mul_pos (mul_pos hη hEg) hdiff
    linarith
  exact ⟨hhyper, hderiv, hneg⟩

/-- **Theorem I.2(b)(ii) (Kronecker Midpoint Stationarity & Unique Global Minimality)**:
For `k ≠ 0`, `a^K := kroneckerMidpoint k` lies on the CC fiber `∑ j, a^K_j = 1`, achieves tension
`τ_k(a^K) = 1 / k`, is stationary along every CC-tangent vector `v` (`∑ j, v_j = 0`), and is the
strict global minimizer of `redundancyTension` on `∑ j, a_j = 1`. -/
theorem kroneckerMidpoint_stationary_and_unique_global_min {k : ℕ} (hk : k ≠ 0) :
    (∑ j : Fin k, kroneckerMidpoint k j = 1) ∧
    (redundancyTension (kroneckerMidpoint k) = (k : ℝ)⁻¹) ∧
    (∀ v : Fin k → ℝ, ∑ j : Fin k, v j = 0 →
      ∑ j : Fin k, (2 * kroneckerMidpoint k j) * v j = 0) ∧
    (∀ a : Fin k → ℝ, ∑ j : Fin k, a j = 1 → a ≠ kroneckerMidpoint k →
      (k : ℝ)⁻¹ < redundancyTension a) := by
  have hk_ne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk
  have hsum_mid : ∑ j : Fin k, kroneckerMidpoint k j = 1 := by
    dsimp [kroneckerMidpoint]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_inv_cancel₀ hk_ne]
  have hτ_mid : redundancyTension (kroneckerMidpoint k) = (k : ℝ)⁻¹ := by
    dsimp [redundancyTension]
    rw [cancellationTension_eq_floor_add_dist_sq hk (kroneckerMidpoint k) hsum_mid]
    simp [kroneckerMidpoint]
  refine ⟨hsum_mid, hτ_mid, ?_, ?_⟩
  · intro v hv
    dsimp [kroneckerMidpoint]
    rw [← Finset.mul_sum, hv, mul_zero]
  · intro a hsum hne
    dsimp [redundancyTension]
    linarith [(cancellationTension_grad_inner_radial hk a hsum).1,
      cancellationTension_grad_inner_radial_pos hk a hsum hne]

/-- One-step scalar second-moment Rayleigh amplification along an incoming block mode of mean
curvature `lam_w` and batch curvature variance `var_w`. -/
abbrev ccFiberSecondMomentRayleigh {k : ℕ} (a : Fin k → ℝ) (η lam_w var_w : ℝ) : ℝ :=
  (1 - η * redundancyTension a * lam_w) ^ 2 + η ^ 2 * (redundancyTension a) ^ 2 * var_w

/-- **Theorem I.2(b)(iii) (CC-Fiber Second-Moment Rayleigh Instability)**:
Exact identity for `ccFiberSecondMomentRayleigh a η lam_w var_w - 1` and strict instability (`> 1`)
whenever `(2 * lam_w) / (η * (lam_w ^ 2 + var_w)) < redundancyTension a` (and in particular whenever
`2 / (η * lam_w) < redundancyTension a`). -/
theorem cc_fiber_second_moment_rayleigh_instability {k : ℕ} (a : Fin k → ℝ)
    {η lam_w var_w : ℝ} (hη : 0 < η) (hlam : 0 < lam_w) (hvar : 0 ≤ var_w) :
    ((1 - η * redundancyTension a * lam_w) ^ 2 +
        η ^ 2 * (redundancyTension a) ^ 2 * var_w - 1 =
      η * redundancyTension a *
        (η * redundancyTension a * (lam_w ^ 2 + var_w) - 2 * lam_w)) ∧
    ((2 * lam_w) / (η * (lam_w ^ 2 + var_w)) < redundancyTension a →
      1 < (1 - η * redundancyTension a * lam_w) ^ 2 +
        η ^ 2 * (redundancyTension a) ^ 2 * var_w) ∧
    (2 / (η * lam_w) < redundancyTension a →
      1 < (1 - η * redundancyTension a * lam_w) ^ 2 +
        η ^ 2 * (redundancyTension a) ^ 2 * var_w) := by
  have hid :
      (1 - η * redundancyTension a * lam_w) ^ 2 +
          η ^ 2 * (redundancyTension a) ^ 2 * var_w - 1 =
        η * redundancyTension a *
          (η * redundancyTension a * (lam_w ^ 2 + var_w) - 2 * lam_w) := by
    ring
  have hden_pos : 0 < η * (lam_w ^ 2 + var_w) :=
    mul_pos hη (add_pos_of_pos_of_nonneg (sq_pos_of_pos hlam) hvar)
  have hinst : (2 * lam_w) / (η * (lam_w ^ 2 + var_w)) < redundancyTension a →
      1 < (1 - η * redundancyTension a * lam_w) ^ 2 +
        η ^ 2 * (redundancyTension a) ^ 2 * var_w := by
    intro hcrit
    have hτ_pos : 0 < redundancyTension a := (div_pos (by linarith) hden_pos).trans hcrit
    have hnum : 2 * lam_w < redundancyTension a * (η * (lam_w ^ 2 + var_w)) :=
      (div_lt_iff₀ hden_pos).mp hcrit
    have hfac_pos : 0 < η * redundancyTension a *
        (η * redundancyTension a * (lam_w ^ 2 + var_w) - 2 * lam_w) :=
      mul_pos (mul_pos hη hτ_pos) (by linarith)
    linarith [hid, hfac_pos]
  refine ⟨hid, hinst, ?_⟩
  intro hcrit2
  have hle : (2 * lam_w) / (η * (lam_w ^ 2 + var_w)) ≤ 2 / (η * lam_w) := by
    rw [div_le_div_iff₀ hden_pos (mul_pos hη hlam)]
    nlinarith [mul_nonneg hη.le hvar]
  exact hinst (hle.trans_lt hcrit2)

end
end
end Paper.CoherentFitting
