module

public import Paper.Math.Splitting.TimescaleSeparation
public import Paper.Math.Splitting.TubularClosure
public import Paper.Derived.ConservationBreaking
import Mathlib.Tactic

/-!
# Paper.Derived.FrameSensitivityBridge — Theorem I.3 (CC-Fiber Cross-Section, Zero-Clone Frame Gap, & Orthogonal `stableRank` Bridge)

Self-contained Layer-2 formalization of all three parts of **Theorem I.3** (ZERO imports from
`Paper.Assumptions.*`):
1. **Part (a) — CC-Fiber Cross-Section & `stableRank` Cancellation**:
   - `cc_fiber_frob_norm_sq`: `∑ j, ‖a_j • J_eff‖_F² = τ_k(a) * ‖J_eff‖_F²`.
   - `cc_fiber_opNorm_eq` & `cc_fiber_stableRank_eq`: `‖J_W‖_op = √τ_k(a) * ‖J_eff‖_op` and
     `stableRank(J_W) = stableRank(J_eff)` (exact cancellation of `‖a‖² = τ_k(a)`).
2. **Part (b) — Zero-Clone Continuous-Frame Sensitivity Gap**:
   - Explicit 4-vector frame `frame4 = {(1,0,1), (-1,0,1), (0,1,1), (0,-1,1)}` in `ℝ³`.
   - `frame4_pairwise_cosine_le_half` & `frame4_pairwise_cosine_lt_085`: all 6 distinct pairs
     satisfy `|⟪w_i, w_j⟫| / (‖w_i‖ * ‖w_j‖) ≤ 1/2 < 85/100`.
   - `frame4ReluNet_eq_coord2_on_cone`: readout `a(t) = (1/2 + t, 1/2 + t, -t, -t)` preserves
     the exact ReLU function `x ↦ x₃` on the open cone `{|x₁| < x₃ ∧ |x₂| < x₃}`.
   - `frame4_sensitivity_ratio` & `frame4_sensitivity_exceeds_any_kappa`: sensitivity ratio
     `1/2 + 2t + 4t²` exceeds any given `κ_cancel : ℝ` for explicit `t`.
3. **Part (c) — Orthogonal Decomposition `stableRank` Confinement & Memorization Blowup**:
   - `orthogonal_decomp_stableRank_le`: for `J = J_par + J_perp` with orthogonal columns and
     `rank(J_par) ≤ r`, `stableRank(J) ≤ r + ‖J_perp‖_F² / ‖J_par‖_op²`.
   - `orthogonal_cols_stableRank_ge`: for `n_mem` columns with `μ₀ ≤ ‖v_i‖` and operator norm
     `≤ Λ_max`, `n_mem * μ₀² / Λ_max² ≤ stableRank(v)`.
-/

namespace Paper.CoherentFitting

open Paper.Ch5
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Theorem I.3(a) — CC-Fiber Cross-Section & `stableRank` Cancellation -/

/-- Flattened column family `J_W (j, ℓ) := a j • J_eff ℓ` indexed by `Fin (k * d)`. -/
def ccStackedCols {k d : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (a : Fin k → ℝ) (J_eff : Fin d → E) : Fin (k * d) → E :=
  fun idx =>
    let p := finProdFinEquiv.symm idx
    a p.1 • J_eff p.2

/-- **Theorem I.3(a) (Frobenius Norm Scaling on CC Fibers)**:
`∑ j, ‖a_j • J_eff‖_F² = τ_k(a) * ‖J_eff‖_F²`. -/
theorem cc_fiber_block_frob_norm_sq {k d : ℕ} {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (a : Fin k → ℝ) (J_eff : Fin d → E) :
    ∑ j : Fin k, colFrobNormSq (fun ℓ => a j • J_eff ℓ) =
      cancellationTension a * colFrobNormSq J_eff := by
  unfold colFrobNormSq cancellationTension
  have hinner : ∀ j : Fin k,
      ∑ ℓ : Fin d, ‖a j • J_eff ℓ‖ ^ 2 = a j ^ 2 * ∑ ℓ : Fin d, ‖J_eff ℓ‖ ^ 2 := fun j => by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun ℓ _ => ?_
    rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  simp_rw [hinner, ← Finset.sum_mul]

/-- Flattened Frobenius norm scaling: `‖J_W‖_F² = τ_k(a) * ‖J_eff‖_F²`. -/
theorem cc_fiber_frob_norm_sq {k d : ℕ} {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (a : Fin k → ℝ) (J_eff : Fin d → E) :
    colFrobNormSq (ccStackedCols a J_eff) = cancellationTension a * colFrobNormSq J_eff := by
  rw [← cc_fiber_block_frob_norm_sq a J_eff]
  unfold colFrobNormSq ccStackedCols
  rw [← Equiv.sum_comp finProdFinEquiv, Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun ℓ _ => ?_
  simp only [Equiv.symm_apply_apply]

/-- **Theorem I.3(a) (Operator Norm Scaling on CC Fibers)**:
`‖J_W‖_op = √τ_k(a) * ‖J_eff‖_op`. -/
theorem cc_fiber_opNorm_eq {k d : ℕ} {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (a : Fin k → ℝ) (J_eff : Fin d → E) :
    ‖colLinMap (ccStackedCols a J_eff)‖ =
      Real.sqrt (cancellationTension a) * ‖colLinMap J_eff‖ := by
  have hτ_nn : 0 ≤ cancellationTension a := cancellationTension_nonneg a
  apply le_antisymm
  · -- Upper bound: `‖colLinMap (ccStackedCols a J_eff)‖ ≤ √τ_k(a) * ‖colLinMap J_eff‖`
    refine ContinuousLinearMap.opNorm_le_bound _ (by positivity) fun α => ?_
    let β : EuclideanSpace ℝ (Fin d) :=
      WithLp.toLp 2 (fun ℓ => ∑ j : Fin k, a j * α (finProdFinEquiv (j, ℓ)))
    have hmap : colLinMap (ccStackedCols a J_eff) α = colLinMap J_eff β := by
      change ∑ idx : Fin (k * d), α idx • ccStackedCols a J_eff idx =
        ∑ ℓ : Fin d, β ℓ • J_eff ℓ
      rw [← Equiv.sum_comp finProdFinEquiv, Fintype.sum_prod_type, Finset.sum_comm]
      refine Finset.sum_congr rfl fun ℓ _ => ?_
      simp only [ccStackedCols, Equiv.symm_apply_apply]
      change ∑ j : Fin k, α (finProdFinEquiv (j, ℓ)) • (a j • J_eff ℓ) =
        (∑ j : Fin k, a j * α (finProdFinEquiv (j, ℓ))) • J_eff ℓ
      rw [Finset.sum_smul]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [smul_smul]; congr 1; ring
    have hβ_sq : ‖β‖ ^ 2 ≤ cancellationTension a * ‖α‖ ^ 2 := by
      have hβ_eq : ‖β‖ ^ 2 = ∑ ℓ : Fin d, (∑ j : Fin k, a j * α (finProdFinEquiv (j, ℓ))) ^ 2 := by
        rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]
        refine Finset.sum_congr rfl fun ℓ _ => by
          change β ℓ * β ℓ = _; rw [sq]
      have hα_eq : ‖α‖ ^ 2 = ∑ ℓ : Fin d, ∑ j : Fin k, α (finProdFinEquiv (j, ℓ)) ^ 2 := by
        rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply, ← Equiv.sum_comp finProdFinEquiv,
          Fintype.sum_prod_type, Finset.sum_comm]
        refine Finset.sum_congr rfl fun ℓ _ => Finset.sum_congr rfl fun j _ => by
          change α (finProdFinEquiv (j, ℓ)) * α (finProdFinEquiv (j, ℓ)) = _; exact (sq _).symm
      rw [hβ_eq, hα_eq, Finset.mul_sum]
      refine Finset.sum_le_sum fun ℓ _ => ?_
      exact Finset.sum_mul_sq_le_sq_mul_sq Finset.univ a (fun j => α (finProdFinEquiv (j, ℓ)))
    have hβ_le : ‖β‖ ≤ Real.sqrt (cancellationTension a) * ‖α‖ := by
      have hsq : ‖β‖ ^ 2 ≤ (Real.sqrt (cancellationTension a) * ‖α‖) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hτ_nn]
        exact hβ_sq
      nlinarith [norm_nonneg β, mul_nonneg (Real.sqrt_nonneg (cancellationTension a)) (norm_nonneg α)]
    calc ‖colLinMap (ccStackedCols a J_eff) α‖
        = ‖colLinMap J_eff β‖ := by rw [hmap]
      _ ≤ ‖colLinMap J_eff‖ * ‖β‖ := (colLinMap J_eff).le_opNorm β
      _ ≤ ‖colLinMap J_eff‖ * (Real.sqrt (cancellationTension a) * ‖α‖) :=
          mul_le_mul_of_nonneg_left hβ_le (norm_nonneg _)
      _ = Real.sqrt (cancellationTension a) * ‖colLinMap J_eff‖ * ‖α‖ := by ring
  · -- Lower bound: `√τ_k(a) * ‖colLinMap J_eff‖ ≤ ‖colLinMap (ccStackedCols a J_eff)‖`
    rcases eq_or_lt_of_le hτ_nn with hτ0 | hτ_pos
    · rw [← hτ0, Real.sqrt_zero, zero_mul]; exact norm_nonneg _
    · have hsqrt_pos : 0 < Real.sqrt (cancellationTension a) := Real.sqrt_pos.mpr hτ_pos
      have hle_div : ‖colLinMap J_eff‖ ≤
          ‖colLinMap (ccStackedCols a J_eff)‖ / Real.sqrt (cancellationTension a) := by
        refine ContinuousLinearMap.opNorm_le_bound _ (div_nonneg (norm_nonneg _) hsqrt_pos.le)
          fun u => ?_
        let α : EuclideanSpace ℝ (Fin (k * d)) :=
          WithLp.toLp 2 (fun idx =>
            let p := finProdFinEquiv.symm idx
            a p.1 * u p.2)
        have hα_sq : ‖α‖ ^ 2 = cancellationTension a * ‖u‖ ^ 2 := by
          rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply, ← Equiv.sum_comp finProdFinEquiv,
            Fintype.sum_prod_type]
          have hu_eq : ‖u‖ ^ 2 = ∑ ℓ : Fin d, u ℓ ^ 2 := by
            rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]
            refine Finset.sum_congr rfl fun ℓ _ => by change u ℓ * u ℓ = _; exact (sq _).symm
          rw [hu_eq]
          unfold cancellationTension
          rw [Finset.sum_mul]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun ℓ _ => ?_
          dsimp only [α]
          simp only [Equiv.symm_apply_apply]
          change (a j * u ℓ) * (a j * u ℓ) = a j ^ 2 * u ℓ ^ 2
          ring
        have hα_norm : ‖α‖ = Real.sqrt (cancellationTension a) * ‖u‖ := by
          have hsq : ‖α‖ ^ 2 = (Real.sqrt (cancellationTension a) * ‖u‖) ^ 2 := by
            rw [mul_pow, Real.sq_sqrt hτ_nn, hα_sq]
          nlinarith [norm_nonneg α, mul_nonneg hsqrt_pos.le (norm_nonneg u)]
        have hmap : colLinMap (ccStackedCols a J_eff) α =
            cancellationTension a • colLinMap J_eff u := by
          change ∑ idx : Fin (k * d), α idx • ccStackedCols a J_eff idx =
            cancellationTension a • ∑ ℓ : Fin d, u ℓ • J_eff ℓ
          rw [← Equiv.sum_comp finProdFinEquiv, Fintype.sum_prod_type, Finset.sum_comm,
            Finset.smul_sum]
          refine Finset.sum_congr rfl fun ℓ _ => ?_
          dsimp only [α, ccStackedCols, cancellationTension]
          simp only [Equiv.symm_apply_apply]
          change ∑ j : Fin k, (a j * u ℓ) • (a j • J_eff ℓ) =
            (∑ j : Fin k, a j ^ 2) • (u ℓ • J_eff ℓ)
          rw [smul_smul, Finset.sum_mul, Finset.sum_smul]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [smul_smul]; congr 1; ring
        have hbound := (colLinMap (ccStackedCols a J_eff)).le_opNorm α
        rw [hmap, hα_norm, norm_smul, Real.norm_eq_abs, abs_of_pos hτ_pos] at hbound
        have hstep_mul : Real.sqrt (cancellationTension a) *
            (Real.sqrt (cancellationTension a) * ‖colLinMap J_eff u‖) ≤
            Real.sqrt (cancellationTension a) *
              (‖colLinMap (ccStackedCols a J_eff)‖ * ‖u‖) := by
          rw [← mul_assoc, Real.mul_self_sqrt hτ_nn]
          linarith
        have hstep : Real.sqrt (cancellationTension a) * ‖colLinMap J_eff u‖ ≤
            ‖colLinMap (ccStackedCols a J_eff)‖ * ‖u‖ :=
          le_of_mul_le_mul_left hstep_mul hsqrt_pos
        rw [div_mul_eq_mul_div, le_div_iff₀ hsqrt_pos]
        linarith
      rwa [le_div_iff₀ hsqrt_pos, mul_comm] at hle_div

/-- **Theorem I.3(a) (`stableRank` Cancellation on CC Fibers)**:
Whenever `τ_k(a) ≠ 0` (in particular whenever `a ∈ A_k`), `‖a‖² = τ_k(a)` cancels identically
between Frobenius norm squared and operator norm squared: `stableRank(J_W) = stableRank(J_eff)`. -/
theorem cc_fiber_stableRank_eq {k d : ℕ} {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (a : Fin k → ℝ) (J_eff : Fin d → E) (hτ : cancellationTension a ≠ 0) :
    stableRank (ccStackedCols a J_eff) = stableRank J_eff := by
  have hτ_pos : 0 < cancellationTension a :=
    lt_of_le_of_ne (cancellationTension_nonneg a) (Ne.symm hτ)
  have hsqrt_ne : Real.sqrt (cancellationTension a) ≠ 0 := (Real.sqrt_pos.mpr hτ_pos).ne'
  unfold stableRank
  rw [cc_fiber_opNorm_eq, cc_fiber_frob_norm_sq]
  by_cases hJ : ‖colLinMap J_eff‖ = 0
  · simp [hJ]
  · have hprod : Real.sqrt (cancellationTension a) * ‖colLinMap J_eff‖ ≠ 0 :=
      mul_ne_zero hsqrt_ne hJ
    rw [ite_eq_right hprod, ite_eq_right hJ, mul_pow, Real.sq_sqrt hτ_pos.le,
      mul_div_mul_left _ _ hτ]

/-! ## Section 2: Theorem I.3(b) — Zero-Clone Continuous-Frame Sensitivity Gap -/

/-- Explicit 4-vector frame `{(1,0,1), (-1,0,1), (0,1,1), (0,-1,1)}` in `ℝ³`. -/
def frame4 : Fin 4 → EuclideanSpace ℝ (Fin 3)
  | ⟨0, _⟩ => WithLp.toLp 2 ![(1 : ℝ), 0, 1]
  | ⟨1, _⟩ => WithLp.toLp 2 ![(-1 : ℝ), 0, 1]
  | ⟨2, _⟩ => WithLp.toLp 2 ![(0 : ℝ), 1, 1]
  | ⟨3, _⟩ => WithLp.toLp 2 ![(0 : ℝ), -1, 1]

lemma frame4_norm_sq (i : Fin 4) : ‖frame4 i‖ ^ 2 = 2 := by
  rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply, Fin.sum_univ_three]
  fin_cases i <;> dsimp [frame4] <;> norm_num

lemma frame4_norm (i : Fin 4) : ‖frame4 i‖ = Real.sqrt 2 := by
  have h := frame4_norm_sq i
  have hnn : 0 ≤ ‖frame4 i‖ := norm_nonneg _
  rw [← Real.sqrt_sq hnn, h]

/-- **Theorem I.3(b) (Zero-Clone Pairwise Cosine Bound)**:
All 6 distinct pairs of `frame4` satisfy `|⟪w_i, w_j⟫| / (‖w_i‖ * ‖w_j‖) ≤ 1 / 2`. -/
theorem frame4_pairwise_cosine_le_half (i j : Fin 4) (hij : i ≠ j) :
    |inner ℝ (frame4 i) (frame4 j)| / (‖frame4 i‖ * ‖frame4 j‖) ≤ 1 / 2 := by
  rw [frame4_norm i, frame4_norm j, Real.mul_self_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
  have hinner : ∀ a b : Fin 4, a ≠ b → |inner ℝ (frame4 a) (frame4 b)| ≤ 1 := by
    intro a b hab
    fin_cases a <;> fin_cases b <;> try exact absurd rfl hab
    all_goals
      rw [PiLp.inner_apply, Fin.sum_univ_three]
      dsimp [frame4]
      norm_num
  have h1 := hinner i j hij
  linarith

/-- Corollary: every distinct pair in `frame4` has cosine strictly below `0.85` (`85 / 100`). -/
theorem frame4_pairwise_cosine_lt_085 (i j : Fin 4) (hij : i ≠ j) :
    |inner ℝ (frame4 i) (frame4 j)| / (‖frame4 i‖ * ‖frame4 j‖) < 85 / 100 :=
  lt_of_le_of_lt (frame4_pairwise_cosine_le_half i j hij) (by norm_num)

/-- Opposite-sign readout family `a(t) = (1/2 + t, 1/2 + t, -t, -t)`. -/
def frame4Readout (t : ℝ) : Fin 4 → ℝ
  | ⟨0, _⟩ => 1 / 2 + t
  | ⟨1, _⟩ => 1 / 2 + t
  | ⟨2, _⟩ => -t
  | ⟨3, _⟩ => -t

/-- 4-unit ReLU network `x ↦ ∑ j, a_j(t) * ReLU(⟪w_j, x⟫)` built from `frame4`. -/
def frame4ReluNet (t : ℝ) (x : EuclideanSpace ℝ (Fin 3)) : ℝ :=
  ∑ j : Fin 4, frame4Readout t j * max 0 (inner ℝ (frame4 j) x)

/-- Open active cone `C := {x ∈ ℝ³ : |x₁| < x₃ ∧ |x₂| < x₃}` on which all 4 frame units are active. -/
def frame4OpenCone (x : EuclideanSpace ℝ (Fin 3)) : Prop :=
  |x 0| < x 2 ∧ |x 1| < x 2

/-- **Theorem I.3(b) (Exact ReLU Function Preservation on the Open Cone)**:
For every `t ∈ ℝ` and every `x` in the open cone `frame4OpenCone x`,
`frame4ReluNet t x = x 2` (identical to the minimal 1-unit network `ReLU(⟪e₃, x⟫)`). -/
theorem frame4ReluNet_eq_coord2_on_cone (t : ℝ) (x : EuclideanSpace ℝ (Fin 3))
    (hx : frame4OpenCone x) :
    frame4ReluNet t x = x 2 := by
  have hx0 : -x 2 < x 0 ∧ x 0 < x 2 := abs_lt.mp hx.1
  have hx1 : -x 2 < x 1 ∧ x 1 < x 2 := abs_lt.mp hx.2
  have h0 : inner ℝ (frame4 0) x = x 0 + x 2 := by
    rw [PiLp.inner_apply, Fin.sum_univ_three]
    dsimp [frame4]; simp only [starRingEnd_apply, star_trivial]; ring
  have h1 : inner ℝ (frame4 1) x = -x 0 + x 2 := by
    rw [PiLp.inner_apply, Fin.sum_univ_three]
    dsimp [frame4]; simp only [starRingEnd_apply, star_trivial]; ring
  have h2 : inner ℝ (frame4 2) x = x 1 + x 2 := by
    rw [PiLp.inner_apply, Fin.sum_univ_three]
    dsimp [frame4]; simp only [starRingEnd_apply, star_trivial]; ring
  have h3 : inner ℝ (frame4 3) x = -x 1 + x 2 := by
    rw [PiLp.inner_apply, Fin.sum_univ_three]
    dsimp [frame4]; simp only [starRingEnd_apply, star_trivial]; ring
  unfold frame4ReluNet
  rw [Fin.sum_univ_four, h0, h1, h2, h3]
  rw [max_eq_right (by linarith : (0 : ℝ) ≤ x 0 + x 2),
    max_eq_right (by linarith : (0 : ℝ) ≤ -x 0 + x 2),
    max_eq_right (by linarith : (0 : ℝ) ≤ x 1 + x 2),
    max_eq_right (by linarith : (0 : ℝ) ≤ -x 1 + x 2)]
  dsimp [frame4Readout]
  ring

/-- **Theorem I.3(b) (Exact Sensitivity Ratio Formula)**:
`∑ j, a_j(t)² = 1/2 + 2t + 4t²`, and the ReLU first-layer data Jacobian squared Frobenius norm
on any dataset `X` in the open cone scales by `1/2 + 2t + 4t²`. -/
theorem frame4_sensitivity_ratio {n : ℕ} (t : ℝ) (X : Fin n → EuclideanSpace ℝ (Fin 3)) :
    (∑ j : Fin 4, (frame4Readout t j) ^ 2 = 1 / 2 + 2 * t + 4 * t ^ 2) ∧
    (∑ u : Fin n, ∑ j : Fin 4, ‖(frame4Readout t j) • X u‖ ^ 2 =
      (1 / 2 + 2 * t + 4 * t ^ 2) * ∑ u : Fin n, ‖X u‖ ^ 2) := by
  have hsum : ∑ j : Fin 4, (frame4Readout t j) ^ 2 = 1 / 2 + 2 * t + 4 * t ^ 2 := by
    rw [Fin.sum_univ_four]; dsimp [frame4Readout]; ring
  refine ⟨hsum, ?_⟩
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun u _ => ?_
  have hterm : ∀ j : Fin 4, ‖(frame4Readout t j) • X u‖ ^ 2 =
      (frame4Readout t j) ^ 2 * ‖X u‖ ^ 2 := fun j => by
    rw [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
  simp_rw [hterm, ← Finset.sum_mul, hsum]

/-- **Theorem I.3(b) (Unbounded Sensitivity Amplification)**:
For any target amplification `κ_cancel : ℝ`, choosing `t := max 0 κ_cancel + 1` gives
`κ_cancel < 1/2 + 2t + 4t²`, while preserving `frame4ReluNet t x = x 2` on `frame4OpenCone`
and maintaining pairwise cosines `≤ 1/2 < 0.85`. -/
theorem frame4_sensitivity_exceeds_any_kappa (κ_cancel : ℝ) :
    let t : ℝ := max 0 κ_cancel + 1
    κ_cancel < ∑ j : Fin 4, (frame4Readout t j) ^ 2 := by
  intro t
  have hratio : ∑ j : Fin 4, (frame4Readout t j) ^ 2 = 1 / 2 + 2 * t + 4 * t ^ 2 := by
    rw [Fin.sum_univ_four]; dsimp [frame4Readout]; ring
  rw [hratio]
  have ht0 : 0 ≤ max 0 κ_cancel := le_max_left 0 κ_cancel
  have htκ : κ_cancel ≤ max 0 κ_cancel := le_max_right 0 κ_cancel
  dsimp only [t]
  nlinarith

/-! ## Section 3: Theorem I.3(c) — Orthogonal Decomposition `stableRank` Confinement & Blowup -/

/-- **Theorem I.3(c) (Clean-Tube `stableRank` Confinement)**:
For `J = J_par + J_perp` with orthogonal columns (`∀ u v, ⟪J_par u, J_perp v⟫ = 0`),
`rank(J_par) ≤ r`, and `‖J_par‖_op > 0`,
`stableRank(J) ≤ r + ‖J_perp‖_F² / ‖J_par‖_op²`. -/
theorem orthogonal_decomp_stableRank_le {q r : ℕ} {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (J J_par J_perp : Fin q → E)
    (hdecomp : ∀ j : Fin q, J j = J_par j + J_perp j)
    (horth : ∀ u v : Fin q, inner ℝ (J_par u) (J_perp v) = 0)
    (hrank : Module.finrank ℝ (Submodule.span ℝ (Set.range J_par)) ≤ r)
    (hop_pos : 0 < ‖colLinMap J_par‖) :
    stableRank J ≤ (r : ℝ) + colFrobNormSq J_perp / ‖colLinMap J_par‖ ^ 2 := by
  let S : Submodule ℝ E := Submodule.span ℝ (Set.range J_par)
  have : FiniteDimensional ℝ S := FiniteDimensional.span_of_finite ℝ (Set.finite_range J_par)
  have hpar : ∀ j : Fin q, J_par j ∈ S := fun j => Submodule.subset_span ⟨j, rfl⟩
  have hperp : ∀ j : Fin q, ∀ s ∈ S, inner ℝ s (J_perp j) = 0 := by
    intro j s hs
    refine Submodule.span_induction ?_ ?_ ?_ ?_ hs
    · rintro _ ⟨u, rfl⟩; exact horth u j
    · exact inner_zero_left _
    · intro x y _ _ hx hy; rw [inner_add_left, hx, hy, add_zero]
    · intro c x _ hx; rw [inner_smul_left, hx, mul_zero]
  have hcap := (bridge5_lemma3_perturbed_stable_rank_cap J J_par J_perp S
    hdecomp hpar hperp hop_pos).2.2
  have hrcast : (Module.finrank ℝ S : ℝ) ≤ (r : ℝ) := Nat.cast_le.mpr hrank
  linarith

/-- **Theorem I.3(c) (Memorization Blowup Lower Bound on `stableRank`)**:
If `v : Fin n_mem → E` has `n_mem ≥ 1` pairwise orthogonal columns with `μ₀ ≤ ‖v i‖` (`μ₀ > 0`)
and operator norm `‖colLinMap v‖ ≤ Λ_max`, then `n_mem * μ₀² / Λ_max² ≤ stableRank(v)`. -/
theorem orthogonal_cols_stableRank_ge {n_mem : ℕ} {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (v : Fin n_mem → E) (hn : 0 < n_mem) {μ₀ Λ_max : ℝ}
    (hμ : 0 < μ₀)
    (_horth : ∀ i j : Fin n_mem, i ≠ j → inner ℝ (v i) (v j) = 0)
    (hcol : ∀ i : Fin n_mem, μ₀ ≤ ‖v i‖)
    (hop : ‖colLinMap v‖ ≤ Λ_max) :
    (n_mem : ℝ) * μ₀ ^ 2 / Λ_max ^ 2 ≤ stableRank v := by
  let i₀ : Fin n_mem := ⟨0, hn⟩
  let e₀ : EuclideanSpace ℝ (Fin n_mem) := WithLp.toLp 2 (Pi.single i₀ (1 : ℝ))
  have he₀_norm : ‖e₀‖ = 1 := by
    have hsq : ‖e₀‖ ^ 2 = 1 := by
      rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply, Finset.sum_eq_single i₀]
      · change (Pi.single (M := fun _ => ℝ) i₀ (1 : ℝ) i₀) *
          (Pi.single (M := fun _ => ℝ) i₀ (1 : ℝ) i₀) = 1
        simp
      · intro j _ hj
        change (Pi.single (M := fun _ => ℝ) i₀ (1 : ℝ) j) *
          (Pi.single (M := fun _ => ℝ) i₀ (1 : ℝ) j) = 0
        simp [Pi.single_eq_of_ne hj]
      · intro hi; exact absurd (Finset.mem_univ i₀) hi
    nlinarith [norm_nonneg e₀]
  have hcol_e₀ : colLinMap v e₀ = v i₀ := by
    change ∑ j : Fin n_mem, e₀ j • v j = v i₀
    rw [Finset.sum_eq_single i₀]
    · change (Pi.single (M := fun _ => ℝ) i₀ (1 : ℝ) i₀) • v i₀ = v i₀; simp
    · intro j _ hj
      change (Pi.single (M := fun _ => ℝ) i₀ (1 : ℝ) j) • v j = 0
      simp [Pi.single_eq_of_ne hj]
    · intro hi; exact absurd (Finset.mem_univ i₀) hi
  have hop_ge_μ : μ₀ ≤ ‖colLinMap v‖ := by
    have hle := (colLinMap v).le_opNorm e₀
    rw [hcol_e₀, he₀_norm, mul_one] at hle
    exact (hcol i₀).trans hle
  have hop_pos : 0 < ‖colLinMap v‖ := lt_of_lt_of_le hμ hop_ge_μ
  have hΛ_pos : 0 < Λ_max := lt_of_lt_of_le hop_pos hop
  have hfrob : (n_mem : ℝ) * μ₀ ^ 2 ≤ colFrobNormSq v := by
    unfold colFrobNormSq
    calc (n_mem : ℝ) * μ₀ ^ 2
        = ∑ _i : Fin n_mem, μ₀ ^ 2 := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ ≤ ∑ i : Fin n_mem, ‖v i‖ ^ 2 :=
          Finset.sum_le_sum fun i _ => pow_le_pow_left₀ hμ.le (hcol i) 2
  unfold stableRank
  rw [ite_eq_right hop_pos.ne']
  have hsq_pos : 0 < ‖colLinMap v‖ ^ 2 := sq_pos_of_pos hop_pos
  have hsq_le : ‖colLinMap v‖ ^ 2 ≤ Λ_max ^ 2 := pow_le_pow_left₀ hop_pos.le hop 2
  have hnum_nn : 0 ≤ (n_mem : ℝ) * μ₀ ^ 2 := by positivity
  calc (n_mem : ℝ) * μ₀ ^ 2 / Λ_max ^ 2
      ≤ (n_mem : ℝ) * μ₀ ^ 2 / ‖colLinMap v‖ ^ 2 :=
        div_le_div_of_nonneg_left hnum_nn hsq_pos hsq_le
    _ ≤ colFrobNormSq v / ‖colLinMap v‖ ^ 2 :=
        div_le_div_of_nonneg_right hfrob hsq_pos.le

end
end
end Paper.CoherentFitting
