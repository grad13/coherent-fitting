module

public import Paper.Derived.ConservationBreaking
public import Paper.Witnesses.Common.NonDegenerateWitnessGateV2
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic

/-!
# Paper.Witnesses.TanhInterpolationFiber.Main — Corollary II.3 (Compact tanh CC-Fiber Dissipation Witness)

Self-contained formalization of **Corollary II.3**:
1. Balanced `n = 128`, `m_b = 32 = n / 4`, `d = 1`, `C = 2` dataset (`p_min = 1/2`, `ρ = 31/64 > 0`):
   `x = +1` has `33` (`y = +1`) & `31` (`y = -1`); `x = -1` has `33` (`y = -1`) & `31` (`y = +1`).
2. Exact rational values at `w* = (1/2) log 3`, `f* = log(33/31)`, `c* = 2 f*`:
   `tanh w* = 1/2`, `sech² w* = 3/4`, `σ(f*) = 33/64`, `σ(-f*) = 31/64`.
3. Exact stationarity `ḡ(θ) = 0` on the CC fiber `a₁ + a₂ = c*` (permanent `η → 0` freezing,
   including `τ₂ > 8` at `a₁ = 1/2, a₂ = c* - 1/2`).
4. Exact rank-1 `Σ_g = H̄ = (1023/4096) v vᵀ`, closed forms of `V_IGR` and `Φ_cov = Tr(H̄ Σ_g)`,
   and strictly restoring fiber-tangent dissipation toward `τ₂ = 1/2`.
5. Type-level `NonDegenerateWitnessGate_v2` and positive-measure open box (`|y_i f_θ(x_i)| < 1/10`).
-/

namespace Paper.Witnesses.TanhInterpolationFiber

open scoped BigOperators
open Paper.CoherentFitting Paper.Witnesses.Common

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Concrete Dataset (`d = 1, C = 2, n = 128, m_b = 32`) -/

def datasetX (i : Fin 128) : ℝ := if i.val < 64 then 1 else -1

def datasetY (i : Fin 128) : ℝ :=
  if i.val < 33 then 1 else if i.val < 64 then -1 else if i.val < 97 then -1 else 1

private def S0 : Finset (Fin 128) := Finset.univ.filter fun i => i.val < 33
private def S1 : Finset (Fin 128) := Finset.univ.filter fun i => 33 ≤ i.val ∧ i.val < 64
private def S2 : Finset (Fin 128) := Finset.univ.filter fun i => 64 ≤ i.val ∧ i.val < 97
private def S3 : Finset (Fin 128) := Finset.univ.filter fun i => 97 ≤ i.val

private lemma card_S0 : S0.card = 33 := by decide
private lemma card_S1 : S1.card = 31 := by decide
private lemma card_S2 : S2.card = 33 := by decide
private lemma card_S3 : S3.card = 31 := by decide
private lemma S0123_union : ((S0 ∪ S1) ∪ S2) ∪ S3 = Finset.univ := by
  ext i; simp only [S0, S1, S2, S3, Finset.mem_union, Finset.mem_filter, Finset.mem_univ,
    true_and, iff_true]; omega

/-- Exact 4-group summation identity over the 128-sample dataset. -/
theorem sum_dataset (F : ℝ → ℝ → ℝ) :
    ∑ i : Fin 128, F (datasetX i) (datasetY i) =
      33 * F 1 1 + 31 * F 1 (-1) + 33 * F (-1) (-1) + 31 * F (-1) 1 := by
  have hd01 : Disjoint S0 S1 := Finset.disjoint_left.mpr fun i h0 h1 => by
    simp only [S0, S1, Finset.mem_filter, Finset.mem_univ, true_and] at h0 h1; omega
  have hd012 : Disjoint (S0 ∪ S1) S2 := Finset.disjoint_left.mpr fun i h01 h2 => by
    simp only [S0, S1, S2, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and] at h01 h2; omega
  have hd0123 : Disjoint ((S0 ∪ S1) ∪ S2) S3 := Finset.disjoint_left.mpr fun i h012 h3 => by
    simp only [S0, S1, S2, S3, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and] at h012 h3; omega
  rw [← S0123_union, Finset.sum_union hd0123, Finset.sum_union hd012, Finset.sum_union hd01]
  have h0 : ∑ i ∈ S0, F (datasetX i) (datasetY i) = 33 * F 1 1 := by
    rw [Finset.sum_congr rfl (g := fun _ => F 1 1) fun i hi => by
      simp only [S0, Finset.mem_filter, Finset.mem_univ, true_and] at hi
      simp [datasetX, datasetY, hi, show i.val < 64 by omega],
      Finset.sum_const, card_S0, nsmul_eq_mul]; norm_num
  have h1 : ∑ i ∈ S1, F (datasetX i) (datasetY i) = 31 * F 1 (-1) := by
    rw [Finset.sum_congr rfl (g := fun _ => F 1 (-1)) fun i hi => by
      simp only [S1, Finset.mem_filter, Finset.mem_univ, true_and] at hi
      simp [datasetX, datasetY, hi.2, show ¬ i.val < 33 by omega],
      Finset.sum_const, card_S1, nsmul_eq_mul]; norm_num
  have h2 : ∑ i ∈ S2, F (datasetX i) (datasetY i) = 33 * F (-1) (-1) := by
    rw [Finset.sum_congr rfl (g := fun _ => F (-1) (-1)) fun i hi => by
      simp only [S2, Finset.mem_filter, Finset.mem_univ, true_and] at hi
      simp [datasetX, datasetY, hi.2, show ¬ i.val < 64 by omega, show ¬ i.val < 33 by omega],
      Finset.sum_const, card_S2, nsmul_eq_mul]; norm_num
  have h3 : ∑ i ∈ S3, F (datasetX i) (datasetY i) = 31 * F (-1) 1 := by
    rw [Finset.sum_congr rfl (g := fun _ => F (-1) 1) fun i hi => by
      simp only [S3, Finset.mem_filter, Finset.mem_univ, true_and] at hi
      simp [datasetX, datasetY, show ¬ i.val < 97 by omega, show ¬ i.val < 64 by omega, show ¬ i.val < 33 by omega],
      Finset.sum_const, card_S3, nsmul_eq_mul]; norm_num
  rw [h0, h1, h2, h3]

/-- Exact class balance (`64` each) and Bayes label-noise count (`62`, so `ρ = 31 / 64`). -/
theorem dataset_counts :
    (Finset.univ.filter fun i : Fin 128 => datasetY i = 1).card = 64 ∧
    (Finset.univ.filter fun i : Fin 128 => datasetY i = -1).card = 64 ∧
    (Finset.univ.filter fun i : Fin 128 => datasetY i ≠ datasetX i).card = 62 := by
  have hd03 : Disjoint S0 S3 := Finset.disjoint_left.mpr fun i h0 h3 => by
    simp only [S0, S3, Finset.mem_filter, Finset.mem_univ, true_and] at h0 h3; omega
  have hd12 : Disjoint S1 S2 := Finset.disjoint_left.mpr fun i h1 h2 => by
    simp only [S1, S2, Finset.mem_filter, Finset.mem_univ, true_and] at h1 h2; omega
  have hd13 : Disjoint S1 S3 := Finset.disjoint_left.mpr fun i h1 h3 => by
    simp only [S1, S3, Finset.mem_filter, Finset.mem_univ, true_and] at h1 h3; omega
  refine ⟨?_, ?_, ?_⟩
  · have h : (Finset.univ.filter fun i : Fin 128 => datasetY i = 1) = S0 ∪ S3 := by
      ext i; simp only [S0, S3, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
      unfold datasetY; split_ifs <;> norm_num <;> omega
    rw [h, Finset.card_union_of_disjoint hd03, card_S0, card_S3]
  · have h : (Finset.univ.filter fun i : Fin 128 => datasetY i = -1) = S1 ∪ S2 := by
      ext i; simp only [S1, S2, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
      unfold datasetY; split_ifs <;> norm_num <;> omega
    rw [h, Finset.card_union_of_disjoint hd12, card_S1, card_S2]
  · have h : (Finset.univ.filter fun i : Fin 128 => datasetY i ≠ datasetX i) = S1 ∪ S3 := by
      ext i; simp only [S1, S3, Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and]
      unfold datasetX datasetY; split_ifs <;> norm_num <;> omega
    rw [h, Finset.card_union_of_disjoint hd13, card_S1, card_S3]

/-! ## Section 2: Exact `tanh(w*) = 1/2`, `sech²(w*) = 3/4`, & Bayes Sigmoid -/

def wStar : ℝ := (1 / 2 : ℝ) * Real.log 3
def fStar : ℝ := Real.log (33 / 31)
def cStar : ℝ := 2 * fStar
def sigmoid (z : ℝ) : ℝ := (1 + Real.exp (-z))⁻¹

theorem tanh_wStar_eq : Real.tanh wStar = (1 / 2 : ℝ) := by
  have hexp_sq : Real.exp wStar ^ 2 = 3 := by
    rw [sq, ← Real.exp_add, show wStar + wStar = Real.log 3 by unfold wStar; ring,
      Real.exp_log (by norm_num : (0 : ℝ) < 3)]
  have hexp_ne : Real.exp wStar ≠ 0 := ne_of_gt (Real.exp_pos wStar)
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, Real.exp_neg]; field_simp; nlinarith
theorem sechSq_wStar_eq : 1 - Real.tanh wStar ^ 2 = (3 / 4 : ℝ) := by rw [tanh_wStar_eq]; norm_num
theorem sigmoid_fStar_eq : sigmoid fStar = (33 / 64 : ℝ) := by
  unfold sigmoid fStar; rw [Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 33 / 31)]; norm_num
theorem sigmoid_neg_fStar_eq : sigmoid (-fStar) = (31 / 64 : ℝ) := by
  unfold sigmoid fStar; rw [neg_neg, Real.exp_log (by norm_num : (0 : ℝ) < 33 / 31)]; norm_num
theorem fStar_pos : 0 < fStar := Real.log_pos (by norm_num : (1 : ℝ) < 33 / 31)
theorem fStar_le_two_div_31 : fStar ≤ (2 / 31 : ℝ) := by
  have h := Real.log_le_sub_one_of_pos (by norm_num : (0 : ℝ) < 33 / 31); unfold fStar; linarith
theorem fStar_lt_one_tenth : fStar < (1 / 10 : ℝ) := by linarith [fStar_le_two_div_31]
theorem cStar_pos : 0 < cStar := by unfold cStar; linarith [fStar_pos]

/-! ## Section 3: 2-Unit `tanh` Network, Exact CC-Fiber Stationarity, & `η → 0` Freezing -/

def netOut (w₁ w₂ a₁ a₂ x : ℝ) : ℝ := a₁ * Real.tanh (w₁ * x) + a₂ * Real.tanh (w₂ * x)
def logisticLoss (f y : ℝ) : ℝ := Real.log (1 + Real.exp (-(y * f)))
def residual (f y : ℝ) : ℝ := sigmoid f - (1 + y) / 2

theorem hasDerivAt_logisticLoss (f y : ℝ) (hy : y = 1 ∨ y = -1) :
    HasDerivAt (fun z => logisticLoss z y) (residual f y) f := by
  have h1 : HasDerivAt (fun z => -(y * z)) (-y) f := by
    have hmul : HasDerivAt (fun z => (-y) * z) (-y) f := by
      simpa using (hasDerivAt_id f).const_mul (-y)
    exact hmul.congr_of_eventuallyEq (Filter.Eventually.of_forall fun z => by ring)
  have h2 : HasDerivAt (fun z => 1 + Real.exp (-(y * z))) (Real.exp (-(y * f)) * (-y)) f := by
    simpa using (Real.hasDerivAt_exp (-(y * f))).comp f h1 |>.const_add 1
  have hpos : 0 < 1 + Real.exp (-(y * f)) := by positivity
  refine (show HasDerivAt (fun z => logisticLoss z y) _ f by
    simpa [logisticLoss] using h2.log (ne_of_gt hpos)).congr_deriv ?_
  unfold residual sigmoid
  rcases hy with rfl | rfl
  · have : (1 : ℝ) + Real.exp (-f) ≠ 0 := by positivity
    field_simp; ring
  · have : (1 : ℝ) + Real.exp f ≠ 0 := by positivity
    have : (1 : ℝ) + Real.exp (-f) ≠ 0 := by positivity
    have he : Real.exp f * Real.exp (-f) = 1 := by rw [← Real.exp_add]; simp
    field_simp
    have hmul : Real.exp f * (1 + Real.exp (-f)) = Real.exp f + 1 := by
      calc Real.exp f * (1 + Real.exp (-f))
          = Real.exp f + Real.exp f * Real.exp (-f) := by ring
        _ = Real.exp f + 1 := by rw [he]
    linarith

theorem netOut_on_fiber {a₁ a₂ : ℝ} (hsum : a₁ + a₂ = cStar) :
    netOut wStar wStar a₁ a₂ 1 = fStar ∧ netOut wStar wStar a₁ a₂ (-1) = -fStar := by
  unfold netOut cStar at *; rw [mul_one, mul_neg_one, Real.tanh_neg, tanh_wStar_eq]; constructor <;> linarith
def sampleGrad (w₁ w₂ a₁ a₂ x y : ℝ) : Fin 4 → ℝ :=
  let r := residual (netOut w₁ w₂ a₁ a₂ x) y
  ![r * a₁ * (1 - Real.tanh (w₁ * x) ^ 2) * x, r * a₂ * (1 - Real.tanh (w₂ * x) ^ 2) * x,
    r * Real.tanh (w₁ * x), r * Real.tanh (w₂ * x)]
def fiberVec (a₁ a₂ : ℝ) : Fin 4 → ℝ := ![(3 / 4 : ℝ) * a₁, (3 / 4 : ℝ) * a₂, (1 / 2 : ℝ), (1 / 2 : ℝ)]
theorem sampleGrad_on_fiber {a₁ a₂ x y : ℝ} (hsum : a₁ + a₂ = cStar) (hx : x = 1 ∨ x = -1) :
    sampleGrad wStar wStar a₁ a₂ x y =
      fun k => (residual (x * fStar) y * x) * fiberVec a₁ a₂ k := by
  have hnet := netOut_on_fiber hsum; ext k
  rcases hx with rfl | rfl
  · fin_cases k <;> simp [sampleGrad, fiberVec, hnet.1, tanh_wStar_eq] <;> ring
  · fin_cases k <;> simp [sampleGrad, fiberVec, hnet.2, tanh_wStar_eq] <;> ring
def fullBatchGrad (w₁ w₂ a₁ a₂ : ℝ) : Fin 4 → ℝ :=
  fun k => (1 / 128 : ℝ) * ∑ i : Fin 128, sampleGrad w₁ w₂ a₁ a₂ (datasetX i) (datasetY i) k

/-- **Corollary II.3 (Exact CC-Fiber Stationarity & `η → 0` Freezing)**:
`ḡ(θ) = 0` on `a₁ + a₂ = c*`, so constant `θ(t) ≡ (w*, w*, a₁, a₂)` solves gradient flow. -/
theorem fullBatchGrad_eq_zero_on_fiber {a₁ a₂ : ℝ} (hsum : a₁ + a₂ = cStar) :
    fullBatchGrad wStar wStar a₁ a₂ = 0 := by
  ext k
  unfold fullBatchGrad
  rw [sum_dataset (fun x y => sampleGrad wStar wStar a₁ a₂ x y k)]
  simp_rw [sampleGrad_on_fiber hsum (Or.inl rfl), sampleGrad_on_fiber hsum (Or.inr rfl)]
  simp only [one_mul, neg_one_mul, residual, sigmoid_fStar_eq, sigmoid_neg_fStar_eq, Pi.zero_apply]
  ring

theorem gradientFlow_frozen_on_fiber {a₁ a₂ : ℝ} (hsum : a₁ + a₂ = cStar) (t : ℝ) :
    HasDerivAt (fun _ : ℝ => (![wStar, wStar, a₁, a₂] : Fin 4 → ℝ))
      (-fullBatchGrad wStar wStar a₁ a₂) t := by
  rw [fullBatchGrad_eq_zero_on_fiber hsum, neg_zero]
  exact hasDerivAt_const t _

/-! ## Section 4: Cancellation Tension `τ₂`, Rank-1 `Σ_g` / `H̄`, & Finite-`η` Dissipation -/

def normalizedTension (a₁ a₂ : ℝ) : ℝ := (a₁ ^ 2 + a₂ ^ 2) / cStar ^ 2
def a1High : ℝ := (1 / 2 : ℝ)
def a2High : ℝ := cStar - (1 / 2 : ℝ)

theorem highTension_on_fiber : a1High + a2High = cStar := by unfold a1High a2High; ring

theorem normalizedTension_eq_floor_add_sq {a₁ a₂ : ℝ} (hsum : a₁ + a₂ = cStar) :
    let u : Fin 2 → ℝ := ![a₁ / cStar, a₂ / cStar]
    (∑ j : Fin 2, u j = 1) ∧
    cancellationTension u = normalizedTension a₁ a₂ ∧
    normalizedTension a₁ a₂ = (1 / 2 : ℝ) + (a₁ - a₂) ^ 2 / (2 * cStar ^ 2) ∧
    (1 / 2 : ℝ) ≤ normalizedTension a₁ a₂ := by
  intro u
  have hc : cStar ≠ 0 := ne_of_gt cStar_pos
  have hu_sum : ∑ j : Fin 2, u j = 1 := by
    rw [Fin.sum_univ_two]; change a₁ / cStar + a₂ / cStar = 1
    rw [← add_div, hsum, div_self hc]
  have hu_tau : cancellationTension u = normalizedTension a₁ a₂ := by
    unfold cancellationTension normalizedTension; rw [Fin.sum_univ_two]
    change (a₁ / cStar) ^ 2 + (a₂ / cStar) ^ 2 = (a₁ ^ 2 + a₂ ^ 2) / cStar ^ 2; field_simp
  have hfloor : normalizedTension a₁ a₂ = (1 / 2 : ℝ) + (a₁ - a₂) ^ 2 / (2 * cStar ^ 2) := by
    unfold normalizedTension
    have halg : 2 * (a₁ ^ 2 + a₂ ^ 2) = (a₁ + a₂) ^ 2 + (a₁ - a₂) ^ 2 := by ring
    rw [hsum] at halg; field_simp; linarith
  exact ⟨hu_sum, hu_tau, hfloor, by rw [hfloor]; linarith [show 0 ≤ (a₁ - a₂) ^ 2 / (2 * cStar ^ 2) by positivity]⟩

theorem highTension_gt_eight : (8 : ℝ) < normalizedTension a1High a2High := by
  unfold normalizedTension a1High
  have hc_pos : 0 < cStar := cStar_pos
  have hc_le : cStar ≤ (4 / 31 : ℝ) := by unfold cStar; linarith [fStar_le_two_div_31]
  have hc_sq : cStar ^ 2 ≤ (16 / 961 : ℝ) := by nlinarith
  rw [lt_div_iff₀ (sq_pos_of_pos hc_pos)]
  nlinarith [sq_nonneg a2High]

def gradCov (a₁ a₂ : ℝ) (j k : Fin 4) : ℝ :=
  (1 / 128 : ℝ) * ∑ i : Fin 128,
    sampleGrad wStar wStar a₁ a₂ (datasetX i) (datasetY i) j *
    sampleGrad wStar wStar a₁ a₂ (datasetX i) (datasetY i) k

def fullHessian (a₁ a₂ : ℝ) (j k : Fin 4) : ℝ :=
  (1 / 128 : ℝ) * ∑ i : Fin 128,
    let f := netOut wStar wStar a₁ a₂ (datasetX i)
    (sigmoid f * (1 - sigmoid f)) * (fiberVec a₁ a₂ j * fiberVec a₁ a₂ k)

theorem residual_variance_eq {a₁ a₂ : ℝ} (hsum : a₁ + a₂ = cStar) :
    (1 / 128 : ℝ) * ∑ i : Fin 128,
      residual (netOut wStar wStar a₁ a₂ (datasetX i)) (datasetY i) ^ 2 = (1023 / 4096 : ℝ) := by
  have hnet := netOut_on_fiber hsum
  rw [sum_dataset (fun x y => residual (netOut wStar wStar a₁ a₂ x) y ^ 2)]
  simp only [hnet.1, hnet.2, residual, sigmoid_fStar_eq, sigmoid_neg_fStar_eq]; norm_num
theorem gradCov_rank_one {a₁ a₂ : ℝ} (hsum : a₁ + a₂ = cStar) (j k : Fin 4) :
    gradCov a₁ a₂ j k = (1023 / 4096 : ℝ) * fiberVec a₁ a₂ j * fiberVec a₁ a₂ k := by
  unfold gradCov
  rw [sum_dataset (fun x y =>
    sampleGrad wStar wStar a₁ a₂ x y j * sampleGrad wStar wStar a₁ a₂ x y k)]
  simp_rw [sampleGrad_on_fiber hsum (Or.inl rfl), sampleGrad_on_fiber hsum (Or.inr rfl)]
  simp only [one_mul, neg_one_mul, residual, sigmoid_fStar_eq, sigmoid_neg_fStar_eq]; ring
theorem fullHessian_rank_one {a₁ a₂ : ℝ} (hsum : a₁ + a₂ = cStar) (j k : Fin 4) :
    fullHessian a₁ a₂ j k = (1023 / 4096 : ℝ) * fiberVec a₁ a₂ j * fiberVec a₁ a₂ k := by
  have hnet := netOut_on_fiber hsum
  unfold fullHessian
  rw [sum_dataset (fun x _ =>
    let f := netOut wStar wStar a₁ a₂ x
    (sigmoid f * (1 - sigmoid f)) * (fiberVec a₁ a₂ j * fiberVec a₁ a₂ k))]
  simp only [hnet.1, hnet.2, sigmoid_fStar_eq, sigmoid_neg_fStar_eq]; ring
theorem fiberVec_norm_sq (a₁ a₂ : ℝ) :
    ∑ k : Fin 4, fiberVec a₁ a₂ k ^ 2 = (1 / 2 : ℝ) + (9 / 16 : ℝ) * (a₁ ^ 2 + a₂ ^ 2) := by
  rw [Fin.sum_univ_four]; simp [fiberVec]; ring
def V_IGR (a₁ a₂ : ℝ) : ℝ := ∑ k : Fin 4, gradCov a₁ a₂ k k
def Phi_cov (a₁ a₂ : ℝ) : ℝ := ∑ j : Fin 4, ∑ k : Fin 4, fullHessian a₁ a₂ j k * gradCov a₁ a₂ k j
theorem V_IGR_eq {a₁ a₂ : ℝ} (hsum : a₁ + a₂ = cStar) :
    V_IGR a₁ a₂ = (1023 / 4096 : ℝ) * ((1 / 2 : ℝ) + (9 / 16 : ℝ) * (a₁ ^ 2 + a₂ ^ 2)) := by
  unfold V_IGR; simp_rw [gradCov_rank_one hsum]
  rw [show ∑ k : Fin 4, (1023 / 4096 : ℝ) * fiberVec a₁ a₂ k * fiberVec a₁ a₂ k =
      (1023 / 4096 : ℝ) * ∑ k : Fin 4, fiberVec a₁ a₂ k ^ 2 by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring, fiberVec_norm_sq]
theorem Phi_cov_eq {a₁ a₂ : ℝ} (hsum : a₁ + a₂ = cStar) :
    Phi_cov a₁ a₂ =
      (1023 / 4096 : ℝ) ^ 2 * ((1 / 2 : ℝ) + (9 / 16 : ℝ) * (a₁ ^ 2 + a₂ ^ 2)) ^ 2 := by
  unfold Phi_cov; simp_rw [fullHessian_rank_one hsum, gradCov_rank_one hsum]
  have hfac :
      ∑ j : Fin 4, ∑ k : Fin 4,
        ((1023 / 4096 : ℝ) * fiberVec a₁ a₂ j * fiberVec a₁ a₂ k) *
        ((1023 / 4096 : ℝ) * fiberVec a₁ a₂ k * fiberVec a₁ a₂ j) =
      (1023 / 4096 : ℝ) ^ 2 *
        (∑ j : Fin 4, fiberVec a₁ a₂ j ^ 2) * (∑ k : Fin 4, fiberVec a₁ a₂ k ^ 2) := by
    calc _ = ∑ j : Fin 4, ((1023 / 4096 : ℝ) ^ 2 * fiberVec a₁ a₂ j ^ 2) *
              ∑ k : Fin 4, fiberVec a₁ a₂ k ^ 2 := by
            refine Finset.sum_congr rfl fun j _ => ?_
            rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun k _ => by ring
      _ = (∑ j : Fin 4, (1023 / 4096 : ℝ) ^ 2 * fiberVec a₁ a₂ j ^ 2) *
            ∑ k : Fin 4, fiberVec a₁ a₂ k ^ 2 := (Finset.sum_mul ..).symm
      _ = _ := by rw [← Finset.mul_sum]
  rw [hfac, fiberVec_norm_sq]; ring

/-- **Corollary II.3 (Strictly Restoring Finite-`η` IGR & `Tr(H̄ Σ_g)` Dissipation)**:
Along the unit fiber tangent `u_fib = (0, 0, 1/√2, -1/√2)`, both `-(η/4) ∇V_IGR` and `-∇Φ_cov`
point strictly opposite to `a₁ - a₂` (strictly toward the Kronecker minimum `τ₂ = 1/2`). -/
theorem fiber_tangent_dissipation {a₁ a₂ η : ℝ} (hsum : a₁ + a₂ = cStar)
    (hη : 0 < η) (hne : a₁ ≠ a₂) :
    let dV : ℝ := (9 * 1023 : ℝ) / (32768 * Real.sqrt 2) * (a₁ - a₂)
    let dPhi : ℝ := (9 * 1023 ^ 2 : ℝ) / (4 * 4096 ^ 2 * Real.sqrt 2) *
      ((1 / 2 : ℝ) + (9 / 16 : ℝ) * (a₁ ^ 2 + a₂ ^ 2)) * (a₁ - a₂)
    let igrProj : ℝ := -(η / 4) * dV
    let covProj : ℝ := -dPhi
    (∀ t : ℝ, (a₁ + t / Real.sqrt 2) + (a₂ - t / Real.sqrt 2) = cStar) ∧
    HasDerivAt (fun t : ℝ => V_IGR (a₁ + t / Real.sqrt 2) (a₂ - t / Real.sqrt 2)) dV 0 ∧
    HasDerivAt (fun t : ℝ => Phi_cov (a₁ + t / Real.sqrt 2) (a₂ - t / Real.sqrt 2)) dPhi 0 ∧
    igrProj = -(9 * 1023 : ℝ) / (131072 * Real.sqrt 2) * η * (a₁ - a₂) ∧
    (a₁ - a₂) * igrProj < 0 ∧
    (a₁ - a₂) * covProj < 0 := by
  intro dV dPhi igrProj covProj
  have hfib : ∀ t : ℝ, (a₁ + t / Real.sqrt 2) + (a₂ - t / Real.sqrt 2) = cStar := fun _ => by linarith
  have hfunV : (fun t : ℝ => V_IGR (a₁ + t / Real.sqrt 2) (a₂ - t / Real.sqrt 2)) =
      fun t => (1023 / 4096 : ℝ) * ((1 / 2 : ℝ) + (9 / 16 : ℝ) *
        ((a₁ + t / Real.sqrt 2) ^ 2 + (a₂ - t / Real.sqrt 2) ^ 2)) :=
    funext fun t => V_IGR_eq (hfib t)
  have hfunP : (fun t : ℝ => Phi_cov (a₁ + t / Real.sqrt 2) (a₂ - t / Real.sqrt 2)) =
      fun t => (1023 / 4096 : ℝ) ^ 2 * ((1 / 2 : ℝ) + (9 / 16 : ℝ) *
        ((a₁ + t / Real.sqrt 2) ^ 2 + (a₂ - t / Real.sqrt 2) ^ 2)) ^ 2 :=
    funext fun t => Phi_cov_eq (hfib t)
  have h1 : HasDerivAt (fun t : ℝ => a₁ + t / Real.sqrt 2) (1 / Real.sqrt 2) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).div_const (Real.sqrt 2)).const_add a₁
  have h2 : HasDerivAt (fun t : ℝ => a₂ - t / Real.sqrt 2) (-(1 / Real.sqrt 2)) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).div_const (Real.sqrt 2)).const_sub a₂
  have hbase : HasDerivAt
      (fun t : ℝ => (1 / 2 : ℝ) + (9 / 16 : ℝ) *
        ((a₁ + t / Real.sqrt 2) ^ 2 + (a₂ - t / Real.sqrt 2) ^ 2))
      ((9 / 8 : ℝ) * (a₁ - a₂) / Real.sqrt 2) 0 := by
    refine ((((h1.pow 2).add (h2.pow 2)).const_mul (9 / 16 : ℝ)).const_add (1 / 2 : ℝ)).congr_deriv ?_
    simp only [zero_div, add_zero, sub_zero, Nat.cast_ofNat]; ring
  have hdV : HasDerivAt (fun t : ℝ => V_IGR (a₁ + t / Real.sqrt 2) (a₂ - t / Real.sqrt 2)) dV 0 := by
    rw [hfunV]; refine (hbase.const_mul (1023 / 4096 : ℝ)).congr_deriv ?_; dsimp only [dV]; ring
  have hdP : HasDerivAt (fun t : ℝ => Phi_cov (a₁ + t / Real.sqrt 2) (a₂ - t / Real.sqrt 2)) dPhi 0 := by
    rw [hfunP]; refine ((hbase.pow 2).const_mul ((1023 / 4096 : ℝ) ^ 2)).congr_deriv ?_
    simp only [zero_div, add_zero, sub_zero, Nat.cast_ofNat]; dsimp only [dPhi]; ring
  have higr_eq : igrProj = -(9 * 1023 : ℝ) / (131072 * Real.sqrt 2) * η * (a₁ - a₂) := by
    dsimp only [igrProj, dV]; ring
  have hdiff_sq : 0 < (a₁ - a₂) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne)
  have hsqrt : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
  have higr_neg : (a₁ - a₂) * igrProj < 0 := by
    rw [higr_eq, show (a₁ - a₂) * (-(9 * 1023 : ℝ) / (131072 * Real.sqrt 2) * η * (a₁ - a₂)) =
      -((9 * 1023 : ℝ) / (131072 * Real.sqrt 2) * η * (a₁ - a₂) ^ 2) by ring]
    exact neg_lt_zero.mpr (by positivity)
  have hcov_neg : (a₁ - a₂) * covProj < 0 := by
    have hnorm_pos : 0 < (1 / 2 : ℝ) + (9 / 16 : ℝ) * (a₁ ^ 2 + a₂ ^ 2) := by positivity
    rw [show (a₁ - a₂) * covProj =
      -((9 * 1023 ^ 2 : ℝ) / (4 * 4096 ^ 2 * Real.sqrt 2) *
        ((1 / 2 : ℝ) + (9 / 16 : ℝ) * (a₁ ^ 2 + a₂ ^ 2)) * (a₁ - a₂) ^ 2) by
      dsimp only [covProj, dPhi]; ring]
    exact neg_lt_zero.mpr (by positivity)
  exact ⟨hfib, hdV, hdP, higr_eq, higr_neg, hcov_neg⟩

/-! ## Section 5: Positive-Measure Initial Box & `NonDegenerateWitnessGate_v2` -/

lemma abs_tanh_sub_le (x y : ℝ) : |Real.tanh x - Real.tanh y| ≤ |x - y| := by
  have hfn : Real.tanh = fun t => Real.sinh t / Real.cosh t := funext Real.tanh_eq_sinh_div_cosh
  have hderiv : ∀ z : ℝ, HasDerivAt Real.tanh (1 - Real.tanh z ^ 2) z := fun z => by
    rw [hfn]
    have hc : Real.cosh z ≠ 0 := ne_of_gt (Real.cosh_pos z)
    refine ((Real.hasDerivAt_sinh z).div (Real.hasDerivAt_cosh z) hc).congr_deriv ?_
    field_simp
  have hbound : ∀ z : ℝ, ‖(1 - Real.tanh z ^ 2 : ℝ)‖ ≤ 1 := fun z => by
    rw [Real.norm_eq_abs]
    have h1 : Real.tanh z ^ 2 < 1 := by
      rw [Real.tanh_eq_sinh_div_cosh, div_pow, div_lt_one (sq_pos_of_pos (Real.cosh_pos z))]
      linarith [Real.cosh_sq_sub_sinh_sq z]
    rw [abs_of_nonneg (by linarith)]; linarith [sq_nonneg (Real.tanh z)]
  simpa [Real.norm_eq_abs] using Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    (f := Real.tanh) (f' := fun z => 1 - Real.tanh z ^ 2) (s := Set.univ) (C := 1)
    (fun z _ => (hderiv z).hasDerivWithinAt) (fun z _ => hbound z) convex_univ
    (Set.mem_univ y) (Set.mem_univ x)

/-- On the open parameter box of halfwidth `δ₀ = 1/64` around `(w*, w*, 1/2, c* - 1/2)`,
every sample margin satisfies `|y_i f_θ(x_i)| < 1/10`. -/
theorem open_box_small_margin {w₁ w₂ a₁ a₂ : ℝ}
    (hw₁ : |w₁ - wStar| < (1 / 64 : ℝ)) (hw₂ : |w₂ - wStar| < (1 / 64 : ℝ))
    (ha₁ : |a₁ - a1High| < (1 / 64 : ℝ)) (ha₂ : |a₂ - a2High| < (1 / 64 : ℝ))
    (i : Fin 128) :
    |datasetY i * netOut w₁ w₂ a₁ a₂ (datasetX i)| < (1 / 10 : ℝ) := by
  have hx : datasetX i = 1 ∨ datasetX i = -1 := by unfold datasetX; split_ifs <;> simp
  have hy : |datasetY i| = 1 := by unfold datasetY; split_ifs <;> norm_num
  rw [abs_mul, hy, one_mul]
  have htw : ∀ w : ℝ, |w - wStar| < (1 / 64 : ℝ) →
      |Real.tanh (w * datasetX i) - Real.tanh (wStar * datasetX i)| ≤ (1 / 64 : ℝ) ∧
      |Real.tanh (w * datasetX i)| ≤ (33 / 64 : ℝ) := fun w hw => by
    have h1 : |Real.tanh (w * datasetX i) - Real.tanh (wStar * datasetX i)| ≤ (1 / 64 : ℝ) := by
      have hlip := abs_tanh_sub_le (w * datasetX i) (wStar * datasetX i)
      rw [← sub_mul, abs_mul, show |datasetX i| = 1 by rcases hx with h | h <;> simp [h], mul_one] at hlip
      linarith
    have hstar : |Real.tanh (wStar * datasetX i)| = (1 / 2 : ℝ) := by
      rcases hx with h | h
      · rw [h, mul_one, tanh_wStar_eq]; norm_num
      · rw [h, mul_neg_one, Real.tanh_neg, abs_neg, tanh_wStar_eq]; norm_num
    exact ⟨h1, by linarith [abs_sub_abs_le_abs_sub (Real.tanh (w * datasetX i)) (Real.tanh (wStar * datasetX i))]⟩
  have ht1 := htw w₁ hw₁; have ht2 := htw w₂ hw₂
  have ha1_abs : |a1High| = (1 / 2 : ℝ) := by unfold a1High; norm_num
  have ha2_abs : |a2High| ≤ (1 / 2 : ℝ) := by
    unfold a2High cStar; rw [abs_le]; constructor <;> linarith [fStar_pos, fStar_le_two_div_31]
  have hnet_diff : |netOut w₁ w₂ a₁ a₂ (datasetX i) - netOut wStar wStar a1High a2High (datasetX i)| ≤
      (65 / 2048 : ℝ) := by
    have hsplit : netOut w₁ w₂ a₁ a₂ (datasetX i) - netOut wStar wStar a1High a2High (datasetX i) =
        ((a₁ - a1High) * Real.tanh (w₁ * datasetX i) + (a₂ - a2High) * Real.tanh (w₂ * datasetX i)) +
        (a1High * (Real.tanh (w₁ * datasetX i) - Real.tanh (wStar * datasetX i)) +
          a2High * (Real.tanh (w₂ * datasetX i) - Real.tanh (wStar * datasetX i))) := by unfold netOut; ring
    rw [hsplit]
    have h1 := abs_add_le ((a₁ - a1High) * Real.tanh (w₁ * datasetX i) + (a₂ - a2High) * Real.tanh (w₂ * datasetX i))
      (a1High * (Real.tanh (w₁ * datasetX i) - Real.tanh (wStar * datasetX i)) +
        a2High * (Real.tanh (w₂ * datasetX i) - Real.tanh (wStar * datasetX i)))
    have h2 := abs_add_le ((a₁ - a1High) * Real.tanh (w₁ * datasetX i)) ((a₂ - a2High) * Real.tanh (w₂ * datasetX i))
    have h3 := abs_add_le (a1High * (Real.tanh (w₁ * datasetX i) - Real.tanh (wStar * datasetX i)))
      (a2High * (Real.tanh (w₂ * datasetX i) - Real.tanh (wStar * datasetX i)))
    simp only [abs_mul] at h2 h3
    have hb1 := mul_le_mul (le_of_lt ha₁) ht1.2 (abs_nonneg _) (by norm_num : (0 : ℝ) ≤ 1 / 64)
    have hb2 := mul_le_mul (le_of_lt ha₂) ht2.2 (abs_nonneg _) (by norm_num : (0 : ℝ) ≤ 1 / 64)
    have hb3 : |a1High| * |Real.tanh (w₁ * datasetX i) - Real.tanh (wStar * datasetX i)| ≤ (1 / 2) * (1 / 64) := by
      rw [ha1_abs]; nlinarith [ht1.1]
    have hb4 := mul_le_mul ha2_abs ht2.1 (abs_nonneg _) (by norm_num : (0 : ℝ) ≤ 1 / 2)
    linarith
  have hstar_abs : |netOut wStar wStar a1High a2High (datasetX i)| = fStar := by
    have hnet := netOut_on_fiber highTension_on_fiber
    rcases hx with h | h <;> simp [h, hnet.1, hnet.2, abs_of_pos fStar_pos]
  linarith [abs_sub_abs_le_abs_sub (netOut w₁ w₂ a₁ a₂ (datasetX i)) (netOut wStar wStar a1High a2High (datasetX i)),
    fStar_le_two_div_31]

/-- **Type-Level Non-Degenerate Witness Gate (`NonDegenerateWitnessGate_v2`)** for Corollary II.3. -/
theorem witness_gate_v2 :
    NonDegenerateWitnessGate_v2
      1 2 128 32 (fun _ => fStar) (1 / 2 : ℝ) (31 / 64 : ℝ) (1 : ℝ) (1 / 64 : ℝ) where
  hC_ge_two := by norm_num
  hInitMarginSmall := fun _ => by rw [abs_of_pos fStar_pos]; exact le_of_lt fStar_lt_one_tenth
  hClassBalance := by norm_num
  hMiniBatch := by norm_num
  hPositiveMeasureBox := by norm_num
  hMarginGap := fun _ => by linarith [fStar_le_two_div_31]
  hNonemptyNoisy := by norm_num

end
end
end Paper.Witnesses.TanhInterpolationFiber
