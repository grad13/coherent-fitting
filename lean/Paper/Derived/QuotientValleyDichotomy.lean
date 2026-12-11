module
public import Paper.Vanilla.Activation
public import Paper.Vanilla.Loss
import Mathlib.Tactic

/-!
# Paper.Derived.QuotientValleyDichotomy — Theorem I.5 (Architecture Quotient Space × Class-Valley Dichotomy)
Self-contained Layer-2 formalization of **Theorem I.5** (ZERO imports from `Paper.Assumptions.*`):
1. 1D cyclic shift action `cyclicShift` on `Fin d → ℝ` (group action laws, bijection, inner-product invariance).
2. **Part (a.1)**: Exact `ℤ_d`-invariance of 1-layer cyclic CNN + GAP (`cnnForward`, `cnnGrad`, `cnnStep`)
   and exact intra-orbit commutator collapse (`C_raw = C_norm = 0`) for every `σ ∈ {relu, tanh}`, `θ`, `η`.
3. **Part (a.2)**: Explicit inter-class strict separation on `D_4` (`d = 4, m = 2, C = 2, η = 1/200`, ReLU):
   `C_intra_raw = 0 < C_inter_raw` and `C_intra_norm = 0 < C_inter_norm`.
4. **Part (b)**: Explicit rational FC MLP counterexample on `D_4` (`d = 4, m = 2, C = 2, η = 1/200`, ReLU):
   `C_inter_raw = C_inter_norm = 0` while every distinct intra-class pair satisfies
   `0 < C_intra_raw` and `0 < C_intra_norm`.
-/

namespace Paper.CoherentFitting
open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: 1D Cyclic Shift Group Action -/
/-- 1D cyclic shift action `(τ_s x)_i := x_{i - s}` on `Fin d → ℝ`. -/
def cyclicShift {d : ℕ} (s : Fin d) (x : Fin d → ℝ) : Fin d → ℝ := fun i => x (i - s)
def cyclicShiftEquiv {d : ℕ} [NeZero d] (s : Fin d) : Fin d ≃ Fin d :=
  ⟨fun i => i - s, fun i => i + s, fun i => sub_add_cancel i s, fun i => add_sub_cancel_right i s⟩
def cyclicAddEquiv {d : ℕ} [NeZero d] (s : Fin d) : Fin d ≃ Fin d :=
  ⟨fun r => r + s, fun r => r - s, fun r => add_sub_cancel_right r s, fun r => sub_add_cancel r s⟩
lemma cyclicShift_zero {d : ℕ} [NeZero d] (x : Fin d → ℝ) : cyclicShift (0 : Fin d) x = x := by funext i; simp [cyclicShift]
lemma cyclicShift_comp {d : ℕ} [NeZero d] (s₁ s₂ : Fin d) (x : Fin d → ℝ) :
    cyclicShift s₁ (cyclicShift s₂ x) = cyclicShift (s₁ + s₂) x := by funext i; simp [cyclicShift, sub_sub]
lemma cyclicShift_bijective {d : ℕ} [NeZero d] (s : Fin d) :
    Function.Bijective (fun i : Fin d => i - s) := (cyclicShiftEquiv s).bijective
lemma cyclicShift_dot_eq {d : ℕ} [NeZero d] (s : Fin d) (u v : Fin d → ℝ) :
    ∑ i : Fin d, cyclicShift s u i * cyclicShift s v i = ∑ i : Fin d, u i * v i :=
  Fintype.sum_equiv (cyclicShiftEquiv s) _ _ (fun _ => rfl)
lemma sum_cyclicShift_comp {d : ℕ} [NeZero d] {M : Type*} [AddCommMonoid M]
    (s : Fin d) (x : Fin d → ℝ) (F : (Fin d → ℝ) → M) :
    ∑ r : Fin d, F (cyclicShift r (cyclicShift s x)) = ∑ r : Fin d, F (cyclicShift r x) :=
  Fintype.sum_equiv (cyclicAddEquiv s) _ _ fun r => by rw [cyclicShift_comp]; rfl

/-! ## Section 2: Shared Parameter Space, Norm, Commutators, and Swap Symmetry -/
@[ext] structure TwoLayerParams (d m C : ℕ) where
  W : Matrix (Fin m) (Fin d) ℝ
  b : Fin m → ℝ
  A : Matrix (Fin m) (Fin C) ℝ
def TwoLayerParams.sub {d m C : ℕ} (θ₁ θ₂ : TwoLayerParams d m C) : TwoLayerParams d m C :=
  ⟨fun c j => θ₁.W c j - θ₂.W c j, fun c => θ₁.b c - θ₂.b c, fun c k => θ₁.A c k - θ₂.A c k⟩
def TwoLayerParams.smul {d m C : ℕ} (η : ℝ) (θ : TwoLayerParams d m C) : TwoLayerParams d m C :=
  ⟨fun c j => η * θ.W c j, fun c => η * θ.b c, fun c k => η * θ.A c k⟩
def paramNormSq {d m C : ℕ} (θ : TwoLayerParams d m C) : ℝ :=
  (∑ c : Fin m, ∑ j : Fin d, θ.W c j ^ 2) + (∑ c : Fin m, θ.b c ^ 2) + (∑ c : Fin m, ∑ k : Fin C, θ.A c k ^ 2)
def paramNorm {d m C : ℕ} (θ : TwoLayerParams d m C) : ℝ := Real.sqrt (paramNormSq θ)
lemma paramNorm_sub_self {d m C : ℕ} (θ : TwoLayerParams d m C) : paramNorm (θ.sub θ) = 0 := by unfold paramNorm paramNormSq TwoLayerParams.sub; simp
lemma paramNorm_sub_comm {d m C : ℕ} (θ₁ θ₂ : TwoLayerParams d m C) :
    paramNorm (θ₁.sub θ₂) = paramNorm (θ₂.sub θ₁) := by
  unfold paramNorm paramNormSq TwoLayerParams.sub
  have hsq : ∀ a b : ℝ, (a - b) ^ 2 = (b - a) ^ 2 := fun a b => by ring
  simp only [hsq]
lemma paramNorm_pos_of_b_ne_zero {d m C : ℕ} {θ : TwoLayerParams d m C} {c : Fin m}
    (h : θ.b c ≠ 0) : 0 < paramNorm θ := by
  refine Real.sqrt_pos.mpr (lt_of_lt_of_le (sq_pos_of_ne_zero h) ?_); unfold paramNormSq
  have h2 : θ.b c ^ 2 ≤ ∑ c' : Fin m, θ.b c' ^ 2 := Finset.single_le_sum (fun _ _ => sq_nonneg _) (Finset.mem_univ c)
  linarith [show 0 ≤ ∑ c' : Fin m, ∑ j : Fin d, θ.W c' j ^ 2 by positivity, show 0 ≤ ∑ c' : Fin m, ∑ k : Fin C, θ.A c' k ^ 2 by positivity]
lemma paramNorm_pos_of_W_ne_zero {d m C : ℕ} {θ : TwoLayerParams d m C} {c : Fin m} {j : Fin d}
    (h : θ.W c j ≠ 0) : 0 < paramNorm θ := by
  refine Real.sqrt_pos.mpr (lt_of_lt_of_le (sq_pos_of_ne_zero h) ?_); unfold paramNormSq
  have h1 : θ.W c j ^ 2 ≤ ∑ c' : Fin m, ∑ j' : Fin d, θ.W c' j' ^ 2 :=
    (Finset.single_le_sum (fun _ _ => sq_nonneg _) (Finset.mem_univ j)).trans
      (Finset.single_le_sum (f := fun c' => ∑ j' : Fin d, θ.W c' j' ^ 2)
        (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ c))
  linarith [show 0 ≤ ∑ c' : Fin m, θ.b c' ^ 2 by positivity, show 0 ≤ ∑ c' : Fin m, ∑ k : Fin C, θ.A c' k ^ 2 by positivity]
def rawCommutator {d m C : ℕ}
    (step : TwoLayerParams d m C → (Fin d → ℝ) → Fin C → TwoLayerParams d m C)
    (θ : TwoLayerParams d m C) (x₁ : Fin d → ℝ) (y₁ : Fin C) (x₂ : Fin d → ℝ) (y₂ : Fin C) : ℝ :=
  paramNorm ((step (step θ x₁ y₁) x₂ y₂).sub (step (step θ x₂ y₂) x₁ y₁))
def normCommutator {d m C : ℕ}
    (step : TwoLayerParams d m C → (Fin d → ℝ) → Fin C → TwoLayerParams d m C)
    (θ : TwoLayerParams d m C) (x₁ : Fin d → ℝ) (y₁ : Fin C) (x₂ : Fin d → ℝ) (y₂ : Fin C) : ℝ :=
  rawCommutator step θ x₁ y₁ x₂ y₂ / (paramNorm ((step θ x₁ y₁).sub θ) * paramNorm ((step θ x₂ y₂).sub θ))
lemma rawCommutator_symm {d m C : ℕ}
    (step : TwoLayerParams d m C → (Fin d → ℝ) → Fin C → TwoLayerParams d m C)
    (θ : TwoLayerParams d m C) (x₁ : Fin d → ℝ) (y₁ : Fin C) (x₂ : Fin d → ℝ) (y₂ : Fin C) :
    rawCommutator step θ x₁ y₁ x₂ y₂ = rawCommutator step θ x₂ y₂ x₁ y₁ := paramNorm_sub_comm _ _
lemma normCommutator_symm {d m C : ℕ}
    (step : TwoLayerParams d m C → (Fin d → ℝ) → Fin C → TwoLayerParams d m C)
    (θ : TwoLayerParams d m C) (x₁ : Fin d → ℝ) (y₁ : Fin C) (x₂ : Fin d → ℝ) (y₂ : Fin C) :
    normCommutator step θ x₁ y₁ x₂ y₂ = normCommutator step θ x₂ y₂ x₁ y₁ := by
  unfold normCommutator; rw [rawCommutator_symm, mul_comm]
def vecDot {d : ℕ} (w x : Fin d → ℝ) : ℝ := ∑ i : Fin d, w i * x i
private lemma fin2_cases (c : Fin 2) : c = 0 ∨ c = 1 := by fin_cases c <;> simp
private lemma fin2_ne_10 : (1 : Fin 2) ≠ 0 := by decide
private lemma fin2_ne_01 : (0 : Fin 2) ≠ 1 := by decide
private lemma fin4_ne_10 : (1 : Fin 4) ≠ 0 := by decide
private lemma fin4_ne_20 : (2 : Fin 4) ≠ 0 := by decide
private lemma fin4_ne_30 : (3 : Fin 4) ≠ 0 := by decide
private def swap2 (i : Fin 2) : Fin 2 := if i = 0 then 1 else 0
private lemma swap2_invol (i : Fin 2) : swap2 (swap2 i) = i := by fin_cases i <;> rfl
private lemma swap2_eq_iff (i j : Fin 2) : (i = swap2 j) ↔ (swap2 i = j) := by fin_cases i <;> fin_cases j <;> decide
private lemma sum_swap2 {M : Type*} [AddCommMonoid M] (f : Fin 2 → M) :
    ∑ i : Fin 2, f (swap2 i) = ∑ i : Fin 2, f i := by rw [Fin.sum_univ_two, Fin.sum_univ_two, add_comm]; rfl
private lemma ceGrad_swap2 (z : Fin 2 → ℝ) (y k : Fin 2) :
    vanillaCELogitGrad (fun r => z (swap2 r)) (swap2 y) k = vanillaCELogitGrad z y (swap2 k) := by
  unfold vanillaCELogitGrad vanillaSoftmax; rw [sum_swap2 (fun r => Real.exp (z r))]; simp only [swap2_eq_iff]
private lemma sum_A_ceGrad_swap2 {d : ℕ} (θ : TwoLayerParams d 2 2) (z : Fin 2 → ℝ) (c y : Fin 2) :
    ∑ k : Fin 2, θ.A (swap2 c) (swap2 k) * vanillaCELogitGrad (fun r => z (swap2 r)) (swap2 y) k =
    ∑ k : Fin 2, θ.A (swap2 c) k * vanillaCELogitGrad z y k := by
  rw [← sum_swap2]; exact Finset.sum_congr rfl fun k _ => by rw [ceGrad_swap2, swap2_invol]
private def swapParams {d : ℕ} (θ : TwoLayerParams d 2 2) : TwoLayerParams d 2 2 :=
  ⟨fun c j => -θ.W (swap2 c) j, fun c => θ.b (swap2 c), fun c k => θ.A (swap2 c) (swap2 k)⟩
private lemma swapParams_sub {d : ℕ} (θ₁ θ₂ : TwoLayerParams d 2 2) :
    swapParams (θ₁.sub θ₂) = (swapParams θ₁).sub (swapParams θ₂) := by
  ext c j <;> (dsimp only [swapParams, TwoLayerParams.sub]; try ring)
private lemma swapParams_smul {d : ℕ} (η : ℝ) (θ : TwoLayerParams d 2 2) : swapParams (θ.smul η) = (swapParams θ).smul η := by ext c j <;> (dsimp only [swapParams, TwoLayerParams.smul]; try ring)
private lemma paramNorm_swapParams {d : ℕ} (θ : TwoLayerParams d 2 2) : paramNorm (swapParams θ) = paramNorm θ := by
  dsimp only [paramNorm, paramNormSq, swapParams]; congr 1; congr 1
  · congr 1
    · rw [sum_swap2 (fun c => ∑ j, (-θ.W c j) ^ 2)]
      exact Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun j _ => neg_sq _
    · exact sum_swap2 (fun c => θ.b c ^ 2)
  · rw [sum_swap2 (fun c => ∑ k, θ.A c (swap2 k) ^ 2)]
    exact Finset.sum_congr rfl fun c _ => sum_swap2 (fun k => θ.A c k ^ 2)
private lemma vecDot_swapParams_neg {d : ℕ} (θ : TwoLayerParams d 2 2) (c : Fin 2) (x : Fin d → ℝ) :
    vecDot ((swapParams θ).W c) (-x) = vecDot (θ.W (swap2 c)) x :=
  Finset.sum_congr rfl fun i _ => by simp [swapParams, Pi.neg_apply]

/-! ## Section 3: 1-Layer Cyclic CNN + GAP and Part (a.1) Exact Orbit Invariance -/
def cnnHidden {d m C : ℕ} [NeZero d] (σ : VanillaActivation) (θ : TwoLayerParams d m C) (x : Fin d → ℝ) (c : Fin m) : ℝ :=
  (d : ℝ)⁻¹ * ∑ s : Fin d, σ.eval (vecDot (θ.W c) (cyclicShift s x) + θ.b c)
def cnnForward {d m C : ℕ} [NeZero d] (σ : VanillaActivation) (θ : TwoLayerParams d m C) (x : Fin d → ℝ) (k : Fin C) : ℝ :=
  ∑ c : Fin m, θ.A c k * cnnHidden σ θ x c
def cnnGrad {d m C : ℕ} [NeZero d] (σ : VanillaActivation) (θ : TwoLayerParams d m C) (x : Fin d → ℝ) (y : Fin C) : TwoLayerParams d m C :=
  { W := fun c j => (∑ k : Fin C, θ.A c k * vanillaCELogitGrad (cnnForward σ θ x) y k) *
      ((d : ℝ)⁻¹ * ∑ s : Fin d, σ.deriv (vecDot (θ.W c) (cyclicShift s x) + θ.b c) * cyclicShift s x j)
    b := fun c => (∑ k : Fin C, θ.A c k * vanillaCELogitGrad (cnnForward σ θ x) y k) *
      ((d : ℝ)⁻¹ * ∑ s : Fin d, σ.deriv (vecDot (θ.W c) (cyclicShift s x) + θ.b c))
    A := fun c k => cnnHidden σ θ x c * vanillaCELogitGrad (cnnForward σ θ x) y k }
def cnnStep {d m C : ℕ} [NeZero d] (σ : VanillaActivation) (η : ℝ) (θ : TwoLayerParams d m C) (x : Fin d → ℝ) (y : Fin C) : TwoLayerParams d m C :=
  θ.sub ((cnnGrad σ θ x y).smul η)
lemma cnnHidden_shift_invariant {d m C : ℕ} [NeZero d] (σ : VanillaActivation) (θ : TwoLayerParams d m C) (s : Fin d) (x : Fin d → ℝ) (c : Fin m) :
    cnnHidden σ θ (cyclicShift s x) c = cnnHidden σ θ x c := by
  unfold cnnHidden; congr 1; exact sum_cyclicShift_comp s x (fun v => σ.eval (vecDot (θ.W c) v + θ.b c))
/-- **Theorem I.5(a.1) — Exact `ℤ_d`-Invariance of CNN Forward Map**. -/
theorem cnnForward_shift_invariant {d m C : ℕ} [NeZero d] (σ : VanillaActivation) (θ : TwoLayerParams d m C) (s : Fin d) (x : Fin d → ℝ) :
    cnnForward σ θ (cyclicShift s x) = cnnForward σ θ x := by
  funext k; unfold cnnForward; exact Finset.sum_congr rfl fun c _ => by rw [cnnHidden_shift_invariant]
/-- **Theorem I.5(a.1) — Exact `ℤ_d`-Invariance of CNN Per-Sample CE Gradient**. -/
theorem cnnGrad_shift_invariant {d m C : ℕ} [NeZero d] (σ : VanillaActivation) (θ : TwoLayerParams d m C) (s : Fin d) (x : Fin d → ℝ) (y : Fin C) :
    cnnGrad σ θ (cyclicShift s x) y = cnnGrad σ θ x y := by
  have hf := cnnForward_shift_invariant σ θ s x
  ext c j <;> dsimp only [cnnGrad]
  · rw [hf]; congr 2; exact sum_cyclicShift_comp s x (fun v => σ.deriv (vecDot (θ.W c) v + θ.b c) * v j)
  · rw [hf]; congr 2; exact sum_cyclicShift_comp s x (fun v => σ.deriv (vecDot (θ.W c) v + θ.b c))
  · rw [hf, cnnHidden_shift_invariant]
lemma cnnStep_shift_invariant {d m C : ℕ} [NeZero d] (σ : VanillaActivation) (η : ℝ) (θ : TwoLayerParams d m C) (s : Fin d) (x : Fin d → ℝ) (y : Fin C) :
    cnnStep σ η θ (cyclicShift s x) y = cnnStep σ η θ x y := by unfold cnnStep; rw [cnnGrad_shift_invariant]
/-- **Theorem I.5(a.1) — Exact Intra-Orbit Commutator Collapse**. -/
theorem cnn_orbit_commutator_eq_zero {d m C : ℕ} [NeZero d] (σ : VanillaActivation) (η : ℝ)
    (θ : TwoLayerParams d m C) (s : Fin d) (x : Fin d → ℝ) (y : Fin C) :
    rawCommutator (cnnStep σ η) θ x y (cyclicShift s x) y = 0 ∧
    normCommutator (cnnStep σ η) θ x y (cyclicShift s x) y = 0 := by
  have hraw : rawCommutator (cnnStep σ η) θ x y (cyclicShift s x) y = 0 := by unfold rawCommutator; rw [cnnStep_shift_invariant, cnnStep_shift_invariant]; exact paramNorm_sub_self _
  exact ⟨hraw, by simp [normCommutator, hraw]⟩
private lemma cnnStep_swapParams {d : ℕ} [NeZero d] (σ : VanillaActivation) (η : ℝ)
    (θ : TwoLayerParams d 2 2) (x : Fin d → ℝ) (y : Fin 2) :
    cnnStep σ η (swapParams θ) (-x) (swap2 y) = swapParams (cnnStep σ η θ x y) := by
  have hcs : ∀ s : Fin d, cyclicShift s (-x) = -cyclicShift s x := fun _ => rfl
  have hh : ∀ c : Fin 2, cnnHidden σ (swapParams θ) (-x) c = cnnHidden σ θ x (swap2 c) := fun c => by
    unfold cnnHidden; congr 1; exact Finset.sum_congr rfl fun s _ => by rw [hcs, vecDot_swapParams_neg]; rfl
  have hf : cnnForward σ (swapParams θ) (-x) = fun k => cnnForward σ θ x (swap2 k) := by
    funext k; unfold cnnForward; rw [← sum_swap2]
    exact Finset.sum_congr rfl fun c _ => by rw [hh, swap2_invol]; dsimp only [swapParams]; rw [swap2_invol]
  have hg : cnnGrad σ (swapParams θ) (-x) (swap2 y) = swapParams (cnnGrad σ θ x y) := by
    ext c j <;> (dsimp only [cnnGrad]; rw [hf])
    · dsimp only [swapParams]; rw [sum_A_ceGrad_swap2 θ (cnnForward σ θ x) c y]
      have hs2 : ∑ s : Fin d, σ.deriv (vecDot ((swapParams θ).W c) (cyclicShift s (-x)) + θ.b (swap2 c)) * cyclicShift s (-x) j =
          -(∑ s : Fin d, σ.deriv (vecDot (θ.W (swap2 c)) (cyclicShift s x) + θ.b (swap2 c)) * cyclicShift s x j) := by
        rw [← Finset.sum_neg_distrib]
        exact Finset.sum_congr rfl fun s _ => by rw [hcs, vecDot_swapParams_neg θ c (cyclicShift s x), Pi.neg_apply, mul_neg]
      dsimp only [swapParams] at hs2; rw [hs2]; ring
    · dsimp only [swapParams]; rw [sum_A_ceGrad_swap2 θ (cnnForward σ θ x) c y]; congr 2
      exact Finset.sum_congr rfl fun s _ => by
        have hv := vecDot_swapParams_neg θ c (cyclicShift s x); dsimp only [swapParams] at hv; rw [hcs, hv]
    · rw [hh, ceGrad_swap2]; rfl
  unfold cnnStep; rw [hg, ← swapParams_smul, ← swapParams_sub]

/-! ## Section 4: Helpers for `D_4`, ReLU, and 2-Class Symmetric Softmax -/
def stdBasis4 (s : Fin 4) : Fin 4 → ℝ := fun i => if i = s then 1 else 0
def negStdBasis4 (s : Fin 4) : Fin 4 → ℝ := -stdBasis4 s
def d4Input (y : Fin 2) (s : Fin 4) : Fin 4 → ℝ := if y = 0 then stdBasis4 s else negStdBasis4 s
lemma cyclicShift_stdBasis4 (s : Fin 4) : cyclicShift s (stdBasis4 0) = stdBasis4 s := by funext i; simp [cyclicShift, stdBasis4, sub_eq_zero]
lemma cyclicShift_negStdBasis4 (s : Fin 4) : cyclicShift s (negStdBasis4 0) = negStdBasis4 s := by funext i; simp [cyclicShift, negStdBasis4, stdBasis4, sub_eq_zero]
lemma cyclicShift_d4Input (y : Fin 2) (s : Fin 4) : cyclicShift s (d4Input y 0) = d4Input y s := by unfold d4Input; split_ifs; exacts [cyclicShift_stdBasis4 s, cyclicShift_negStdBasis4 s]
lemma vecDot_stdBasis4 (w : Fin 4 → ℝ) (s : Fin 4) : vecDot w (stdBasis4 s) = w s := by
  unfold vecDot stdBasis4; rw [Finset.sum_eq_single s (fun i _ hi => by simp [hi]) (fun h => absurd (Finset.mem_univ s) h)]; simp
lemma vecDot_negStdBasis4 (w : Fin 4 → ℝ) (s : Fin 4) : vecDot w (negStdBasis4 s) = -w s := by
  unfold vecDot negStdBasis4 stdBasis4; rw [Finset.sum_eq_single s (fun i _ hi => by simp [hi]) (fun h => absurd (Finset.mem_univ s) h)]; simp
private lemma sum_mul_stdBasis4 (f : Fin 4 → ℝ) (j : Fin 4) : ∑ s : Fin 4, f s * stdBasis4 s j = f j := by
  rw [Finset.sum_eq_single j (fun s _ hs => by simp [stdBasis4, Ne.symm hs]) (fun h => absurd (Finset.mem_univ j) h)]; simp [stdBasis4]
private lemma relu_eval_of_nonneg {x : ℝ} (h : 0 ≤ x) : VanillaActivation.relu.eval x = x := max_eq_left h
private lemma relu_eval_of_nonpos {x : ℝ} (h : x ≤ 0) : VanillaActivation.relu.eval x = 0 := max_eq_right h
private lemma relu_deriv_of_pos {x : ℝ} (h : 0 < x) : VanillaActivation.relu.deriv x = 1 := by simp [VanillaActivation.deriv, h]
private lemma relu_deriv_of_nonpos {x : ℝ} (h : x ≤ 0) : VanillaActivation.relu.deriv x = 0 := by simp [VanillaActivation.deriv, not_lt.mpr h]
def sigmoid2 (t : ℝ) : ℝ := Real.exp t / (Real.exp (-t) + Real.exp t)
lemma sigmoid2_pos (t : ℝ) : 0 < sigmoid2 t := div_pos (Real.exp_pos t) (add_pos (Real.exp_pos (-t)) (Real.exp_pos t))
lemma sigmoid2_lt_one (t : ℝ) : sigmoid2 t < 1 := by unfold sigmoid2; rw [div_lt_one (add_pos (Real.exp_pos (-t)) (Real.exp_pos t))]; linarith [Real.exp_pos (-t)]
lemma sigmoid2_strictMono {t₁ t₂ : ℝ} (h : t₁ < t₂) : sigmoid2 t₁ < sigmoid2 t₂ := by
  unfold sigmoid2
  rw [div_lt_div_iff₀ (add_pos (Real.exp_pos _) (Real.exp_pos _)) (add_pos (Real.exp_pos _) (Real.exp_pos _))]
  have h1 : Real.exp t₁ * Real.exp (-t₂) = Real.exp (t₁ - t₂) := by rw [← Real.exp_add, sub_eq_add_neg]
  have h2 : Real.exp t₂ * Real.exp (-t₁) = Real.exp (t₂ - t₁) := by rw [← Real.exp_add, sub_eq_add_neg]
  nlinarith [Real.exp_strictMono (show t₁ - t₂ < t₂ - t₁ by linarith)]
lemma sigmoid2_neg_eq (t : ℝ) : sigmoid2 (-t) = 1 / (1 + Real.exp (2 * t)) := by
  unfold sigmoid2
  rw [div_eq_div_iff (add_pos (Real.exp_pos _) (Real.exp_pos _)).ne' (by positivity), neg_neg]
  have hmul : Real.exp (-t) * Real.exp (2 * t) = Real.exp t := by rw [← Real.exp_add]; congr 1; ring
  linarith [hmul]
private lemma ceGrad_two_neg_pos (z : Fin 2 → ℝ) (t : ℝ) (h0 : z 0 = -t) (h1 : z 1 = t) :
    vanillaCELogitGrad z 0 0 = -sigmoid2 t ∧ vanillaCELogitGrad z 0 1 = sigmoid2 t := by
  have hsum : ∑ k : Fin 2, Real.exp (z k) = Real.exp (-t) + Real.exp t := by rw [Fin.sum_univ_two, h0, h1]
  have hd : Real.exp (-t) + Real.exp t ≠ 0 := (add_pos (Real.exp_pos (-t)) (Real.exp_pos t)).ne'
  exact ⟨by unfold vanillaCELogitGrad vanillaSoftmax sigmoid2; rw [hsum, h0]; simp only [↓reduceIte]; field_simp [hd]; ring,
         by unfold vanillaCELogitGrad vanillaSoftmax sigmoid2; rw [hsum, h1]; simp only [fin2_ne_10, ↓reduceIte, sub_zero]⟩
private lemma ceGrad_two_pos_neg (z : Fin 2 → ℝ) (t : ℝ) (h0 : z 0 = t) (h1 : z 1 = -t) :
    vanillaCELogitGrad z 1 0 = sigmoid2 t ∧ vanillaCELogitGrad z 1 1 = -sigmoid2 t := by
  have hsum : ∑ k : Fin 2, Real.exp (z k) = Real.exp (-t) + Real.exp t := by rw [Fin.sum_univ_two, h0, h1, add_comm]
  have hd : Real.exp (-t) + Real.exp t ≠ 0 := (add_pos (Real.exp_pos (-t)) (Real.exp_pos t)).ne'
  exact ⟨by unfold vanillaCELogitGrad vanillaSoftmax sigmoid2; rw [hsum, h0]; simp only [fin2_ne_01, ↓reduceIte, sub_zero],
         by unfold vanillaCELogitGrad vanillaSoftmax sigmoid2; rw [hsum, h1]; simp only [↓reduceIte]; field_simp [hd]; ring⟩

/-! ## Section 5: Part (a.2) — Explicit CNN Inter-Class Strict Separation on `D_4` (ReLU) -/
/-- Explicit integer CNN initialization on `D_4`: `W₀ = ![![2,-1,-1,-1], ![-2,1,1,1]]`, `b₀ = 0`, `A₀ = ![![1,-1], ![-1,1]]`. -/
def cnnInitD4 : TwoLayerParams 4 2 2 where
  W := Matrix.of fun c j => if c = 0 then (if j = 0 then 2 else -1) else (if j = 0 then -2 else 1)
  b := fun _ => 0
  A := Matrix.of fun c k => if c = k then 1 else -1
def etaD4 : ℝ := 1 / 200
private def q0Cnn : ℝ := sigmoid2 (1 / 4)
private def tCnn : ℝ := etaD4 * q0Cnn
private lemma swapParams_cnnInitD4 : swapParams cnnInitD4 = cnnInitD4 := by
  ext c j <;> dsimp only [swapParams, cnnInitD4]
  · fin_cases c <;> (by_cases hj : j = 0 <;> simp [swap2, hj])
  · fin_cases c <;> fin_cases j <;> simp [swap2]
private lemma cnnInitD4_step_u :
    let θu := cnnStep .relu etaD4 cnnInitD4 (stdBasis4 0) 0
    (∀ j : Fin 4, θu.W 0 j = if j = 0 then 2 + (1 / 2) * tCnn else -1) ∧
    (∀ j : Fin 4, θu.W 1 j = if j = 0 then -2 else 1 - (1 / 2) * tCnn) ∧
    θu.b 0 = (1 / 2) * tCnn ∧ θu.b 1 = -(3 / 2) * tCnn ∧
    θu.A 0 0 = 1 + (1 / 2) * tCnn ∧ θu.A 0 1 = -(1 + (1 / 2) * tCnn) ∧
    θu.A 1 0 = -(1 - (3 / 4) * tCnn) ∧ θu.A 1 1 = 1 - (3 / 4) * tCnn := by
  intro θu
  have hh0 : cnnHidden .relu cnnInitD4 (stdBasis4 0) 0 = 1 / 2 := by
    unfold cnnHidden; simp only [Fin.sum_univ_four, cyclicShift_stdBasis4, vecDot_stdBasis4, cnnInitD4,
      Matrix.of_apply, fin4_ne_10, fin4_ne_20, fin4_ne_30, ↓reduceIte, add_zero, VanillaActivation.eval, Paper.Vanilla.relu]; norm_num
  have hh1 : cnnHidden .relu cnnInitD4 (stdBasis4 0) 1 = 3 / 4 := by
    unfold cnnHidden; simp only [Fin.sum_univ_four, cyclicShift_stdBasis4, vecDot_stdBasis4, cnnInitD4,
      Matrix.of_apply, fin2_ne_10, fin4_ne_10, fin4_ne_20, fin4_ne_30, ↓reduceIte, add_zero, VanillaActivation.eval, Paper.Vanilla.relu]; norm_num
  have hf0 : cnnForward .relu cnnInitD4 (stdBasis4 0) 0 = -(1 / 4) := by
    unfold cnnForward; rw [Fin.sum_univ_two, hh0, hh1]; simp only [cnnInitD4, Matrix.of_apply, fin2_ne_10, ↓reduceIte]; ring
  have hf1 : cnnForward .relu cnnInitD4 (stdBasis4 0) 1 = 1 / 4 := by
    unfold cnnForward; rw [Fin.sum_univ_two, hh0, hh1]; simp only [cnnInitD4, Matrix.of_apply, fin2_ne_01, ↓reduceIte]; ring
  obtain ⟨hδ0, hδ1⟩ := ceGrad_two_neg_pos _ (1 / 4) hf0 hf1
  refine ⟨fun j => ?_, fun j => ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> dsimp only [θu, cnnStep, cnnGrad, TwoLayerParams.sub, TwoLayerParams.smul]
  · rw [Fin.sum_univ_two, hδ0, hδ1]; simp_rw [cyclicShift_stdBasis4, vecDot_stdBasis4]; rw [sum_mul_stdBasis4]
    simp only [cnnInitD4, Matrix.of_apply, fin2_ne_01, ↓reduceIte, add_zero]
    by_cases hj : j = 0 <;> (simp only [hj, ↓reduceIte, VanillaActivation.deriv]; norm_num; try (dsimp only [tCnn, q0Cnn]; ring))
  · rw [Fin.sum_univ_two, hδ0, hδ1]; simp_rw [cyclicShift_stdBasis4, vecDot_stdBasis4]; rw [sum_mul_stdBasis4]
    simp only [cnnInitD4, Matrix.of_apply, fin2_ne_10, ↓reduceIte, add_zero]
    by_cases hj : j = 0 <;> (simp only [hj, ↓reduceIte, VanillaActivation.deriv]; norm_num; try (dsimp only [tCnn, q0Cnn]; ring))
  · rw [Fin.sum_univ_two, hδ0, hδ1]; simp only [Fin.sum_univ_four, cyclicShift_stdBasis4, vecDot_stdBasis4, cnnInitD4,
      Matrix.of_apply, fin2_ne_01, fin4_ne_10, fin4_ne_20, fin4_ne_30, ↓reduceIte, add_zero, VanillaActivation.deriv]
    norm_num; dsimp only [tCnn, q0Cnn]; ring
  · rw [Fin.sum_univ_two, hδ0, hδ1]; simp only [Fin.sum_univ_four, cyclicShift_stdBasis4, vecDot_stdBasis4, cnnInitD4,
      Matrix.of_apply, fin2_ne_10, fin4_ne_10, fin4_ne_20, fin4_ne_30, ↓reduceIte, add_zero, VanillaActivation.deriv]
    norm_num; dsimp only [tCnn, q0Cnn]; ring
  · rw [hh0, hδ0]; simp only [cnnInitD4, Matrix.of_apply, ↓reduceIte]; dsimp only [tCnn, q0Cnn]; ring
  · rw [hh0, hδ1]; simp only [cnnInitD4, Matrix.of_apply, fin2_ne_01, ↓reduceIte]; dsimp only [tCnn, q0Cnn]; ring
  · rw [hh1, hδ0]; simp only [cnnInitD4, Matrix.of_apply, fin2_ne_10, ↓reduceIte]; dsimp only [tCnn, q0Cnn]; ring
  · rw [hh1, hδ1]; simp only [cnnInitD4, Matrix.of_apply, ↓reduceIte]; dsimp only [tCnn, q0Cnn]; ring
/-- **Theorem I.5(a.2) — Explicit Inter-Class Strict Separation on `D_4` (CNN, ReLU)**. -/
theorem cnn_d4_relu_strict_separation
    (y y₁ y₂ : Fin 2) (hy : y₁ ≠ y₂) (s₁ s₂ s₁' s₂' : Fin 4) :
    rawCommutator (cnnStep .relu etaD4) cnnInitD4 (d4Input y s₁) y (d4Input y s₂) y = 0 ∧
    normCommutator (cnnStep .relu etaD4) cnnInitD4 (d4Input y s₁) y (d4Input y s₂) y = 0 ∧
    0 < rawCommutator (cnnStep .relu etaD4) cnnInitD4 (d4Input y₁ s₁') y₁ (d4Input y₂ s₂') y₂ ∧
    0 < normCommutator (cnnStep .relu etaD4) cnnInitD4 (d4Input y₁ s₁') y₁ (d4Input y₂ s₂') y₂ := by
  have hintra : rawCommutator (cnnStep .relu etaD4) cnnInitD4 (d4Input y s₁) y (d4Input y s₂) y = 0 ∧
      normCommutator (cnnStep .relu etaD4) cnnInitD4 (d4Input y s₁) y (d4Input y s₂) y = 0 := by
    rw [show d4Input y s₂ = cyclicShift (s₂ - s₁) (d4Input y s₁) by
      rw [← cyclicShift_d4Input y s₁, ← cyclicShift_d4Input y s₂, cyclicShift_comp, sub_add_cancel]]
    exact cnn_orbit_commutator_eq_zero .relu etaD4 cnnInitD4 (s₂ - s₁) (d4Input y s₁) y
  have hinter_base :
      0 < rawCommutator (cnnStep .relu etaD4) cnnInitD4 (stdBasis4 0) 0 (negStdBasis4 0) 1 ∧
      0 < normCommutator (cnnStep .relu etaD4) cnnInitD4 (stdBasis4 0) 0 (negStdBasis4 0) 1 := by
    set θu := cnnStep .relu etaD4 cnnInitD4 (stdBasis4 0) 0
    set θw := cnnStep .relu etaD4 cnnInitD4 (negStdBasis4 0) 1
    have hθw_eq : θw = swapParams θu := by
      dsimp only [θw, θu, negStdBasis4]; rw [← swapParams_cnnInitD4, show (1 : Fin 2) = swap2 0 from rfl, cnnStep_swapParams, swapParams_cnnInitD4]
    have hθuw_eq : cnnStep .relu etaD4 θw (stdBasis4 0) 0 = swapParams (cnnStep .relu etaD4 θu (negStdBasis4 0) 1) := by
      rw [hθw_eq, show stdBasis4 0 = -negStdBasis4 0 from (neg_neg _).symm, show (0 : Fin 2) = swap2 1 from rfl, cnnStep_swapParams]
    have hq0_pos : 0 < q0Cnn := sigmoid2_pos (1 / 4)
    have heta_pos : (0 : ℝ) < etaD4 := by norm_num [etaD4]
    have ht_pos : 0 < tCnn := mul_pos heta_pos hq0_pos
    have ht_lt : tCnn < 1 / 200 := by have := sigmoid2_lt_one (1 / 4); dsimp only [tCnn, etaD4, q0Cnn]; nlinarith
    obtain ⟨huW0, huW1, hub0, hub1, huA00, huA01, huA10, huA11⟩ := cnnInitD4_step_u
    set z_wu : ℝ := 1 / 4 + (3 / 2) * tCnn - (3 / 32) * tCnn ^ 2
    have hq_gt : q0Cnn < sigmoid2 z_wu := sigmoid2_strictMono (by dsimp only [z_wu]; nlinarith)
    have hwu_h0 : cnnHidden .relu θu (negStdBasis4 0) 0 = (3 / 4) * (1 + (1 / 2) * tCnn) := by
      unfold cnnHidden; dsimp only [θu]; simp only [Fin.sum_univ_four, cyclicShift_negStdBasis4, vecDot_negStdBasis4, huW0, hub0, ↓reduceIte, fin4_ne_10, fin4_ne_20, fin4_ne_30]
      rw [relu_eval_of_nonpos (by linarith), relu_eval_of_nonneg (by linarith)]; ring
    have hwu_h1 : cnnHidden .relu θu (negStdBasis4 0) 1 = 1 / 2 - (3 / 8) * tCnn := by
      unfold cnnHidden; dsimp only [θu]; simp only [Fin.sum_univ_four, cyclicShift_negStdBasis4, vecDot_negStdBasis4, huW1, hub1, ↓reduceIte, fin4_ne_10, fin4_ne_20, fin4_ne_30]
      rw [relu_eval_of_nonneg (by linarith), relu_eval_of_nonpos (by linarith)]; ring
    have hwu_f0 : cnnForward .relu θu (negStdBasis4 0) 0 = z_wu := by
      unfold cnnForward; rw [Fin.sum_univ_two, hwu_h0, hwu_h1, huA00, huA10]; dsimp only [z_wu]; ring
    have hwu_f1 : cnnForward .relu θu (negStdBasis4 0) 1 = -z_wu := by
      unfold cnnForward; rw [Fin.sum_univ_two, hwu_h0, hwu_h1, huA01, huA11]; dsimp only [z_wu]; ring
    obtain ⟨hwu_δ0, hwu_δ1⟩ := ceGrad_two_pos_neg _ z_wu hwu_f0 hwu_f1
    have hwu_b0 : (cnnStep .relu etaD4 θu (negStdBasis4 0) 1).b 0 = (1 / 2) * tCnn - (3 / 2) * etaD4 * (1 + (1 / 2) * tCnn) * sigmoid2 z_wu := by
      dsimp only [cnnStep, cnnGrad, TwoLayerParams.sub, TwoLayerParams.smul]; rw [hub0, Fin.sum_univ_two, huA00, huA01, hwu_δ0, hwu_δ1]
      dsimp only [θu]; simp only [Fin.sum_univ_four, cyclicShift_negStdBasis4, vecDot_negStdBasis4, huW0, ↓reduceIte, fin4_ne_10, fin4_ne_20, fin4_ne_30]
      rw [relu_deriv_of_nonpos (by linarith), relu_deriv_of_pos (by linarith)]; ring
    have hwu_b1 : (cnnStep .relu etaD4 θu (negStdBasis4 0) 1).b 1 = -(3 / 2) * tCnn + (1 / 2) * etaD4 * (1 - (3 / 4) * tCnn) * sigmoid2 z_wu := by
      dsimp only [cnnStep, cnnGrad, TwoLayerParams.sub, TwoLayerParams.smul]; rw [hub1, Fin.sum_univ_two, huA10, huA11, hwu_δ0, hwu_δ1]
      dsimp only [θu]; simp only [Fin.sum_univ_four, cyclicShift_negStdBasis4, vecDot_negStdBasis4, huW1, ↓reduceIte, fin4_ne_10, fin4_ne_20, fin4_ne_30]
      rw [relu_deriv_of_pos (by linarith), relu_deriv_of_nonpos (by linarith)]; ring
    have hraw_pos : 0 < rawCommutator (cnnStep .relu etaD4) cnnInitD4 (stdBasis4 0) 0 (negStdBasis4 0) 1 :=
      paramNorm_pos_of_b_ne_zero (c := 0) (by rw [hθuw_eq]; dsimp only [TwoLayerParams.sub, swapParams, swap2]; simp only [↓reduceIte]; rw [hwu_b0, hwu_b1]; exact ne_of_lt (by dsimp only [tCnn] at *; nlinarith [mul_pos heta_pos (mul_pos ht_pos (lt_trans hq0_pos hq_gt))]))
    have hdu_pos : 0 < paramNorm (θu.sub cnnInitD4) := paramNorm_pos_of_b_ne_zero (c := 0) (by dsimp only [TwoLayerParams.sub, cnnInitD4]; rw [hub0]; exact ne_of_gt (by linarith))
    have hdw_pos : 0 < paramNorm (θw.sub cnnInitD4) := by rw [hθw_eq, ← swapParams_cnnInitD4, ← swapParams_sub, paramNorm_swapParams]; exact hdu_pos
    exact ⟨hraw_pos, div_pos hraw_pos (mul_pos hdu_pos hdw_pos)⟩
  have hred : ∀ s s' : Fin 4, 0 < rawCommutator (cnnStep .relu etaD4) cnnInitD4 (stdBasis4 s) 0 (negStdBasis4 s') 1 ∧
      0 < normCommutator (cnnStep .relu etaD4) cnnInitD4 (stdBasis4 s) 0 (negStdBasis4 s') 1 := fun s s' => by
    rw [← cyclicShift_stdBasis4 s, ← cyclicShift_negStdBasis4 s']; unfold normCommutator rawCommutator; simp only [cnnStep_shift_invariant]; exact hinter_base
  have hinter : 0 < rawCommutator (cnnStep .relu etaD4) cnnInitD4 (d4Input y₁ s₁') y₁ (d4Input y₂ s₂') y₂ ∧
      0 < normCommutator (cnnStep .relu etaD4) cnnInitD4 (d4Input y₁ s₁') y₁ (d4Input y₂ s₂') y₂ := by
    fin_cases y₁ <;> fin_cases y₂ <;> try exact absurd rfl hy
    · simp only [d4Input]; exact hred s₁' s₂'
    · simp only [d4Input]; rw [rawCommutator_symm, normCommutator_symm]; exact hred s₂' s₁'
  exact ⟨hintra.1, hintra.2, hinter.1, hinter.2⟩

/-! ## Section 6: 2-Layer FC MLP and Part (b) Explicit Rational Counterexample (ReLU) -/
def mlpHidden {d m C : ℕ} (σ : VanillaActivation) (θ : TwoLayerParams d m C) (x : Fin d → ℝ) (c : Fin m) : ℝ :=
  σ.eval (vecDot (θ.W c) x + θ.b c)
def mlpForward {d m C : ℕ} (σ : VanillaActivation) (θ : TwoLayerParams d m C) (x : Fin d → ℝ) (k : Fin C) : ℝ :=
  ∑ c : Fin m, θ.A c k * mlpHidden σ θ x c
def mlpGrad {d m C : ℕ} (σ : VanillaActivation) (θ : TwoLayerParams d m C) (x : Fin d → ℝ) (y : Fin C) : TwoLayerParams d m C :=
  { W := fun c j => (∑ k : Fin C, θ.A c k * vanillaCELogitGrad (mlpForward σ θ x) y k) * σ.deriv (vecDot (θ.W c) x + θ.b c) * x j
    b := fun c => (∑ k : Fin C, θ.A c k * vanillaCELogitGrad (mlpForward σ θ x) y k) * σ.deriv (vecDot (θ.W c) x + θ.b c)
    A := fun c k => mlpHidden σ θ x c * vanillaCELogitGrad (mlpForward σ θ x) y k }
def mlpStep {d m C : ℕ} (σ : VanillaActivation) (η : ℝ) (θ : TwoLayerParams d m C) (x : Fin d → ℝ) (y : Fin C) : TwoLayerParams d m C :=
  θ.sub ((mlpGrad σ θ x y).smul η)
private lemma mlpGrad_swapParams {d : ℕ} (σ : VanillaActivation) (θ : TwoLayerParams d 2 2) (x : Fin d → ℝ) (y : Fin 2) :
    mlpGrad σ (swapParams θ) (-x) (swap2 y) = swapParams (mlpGrad σ θ x y) := by
  have hh : ∀ c : Fin 2, mlpHidden σ (swapParams θ) (-x) c = mlpHidden σ θ x (swap2 c) := fun c => by
    unfold mlpHidden; rw [vecDot_swapParams_neg]; rfl
  have hf : mlpForward σ (swapParams θ) (-x) = fun k => mlpForward σ θ x (swap2 k) := by
    funext k; unfold mlpForward; rw [← sum_swap2]
    exact Finset.sum_congr rfl fun c _ => by rw [hh, swap2_invol]; dsimp only [swapParams]; rw [swap2_invol]
  have hv : ∀ c : Fin 2, vecDot (fun j => -θ.W (swap2 c) j) (-x) = vecDot (θ.W (swap2 c)) x := fun c =>
    vecDot_swapParams_neg θ c x
  ext c j <;> (dsimp only [mlpGrad]; rw [hf])
  · dsimp only [swapParams]; rw [sum_A_ceGrad_swap2 θ (mlpForward σ θ x) c y, hv c, Pi.neg_apply]; ring
  · dsimp only [swapParams]; rw [sum_A_ceGrad_swap2 θ (mlpForward σ θ x) c y, hv c]
  · rw [hh, ceGrad_swap2]; rfl
private lemma mlpStep_swapParams {d : ℕ} (σ : VanillaActivation) (η : ℝ) (θ : TwoLayerParams d 2 2) (x : Fin d → ℝ) (y : Fin 2) : mlpStep σ η (swapParams θ) (-x) (swap2 y) = swapParams (mlpStep σ η θ x y) := by unfold mlpStep; rw [mlpGrad_swapParams, ← swapParams_smul, ← swapParams_sub]
/-- Explicit integer FC MLP initialization on `D_4`: `W₀ = ![![1,1,1,1], ![-1,-1,-1,-1]]`, `b₀ = 0`, `A₀ = ![![1,-1], ![-1,1]]`. -/
def mlpInitD4 : TwoLayerParams 4 2 2 where
  W := Matrix.of fun c _ => if c = 0 then 1 else -1
  b := fun _ => 0
  A := Matrix.of fun c k => if c = k then 1 else -1
private def q0Mlp : ℝ := sigmoid2 (-1)
private lemma swapParams_mlpInitD4 : swapParams mlpInitD4 = mlpInitD4 := by
  ext c j <;> dsimp only [swapParams, mlpInitD4]
  · fin_cases c <;> simp [swap2]
  · fin_cases c <;> fin_cases j <;> simp [swap2]
private lemma mlpInitD4_grad_class0 (s : Fin 4) :
    let g := mlpGrad .relu mlpInitD4 (stdBasis4 s) 0
    (∀ j : Fin 4, g.W 0 j = if j = s then -2 * q0Mlp else 0) ∧ (∀ j : Fin 4, g.W 1 j = 0) ∧
    g.b 0 = -2 * q0Mlp ∧ g.b 1 = 0 ∧ g.A 0 0 = -q0Mlp ∧ g.A 0 1 = q0Mlp ∧ (∀ k : Fin 2, g.A 1 k = 0) := by
  intro g
  have hh0 : mlpHidden .relu mlpInitD4 (stdBasis4 s) 0 = 1 := by
    unfold mlpHidden; rw [vecDot_stdBasis4]; simp only [mlpInitD4, Matrix.of_apply, ↓reduceIte, add_zero]; exact relu_eval_of_nonneg (by norm_num)
  have hh1 : mlpHidden .relu mlpInitD4 (stdBasis4 s) 1 = 0 := by
    unfold mlpHidden; rw [vecDot_stdBasis4]; simp only [mlpInitD4, Matrix.of_apply, fin2_ne_10, ↓reduceIte, add_zero]; exact relu_eval_of_nonpos (by norm_num)
  have hf0 : mlpForward .relu mlpInitD4 (stdBasis4 s) 0 = -(-1) := by
    unfold mlpForward; rw [Fin.sum_univ_two, hh0, hh1]; simp only [mlpInitD4, Matrix.of_apply, fin2_ne_10, ↓reduceIte]; ring
  have hf1 : mlpForward .relu mlpInitD4 (stdBasis4 s) 1 = -1 := by
    unfold mlpForward; rw [Fin.sum_univ_two, hh0, hh1]; simp only [mlpInitD4, Matrix.of_apply, fin2_ne_01, ↓reduceIte]; ring
  obtain ⟨hδ0, hδ1⟩ := ceGrad_two_neg_pos _ (-1) hf0 hf1
  have hd0 : VanillaActivation.relu.deriv (vecDot (mlpInitD4.W 0) (stdBasis4 s) + mlpInitD4.b 0) = 1 := by
    rw [vecDot_stdBasis4]; simp only [mlpInitD4, Matrix.of_apply, ↓reduceIte, add_zero]; exact relu_deriv_of_pos (by norm_num)
  have hd1 : VanillaActivation.relu.deriv (vecDot (mlpInitD4.W 1) (stdBasis4 s) + mlpInitD4.b 1) = 0 := by
    rw [vecDot_stdBasis4]; simp only [mlpInitD4, Matrix.of_apply, fin2_ne_10, ↓reduceIte, add_zero]; exact relu_deriv_of_nonpos (by norm_num)
  refine ⟨fun j => ?_, fun j => ?_, ?_, ?_, ?_, ?_, fun k => ?_⟩ <;> dsimp only [g, mlpGrad]
  · rw [Fin.sum_univ_two, hδ0, hδ1, hd0]; simp only [mlpInitD4, Matrix.of_apply, fin2_ne_01, ↓reduceIte, stdBasis4]
    split_ifs <;> ((try dsimp only [q0Mlp]); ring)
  · rw [hd1]; ring
  · rw [Fin.sum_univ_two, hδ0, hδ1, hd0]; simp only [mlpInitD4, Matrix.of_apply, fin2_ne_01, ↓reduceIte]; dsimp only [q0Mlp]; ring
  · rw [hd1]; ring
  · rw [hh0, hδ0]; dsimp only [q0Mlp]; ring
  · rw [hh0, hδ1]; dsimp only [q0Mlp]; ring
  · rw [hh1]; ring
private lemma mlp_relu_q0_gt_scaled_q1 :
    let z₁ := (1 + etaD4 * q0Mlp) * (1 + 2 * etaD4 * q0Mlp)
    (1 + etaD4 * q0Mlp) * sigmoid2 (-z₁) < q0Mlp := by
  intro z₁
  have ht_pos : 0 < etaD4 * q0Mlp := mul_pos (by norm_num [etaD4]) (sigmoid2_pos (-1))
  have hq0_eq : q0Mlp = 1 / (1 + Real.exp 2) := by dsimp only [q0Mlp]; rw [sigmoid2_neg_eq 1, mul_one]
  nth_rw 2 [hq0_eq]; rw [sigmoid2_neg_eq z₁, mul_one_div, div_lt_div_iff₀ (by positivity) (by positivity), one_mul]
  set δ : ℝ := 6 * (etaD4 * q0Mlp) + 4 * (etaD4 * q0Mlp) ^ 2
  have hexp_split : Real.exp (2 * z₁) = Real.exp 2 * Real.exp δ := by rw [show 2 * z₁ = 2 + δ by dsimp only [z₁, δ]; ring, Real.exp_add]
  rw [hexp_split]
  nlinarith [Real.add_one_le_exp δ, Real.one_lt_exp_iff.mpr (show (0 : ℝ) < 2 by norm_num), show 6 * (etaD4 * q0Mlp) < δ by dsimp only [δ]; nlinarith]
/-- **Theorem I.5(b) — Explicit Rational MLP Counterexample (ReLU) on `D_4`**:
every inter-class pair has `C_raw = C_norm = 0`, while every distinct intra-class pair
(`s₁ ≠ s₂`) has `0 < C_raw` and `0 < C_norm` (strict inversion in both metrics). -/
theorem mlp_d4_relu_counterexample
    (y y₁ y₂ : Fin 2) (hy : y₁ ≠ y₂) (s₁ s₂ s₁' s₂' : Fin 4) (hs : s₁ ≠ s₂) :
    rawCommutator (mlpStep .relu etaD4) mlpInitD4 (d4Input y₁ s₁') y₁ (d4Input y₂ s₂') y₂ = 0 ∧
    normCommutator (mlpStep .relu etaD4) mlpInitD4 (d4Input y₁ s₁') y₁ (d4Input y₂ s₂') y₂ = 0 ∧
    0 < rawCommutator (mlpStep .relu etaD4) mlpInitD4 (d4Input y s₁) y (d4Input y s₂) y ∧
    0 < normCommutator (mlpStep .relu etaD4) mlpInitD4 (d4Input y s₁) y (d4Input y s₂) y := by
  have ht_pos : 0 < etaD4 * q0Mlp := mul_pos (by norm_num [etaD4]) (sigmoid2_pos (-1))
  have ht_lt : etaD4 * q0Mlp < 1 / 200 := by have hq : q0Mlp < 1 := sigmoid2_lt_one (-1); dsimp only [etaD4]; nlinarith
  have hgw_u : ∀ s s' : Fin 4,
      mlpGrad .relu (mlpStep .relu etaD4 mlpInitD4 (stdBasis4 s) 0) (negStdBasis4 s') 1 =
        mlpGrad .relu mlpInitD4 (negStdBasis4 s') 1 := by
    intro s s'; obtain ⟨huW0, huW1, hub0, hub1, _, _, huA1⟩ := mlpInitD4_grad_class0 s
    set θu := mlpStep .relu etaD4 mlpInitD4 (stdBasis4 s) 0
    have hpre0 : vecDot (θu.W 0) (negStdBasis4 s') + θu.b 0 ≤ 0 := by
      rw [vecDot_negStdBasis4]; dsimp only [θu, mlpStep, TwoLayerParams.sub, TwoLayerParams.smul]
      rw [huW0 s', hub0]; simp only [mlpInitD4, Matrix.of_apply, ↓reduceIte]; split_ifs <;> linarith
    have hpre1 : vecDot (θu.W 1) (negStdBasis4 s') + θu.b 1 = vecDot (mlpInitD4.W 1) (negStdBasis4 s') + mlpInitD4.b 1 := by
      rw [vecDot_negStdBasis4, vecDot_negStdBasis4]; dsimp only [θu, mlpStep, TwoLayerParams.sub, TwoLayerParams.smul]; rw [huW1 s', hub1]; ring
    have hh0 : mlpHidden .relu θu (negStdBasis4 s') 0 = 0 := relu_eval_of_nonpos hpre0
    have hh0' : mlpHidden .relu mlpInitD4 (negStdBasis4 s') 0 = 0 := by
      unfold mlpHidden; rw [vecDot_negStdBasis4]; simp only [mlpInitD4, Matrix.of_apply, ↓reduceIte, add_zero]; exact relu_eval_of_nonpos (by norm_num)
    have hh1 : mlpHidden .relu θu (negStdBasis4 s') 1 = mlpHidden .relu mlpInitD4 (negStdBasis4 s') 1 := by unfold mlpHidden; rw [hpre1]
    have hA1 : ∀ k : Fin 2, θu.A 1 k = mlpInitD4.A 1 k := fun k => by dsimp only [θu, mlpStep, TwoLayerParams.sub, TwoLayerParams.smul]; rw [huA1 k]; ring
    have hf : mlpForward .relu θu (negStdBasis4 s') = mlpForward .relu mlpInitD4 (negStdBasis4 s') := by
      funext k; unfold mlpForward; rw [Fin.sum_univ_two, Fin.sum_univ_two, hh0, hh0', hh1, hA1 k]; ring
    have hd0 : VanillaActivation.relu.deriv (vecDot (θu.W 0) (negStdBasis4 s') + θu.b 0) = 0 := relu_deriv_of_nonpos hpre0
    have hd0' : VanillaActivation.relu.deriv (vecDot (mlpInitD4.W 0) (negStdBasis4 s') + mlpInitD4.b 0) = 0 := by rw [vecDot_negStdBasis4]; simp only [mlpInitD4, Matrix.of_apply, ↓reduceIte, add_zero]; exact relu_deriv_of_nonpos (by norm_num)
    ext c j <;> dsimp only [mlpGrad] <;> rcases fin2_cases c with rfl | rfl
    · rw [hd0, hd0']; ring
    · rw [hf, hpre1, Fin.sum_univ_two, Fin.sum_univ_two, hA1 0, hA1 1]
    · rw [hd0, hd0']; ring
    · rw [hf, hpre1, Fin.sum_univ_two, Fin.sum_univ_two, hA1 0, hA1 1]
    · rw [hh0, hh0']; ring
    · rw [hf, hh1]
  have hinter_zero : ∀ s s' : Fin 4,
      rawCommutator (mlpStep .relu etaD4) mlpInitD4 (stdBasis4 s) 0 (negStdBasis4 s') 1 = 0 ∧
      normCommutator (mlpStep .relu etaD4) mlpInitD4 (stdBasis4 s) 0 (negStdBasis4 s') 1 = 0 := by
    intro s s'
    have hgu_w : mlpGrad .relu (mlpStep .relu etaD4 mlpInitD4 (negStdBasis4 s') 1) (stdBasis4 s) 0 = mlpGrad .relu mlpInitD4 (stdBasis4 s) 0 := by
      have h1 : mlpStep .relu etaD4 mlpInitD4 (negStdBasis4 s') 1 = swapParams (mlpStep .relu etaD4 mlpInitD4 (stdBasis4 s') 0) := by
        dsimp only [negStdBasis4]; rw [← swapParams_mlpInitD4, show (1 : Fin 2) = swap2 0 from rfl, mlpStep_swapParams, swapParams_mlpInitD4]
      calc mlpGrad .relu (mlpStep .relu etaD4 mlpInitD4 (negStdBasis4 s') 1) (stdBasis4 s) 0
          = mlpGrad .relu (swapParams (mlpStep .relu etaD4 mlpInitD4 (stdBasis4 s') 0)) (-negStdBasis4 s) (swap2 1) := by
              rw [h1, show stdBasis4 s = -negStdBasis4 s from (neg_neg _).symm]; rfl
        _ = swapParams (mlpGrad .relu (mlpStep .relu etaD4 mlpInitD4 (stdBasis4 s') 0) (negStdBasis4 s) 1) := mlpGrad_swapParams ..
        _ = swapParams (mlpGrad .relu mlpInitD4 (negStdBasis4 s) 1) := by rw [hgw_u s' s]
        _ = mlpGrad .relu (swapParams mlpInitD4) (-negStdBasis4 s) (swap2 1) := (mlpGrad_swapParams ..).symm
        _ = mlpGrad .relu mlpInitD4 (stdBasis4 s) 0 := by rw [swapParams_mlpInitD4, show -negStdBasis4 s = stdBasis4 s from neg_neg _]; rfl
    have heq : mlpStep .relu etaD4 (mlpStep .relu etaD4 mlpInitD4 (stdBasis4 s) 0) (negStdBasis4 s') 1 =
        mlpStep .relu etaD4 (mlpStep .relu etaD4 mlpInitD4 (negStdBasis4 s') 1) (stdBasis4 s) 0 := by
      change (mlpStep .relu etaD4 mlpInitD4 (stdBasis4 s) 0).sub ((mlpGrad .relu (mlpStep .relu etaD4 mlpInitD4 (stdBasis4 s) 0) (negStdBasis4 s') 1).smul etaD4) =
        (mlpStep .relu etaD4 mlpInitD4 (negStdBasis4 s') 1).sub ((mlpGrad .relu (mlpStep .relu etaD4 mlpInitD4 (negStdBasis4 s') 1) (stdBasis4 s) 0).smul etaD4)
      rw [hgw_u s s', hgu_w]; ext c j <;> dsimp only [mlpStep, TwoLayerParams.sub, TwoLayerParams.smul] <;> ring
    have hraw : rawCommutator (mlpStep .relu etaD4) mlpInitD4 (stdBasis4 s) 0 (negStdBasis4 s') 1 = 0 := by unfold rawCommutator; rw [heq]; exact paramNorm_sub_self _
    exact ⟨hraw, by simp [normCommutator, hraw]⟩
  have hintra0 :
      0 < rawCommutator (mlpStep .relu etaD4) mlpInitD4 (stdBasis4 s₁) 0 (stdBasis4 s₂) 0 ∧
      0 < normCommutator (mlpStep .relu etaD4) mlpInitD4 (stdBasis4 s₁) 0 (stdBasis4 s₂) 0 := by
    obtain ⟨h1W0, _, h1b0, _, _, _, _⟩ := mlpInitD4_grad_class0 s₁
    obtain ⟨h2W0, h2W1, h2b0, h2b1, h2A00, h2A01, _⟩ := mlpInitD4_grad_class0 s₂
    set θ₁ := mlpStep .relu etaD4 mlpInitD4 (stdBasis4 s₁) 0
    set θ₂ := mlpStep .relu etaD4 mlpInitD4 (stdBasis4 s₂) 0
    set z₁ := (1 + etaD4 * q0Mlp) * (1 + 2 * etaD4 * q0Mlp)
    have h12_W0s1 : (mlpStep .relu etaD4 θ₁ (stdBasis4 s₂) 0).W 0 s₁ = 1 + 2 * etaD4 * q0Mlp := by
      change θ₁.W 0 s₁ - etaD4 * ((∑ k, θ₁.A 0 k * vanillaCELogitGrad (mlpForward .relu θ₁ (stdBasis4 s₂)) 0 k) *
        VanillaActivation.relu.deriv (vecDot (θ₁.W 0) (stdBasis4 s₂) + θ₁.b 0) * stdBasis4 s₂ s₁) = _
      have hs0 : stdBasis4 s₂ s₁ = 0 := by simp [stdBasis4, hs]
      rw [hs0]; dsimp only [θ₁, mlpStep, TwoLayerParams.sub, TwoLayerParams.smul]
      rw [h1W0 s₁]; simp only [mlpInitD4, Matrix.of_apply, ↓reduceIte]; ring
    have h2_h0 : mlpHidden .relu θ₂ (stdBasis4 s₁) 0 = 1 + 2 * etaD4 * q0Mlp := by
      unfold mlpHidden; rw [vecDot_stdBasis4]; dsimp only [θ₂, mlpStep, TwoLayerParams.sub, TwoLayerParams.smul]
      rw [h2W0 s₁, h2b0]; simp only [mlpInitD4, Matrix.of_apply, ↓reduceIte, hs]; rw [relu_eval_of_nonneg (by linarith)]; ring
    have h2_h1 : mlpHidden .relu θ₂ (stdBasis4 s₁) 1 = 0 := by
      unfold mlpHidden; rw [vecDot_stdBasis4]; dsimp only [θ₂, mlpStep, TwoLayerParams.sub, TwoLayerParams.smul]
      rw [h2W1 s₁, h2b1]; simp only [mlpInitD4, Matrix.of_apply, fin2_ne_10, ↓reduceIte]; exact relu_eval_of_nonpos (by linarith)
    have h2_f0 : mlpForward .relu θ₂ (stdBasis4 s₁) 0 = -(-z₁) := by
      unfold mlpForward; rw [Fin.sum_univ_two, h2_h0, h2_h1]; dsimp only [θ₂, mlpStep, TwoLayerParams.sub, TwoLayerParams.smul]
      rw [h2A00]; simp only [mlpInitD4, Matrix.of_apply, ↓reduceIte]; dsimp only [z₁]; ring
    have h2_f1 : mlpForward .relu θ₂ (stdBasis4 s₁) 1 = -z₁ := by
      unfold mlpForward; rw [Fin.sum_univ_two, h2_h0, h2_h1]; dsimp only [θ₂, mlpStep, TwoLayerParams.sub, TwoLayerParams.smul]
      rw [h2A01]; simp only [mlpInitD4, Matrix.of_apply, fin2_ne_01, ↓reduceIte]; dsimp only [z₁]; ring
    obtain ⟨h2_δ0, h2_δ1⟩ := ceGrad_two_neg_pos _ (-z₁) h2_f0 h2_f1
    have h21_W0s1 : (mlpStep .relu etaD4 θ₂ (stdBasis4 s₁) 0).W 0 s₁ = 1 + 2 * etaD4 * (1 + etaD4 * q0Mlp) * sigmoid2 (-z₁) := by
      have hd0 : VanillaActivation.relu.deriv (vecDot (θ₂.W 0) (stdBasis4 s₁) + θ₂.b 0) = 1 := by
        rw [vecDot_stdBasis4]; dsimp only [θ₂, mlpStep, TwoLayerParams.sub, TwoLayerParams.smul]
        rw [h2W0 s₁, h2b0]; simp only [mlpInitD4, Matrix.of_apply, ↓reduceIte, hs]; exact relu_deriv_of_pos (by linarith)
      dsimp only [mlpStep, mlpGrad, TwoLayerParams.sub, TwoLayerParams.smul]
      rw [Fin.sum_univ_two, h2_δ0, h2_δ1, hd0]; dsimp only [θ₂, mlpStep, TwoLayerParams.sub, TwoLayerParams.smul]
      rw [h2W0 s₁, h2A00, h2A01]; simp only [mlpInitD4, Matrix.of_apply, stdBasis4, fin2_ne_01, ↓reduceIte, hs]; ring
    have hraw : 0 < rawCommutator (mlpStep .relu etaD4) mlpInitD4 (stdBasis4 s₁) 0 (stdBasis4 s₂) 0 := by
      refine paramNorm_pos_of_W_ne_zero (c := 0) (j := s₁) ?_
      dsimp only [TwoLayerParams.sub]; rw [h12_W0s1, h21_W0s1]
      have hlt := mlp_relu_q0_gt_scaled_q1
      have heta : (0 : ℝ) < etaD4 := by norm_num [etaD4]
      exact ne_of_gt (by dsimp only [z₁] at *; nlinarith)
    have hd1 : 0 < paramNorm (θ₁.sub mlpInitD4) := paramNorm_pos_of_b_ne_zero (c := 0) (by dsimp only [θ₁, mlpStep, TwoLayerParams.sub, TwoLayerParams.smul]; rw [h1b0]; simp only [mlpInitD4]; exact ne_of_gt (by linarith))
    have hd2 : 0 < paramNorm (θ₂.sub mlpInitD4) := paramNorm_pos_of_b_ne_zero (c := 0) (by dsimp only [θ₂, mlpStep, TwoLayerParams.sub, TwoLayerParams.smul]; rw [h2b0]; simp only [mlpInitD4]; exact ne_of_gt (by linarith))
    exact ⟨hraw, div_pos hraw (mul_pos hd1 hd2)⟩
  have hintra1 :
      0 < rawCommutator (mlpStep .relu etaD4) mlpInitD4 (negStdBasis4 s₁) 1 (negStdBasis4 s₂) 1 ∧
      0 < normCommutator (mlpStep .relu etaD4) mlpInitD4 (negStdBasis4 s₁) 1 (negStdBasis4 s₂) 1 := by
    have hraw_eq : rawCommutator (mlpStep .relu etaD4) mlpInitD4 (negStdBasis4 s₁) 1 (negStdBasis4 s₂) 1 =
        rawCommutator (mlpStep .relu etaD4) mlpInitD4 (stdBasis4 s₁) 0 (stdBasis4 s₂) 0 := by
      unfold rawCommutator negStdBasis4; nth_rw 1 [← swapParams_mlpInitD4]; nth_rw 2 [← swapParams_mlpInitD4]
      rw [show (1 : Fin 2) = swap2 0 from rfl, mlpStep_swapParams, mlpStep_swapParams, mlpStep_swapParams, mlpStep_swapParams, ← swapParams_sub, paramNorm_swapParams]
    have hd : ∀ s : Fin 4, paramNorm ((mlpStep .relu etaD4 mlpInitD4 (negStdBasis4 s) 1).sub mlpInitD4) =
        paramNorm ((mlpStep .relu etaD4 mlpInitD4 (stdBasis4 s) 0).sub mlpInitD4) := fun s => by
      dsimp only [negStdBasis4]; nth_rw 1 [← swapParams_mlpInitD4]; nth_rw 2 [← swapParams_mlpInitD4]
      rw [show (1 : Fin 2) = swap2 0 from rfl, mlpStep_swapParams, ← swapParams_sub, paramNorm_swapParams]
    unfold normCommutator; rw [hraw_eq, hd s₁, hd s₂]; exact hintra0
  have hinter : rawCommutator (mlpStep .relu etaD4) mlpInitD4 (d4Input y₁ s₁') y₁ (d4Input y₂ s₂') y₂ = 0 ∧
      normCommutator (mlpStep .relu etaD4) mlpInitD4 (d4Input y₁ s₁') y₁ (d4Input y₂ s₂') y₂ = 0 := by
    fin_cases y₁ <;> fin_cases y₂ <;> try exact absurd rfl hy
    · simp only [d4Input]; exact hinter_zero s₁' s₂'
    · simp only [d4Input]; rw [rawCommutator_symm, normCommutator_symm]; exact hinter_zero s₂' s₁'
  have hintra : 0 < rawCommutator (mlpStep .relu etaD4) mlpInitD4 (d4Input y s₁) y (d4Input y s₂) y ∧
      0 < normCommutator (mlpStep .relu etaD4) mlpInitD4 (d4Input y s₁) y (d4Input y s₂) y := by
    fin_cases y
    · simp only [d4Input]; exact hintra0
    · simp only [d4Input]; exact hintra1
  exact ⟨hinter.1, hinter.2, hintra.1, hintra.2⟩

end
end
end Paper.CoherentFitting
