module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Paper.Math.Kronecker.SpectralTruncation
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 4: Arbitrary-Depth Rational Effective-Rate Law (Theorem 1.4) -/

/-- Layer-`i` weight effective rate `c_i / c_{i+1}` induced by Kronecker copy multiplicities `c`. -/
def kroneckerWeightRate {L : ℕ} (c : Fin (L + 2) → ℕ) (i : Fin (L + 1)) : ℝ :=
  (c i.castSucc : ℝ) / (c i.succ : ℝ)

/-- Layer-`i` bias effective rate `1 / c_{i+1}` induced by Kronecker copy multiplicities `c`. -/
def kroneckerBiasRate {L : ℕ} (c : Fin (L + 2) → ℕ) (i : Fin (L + 1)) : ℝ :=
  (1 : ℝ) / (c i.succ : ℝ)

/-- Arbitrary-depth Kronecker copy embedding `Params n → Params (fun i => c i * n i)`:
copies incoming activations `c_i` times and averages incoming weights by `(c_i)⁻¹`. -/
def kroneckerEmbed {L : ℕ} {n : Fin (L + 2) → ℕ} (c : Fin (L + 2) → ℕ)
    (_hc : ∀ i, 0 < c i) (θ : Params n) : Params (fun i => c i * n i) :=
  fun i =>
    { W := fun r k =>
        (c i.castSucc : ℝ)⁻¹ *
          (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
            ⟨k.val / c i.castSucc, Nat.div_lt_of_lt_mul k.isLt⟩
      b := fun r => (θ i).b ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ }

def kronEquiv (m a : ℕ) (hm : 0 < m) : Fin a × Fin m ≃ Fin (m * a) where
  toFun p := ⟨m * p.1.val + p.2.val, by
    have h1 : p.1.val + 1 ≤ a := p.1.isLt
    have h2 : p.2.val < m := p.2.isLt
    nlinarith⟩
  invFun j := (⟨j.val / m, Nat.div_lt_of_lt_mul j.isLt⟩, ⟨j.val % m, Nat.mod_lt j.val hm⟩)
  left_inv p := by
    rcases p with ⟨t, q⟩
    ext
    · dsimp
      rw [Nat.mul_add_div hm, Nat.div_eq_of_lt q.isLt, add_zero]
    · dsimp
      rw [Nat.mul_add_mod, Nat.mod_eq_of_lt q.isLt]
  right_inv j := by
    ext; dsimp; exact Nat.div_add_mod j.val m

private lemma kroneckerEmbed_activations {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ i, 0 < c i) (hc0 : c 0 = 1)
    (σ : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ) :
    ∀ (t : Fin (L + 2)) (r : Fin (c t * n t)),
      activations σ (kroneckerEmbed c hc θ)
        (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) t r =
      activations σ θ x t ⟨r.val / c t, Nat.div_lt_of_lt_mul r.isLt⟩ := by
  intro t
  induction t using Fin.induction with
  | zero =>
    intro r
    change x ⟨r.val, _⟩ = x ⟨r.val / c 0, _⟩
    congr 1; ext; simp [hc0]
  | succ i ih =>
    intro r
    rw [activations_succ, activations_succ]
    have hdot : (kroneckerEmbed c hc θ i).W r ⬝ᵥ
          activations σ (kroneckerEmbed c hc θ)
            (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i.castSucc =
        (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ ⬝ᵥ
          activations σ θ x i.castSucc := by
      unfold dotProduct
      rw [← (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc)).sum_comp]
      rw [Fintype.sum_prod_type]
      have hc_ne : (c i.castSucc : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.castSucc).ne'
      calc ∑ k : Fin (n i.castSucc), ∑ q : Fin (c i.castSucc),
              (kroneckerEmbed c hc θ i).W r (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (k, q)) *
                activations σ (kroneckerEmbed c hc θ)
                  (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i.castSucc
                  (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (k, q))
          = ∑ k : Fin (n i.castSucc), ∑ _q : Fin (c i.castSucc),
              ((c i.castSucc : ℝ)⁻¹ *
                ((θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ k *
                  activations σ θ x i.castSucc k)) := by
            refine Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun q _ => ?_
            rw [ih]
            have hdiv : (c i.castSucc * k.val + q.val) / c i.castSucc = k.val := by
              rw [Nat.mul_add_div (hc i.castSucc), Nat.div_eq_of_lt q.isLt, add_zero]
            simp only [kroneckerEmbed, kronEquiv, Equiv.coe_fn_mk]
            have hidx : (⟨(c i.castSucc * k.val + q.val) / c i.castSucc,
                Nat.div_lt_of_lt_mul (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (k, q)).isLt⟩ :
                Fin (n i.castSucc)) = k := Fin.ext hdiv
            rw [hidx]; ring
        _ = ∑ k : Fin (n i.castSucc),
              (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ k *
                activations σ θ x i.castSucc k := by
            refine Finset.sum_congr rfl fun k _ => ?_
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            field_simp [hc_ne]
    rw [hdot]
    rfl

private lemma kroneckerEmbed_frobSq {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ i, 0 < c i) (θ : Params n) (i : Fin (L + 1)) :
    frobSq (kroneckerEmbed c hc θ i).W * kroneckerWeightRate c i = frobSq (θ i).W ∧
    sqNorm (kroneckerEmbed c hc θ i).b * kroneckerBiasRate c i = sqNorm (θ i).b := by
  have hci : (c i.castSucc : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.castSucc).ne'
  have hcs : (c i.succ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.succ).ne'
  constructor
  · have hW : frobSq (kroneckerEmbed c hc θ i).W =
        ((c i.succ : ℝ) / (c i.castSucc : ℝ)) * frobSq (θ i).W := by
      unfold frobSq frobNormSq
      rw [← (kronEquiv (c i.succ) (n i.succ) (hc i.succ)).sum_comp, Fintype.sum_prod_type]
      simp_rw [← (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc)).sum_comp,
        Fintype.sum_prod_type]
      have hterm : ∀ (r : Fin (n i.succ)) (qr : Fin (c i.succ))
          (k : Fin (n i.castSucc)) (qk : Fin (c i.castSucc)),
          ((kroneckerEmbed c hc θ i).W
            (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (r, qr))
            (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (k, qk))) ^ 2 =
            ((c i.castSucc : ℝ)⁻¹) ^ 2 * ((θ i).W r k) ^ 2 := by
        intro r qr k qk
        have hdivr : (c i.succ * r.val + qr.val) / c i.succ = r.val := by
          rw [Nat.mul_add_div (hc i.succ), Nat.div_eq_of_lt qr.isLt, add_zero]
        have hdivk : (c i.castSucc * k.val + qk.val) / c i.castSucc = k.val := by
          rw [Nat.mul_add_div (hc i.castSucc), Nat.div_eq_of_lt qk.isLt, add_zero]
        simp only [kroneckerEmbed, kronEquiv, Equiv.coe_fn_mk]
        have hir : (⟨(c i.succ * r.val + qr.val) / c i.succ,
            Nat.div_lt_of_lt_mul (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (r, qr)).isLt⟩ :
            Fin (n i.succ)) = r := Fin.ext hdivr
        have hik : (⟨(c i.castSucc * k.val + qk.val) / c i.castSucc,
            Nat.div_lt_of_lt_mul (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (k, qk)).isLt⟩ :
            Fin (n i.castSucc)) = k := Fin.ext hdivk
        rw [hir, hik, mul_pow]
      simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        ← Finset.mul_sum]
      field_simp [hci]
    rw [hW, kroneckerWeightRate]
    field_simp [hci, hcs]
  · have hb : sqNorm (kroneckerEmbed c hc θ i).b = (c i.succ : ℝ) * sqNorm (θ i).b := by
      unfold sqNorm
      rw [← (kronEquiv (c i.succ) (n i.succ) (hc i.succ)).sum_comp, Fintype.sum_prod_type]
      have hterm : ∀ (r : Fin (n i.succ)) (qr : Fin (c i.succ)),
          ((kroneckerEmbed c hc θ i).b
            (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (r, qr))) ^ 2 = ((θ i).b r) ^ 2 := by
        intro r qr
        have hdivr : (c i.succ * r.val + qr.val) / c i.succ = r.val := by
          rw [Nat.mul_add_div (hc i.succ), Nat.div_eq_of_lt qr.isLt, add_zero]
        simp only [kroneckerEmbed, kronEquiv, Equiv.coe_fn_mk]
        have hir : (⟨(c i.succ * r.val + qr.val) / c i.succ,
            Nat.div_lt_of_lt_mul (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (r, qr)).isLt⟩ :
            Fin (n i.succ)) = r := Fin.ext hdivr
        rw [hir]
      simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        ← Finset.mul_sum]
    rw [hb, kroneckerBiasRate]
    field_simp [hcs]

/-- **Theorem 1.4 (Arbitrary-Depth Rational Effective-Rate Law and Dense `ℚ_{>0}` Scale Group)**:
1. **Forward Evaluation & Pullback Effective-Rate Law (`tanh` & `relu`, arbitrary depth `L`)**:
   Kronecker copying with positive multiplicities `c` (`c 0 = c (L+1) = 1`) preserves forward
   evaluation `eval σ` identically for any forward activation `σ` (with backward derivative map
   `σ'` in `BackpropRates`/`RateDuality` coinciding with the true derivative everywhere for
   `Real.tanh` and off kinks `z ≠ 0` for `relu`) and obeys the exact pullback metric identities
   `‖W_wide‖_F² · (c_i / c_{i+1}) = ‖W_narrow‖_F²` and `‖b_wide‖₂² · (1 / c_{i+1}) = ‖b_narrow‖₂²`.
2. **Dense `ℚ_{>0}` at depth `L = 2`**: Every positive rational `r : ℚ` (`0 < r`) is realized as
   the middle-layer weight effective rate `kroneckerWeightRate c 1 = (r : ℝ)` via `c = ![1, p, q, 1]`.
3. **Algebraic Impossibility at depth `L = 1`**: No depth-`1` copy embedding (`c 0 = c 2 = 1`)
   can realize rate `2 / 3` on any layer weight or bias. -/
theorem theorem_1_4_rational_effective_rate_law :
    -- 1. Universal function preservation and pullback effective-rate law at arbitrary depth L
    (∀ {L : ℕ} {n : Fin (L + 2) → ℕ} (c : Fin (L + 2) → ℕ)
      (hc : ∀ i, 0 < c i) (hc0 : c 0 = 1) (hcL : c (Fin.last (L + 1)) = 1)
      (σ : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ)
      (o : Fin (c (Fin.last (L + 1)) * n (Fin.last (L + 1)))),
        eval σ (kroneckerEmbed c hc θ) (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) o =
          eval σ θ x ⟨o.val, by simpa [hcL] using o.isLt⟩) ∧
    (∀ {L : ℕ} {n : Fin (L + 2) → ℕ} (c : Fin (L + 2) → ℕ)
      (hc : ∀ i, 0 < c i) (θ : Params n) (i : Fin (L + 1)),
        frobSq (kroneckerEmbed c hc θ i).W * kroneckerWeightRate c i = frobSq (θ i).W ∧
        sqNorm (kroneckerEmbed c hc θ i).b * kroneckerBiasRate c i = sqNorm (θ i).b) ∧
    -- 2. Dense Q_{>0} realization at depth L = 2
    (∀ r : ℚ, 0 < r →
      ∃ c : Fin 4 → ℕ, (∀ i, 0 < c i) ∧ c 0 = 1 ∧ c (Fin.last 3) = 1 ∧
        kroneckerWeightRate c 1 = (r : ℝ)) ∧
    -- 3. Impossibility of rate 2/3 at depth L = 1
    (∀ c : Fin 3 → ℕ, (∀ i, 0 < c i) → c 0 = 1 → c (Fin.last 2) = 1 →
      ∀ i : Fin 2, kroneckerWeightRate c i ≠ 2 / 3 ∧ kroneckerBiasRate c i ≠ 2 / 3) := by
  refine ⟨?_, fun c hc θ i => kroneckerEmbed_frobSq c hc θ i, ?_, ?_⟩
  · intro L n c hc hc0 hcL σ θ x o
    unfold eval
    rw [kroneckerEmbed_activations c hc hc0 σ θ x (Fin.last (L + 1)) o]
    congr 1; ext; simp [hcL]
  · intro r hr
    let p : ℕ := r.num.toNat
    let q : ℕ := r.den
    have hp_pos : 0 < p := by
      have hnum : (0 : ℤ) < r.num := Rat.num_pos.mpr hr
      omega
    have hq_pos : 0 < q := r.pos
    refine ⟨![1, p, q, 1], ?_, rfl, rfl, ?_⟩
    · intro i; fin_cases i <;> simp [hp_pos, hq_pos]
    · unfold kroneckerWeightRate
      change (p : ℝ) / (q : ℝ) = (r : ℝ)
      have hp_int : (p : ℤ) = r.num := Int.toNat_of_nonneg (Rat.num_pos.mpr hr).le
      rw [Rat.cast_def]
      have hpR : (p : ℝ) = (r.num : ℝ) := by exact_mod_cast hp_int
      rw [hpR]
  · intro c hc hc0 hc2 i
    have h1 : 0 < c 1 := hc 1
    fin_cases i
    · unfold kroneckerWeightRate kroneckerBiasRate
      change (c 0 : ℝ) / (c 1 : ℝ) ≠ 2 / 3 ∧ (1 : ℝ) / (c 1 : ℝ) ≠ 2 / 3
      rw [hc0]
      have hne : (1 : ℝ) / (c 1 : ℝ) ≠ 2 / 3 := by
        intro h
        have hc1_ne : (c 1 : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr h1.ne'
        have hnat : 2 * c 1 = 3 := by
          have hreal : (2 : ℝ) * (c 1 : ℝ) = 3 := by
            have := (div_eq_div_iff hc1_ne (by norm_num : (3 : ℝ) ≠ 0)).mp h
            linarith
          exact_mod_cast hreal
        omega
      exact ⟨by simpa using hne, hne⟩
    · unfold kroneckerWeightRate kroneckerBiasRate
      change (c 1 : ℝ) / (c 2 : ℝ) ≠ 2 / 3 ∧ (1 : ℝ) / (c 2 : ℝ) ≠ 2 / 3
      have hc2' : c 2 = 1 := hc2
      rw [hc2']
      constructor
      · intro h
        have hnat : 3 * c 1 = 2 := by
          have hreal : (3 : ℝ) * (c 1 : ℝ) = 2 := by
            simp only [Nat.cast_one, div_one] at h
            linarith
          exact_mod_cast hreal
        omega
      · norm_num

end
end
end Paper.Ch1
