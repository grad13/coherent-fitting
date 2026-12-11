module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.Algebra.LogisticExpBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.Algebra.TanhBounds — Shared `Real.tanh` Analytic Bounds

Shared elementary, derivative, Lipschitz, and second-order bounds on `Real.tanh`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma witness_tanh_abs_lt_one (z : ℝ) : |Real.tanh z| < 1 := by
  have hsq : Real.tanh z ^ 2 < 1 := by
    rw [Real.tanh_eq_sinh_div_cosh, div_pow, div_lt_one (pow_pos (Real.cosh_pos z) 2)]
    linarith [Real.cosh_sq_sub_sinh_sq z]
  by_contra h
  rw [not_lt] at h
  have h1 : (1 : ℝ) ≤ |Real.tanh z| ^ 2 := by nlinarith
  rw [sq_abs] at h1
  linarith

lemma witness_tanh_eq_exp2 (x : ℝ) :
    Real.tanh x = (Real.exp (2 * x) - 1) / (Real.exp (2 * x) + 1) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, Real.exp_neg]
  have hexp_pos : 0 < Real.exp x := Real.exp_pos x
  have h2x : Real.exp (2 * x) = Real.exp x * Real.exp x := by
    rw [show (2 : ℝ) * x = x + x by ring, Real.exp_add]
  have hden2 : (Real.exp x + (Real.exp x)⁻¹) / 2 ≠ 0 := by positivity
  rw [h2x]
  field_simp [hexp_pos.ne', hden2]

lemma witness_tanh_one_lip (a b : ℝ) : |Real.tanh a - Real.tanh b| ≤ |a - b| :=
  vanillaActivation_eval_one_lipschitz .tanh a b

lemma witness_tanh_deriv_range (z : ℝ) : 0 < 1 - Real.tanh z ^ 2 ∧ 1 - Real.tanh z ^ 2 ≤ 1 := by
  have hlt := abs_lt.mp (witness_tanh_abs_lt_one z)
  exact ⟨by nlinarith, by linarith [sq_nonneg (Real.tanh z)]⟩

private lemma witness_tanh_mvt_linear {a b m r : ℝ} (hab : a ≤ b)
    (hbd : ∀ z ∈ Set.Icc a b, |(1 - Real.tanh z ^ 2) - m| ≤ r) :
    |(Real.tanh b - Real.tanh a) - m * (b - a)| ≤ r * (b - a) := by
  let g : ℝ → ℝ := fun z => Real.tanh z - m * z
  have hg_deriv : ∀ z ∈ Set.Icc a b,
      HasDerivWithinAt g ((1 - Real.tanh z ^ 2) - m) (Set.Icc a b) z := fun z _ => by
    have ht : HasDerivAt Real.tanh (1 - Real.tanh z ^ 2) z := vanillaActivation_deriv_spec.1 z
    have hl : HasDerivAt (fun x : ℝ => m * x) m z := by simpa using (hasDerivAt_id z).const_mul m
    exact (ht.sub hl).hasDerivWithinAt
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hg_deriv (fun z hz => by simpa only [Real.norm_eq_abs] using hbd z hz)
    (convex_Icc a b) (Set.left_mem_Icc.mpr hab) (Set.right_mem_Icc.mpr hab)
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr hab)] at hmv
  have h1 := abs_le.mp hmv
  dsimp [g] at h1
  rw [mul_sub, abs_le]
  constructor <;> linarith

lemma witness_tanh_deriv_mvt_lb {a b c : ℝ} (hab : a ≤ b)
    (hc : ∀ z ∈ Set.Icc a b, c ≤ 1 - Real.tanh z ^ 2) :
    c * (b - a) ≤ Real.tanh b - Real.tanh a := by
  have hmv := witness_tanh_mvt_linear (m := (c + 1) / 2) (r := (1 - c) / 2) hab fun z hz => by
    have hlo := hc z hz
    have hhi := (witness_tanh_deriv_range z).2
    rw [abs_le]; constructor <;> linarith
  have h1 := (abs_le.mp hmv).1
  have hid : c * (b - a) = (c + 1) / 2 * (b - a) - (1 - c) / 2 * (b - a) := by ring
  linarith

lemma witness_tanh_deriv_mvt_ub {a b d : ℝ} (hab : a ≤ b)
    (hd : ∀ z ∈ Set.Icc a b, 1 - Real.tanh z ^ 2 ≤ d) :
    Real.tanh b - Real.tanh a ≤ d * (b - a) := by
  have hmv := witness_tanh_mvt_linear (m := d / 2) (r := d / 2) hab fun z hz => by
    have hlo := (witness_tanh_deriv_range z).1.le
    have hhi := hd z hz
    rw [abs_le]; constructor <;> linarith
  have h2 := (abs_le.mp hmv).2
  have hid : d * (b - a) = d / 2 * (b - a) + d / 2 * (b - a) := by ring
  linarith


lemma witness_tanh_mono {a b : ℝ} (hab : a ≤ b) : Real.tanh a ≤ Real.tanh b := by
  rw [witness_tanh_eq_exp2 a, witness_tanh_eq_exp2 b]
  have hda : 0 < Real.exp (2 * a) + 1 := by positivity
  have hdb : 0 < Real.exp (2 * b) + 1 := by positivity
  rw [div_le_div_iff₀ hda hdb]
  have hexp : Real.exp (2 * a) ≤ Real.exp (2 * b) := Real.exp_le_exp.mpr (by linarith)
  nlinarith

lemma witness_tanh_pos_of_pos {z : ℝ} (hz : 0 < z) : 0 < Real.tanh z := by
  rw [witness_tanh_eq_exp2 z]
  have hexp : 1 < Real.exp (2 * z) := Real.one_lt_exp_iff.mpr (by linarith)
  exact div_pos (by linarith) (by linarith)

lemma witness_tanh_deriv_quarter_on_unit {z : ℝ} (hz0 : 0 ≤ z) (hz1 : z ≤ 1) :
    (1 / 4 : ℝ) ≤ 1 - Real.tanh z ^ 2 := by
  have hdef : 1 - Real.tanh z ^ 2 = 1 / (Real.cosh z) ^ 2 := by
    have hc : Real.cosh z ≠ 0 := (Real.cosh_pos z).ne'
    rw [Real.tanh_eq_sinh_div_cosh, div_pow, one_sub_div (pow_ne_zero 2 hc)]
    congr 1
    linarith [Real.cosh_sq_sub_sinh_sq z]
  have hcosh_le : Real.cosh z ≤ 2 := by
    rw [Real.cosh_eq]
    have h1 : Real.exp z ≤ Real.exp 1 := Real.exp_le_exp.mpr hz1
    have h2 : Real.exp (-z) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
    linarith [witness_exp_one_lt_three]
  have hcosh_sq : (Real.cosh z) ^ 2 ≤ 4 := by
    have hpos := (Real.cosh_pos z).le
    nlinarith
  rw [hdef, one_div, one_div]
  exact inv_anti₀ (pow_pos (Real.cosh_pos z) 2) hcosh_sq


lemma witness_tanh_deriv_lipschitz (z₁ z₀ : ℝ) :
    |(1 - Real.tanh z₁ ^ 2) - (1 - Real.tanh z₀ ^ 2)| ≤ 2 * |z₁ - z₀| := by
  have hs : |Real.tanh z₁ + Real.tanh z₀| ≤ 2 := by
    have h1 := abs_lt.mp (witness_tanh_abs_lt_one z₁)
    have h0 := abs_lt.mp (witness_tanh_abs_lt_one z₀)
    rw [abs_le]; constructor <;> linarith
  have hd : |Real.tanh z₁ - Real.tanh z₀| ≤ |z₁ - z₀| :=
    vanillaActivation_eval_one_lipschitz .tanh z₁ z₀
  calc |(1 - Real.tanh z₁ ^ 2) - (1 - Real.tanh z₀ ^ 2)|
      = |-(Real.tanh z₁ + Real.tanh z₀) * (Real.tanh z₁ - Real.tanh z₀)| := by ring_nf
    _ = |Real.tanh z₁ + Real.tanh z₀| * |Real.tanh z₁ - Real.tanh z₀| := by
        rw [abs_mul, abs_neg]
    _ ≤ 2 * |z₁ - z₀| := mul_le_mul hs hd (abs_nonneg _) (by norm_num)

lemma witness_tanh_second_deriv_lipschitz (z₁ z₀ : ℝ) :
    |2 * Real.tanh z₁ * (1 - Real.tanh z₁ ^ 2) -
      2 * Real.tanh z₀ * (1 - Real.tanh z₀ ^ 2)| ≤ 6 * |z₁ - z₀| := by
  have h1 := abs_lt.mp (witness_tanh_abs_lt_one z₁)
  have h0 := abs_lt.mp (witness_tanh_abs_lt_one z₀)
  have hs0 := witness_tanh_deriv_range z₀
  have hdiff := witness_tanh_deriv_lipschitz z₁ z₀
  have hd_h : |Real.tanh z₁ - Real.tanh z₀| ≤ |z₁ - z₀| :=
    vanillaActivation_eval_one_lipschitz .tanh z₁ z₀
  have ht1 : |Real.tanh z₁ * ((1 - Real.tanh z₁ ^ 2) - (1 - Real.tanh z₀ ^ 2))| ≤
      2 * |z₁ - z₀| := by
    rw [abs_mul]
    exact (mul_le_mul (abs_le.mpr ⟨h1.1.le, h1.2.le⟩) hdiff (abs_nonneg _) (by norm_num)).trans_eq
      (one_mul _)
  have ht2 : |(1 - Real.tanh z₀ ^ 2) * (Real.tanh z₁ - Real.tanh z₀)| ≤ |z₁ - z₀| := by
    rw [abs_mul, abs_of_pos hs0.1]
    exact (mul_le_mul hs0.2 hd_h (abs_nonneg _) (by norm_num)).trans_eq (one_mul _)
  calc |2 * Real.tanh z₁ * (1 - Real.tanh z₁ ^ 2) -
        2 * Real.tanh z₀ * (1 - Real.tanh z₀ ^ 2)|
      = |2 * (Real.tanh z₁ * ((1 - Real.tanh z₁ ^ 2) - (1 - Real.tanh z₀ ^ 2)) +
          (1 - Real.tanh z₀ ^ 2) * (Real.tanh z₁ - Real.tanh z₀))| := by ring_nf
    _ = 2 * |Real.tanh z₁ * ((1 - Real.tanh z₁ ^ 2) - (1 - Real.tanh z₀ ^ 2)) +
          (1 - Real.tanh z₀ ^ 2) * (Real.tanh z₁ - Real.tanh z₀)| := by
        rw [abs_mul, abs_of_pos (by norm_num)]
    _ ≤ 2 * (2 * |z₁ - z₀| + |z₁ - z₀|) :=
        mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (add_le_add ht1 ht2)) (by norm_num)
    _ = 6 * |z₁ - z₀| := by ring

lemma witness_tanh_second_order (z z' : ℝ) :
    |(Real.tanh z' - Real.tanh z) - (1 - Real.tanh z ^ 2) * (z' - z)| ≤ 2 * (z' - z) ^ 2 := by
  let s : ℝ := 1 - Real.tanh z ^ 2
  let f : ℝ → ℝ := fun t => Real.tanh t - s * t
  let f' : ℝ → ℝ := fun t => (1 - Real.tanh t ^ 2) - s
  have hf_deriv : ∀ t ∈ Set.uIcc z z', HasDerivWithinAt f (f' t) (Set.uIcc z z') t := by
    intro t _
    have ht : HasDerivAt Real.tanh (1 - Real.tanh t ^ 2) t := vanillaActivation_deriv_spec.1 t
    have hl : HasDerivAt (fun x : ℝ => s * x) s t := by
      simpa using (hasDerivAt_id t).const_mul s
    exact (ht.sub hl).hasDerivWithinAt
  have hf_bd : ∀ t ∈ Set.uIcc z z', ‖f' t‖ ≤ 2 * |z' - z| := by
    intro t ht
    rw [Real.norm_eq_abs]
    have htz : |t - z| ≤ |z' - z| := by
      rcases Set.mem_uIcc.mp ht with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
        rw [abs_le] <;> constructor <;> linarith [neg_abs_le (z' - z), le_abs_self (z' - z)]
    exact (witness_tanh_deriv_lipschitz t z).trans (mul_le_mul_of_nonneg_left htz (by norm_num))
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hf_deriv hf_bd (convex_uIcc z z') Set.left_mem_uIcc Set.right_mem_uIcc
  have heq : f z' - f z = (Real.tanh z' - Real.tanh z) - s * (z' - z) := by
    dsimp [f]; ring
  rw [Real.norm_eq_abs, heq] at hmv
  calc |(Real.tanh z' - Real.tanh z) - s * (z' - z)|
      ≤ (2 * |z' - z|) * ‖z' - z‖ := hmv
    _ = 2 * (z' - z) ^ 2 := by rw [Real.norm_eq_abs, mul_assoc, ← sq, sq_abs]

lemma witness_tanh_deriv_second_order (z z' : ℝ) :
    |((1 - Real.tanh z' ^ 2) - (1 - Real.tanh z ^ 2)) +
      2 * Real.tanh z * (1 - Real.tanh z ^ 2) * (z' - z)| ≤ 6 * (z' - z) ^ 2 := by
  let c : ℝ := -2 * Real.tanh z * (1 - Real.tanh z ^ 2)
  let g : ℝ → ℝ := fun t => (1 - Real.tanh t ^ 2) - c * t
  let g' : ℝ → ℝ := fun t => (-2 * Real.tanh t * (1 - Real.tanh t ^ 2)) - c
  have hg_deriv : ∀ t ∈ Set.uIcc z z', HasDerivWithinAt g (g' t) (Set.uIcc z z') t := by
    intro t _
    have ht : HasDerivAt Real.tanh (1 - Real.tanh t ^ 2) t := vanillaActivation_deriv_spec.1 t
    have hsq : HasDerivAt (fun x : ℝ => Real.tanh x ^ 2)
        (2 * Real.tanh t * (1 - Real.tanh t ^ 2)) t := by
      have hm := ht.mul ht
      have hfn : Real.tanh * Real.tanh = (fun x : ℝ => Real.tanh x ^ 2) := by
        ext x; simp [Pi.mul_apply, sq]
      have hd : (1 - Real.tanh t ^ 2) * Real.tanh t + Real.tanh t * (1 - Real.tanh t ^ 2) =
          2 * Real.tanh t * (1 - Real.tanh t ^ 2) := by ring
      rw [hfn, hd] at hm
      exact hm
    have h1m : HasDerivAt (fun x : ℝ => 1 - Real.tanh x ^ 2)
        (-(2 * Real.tanh t * (1 - Real.tanh t ^ 2))) t := hsq.const_sub 1
    have hl : HasDerivAt (fun x : ℝ => c * x) c t := by
      simpa using (hasDerivAt_id t).const_mul c
    have hfull := h1m.sub hl
    have hfull' : HasDerivAt g (g' t) t := by
      have hfn_g : (fun x : ℝ => 1 - Real.tanh x ^ 2) - (fun x : ℝ => c * x) = g := by
        ext x; simp [Pi.sub_apply, g]
      have hd_g : -(2 * Real.tanh t * (1 - Real.tanh t ^ 2)) - c = g' t := by
        dsimp [g']; ring
      rw [hfn_g, hd_g] at hfull
      exact hfull
    exact hfull'.hasDerivWithinAt
  have hg_bd : ∀ t ∈ Set.uIcc z z', ‖g' t‖ ≤ 6 * |z' - z| := by
    intro t ht
    rw [Real.norm_eq_abs]
    have htz : |t - z| ≤ |z' - z| := by
      rcases Set.mem_uIcc.mp ht with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;>
        rw [abs_le] <;> constructor <;> linarith [neg_abs_le (z' - z), le_abs_self (z' - z)]
    have hrew : g' t = -(2 * Real.tanh t * (1 - Real.tanh t ^ 2) -
        2 * Real.tanh z * (1 - Real.tanh z ^ 2)) := by
      dsimp [g', c]; ring
    rw [hrew, abs_neg]
    exact (witness_tanh_second_deriv_lipschitz t z).trans (mul_le_mul_of_nonneg_left htz (by norm_num))
  have hmv := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le
    hg_deriv hg_bd (convex_uIcc z z') Set.left_mem_uIcc Set.right_mem_uIcc
  have heq : g z' - g z =
      ((1 - Real.tanh z' ^ 2) - (1 - Real.tanh z ^ 2)) +
        2 * Real.tanh z * (1 - Real.tanh z ^ 2) * (z' - z) := by
    dsimp [g, c]; ring
  rw [Real.norm_eq_abs, heq] at hmv
  calc |((1 - Real.tanh z' ^ 2) - (1 - Real.tanh z ^ 2)) +
        2 * Real.tanh z * (1 - Real.tanh z ^ 2) * (z' - z)|
      ≤ (6 * |z' - z|) * ‖z' - z‖ := hmv
    _ = 6 * (z' - z) ^ 2 := by rw [Real.norm_eq_abs, mul_assoc, ← sq, sq_abs]


end
end
end Paper.CoherentFitting
