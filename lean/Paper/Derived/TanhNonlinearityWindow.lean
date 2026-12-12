module

public import Paper.Derived.BackpropLipschitz
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Tactic

/-!
# Paper.Derived.TanhNonlinearityWindow — Bias-Free Antipodal Collapse, Bias Curvature Rescue, & Two-Sided `tanh` Active Nonlinearity Window

Round-2 Layer-2 formalization (0 `sorry`, 0 `admit`, 0 `Paper.Assumptions.*` imports):
1. **Arbitrary-Depth Bias-Free `.tanh` Odd Logit & Antipodal Margin Impossibility (`Theorem R2.1a`)**:
   When `cfg.useBias = false` and `cfg.activation = .tanh`, `vanillaLogits cfg θ (-x) = -vanillaLogits cfg θ x`
   at every depth `L ≥ 1`, so any antipodal same-class pair `(x, -x)` satisfies `m(x) + m(-x) = 0` and
   `min (m(x)) (m(-x)) ≤ 0` across all `θ` (including every SGD step `t : ℕ`).
2. **Operating-Point Bias Curvature Rescue (`Theorem R2.1b`)**:
   For `tanhBiasShifted b₀ c z := c⁻¹ * (tanh (b₀ + c * z) - tanh b₀)`, `b₀ = 0` cancels identically on
   every centered XOR quartet, whereas `b₀ ≠ 0` restores non-vanishing quadratic XOR response
   `-8 * c * tanh b₀ * (1 - tanh² b₀) * a * b` up to explicit `O(c²)` cubic remainder.
3. **General With-Bias Affine-Balanced Quartet Small-`c` Collapse & Two-Sided Active Nonlinearity Window (`Theorem R2.2`)**:
   Even with arbitrary hidden/output biases (`useBias` unrestricted), on any affine-balanced quartet
   `x_pp + x_mm = x_pm + x_mp` (`‖x_ξ‖₂ ≤ R_x`), Dinh-scaled 2-layer `.tanh` margins obey the small-`c`
   linearization ceiling `min_ξ m_ξ ≤ (c^2 / 3) * ΔR_2 * (R_1 * √(R_x^2 + 1))^3`, forcing genuinely
   nonlinear stages into a positive lower scale threshold `c ≥ c_nl > 0`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Arbitrary-Depth Bias-Free `.tanh` Odd Antipodal Collapse (`Theorem R2.1a`) -/

theorem tanh_noBias_odd_activations (cfg : VanillaModelConfig)
    (hact : cfg.activation = .tanh) (hbias : cfg.useBias = false)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) :
    (∀ t r, vanillaActivations cfg θ (-x) t r = -vanillaActivations cfg θ x t r) ∧
    (∀ i r, vanillaPreactivations cfg θ (-x) i r = -vanillaPreactivations cfg θ x i r) := by
  have hbf : biasFactor cfg = 0 := by simp [biasFactor, hbias]
  have hpre : ∀ (i : Fin (cfg.depth + 1))
      (ih : ∀ col, vanillaActivations cfg θ (-x) i.castSucc col = -vanillaActivations cfg θ x i.castSucc col) r,
      vanillaPreactivations cfg θ (-x) i r = -vanillaPreactivations cfg θ x i r := fun i ih r => by
    dsimp [vanillaPreactivations, dotProduct]
    rw [hbf, zero_mul, add_zero, add_zero, ← Finset.sum_neg_distrib]
    exact Finset.sum_congr rfl fun col _ => by rw [ih col, mul_neg]
  have hact_f : ∀ t r, vanillaActivations cfg θ (-x) t r = -vanillaActivations cfg θ x t r := fun t => by
    induction t using Fin.induction with
    | zero => intro r; unfold vanillaActivations; simp [Fin.induction_zero]
    | succ i ih =>
      intro r; rw [vanillaActivations_succ_eq, vanillaActivations_succ_eq, hpre i ih r]
      split_ifs
      · rw [hact]; exact Real.tanh_neg _
      · rfl
  exact ⟨hact_f, fun i r => hpre i (fun col => hact_f i.castSucc col) r⟩

theorem tanh_noBias_odd_logits (cfg : VanillaModelConfig)
    (hact : cfg.activation = .tanh) (hbias : cfg.useBias = false)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ) :
    vanillaLogits cfg θ (-x) = -vanillaLogits cfg θ x := by
  funext r; unfold vanillaLogits; exact (tanh_noBias_odd_activations cfg hact hbias θ x).1 _ r

/-- **Arbitrary-Depth Bias-Free `.tanh` Antipodal Margin Impossibility (`Theorem R2.1a`)**:
At every depth `L ≥ 1` and for every parameter `θ`, any antipodal inputs `(x, -x)` assigned the same
class `y_pos` have opposite margins against any `y_neg`, so `min m(x) m(-x) ≤ 0`. -/
theorem tanh_noBias_antipodal_margin_nonpos (cfg : VanillaModelConfig)
    (hact : cfg.activation = .tanh) (hbias : cfg.useBias = false)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (y_pos y_neg : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) :
    let m_pos := vanillaLogits cfg θ x y_pos - vanillaLogits cfg θ x y_neg
    let m_neg := vanillaLogits cfg θ (-x) y_pos - vanillaLogits cfg θ (-x) y_neg
    m_pos + m_neg = 0 ∧ min m_pos m_neg ≤ 0 := by
  intro m_pos m_neg
  have hodd := tanh_noBias_odd_logits cfg hact hbias θ x
  have hsum : m_pos + m_neg = 0 := by
    dsimp [m_pos, m_neg]; rw [hodd]; simp only [Pi.neg_apply]; ring
  exact ⟨hsum, by linarith [min_le_left m_pos m_neg, min_le_right m_pos m_neg]⟩

/-! ## Section 2: Operating-Point Bias Curvature Rescue (`Theorem R2.1b`) -/

def tanhBiasShifted (b₀ c z : ℝ) : ℝ :=
  if c = 0 then (1 - (Real.tanh b₀) ^ 2) * z else c⁻¹ * (Real.tanh (b₀ + c * z) - Real.tanh b₀)

private lemma abs_sub_le_of_deriv_nonneg_on_Ici {f f' M M' : ℝ → ℝ}
    (hf : ∀ t, HasDerivAt f (f' t) t) (hM : ∀ t, HasDerivAt M (M' t) t)
    (hbd : ∀ t, 0 ≤ t → |f' t| ≤ M' t) {t : ℝ} (ht : 0 ≤ t) (hf0 : f 0 = 0) (hM0 : M 0 = 0) :
    |f t| ≤ M t := by
  have h1 := (monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici (0 : ℝ))
    (fun s _ => ((hM s).sub (hf s)).continuousAt.continuousWithinAt)
    (fun s _ => ((hM s).sub (hf s)).hasDerivWithinAt)
    (fun s hs => by linarith [(abs_le.mp (hbd s (interior_subset hs))).2])) le_rfl ht ht
  have h2 := (monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici (0 : ℝ))
    (fun s _ => ((hM s).add (hf s)).continuousAt.continuousWithinAt)
    (fun s _ => ((hM s).add (hf s)).hasDerivWithinAt)
    (fun s hs => by linarith [(abs_le.mp (hbd s (interior_subset hs))).1])) le_rfl ht ht
  simp only [Pi.sub_apply, Pi.add_apply] at h1 h2; rw [abs_le]; constructor <;> linarith

private lemma tanh_sq_le_one (w : ℝ) : (Real.tanh w) ^ 2 ≤ 1 := by
  have hne : Real.cosh w ≠ 0 := (Real.cosh_pos w).ne'
  have h1 : 1 - (Real.tanh w) ^ 2 = 1 / (Real.cosh w) ^ 2 := by
    rw [Real.tanh_eq_sinh_div_cosh, div_pow, one_sub_div (pow_ne_zero 2 hne)]
    congr 1; linarith [Real.cosh_sq_sub_sinh_sq w]
  have hpos : 0 < 1 - (Real.tanh w) ^ 2 := by rw [h1]; positivity
  linarith

/-- Universal 2nd-order Taylor remainder of `tanh (b₀ + t)` around `b₀` (`|R₂(t)| ≤ |t|^3 / 3`). -/
theorem abs_tanh_taylor2_sub_le (b₀ t : ℝ) :
    |Real.tanh (b₀ + t) - Real.tanh b₀ - (1 - (Real.tanh b₀) ^ 2) * t +
      Real.tanh b₀ * (1 - (Real.tanh b₀) ^ 2) * t ^ 2| ≤ |t| ^ 3 / 3 := by
  have hnn : ∀ β : ℝ, ∀ s : ℝ, 0 ≤ s →
      |Real.tanh (β + s) - Real.tanh β - (1 - (Real.tanh β) ^ 2) * s +
        Real.tanh β * (1 - (Real.tanh β) ^ 2) * s ^ 2| ≤ s ^ 3 / 3 := fun β s hs => by
    let g0 : ℝ → ℝ := fun u => Real.tanh (β + u) - Real.tanh β - (1 - (Real.tanh β) ^ 2) * u +
      Real.tanh β * (1 - (Real.tanh β) ^ 2) * u ^ 2
    let g1 : ℝ → ℝ := fun u => (1 - (Real.tanh (β + u)) ^ 2) - (1 - (Real.tanh β) ^ 2) +
      2 * Real.tanh β * (1 - (Real.tanh β) ^ 2) * u
    let g2 : ℝ → ℝ := fun u => -2 * Real.tanh (β + u) * (1 - (Real.tanh (β + u)) ^ 2) +
      2 * Real.tanh β * (1 - (Real.tanh β) ^ 2)
    let g3 : ℝ → ℝ := fun u => -2 * (1 - (Real.tanh (β + u)) ^ 2) * (1 - 3 * (Real.tanh (β + u)) ^ 2)
    have hdt : ∀ u, HasDerivAt (fun x => Real.tanh (β + x)) (1 - (Real.tanh (β + u)) ^ 2) u := fun u =>
      ((vanillaActivation_deriv_spec.1 (β + u)).comp u ((hasDerivAt_id' u).const_add β)).congr_deriv
        (by dsimp [VanillaActivation.deriv]; ring)
    have hg0 : ∀ u, HasDerivAt g0 (g1 u) u := fun u => by
      dsimp [g0, g1]
      exact ((((hdt u).sub_const _).sub ((hasDerivAt_id' u).const_mul _)).add
        (((hasDerivAt_pow 2 u).const_mul _))).congr_deriv (by ring)
    have hg1 : ∀ u, HasDerivAt g1 (g2 u) u := fun u => by
      dsimp [g1, g2]
      exact ((((hdt u).pow 2).const_sub 1 |>.sub_const _).add
        ((hasDerivAt_id' u).const_mul _)).congr_deriv (by ring)
    have hg2 : ∀ u, HasDerivAt g2 (g3 u) u := fun u => by
      dsimp [g2, g3]
      have hprod := ((hdt u).const_mul (-2)).mul (((hdt u).pow 2).const_sub 1)
      exact (hprod.add_const _).congr_deriv (by simp only [Pi.pow_apply]; ring)
    have hg3_bd : ∀ u, 0 ≤ u → |g3 u| ≤ 2 := fun u _ => by
      set q := (Real.tanh (β + u)) ^ 2
      have hq0 : 0 ≤ q := sq_nonneg _
      have hq1 : q ≤ 1 := tanh_sq_le_one (β + u)
      have hfac : |(1 - q) * (1 - 3 * q)| ≤ 1 := by
        rw [abs_le]; constructor
        · nlinarith [sq_nonneg (q - 2 / 3)]
        · nlinarith [sq_nonneg q]
      dsimp [g3]
      calc |-2 * (1 - q) * (1 - 3 * q)| = 2 * |(1 - q) * (1 - 3 * q)| := by
            rw [show -2 * (1 - q) * (1 - 3 * q) = (-2) * ((1 - q) * (1 - 3 * q)) by ring, abs_mul, abs_neg,
              abs_of_pos (by norm_num : (0 : ℝ) < 2)]
        _ ≤ 2 * 1 := by linarith
        _ = 2 := by ring
    have hbd2 : ∀ u, 0 ≤ u → |g2 u| ≤ 2 * u := fun u hu =>
      abs_sub_le_of_deriv_nonneg_on_Ici hg2 (fun x => ((hasDerivAt_id' x).const_mul 2).congr_deriv (by ring))
        hg3_bd hu (by simp [g2]) (by ring)
    have hbd1 : ∀ u, 0 ≤ u → |g1 u| ≤ u ^ 2 := fun u hu =>
      abs_sub_le_of_deriv_nonneg_on_Ici hg1 (fun x => (hasDerivAt_pow 2 x).congr_deriv (by ring))
        hbd2 hu (by simp [g1]) (by ring)
    exact abs_sub_le_of_deriv_nonneg_on_Ici hg0
      (fun x => ((hasDerivAt_pow 3 x).div_const 3).congr_deriv (by ring))
      hbd1 hs (by simp [g0]) (by ring)
  rcases le_total 0 t with ht | ht
  · rw [abs_of_nonneg ht]; exact hnn b₀ t ht
  · rw [abs_of_nonpos ht]
    have h := hnn (-b₀) (-t) (neg_nonneg.mpr ht)
    have hid : Real.tanh (-b₀ + -t) - Real.tanh (-b₀) - (1 - (Real.tanh (-b₀)) ^ 2) * (-t) +
        Real.tanh (-b₀) * (1 - (Real.tanh (-b₀)) ^ 2) * (-t) ^ 2 =
        -(Real.tanh (b₀ + t) - Real.tanh b₀ - (1 - (Real.tanh b₀) ^ 2) * t +
          Real.tanh b₀ * (1 - (Real.tanh b₀) ^ 2) * t ^ 2) := by
      rw [show -b₀ + -t = -(b₀ + t) by ring, Real.tanh_neg, Real.tanh_neg]; ring
    rwa [hid, abs_neg] at h

/-- **Operating-Point Bias Curvature Rescue on Centered XOR (`Theorem R2.1b`)**:
At `b₀ = 0`, `tanhBiasShifted 0 c` has zero centered-XOR response for all `c`; at `b₀ ≠ 0`, `c ≠ 0`,
its centered-XOR response equals `-8 * c * tanh b₀ * (1 - tanh² b₀) * a * b` up to `(2/3) c² (|a+b|³ + |a-b|³)`. -/
theorem tanhBiasShifted_centered_xor_curvature (b₀ c a b : ℝ) :
    (tanhBiasShifted 0 c (a + b) + tanhBiasShifted 0 c (-(a + b)) -
      tanhBiasShifted 0 c (a - b) - tanhBiasShifted 0 c (-(a - b)) = 0) ∧
    (c ≠ 0 →
      |(tanhBiasShifted b₀ c (a + b) + tanhBiasShifted b₀ c (-(a + b)) -
          tanhBiasShifted b₀ c (a - b) - tanhBiasShifted b₀ c (-(a - b))) -
        (-8 * c * Real.tanh b₀ * (1 - (Real.tanh b₀) ^ 2) * a * b)| ≤
        (2 / 3) * c ^ 2 * (|a + b| ^ 3 + |a - b| ^ 3)) := by
  refine ⟨?_, fun hc => ?_⟩
  · unfold tanhBiasShifted; split_ifs with hc0
    · simp [Real.tanh_zero]
    · simp only [zero_add, Real.tanh_zero, sub_zero, mul_neg, Real.tanh_neg]; ring
  · have hφ : ∀ z : ℝ,
        |tanhBiasShifted b₀ c z - ((1 - (Real.tanh b₀) ^ 2) * z -
          c * Real.tanh b₀ * (1 - (Real.tanh b₀) ^ 2) * z ^ 2)| ≤ (c ^ 2 / 3) * |z| ^ 3 := fun z => by
      unfold tanhBiasShifted; rw [ite_eq_right_iff.mpr fun h => absurd h hc]
      have h1 := abs_tanh_taylor2_sub_le b₀ (c * z)
      have hdiv := mul_le_mul_of_nonneg_left h1 (inv_nonneg.mpr (abs_nonneg c))
      have hlhs : |c|⁻¹ * |Real.tanh (b₀ + c * z) - Real.tanh b₀ - (1 - (Real.tanh b₀) ^ 2) * (c * z) +
          Real.tanh b₀ * (1 - (Real.tanh b₀) ^ 2) * (c * z) ^ 2| =
          |c⁻¹ * (Real.tanh (b₀ + c * z) - Real.tanh b₀) -
            ((1 - (Real.tanh b₀) ^ 2) * z - c * Real.tanh b₀ * (1 - (Real.tanh b₀) ^ 2) * z ^ 2)| := by
        rw [← abs_inv, ← abs_mul]; congr 1; field_simp [hc]; ring
      have hrhs : |c|⁻¹ * (|c * z| ^ 3 / 3) = (c ^ 2 / 3) * |z| ^ 3 := by
        have hca : |c| ≠ 0 := abs_ne_zero.mpr hc
        rw [abs_mul, mul_pow]; field_simp [hca]; rw [sq_abs]; ring
      rwa [hlhs, hrhs] at hdiv
    let r : ℝ → ℝ := fun z => tanhBiasShifted b₀ c z -
      ((1 - (Real.tanh b₀) ^ 2) * z - c * Real.tanh b₀ * (1 - (Real.tanh b₀) ^ 2) * z ^ 2)
    have hlin : (tanhBiasShifted b₀ c (a + b) + tanhBiasShifted b₀ c (-(a + b)) -
        tanhBiasShifted b₀ c (a - b) - tanhBiasShifted b₀ c (-(a - b))) -
        (-8 * c * Real.tanh b₀ * (1 - (Real.tanh b₀) ^ 2) * a * b) =
        r (a + b) + r (-(a + b)) - r (a - b) - r (-(a - b)) := by dsimp [r]; ring
    rw [hlin]
    have h1 : |r (a + b)| ≤ (c ^ 2 / 3) * |a + b| ^ 3 := hφ (a + b)
    have h2 : |r (-(a + b))| ≤ (c ^ 2 / 3) * |-(a + b)| ^ 3 := hφ (-(a + b))
    have h3 : |r (a - b)| ≤ (c ^ 2 / 3) * |a - b| ^ 3 := hφ (a - b)
    have h4 : |r (-(a - b))| ≤ (c ^ 2 / 3) * |-(a - b)| ^ 3 := hφ (-(a - b))
    rw [abs_neg] at h2 h4
    have htri : |r (a + b) + r (-(a + b)) - r (a - b) - r (-(a - b))| ≤
        |r (a + b)| + |r (-(a + b))| + |r (a - b)| + |r (-(a - b))| := by
      rw [abs_le]; constructor <;>
        linarith [neg_abs_le (r (a + b)), le_abs_self (r (a + b)),
          neg_abs_le (r (-(a + b))), le_abs_self (r (-(a + b))),
          neg_abs_le (r (a - b)), le_abs_self (r (a - b)),
          neg_abs_le (r (-(a - b))), le_abs_self (r (-(a - b)))]
    linarith

/-! ## Section 3: General With-Bias Affine-Balanced Quartet Small-`c` Collapse (`Theorem R2.2`) -/

private lemma aff_sq_le_aux {n : ℕ} (w x : Fin n → ℝ) {bf b : ℝ} (hbf : bf ^ 2 ≤ 1) :
    ((∑ k, w k * x k) + bf * b) ^ 2 ≤ ((∑ k, w k ^ 2) + b ^ 2) * ((∑ k, x k ^ 2) + 1) := by
  set SW := ∑ k, w k * x k; set X := ∑ k, w k ^ 2; set Z := ∑ k, x k ^ 2
  have hcs : SW ^ 2 ≤ X * Z := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ w x
  have hZ : 0 ≤ Z := Finset.sum_nonneg fun _ _ => sq_nonneg _
  rcases eq_or_lt_of_le hZ with hZ0 | hZ_pos
  · rw [← hZ0, mul_zero] at hcs
    rw [sq_eq_zero_iff.mp (le_antisymm hcs (sq_nonneg _)), ← hZ0, zero_add, zero_add, mul_one]
    have hX : 0 ≤ X := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hbf_b : (bf * b) ^ 2 ≤ b ^ 2 := by rw [mul_pow]; exact mul_le_of_le_one_left (sq_nonneg b) hbf
    linarith
  · have hpoly : 0 ≤ (Z + 1) * (X * Z - SW ^ 2) + (SW - Z * (bf * b)) ^ 2 :=
      add_nonneg (mul_nonneg (by linarith) (sub_nonneg.mpr hcs)) (sq_nonneg _)
    have hid : Z * ((X + (bf * b) ^ 2) * (Z + 1) - (SW + bf * b) ^ 2) =
        (Z + 1) * (X * Z - SW ^ 2) + (SW - Z * (bf * b)) ^ 2 := by ring
    rw [← hid] at hpoly
    have h1 : (SW + bf * b) ^ 2 ≤ (X + (bf * b) ^ 2) * (Z + 1) := by
      by_contra hlt; push Not at hlt; linarith [mul_neg_of_pos_of_neg hZ_pos (sub_neg.mpr hlt)]
    exact h1.trans (mul_le_mul_of_nonneg_right
      (add_le_add le_rfl (by rw [mul_pow]; exact mul_le_of_le_one_left (sq_nonneg _) hbf)) (by linarith))

private lemma vanillaActivations_congr_idx (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x : Fin (cfg.widths 0) → ℝ) {a b : Fin (cfg.depth + 2)} (hab : a = b) (j : Fin (cfg.widths b)) :
    vanillaActivations cfg θ x b j = vanillaActivations cfg θ x a (finCongr (by rw [hab]) j) := by
  subst hab; rfl

/-- **General With-Bias Affine-Balanced Quartet Small-`c` Margin Collapse (`Theorem R2.2`)**:
For any 2-layer `.tanh` network (`useBias` unrestricted!) and any affine-balanced quartet
`x_pp + x_mm = x_pm + x_mp` with `∑ k, x_ξ k ^ 2 ≤ R_x ^ 2`, Dinh-scaled parameters
`θ_c = ((c W₁, c b₁), (c⁻¹ W₂, b₂))` satisfy `min_ξ m_ξ ≤ (c^2 / 3) * ΔR_2 * (R_1 * √(R_x^2 + 1))^3`,
forcing the lower scale bound `c ≥ √(3 γ₁ / (ΔR_2 * (R_1 * √(R_x^2 + 1))^3))` whenever `min_ξ m_ξ ≥ γ₁ > 0`. -/
theorem tanh_affine_quartet_small_c_collapse (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (hact : cfg.activation = .tanh)
    (θ_ref : VanillaParams cfg) {c R_x : ℝ} (hc : c ≠ 0)
    (x_pp x_mm x_pm x_mp : Fin (cfg.widths 0) → ℝ)
    (hbal : ∀ k, x_pp k + x_mm k = x_pm k + x_mp k)
    (hpp : ∑ k, x_pp k ^ 2 ≤ R_x ^ 2) (hmm : ∑ k, x_mm k ^ 2 ≤ R_x ^ 2)
    (hpm : ∑ k, x_pm k ^ 2 ≤ R_x ^ 2) (hmp : ∑ k, x_mp k ^ 2 ≤ R_x ^ 2)
    (y_pos y_neg : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) :
    let l0 : Fin (cfg.depth + 1) := 0
    let l1 : Fin (cfg.depth + 1) := Fin.last cfg.depth
    let cFun : Fin (cfg.depth + 2) → ℝ := fun k => if k.val = 1 then c else 1
    let θ_c : VanillaParams cfg := fun i =>
      { W := fun r col => (cFun i.succ / cFun i.castSucc) * (θ_ref i).W r col
        b := fun r => cFun i.succ * (θ_ref i).b r }
    let m_pp := vanillaLogits cfg θ_c x_pp y_pos - vanillaLogits cfg θ_c x_pp y_neg
    let m_mm := vanillaLogits cfg θ_c x_mm y_pos - vanillaLogits cfg θ_c x_mm y_neg
    let m_pm := vanillaLogits cfg θ_c x_pm y_neg - vanillaLogits cfg θ_c x_pm y_pos
    let m_mp := vanillaLogits cfg θ_c x_mp y_neg - vanillaLogits cfg θ_c x_mp y_pos
    let R₁ := Real.sqrt ((∑ r, ∑ k, (θ_ref l0).W r k ^ 2) + ∑ r, (θ_ref l0).b r ^ 2)
    let ΔR₂ := Real.sqrt (∑ j, ((θ_ref l1).W y_pos j - (θ_ref l1).W y_neg j) ^ 2)
    let Rx_tilde := Real.sqrt (R_x ^ 2 + 1)
    min (min m_pp m_mm) (min m_pm m_mp) ≤ (c ^ 2 / 3) * ΔR₂ * (R₁ * Rx_tilde) ^ 3 := by
  intro l0 l1 cFun θ_c m_pp m_mm m_pm m_mp R₁ ΔR₂ Rx_tilde
  have hl0_lt : l0.val < cfg.depth := by simp [l0, hdepth]
  have hl1_nlt : ¬ l1.val < cfg.depth := by simp [l1]
  have hl0_s : l0.succ = l1.castSucc := Fin.ext (by simp [l0, l1, hdepth])
  have hc0 : cFun l0.castSucc = 1 := by simp [cFun, l0]
  have hc1_s : cFun l0.succ = c := by simp [cFun, l0]
  have hc1_c : cFun l1.castSucc = c := by rw [← hl0_s]; exact hc1_s
  have hc2 : cFun l1.succ = 1 := by simp [cFun, l1, hdepth]
  let z0 : (Fin (cfg.widths 0) → ℝ) → Fin (cfg.widths l0.succ) → ℝ := fun x r =>
    ((θ_ref l0).W r ⬝ᵥ x) + biasFactor cfg * (θ_ref l0).b r
  let e_idx : Fin (cfg.widths l1.castSucc) ≃ Fin (cfg.widths l0.succ) :=
    finCongr (by rw [hl0_s])
  have hlog_eq : ∀ x o, vanillaLogits cfg θ_c x o =
      (∑ j : Fin (cfg.widths l1.castSucc), (θ_ref l1).W o j * (c⁻¹ * Real.tanh (c * z0 x (e_idx j)))) +
        biasFactor cfg * (θ_ref l1).b o := fun x o => by
    unfold vanillaLogits
    change vanillaActivations cfg θ_c x l1.succ o = _
    rw [vanillaActivations_succ_eq]; simp only [hl1_nlt, ↓reduceIte]
    dsimp [vanillaPreactivations, θ_c, dotProduct]; rw [hc1_c, hc2, one_mul]
    congr 1; refine Finset.sum_congr rfl fun j _ => ?_
    have hj : vanillaActivations cfg θ_c x l1.castSucc j = Real.tanh (c * z0 x (e_idx j)) := by
      rw [vanillaActivations_congr_idx cfg θ_c x hl0_s j]
      change vanillaActivations cfg θ_c x l0.succ (e_idx j) = _
      rw [vanillaActivations_succ_eq]; simp only [hl0_lt, ↓reduceIte, hact, VanillaActivation.eval]
      congr 1; dsimp [vanillaPreactivations, θ_c, z0, dotProduct]
      rw [hc0, hc1_s, div_one]
      have hx0 : vanillaActivations cfg θ_c x l0.castSucc = x := by
        ext k; unfold vanillaActivations; simp [l0, Fin.induction_zero]
      rw [hx0, mul_add, Finset.mul_sum]
      congr 1
      · exact Finset.sum_congr rfl fun k _ => by ring
      · ring
    rw [hj]; field_simp [hc]
  let w : Fin (cfg.widths l1.castSucc) → ℝ := fun j => (θ_ref l1).W y_pos j - (θ_ref l1).W y_neg j
  let res : ℝ → ℝ := fun u => c⁻¹ * Real.tanh (c * u) - u
  have hres_bd : ∀ u : ℝ, |res u| ≤ (c ^ 2 / 3) * |u| ^ 3 := fun u => by
    have h0 := abs_tanh_taylor2_sub_le 0 (c * u)
    simp only [zero_add, Real.tanh_zero, zero_pow (by norm_num : 2 ≠ 0), sub_zero, one_mul, zero_mul, add_zero] at h0
    have hdiv := mul_le_mul_of_nonneg_left h0 (inv_nonneg.mpr (abs_nonneg c))
    have hl : |c|⁻¹ * |Real.tanh (c * u) - c * u| = |res u| := by
      dsimp [res]; rw [← abs_inv, ← abs_mul]; congr 1; field_simp [hc]
    have hr : |c|⁻¹ * (|c * u| ^ 3 / 3) = (c ^ 2 / 3) * |u| ^ 3 := by
      have hca : |c| ≠ 0 := abs_ne_zero.mpr hc
      rw [abs_mul, mul_pow]; field_simp [hca]; rw [sq_abs]; ring
    rwa [hl, hr] at hdiv
  have hz_bal : ∀ r, z0 x_pp r + z0 x_mm r = z0 x_pm r + z0 x_mp r := fun r => by
    dsimp [z0, dotProduct]
    have hsum : (∑ k, (θ_ref l0).W r k * x_pp k) + (∑ k, (θ_ref l0).W r k * x_mm k) =
        (∑ k, (θ_ref l0).W r k * x_pm k) + (∑ k, (θ_ref l0).W r k * x_mp k) := by
      rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun k _ => by rw [← mul_add, ← mul_add, hbal k]
    linarith
  have hm_diff : ∀ x, vanillaLogits cfg θ_c x y_pos - vanillaLogits cfg θ_c x y_neg =
      (∑ j, w j * (c⁻¹ * Real.tanh (c * z0 x (e_idx j)))) +
        biasFactor cfg * ((θ_ref l1).b y_pos - (θ_ref l1).b y_neg) := fun x => by
    rw [hlog_eq x y_pos, hlog_eq x y_neg]
    have hs : (∑ j, (θ_ref l1).W y_pos j * (c⁻¹ * Real.tanh (c * z0 x (e_idx j)))) -
        (∑ j, (θ_ref l1).W y_neg j * (c⁻¹ * Real.tanh (c * z0 x (e_idx j)))) =
        ∑ j, w j * (c⁻¹ * Real.tanh (c * z0 x (e_idx j))) := by
      rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun j _ => by dsimp [w]; ring
    linarith
  have hquartet_id : m_pp + m_mm + m_pm + m_mp =
      (∑ j, w j * res (z0 x_pp (e_idx j))) + (∑ j, w j * res (z0 x_mm (e_idx j))) -
        (∑ j, w j * res (z0 x_pm (e_idx j))) - (∑ j, w j * res (z0 x_mp (e_idx j))) := by
    have hpm_neg : m_pm = -((vanillaLogits cfg θ_c x_pm y_pos - vanillaLogits cfg θ_c x_pm y_neg)) := by
      dsimp [m_pm]; ring
    have hmp_neg : m_mp = -((vanillaLogits cfg θ_c x_mp y_pos - vanillaLogits cfg θ_c x_mp y_neg)) := by
      dsimp [m_mp]; ring
    have h1 : m_pp + m_mm + m_pm + m_mp =
        (∑ j, w j * (c⁻¹ * Real.tanh (c * z0 x_pp (e_idx j)))) +
          (∑ j, w j * (c⁻¹ * Real.tanh (c * z0 x_mm (e_idx j)))) -
          (∑ j, w j * (c⁻¹ * Real.tanh (c * z0 x_pm (e_idx j)))) -
          (∑ j, w j * (c⁻¹ * Real.tanh (c * z0 x_mp (e_idx j)))) := by
      dsimp [m_pp, m_mm]; rw [hpm_neg, hmp_neg, hm_diff x_pp, hm_diff x_mm, hm_diff x_pm, hm_diff x_mp]; ring
    rw [h1]
    have hlin0 : ∑ j : Fin (cfg.widths l1.castSucc),
        w j * (z0 x_pp (e_idx j) + z0 x_mm (e_idx j) - z0 x_pm (e_idx j) - z0 x_mp (e_idx j)) = 0 :=
      Finset.sum_eq_zero fun j _ => by
        rw [show z0 x_pp (e_idx j) + z0 x_mm (e_idx j) - z0 x_pm (e_idx j) - z0 x_mp (e_idx j) = 0 by
          linarith [hz_bal (e_idx j)], mul_zero]
    calc (∑ j, w j * (c⁻¹ * Real.tanh (c * z0 x_pp (e_idx j)))) +
          (∑ j, w j * (c⁻¹ * Real.tanh (c * z0 x_mm (e_idx j)))) -
          (∑ j, w j * (c⁻¹ * Real.tanh (c * z0 x_pm (e_idx j)))) -
          (∑ j, w j * (c⁻¹ * Real.tanh (c * z0 x_mp (e_idx j))))
        = ((∑ j, w j * res (z0 x_pp (e_idx j))) + (∑ j, w j * res (z0 x_mm (e_idx j))) -
            (∑ j, w j * res (z0 x_pm (e_idx j))) - (∑ j, w j * res (z0 x_mp (e_idx j)))) +
          ∑ j, w j * (z0 x_pp (e_idx j) + z0 x_mm (e_idx j) - z0 x_pm (e_idx j) - z0 x_mp (e_idx j)) := by
            simp_rw [← Finset.sum_add_distrib, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
            exact Finset.sum_congr rfl fun j _ => by dsimp [res]; ring
      _ = _ := by rw [hlin0, add_zero]
  have hsingle_bd : ∀ x : Fin (cfg.widths 0) → ℝ, (∑ k, x k ^ 2 ≤ R_x ^ 2) →
      |∑ j, w j * res (z0 x (e_idx j))| ≤ (c ^ 2 / 3) * ΔR₂ * (R₁ * Rx_tilde) ^ 3 := fun x hx => by
    have hz_sq : ∑ j : Fin (cfg.widths l1.castSucc), (z0 x (e_idx j)) ^ 2 ≤ (R₁ * Rx_tilde) ^ 2 := by
      rw [Equiv.sum_comp e_idx (fun r => (z0 x r) ^ 2)]
      have h1 : ∑ r : Fin (cfg.widths l0.succ), (z0 x r) ^ 2 ≤
          ((∑ r, ∑ k, (θ_ref l0).W r k ^ 2) + ∑ r, (θ_ref l0).b r ^ 2) * ((∑ k, x k ^ 2) + 1) := by
        rw [← Finset.sum_add_distrib, Finset.sum_mul]
        exact Finset.sum_le_sum fun r _ => aff_sq_le_aux ((θ_ref l0).W r) x (biasFactor_sq_le_one cfg)
      refine h1.trans ?_
      rw [mul_pow, Real.sq_sqrt (by positivity), Real.sq_sqrt (by positivity)]
      exact mul_le_mul_of_nonneg_left (by linarith [hx]) (by positivity)
    set S2 : ℝ := ∑ j : Fin (cfg.widths l1.castSucc), (z0 x (e_idx j)) ^ 2
    have hsum6 : ∑ j : Fin (cfg.widths l1.castSucc), ((z0 x (e_idx j)) ^ 2) ^ 3 ≤ S2 ^ 3 :=
      calc ∑ j : Fin (cfg.widths l1.castSucc), ((z0 x (e_idx j)) ^ 2) ^ 3
          = ∑ j, (z0 x (e_idx j)) ^ 2 * ((z0 x (e_idx j)) ^ 2) ^ 2 := Finset.sum_congr rfl fun _ _ => by ring
        _ ≤ ∑ j, (z0 x (e_idx j)) ^ 2 * S2 ^ 2 := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left
            (pow_le_pow_left₀ (sq_nonneg _) (Finset.single_le_sum (fun k _ => sq_nonneg (z0 x (e_idx k))) (Finset.mem_univ j)) 2) (sq_nonneg _)
        _ = S2 * S2 ^ 2 := by rw [← Finset.sum_mul]
        _ = S2 ^ 3 := by ring
    have hres_sq : ∑ j, (res (z0 x (e_idx j))) ^ 2 ≤ ((c ^ 2 / 3) * (R₁ * Rx_tilde) ^ 3) ^ 2 := by
      calc ∑ j, (res (z0 x (e_idx j))) ^ 2 = ∑ j, |res (z0 x (e_idx j))| ^ 2 :=
            Finset.sum_congr rfl fun _ _ => (sq_abs _).symm
        _ ≤ ∑ j, ((c ^ 2 / 3) * |z0 x (e_idx j)| ^ 3) ^ 2 :=
            Finset.sum_le_sum fun j _ => pow_le_pow_left₀ (abs_nonneg _) (hres_bd _) 2
        _ = (c ^ 2 / 3) ^ 2 * ∑ j, ((z0 x (e_idx j)) ^ 2) ^ 3 := by
            rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun j _ => ?_
            rw [mul_pow, ← pow_mul, show (3 * 2 : ℕ) = 2 * 3 by ring, pow_mul, sq_abs]
        _ ≤ (c ^ 2 / 3) ^ 2 * ((R₁ * Rx_tilde) ^ 2) ^ 3 :=
            mul_le_mul_of_nonneg_left (hsum6.trans (pow_le_pow_left₀ (Finset.sum_nonneg fun _ _ => sq_nonneg _) hz_sq 3)) (sq_nonneg _)
        _ = ((c ^ 2 / 3) * (R₁ * Rx_tilde) ^ 3) ^ 2 := by ring
    have hcs := (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ w (fun j => res (z0 x (e_idx j)))).trans
      (mul_le_mul (by rw [Real.sq_sqrt (Finset.sum_nonneg fun _ _ => sq_nonneg _)]) hres_sq
        (Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg ΔR₂))
    have hrt := (Real.sqrt_le_sqrt hcs).trans_eq (by rw [← mul_pow, Real.sqrt_sq (by positivity)])
    rw [Real.sqrt_sq_eq_abs] at hrt
    exact hrt.trans_eq (by ring)
  have hsum4 : m_pp + m_mm + m_pm + m_mp ≤ 4 * ((c ^ 2 / 3) * ΔR₂ * (R₁ * Rx_tilde) ^ 3) := by
    rw [hquartet_id]
    have b1 := le_abs_self (∑ j, w j * res (z0 x_pp (e_idx j)))
    have b2 := le_abs_self (∑ j, w j * res (z0 x_mm (e_idx j)))
    have b3 := neg_le_abs (∑ j, w j * res (z0 x_pm (e_idx j)))
    have b4 := neg_le_abs (∑ j, w j * res (z0 x_mp (e_idx j)))
    linarith [hsingle_bd x_pp hpp, hsingle_bd x_mm hmm, hsingle_bd x_pm hpm, hsingle_bd x_mp hmp]
  have hmin : 4 * min (min m_pp m_mm) (min m_pm m_mp) ≤ m_pp + m_mm + m_pm + m_mp := by
    have hA := min_le_left (min m_pp m_mm) (min m_pm m_mp)
    have hB := min_le_right (min m_pp m_mm) (min m_pm m_mp)
    linarith [hA.trans (min_le_left m_pp m_mm), hA.trans (min_le_right m_pp m_mm),
      hB.trans (min_le_left m_pm m_mp), hB.trans (min_le_right m_pm m_mp)]
  linarith

end
end
end Paper.CoherentFitting
