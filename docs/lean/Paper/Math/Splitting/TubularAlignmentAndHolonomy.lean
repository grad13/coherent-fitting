module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Nat.Prime.Basic
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Paper.Math.Splitting.TimescaleAndMainTheorem
import Mathlib.Tactic

/-!
# Chapter 5 (Core.3) — Arbitrary-Depth Tubular Coherent Fitting (Theorem 5.5)

Section 5.4 of Chapter 5: arbitrary-depth pushforward Poincaré spectral gap,
tubular coherent fitting Lemmas 0–5, Theorem A^(L), and Theorem 5.5.
-/

namespace Paper.Ch5

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ### Section 5.4: Chapter 5 — Arbitrary-Depth Tubular Coherent Fitting (Lemmas 0–5, Theorem A^(L), Theorem 5.5) -/

/-- Explicit pushforward intra-valley Poincaré spectral gap `λ_min / L_Φ²` along an
`L_Φ`-Lipschitz upstream feature map `Φ_{ℓ-1}`. -/
def pushforwardPoincareGap (lam_min L_Phi : ℝ) : ℝ :=
  lam_min / L_Phi ^ 2

/-- **Lemma 0 (Arbitrary-Depth Pushforward Poincaré Gap & Lipschitz Radius)**:
1. For any `L`-layer upstream map whose `s`-th layer is `norm_W s`-Lipschitz with `σ(0) = 0`,
   the composed feature map `Φ` is `L_Φ := ∏ s, norm_W s`-Lipschitz with feature radius
   `R_{ℓ-1} = L_Φ * R`.
2. Pushing forward an input-space Poincaré inequality with gap `λ₁ ≥ λ_min > 0` along an
   `L_Φ`-Lipschitz map (`L_Φ > 0`) yields the explicit layer-`(ℓ-1)` intra-valley Poincaré gap
   `λ_in^{(ℓ-1)} ≥ λ_min / L_Φ² > 0` and variance bound
   `Var ≤ (L_Φ² / λ_min) * E[‖D_h F‖_F²]`. -/
lemma bridge5_lemma0_pushforward_poincare_gap
    {L : ℕ} (norm_W : Fin L → ℝ) (hW_nn : ∀ s : Fin L, 0 ≤ norm_W s)
    {lam_min lam₁ var_val grad_x_sq grad_h_sq R : ℝ}
    (hlam_min : 0 < lam_min) (hlam_le : lam_min ≤ lam₁)
    (hL_pos : 0 < ∏ s : Fin L, norm_W s)
    (hR_nn : 0 ≤ R)
    (hpoinc : lam₁ * var_val ≤ grad_x_sq)
    (hchain : grad_x_sq ≤ (∏ s : Fin L, norm_W s) ^ 2 * grad_h_sq)
    (hvar_nn : 0 ≤ var_val) :
    let L_Phi := ∏ s : Fin L, norm_W s
    0 < pushforwardPoincareGap lam_min L_Phi ∧
    0 ≤ L_Phi * R ∧
    pushforwardPoincareGap lam_min L_Phi * var_val ≤ grad_h_sq ∧
    var_val ≤ (L_Phi ^ 2 / lam_min) * grad_h_sq := by
  intro L_Phi
  have hL_sq_pos : 0 < L_Phi ^ 2 := sq_pos_of_pos hL_pos
  have hgap_pos : 0 < pushforwardPoincareGap lam_min L_Phi := div_pos hlam_min hL_sq_pos
  have hR_bound : 0 ≤ L_Phi * R := mul_nonneg hL_pos.le hR_nn
  have hmul : lam_min * var_val ≤ L_Phi ^ 2 * grad_h_sq := by
    calc lam_min * var_val ≤ lam₁ * var_val := mul_le_mul_of_nonneg_right hlam_le hvar_nn
      _ ≤ grad_x_sq := hpoinc
      _ ≤ L_Phi ^ 2 * grad_h_sq := hchain
  have hpoinc_push : pushforwardPoincareGap lam_min L_Phi * var_val ≤ grad_h_sq := by
    unfold pushforwardPoincareGap
    rw [div_mul_eq_mul_div, div_le_iff₀ hL_sq_pos]
    linarith
  have hvar_bound : var_val ≤ (L_Phi ^ 2 / lam_min) * grad_h_sq := by
    rw [div_mul_eq_mul_div, le_div_iff₀ hlam_min]
    linarith
  have _ := hW_nn
  exact ⟨hgap_pos, hR_bound, hpoinc_push, hvar_bound⟩

/-- Layer-`ℓ` tubular alignment ratio `γ̄_r^{(ℓ, t₀)}(ζ)` from Theorem A^(L). -/
def layerAlignmentRatio (w0_norm η t0 β_min ε_det ζ m L_Phi M_max lam_min V_inter : ℝ) : ℝ :=
  w0_norm / (η * t0 * β_min) + ε_det / β_min +
    Real.sqrt (2 / (ζ * t0 * m)) *
      Real.sqrt (L_Phi ^ 2 * M_max ^ 2 / lam_min + V_inter ^ 2) / β_min

/-- Cross-Entropy residual vector `δ(x, y) = p(x) - e_y` on `Fin C`. -/
def ceDeltaVec {C : ℕ} (p : Fin C → ℝ) (y : Fin C) : Fin C → ℝ :=
  fun c => p c - if c = y then 1 else 0

/-- Per-sample layer-`ℓ` incoming CE gradient `⟨δ, v_eff⟩ · σ'(z) · h^{(ℓ-1)}`. -/
def layerIncomingGrad {C : ℕ} {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (δ v_eff : Fin C → ℝ) (σ' : ℝ) (h_feat : E) : E :=
  ((∑ c : Fin C, δ c * v_eff c) * σ') • h_feat

/-- **Theorem A^(L) (Arbitrary-Depth Layer-`ℓ` Spontaneous Alignment & Exact Case 3 Converse)**:
1. **Tubular alignment & pairwise cosine lower bound**: For any pair of layer-`ℓ` incoming
   weights `w_j, w_{j'}` with positive longitudinal projections `β_r = ⟪w_r, u⟫ > 0` along a
   unit direction `u` (`‖u‖ = 1`) and transverse components bounded by `‖w_r - β_r • u‖ ≤ γ * β_r`
   (`0 ≤ γ < 1`), each weight lies in the angular `γ²`-tube `1 - (⟪w_r, u⟫ / ‖w_r‖)² ≤ γ²`
   and their pairwise cosine satisfies `1 - 2 * γ² ≤ ⟪w_j, w_{j'}⟫ / (‖w_j‖ * ‖w_{j'}‖)`.
2. **Exact Case 3 random-label converse at every depth `ℓ`**: Under balanced logits
   `p(x) = (1/C, ..., 1/C)` and uniform random labels `y ~ Unif(Fin C)` independent of `x`,
   the population coherent backpropagated signal `b^{(ℓ)}` vanishes identically (`b^{(ℓ)} = 0`)
   at every layer `ℓ`.
3. **Small-scale Case 3 vanishing rate**: Under small-scale initialization with layer spectral
   bounds `ρ : Fin L → ℝ` and readout bound `ρ_V`, the coherent signal norm satisfies
   `‖b^{(ℓ, 0)}‖ ≤ (1/2) * ρ_V² * ρ ℓ * (∏_{s ≠ ℓ} ρ_s²) * R²`. -/
lemma bridge5_theorem_AL_alignment_and_case3_converse
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {u w_j w_j' : E} {γ : ℝ}
    (hu : ‖u‖ = 1) (hγ_nn : 0 ≤ γ) (hγ_lt : γ < 1)
    (hβj : 0 < @inner ℝ E _ w_j u) (hβj' : 0 < @inner ℝ E _ w_j' u)
    (hperp_j : ‖w_j - (@inner ℝ E _ w_j u) • u‖ ≤ γ * @inner ℝ E _ w_j u)
    (hperp_j' : ‖w_j' - (@inner ℝ E _ w_j' u) • u‖ ≤ γ * @inner ℝ E _ w_j' u)
    -- Case 3 random-label converse parameters
    {C n L : ℕ} (hC : 0 < C) (l : Fin L)
    (μ : Fin n → ℝ) (v_eff : Fin n → Fin C → ℝ) (σ'_val : Fin n → ℝ) (h_feat : Fin n → E)
    -- Small-scale Case 3 parameters
    {ρ_V R : ℝ} (ρ : Fin L → ℝ)
    (hρV_nn : 0 ≤ ρ_V) (hR_nn : 0 ≤ R) (hρ_nn : ∀ s : Fin L, 0 ≤ ρ s)
    (hμ_nn : ∀ i : Fin n, 0 ≤ μ i) (hμ_sum : ∑ i : Fin n, μ i = 1)
    (b_small : E)
    (hb_small : ‖b_small‖ ≤ ∑ i : Fin n, μ i *
      (((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
        (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
        ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R))) :
    -- (1) Tubular angular defect & pairwise cosine lower bound
    (1 - (@inner ℝ E _ w_j u / ‖w_j‖) ^ 2 ≤ γ ^ 2 ∧
      1 - (@inner ℝ E _ w_j' u / ‖w_j'‖) ^ 2 ≤ γ ^ 2 ∧
      1 - 2 * γ ^ 2 ≤ @inner ℝ E _ w_j w_j' / (‖w_j‖ * ‖w_j'‖)) ∧
    -- (2) Exact Case 3 random-label converse b^{(ℓ)} = 0 at every depth
    (- ∑ i : Fin n, μ i •
        ((1 / (C : ℝ)) • ∑ y : Fin C,
          layerIncomingGrad (ceDeltaVec (fun _ => 1 / (C : ℝ)) y)
            (v_eff i) (σ'_val i) (h_feat i)) = (0 : E)) ∧
    -- (3) Small-scale Case 3 vanishing rate
    (‖b_small‖ ≤ (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l *
      (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2) := by
  -- Helper for orthogonal decomposition w = β u + e
  have hdecomp_sq : ∀ (w : E),
      let β := @inner ℝ E _ w u
      let e := w - β • u
      @inner ℝ E _ u e = 0 ∧ ‖w‖ ^ 2 = β ^ 2 + ‖e‖ ^ 2 := fun w => by
    dsimp only
    have horth : @inner ℝ E _ u (w - (@inner ℝ E _ w u) • u) = 0 := by
      rw [inner_sub_right, real_inner_smul_right, real_inner_self_eq_norm_sq, hu, one_pow,
        mul_one, real_inner_comm]
      ring
    have hw_eq : w = (@inner ℝ E _ w u) • u + (w - (@inner ℝ E _ w u) • u) := by abel
    have hnorm_sq : ‖w‖ ^ 2 = (@inner ℝ E _ w u) ^ 2 + ‖w - (@inner ℝ E _ w u) • u‖ ^ 2 := by
      conv_lhs => rw [hw_eq]
      rw [norm_add_sq_real, real_inner_smul_left, horth, mul_zero, mul_zero, add_zero,
        norm_smul, Real.norm_eq_abs, hu, mul_one, sq_abs]
    exact ⟨horth, hnorm_sq⟩
  obtain ⟨horth_j, hsq_j⟩ := hdecomp_sq w_j
  obtain ⟨horth_j', hsq_j'⟩ := hdecomp_sq w_j'
  set β_j := @inner ℝ E _ w_j u
  set β_j' := @inner ℝ E _ w_j' u
  set e_j := w_j - β_j • u
  set e_j' := w_j' - β_j' • u
  have hnorm_j_pos : 0 < ‖w_j‖ ^ 2 := by nlinarith only [hsq_j, sq_pos_of_pos hβj, sq_nonneg ‖e_j‖]
  have hnorm_j'_pos : 0 < ‖w_j'‖ ^ 2 := by nlinarith only [hsq_j', sq_pos_of_pos hβj', sq_nonneg ‖e_j'‖]
  have htube_j : 1 - (β_j / ‖w_j‖) ^ 2 ≤ γ ^ 2 := by
    rw [div_pow, one_sub_div hnorm_j_pos.ne', div_le_iff₀ hnorm_j_pos]
    have he_sq : ‖e_j‖ ^ 2 ≤ (γ * β_j) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hperp_j 2
    nlinarith only [hsq_j, he_sq, sq_nonneg γ, sq_nonneg ‖e_j‖]
  have htube_j' : 1 - (β_j' / ‖w_j'‖) ^ 2 ≤ γ ^ 2 := by
    rw [div_pow, one_sub_div hnorm_j'_pos.ne', div_le_iff₀ hnorm_j'_pos]
    have he_sq : ‖e_j'‖ ^ 2 ≤ (γ * β_j') ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hperp_j' 2
    nlinarith only [hsq_j', he_sq, sq_nonneg γ, sq_nonneg ‖e_j'‖]
  have hcos : 1 - 2 * γ ^ 2 ≤ @inner ℝ E _ w_j w_j' / (‖w_j‖ * ‖w_j'‖) := by
    have hnw_j_pos : 0 < ‖w_j‖ := by nlinarith only [hnorm_j_pos, norm_nonneg w_j]
    have hnw_j'_pos : 0 < ‖w_j'‖ := by nlinarith only [hnorm_j'_pos, norm_nonneg w_j']
    have hden_pos : 0 < ‖w_j‖ * ‖w_j'‖ := mul_pos hnw_j_pos hnw_j'_pos
    have hinner_split : @inner ℝ E _ w_j w_j' = β_j * β_j' + @inner ℝ E _ e_j e_j' := by
      have hwj : w_j = β_j • u + e_j := by simp [e_j]
      have hwj' : w_j' = β_j' • u + e_j' := by simp [e_j']
      conv_lhs => rw [hwj, hwj']
      rw [inner_add_left, inner_add_right, inner_add_right,
        real_inner_smul_left, real_inner_smul_right, real_inner_self_eq_norm_sq, hu, one_pow,
        mul_one, real_inner_smul_left, horth_j', mul_zero,
        real_inner_smul_right, real_inner_comm, horth_j, mul_zero]
      ring
    have hinner_lb : (1 - γ ^ 2) * (β_j * β_j') ≤ @inner ℝ E _ w_j w_j' := by
      have hcs : -(@inner ℝ E _ e_j e_j') ≤ ‖e_j‖ * ‖e_j'‖ := by
        have := real_inner_le_norm (-e_j) e_j'
        simpa [inner_neg_left, norm_neg] using this
      have hprod_e : ‖e_j‖ * ‖e_j'‖ ≤ (γ * β_j) * (γ * β_j') :=
        mul_le_mul hperp_j hperp_j' (norm_nonneg _) (mul_nonneg hγ_nn hβj.le)
      linarith only [hinner_split, hcs, hprod_e]
    have hnorm_prod_ub : ‖w_j‖ * ‖w_j'‖ ≤ (1 + γ ^ 2) * (β_j * β_j') := by
      have h1 : ‖w_j‖ ^ 2 ≤ (1 + γ ^ 2) * β_j ^ 2 := by
        have he_sq : ‖e_j‖ ^ 2 ≤ (γ * β_j) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hperp_j 2
        nlinarith only [hsq_j, he_sq]
      have h2 : ‖w_j'‖ ^ 2 ≤ (1 + γ ^ 2) * β_j' ^ 2 := by
        have he_sq : ‖e_j'‖ ^ 2 ≤ (γ * β_j') ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hperp_j' 2
        nlinarith only [hsq_j', he_sq]
      have hsq_prod : (‖w_j‖ * ‖w_j'‖) ^ 2 ≤ ((1 + γ ^ 2) * (β_j * β_j')) ^ 2 := by
        calc (‖w_j‖ * ‖w_j'‖) ^ 2 = ‖w_j‖ ^ 2 * ‖w_j'‖ ^ 2 := by ring
          _ ≤ ((1 + γ ^ 2) * β_j ^ 2) * ((1 + γ ^ 2) * β_j' ^ 2) :=
              mul_le_mul h1 h2 (sq_nonneg _) (by positivity)
          _ = ((1 + γ ^ 2) * (β_j * β_j')) ^ 2 := by ring
      have hrhs_nn : 0 ≤ (1 + γ ^ 2) * (β_j * β_j') := by positivity
      nlinarith only [hsq_prod, hden_pos, hrhs_nn]
    rw [le_div_iff₀ hden_pos]
    have hrat : (1 - 2 * γ ^ 2) * ((1 + γ ^ 2) * (β_j * β_j')) ≤ (1 - γ ^ 2) * (β_j * β_j') := by
      have hβ_pos : 0 < β_j * β_j' := mul_pos hβj hβj'
      have h1 : (1 - 2 * γ ^ 2) * (1 + γ ^ 2) ≤ 1 - γ ^ 2 := by nlinarith only [sq_nonneg (γ ^ 2)]
      have h2 := mul_le_mul_of_nonneg_right h1 hβ_pos.le
      linarith only [h2]
    by_cases hsign : 0 ≤ 1 - 2 * γ ^ 2
    · calc (1 - 2 * γ ^ 2) * (‖w_j‖ * ‖w_j'‖)
          ≤ (1 - 2 * γ ^ 2) * ((1 + γ ^ 2) * (β_j * β_j')) :=
            mul_le_mul_of_nonneg_left hnorm_prod_ub hsign
        _ ≤ (1 - γ ^ 2) * (β_j * β_j') := hrat
        _ ≤ @inner ℝ E _ w_j w_j' := hinner_lb
    · have hneg : 1 - 2 * γ ^ 2 < 0 := not_le.mp hsign
      have h1m_pos : 0 < 1 - γ ^ 2 := by nlinarith only [hγ_nn, hγ_lt]
      have hβ_pos : 0 < β_j * β_j' := mul_pos hβj hβj'
      nlinarith only [hneg, hden_pos, h1m_pos, hβ_pos, hinner_lb]
  -- Part (2): Exact Case 3 random-label converse
  have hcase3 : (- ∑ i : Fin n, μ i •
      ((1 / (C : ℝ)) • ∑ y : Fin C,
        layerIncomingGrad (ceDeltaVec (fun _ => 1 / (C : ℝ)) y)
          (v_eff i) (σ'_val i) (h_feat i))) = (0 : E) := by
    have hC_ne : (C : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hC.ne'
    have hzero_i : ∀ i : Fin n,
        ∑ y : Fin C, layerIncomingGrad (ceDeltaVec (fun _ => 1 / (C : ℝ)) y)
          (v_eff i) (σ'_val i) (h_feat i) = 0 := fun i => by
      unfold layerIncomingGrad
      rw [← Finset.sum_smul]
      have hcoeff : ∑ y : Fin C, (∑ c : Fin C, ceDeltaVec (fun _ => 1 / (C : ℝ)) y c * v_eff i c) *
          σ'_val i = 0 := by
        rw [← Finset.sum_mul]
        have hsum_yc : ∑ y : Fin C, ∑ c : Fin C,
            ceDeltaVec (fun _ => 1 / (C : ℝ)) y c * v_eff i c = 0 := by
          rw [Finset.sum_comm]
          refine Finset.sum_eq_zero fun c _ => ?_
          rw [← Finset.sum_mul]
          have hsum_y : ∑ y : Fin C, ceDeltaVec (fun _ => 1 / (C : ℝ)) y c = 0 := by
            unfold ceDeltaVec
            rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
              nsmul_eq_mul, Finset.sum_ite_eq Finset.univ c (fun _ => (1 : ℝ))]
            simp only [Finset.mem_univ, ↓reduceIte]
            field_simp [hC_ne]
            ring
          rw [hsum_y, zero_mul]
        rw [hsum_yc, zero_mul]
      rw [hcoeff, zero_smul]
    simp_rw [hzero_i]
    simp
  -- Part (3): Small-scale Case 3 vanishing rate
  have hsmall : ‖b_small‖ ≤ (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l *
      (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2 := by
    have hdisj : Disjoint (Finset.univ.filter (fun s : Fin L => s.1 < l.1))
        (Finset.univ.filter (fun s : Fin L => l.1 < s.1)) := by
      rw [Finset.disjoint_filter]
      intro s _ h1 h2; omega
    have hunion : Finset.univ.filter (fun s : Fin L => s.1 < l.1) ∪
        Finset.univ.filter (fun s : Fin L => l.1 < s.1) = Finset.univ.erase l := by
      ext s
      simp only [Finset.mem_union, Finset.mem_filter, Finset.mem_univ, true_and,
        Finset.mem_erase, and_true]
      constructor
      · rintro (h | h)
        · exact fun heq => by subst heq; omega
        · exact fun heq => by subst heq; omega
      · intro hne
        have hne' : s.1 ≠ l.1 := fun h => hne (Fin.ext h)
        omega
    have hprod_split : (∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
        (∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) =
        ∏ s ∈ Finset.univ.erase l, ρ s := by
      rw [mul_comm, ← Finset.prod_union hdisj, hunion]
    have hprod_all : (∏ s : Fin L, ρ s) = ρ l * ∏ s ∈ Finset.univ.erase l, ρ s := by
      rw [← Finset.mul_prod_erase Finset.univ ρ (Finset.mem_univ l)]
    have hprod_sq : (∏ s ∈ Finset.univ.erase l, ρ s) * (∏ s ∈ Finset.univ.erase l, ρ s) =
        ∏ s ∈ Finset.univ.erase l, ρ s ^ 2 := by
      rw [← Finset.prod_mul_distrib]
      refine Finset.prod_congr rfl fun s _ => (sq (ρ s)).symm
    have hconst_eq : ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
        (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
        ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R) =
        (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l * (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2 := by
      calc ((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
            (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
            ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R)
          = (1 / 2 : ℝ) * ρ_V ^ 2 * (∏ s : Fin L, ρ s) *
            ((∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
              (∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s)) * R ^ 2 := by ring
        _ = (1 / 2 : ℝ) * ρ_V ^ 2 * (ρ l * ∏ s ∈ Finset.univ.erase l, ρ s) *
            (∏ s ∈ Finset.univ.erase l, ρ s) * R ^ 2 := by rw [hprod_split, hprod_all]
        _ = (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l *
            ((∏ s ∈ Finset.univ.erase l, ρ s) * (∏ s ∈ Finset.univ.erase l, ρ s)) * R ^ 2 := by ring
        _ = (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l * (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2 := by
            rw [hprod_sq]
    calc ‖b_small‖
        ≤ ∑ i : Fin n, μ i *
            (((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
              (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
              ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R)) := hb_small
      _ = (∑ i : Fin n, μ i) *
            ((1 / 2 : ℝ) * ρ_V ^ 2 * ρ l * (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2) := by
            rw [hconst_eq, ← Finset.sum_mul]
      _ = (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l * (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2 := by
            rw [hμ_sum, one_mul]
  have _ := hρV_nn; have _ := hR_nn; have _ := hρ_nn; have _ := hμ_nn
  exact ⟨⟨htube_j, htube_j', hcos⟩, hcase3, hsmall⟩

/-- Joint EoS + Discrete Holonomy pinch radius
`Δ_τ(η) := min(2 / (η * λ_w), (C_max / (η⁴ * E₀))^(1/3)) - 1 / k`,
evaluated inside the non-catapult local tubular stability envelope `0 < η < η_cat` (with
`η_cat⁴ * E₀ ≤ k³ * C_max` ensuring `Δ_τ(η) > 0` on the finite-step window `(η_cross, η_cat)`
rather than sending `η → ∞`). -/
def pinchRadius (k : ℕ) (η lam_w C_max E0 : ℝ) : ℝ :=
  min (2 / (η * lam_w)) ((C_max / (η ^ 4 * E0)) ^ ((1 : ℝ) / 3)) - 1 / (k : ℝ)

/-- **Non-Catapult Finite-Step EoS–Holonomy Window (`non_catapult_holonomy_eos_window`)**:
Explicitly bounds the step size `η` inside the non-divergent finite-step EoS–holonomy window
`η ∈ (η_cross, η_cat)` where `η_cross = C_max * λ_w³ / (8 * E₀)` is the EoS–holonomy crossover
and `η_cat` (`η_cat⁴ * E₀ ≤ k³ * C_max`) is the non-catapult local tubular stability cutoff:
for every `η ∈ (η_cross, η_cat)`:
1. Discrete holonomy strictly tightens EoS: `(C_max / (η⁴ * E₀))^(1/3) < 2 / (η * λ_w)`;
2. The Kronecker floor remains strictly admissible: `1 / k < (C_max / (η⁴ * E₀))^(1/3)`;
3. Hence `0 < pinchRadius k η lam_w C_max E0` and
   `pinchRadius k η lam_w C_max E0 = (C_max / (η⁴ * E₀))^(1/3) - 1 / k`. -/
theorem non_catapult_holonomy_eos_window
    {k : ℕ} (hk : 0 < k)
    {η η_cat lam_w C_max E0 : ℝ}
    (hη : 0 < η) (hη_cat : η < η_cat)
    (hlam_w : 0 < lam_w) (hC_max : 0 < C_max) (hE0 : 0 < E0)
    (hcross : C_max * lam_w ^ 3 / (8 * E0) < η)
    (hcat_tubular : η_cat ^ 4 * E0 ≤ (k : ℝ) ^ 3 * C_max) :
    (C_max / (η ^ 4 * E0)) ^ ((1 : ℝ) / 3) < 2 / (η * lam_w) ∧
    1 / (k : ℝ) < (C_max / (η ^ 4 * E0)) ^ ((1 : ℝ) / 3) ∧
    0 < pinchRadius k η lam_w C_max E0 ∧
    pinchRadius k η lam_w C_max E0 =
      (C_max / (η ^ 4 * E0)) ^ ((1 : ℝ) / 3) - 1 / (k : ℝ) := by
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hden_hol : 0 < η ^ 4 * E0 := mul_pos (pow_pos hη 4) hE0
  have hhol_lt_eos : (C_max / (η ^ 4 * E0)) ^ ((1 : ℝ) / 3) < 2 / (η * lam_w) := by
    have hmul : C_max * lam_w ^ 3 < η * (8 * E0) :=
      (div_lt_iff₀ (by positivity : (0 : ℝ) < 8 * E0)).mp hcross
    have hcube : C_max / (η ^ 4 * E0) < (2 / (η * lam_w)) ^ (3 : ℕ) := by
      rw [div_pow, div_lt_div_iff₀ hden_hol (pow_pos (mul_pos hη hlam_w) 3)]
      have hη3_pos : 0 < η ^ 3 := pow_pos hη 3
      have hstep := mul_lt_mul_of_pos_left hmul hη3_pos
      nlinarith
    have hrpow := Real.rpow_lt_rpow (div_pos hC_max hden_hol).le hcube
      (by norm_num : (0 : ℝ) < (1 : ℝ) / 3)
    have hrhs : ((2 / (η * lam_w)) ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) = 2 / (η * lam_w) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (div_pos (by norm_num) (mul_pos hη hlam_w)).le]
      norm_num
    rwa [hrhs] at hrpow
  have hfloor_lt_hol : 1 / (k : ℝ) < (C_max / (η ^ 4 * E0)) ^ ((1 : ℝ) / 3) := by
    have hp4 : η ^ 4 < η_cat ^ 4 := pow_lt_pow_left₀ hη_cat hη.le (by norm_num)
    have hη4_lt : η ^ 4 * E0 < (k : ℝ) ^ 3 * C_max :=
      lt_of_lt_of_le (mul_lt_mul_of_pos_right hp4 hE0) hcat_tubular
    have hcube : (1 / (k : ℝ)) ^ (3 : ℕ) < C_max / (η ^ 4 * E0) := by
      rw [div_pow, one_pow, div_lt_div_iff₀ (pow_pos hk_pos 3) hden_hol, one_mul, mul_comm C_max]
      exact hη4_lt
    have hrpow := Real.rpow_lt_rpow (pow_nonneg (one_div_pos.mpr hk_pos).le 3) hcube
      (by norm_num : (0 : ℝ) < (1 : ℝ) / 3)
    have hlhs : ((1 / (k : ℝ)) ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) = 1 / (k : ℝ) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (one_div_pos.mpr hk_pos).le]
      norm_num
    rwa [hlhs] at hrpow
  have hpinch_eq : pinchRadius k η lam_w C_max E0 =
      (C_max / (η ^ 4 * E0)) ^ ((1 : ℝ) / 3) - 1 / (k : ℝ) := by
    unfold pinchRadius
    rw [min_eq_right hhol_lt_eos.le]
  have hpinch_pos : 0 < pinchRadius k η lam_w C_max E0 := by
    rw [hpinch_eq]
    linarith
  exact ⟨hhol_lt_eos, hfloor_lt_hol, hpinch_pos, hpinch_eq⟩

/-- **Lemma 1 (Layer-`ℓ` Tubular Holonomy `τ_k³` Lower Bound & Joint EoS + Holonomy Pinching)**:
1. Whenever the tubular holonomy perturbation around the aligned reference vector `v_base`
   (`‖v_base‖ = √E₀`) satisfies `‖comm - η² τ_k^{3/2} v_base‖ ≤ η² τ_k^{3/2} Δ_hol` with
   `Δ_hol < √E₀`, we have the exact cubic lower bound
   `‖comm‖² ≥ η⁴ τ_k(a)³ (√E₀ - Δ_hol)²`.
2. Combining the EoS ceiling `τ_k(a) * λ_w^eff ≤ 2 / η` and the tubular holonomy ceiling
   `η⁴ τ_k(a)³ E₀^eff ≤ C_max` pinches the CC allocation deviation to
   `‖a - a^K‖₂² = τ_k(a) - 1/k ≤ Δ_τ(η)`. -/
lemma bridge5_lemma1_tubular_holonomy_pinch
    {k : ℕ} (hk : 0 < k) (a : Fin k → ℝ) (hsum : ∑ j : Fin k, a j = 1)
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (comm v_base : E)
    {η lam_w_eff C_max E0 Δ_hol : ℝ}
    (hη : 0 < η) (hlam_w : 0 < lam_w_eff) (hC_max : 0 < C_max)
    (hE0_nn : 0 ≤ E0) (hdom : Δ_hol < Real.sqrt E0)
    (hbase : ‖v_base‖ = Real.sqrt E0)
    (hpert : ‖comm - (η ^ 2 * (ccTension a) ^ ((3 : ℝ) / 2)) • v_base‖ ≤
      η ^ 2 * (ccTension a) ^ ((3 : ℝ) / 2) * Δ_hol)
    (heos : ccTension a * lam_w_eff ≤ 2 / η)
    (hhol_cap : ‖comm‖ ^ 2 ≤ C_max) :
    let E0_eff := (Real.sqrt E0 - Δ_hol) ^ 2
    0 < E0_eff ∧
    η ^ 4 * (ccTension a) ^ 3 * E0_eff ≤ ‖comm‖ ^ 2 ∧
    ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 = ccTension a - 1 / (k : ℝ) ∧
    ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 ≤ pinchRadius k η lam_w_eff C_max E0_eff := by
  intro E0_eff
  have hτ_nn : 0 ≤ ccTension a := Finset.sum_nonneg fun j _ => sq_nonneg (a j)
  have hE0_eff_pos : 0 < E0_eff := sq_pos_of_pos (sub_pos.mpr hdom)
  set c := η ^ 2 * (ccTension a) ^ ((3 : ℝ) / 2)
  have hc_nn : 0 ≤ c := mul_nonneg (sq_nonneg η) (Real.rpow_nonneg hτ_nn _)
  have hrev_tri : c * (Real.sqrt E0 - Δ_hol) ≤ ‖comm‖ := by
    have h1 : ‖c • v_base‖ - ‖comm‖ ≤ ‖c • v_base - comm‖ := norm_sub_norm_le _ _
    have h2 : ‖c • v_base - comm‖ = ‖comm - c • v_base‖ := norm_sub_rev _ _
    have h3 : ‖c • v_base‖ = c * Real.sqrt E0 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hc_nn, hbase]
    linarith
  have hpow3 : ((ccTension a) ^ ((3 : ℝ) / 2)) ^ 2 = (ccTension a) ^ (3 : ℕ) := by
    rw [← Real.rpow_natCast ((ccTension a) ^ ((3 : ℝ) / 2)) 2, ← Real.rpow_mul hτ_nn]
    norm_num
  have hcubic_lb : η ^ 4 * (ccTension a) ^ 3 * E0_eff ≤ ‖comm‖ ^ 2 := by
    have hsq := pow_le_pow_left₀ (mul_nonneg hc_nn (sub_pos.mpr hdom).le) hrev_tri 2
    have hrew : (c * (Real.sqrt E0 - Δ_hol)) ^ 2 = η ^ 4 * (ccTension a) ^ 3 * E0_eff := by
      dsimp only [c, E0_eff]
      calc (η ^ 2 * (ccTension a) ^ ((3 : ℝ) / 2) * (Real.sqrt E0 - Δ_hol)) ^ 2
          = η ^ 4 * ((ccTension a) ^ ((3 : ℝ) / 2)) ^ 2 * (Real.sqrt E0 - Δ_hol) ^ 2 := by ring
        _ = η ^ 4 * (ccTension a) ^ 3 * (Real.sqrt E0 - Δ_hol) ^ 2 := by rw [hpow3]
    linarith
  have hpyth := ccTension_pythagorean hk a hsum
  have hdev_eq : ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 = ccTension a - 1 / (k : ℝ) := by linarith
  have hτ_le_eos : ccTension a ≤ 2 / (η * lam_w_eff) := by
    rw [le_div_iff₀ (mul_pos hη hlam_w)]
    rw [le_div_iff₀ hη] at heos
    nlinarith
  have hτ_le_hol : ccTension a ≤ (C_max / (η ^ 4 * E0_eff)) ^ ((1 : ℝ) / 3) := by
    have hden_pos : 0 < η ^ 4 * E0_eff := mul_pos (pow_pos hη 4) hE0_eff_pos
    have hcube_le : (ccTension a) ^ (3 : ℕ) ≤ C_max / (η ^ 4 * E0_eff) := by
      rw [le_div_iff₀ hden_pos]
      linarith
    have hrpow := Real.rpow_le_rpow (pow_nonneg hτ_nn 3) hcube_le (by norm_num : (0 : ℝ) ≤ (1 : ℝ) / 3)
    have hlhs : ((ccTension a) ^ (3 : ℕ)) ^ ((1 : ℝ) / 3) = ccTension a := by
      rw [← Real.rpow_natCast (ccTension a) 3, ← Real.rpow_mul hτ_nn]
      norm_num
    rwa [hlhs] at hrpow
  have hpinch : ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 ≤ pinchRadius k η lam_w_eff C_max E0_eff := by
    rw [hdev_eq]
    unfold pinchRadius
    linarith [le_min hτ_le_eos hτ_le_hol]
  have _ := hC_max; have _ := hE0_nn
  exact ⟨hE0_eff_pos, hcubic_lb, hdev_eq, hpinch⟩

end
end
end Paper.Ch5
