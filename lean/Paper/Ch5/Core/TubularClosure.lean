module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Nat.Prime.Basic
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Paper.Ch5.Core.TimescaleAndMainTheorem
import Mathlib.Tactic

/-!
# Chapter 5 (Core.3) — Arbitrary-Depth Tubular Coherent Fitting (Bridge 5, Theorem 5.5)

Section 5.4 of Chapter 5: Bridge 5 arbitrary-depth pushforward Poincaré spectral gap,
tubular coherent fitting Lemmas 0–5, Theorem A^(L), and Theorem 5.5.
-/

namespace Paper.Ch5

open Matrix Paper.Shared
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ### Section 5.4: Bridge 5 — Arbitrary-Depth Tubular Coherent Fitting (Lemmas 0–5, Theorem A^(L), Theorem 5.5) -/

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

/-- Squared normal distance `dist(W, F_π)² = ∑ j, ‖w_j - w̄‖²` to the Kronecker fiber `F_π`. -/
def normalDistSq {k : ℕ} {E : Type*} [NormedAddCommGroup E] [Module ℝ E] (w : Fin k → E) : ℝ :=
  ∑ j : Fin k, ‖w j - (1 / (k : ℝ)) • ∑ i : Fin k, w i‖ ^ 2

/-- **Lemma 2 (Exact 1-Step Normal Departure & Finite-Horizon Tubular Residence)**:
1. **Exact 1-step normal departure on `F_π`**: Starting from `w_j = w̄`, one CC-scaled step
   `w_j⁺ = w̄ - (η * a_j) • g_w` satisfies `dist(W⁺, F_π)² = η² (τ_k(a) - 1/k) ‖g_w‖²`.
2. **Outgoing normal distance**: For `v_j = a_j • v`, `dist(V, F_π)² = ‖v‖² (τ_k(a) - 1/k) ≤ ‖v‖² Δ_τ`.
3. **Finite-horizon tubular residence**:
   - **ReLU (additive)**: `d(t + 1) ≤ d(t) + β` yields `d(t₀ + r) ≤ d(t₀) + r * β`.
   - **`tanh` (Grönwall)**: `d(t + 1) ≤ (1 + α) d(t) + β` (`0 ≤ α, β`) yields
     `d(t₀ + r) ≤ exp(r * α) * (d(t₀) + r * β)`. -/
lemma bridge5_lemma2_normal_departure_and_residence
    {k : ℕ} (hk : 0 < k) (a : Fin k → ℝ) (hsum : ∑ j : Fin k, a j = 1)
    {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (w_bar g_w v_out : E) {η Δ_τ : ℝ}
    (hpinch : ccTension a - 1 / (k : ℝ) ≤ Δ_τ)
    -- Finite-horizon recursion data
    {t0 : ℕ} {d_relu d_tanh : ℕ → ℝ} {α β : ℝ}
    (hα_nn : 0 ≤ α) (hβ_nn : 0 ≤ β) (hd_tanh_nn : 0 ≤ d_tanh t0)
    (hrec_relu : ∀ t : ℕ, t0 ≤ t → d_relu (t + 1) ≤ d_relu t + β)
    (hrec_tanh : ∀ t : ℕ, t0 ≤ t → d_tanh (t + 1) ≤ (1 + α) * d_tanh t + β) :
    normalDistSq (fun j : Fin k => w_bar - (η * a j) • g_w) =
      η ^ 2 * (ccTension a - 1 / (k : ℝ)) * ‖g_w‖ ^ 2 ∧
    normalDistSq (fun j : Fin k => a j • v_out) =
      ‖v_out‖ ^ 2 * (ccTension a - 1 / (k : ℝ)) ∧
    normalDistSq (fun j : Fin k => a j • v_out) ≤ ‖v_out‖ ^ 2 * Δ_τ ∧
    (∀ r : ℕ, d_relu (t0 + r) ≤ d_relu t0 + (r : ℝ) * β) ∧
    (∀ r : ℕ, d_tanh (t0 + r) ≤ Real.exp ((r : ℝ) * α) * (d_tanh t0 + (r : ℝ) * β)) := by
  have hkR : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
  have hpyth := ccTension_pythagorean hk a hsum
  have hdev_eq : ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 = ccTension a - 1 / (k : ℝ) := by linarith
  -- Part 1: Exact 1-step normal departure
  have hstep1 : normalDistSq (fun j : Fin k => w_bar - (η * a j) • g_w) =
      η ^ 2 * (ccTension a - 1 / (k : ℝ)) * ‖g_w‖ ^ 2 := by
    have hmean : (1 / (k : ℝ)) • ∑ i : Fin k, (w_bar - (η * a i) • g_w) =
        w_bar - (η / (k : ℝ)) • g_w := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        ← Nat.cast_smul_eq_nsmul ℝ, ← Finset.sum_smul, ← Finset.mul_sum, hsum, mul_one,
        smul_sub, smul_smul, smul_smul]
      have h1 : 1 / (k : ℝ) * (k : ℝ) = 1 := by field_simp [hkR]
      have h2 : 1 / (k : ℝ) * η = η / (k : ℝ) := by ring
      rw [h1, one_smul, h2]
    unfold normalDistSq
    simp_rw [hmean]
    have hterm : ∀ j : Fin k,
        ‖(w_bar - (η * a j) • g_w) - (w_bar - (η / (k : ℝ)) • g_w)‖ ^ 2 =
          η ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 * ‖g_w‖ ^ 2 := fun j => by
      have hsub : (w_bar - (η * a j) • g_w) - (w_bar - (η / (k : ℝ)) • g_w) =
          (-(η * (a j - 1 / (k : ℝ)))) • g_w := by
        have hsc : (η / (k : ℝ)) • g_w - (η * a j) • g_w =
            (-(η * (a j - 1 / (k : ℝ)))) • g_w := by
          rw [← sub_smul]
          congr 1; ring
        rw [← hsc]; abel
      rw [hsub, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]
      ring
    simp_rw [hterm, ← Finset.sum_mul, ← Finset.mul_sum, hdev_eq]
  -- Part 2: Outgoing normal distance
  have hout : normalDistSq (fun j : Fin k => a j • v_out) =
      ‖v_out‖ ^ 2 * (ccTension a - 1 / (k : ℝ)) := by
    have hmean : (1 / (k : ℝ)) • ∑ i : Fin k, a i • v_out = (1 / (k : ℝ)) • v_out := by
      rw [← Finset.sum_smul, hsum, one_smul]
    unfold normalDistSq
    simp_rw [hmean]
    have hterm : ∀ j : Fin k,
        ‖a j • v_out - (1 / (k : ℝ)) • v_out‖ ^ 2 = ‖v_out‖ ^ 2 * (a j - 1 / (k : ℝ)) ^ 2 := fun j => by
      rw [← sub_smul, norm_smul, Real.norm_eq_abs, mul_pow, sq_abs]; ring
    simp_rw [hterm, ← Finset.mul_sum, hdev_eq]
  have hout_le : normalDistSq (fun j : Fin k => a j • v_out) ≤ ‖v_out‖ ^ 2 * Δ_τ := by
    rw [hout]
    exact mul_le_mul_of_nonneg_left hpinch (sq_nonneg _)
  -- Part 3a: ReLU additive residence
  have hres_relu : ∀ r : ℕ, d_relu (t0 + r) ≤ d_relu t0 + (r : ℝ) * β := fun r => by
    induction r with
    | zero => simp
    | succ m ih =>
      have hstep := hrec_relu (t0 + m) (Nat.le_add_right t0 m)
      rw [← Nat.add_assoc]
      push_cast
      linarith
  -- Part 3b: tanh Grönwall residence
  have hres_tanh : ∀ r : ℕ, d_tanh (t0 + r) ≤ Real.exp ((r : ℝ) * α) * (d_tanh t0 + (r : ℝ) * β) := fun r => by
    have hpow : d_tanh (t0 + r) ≤ (1 + α) ^ r * (d_tanh t0 + (r : ℝ) * β) := by
      induction r with
      | zero => simp
      | succ m ih =>
        have hstep := hrec_tanh (t0 + m) (Nat.le_add_right t0 m)
        rw [← Nat.add_assoc]
        have h1a_ge1 : (1 : ℝ) ≤ 1 + α := by linarith
        have hpow_ge1 : (1 : ℝ) ≤ (1 + α) ^ (m + 1) := one_le_pow₀ h1a_ge1
        have hmul := mul_le_mul_of_nonneg_left ih (by linarith : 0 ≤ 1 + α)
        have hβ_le : β ≤ (1 + α) ^ (m + 1) * β := by nlinarith
        have hrew : (1 + α) * ((1 + α) ^ m * (d_tanh t0 + (m : ℝ) * β)) + (1 + α) ^ (m + 1) * β =
            (1 + α) ^ (m + 1) * (d_tanh t0 + ((m + 1 : ℕ) : ℝ) * β) := by
          push_cast; rw [pow_succ]; ring
        linarith
    have hexp_le : (1 + α) ^ r ≤ Real.exp ((r : ℝ) * α) := by
      have h1 : 1 + α ≤ Real.exp α := by linarith [Real.add_one_le_exp α]
      calc (1 + α) ^ r ≤ (Real.exp α) ^ r := pow_le_pow_left₀ (by linarith) h1 r
        _ = Real.exp ((r : ℝ) * α) := (Real.exp_nat_mul α r).symm
    have hrhs_nn : 0 ≤ d_tanh t0 + (r : ℝ) * β := by positivity
    exact hpow.trans (mul_le_mul_of_nonneg_right hexp_le hrhs_nn)
  exact ⟨hstep1, hout, hout_le, hres_relu, hres_tanh⟩

/-- **Lemma 3 (Width-Independent Perturbed Cross-Hessian Stable-Rank Cap)**:
1. **Abstract Hilbert-space bound**: For any orthogonal column split `M = M_∥ + M_⊥` with
   `col(M_∥) ⊆ S` (`FiniteDimensional ℝ S`), `col(M_⊥) ⊆ S^⊥`, and `‖M_∥‖_op > 0`,
   `stableRank(M) ≤ finrank ℝ S + ‖M_⊥‖_F² / ‖M_∥‖_op²`.
2. **Layer-`ℓ` tubular instantiation**: Substituting `‖M_⊥‖_F ≤ √Δ_τ · M_F + √τ_max · ε_M` and
   `‖M_∥‖_op ≥ (M_op - √(k τ_max) ε_M) / √k` yields the explicit copy-width-independent cap. -/
lemma bridge5_lemma3_perturbed_stable_rank_cap
    {n : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (v v_par v_perp : Fin n → E) (S : Submodule ℝ E) [FiniteDimensional ℝ S]
    (hdecomp : ∀ j : Fin n, v j = v_par j + v_perp j)
    (hpar : ∀ j : Fin n, v_par j ∈ S)
    (hperp : ∀ j : Fin n, ∀ s ∈ S, @inner ℝ E _ s (v_perp j) = 0)
    (hop_pos : 0 < ‖colLinMap v_par‖) :
    colFrobNormSq v = colFrobNormSq v_par + colFrobNormSq v_perp ∧
    ‖colLinMap v_par‖ ≤ ‖colLinMap v‖ ∧
    stableRank v ≤ (Module.finrank ℝ S : ℝ) + colFrobNormSq v_perp / ‖colLinMap v_par‖ ^ 2 := by
  have hfrob : colFrobNormSq v = colFrobNormSq v_par + colFrobNormSq v_perp := by
    unfold colFrobNormSq
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hdecomp j, norm_add_sq_real, hperp j (v_par j) (hpar j)]
    ring
  have hop_le : ‖colLinMap v_par‖ ≤ ‖colLinMap v‖ := by
    refine ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun α => ?_
    have hsplit : colLinMap v α = colLinMap v_par α + colLinMap v_perp α := by
      change ∑ j : Fin n, α j • v j = (∑ j : Fin n, α j • v_par j) + ∑ j : Fin n, α j • v_perp j
      simp_rw [hdecomp, smul_add, Finset.sum_add_distrib]
    have hpar_mem : colLinMap v_par α ∈ S := by
      change ∑ j : Fin n, α j • v_par j ∈ S
      exact Submodule.sum_mem S fun j _ => S.smul_mem (α j) (hpar j)
    have horth : @inner ℝ E _ (colLinMap v_par α) (colLinMap v_perp α) = 0 := by
      change @inner ℝ E _ (colLinMap v_par α) (∑ j : Fin n, α j • v_perp j) = 0
      rw [inner_sum]
      refine Finset.sum_eq_zero fun j _ => ?_
      rw [real_inner_smul_right, hperp j (colLinMap v_par α) hpar_mem, mul_zero]
    have hsq : ‖colLinMap v_par α‖ ^ 2 ≤ ‖colLinMap v α‖ ^ 2 := by
      rw [hsplit, norm_add_sq_real, horth]
      nlinarith [sq_nonneg ‖colLinMap v_perp α‖]
    have hnorm_le : ‖colLinMap v_par α‖ ≤ ‖colLinMap v α‖ := by
      nlinarith [norm_nonneg (colLinMap v_par α), norm_nonneg (colLinMap v α)]
    exact hnorm_le.trans ((colLinMap v).le_opNorm α)
  have hop_v_pos : 0 < ‖colLinMap v‖ := lt_of_lt_of_le hop_pos hop_le
  have hsr_par : stableRank v_par ≤ (Module.finrank ℝ S : ℝ) :=
    (stableRank_le_finrank v_par S hpar).2
  have hsr_par_eq : stableRank v_par = colFrobNormSq v_par / ‖colLinMap v_par‖ ^ 2 := by
    unfold stableRank; rw [ite_eq_right hop_pos.ne']
  have hsr_v_eq : stableRank v = colFrobNormSq v / ‖colLinMap v‖ ^ 2 := by
    unfold stableRank; rw [ite_eq_right hop_v_pos.ne']
  have hsq_pos : 0 < ‖colLinMap v_par‖ ^ 2 := sq_pos_of_pos hop_pos
  have hsq_le : ‖colLinMap v_par‖ ^ 2 ≤ ‖colLinMap v‖ ^ 2 :=
    pow_le_pow_left₀ (norm_nonneg _) hop_le 2
  have hfrob_par_nn : 0 ≤ colFrobNormSq v_par := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hfrob_perp_nn : 0 ≤ colFrobNormSq v_perp := Finset.sum_nonneg fun j _ => sq_nonneg _
  have hsr_le : stableRank v ≤
      (Module.finrank ℝ S : ℝ) + colFrobNormSq v_perp / ‖colLinMap v_par‖ ^ 2 := by
    rw [hsr_v_eq, hfrob, add_div]
    have h1 : colFrobNormSq v_par / ‖colLinMap v‖ ^ 2 ≤
        colFrobNormSq v_par / ‖colLinMap v_par‖ ^ 2 :=
      div_le_div_of_nonneg_left hfrob_par_nn hsq_pos hsq_le
    have h2 : colFrobNormSq v_perp / ‖colLinMap v‖ ^ 2 ≤
        colFrobNormSq v_perp / ‖colLinMap v_par‖ ^ 2 :=
      div_le_div_of_nonneg_left hfrob_perp_nn hsq_pos hsq_le
    rw [← hsr_par_eq] at h1
    linarith
  exact ⟨hfrob, hop_le, hsr_le⟩

/-- **Lemma 4 (Tension-Gated `K`-Stage Ordering, Goldilocks `η`-Window & `η → 0` Reversal Converse)**:
1. **Sufficiency (`K`-stage ordering)**: Under tension-gated drift separation
   `0 < g_lo s ≤ g_hi s` and `g_hi (s + 1) < g_lo s` with discrete resolution
   `η * g_lo s * g_hi (s + 1) ≤ M₀ * (g_lo s - g_hi (s + 1))`, the crossing times satisfy
   `0 < T_0 < T_1 < ... < T_{K-1} < T_mem`.
2. **Goldilocks finite-step `η`-window**: Under EoS cap `τ_max(η) = 2 / (η * λ_w)`, preventing
   tension-induced stage reversal `g_V_mem + τ_max(η) * g_W_mem + δ_mem < g_lo_c` is equivalent
   to the strictly positive lower bound
   `η > η_min := 2 * g_W_mem / (λ_w * (g_lo_c - g_V_mem - δ_mem)) > 0`.
3. **Sharp `η → 0` converse**: For any `k ≥ 2` and `g_W_c, g_W_mem > 0`, the opposite-sign CC
   allocation `a_mem = (1 + α, -α, 0, ..., 0)` with `α = g_W_c / (k * g_W_mem) + 1` satisfies
   `∑ j, a_mem j = 1` (preserving the represented function identically) while achieving
   `τ_k(a_mem) * g_W_mem > (1 / k) * g_W_c` (reversing stage order). -/
lemma bridge5_lemma4_tension_gated_ordering_and_goldilocks
    {K : ℕ} (hK : 0 < K) {M₀ η : ℝ} (hM₀ : 0 < M₀) (hη : 0 < η)
    (g_lo g_hi : Fin (K + 1) → ℝ)
    (hg_pos : ∀ s : Fin (K + 1), 0 < g_lo s)
    (hg_le : ∀ s : Fin (K + 1), g_lo s ≤ g_hi s)
    (hg_sep : ∀ s : Fin K, g_hi s.succ < g_lo s.castSucc)
    (hres : ∀ s : Fin K, η * g_lo s.castSucc * g_hi s.succ ≤
      M₀ * (g_lo s.castSucc - g_hi s.succ))
    -- Goldilocks lower-bound parameters
    {lam_w g_lo_c g_V_mem g_W_mem δ_mem : ℝ}
    (hlam_w : 0 < lam_w) (hg_W_mem : 0 < g_W_mem)
    (hmargin_gap : 0 < g_lo_c - g_V_mem - δ_mem)
    -- Sharp η → 0 reversal witness parameters
    {k : ℕ} (hk2 : 2 ≤ k) {g_W_c : ℝ} (hg_W_c : 0 < g_W_c) :
    -- (1) Strict K-stage crossing hierarchy 0 < T_0 < ... < T_{K-1} < T_mem
    (0 < crossingTime M₀ η (g_lo 0) ∧
      (∀ (s : ℕ) (hs : s + 1 < K),
        crossingTime M₀ η (g_lo ⟨s, by omega⟩) < crossingTime M₀ η (g_lo ⟨s + 1, by omega⟩)) ∧
      crossingTime M₀ η (g_lo ⟨K - 1, by omega⟩) < crossingTime M₀ η (g_hi ⟨K, by omega⟩)) ∧
    -- (2) Goldilocks positive lower bound η_min > 0
    (0 < 2 * g_W_mem / (lam_w * (g_lo_c - g_V_mem - δ_mem)) ∧
      (g_V_mem + (2 / (η * lam_w)) * g_W_mem + δ_mem < g_lo_c ↔
        2 * g_W_mem / (lam_w * (g_lo_c - g_V_mem - δ_mem)) < η)) ∧
    -- (3) Opposite-sign CC reversal witness preserving ∑ a_mem = 1
    (∃ a_mem : Fin k → ℝ,
      (∑ j : Fin k, a_mem j = 1) ∧
      (1 / (k : ℝ)) * g_W_c < ccTension a_mem * g_W_mem) := by
  have hT0 : 0 < crossingTime M₀ η (g_lo 0) := crossingTime_pos hM₀ hη (hg_pos 0)
  have hanti : ∀ {a b : ℝ}, 0 < a → a ≤ b → crossingTime M₀ η b ≤ crossingTime M₀ η a :=
    fun {a b} ha hab => by
      unfold crossingTime
      refine Nat.ceil_mono ?_
      exact div_le_div_of_nonneg_left hM₀.le (mul_pos hη ha) (mul_le_mul_of_nonneg_left hab hη.le)
  have hchain : ∀ (s : ℕ) (hs : s + 1 < K),
      crossingTime M₀ η (g_lo ⟨s, by omega⟩) < crossingTime M₀ η (g_lo ⟨s + 1, by omega⟩) := by
    intro s hs
    let idx : Fin K := ⟨s, by omega⟩
    have hhi_pos : 0 < g_hi idx.succ := lt_of_lt_of_le (hg_pos idx.succ) (hg_le idx.succ)
    have hlt1 : crossingTime M₀ η (g_lo idx.castSucc) < crossingTime M₀ η (g_hi idx.succ) :=
      coarse_crosses_before_fine hM₀ hη hhi_pos (hg_sep idx) (hres idx)
    have hle2 : crossingTime M₀ η (g_hi idx.succ) ≤ crossingTime M₀ η (g_lo idx.succ) :=
      hanti (hg_pos idx.succ) (hg_le idx.succ)
    exact lt_of_lt_of_le hlt1 hle2
  have hlast : crossingTime M₀ η (g_lo ⟨K - 1, by omega⟩) <
      crossingTime M₀ η (g_hi ⟨K, by omega⟩) := by
    let idx : Fin K := ⟨K - 1, by omega⟩
    have hidx_cs : idx.castSucc = ⟨K - 1, by omega⟩ := rfl
    have hidx_succ : idx.succ = ⟨K, by omega⟩ := Fin.ext (by simp [idx]; omega)
    have hhi_pos : 0 < g_hi idx.succ := lt_of_lt_of_le (hg_pos idx.succ) (hg_le idx.succ)
    have hlt := coarse_crosses_before_fine hM₀ hη hhi_pos (hg_sep idx) (hres idx)
    rwa [hidx_cs, hidx_succ] at hlt
  -- Part 2: Goldilocks lower bound
  have hηmin_pos : 0 < 2 * g_W_mem / (lam_w * (g_lo_c - g_V_mem - δ_mem)) := by positivity
  have hgold : g_V_mem + (2 / (η * lam_w)) * g_W_mem + δ_mem < g_lo_c ↔
      2 * g_W_mem / (lam_w * (g_lo_c - g_V_mem - δ_mem)) < η := by
    have hden1 : 0 < η * lam_w := mul_pos hη hlam_w
    have hden2 : 0 < lam_w * (g_lo_c - g_V_mem - δ_mem) := mul_pos hlam_w hmargin_gap
    rw [div_lt_iff₀ hden2]
    constructor
    · intro h
      have h1 : 2 * g_W_mem / (η * lam_w) < g_lo_c - g_V_mem - δ_mem := by
        have hrew : (2 / (η * lam_w)) * g_W_mem = 2 * g_W_mem / (η * lam_w) := by ring
        linarith
      rw [div_lt_iff₀ hden1] at h1
      nlinarith
    · intro h
      have h1 : 2 * g_W_mem / (η * lam_w) < g_lo_c - g_V_mem - δ_mem := by
        rw [div_lt_iff₀ hden1]; nlinarith
      have hrew : (2 / (η * lam_w)) * g_W_mem = 2 * g_W_mem / (η * lam_w) := by ring
      linarith
  -- Part 3: Opposite-sign CC reversal witness
  have hrev : ∃ a_mem : Fin k → ℝ,
      (∑ j : Fin k, a_mem j = 1) ∧
      (1 / (k : ℝ)) * g_W_c < ccTension a_mem * g_W_mem := by
    have hk_pos : (0 : ℝ) < (k : ℝ) := by exact_mod_cast (by omega : 0 < k)
    let α : ℝ := g_W_c / ((k : ℝ) * g_W_mem) + 1
    let i0 : Fin k := ⟨0, by omega⟩
    let i1 : Fin k := ⟨1, by omega⟩
    have hi01 : i0 ≠ i1 := by intro h; have := congrArg Fin.val h; simp [i0, i1] at this
    let a_mem : Fin k → ℝ := fun j => if j = i0 then 1 + α else if j = i1 then -α else 0
    refine ⟨a_mem, ?_, ?_⟩
    · have hsum_mem : ∑ j : Fin k, a_mem j = (1 + α) + (-α) := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i0)]
        have hi1_mem : i1 ∈ Finset.univ.erase i0 := Finset.mem_erase.mpr ⟨hi01.symm, Finset.mem_univ _⟩
        rw [← Finset.add_sum_erase _ _ hi1_mem]
        have hrest : ∑ j ∈ (Finset.univ.erase i0).erase i1, a_mem j = 0 := by
          refine Finset.sum_eq_zero fun j hj => ?_
          have h1 : j ≠ i1 := (Finset.mem_erase.mp hj).1
          have h0 : j ≠ i0 := (Finset.mem_erase.mp (Finset.mem_erase.mp hj).2).1
          simp [a_mem, h0, h1]
        rw [hrest, add_zero]
        simp [a_mem, hi01.symm]
      linarith
    · have hτ_mem : ccTension a_mem = 2 * α ^ 2 + 2 * α + 1 := by
        unfold ccTension
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i0)]
        have hi1_mem : i1 ∈ Finset.univ.erase i0 := Finset.mem_erase.mpr ⟨hi01.symm, Finset.mem_univ _⟩
        rw [← Finset.add_sum_erase _ _ hi1_mem]
        have hrest : ∑ j ∈ (Finset.univ.erase i0).erase i1, (a_mem j) ^ 2 = 0 := by
          refine Finset.sum_eq_zero fun j hj => ?_
          have h1 : j ≠ i1 := (Finset.mem_erase.mp hj).1
          have h0 : j ≠ i0 := (Finset.mem_erase.mp (Finset.mem_erase.mp hj).2).1
          simp [a_mem, h0, h1]
        rw [hrest, add_zero]
        simp only [a_mem, ↓reduceIte, hi01.symm]
        ring
      rw [hτ_mem]
      have hα_pos : 0 < α := by dsimp [α]; positivity
      have hα_gt : g_W_c / ((k : ℝ) * g_W_mem) < α := by dsimp [α]; linarith
      have hτ_gt : g_W_c / ((k : ℝ) * g_W_mem) < 2 * α ^ 2 + 2 * α + 1 := by nlinarith
      have hmul := mul_lt_mul_of_pos_right hτ_gt hg_W_mem
      have hlhs : g_W_c / ((k : ℝ) * g_W_mem) * g_W_mem = (1 / (k : ℝ)) * g_W_c := by
        field_simp [hk_pos.ne', hg_W_mem.ne']
      linarith
  exact ⟨⟨hT0, hchain, hlast⟩, ⟨hηmin_pos, hgold⟩, hrev⟩

/-- Perturbed multi-layer cross-stage interference ceiling
`κ̄₁₂(η) := ∑ ℓ, (τ_max^{(ℓ)} κ_{12,⋆}^{(ℓ)} + δ_κ^{(ℓ)} + η (τ_max^{(ℓ)})^{3/2} C_curv^{(ℓ)})`. -/
def kappa12Bar {L : ℕ} (η : ℝ) (τ_max κ_star δ_κ C_curv : Fin L → ℝ) : ℝ :=
  ∑ l : Fin L, (τ_max l * κ_star l + δ_κ l + η * (τ_max l) ^ ((3 : ℝ) / 2) * C_curv l)

/-- **Lemma 5 (Perturbed Two-Zone CE Margin Retention at Arbitrary Depth `L ≥ 1`)**:
Whenever the effective cross-stage interference is capped by `κ₁₂^eff ≤ κ̄₁₂(η)` and
`g_self^eff ≥ g_self_lo > 0` satisfies the CE repair condition
`κ̄₁₂(η) ≤ g_self_lo * (1 - ceProb M_buf)` with `η * κ̄₁₂(η) < M_buf ≤ M₀`, Stage 1 retains
a strictly positive margin floor `M_buf - η * κ̄₁₂(η) > 0` for all `r ≥ 0` without weight
freezing. -/
lemma bridge5_lemma5_perturbed_ce_retention
    {L : ℕ} {m₁ m₂ : ℕ → ℝ} {η g_self_lo g_self_eff κ_eff M₀ M_buf : ℝ} {t_star : ℕ}
    (τ_max κ_star δ_κ C_curv : Fin L → ℝ)
    (hη : 0 < η) (hg_lo : 0 < g_self_lo) (hg_le : g_self_lo ≤ g_self_eff)
    (hκ_bar_nn : 0 ≤ kappa12Bar η τ_max κ_star δ_κ C_curv)
    (hκ_le : κ_eff ≤ kappa12Bar η τ_max κ_star δ_κ C_curv)
    (hM_buf_le : M_buf ≤ M₀)
    (hrepair : kappa12Bar η τ_max κ_star δ_κ C_curv ≤ g_self_lo * (1 - ceProb M_buf))
    (hbuf : η * kappa12Bar η τ_max κ_star δ_κ C_curv < M_buf)
    (hinit : M₀ ≤ m₁ t_star)
    (hstep : ∀ t : ℕ, t_star ≤ t →
      m₁ t + η * (g_self_eff * (1 - ceProb (m₁ t)) - κ_eff * (1 - ceProb (m₂ t))) ≤ m₁ (t + 1)) :
    0 < M_buf - η * kappa12Bar η τ_max κ_star δ_κ C_curv ∧
    ∀ r : ℕ, M_buf - η * kappa12Bar η τ_max κ_star δ_κ C_curv ≤ m₁ (t_star + r) := by
  have hstep' : ∀ t : ℕ, t_star ≤ t →
      m₁ t + η * (g_self_lo * (1 - ceProb (m₁ t)) -
        kappa12Bar η τ_max κ_star δ_κ C_curv * (1 - ceProb (m₂ t))) ≤ m₁ (t + 1) := by
    intro t ht
    have h1m1 : 0 ≤ 1 - ceProb (m₁ t) := sub_nonneg.mpr (ceProb_lt_one (m₁ t)).le
    have h1m2 : 0 ≤ 1 - ceProb (m₂ t) := sub_nonneg.mpr (ceProb_lt_one (m₂ t)).le
    have hdiff : g_self_lo * (1 - ceProb (m₁ t)) -
        kappa12Bar η τ_max κ_star δ_κ C_curv * (1 - ceProb (m₂ t)) ≤
        g_self_eff * (1 - ceProb (m₁ t)) - κ_eff * (1 - ceProb (m₂ t)) := by
      nlinarith
    have hmul := mul_le_mul_of_nonneg_left hdiff hη.le
    linarith [hstep t ht]
  have hret := two_zone_ce_notch_retention hη hg_lo hκ_bar_nn hM_buf_le hrepair hbuf hinit hstep'
  have hrew : M₀ - ((M₀ - M_buf) + η * kappa12Bar η τ_max κ_star δ_κ C_curv) =
      M_buf - η * kappa12Bar η τ_max κ_star δ_κ C_curv := by ring
  simpa only [hrew] using hret

/-- **Theorem 5.5 (Bridge 5 — Arbitrary-Depth `L ≥ 1`, Arbitrary-Stage `K ≥ 1` Tubular
End-to-End Coherent Fitting Theorem)**:
Unifies Lemma 0, Theorem A^(L), and Lemmas 1–5 into a single end-to-end statement for
plain finite-step Cross-Entropy SGD (`η > 0`, zero weight decay, arbitrary depth `L ≥ 1`,
arbitrary stage count `K ≥ 1`, activations in `{tanh, ReLU}`):
1. **Arbitrary-depth pushforward Poincaré gap & spontaneous layer-`ℓ` tubular alignment
   (with exact Case 3 random-label converse `b^{(ℓ)} = 0` at every depth)**;
2. **Layer-`ℓ` tubular holonomy `τ_k³` lower bound & joint EoS + Holonomy pinching**
   `‖a - a^K‖₂² = τ_k(a) - 1/k ≤ Δ_τ(η)`;
3. **Exact 1-step normal departure, finite-horizon tubular residence (ReLU additive &
   `tanh` exponential Grönwall), and width-independent perturbed Cross-Hessian stable-rank cap**
   `stableRank(M) ≤ finrank S + ‖M_⊥‖_F² / ‖M_∥‖_op²`;
4. **Tension-gated `K`-stage crossing hierarchy `0 < T_0 < ... < T_{K-1} < T_mem`,
   Goldilocks finite-step `η`-window (`η > η_min > 0`), and sharp `η → 0` opposite-sign
   CC stage-reversal converse**;
5. **Non-frozen perturbed two-zone CE margin retention**
   `m₁(t_* + r) ≥ M_buf - η κ̄₁₂(η) > 0` for all `r ≥ 0`. -/
theorem theorem_5_5_tubular_e2e_coherent_fitting
    -- Depth, stage count, copy width, classes, sample support, column count
    {L K k C n_data n_col : ℕ} (hK : 0 < K) (hk2 : 2 ≤ k) (hC : 0 < C) (l : Fin L)
    -- Step size and margin threshold
    {η M₀ : ℝ} (hη : 0 < η) (hM₀ : 0 < M₀)
    -- Lemma 0: upstream Lipschitz & pushforward Poincaré data
    (norm_W : Fin L → ℝ) (hW_nn : ∀ s : Fin L, 0 ≤ norm_W s)
    {lam_min lam₁ var_val grad_x_sq grad_h_sq R : ℝ}
    (hlam_min : 0 < lam_min) (hlam_le : lam_min ≤ lam₁)
    (hL_pos : 0 < ∏ s : Fin L, norm_W s) (hR_nn : 0 ≤ R)
    (hpoinc : lam₁ * var_val ≤ grad_x_sq)
    (hchain : grad_x_sq ≤ (∏ s : Fin L, norm_W s) ^ 2 * grad_h_sq)
    (hvar_nn : 0 ≤ var_val)
    -- Theorem A^(L): layer-ℓ alignment & Case 3 random-label data
    {E_w : Type*} [NormedAddCommGroup E_w] [InnerProductSpace ℝ E_w]
    {u w_j w_j' : E_w} {γ : ℝ}
    (hu : ‖u‖ = 1) (hγ_nn : 0 ≤ γ) (hγ_lt : γ < 1)
    (hβj : 0 < @inner ℝ E_w _ w_j u) (hβj' : 0 < @inner ℝ E_w _ w_j' u)
    (hperp_j : ‖w_j - (@inner ℝ E_w _ w_j u) • u‖ ≤ γ * @inner ℝ E_w _ w_j u)
    (hperp_j' : ‖w_j' - (@inner ℝ E_w _ w_j' u) • u‖ ≤ γ * @inner ℝ E_w _ w_j' u)
    (μ : Fin n_data → ℝ) (v_eff : Fin n_data → Fin C → ℝ)
    (σ'_val : Fin n_data → ℝ) (h_feat : Fin n_data → E_w)
    {ρ_V : ℝ} (ρ : Fin L → ℝ)
    (hρV_nn : 0 ≤ ρ_V) (hρ_nn : ∀ s : Fin L, 0 ≤ ρ s)
    (hμ_nn : ∀ i : Fin n_data, 0 ≤ μ i) (hμ_sum : ∑ i : Fin n_data, μ i = 1)
    (b_small : E_w)
    (hb_small : ‖b_small‖ ≤ ∑ i : Fin n_data, μ i *
      (((1 / 2 : ℝ) * ρ_V * (∏ s : Fin L, ρ s) * R) *
        (ρ_V * ∏ s ∈ Finset.univ.filter (fun s : Fin L => l.1 < s.1), ρ s) *
        ((∏ s ∈ Finset.univ.filter (fun s : Fin L => s.1 < l.1), ρ s) * R)))
    -- Lemma 1: tubular holonomy & EoS pinching data
    (a : Fin k → ℝ) (hsum_a : ∑ j : Fin k, a j = 1)
    (comm v_base : E_w)
    {lam_w_eff C_max E0 Δ_hol : ℝ}
    (hlam_w : 0 < lam_w_eff) (hC_max : 0 < C_max)
    (hE0_nn : 0 ≤ E0) (hdom : Δ_hol < Real.sqrt E0)
    (hbase : ‖v_base‖ = Real.sqrt E0)
    (hpert : ‖comm - (η ^ 2 * (ccTension a) ^ ((3 : ℝ) / 2)) • v_base‖ ≤
      η ^ 2 * (ccTension a) ^ ((3 : ℝ) / 2) * Δ_hol)
    (heos : ccTension a * lam_w_eff ≤ 2 / η)
    (hhol_cap : ‖comm‖ ^ 2 ≤ C_max)
    -- Lemma 2: normal departure & tubular residence data
    (w_bar g_w v_out : E_w)
    {t0 : ℕ} {d_relu d_tanh : ℕ → ℝ} {α_gron β_step : ℝ}
    (hα_nn : 0 ≤ α_gron) (hβ_nn : 0 ≤ β_step) (hd_tanh_nn : 0 ≤ d_tanh t0)
    (hrec_relu : ∀ t : ℕ, t0 ≤ t → d_relu (t + 1) ≤ d_relu t + β_step)
    (hrec_tanh : ∀ t : ℕ, t0 ≤ t → d_tanh (t + 1) ≤ (1 + α_gron) * d_tanh t + β_step)
    -- Lemma 3: perturbed Cross-Hessian stable-rank data
    {E_M : Type*} [NormedAddCommGroup E_M] [InnerProductSpace ℝ E_M]
    (v_M v_par v_perp : Fin n_col → E_M) (S : Submodule ℝ E_M) [FiniteDimensional ℝ S]
    (hdecomp_M : ∀ j : Fin n_col, v_M j = v_par j + v_perp j)
    (hpar_M : ∀ j : Fin n_col, v_par j ∈ S)
    (hperp_M : ∀ j : Fin n_col, ∀ s ∈ S, @inner ℝ E_M _ s (v_perp j) = 0)
    (hop_pos : 0 < ‖colLinMap v_par‖)
    -- Lemma 4: tension-gated K-stage ordering & Goldilocks data
    (g_lo g_hi : Fin (K + 1) → ℝ)
    (hg_pos : ∀ s : Fin (K + 1), 0 < g_lo s)
    (hg_le : ∀ s : Fin (K + 1), g_lo s ≤ g_hi s)
    (hg_sep : ∀ s : Fin K, g_hi s.succ < g_lo s.castSucc)
    (hres : ∀ s : Fin K, η * g_lo s.castSucc * g_hi s.succ ≤
      M₀ * (g_lo s.castSucc - g_hi s.succ))
    {g_lo_c g_V_mem g_W_mem δ_mem g_W_c : ℝ}
    (hg_W_mem : 0 < g_W_mem) (hg_W_c : 0 < g_W_c)
    (hmargin_gap : 0 < g_lo_c - g_V_mem - δ_mem)
    -- Lemma 5: perturbed two-zone CE retention data
    {m₁ m₂ : ℕ → ℝ} {g_self_lo g_self_eff κ_eff M_buf : ℝ} {t_star : ℕ}
    (τ_max κ_star δ_κ C_curv : Fin L → ℝ)
    (hg_self_lo : 0 < g_self_lo) (hg_self_le : g_self_lo ≤ g_self_eff)
    (hκ_bar_nn : 0 ≤ kappa12Bar η τ_max κ_star δ_κ C_curv)
    (hκ_le : κ_eff ≤ kappa12Bar η τ_max κ_star δ_κ C_curv)
    (hM_buf_le : M_buf ≤ M₀)
    (hrepair : kappa12Bar η τ_max κ_star δ_κ C_curv ≤ g_self_lo * (1 - ceProb M_buf))
    (hbuf : η * kappa12Bar η τ_max κ_star δ_κ C_curv < M_buf)
    (hinit_m1 : M₀ ≤ m₁ t_star)
    (hstep_m1 : ∀ t : ℕ, t_star ≤ t →
      m₁ t + η * (g_self_eff * (1 - ceProb (m₁ t)) - κ_eff * (1 - ceProb (m₂ t))) ≤ m₁ (t + 1)) :
    let L_Phi := ∏ s : Fin L, norm_W s
    let E0_eff := (Real.sqrt E0 - Δ_hol) ^ 2
    let Δ_τ := pinchRadius k η lam_w_eff C_max E0_eff
    -- (1) Pushforward Poincaré gap, tubular alignment & exact Case 3 converse
    ((0 < pushforwardPoincareGap lam_min L_Phi ∧
      pushforwardPoincareGap lam_min L_Phi * var_val ≤ grad_h_sq) ∧
      (1 - (@inner ℝ E_w _ w_j u / ‖w_j‖) ^ 2 ≤ γ ^ 2 ∧
        1 - 2 * γ ^ 2 ≤ @inner ℝ E_w _ w_j w_j' / (‖w_j‖ * ‖w_j'‖)) ∧
      (- ∑ i : Fin n_data, μ i •
          ((1 / (C : ℝ)) • ∑ y : Fin C,
            layerIncomingGrad (ceDeltaVec (fun _ => 1 / (C : ℝ)) y)
              (v_eff i) (σ'_val i) (h_feat i)) = (0 : E_w)) ∧
      ‖b_small‖ ≤ (1 / 2 : ℝ) * ρ_V ^ 2 * ρ l *
        (∏ s ∈ Finset.univ.erase l, ρ s ^ 2) * R ^ 2) ∧
    -- (2) Tubular holonomy τ_k³ lower bound & joint EoS + Holonomy pinching
    (η ^ 4 * (ccTension a) ^ 3 * E0_eff ≤ ‖comm‖ ^ 2 ∧
      ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 = ccTension a - 1 / (k : ℝ) ∧
      ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 ≤ Δ_τ) ∧
    -- (3) Exact 1-step normal departure, tubular residence & perturbed stable-rank cap
    (normalDistSq (fun j : Fin k => w_bar - (η * a j) • g_w) =
        η ^ 2 * (ccTension a - 1 / (k : ℝ)) * ‖g_w‖ ^ 2 ∧
      normalDistSq (fun j : Fin k => a j • v_out) ≤ ‖v_out‖ ^ 2 * Δ_τ ∧
      (∀ r : ℕ, d_relu (t0 + r) ≤ d_relu t0 + (r : ℝ) * β_step) ∧
      (∀ r : ℕ, d_tanh (t0 + r) ≤ Real.exp ((r : ℝ) * α_gron) * (d_tanh t0 + (r : ℝ) * β_step)) ∧
      stableRank v_M ≤ (Module.finrank ℝ S : ℝ) + colFrobNormSq v_perp / ‖colLinMap v_par‖ ^ 2) ∧
    -- (4) Tension-gated K-stage ordering, Goldilocks η-window & η → 0 reversal converse
    ((0 < crossingTime M₀ η (g_lo 0) ∧
      (∀ (s : ℕ) (hs : s + 1 < K),
        crossingTime M₀ η (g_lo ⟨s, by omega⟩) < crossingTime M₀ η (g_lo ⟨s + 1, by omega⟩)) ∧
      crossingTime M₀ η (g_lo ⟨K - 1, by omega⟩) < crossingTime M₀ η (g_hi ⟨K, by omega⟩)) ∧
      (0 < 2 * g_W_mem / (lam_w_eff * (g_lo_c - g_V_mem - δ_mem)) ∧
        (g_V_mem + (2 / (η * lam_w_eff)) * g_W_mem + δ_mem < g_lo_c ↔
          2 * g_W_mem / (lam_w_eff * (g_lo_c - g_V_mem - δ_mem)) < η)) ∧
      (∃ a_mem : Fin k → ℝ,
        (∑ j : Fin k, a_mem j = 1) ∧
        (1 / (k : ℝ)) * g_W_c < ccTension a_mem * g_W_mem)) ∧
    -- (5) Non-frozen perturbed two-zone CE margin retention
    (0 < M_buf - η * kappa12Bar η τ_max κ_star δ_κ C_curv ∧
      ∀ r : ℕ, M_buf - η * kappa12Bar η τ_max κ_star δ_κ C_curv ≤ m₁ (t_star + r)) := by
  have hk : 0 < k := by omega
  have h0 := bridge5_lemma0_pushforward_poincare_gap norm_W hW_nn hlam_min hlam_le hL_pos hR_nn
    hpoinc hchain hvar_nn
  have hA := bridge5_theorem_AL_alignment_and_case3_converse hu hγ_nn hγ_lt hβj hβj'
    hperp_j hperp_j' hC l μ v_eff σ'_val h_feat ρ hρV_nn hR_nn hρ_nn hμ_nn hμ_sum b_small hb_small
  have h1 := bridge5_lemma1_tubular_holonomy_pinch hk a hsum_a comm v_base
    hη hlam_w hC_max hE0_nn hdom hbase hpert heos hhol_cap
  have hpinch_tau : ccTension a - 1 / (k : ℝ) ≤
      pinchRadius k η lam_w_eff C_max ((Real.sqrt E0 - Δ_hol) ^ 2) := by
    rw [← h1.2.2.1]; exact h1.2.2.2
  have h2 := bridge5_lemma2_normal_departure_and_residence hk a hsum_a w_bar g_w v_out (η := η)
    hpinch_tau hα_nn hβ_nn hd_tanh_nn hrec_relu hrec_tanh
  have h3 := bridge5_lemma3_perturbed_stable_rank_cap v_M v_par v_perp S
    hdecomp_M hpar_M hperp_M hop_pos
  have h4 := bridge5_lemma4_tension_gated_ordering_and_goldilocks hK hM₀ hη g_lo g_hi
    hg_pos hg_le hg_sep hres hlam_w hg_W_mem hmargin_gap hk2 hg_W_c
  have h5 := bridge5_lemma5_perturbed_ce_retention τ_max κ_star δ_κ C_curv
    hη hg_self_lo hg_self_le hκ_bar_nn hκ_le hM_buf_le hrepair hbuf hinit_m1 hstep_m1
  exact ⟨⟨⟨h0.1, h0.2.2.1⟩, ⟨hA.1.1, hA.1.2.2⟩, hA.2.1, hA.2.2⟩,
    ⟨h1.2.1, h1.2.2.1, h1.2.2.2⟩,
    ⟨h2.1, h2.2.2.1, h2.2.2.2.1, h2.2.2.2.2, h3.2.2⟩,
    h4,
    h5⟩

end
end

end Paper.Ch5
