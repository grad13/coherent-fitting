module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Nat.Prime.Basic
public import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.Tactic

/-!
# Chapter 5 (Core.1) — CE Margin Notch, Kron Harmonic Lifting, and Double Suppression

Sections 1–2 of Chapter 5: elementary CE margin notch, crossing times, squared-loss
exclusion, `HierarchicalBlockLaplacian`, two-zone CE notch retention, and Theorem 5.1.
-/

namespace Paper.Ch5

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Elementary CE Margin Notch, Crossing Times, and Squared-Loss Exclusion -/

/-- Binary Cross-Entropy predicted probability `p(γ) = (1 + e^{-γ})⁻¹`. -/
def ceProb (γ : ℝ) : ℝ :=
  (1 + Real.exp (-γ))⁻¹

/-- Cross-Entropy second-derivative (Fisher) weight `p(γ)(1 - p(γ))`. -/
def ceFisherWeight (γ : ℝ) : ℝ :=
  ceProb γ * (1 - ceProb γ)

/-- Squared-loss surrogate `½ (f - y)²`. -/
def sqLoss (y f : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (f - y) ^ 2

private lemma ceProb_pos (γ : ℝ) : 0 < ceProb γ :=
  inv_pos.mpr (by positivity)

lemma ceProb_lt_one (γ : ℝ) : ceProb γ < 1 := by
  unfold ceProb
  rw [inv_lt_one_iff₀]
  right
  linarith [Real.exp_pos (-γ)]

lemma ceProb_zero : ceProb 0 = 1 / 2 := by
  unfold ceProb
  rw [neg_zero, Real.exp_zero]
  norm_num

private lemma ceProb_strictMono {a b : ℝ} (hab : a < b) : ceProb a < ceProb b := by
  unfold ceProb
  have ha : 0 < 1 + Real.exp (-a) := by positivity
  have hb : 0 < 1 + Real.exp (-b) := by positivity
  rw [inv_lt_inv₀ ha hb]
  linarith [Real.exp_lt_exp.mpr (neg_lt_neg hab)]

lemma ceProb_gt_half_of_pos {z : ℝ} (hz : 0 < z) : 1 / 2 < ceProb z := by
  rw [← ceProb_zero]
  exact ceProb_strictMono hz

private lemma ce_residual_tail (γ : ℝ) : 1 - ceProb γ ≤ Real.exp (-γ) := by
  unfold ceProb
  have hden : 0 < 1 + Real.exp (-γ) := by positivity
  have hrew : 1 - (1 + Real.exp (-γ))⁻¹ = Real.exp (-γ) / (1 + Real.exp (-γ)) := by
    field_simp [hden.ne']
    ring
  rw [hrew]
  exact div_le_self (Real.exp_pos (-γ)).le (by linarith [Real.exp_pos (-γ)])

lemma ceFisherWeight_le_exp_neg (γ : ℝ) : ceFisherWeight γ ≤ Real.exp (-γ) := by
  unfold ceFisherWeight
  have hp_lt : ceProb γ ≤ 1 := (ceProb_lt_one γ).le
  have h1m_nn : 0 ≤ 1 - ceProb γ := sub_nonneg.mpr hp_lt
  calc ceProb γ * (1 - ceProb γ)
      ≤ 1 * (1 - ceProb γ) := mul_le_mul_of_nonneg_right hp_lt h1m_nn
    _ = 1 - ceProb γ := one_mul _
    _ ≤ Real.exp (-γ) := ce_residual_tail γ

lemma ceFisherWeight_lt_one (γ : ℝ) : ceFisherWeight γ < 1 := by
  unfold ceFisherWeight
  have hp0 : 0 < ceProb γ := ceProb_pos γ
  have hp1 : ceProb γ < 1 := ceProb_lt_one γ
  nlinarith

lemma deriv_deriv_sqLoss (y f : ℝ) : deriv (deriv (sqLoss y)) f = 1 := by
  have hd1 : ∀ x : ℝ, HasDerivAt (sqLoss y) (x - y) x := fun x => by
    unfold sqLoss
    have hsub : HasDerivAt (fun t : ℝ => t - y) 1 x := (hasDerivAt_id x).sub_const y
    have hpow := hsub.pow 2
    have hmul := hpow.const_mul (1 / 2 : ℝ)
    convert hmul using 1
    ring
  have hfn : deriv (sqLoss y) = fun x : ℝ => x - y := funext fun x => (hd1 x).deriv
  rw [hfn]
  exact ((hasDerivAt_id f).sub_const y).deriv

lemma crossingTime_pos {M₀ η g : ℝ} (hM₀ : 0 < M₀) (hη : 0 < η) (hg : 0 < g) :
    0 < crossingTime M₀ η g := by
  unfold crossingTime
  exact Nat.ceil_pos.mpr (div_pos hM₀ (mul_pos hη hg))

lemma crossingTime_spec {M₀ η g : ℝ} (hη : 0 < η) (hg : 0 < g) :
    M₀ ≤ (crossingTime M₀ η g : ℝ) * (η * g) ∧
      ∀ t : ℕ, t < crossingTime M₀ η g → (t : ℝ) * (η * g) < M₀ := by
  have hηg : 0 < η * g := mul_pos hη hg
  refine ⟨(div_le_iff₀ hηg).mp (Nat.le_ceil _), fun t ht => ?_⟩
  have hlt : (t : ℝ) < M₀ / (η * g) := (Nat.lt_ceil).mp ht
  exact (lt_div_iff₀ hηg).mp hlt

lemma coarse_crosses_before_fine {M₀ η g₁ g₂ : ℝ}
    (hM₀ : 0 < M₀) (hη : 0 < η) (hg₂ : 0 < g₂) (hcmp : g₂ < g₁)
    (hsep : η * g₁ * g₂ ≤ M₀ * (g₁ - g₂)) :
    crossingTime M₀ η g₁ < crossingTime M₀ η g₂ := by
  have hg₁ : 0 < g₁ := lt_trans hg₂ hcmp
  have hηg₁ : 0 < η * g₁ := mul_pos hη hg₁
  have hηg₂ : 0 < η * g₂ := mul_pos hη hg₂
  have hprod : 0 < η * g₁ * g₂ := mul_pos hηg₁ hg₂
  have hdiff : 1 ≤ M₀ / (η * g₂) - M₀ / (η * g₁) := by
    have hrew : M₀ / (η * g₂) - M₀ / (η * g₁) = M₀ * (g₁ - g₂) / (η * g₁ * g₂) := by
      field_simp [hη.ne', hg₁.ne', hg₂.ne']
    rw [hrew, one_le_div hprod]
    exact hsep
  have hceil_lt : (crossingTime M₀ η g₁ : ℝ) < M₀ / (η * g₁) + 1 :=
    Nat.ceil_lt_add_one (div_nonneg hM₀.le hηg₁.le)
  have hle_ceil : M₀ / (η * g₂) ≤ (crossingTime M₀ η g₂ : ℝ) := Nat.le_ceil _
  exact Nat.cast_lt (α := ℝ).mp (by linarith)

/-! ## Section 2: Kron Harmonic Lifting, Double Suppression, and Non-Frozen Retention (Theorem 5.1) -/

/-- Symmetric hierarchical block Laplacian on boundary `B = Fin K_B` and interior
`I = Fin K_B × Fin m` (`c b > 0` boundary-to-interior conductance, symmetric PSD intra-block
Laplacian `L_intra b` with zero row sums, and symmetric inter-block Laplacian `L_inter`). -/
structure HierarchicalBlockLaplacian (K_B m : ℕ) where
  c : Fin K_B → ℝ
  hc_pos : ∀ b : Fin K_B, 0 < c b
  L_inter : Matrix (Fin K_B) (Fin K_B) ℝ
  hL_inter_sym : L_interᵀ = L_inter
  L_intra : Fin K_B → Matrix (Fin m) (Fin m) ℝ
  hL_intra_sym : ∀ b : Fin K_B, (L_intra b)ᵀ = L_intra b
  hL_intra_rowSum : ∀ (b : Fin K_B) (r : Fin m), (∑ s : Fin m, L_intra b r s) = 0
  hL_intra_psd : ∀ (b : Fin K_B) (v : Fin m → ℝ), 0 ≤ v ⬝ᵥ (L_intra b *ᵥ v)

namespace HierarchicalBlockLaplacian

variable {K_B m : ℕ} (G : HierarchicalBlockLaplacian K_B m)

/-- Boundary-to-interior coupling matrix `L_IB`. -/
def L_IB : Matrix (Fin K_B × Fin m) (Fin K_B) ℝ :=
  fun p b' => if p.1 = b' then -G.c p.1 else 0

/-- Interior-to-boundary coupling matrix `L_BI := L_IBᵀ`. -/
def L_BI : Matrix (Fin K_B) (Fin K_B × Fin m) ℝ :=
  G.L_IBᵀ

/-- Interior block-diagonal matrix `L_II`: `c b * I_m + L_intra b` on each block `b`. -/
def L_II : Matrix (Fin K_B × Fin m) (Fin K_B × Fin m) ℝ :=
  fun p q => if p.1 = q.1 then (if p.2 = q.2 then G.c p.1 else 0) + G.L_intra p.1 p.2 q.2 else 0

/-- Boundary block matrix `L_BB := L_inter + diag(m * c)`. -/
def L_BB : Matrix (Fin K_B) (Fin K_B) ℝ :=
  fun b b' => G.L_inter b b' + if b = b' then (m : ℝ) * G.c b else 0

/-- Block-constant Kron harmonic lift `H_blk(u_B)(b, r) := u_B b`. -/
def harmonicBlockLift (u_B : Fin K_B → ℝ) : Fin K_B × Fin m → ℝ :=
  fun p => u_B p.1

/-- Uniform block average `f̄(b) := m⁻¹ * ∑ r, f (b, r)`. -/
def blockAvg (f : Fin K_B × Fin m → ℝ) : Fin K_B → ℝ :=
  fun b => (m : ℝ)⁻¹ * ∑ r : Fin m, f (b, r)

/-- Total Dirichlet energy `uᵀ L u` of `(u_B, u_I)` on `B ⊔ I`. -/
def blockLaplacianEnergy (u_B : Fin K_B → ℝ) (u_I : Fin K_B × Fin m → ℝ) : ℝ :=
  u_B ⬝ᵥ (G.L_BB *ᵥ u_B + G.L_BI *ᵥ u_I) + u_I ⬝ᵥ (G.L_IB *ᵥ u_B + G.L_II *ᵥ u_I)

private lemma L_II_sym : G.L_IIᵀ = G.L_II := by
  ext ⟨b, r⟩ ⟨b', s⟩
  simp only [transpose_apply, L_II]
  by_cases hb : b = b'
  · subst hb
    have htr := congrFun (congrFun (G.hL_intra_sym b) s) r
    simp only [transpose_apply] at htr
    by_cases hr : r = s
    · subst hr; simp
    · have hrs : s ≠ r := Ne.symm hr
      simp [hr, hrs, htr]
  · have hb' : b' ≠ b := Ne.symm hb
    simp [hb, hb']

private lemma dotProduct_transpose_mulVec {α β : Type*} [Fintype α] [Fintype β]
    (M : Matrix α β ℝ) (u : α → ℝ) (v : β → ℝ) :
    u ⬝ᵥ (M *ᵥ v) = (Mᵀ *ᵥ u) ⬝ᵥ v := by
  simp only [dotProduct, mulVec, transpose_apply, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring

lemma kron_harmonic_eq (u_B : Fin K_B → ℝ) :
    G.L_IB *ᵥ u_B + G.L_II *ᵥ (harmonicBlockLift u_B) = 0 := by
  ext ⟨b, r⟩
  simp only [Pi.add_apply, Pi.zero_apply, mulVec, dotProduct]
  have hIB : (∑ b' : Fin K_B, G.L_IB (b, r) b' * u_B b') = -G.c b * u_B b := by
    have hpt : ∀ b' : Fin K_B, G.L_IB (b, r) b' * u_B b' =
        if b' = b then -G.c b * u_B b else 0 := fun b' => by
      simp only [L_IB]
      by_cases h : b = b'
      · subst h; simp
      · have h' : b' ≠ b := Ne.symm h; simp [h, h']
    simp only [hpt, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  have hII : (∑ q : Fin K_B × Fin m, G.L_II (b, r) q * harmonicBlockLift u_B q) =
      G.c b * u_B b := by
    rw [Fintype.sum_prod_type]
    have houter : ∀ b' : Fin K_B,
        (∑ s : Fin m, G.L_II (b, r) (b', s) * harmonicBlockLift u_B (b', s)) =
          if b' = b then G.c b * u_B b else 0 := fun b' => by
      by_cases h : b' = b
      · subst h
        simp only [↓reduceIte, L_II, harmonicBlockLift]
        have hsplit :
            (∑ s : Fin m, ((if r = s then G.c b' else 0) + G.L_intra b' r s) * u_B b') =
              (∑ s : Fin m, if s = r then G.c b' * u_B b' else 0) +
                (∑ s : Fin m, G.L_intra b' r s) * u_B b' := by
          rw [Finset.sum_mul, ← Finset.sum_add_distrib]
          refine Finset.sum_congr rfl fun s _ => ?_
          by_cases hrs : r = s
          · subst hrs; simp only [↓reduceIte]; ring
          · have hsr : s ≠ r := Ne.symm hrs; simp [hrs, hsr]
        rw [hsplit]
        simp only [Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte,
          G.hL_intra_rowSum b' r, zero_mul, add_zero]
      · have hb' : b ≠ b' := Ne.symm h
        simp only [h, ↓reduceIte, L_II, hb', zero_mul, Finset.sum_const_zero]
    simp only [houter, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  rw [hIB, hII]; ring

private lemma kron_reduce_eq_L_inter (u_B : Fin K_B → ℝ) :
    G.L_BB *ᵥ u_B + G.L_BI *ᵥ (harmonicBlockLift u_B) = G.L_inter *ᵥ u_B := by
  ext b
  simp only [Pi.add_apply, mulVec, dotProduct]
  have hBB : (∑ b' : Fin K_B, G.L_BB b b' * u_B b') =
      (∑ b' : Fin K_B, G.L_inter b b' * u_B b') + (m : ℝ) * G.c b * u_B b := by
    have hpt : ∀ b' : Fin K_B, G.L_BB b b' * u_B b' =
        G.L_inter b b' * u_B b' + (if b' = b then (m : ℝ) * G.c b * u_B b else 0) := fun b' => by
      simp only [L_BB]
      by_cases h : b = b'
      · subst h; simp [add_mul, mul_assoc]
      · have h' : b' ≠ b := Ne.symm h; simp [h, h']
    simp only [hpt, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  have hBI : (∑ p : Fin K_B × Fin m, G.L_BI b p * harmonicBlockLift u_B p) =
      -((m : ℝ) * G.c b * u_B b) := by
    rw [Fintype.sum_prod_type]
    have houter : ∀ b' : Fin K_B,
        (∑ r : Fin m, G.L_BI b (b', r) * harmonicBlockLift u_B (b', r)) =
          if b' = b then -((m : ℝ) * G.c b * u_B b) else 0 := fun b' => by
      by_cases h : b' = b
      · subst h
        simp only [↓reduceIte, L_BI, transpose_apply, L_IB, harmonicBlockLift,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
      · simp [h, L_BI, transpose_apply, L_IB]
    simp only [houter, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  rw [hBB, hBI]; ring

private lemma blockLaplacianEnergy_pythagorean_split
    (u_B : Fin K_B → ℝ) (u_I : Fin K_B × Fin m → ℝ) :
    let δ := u_I - harmonicBlockLift u_B
    G.blockLaplacianEnergy u_B u_I =
      u_B ⬝ᵥ (G.L_inter *ᵥ u_B) + δ ⬝ᵥ (G.L_II *ᵥ δ) := by
  intro δ
  have huI : u_I = harmonicBlockLift u_B + δ := by ext p; simp [δ]
  have hrow1 : G.L_BB *ᵥ u_B + G.L_BI *ᵥ u_I = G.L_inter *ᵥ u_B + G.L_BI *ᵥ δ := by
    rw [huI, Matrix.mulVec_add]
    have hred := G.kron_reduce_eq_L_inter u_B
    ext b
    have h1 := congrFun hred b
    simp only [Pi.add_apply] at h1 ⊢
    linarith
  have hrow2 : G.L_IB *ᵥ u_B + G.L_II *ᵥ u_I = G.L_II *ᵥ δ := by
    rw [huI, Matrix.mulVec_add]
    have hharm := G.kron_harmonic_eq u_B
    ext p
    have h1 := congrFun hharm p
    simp only [Pi.add_apply, Pi.zero_apply] at h1 ⊢
    linarith
  have hcross1 : u_B ⬝ᵥ (G.L_BI *ᵥ δ) = (G.L_IB *ᵥ u_B) ⬝ᵥ δ := by
    unfold L_BI
    simpa only [transpose_transpose] using dotProduct_transpose_mulVec G.L_IBᵀ u_B δ
  have hcross2 : (harmonicBlockLift u_B) ⬝ᵥ (G.L_II *ᵥ δ) =
      (G.L_II *ᵥ harmonicBlockLift u_B) ⬝ᵥ δ := by
    have h := dotProduct_transpose_mulVec G.L_II (harmonicBlockLift u_B) δ
    rwa [G.L_II_sym] at h
  have hcross_sum : u_B ⬝ᵥ (G.L_BI *ᵥ δ) + (harmonicBlockLift u_B) ⬝ᵥ (G.L_II *ᵥ δ) = 0 := by
    rw [hcross1, hcross2, ← add_dotProduct, G.kron_harmonic_eq u_B, zero_dotProduct]
  unfold blockLaplacianEnergy
  rw [hrow1, hrow2, dotProduct_add, huI, add_dotProduct]
  linarith

end HierarchicalBlockLaplacian

abbrev blockCoherentPart {K m_k P : ℕ} := @coarseGrad K m_k P
abbrev blockIncoherentPart {K m_k P : ℕ} := @fineGrad K m_k P
abbrev matFrobNormSq {P d : ℕ} := @frobNormSq P d

lemma two_zone_ce_notch_retention
    {m₁ m₂ : ℕ → ℝ} {η g_self κ₁₂ M₀ M_buf : ℝ} {t_star : ℕ}
    (hη : 0 < η) (hg : 0 < g_self) (hκ : 0 ≤ κ₁₂)
    (hM_buf_le : M_buf ≤ M₀)
    (hrepair : κ₁₂ ≤ g_self * (1 - ceProb M_buf))
    (hbuf : η * κ₁₂ < M_buf)
    (hinit : M₀ ≤ m₁ t_star)
    (hstep : ∀ t : ℕ, t_star ≤ t →
      m₁ t + η * (g_self * (1 - ceProb (m₁ t)) - κ₁₂ * (1 - ceProb (m₂ t))) ≤ m₁ (t + 1)) :
    let ε_ret := (M₀ - M_buf) + η * κ₁₂
    0 < M₀ - ε_ret ∧ ∀ k : ℕ, M₀ - ε_ret ≤ m₁ (t_star + k) := by
  intro ε_ret
  have hfloor_eq : M₀ - ε_ret = M_buf - η * κ₁₂ := by dsimp [ε_ret]; ring
  refine ⟨by rw [hfloor_eq]; linarith, fun k => ?_⟩
  rw [hfloor_eq]
  induction k with
  | zero =>
    simp only [Nat.add_zero]
    have hηκ : 0 ≤ η * κ₁₂ := mul_nonneg hη.le hκ
    linarith
  | succ m ih =>
    have hstep_m := hstep (t_star + m) (Nat.le_add_right t_star m)
    rw [← Nat.add_assoc]
    have hm₂_res_lt : 1 - ceProb (m₂ (t_star + m)) < 1 := by linarith [ceProb_pos (m₂ (t_star + m))]
    have hm₁_res_pos : 0 < 1 - ceProb (m₁ (t_star + m)) := sub_pos.mpr (ceProb_lt_one _)
    rcases le_or_gt M_buf (m₁ (t_star + m)) with hzoneA | hzoneB
    · have hdrop : -κ₁₂ ≤ g_self * (1 - ceProb (m₁ (t_star + m))) -
          κ₁₂ * (1 - ceProb (m₂ (t_star + m))) := by
        have h1 : 0 < g_self * (1 - ceProb (m₁ (t_star + m))) := mul_pos hg hm₁_res_pos
        have h2 : κ₁₂ * (1 - ceProb (m₂ (t_star + m))) ≤ κ₁₂ :=
          mul_le_of_le_one_right hκ hm₂_res_lt.le
        linarith
      have hmul : -(η * κ₁₂) ≤ η * (g_self * (1 - ceProb (m₁ (t_star + m))) -
          κ₁₂ * (1 - ceProb (m₂ (t_star + m)))) := by
        have h := mul_le_mul_of_nonneg_left hdrop hη.le
        linarith
      linarith
    · have hsig_lt : ceProb (m₁ (t_star + m)) < ceProb M_buf := ceProb_strictMono hzoneB
      have hres_gt : 1 - ceProb M_buf < 1 - ceProb (m₁ (t_star + m)) := by linarith
      have hg_gt : κ₁₂ < g_self * (1 - ceProb (m₁ (t_star + m))) := by
        have h1 : g_self * (1 - ceProb M_buf) < g_self * (1 - ceProb (m₁ (t_star + m))) :=
          mul_lt_mul_of_pos_left hres_gt hg
        linarith
      have hκ_le : κ₁₂ * (1 - ceProb (m₂ (t_star + m))) ≤ κ₁₂ :=
        mul_le_of_le_one_right hκ hm₂_res_lt.le
      have hdrift_pos : 0 < η * (g_self * (1 - ceProb (m₁ (t_star + m))) -
          κ₁₂ * (1 - ceProb (m₂ (t_star + m)))) :=
        mul_pos hη (by linarith)
      linarith

/-- **Theorem 5.1 (Kron Harmonic Lifting, Double Suppression, and CE Margin-Notch Wavefront)**:
1. **Kron harmonic lifting & `B_k / A_k` Pythagorean split**:
   On a hierarchical block Laplacian `G`, the harmonic lift `H_blk(blockAvg f)` satisfies the
   Kron harmonic equation `L_IB u_B + L_II (H_blk u_B) = 0`, recovers `L_inter`, and splits
   Dirichlet energy orthogonally; on vector gradients `g = B_k + A_k`, `A_k` sums to `0` per block,
   `∑ ‖g‖² = ∑ ‖B_k‖² + ∑ ‖A_k‖²`, and summing `B_k` vs. orthogonal `A_k` yields a `√m_k` SNR gain.
2. **Exact double-suppression bound**:
   `‖Ā_k‖² ≤ (λ_in * m_k)⁻¹ * E[‖M‖_F²]` and
   `‖Ā_k‖ ≤ (√λ_in * √m_k)⁻¹ * √E[‖M‖_F²]`.
3. **CE margin notch, non-frozen retention, & squared-loss exclusion**:
   For `γ_i ≥ γ_0`, `p_i (1 - p_i) ≤ exp (-γ_0)` and `1 - p_i ≤ exp (-γ_0)`; under the two-zone CE
   barrier, coarse margin `m₁` stays strictly above `M₀ - ε_ret > 0` for all `t ≥ t_*` without
   freezing weights; whereas squared loss has constant second derivative `1` (no margin notch). -/
theorem theorem_5_1_kron_double_suppression_and_ce_margin_notch
    {K m_k P d : ℕ} {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (hm_k : 0 < m_k)
    (G : HierarchicalBlockLaplacian K m_k) (f : Fin K × Fin m_k → ℝ)
    (g : Fin K × Fin m_k → EuclideanSpace ℝ (Fin P))
    (b_coh : F) (a : Fin m_k → F) {σ : ℝ} (hσ : 0 < σ)
    (hbound_a : ∀ r : Fin m_k, ‖a r‖ ≤ σ)
    (horth_a : ∀ r s : Fin m_k, r ≠ s → inner ℝ (a r) (a s) = 0)
    {lam_in : ℝ} (hlam_in : 0 < lam_in)
    (g_b : Fin m_k → EuclideanSpace ℝ (Fin P))
    (M_b : Fin m_k → Matrix (Fin P) (Fin d) ℝ)
    (hpoinc_b : ∀ r : Fin P,
      lam_in * (∑ i : Fin m_k, (m_k : ℝ)⁻¹ *
          (g_b i r - expect (fun _ => (m_k : ℝ)⁻¹) (fun k => g_b k r)) ^ 2) ≤
        expect (fun _ => (m_k : ℝ)⁻¹) (fun i => ∑ j : Fin d, M_b i r j ^ 2))
    (hvar_a : (m_k : ℝ)⁻¹ * (∑ r : Fin m_k, ‖a r‖ ^ 2) ≤
      vecVar (fun _ => (m_k : ℝ)⁻¹) g_b)
    {γ_i γ_0 : ℝ} (hγ : γ_0 ≤ γ_i)
    {m₁ m₂ : ℕ → ℝ} {η g_self κ₁₂ M₀ M_buf : ℝ} {t_star : ℕ}
    (hη : 0 < η) (hg_self : 0 < g_self) (hκ : 0 ≤ κ₁₂) (hM_buf_le : M_buf ≤ M₀)
    (hrepair : κ₁₂ ≤ g_self * (1 - ceProb M_buf)) (hbuf : η * κ₁₂ < M_buf)
    (hinit : M₀ ≤ m₁ t_star)
    (hstep : ∀ t : ℕ, t_star ≤ t →
      m₁ t + η * (g_self * (1 - ceProb (m₁ t)) - κ₁₂ * (1 - ceProb (m₂ t))) ≤ m₁ (t + 1))
    (y_sq f_sq : ℝ) :
    -- (1) Kron harmonic lifting & B_k / A_k Pythagorean split + √m_k SNR gain
    (G.L_IB *ᵥ (HierarchicalBlockLaplacian.blockAvg f) +
        G.L_II *ᵥ (HierarchicalBlockLaplacian.harmonicBlockLift
          (HierarchicalBlockLaplacian.blockAvg f)) = 0 ∧
      G.blockLaplacianEnergy (HierarchicalBlockLaplacian.blockAvg f) f =
        (HierarchicalBlockLaplacian.blockAvg f) ⬝ᵥ
          (G.L_inter *ᵥ HierarchicalBlockLaplacian.blockAvg f) +
        (f - HierarchicalBlockLaplacian.harmonicBlockLift
          (HierarchicalBlockLaplacian.blockAvg f)) ⬝ᵥ
          (G.L_II *ᵥ (f - HierarchicalBlockLaplacian.harmonicBlockLift
            (HierarchicalBlockLaplacian.blockAvg f))) ∧
      (∀ b : Fin K, ∑ r : Fin m_k, blockIncoherentPart g (b, r) = 0) ∧
      (∑ p : Fin K × Fin m_k, ‖g p‖ ^ 2) =
        (∑ p : Fin K × Fin m_k, ‖blockCoherentPart g p‖ ^ 2) +
          (∑ p : Fin K × Fin m_k, ‖blockIncoherentPart g p‖ ^ 2) ∧
      Real.sqrt (m_k : ℝ) * ‖b_coh‖ * ‖∑ r : Fin m_k, a r‖ ≤ σ * ‖∑ _r : Fin m_k, b_coh‖) ∧
    -- (2) Double suppression bound (squared and RMS norm)
    (‖(m_k : ℝ)⁻¹ • ∑ r : Fin m_k, a r‖ ^ 2 ≤
        (lam_in * (m_k : ℝ))⁻¹ * expect (fun _ => (m_k : ℝ)⁻¹) (fun i => matFrobNormSq (M_b i)) ∧
      ‖(m_k : ℝ)⁻¹ • ∑ r : Fin m_k, a r‖ ≤
        (Real.sqrt lam_in * Real.sqrt (m_k : ℝ))⁻¹ *
          Real.sqrt (expect (fun _ => (m_k : ℝ)⁻¹) (fun i => matFrobNormSq (M_b i)))) ∧
    -- (3) CE margin notch, non-frozen lower-stage retention, & squared-loss exclusion
    (ceFisherWeight γ_i ≤ Real.exp (-γ_0) ∧
      1 - ceProb γ_i ≤ Real.exp (-γ_0) ∧
      (let ε_ret := (M₀ - M_buf) + η * κ₁₂
       0 < M₀ - ε_ret ∧ ∀ k : ℕ, M₀ - ε_ret ≤ m₁ (t_star + k)) ∧
      deriv (deriv (sqLoss y_sq)) f_sq = 1 ∧
      ceFisherWeight γ_i < deriv (deriv (sqLoss y_sq)) f_sq) := by
  have hm_pos : (0 : ℝ) < (m_k : ℝ) := Nat.cast_pos.mpr hm_k
  -- (1) Kron + B/A + SNR
  have hsum_A : ∀ b : Fin K, ∑ r : Fin m_k, blockIncoherentPart g (b, r) = 0 :=
    sum_fineGrad_eq_zero hm_k g
  have hpyth_BA := (coarse_fine_orthogonal hm_k g).2.2
  have hsnr : Real.sqrt (m_k : ℝ) * ‖b_coh‖ * ‖∑ r : Fin m_k, a r‖ ≤
      σ * ‖∑ _r : Fin m_k, b_coh‖ := by
    have hcoh : ‖∑ _r : Fin m_k, b_coh‖ = (m_k : ℝ) * ‖b_coh‖ := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        ← Nat.cast_smul_eq_nsmul ℝ, norm_smul, Real.norm_eq_abs, abs_of_nonneg hm_pos.le]
    have ha_sq : ‖∑ r : Fin m_k, a r‖ ^ 2 ≤ (Real.sqrt (m_k : ℝ) * σ) ^ 2 := by
      rw [norm_sum_sq_of_orthogonal a horth_a, mul_pow, Real.sq_sqrt hm_pos.le]
      calc ∑ r : Fin m_k, ‖a r‖ ^ 2
          ≤ ∑ _r : Fin m_k, σ ^ 2 :=
            Finset.sum_le_sum fun r _ => pow_le_pow_left₀ (norm_nonneg _) (hbound_a r) 2
        _ = (m_k : ℝ) * σ ^ 2 := by simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
    have ha_le : ‖∑ r : Fin m_k, a r‖ ≤ Real.sqrt (m_k : ℝ) * σ := by
      have hrhs : 0 ≤ Real.sqrt (m_k : ℝ) * σ := mul_nonneg (Real.sqrt_nonneg _) hσ.le
      nlinarith [norm_nonneg (∑ r : Fin m_k, a r)]
    have h1 := mul_le_mul_of_nonneg_left ha_le (mul_nonneg (Real.sqrt_nonneg (m_k : ℝ)) (norm_nonneg b_coh))
    calc Real.sqrt (m_k : ℝ) * ‖b_coh‖ * ‖∑ r : Fin m_k, a r‖
        ≤ Real.sqrt (m_k : ℝ) * ‖b_coh‖ * (Real.sqrt (m_k : ℝ) * σ) := h1
      _ = σ * ((Real.sqrt (m_k : ℝ) * Real.sqrt (m_k : ℝ)) * ‖b_coh‖) := by ring
      _ = σ * ((m_k : ℝ) * ‖b_coh‖) := by rw [Real.mul_self_sqrt hm_pos.le]
      _ = σ * ‖∑ _r : Fin m_k, b_coh‖ := by rw [hcoh]
  -- (2) Double suppression
  obtain ⟨_, hds_sq, hds_norm⟩ := poincare_cross_hessian_double_suppression
    (fun _ : Fin m_k => (m_k : ℝ)⁻¹) hlam_in g_b M_b hpoinc_b hm_k a horth_a hvar_a
  -- (3) CE margin notch, retention, & squared loss
  have hnotch : ceFisherWeight γ_i ≤ Real.exp (-γ_0) :=
    (ceFisherWeight_le_exp_neg γ_i).trans (Real.exp_le_exp.mpr (by linarith))
  have htail : 1 - ceProb γ_i ≤ Real.exp (-γ_0) :=
    (ce_residual_tail γ_i).trans (Real.exp_le_exp.mpr (by linarith))
  have hret := two_zone_ce_notch_retention hη hg_self hκ hM_buf_le hrepair hbuf hinit hstep
  have hsq_d := deriv_deriv_sqLoss y_sq f_sq
  exact ⟨⟨G.kron_harmonic_eq _, G.blockLaplacianEnergy_pythagorean_split _ f, hsum_A, hpyth_BA, hsnr⟩,
    ⟨hds_sq, hds_norm⟩,
    ⟨hnotch, htail, hret, hsq_d, by rw [hsq_d]; exact ceFisherWeight_lt_one γ_i⟩⟩

end
end

end Paper.Ch5
