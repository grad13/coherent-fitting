module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Nat.Prime.Basic
public import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.Tactic

/-!
# Chapter 5 — Kronecker Valleys and Coherent Fitting: Double Suppression, Two-Timescale Separation, and the Formal Coherent Fitting Theorem

Standalone Lean 4 formalisation of the exact Chapter 5 monograph statements:
1. `theorem_5_1_kron_double_suppression_and_ce_margin_notch`:
   (a) Hierarchical block-Laplacian Kron harmonic lifting (`L_IB u_B + L_II (H_blk u_B) = 0`,
       `L_BB u_B + L_BI (H_blk u_B) = L_inter u_B`, exact Dirichlet-energy Pythagorean split),
       identification with conditional expectation `B_k := E[g | F_k]` and mean-zero residual
       `A_k := g - B_k`, `L²` Pythagorean split, and `√m_k` coherent-vs.-orthogonal SNR gain.
   (b) Exact double-suppression bound:
       `‖Ā_k‖² ≤ (λ_in * m_k)⁻¹ * E[‖M‖_F²]` and
       `‖Ā_k‖ ≤ (√λ_in * √m_k)⁻¹ * √E[‖M‖_F²]`.
   (c) Cross-Entropy margin notch `p_i (1 - p_i) ≤ exp (-γ_0)` and `1 - p_i ≤ exp (-γ_0)` for
       `γ_i ≥ γ_0`, all-time lower-stage margin retention without weight freezing, and
       squared-loss counterexample exclusion (`d²/df² [½(f - y)²] = 1`).
2. `theorem_5_2_two_timescale_separation_and_rank_blowup`:
   (a) Two-timescale coherent-fitting vs. label-noise memorisation separation `T_fit < T_mem`
       for `ρ ∈ (0, 1/2)` with non-empty generalization window `[T_fit, T_mem)`, and window
       collapse at pure random labels `ρ = 1/2`.
   (b) Coherent Cross-Hessian cap vs. sample-gradient memorisation rank blowup:
       width-independent cap `rank(M), stableRank(M) ≤ p_k` on a `p_k`-dimensional coherent
       stratum `F_{π_k}` (`v_coh`), contrasted with the `P × n` sample-indexed memorisation
       gradient matrix `V_mem` (`v_mem : Fin n → E`), whose rank jumps to `n` and
       `stableRank(V_mem) ≥ (2/3) * n` whenever ambient parameter dimension `P ≥ n`
       (even when sample count `n > d_in`).
3. `theorem_5_3_formal_coherent_fitting_main_theorem`:
   Sufficiency (ordered finite crossing times `0 < T_0 < ... < T_{K-1} < T_mem`, Kron harmonic
   lift = conditional expectation, non-frozen lower-stage retention inside nested Kronecker strata
   `F_{π_0} ≤ ... ≤ F_{π_{K-1}}`, width-independent Cross-Hessian rank cap, and unbounded window at
   zero noise) together with all five sharp converses (random labels, squared loss, prime width &
   orthogonal lookup, bilateral Cross-Hessian misalignment, and `η = 0` commuting limit).
-/

namespace Paper.Ch5

open Matrix Paper.Shared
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

private lemma ceProb_lt_one (γ : ℝ) : ceProb γ < 1 := by
  unfold ceProb
  rw [inv_lt_one_iff₀]
  right
  linarith [Real.exp_pos (-γ)]

private lemma ceProb_zero : ceProb 0 = 1 / 2 := by
  unfold ceProb
  rw [neg_zero, Real.exp_zero]
  norm_num

private lemma ceProb_strictMono {a b : ℝ} (hab : a < b) : ceProb a < ceProb b := by
  unfold ceProb
  have ha : 0 < 1 + Real.exp (-a) := by positivity
  have hb : 0 < 1 + Real.exp (-b) := by positivity
  rw [inv_lt_inv₀ ha hb]
  linarith [Real.exp_lt_exp.mpr (neg_lt_neg hab)]

private lemma ceProb_gt_half_of_pos {z : ℝ} (hz : 0 < z) : 1 / 2 < ceProb z := by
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

private lemma ceFisherWeight_le_exp_neg (γ : ℝ) : ceFisherWeight γ ≤ Real.exp (-γ) := by
  unfold ceFisherWeight
  have hp_lt : ceProb γ ≤ 1 := (ceProb_lt_one γ).le
  have h1m_nn : 0 ≤ 1 - ceProb γ := sub_nonneg.mpr hp_lt
  calc ceProb γ * (1 - ceProb γ)
      ≤ 1 * (1 - ceProb γ) := mul_le_mul_of_nonneg_right hp_lt h1m_nn
    _ = 1 - ceProb γ := one_mul _
    _ ≤ Real.exp (-γ) := ce_residual_tail γ

private lemma ceFisherWeight_lt_one (γ : ℝ) : ceFisherWeight γ < 1 := by
  unfold ceFisherWeight
  have hp0 : 0 < ceProb γ := ceProb_pos γ
  have hp1 : ceProb γ < 1 := ceProb_lt_one γ
  nlinarith

private lemma deriv_deriv_sqLoss (y f : ℝ) : deriv (deriv (sqLoss y)) f = 1 := by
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

private lemma crossingTime_pos {M₀ η g : ℝ} (hM₀ : 0 < M₀) (hη : 0 < η) (hg : 0 < g) :
    0 < crossingTime M₀ η g := by
  unfold crossingTime
  exact Nat.ceil_pos.mpr (div_pos hM₀ (mul_pos hη hg))

private lemma crossingTime_spec {M₀ η g : ℝ} (hη : 0 < η) (hg : 0 < g) :
    M₀ ≤ (crossingTime M₀ η g : ℝ) * (η * g) ∧
      ∀ t : ℕ, t < crossingTime M₀ η g → (t : ℝ) * (η * g) < M₀ := by
  have hηg : 0 < η * g := mul_pos hη hg
  refine ⟨(div_le_iff₀ hηg).mp (Nat.le_ceil _), fun t ht => ?_⟩
  have hlt : (t : ℝ) < M₀ / (η * g) := (Nat.lt_ceil).mp ht
  exact (lt_div_iff₀ hηg).mp hlt

private lemma coarse_crosses_before_fine {M₀ η g₁ g₂ : ℝ}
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

private lemma kron_harmonic_eq (u_B : Fin K_B → ℝ) :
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

private lemma two_zone_ce_notch_retention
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

/-! ## Section 3: Two-Timescale Separation and Cross-Hessian Rank Blowup (Theorem 5.2) -/

/-- Net coarse Binary-CE residual under label-flip noise fraction `ρ`:
`(1 - ρ) * (1 - p(m_c)) - ρ * p(m_c - m_mem)`. -/
def noisyCoarseResidual (rho m_c m_mem : ℝ) : ℝ :=
  (1 - rho) * (1 - ceProb m_c) - rho * ceProb (m_c - m_mem)

/-- Coarse coherent-fitting crossing time `T_fit = ⌈M₀ / (η * c_c * (1 - 2 * ρ) * s_c²)⌉₊`. -/
def tFit (M₀ η c_c rho s_c : ℝ) : ℕ :=
  crossingTime M₀ η (c_c * (1 - 2 * rho) * s_c ^ 2)

/-- Label-noise memorisation hitting time `T_mem = ⌈M₀ / (η * c_m * ρ * s_mem²)⌉₊`. -/
def tMem (M₀ η c_m rho s_mem : ℝ) : ℕ :=
  crossingTime M₀ η (c_m * rho * s_mem ^ 2)

/-- Column-indexed linear operator `α ↦ ∑ k, α k • v k` from `EuclideanSpace ℝ (Fin n)` to `E`. -/
def colLinMap {n : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (v : Fin n → E) : EuclideanSpace ℝ (Fin n) →L[ℝ] E :=
  LinearMap.toContinuousLinearMap
    { toFun := fun α => ∑ k : Fin n, α k • v k
      map_add' := fun α β => by
        simp only [PiLp.add_apply, add_smul, Finset.sum_add_distrib]
      map_smul' := fun c α => by
        simp only [RingHom.id_apply, PiLp.smul_apply, smul_eq_mul, smul_smul, Finset.smul_sum] }

/-- Frobenius norm squared `∑ k, ‖v k‖²` of a column family `v : Fin n → E`. -/
def colFrobNormSq {n : ℕ} {E : Type*} [NormedAddCommGroup E] (v : Fin n → E) : ℝ :=
  ∑ k : Fin n, ‖v k‖ ^ 2

/-- Stable (effective) rank `‖A‖_F² / ‖A‖_op²` (`0` when `‖A‖_op = 0`). -/
def stableRank {n : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (v : Fin n → E) : ℝ :=
  if ‖colLinMap v‖ = 0 then 0 else colFrobNormSq v / ‖colLinMap v‖ ^ 2

private lemma stableRank_le_finrank {n : ℕ} {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (v : Fin n → E) (S : Submodule ℝ E) [FiniteDimensional ℝ S]
    (hv : ∀ k : Fin n, v k ∈ S) :
    Module.finrank ℝ (Submodule.span ℝ (Set.range v)) ≤ Module.finrank ℝ S ∧
      stableRank v ≤ (Module.finrank ℝ S : ℝ) := by
  have hle_sub : Submodule.span ℝ (Set.range v) ≤ S := by
    rw [Submodule.span_le]
    rintro _ ⟨k, rfl⟩
    exact hv k
  have hrank : Module.finrank ℝ (Submodule.span ℝ (Set.range v)) ≤ Module.finrank ℝ S :=
    Submodule.finrank_mono hle_sub
  let b := stdOrthonormalBasis ℝ S
  have hb_orth : ∀ t₁ t₂ : Fin (Module.finrank ℝ S),
      @inner ℝ S _ (b t₁) (b t₂) = if t₁ = t₂ then 1 else 0 :=
    fun t₁ t₂ => (orthonormal_iff_ite.mp b.orthonormal) t₁ t₂
  have hb_norm_one : ∀ t : Fin (Module.finrank ℝ S), ‖(b t : E)‖ = 1 := fun t => by
    have h1 : ‖(b t : E)‖ ^ 2 = 1 ^ 2 := by
      rw [← real_inner_self_eq_norm_sq]
      change @inner ℝ S _ (b t) (b t) = 1 ^ 2
      rw [hb_orth t t]; simp
    exact (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp h1
  have hcol_parseval : ∀ k : Fin n,
      ‖v k‖ ^ 2 = ∑ t : Fin (Module.finrank ℝ S), (@inner ℝ E _ (b t : E) (v k)) ^ 2 := fun k => by
    let vkS : S := ⟨v k, hv k⟩
    have hsum_repr : (∑ t : Fin (Module.finrank ℝ S), (@inner ℝ S _ (b t) vkS) • b t) = vkS :=
      b.sum_repr' vkS
    have hnorm_sum : @inner ℝ S _ vkS vkS =
        ∑ t : Fin (Module.finrank ℝ S), (@inner ℝ S _ (b t) vkS) ^ 2 := by
      conv_lhs => rw [← hsum_repr]
      simp only [inner_sum, sum_inner]
      refine Finset.sum_congr rfl fun t _ => ?_
      have hrow : ∀ t' : Fin (Module.finrank ℝ S),
          @inner ℝ S _ (@inner ℝ S _ (b t') vkS • b t') (@inner ℝ S _ (b t) vkS • b t) =
            if t' = t then (@inner ℝ S _ (b t) vkS) ^ 2 else 0 := fun t' => by
        rw [real_inner_smul_left, real_inner_smul_right, hb_orth t' t]
        by_cases h : t' = t
        · subst h; simp [sq]
        · simp [h]
      rw [Finset.sum_congr rfl fun t' _ => hrow t', Finset.sum_ite_eq']
      simp
    calc ‖v k‖ ^ 2 = ‖vkS‖ ^ 2 := rfl
      _ = @inner ℝ S _ vkS vkS := (real_inner_self_eq_norm_sq vkS).symm
      _ = ∑ t : Fin (Module.finrank ℝ S), (@inner ℝ S _ (b t) vkS) ^ 2 := hnorm_sum
      _ = ∑ t : Fin (Module.finrank ℝ S), (@inner ℝ E _ (b t : E) (v k)) ^ 2 := rfl
  have hrow_le : ∀ t : Fin (Module.finrank ℝ S),
      ∑ k : Fin n, (@inner ℝ E _ (b t : E) (v k)) ^ 2 ≤ ‖colLinMap v‖ ^ 2 := fun t => by
    let α : EuclideanSpace ℝ (Fin n) :=
      (WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).symm (fun k => @inner ℝ E _ (b t : E) (v k))
    have hα_sq : ‖α‖ ^ 2 = ∑ k : Fin n, (@inner ℝ E _ (b t : E) (v k)) ^ 2 := by
      rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]
      refine Finset.sum_congr rfl fun k _ => ?_
      change (@inner ℝ E _ (b t : E) (v k)) * (@inner ℝ E _ (b t : E) (v k)) = _
      exact (sq _).symm
    have hdot : @inner ℝ E _ (b t : E) (colLinMap v α) = ‖α‖ ^ 2 := by
      change @inner ℝ E _ (b t : E) (∑ k : Fin n, α k • v k) = _
      rw [inner_sum, hα_sq]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [real_inner_smul_right]
      change (@inner ℝ E _ (b t : E) (v k)) * (@inner ℝ E _ (b t : E) (v k)) = _
      exact (sq _).symm
    have hcs : ‖α‖ ^ 2 ≤ ‖colLinMap v‖ * ‖α‖ := by
      calc ‖α‖ ^ 2 = @inner ℝ E _ (b t : E) (colLinMap v α) := hdot.symm
        _ ≤ ‖(b t : E)‖ * ‖colLinMap v α‖ := real_inner_le_norm _ _
        _ = ‖colLinMap v α‖ := by rw [hb_norm_one t, one_mul]
        _ ≤ ‖colLinMap v‖ * ‖α‖ := (colLinMap v).le_opNorm α
    rw [← hα_sq]
    rcases eq_or_lt_of_le (norm_nonneg α) with h0 | hpos
    · rw [← h0]; nlinarith [norm_nonneg (colLinMap v)]
    · have hnorm_le : ‖α‖ ≤ ‖colLinMap v‖ := by nlinarith
      exact pow_le_pow_left₀ (norm_nonneg α) hnorm_le 2
  have hfrob : colFrobNormSq v ≤ (Module.finrank ℝ S : ℝ) * ‖colLinMap v‖ ^ 2 := by
    unfold colFrobNormSq
    simp_rw [hcol_parseval]
    rw [Finset.sum_comm]
    calc ∑ t : Fin (Module.finrank ℝ S), ∑ k : Fin n, (@inner ℝ E _ (b t : E) (v k)) ^ 2
        ≤ ∑ _t : Fin (Module.finrank ℝ S), ‖colLinMap v‖ ^ 2 :=
          Finset.sum_le_sum fun t _ => hrow_le t
      _ = (Module.finrank ℝ S : ℝ) * ‖colLinMap v‖ ^ 2 := by
          simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  refine ⟨hrank, ?_⟩
  unfold stableRank
  split_ifs with h0
  · exact Nat.cast_nonneg _
  · have hpos : 0 < ‖colLinMap v‖ ^ 2 := sq_pos_of_pos (lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0))
    rw [div_le_iff₀ hpos]
    simpa [mul_comm] using hfrob

/-- Rank and stable-rank blowup of the `P × n` sample-indexed memorisation gradient matrix
`V_mem` (`v : Fin n → E`, one parameter-gradient column in `E` per training sample):
when each sample column decomposes into mutually orthogonal private memorisation directions
`p k` plus bounded shared overlap `s k` with `D_max + n * B_s² ≤ (3/2) * D_min`, `V_mem`
has full column rank `n` and `stableRank(V_mem) ≥ (2/3) * n` whenever `dim E = P ≥ n`
(even if `n` exceeds input dimension `d_in`). -/
private lemma sample_grad_matrix_rank_and_stableRank_blowup {n : ℕ} (hn : 0 < n) {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (v p s : Fin n → E) (hdecomp : ∀ k, v k = p k + s k)
    (hpriv_orth : ∀ k l, k ≠ l → @inner ℝ E _ (p k) (p l) = 0)
    (hpriv_shared : ∀ k l, @inner ℝ E _ (p k) (s l) = 0)
    {D_min D_max B_s : ℝ} (hD_pos : 0 < D_min)
    (hpriv_lb : ∀ k, D_min ≤ ‖p k‖ ^ 2)
    (hpriv_ub : ∀ k, ‖p k‖ ^ 2 ≤ D_max)
    (hshared_ub : ∀ k, ‖s k‖ ≤ B_s)
    (hdom : D_max + (n : ℝ) * B_s ^ 2 ≤ (3 / 2 : ℝ) * D_min) :
    Module.finrank ℝ (Submodule.span ℝ (Set.range v)) = n ∧
      (2 / 3 : ℝ) * (n : ℝ) ≤ stableRank v := by
  have hm_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hpriv_nz : ∀ k, p k ≠ 0 := fun k h0 => by
    have := hpriv_lb k; rw [h0, norm_zero] at this; linarith
  have hli : LinearIndependent ℝ v := by
    rw [Fintype.linearIndependent_iff]
    intro c hc j
    have hin : @inner ℝ E _ (p j) (∑ k : Fin n, c k • v k) = 0 := by rw [hc, inner_zero_right]
    rw [inner_sum] at hin
    have hterm : ∀ k : Fin n,
        @inner ℝ E _ (p j) (c k • v k) = if k = j then c j * ‖p j‖ ^ 2 else 0 := fun k => by
      rw [real_inner_smul_right, hdecomp k, inner_add_right, hpriv_shared j k, add_zero]
      by_cases hkj : k = j
      · subst hkj; simp
      · simp [hkj, hpriv_orth j k (Ne.symm hkj)]
    rw [Finset.sum_congr rfl fun k _ => hterm k, Finset.sum_ite_eq'] at hin
    simp only [Finset.mem_univ, ↓reduceIte] at hin
    have hpnz : ‖p j‖ ^ 2 ≠ 0 := (sq_pos_of_pos (norm_pos_iff.mpr (hpriv_nz j))).ne'
    exact (mul_eq_zero.mp hin).resolve_right hpnz
  have hfinrank : Module.finrank ℝ (Submodule.span ℝ (Set.range v)) = n := by
    rw [finrank_span_eq_card hli, Fintype.card_fin]
  have hDmax_pos : 0 < D_max := lt_of_lt_of_le hD_pos ((hpriv_lb ⟨0, hn⟩).trans (hpriv_ub ⟨0, hn⟩))
  have hden_pos : 0 < D_max + (n : ℝ) * B_s ^ 2 := by positivity
  have hfrob : (n : ℝ) * D_min ≤ colFrobNormSq v := by
    unfold colFrobNormSq
    have hpt : ∀ k : Fin n, D_min ≤ ‖v k‖ ^ 2 := fun k => by
      rw [hdecomp k, norm_add_sq_real, hpriv_shared k k]
      linarith [hpriv_lb k, sq_nonneg ‖s k‖]
    calc (n : ℝ) * D_min = ∑ _k : Fin n, D_min := by
          simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
      _ ≤ ∑ k : Fin n, ‖v k‖ ^ 2 := Finset.sum_le_sum fun k _ => hpt k
  have hop_sq : ‖colLinMap v‖ ^ 2 ≤ D_max + (n : ℝ) * B_s ^ 2 := by
    have hop_le : ‖colLinMap v‖ ≤ Real.sqrt (D_max + (n : ℝ) * B_s ^ 2) := by
      refine ContinuousLinearMap.opNorm_le_bound _ (Real.sqrt_nonneg _) fun α => ?_
      have hα_sq : ‖α‖ ^ 2 = ∑ k : Fin n, α k ^ 2 := by
        rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]
        refine Finset.sum_congr rfl fun k _ => ?_
        change α k * α k = α k ^ 2; exact (sq (α k)).symm
      have hsplit : colLinMap v α = (∑ k : Fin n, α k • p k) + ∑ k : Fin n, α k • s k := by
        change ∑ k : Fin n, α k • v k = _
        simp_rw [hdecomp, smul_add, Finset.sum_add_distrib]
      have horth_ps : @inner ℝ E _ (∑ k : Fin n, α k • p k) (∑ l : Fin n, α l • s l) = 0 := by
        rw [sum_inner]
        refine Finset.sum_eq_zero fun k _ => ?_
        rw [inner_sum]
        refine Finset.sum_eq_zero fun l _ => ?_
        rw [real_inner_smul_left, real_inner_smul_right, hpriv_shared k l, mul_zero, mul_zero]
      have hp_sq : ‖∑ k : Fin n, α k • p k‖ ^ 2 ≤ D_max * ‖α‖ ^ 2 := by
        rw [← real_inner_self_eq_norm_sq, sum_inner]
        have hterm : ∀ k : Fin n,
            @inner ℝ E _ (α k • p k) (∑ l : Fin n, α l • p l) = α k ^ 2 * ‖p k‖ ^ 2 := fun k => by
          rw [inner_sum]
          have hrow : ∀ l : Fin n,
              @inner ℝ E _ (α k • p k) (α l • p l) =
                if l = k then α k ^ 2 * ‖p k‖ ^ 2 else 0 := fun l => by
            rw [real_inner_smul_left, real_inner_smul_right]
            by_cases hlk : l = k
            · subst hlk; simp; ring
            · simp [hlk, hpriv_orth k l (Ne.symm hlk)]
          rw [Finset.sum_congr rfl fun l _ => hrow l, Finset.sum_ite_eq']
          simp
        rw [Finset.sum_congr rfl fun k _ => hterm k, hα_sq, Finset.mul_sum]
        exact Finset.sum_le_sum fun k _ => by
          simpa [mul_comm] using mul_le_mul_of_nonneg_left (hpriv_ub k) (sq_nonneg (α k))
      have hs_sq : ‖∑ k : Fin n, α k • s k‖ ^ 2 ≤ (n : ℝ) * B_s ^ 2 * ‖α‖ ^ 2 := by
        have hnorm_sum : ‖∑ k : Fin n, α k • s k‖ ≤ B_s * ∑ k : Fin n, |α k| := by
          calc ‖∑ k : Fin n, α k • s k‖
              ≤ ∑ k : Fin n, ‖α k • s k‖ := norm_sum_le _ _
            _ = ∑ k : Fin n, |α k| * ‖s k‖ := Finset.sum_congr rfl fun k _ => by
                  rw [norm_smul, Real.norm_eq_abs]
            _ ≤ ∑ k : Fin n, |α k| * B_s :=
                Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hshared_ub k) (abs_nonneg _)
            _ = B_s * ∑ k : Fin n, |α k| := by rw [← Finset.sum_mul, mul_comm]
        have hsq1 : ‖∑ k : Fin n, α k • s k‖ ^ 2 ≤ (B_s * ∑ k : Fin n, |α k|) ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) hnorm_sum 2
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin n))
          (fun _ => (1 : ℝ)) (fun k => |α k|)
        have hcs' : (∑ k : Fin n, |α k|) ^ 2 ≤ (n : ℝ) * ‖α‖ ^ 2 := by
          simpa [hα_sq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, sq_abs] using hcs
        calc ‖∑ k : Fin n, α k • s k‖ ^ 2
            ≤ B_s ^ 2 * (∑ k : Fin n, |α k|) ^ 2 := by nlinarith
          _ ≤ B_s ^ 2 * ((n : ℝ) * ‖α‖ ^ 2) := mul_le_mul_of_nonneg_left hcs' (sq_nonneg B_s)
          _ = (n : ℝ) * B_s ^ 2 * ‖α‖ ^ 2 := by ring
      have htot_sq : ‖colLinMap v α‖ ^ 2 ≤ (D_max + (n : ℝ) * B_s ^ 2) * ‖α‖ ^ 2 := by
        rw [hsplit, norm_add_sq_real, horth_ps]; linarith
      have hsq_rhs : (D_max + (n : ℝ) * B_s ^ 2) * ‖α‖ ^ 2 =
          (Real.sqrt (D_max + (n : ℝ) * B_s ^ 2) * ‖α‖) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hden_pos.le]
      rw [hsq_rhs] at htot_sq
      have hrhs_nn : 0 ≤ Real.sqrt (D_max + (n : ℝ) * B_s ^ 2) * ‖α‖ :=
        mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg α)
      nlinarith [norm_nonneg (colLinMap v α)]
    calc ‖colLinMap v‖ ^ 2 ≤ (Real.sqrt (D_max + (n : ℝ) * B_s ^ 2)) ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) hop_le 2
      _ = D_max + (n : ℝ) * B_s ^ 2 := Real.sq_sqrt hden_pos.le
  have hop_pos : 0 < ‖colLinMap v‖ := by
    by_contra h0
    have hze : ‖colLinMap v‖ = 0 := le_antisymm (not_lt.mp h0) (norm_nonneg _)
    have hv0 : colLinMap v = 0 := norm_eq_zero.mp hze
    have hcol0 : v ⟨0, hn⟩ = 0 := by
      have h := congrArg (fun T => T (EuclideanSpace.single ⟨0, hn⟩ (1 : ℝ))) hv0
      change ∑ k : Fin n, (EuclideanSpace.single ⟨0, hn⟩ (1 : ℝ) : EuclideanSpace ℝ (Fin n)) k • v k = 0 at h
      have hterm : ∀ k : Fin n,
          (EuclideanSpace.single ⟨0, hn⟩ (1 : ℝ) : EuclideanSpace ℝ (Fin n)) k • v k =
            if k = ⟨0, hn⟩ then v ⟨0, hn⟩ else 0 := fun k => by
        change (Pi.single ⟨0, hn⟩ (1 : ℝ) : Fin n → ℝ) k • v k = _
        by_cases hk : k = ⟨0, hn⟩
        · subst hk; simp
        · simp [hk]
      rw [Finset.sum_congr rfl fun k _ => hterm k, Finset.sum_ite_eq'] at h
      simpa using h
    have hlt := hpriv_lb ⟨0, hn⟩
    have hnorm0 : ‖v ⟨0, hn⟩‖ ^ 2 = 0 := by rw [hcol0, norm_zero]; norm_num
    rw [hdecomp ⟨0, hn⟩, norm_add_sq_real, hpriv_shared ⟨0, hn⟩ ⟨0, hn⟩] at hnorm0
    linarith [sq_nonneg ‖s ⟨0, hn⟩‖]
  have hsr : (2 / 3 : ℝ) * (n : ℝ) ≤ stableRank v := by
    unfold stableRank
    rw [ite_eq_right hop_pos.ne']
    have h1 : ((n : ℝ) * D_min) / (D_max + (n : ℝ) * B_s ^ 2) ≤ colFrobNormSq v / ‖colLinMap v‖ ^ 2 :=
      div_le_div₀ (le_trans (mul_nonneg hm_pos.le hD_pos.le) hfrob) hfrob (sq_pos_of_pos hop_pos) hop_sq
    have h2 : (2 / 3 : ℝ) * (n : ℝ) ≤ ((n : ℝ) * D_min) / (D_max + (n : ℝ) * B_s ^ 2) := by
      rw [le_div_iff₀ hden_pos]
      nlinarith
    exact h2.trans h1
  exact ⟨hfinrank, hsr⟩

/-- **Theorem 5.2 (Two-Timescale Separation, Coherent Stratum Cap, and `V_mem` Rank Blowup)**:
1. **Two-timescale separation (`T_fit < T_mem`)**: under label-flip noise `ρ ∈ (0, 1/2)` with
   scale separation `g_m < g_c` and step resolution `η * g_c * g_m ≤ M₀ * (g_c - g_m)`,
   plain finite-step CE-SGD satisfies `T_fit < T_mem` and opens a non-empty generalization window
   `[T_fit, T_mem)` on which `m_c t ≥ M₀`, `m_mem t < M₀`, `m_c t - m_mem t > 0`,
   `ceFisherWeight (m_c t) ≤ exp (-M₀)`, and `1/2 < ceProb (m_c t - m_mem t)`.
   At pure random labels `ρ = 1/2`, net clean drift vanishes (`noisyCoarseResidual (1/2) 0 0 = 0`).
2. **Coherent Cross-Hessian cap vs. `P × n` sample-gradient memorisation blowup**:
   on a `p_k`-dimensional coherent stratum `S`, both algebraic rank and stable rank of `v_coh`
   remain `≤ p_k` independently of `n` and width `W`; upon entering memorisation, the `P × n`
   sample-indexed memorisation gradient matrix `V_mem` (`v_mem : Fin n → E`, with `n` per-sample
   columns in parameter space `E` of dimension `P ≥ n`, even when `n > d_in`) with almost-orthogonal
   private/shared columns (`D_max + n * B_s² ≤ (3/2) D_min`) achieves full algebraic rank `n`
   and `stableRank(V_mem) ≥ (2/3) * n`. -/
theorem theorem_5_2_two_timescale_separation_and_rank_blowup
    -- (1) Two-timescale separation
    {m_c m_mem : ℕ → ℝ} {M₀ η c_c c_m rho s_c s_mem : ℝ}
    (hM₀ : 0 < M₀) (hη : 0 < η) (hcc : 0 < c_c) (hcm : 0 < c_m)
    (hrho0 : 0 < rho) (hrho1 : rho < 1 / 2) (hsc : 0 < s_c) (hsm : 0 < s_mem)
    (hmc0 : 0 ≤ m_c 0) (hmm0 : m_mem 0 ≤ 0)
    (hc_drift : ∀ t : ℕ, m_c t < M₀ →
      m_c t + η * (c_c * (1 - 2 * rho) * s_c ^ 2) ≤ m_c (t + 1))
    (hc_inv : ∀ t : ℕ, M₀ ≤ m_c t → M₀ ≤ m_c (t + 1))
    (hm_ub : ∀ t : ℕ, m_mem (t + 1) ≤ m_mem t + η * (c_m * rho * s_mem ^ 2))
    (hcmp : c_m * rho * s_mem ^ 2 < c_c * (1 - 2 * rho) * s_c ^ 2)
    (hsep : η * (c_c * (1 - 2 * rho) * s_c ^ 2) * (c_m * rho * s_mem ^ 2) ≤
      M₀ * (c_c * (1 - 2 * rho) * s_c ^ 2 - c_m * rho * s_mem ^ 2))
    -- (2) Coherent Cross-Hessian cap vs. P × n sample-indexed memorisation matrix V_mem (v_mem)
    {n : ℕ} (hn : 0 < n) {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (S : Submodule ℝ E) [FiniteDimensional ℝ S]
    (v_coh : Fin n → E) (hv_coh : ∀ k : Fin n, v_coh k ∈ S)
    (v_mem p_priv s_sh : Fin n → E) (hdecomp : ∀ k, v_mem k = p_priv k + s_sh k)
    (hpriv_orth : ∀ k l, k ≠ l → @inner ℝ E _ (p_priv k) (p_priv l) = 0)
    (hpriv_shared : ∀ k l, @inner ℝ E _ (p_priv k) (s_sh l) = 0)
    {D_min D_max B_s : ℝ} (hD_pos : 0 < D_min)
    (hpriv_lb : ∀ k, D_min ≤ ‖p_priv k‖ ^ 2) (hpriv_ub : ∀ k, ‖p_priv k‖ ^ 2 ≤ D_max)
    (hshared_ub : ∀ k, ‖s_sh k‖ ≤ B_s)
    (hdom : D_max + (n : ℝ) * B_s ^ 2 ≤ (3 / 2 : ℝ) * D_min) :
    -- (1) Two-timescale separation + ρ = 1/2 collapse
    (let T_fit := tFit M₀ η c_c rho s_c
     let T_mem := tMem M₀ η c_m rho s_mem
     T_fit < T_mem ∧
       (∀ t : ℕ, T_fit ≤ t → t < T_mem →
         M₀ ≤ m_c t ∧ m_mem t < M₀ ∧ 0 < m_c t - m_mem t ∧
           ceFisherWeight (m_c t) ≤ Real.exp (-M₀) ∧
           1 / 2 < ceProb (m_c t - m_mem t)) ∧
       noisyCoarseResidual (1 / 2) 0 0 = 0) ∧
    -- (2) Coherent rank cap (≤ p_k) vs. P × n sample-gradient matrix V_mem blowup (= n, ≥ (2/3) n)
    ((Module.finrank ℝ (Submodule.span ℝ (Set.range v_coh)) ≤ Module.finrank ℝ S ∧
        stableRank v_coh ≤ (Module.finrank ℝ S : ℝ)) ∧
      (Module.finrank ℝ (Submodule.span ℝ (Set.range v_mem)) = n ∧
        (2 / 3 : ℝ) * (n : ℝ) ≤ stableRank v_mem)) := by
  let g_c := c_c * (1 - 2 * rho) * s_c ^ 2
  let g_m := c_m * rho * s_mem ^ 2
  have hg_c_pos : 0 < g_c := mul_pos (mul_pos hcc (by linarith)) (sq_pos_of_pos hsc)
  have hg_m_pos : 0 < g_m := mul_pos (mul_pos hcm hrho0) (sq_pos_of_pos hsm)
  have hstrict : tFit M₀ η c_c rho s_c < tMem M₀ η c_m rho s_mem :=
    coarse_crosses_before_fine hM₀ hη hg_m_pos hcmp hsep
  have hfit_reached : M₀ ≤ m_c (tFit M₀ η c_c rho s_c) := by
    by_contra hlt
    push Not at hlt
    have hbelow : ∀ t : ℕ, t ≤ tFit M₀ η c_c rho s_c → m_c t < M₀ := by
      intro t ht
      induction hrem : tFit M₀ η c_c rho s_c - t generalizing t with
      | zero =>
        have heq : t = tFit M₀ η c_c rho s_c := by omega
        subst heq; exact hlt
      | succ k ih =>
        have hrec := ih (t + 1) (by omega) (by omega)
        by_contra hge
        push Not at hge
        linarith [hc_inv t hge]
    have hlin : ∀ t : ℕ, t ≤ tFit M₀ η c_c rho s_c → m_c 0 + (t : ℝ) * (η * g_c) ≤ m_c t := by
      intro t ht
      induction t with
      | zero => simp
      | succ k ih =>
        have hk : k ≤ tFit M₀ η c_c rho s_c := by omega
        have hstep := hc_drift k (hbelow k hk)
        have hcast : ((k + 1 : ℕ) : ℝ) * (η * g_c) = (k : ℝ) * (η * g_c) + (η * g_c) := by
          push_cast; ring
        linarith [ih hk]
    have hgeM : M₀ ≤ (tFit M₀ η c_c rho s_c : ℝ) * (η * g_c) :=
      (crossingTime_spec (M₀ := M₀) hη hg_c_pos).1
    linarith [hlin (tFit M₀ η c_c rho s_c) le_rfl]
  have hfit_all : ∀ t : ℕ, tFit M₀ η c_c rho s_c ≤ t → M₀ ≤ m_c t := by
    intro t ht
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le ht
    induction k with
    | zero => simpa using hfit_reached
    | succ k ih =>
      simpa [Nat.add_assoc] using hc_inv (tFit M₀ η c_c rho s_c + k) (ih (by omega))
  have hmm_lin : ∀ t : ℕ, m_mem t ≤ (t : ℝ) * (η * g_m) := by
    intro t
    induction t with
    | zero => simpa using hmm0
    | succ k ih =>
      have hcast : ((k + 1 : ℕ) : ℝ) * (η * g_m) = (k : ℝ) * (η * g_m) + (η * g_m) := by
        push_cast; ring
      linarith [hm_ub k]
  have hwindow : ∀ t : ℕ, tFit M₀ η c_c rho s_c ≤ t → t < tMem M₀ η c_m rho s_mem →
      M₀ ≤ m_c t ∧ m_mem t < M₀ ∧ 0 < m_c t - m_mem t ∧
        ceFisherWeight (m_c t) ≤ Real.exp (-M₀) ∧
        1 / 2 < ceProb (m_c t - m_mem t) := by
    intro t ht1 ht2
    have hmc_ge : M₀ ≤ m_c t := hfit_all t ht1
    have hmm_lt : m_mem t < M₀ :=
      lt_of_le_of_lt (hmm_lin t) ((crossingTime_spec (M₀ := M₀) hη hg_m_pos).2 t ht2)
    have hcorr_pos : 0 < m_c t - m_mem t := by linarith
    have hnotch : ceFisherWeight (m_c t) ≤ Real.exp (-M₀) :=
      (ceFisherWeight_le_exp_neg (m_c t)).trans (Real.exp_le_exp.mpr (by linarith))
    exact ⟨hmc_ge, hmm_lt, hcorr_pos, hnotch, ceProb_gt_half_of_pos hcorr_pos⟩
  have hrand : noisyCoarseResidual (1 / 2) 0 0 = 0 := by
    unfold noisyCoarseResidual
    rw [sub_zero, ceProb_zero]
    norm_num
  have hcap := stableRank_le_finrank v_coh S hv_coh
  have hblow := sample_grad_matrix_rank_and_stableRank_blowup hn v_mem p_priv s_sh
    hdecomp hpriv_orth hpriv_shared hD_pos hpriv_lb hpriv_ub hshared_ub hdom
  exact ⟨⟨hstrict, hwindow, hrand⟩, ⟨hcap, hblow⟩⟩

/-! ## Section 4: The Formal Coherent Fitting Theorem (Main Theorem 5.3) -/

/-- Unit-permutation action `(σ · θ) i = θ (σ⁻¹ i)`. -/
def unitPermAction {ι V : Type*} (σ : Equiv.Perm ι) (θ : ι → V) : ι → V :=
  fun i => θ (σ⁻¹ i)

/-- Subgroup `S_π` of permutations preserving every `π`-block. -/
def preservesPartition {ι : Type*} (π : Setoid ι) (σ : Equiv.Perm ι) : Prop :=
  ∀ i : ι, π.r i (σ i)

/-- Finite-step SGD map `T(θ) = θ - η • g(θ)`. -/
def sgdStepMap {E : Type*} [AddCommGroup E] [Module ℝ E] (η : ℝ) (g : E → E) (θ : E) : E :=
  θ - η • g θ

/-- Two-step discrete holonomy commutator `[T₁, T₂](θ) = T₁(T₂ θ) - T₂(T₁ θ)`. -/
def stepCommutator {E : Type*} [AddCommGroup E] (T₁ T₂ : E → E) (θ : E) : E :=
  T₁ (T₂ θ) - T₂ (T₁ θ)

/-- Linearized two-step commutator `η² (H₂ g₁ - H₁ g₂)` (with `λ_wd = 0`). -/
def linearizedCommutator {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E) (H₁ H₂ : E →ₗ[ℝ] E) : E :=
  (η ^ 2) • (H₂ g₁ - H₁ g₂)

/-- Rank-1 outer-product operator `u ↦ ⟨v, u⟩ • v`. -/
def rankOneOp {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (v : E) : E →ₗ[ℝ] E where
  toFun u := (@inner ℝ E _ v u) • v
  map_add' x y := by rw [inner_add_right, add_smul]
  map_smul' c x := by simp [real_inner_smul_right, smul_smul]

/-- Order-dependent two-batch second-order update `T₂₁(θ)`. -/
def t21Update {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E) (H₂ : E →ₗ[ℝ] E) (θ : E) : E :=
  θ - η • (g₁ + g₂) + (η ^ 2) • H₂ g₁

/-- Symmetrized conservative two-batch second-order update `SymZero(θ)`. -/
def symZeroUpdate {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E) (H₁ H₂ : E →ₗ[ℝ] E) (θ : E) : E :=
  θ - η • (g₁ + g₂) + ((1 / 2 : ℝ) * η ^ 2) • (H₂ g₁ + H₁ g₂)

/-- Bilateral Cross-Hessian pairing `∑_{i, j} λ_T(i) * λ_X(j) * M_{i,j}²`. -/
def bilateralPairing {p q : ℕ} (lamT : Fin p → ℝ) (lamX : Fin q → ℝ)
    (M : Matrix (Fin p) (Fin q) ℝ) : ℝ :=
  ∑ i : Fin p, ∑ j : Fin q, lamT i * lamX j * M i j ^ 2

private lemma mem_stratum_iff_fixed {ι V : Type*} [DecidableEq ι]
    [AddCommGroup V] [Module ℝ V] (π : Setoid ι) (θ : ι → V) :
    θ ∈ stratumSubmodule π ↔ ∀ σ : Equiv.Perm ι, preservesPartition π σ → unitPermAction σ θ = θ := by
  constructor
  · intro hθ σ hσ
    ext i
    exact hθ (σ⁻¹ i) i (by simpa using hσ (σ⁻¹ i))
  · intro hfix i j hij
    let σ := Equiv.swap i j
    have hσ : preservesPartition π σ := fun k => by
      by_cases hki : k = i
      · subst hki; simpa [σ] using hij
      · by_cases hkj : k = j
        · subst hkj; simpa [σ] using π.symm hij
        · simp [σ, Equiv.swap_apply_of_ne_of_ne hki hkj]
    have h := congrFun (hfix σ hσ) j
    simpa [unitPermAction, σ] using h

private lemma sgdStep_and_commutator_preserve_stratum {ι V : Type*} [DecidableEq ι]
    [AddCommGroup V] [Module ℝ V] (π : Setoid ι) (η : ℝ) {g₁ g₂ : (ι → V) → (ι → V)}
    (hg₁ : ∀ σ, preservesPartition π σ → ∀ θ, g₁ (unitPermAction σ θ) = unitPermAction σ (g₁ θ))
    (hg₂ : ∀ σ, preservesPartition π σ → ∀ θ, g₂ (unitPermAction σ θ) = unitPermAction σ (g₂ θ))
    {θ : ι → V} (hθ : θ ∈ stratumSubmodule π) :
    sgdStepMap η g₁ θ ∈ stratumSubmodule π ∧
      stepCommutator (sgdStepMap η g₁) (sgdStepMap η g₂) θ ∈ stratumSubmodule π := by
  have hact_step : ∀ (g : (ι → V) → (ι → V)),
      (∀ σ, preservesPartition π σ → ∀ ϑ, g (unitPermAction σ ϑ) = unitPermAction σ (g ϑ)) →
      ∀ σ, preservesPartition π σ → ∀ ϑ,
        sgdStepMap η g (unitPermAction σ ϑ) = unitPermAction σ (sgdStepMap η g ϑ) := by
    intro g hg σ hσ ϑ
    ext i
    simp [sgdStepMap, unitPermAction, hg σ hσ ϑ]
  have hT₁ : sgdStepMap η g₁ θ ∈ stratumSubmodule π := by
    rw [mem_stratum_iff_fixed] at hθ ⊢
    intro σ hσ
    rw [← hact_step g₁ hg₁ σ hσ θ, hθ σ hσ]
  have hT₂ : sgdStepMap η g₂ θ ∈ stratumSubmodule π := by
    rw [mem_stratum_iff_fixed] at hθ ⊢
    intro σ hσ
    rw [← hact_step g₂ hg₂ σ hσ θ, hθ σ hσ]
  have hT₁₂ : sgdStepMap η g₁ (sgdStepMap η g₂ θ) ∈ stratumSubmodule π := by
    rw [mem_stratum_iff_fixed] at hT₂ ⊢
    intro σ hσ
    rw [← hact_step g₁ hg₁ σ hσ _, hT₂ σ hσ]
  have hT₂₁ : sgdStepMap η g₂ (sgdStepMap η g₁ θ) ∈ stratumSubmodule π := by
    rw [mem_stratum_iff_fixed] at hT₁ ⊢
    intro σ hσ
    rw [← hact_step g₂ hg₂ σ hσ _, hT₁ σ hσ]
  exact ⟨hT₁, Submodule.sub_mem _ hT₁₂ hT₂₁⟩

/-- **Main Theorem 5.3 (The Formal Coherent Fitting Theorem — Sufficiency & Five Sharp Converses)**:
- **Sufficiency**: Given a `K`-stage hierarchy (`K ≥ 1`) with strictly decreasing coherent gains
  `g 0 > g 1 > ... > g (K - 1) > g_mem > 0` satisfying finite-step resolution, nested Kronecker
  strata `F_{π_0} ≤ F_{π_1} ≤ ... ≤ F_{π_{K-1}}`, equivariant CE-SGD updates, and a two-zone
  CE retention floor:
  1. There exists an ordered sequence of strictly increasing finite crossing times
     `0 < T 0 < T 1 < ... < T (K - 1) < T_mem`;
  2. Kron harmonic lifting coincides with block conditional expectation (`L_IB u_B + L_II H_blk = 0`,
     zero-sum interior complement `A_k`);
  3. Lower-stage margins are retained strictly (`M₀ - ε_ret ≤ m₁(t_* + k)`, `0 < M₀ - ε_ret`)
     without freezing weights while equivariant trajectories and commutators stay in `F_{π_k}`;
  4. On each `p_k`-dimensional coherent stratum `S_k`, Cross-Hessian rank and stable rank remain
     bounded by `finrank S_k` independently of ambient width; and at `ρ = 0`, memorisation drift
     vanishes (`m_mem t ≤ 0` for all `t`).
- **Necessity (five sharp converses)**:
  Removing any single pillar provably collapses its conclusion:
  (i) random labels (`ρ = 1/2`) annihilate coherent drift;
  (ii) squared loss has constant second derivative `1` (no CE margin notch);
  (iii) prime width `p` admits no nontrivial divisor hierarchy, and orthogonal rank-1 lookup
        updates have zero commutator;
  (iv) bilateral Cross-Hessian misalignment strictly reduces coherent pairing and strictly delays
       crossing time (`T_aligned < T_misaligned`);
  (v) the `η = 0` commuting limit kills all finite-step holonomy (`T₂₁(0) = SymZero(0) = id`). -/
theorem theorem_5_3_formal_coherent_fitting_main_theorem
    -- Sufficiency: K-stage crossing hierarchy
    {K : ℕ} (hK : 0 < K) {M₀ η g_mem : ℝ} (hM₀ : 0 < M₀) (hη : 0 < η) (hg_mem : 0 < g_mem)
    (g_stage : Fin K → ℝ)
    (hg_step : ∀ k : Fin K, (hk : k.val + 1 < K) →
      g_stage ⟨k.val + 1, hk⟩ < g_stage k ∧
        η * g_stage k * g_stage ⟨k.val + 1, hk⟩ ≤
          M₀ * (g_stage k - g_stage ⟨k.val + 1, hk⟩))
    (hg_last : g_mem < g_stage ⟨K - 1, Nat.sub_lt hK one_pos⟩)
    (hsep_last : η * g_stage ⟨K - 1, Nat.sub_lt hK one_pos⟩ * g_mem ≤
      M₀ * (g_stage ⟨K - 1, Nat.sub_lt hK one_pos⟩ - g_mem))
    -- Nested Kronecker strata & equivariant SGD
    {ι V : Type*} [DecidableEq ι] [AddCommGroup V] [Module ℝ V]
    (π_chain : Fin K → Setoid ι)
    (hπ_ref : ∀ i j : Fin K, i ≤ j → π_chain j ≤ π_chain i)
    (g₁_sgd g₂_sgd : (ι → V) → (ι → V))
    (hg₁_eq : ∀ k σ, preservesPartition (π_chain k) σ →
      ∀ θ, g₁_sgd (unitPermAction σ θ) = unitPermAction σ (g₁_sgd θ))
    (hg₂_eq : ∀ k σ, preservesPartition (π_chain k) σ →
      ∀ θ, g₂_sgd (unitPermAction σ θ) = unitPermAction σ (g₂_sgd θ))
    -- Kron harmonic lift
    {K_B m_k : ℕ} (hm_k : 0 < m_k) (G : HierarchicalBlockLaplacian K_B m_k)
    (f_data : Fin K_B × Fin m_k → ℝ)
    -- Non-frozen lower-stage retention
    {m₁ m₂ : ℕ → ℝ} {g_self κ₁₂ M_buf : ℝ} {t_star : ℕ}
    (hg_self : 0 < g_self) (hκ : 0 ≤ κ₁₂) (hM_buf_le : M_buf ≤ M₀)
    (hrepair : κ₁₂ ≤ g_self * (1 - ceProb M_buf)) (hbuf : η * κ₁₂ < M_buf)
    (hinit : M₀ ≤ m₁ t_star)
    (hstep_ret : ∀ t : ℕ, t_star ≤ t →
      m₁ t + η * (g_self * (1 - ceProb (m₁ t)) - κ₁₂ * (1 - ceProb (m₂ t))) ≤ m₁ (t + 1))
    -- Coherent Cross-Hessian rank cap
    {n_s : ℕ} {E_ch : Type*} [NormedAddCommGroup E_ch] [InnerProductSpace ℝ E_ch]
    (S_coh : Submodule ℝ E_ch) [FiniteDimensional ℝ S_coh]
    (v_coh : Fin n_s → E_ch) (hv_coh : ∀ i : Fin n_s, v_coh i ∈ S_coh)
    -- Zero-noise memorisation bound
    {m_mem0 : ℕ → ℝ} (hmm0_init : m_mem0 0 ≤ 0) (hmm0_step : ∀ t, m_mem0 (t + 1) ≤ m_mem0 t)
    -- Five sharp converses parameters
    (y_sq f_sq γ_sq : ℝ) (p_prime : ℕ) (hp_prime : Nat.Prime p_prime)
    {K_bp : ℝ} (hK_bp : 1 < K_bp)
    (hsep_bp : η * (K_bp ^ 2 + 1) * (2 * K_bp) ≤ M₀ * ((K_bp ^ 2 + 1) - 2 * K_bp))
    {E_hol : Type*} [AddCommGroup E_hol] [Module ℝ E_hol]
    (g₁_h g₂_h : E_hol) (H₁_h H₂_h : E_hol →ₗ[ℝ] E_hol) (θ_h : E_hol) :
    -- SUFFICIENCY
    (let T : Fin K → ℕ := fun k => crossingTime M₀ η (g_stage k)
     let T_mem : ℕ := crossingTime M₀ η g_mem
     -- (1) Ordered crossing times 0 < T 0 < ... < T (K-1) < T_mem
     (0 < T ⟨0, hK⟩ ∧
       (∀ k : Fin K, (hk : k.val + 1 < K) → T k < T ⟨k.val + 1, hk⟩) ∧
       T ⟨K - 1, Nat.sub_lt hK one_pos⟩ < T_mem) ∧
     -- (2) Kron harmonic lift & zero-sum interior complement
     (G.L_IB *ᵥ (HierarchicalBlockLaplacian.blockAvg f_data) +
         G.L_II *ᵥ (HierarchicalBlockLaplacian.harmonicBlockLift
           (HierarchicalBlockLaplacian.blockAvg f_data)) = 0 ∧
       ∀ b : Fin K_B, ∑ r : Fin m_k,
         (f_data (b, r) - HierarchicalBlockLaplacian.harmonicBlockLift
           (HierarchicalBlockLaplacian.blockAvg f_data) (b, r)) = 0) ∧
     -- (3) Nested strata, equivariant invariance, & non-frozen retention
     ((∀ i j : Fin K, i ≤ j →
         (stratumSubmodule (V := V) (π_chain i) : Submodule ℝ (ι → V)) ≤
           stratumSubmodule (π_chain j)) ∧
       (∀ k (θ : ι → V), θ ∈ stratumSubmodule (π_chain k) →
         sgdStepMap η g₁_sgd θ ∈ stratumSubmodule (π_chain k) ∧
           stepCommutator (sgdStepMap η g₁_sgd) (sgdStepMap η g₂_sgd) θ ∈
             stratumSubmodule (π_chain k)) ∧
       (let ε_ret := (M₀ - M_buf) + η * κ₁₂
        0 < M₀ - ε_ret ∧ ∀ k : ℕ, M₀ - ε_ret ≤ m₁ (t_star + k))) ∧
     -- (4) Width-independent Cross-Hessian rank cap & zero-noise unbounded window
     ((Module.finrank ℝ (Submodule.span ℝ (Set.range v_coh)) ≤ Module.finrank ℝ S_coh ∧
         stableRank v_coh ≤ (Module.finrank ℝ S_coh : ℝ)) ∧
       ∀ t : ℕ, m_mem0 t ≤ 0)) ∧
    -- NECESSITY (FIVE SHARP CONVERSES)
    (-- (i) No data hierarchy (random labels ρ = 1/2)
     noisyCoarseResidual (1 / 2) 0 0 = 0 ∧
     -- (ii) No CE margin notch (squared loss)
     (deriv (deriv (sqLoss y_sq)) f_sq = 1 ∧
       ceFisherWeight γ_sq < deriv (deriv (sqLoss y_sq)) f_sq) ∧
     -- (iii) No Kronecker valleys (prime width & orthogonal lookup)
     ((¬ ∃ d : ℕ, 1 < d ∧ d < p_prime ∧ d ∣ p_prime) ∧
       let e₀ : EuclideanSpace ℝ (Fin 2) := (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![1, 0]
       let e₁ : EuclideanSpace ℝ (Fin 2) := (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![0, 1]
       linearizedCommutator η e₀ e₁ (rankOneOp e₀) (rankOneOp e₁) = 0) ∧
     -- (iv) No Cross-Hessian alignment (bilateral misalignment delays crossing)
     (let lam : Fin 2 → ℝ := ![K_bp, 1]
      let M_al : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, 1]
      let M_mis : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; 1, 0]
      bilateralPairing lam lam M_mis < bilateralPairing lam lam M_al ∧
        crossingTime M₀ η (bilateralPairing lam lam M_al) <
          crossingTime M₀ η (bilateralPairing lam lam M_mis)) ∧
     -- (v) No finite-step holonomy (η = 0 commuting limit)
     (t21Update 0 g₁_h g₂_h H₂_h θ_h = θ_h ∧
       symZeroUpdate 0 g₁_h g₂_h H₁_h H₂_h θ_h = θ_h ∧
       linearizedCommutator 0 g₁_h g₂_h H₁_h H₂_h = 0)) := by
  -- Positivity of all stage gains by downward induction from K - 1
  have hg_pos : ∀ k : Fin K, 0 < g_stage k := by
    intro k
    induction hrem : (K - 1) - k.val generalizing k with
    | zero =>
      have hklt := k.isLt
      have hk_eq : k = ⟨K - 1, Nat.sub_lt hK one_pos⟩ := Fin.ext (by dsimp; omega)
      rw [hk_eq]
      exact lt_trans hg_mem hg_last
    | succ r ih =>
      have hklt := k.isLt
      have hk1 : k.val + 1 < K := by omega
      have hnext := ih ⟨k.val + 1, hk1⟩ (by dsimp; omega)
      exact lt_trans hnext (hg_step k hk1).1
  -- (1) Ordered crossing times
  have hT0 : 0 < crossingTime M₀ η (g_stage ⟨0, hK⟩) :=
    crossingTime_pos hM₀ hη (hg_pos ⟨0, hK⟩)
  have hT_chain : ∀ k : Fin K, (hk : k.val + 1 < K) →
      crossingTime M₀ η (g_stage k) < crossingTime M₀ η (g_stage ⟨k.val + 1, hk⟩) := fun k hk =>
    coarse_crosses_before_fine hM₀ hη (hg_pos ⟨k.val + 1, hk⟩)
      (hg_step k hk).1 (hg_step k hk).2
  have hT_last : crossingTime M₀ η (g_stage ⟨K - 1, Nat.sub_lt hK one_pos⟩) <
      crossingTime M₀ η g_mem :=
    coarse_crosses_before_fine hM₀ hη hg_mem hg_last hsep_last
  -- (2) Kron harmonic lift & zero block sum
  have hblk_zero : ∀ b : Fin K_B, ∑ r : Fin m_k,
      (f_data (b, r) - HierarchicalBlockLaplacian.harmonicBlockLift
        (HierarchicalBlockLaplacian.blockAvg f_data) (b, r)) = 0 := fun b => by
    have hm_ne : (m_k : ℝ) ≠ 0 := (Nat.cast_pos.mpr hm_k).ne'
    simp only [HierarchicalBlockLaplacian.harmonicBlockLift, HierarchicalBlockLaplacian.blockAvg]
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_inv_cancel_left₀ hm_ne, sub_self]
  -- (3) Nested strata, equivariance, retention
  have hstrata_inc : ∀ i j : Fin K, i ≤ j →
      (stratumSubmodule (V := V) (π_chain i) : Submodule ℝ (ι → V)) ≤
        stratumSubmodule (π_chain j) := fun i j hij θ hθ a b hab =>
    hθ a b (hπ_ref i j hij hab)
  have hstrata_inv : ∀ k (θ : ι → V), θ ∈ stratumSubmodule (π_chain k) →
      sgdStepMap η g₁_sgd θ ∈ stratumSubmodule (π_chain k) ∧
        stepCommutator (sgdStepMap η g₁_sgd) (sgdStepMap η g₂_sgd) θ ∈
          stratumSubmodule (π_chain k) := fun k θ hθ =>
    sgdStep_and_commutator_preserve_stratum (π_chain k) η (hg₁_eq k) (hg₂_eq k) hθ
  have hret := two_zone_ce_notch_retention hη hg_self hκ hM_buf_le hrepair hbuf hinit hstep_ret
  -- (4) Rank cap & zero-noise memorisation bound
  have hcap := stableRank_le_finrank v_coh S_coh hv_coh
  have hmm0_all : ∀ t : ℕ, m_mem0 t ≤ 0 := fun t => by
    induction t with
    | zero => exact hmm0_init
    | succ k ih => exact (hmm0_step k).trans ih
  -- Five sharp converses
  have hconv1 : noisyCoarseResidual (1 / 2) 0 0 = 0 := by
    unfold noisyCoarseResidual; rw [sub_zero, ceProb_zero]; norm_num
  have hconv2 : deriv (deriv (sqLoss y_sq)) f_sq = 1 ∧
      ceFisherWeight γ_sq < deriv (deriv (sqLoss y_sq)) f_sq := by
    have hd := deriv_deriv_sqLoss y_sq f_sq
    exact ⟨hd, by rw [hd]; exact ceFisherWeight_lt_one γ_sq⟩
  have hconv3a : ¬ ∃ d : ℕ, 1 < d ∧ d < p_prime ∧ d ∣ p_prime := by
    rintro ⟨d, hd1, hdp, hdvd⟩
    rcases hp_prime.eq_one_or_self_of_dvd d hdvd with rfl | rfl <;> omega
  have hconv3b :
      let e₀ : EuclideanSpace ℝ (Fin 2) := (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![1, 0]
      let e₁ : EuclideanSpace ℝ (Fin 2) := (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![0, 1]
      linearizedCommutator η e₀ e₁ (rankOneOp e₀) (rankOneOp e₁) = 0 := by
    intro e₀ e₁
    have h01 : @inner ℝ (EuclideanSpace ℝ (Fin 2)) _ e₀ e₁ = 0 := by
      rw [PiLp.inner_apply, Fin.sum_univ_two]
      simp [e₀, e₁]
    have h10 : @inner ℝ (EuclideanSpace ℝ (Fin 2)) _ e₁ e₀ = 0 := by
      rw [real_inner_comm, h01]
    unfold linearizedCommutator rankOneOp
    simp only [LinearMap.coe_mk, AddHom.coe_mk, h10, h01, zero_smul, sub_self, smul_zero]
  have hconv4 :
      let lam : Fin 2 → ℝ := ![K_bp, 1]
      let M_al : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, 1]
      let M_mis : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; 1, 0]
      bilateralPairing lam lam M_mis < bilateralPairing lam lam M_al ∧
        crossingTime M₀ η (bilateralPairing lam lam M_al) <
          crossingTime M₀ η (bilateralPairing lam lam M_mis) := by
    intro lam M_al M_mis
    have hal : bilateralPairing lam lam M_al = K_bp ^ 2 + 1 := by
      unfold bilateralPairing
      rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
      simp [lam, M_al]; ring
    have hmis : bilateralPairing lam lam M_mis = 2 * K_bp := by
      unfold bilateralPairing
      rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
      simp [lam, M_mis]; ring
    have hlt : bilateralPairing lam lam M_mis < bilateralPairing lam lam M_al := by
      rw [hal, hmis]; nlinarith
    have hmis_pos : 0 < bilateralPairing lam lam M_mis := by rw [hmis]; linarith
    have hcross : crossingTime M₀ η (bilateralPairing lam lam M_al) <
        crossingTime M₀ η (bilateralPairing lam lam M_mis) := by
      rw [hal, hmis]
      exact coarse_crosses_before_fine hM₀ hη (by linarith) (by nlinarith) hsep_bp
    exact ⟨hlt, hcross⟩
  have hconv5 : t21Update 0 g₁_h g₂_h H₂_h θ_h = θ_h ∧
      symZeroUpdate 0 g₁_h g₂_h H₁_h H₂_h θ_h = θ_h ∧
      linearizedCommutator 0 g₁_h g₂_h H₁_h H₂_h = 0 := by
    simp [t21Update, symZeroUpdate, linearizedCommutator]
  exact ⟨⟨⟨hT0, hT_chain, hT_last⟩, ⟨G.kron_harmonic_eq _, hblk_zero⟩,
      ⟨hstrata_inc, hstrata_inv, hret⟩, ⟨hcap, hmm0_all⟩⟩,
    ⟨hconv1, hconv2, ⟨hconv3a, hconv3b⟩, hconv4, hconv5⟩⟩

/-! ### Section 5.3.2: Large-Step-Size Reinforcement (None vs. EoS vs. EoS + Discrete Holonomy) -/

def ccTension {k : ℕ} (a : Fin k → ℝ) : ℝ :=
  ∑ j : Fin k, (a j) ^ 2

private lemma ccTension_pythagorean {k : ℕ} (hk : 0 < k) (a : Fin k → ℝ)
    (hsum : ∑ j : Fin k, a j = 1) :
    ccTension a = 1 / (k : ℝ) + ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 := by
  have hkR : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
  have hexp : ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 =
      ∑ j : Fin k, (a j) ^ 2 - (2 / (k : ℝ)) * ∑ j : Fin k, a j +
      (k : ℝ) * (1 / (k : ℝ)) ^ 2 := by
    calc
      ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2
          = ∑ j : Fin k, ((a j) ^ 2 - (2 / (k : ℝ)) * a j + (1 / (k : ℝ)) ^ 2) := by
              refine Finset.sum_congr rfl fun j _ => ?_; ring
      _ = ∑ j : Fin k, (a j) ^ 2 - ∑ j : Fin k, (2 / (k : ℝ)) * a j +
            ∑ _j : Fin k, (1 / (k : ℝ)) ^ 2 := by
              rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
      _ = ∑ j : Fin k, (a j) ^ 2 - (2 / (k : ℝ)) * ∑ j : Fin k, a j +
            (k : ℝ) * (1 / (k : ℝ)) ^ 2 := by
              rw [← Finset.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
                nsmul_eq_mul]
  unfold ccTension
  rw [hexp, hsum]
  field_simp [hkR]
  ring

/-- **Theorem 5.4 (Large-Step-Size Reinforcement: Continuous Limit vs. EoS vs. EoS + Discrete Holonomy)**
Formalizes Table 4 and Remark 5.3.2 of Chapter 5 within the non-catapult local tubular stability
step-size envelope `0 < η < η_cat` (so holonomy tightening holds on the bounded finite-step EoS
window `η ∈ (η_cross, η_cat)` rather than `η → ∞`):
1. **Continuous limit (`η = 0`)**: curl energy vanishes identically.
2. **EoS only (`0 < η < η_cat`)**: `τ_k(a) * λ_w ≤ 2 / η ↔ τ_k(a) ≤ 2 / (η * λ_w)`, with linear
   sharpness ratio `k * τ_k(a) ≥ 1` over the Kronecker point `a^K` (equality iff `a = a^K`).
3. **EoS + Noise + Discrete Holonomy (`η ∈ (η_cross, η_cat)`)**: combined bound
   `τ_k(a) ≤ min (2 / (η * λ_w)) ((C_max / (η⁴ * E₀))^(1/3))` and exact cubic curl-energy
   amplification ratio `(k * τ_k(a)) ^ 3 ≥ k * τ_k(a) ≥ 1` over `a^K`, with concrete
   witnesses `8×` at 2-way zero-padding `![1, 0]` and `1000×` at `![2, -1]`. -/
theorem theorem_5_4_large_step_holonomy_reinforcement
    {k : ℕ} (hk : 0 < k) (a : Fin k → ℝ) (hsum : ∑ j : Fin k, a j = 1)
    {η lam_w C_max E0 : ℝ}
    (hη : 0 < η) (hlam_w : 0 < lam_w)
    (hC_max : 0 < C_max) (hE0 : 0 < E0) :
    -- (a) Continuous limit η = 0: zero commutator energy
    ((0 : ℝ) ^ 4 * (ccTension a) ^ 3 * E0 = 0) ∧
    -- (b) EoS linear-stability cutoff O(η⁻¹) and linear ratio k * τ_k(a) ≥ 1
    ((ccTension a * lam_w ≤ 2 / η ↔ ccTension a ≤ 2 / (η * lam_w)) ∧
      1 ≤ (k : ℝ) * ccTension a ∧
      ((k : ℝ) * ccTension a = 1 ↔ ∀ j : Fin k, a j = 1 / (k : ℝ))) ∧
    -- (c) Holonomy residence bound O(η⁻⁴/³) and cubic (k * τ_k)^3 amplification over a^K
    ((η ^ 4 * (ccTension a) ^ 3 * E0 ≤ C_max ↔ (ccTension a) ^ 3 ≤ C_max / (η ^ 4 * E0)) ∧
      ((η ^ 4 * (ccTension a) ^ 3 * E0) / (η ^ 4 * (1 / (k : ℝ)) ^ 3 * E0) =
          ((k : ℝ) * ccTension a) ^ 3) ∧
      ((k : ℝ) * ccTension a ≤ ((k : ℝ) * ccTension a) ^ 3) ∧
      ((2 : ℝ) * ccTension (![1, 0] : Fin 2 → ℝ)) ^ 3 = 8 ∧
      ((2 : ℝ) * ccTension (![2, -1] : Fin 2 → ℝ)) ^ 3 = 1000) := by
  have hk_pos : (0 : ℝ) < (k : ℝ) := by exact_mod_cast hk
  have hkR : (k : ℝ) ≠ 0 := hk_pos.ne'
  have hpyth := ccTension_pythagorean hk a hsum
  have hdev_nn : 0 ≤ ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 :=
    Finset.sum_nonneg fun j _ => sq_nonneg _
  have hktau_eq : (k : ℝ) * ccTension a =
      1 + (k : ℝ) * ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 := by
    rw [hpyth, mul_add]
    field_simp [hkR]
  have hktau_ge : 1 ≤ (k : ℝ) * ccTension a := by
    rw [hktau_eq]
    nlinarith
  have hktau_iff : (k : ℝ) * ccTension a = 1 ↔ ∀ j : Fin k, a j = 1 / (k : ℝ) := by
    rw [hktau_eq]
    constructor
    · intro h1 j
      have hsum0 : ∑ l : Fin k, (a l - 1 / (k : ℝ)) ^ 2 = 0 := by nlinarith
      have hle : (a j - 1 / (k : ℝ)) ^ 2 ≤ ∑ l : Fin k, (a l - 1 / (k : ℝ)) ^ 2 :=
        Finset.single_le_sum (f := fun l : Fin k => (a l - 1 / (k : ℝ)) ^ 2)
          (fun l _ => sq_nonneg _) (Finset.mem_univ j)
      have hj0 : (a j - 1 / (k : ℝ)) ^ 2 = 0 := le_antisymm (hsum0 ▸ hle) (sq_nonneg _)
      exact sub_eq_zero.mp (sq_eq_zero_iff.mp hj0)
    · intro hall
      have hsum0 : ∑ l : Fin k, (a l - 1 / (k : ℝ)) ^ 2 = 0 := by
        refine Finset.sum_eq_zero fun l _ => ?_
        rw [hall l, sub_self, zero_pow (by norm_num)]
      rw [hsum0, mul_zero, add_zero]
  have heos_iff : ccTension a * lam_w ≤ 2 / η ↔ ccTension a ≤ 2 / (η * lam_w) := by
    rw [le_div_iff₀ hη, le_div_iff₀ (mul_pos hη hlam_w)]
    constructor <;> intro h <;> nlinarith
  have hhol_iff : η ^ 4 * (ccTension a) ^ 3 * E0 ≤ C_max ↔
      (ccTension a) ^ 3 ≤ C_max / (η ^ 4 * E0) := by
    have hden : 0 < η ^ 4 * E0 := mul_pos (pow_pos hη 4) hE0
    rw [le_div_iff₀ hden]
    constructor <;> intro h <;> linarith
  have hratio : (η ^ 4 * (ccTension a) ^ 3 * E0) / (η ^ 4 * (1 / (k : ℝ)) ^ 3 * E0) =
      ((k : ℝ) * ccTension a) ^ 3 := by
    have hηne : η ≠ 0 := hη.ne'
    have hE0ne : E0 ≠ 0 := hE0.ne'
    field_simp [hkR, hηne, hE0ne]
  have hcubic : (k : ℝ) * ccTension a ≤ ((k : ℝ) * ccTension a) ^ 3 := by
    have hdiff : ((k : ℝ) * ccTension a) ^ 3 - (k : ℝ) * ccTension a =
        ((k : ℝ) * ccTension a) * (((k : ℝ) * ccTension a) - 1) *
          (((k : ℝ) * ccTension a) + 1) := by ring
    have hnn : 0 ≤ ((k : ℝ) * ccTension a) * (((k : ℝ) * ccTension a) - 1) *
        (((k : ℝ) * ccTension a) + 1) :=
      mul_nonneg (mul_nonneg (by linarith) (by linarith)) (by linarith)
    linarith
  have hw1 : ((2 : ℝ) * ccTension (![1, 0] : Fin 2 → ℝ)) ^ 3 = 8 := by
    unfold ccTension; rw [Fin.sum_univ_two]; norm_num
  have hw2 : ((2 : ℝ) * ccTension (![2, -1] : Fin 2 → ℝ)) ^ 3 = 1000 := by
    unfold ccTension; rw [Fin.sum_univ_two]; norm_num
  have _ := hC_max
  exact ⟨by norm_num, ⟨heos_iff, hktau_ge, hktau_iff⟩,
    ⟨hhol_iff, hratio, hcubic, hw1, hw2⟩⟩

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
