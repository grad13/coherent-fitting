module

public import Paper.Witnesses.ThreeClassNoisyReLU.Validate.Corridor.BackpropUnpacking
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.Validate.Dynamics.CorridorProbBounds — Softmax, Phase-0 & Coherent Signal

Proves quarter-angle `Real.exp` Taylor rational bounds, corridor softmax probability bounds,
`Phase0SNR` (`a_min = 1543 / 10000`, `ξ_bar = 0`), unit-normalized dual direction
`witness2UDir`, and `witness2_hcoh_sig` (`β_s = 1269 / 1000`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Quarter-Angle Exponential & Softmax Bounds on the Box Cone -/

lemma witness2_inAllCorridors_iff (θ : VanillaParams witness2Setting.model) :
    witness2Arch.InAllCorridors θ ↔ witness2Arch.StageCorridor 0 θ :=
  ⟨fun h => h 0, fun h s => by rw [Subsingleton.elim s 0]; exact h⟩

private lemma witness2_exp_neg_ge_of {m m_hi lo : ℝ} (hm : m ≤ m_hi) (hm0 : 0 ≤ m_hi) (hm4 : m_hi ≤ 4) (_hlo : 0 < lo)
    (hbd : ((∑ k ∈ Finset.range 8, (m_hi / 4) ^ k / (k.factorial : ℝ)) +
      (m_hi / 4) ^ 8 * (((8 : ℝ) + 1) / ((Nat.factorial 8 : ℝ) * 8))) ^ 4 ≤ lo⁻¹) : lo ≤ Real.exp (-m) := by
  have ha1 : |m_hi / 4| ≤ 1 := by rw [abs_of_nonneg (by linarith)]; linarith
  have hb := (abs_le.mp (Real.exp_bound ha1 (by decide : 0 < 8))).2; rw [abs_of_nonneg (by linarith : 0 ≤ m_hi / 4)] at hb
  have hpow : Real.exp m_hi ≤ lo⁻¹ := by
    rw [show m_hi = ((4 : ℕ) : ℝ) * (m_hi / 4) by ring, Real.exp_nat_mul]
    exact (pow_le_pow_left₀ (Real.exp_pos _).le (by linarith) 4).trans hbd
  have hle : lo ≤ Real.exp (-m_hi) := by rw [Real.exp_neg]; exact (inv_inv lo).symm.trans_le (inv_anti₀ (Real.exp_pos m_hi) hpow)
  exact hle.trans (Real.exp_le_exp.mpr (neg_le_neg hm))

private lemma witness2_exp_neg_le_of {m m_lo hi : ℝ} (hm : m_lo ≤ m) (hm0 : 0 ≤ m_lo) (hhi : 0 < hi)
    (hbd : hi⁻¹ ≤ (∑ k ∈ Finset.range 8, (m_lo / 4) ^ k / (k.factorial : ℝ)) ^ 4) : Real.exp (-m) ≤ hi := by
  have hsum0 : 0 ≤ ∑ k ∈ Finset.range 8, (m_lo / 4) ^ k / (k.factorial : ℝ) := Finset.sum_nonneg fun _ _ => by positivity
  have hpow : hi⁻¹ ≤ Real.exp m_lo := by
    rw [show m_lo = ((4 : ℕ) : ℝ) * (m_lo / 4) by ring, Real.exp_nat_mul]
    exact hbd.trans (pow_le_pow_left₀ hsum0 (Real.sum_le_exp_of_nonneg (by linarith) 8) 4)
  have hle : Real.exp (-m_lo) ≤ hi := by rw [Real.exp_neg]; exact (inv_anti₀ (inv_pos.mpr hhi) hpow).trans_eq (inv_inv hi)
  exact (Real.exp_le_exp.mpr (neg_le_neg hm)).trans hle

/-- Tight 13-coordinate box intervals unpacked directly from `witness2InBoxCone`. -/
structure Witness2ConeBox (θ : VanillaParams witness2Setting.model) : Prop where
  hW0 : ∀ j : Fin 2, 61 / 250 ≤ (θ 0).W j 0 ∧ (θ 0).W j 0 ≤ 329 / 1000
  hb0 : ∀ j : Fin 2, 243 / 1000 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 187 / 500
  hW1_0 : ∀ j : Fin 2, 493 / 1000 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 59 / 100
  hW1_1 : ∀ j : Fin 2, -309 / 1000 ≤ (θ 1).W 1 j ∧ (θ 1).W 1 j ≤ -123 / 500
  hW1_2 : ∀ j : Fin 2, -19 / 500 ≤ (θ 1).W 2 j ∧ (θ 1).W 2 j ≤ 1 / 100
  hb1_0 : -3 / 250 ≤ (θ 1).b 0 ∧ (θ 1).b 0 ≤ 39 / 250
  hb1_1 : -51 / 500 ≤ (θ 1).b 1 ∧ (θ 1).b 1 ≤ 3 / 500
  hb1_2 : -533 / 500 ≤ (θ 1).b 2 ∧ (θ 1).b 2 ≤ -491 / 500

lemma witness2_cone_box_bounds {θ : VanillaParams witness2Setting.model} (hcone : witness2InBoxCone θ) : Witness2ConeBox θ := by
  have hc := witness2_inBoxCone_coord θ hcone
  refine ⟨fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, hc 10, hc 11, hc 12⟩ <;>
    fin_cases j <;> [exact hc 0; exact hc 1; exact hc 2; exact hc 3; exact hc 4; exact hc 5; exact hc 6; exact hc 7; exact hc 8; exact hc 9]

lemma witness2_cone_readoutDiff {θ : VanillaParams witness2Setting.model} (hb : Witness2ConeBox θ) (j : Fin 2) :
    (739 / 1000 ≤ witness2ReadoutDiff θ 0 1 j ∧ witness2ReadoutDiff θ 0 1 j ≤ 899 / 1000) ∧
    (483 / 1000 ≤ witness2ReadoutDiff θ 0 2 j ∧ witness2ReadoutDiff θ 0 2 j ≤ 157 / 250) ∧
    (-319 / 1000 ≤ witness2ReadoutDiff θ 1 2 j ∧ witness2ReadoutDiff θ 1 2 j ≤ -26 / 125) := by
  have h0 := hb.hW1_0 j; have h1 := hb.hW1_1 j; have h2 := hb.hW1_2 j; dsimp [witness2ReadoutDiff]
  exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩

lemma witness2_cone_protoZ0 {θ : VanillaParams witness2Setting.model} (hb : Witness2ConeBox θ) (j : Fin 2) :
    (73 / 200 ≤ witness2ProtoZ0 θ j 0 ∧ witness2ProtoZ0 θ j 0 ≤ 1077 / 2000) ∧
    (213 / 500 ≤ witness2ProtoZ0 θ j 1 ∧ witness2ProtoZ0 θ j 1 ≤ 2483 / 4000) ∧
    witness2ProtoZ0 θ j 2 = witness2ProtoZ0 θ j 0 := by
  have hw := hb.hW0 j; have hb0 := hb.hb0 j; dsimp [witness2ProtoZ0, witness2ProtoX]
  exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, rfl⟩

lemma witness2_cone_protoZ0_pos {θ : VanillaParams witness2Setting.model} (hb : Witness2ConeBox θ) (j : Fin 2) (p : Fin 3) :
    0 < witness2ProtoZ0 θ j p := by
  have hz := witness2_cone_protoZ0 hb j
  fin_cases p <;> dsimp <;> [linarith [hz.1.1]; linarith [hz.2.1.1]; (rw [hz.2.2]; linarith [hz.1.1])]

lemma witness2_cone_protoMargin {θ : VanillaParams witness2Setting.model} (hb : Witness2ConeBox θ) :
    (52147 / 100000 ≤ witness2ProtoMargin θ 0 1 0 ∧ witness2ProtoMargin θ 0 1 0 ≤ 1226223 / 1000000) ∧
    (152907 / 250000 ≤ witness2ProtoMargin θ 0 1 1 ∧ witness2ProtoMargin θ 0 1 1 ≤ 2748217 / 2000000) ∧
    (132259 / 100000 ≤ witness2ProtoMargin θ 0 2 0 ∧ witness2ProtoMargin θ 0 2 0 ≤ 474589 / 250000) ∧
    (345379 / 250000 ≤ witness2ProtoMargin θ 0 2 1 ∧ witness2ProtoMargin θ 0 2 1 ≤ 1000831 / 500000) ∧
    (536437 / 1000000 ≤ witness2ProtoMargin θ 1 2 0 ∧ witness2ProtoMargin θ 1 2 0 ≤ 5751 / 6250) ∧
    (967923 / 2000000 ≤ witness2ProtoMargin θ 1 2 1 ∧ witness2ProtoMargin θ 1 2 1 ≤ 13981 / 15625) := by
  have hd0 := witness2_cone_readoutDiff hb 0; have hd1 := witness2_cone_readoutDiff hb 1
  have hz0 := witness2_cone_protoZ0 hb 0; have hz1 := witness2_cone_protoZ0 hb 1
  have hb10 := hb.hb1_0; have hb11 := hb.hb1_1; have hb12 := hb.hb1_2; dsimp [witness2ProtoMargin]
  refine ⟨⟨by nlinarith only [hd0.1.1, hd0.1.2, hd1.1.1, hd1.1.2, hz0.1.1, hz0.1.2, hz1.1.1, hz1.1.2, hb10.1, hb11.2],
      by nlinarith only [hd0.1.1, hd0.1.2, hd1.1.1, hd1.1.2, hz0.1.1, hz0.1.2, hz1.1.1, hz1.1.2, hb10.2, hb11.1]⟩,
    ⟨by nlinarith only [hd0.1.1, hd0.1.2, hd1.1.1, hd1.1.2, hz0.2.1.1, hz0.2.1.2, hz1.2.1.1, hz1.2.1.2, hb10.1, hb11.2],
      by nlinarith only [hd0.1.1, hd0.1.2, hd1.1.1, hd1.1.2, hz0.2.1.1, hz0.2.1.2, hz1.2.1.1, hz1.2.1.2, hb10.2, hb11.1]⟩,
    ⟨by nlinarith only [hd0.2.1.1, hd0.2.1.2, hd1.2.1.1, hd1.2.1.2, hz0.1.1, hz0.1.2, hz1.1.1, hz1.1.2, hb10.1, hb12.2],
      by nlinarith only [hd0.2.1.1, hd0.2.1.2, hd1.2.1.1, hd1.2.1.2, hz0.1.1, hz0.1.2, hz1.1.1, hz1.1.2, hb10.2, hb12.1]⟩,
    ⟨by nlinarith only [hd0.2.1.1, hd0.2.1.2, hd1.2.1.1, hd1.2.1.2, hz0.2.1.1, hz0.2.1.2, hz1.2.1.1, hz1.2.1.2, hb10.1, hb12.2],
      by nlinarith only [hd0.2.1.1, hd0.2.1.2, hd1.2.1.1, hd1.2.1.2, hz0.2.1.1, hz0.2.1.2, hz1.2.1.1, hz1.2.1.2, hb10.2, hb12.1]⟩,
    ⟨by nlinarith only [hd0.2.2.1, hd0.2.2.2, hd1.2.2.1, hd1.2.2.2, hz0.1.1, hz0.1.2, hz1.1.1, hz1.1.2, hb11.1, hb12.2],
      by nlinarith only [hd0.2.2.1, hd0.2.2.2, hd1.2.2.1, hd1.2.2.2, hz0.1.1, hz0.1.2, hz1.1.1, hz1.1.2, hb11.2, hb12.1]⟩,
    ⟨by nlinarith only [hd0.2.2.1, hd0.2.2.2, hd1.2.2.1, hd1.2.2.2, hz0.2.1.1, hz0.2.1.2, hz1.2.1.1, hz1.2.1.2, hb11.1, hb12.2],
      by nlinarith only [hd0.2.2.1, hd0.2.2.2, hd1.2.2.1, hd1.2.2.2, hz0.2.1.1, hz0.2.1.2, hz1.2.1.1, hz1.2.1.2, hb11.2, hb12.1]⟩⟩

lemma witness2_protoProb_formulas (θ : VanillaParams witness2Setting.model) (p : Fin 3) :
    let a := Real.exp (-witness2ProtoMargin θ 0 1 p); let b := Real.exp (-witness2ProtoMargin θ 0 2 p)
    witness2ProtoProb θ 0 p = (1 + a + b)⁻¹ ∧ witness2ProtoProb θ 1 p = a / (1 + a + b) ∧
    witness2ProtoProb θ 2 p = b / (1 + a + b) ∧ witness2ProtoQ θ p = (a + b) / (1 + a + b) ∧
    witness2ProtoNoisyQ θ p = (1 + a) / (1 + a + b) := by
  intro a b
  have hm0 : ∀ k, witness2ProtoMargin θ k 0 p = -witness2ProtoMargin θ 0 k p := fun _ => by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
  have hm1 : ∀ k, witness2ProtoMargin θ k 1 p = witness2ProtoMargin θ 0 1 p - witness2ProtoMargin θ 0 k p := fun _ => by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
  have hm2 : ∀ k, witness2ProtoMargin θ k 2 p = witness2ProtoMargin θ 0 2 p - witness2ProtoMargin θ 0 k p := fun _ => by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
  have h00 : witness2ProtoMargin θ 0 0 p = 0 := by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
  have hp0 : witness2ProtoProb θ 0 p = (1 + a + b)⁻¹ := by
    dsimp [witness2ProtoProb]; rw [Fin.sum_univ_three, hm0 0, hm0 1, hm0 2, h00, neg_zero, Real.exp_zero]
  have hp1 : witness2ProtoProb θ 1 p = a / (1 + a + b) := by
    dsimp [witness2ProtoProb]; rw [Fin.sum_univ_three, hm1 0, hm1 1, hm1 2, h00, sub_zero, sub_self, Real.exp_zero]
    simp_rw [Real.exp_sub]; simp only [a, b, Real.exp_neg]; field_simp
  have hp2 : witness2ProtoProb θ 2 p = b / (1 + a + b) := by
    dsimp [witness2ProtoProb]; rw [Fin.sum_univ_three, hm2 0, hm2 1, hm2 2, h00, sub_zero, sub_self, Real.exp_zero]
    simp_rw [Real.exp_sub]; simp only [a, b, Real.exp_neg]; field_simp
  exact ⟨hp0, hp1, hp2, by dsimp [witness2ProtoQ]; rw [hp1, hp2, add_div], by dsimp [witness2ProtoNoisyQ]; rw [hp0, hp1, ← one_div, add_div]⟩

private lemma witness2_p_monotone_box {a b alo ahi blo bhi : ℝ}
    (ha0 : 0 ≤ alo) (ha : alo ≤ a ∧ a ≤ ahi) (hb0 : 0 ≤ blo) (hb : blo ≤ b ∧ b ≤ bhi) :
    ((1 + ahi + bhi)⁻¹ ≤ (1 + a + b)⁻¹ ∧ (1 + a + b)⁻¹ ≤ (1 + alo + blo)⁻¹) ∧
    (alo / (1 + alo + bhi) ≤ a / (1 + a + b) ∧ a / (1 + a + b) ≤ ahi / (1 + ahi + blo)) ∧
    (blo / (1 + ahi + blo) ≤ b / (1 + a + b) ∧ b / (1 + a + b) ≤ bhi / (1 + alo + bhi)) ∧
    ((alo + blo) / (1 + alo + blo) ≤ (a + b) / (1 + a + b) ∧ (a + b) / (1 + a + b) ≤ (ahi + bhi) / (1 + ahi + bhi)) ∧
    ((1 + alo) / (1 + alo + bhi) ≤ (1 + a) / (1 + a + b) ∧ (1 + a) / (1 + a + b) ≤ (1 + ahi) / (1 + ahi + blo)) := by
  have hd : 0 < 1 + a + b := by linarith
  have h1 : 0 < 1 + alo + blo := by linarith
  have h2 : 0 < 1 + alo + bhi := by linarith
  have h3 : 0 < 1 + ahi + blo := by linarith
  have h4 : 0 < 1 + ahi + bhi := by linarith
  refine ⟨⟨inv_anti₀ hd (by linarith), inv_anti₀ h1 (by linarith)⟩,
    ⟨(div_le_div_iff₀ h2 hd).mpr (by nlinarith), (div_le_div_iff₀ hd h3).mpr (by nlinarith)⟩,
    ⟨(div_le_div_iff₀ h3 hd).mpr (by nlinarith), (div_le_div_iff₀ hd h2).mpr (by nlinarith)⟩,
    ⟨(div_le_div_iff₀ h1 hd).mpr (by nlinarith), (div_le_div_iff₀ hd h4).mpr (by nlinarith)⟩,
    ⟨(div_le_div_iff₀ h2 hd).mpr (by nlinarith), (div_le_div_iff₀ hd h3).mpr (by nlinarith)⟩⟩

lemma witness2_cone_p_bounds {θ : VanillaParams witness2Setting.model} (hb : Witness2ConeBox θ) :
    let a0l : ℝ := 146699 / 500000; let a0h : ℝ := 37103 / 62500; let b0l : ℝ := 74907 / 500000; let b0h : ℝ := 53289 / 200000
    let a1l : ℝ := 50613 / 200000; let a1h : ℝ := 135617 / 250000; let b1l : ℝ := 13511 / 100000; let b1h : ℝ := 125599 / 500000
    ((1 + a0h + b0h)⁻¹ ≤ witness2ProtoProb θ 0 0 ∧ witness2ProtoProb θ 0 0 ≤ (1 + a0l + b0l)⁻¹) ∧
    (a0l / (1 + a0l + b0h) ≤ witness2ProtoProb θ 1 0 ∧ witness2ProtoProb θ 1 0 ≤ a0h / (1 + a0h + b0l)) ∧
    (b0l / (1 + a0h + b0l) ≤ witness2ProtoProb θ 2 0 ∧ witness2ProtoProb θ 2 0 ≤ b0h / (1 + a0l + b0h)) ∧
    ((a0l + b0l) / (1 + a0l + b0l) ≤ witness2ProtoQ θ 0 ∧ witness2ProtoQ θ 0 ≤ (a0h + b0h) / (1 + a0h + b0h)) ∧
    ((1 + a0l) / (1 + a0l + b0h) ≤ witness2ProtoNoisyQ θ 0 ∧ witness2ProtoNoisyQ θ 0 ≤ (1 + a0h) / (1 + a0h + b0l)) ∧
    ((1 + a1h + b1h)⁻¹ ≤ witness2ProtoProb θ 0 1 ∧ witness2ProtoProb θ 0 1 ≤ (1 + a1l + b1l)⁻¹) ∧
    (a1l / (1 + a1l + b1h) ≤ witness2ProtoProb θ 1 1 ∧ witness2ProtoProb θ 1 1 ≤ a1h / (1 + a1h + b1l)) ∧
    (b1l / (1 + a1h + b1l) ≤ witness2ProtoProb θ 2 1 ∧ witness2ProtoProb θ 2 1 ≤ b1h / (1 + a1l + b1h)) ∧
    ((a1l + b1l) / (1 + a1l + b1l) ≤ witness2ProtoQ θ 1 ∧ witness2ProtoQ θ 1 ≤ (a1h + b1h) / (1 + a1h + b1h)) ∧
    ((1 + a1l) / (1 + a1l + b1h) ≤ witness2ProtoNoisyQ θ 1 ∧ witness2ProtoNoisyQ θ 1 ≤ (1 + a1h) / (1 + a1h + b1l)) := by
  have hm := witness2_cone_protoMargin hb
  have ha0 : (146699 / 500000 : ℝ) ≤ Real.exp (-witness2ProtoMargin θ 0 1 0) ∧ Real.exp (-witness2ProtoMargin θ 0 1 0) ≤ 37103 / 62500 :=
    ⟨witness2_exp_neg_ge_of hm.1.2 (by norm_num) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]),
     witness2_exp_neg_le_of hm.1.1 (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])⟩
  have hb0 : (74907 / 500000 : ℝ) ≤ Real.exp (-witness2ProtoMargin θ 0 2 0) ∧ Real.exp (-witness2ProtoMargin θ 0 2 0) ≤ 53289 / 200000 :=
    ⟨witness2_exp_neg_ge_of hm.2.2.1.2 (by norm_num) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]),
     witness2_exp_neg_le_of hm.2.2.1.1 (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])⟩
  have ha1 : (50613 / 200000 : ℝ) ≤ Real.exp (-witness2ProtoMargin θ 0 1 1) ∧ Real.exp (-witness2ProtoMargin θ 0 1 1) ≤ 135617 / 250000 :=
    ⟨witness2_exp_neg_ge_of hm.2.1.2 (by norm_num) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]),
     witness2_exp_neg_le_of hm.2.1.1 (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])⟩
  have hb1 : (13511 / 100000 : ℝ) ≤ Real.exp (-witness2ProtoMargin θ 0 2 1) ∧ Real.exp (-witness2ProtoMargin θ 0 2 1) ≤ 125599 / 500000 :=
    ⟨witness2_exp_neg_ge_of hm.2.2.2.1.2 (by norm_num) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]),
     witness2_exp_neg_le_of hm.2.2.2.1.1 (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])⟩
  have hf0 := witness2_protoProb_formulas θ 0; have hf1 := witness2_protoProb_formulas θ 1
  have hp0 := witness2_p_monotone_box (by norm_num) ha0 (by norm_num) hb0
  have hp1 := witness2_p_monotone_box (by norm_num) ha1 (by norm_num) hb1
  rw [hf0.1, hf0.2.1, hf0.2.2.1, hf0.2.2.2.1, hf0.2.2.2.2, hf1.1, hf1.2.1, hf1.2.2.1, hf1.2.2.2.1, hf1.2.2.2.2]
  exact ⟨hp0.1, hp0.2.1, hp0.2.2.1, hp0.2.2.2.1, hp0.2.2.2.2, hp1.1, hp1.2.1, hp1.2.2.1, hp1.2.2.2.1, hp1.2.2.2.2⟩

private lemma witness2_act_exp_bounds {θ : VanillaParams witness2Setting.model}
    (hb : Witness2ConeBox θ) (hm_lt : witness2Arch.stageMarginObs 0 θ < 3 / 4) :
    ((494 / 1000 : ℝ) ≤ Real.exp (-witness2ProtoMargin θ 0 1 0) ∧ Real.exp (-witness2ProtoMargin θ 0 1 0) ≤ 37103 / 62500) ∧
    (1968 / 10000 : ℝ) ≤ Real.exp (-witness2ProtoMargin θ 0 2 0) ∧
    ((4385 / 10000 : ℝ) ≤ Real.exp (-witness2ProtoMargin θ 0 1 1) ∧ Real.exp (-witness2ProtoMargin θ 0 1 1) ≤ 135617 / 250000) ∧
    (1792 / 10000 : ℝ) ≤ Real.exp (-witness2ProtoMargin θ 0 2 1) := by
  have hm := witness2_cone_protoMargin hb; have hd0 := witness2_cone_readoutDiff hb 0; have hd1 := witness2_cone_readoutDiff hb 1
  have hw0 := hb.hW0 0; have hw1 := hb.hW0 1
  rw [witness2_stageMarginObs_eq θ (witness2_cone_protoZ0_pos hb)] at hm_lt
  have hdiff : witness2ProtoMargin θ 0 1 1 - witness2ProtoMargin θ 0 1 0 =
      (witness2ReadoutDiff θ 0 1 0 * (θ 0).W 0 0 + witness2ReadoutDiff θ 0 1 1 * (θ 0).W 1 0) * (1 / 4) := by dsimp [witness2ProtoMargin, witness2ProtoZ0, witness2ProtoX]; ring
  have hgap_lo : (180316 / 2000000 : ℝ) ≤ witness2ProtoMargin θ 0 1 1 - witness2ProtoMargin θ 0 1 0 := by rw [hdiff]; nlinarith [hd0.1.1, hd1.1.1, hw0.1, hw1.1]
  have hgap_hi : witness2ProtoMargin θ 0 1 1 - witness2ProtoMargin θ 0 1 0 ≤ 295771 / 2000000 := by rw [hdiff]; nlinarith [hd0.1.2, hd1.1.2, hw0.2, hw1.2]
  have hm02_eq : ∀ p, witness2ProtoMargin θ 0 2 p = witness2ProtoMargin θ 0 1 p + witness2ProtoMargin θ 1 2 p := fun _ => by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
  have hm01_0_hi : witness2ProtoMargin θ 0 1 0 ≤ 7051 / 10000 := by linarith
  have hm01_1_hi : witness2ProtoMargin θ 0 1 1 ≤ 8243 / 10000 := by linarith
  have hm02_0_hi : witness2ProtoMargin θ 0 2 0 ≤ 16253 / 10000 := by linarith [hm02_eq 0, hm.2.2.2.2.1.2]
  have hm02_1_hi : witness2ProtoMargin θ 0 2 1 ≤ 17191 / 10000 := by linarith [hm02_eq 1, hm.2.2.2.2.2.2]
  exact ⟨⟨witness2_exp_neg_ge_of hm01_0_hi (by norm_num) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]),
    witness2_exp_neg_le_of hm.1.1 (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])⟩,
    witness2_exp_neg_ge_of hm02_0_hi (by norm_num) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]),
    ⟨witness2_exp_neg_ge_of hm01_1_hi (by norm_num) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial]),
    witness2_exp_neg_le_of hm.2.1.1 (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])⟩,
    witness2_exp_neg_ge_of hm02_1_hi (by norm_num) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])⟩

/-! ## Section 2: `Phase0SNR` (`a_min = 1543 / 10000`, `ξ_bar = 0`) & `hcoh_sig` (`β_s = 1269 / 1000`) -/

lemma witness2_linearCombo_proto_eq (θ : VanillaParams witness2Setting.model) (p : Fin 3) :
    witness2LinearComboGrad θ (witness2ProtoX p 0) (witness2ProtoCEOutGrad θ p) =
      if p.val = 2 then witness2ProtoProb θ 0 2 • witness2LinearMarginGrad θ 0 2 (witness2ProtoX 2 0) +
          witness2ProtoProb θ 1 2 • witness2LinearMarginGrad θ 1 2 (witness2ProtoX 2 0)
      else -(witness2ProtoProb θ 1 p • witness2LinearMarginGrad θ 0 1 (witness2ProtoX p 0) +
          witness2ProtoProb θ 2 p • witness2LinearMarginGrad θ 0 2 (witness2ProtoX p 0)) := by
  by_cases hp2 : p.val = 2
  · obtain rfl : p = 2 := Fin.ext hp2; simp only [Fin.val_two, ↓reduceIte]
    ext ⟨i, s⟩; have hi_lt := i.isLt; dsimp [witness2Setting, witness2Model] at hi_lt
    rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
    · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, k⟩ | j <;>
        · simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
          dsimp [witness2LinearComboGrad, witness2LinearMarginGrad, witness2ProtoCEOutGrad, witness2ProtoNoisyQ, witness2ReadoutDiff]
          simp only [Fin.reduceEq, ↓reduceIte, Fin.sum_univ_three]
          fin_cases j; ring; ring
    · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c <;>
        · simp only [PiLp.add_apply, PiLp.smul_apply, smul_eq_mul]
          dsimp [witness2LinearComboGrad, witness2LinearMarginGrad, witness2ProtoCEOutGrad, witness2ProtoNoisyQ]
          fin_cases c <;> simp; all_goals ring
  · simp only [hp2, ↓reduceIte]; ext ⟨i, s⟩; have hi_lt := i.isLt; dsimp [witness2Setting, witness2Model] at hi_lt
    rcases (by omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
    · obtain rfl : i = 0 := Fin.ext hi0; rcases s with ⟨j, k⟩ | j <;>
        · simp only [PiLp.add_apply, PiLp.neg_apply, PiLp.smul_apply, smul_eq_mul]
          dsimp [witness2LinearComboGrad, witness2LinearMarginGrad, witness2ProtoCEOutGrad, witness2ProtoQ, witness2ReadoutDiff]
          simp only [hp2, ↓reduceIte, Fin.sum_univ_three]
          fin_cases j <;> simp <;> ring
    · obtain rfl : i = 1 := Fin.ext hi1; rcases s with ⟨c, j⟩ | c <;>
        · simp only [PiLp.add_apply, PiLp.neg_apply, PiLp.smul_apply, smul_eq_mul]
          dsimp [witness2LinearComboGrad, witness2LinearMarginGrad, witness2ProtoCEOutGrad, witness2ProtoQ]
          simp only [hp2, ↓reduceIte]; fin_cases c <;> simp; all_goals ring

lemma witness2_pool_linear_eq {θ : VanillaParams witness2Setting.model} (hb : Witness2ConeBox θ)
    (L : VanillaParamSpace witness2Setting.model →ₗ[ℝ] ℝ) :
    (256 : ℝ)⁻¹ * ∑ u : Fin 256, L (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ)) =
      (128 * (-(witness2ProtoProb θ 1 0 * L (witness2LinearMarginGrad θ 0 1 (1 / 2)) +
          witness2ProtoProb θ 2 0 * L (witness2LinearMarginGrad θ 0 2 (1 / 2)))) +
        127 * (-(witness2ProtoProb θ 1 1 * L (witness2LinearMarginGrad θ 0 1 (3 / 4)) +
          witness2ProtoProb θ 2 1 * L (witness2LinearMarginGrad θ 0 2 (3 / 4)))) +
        (witness2ProtoProb θ 0 0 * L (witness2LinearMarginGrad θ 0 2 (1 / 2)) +
          witness2ProtoProb θ 1 0 * L (witness2LinearMarginGrad θ 1 2 (1 / 2)))) / 256 := by
  have hp20 : ∀ c : Fin 3, witness2ProtoProb θ c 2 = witness2ProtoProb θ c 0 := fun _ => rfl
  have hpt : ∀ u : Fin 256, L (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ)) =
      L (witness2LinearComboGrad θ (witness2ProtoX (witness2Proto u) 0) (witness2ProtoCEOutGrad θ (witness2Proto u))) :=
    fun u => by rw [witness2_sampleCEGrad_eq θ u (fun k => witness2_cone_protoZ0_pos hb k (witness2Proto u))]
  rw [Finset.sum_congr rfl fun u _ => hpt u,
    sum_comp_proto witness2Proto (fun p => L (witness2LinearComboGrad θ (witness2ProtoX p 0) (witness2ProtoCEOutGrad θ p)))]
  have hc := witness2_clusterCount_eq; rw [Fin.sum_univ_three]
  change (256 : ℝ)⁻¹ * ((clusterCount witness2Proto 0 : ℝ) * _ + (clusterCount witness2Proto 1 : ℝ) * _ +
    (clusterCount witness2Proto 2 : ℝ) * _) = _
  rw [hc.1, hc.2.1, hc.2.2, witness2_linearCombo_proto_eq θ 0, witness2_linearCombo_proto_eq θ 1, witness2_linearCombo_proto_eq θ 2]
  simp only [Fin.val_zero, OfNat.zero_ne_ofNat, ↓reduceIte, Fin.val_one, OfNat.one_ne_ofNat, Fin.val_two,
    map_neg, map_add, map_smul, smul_eq_mul, hp20]; dsimp [witness2ProtoX]; norm_num; ring

lemma witness2_ha_gain_lb (j : Fin witness2Arch.k_copy) (θ : VanillaParams witness2Setting.model)
    (hcorr : witness2Arch.InAllCorridors θ) (hm : ∀ s : Fin 1, witness2Arch.stageMarginObs s θ < witness2Arch.γ₀) :
    (1543 / 10000 : ℝ) ≤ poolAGainLoc witness2Setting witness2Arch.unitIdx witness2Arch.b_coh j θ := by
  have hj2 : j.val < 2 := j.isLt
  set j' : Fin 2 := ⟨j.val, hj2⟩
  have hb := witness2_cone_box_bounds (hcorr 0).2.2; have ha := witness2_act_exp_bounds hb (hm 0)
  have hd := witness2_cone_readoutDiff hb j'
  have hgoal : poolAGainLoc witness2Setting witness2Arch.unitIdx witness2Arch.b_coh j θ =
      -((256 : ℝ)⁻¹ * ∑ u : Fin 256,
        (vanillaSampleCEGrad witness2Setting u θ 0).W (witness2Arch.unitIdx j) 0) := by
    dsimp only [poolAGainLoc]
    rw [show witness2Arch.b_coh = EuclideanSpace.single (0 : Fin 1) (1 : ℝ) from rfl,
      witness_single_norm, abs_one, one_pow, div_one, witness_inner_single_right, PiLp.neg_apply]
    dsimp only [vanillaFirstLayerUnitPoolGrad]; rw [PiLp.smul_apply, smul_eq_mul, euclid_sum_apply]; rfl
  rw [hgoal]
  let L : VanillaParamSpace witness2Setting.model →ₗ[ℝ] ℝ :=
    { toFun := fun v => v ⟨0, Sum.inl (witness2Arch.unitIdx j, (0 : Fin (witness2Setting.model.widths 0)))⟩
      map_add' := fun _ _ => rfl
      map_smul' := fun _ _ => rfl }
  have hsum : (256 : ℝ)⁻¹ * ∑ u : Fin 256,
        (vanillaSampleCEGrad witness2Setting u θ 0).W (witness2Arch.unitIdx j) 0 =
      (256 : ℝ)⁻¹ * ∑ u : Fin 256, L (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ)) := rfl
  have hL_eq : ∀ c₁ c₂ x, L (witness2LinearMarginGrad θ c₁ c₂ x) = witness2ReadoutDiff θ c₁ c₂ j' * x := fun _ _ _ => rfl
  rw [hsum, witness2_pool_linear_eq hb L]; simp_rw [hL_eq]
  have hf0 := witness2_protoProb_formulas θ 0; have hf1 := witness2_protoProb_formulas θ 1
  set a0 := Real.exp (-witness2ProtoMargin θ 0 1 0); set b0 := Real.exp (-witness2ProtoMargin θ 0 2 0)
  set a1 := Real.exp (-witness2ProtoMargin θ 0 1 1); set b1 := Real.exp (-witness2ProtoMargin θ 0 2 1)
  have ha0_pos : 0 < a0 := Real.exp_pos _; have hb0_pos : 0 < b0 := Real.exp_pos _
  have ha1_pos : 0 < a1 := Real.exp_pos _; have hb1_pos : 0 < b1 := Real.exp_pos _
  have hg0 : (272 / 1000 : ℝ) ≤ witness2ProtoProb θ 1 0 * witness2ReadoutDiff θ 0 1 j' + witness2ProtoProb θ 2 0 * witness2ReadoutDiff θ 0 2 j' := by
    rw [hf0.2.1, hf0.2.2.1, div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, le_div_iff₀ (by positivity)]
    have h1 : (272 / 1000 : ℝ) * (1 + a0 + b0) ≤ a0 * (739 / 1000) + b0 * (483 / 1000) := by linarith [ha.1.1, ha.2]
    nlinarith [hd.1.1, hd.2.1.1]
  have hg1 : (253 / 1000 : ℝ) ≤ witness2ProtoProb θ 1 1 * witness2ReadoutDiff θ 0 1 j' + witness2ProtoProb θ 2 1 * witness2ReadoutDiff θ 0 2 j' := by
    rw [hf1.2.1, hf1.2.2.1, div_mul_eq_mul_div, div_mul_eq_mul_div, ← add_div, le_div_iff₀ (by positivity)]
    have h1 : (253 / 1000 : ℝ) * (1 + a1 + b1) ≤ a1 * (739 / 1000) + b1 * (483 / 1000) := by linarith [ha.2.2.1.1, ha.2.2.2]
    nlinarith [hd.1.1, hd.2.1.1]
  have hg2 : witness2ProtoProb θ 0 0 * witness2ReadoutDiff θ 0 2 j' + witness2ProtoProb θ 1 0 * witness2ReadoutDiff θ 1 2 j' ≤ 311 / 1000 := by
    rw [hf0.1, hf0.2.1, ← one_div, div_mul_eq_mul_div, div_mul_eq_mul_div, one_mul, ← add_div, div_le_iff₀ (by positivity)]
    have h2 : (157 / 250 : ℝ) + a0 * (-26 / 125) ≤ (311 / 1000 : ℝ) * (1 + a0 + b0) := by linarith [ha.1.1, ha.2]
    nlinarith [hd.2.1.2, hd.2.2.2]
  linarith

lemma witness2_hξ_ub (j : Fin witness2Arch.k_copy) (θ : VanillaParams witness2Setting.model) (_ : witness2Arch.InAllCorridors θ) :
    ‖poolXiLoc witness2Setting witness2Arch.unitIdx witness2Arch.b_coh j θ‖ ≤ 0 := by
  have h0 : poolXiLoc witness2Setting witness2Arch.unitIdx witness2Arch.b_coh j θ = 0 := by
    ext c; have hc0 : c.val = 0 := by have hc := c.isLt; dsimp [witness2Setting, witness2Model] at hc; omega
    obtain rfl : c = 0 := Fin.ext hc0; dsimp only [poolXiLoc, poolAGainLoc, witness2Arch]
    rw [PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul, witness_single_norm, abs_one, one_pow, div_one,
      witness_inner_single_right, witness_single_apply_ofLp, PiLp.zero_apply]; ring
  rw [h0, norm_zero]

/-- Unit-normalized feature direction `u_dir s θ = ‖witness2GradM θ‖⁻¹ • witness2ParamToFeat (witness2GradM θ)`. -/
def witness2UDir (_ : Fin 1) (θ : VanillaParams witness2Setting.model) : EuclideanSpace ℝ (Fin witness2Arch.d_feat) :=
  ‖witness2GradM θ‖⁻¹ • witness2ParamToFeat (witness2GradM θ)

lemma witness2_uDir_norm_le (s : Fin 1) (θ : VanillaParams witness2Setting.model) : ‖witness2UDir s θ‖ ≤ 1 := by
  change ‖‖witness2GradM θ‖⁻¹ • witness2ParamToFeat (witness2GradM θ)‖ ≤ 1
  rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr (norm_nonneg _)), witness2ParamToFeat_norm]
  by_cases h0 : ‖witness2GradM θ‖ = 0; · rw [h0, _root_.inv_zero, zero_mul]; exact zero_le_one
  · rw [inv_mul_cancel₀ h0]

private lemma witness2_sum_fin13 (f : Fin 13 → ℝ) :
    ∑ k : Fin 13, f k = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8 + f 9 + f 10 + f 11 + f 12 := by
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Fin.isValue]; norm_num; ring

lemma witness2_inner_linearMarginGrad_01 (θ : VanillaParams witness2Setting.model) (x₁ x₂ : ℝ) :
    let d01 := witness2ReadoutDiff θ 0 1; let d02 := witness2ReadoutDiff θ 0 2; let d12 := witness2ReadoutDiff θ 1 2
    let L1 := ((θ 0).W 0 0 * x₁ + (θ 0).b 0) * ((θ 0).W 0 0 * x₂ + (θ 0).b 0) + ((θ 0).W 1 0 * x₁ + (θ 0).b 1) * ((θ 0).W 1 0 * x₂ + (θ 0).b 1) + 1
    inner ℝ (witness2LinearMarginGrad θ 0 1 x₁) (witness2LinearMarginGrad θ 0 1 x₂) = (d01 0 ^ 2 + d01 1 ^ 2) * (x₁ * x₂ + 1) + 2 * L1 ∧
      inner ℝ (witness2LinearMarginGrad θ 0 1 x₁) (witness2LinearMarginGrad θ 0 2 x₂) = (d01 0 * d02 0 + d01 1 * d02 1) * (x₁ * x₂ + 1) + L1 ∧
      inner ℝ (witness2LinearMarginGrad θ 0 1 x₁) (witness2LinearMarginGrad θ 1 2 x₂) = (d01 0 * d12 0 + d01 1 * d12 1) * (x₁ * x₂ + 1) - L1 := by
  intro d01 d02 d12 L1; refine ⟨?_, ?_, ?_⟩ <;>
  · rw [PiLp.inner_apply, Fintype.sum_sigma, Fin.sum_univ_two]
    dsimp [witness2Setting, witness2Model]
    simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, Fin.sum_univ_three, Fin.sum_univ_two, Fin.sum_univ_one]
    dsimp [witness2LinearMarginGrad, d01, d02, d12, L1]
    simp only [starRingEnd_apply, star_trivial]; norm_num; ring

lemma witness2_inner_linearMarginGrad_02_02 (θ : VanillaParams witness2Setting.model) (x₁ x₂ : ℝ) :
    inner ℝ (witness2LinearMarginGrad θ 0 2 x₁) (witness2LinearMarginGrad θ 0 2 x₂) =
      (witness2ReadoutDiff θ 0 2 0 ^ 2 + witness2ReadoutDiff θ 0 2 1 ^ 2) * (x₁ * x₂ + 1) +
        2 * (((θ 0).W 0 0 * x₁ + (θ 0).b 0) * ((θ 0).W 0 0 * x₂ + (θ 0).b 0) + ((θ 0).W 1 0 * x₁ + (θ 0).b 1) * ((θ 0).W 1 0 * x₂ + (θ 0).b 1) + 1) := by
  rw [PiLp.inner_apply, Fintype.sum_sigma, Fin.sum_univ_two]
  dsimp [witness2Setting, witness2Model]
  simp only [Fintype.sum_sum_type, Fintype.sum_prod_type, Fin.sum_univ_three, Fin.sum_univ_two, Fin.sum_univ_one]
  dsimp [witness2LinearMarginGrad]
  simp only [starRingEnd_apply, star_trivial]; norm_num; ring

lemma witness2_gradM_norm_sq_bounds {θ : VanillaParams witness2Setting.model} (hb : Witness2ConeBox θ) :
    (414 / 100 : ℝ) ≤ ‖witness2GradM θ‖ ^ 2 ∧ ‖witness2GradM θ‖ ^ 2 ≤ 559 / 100 := by
  rw [← real_inner_self_eq_norm_sq, witness2GradM, (witness2_inner_linearMarginGrad_01 θ witness2XBarC witness2XBarC).1]
  have hd0 := (witness2_cone_readoutDiff hb 0).1; have hd1 := (witness2_cone_readoutDiff hb 1).1
  have hw0 := hb.hW0 0; have hw1 := hb.hW0 1; have hb0 := hb.hb0 0; have hb1 := hb.hb0 1
  have hxbar : witness2XBarC = 637 / 1020 := by dsimp [witness2XBarC]; norm_num
  rw [hxbar]
  have hz0 : 50411 / 127500 ≤ (θ 0).W 0 0 * (637 / 1020) + (θ 0).b 0 ∧ (θ 0).W 0 0 * (637 / 1020) + (θ 0).b 0 ≤ 591053 / 1020000 := ⟨by linarith, by linarith⟩
  have hz1 : 50411 / 127500 ≤ (θ 0).W 1 0 * (637 / 1020) + (θ 0).b 1 ∧ (θ 0).W 1 0 * (637 / 1020) + (θ 0).b 1 ≤ 591053 / 1020000 := ⟨by linarith, by linarith⟩
  constructor <;> nlinarith [hd0.1, hd0.2, hd1.1, hd1.2, hz0.1, hz0.2, hz1.1, hz1.2]

lemma witness2_vecMean_g_pool_eq (s : Fin 1) (θ : VanillaParams witness2Setting.model) :
    vecMean (uniformPoolProb witness2Setting.data.n_samples) (witness2Arch.g_pool_of s θ) =
      witness2Arch.featProj s (-vanillaEuclidPoolCEGrad witness2Setting (vanillaParamsToEuclid θ)) := by
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  unfold vecMean uniformPoolProb VanillaStageArchitecture.g_pool_of vanillaEuclidPoolCEGrad
  rw [hθ_rt, ← Finset.smul_sum, ← map_sum, ← map_smul, Finset.sum_neg_distrib, smul_neg]

private lemma witness2_combo_lb {a b a_lo b_lo : ℝ} (ha : a_lo ≤ a) (hb : b_lo ≤ b) (ha0 : 0 ≤ a_lo) (hb0 : 0 ≤ b_lo) (ha1 : a_lo ≤ 1) :
    (a_lo + (1 / 2) * b_lo) / (1 + a_lo + b_lo) ≤ (a + (1 / 2) * b) / (1 + a + b) := by
  rw [div_le_div_iff₀ (by linarith) (by linarith)]
  have hid : (a + (1 / 2) * b) * (1 + a_lo + b_lo) - (a_lo + (1 / 2) * b_lo) * (1 + a + b) =
      (a - a_lo) * (1 + (1 / 2) * b_lo) + (b - b_lo) * ((1 / 2) - (1 / 2) * a_lo) := by ring
  linarith [mul_nonneg (sub_nonneg.mpr ha) (by linarith : 0 ≤ 1 + (1 / 2) * b_lo),
    mul_nonneg (sub_nonneg.mpr hb) (by linarith : 0 ≤ (1 / 2 : ℝ) - (1 / 2) * a_lo)]

private lemma witness2_d01_ex_ge {θ : VanillaParams witness2Setting.model} (hb : Witness2ConeBox θ) :
    (1092242 / 1000000 : ℝ) ≤ witness2ReadoutDiff θ 0 1 0 ^ 2 + witness2ReadoutDiff θ 0 1 1 ^ 2 ∧
    (483 / 899 : ℝ) * (witness2ReadoutDiff θ 0 1 0 ^ 2 + witness2ReadoutDiff θ 0 1 1 ^ 2) ≤
      witness2ReadoutDiff θ 0 1 0 * witness2ReadoutDiff θ 0 2 0 + witness2ReadoutDiff θ 0 1 1 * witness2ReadoutDiff θ 0 2 1 := by
  have hd0 := witness2_cone_readoutDiff hb 0; have hd1 := witness2_cone_readoutDiff hb 1
  have hr0 : (483 / 899 : ℝ) * witness2ReadoutDiff θ 0 1 0 ≤ witness2ReadoutDiff θ 0 2 0 := by nlinarith [hd0.1.2, hd0.2.1.1]
  have hr1 : (483 / 899 : ℝ) * witness2ReadoutDiff θ 0 1 1 ≤ witness2ReadoutDiff θ 0 2 1 := by nlinarith [hd1.1.2, hd1.2.1.1]
  exact ⟨by nlinarith [hd0.1.1, hd1.1.1], by nlinarith [hd0.1.1, hd1.1.1]⟩

private lemma witness2_split_ab (a b L0 L02 L1 : ℝ) :
    a / (1 + a + b) * (L0 + 2 * L1) + b / (1 + a + b) * (L02 + L1) =
      (a + (1 / 2) * b) / (1 + a + b) * (L0 + 2 * L1) +
      (((483 / 899 : ℝ) - 1 / 2) * b / (1 + a + b)) * L0 +
      b / (1 + a + b) * (L02 - (483 / 899 : ℝ) * L0) := by ring

private lemma witness2_sample0_inner_lb {θ : VanillaParams witness2Setting.model}
    (hb : Witness2ConeBox θ) (hm_lt : witness2Arch.stageMarginObs 0 θ < 3 / 4) :
    let rho0 : ℝ := 908 / 1000; let c0_base : ℝ := (5924 / 10000) / (16908 / 10000)
    let c0_ex : ℝ := ((483 / 899 : ℝ) - 1 / 2) * (1968 / 10000) / (1 + 37103 / 62500 + 1968 / 10000)
    let L0_lo : ℝ := (1 + (637 / 1020 : ℝ) ^ 2) * (1092242 / 1000000)
    rho0 * c0_base * ‖witness2GradM θ‖ ^ 2 + (rho0 * c0_ex * L0_lo +
        c0_base * (2 * (1 - rho0) + (1 + (637 / 1020 : ℝ) * (1 / 2) - rho0 * (1 + (637 / 1020) ^ 2)) * (1092242 / 1000000))) ≤
      witness2ProtoProb θ 1 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 1 (1 / 2)) +
        witness2ProtoProb θ 2 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 2 (1 / 2)) := by
  intro rho0 c0_base c0_ex L0_lo
  have ha := witness2_act_exp_bounds hb hm_lt; have hf0 := witness2_protoProb_formulas θ 0; have hd := witness2_d01_ex_ge hb
  have hw0 := hb.hW0 0; have hw1 := hb.hW0 1; have hb0 := hb.hb0 0; have hb1 := hb.hb0 1
  have hxbar : witness2XBarC = 637 / 1020 := by dsimp [witness2XBarC]; norm_num
  have hip0 := witness2_inner_linearMarginGrad_01 θ witness2XBarC (1 / 2)
  have hip_bar := (witness2_inner_linearMarginGrad_01 θ witness2XBarC witness2XBarC).1
  rw [← witness2GradM, real_inner_self_eq_norm_sq] at hip_bar
  set d01_sq := witness2ReadoutDiff θ 0 1 0 ^ 2 + witness2ReadoutDiff θ 0 1 1 ^ 2
  set zb0 := (θ 0).W 0 0 * witness2XBarC + (θ 0).b 0; set zb1 := (θ 0).W 1 0 * witness2XBarC + (θ 0).b 1
  set a0 := Real.exp (-witness2ProtoMargin θ 0 1 0); set b0 := Real.exp (-witness2ProtoMargin θ 0 2 0)
  have hb0_pos : 0 < b0 := Real.exp_pos _
  have hc0 : c0_base ≤ (a0 + (1 / 2) * b0) / (1 + a0 + b0) :=
    (by dsimp [c0_base]; norm_num : c0_base = ((494 / 1000 : ℝ) + (1 / 2) * (1968 / 10000)) / (1 + 494 / 1000 + 1968 / 10000)).trans_le
      (witness2_combo_lb ha.1.1 ha.2.1 (by norm_num) (by norm_num) (by norm_num))
  have hex0 : c0_ex ≤ ((483 / 899 : ℝ) - 1 / 2) * b0 / (1 + a0 + b0) := by
    dsimp [c0_ex]; rw [div_le_div_iff₀ (by norm_num) (by positivity)]; nlinarith only [ha.1.2, ha.2.1]
  have hL0_rho : rho0 * L0_lo ≤ d01_sq * (witness2XBarC * (1 / 2) + 1) := by dsimp [rho0, L0_lo]; rw [hxbar]; nlinarith [hd.1]
  have hL0_rel : (1 + (637 / 1020 : ℝ) * (1 / 2) - rho0 * (1 + (637 / 1020) ^ 2)) * (1092242 / 1000000) +
      rho0 * (d01_sq * (witness2XBarC ^ 2 + 1)) ≤ d01_sq * (witness2XBarC * (1 / 2) + 1) := by dsimp [rho0]; rw [hxbar]; nlinarith [hd.1]
  have hL1_rel : rho0 * (zb0 * zb0 + zb1 * zb1 + 1) + (1 - rho0) ≤
      zb0 * ((θ 0).W 0 0 * (1 / 2) + (θ 0).b 0) + zb1 * ((θ 0).W 1 0 * (1 / 2) + (θ 0).b 1) + 1 := by
    have hz0 : rho0 * zb0 ≤ (θ 0).W 0 0 * (1 / 2) + (θ 0).b 0 := by dsimp [rho0, zb0]; rw [hxbar]; linarith [hw0.1, hw0.2, hb0.1]
    have hz1 : rho0 * zb1 ≤ (θ 0).W 1 0 * (1 / 2) + (θ 0).b 1 := by dsimp [rho0, zb1]; rw [hxbar]; linarith [hw1.1, hw1.2, hb1.1]
    have hzb0 : 0 ≤ zb0 := by dsimp [zb0]; rw [hxbar]; linarith
    have hzb1 : 0 ≤ zb1 := by dsimp [zb1]; rw [hxbar]; linarith
    nlinarith only [hz0, hz1, hzb0, hzb1]
  have hsum_pos : 0 ≤ rho0 * (d01_sq * (witness2XBarC ^ 2 + 1)) + (1 + (637 / 1020 : ℝ) * (1 / 2) - rho0 * (1 + (637 / 1020) ^ 2)) *
      (1092242 / 1000000) + 2 * (rho0 * (zb0 * zb0 + zb1 * zb1 + 1) + (1 - rho0)) := by
    have hcoeff : 0 ≤ 1 + (637 / 1020 : ℝ) * (1 / 2) - rho0 * (1 + (637 / 1020) ^ 2) := by dsimp [rho0]; norm_num
    have hd_nn : 0 ≤ d01_sq := by linarith only [hd.1]
    dsimp [rho0]; rw [hxbar]; nlinarith only [sq_nonneg zb0, sq_nonneg zb1, hd.1, hd_nn, hcoeff]
  have ha0_pos : 0 < a0 := Real.exp_pos _
  have hcomb_rel : rho0 * (d01_sq * (witness2XBarC ^ 2 + 1)) +
      (1 + (637 / 1020 : ℝ) * (1 / 2) - rho0 * (1 + (637 / 1020) ^ 2)) * (1092242 / 1000000) +
      2 * (rho0 * (zb0 * zb0 + zb1 * zb1 + 1) + (1 - rho0)) ≤
      d01_sq * (witness2XBarC * (1 / 2) + 1) +
      2 * (zb0 * ((θ 0).W 0 0 * (1 / 2) + (θ 0).b 0) + zb1 * ((θ 0).W 1 0 * (1 / 2) + (θ 0).b 1) + 1) := by
    linarith only [hL0_rel, hL1_rel]
  have hp_a := mul_le_mul hc0 hcomb_rel hsum_pos (by positivity)
  have hp_b := mul_le_mul hex0 hL0_rho (by dsimp [rho0, L0_lo]; positivity) (div_nonneg (mul_nonneg (by norm_num) hb0_pos.le) (by positivity))
  have hterm2 : 0 ≤ b0 / (1 + a0 + b0) * (((witness2ReadoutDiff θ 0 1 0 * witness2ReadoutDiff θ 0 2 0 +
      witness2ReadoutDiff θ 0 1 1 * witness2ReadoutDiff θ 0 2 1) - (483 / 899 : ℝ) * d01_sq) * (witness2XBarC * (1 / 2) + 1)) := by
    refine mul_nonneg (div_nonneg hb0_pos.le (by positivity)) (mul_nonneg (by linarith [hd.2]) ?_); rw [hxbar]; norm_num
  have hreg : rho0 * c0_base * (d01_sq * (witness2XBarC * witness2XBarC + 1) + 2 * (zb0 * zb0 + zb1 * zb1 + 1)) + (rho0 * c0_ex * L0_lo +
        c0_base * (2 * (1 - rho0) + (1 + (637 / 1020 : ℝ) * (1 / 2) - rho0 * (1 + (637 / 1020) ^ 2)) * (1092242 / 1000000))) =
      c0_base * (rho0 * (d01_sq * (witness2XBarC ^ 2 + 1)) + (1 + (637 / 1020 : ℝ) * (1 / 2) - rho0 * (1 + (637 / 1020) ^ 2)) *
        (1092242 / 1000000) + 2 * (rho0 * (zb0 * zb0 + zb1 * zb1 + 1) + (1 - rho0))) + c0_ex * (rho0 * L0_lo) := by ring
  rw [hip0.1, hip0.2.1, hf0.2.1, hf0.2.2.1, hip_bar, hreg, witness2_split_ab]; linarith only [hp_a, hp_b, hterm2]

private lemma witness2_sample1_inner_lb {θ : VanillaParams witness2Setting.model}
    (hb : Witness2ConeBox θ) (hm_lt : witness2Arch.stageMarginObs 0 θ < 3 / 4) :
    let c1_base : ℝ := (5281 / 10000) / (16177 / 10000)
    let c1_ex : ℝ := ((483 / 899 : ℝ) - 1 / 2) * (1792 / 10000) / (1 + 135617 / 250000 + 1792 / 10000)
    let L0_lo : ℝ := (1 + (637 / 1020 : ℝ) ^ 2) * (1092242 / 1000000)
    c1_base * ‖witness2GradM θ‖ ^ 2 + c1_ex * L0_lo ≤
      witness2ProtoProb θ 1 1 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 1 (3 / 4)) +
        witness2ProtoProb θ 2 1 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 2 (3 / 4)) := by
  intro c1_base c1_ex L0_lo
  have ha := witness2_act_exp_bounds hb hm_lt; have hf1 := witness2_protoProb_formulas θ 1; have hd := witness2_d01_ex_ge hb
  have hw0 := hb.hW0 0; have hw1 := hb.hW0 1; have hxbar : witness2XBarC = 637 / 1020 := by dsimp [witness2XBarC]; norm_num
  have hip1 := witness2_inner_linearMarginGrad_01 θ witness2XBarC (3 / 4)
  have hip_bar := (witness2_inner_linearMarginGrad_01 θ witness2XBarC witness2XBarC).1
  rw [← witness2GradM, real_inner_self_eq_norm_sq] at hip_bar
  set d01_sq := witness2ReadoutDiff θ 0 1 0 ^ 2 + witness2ReadoutDiff θ 0 1 1 ^ 2
  set zb0 := (θ 0).W 0 0 * witness2XBarC + (θ 0).b 0; set zb1 := (θ 0).W 1 0 * witness2XBarC + (θ 0).b 1
  set a1 := Real.exp (-witness2ProtoMargin θ 0 1 1); set b1 := Real.exp (-witness2ProtoMargin θ 0 2 1)
  have hb1_pos : 0 < b1 := Real.exp_pos _
  have hc1 : c1_base ≤ (a1 + (1 / 2) * b1) / (1 + a1 + b1) :=
    (by dsimp [c1_base]; norm_num : c1_base = ((4385 / 10000 : ℝ) + (1 / 2) * (1792 / 10000)) / (1 + 4385 / 10000 + 1792 / 10000)).trans_le
      (witness2_combo_lb ha.2.2.1.1 ha.2.2.2 (by norm_num) (by norm_num) (by norm_num))
  have hex1 : c1_ex ≤ ((483 / 899 : ℝ) - 1 / 2) * b1 / (1 + a1 + b1) := by
    dsimp [c1_ex]; rw [div_le_div_iff₀ (by norm_num) (by positivity)]; nlinarith [ha.2.2.1.2, ha.2.2.2]
  have hL_ge : ‖witness2GradM θ‖ ^ 2 ≤ d01_sq * (witness2XBarC * (3 / 4) + 1) +
      2 * (zb0 * ((θ 0).W 0 0 * (3 / 4) + (θ 0).b 0) + zb1 * ((θ 0).W 1 0 * (3 / 4) + (θ 0).b 1) + 1) := by
    have hzb0 : 0 ≤ zb0 := by dsimp [zb0]; rw [hxbar]; linarith [hb.hb0 0]
    have hzb1 : 0 ≤ zb1 := by dsimp [zb1]; rw [hxbar]; linarith [hb.hb0 1]
    have hz1_0 : zb0 ≤ (θ 0).W 0 0 * (3 / 4) + (θ 0).b 0 := by dsimp [zb0]; rw [hxbar]; linarith [hw0.1]
    have hz1_1 : zb1 ≤ (θ 0).W 1 0 * (3 / 4) + (θ 0).b 1 := by dsimp [zb1]; rw [hxbar]; linarith [hw1.1]
    rw [hip_bar]; have h0 : d01_sq * (witness2XBarC ^ 2 + 1) ≤ d01_sq * (witness2XBarC * (3 / 4) + 1) := by rw [hxbar]; nlinarith [hd.1]
    nlinarith
  have hL0_lo : L0_lo ≤ d01_sq * (witness2XBarC * (3 / 4) + 1) := by dsimp [L0_lo]; rw [hxbar]; nlinarith [hd.1]
  have hp1_a := mul_le_mul hc1 hL_ge (sq_nonneg _) (div_nonneg (by linarith [Real.exp_pos (-witness2ProtoMargin θ 0 1 1)]) (by positivity))
  have hp1_b := mul_le_mul hex1 hL0_lo (by dsimp [L0_lo]; positivity) (div_nonneg (mul_nonneg (by norm_num) hb1_pos.le) (by positivity))
  have hterm2 : 0 ≤ b1 / (1 + a1 + b1) * (((witness2ReadoutDiff θ 0 1 0 * witness2ReadoutDiff θ 0 2 0 +
      witness2ReadoutDiff θ 0 1 1 * witness2ReadoutDiff θ 0 2 1) - (483 / 899 : ℝ) * d01_sq) * (witness2XBarC * (3 / 4) + 1)) := by
    refine mul_nonneg (div_nonneg hb1_pos.le (by positivity)) (mul_nonneg (by linarith [hd.2]) ?_); rw [hxbar]; norm_num
  rw [hip1.1, hip1.2.1, hf1.2.1, hf1.2.2.1, witness2_split_ab]; linarith

lemma witness2_gradM_pool_inner_ratio_lb {θ : VanillaParams witness2Setting.model}
    (hb : Witness2ConeBox θ) (hm_lt : witness2Arch.stageMarginObs 0 θ < 3 / 4) :
    (1269 / 1900 : ℝ) * ‖witness2GradM θ‖ ≤ inner ℝ (witness2GradM θ) (-vanillaEuclidPoolCEGrad witness2Setting (vanillaParamsToEuclid θ)) := by
  have ha := witness2_act_exp_bounds hb hm_lt; have hf0 := witness2_protoProb_formulas θ 0
  have hd0 := witness2_cone_readoutDiff hb 0; have hd1 := witness2_cone_readoutDiff hb 1
  have hz0 := witness2_cone_protoZ0 hb 0; have hz1 := witness2_cone_protoZ0 hb 1
  have hw0 := hb.hW0 0; have hw1 := hb.hW0 1; have hb0 := hb.hb0 0; have hb1 := hb.hb0 1
  have hgm_lo : (2034 / 1000 : ℝ) ≤ ‖witness2GradM θ‖ := le_of_sq_le_sq (by linarith [(witness2_gradM_norm_sq_bounds hb).1]) (norm_nonneg _)
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  dsimp [vanillaEuclidPoolCEGrad]; rw [hθ_rt, inner_neg_right, real_inner_smul_right, inner_sum]
  have hlin := witness2_pool_linear_eq hb (innerSL ℝ (witness2GradM θ)).toLinearMap
  change (256 : ℝ)⁻¹ * ∑ u : Fin 256, inner ℝ (witness2GradM θ) (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ)) =
      (128 * (-(witness2ProtoProb θ 1 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 1 (1 / 2)) +
          witness2ProtoProb θ 2 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 2 (1 / 2)))) +
        127 * (-(witness2ProtoProb θ 1 1 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 1 (3 / 4)) +
          witness2ProtoProb θ 2 1 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 2 (3 / 4)))) +
        (witness2ProtoProb θ 0 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 2 (1 / 2)) +
          witness2ProtoProb θ 1 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 1 2 (1 / 2)))) / 256 at hlin
  rw [show -((256 : ℝ)⁻¹ * ∑ u : Fin 256, inner ℝ (witness2GradM θ) (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ))) =
      (128 * (witness2ProtoProb θ 1 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 1 (1 / 2)) +
          witness2ProtoProb θ 2 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 2 (1 / 2))) +
        127 * (witness2ProtoProb θ 1 1 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 1 (3 / 4)) +
          witness2ProtoProb θ 2 1 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 2 (3 / 4))) -
        (witness2ProtoProb θ 0 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 2 (1 / 2)) +
          witness2ProtoProb θ 1 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 1 2 (1 / 2)))) / 256 by linarith]
  have hs0 := witness2_sample0_inner_lb hb hm_lt; have hs1 := witness2_sample1_inner_lb hb hm_lt
  have hs2 : witness2ProtoProb θ 0 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 2 (1 / 2)) +
      witness2ProtoProb θ 1 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 1 2 (1 / 2)) ≤ (63 / 50 : ℝ) * ‖witness2GradM θ‖ := by
    have hxbar : witness2XBarC = 637 / 1020 := by dsimp [witness2XBarC]; norm_num
    have hip12_le : inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 1 2 (1 / 2)) ≤ 0 := by
      have hzb0 : 0 ≤ (θ 0).W 0 0 * (637 / 1020) + (θ 0).b 0 := by linarith
      have hzb1 : 0 ≤ (θ 0).W 1 0 * (637 / 1020) + (θ 0).b 1 := by linarith
      dsimp [witness2ProtoZ0, witness2ProtoX] at hz0 hz1
      rw [(witness2_inner_linearMarginGrad_01 θ witness2XBarC (1 / 2)).2.2, hxbar]
      nlinarith only [hd0.1.1, hd1.1.1, hd0.2.2.2, hd1.2.2.2, hz0.1.1, hz1.1.1, hzb0, hzb1]
    have hp0_le : witness2ProtoProb θ 0 0 ≤ 6 / 10 := by
      rw [hf0.1]
      exact (inv_anti₀ (by norm_num : (0 : ℝ) < 5 / 3) (by linarith only [ha.1.1, ha.2.1])).trans (by norm_num)
    have hg02_norm : ‖witness2LinearMarginGrad θ 0 2 (1 / 2)‖ ≤ 21 / 10 := by
      dsimp [witness2ProtoZ0, witness2ProtoX] at hz0 hz1
      rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), ← real_inner_self_eq_norm_sq, witness2_inner_linearMarginGrad_02_02]
      nlinarith only [hd0.2.1.1, hd0.2.1.2, hd1.2.1.1, hd1.2.1.2, hz0.1.1, hz0.1.2, hz1.1.1, hz1.1.2]
    have hip02_bd : inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 2 (1 / 2)) ≤ (21 / 10 : ℝ) * ‖witness2GradM θ‖ :=
      (le_abs_self _).trans ((abs_real_inner_le_norm _ _).trans (by rw [mul_comm (21 / 10 : ℝ)]; exact mul_le_mul_of_nonneg_left hg02_norm (norm_nonneg (witness2GradM θ))))
    have hp0_nn : 0 ≤ witness2ProtoProb θ 0 0 := (witness2_prob_pos_lt_one θ 0).1 0 |>.1.le
    have hp1_nn : 0 ≤ witness2ProtoProb θ 1 0 := (witness2_prob_pos_lt_one θ 0).1 1 |>.1.le
    have hterm0 : witness2ProtoProb θ 0 0 * inner ℝ (witness2GradM θ) (witness2LinearMarginGrad θ 0 2 (1 / 2)) ≤
        (6 / 10 : ℝ) * ((21 / 10 : ℝ) * ‖witness2GradM θ‖) :=
      (mul_le_mul_of_nonneg_left hip02_bd hp0_nn).trans (mul_le_mul_of_nonneg_right hp0_le (by positivity))
    linarith only [mul_nonpos_of_nonneg_of_nonpos hp1_nn hip12_le, hterm0]
  set rho0 : ℝ := 908 / 1000; set c0_base : ℝ := (5924 / 10000) / (16908 / 10000)
  set c0_ex : ℝ := ((483 / 899 : ℝ) - 1 / 2) * (1968 / 10000) / (1 + 37103 / 62500 + 1968 / 10000)
  set c1_base : ℝ := (5281 / 10000) / (16177 / 10000)
  set c1_ex : ℝ := ((483 / 899 : ℝ) - 1 / 2) * (1792 / 10000) / (1 + 135617 / 250000 + 1792 / 10000)
  set L0_lo : ℝ := (1 + (637 / 1020 : ℝ) ^ 2) * (1092242 / 1000000)
  set A : ℝ := (128 * (rho0 * c0_base) + 127 * c1_base) / 256
  set B : ℝ := (128 * (rho0 * c0_ex * L0_lo + c0_base * (2 * (1 - rho0) +
      (1 + (637 / 1020 : ℝ) * (1 / 2) - rho0 * (1 + (637 / 1020) ^ 2)) * (1092242 / 1000000))) + 127 * (c1_ex * L0_lo)) / 256
  have hval : (1269 / 1900 + 63 / 12800 : ℝ) * (2034 / 1000) ≤ A * (2034 / 1000) ^ 2 + B := by dsimp [A, B, rho0, c0_base, c0_ex, c1_base, c1_ex, L0_lo]; norm_num
  have hslope : (1269 / 1900 + 63 / 12800 : ℝ) ≤ 2 * A * (2034 / 1000) := by dsimp [A, rho0, c0_base, c1_base]; norm_num
  have hA_nn : 0 ≤ A := by dsimp [A, rho0, c0_base, c1_base]; norm_num
  have hid1 : (128 * (rho0 * c0_base * ‖witness2GradM θ‖ ^ 2 + (rho0 * c0_ex * L0_lo +
        c0_base * (2 * (1 - rho0) + (1 + (637 / 1020 : ℝ) * (1 / 2) - rho0 * (1 + (637 / 1020) ^ 2)) * (1092242 / 1000000)))) +
      127 * (c1_base * ‖witness2GradM θ‖ ^ 2 + c1_ex * L0_lo) - (63 / 50 : ℝ) * ‖witness2GradM θ‖) / 256 =
      A * ‖witness2GradM θ‖ ^ 2 - (63 / 12800 : ℝ) * ‖witness2GradM θ‖ + B := by dsimp [A, B]; ring
  have hid2 : A * ‖witness2GradM θ‖ ^ 2 - (1269 / 1900 + 63 / 12800) * ‖witness2GradM θ‖ + B =
      (A * (2034 / 1000) ^ 2 - (1269 / 1900 + 63 / 12800) * (2034 / 1000) + B) +
      (‖witness2GradM θ‖ - 2034 / 1000) * (A * (‖witness2GradM θ‖ - 2034 / 1000) + (2 * A * (2034 / 1000) - (1269 / 1900 + 63 / 12800))) := by ring
  have hq_nn := mul_nonneg (sub_nonneg.mpr hgm_lo) (add_nonneg (mul_nonneg hA_nn (sub_nonneg.mpr hgm_lo)) (sub_nonneg.mpr hslope))
  linarith

lemma witness2_hcoh_sig (s : Fin 1) (θ : VanillaParams witness2Setting.model) (hcorr : witness2Arch.StageCorridor s θ)
    (_ : 0 < witness2Arch.s_pos_of s θ) (hm : witness2Arch.stageMarginObs s θ < witness2Arch.γ₀) :
    (1269 / 1000 : ℝ) ≤ inner ℝ (witness2UDir s θ) (vecMean (uniformPoolProb witness2Setting.data.n_samples) (witness2Arch.g_pool_of s θ)) := by
  have hs : s = 0 := Subsingleton.elim s 0; subst hs; have hb := witness2_cone_box_bounds hcorr.2.2
  have hnorm_pos : 0 < ‖witness2GradM θ‖ := by have h := (witness2_gradM_norm_sq_bounds hb).1; nlinarith [norm_nonneg (witness2GradM θ)]
  have hratio := witness2_gradM_pool_inner_ratio_lb hb hm
  have hfeat : witness2Arch.featProj 0 (-vanillaEuclidPoolCEGrad witness2Setting (vanillaParamsToEuclid θ)) =
      (19 / 10 : ℝ) • witness2ParamToFeat (-vanillaEuclidPoolCEGrad witness2Setting (vanillaParamsToEuclid θ)) := rfl
  rw [witness2_vecMean_g_pool_eq, hfeat]
  change (1269 / 1000 : ℝ) ≤ inner ℝ (‖witness2GradM θ‖⁻¹ • witness2ParamToFeat (witness2GradM θ))
      ((19 / 10 : ℝ) • witness2ParamToFeat (-vanillaEuclidPoolCEGrad witness2Setting (vanillaParamsToEuclid θ)))
  rw [real_inner_smul_left, real_inner_smul_right, witness2ParamToFeat_inner, ← mul_assoc, mul_comm (‖witness2GradM θ‖⁻¹) (19 / 10),
    mul_assoc, ← div_eq_inv_mul, ← mul_div_assoc, le_div_iff₀ hnorm_pos]; linarith

lemma witness2_gradM_pool_inner_lb {θ : VanillaParams witness2Setting.model}
    (hb : Witness2ConeBox θ) (hm_lt : witness2Arch.stageMarginObs 0 θ < 3 / 4) :
    (135 / 100 : ℝ) ≤ inner ℝ (witness2GradM θ) (-vanillaEuclidPoolCEGrad witness2Setting (vanillaParamsToEuclid θ)) := by
  have hgm_lo : (2034 / 1000 : ℝ) ≤ ‖witness2GradM θ‖ := le_of_sq_le_sq (by linarith [(witness2_gradM_norm_sq_bounds hb).1]) (norm_nonneg _)
  have hratio := witness2_gradM_pool_inner_ratio_lb hb hm_lt; linarith

end
end
end Paper.CoherentFitting
