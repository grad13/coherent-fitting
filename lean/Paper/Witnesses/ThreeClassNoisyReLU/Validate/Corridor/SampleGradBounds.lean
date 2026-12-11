module

public import Paper.Witnesses.ThreeClassNoisyReLU.Validate.Corridor.BackpropUnpacking
public import Paper.Derived.CorridorSupBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.ThreeClassNoisyReLU.Validate.Corridor.SampleGradBounds — Corridor Box, Sample-Grad & Margin-Drift Bounds

Extracts the updated 13-coordinate box `W2Box` from `witness2InBoxCone`, establishes softmax
probability and per-sample gradient norm bounds (`≤ 17 / 10`), 1-step segment box bounds
(`w2_seg_coords`), and proves `witness2_G_corridor_sup_le`, `witness2_kappa_hit_sup_le`,
and `witness2_kappa_pre_sup_le`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Box-Cone Extraction, Exp/Softmax & Norm Helpers -/

/-- Explicit 13-coordinate box intervals unpacked from `witness2InBoxCone`. -/
structure W2Box (θ : VanillaParams witness2Setting.model) : Prop where
  hW0 : ∀ j : Fin 2, 61 / 250 ≤ (θ 0).W j 0 ∧ (θ 0).W j 0 ≤ 329 / 1000
  hb0 : ∀ j : Fin 2, 243 / 1000 ≤ (θ 0).b j ∧ (θ 0).b j ≤ 187 / 500
  hW1_0 : ∀ j : Fin 2, 493 / 1000 ≤ (θ 1).W 0 j ∧ (θ 1).W 0 j ≤ 59 / 100
  hW1_1 : ∀ j : Fin 2, -309 / 1000 ≤ (θ 1).W 1 j ∧ (θ 1).W 1 j ≤ -123 / 500
  hW1_2 : ∀ j : Fin 2, -19 / 500 ≤ (θ 1).W 2 j ∧ (θ 1).W 2 j ≤ 1 / 100
  hb1_0 : -3 / 250 ≤ (θ 1).b 0 ∧ (θ 1).b 0 ≤ 39 / 250
  hb1_1 : -51 / 500 ≤ (θ 1).b 1 ∧ (θ 1).b 1 ≤ 3 / 500
  hb1_2 : -533 / 500 ≤ (θ 1).b 2 ∧ (θ 1).b 2 ≤ -491 / 500

lemma w2_box_of_inBoxCone {θ : VanillaParams witness2Setting.model}
    (hcone : witness2InBoxCone θ) : W2Box θ := by
  have hc := witness2_inBoxCone_coord θ hcone
  refine ⟨fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, fun j => ?_, hc 10, hc 11, hc 12⟩ <;>
    fin_cases j <;> [exact hc 0; exact hc 1; exact hc 2; exact hc 3;
      exact hc 4; exact hc 5; exact hc 6; exact hc 7; exact hc 8; exact hc 9]

lemma w2_box_readoutDiff {θ : VanillaParams witness2Setting.model} (hb : W2Box θ) (j : Fin 2) :
    (739 / 1000 ≤ witness2ReadoutDiff θ 0 1 j ∧ witness2ReadoutDiff θ 0 1 j ≤ 899 / 1000) ∧
    (483 / 1000 ≤ witness2ReadoutDiff θ 0 2 j ∧ witness2ReadoutDiff θ 0 2 j ≤ 157 / 250) ∧
    (-319 / 1000 ≤ witness2ReadoutDiff θ 1 2 j ∧ witness2ReadoutDiff θ 1 2 j ≤ -26 / 125) := by
  have h0 := hb.hW1_0 j; have h1 := hb.hW1_1 j; have h2 := hb.hW1_2 j; dsimp [witness2ReadoutDiff]
  exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩

lemma w2_box_protoZ0 {θ : VanillaParams witness2Setting.model} (hb : W2Box θ) (j : Fin 2) :
    (73 / 200 ≤ witness2ProtoZ0 θ j 0 ∧ witness2ProtoZ0 θ j 0 ≤ 1077 / 2000) ∧
    (213 / 500 ≤ witness2ProtoZ0 θ j 1 ∧ witness2ProtoZ0 θ j 1 ≤ 2483 / 4000) ∧
    witness2ProtoZ0 θ j 2 = witness2ProtoZ0 θ j 0 := by
  have hw := hb.hW0 j; have hb0 := hb.hb0 j; dsimp [witness2ProtoZ0, witness2ProtoX]
  exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, rfl⟩

lemma w2_box_protoZ0_pos {θ : VanillaParams witness2Setting.model}
    (hb : W2Box θ) (j : Fin 2) (p : Fin 3) : 0 < witness2ProtoZ0 θ j p := by
  have hz := w2_box_protoZ0 hb j
  fin_cases p <;> dsimp <;> [linarith [hz.1.1]; linarith [hz.2.1.1]; (rw [hz.2.2]; linarith [hz.1.1])]

private lemma w2_box_protoMargin {θ : VanillaParams witness2Setting.model} (hb : W2Box θ) :
    (1 / 2 ≤ witness2ProtoMargin θ 0 1 0 ∧ witness2ProtoMargin θ 0 1 0 ≤ 123 / 100) ∧
    (59 / 100 ≤ witness2ProtoMargin θ 0 1 1 ∧ witness2ProtoMargin θ 0 1 1 ≤ 138 / 100) ∧
    (32 / 25 ≤ witness2ProtoMargin θ 0 2 0 ∧ witness2ProtoMargin θ 0 2 0 ≤ 19 / 10) ∧
    (67 / 50 ≤ witness2ProtoMargin θ 0 2 1 ∧ witness2ProtoMargin θ 0 2 1 ≤ 201 / 100) := by
  have hd0 := w2_box_readoutDiff hb 0; have hd1 := w2_box_readoutDiff hb 1
  have hz0 := w2_box_protoZ0 hb 0; have hz1 := w2_box_protoZ0 hb 1
  have hb10 := hb.hb1_0; have hb11 := hb.hb1_1; have hb12 := hb.hb1_2
  dsimp [witness2ProtoMargin]; exact ⟨⟨by nlinarith, by nlinarith⟩, ⟨by nlinarith, by nlinarith⟩, ⟨by nlinarith, by nlinarith⟩, ⟨by nlinarith, by nlinarith⟩⟩

lemma w2_sum_fin13 (f : Fin 13 → ℝ) :
    ∑ k : Fin 13, f k = f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8 + f 9 + f 10 + f 11 + f 12 := by
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Fin.isValue]; norm_num; ring

lemma w2_euclidMiniBatchCEGrad_eq_avg
    (B : Fin 64 → Fin 256) (v : VanillaParamSpace witness2Setting.model) :
    vanillaEuclidMiniBatchCEGrad witness2Setting B v =
      (64 : ℝ)⁻¹ • ∑ m : Fin 64,
        vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) (euclidToVanillaParams v)) := by
  ext ⟨i, s⟩
  have h1 : vanillaEuclidMiniBatchCEGrad witness2Setting B v ⟨i, s⟩ =
      (64 : ℝ)⁻¹ * ∑ m : Fin 64, vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) (euclidToVanillaParams v)) ⟨i, s⟩ := by
    unfold vanillaEuclidMiniBatchCEGrad vanillaMiniBatchCEGrad; cases s <;> rfl
  rw [h1, PiLp.smul_apply, euclid_sum_apply, smul_eq_mul]

lemma w2_norm_le_of_coord (v : VanillaParamSpace witness2Setting.model) {C : ℝ}
    (hC : 0 ≤ C) (hv : ∀ k : Fin 13, |v (witness2ConeIdx k)| ≤ C) : ‖v‖ ≤ 4 * C := by
  rw [← sq_le_sq₀ (norm_nonneg _) (by positivity), witness2_euclid_norm_sq_eq]
  have hsq : ∀ k : Fin 13, (v (witness2ConeIdx k)) ^ 2 ≤ C ^ 2 := fun k => by
    rw [← sq_abs (v (witness2ConeIdx k))]; exact pow_le_pow_left₀ (abs_nonneg _) (hv k) 2
  calc ∑ k : Fin 13, (v (witness2ConeIdx k)) ^ 2 ≤ ∑ _k : Fin 13, C ^ 2 := Finset.sum_le_sum fun k _ => hsq k
    _ = 13 * C ^ 2 := by simp
    _ ≤ (4 * C) ^ 2 := by nlinarith

private lemma w2_lcg_norm_sq_le (θ : VanillaParams witness2Setting.model) (α : Fin 3 → ℝ)
    {x S X Z Cα : ℝ} (hS_nn : 0 ≤ S) (_hX_nn : 0 ≤ X) (hx : |x| ≤ X)
    (hS : ∀ j : Fin 2, |∑ c : Fin 3, α c * (θ 1).W c j| ≤ S)
    (hz : ∀ j : Fin 2, |(θ 0).W j 0 * x + (θ 0).b j| ≤ Z)
    (hα : α 0 ^ 2 + α 1 ^ 2 + α 2 ^ 2 ≤ Cα) :
    ‖witness2LinearComboGrad θ x α‖ ^ 2 ≤ 2 * (S * X) ^ 2 + 2 * S ^ 2 + Cα * (2 * Z ^ 2 + 1) := by
  rw [witness2_euclid_norm_sq_eq, w2_sum_fin13]
  have hSx : ∀ j : Fin 2, ((∑ c : Fin 3, α c * (θ 1).W c j) * x) ^ 2 ≤ (S * X) ^ 2 := fun j => by
    rw [← sq_abs ((∑ c : Fin 3, α c * (θ 1).W c j) * x), abs_mul]
    exact pow_le_pow_left₀ (mul_nonneg (abs_nonneg _) (abs_nonneg _)) (mul_le_mul (hS j) hx (abs_nonneg x) hS_nn) 2
  have hS2 : ∀ j : Fin 2, (∑ c : Fin 3, α c * (θ 1).W c j) ^ 2 ≤ S ^ 2 := fun j => by
    rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hS j) 2
  have hαz : ∀ (c : Fin 3) (j : Fin 2), (α c * ((θ 0).W j 0 * x + (θ 0).b j)) ^ 2 ≤ α c ^ 2 * Z ^ 2 := fun c j => by
    rw [mul_pow, ← sq_abs ((θ 0).W j 0 * x + (θ 0).b j)]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) (hz j) 2) (sq_nonneg _)
  have hCα := mul_le_mul_of_nonneg_right hα (by positivity : 0 ≤ 2 * Z ^ 2 + 1)
  dsimp [witness2ConeIdx, witness2LinearComboGrad]
  have ha0 := hSx 0; have ha1 := hSx 1; have hb0 := hS2 0; have hb1 := hS2 1
  have hz00 := hαz 0 0; have hz01 := hαz 0 1; have hz10 := hαz 1 0
  have hz11 := hαz 1 1; have hz20 := hαz 2 0; have hz21 := hαz 2 1
  linarith

private lemma w2_exp_ge_taylor5 {x : ℝ} (hx : 0 ≤ x) :
    1 + x + x ^ 2 / 2 + x ^ 3 / 6 + x ^ 4 / 24 ≤ Real.exp x := by
  have hs := Real.sum_le_exp_of_nonneg hx 5
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_one] at hs
  norm_num [Nat.factorial] at hs; linarith

private lemma w2_protoProb_ratio (θ : VanillaParams witness2Setting.model) (p : Fin 3) :
    let a := Real.exp (-witness2ProtoMargin θ 0 1 p)
    let b := Real.exp (-witness2ProtoMargin θ 0 2 p)
    witness2ProtoProb θ 0 p = (1 + a + b)⁻¹ ∧
    witness2ProtoProb θ 1 p = a * (1 + a + b)⁻¹ ∧
    witness2ProtoProb θ 2 p = b * (1 + a + b)⁻¹ := by
  intro a b
  have hm10 : witness2ProtoMargin θ 1 0 p = -witness2ProtoMargin θ 0 1 p := by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
  have hm20 : witness2ProtoMargin θ 2 0 p = -witness2ProtoMargin θ 0 2 p := by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
  have hm00 : witness2ProtoMargin θ 0 0 p = 0 := by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
  have hp0 : witness2ProtoProb θ 0 p = (1 + a + b)⁻¹ := by
    dsimp [witness2ProtoProb]; rw [Fin.sum_univ_three, hm00, Real.exp_zero, hm10, hm20]
  have hratio : ∀ c : Fin 3, witness2ProtoProb θ c p = Real.exp (-witness2ProtoMargin θ 0 c p) * (1 + a + b)⁻¹ := fun c => by
    have hm : ∀ k : Fin 3, witness2ProtoMargin θ k c p = witness2ProtoMargin θ k 0 p - witness2ProtoMargin θ c 0 p := fun k => by
      dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
    dsimp [witness2ProtoProb]; simp_rw [hm, Real.exp_sub, ← Finset.sum_div, inv_div]
    rw [Fin.sum_univ_three, hm00, Real.exp_zero, hm10, hm20]
    change Real.exp (witness2ProtoMargin θ c 0 p) / (1 + a + b) = _
    rw [div_eq_mul_inv]; congr 2; dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
  exact ⟨hp0, hratio 1, hratio 2⟩

private lemma w2_rat_monotone_combo {a b a_hi b_hi c1 c2 : ℝ}
    (ha0 : 0 ≤ a) (ha : a ≤ a_hi) (ha1 : a_hi ≤ 1) (hb0 : 0 ≤ b) (hb : b ≤ b_hi)
    (hc2 : 0 ≤ c2) (hc12 : c2 ≤ c1) (hc_dom : c1 - c2 ≤ c2) :
    (c1 * a + c2 * b) / (1 + a + b) ≤ (c1 * a_hi + c2 * b_hi) / (1 + a_hi + b_hi) := by
  have ha_hi0 : 0 ≤ a_hi := ha0.trans ha
  have hb_hi0 : 0 ≤ b_hi := hb0.trans hb
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  have hid : (c1 * a_hi + c2 * b_hi) * (1 + a + b) - (c1 * a + c2 * b) * (1 + a_hi + b_hi) =
      (a_hi - a) * (c1 + (c1 - c2) * b) + (b_hi - b) * (c2 - (c1 - c2) * a) := by ring
  have h1 : 0 ≤ (a_hi - a) * (c1 + (c1 - c2) * b) := mul_nonneg (by linarith) (by nlinarith)
  have h2 : 0 ≤ (b_hi - b) * (c2 - (c1 - c2) * a) := mul_nonneg (by linarith) (by nlinarith)
  linarith

private lemma w2_box_prob_bounds {θ : VanillaParams witness2Setting.model} (hb : W2Box θ) :
    (witness2ProtoProb θ 0 2 ≤ 701 / 1000 ∧ 529 / 1000 ≤ witness2ProtoProb θ 0 2 ∧
     184 / 1000 ≤ witness2ProtoProb θ 1 2 ∧ witness2ProtoNoisyQ θ 2 ≤ 926 / 1000) ∧
    (witness2ProtoQ θ 0 ≤ 471 / 1000 ∧
     |∑ c : Fin 3, witness2ProtoCEOutGrad θ 0 c * (θ 1).W c 0| ≤ 383 / 1000 ∧
     |∑ c : Fin 3, witness2ProtoCEOutGrad θ 0 c * (θ 1).W c 1| ≤ 383 / 1000 ∧
     2 * witness2ProtoProb θ 1 0 + witness2ProtoProb θ 2 0 ≤ 4 / 5) ∧
    (witness2ProtoQ θ 1 ≤ 451 / 1000 ∧
     |∑ c : Fin 3, witness2ProtoCEOutGrad θ 1 c * (θ 1).W c 0| ≤ 366 / 1000 ∧
     |∑ c : Fin 3, witness2ProtoCEOutGrad θ 1 c * (θ 1).W c 1| ≤ 366 / 1000 ∧
     2 * witness2ProtoProb θ 1 1 + witness2ProtoProb θ 2 1 ≤ 765 / 1000) := by
  have hm := w2_box_protoMargin hb
  have hexp_3_100 : Real.exp (3 / 100 : ℝ) ≤ 100 / 97 := by
    have h := Real.add_one_le_exp (-3 / 100 : ℝ); rw [show (-3 / 100 : ℝ) = -(3 / 100 : ℝ) by ring, Real.exp_neg] at h
    have hinv := inv_anti₀ (by norm_num : (0 : ℝ) < 97 / 100) (by linarith : (97 / 100 : ℝ) ≤ (Real.exp (3 / 100 : ℝ))⁻¹)
    rw [inv_inv] at hinv; exact hinv.trans_eq (by norm_num)
  have he123 : Real.exp (123 / 100 : ℝ) ≤ 343 / 100 := by
    rw [show (123 / 100 : ℝ) = 3 / 5 + 3 / 5 + 3 / 100 by norm_num, Real.exp_add, Real.exp_add]
    exact (mul_le_mul (mul_le_mul witness_exp_3_5_bounds.2 witness_exp_3_5_bounds.2
      (Real.exp_pos _).le (by norm_num)) hexp_3_100 (Real.exp_pos _).le (by norm_num)).trans (by norm_num)
  have he190 : Real.exp (19 / 10 : ℝ) ≤ 37 / 5 := by
    calc Real.exp (19 / 10 : ℝ) ≤ Real.exp ((2 : ℕ) * (1 : ℝ)) := Real.exp_le_exp.mpr (by norm_num)
      _ = (Real.exp 1) ^ 2 := Real.exp_nat_mul 1 2
      _ ≤ (2719 / 1000 : ℝ) ^ 2 := pow_le_pow_left₀ (Real.exp_pos 1).le witness_exp1_tight.2 2
      _ ≤ 37 / 5 := by norm_num
  have he140 : Real.exp (7 / 5 : ℝ) ≤ 124 / 25 := by
    calc Real.exp (7 / 5 : ℝ) ≤ Real.exp (1 + 3 / 5 : ℝ) := Real.exp_le_exp.mpr (by norm_num)
      _ = Real.exp 1 * Real.exp (3 / 5 : ℝ) := Real.exp_add _ _
      _ ≤ (2719 / 1000 : ℝ) * (1823 / 1000) := mul_le_mul witness_exp1_tight.2 witness_exp_3_5_bounds.2 (Real.exp_pos _).le (by norm_num)
      _ ≤ 124 / 25 := by norm_num
  have he_lb : ∀ {x y : ℝ}, 0 ≤ x → x ≤ y → 1 + x + x ^ 2 / 2 + x ^ 3 / 6 + x ^ 4 / 24 ≤ Real.exp y :=
    fun hx hxy => (w2_exp_ge_taylor5 hx).trans (Real.exp_le_exp.mpr hxy)
  have hS_clean : ∀ (p : Fin 3) (a_hi b_hi Q_ub S_ub T_ub : ℝ),
      Real.exp (-witness2ProtoMargin θ 0 1 p) ≤ a_hi → a_hi ≤ 1 → Real.exp (-witness2ProtoMargin θ 0 2 p) ≤ b_hi →
      (a_hi + b_hi) / (1 + a_hi + b_hi) ≤ Q_ub → (a_hi * (899 / 1000) + b_hi * (157 / 250)) / (1 + a_hi + b_hi) ≤ S_ub →
      (2 * a_hi + b_hi) / (1 + a_hi + b_hi) ≤ T_ub → p.val ≠ 2 →
      witness2ProtoQ θ p ≤ Q_ub ∧ |∑ c : Fin 3, witness2ProtoCEOutGrad θ p c * (θ 1).W c 0| ≤ S_ub ∧
      |∑ c : Fin 3, witness2ProtoCEOutGrad θ p c * (θ 1).W c 1| ≤ S_ub ∧ 2 * witness2ProtoProb θ 1 p + witness2ProtoProb θ 2 p ≤ T_ub := by
    intro p a_hi b_hi Q_ub S_ub T_ub ha_hi ha1 hb_hi hQ hS hT hp2
    obtain ⟨_, hr1, hr2⟩ := w2_protoProb_ratio θ p
    set a := Real.exp (-witness2ProtoMargin θ 0 1 p); set b := Real.exp (-witness2ProtoMargin θ 0 2 p)
    have ha0 := (Real.exp_pos (-witness2ProtoMargin θ 0 1 p)).le; have hb0 := (Real.exp_pos (-witness2ProtoMargin θ 0 2 p)).le
    have hq_eq : witness2ProtoQ θ p = (1 * a + 1 * b) / (1 + a + b) := by dsimp [witness2ProtoQ]; rw [hr1, hr2]; ring
    have htp_eq : 2 * witness2ProtoProb θ 1 p + witness2ProtoProb θ 2 p = (2 * a + 1 * b) / (1 + a + b) := by rw [hr1, hr2]; ring
    have hS_j : ∀ j : Fin 2, |∑ c : Fin 3, witness2ProtoCEOutGrad θ p c * (θ 1).W c j| ≤ S_ub := fun j => by
      have hd := w2_box_readoutDiff hb j; rw [Fin.sum_univ_three]; dsimp [witness2ProtoCEOutGrad]; simp only [hp2, ↓reduceIte]
      have hsum_eq : -witness2ProtoQ θ p * (θ 1).W 0 j + witness2ProtoProb θ 1 p * (θ 1).W 1 j +
          witness2ProtoProb θ 2 p * (θ 1).W 2 j = -(witness2ProtoProb θ 1 p * witness2ReadoutDiff θ 0 1 j +
            witness2ProtoProb θ 2 p * witness2ReadoutDiff θ 0 2 j) := by dsimp [witness2ProtoQ, witness2ReadoutDiff]; ring
      have hp1_nn := (witness2_prob_pos_lt_one θ p).1 1 |>.1.le; have hp2_nn := (witness2_prob_pos_lt_one θ p).1 2 |>.1.le
      rw [hsum_eq, abs_neg, abs_of_nonneg (by nlinarith [hd.1.1, hd.2.1.1])]
      have hsub_ub : witness2ProtoProb θ 1 p * witness2ReadoutDiff θ 0 1 j +
          witness2ProtoProb θ 2 p * witness2ReadoutDiff θ 0 2 j ≤ ((899 / 1000 : ℝ) * a + (157 / 250) * b) / (1 + a + b) := by
        rw [hr1, hr2, show a * (1 + a + b)⁻¹ * witness2ReadoutDiff θ 0 1 j + b * (1 + a + b)⁻¹ * witness2ReadoutDiff θ 0 2 j =
            (witness2ReadoutDiff θ 0 1 j * a + witness2ReadoutDiff θ 0 2 j * b) / (1 + a + b) by ring]
        exact div_le_div_of_nonneg_right (by nlinarith [hd.1.2, hd.2.1.2]) (by positivity)
      exact hsub_ub.trans ((w2_rat_monotone_combo ha0 ha_hi ha1 hb0 hb_hi (by norm_num) (by norm_num) (by norm_num)).trans
        (by rw [mul_comm (899 / 1000 : ℝ) a_hi, mul_comm (157 / 250 : ℝ) b_hi]; exact hS))
    exact ⟨(hq_eq ▸ w2_rat_monotone_combo ha0 ha_hi ha1 hb0 hb_hi zero_le_one le_rfl (by norm_num)).trans (by simpa using hQ),
      hS_j 0, hS_j 1,
      (htp_eq ▸ w2_rat_monotone_combo ha0 ha_hi ha1 hb0 hb_hi zero_le_one (by norm_num) (by norm_num)).trans (by simpa using hT)⟩
  have hm01_eq : witness2ProtoMargin θ 0 1 2 = witness2ProtoMargin θ 0 1 0 := by
    have hz0 := (w2_box_protoZ0 hb 0).2.2; have hz1 := (w2_box_protoZ0 hb 1).2.2; dsimp [witness2ProtoMargin]; rw [hz0, hz1]
  have hm02_eq : witness2ProtoMargin θ 0 2 2 = witness2ProtoMargin θ 0 2 0 := by
    have hz0 := (w2_box_protoZ0 hb 0).2.2; have hz1 := (w2_box_protoZ0 hb 1).2.2; dsimp [witness2ProtoMargin]; rw [hz0, hz1]
  have ha0_ub : Real.exp (-witness2ProtoMargin θ 0 1 0) ≤ 1000 / 1648 := by
    rw [Real.exp_neg]; exact (inv_anti₀ (by norm_num) ((by norm_num : (1648 / 1000 : ℝ) ≤ _).trans (he_lb (by norm_num) hm.1.1))).trans (by norm_num)
  have hb0_ub : Real.exp (-witness2ProtoMargin θ 0 2 0) ≤ 100 / 356 := by
    rw [Real.exp_neg]; exact (inv_anti₀ (by norm_num) ((by norm_num : (356 / 100 : ℝ) ≤ _).trans (he_lb (by norm_num) hm.2.2.1.1))).trans (by norm_num)
  have ha1_ub : Real.exp (-witness2ProtoMargin θ 0 1 1) ≤ 1000 / 1803 := by
    rw [Real.exp_neg]; exact (inv_anti₀ (by norm_num) ((by norm_num : (1803 / 1000 : ℝ) ≤ _).trans (he_lb (by norm_num) hm.2.1.1))).trans (by norm_num)
  have hb1_ub : Real.exp (-witness2ProtoMargin θ 0 2 1) ≤ 100 / 377 := by
    rw [Real.exp_neg]; exact (inv_anti₀ (by norm_num) ((by norm_num : (377 / 100 : ℝ) ≤ _).trans (he_lb (by norm_num) hm.2.2.2.1))).trans (by norm_num)
  refine ⟨?_, hS_clean 0 (1000 / 1648) (100 / 356) (471 / 1000) (383 / 1000) (4 / 5) ha0_ub (by norm_num) hb0_ub (by norm_num) (by norm_num) (by norm_num) (by decide),
    hS_clean 1 (1000 / 1803) (100 / 377) (451 / 1000) (366 / 1000) (765 / 1000) ha1_ub (by norm_num) hb1_ub (by norm_num) (by norm_num) (by norm_num) (by decide)⟩
  obtain ⟨hr0, _, _⟩ := w2_protoProb_ratio θ 2
  have ha2_lb : 100 / 343 ≤ Real.exp (-witness2ProtoMargin θ 0 1 2) := by
    rw [Real.exp_neg, hm01_eq]; exact (by norm_num : (100 / 343 : ℝ) ≤ (343 / 100)⁻¹).trans (inv_anti₀ (Real.exp_pos _) ((Real.exp_le_exp.mpr hm.1.2).trans he123))
  have hb2_lb : 5 / 37 ≤ Real.exp (-witness2ProtoMargin θ 0 2 2) := by
    rw [Real.exp_neg, hm02_eq]; exact (by norm_num : (5 / 37 : ℝ) ≤ (37 / 5)⁻¹).trans (inv_anti₀ (Real.exp_pos _) ((Real.exp_le_exp.mpr hm.2.2.1.2).trans he190))
  have hp0_ub : witness2ProtoProb θ 0 2 ≤ 701 / 1000 := by
    rw [hr0]
    exact (inv_anti₀ (by norm_num : (0 : ℝ) < 1 + 100 / 343 + 5 / 37)
      (by linarith : (1 + 100 / 343 + 5 / 37 : ℝ) ≤ 1 + Real.exp (-witness2ProtoMargin θ 0 1 2) + Real.exp (-witness2ProtoMargin θ 0 2 2))).trans (by norm_num)
  have hp0_lb : 529 / 1000 ≤ witness2ProtoProb θ 0 2 := by
    rw [hr0, hm01_eq, hm02_eq]; exact (by norm_num : (529 / 1000 : ℝ) ≤ (1 + 1000 / 1648 + 100 / 356)⁻¹).trans (inv_anti₀ (by positivity) (by linarith))
  have hp1_lb : 184 / 1000 ≤ witness2ProtoProb θ 1 2 := by
    have hm21 : witness2ProtoMargin θ 2 1 2 = witness2ProtoMargin θ 0 1 2 - witness2ProtoMargin θ 0 2 2 := by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
    have hm11 : witness2ProtoMargin θ 1 1 2 = 0 := by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
    dsimp [witness2ProtoProb]; rw [Fin.sum_univ_three, hm11, Real.exp_zero, hm21, hm01_eq, hm02_eq]
    have he01 : Real.exp (witness2ProtoMargin θ 0 1 0) ≤ 343 / 100 := (Real.exp_le_exp.mpr hm.1.2).trans he123
    have he21 : Real.exp (witness2ProtoMargin θ 0 1 0 - witness2ProtoMargin θ 0 2 0) ≤ 1 := Real.exp_le_one_iff.mpr (by linarith [hm.1.2, hm.2.2.1.1])
    exact (by norm_num : (184 / 1000 : ℝ) ≤ (343 / 100 + 1 + 1)⁻¹).trans (inv_anti₀ (by positivity) (by linarith))
  have hp2_lb : (1 / (1 + 37 / 5 + 124 / 25 : ℝ)) ≤ witness2ProtoProb θ 2 2 := by
    have hm12 : witness2ProtoMargin θ 1 2 2 = witness2ProtoMargin θ 0 2 2 - witness2ProtoMargin θ 0 1 2 := by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
    have hm22 : witness2ProtoMargin θ 2 2 2 = 0 := by dsimp [witness2ProtoMargin, witness2ReadoutDiff]; ring
    dsimp [witness2ProtoProb]; rw [Fin.sum_univ_three, hm22, Real.exp_zero, hm12, hm01_eq, hm02_eq]
    have he02 : Real.exp (witness2ProtoMargin θ 0 2 0) ≤ 37 / 5 := (Real.exp_le_exp.mpr hm.2.2.1.2).trans he190
    have he12 : Real.exp (witness2ProtoMargin θ 0 2 0 - witness2ProtoMargin θ 0 1 0) ≤ 124 / 25 :=
      (Real.exp_le_exp.mpr (by linarith [hm.1.1, hm.2.2.1.2])).trans he140
    rw [one_div]; exact inv_anti₀ (by positivity) (by linarith)
  exact ⟨hp0_ub, hp0_lb, hp1_lb, by have := witness2_prob_sum_one θ 2; dsimp [witness2ProtoNoisyQ]; linarith⟩

/-! ## Section 2: `G_corridor_sup`, Segment Coordinates, `κ_hit_sup`, `κ_pre_sup` -/

private lemma w2_box_sampleGrad_norm_sq_p2 {θ : VanillaParams witness2Setting.model}
    (hb : W2Box θ)
    (hbp : witness2ProtoProb θ 0 2 ≤ 701 / 1000 ∧ 529 / 1000 ≤ witness2ProtoProb θ 0 2 ∧
      184 / 1000 ≤ witness2ProtoProb θ 1 2 ∧ witness2ProtoNoisyQ θ 2 ≤ 926 / 1000) :
    ‖witness2LinearComboGrad θ (witness2ProtoX 2 0) (witness2ProtoCEOutGrad θ 2)‖ ^ 2 ≤ (17 / 10 : ℝ) ^ 2 := by
  have hz0 := w2_box_protoZ0 hb 0; have hz1 := w2_box_protoZ0 hb 1
  have hα : witness2ProtoCEOutGrad θ 2 0 ^ 2 + witness2ProtoCEOutGrad θ 2 1 ^ 2 +
      witness2ProtoCEOutGrad θ 2 2 ^ 2 ≤ 1521 / 1000 := by
    dsimp [witness2ProtoCEOutGrad, witness2ProtoNoisyQ]
    have hsum_sq : witness2ProtoProb θ 0 2 ^ 2 + witness2ProtoProb θ 1 2 ^ 2 + (-(witness2ProtoProb θ 0 2 + witness2ProtoProb θ 1 2)) ^ 2 =
        2 * (witness2ProtoNoisyQ θ 2) ^ 2 - 2 * witness2ProtoProb θ 0 2 * witness2ProtoProb θ 1 2 := by dsimp [witness2ProtoNoisyQ]; ring
    have hnq_nn : 0 ≤ witness2ProtoNoisyQ θ 2 := (witness2_prob_pos_lt_one θ 2).2.2.1.le
    have h1 : (witness2ProtoNoisyQ θ 2) ^ 2 ≤ (926 / 1000 : ℝ) ^ 2 := pow_le_pow_left₀ hnq_nn hbp.2.2.2 2
    have h2 : (529 / 1000 : ℝ) * (184 / 1000) ≤ witness2ProtoProb θ 0 2 * witness2ProtoProb θ 1 2 :=
      mul_le_mul hbp.2.1 hbp.2.2.1 (by norm_num) (by linarith [hbp.2.1])
    rw [hsum_sq]; linarith
  have hS : ∀ j : Fin 2, |∑ c : Fin 3, witness2ProtoCEOutGrad θ 2 c * (θ 1).W c j| ≤ 402 / 1000 := fun j => by
    have hd := w2_box_readoutDiff hb j; rw [Fin.sum_univ_three]
    dsimp [witness2ProtoCEOutGrad, witness2ProtoNoisyQ]
    have hsum_eq : witness2ProtoProb θ 0 2 * (θ 1).W 0 j + witness2ProtoProb θ 1 2 * (θ 1).W 1 j +
        -(witness2ProtoProb θ 0 2 + witness2ProtoProb θ 1 2) * (θ 1).W 2 j =
        witness2ProtoProb θ 0 2 * witness2ReadoutDiff θ 0 2 j + witness2ProtoProb θ 1 2 * witness2ReadoutDiff θ 1 2 j := by
      dsimp [witness2ReadoutDiff]; ring
    have hp0_nn := (witness2_prob_pos_lt_one θ 2).1 0 |>.1.le; have hp1_nn := (witness2_prob_pos_lt_one θ 2).1 1 |>.1.le
    have hp1_ub : witness2ProtoProb θ 1 2 ≤ 397 / 1000 := by
      dsimp [witness2ProtoNoisyQ] at hbp; linarith [hbp.2.1, hbp.2.2.2]
    rw [hsum_eq, abs_le]; constructor
    · have h_nn : 0 ≤ witness2ProtoProb θ 0 2 * witness2ReadoutDiff θ 0 2 j +
          witness2ProtoProb θ 1 2 * witness2ReadoutDiff θ 1 2 j := by
        nlinarith [hd.2.1.1, hd.2.2.1, hbp.2.1, hp1_ub]
      linarith
    · have h_ub : witness2ProtoProb θ 0 2 * witness2ReadoutDiff θ 0 2 j +
          witness2ProtoProb θ 1 2 * witness2ReadoutDiff θ 1 2 j ≤
          (701 / 1000 : ℝ) * (157 / 250) + (184 / 1000) * (-26 / 125) := by
        nlinarith [hd.2.1.2, hd.2.2.2, hbp.1, hbp.2.2.1, hp0_nn, hp1_nn]
      linarith
  have hz2 : ∀ j : Fin 2, |(θ 0).W j 0 * witness2ProtoX 2 0 + (θ 0).b j| ≤ 1077 / 2000 := fun j => by
    rcases witness_fin2_cases j with rfl | rfl
    · change |witness2ProtoZ0 θ 0 2| ≤ _; rw [hz0.2.2, abs_le]; exact ⟨by linarith [hz0.1.1], hz0.1.2⟩
    · change |witness2ProtoZ0 θ 1 2| ≤ _; rw [hz1.2.2, abs_le]; exact ⟨by linarith [hz1.1.1], hz1.1.2⟩
  exact (w2_lcg_norm_sq_le θ (witness2ProtoCEOutGrad θ 2) (X := 1 / 2) (S := 402 / 1000) (Z := 1077 / 2000) (Cα := 1521 / 1000)
    (by norm_num) (by norm_num) (by dsimp [witness2ProtoX]; norm_num) hS hz2 hα).trans (by norm_num)

lemma w2_box_sampleGrad_norm_le {θ : VanillaParams witness2Setting.model}
    (hb : W2Box θ) (u : Fin 256) :
    ‖vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ)‖ ≤ 17 / 10 := by
  have hp_bd := w2_box_prob_bounds hb
  rw [witness2_sampleCEGrad_eq θ u (fun j => w2_box_protoZ0_pos hb j (witness2Proto u)),
    ← sq_le_sq₀ (norm_nonneg _) (by norm_num)]
  have hz0 := w2_box_protoZ0 hb 0; have hz1 := w2_box_protoZ0 hb 1
  generalize witness2Proto u = p; fin_cases p
  · have hbp := hp_bd.2.1
    have hα : witness2ProtoCEOutGrad θ 0 0 ^ 2 + witness2ProtoCEOutGrad θ 0 1 ^ 2 +
        witness2ProtoCEOutGrad θ 0 2 ^ 2 ≤ 2 * (471 / 1000 : ℝ) ^ 2 := by
      dsimp [witness2ProtoCEOutGrad, witness2ProtoQ]
      have hq : witness2ProtoProb θ 1 0 + witness2ProtoProb θ 2 0 ≤ 471 / 1000 := hbp.1
      have h1 := (witness2_prob_pos_lt_one θ 0).1 1 |>.1; have h2 := (witness2_prob_pos_lt_one θ 0).1 2 |>.1; nlinarith [hq]
    exact (w2_lcg_norm_sq_le θ (witness2ProtoCEOutGrad θ 0) (X := 1 / 2) (S := 383 / 1000) (Z := 1077 / 2000)
      (by norm_num) (by norm_num) (by dsimp [witness2ProtoX]; norm_num)
      (fun j => by fin_cases j <;> [exact hbp.2.1; exact hbp.2.2.1])
      (fun j => by change |witness2ProtoZ0 θ j 0| ≤ 1077 / 2000; rw [abs_le]; constructor <;> fin_cases j <;> dsimp <;> linarith [hz0.1.1, hz0.1.2, hz1.1.1, hz1.1.2]) hα).trans (by norm_num)
  · have hbp := hp_bd.2.2
    have hα : witness2ProtoCEOutGrad θ 1 0 ^ 2 + witness2ProtoCEOutGrad θ 1 1 ^ 2 +
        witness2ProtoCEOutGrad θ 1 2 ^ 2 ≤ 2 * (451 / 1000 : ℝ) ^ 2 := by
      dsimp [witness2ProtoCEOutGrad, witness2ProtoQ]
      have hq : witness2ProtoProb θ 1 1 + witness2ProtoProb θ 2 1 ≤ 451 / 1000 := hbp.1
      have h1 := (witness2_prob_pos_lt_one θ 1).1 1 |>.1; have h2 := (witness2_prob_pos_lt_one θ 1).1 2 |>.1; nlinarith [hq]
    exact (w2_lcg_norm_sq_le θ (witness2ProtoCEOutGrad θ 1) (X := 3 / 4) (S := 366 / 1000) (Z := 2483 / 4000)
      (by norm_num) (by norm_num) (by dsimp [witness2ProtoX]; norm_num)
      (fun j => by fin_cases j <;> [exact hbp.2.1; exact hbp.2.2.1])
      (fun j => by change |witness2ProtoZ0 θ j 1| ≤ 2483 / 4000; rw [abs_le]; constructor <;> fin_cases j <;> dsimp <;> linarith [hz0.2.1.1, hz0.2.1.2, hz1.2.1.1, hz1.2.1.2]) hα).trans (by norm_num)
  · exact w2_box_sampleGrad_norm_sq_p2 hb hp_bd.1

lemma w2_miniBatchCEGrad_norm_le_of_sample
    (θ : VanillaParams witness2Setting.model) (B : Fin 64 → Fin 256) {C : ℝ}
    (hsamp : ∀ u : Fin 256, ‖vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ)‖ ≤ C) :
    ‖vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ)‖ ≤ C := by
  rw [w2_euclidMiniBatchCEGrad_eq_avg, show euclidToVanillaParams (vanillaParamsToEuclid θ) = θ from
    by ext i; rfl, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < (64 : ℝ)⁻¹)]
  have htri : ∀ t : Finset (Fin 64),
      ‖∑ m ∈ t, vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ)‖ ≤
        ∑ m ∈ t, ‖vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ)‖ := fun t => by
    induction t using Finset.induction with
    | empty => simp
    | @insert a t ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha]; linarith [norm_add_le (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B a) θ)) (∑ m ∈ t, vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ))]
  calc (64 : ℝ)⁻¹ * ‖∑ m : Fin 64, vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ)‖
      ≤ (64 : ℝ)⁻¹ * ∑ m : Fin 64, ‖vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ)‖ :=
        mul_le_mul_of_nonneg_left (htri Finset.univ) (by norm_num)
    _ ≤ (64 : ℝ)⁻¹ * ∑ _m : Fin 64, C := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hsamp (B m)) (by norm_num)
    _ = C := by simp

lemma witness2_G_corridor_sup_le : witness2Arch.G_corridor_sup ≤ 871 / 500 :=
  witness2Arch.G_corridor_sup_le (by norm_num) fun θ B hcorr =>
    (w2_miniBatchCEGrad_norm_le_of_sample θ B (w2_box_sampleGrad_norm_le (w2_box_of_inBoxCone (hcorr 0).2.2))).trans (by norm_num)

lemma w2_seg_coords {θ : VanillaParams witness2Setting.model}
    (hcorr : witness2Arch.StageCorridor 0 θ)
    (B : Fin 64 → Fin 256) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    let θt := stepSegmentPoint witness2Setting θ B t
    (∀ j : Fin 2, 2355 / 10000 ≤ (θt 0).W j 0 ∧ (θt 0).W j 0 ≤ 3375 / 10000) ∧
    (∀ j : Fin 2, 2345 / 10000 ≤ (θt 0).b j ∧ (θt 0).b j ≤ 3825 / 10000) ∧
    (∀ j : Fin 2, 722 / 1000 ≤ witness2ReadoutDiff θt 0 1 j ∧ witness2ReadoutDiff θt 0 1 j ≤ 916 / 1000) ∧
    (∀ j : Fin 2, 466 / 1000 ≤ witness2ReadoutDiff θt 0 2 j ∧ witness2ReadoutDiff θt 0 2 j ≤ 645 / 1000) ∧
    (∀ (j : Fin 2) (p : Fin 3), 3 / 10 ≤ witness2ProtoZ0 θt j p) := by
  intro θt; have hb := w2_box_of_inBoxCone hcorr.2.2
  have hg_bd := w2_miniBatchCEGrad_norm_le_of_sample θ B (w2_box_sampleGrad_norm_le hb)
  have hstep : ∀ idx : VanillaParamIdx witness2Setting.model,
      |t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) idx| ≤ 17 / 2000 := fun idx => by
    have h1 := (witnessEuclid_abs_apply_le _ idx).trans hg_bd
    rw [abs_mul, abs_mul, abs_of_nonneg ht0, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 200)]
    exact (mul_le_mul (mul_le_mul_of_nonneg_right ht1 (by norm_num)) h1 (abs_nonneg _) (by norm_num)).trans (by norm_num)
  have hseg_coord : ∀ (idx : VanillaParamIdx witness2Setting.model), (vanillaParamsToEuclid θt idx) =
      vanillaParamsToEuclid θ idx - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) idx :=
    fun idx => by dsimp only [θt, stepSegmentPoint]; rw [toEuclid_ofEuclid, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
  have hW0 : ∀ j : Fin 2, 2355 / 10000 ≤ (θt 0).W j 0 ∧ (θt 0).W j 0 ≤ 3375 / 10000 := fun j => by
    have hs := abs_le.mp (hstep ⟨0, Sum.inl (j, 0)⟩)
    have hc : (θt 0).W j 0 = (θ 0).W j 0 - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨0, Sum.inl (j, 0)⟩ := hseg_coord ⟨0, Sum.inl (j, 0)⟩
    rw [hc]; constructor <;> linarith [(hb.hW0 j).1, (hb.hW0 j).2, hs.1, hs.2]
  have hb0 : ∀ j : Fin 2, 2345 / 10000 ≤ (θt 0).b j ∧ (θt 0).b j ≤ 3825 / 10000 := fun j => by
    have hs := abs_le.mp (hstep ⟨0, Sum.inr j⟩)
    have hc : (θt 0).b j = (θ 0).b j - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨0, Sum.inr j⟩ := hseg_coord ⟨0, Sum.inr j⟩
    rw [hc]; constructor <;> linarith [(hb.hb0 j).1, (hb.hb0 j).2, hs.1, hs.2]
  have hW1 : ∀ (c : Fin 3) (j : Fin 2), (θ 1).W c j - 17 / 2000 ≤ (θt 1).W c j ∧ (θt 1).W c j ≤ (θ 1).W c j + 17 / 2000 := fun c j => by
    have hs := abs_le.mp (hstep ⟨1, Sum.inl (c, j)⟩)
    have hc : (θt 1).W c j = (θ 1).W c j - t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (c, j)⟩ := hseg_coord ⟨1, Sum.inl (c, j)⟩
    rw [hc]; exact ⟨by linarith, by linarith⟩
  refine ⟨hW0, hb0,
    fun j => by dsimp [witness2ReadoutDiff]; constructor <;> linarith [(hb.hW1_0 j).1, (hb.hW1_0 j).2, (hb.hW1_1 j).1, (hb.hW1_1 j).2, (hW1 0 j).1, (hW1 0 j).2, (hW1 1 j).1, (hW1 1 j).2],
    fun j => by dsimp [witness2ReadoutDiff]; constructor <;> linarith [(hb.hW1_0 j).1, (hb.hW1_0 j).2, (hb.hW1_2 j).1, (hb.hW1_2 j).2, (hW1 0 j).1, (hW1 0 j).2, (hW1 2 j).1, (hW1 2 j).2],
    fun j p => by dsimp [witness2ProtoZ0, witness2ProtoX]; split_ifs <;> linarith [(hW0 j).1, (hb0 j).1]⟩

private lemma w2_seg_gradM_inner_split
    (θ θt : VanillaParams witness2Setting.model) (p : Fin 3) (α : Fin 3 → ℝ)
    (S α_ub X_val Z_ub : ℝ)
    (hd_abs : ∀ j : Fin 2, |witness2ReadoutDiff θt 0 1 j| ≤ 916 / 1000)
    (hz_bar : ∀ j : Fin 2, 0 ≤ (θt 0).W j 0 * witness2XBarC + (θt 0).b j ∧
        (θt 0).W j 0 * witness2XBarC + (θt 0).b j ≤ (3375 / 10000 : ℝ) * (637 / 1020) + 3825 / 10000)
    (hα_nn : 0 ≤ α_ub) (hx_eq : witness2ProtoX p 0 = X_val) (hX_nn : 0 ≤ witness2XBarC * X_val + 1)
    (hS : ∀ j : Fin 2, |∑ c : Fin 3, α c * (θ 1).W c j| ≤ S) (hα_d : |α 0 - α 1| ≤ α_ub)
    (hZ : ∀ j : Fin 2, 0 ≤ witness2ProtoZ0 θ j p ∧ witness2ProtoZ0 θ j p ≤ Z_ub)
    (hnum : 2 * (916 / 1000) * S * (witness2XBarC * X_val + 1) +
        α_ub * (2 * ((3375 / 10000 : ℝ) * (637 / 1020) + 3825 / 10000) * Z_ub + 1) ≤ 2339 / 1000) :
    |(witness2ReadoutDiff θt 0 1 0 * (∑ c : Fin 3, α c * (θ 1).W c 0) +
        witness2ReadoutDiff θt 0 1 1 * (∑ c : Fin 3, α c * (θ 1).W c 1)) *
        (witness2XBarC * witness2ProtoX p 0 + 1) +
      (α 0 - α 1) * (((θt 0).W 0 0 * witness2XBarC + (θt 0).b 0) * witness2ProtoZ0 θ 0 p +
        ((θt 0).W 1 0 * witness2XBarC + (θt 0).b 1) * witness2ProtoZ0 θ 1 p + 1)| ≤ 2339 / 1000 := by
  have ha := mul_le_mul (hd_abs 0) (hS 0) (abs_nonneg _) (by norm_num)
  have hb' := mul_le_mul (hd_abs 1) (hS 1) (abs_nonneg _) (by norm_num)
  rw [← abs_mul] at ha hb'
  have hA : |witness2ReadoutDiff θt 0 1 0 * (∑ c : Fin 3, α c * (θ 1).W c 0) +
      witness2ReadoutDiff θt 0 1 1 * (∑ c : Fin 3, α c * (θ 1).W c 1)| ≤ 2 * (916 / 1000) * S := (abs_add_le _ _).trans (by linarith)
  have hpos : 0 ≤ ((θt 0).W 0 0 * witness2XBarC + (θt 0).b 0) * witness2ProtoZ0 θ 0 p +
      ((θt 0).W 1 0 * witness2XBarC + (θt 0).b 1) * witness2ProtoZ0 θ 1 p + 1 := by nlinarith [(hz_bar 0).1, (hz_bar 1).1, (hZ 0).1, (hZ 1).1]
  have hZub : ((θt 0).W 0 0 * witness2XBarC + (θt 0).b 0) * witness2ProtoZ0 θ 0 p +
      ((θt 0).W 1 0 * witness2XBarC + (θt 0).b 1) * witness2ProtoZ0 θ 1 p + 1 ≤
      2 * ((3375 / 10000 : ℝ) * (637 / 1020) + 3825 / 10000) * Z_ub + 1 := by
    nlinarith [(hz_bar 0).1, (hz_bar 0).2, (hz_bar 1).1, (hz_bar 1).2, (hZ 0).1, (hZ 0).2, (hZ 1).1, (hZ 1).2]
  refine (abs_add_le _ _).trans ?_; rw [abs_mul, abs_mul, hx_eq, abs_of_nonneg hX_nn, abs_of_nonneg hpos]
  exact (add_le_add (mul_le_mul_of_nonneg_right hA hX_nn) (mul_le_mul hα_d hZub hpos hα_nn)).trans hnum

private lemma w2_seg_gradM_inner_le
    (θ : VanillaParams witness2Setting.model) (B : Fin 64 → Fin 256) {t : ℝ}
    (hcorr : witness2Arch.StageCorridor 0 θ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    |inner ℝ (corridorStageMarginGrad witness2Arch 0 (stepSegmentPoint witness2Setting θ B t))
        (-vanillaEuclidMiniBatchCEGrad witness2Setting B (vanillaParamsToEuclid θ))| ≤ 2339 / 1000 := by
  have hb := w2_box_of_inBoxCone hcorr.2.2; have hseg := w2_seg_coords hcorr B ht0 ht1
  have hp_bd := w2_box_prob_bounds hb; set θt := stepSegmentPoint witness2Setting θ B t
  rw [witness2_corridorStageMarginGrad_eq θt (fun j p => by linarith [hseg.2.2.2.2 j p]),
    w2_euclidMiniBatchCEGrad_eq_avg, show euclidToVanillaParams (vanillaParamsToEuclid θ) = θ from by ext i; rfl,
    inner_neg_right, abs_neg, real_inner_smul_right, inner_sum, abs_mul,
    abs_of_pos (by norm_num : (0 : ℝ) < (64 : ℝ)⁻¹)]
  have hsamp : ∀ u : Fin 256,
      |inner ℝ (witness2GradM θt) (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting u θ))| ≤ 2339 / 1000 := fun u => by
    set p := witness2Proto u; set x := witness2ProtoX p 0; set α := witness2ProtoCEOutGrad θ p
    have hinner_eq : inner ℝ (witness2GradM θt) (witness2LinearComboGrad θ x α) =
        ∑ k : Fin 13, (witness2GradM θt) (witness2ConeIdx k) * (witness2LinearComboGrad θ x α) (witness2ConeIdx k) := by
      rw [← witness2ParamToFeat_inner, PiLp.inner_apply]
      refine Finset.sum_congr rfl fun k _ => ?_
      change (witness2LinearComboGrad θ x α) (witness2ConeIdx k) * (witness2GradM θt) (witness2ConeIdx k) = _
      ring
    have hid : inner ℝ (witness2GradM θt) (witness2LinearComboGrad θ x α) =
        (witness2ReadoutDiff θt 0 1 0 * (∑ c : Fin 3, α c * (θ 1).W c 0) +
          witness2ReadoutDiff θt 0 1 1 * (∑ c : Fin 3, α c * (θ 1).W c 1)) * (witness2XBarC * x + 1) +
        (α 0 - α 1) * (((θt 0).W 0 0 * witness2XBarC + (θt 0).b 0) * witness2ProtoZ0 θ 0 p +
          ((θt 0).W 1 0 * witness2XBarC + (θt 0).b 1) * witness2ProtoZ0 θ 1 p + 1) := by
      rw [hinner_eq, w2_sum_fin13]
      dsimp [witness2ConeIdx, witness2GradM, witness2LinearMarginGrad, witness2LinearComboGrad, witness2ProtoZ0, x]
      ring
    rw [witness2_sampleCEGrad_eq θ u (fun j => w2_box_protoZ0_pos hb j p), hid]
    have hz_bar : ∀ j : Fin 2, 0 ≤ (θt 0).W j 0 * witness2XBarC + (θt 0).b j ∧
        (θt 0).W j 0 * witness2XBarC + (θt 0).b j ≤ (3375 / 10000 : ℝ) * (637 / 1020) + 3825 / 10000 := fun j => by
      dsimp [witness2XBarC]; constructor <;> linarith [(hseg.1 j).1, (hseg.1 j).2, (hseg.2.1 j).1, (hseg.2.1 j).2]
    have hd_abs : ∀ j : Fin 2, |witness2ReadoutDiff θt 0 1 j| ≤ 916 / 1000 := fun j => by
      rw [abs_le]; constructor <;> linarith [(hseg.2.2.1 j).1, (hseg.2.2.1 j).2]
    have hz0 := w2_box_protoZ0 hb 0; have hz1 := w2_box_protoZ0 hb 1
    clear hinner_eq hid; dsimp [x, α]; clear x α
    have hp_lt := p.isLt
    rcases (by omega : p.val = 0 ∨ p.val = 1 ∨ p.val = 2) with hp | hp | hp <;>
      [have hp' : p = 0 := Fin.ext hp; have hp' : p = 1 := Fin.ext hp; have hp' : p = 2 := Fin.ext hp] <;>
      rw [hp']
    · have hbp := hp_bd.2.1
      refine w2_seg_gradM_inner_split θ θt 0 (witness2ProtoCEOutGrad θ 0)
        (383 / 1000) (4 / 5) (1 / 2) (1077 / 2000) hd_abs hz_bar
        (by norm_num) (by dsimp [witness2ProtoX]) (by dsimp [witness2XBarC]; norm_num)
        (fun j => by fin_cases j <;> [exact hbp.2.1; exact hbp.2.2.1]) ?_
        (fun j => by rcases witness_fin2_cases j with rfl | rfl <;> exact ⟨by linarith [hz0.1.1, hz1.1.1], by linarith [hz0.1.2, hz1.1.2]⟩)
        (by dsimp [witness2XBarC]; norm_num)
      dsimp [witness2ProtoCEOutGrad, witness2ProtoQ]
      rw [show -(witness2ProtoProb θ 1 0 + witness2ProtoProb θ 2 0) - witness2ProtoProb θ 1 0 =
          -(2 * witness2ProtoProb θ 1 0 + witness2ProtoProb θ 2 0) by ring, abs_neg,
        abs_of_nonneg (by linarith [(witness2_prob_pos_lt_one θ 0).1 1 |>.1, (witness2_prob_pos_lt_one θ 0).1 2 |>.1])]
      exact hbp.2.2.2
    · have hbp := hp_bd.2.2
      refine w2_seg_gradM_inner_split θ θt 1 (witness2ProtoCEOutGrad θ 1)
        (366 / 1000) (765 / 1000) (3 / 4) (2483 / 4000) hd_abs hz_bar
        (by norm_num) (by dsimp [witness2ProtoX]) (by dsimp [witness2XBarC]; norm_num)
        (fun j => by fin_cases j <;> [exact hbp.2.1; exact hbp.2.2.1]) ?_
        (fun j => by rcases witness_fin2_cases j with rfl | rfl <;> exact ⟨by linarith [hz0.2.1.1, hz1.2.1.1], by linarith [hz0.2.1.2, hz1.2.1.2]⟩)
        (by dsimp [witness2XBarC]; norm_num)
      dsimp [witness2ProtoCEOutGrad, witness2ProtoQ]
      rw [show -(witness2ProtoProb θ 1 1 + witness2ProtoProb θ 2 1) - witness2ProtoProb θ 1 1 =
          -(2 * witness2ProtoProb θ 1 1 + witness2ProtoProb θ 2 1) by ring, abs_neg,
        abs_of_nonneg (by linarith [(witness2_prob_pos_lt_one θ 1).1 1 |>.1, (witness2_prob_pos_lt_one θ 1).1 2 |>.1])]
      exact hbp.2.2.2
    · have hbp := hp_bd.1
      refine w2_seg_gradM_inner_split θ θt 2 (witness2ProtoCEOutGrad θ 2)
        (402 / 1000) (517 / 1000) (1 / 2) (1077 / 2000) hd_abs hz_bar
        (by norm_num) (by dsimp [witness2ProtoX]) (by dsimp [witness2XBarC]; norm_num)
        ?_ ?_ (fun j => by rcases witness_fin2_cases j with rfl | rfl <;> exact ⟨by linarith [hz0.1.1, hz0.2.2, hz1.1.1, hz1.2.2], by linarith [hz0.1.2, hz0.2.2, hz1.1.2, hz1.2.2]⟩)
        (by dsimp [witness2XBarC]; norm_num)
      · intro j; have hd := w2_box_readoutDiff hb j; rw [Fin.sum_univ_three]
        dsimp [witness2ProtoCEOutGrad, witness2ProtoNoisyQ]
        have hsum_eq : witness2ProtoProb θ 0 2 * (θ 1).W 0 j + witness2ProtoProb θ 1 2 * (θ 1).W 1 j +
            -(witness2ProtoProb θ 0 2 + witness2ProtoProb θ 1 2) * (θ 1).W 2 j =
            witness2ProtoProb θ 0 2 * witness2ReadoutDiff θ 0 2 j + witness2ProtoProb θ 1 2 * witness2ReadoutDiff θ 1 2 j := by
          dsimp [witness2ReadoutDiff]; ring
        have hp0_nn := (witness2_prob_pos_lt_one θ 2).1 0 |>.1.le; have hp1_nn := (witness2_prob_pos_lt_one θ 2).1 1 |>.1.le
        have hp1_ub : witness2ProtoProb θ 1 2 ≤ 397 / 1000 := by
          dsimp [witness2ProtoNoisyQ] at hbp; linarith [hbp.2.1, hbp.2.2.2]
        rw [hsum_eq, abs_le]; constructor
        · have h_nn : 0 ≤ witness2ProtoProb θ 0 2 * witness2ReadoutDiff θ 0 2 j +
              witness2ProtoProb θ 1 2 * witness2ReadoutDiff θ 1 2 j := by
            nlinarith [hd.2.1.1, hd.2.2.1, hbp.2.1, hp1_ub]
          linarith
        · have h_ub : witness2ProtoProb θ 0 2 * witness2ReadoutDiff θ 0 2 j +
              witness2ProtoProb θ 1 2 * witness2ReadoutDiff θ 1 2 j ≤
              (701 / 1000 : ℝ) * (157 / 250) + (184 / 1000) * (-26 / 125) := by
            nlinarith [hd.2.1.2, hd.2.2.2, hbp.1, hbp.2.2.1, hp0_nn, hp1_nn]
          linarith
      · dsimp [witness2ProtoCEOutGrad]
        have hp1_pos := (witness2_prob_pos_lt_one θ 2).1 1 |>.1
        have hlt : witness2ProtoProb θ 1 2 ≤ 1 - witness2ProtoProb θ 0 2 := by linarith [witness2_prob_sum_one θ 2, (witness2_prob_pos_lt_one θ 2).1 2 |>.1]
        rw [abs_le]; constructor <;> linarith [hbp.1, hbp.2.1, hbp.2.2.1]
  calc (64 : ℝ)⁻¹ * |∑ m : Fin 64, inner ℝ (witness2GradM θt) (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ))|
      ≤ (64 : ℝ)⁻¹ * ∑ m : Fin 64, |inner ℝ (witness2GradM θt) (vanillaParamsToEuclid (vanillaSampleCEGrad witness2Setting (B m) θ))| :=
        mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by norm_num)
    _ ≤ (64 : ℝ)⁻¹ * ∑ _m : Fin 64, (2339 / 1000 : ℝ) := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hsamp (B m)) (by norm_num)
    _ = 2339 / 1000 := by simp

lemma witness2_kappa_hit_sup_le : witness2Arch.κ_hit_sup 0 ≤ 2339 / 1000 :=
  witness2Arch.κ_hit_sup_le 0 (by norm_num) fun θ B t hcorr _ ht0 ht1 => w2_seg_gradM_inner_le θ B hcorr ht0 ht1

lemma witness2_kappa_pre_sup_le : witness2Arch.κ_pre_sup 0 ≤ 2633 / 1000 :=
  witness2Arch.κ_pre_sup_le 0 (by norm_num) fun θ B t hcorr ht0 ht1 => (w2_seg_gradM_inner_le θ B hcorr ht0 ht1).trans (by norm_num)

end
end
end Paper.CoherentFitting
