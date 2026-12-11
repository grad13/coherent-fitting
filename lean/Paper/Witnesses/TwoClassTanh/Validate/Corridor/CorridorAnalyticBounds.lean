module

public import Paper.Witnesses.TwoClassTanh.Validate.Corridor.BackpropUnpacking
public import Paper.Derived.CorridorSupBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoClassTanh.Validate.Corridor.CorridorAnalyticBounds — Box & Segment Analytic Bounds

Provides tight Taylor-certified exponential/tanh enclosures on `TanhBoxBounds` (`TanhBoxAnalytic`)
and `stepSegmentPoint` (`TanhSegAnalytic`), closed-form prototype gradient inner products
(`tanh_protoMarginGrad_inner_eq`), and per-prototype gradient norm bounds (`tanh_box_protoGrad_norm_le`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Fin 3/12, Average & Certified Exponential Helpers -/

lemma tanh_fin3_cases (p : Fin 3) : p = 0 ∨ p = 1 ∨ p = 2 := by
  have hp : p.val = 0 ∨ p.val = 1 ∨ p.val = 2 := by have := p.isLt; omega
  rcases hp with h | h | h
  · exact Or.inl (Fin.ext h)
  · exact Or.inr (Or.inl (Fin.ext h))
  · exact Or.inr (Or.inr (Fin.ext h))

lemma tanh_sum_fin12 (f : Fin 12 → ℝ) :
    ∑ k : Fin 12, f k =
      f 0 + f 1 + f 2 + f 3 + f 4 + f 5 + f 6 + f 7 + f 8 + f 9 + f 10 + f 11 := by
  simp only [Fin.sum_univ_succ, Fin.sum_univ_zero, Fin.isValue]; norm_num; ring

lemma tanh_toLp_apply {ι : Type*} (f : ι → ℝ) (i : ι) : (WithLp.toLp 2 f) i = f i := rfl

lemma tanh_avg_euclid_norm_le (f : Fin 256 → VanillaParamSpace tanhSetting.model)
    (B : Fin 64 → Fin 256) {C : ℝ} (hf : ∀ u, ‖f u‖ ≤ C) :
    ‖(64 : ℝ)⁻¹ • ∑ m : Fin 64, f (B m)‖ ≤ C := by
  have hsum : ∀ s : Finset (Fin 64), ‖∑ m ∈ s, f (B m)‖ ≤ ∑ m ∈ s, ‖f (B m)‖ := fun s =>
    Finset.induction_on s (by simp) fun a s hns ih => by
      rw [Finset.sum_insert hns, Finset.sum_insert hns]
      exact (norm_add_le _ _).trans (add_le_add le_rfl ih)
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < (64 : ℝ)⁻¹)]
  calc (64 : ℝ)⁻¹ * ‖∑ m : Fin 64, f (B m)‖
      ≤ (64 : ℝ)⁻¹ * ∑ m : Fin 64, ‖f (B m)‖ := mul_le_mul_of_nonneg_left (hsum Finset.univ) (by norm_num)
    _ ≤ (64 : ℝ)⁻¹ * ∑ _m : Fin 64, C :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hf (B m)) (by norm_num)
    _ = C := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

lemma tanh_avg_abs_le (f : Fin 256 → ℝ) (B : Fin 64 → Fin 256) {C : ℝ}
    (hf : ∀ u, |f u| ≤ C) :
    |(64 : ℝ)⁻¹ * ∑ m : Fin 64, f (B m)| ≤ C := by
  rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < (64 : ℝ)⁻¹)]
  calc (64 : ℝ)⁻¹ * |∑ m : Fin 64, f (B m)|
      ≤ (64 : ℝ)⁻¹ * ∑ m : Fin 64, |f (B m)| :=
        mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by norm_num)
    _ ≤ (64 : ℝ)⁻¹ * ∑ _m : Fin 64, C :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hf (B m)) (by norm_num)
    _ = C := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

lemma tanh_euclidMiniBatchCEGrad_eq_avg (B : Fin 64 → Fin 256)
    (θ : VanillaParams tanhSetting.model) :
    vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) =
      (64 : ℝ)⁻¹ • ∑ m : Fin 64, vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B m) θ) := by
  have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  ext ⟨i, s⟩
  have h1 : vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) ⟨i, s⟩ =
      (64 : ℝ)⁻¹ * ∑ m : Fin 64,
        vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting (B m) θ) ⟨i, s⟩ := by
    unfold vanillaEuclidMiniBatchCEGrad vanillaMiniBatchCEGrad
    cases s <;> simp only [hrt] <;> rfl
  rw [h1, PiLp.smul_apply, euclid_sum_apply, smul_eq_mul]

lemma tanh_le_of_exp_le {z E : ℝ} (_hE : 0 < E) (h : Real.exp (2 * z) ≤ E) :
    Real.tanh z ≤ (E - 1) / (E + 1) := by
  rw [witness_tanh_eq_exp2, div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [Real.exp_pos (2 * z)]

lemma le_tanh_of_le_exp {z E : ℝ} (_hE : 0 < E) (h : E ≤ Real.exp (2 * z)) :
    (E - 1) / (E + 1) ≤ Real.tanh z := by
  rw [witness_tanh_eq_exp2, div_le_div_iff₀ (by positivity) (by positivity)]
  nlinarith [Real.exp_pos (2 * z)]

private lemma tanh_exp_lb8 {x : ℝ} (hx : 0 ≤ x) :
    1 + x + x ^ 2 / 2 + x ^ 3 / 6 + x ^ 4 / 24 + x ^ 5 / 120 + x ^ 6 / 720 +
      x ^ 7 / 5040 ≤ Real.exp x := by
  have hs := Real.sum_le_exp_of_nonneg hx 8
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_one] at hs
  norm_num [Nat.factorial] at hs
  linarith

private lemma tanh_exp_ub16 {z mid cap : ℝ} (hz0 : 0 ≤ z) (hz1 : z / 16 ≤ 1)
    (hmid : 1 + (z / 16) + (z / 16) ^ 2 / 2 + (z / 16) ^ 3 / 6 + (z / 16) ^ 4 / 24 +
      (z / 16) ^ 5 / 120 + (z / 16) ^ 6 / 720 + (z / 16) ^ 7 / 5040 +
      (z / 16) ^ 8 / 35840 ≤ mid)
    (hcap : mid ^ 16 ≤ cap) : Real.exp z ≤ cap := by
  have hx0 : 0 ≤ z / 16 := by positivity
  have hb := Real.exp_bound (x := z / 16) (by rw [abs_of_nonneg hx0]; exact hz1) (n := 8) (by norm_num)
  rw [Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_succ, Finset.sum_range_succ,
    Finset.sum_range_succ, Finset.sum_range_one] at hb
  have hhb := (abs_le.mp hb).2
  rw [abs_of_nonneg hx0] at hhb
  norm_num [Nat.factorial] at hhb
  have hexp : Real.exp (z / 16) ≤ mid := by linarith
  rw [show z = (16 : ℕ) * (z / 16) by ring, Real.exp_nat_mul]
  exact (pow_le_pow_left₀ (Real.exp_pos _).le hexp 16).trans hcap

lemma tanh_exp_bounds :
    (1224627503 / 1000000000 : ℝ) ≤ Real.exp (2 * (415 / 4096)) ∧
    (77441439 / 62500000 : ℝ) ≤ Real.exp (2 * (439 / 4096)) ∧
    Real.exp (2 * (5889 / 4096)) ≤ 221676017 / 12500000 ∧
    Real.exp (2 * (6621 / 4096)) ≤ 316916651 / 12500000 ∧
    (1135217769 / 1000000000 : ℝ) ≤ Real.exp (253649 / 2000000) ∧
    (1147622257 / 1000000000 : ℝ) ≤ Real.exp (688461 / 5000000) ∧
    Real.exp (2304053 / 625000) ≤ 3990432849 / 100000000 ∧
    (59393037 / 50000000 : ℝ) ≤ Real.exp (2 * (86077 / 1000000)) ∧
    (119729159 / 100000000 : ℝ) ≤ Real.exp (2 * (90031 / 1000000)) ∧
    Real.exp (2 * (726493 / 500000)) ≤ 7313203 / 400000 ∧
    Real.exp (2 * (1633601 / 1000000)) ≤ 262378263 / 10000000 :=
  ⟨le_trans (by norm_num) (tanh_exp_lb8 (by norm_num)),
   le_trans (by norm_num) (tanh_exp_lb8 (by norm_num)),
   tanh_exp_ub16 (mid := 1196879817 / 1000000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
   tanh_exp_ub16 (mid := 1223917629 / 1000000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
   le_trans (by norm_num) (tanh_exp_lb8 (by norm_num)),
   le_trans (by norm_num) (tanh_exp_lb8 (by norm_num)),
   tanh_exp_ub16 (mid := 78694389 / 62500000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
   le_trans (by norm_num) (tanh_exp_lb8 (by norm_num)),
   le_trans (by norm_num) (tanh_exp_lb8 (by norm_num)),
   tanh_exp_ub16 (mid := 119916233 / 100000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
   tanh_exp_ub16 (mid := 3066359 / 2500000) (by norm_num) (by norm_num) (by norm_num) (by norm_num)⟩

/-! ## Section 2: Tight Box Bounds & Prototype Margin Gradient Inner Product -/

structure TanhBoxAnalytic (θ : VanillaParams tanhSetting.model) : Prop where
  hd_pos : ∀ j : Fin 2, 0 < tanhReadoutDiff θ j
  hd_le : ∀ j : Fin 2, tanhReadoutDiff θ j ≤ 101 / 64
  hh_nn : ∀ (j : Fin 2) (p : Fin 3), 0 ≤ tanhProtoH0 θ j p
  hh_le : ∀ (j : Fin 2) (p : Fin 3),
    tanhProtoH0 θ j p ≤ if p.val = 1 then (92410827 / 100000000 : ℝ) else 8932427 / 10000000
  hs_nn : ∀ (j : Fin 2) (p : Fin 3), 0 ≤ tanhProtoS0 θ j p
  hs_le : ∀ (j : Fin 2) (p : Fin 3),
    tanhProtoS0 θ j p ≤ if p.val = 1 then (49430017 / 50000000 : ℝ) else 24745111 / 25000000
  hm0_lo : (253649 / 2000000 : ℝ) ≤ tanhProtoMargin θ 0
  hq_abs : ∀ p : Fin 3, |tanhProtoSignedQ θ p| ≤
    if p.val = 0 then (46833631 / 100000000 : ℝ)
    else if p.val = 1 then (11640781 / 25000000 : ℝ)
    else (97555271 / 100000000 : ℝ)

lemma tanh_box_analytic {θ : VanillaParams tanhSetting.model} (hb : TanhBoxBounds θ) :
    TanhBoxAnalytic θ := by
  have he := tanh_exp_bounds; have hd := tanh_box_readoutDiff hb
  have hh0_lo : ∀ j, (2524327 / 25000000 : ℝ) ≤ tanhProtoH0 θ j 0 := fun j =>
    (by norm_num : (2524327 / 25000000 : ℝ) ≤
      ((1224627503 / 1000000000 : ℝ) - 1) / ((1224627503 / 1000000000 : ℝ) + 1)).trans
      (le_tanh_of_le_exp (by norm_num) (he.1.trans (Real.exp_le_exp.mpr (by linarith [(tanh_box_protoZ0 hb j).1.1]))))
  have hh1_lo : ∀ j, (5338461 / 50000000 : ℝ) ≤ tanhProtoH0 θ j 1 := fun j =>
    (by norm_num : (5338461 / 50000000 : ℝ) ≤
      ((77441439 / 62500000 : ℝ) - 1) / ((77441439 / 62500000 : ℝ) + 1)).trans
      (le_tanh_of_le_exp (by norm_num) (he.2.1.trans (Real.exp_le_exp.mpr (by linarith [(tanh_box_protoZ0 hb j).2.1.1]))))
  have hh0_hi : ∀ j, tanhProtoH0 θ j 0 ≤ 8932427 / 10000000 := fun j =>
    (tanh_le_of_exp_le (by norm_num) ((Real.exp_le_exp.mpr (by linarith [(tanh_box_protoZ0 hb j).1.2])).trans he.2.2.1)).trans (by norm_num)
  have hh1_hi : ∀ j, tanhProtoH0 θ j 1 ≤ 92410827 / 100000000 := fun j =>
    (tanh_le_of_exp_le (by norm_num) ((Real.exp_le_exp.mpr (by linarith [(tanh_box_protoZ0 hb j).2.1.2])).trans he.2.2.2.1)).trans (by norm_num)
  have hh0_nn : ∀ j, 0 ≤ tanhProtoH0 θ j 0 := fun j =>
    (witness_tanh_pos_of_pos (tanh_box_protoZ0_pos hb j 0)).le
  have hm0_lo : (253649 / 2000000 : ℝ) ≤ tanhProtoMargin θ 0 := by
    dsimp [tanhProtoMargin]; nlinarith [hh0_lo 0, hh0_lo 1, (hd 0).1, (hd 1).1, hb.hb1_diff]
  have hm1_lo : (688461 / 5000000 : ℝ) ≤ tanhProtoMargin θ 1 := by
    dsimp [tanhProtoMargin]; nlinarith [hh1_lo 0, hh1_lo 1, (hd 0).1, (hd 1).1, hb.hb1_diff]
  have hm0_hi : tanhProtoMargin θ 0 ≤ 2304053 / 625000 := by
    dsimp [tanhProtoMargin]
    nlinarith [hh0_hi 0, hh0_hi 1, hh0_nn 0, hh0_nn 1, (hd 0).1, (hd 1).1, (hd 0).2, (hd 1).2, hb.hb1_0.2, hb.hb1_1.1]
  refine ⟨fun j => by linarith [(hd j).1], fun j => (hd j).2,
    fun j p => (witness_tanh_pos_of_pos (tanh_box_protoZ0_pos hb j p)).le,
    fun j p => by
      rcases tanh_fin3_cases p with rfl | rfl | rfl <;> norm_num
      · exact hh0_hi j
      · exact hh1_hi j
      · exact hh0_hi j,
    fun j _ => (witness_tanh_deriv_range _).1.le,
    fun j p => by
      rcases tanh_fin3_cases p with rfl | rfl | rfl <;> norm_num <;> dsimp [tanhProtoS0]
      · nlinarith [hh0_lo j]
      · nlinarith [hh1_lo j]
      · change 1 - (tanhProtoH0 θ j 0) ^ 2 ≤ _; nlinarith [hh0_lo j],
    hm0_lo, fun p => ?_⟩
  rcases tanh_fin3_cases p with rfl | rfl | rfl <;> dsimp [tanhProtoSignedQ, tanhProtoQ, tanhProtoY]
  · rw [abs_neg, abs_of_pos (inv_pos.mpr (by positivity))]
    have hinv : (1 + Real.exp (tanhProtoMargin θ 0))⁻¹ ≤ (1 + (1135217769 / 1000000000 : ℝ))⁻¹ :=
      inv_anti₀ (by positivity) (by linarith [he.2.2.2.2.1.trans (Real.exp_le_exp.mpr hm0_lo)])
    norm_num; linarith
  · rw [abs_neg, abs_of_pos (inv_pos.mpr (by positivity))]
    have hinv : (1 + Real.exp (tanhProtoMargin θ 1))⁻¹ ≤ (1 + (1147622257 / 1000000000 : ℝ))⁻¹ :=
      inv_anti₀ (by positivity) (by linarith [he.2.2.2.2.2.1.trans (Real.exp_le_exp.mpr hm1_lo)])
    norm_num; linarith
  · rw [abs_of_pos (inv_pos.mpr (by positivity))]
    have hem := Real.exp_pos (tanhProtoMargin θ 0)
    rw [show tanhProtoMargin θ 2 = tanhProtoMargin θ 0 from rfl, Real.exp_neg,
      show (1 + (Real.exp (tanhProtoMargin θ 0))⁻¹)⁻¹ = 1 - (1 + Real.exp (tanhProtoMargin θ 0))⁻¹ by field_simp [hem.ne']; ring]
    have hinv : (1 + (3990432849 / 100000000 : ℝ))⁻¹ ≤ (1 + Real.exp (tanhProtoMargin θ 0))⁻¹ :=
      inv_anti₀ (by positivity) (by linarith [(Real.exp_le_exp.mpr hm0_hi).trans he.2.2.2.2.2.2.1])
    norm_num; linarith

lemma tanh_protoMarginGrad_inner_eq (θ₁ θ₂ : VanillaParams tanhSetting.model) (p₁ p₂ : Fin 3) :
    inner ℝ (tanhProtoMarginGrad θ₁ p₁) (tanhProtoMarginGrad θ₂ p₂) =
      2 + 2 * (tanhProtoH0 θ₁ 0 p₁ * tanhProtoH0 θ₂ 0 p₂ + tanhProtoH0 θ₁ 1 p₁ * tanhProtoH0 θ₂ 1 p₂) +
        (1 + (tanhProtoX p₁ 0 * tanhProtoX p₂ 0 + tanhProtoX p₁ 1 * tanhProtoX p₂ 1)) *
          (tanhReadoutDiff θ₁ 0 * tanhReadoutDiff θ₂ 0 * tanhProtoS0 θ₁ 0 p₁ * tanhProtoS0 θ₂ 0 p₂ +
            tanhReadoutDiff θ₁ 1 * tanhReadoutDiff θ₂ 1 * tanhProtoS0 θ₁ 1 p₁ * tanhProtoS0 θ₂ 1 p₂) := by
  have hpt : ∀ (θ : VanillaParams tanhSetting.model) (p : Fin 3) (k : Fin 12),
      tanhParamToFeat (tanhProtoMarginGrad θ p) k =
        if k.val = 0 then tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p * tanhProtoX p 0
        else if k.val = 1 then tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p * tanhProtoX p 0
        else if k.val = 2 then tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p * tanhProtoX p 1
        else if k.val = 3 then tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p * tanhProtoX p 1
        else if k.val = 4 then tanhReadoutDiff θ 0 * tanhProtoS0 θ 0 p
        else if k.val = 5 then tanhReadoutDiff θ 1 * tanhProtoS0 θ 1 p
        else if k.val = 6 then tanhProtoH0 θ 0 p
        else if k.val = 7 then tanhProtoH0 θ 1 p
        else if k.val = 8 then -tanhProtoH0 θ 0 p
        else if k.val = 9 then -tanhProtoH0 θ 1 p
        else if k.val = 10 then 1
        else -1 := fun θ p k => by fin_cases k <;> rfl
  rw [← tanhParamToFeat_inner, PiLp.inner_apply, tanh_sum_fin12]
  simp only [RCLike.inner_apply, conj_trivial]
  simp_rw [hpt]
  norm_num; ring

lemma tanh_box_protoGrad_norm_le {θ : VanillaParams tanhSetting.model}
    (ha : TanhBoxAnalytic θ) (p : Fin 3) :
    ‖tanhProtoSignedQ θ p • tanhProtoMarginGrad θ p‖ ≤ 3772317 / 1000000 := by
  rw [norm_smul, Real.norm_eq_abs, ← sq_le_sq₀ (mul_nonneg (abs_nonneg _) (norm_nonneg _)) (by norm_num),
    mul_pow, sq_abs, ← real_inner_self_eq_norm_sq, tanh_protoMarginGrad_inner_eq]
  have hh0 := pow_le_pow_left₀ (ha.hh_nn 0 p) (ha.hh_le 0 p) 2
  have hh1 := pow_le_pow_left₀ (ha.hh_nn 1 p) (ha.hh_le 1 p) 2
  have hds0 := pow_le_pow_left₀ (mul_nonneg (ha.hd_pos 0).le (ha.hs_nn 0 p))
    (mul_le_mul (ha.hd_le 0) (ha.hs_le 0 p) (ha.hs_nn 0 p) (by norm_num)) 2
  have hds1 := pow_le_pow_left₀ (mul_nonneg (ha.hd_pos 1).le (ha.hs_nn 1 p))
    (mul_le_mul (ha.hd_le 1) (ha.hs_le 1 p) (ha.hs_nn 1 p) (by norm_num)) 2
  have hq := pow_le_pow_left₀ (abs_nonneg _) (ha.hq_abs p) 2
  have hq_sq := sq_nonneg (tanhProtoSignedQ θ p)
  rcases tanh_fin3_cases p with rfl | rfl | rfl <;>
    dsimp [tanhProtoX] at hh0 hh1 hds0 hds1 hq ⊢ <;>
    norm_num at hh0 hh1 hds0 hds1 hq ⊢ <;> nlinarith [hq_sq]

/-! ## Section 3: Tight Segment Point Analytic Bounds (`TanhSegAnalytic`) -/

structure TanhSegAnalytic (θt : VanillaParams tanhSetting.model) : Prop where
  hd_pos : ∀ j : Fin 2, 0 < tanhReadoutDiff θt j
  hd_le : ∀ j : Fin 2, tanhReadoutDiff θt j ≤ 39671 / 25000
  hh_nn : ∀ (j : Fin 2) (p : Fin 3), 0 ≤ tanhProtoH0 θt j p
  hh_le : ∀ (j : Fin 2) (p : Fin 3),
    tanhProtoH0 θt j p ≤ if p.val = 1 then (144777 / 156250 : ℝ) else 4481409 / 5000000
  hs_nn : ∀ (j : Fin 2) (p : Fin 3), 0 ≤ tanhProtoS0 θt j p
  hs_le : ∀ (j : Fin 2) (p : Fin 3),
    tanhProtoS0 θt j p ≤ if p.val = 1 then (9919381 / 10000000 : ℝ) else 9926273 / 10000000

lemma tanh_seg_analytic {θ : VanillaParams tanhSetting.model}
    (hb : TanhBoxBounds θ) (ha : TanhBoxAnalytic θ)
    (B : Fin 64 → Fin 256) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) :
    let θt := stepSegmentPoint tanhSetting θ B t
    TanhSegAnalytic θt ∧
    (∀ j : Fin 2, |tanhProtoZ0 θt j 0 - tanhProtoZ0 θ j 0| ≤ 30481734375 / 2000000000000 ∧
      |tanhProtoZ0 θt j 1 - tanhProtoZ0 θ j 1| ≤ 34291484375 / 2000000000000) := by
  intro θt
  have hcoord : ∀ idx {C : ℝ},
      (∀ u : Fin 256, |vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ) idx| ≤ C) →
      |vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) idx| ≤ C := by
    intro idx C hf
    rw [tanh_euclidMiniBatchCEGrad_eq_avg, PiLp.smul_apply, euclid_sum_apply, smul_eq_mul]
    exact tanh_avg_abs_le (fun u => vanillaParamsToEuclid (vanillaSampleCEGrad tanhSetting u θ) idx) B hf
  have hsc : ∀ idx : VanillaParamIdx tanhSetting.model,
      vanillaParamsToEuclid θt idx = vanillaParamsToEuclid θ idx -
        t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) idx := fun idx => by
    dsimp [θt, stepSegmentPoint, tanhSetting, tanhOpt]
    rw [toEuclid_ofEuclid, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
  have hqds : ∀ (j : Fin 2) (p : Fin 3),
      |tanhProtoSignedQ θ p| * (tanhReadoutDiff θ j * tanhProtoS0 θ j p) ≤
        if p.val = 1 then (73 / 100 : ℝ) else 15239 / 10000 := fun j p => by
    have h1 : tanhReadoutDiff θ j * tanhProtoS0 θ j p ≤
        (101 / 64 : ℝ) * (if p.val = 1 then (49430017 / 50000000 : ℝ) else 24745111 / 25000000) :=
      mul_le_mul (ha.hd_le j) (ha.hs_le j p) (ha.hs_nn j p) (by norm_num)
    have h2 : |tanhProtoSignedQ θ p| * (tanhReadoutDiff θ j * tanhProtoS0 θ j p) ≤
        (if p.val = 0 then (46833631 / 100000000 : ℝ)
          else if p.val = 1 then (11640781 / 25000000 : ℝ)
          else (97555271 / 100000000 : ℝ)) *
        ((101 / 64 : ℝ) * (if p.val = 1 then (49430017 / 50000000 : ℝ) else 24745111 / 25000000)) :=
      mul_le_mul (ha.hq_abs p) h1 (mul_nonneg (ha.hd_pos j).le (ha.hs_nn j p)) (by split_ifs <;> norm_num)
    rcases tanh_fin3_cases p with rfl | rfl | rfl <;> norm_num at h2 ⊢ <;> linarith
  have hqds_u : ∀ j p, |tanhProtoSignedQ θ p| * (tanhReadoutDiff θ j * tanhProtoS0 θ j p) ≤ 15239 / 10000 :=
    fun j p => by have h1 := hqds j p; split_ifs at h1 <;> linarith
  have hstep : ∀ x₀ g G, |g| ≤ G → |x₀ - t * (1 / 200 : ℝ) * g - x₀| ≤ (1 / 200 : ℝ) * G :=
    fun x₀ g G hG => by
      rw [show x₀ - t * (1 / 200 : ℝ) * g - x₀ = -(t * (1 / 200 : ℝ) * g) by ring,
        abs_neg, abs_mul, abs_mul, abs_of_nonneg ht0, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 200)]
      exact (mul_le_mul (mul_le_mul_of_nonneg_right ht1 (by norm_num)) hG (abs_nonneg _) (by norm_num)).trans_eq (by ring)
  have hgW1 : ∀ c j, |vanillaEuclidMiniBatchCEGrad tanhSetting B (vanillaParamsToEuclid θ) ⟨1, Sum.inl (c, j)⟩| ≤ 1743 / 2000 :=
    fun c j => hcoord ⟨1, Sum.inl (c, j)⟩ fun u => by
      rw [tanh_sampleCEGrad_eq_smul_protoGrad, PiLp.smul_apply, smul_eq_mul, abs_mul]
      change |tanhProtoSignedQ θ _| * |if c = 0 then tanhProtoH0 θ j _ else -tanhProtoH0 θ j _| ≤ _
      rw [show |if c = 0 then tanhProtoH0 θ j (tanhProto u) else -tanhProtoH0 θ j (tanhProto u)| =
          tanhProtoH0 θ j (tanhProto u) by split_ifs <;> [skip; rw [abs_neg]] <;> exact abs_of_nonneg (ha.hh_nn j _)]
      generalize tanhProto u = p
      have hq := ha.hq_abs p; have hh := ha.hh_le j p; have hnn := ha.hh_nn j p
      have hq_nn := abs_nonneg (tanhProtoSignedQ θ p)
      rcases tanh_fin3_cases p with rfl | rfl | rfl <;> norm_num at hq hh <;> nlinarith [hq_nn]
  have hd : ∀ j : Fin 2, 0 < tanhReadoutDiff θt j ∧ tanhReadoutDiff θt j ≤ 39671 / 25000 := fun j => by
    have h0 := abs_le.mp (hstep ((θ 1).W 0 j) _ _ (hgW1 0 j))
    have h1 := abs_le.mp (hstep ((θ 1).W 1 j) _ _ (hgW1 1 j))
    have hc0 := hsc ⟨1, Sum.inl (0, j)⟩; have hc1 := hsc ⟨1, Sum.inl (1, j)⟩
    change (θt 1).W 0 j = (θ 1).W 0 j - t * (1 / 200 : ℝ) * _ at hc0
    change (θt 1).W 1 j = (θ 1).W 1 j - t * (1 / 200 : ℝ) * _ at hc1
    dsimp [tanhReadoutDiff]; rw [hc0, hc1]
    constructor <;> linarith [(hb.hW1_0 j).1, (hb.hW1_0 j).2, (hb.hW1_1 j).1, (hb.hW1_1 j).2, h0.1, h0.2, h1.1, h1.2]
  have hdz : ∀ (j : Fin 2) (p : Fin 3), |tanhProtoZ0 θt j p - tanhProtoZ0 θ j p| ≤
      if p.val = 1 then (34291484375 / 2000000000000 : ℝ) else 30481734375 / 2000000000000 := fun j p => by
    have hw0 := hstep ((θ 0).W j 0) _ (15239 / 10000 : ℝ) (hcoord ⟨0, Sum.inl (j, 0)⟩ fun u => by
      rw [tanh_sampleCEGrad_eq_smul_protoGrad, PiLp.smul_apply, smul_eq_mul, abs_mul]
      change |tanhProtoSignedQ θ _| * |tanhReadoutDiff θ j * tanhProtoS0 θ j _ * tanhProtoX _ 0| ≤ _
      rw [abs_mul, abs_of_nonneg (mul_nonneg (ha.hd_pos j).le (ha.hs_nn j _))]
      generalize tanhProto u = q
      have h1 := hqds j q; have hq_nn := abs_nonneg (tanhProtoSignedQ θ q)
      rcases tanh_fin3_cases q with rfl | rfl | rfl <;> dsimp [tanhProtoX] at h1 ⊢ <;>
        norm_num at h1 ⊢ <;> nlinarith [hq_nn])
    have hw1 := hstep ((θ 0).W j 1) _ ((15239 / 10000 : ℝ) * (1 / 64)) (hcoord ⟨0, Sum.inl (j, 1)⟩ fun u => by
      rw [tanh_sampleCEGrad_eq_smul_protoGrad, PiLp.smul_apply, smul_eq_mul, abs_mul]
      change |tanhProtoSignedQ θ _| * |tanhReadoutDiff θ j * tanhProtoS0 θ j _ * tanhProtoX _ 1| ≤ _
      rw [abs_mul, abs_of_nonneg (mul_nonneg (ha.hd_pos j).le (ha.hs_nn j _))]
      have hx1 : |tanhProtoX (tanhProto u) 1| ≤ 1 / 64 := by
        dsimp [tanhProtoX]; split_ifs <;> simp only [Matrix.cons_val_one] <;> norm_num
      nlinarith [hqds_u j (tanhProto u), abs_nonneg (tanhProtoX (tanhProto u) 1)])
    have hbb := hstep ((θ 0).b j) _ (15239 / 10000 : ℝ) (hcoord ⟨0, Sum.inr j⟩ fun u => by
      rw [tanh_sampleCEGrad_eq_smul_protoGrad, PiLp.smul_apply, smul_eq_mul, abs_mul]
      change |tanhProtoSignedQ θ _| * |tanhReadoutDiff θ j * tanhProtoS0 θ j _| ≤ _
      rw [abs_of_nonneg (mul_nonneg (ha.hd_pos j).le (ha.hs_nn j _))]
      exact hqds_u j (tanhProto u))
    have hc0 := hsc ⟨0, Sum.inl (j, 0)⟩; have hc1 := hsc ⟨0, Sum.inl (j, 1)⟩; have hcb := hsc ⟨0, Sum.inr j⟩
    change (θt 0).W j 0 = (θ 0).W j 0 - t * (1 / 200 : ℝ) * _ at hc0
    change (θt 0).W j 1 = (θ 0).W j 1 - t * (1 / 200 : ℝ) * _ at hc1
    change (θt 0).b j = (θ 0).b j - t * (1 / 200 : ℝ) * _ at hcb
    dsimp [tanhProtoZ0]; rw [hc0, hc1, hcb]
    rw [show ∀ a b c a₀ b₀ c₀ x₀ x₁ : ℝ, (a * x₀ + b * x₁ + c) - (a₀ * x₀ + b₀ * x₁ + c₀) =
      (a - a₀) * x₀ + (b - b₀) * x₁ + (c - c₀) from fun _ _ _ _ _ _ _ _ => by ring]
    refine (abs_add_le _ _).trans ((add_le_add (abs_add_le _ _) le_rfl).trans ?_)
    rw [abs_mul, abs_mul]
    rw [sub_sub_cancel_left, abs_neg, abs_mul, abs_mul,
      abs_of_pos (by norm_num : (0 : ℝ) < 1 / 200)] at hw0 hw1 hbb
    rcases tanh_fin3_cases p with rfl | rfl | rfl <;> dsimp [tanhProtoX] <;> norm_num <;> linarith
  have hz0 : ∀ j, 86077 / 1000000 ≤ tanhProtoZ0 θt j 0 ∧ tanhProtoZ0 θt j 0 ≤ 726493 / 500000 := fun j => by
    have h := abs_le.mp (hdz j 0); norm_num at h
    constructor <;> linarith [(tanh_box_protoZ0 hb j).1.1, (tanh_box_protoZ0 hb j).1.2]
  have hz1 : ∀ j, 90031 / 1000000 ≤ tanhProtoZ0 θt j 1 ∧ tanhProtoZ0 θt j 1 ≤ 1633601 / 1000000 := fun j => by
    have h := abs_le.mp (hdz j 1); norm_num at h
    constructor <;> linarith [(tanh_box_protoZ0 hb j).2.1.1, (tanh_box_protoZ0 hb j).2.1.2]
  have he := tanh_exp_bounds
  have hh0_lo : ∀ j, (17173 / 200000 : ℝ) ≤ tanhProtoH0 θt j 0 := fun j =>
    (by norm_num : (17173 / 200000 : ℝ) ≤
      ((59393037 / 50000000 : ℝ) - 1) / ((59393037 / 50000000 : ℝ) + 1)).trans
      (le_tanh_of_le_exp (by norm_num) (he.2.2.2.2.2.2.2.1.trans (Real.exp_le_exp.mpr (by linarith [(hz0 j).1]))))
  have hh1_lo : ∀ j, (179577 / 2000000 : ℝ) ≤ tanhProtoH0 θt j 1 := fun j =>
    (by norm_num : (179577 / 2000000 : ℝ) ≤
      ((119729159 / 100000000 : ℝ) - 1) / ((119729159 / 100000000 : ℝ) + 1)).trans
      (le_tanh_of_le_exp (by norm_num) (he.2.2.2.2.2.2.2.2.1.trans (Real.exp_le_exp.mpr (by linarith [(hz1 j).1]))))
  have hh0_hi : ∀ j, tanhProtoH0 θt j 0 ≤ 4481409 / 5000000 := fun j =>
    (tanh_le_of_exp_le (by norm_num) ((Real.exp_le_exp.mpr (by linarith [(hz0 j).2])).trans he.2.2.2.2.2.2.2.2.2.1)).trans (by norm_num)
  have hh1_hi : ∀ j, tanhProtoH0 θt j 1 ≤ 144777 / 156250 := fun j =>
    (tanh_le_of_exp_le (by norm_num) ((Real.exp_le_exp.mpr (by linarith [(hz1 j).2])).trans he.2.2.2.2.2.2.2.2.2.2)).trans (by norm_num)
  refine ⟨⟨fun j => (hd j).1, fun j => (hd j).2,
    fun j p => by
      rcases tanh_fin3_cases p with rfl | rfl | rfl
      · exact (witness_tanh_pos_of_pos (by linarith [(hz0 j).1])).le
      · exact (witness_tanh_pos_of_pos (by linarith [(hz1 j).1])).le
      · rw [show tanhProtoH0 θt j 2 = tanhProtoH0 θt j 0 from rfl]
        exact (witness_tanh_pos_of_pos (by linarith [(hz0 j).1])).le,
    fun j p => by
      rcases tanh_fin3_cases p with rfl | rfl | rfl <;> norm_num
      · exact hh0_hi j
      · exact hh1_hi j
      · exact hh0_hi j,
    fun j _ => (witness_tanh_deriv_range _).1.le,
    fun j p => by
      rcases tanh_fin3_cases p with rfl | rfl | rfl <;> norm_num <;> dsimp [tanhProtoS0]
      · nlinarith [hh0_lo j]
      · nlinarith [hh1_lo j]
      · change 1 - (tanhProtoH0 θt j 0) ^ 2 ≤ _; nlinarith [hh0_lo j]⟩,
    fun j => ⟨by have h := hdz j 0; norm_num at h; exact h.trans (by norm_num),
      by have h := hdz j 1; norm_num at h; exact h.trans (by norm_num)⟩⟩

end
end
end Paper.CoherentFitting
