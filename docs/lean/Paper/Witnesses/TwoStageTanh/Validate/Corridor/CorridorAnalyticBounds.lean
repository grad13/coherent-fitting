module

public import Paper.Witnesses.TwoStageTanh.Validate.Corridor.BackpropUnpacking
public import Paper.Derived.CorridorSupBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.TwoStageTanh.Validate.Corridor.CorridorAnalyticBounds — Box, Sample-Grad & Segment Analytic Bounds

Derives dyadic rational interval enclosures on `TsBoxBounds` for `tsProtoZ0`, `tsProtoH0`,
`tsProtoS0`, `tsProtoLogit`, `tsProtoMargin`, `tsProtoSoftmax`, and CE residuals
`tsProtoCEOutGrad` across all 4 prototypes `p : Fin 4`; proves all 27 `tsConeGradCap`
per-coordinate sample gradient bounds (`G_cone = 1`), the Euclidean norm bound
`‖g_u‖ ≤ 6251573 / 1000000`, 1-step segment box enclosure (`TsSegBoxBounds`), and `ts_hseg_smooth`.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Interval, Exponential, Averaging & Box Preactivation Helpers -/

private lemma ts_exp_lb8 {x : ℝ} (hx : 0 ≤ x) :
    1 + x + x ^ 2 / 2 + x ^ 3 / 6 + x ^ 4 / 24 + x ^ 5 / 120 + x ^ 6 / 720 + x ^ 7 / 5040 ≤ Real.exp x := by
  have hs := Real.sum_le_exp_of_nonneg hx 8
  simp only [Finset.sum_range_succ] at hs; norm_num [Nat.factorial] at hs; linarith

private lemma ts_exp_ub16 {z mid cap : ℝ} (_hz0 : 0 ≤ z) (hz1 : z / 16 ≤ 1)
    (hmid : 1 + (z / 16) + (z / 16) ^ 2 / 2 + (z / 16) ^ 3 / 6 + (z / 16) ^ 4 / 24 +
      (z / 16) ^ 5 / 120 + (z / 16) ^ 6 / 720 + (z / 16) ^ 7 / 5040 + (z / 16) ^ 8 / 35840 ≤ mid)
    (hcap : mid ^ 16 ≤ cap) : Real.exp z ≤ cap := by
  have hx0 : 0 ≤ z / 16 := by positivity
  have hb := Real.exp_bound (x := z / 16) (by rw [abs_of_nonneg hx0]; exact hz1) (n := 8) (by norm_num)
  simp only [Finset.sum_range_succ] at hb
  have hhb := (abs_le.mp hb).2; rw [abs_of_nonneg hx0] at hhb; norm_num [Nat.factorial] at hhb
  rw [show z = (16 : ℕ) * (z / 16) by ring, Real.exp_nat_mul]
  exact (pow_le_pow_left₀ (Real.exp_pos _).le (by linarith) 16).trans hcap

private lemma ts_tanh_le_of_exp_le {z E : ℝ} (_hE : 0 < E) (h : Real.exp (2 * z) ≤ E) : Real.tanh z ≤ (E - 1) / (E + 1) := by
  rw [witness_tanh_eq_exp2, div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith [Real.exp_pos (2 * z)]

private lemma ts_le_tanh_of_le_exp {z E : ℝ} (_hE : 0 < E) (h : E ≤ Real.exp (2 * z)) : (E - 1) / (E + 1) ≤ Real.tanh z := by
  rw [witness_tanh_eq_exp2, div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith [Real.exp_pos (2 * z)]

private lemma ts_tanh_pos_iv {z zlo zhi Elo Ehi hlo hhi : ℝ} (hEo : 0 < Elo) (hEi : 0 < Ehi)
    (hzl : zlo ≤ z) (hzh : z ≤ zhi) (he1 : Elo ≤ Real.exp (2 * zlo)) (he2 : Real.exp (2 * zhi) ≤ Ehi)
    (hl : hlo ≤ (Elo - 1) / (Elo + 1)) (hh : (Ehi - 1) / (Ehi + 1) ≤ hhi) : hlo ≤ Real.tanh z ∧ Real.tanh z ≤ hhi :=
  ⟨hl.trans (ts_le_tanh_of_le_exp hEo (he1.trans (Real.exp_le_exp.mpr (by linarith)))),
   (ts_tanh_le_of_exp_le hEi ((Real.exp_le_exp.mpr (by linarith)).trans he2)).trans hh⟩

private lemma ts_mul_const_iv {a y y₀ y₁ lo hi : ℝ} (hy : y₀ ≤ y ∧ y ≤ y₁)
    (h0 : lo ≤ a * y₀ ∧ a * y₀ ≤ hi) (h1 : lo ≤ a * y₁ ∧ a * y₁ ≤ hi) : lo ≤ a * y ∧ a * y ≤ hi := by
  by_cases ha : 0 ≤ a
  · exact ⟨h0.1.trans (mul_le_mul_of_nonneg_left hy.1 ha), (mul_le_mul_of_nonneg_left hy.2 ha).trans h1.2⟩
  · have ha' : a ≤ 0 := le_of_not_ge ha
    exact ⟨h1.1.trans (mul_le_mul_of_nonpos_left hy.2 ha'), (mul_le_mul_of_nonpos_left hy.1 ha').trans h0.2⟩

private lemma ts_mul_iv {x y x₀ x₁ y₀ y₁ : ℝ} (hx : x₀ ≤ x ∧ x ≤ x₁) (hy : y₀ ≤ y ∧ y ≤ y₁) :
    min (min (x₀ * y₀) (x₀ * y₁)) (min (x₁ * y₀) (x₁ * y₁)) ≤ x * y ∧
      x * y ≤ max (max (x₀ * y₀) (x₀ * y₁)) (max (x₁ * y₀) (x₁ * y₁)) := by
  refine ts_mul_const_iv hy ?_ ?_
  · rw [mul_comm x y₀]
    exact ts_mul_const_iv hx
      ⟨by rw [mul_comm y₀ x₀]; exact (min_le_left _ _).trans (min_le_left _ _),
       by rw [mul_comm y₀ x₀]; exact (le_max_left _ _).trans (le_max_left _ _)⟩
      ⟨by rw [mul_comm y₀ x₁]; exact (min_le_right _ _).trans (min_le_left _ _),
       by rw [mul_comm y₀ x₁]; exact (le_max_left _ _).trans (le_max_right _ _)⟩
  · rw [mul_comm x y₁]
    exact ts_mul_const_iv hx
      ⟨by rw [mul_comm y₁ x₀]; exact (min_le_left _ _).trans (min_le_right _ _),
       by rw [mul_comm y₁ x₀]; exact (le_max_right _ _).trans (le_max_left _ _)⟩
      ⟨by rw [mul_comm y₁ x₁]; exact (min_le_right _ _).trans (min_le_right _ _),
       by rw [mul_comm y₁ x₁]; exact (le_max_right _ _).trans (le_max_right _ _)⟩

private lemma ts_sum4_iv {w h : Fin 4 → ℝ} {b w01l w01h w23l w23h bl bh h01l h01h h23l h23h lo hi : ℝ}
    (hw01 : ∀ j : Fin 4, j.val < 2 → w01l ≤ w j ∧ w j ≤ w01h) (hw23 : ∀ j : Fin 4, 2 ≤ j.val → w23l ≤ w j ∧ w j ≤ w23h)
    (hb : bl ≤ b ∧ b ≤ bh) (hh01 : ∀ j : Fin 4, j.val < 2 → h01l ≤ h j ∧ h j ≤ h01h) (hh23 : ∀ j : Fin 4, 2 ≤ j.val → h23l ≤ h j ∧ h j ≤ h23h)
    (hlo : lo ≤ 2 * min (min (w01l * h01l) (w01l * h01h)) (min (w01h * h01l) (w01h * h01h)) +
      2 * min (min (w23l * h23l) (w23l * h23h)) (min (w23h * h23l) (w23h * h23h)) + bl)
    (hhi : 2 * max (max (w01l * h01l) (w01l * h01h)) (max (w01h * h01l) (w01h * h01h)) +
      2 * max (max (w23l * h23l) (w23l * h23h)) (max (w23h * h23l) (w23h * h23h)) + bh ≤ hi) :
    lo ≤ (∑ j : Fin 4, w j * h j) + b ∧ (∑ j : Fin 4, w j * h j) + b ≤ hi := by
  have a0 := ts_mul_iv (hw01 0 (by decide)) (hh01 0 (by decide)); have a1 := ts_mul_iv (hw01 1 (by decide)) (hh01 1 (by decide))
  have a2 := ts_mul_iv (hw23 2 (by decide)) (hh23 2 (by decide)); have a3 := ts_mul_iv (hw23 3 (by decide)) (hh23 3 (by decide))
  rw [Fin.sum_univ_four]; exact ⟨by linarith [hb.1], by linarith [hb.2]⟩

lemma ts_avg_abs_le (f : Fin 1024 → ℝ) (B : Fin 512 → Fin 1024) {C : ℝ} (hf : ∀ u, |f u| ≤ C) :
    |(512 : ℝ)⁻¹ * ∑ m : Fin 512, f (B m)| ≤ C := by
  rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < (512 : ℝ)⁻¹)]
  calc (512 : ℝ)⁻¹ * |∑ m : Fin 512, f (B m)|
      ≤ (512 : ℝ)⁻¹ * ∑ m : Fin 512, |f (B m)| :=
        mul_le_mul_of_nonneg_left (Finset.abs_sum_le_sum_abs _ _) (by norm_num)
    _ ≤ (512 : ℝ)⁻¹ * ∑ _m : Fin 512, C :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hf (B m)) (by norm_num)
    _ = C := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

lemma ts_avg_euclid_norm_le {E : Type*} [SeminormedAddCommGroup E] [NormedSpace ℝ E]
    (f : Fin 1024 → E) (B : Fin 512 → Fin 1024) {C : ℝ} (hf : ∀ u, ‖f u‖ ≤ C) :
    ‖(512 : ℝ)⁻¹ • ∑ m : Fin 512, f (B m)‖ ≤ C := by
  rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < (512 : ℝ)⁻¹)]
  calc (512 : ℝ)⁻¹ * ‖∑ m : Fin 512, f (B m)‖
      ≤ (512 : ℝ)⁻¹ * ∑ m : Fin 512, ‖f (B m)‖ :=
        mul_le_mul_of_nonneg_left (norm_sum_le _ _) (by norm_num)
    _ ≤ (512 : ℝ)⁻¹ * ∑ _m : Fin 512, C :=
        mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun m _ => hf (B m)) (by norm_num)
    _ = C := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring

lemma ts_euclidMiniBatchCEGrad_eq_avg (B : Fin 512 → Fin 1024) (θ : VanillaParams tsSetting.model) :
    vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ) =
      (512 : ℝ)⁻¹ • ∑ m : Fin 512, vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting (B m) θ) := by
  have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  ext ⟨i, s⟩
  have h1 : vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ) ⟨i, s⟩ =
      (512 : ℝ)⁻¹ * ∑ m : Fin 512,
        vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting (B m) θ) ⟨i, s⟩ := by
    unfold vanillaEuclidMiniBatchCEGrad vanillaMiniBatchCEGrad
    cases s <;> simp only [hrt] <;> rfl
  rw [h1, PiLp.smul_apply, euclid_sum_apply, smul_eq_mul]

lemma ts_box_protoZ0 {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (j : Fin 4) :
    (if j.val < 2 then (11083/65536 ≤ tsProtoZ0 θ j 0 ∧ tsProtoZ0 θ j 0 ≤ 743107/262144) ∧
      (42733/262144 ≤ tsProtoZ0 θ j 1 ∧ tsProtoZ0 θ j 1 ≤ 185377/65536) ∧ (-7563/4096 ≤ tsProtoZ0 θ j 2 ∧ tsProtoZ0 θ j 2 ≤ 13417/16384)
    else (55725/262144 ≤ tsProtoZ0 θ j 0 ∧ tsProtoZ0 θ j 0 ≤ 70101/131072) ∧
      (28627/131072 ≤ tsProtoZ0 θ j 1 ∧ tsProtoZ0 θ j 1 ≤ 141731/262144) ∧ (-3497/8192 ≤ tsProtoZ0 θ j 2 ∧ tsProtoZ0 θ j 2 ≤ -1715/16384)) ∧
    tsProtoZ0 θ j 3 = tsProtoZ0 θ j 0 := by
  refine ⟨?_, rfl⟩; dsimp [tsProtoZ0, tsProtoX]; split_ifs with hj
  · obtain ⟨w0l, w0h⟩ := hb.hW0_01_0 j hj; obtain ⟨w1l, w1h⟩ := hb.hW0_01_1 j hj; obtain ⟨bl, bh⟩ := hb.hb0_01 j hj
    exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩
  · have hj' : 2 ≤ j.val := by omega
    obtain ⟨w0l, w0h⟩ := hb.hW0_23_0 j hj'; obtain ⟨w1l, w1h⟩ := hb.hW0_23_1 j hj'; obtain ⟨bl, bh⟩ := hb.hb0_23 j hj'
    exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩

lemma ts_box_readoutDiff {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (j : Fin 4) :
    if j.val < 2 then (7593/4096 ≤ tsReadoutDiff θ 0 1 j ∧ tsReadoutDiff θ 0 1 j ≤ 5161/2048) ∧
      (3797/2048 ≤ tsReadoutDiff θ 0 2 j ∧ tsReadoutDiff θ 0 2 j ≤ 10323/4096) ∧ (-523/2048 ≤ tsReadoutDiff θ 1 2 j ∧ tsReadoutDiff θ 1 2 j ≤ 131/512)
    else (-41/4096 ≤ tsReadoutDiff θ 0 1 j ∧ tsReadoutDiff θ 0 1 j ≤ 637/2048) ∧
      (-5/512 ≤ tsReadoutDiff θ 0 2 j ∧ tsReadoutDiff θ 0 2 j ≤ 1275/4096) ∧ (-63/512 ≤ tsReadoutDiff θ 1 2 j ∧ tsReadoutDiff θ 1 2 j ≤ 253/2048) := by
  dsimp [tsReadoutDiff]; split_ifs with hj
  · obtain ⟨w0l, w0h⟩ := hb.hW1_0_01 j hj; obtain ⟨w1l, w1h⟩ := hb.hW1_1_01 j hj; obtain ⟨w2l, w2h⟩ := hb.hW1_2_01 j hj
    exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩
  · have hj' : 2 ≤ j.val := by omega
    obtain ⟨w0l, w0h⟩ := hb.hW1_0_23 j hj'; obtain ⟨w1l, w1h⟩ := hb.hW1_1_23 j hj'; obtain ⟨w2l, w2h⟩ := hb.hW1_2_23 j hj'
    exact ⟨⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩, ⟨by linarith, by linarith⟩⟩

/-! ## Section 2: Certified `tanh`/`sech²`, `tsProtoLogit` & `tsProtoMargin` Box Bounds -/

private lemma ts_box_tanh_exp :
    (70122893/50000000 : ℝ) ≤ Real.exp (2*(11083/65536)) ∧ Real.exp (2*(743107/262144)) ≤ 3623461981/12500000 ∧
    (1912271/1250000 : ℝ) ≤ Real.exp (2*(55725/262144)) ∧ Real.exp (2*(70101/131072)) ≤ 291437819/100000000 ∧
    (27709053/20000000 : ℝ) ≤ Real.exp (2*(42733/262144)) ∧ Real.exp (2*(185377/65536)) ≤ 1431810563/5000000 ∧
    (154776713/100000000 : ℝ) ≤ Real.exp (2*(28627/131072)) ∧ Real.exp (2*(141731/262144)) ≤ 14742871/5000000 ∧
    Real.exp (2*(7563/4096)) ≤ 4015998483/100000000 ∧ Real.exp (2*(13417/16384)) ≤ 514393043/100000000 ∧
    Real.exp (2*(3497/8192)) ≤ 11742301/5000000 ∧ (24657543/20000000 : ℝ) ≤ Real.exp (2*(1715/16384)) :=
  ⟨le_trans (by norm_num) (ts_exp_lb8 (by norm_num)), ts_exp_ub16 (mid := 35631029/25000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
   le_trans (by norm_num) (ts_exp_lb8 (by norm_num)), ts_exp_ub16 (mid := 106913887/100000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
   le_trans (by norm_num) (ts_exp_lb8 (by norm_num)), ts_exp_ub16 (mid := 1112621/781250) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
   le_trans (by norm_num) (ts_exp_lb8 (by norm_num)), ts_exp_ub16 (mid := 13373983/12500000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
   ts_exp_ub16 (mid := 125961289/100000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num), ts_exp_ub16 (mid := 55389309/50000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
   ts_exp_ub16 (mid := 10548093/10000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num), le_trans (by norm_num) (ts_exp_lb8 (by norm_num))⟩

/-- Dyadic rational box intervals for hidden activations `tsProtoH0` and derivatives `tsProtoS0`. -/
structure TsBoxHS (θ : VanillaParams tsSetting.model) : Prop where
  hh01_0 : ∀ j : Fin 4, j.val < 2 → 209399 / 1250000 ≤ tsProtoH0 θ j 0 ∧ tsProtoH0 θ j 0 ≤ 9931243 / 10000000
  hs01_0 : ∀ j : Fin 4, j.val < 2 → 137041 / 10000000 ≤ tsProtoS0 θ j 0 ∧ tsProtoS0 θ j 0 ≤ 4859687 / 5000000
  hh23_0 : ∀ j : Fin 4, 2 ≤ j.val → 2094289 / 10000000 ≤ tsProtoH0 θ j 0 ∧ tsProtoH0 θ j 0 ≤ 611329 / 1250000
  hs23_0 : ∀ j : Fin 4, 2 ≤ j.val → 7608171 / 10000000 ≤ tsProtoS0 θ j 0 ∧ tsProtoS0 θ j 0 ≤ 2390349 / 2500000
  hh01_1 : ∀ j : Fin 4, j.val < 2 → 807923 / 5000000 ≤ tsProtoH0 θ j 1 ∧ tsProtoH0 θ j 1 ≤ 4965201 / 5000000
  hs01_1 : ∀ j : Fin 4, j.val < 2 → 138711 / 10000000 ≤ tsProtoS0 θ j 1 ∧ tsProtoS0 θ j 1 ≤ 1947781 / 2000000
  hh23_1 : ∀ j : Fin 4, 2 ≤ j.val → 537497 / 2500000 ≤ tsProtoH0 θ j 1 ∧ tsProtoH0 θ j 1 ≤ 4934881 / 10000000
  hs23_1 : ∀ j : Fin 4, 2 ≤ j.val → 3782347 / 5000000 ≤ tsProtoS0 θ j 1 ∧ tsProtoS0 θ j 1 ≤ 2384439 / 2500000
  hh01_2 : ∀ j : Fin 4, j.val < 2 → -2378523 / 2500000 ≤ tsProtoH0 θ j 2 ∧ tsProtoH0 θ j 2 ≤ 1348951 / 2000000
  hs01_2 : ∀ j : Fin 4, j.val < 2 → 189641 / 2000000 ≤ tsProtoS0 θ j 2 ∧ tsProtoS0 θ j 2 ≤ 1
  hh23_2 : ∀ j : Fin 4, 2 ≤ j.val → -2013553 / 5000000 ≤ tsProtoH0 θ j 2 ∧ tsProtoH0 θ j 2 ≤ -521473 / 5000000
  hs23_2 : ∀ j : Fin 4, 2 ≤ j.val → 8378241 / 10000000 ≤ tsProtoS0 θ j 2 ∧ tsProtoS0 θ j 2 ≤ 9891227 / 10000000

lemma ts_box_hs {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) : TsBoxHS θ := by
  have he := ts_box_tanh_exp; have hz := fun j => ts_box_protoZ0 hb j
  have hh01_0 : ∀ j : Fin 4, j.val < 2 → 209399 / 1250000 ≤ tsProtoH0 θ j 0 ∧ tsProtoH0 θ j 0 ≤ 9931243 / 10000000 := fun j hj => by
    have h := (hz j).1; simp only [hj, ↓reduceIte] at h; exact ts_tanh_pos_iv (by norm_num) (by norm_num) h.1.1 h.1.2 he.1 he.2.1 (by norm_num) (by norm_num)
  have hh23_0 : ∀ j : Fin 4, 2 ≤ j.val → 2094289 / 10000000 ≤ tsProtoH0 θ j 0 ∧ tsProtoH0 θ j 0 ≤ 611329 / 1250000 := fun j hj => by
    have h := (hz j).1; simp only [show ¬j.val < 2 by omega, ↓reduceIte] at h; exact ts_tanh_pos_iv (by norm_num) (by norm_num) h.1.1 h.1.2 he.2.2.1 he.2.2.2.1 (by norm_num) (by norm_num)
  have hh01_1 : ∀ j : Fin 4, j.val < 2 → 807923 / 5000000 ≤ tsProtoH0 θ j 1 ∧ tsProtoH0 θ j 1 ≤ 4965201 / 5000000 := fun j hj => by
    have h := (hz j).1; simp only [hj, ↓reduceIte] at h; exact ts_tanh_pos_iv (by norm_num) (by norm_num) h.2.1.1 h.2.1.2 he.2.2.2.2.1 he.2.2.2.2.2.1 (by norm_num) (by norm_num)
  have hh23_1 : ∀ j : Fin 4, 2 ≤ j.val → 537497 / 2500000 ≤ tsProtoH0 θ j 1 ∧ tsProtoH0 θ j 1 ≤ 4934881 / 10000000 := fun j hj => by
    have h := (hz j).1; simp only [show ¬j.val < 2 by omega, ↓reduceIte] at h; exact ts_tanh_pos_iv (by norm_num) (by norm_num) h.2.1.1 h.2.1.2 he.2.2.2.2.2.2.1 he.2.2.2.2.2.2.2.1 (by norm_num) (by norm_num)
  have hh01_2 : ∀ j : Fin 4, j.val < 2 → -2378523/2500000 ≤ tsProtoH0 θ j 2 ∧ tsProtoH0 θ j 2 ≤ 1348951/2000000 := fun j hj => by
    have h := (hz j).1; simp only [hj, ↓reduceIte] at h
    have hlo : Real.tanh (-tsProtoZ0 θ j 2) ≤ 2378523 / 2500000 :=
      (ts_tanh_le_of_exp_le (by norm_num : (0 : ℝ) < 4015998483/100000000) ((Real.exp_le_exp.mpr (by linarith [h.2.2.1])).trans he.2.2.2.2.2.2.2.2.1)).trans (by norm_num)
    rw [Real.tanh_neg] at hlo; dsimp [tsProtoH0]
    exact ⟨by linarith, (ts_tanh_le_of_exp_le (by norm_num) ((Real.exp_le_exp.mpr (by linarith [h.2.2.2])).trans he.2.2.2.2.2.2.2.2.2.1)).trans (by norm_num)⟩
  have hh23_2 : ∀ j : Fin 4, 2 ≤ j.val → -2013553/5000000 ≤ tsProtoH0 θ j 2 ∧ tsProtoH0 θ j 2 ≤ -521473/5000000 := fun j hj => by
    have h := (hz j).1; simp only [show ¬j.val < 2 by omega, ↓reduceIte] at h
    have hlo : Real.tanh (-tsProtoZ0 θ j 2) ≤ 2013553 / 5000000 :=
      (ts_tanh_le_of_exp_le (by norm_num : (0 : ℝ) < 11742301/5000000) ((Real.exp_le_exp.mpr (by linarith [h.2.2.1])).trans he.2.2.2.2.2.2.2.2.2.2.1)).trans (by norm_num)
    have hhi : (521473/5000000 : ℝ) ≤ Real.tanh (-tsProtoZ0 θ j 2) :=
      (by norm_num : (521473/5000000 : ℝ) ≤ ((24657543/20000000 : ℝ) - 1)/((24657543/20000000 : ℝ) + 1)).trans
        (ts_le_tanh_of_le_exp (z := -tsProtoZ0 θ j 2) (by norm_num) (he.2.2.2.2.2.2.2.2.2.2.2.trans (Real.exp_le_exp.mpr (by linarith [h.2.2.2]))))
    rw [Real.tanh_neg] at hlo hhi; dsimp [tsProtoH0]; exact ⟨by linarith, by linarith⟩
  refine ⟨hh01_0, fun j hj => ?_, hh23_0, fun j hj => ?_, hh01_1, fun j hj => ?_, hh23_1,
    fun j hj => ?_, hh01_2, fun j hj => ?_, hh23_2, fun j hj => ?_⟩ <;> dsimp [tsProtoS0]
  · have h := hh01_0 j hj; constructor <;> nlinarith [h.1, h.2]
  · have h := hh23_0 j hj; constructor <;> nlinarith [h.1, h.2]
  · have h := hh01_1 j hj; constructor <;> nlinarith [h.1, h.2]
  · have h := hh23_1 j hj; constructor <;> nlinarith [h.1, h.2]
  · have h := hh01_2 j hj; exact ⟨by nlinarith [h.1, h.2], by linarith [sq_nonneg (tsProtoH0 θ j 2)]⟩
  · have h := hh23_2 j hj; constructor <;> nlinarith [h.1, h.2]

lemma ts_box_protoLogit {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (hs : TsBoxHS θ) :
    ((2842103/5000000 ≤ tsProtoLogit θ 0 0 ∧ tsProtoLogit θ 0 0 ≤ 48602601/10000000) ∧
     (-685969/625000 ≤ tsProtoLogit θ 1 0 ∧ tsProtoLogit θ 1 0 ≤ -119131/5000000) ∧ (-438919/400000 ≤ tsProtoLogit θ 2 0 ∧ tsProtoLogit θ 2 0 ≤ -60367/2500000)) ∧
    ((2738669/5000000 ≤ tsProtoLogit θ 0 1 ∧ tsProtoLogit θ 0 1 ≤ 48616053/10000000) ∧
     (-5492669/5000000 ≤ tsProtoLogit θ 1 1 ∧ tsProtoLogit θ 1 1 ≤ -112109/5000000) ∧ (-10982831/10000000 ≤ tsProtoLogit θ 2 1 ∧ tsProtoLogit θ 2 1 ≤ -28427/1250000)) ∧
    ((-42557377/10000000 ≤ tsProtoLogit θ 0 2 ∧ tsProtoLogit θ 0 2 ≤ 33054129/10000000) ∧
     (-1500451/2000000 ≤ tsProtoLogit θ 1 2 ∧ tsProtoLogit θ 1 2 ≤ 1011199/1250000) ∧ (-7493817/10000000 ≤ tsProtoLogit θ 2 2 ∧ tsProtoLogit θ 2 2 ≤ 2024051/2500000)) ∧
    (∀ c : Fin 3, tsProtoLogit θ c 3 = tsProtoLogit θ c 0) :=
  ⟨⟨ts_sum4_iv hb.hW1_0_01 hb.hW1_0_23 hb.hb1_0 hs.hh01_0 hs.hh23_0 (by norm_num) (by norm_num),
    ts_sum4_iv hb.hW1_1_01 hb.hW1_1_23 hb.hb1_1 hs.hh01_0 hs.hh23_0 (by norm_num) (by norm_num), ts_sum4_iv hb.hW1_2_01 hb.hW1_2_23 hb.hb1_2 hs.hh01_0 hs.hh23_0 (by norm_num) (by norm_num)⟩,
   ⟨ts_sum4_iv hb.hW1_0_01 hb.hW1_0_23 hb.hb1_0 hs.hh01_1 hs.hh23_1 (by norm_num) (by norm_num),
    ts_sum4_iv hb.hW1_1_01 hb.hW1_1_23 hb.hb1_1 hs.hh01_1 hs.hh23_1 (by norm_num) (by norm_num), ts_sum4_iv hb.hW1_2_01 hb.hW1_2_23 hb.hb1_2 hs.hh01_1 hs.hh23_1 (by norm_num) (by norm_num)⟩,
   ⟨ts_sum4_iv hb.hW1_0_01 hb.hW1_0_23 hb.hb1_0 hs.hh01_2 hs.hh23_2 (by norm_num) (by norm_num),
    ts_sum4_iv hb.hW1_1_01 hb.hW1_1_23 hb.hb1_1 hs.hh01_2 hs.hh23_2 (by norm_num) (by norm_num), ts_sum4_iv hb.hW1_2_01 hb.hW1_2_23 hb.hb1_2 hs.hh01_2 hs.hh23_2 (by norm_num) (by norm_num)⟩, fun _ => rfl⟩

lemma ts_box_protoMargin {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (hs : TsBoxHS θ) :
    ((5922469/10000000 ≤ tsProtoMargin θ 0 1 0 ∧ tsProtoMargin θ 0 1 0 ≤ 7447263/1250000) ∧
     (237027/400000 ≤ tsProtoMargin θ 0 2 0 ∧ tsProtoMargin θ 0 2 0 ≤ 2383023/400000) ∧ (-1104917/1250000 ≤ tsProtoMargin θ 1 2 0 ∧ tsProtoMargin θ 1 2 0 ≤ 1768809/2000000)) ∧
    ((1425389/2500000 ≤ tsProtoMargin θ 0 1 1 ∧ tsProtoMargin θ 0 1 1 ≤ 59601391/10000000) ∧
     (1140951/2000000 ≤ tsProtoMargin θ 0 2 1 ∧ tsProtoMargin θ 0 2 1 ≤ 14899721/2500000) ∧ (-2212449/2500000 ≤ tsProtoMargin θ 1 2 1 ∧ tsProtoMargin θ 1 2 1 ≤ 8854547/10000000)) ∧
    ((-50646969/10000000 ≤ tsProtoMargin θ 0 1 2 ∧ tsProtoMargin θ 0 1 2 ≤ 1267387/312500) ∧
     (-50653581/10000000 ≤ tsProtoMargin θ 0 2 2 ∧ tsProtoMargin θ 0 2 2 ≤ 8109589/2000000) ∧ (-1685399/2000000 ≤ tsProtoMargin θ 1 2 2 ∧ tsProtoMargin θ 1 2 2 ≤ 1680801/2000000)) ∧
    (∀ a b : Fin 3, tsProtoMargin θ a b 3 = tsProtoMargin θ a b 0) := by
  have hd := fun j => ts_box_readoutDiff hb j
  have h01 := fun (j : Fin 4) (hj : j.val < 2) => by have h := hd j; simp only [hj, ↓reduceIte] at h; exact h
  have h23 := fun (j : Fin 4) (hj : 2 ≤ j.val) => by have h := hd j; simp only [show ¬j.val < 2 by omega, ↓reduceIte] at h; exact h
  have hb01 : (-39/4096 - 39/4096 : ℝ) ≤ (θ 1).b 0 - (θ 1).b 1 ∧ (θ 1).b 0 - (θ 1).b 1 ≤ 411/1024 + 1011/4096 := ⟨by linarith [hb.hb1_0.1, hb.hb1_1.2], by linarith [hb.hb1_0.2, hb.hb1_1.1]⟩
  have hb02 : (-39/4096 - 39/4096 : ℝ) ≤ (θ 1).b 0 - (θ 1).b 2 ∧ (θ 1).b 0 - (θ 1).b 2 ≤ 411/1024 + 1007/4096 := ⟨by linarith [hb.hb1_0.1, hb.hb1_2.2], by linarith [hb.hb1_0.2, hb.hb1_2.1]⟩
  have hb12 : (-1011/4096 - 39/4096 : ℝ) ≤ (θ 1).b 1 - (θ 1).b 2 ∧ (θ 1).b 1 - (θ 1).b 2 ≤ 39/4096 + 1007/4096 := ⟨by linarith [hb.hb1_1.1, hb.hb1_2.2], by linarith [hb.hb1_1.2, hb.hb1_2.1]⟩
  exact ⟨⟨ts_sum4_iv (fun j hj => (h01 j hj).1) (fun j hj => (h23 j hj).1) hb01 hs.hh01_0 hs.hh23_0 (by norm_num) (by norm_num),
      ts_sum4_iv (fun j hj => (h01 j hj).2.1) (fun j hj => (h23 j hj).2.1) hb02 hs.hh01_0 hs.hh23_0 (by norm_num) (by norm_num), ts_sum4_iv (fun j hj => (h01 j hj).2.2) (fun j hj => (h23 j hj).2.2) hb12 hs.hh01_0 hs.hh23_0 (by norm_num) (by norm_num)⟩,
    ⟨ts_sum4_iv (fun j hj => (h01 j hj).1) (fun j hj => (h23 j hj).1) hb01 hs.hh01_1 hs.hh23_1 (by norm_num) (by norm_num),
      ts_sum4_iv (fun j hj => (h01 j hj).2.1) (fun j hj => (h23 j hj).2.1) hb02 hs.hh01_1 hs.hh23_1 (by norm_num) (by norm_num), ts_sum4_iv (fun j hj => (h01 j hj).2.2) (fun j hj => (h23 j hj).2.2) hb12 hs.hh01_1 hs.hh23_1 (by norm_num) (by norm_num)⟩,
    ⟨ts_sum4_iv (fun j hj => (h01 j hj).1) (fun j hj => (h23 j hj).1) hb01 hs.hh01_2 hs.hh23_2 (by norm_num) (by norm_num),
      ts_sum4_iv (fun j hj => (h01 j hj).2.1) (fun j hj => (h23 j hj).2.1) hb02 hs.hh01_2 hs.hh23_2 (by norm_num) (by norm_num), ts_sum4_iv (fun j hj => (h01 j hj).2.2) (fun j hj => (h23 j hj).2.2) hb12 hs.hh01_2 hs.hh23_2 (by norm_num) (by norm_num)⟩, fun _ _ => rfl⟩

/-! ## Section 3: Softmax, CE Residuals, Per-Coordinate `tsConeGradCap` & `‖g_u‖` Bounds -/

private lemma ts_box_margin_exp :
    ((18080459/10000000 : ℝ) ≤ Real.exp (5922469/10000000) ∧ Real.exp (7447263/1250000) ≤ 3867624511/10000000 ∧
     (18086257/10000000 : ℝ) ≤ Real.exp (237027/400000) ∧ Real.exp (2383023/400000) ≤ 3866648099/10000000 ∧
     Real.exp (1104917/1250000) ≤ 24204021/10000000 ∧ Real.exp (1768809/2000000) ≤ 756733/312500) ∧
    ((17685419/10000000 : ℝ) ≤ Real.exp (1425389/2500000) ∧ Real.exp (59601391/10000000) ≤ 3876640577/10000000 ∧
     (17691077/10000000 : ℝ) ≤ Real.exp (1140951/2000000) ∧ Real.exp (14899721/2500000) ≤ 242229411/625000 ∧
     Real.exp (2212449/2500000) ≤ 4845871/2000000 ∧ Real.exp (8854547/10000000) ≤ 193927/80000) ∧
    (Real.exp (50646969/10000000) ≤ 49478937/312500 ∧ Real.exp (1267387/312500) ≤ 577220303/10000000 ∧
     Real.exp (50653581/10000000) ≤ 396093239/2500000 ∧ Real.exp (8109589/2000000) ≤ 576733811/10000000 ∧
     Real.exp (1685399/2000000) ≤ 23226289/10000000 ∧ Real.exp (1680801/2000000) ≤ 23172969/10000000) :=
  ⟨⟨le_trans (by norm_num) (ts_exp_lb8 (by norm_num)), ts_exp_ub16 (mid := 14511599/10000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
    le_trans (by norm_num) (ts_exp_lb8 (by norm_num)), ts_exp_ub16 (mid := 1451137/1000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
    ts_exp_ub16 (mid := 2642001/2500000) (by norm_num) (by norm_num) (by norm_num) (by norm_num), ts_exp_ub16 (mid := 2642079/2500000) (by norm_num) (by norm_num) (by norm_num) (by norm_num)⟩,
   ⟨le_trans (by norm_num) (ts_exp_lb8 (by norm_num)), ts_exp_ub16 (mid := 14513711/10000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
    le_trans (by norm_num) (ts_exp_lb8 (by norm_num)), ts_exp_ub16 (mid := 3628371/2500000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
    ts_exp_ub16 (mid := 2113739/2000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num), ts_exp_ub16 (mid := 10569009/10000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num)⟩,
   ⟨ts_exp_ub16 (mid := 13723761/10000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num), ts_exp_ub16 (mid := 12884983/10000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
    ts_exp_ub16 (mid := 1715541/1250000) (by norm_num) (by norm_num) (by norm_num) (by norm_num), ts_exp_ub16 (mid := 805269/625000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
    ts_exp_ub16 (mid := 2635201/2500000) (by norm_num) (by norm_num) (by norm_num) (by norm_num), ts_exp_ub16 (mid := 1053929/1000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num)⟩⟩

/-- Dyadic rational box intervals for prototype softmax probabilities `tsProtoSoftmax`. -/
structure TsBoxProbs (θ : VanillaParams tsSetting.model) : Prop where
  hp0 : (118709/250000 ≤ tsProtoSoftmax θ 0 0 ∧ tsProtoSoftmax θ 0 0 ≤ 198971/200000) ∧ (1281/500000 ≤ tsProtoSoftmax θ 1 0 ∧ tsProtoSoftmax θ 1 0 ≤ 310463/1000000) ∧ (2563/1000000 ≤ tsProtoSoftmax θ 2 0 ∧ tsProtoSoftmax θ 2 0 ≤ 77597/250000)
  hp1 : (46933/100000 ≤ tsProtoSoftmax θ 0 1 ∧ tsProtoSoftmax θ 0 1 ≤ 994867/1000000) ∧ (639/250000 ≤ tsProtoSoftmax θ 1 1 ∧ tsProtoSoftmax θ 1 1 ≤ 7859/25000) ∧ (2557/1000000 ≤ tsProtoSoftmax θ 2 1 ∧ tsProtoSoftmax θ 2 1 ≤ 62857/200000)
  hp2 : (1573/500000 ≤ tsProtoSoftmax θ 0 2 ∧ tsProtoSoftmax θ 0 2 ≤ 483249/500000) ∧ (16381/1000000 ≤ tsProtoSoftmax θ 1 2 ∧ tsProtoSoftmax θ 1 2 ≤ 347741/500000) ∧ (3279/200000 ≤ tsProtoSoftmax θ 2 2 ∧ tsProtoSoftmax θ 2 2 ≤ 695963/1000000)
  hp3 : ∀ c : Fin 3, tsProtoSoftmax θ c 3 = tsProtoSoftmax θ c 0

lemma ts_box_probs {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (hs : TsBoxHS θ) : TsBoxProbs θ := by
  have hm := ts_box_protoMargin hb hs; have he := ts_box_margin_exp
  have hinv_pos : ∀ {x a b L U : ℝ}, 0 < L → a ≤ x → x ≤ b → L ≤ Real.exp a → Real.exp b ≤ U →
      (L ≤ Real.exp x ∧ Real.exp x ≤ U) ∧ (U⁻¹ ≤ Real.exp (-x) ∧ Real.exp (-x) ≤ L⁻¹) := fun hL hax hxb hLa hbU =>
    ⟨⟨hLa.trans (Real.exp_le_exp.mpr hax), (Real.exp_le_exp.mpr hxb).trans hbU⟩,
      by rw [Real.exp_neg]; exact ⟨inv_anti₀ (Real.exp_pos _) ((Real.exp_le_exp.mpr hxb).trans hbU), inv_anti₀ hL (hLa.trans (Real.exp_le_exp.mpr hax))⟩⟩
  have hinv_str : ∀ {x alo a b U1 U2 : ℝ}, -a = alo → alo ≤ x → x ≤ b → Real.exp a ≤ U1 → Real.exp b ≤ U2 →
      (U1⁻¹ ≤ Real.exp x ∧ Real.exp x ≤ U2) ∧ (U2⁻¹ ≤ Real.exp (-x) ∧ Real.exp (-x) ≤ U1) := by
    intro x alo a b U1 U2 ha hax hxb hU1 hU2
    have hx := (Real.exp_le_exp.mpr hxb).trans hU2; have hnx := (Real.exp_le_exp.mpr (show -x ≤ a by linarith)).trans hU1
    exact ⟨⟨(inv_anti₀ (Real.exp_pos _) hnx).trans_eq (by rw [Real.exp_neg, inv_inv]), hx⟩, ⟨(inv_anti₀ (Real.exp_pos _) hx).trans_eq (by rw [Real.exp_neg]), hnx⟩⟩
  have hpeq : ∀ p : Fin 4, tsProtoSoftmax θ 0 p = (1 + Real.exp (-tsProtoMargin θ 0 1 p) + Real.exp (-tsProtoMargin θ 0 2 p))⁻¹ ∧
      tsProtoSoftmax θ 1 p = (1 + Real.exp (tsProtoMargin θ 0 1 p) + Real.exp (-tsProtoMargin θ 1 2 p))⁻¹ ∧
      tsProtoSoftmax θ 2 p = (1 + Real.exp (tsProtoMargin θ 0 2 p) + Real.exp (tsProtoMargin θ 1 2 p))⁻¹ := fun p => by
    have hsym : ∀ a b : Fin 3, tsProtoMargin θ a b p = -tsProtoMargin θ b a p := fun _ _ => by dsimp [tsProtoMargin, tsReadoutDiff]; simp only [Fin.sum_univ_four]; ring
    have hz : ∀ a : Fin 3, tsProtoMargin θ a a p = 0 := fun _ => by dsimp [tsProtoMargin, tsReadoutDiff]; simp
    refine ⟨?_, ?_, ?_⟩ <;> rw [ts_protoSoftmax_eq_inv_sum_margin, Fin.sum_univ_three]
    · rw [hz 0, Real.exp_zero, hsym 1 0, hsym 2 0]
    · rw [hz 1, Real.exp_zero, hsym 2 1]; ring_nf
    · rw [hz 2, Real.exp_zero]; ring_nf
  have hsoft : ∀ {p : Fin 4} {l1 u1 nl1 nu1 l2 u2 nl2 nu2 l3 u3 nl3 nu3 s0 t0 s1 t1 s2 t2 : ℝ},
      0 < 1 + nl1 + nl2 → 0 < 1 + l1 + nl3 → 0 < 1 + l2 + l3 →
      (l1 ≤ Real.exp (tsProtoMargin θ 0 1 p) ∧ Real.exp (tsProtoMargin θ 0 1 p) ≤ u1) → (nl1 ≤ Real.exp (-tsProtoMargin θ 0 1 p) ∧ Real.exp (-tsProtoMargin θ 0 1 p) ≤ nu1) →
      (l2 ≤ Real.exp (tsProtoMargin θ 0 2 p) ∧ Real.exp (tsProtoMargin θ 0 2 p) ≤ u2) → (nl2 ≤ Real.exp (-tsProtoMargin θ 0 2 p) ∧ Real.exp (-tsProtoMargin θ 0 2 p) ≤ nu2) →
      (l3 ≤ Real.exp (tsProtoMargin θ 1 2 p) ∧ Real.exp (tsProtoMargin θ 1 2 p) ≤ u3) → (nl3 ≤ Real.exp (-tsProtoMargin θ 1 2 p) ∧ Real.exp (-tsProtoMargin θ 1 2 p) ≤ nu3) →
      (s0 ≤ (1 + nu1 + nu2)⁻¹ ∧ (1 + nl1 + nl2)⁻¹ ≤ t0) → (s1 ≤ (1 + u1 + nu3)⁻¹ ∧ (1 + l1 + nl3)⁻¹ ≤ t1) → (s2 ≤ (1 + u2 + u3)⁻¹ ∧ (1 + l2 + l3)⁻¹ ≤ t2) →
      (s0 ≤ tsProtoSoftmax θ 0 p ∧ tsProtoSoftmax θ 0 p ≤ t0) ∧ (s1 ≤ tsProtoSoftmax θ 1 p ∧ tsProtoSoftmax θ 1 p ≤ t1) ∧ (s2 ≤ tsProtoSoftmax θ 2 p ∧ tsProtoSoftmax θ 2 p ≤ t2) :=
    fun {p} _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ h0 h1 h2 e1 en1 e2 en2 e3 en3 b0 b1 b2 => by
      obtain ⟨q0, q1, q2⟩ := hpeq p; rw [q0, q1, q2]
      exact ⟨⟨b0.1.trans (inv_anti₀ (by positivity) (by linarith [en1.2, en2.2])), (inv_anti₀ h0 (by linarith [en1.1, en2.1])).trans b0.2⟩,
        ⟨b1.1.trans (inv_anti₀ (by positivity) (by linarith [e1.2, en3.2])), (inv_anti₀ h1 (by linarith [e1.1, en3.1])).trans b1.2⟩,
        ⟨b2.1.trans (inv_anti₀ (by positivity) (by linarith [e2.2, e3.2])), (inv_anti₀ h2 (by linarith [e2.1, e3.1])).trans b2.2⟩⟩
  refine ⟨?_, ?_, ?_, fun _ => rfl⟩
  · obtain ⟨e1, en1⟩ := hinv_pos (by norm_num) hm.1.1.1 hm.1.1.2 he.1.1 he.1.2.1; obtain ⟨e2, en2⟩ := hinv_pos (by norm_num) hm.1.2.1.1 hm.1.2.1.2 he.1.2.2.1 he.1.2.2.2.1
    obtain ⟨e3, en3⟩ := hinv_str (by norm_num) hm.1.2.2.1 hm.1.2.2.2 he.1.2.2.2.2.1 he.1.2.2.2.2.2; exact hsoft (by norm_num) (by norm_num) (by norm_num) e1 en1 e2 en2 e3 en3 ⟨by norm_num, by norm_num⟩ ⟨by norm_num, by norm_num⟩ ⟨by norm_num, by norm_num⟩
  · obtain ⟨e1, en1⟩ := hinv_pos (by norm_num) hm.2.1.1.1 hm.2.1.1.2 he.2.1.1 he.2.1.2.1; obtain ⟨e2, en2⟩ := hinv_pos (by norm_num) hm.2.1.2.1.1 hm.2.1.2.1.2 he.2.1.2.2.1 he.2.1.2.2.2.1
    obtain ⟨e3, en3⟩ := hinv_str (by norm_num) hm.2.1.2.2.1 hm.2.1.2.2.2 he.2.1.2.2.2.2.1 he.2.1.2.2.2.2.2; exact hsoft (by norm_num) (by norm_num) (by norm_num) e1 en1 e2 en2 e3 en3 ⟨by norm_num, by norm_num⟩ ⟨by norm_num, by norm_num⟩ ⟨by norm_num, by norm_num⟩
  · obtain ⟨e1, en1⟩ := hinv_str (by norm_num) hm.2.2.1.1.1 hm.2.2.1.1.2 he.2.2.1 he.2.2.2.1; obtain ⟨e2, en2⟩ := hinv_str (by norm_num) hm.2.2.1.2.1.1 hm.2.2.1.2.1.2 he.2.2.2.2.1 he.2.2.2.2.2.1
    obtain ⟨e3, en3⟩ := hinv_str (by norm_num) hm.2.2.1.2.2.1 hm.2.2.1.2.2.2 he.2.2.2.2.2.2.1 he.2.2.2.2.2.2.2; exact hsoft (by norm_num) (by norm_num) (by norm_num) e1 en1 e2 en2 e3 en3 ⟨by norm_num, by norm_num⟩ ⟨by norm_num, by norm_num⟩ ⟨by norm_num, by norm_num⟩

lemma ts_box_ceOutGrad {θ : VanillaParams tsSetting.model} (hp : TsBoxProbs θ) :
    ((-131291/250000 ≤ tsProtoCEOutGrad θ 0 0 ∧ tsProtoCEOutGrad θ 0 0 ≤ -1029/200000) ∧ (1281/500000 ≤ tsProtoCEOutGrad θ 0 1 ∧ tsProtoCEOutGrad θ 0 1 ≤ 310463/1000000) ∧ (2563/1000000 ≤ tsProtoCEOutGrad θ 0 2 ∧ tsProtoCEOutGrad θ 0 2 ≤ 77597/250000)) ∧
    ((46933/100000 ≤ tsProtoCEOutGrad θ 1 0 ∧ tsProtoCEOutGrad θ 1 0 ≤ 994867/1000000) ∧ (-249361/250000 ≤ tsProtoCEOutGrad θ 1 1 ∧ tsProtoCEOutGrad θ 1 1 ≤ -17141/25000) ∧ (2557/1000000 ≤ tsProtoCEOutGrad θ 1 2 ∧ tsProtoCEOutGrad θ 1 2 ≤ 62857/200000)) ∧
    ((1573/500000 ≤ tsProtoCEOutGrad θ 2 0 ∧ tsProtoCEOutGrad θ 2 0 ≤ 483249/500000) ∧ (16381/1000000 ≤ tsProtoCEOutGrad θ 2 1 ∧ tsProtoCEOutGrad θ 2 1 ≤ 347741/500000) ∧ (-196721/200000 ≤ tsProtoCEOutGrad θ 2 2 ∧ tsProtoCEOutGrad θ 2 2 ≤ -304037/1000000)) ∧
    ((118709/250000 ≤ tsProtoCEOutGrad θ 3 0 ∧ tsProtoCEOutGrad θ 3 0 ≤ 198971/200000) ∧ (1281/500000 ≤ tsProtoCEOutGrad θ 3 1 ∧ tsProtoCEOutGrad θ 3 1 ≤ 310463/1000000) ∧ (-997437/1000000 ≤ tsProtoCEOutGrad θ 3 2 ∧ tsProtoCEOutGrad θ 3 2 ≤ -172403/250000)) := by
  dsimp [tsProtoCEOutGrad, tsProtoY]; have h3 := fun c => hp.hp3 c
  exact ⟨⟨⟨by linarith [hp.hp0.1.1], by linarith [hp.hp0.1.2]⟩, ⟨by linarith [hp.hp0.2.1.1], by linarith [hp.hp0.2.1.2]⟩, ⟨by linarith [hp.hp0.2.2.1], by linarith [hp.hp0.2.2.2]⟩⟩,
    ⟨⟨by linarith [hp.hp1.1.1], by linarith [hp.hp1.1.2]⟩, ⟨by linarith [hp.hp1.2.1.1], by linarith [hp.hp1.2.1.2]⟩, ⟨by linarith [hp.hp1.2.2.1], by linarith [hp.hp1.2.2.2]⟩⟩,
    ⟨⟨by linarith [hp.hp2.1.1], by linarith [hp.hp2.1.2]⟩, ⟨by linarith [hp.hp2.2.1.1], by linarith [hp.hp2.2.1.2]⟩, ⟨by linarith [hp.hp2.2.2.1], by linarith [hp.hp2.2.2.2]⟩⟩,
    ⟨⟨by linarith [hp.hp0.1.1, h3 0], by linarith [hp.hp0.1.2, h3 0]⟩, ⟨by linarith [hp.hp0.2.1.1, h3 1], by linarith [hp.hp0.2.1.2, h3 1]⟩, ⟨by linarith [hp.hp0.2.2.1, h3 2], by linarith [hp.hp0.2.2.2, h3 2]⟩⟩⟩

private lemma ts_ds_iv {r0 r1 r2 w0 w1 w2 s r0l r0h r1l r1h r2l r2h w0l w0h w1l w1h w2l w2h sl sh cap : ℝ}
    (hr0 : r0l ≤ r0 ∧ r0 ≤ r0h) (hr1 : r1l ≤ r1 ∧ r1 ≤ r1h) (hr2 : r2l ≤ r2 ∧ r2 ≤ r2h)
    (hw0 : w0l ≤ w0 ∧ w0 ≤ w0h) (hw1 : w1l ≤ w1 ∧ w1 ≤ w1h) (hw2 : w2l ≤ w2 ∧ w2 ≤ w2h) (hs : sl ≤ s ∧ s ≤ sh)
    (hcap : 0 ≤ sl ∧ max
      (|(min (min (r0l*w0l) (r0l*w0h)) (min (r0h*w0l) (r0h*w0h)) + min (min (r1l*w1l) (r1l*w1h)) (min (r1h*w1l) (r1h*w1h)) + min (min (r2l*w2l) (r2l*w2h)) (min (r2h*w2l) (r2h*w2h))) * sh|)
      (|(max (max (r0l*w0l) (r0l*w0h)) (max (r0h*w0l) (r0h*w0h)) + max (max (r1l*w1l) (r1l*w1h)) (max (r1h*w1l) (r1h*w1h)) + max (max (r2l*w2l) (r2l*w2h)) (max (r2h*w2l) (r2h*w2h))) * sh|) ≤ cap) :
    |(r0 * w0 + r1 * w1 + r2 * w2) * s| ≤ cap := by
  have t0 := ts_mul_iv hr0 hw0; have t1 := ts_mul_iv hr1 hw1; have t2 := ts_mul_iv hr2 hw2
  set L := min (min (r0l*w0l) (r0l*w0h)) (min (r0h*w0l) (r0h*w0h)) + min (min (r1l*w1l) (r1l*w1h)) (min (r1h*w1l) (r1h*w1h)) + min (min (r2l*w2l) (r2l*w2h)) (min (r2h*w2l) (r2h*w2h))
  set U := max (max (r0l*w0l) (r0l*w0h)) (max (r0h*w0l) (r0h*w0h)) + max (max (r1l*w1l) (r1l*w1h)) (max (r1h*w1l) (r1h*w1h)) + max (max (r2l*w2l) (r2l*w2h)) (max (r2h*w2l) (r2h*w2h))
  refine le_trans ?_ hcap.2; rw [abs_le]
  have hs0 : 0 ≤ s := hcap.1.trans hs.1
  have h1 := le_max_left |L * sh| |U * sh|; have h2 := le_max_right |L * sh| |U * sh|
  have hL : L * s ≤ (r0 * w0 + r1 * w1 + r2 * w2) * s := mul_le_mul_of_nonneg_right (by linarith [t0.1, t1.1, t2.1]) hs0
  have hU : (r0 * w0 + r1 * w1 + r2 * w2) * s ≤ U * s := mul_le_mul_of_nonneg_right (by linarith [t0.2, t1.2, t2.2]) hs0
  by_cases hX : 0 ≤ r0 * w0 + r1 * w1 + r2 * w2
  · have hUs : U * s ≤ U * sh := mul_le_mul_of_nonneg_left hs.2 (by linarith [t0.2, t1.2, t2.2])
    exact ⟨by linarith [mul_nonneg hX hs0, abs_nonneg (L * sh), h1], by linarith [le_abs_self (U * sh), h2]⟩
  · have hLs : L * sh ≤ L * s := mul_le_mul_of_nonpos_left hs.2 (by linarith [t0.1, t1.1, t2.1])
    exact ⟨by linarith [neg_abs_le (L * sh), h1], by linarith [mul_nonpos_of_nonpos_of_nonneg (le_of_not_ge hX) hs0, abs_nonneg (L * sh), h1]⟩

private lemma ts_box_ds {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ) (hs : TsBoxHS θ) (hp : TsBoxProbs θ) (p : Fin 4) :
    (∀ j : Fin 4, j.val < 2 → |(∑ c : Fin 3, tsProtoCEOutGrad θ p c * (θ 1).W c j) * tsProtoS0 θ j p| ≤
        if p.val = 0 then (132079/100000 : ℝ) else if p.val = 1 then 244227/100000 else if p.val = 2 then 244029/100000 else 121879/50000) ∧
    (∀ j : Fin 4, 2 ≤ j.val → |(∑ c : Fin 3, tsProtoCEOutGrad θ p c * (θ 1).W c j) * tsProtoS0 θ j p| ≤
        if p.val = 0 then (16707/100000 : ℝ) else if p.val = 1 then 29689/100000 else if p.val = 2 then 30311/100000 else 29791/100000) := by
  have hr := ts_box_ceOutGrad hp; fin_cases p <;> refine ⟨fun j hj => ?_, fun j hj => ?_⟩ <;> rw [Fin.sum_univ_three]
  · exact ts_ds_iv hr.1.1 hr.1.2.1 hr.1.2.2 (hb.hW1_0_01 j hj) (hb.hW1_1_01 j hj) (hb.hW1_2_01 j hj) (hs.hs01_0 j hj) (by norm_num)
  · exact ts_ds_iv hr.1.1 hr.1.2.1 hr.1.2.2 (hb.hW1_0_23 j hj) (hb.hW1_1_23 j hj) (hb.hW1_2_23 j hj) (hs.hs23_0 j hj) (by norm_num)
  · exact ts_ds_iv hr.2.1.1 hr.2.1.2.1 hr.2.1.2.2 (hb.hW1_0_01 j hj) (hb.hW1_1_01 j hj) (hb.hW1_2_01 j hj) (hs.hs01_1 j hj) (by norm_num)
  · exact ts_ds_iv hr.2.1.1 hr.2.1.2.1 hr.2.1.2.2 (hb.hW1_0_23 j hj) (hb.hW1_1_23 j hj) (hb.hW1_2_23 j hj) (hs.hs23_1 j hj) (by norm_num)
  · exact ts_ds_iv hr.2.2.1.1 hr.2.2.1.2.1 hr.2.2.1.2.2 (hb.hW1_0_01 j hj) (hb.hW1_1_01 j hj) (hb.hW1_2_01 j hj) (hs.hs01_2 j hj) (by norm_num)
  · exact ts_ds_iv hr.2.2.1.1 hr.2.2.1.2.1 hr.2.2.1.2.2 (hb.hW1_0_23 j hj) (hb.hW1_1_23 j hj) (hb.hW1_2_23 j hj) (hs.hs23_2 j hj) (by norm_num)
  · exact ts_ds_iv hr.2.2.2.1 hr.2.2.2.2.1 hr.2.2.2.2.2 (hb.hW1_0_01 j hj) (hb.hW1_1_01 j hj) (hb.hW1_2_01 j hj) (hs.hs01_0 j hj) (by norm_num)
  · exact ts_ds_iv hr.2.2.2.1 hr.2.2.2.2.1 hr.2.2.2.2.2 (hb.hW1_0_23 j hj) (hb.hW1_1_23 j hj) (hb.hW1_2_23 j hj) (hs.hs23_0 j hj) (by norm_num)

private lemma ts_iv_abs_le {x xl xh : ℝ} (h : xl ≤ x ∧ x ≤ xh) : |x| ≤ max |xl| |xh| := by
  rw [abs_le]; constructor <;> linarith [le_max_left |xl| |xh|, le_max_right |xl| |xh|, neg_abs_le xl, le_abs_self xl, neg_abs_le xh, le_abs_self xh]

lemma ts_box_sampleGrad_coord_le {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ)
    (hs : TsBoxHS θ) (hp : TsBoxProbs θ) (u : Fin 1024) (k : Fin 27) :
    |vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ) (tsConeIdx k)| ≤ tsConeGradCap k := by
  have hr := ts_box_ceOutGrad hp; have hds := fun p => ts_box_ds hb hs hp p
  have hds01 : ∀ p (j : Fin 4), j.val < 2 → |(∑ c : Fin 3, tsProtoCEOutGrad θ p c * (θ 1).W c j) * tsProtoS0 θ j p| ≤ 244227/100000 :=
    fun p j hj => by have h := (hds p).1 j hj; split_ifs at h <;> linarith
  have hds23 : ∀ p (j : Fin 4), 2 ≤ j.val → |(∑ c : Fin 3, tsProtoCEOutGrad θ p c * (θ 1).W c j) * tsProtoS0 θ j p| ≤ 30311/100000 :=
    fun p j hj => by have h := (hds p).2 j hj; split_ifs at h <;> linarith
  have hmul3 : ∀ {r0 r1 r2 h r0l r0h r1l r1h r2l r2h hl hh c0 c1 c2 : ℝ},
      (r0l ≤ r0 ∧ r0 ≤ r0h) → (r1l ≤ r1 ∧ r1 ≤ r1h) → (r2l ≤ r2 ∧ r2 ≤ r2h) → (hl ≤ h ∧ h ≤ hh) →
      (max |r0l| |r0h| * max |hl| |hh| ≤ c0 ∧ max |r1l| |r1h| * max |hl| |hh| ≤ c1 ∧ max |r2l| |r2h| * max |hl| |hh| ≤ c2) →
      |r0 * h| ≤ c0 ∧ |r1 * h| ≤ c1 ∧ |r2 * h| ≤ c2 := fun hr0 hr1 hr2 hh' hc => by
    rw [abs_mul, abs_mul, abs_mul]; exact ⟨(mul_le_mul (ts_iv_abs_le hr0) (ts_iv_abs_le hh') (abs_nonneg _) (by positivity)).trans hc.1,
      (mul_le_mul (ts_iv_abs_le hr1) (ts_iv_abs_le hh') (abs_nonneg _) (by positivity)).trans hc.2.1,
      (mul_le_mul (ts_iv_abs_le hr2) (ts_iv_abs_le hh') (abs_nonneg _) (by positivity)).trans hc.2.2⟩
  have hrc : ∀ p : Fin 4, (|tsProtoCEOutGrad θ p 0| ≤ 9949/10000 ∧ |tsProtoCEOutGrad θ p 1| ≤ 399/400 ∧ |tsProtoCEOutGrad θ p 2| ≤ 399/400) ∧
      (∀ j : Fin 4, j.val < 2 → |tsProtoCEOutGrad θ p 0 * tsProtoH0 θ j p| ≤ 9881/10000 ∧ |tsProtoCEOutGrad θ p 1 * tsProtoH0 θ j p| ≤ 4953/5000 ∧ |tsProtoCEOutGrad θ p 2 * tsProtoH0 θ j p| ≤ 4953/5000) ∧
      (∀ j : Fin 4, 2 ≤ j.val → |tsProtoCEOutGrad θ p 0 * tsProtoH0 θ j p| ≤ 491/1000 ∧ |tsProtoCEOutGrad θ p 1 * tsProtoH0 θ j p| ≤ 4923/10000 ∧ |tsProtoCEOutGrad θ p 2 * tsProtoH0 θ j p| ≤ 4879/10000) := fun p => by
    fin_cases p
    · exact ⟨⟨(ts_iv_abs_le hr.1.1).trans (by norm_num), (ts_iv_abs_le hr.1.2.1).trans (by norm_num), (ts_iv_abs_le hr.1.2.2).trans (by norm_num)⟩,
        fun j hj => hmul3 hr.1.1 hr.1.2.1 hr.1.2.2 (hs.hh01_0 j hj) (by norm_num), fun j hj => hmul3 hr.1.1 hr.1.2.1 hr.1.2.2 (hs.hh23_0 j hj) (by norm_num)⟩
    · exact ⟨⟨(ts_iv_abs_le hr.2.1.1).trans (by norm_num), (ts_iv_abs_le hr.2.1.2.1).trans (by norm_num), (ts_iv_abs_le hr.2.1.2.2).trans (by norm_num)⟩,
        fun j hj => hmul3 hr.2.1.1 hr.2.1.2.1 hr.2.1.2.2 (hs.hh01_1 j hj) (by norm_num), fun j hj => hmul3 hr.2.1.1 hr.2.1.2.1 hr.2.1.2.2 (hs.hh23_1 j hj) (by norm_num)⟩
    · exact ⟨⟨(ts_iv_abs_le hr.2.2.1.1).trans (by norm_num), (ts_iv_abs_le hr.2.2.1.2.1).trans (by norm_num), (ts_iv_abs_le hr.2.2.1.2.2).trans (by norm_num)⟩,
        fun j hj => hmul3 hr.2.2.1.1 hr.2.2.1.2.1 hr.2.2.1.2.2 (hs.hh01_2 j hj) (by norm_num), fun j hj => hmul3 hr.2.2.1.1 hr.2.2.1.2.1 hr.2.2.1.2.2 (hs.hh23_2 j hj) (by norm_num)⟩
    · exact ⟨⟨(ts_iv_abs_le hr.2.2.2.1).trans (by norm_num), (ts_iv_abs_le hr.2.2.2.2.1).trans (by norm_num), (ts_iv_abs_le hr.2.2.2.2.2).trans (by norm_num)⟩,
        fun j hj => hmul3 hr.2.2.2.1 hr.2.2.2.2.1 hr.2.2.2.2.2 (hs.hh01_0 j hj) (by norm_num), fun j hj => hmul3 hr.2.2.2.1 hr.2.2.2.2.1 hr.2.2.2.2.2 (hs.hh23_0 j hj) (by norm_num)⟩
  have hx0 : ∀ p : Fin 4, |tsProtoX p 0| ≤ 5/4 := fun p => by fin_cases p <;> dsimp [tsProtoX] <;> norm_num
  have hx1 : ∀ p : Fin 4, |tsProtoX p 1| ≤ 1/64 := fun p => by fin_cases p <;> dsimp [tsProtoX] <;> norm_num
  have hW0 : ∀ (p : Fin 4) (j : Fin 4) (c : Fin 2), |tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) ⟨0, Sum.inl (j, c)⟩| ≤
      if j.val < 2 then (if c.val = 0 then 30529/10000 else 191/5000) else (if c.val = 0 then 1899/5000 else 47/10000) := fun p j c => by
    fin_cases c <;> (dsimp [tsProtoComboGrad]; rw [abs_mul]; split_ifs with hj)
    · exact (mul_le_mul (hds01 p j hj) (hx0 p) (abs_nonneg _) (by norm_num)).trans (by norm_num)
    · exact (mul_le_mul (hds23 p j (by omega)) (hx0 p) (abs_nonneg _) (by norm_num)).trans (by norm_num)
    · exact (mul_le_mul (hds01 p j hj) (hx1 p) (abs_nonneg _) (by norm_num)).trans (by norm_num)
    · have hd := (hds p).2 j (by omega); fin_cases p <;> (dsimp [tsProtoX] at hd ⊢; norm_num at hd ⊢; try linarith)
  have hb0 : ∀ (p : Fin 4) (j : Fin 4), |tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) ⟨0, Sum.inr j⟩| ≤ if j.val < 2 then 24423/10000 else 3039/10000 :=
    fun p j => by dsimp [tsProtoComboGrad]; split_ifs with hj; exact (hds01 p j hj).trans (by norm_num); exact (hds23 p j (by omega)).trans (by norm_num)
  have hW1 : ∀ (p : Fin 4) (c : Fin 3) (j : Fin 4), |tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) ⟨1, Sum.inl (c, j)⟩| ≤
      if c.val = 0 then (if j.val < 2 then 9881/10000 else 491/1000) else if c.val = 1 then (if j.val < 2 then 4953/5000 else 4923/10000)
      else (if j.val < 2 then 4953/5000 else 4879/10000) := fun p c j => by
    fin_cases c <;> (dsimp [tsProtoComboGrad]; split_ifs with hj) <;>
      first | exact ((hrc p).2.1 j hj).1 | exact ((hrc p).2.2 j (by omega)).1 | exact ((hrc p).2.1 j hj).2.1 | exact ((hrc p).2.2 j (by omega)).2.1 | exact ((hrc p).2.1 j hj).2.2 | exact ((hrc p).2.2 j (by omega)).2.2
  have hb1 : ∀ (p : Fin 4) (c : Fin 3), |tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) ⟨1, Sum.inr c⟩| ≤ if c.val = 0 then 9949/10000 else 399/400 :=
    fun p c => by fin_cases c <;> dsimp [tsProtoComboGrad] <;> first | exact (hrc p).1.1 | exact (hrc p).1.2.1 | exact (hrc p).1.2.2
  rw [ts_sampleCEGrad_eq]; fin_cases k <;> first | exact hW0 _ _ _ | exact hb0 _ _ | exact hW1 _ _ _ | exact hb1 _ _

private lemma tsConeGradCap_pos (k : Fin 27) : 0 < tsConeGradCap k := by
  fin_cases k <;> dsimp [tsConeGradCap] <;> norm_num

lemma ts_box_coneVec_inner_le {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ)
    (hs : TsBoxHS θ) (hp : TsBoxProbs θ) (r : Fin 54) (u : Fin 1024) :
    |inner ℝ (tsConeVec r) (vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ))| ≤ 1 := by
  set k : Fin 27 := ⟨r.val / 2, by omega⟩
  have hk_pos : 0 < tsConeGradCap k := tsConeGradCap_pos k
  dsimp [tsConeVec]
  rw [real_inner_smul_left, real_inner_comm, witness_inner_single_right, abs_mul, abs_div,
    abs_of_pos hk_pos, show |(if r.val % 2 = 0 then (1 : ℝ) else -1)| = 1 by split_ifs <;> norm_num, one_div, mul_comm, ← div_eq_mul_inv]
  exact (div_le_one hk_pos).mpr (ts_box_sampleGrad_coord_le hb hs hp u k)

lemma ts_box_sampleGrad_norm_le {θ : VanillaParams tsSetting.model} (hb : TsBoxBounds θ)
    (hs : TsBoxHS θ) (hp : TsBoxProbs θ) (u : Fin 1024) :
    ‖vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ)‖ ≤ 6251573 / 1000000 := by
  have hr := ts_box_ceOutGrad hp; have hds := fun p => ts_box_ds hb hs hp p
  have hnsq : ∀ (p : Fin 4) (A B R0 R1 R2 H01 H23 : ℝ),
      (∀ j : Fin 4, j.val < 2 → |(∑ c : Fin 3, tsProtoCEOutGrad θ p c * (θ 1).W c j) * tsProtoS0 θ j p| ≤ A) →
      (∀ j : Fin 4, 2 ≤ j.val → |(∑ c : Fin 3, tsProtoCEOutGrad θ p c * (θ 1).W c j) * tsProtoS0 θ j p| ≤ B) →
      |tsProtoCEOutGrad θ p 0| ≤ R0 → |tsProtoCEOutGrad θ p 1| ≤ R1 → |tsProtoCEOutGrad θ p 2| ≤ R2 →
      (∀ j : Fin 4, j.val < 2 → |tsProtoH0 θ j p| ≤ H01) → (∀ j : Fin 4, 2 ≤ j.val → |tsProtoH0 θ j p| ≤ H23) →
      2 * A ^ 2 * ((tsProtoX p 0) ^ 2 + (tsProtoX p 1) ^ 2 + 1) + 2 * B ^ 2 * ((tsProtoX p 0) ^ 2 + (tsProtoX p 1) ^ 2 + 1) +
        (R0 ^ 2 + R1 ^ 2 + R2 ^ 2) * (2 * H01 ^ 2 + 2 * H23 ^ 2 + 1) ≤ (6251573 / 1000000 : ℝ) ^ 2 →
      ‖tsProtoComboGrad θ p (tsProtoCEOutGrad θ p)‖ ≤ 6251573 / 1000000 := fun p A B R0 R1 R2 H01 H23 hA hB hR0 hR1 hR2 hH01 hH23 htot => by
    rw [← sq_le_sq₀ (norm_nonneg _) (by norm_num), PiLp.norm_sq_eq_of_L2]
    simp_rw [Real.norm_eq_abs, sq_abs]
    rw [Fintype.sum_sigma, Fin.sum_univ_two]
    simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]; dsimp [tsSetting, tsModel]
    have hsq : ∀ {x M : ℝ}, |x| ≤ M → x ^ 2 ≤ M ^ 2 := fun h => by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) h 2
    have hW0 : ∀ (j : Fin 4) (c : Fin 2), (tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) ⟨0, Sum.inl (j, c)⟩) ^ 2 ≤
        (if j.val < 2 then A else B) ^ 2 * (tsProtoX p c) ^ 2 := fun j c => by
      dsimp [tsProtoComboGrad]; rw [mul_pow]; split_ifs with hj
      · exact mul_le_mul_of_nonneg_right (hsq (hA j hj)) (sq_nonneg _)
      · exact mul_le_mul_of_nonneg_right (hsq (hB j (by omega))) (sq_nonneg _)
    have hb0 : ∀ j : Fin 4, (tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) ⟨0, Sum.inr j⟩) ^ 2 ≤ (if j.val < 2 then A else B) ^ 2 :=
      fun j => by dsimp [tsProtoComboGrad]; split_ifs with hj; exact hsq (hA j hj); exact hsq (hB j (by omega))
    have hW1 : ∀ (c : Fin 3) (j : Fin 4), (tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) ⟨1, Sum.inl (c, j)⟩) ^ 2 ≤
        (if c.val = 0 then R0 else if c.val = 1 then R1 else R2) ^ 2 * (if j.val < 2 then H01 else H23) ^ 2 := fun c j => by
      dsimp [tsProtoComboGrad]; rw [mul_pow]; fin_cases c <;> (dsimp; split_ifs with hj) <;>
        exact mul_le_mul (hsq (by first | exact hR0 | exact hR1 | exact hR2)) (hsq (by first | exact hH01 j hj | exact hH23 j (by omega))) (sq_nonneg _) (sq_nonneg _)
    have hb1 : ∀ c : Fin 3, (tsProtoComboGrad θ p (tsProtoCEOutGrad θ p) ⟨1, Sum.inr c⟩) ^ 2 ≤
        (if c.val = 0 then R0 else if c.val = 1 then R1 else R2) ^ 2 := fun c => by dsimp [tsProtoComboGrad]; fin_cases c <;> dsimp <;> exact hsq (by first | exact hR0 | exact hR1 | exact hR2)
    have s1 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => Finset.sum_le_sum fun c (_ : c ∈ Finset.univ) => hW0 j c
    have s2 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => hb0 j
    have s3 := Finset.sum_le_sum fun c (_ : c ∈ Finset.univ) => Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => hW1 c j
    have s4 := Finset.sum_le_sum fun c (_ : c ∈ Finset.univ) => hb1 c
    simp only [Fin.sum_univ_four, Fin.sum_univ_two, Fin.sum_univ_three, Fin.isValue] at s1 s2 s3 s4 ⊢; dsimp at s1 s2 s3 s4 ⊢; linarith
  rw [ts_sampleCEGrad_eq]; generalize tsProto u = p; fin_cases p
  · exact hnsq 0 (132079/100000) (16707/100000) (131291/250000) (310463/1000000) (77597/250000) (9931243/10000000) (611329/1250000)
      (hds 0).1 (hds 0).2 ((ts_iv_abs_le hr.1.1).trans (by norm_num)) ((ts_iv_abs_le hr.1.2.1).trans (by norm_num)) ((ts_iv_abs_le hr.1.2.2).trans (by norm_num))
      (fun j hj => (ts_iv_abs_le (hs.hh01_0 j hj)).trans (by norm_num)) (fun j hj => (ts_iv_abs_le (hs.hh23_0 j hj)).trans (by norm_num)) (by dsimp [tsProtoX]; norm_num)
  · exact hnsq 1 (244227/100000) (29689/100000) (994867/1000000) (249361/250000) (62857/200000) (4965201/5000000) (4934881/10000000)
      (hds 1).1 (hds 1).2 ((ts_iv_abs_le hr.2.1.1).trans (by norm_num)) ((ts_iv_abs_le hr.2.1.2.1).trans (by norm_num)) ((ts_iv_abs_le hr.2.1.2.2).trans (by norm_num))
      (fun j hj => (ts_iv_abs_le (hs.hh01_1 j hj)).trans (by norm_num)) (fun j hj => (ts_iv_abs_le (hs.hh23_1 j hj)).trans (by norm_num)) (by dsimp [tsProtoX]; norm_num)
  · exact hnsq 2 (244029/100000) (30311/100000) (483249/500000) (347741/500000) (196721/200000) (2378523/2500000) (2013553/5000000)
      (hds 2).1 (hds 2).2 ((ts_iv_abs_le hr.2.2.1.1).trans (by norm_num)) ((ts_iv_abs_le hr.2.2.1.2.1).trans (by norm_num)) ((ts_iv_abs_le hr.2.2.1.2.2).trans (by norm_num))
      (fun j hj => (ts_iv_abs_le (hs.hh01_2 j hj)).trans (by norm_num)) (fun j hj => (ts_iv_abs_le (hs.hh23_2 j hj)).trans (by norm_num)) (by dsimp [tsProtoX]; norm_num)
  · exact hnsq 3 (121879/50000) (29791/100000) (198971/200000) (310463/1000000) (997437/1000000) (9931243/10000000) (611329/1250000)
      (hds 3).1 (hds 3).2 ((ts_iv_abs_le hr.2.2.2.1).trans (by norm_num)) ((ts_iv_abs_le hr.2.2.2.2.1).trans (by norm_num)) ((ts_iv_abs_le hr.2.2.2.2.2).trans (by norm_num))
      (fun j hj => (ts_iv_abs_le (hs.hh01_0 j hj)).trans (by norm_num)) (fun j hj => (ts_iv_abs_le (hs.hh23_0 j hj)).trans (by norm_num)) (by dsimp [tsProtoX]; norm_num)

/-! ## Section 4: 1-Step Segment Box Enclosure (`TsSegBoxBounds`) & `ts_hseg_smooth` -/

/-- 1-step segment box enclosure (`[lo_k - η * cap_k, hi_k + η * cap_k]`) and `p = 0, 3` `.tanh`
bounds on `θ_t = stepSegmentPoint tsSetting θ B t`. -/
structure TsSegBoxBounds (θt : VanillaParams tsSetting.model) : Prop where
  hcoord : ∀ k : Fin 27, (tsBoxBounds k).1 - (1 / 200 : ℝ) * tsConeGradCap k ≤ vanillaParamsToEuclid θt (tsConeIdx k) ∧
    vanillaParamsToEuclid θt (tsConeIdx k) ≤ (tsBoxBounds k).2 + (1 / 200 : ℝ) * tsConeGradCap k
  hh01_p0 : ∀ j : Fin 4, j.val < 2 → 17119 / 125000 ≤ tsProtoH0 θt j 0 ∧ tsProtoH0 θt j 0 ≤ 9935401 / 10000000
  hs01_p0 : ∀ j : Fin 4, j.val < 2 → 6439 / 500000 ≤ tsProtoS0 θt j 0 ∧ tsProtoS0 θt j 0 ≤ 4906221 / 5000000
  hh23_p0 : ∀ j : Fin 4, 2 ≤ j.val → 205703 / 1000000 ≤ tsProtoH0 θt j 0 ∧ tsProtoH0 θt j 0 ≤ 4920199 / 10000000
  hs23_p0 : ∀ j : Fin 4, 2 ≤ j.val → 1894791 / 2500000 ≤ tsProtoS0 θt j 0 ∧ tsProtoS0 θt j 0 ≤ 9576863 / 10000000

private lemma ts_seg_tanh_exp :
    (65868419/50000000 : ℝ) ≤ Real.exp (2*(141125683/1024000000)) ∧ Real.exp (2*(11739231643/4096000000)) ≤ 30860024211/100000000 ∧
    (75897501/50000000 : ℝ) ≤ Real.exp (2*(854754869/4096000000)) ∧ Real.exp (2*(1103302253/2048000000)) ≤ 146858089/50000000 :=
  ⟨le_trans (by norm_num) (ts_exp_lb8 (by norm_num)), ts_exp_ub16 (mid := 71541373/50000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num),
   le_trans (by norm_num) (ts_exp_lb8 (by norm_num)), ts_exp_ub16 (mid := 21393187/20000000) (by norm_num) (by norm_num) (by norm_num) (by norm_num)⟩

lemma ts_seg_boxBounds {θ : VanillaParams tsSetting.model} (hcone : tsInBoxCone θ)
    (B : Fin 512 → Fin 1024) {t : ℝ} (ht0 : 0 ≤ t) (ht1 : t ≤ 1) : TsSegBoxBounds (stepSegmentPoint tsSetting θ B t) := by
  set θt := stepSegmentPoint tsSetting θ B t
  have hb := ts_boxBounds_of_inBoxCone hcone; have hs := ts_box_hs hb; have hp := ts_box_probs hb hs
  have hcoord : ∀ k : Fin 27, (tsBoxBounds k).1 - (1 / 200 : ℝ) * tsConeGradCap k ≤ vanillaParamsToEuclid θt (tsConeIdx k) ∧
      vanillaParamsToEuclid θt (tsConeIdx k) ≤ (tsBoxBounds k).2 + (1 / 200 : ℝ) * tsConeGradCap k := fun k => by
    have havg : |vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ) (tsConeIdx k)| ≤ tsConeGradCap k := by
      rw [ts_euclidMiniBatchCEGrad_eq_avg, PiLp.smul_apply, euclid_sum_apply, smul_eq_mul]
      exact ts_avg_abs_le (fun u => vanillaParamsToEuclid (vanillaSampleCEGrad tsSetting u θ) (tsConeIdx k)) B
        (fun u => ts_box_sampleGrad_coord_le hb hs hp u k)
    have hsc : vanillaParamsToEuclid θt (tsConeIdx k) = vanillaParamsToEuclid θ (tsConeIdx k) -
        t * (1 / 200 : ℝ) * vanillaEuclidMiniBatchCEGrad tsSetting B (vanillaParamsToEuclid θ) (tsConeIdx k) := by
      dsimp [θt, stepSegmentPoint, tsSetting, tsOpt]; rw [toEuclid_ofEuclid, PiLp.sub_apply, PiLp.smul_apply, smul_eq_mul]
    have hbx := ts_inBoxCone_coord θ hcone k; have hg := abs_le.mp havg; rw [hsc]; constructor <;> nlinarith
  have he := ts_seg_tanh_exp
  have hz_eq : ∀ j : Fin 4, tsProtoZ0 θt j 0 = vanillaParamsToEuclid θt (tsConeIdx ⟨2 * j.val, by omega⟩) * (5 / 4) +
      vanillaParamsToEuclid θt (tsConeIdx ⟨2 * j.val + 1, by omega⟩) * (1 / 64) + vanillaParamsToEuclid θt (tsConeIdx ⟨8 + j.val, by omega⟩) :=
    fun j => by fin_cases j <;> dsimp [tsProtoZ0, tsProtoX, tsConeIdx, vanillaParamsToEuclid] <;> rfl
  have hh01 : ∀ j : Fin 4, j.val < 2 → 17119 / 125000 ≤ tsProtoH0 θt j 0 ∧ tsProtoH0 θt j 0 ≤ 9935401 / 10000000 := fun j hj => by
    have hz : 141125683 / 1024000000 ≤ tsProtoZ0 θt j 0 ∧ tsProtoZ0 θt j 0 ≤ 11739231643 / 4096000000 := by
      fin_cases j; any_goals (dsimp at hj; omega)
      · change _ ≤ tsProtoZ0 θt 0 0 ∧ tsProtoZ0 θt 0 0 ≤ _; rw [hz_eq 0]
        change _ ≤ vanillaParamsToEuclid θt (tsConeIdx 0) * (5 / 4) + vanillaParamsToEuclid θt (tsConeIdx 1) * (1 / 64) + vanillaParamsToEuclid θt (tsConeIdx 8) ∧
          vanillaParamsToEuclid θt (tsConeIdx 0) * (5 / 4) + vanillaParamsToEuclid θt (tsConeIdx 1) * (1 / 64) + vanillaParamsToEuclid θt (tsConeIdx 8) ≤ _
        obtain ⟨h0l, h0u⟩ := hcoord 0; obtain ⟨h1l, h1u⟩ := hcoord 1; obtain ⟨hb0l, hb0u⟩ := hcoord 8; dsimp [tsBoxBounds, tsConeGradCap] at h0l h0u h1l h1u hb0l hb0u; norm_num at h0l h0u h1l h1u hb0l hb0u; constructor <;> linarith
      · change _ ≤ tsProtoZ0 θt 1 0 ∧ tsProtoZ0 θt 1 0 ≤ _; rw [hz_eq 1]
        change _ ≤ vanillaParamsToEuclid θt (tsConeIdx 2) * (5 / 4) + vanillaParamsToEuclid θt (tsConeIdx 3) * (1 / 64) + vanillaParamsToEuclid θt (tsConeIdx 9) ∧
          vanillaParamsToEuclid θt (tsConeIdx 2) * (5 / 4) + vanillaParamsToEuclid θt (tsConeIdx 3) * (1 / 64) + vanillaParamsToEuclid θt (tsConeIdx 9) ≤ _
        obtain ⟨h0l, h0u⟩ := hcoord 2; obtain ⟨h1l, h1u⟩ := hcoord 3; obtain ⟨hb0l, hb0u⟩ := hcoord 9; dsimp [tsBoxBounds, tsConeGradCap] at h0l h0u h1l h1u hb0l hb0u; norm_num at h0l h0u h1l h1u hb0l hb0u; constructor <;> linarith
    exact ts_tanh_pos_iv (by norm_num) (by norm_num) hz.1 hz.2 he.1 he.2.1 (by norm_num) (by norm_num)
  have hh23 : ∀ j : Fin 4, 2 ≤ j.val → 205703 / 1000000 ≤ tsProtoH0 θt j 0 ∧ tsProtoH0 θt j 0 ≤ 4920199 / 10000000 := fun j hj => by
    have hz : 854754869 / 4096000000 ≤ tsProtoZ0 θt j 0 ∧ tsProtoZ0 θt j 0 ≤ 1103302253 / 2048000000 := by
      fin_cases j; any_goals (dsimp at hj; omega)
      · change _ ≤ tsProtoZ0 θt 2 0 ∧ tsProtoZ0 θt 2 0 ≤ _; rw [hz_eq 2]
        change _ ≤ vanillaParamsToEuclid θt (tsConeIdx 4) * (5 / 4) + vanillaParamsToEuclid θt (tsConeIdx 5) * (1 / 64) + vanillaParamsToEuclid θt (tsConeIdx 10) ∧
          vanillaParamsToEuclid θt (tsConeIdx 4) * (5 / 4) + vanillaParamsToEuclid θt (tsConeIdx 5) * (1 / 64) + vanillaParamsToEuclid θt (tsConeIdx 10) ≤ _
        obtain ⟨h0l, h0u⟩ := hcoord 4; obtain ⟨h1l, h1u⟩ := hcoord 5; obtain ⟨hb0l, hb0u⟩ := hcoord 10; dsimp [tsBoxBounds, tsConeGradCap] at h0l h0u h1l h1u hb0l hb0u; norm_num at h0l h0u h1l h1u hb0l hb0u; constructor <;> linarith
      · change _ ≤ tsProtoZ0 θt 3 0 ∧ tsProtoZ0 θt 3 0 ≤ _; rw [hz_eq 3]
        change _ ≤ vanillaParamsToEuclid θt (tsConeIdx 6) * (5 / 4) + vanillaParamsToEuclid θt (tsConeIdx 7) * (1 / 64) + vanillaParamsToEuclid θt (tsConeIdx 11) ∧
          vanillaParamsToEuclid θt (tsConeIdx 6) * (5 / 4) + vanillaParamsToEuclid θt (tsConeIdx 7) * (1 / 64) + vanillaParamsToEuclid θt (tsConeIdx 11) ≤ _
        obtain ⟨h0l, h0u⟩ := hcoord 6; obtain ⟨h1l, h1u⟩ := hcoord 7; obtain ⟨hb0l, hb0u⟩ := hcoord 11; dsimp [tsBoxBounds, tsConeGradCap] at h0l h0u h1l h1u hb0l hb0u; norm_num at h0l h0u h1l h1u hb0l hb0u; constructor <;> linarith
    exact ts_tanh_pos_iv (by norm_num) (by norm_num) hz.1 hz.2 he.2.2.1 he.2.2.2 (by norm_num) (by norm_num)
  refine ⟨hcoord, hh01, fun j hj => ?_, hh23, fun j hj => ?_⟩ <;> dsimp [tsProtoS0]
  · have h := hh01 j hj; constructor <;> nlinarith [h.1, h.2]
  · have h := hh23 j hj; constructor <;> nlinarith [h.1, h.2]

lemma ts_hseg_smooth (s : Fin 2) (θ : VanillaParams tsSetting.model) (B : Fin 512 → Fin 1024) (t : ℝ)
    (_hcorr : tsArch.StageCorridor s θ) (_ht0 : 0 ≤ t) (_ht1 : t ≤ 1) :
    (∀ u : Fin 1024, VanillaSmoothAt tsSetting.model (stepSegmentPoint tsSetting θ B t) (tsX u)) ∧
    (∀ u : Fin 1024, tsSetting.model.activation = .tanh ∨
      (inner ℝ (tsArch.w_bar s + tsArch.Δw_of s (stepSegmentPoint tsSetting θ B t)) (vanillaDatasetInputEuclid tsSetting u) ≠ 0 ∧
        inner ℝ (tsArch.w_bar s - tsArch.Δw_of s (stepSegmentPoint tsSetting θ B t)) (vanillaDatasetInputEuclid tsSetting u) ≠ 0)) :=
  ⟨fun _ => Or.inl rfl, fun _ => Or.inl rfl⟩

end
end
end Paper.CoherentFitting
