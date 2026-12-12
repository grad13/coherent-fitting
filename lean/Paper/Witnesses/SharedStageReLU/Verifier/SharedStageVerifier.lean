module

public import Paper.Witnesses.SharedStageReLU.Model.SharedStageCoordinates
import Mathlib.Tactic

/-!
# Paper.Witnesses.SharedStageReLU.Verifier.SharedStageVerifier — Fixed-Point (`S = 2^48`) Interval Verifier for Shared-Stage Ratchet
Completes the single-trajectory stochastic Stage Ratchet theorem on
`prefixStochTraj (vanillaStochStep P.setting) P.initParams ω` (`VanillaParams P.modelConfig`)
with closed-form `Real.exp` failure probability `sharedRatchetFailureTail`:
1. Pure `Real.add_one_le_exp` 20-squaring fixed-point (`S = 2^48`) exponential & interval division
   helpers (`expLoI`, `expHiI`, `mulCleanLoI`, `mulCleanHiI`);
2. Elementary softmax ratio bounds (`softmax_opp_bounds`, `softmax_one_sub_add_sib_bounds`,
   `softmax_offpair_diff_abs_le`);
3. Gate-cancelling sibling invariant `sharedZ = sharedU - ((2 - α²) / (2 + α²)) * sharedV`,
   1-step preservation `ratchetIntStep_sound`, and `shared_two_stage_ratchet_trajectory_prob`.
-/

namespace Paper.CoherentFitting
open Paper.Vanilla Paper.Ch5
open scoped BigOperators
@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Fixed-Point (`S = 2^48`) Division & 20-Squaring Exponential Bounds -/

abbrev ratchetScaleI : ℤ := 2 ^ 48
abbrev ratchetScaleR : ℝ := (2 ^ 48 : ℝ)
lemma ratchetScaleI_pos : (0 : ℤ) < ratchetScaleI := by decide
lemma ratchetScaleR_pos : (0 : ℝ) < ratchetScaleR := by unfold ratchetScaleR; norm_num
lemma ratchetScaleI_cast : ((ratchetScaleI : ℤ) : ℝ) = ratchetScaleR := by unfold ratchetScaleI ratchetScaleR; norm_num
def fdivI (a b : ℤ) : ℤ := a / b
def cdivI (a b : ℤ) : ℤ := -((-a) / b)
lemma fdivI_le_div {a b : ℤ} (hb : 0 < b) : ((fdivI a b : ℤ) : ℝ) ≤ (a : ℝ) / (b : ℝ) := by
  have hmod : 0 ≤ a % b := Int.emod_nonneg a hb.ne'
  rw [Int.emod_def] at hmod
  have hle : (a / b) * b ≤ a := by rw [mul_comm]; linarith
  exact (le_div_iff₀ (by exact_mod_cast hb)).mpr (by dsimp [fdivI]; exact_mod_cast hle)
lemma div_le_cdivI {a b : ℤ} (hb : 0 < b) : (a : ℝ) / (b : ℝ) ≤ ((cdivI a b : ℤ) : ℝ) := by
  have h := fdivI_le_div (a := -a) hb
  dsimp [cdivI, fdivI] at h ⊢; push_cast at h ⊢; rw [neg_div] at h; linarith
def pow2kLoI : ℕ → ℤ → ℤ | 0, p => p | k + 1, p => fdivI (pow2kLoI k p * pow2kLoI k p) ratchetScaleI
lemma pow2kLoI_nonneg {k : ℕ} {p : ℤ} (hp : 0 ≤ p) : 0 ≤ pow2kLoI k p := by
  induction k with | zero => exact hp | succ k ih => dsimp [pow2kLoI, fdivI]; exact Int.ediv_nonneg (mul_nonneg ih ih) ratchetScaleI_pos.le
lemma pow2kLoI_le_exp {k : ℕ} {p : ℤ} {u : ℝ} (hp0 : 0 ≤ p)
    (hpu : (p : ℝ) ≤ ratchetScaleR * Real.exp u) :
    ((pow2kLoI k p : ℤ) : ℝ) ≤ ratchetScaleR * Real.exp ((2 ^ k : ℝ) * u) := by
  induction k with
  | zero => rw [pow2kLoI]; simpa using hpu
  | succ k ih =>
    have hq0 : (0 : ℝ) ≤ ((pow2kLoI k p : ℤ) : ℝ) := by exact_mod_cast pow2kLoI_nonneg hp0
    have hS := ratchetScaleR_pos
    calc ((pow2kLoI (k + 1) p : ℤ) : ℝ)
        ≤ (((pow2kLoI k p * pow2kLoI k p : ℤ) : ℝ)) / ratchetScaleR := by
          rw [← ratchetScaleI_cast]; exact fdivI_le_div ratchetScaleI_pos
      _ ≤ ((ratchetScaleR * Real.exp ((2 ^ k : ℝ) * u)) *
            (ratchetScaleR * Real.exp ((2 ^ k : ℝ) * u))) / ratchetScaleR := by
          rw [Int.cast_mul]; exact div_le_div_of_nonneg_right (mul_le_mul ih ih hq0 (by positivity)) hS.le
      _ = ratchetScaleR * Real.exp ((2 ^ (k + 1) : ℝ) * u) := by
          have hexp : Real.exp ((2 ^ k : ℝ) * u) * Real.exp ((2 ^ k : ℝ) * u) =
              Real.exp ((2 ^ (k + 1) : ℝ) * u) := by
            rw [← Real.exp_add, pow_succ]; congr 1; ring
          calc ((ratchetScaleR * Real.exp ((2 ^ k : ℝ) * u)) *
                (ratchetScaleR * Real.exp ((2 ^ k : ℝ) * u))) / ratchetScaleR
              = ratchetScaleR * (Real.exp ((2 ^ k : ℝ) * u) * Real.exp ((2 ^ k : ℝ) * u)) := by
                field_simp [hS.ne']
            _ = _ := by rw [hexp]
def expLoI (t : ℤ) : ℤ :=
  let u := fdivI t (2 ^ 20)
  if ratchetScaleI + u ≤ 0 then 0 else pow2kLoI 20 (ratchetScaleI + u)
def expHiI (t : ℤ) : ℤ := cdivI (ratchetScaleI * ratchetScaleI) (expLoI (-t))
lemma expLoI_nonneg (t : ℤ) : 0 ≤ expLoI t := by dsimp [expLoI]; split_ifs <;> [exact le_rfl; exact pow2kLoI_nonneg (by omega)]
lemma expLoI_le (t : ℤ) : ((expLoI t : ℤ) : ℝ) ≤ ratchetScaleR * Real.exp ((t : ℝ) / ratchetScaleR) := by
  have hS := ratchetScaleR_pos
  unfold expLoI; dsimp only
  split_ifs with hle
  · rw [Int.cast_zero]; exact mul_nonneg hS.le (Real.exp_pos _).le
  · set u := fdivI t (2 ^ 20)
    have hu_pos : (0 : ℝ) < ((2 ^ 20 : ℤ) : ℝ) := by norm_num
    have hu_le : ((2 ^ 20 : ℤ) : ℝ) * (u : ℝ) ≤ (t : ℝ) := by
      rw [mul_comm]; exact (le_div_iff₀ hu_pos).mp (fdivI_le_div (by norm_num : (0 : ℤ) < 2 ^ 20))
    have hbase : (((ratchetScaleI + u : ℤ) : ℝ)) ≤ ratchetScaleR * Real.exp ((u : ℝ) / ratchetScaleR) := by
      rw [Int.cast_add, ratchetScaleI_cast]
      have hmul := mul_le_mul_of_nonneg_left (Real.add_one_le_exp ((u : ℝ) / ratchetScaleR)) hS.le
      rw [mul_add, mul_div_cancel₀ _ hS.ne', mul_one] at hmul; linarith
    have hnn : 0 ≤ ratchetScaleI + u := (not_le.mp hle).le
    refine (pow2kLoI_le_exp hnn hbase).trans (mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) hS.le)
    have h2 : (2 ^ 20 : ℝ) * ((u : ℝ) / ratchetScaleR) = (((2 ^ 20 : ℤ) : ℝ) * (u : ℝ)) / ratchetScaleR := by
      push_cast; ring
    rw [h2]; exact div_le_div_of_nonneg_right hu_le hS.le
lemma le_expHiI {t : ℤ} (hpos : 0 < expLoI (-t)) :
    ratchetScaleR * Real.exp ((t : ℝ) / ratchetScaleR) ≤ ((expHiI t : ℤ) : ℝ) := by
  have hS := ratchetScaleR_pos
  have hden_pos : (0 : ℝ) < ((expLoI (-t) : ℤ) : ℝ) := by exact_mod_cast hpos
  have hlo := expLoI_le (-t)
  rw [Int.cast_neg, neg_div, Real.exp_neg] at hlo
  have h1 : ratchetScaleR * Real.exp ((t : ℝ) / ratchetScaleR) ≤
      ((ratchetScaleI * ratchetScaleI : ℤ) : ℝ) / ((expLoI (-t) : ℤ) : ℝ) := by
    rw [le_div_iff₀ hden_pos, Int.cast_mul, ratchetScaleI_cast]
    have hmul := mul_le_mul_of_nonneg_right hlo (Real.exp_pos ((t : ℝ) / ratchetScaleR)).le
    rw [mul_assoc, inv_mul_cancel₀ (Real.exp_pos _).ne', mul_one] at hmul
    exact (mul_le_mul_of_nonneg_left hmul hS.le).trans_eq' (by ring)
  exact h1.trans (div_le_cdivI hpos)
lemma mul_scaled_bounds {x c : ℝ} {x_lo x_hi c_lo c_hi : ℤ}
    (hx_lo : (x_lo : ℝ) ≤ ratchetScaleR * x) (hx_hi : ratchetScaleR * x ≤ (x_hi : ℝ))
    (hc0 : 0 ≤ c_lo) (hc_lo : (c_lo : ℝ) ≤ ratchetScaleR * c) (hc_hi : ratchetScaleR * c ≤ (c_hi : ℝ)) :
    ((min (fdivI (x_lo * c_lo) ratchetScaleI) (fdivI (x_lo * c_hi) ratchetScaleI) : ℤ) : ℝ) ≤
      ratchetScaleR * (x * c) ∧
    ratchetScaleR * (x * c) ≤
      ((max (cdivI (x_hi * c_lo) ratchetScaleI) (cdivI (x_hi * c_hi) ratchetScaleI) : ℤ) : ℝ) := by
  have hS := ratchetScaleR_pos
  have hc0R : (0 : ℝ) ≤ (c_lo : ℝ) := by exact_mod_cast hc0
  have hc_nn : 0 ≤ ratchetScaleR * c := le_trans hc0R hc_lo
  constructor
  · rcases le_total (x_lo : ℝ) 0 with hxl | hxl
    · refine (by exact_mod_cast min_le_right _ _ : _ ≤ ((fdivI (x_lo * c_hi) ratchetScaleI : ℤ) : ℝ)).trans ?_
      refine (fdivI_le_div ratchetScaleI_pos).trans ?_
      rw [ratchetScaleI_cast, Int.cast_mul, div_le_iff₀ hS]
      have h1 : (x_lo : ℝ) * (c_hi : ℝ) ≤ (x_lo : ℝ) * (ratchetScaleR * c) :=
        mul_le_mul_of_nonpos_left hc_hi hxl
      have h2 : (x_lo : ℝ) * (ratchetScaleR * c) ≤ (ratchetScaleR * x) * (ratchetScaleR * c) :=
        mul_le_mul_of_nonneg_right hx_lo hc_nn
      linarith [show ratchetScaleR * (x * c) * ratchetScaleR = (ratchetScaleR * x) * (ratchetScaleR * c) by ring]
    · refine (by exact_mod_cast min_le_left _ _ : _ ≤ ((fdivI (x_lo * c_lo) ratchetScaleI : ℤ) : ℝ)).trans ?_
      refine (fdivI_le_div ratchetScaleI_pos).trans ?_
      rw [ratchetScaleI_cast, Int.cast_mul, div_le_iff₀ hS]
      have h1 : (x_lo : ℝ) * (c_lo : ℝ) ≤ (x_lo : ℝ) * (ratchetScaleR * c) :=
        mul_le_mul_of_nonneg_left hc_lo hxl
      have h2 : (x_lo : ℝ) * (ratchetScaleR * c) ≤ (ratchetScaleR * x) * (ratchetScaleR * c) :=
        mul_le_mul_of_nonneg_right hx_lo hc_nn
      linarith [show ratchetScaleR * (x * c) * ratchetScaleR = (ratchetScaleR * x) * (ratchetScaleR * c) by ring]
  · rcases le_total (x_hi : ℝ) 0 with hxh | hxh
    · refine (?_ : ratchetScaleR * (x * c) ≤ ((cdivI (x_hi * c_lo) ratchetScaleI : ℤ) : ℝ)).trans
        (by exact_mod_cast le_max_left _ _)
      refine (?_ : _ ≤ (((x_hi * c_lo : ℤ) : ℝ)) / ratchetScaleR).trans
        (by rw [← ratchetScaleI_cast]; exact div_le_cdivI ratchetScaleI_pos)
      rw [Int.cast_mul, le_div_iff₀ hS]
      have h1 : (ratchetScaleR * x) * (ratchetScaleR * c) ≤ (x_hi : ℝ) * (ratchetScaleR * c) :=
        mul_le_mul_of_nonneg_right hx_hi hc_nn
      have h2 : (x_hi : ℝ) * (ratchetScaleR * c) ≤ (x_hi : ℝ) * (c_lo : ℝ) :=
        mul_le_mul_of_nonpos_left hc_lo hxh
      linarith [show ratchetScaleR * (x * c) * ratchetScaleR = (ratchetScaleR * x) * (ratchetScaleR * c) by ring]
    · refine (?_ : ratchetScaleR * (x * c) ≤ ((cdivI (x_hi * c_hi) ratchetScaleI : ℤ) : ℝ)).trans
        (by exact_mod_cast le_max_right _ _)
      refine (?_ : _ ≤ (((x_hi * c_hi : ℤ) : ℝ)) / ratchetScaleR).trans
        (by rw [← ratchetScaleI_cast]; exact div_le_cdivI ratchetScaleI_pos)
      rw [Int.cast_mul, le_div_iff₀ hS]
      have h1 : (ratchetScaleR * x) * (ratchetScaleR * c) ≤ (x_hi : ℝ) * (ratchetScaleR * c) :=
        mul_le_mul_of_nonneg_right hx_hi hc_nn
      have h2 : (x_hi : ℝ) * (ratchetScaleR * c) ≤ (x_hi : ℝ) * (c_hi : ℝ) :=
        mul_le_mul_of_nonneg_left hc_hi hxh
      linarith [show ratchetScaleR * (x * c) * ratchetScaleR = (ratchetScaleR * x) * (ratchetScaleR * c) by ring]

/-! ## Section 2: Elementary Softmax Ratio & Difference Bounds -/

lemma softmax_opp_and_osd_bounds {C : ℕ} (z : Fin C → ℝ) (y s : Fin C) (hys : y ≠ s)
    (S_opp : Finset (Fin C)) (hy_not : y ∉ S_opp) (hs_not : s ∉ S_opp)
    {es_lo es_hi eo_lo eo_hi ro_lo ro_hi : ℝ}
    (hes0 : 0 ≤ es_lo) (heo0 : 0 ≤ eo_lo) (hro0 : 0 ≤ ro_lo)
    (hes : es_lo ≤ Real.exp (z s - z y) ∧ Real.exp (z s - z y) ≤ es_hi)
    (heo : eo_lo ≤ ∑ v ∈ ((Finset.univ \ S_opp).erase y).erase s, Real.exp (z v - z y) ∧
           ∑ v ∈ ((Finset.univ \ S_opp).erase y).erase s, Real.exp (z v - z y) ≤ eo_hi)
    (hro : ro_lo ≤ ∑ k ∈ S_opp, Real.exp (z k - z y) ∧ ∑ k ∈ S_opp, Real.exp (z k - z y) ≤ ro_hi) :
    let d_lo := es_lo + eo_lo; let d_hi := es_hi + eo_hi
    let rr_lo := eo_lo + ro_lo; let rr_hi := eo_hi + ro_hi
    (ro_lo / (1 + d_hi + ro_lo) ≤ ∑ k ∈ S_opp, vanillaSoftmax z k ∧
     ∑ k ∈ S_opp, vanillaSoftmax z k ≤ ro_hi / (1 + d_lo + ro_hi)) ∧
    (min ((2 * es_lo + rr_lo) / (1 + es_lo + rr_lo)) ((2 * es_lo + rr_hi) / (1 + es_lo + rr_hi)) ≤
       1 - vanillaSoftmax z y + vanillaSoftmax z s ∧
     1 - vanillaSoftmax z y + vanillaSoftmax z s ≤
       max ((2 * es_hi + rr_lo) / (1 + es_hi + rr_lo)) ((2 * es_hi + rr_hi) / (1 + es_hi + rr_hi))) := by
  intro d_lo d_hi rr_lo rr_hi
  let r_s := Real.exp (z s - z y)
  let r_o := ∑ v ∈ ((Finset.univ \ S_opp).erase y).erase s, Real.exp (z v - z y)
  let r_opp := ∑ k ∈ S_opp, Real.exp (z k - z y)
  have hrs_pos : 0 < r_s := Real.exp_pos _
  have hro_nn : 0 ≤ r_o := Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le
  have hropp_nn : 0 ≤ r_opp := Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le
  have hy_mem : y ∈ Finset.univ \ S_opp := Finset.mem_sdiff.mpr ⟨Finset.mem_univ y, hy_not⟩
  have hs_mem : s ∈ (Finset.univ \ S_opp).erase y :=
    Finset.mem_erase.mpr ⟨hys.symm, Finset.mem_sdiff.mpr ⟨Finset.mem_univ s, hs_not⟩⟩
  have hZ_div : (∑ c : Fin C, Real.exp (z c)) / Real.exp (z y) = 1 + r_s + r_o + r_opp := by
    rw [Finset.sum_div, Finset.sum_congr rfl fun c _ => (Real.exp_sub (z c) (z y)).symm,
      ← Finset.sum_sdiff (Finset.subset_univ S_opp),
      ← Finset.add_sum_erase (Finset.univ \ S_opp) _ hy_mem, sub_self, Real.exp_zero,
      ← Finset.add_sum_erase ((Finset.univ \ S_opp).erase y) _ hs_mem]
    dsimp [r_s, r_o, r_opp]; ring
  have hden_pos : 0 < 1 + r_s + r_o + r_opp := by linarith
  have hZ_pos : 0 < ∑ c : Fin C, Real.exp (z c) := Finset.sum_pos (fun c _ => Real.exp_pos (z c)) ⟨y, Finset.mem_univ y⟩
  have hcoord : ∀ c : Fin C, vanillaSoftmax z c = Real.exp (z c - z y) / (1 + r_s + r_o + r_opp) := fun c => by
    unfold vanillaSoftmax; rw [← hZ_div, Real.exp_sub]
    field_simp [(Real.exp_pos (z y)).ne', hZ_pos.ne']
  have hpopp_eq : ∑ k ∈ S_opp, vanillaSoftmax z k = r_opp / (1 + (r_s + r_o) + r_opp) := by
    simp_rw [hcoord, ← Finset.sum_div]; dsimp [r_opp]; ring
  have hosd_eq : 1 - vanillaSoftmax z y + vanillaSoftmax z s = (2 * r_s + (r_o + r_opp)) / (1 + r_s + (r_o + r_opp)) := by
    rw [hcoord y, hcoord s, sub_self, Real.exp_zero]; dsimp [r_s]; field_simp [hden_pos.ne']; ring
  have hd_hi_pos : 0 < 1 + d_hi + ro_lo := by dsimp [d_hi]; linarith [hes.1, hes.2, heo.1, heo.2]
  have hd_lo_pos : 0 < 1 + d_lo + ro_hi := by dsimp [d_lo]; linarith [hro.1, hro.2]
  constructor
  · rw [hpopp_eq]; constructor
    · rw [div_le_div_iff₀ hd_hi_pos (by linarith)]
      dsimp [d_hi]; nlinarith [hes.2, heo.2, hro.1]
    · rw [div_le_div_iff₀ (by linarith) hd_lo_pos]
      dsimp [d_lo]; nlinarith [hes.1, heo.1, hro.2]
  · rw [hosd_eq]; set rr := r_o + r_opp
    have hrr_lo : rr_lo ≤ rr := add_le_add heo.1 hro.1
    have hrr_hi : rr ≤ rr_hi := add_le_add heo.2 hro.2
    have hrr0 : 0 ≤ rr_lo := add_nonneg heo0 hro0
    have hrr_nn : 0 ≤ rr := le_trans hrr0 hrr_lo
    have hes_hi0 : 0 ≤ es_hi := le_trans hes0 (le_trans hes.1 hes.2)
    constructor
    · have h1 : (2 * es_lo + rr) / (1 + es_lo + rr) ≤ (2 * r_s + rr) / (1 + r_s + rr) := by
        rw [div_le_div_iff₀ (by linarith) (by linarith)]
        nlinarith [show (2 * r_s + rr) * (1 + es_lo + rr) - (2 * es_lo + rr) * (1 + r_s + rr) = (r_s - es_lo) * (2 + rr) by ring, hes.1]
      rcases le_total es_lo 1 with hle1 | hge1
      · refine (min_le_left _ _).trans (le_trans ?_ h1)
        rw [div_le_div_iff₀ (by linarith) (by linarith)]
        nlinarith [show (2 * es_lo + rr) * (1 + es_lo + rr_lo) - (2 * es_lo + rr_lo) * (1 + es_lo + rr) = (rr - rr_lo) * (1 - es_lo) by ring, mul_nonneg (sub_nonneg.mpr hrr_lo) (sub_nonneg.mpr hle1)]
      · refine (min_le_right _ _).trans (le_trans ?_ h1)
        rw [div_le_div_iff₀ (by linarith [hrr_hi]) (by linarith)]
        nlinarith [show (2 * es_lo + rr) * (1 + es_lo + rr_hi) - (2 * es_lo + rr_hi) * (1 + es_lo + rr) = (rr_hi - rr) * (es_lo - 1) by ring, mul_nonneg (sub_nonneg.mpr hrr_hi) (sub_nonneg.mpr hge1)]
    · have h1 : (2 * r_s + rr) / (1 + r_s + rr) ≤ (2 * es_hi + rr) / (1 + es_hi + rr) := by
        rw [div_le_div_iff₀ (by linarith) (by linarith)]
        nlinarith [show (2 * es_hi + rr) * (1 + r_s + rr) - (2 * r_s + rr) * (1 + es_hi + rr) = (es_hi - r_s) * (2 + rr) by ring, hes.2]
      rcases le_total es_hi 1 with hle1 | hge1
      · refine h1.trans (le_trans ?_ (le_max_right _ _))
        rw [div_le_div_iff₀ (by linarith) (by linarith [hrr_hi])]
        nlinarith [show (2 * es_hi + rr_hi) * (1 + es_hi + rr) - (2 * es_hi + rr) * (1 + es_hi + rr_hi) = (rr_hi - rr) * (1 - es_hi) by ring, mul_nonneg (sub_nonneg.mpr hrr_hi) (sub_nonneg.mpr hle1)]
      · refine h1.trans (le_trans ?_ (le_max_left _ _))
        rw [div_le_div_iff₀ (by linarith) (by linarith)]
        nlinarith [show (2 * es_hi + rr_lo) * (1 + es_hi + rr) - (2 * es_hi + rr) * (1 + es_hi + rr_lo) = (rr - rr_lo) * (es_hi - 1) by ring, mul_nonneg (sub_nonneg.mpr hrr_lo) (sub_nonneg.mpr hge1)]
lemma softmax_offpair_diff_abs_le {C : ℕ} (z : Fin C → ℝ) (y u v : Fin C) (huy : u ≠ y) (hvy : v ≠ y)
    {e_hi dz_hi : ℝ} (he0 : 0 ≤ e_hi) (_hdz0 : 0 ≤ dz_hi)
    (hu_gap : Real.exp (z u - z y) ≤ e_hi) (hv_gap : Real.exp (z v - z y) ≤ e_hi)
    (hdz : |z u - z v| ≤ dz_hi) :
    |vanillaSoftmax z u - vanillaSoftmax z v| ≤ (e_hi / (1 + e_hi)) * dz_hi := by
  have hp_bd : ∀ w : Fin C, w ≠ y → Real.exp (z w - z y) ≤ e_hi → vanillaSoftmax z w ≤ e_hi / (1 + e_hi) := fun w hwy hw => by
    unfold vanillaSoftmax
    have hZ_ge : Real.exp (z y) + Real.exp (z w) ≤ ∑ c : Fin C, Real.exp (z c) := by
      rw [← Finset.add_sum_erase Finset.univ _ (Finset.mem_univ y),
        ← Finset.add_sum_erase (Finset.univ.erase y) _ (Finset.mem_erase.mpr ⟨hwy, Finset.mem_univ w⟩)]
      linarith [Finset.sum_nonneg (s := (Finset.univ.erase y).erase w) fun c _ => (Real.exp_pos (z c)).le]
    have h1 : Real.exp (z w) / (∑ c : Fin C, Real.exp (z c)) ≤ Real.exp (z w) / (Real.exp (z y) + Real.exp (z w)) :=
      div_le_div_of_nonneg_left (Real.exp_pos _).le (add_pos (Real.exp_pos _) (Real.exp_pos _)) hZ_ge
    have h2 : Real.exp (z w) / (Real.exp (z y) + Real.exp (z w)) = Real.exp (z w - z y) / (1 + Real.exp (z w - z y)) := by
      rw [Real.exp_sub]; field_simp [(Real.exp_pos (z y)).ne', (add_pos (Real.exp_pos (z y)) (Real.exp_pos (z w))).ne']
    rw [h2] at h1
    exact h1.trans ((div_le_div_iff₀ (by positivity) (by positivity)).mpr (by nlinarith))
  have hpu := hp_bd u huy hu_gap; have hpv := hp_bd v hvy hv_gap
  have hdiff : ∀ a b : Fin C, vanillaSoftmax z a - vanillaSoftmax z b ≤ vanillaSoftmax z a * (z a - z b) := fun a b => by
    have hpa_nn : 0 ≤ vanillaSoftmax z a := div_nonneg (Real.exp_pos _).le (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
    have hZ_pos : 0 < ∑ c : Fin C, Real.exp (z c) := Finset.sum_pos (fun c _ => Real.exp_pos (z c)) ⟨a, Finset.mem_univ a⟩
    have hratio : vanillaSoftmax z a - vanillaSoftmax z b = vanillaSoftmax z a * (1 - Real.exp (-(z a - z b))) := by
      unfold vanillaSoftmax
      rw [show -(z a - z b) = z b - z a by ring, Real.exp_sub]; field_simp [(Real.exp_pos (z a)).ne', hZ_pos.ne']
    rw [hratio]; exact mul_le_mul_of_nonneg_left (by linarith [Real.add_one_le_exp (-(z a - z b))]) hpa_nn
  rcases le_total (z v) (z u) with h | h
  · have hge : vanillaSoftmax z v ≤ vanillaSoftmax z u :=
      div_le_div_of_nonneg_right (Real.exp_le_exp.mpr h) (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
    rw [abs_of_nonneg (sub_nonneg.mpr hge)]
    have hd : z u - z v ≤ dz_hi := (le_abs_self _).trans hdz
    exact (hdiff u v).trans (mul_le_mul hpu hd (sub_nonneg.mpr h) (by positivity))
  · have hge : vanillaSoftmax z u ≤ vanillaSoftmax z v :=
      div_le_div_of_nonneg_right (Real.exp_le_exp.mpr h) (Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le)
    rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr hge)]
    have hd : z v - z u ≤ dz_hi := (le_abs_self (z v - z u)).trans (by rw [abs_sub_comm]; exact hdz)
    exact (hdiff v u).trans (mul_le_mul hpv hd (sub_nonneg.mpr h) (by positivity))

/-! ## Section 3: Gate-Cancelling `sharedZ` Invariant & Computable `Int` Ratchet Verifier -/

def sharedU (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (j : Fin P.m) : ℝ :=
  sharedWCoarse P θ j + (P.α / 2) * sharedWFineOwn P θ j
def sharedV (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (j : Fin P.m) : ℝ :=
  sharedWCoarse P θ j - (P.α / 2) * sharedWFineOwn P θ j
def sharedZ (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (j : Fin P.m) : ℝ :=
  sharedU P θ j - ((2 - P.α ^ 2) / (2 + P.α ^ 2)) * sharedV P θ j
lemma sharedU_wCoarse_from_ZV (P : SharedTwoStageParams) (θ : VanillaParams P.modelConfig) (j : Fin P.m) :
    sharedU P θ j = sharedZ P θ j + ((2 - P.α ^ 2) / (2 + P.α ^ 2)) * sharedV P θ j ∧
    sharedWCoarse P θ j = ((2 + P.α ^ 2) * sharedZ P θ j + 4 * sharedV P θ j) / (2 * (2 + P.α ^ 2)) := by
  have hpos : (0 : ℝ) < 2 + P.α ^ 2 := by positivity
  refine ⟨by dsimp [sharedZ]; ring, ?_⟩
  dsimp [sharedZ, sharedU, sharedV]; field_simp [hpos.ne']; ring
lemma shared_ZV_step_eq (P : SharedTwoStageParams) (hσ : 0 < P.σ_w) (hsp : 0 ≤ P.ε_span) (hα : 0 ≤ P.α)
    (hε : 0 ≤ P.ε_cl) (hr : 0 ≤ P.r_id) (hgap : P.ε_span * (P.α / 2 + max P.ε_cl P.r_id) < P.σ_w / 2)
    (N_tot : ℕ) (ω : Fin N_tot → (Fin P.m_b → Fin P.n)) (t : ℕ) (ht : t < N_tot) (j : Fin P.m) :
    let θ := prefixStochTraj (vanillaStochStep P.setting) P.initParams ω t ht.le
    let B := ω ⟨t, ht⟩; let θ' := vanillaCESGDStep P.setting B θ; let u := P.unitClass j
    let pre := sharedUnitPre P.d P.m P.C P.hd_pos P.hm_pos P.hC_pos
    let kp := (2 + P.α ^ 2) / 4; let km := (2 - P.α ^ 2) / 4
    (sharedZ P θ' j - sharedZ P θ j = P.η * (P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b,
      if (B s).val < P.n_clean then
        (if P.datasetY (B s) = u then (2 * P.α ^ 2 / (2 + P.α ^ 2)) * (if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0)
         else if P.datasetY (B s) = P.siblingPartner u then 0
         else if P.isPlusSample (B s) = P.isPlusUnit j then (P.α ^ 2 / (2 + P.α ^ 2)) * (if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0)
         else 0)
      else (P.α ^ 2 / (2 + P.α ^ 2)) * (if P.isPlusSample (B s) = P.isPlusUnit j ∧ 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0)) ∧
    (sharedV P θ' j - sharedV P θ j = P.η * (P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b,
      if (B s).val < P.n_clean then
        (if P.datasetY (B s) = u then km * (if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0)
         else if P.datasetY (B s) = P.siblingPartner u then kp * (if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0)
         else if P.isPlusSample (B s) = P.isPlusUnit j then (1 / 2 : ℝ) * (if 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0)
         else 0)
      else (1 / 2 : ℝ) * (if P.isPlusSample (B s) = P.isPlusUnit j ∧ 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0)) := by
  intro θ B θ' u pre kp km
  have hden : (0 : ℝ) < 2 + P.α ^ 2 := by positivity
  have hwc := shared_wCoarse_step_eq P hσ hsp hα hε hr hgap N_tot ω t ht j
  have hwf := shared_wFineOwn_step_eq P B θ j
  have hpair_same : ∀ i : Fin P.n, i.val < P.n_clean → (P.datasetY i = u ∨ P.datasetY i = P.siblingPartner u) →
      P.isPlusSample i = P.isPlusUnit j := fun i hcl hp => by
    have hy : decide ((P.datasetY i).val < P.k_sib) = P.isPlusSample i := by
      simp [SharedTwoStageParams.datasetY, SharedTwoStageParams.isPlusSample, hcl]
    rw [← hy, SharedTwoStageParams.isPlusUnit]; rcases hp with h1 | h2
    · rw [h1]
    · rw [h2]; exact decide_eq_decide.mpr (P.siblingPartner_superclass u)
  have hZ_diff : sharedZ P θ' j - sharedZ P θ j =
      (2 * P.α ^ 2 / (2 + P.α ^ 2)) * (sharedWCoarse P θ' j - sharedWCoarse P θ j) +
      (2 * P.α / (2 + P.α ^ 2)) * (sharedWFineOwn P θ' j - sharedWFineOwn P θ j) := by
    dsimp [sharedZ, sharedU, sharedV]; field_simp [hden.ne']; ring
  have hV_diff : sharedV P θ' j - sharedV P θ j =
      (sharedWCoarse P θ' j - sharedWCoarse P θ j) - (P.α / 2) * (sharedWFineOwn P θ' j - sharedWFineOwn P θ j) := by
    dsimp [sharedV]; ring
  constructor
  · rw [hZ_diff, hwc, hwf]
    calc (2 * P.α ^ 2 / (2 + P.α ^ 2)) * ((P.η / 2) * (P.m_b : ℝ)⁻¹ * ∑ s, _) +
          (2 * P.α / (2 + P.α ^ 2)) * (P.η * (P.α / 2) * (P.m_b : ℝ)⁻¹ * ∑ s, _)
        = P.η * (P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b,
            ((P.α ^ 2 / (2 + P.α ^ 2)) * (if P.isPlusSample (B s) = P.isPlusUnit j ∧ 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0) +
             (P.α ^ 2 / (2 + P.α ^ 2)) * (if (B s).val < P.n_clean ∧ (P.datasetY (B s) = u ∨ P.datasetY (B s) = P.siblingPartner u) ∧ 0 < pre θ (P.datasetX (B s)) j then (if P.datasetY (B s) = u then 1 else -1) * sharedNegDa P θ (B s) j else 0)) := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]; ring
      _ = _ := by
        congr 1; refine Finset.sum_congr rfl fun s _ => ?_
        by_cases hcl : (B s).val < P.n_clean
        · rw [ite_eq_left hcl]
          by_cases hu1 : P.datasetY (B s) = u
          · have hps := hpair_same (B s) hcl (Or.inl hu1)
            rw [ite_eq_left hu1]; by_cases ha : 0 < pre θ (P.datasetX (B s)) j
            · rw [ite_eq_left ⟨hps, ha⟩, ite_eq_left ⟨hcl, Or.inl hu1, ha⟩, ite_eq_left hu1, ite_eq_left ha]; ring
            · simp [ha]
          · rw [ite_eq_right hu1]; by_cases hu2 : P.datasetY (B s) = P.siblingPartner u
            · have hps := hpair_same (B s) hcl (Or.inr hu2)
              rw [ite_eq_left hu2]; by_cases ha : 0 < pre θ (P.datasetX (B s)) j
              · rw [ite_eq_left ⟨hps, ha⟩, ite_eq_left ⟨hcl, Or.inr hu2, ha⟩, ite_eq_right hu1]; ring
              · simp [ha]
            · have hnot_pair : ¬ ((B s).val < P.n_clean ∧ (P.datasetY (B s) = u ∨ P.datasetY (B s) = P.siblingPartner u) ∧ 0 < pre θ (P.datasetX (B s)) j) := fun h => h.2.1.elim hu1 hu2
              rw [ite_eq_right hu2, ite_eq_right hnot_pair, mul_zero, add_zero]
              by_cases hps : P.isPlusSample (B s) = P.isPlusUnit j <;> simp [hps, hu1]
        · simp [hcl]
  · rw [hV_diff, hwc, hwf]
    calc (P.η / 2) * (P.m_b : ℝ)⁻¹ * (∑ s, _) - (P.α / 2) * (P.η * (P.α / 2) * (P.m_b : ℝ)⁻¹ * ∑ s, _)
        = P.η * (P.m_b : ℝ)⁻¹ * ∑ s : Fin P.m_b,
            ((1 / 2 : ℝ) * (if P.isPlusSample (B s) = P.isPlusUnit j ∧ 0 < pre θ (P.datasetX (B s)) j then sharedNegDa P θ (B s) j else 0) -
             (P.α ^ 2 / 4) * (if (B s).val < P.n_clean ∧ (P.datasetY (B s) = u ∨ P.datasetY (B s) = P.siblingPartner u) ∧ 0 < pre θ (P.datasetX (B s)) j then (if P.datasetY (B s) = u then 1 else -1) * sharedNegDa P θ (B s) j else 0)) := by
          rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]; ring
      _ = _ := by
        congr 1; refine Finset.sum_congr rfl fun s _ => ?_
        by_cases hcl : (B s).val < P.n_clean
        · rw [ite_eq_left hcl]
          by_cases hu1 : P.datasetY (B s) = u
          · have hps := hpair_same (B s) hcl (Or.inl hu1)
            rw [ite_eq_left hu1]; by_cases ha : 0 < pre θ (P.datasetX (B s)) j
            · rw [ite_eq_left ⟨hps, ha⟩, ite_eq_left ⟨hcl, Or.inl hu1, ha⟩, ite_eq_left hu1, ite_eq_left ha]; dsimp [km]; ring
            · simp [ha]
          · rw [ite_eq_right hu1]; by_cases hu2 : P.datasetY (B s) = P.siblingPartner u
            · have hps := hpair_same (B s) hcl (Or.inr hu2)
              rw [ite_eq_left hu2]; by_cases ha : 0 < pre θ (P.datasetX (B s)) j
              · rw [ite_eq_left ⟨hps, ha⟩, ite_eq_left ⟨hcl, Or.inr hu2, ha⟩, ite_eq_right hu1, ite_eq_left ha]; dsimp [kp]; ring
              · simp [ha]
            · have hnot_pair : ¬ ((B s).val < P.n_clean ∧ (P.datasetY (B s) = u ∨ P.datasetY (B s) = P.siblingPartner u) ∧ 0 < pre θ (P.datasetX (B s)) j) := fun h => h.2.1.elim hu1 hu2
              rw [ite_eq_right hu2, ite_eq_right hnot_pair, mul_zero, sub_zero]
              by_cases hps : P.isPlusSample (B s) = P.isPlusUnit j <;> simp [hps, hu1]
        · simp [hcl]
structure RatchetIntConfig where
  (k_half : ℕ)
  (alpha_num alpha_den A0_b B0_b eps_B_I : ℤ)
  (N_tot T0 : ℕ)
  (eta_sh : ℕ := 22)
  (c0_sh : ℕ := 20)
  (pool_gap_I : ℤ := 1)
  (noisy_pad_I : ℤ := 1)
  (err_no_I : ℤ := 1)
structure RatchetIntState where
  (Z_lo Z_hi V_lo V_hi o_hi : ℤ)

namespace RatchetIntConfig
def CI (cfg : RatchetIntConfig) : ℤ := 4 * (cfg.k_half : ℤ)
def kSibI (cfg : RatchetIntConfig) : ℤ := 2 * (cfg.k_half : ℤ)
def cleanLoI (cfg : RatchetIntConfig) : ℤ := fdivI ratchetScaleI cfg.CI - cfg.pool_gap_I - cfg.eps_B_I
def cleanHiI (cfg : RatchetIntConfig) : ℤ := cdivI ratchetScaleI cfg.CI + cfg.eps_B_I
def kpNum (cfg : RatchetIntConfig) : ℤ := 2 * cfg.alpha_den ^ 2 + cfg.alpha_num ^ 2
def kmNum (cfg : RatchetIntConfig) : ℤ := 2 * cfg.alpha_den ^ 2 - cfg.alpha_num ^ 2
def kDen (cfg : RatchetIntConfig) : ℤ := 4 * cfg.alpha_den ^ 2
def etaPowI (cfg : RatchetIntConfig) : ℤ := (2 : ℤ) ^ cfg.eta_sh
lemma etaPowI_pos (cfg : RatchetIntConfig) : (0 : ℤ) < cfg.etaPowI := pow_pos (by decide) cfg.eta_sh
def c0I (cfg : RatchetIntConfig) : ℤ := 5 * (2 : ℤ) ^ (47 - cfg.c0_sh)
def initState (cfg : RatchetIntConfig) : RatchetIntState :=
  { Z_lo := fdivI (2 * cfg.alpha_num ^ 2 * cfg.c0I) cfg.kpNum - 2
    Z_hi := cdivI (2 * cfg.alpha_num ^ 2 * cfg.c0I) cfg.kpNum + 2
    V_lo := cfg.c0I - 1, V_hi := cfg.c0I + 1, o_hi := 1 }
end RatchetIntConfig
def ratchetMarginsI (cfg : RatchetIntConfig) (st : RatchetIntState) :
    ℤ × ℤ × ℤ × ℤ × ℤ × ℤ × ℤ × ℤ × ℤ :=
  let U_lo := st.Z_lo + fdivI (cfg.kmNum * st.V_lo) cfg.kpNum
  let U_hi := st.Z_hi + cdivI (cfg.kmNum * st.V_hi) cfg.kpNum
  let c_lo := fdivI (cfg.kpNum * st.Z_lo + 4 * cfg.alpha_den ^ 2 * st.V_lo) (2 * cfg.kpNum)
  let c_hi := cdivI (cfg.kpNum * st.Z_hi + 4 * cfg.alpha_den ^ 2 * st.V_hi) (2 * cfg.kpNum)
  let off_rad := cdivI (cfg.alpha_num * st.o_hi) (2 * cfg.alpha_den)
  let po_lo := max 0 (U_lo - 1); let po_hi := max 0 (U_hi + 1)
  let ps_lo := max 0 (st.V_lo - 1); let ps_hi := max 0 (st.V_hi + 1)
  let poth_lo := max 0 (c_lo - off_rad - 1); let poth_hi := max 0 (c_hi + off_rad + 1)
  let coarse_lo := (2 * cfg.A0_b + cfg.B0_b) * po_lo + (2 * cfg.A0_b - cfg.B0_b) * ps_lo +
    (cfg.kSibI - 2) * (2 * cfg.A0_b) * poth_lo - 2
  let coarse_hi := (2 * cfg.A0_b + cfg.B0_b) * po_hi + (2 * cfg.A0_b - cfg.B0_b) * ps_hi +
    (cfg.kSibI - 2) * (2 * cfg.A0_b) * poth_hi + 2
  let sib_lo := 2 * cfg.B0_b * (po_lo - ps_hi) - 2
  let sib_hi := 2 * cfg.B0_b * (po_hi - ps_lo) + 2
  let oth_lo := if 2 ≤ cfg.k_half then cfg.B0_b * (po_lo - ps_hi - (poth_hi - poth_lo)) - 2 else sib_lo
  (U_lo, c_lo, off_rad, poth_hi - poth_lo, coarse_lo, coarse_hi, sib_lo, sib_hi, (oth_lo * 1) + 0)
def ratchetOthHiI (cfg : RatchetIntConfig) (st : RatchetIntState) : ℤ :=
  let U_hi := st.Z_hi + cdivI (cfg.kmNum * st.V_hi) cfg.kpNum
  let c_lo := fdivI (cfg.kpNum * st.Z_lo + 4 * cfg.alpha_den ^ 2 * st.V_lo) (2 * cfg.kpNum)
  let c_hi := cdivI (cfg.kpNum * st.Z_hi + 4 * cfg.alpha_den ^ 2 * st.V_hi) (2 * cfg.kpNum)
  let off_rad := cdivI (cfg.alpha_num * st.o_hi) (2 * cfg.alpha_den)
  let po_hi := max 0 (U_hi + 1); let ps_lo := max 0 (st.V_lo - 1)
  let poth_lo := max 0 (c_lo - off_rad - 1); let poth_hi := max 0 (c_hi + off_rad + 1)
  if 2 ≤ cfg.k_half then cfg.B0_b * (po_hi - ps_lo + (poth_hi - poth_lo)) + 2
  else 2 * cfg.B0_b * (po_hi - ps_lo) + 2
def ratchetStepI (cfg : RatchetIntConfig) (st : RatchetIntState) : RatchetIntState :=
  let (_, _, _, dpoth, coarse_lo, coarse_hi, sib_lo, sib_hi, oth_lo) := ratchetMarginsI cfg st
  let oth_hi := ratchetOthHiI cfg st
  let R_opp_hi := cfg.kSibI * expHiI (-coarse_lo)
  let R_opp_lo := cfg.kSibI * expLoI (-coarse_hi)
  let e_sib_lo := expLoI (-sib_hi); let e_sib_hi := expHiI (-sib_lo)
  let e_oth_lo := expLoI (-oth_hi); let e_oth_hi := expHiI (-oth_lo)
  let D_same_lo := e_sib_lo + (cfg.kSibI - 2) * e_oth_lo
  let D_same_hi := e_sib_hi + (cfg.kSibI - 2) * e_oth_hi
  let p_opp_hi := cdivI (R_opp_hi * ratchetScaleI) (ratchetScaleI + D_same_lo + R_opp_hi)
  let p_opp_lo := fdivI (R_opp_lo * ratchetScaleI) (ratchetScaleI + D_same_hi + R_opp_lo)
  let r_rest_lo := (cfg.kSibI - 2) * e_oth_lo + R_opp_lo
  let r_rest_hi := (cfg.kSibI - 2) * e_oth_hi + R_opp_hi
  let osd_lo := min (fdivI ((2 * e_sib_lo + r_rest_lo) * ratchetScaleI) (ratchetScaleI + e_sib_lo + r_rest_lo))
                    (fdivI ((2 * e_sib_lo + r_rest_hi) * ratchetScaleI) (ratchetScaleI + e_sib_lo + r_rest_hi))
  let osd_hi := max (cdivI ((2 * e_sib_hi + r_rest_lo) * ratchetScaleI) (ratchetScaleI + e_sib_hi + r_rest_lo))
                    (cdivI ((2 * e_sib_hi + r_rest_hi) * ratchetScaleI) (ratchetScaleI + e_sib_hi + r_rest_hi))
  let diff_oth_hi := if 2 ≤ cfg.k_half then
      let dz_oth := 2 * cfg.B0_b * dpoth + 2
      let p_oth_hi := cdivI (e_oth_hi * ratchetScaleI) (ratchetScaleI + e_oth_hi)
      cdivI (p_oth_hi * dz_oth) ratchetScaleI
    else 0
  let da_own_lo := 2 * cfg.A0_b * p_opp_lo + cfg.B0_b * osd_lo - 1
  let da_own_hi := 2 * cfg.A0_b * p_opp_hi + cfg.B0_b * osd_hi + 1
  let da_sib_lo := 2 * cfg.A0_b * p_opp_lo - cfg.B0_b * osd_hi - 1
  let da_sib_hi := 2 * cfg.A0_b * p_opp_hi - cfg.B0_b * osd_lo + 1
  let da_oth_lo := 2 * cfg.A0_b * p_opp_lo - cfg.B0_b * diff_oth_hi - 1
  let da_oth_hi := 2 * cfg.A0_b * p_opp_hi + cfg.B0_b * diff_oth_hi + 1
  let cl_lo := cfg.cleanLoI; let cl_hi := cfg.cleanHiI
  let c_own_lo := min (fdivI (da_own_lo * cl_lo) ratchetScaleI) (fdivI (da_own_lo * cl_hi) ratchetScaleI)
  let c_own_hi := max (cdivI (da_own_hi * cl_lo) ratchetScaleI) (cdivI (da_own_hi * cl_hi) ratchetScaleI)
  let c_sib_lo := min (fdivI (da_sib_lo * cl_lo) ratchetScaleI) (fdivI (da_sib_lo * cl_hi) ratchetScaleI)
  let c_sib_hi := max (cdivI (da_sib_hi * cl_lo) ratchetScaleI) (cdivI (da_sib_hi * cl_hi) ratchetScaleI)
  let c_oth_lo := min (fdivI (da_oth_lo * cl_lo) ratchetScaleI) (fdivI (da_oth_lo * cl_hi) ratchetScaleI)
  let c_oth_hi := max (cdivI (da_oth_hi * cl_lo) ratchetScaleI) (cdivI (da_oth_hi * cl_hi) ratchetScaleI)
  let z_num_lo := 2 * cfg.alpha_num ^ 2 * c_own_lo + (cfg.kSibI - 2) * cfg.alpha_num ^ 2 * c_oth_lo
  let z_num_hi := 2 * cfg.alpha_num ^ 2 * c_own_hi + (cfg.kSibI - 2) * cfg.alpha_num ^ 2 * c_oth_hi
  let Z_lo' := st.Z_lo + fdivI z_num_lo (cfg.kpNum * cfg.etaPowI) - cfg.noisy_pad_I
  let Z_hi' := st.Z_hi + cdivI z_num_hi (cfg.kpNum * cfg.etaPowI) + cfg.noisy_pad_I
  let V_lo' := if 0 < st.V_lo - 1 then
      let v_num_lo := cfg.kmNum * c_own_lo + cfg.kpNum * c_sib_lo + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_lo
      st.V_lo + fdivI v_num_lo (cfg.kDen * cfg.etaPowI) - cfg.noisy_pad_I
    else
      let v_off_lo := cfg.kmNum * c_own_lo + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_lo
      let v_on_lo := cfg.kmNum * c_own_lo + cfg.kpNum * min 0 c_sib_lo + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_lo
      min (st.V_lo + fdivI v_off_lo (cfg.kDen * cfg.etaPowI) - cfg.noisy_pad_I)
          (max st.V_lo (-1) + fdivI v_on_lo (cfg.kDen * cfg.etaPowI) - cfg.noisy_pad_I)
  let V_hi' := if 0 < st.V_lo - 1 then
      let v_num_hi := cfg.kmNum * c_own_hi + cfg.kpNum * c_sib_hi + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_hi
      st.V_hi + cdivI v_num_hi (cfg.kDen * cfg.etaPowI) + cfg.noisy_pad_I
    else
      let v_all_hi := cfg.kmNum * c_own_hi + cfg.kpNum * c_sib_hi + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_hi
      let v_part_hi := cfg.kmNum * c_own_hi + cfg.kpNum * max 0 c_sib_hi + (cfg.kSibI - 2) * (2 * cfg.alpha_den ^ 2) * c_oth_hi
      let V_on := st.V_hi + cdivI v_all_hi (cfg.kDen * cfg.etaPowI) + cfg.noisy_pad_I
      let V_part := min st.V_hi 1 + cdivI v_part_hi (cfg.kDen * cfg.etaPowI) + cfg.noisy_pad_I
      if 1 < st.V_hi then max V_on V_part else V_part
  let o_hi' := if 2 ≤ cfg.k_half then
      st.o_hi + cdivI (cfg.alpha_num * (c_oth_hi - c_oth_lo)) (2 * cfg.alpha_den * cfg.etaPowI)
    else st.o_hi
  { Z_lo := Z_lo', Z_hi := Z_hi', V_lo := V_lo', V_hi := V_hi', o_hi := o_hi' }
def ratchetStateAt (cfg : RatchetIntConfig) : ℕ → RatchetIntState | 0 => cfg.initState | t + 1 => ratchetStepI cfg (ratchetStateAt cfg t)
def ratchetStepGatesOk (cfg : RatchetIntConfig) (st : RatchetIntState) : Bool :=
  let (U_lo, c_lo, off_rad, _, coarse_lo, _, sib_lo, _, oth_lo) := ratchetMarginsI cfg st
  decide (0 < U_lo - 1 ∧ 0 < c_lo - off_rad - 1 ∧ 0 ≤ st.o_hi ∧
    0 < expLoI coarse_lo ∧ 0 < expLoI sib_lo ∧ 0 < expLoI oth_lo)
def ratchetObsOkAt (cfg : RatchetIntConfig) (t : ℕ) (st : RatchetIntState) : Bool :=
  let (_, c_lo, _, _, coarse_lo, _, sib_lo, sib_hi, oth_lo) := ratchetMarginsI cfg st
  let fine_lo := min sib_lo oth_lo
  decide (cfg.err_no_I < c_lo ∧ 2 < cfg.kSibI * (2 * cfg.A0_b - cfg.B0_b) * (c_lo - cfg.err_no_I) ∧
    (t = cfg.T0 → ratchetScaleI ≤ coarse_lo ∧ sib_hi < ratchetScaleI) ∧
    (cfg.T0 ≤ t → ratchetScaleI ≤ coarse_lo) ∧
    (t = cfg.N_tot → ratchetScaleI ≤ fine_lo))
def ratchetLoopOk (cfg : RatchetIntConfig) : ℕ → RatchetIntState → Bool
  | 0, st => ratchetObsOkAt cfg cfg.N_tot st
  | rem + 1, st =>
      let t := cfg.N_tot - (rem + 1)
      ratchetObsOkAt cfg t st && ratchetStepGatesOk cfg st && ratchetLoopOk cfg rem (ratchetStepI cfg st)
def ratchetVerifyAll (cfg : RatchetIntConfig) : Bool :=
  decide (1 ≤ cfg.k_half ∧ 0 < cfg.alpha_num ∧ 0 < cfg.alpha_den ∧ cfg.alpha_num ≤ cfg.alpha_den ∧
    0 < cfg.A0_b ∧ 0 < cfg.B0_b ∧ cfg.B0_b ≤ cfg.A0_b ∧ 0 < cfg.cleanLoI ∧ cfg.T0 ≤ cfg.N_tot) &&
  ratchetLoopOk cfg cfg.N_tot cfg.initState
structure SharedRatchetConfigMatch (P : SharedTwoStageParams) (scale ε_B δ_no : ℝ) (cfg : RatchetIntConfig) : Prop where
  hk_half : P.k_half = cfg.k_half
  hc0_sh : cfg.c0_sh ≤ 47
  hscale_pos : 0 < scale
  hα : P.α = (cfg.alpha_num : ℝ) / (cfg.alpha_den : ℝ)
  hA0 : P.A0_t = (cfg.A0_b : ℝ) * scale
  hB0 : P.B0_t = (cfg.B0_b : ℝ) * scale
  hσ : P.σ_w = (2 : ℝ) ^ (-(cfg.c0_sh : ℤ)) / scale
  hη_scale : P.η * scale ^ 2 = (2 : ℝ) ^ (-(cfg.eta_sh : ℤ)) * (P.q_rep : ℝ)
  hη_pos : 0 < P.η
  hη_bd : 2 * (cfg.N_tot : ℝ) * P.η ≤ 1 / 2
  hsp_nn : 0 ≤ P.ε_span
  hsp_bd : ratchetScaleR * (scale * P.ε_span) ≤ 1
  hε0 : 0 ≤ P.ε_cl
  hε1 : P.ε_cl ≤ 1 / 2
  hr0 : 0 ≤ P.r_id
  hr1 : P.r_id ≤ 1 / 2
  hεB : 0 ≤ ε_B
  hεB_var : 2 * ε_B ≤ 3 * sharedClassVarCap P
  hδ_no : 0 ≤ δ_no
  hcross_gap : P.ε_span * (P.α / 2 + max P.ε_cl P.r_id) < P.σ_w / 2
  hcl_lo : (cfg.cleanLoI : ℝ) ≤ ratchetScaleR * ratchetCleanFracLo P ε_B
  hcl_hi : ratchetScaleR * ratchetCleanFracHi P ε_B ≤ (cfg.cleanHiI : ℝ)
  herr_pre : ratchetScaleR * (scale * ratchetErrPreClean P cfg.N_tot ε_B) ≤ 1
  herr_no : ratchetScaleR * (scale * (P.ε_span * P.r_id + (cfg.N_tot : ℝ) * ratchetStepIdNoisy P cfg.N_tot δ_no * P.r_id)) ≤ (cfg.err_no_I : ℝ)
  herr_W1 : ratchetScaleR * ((P.m : ℝ) * ratchetATight P cfg.N_tot * ratchetWTight P cfg.N_tot) ≤ 1
  herr_da : ratchetScaleR * (((P.q_rep : ℝ) / scale) * (2 * ratchetATight P cfg.N_tot)) ≤ 1
  hnoisy_wc : ratchetScaleR * (scale * (P.η / 2) * ratchetNoisyFracHi P δ_no * (2 * ratchetAEff P cfg.N_tot)) ≤ (cfg.noisy_pad_I : ℝ)
def RatchetStateHolds (P : SharedTwoStageParams) (scale : ℝ) (θ : VanillaParams P.modelConfig) (st : RatchetIntState) : Prop :=
  (∀ j : Fin P.m, (st.Z_lo : ℝ) ≤ ratchetScaleR * (scale * sharedZ P θ j) ∧
                  ratchetScaleR * (scale * sharedZ P θ j) ≤ (st.Z_hi : ℝ) ∧
                  (st.V_lo : ℝ) ≤ ratchetScaleR * (scale * sharedV P θ j) ∧
                  ratchetScaleR * (scale * sharedV P θ j) ≤ (st.V_hi : ℝ)) ∧
  (∀ (j : Fin P.m) (v : Fin P.C), (v.val < P.k_sib ↔ (P.unitClass j).val < P.k_sib) →
    v ≠ P.unitClass j → v ≠ P.siblingPartner (P.unitClass j) →
    ratchetScaleR * (scale * |(θ 0).W j ⟨sharedPairColOfClass P v, by have := (sharedPairColOfClass_bounds P v).2; dsimp [SharedTwoStageParams.d]; omega⟩|) ≤ (st.o_hi : ℝ))

end
end
end Paper.CoherentFitting
