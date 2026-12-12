module

public import Paper.Math.Bootstrap.DiscreteBihari
public import Paper.Derived.MultilayerTrunkRelay
public import Paper.Derived.StageTubeMemorizationBarrier
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Paper.Derived.MultilayerStageSharpening — Depth `L ≥ 3` Stage Sharpening, Unbalanced Collapse, Tent Barriers & Stage-0 Gram Compression

Self-contained Layer-2 deductive formalization (`0 sorry`, `0 admit`, `0 Paper.Assumptions.*`):
1. `Thm 2.1`: Discrete finite-`η` Winner-Take-All stage sharpening (`L ≥ 3` microscopic `O(u₀)`
   lockdown vs. `L = 2` algebraic lower bound `Γ^θ u₀^{1-θ}`).
2. `Thm 2.2`: Exact `L`-layer conservation-breaking identity, big-layer quenching envelope,
   collapse back to `L_eff ∈ {1, 2}` under unbalanced uniform `η`, and exact layerwise-LR rescue.
3. `Thms 2.3–2.4`: Arbitrary-depth `L`-layer AM–GM tent norm floor (`.relu` & `.tanh`), all-layer
   kink-exact `.relu` Euler identity + margin supply ceiling, and `.tanh` triangular polynomial
   cascade (`deg 2^L - 1`) without `Wu–Ma–E`.
4. `Thm 2.5`: Stage-0 Layer-1 → Layer-2 Gram ambient nuisance compression (`.relu` & `.tanh`).
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla Paper.Math.Bootstrap
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Discrete Finite-Step Winner-Take-All Stage Sharpening (`Theorem 2.1`) -/

private lemma rpow_one_add_mul_le {x θ : ℝ} (hx : 0 ≤ x) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) : (1 + x) ^ θ ≤ 1 + θ * x := by
  let y : ℝ := 1 + θ * x; have hx1 : 0 < 1 + x := (by linarith); have hy : 0 < y := (by dsimp [y]; nlinarith)
  have h1 : Real.log ((1 + x) / y) ≤ (1 + x) / y - 1 := Real.log_le_sub_one_of_pos (div_pos hx1 hy)
  have h2 : Real.log (1 / y) ≤ 1 / y - 1 := Real.log_le_sub_one_of_pos (div_pos one_pos hy)
  rw [Real.log_div hx1.ne' hy.ne'] at h1; rw [Real.log_div one_ne_zero hy.ne', Real.log_one, zero_sub] at h2
  have hcomb : θ * (Real.log (1 + x) - Real.log y) + (1 - θ) * (-Real.log y) ≤ θ * ((1 + x) / y - 1) + (1 - θ) * (1 / y - 1) :=
    add_le_add (mul_le_mul_of_nonneg_left h1 hθ0) (mul_le_mul_of_nonneg_left h2 (sub_nonneg.mpr hθ1))
  have hrhs : θ * ((1 + x) / y - 1) + (1 - θ) * (1 / y - 1) = 0 := by field_simp [hy.ne']; dsimp [y]; ring
  exact (Real.rpow_def_of_pos hx1 θ).trans_le ((Real.exp_le_exp.mpr (by linarith)).trans_eq (Real.exp_log hy))

private lemma prod_rpow_eq {ι : Type*} (S : Finset ι) (f : ι → ℝ) (hf : ∀ i ∈ S, 0 ≤ f i) (θ : ℝ) : (∏ i ∈ S, f i) ^ θ = ∏ i ∈ S, f i ^ θ := by
  induction S using Finset.cons_induction with | empty => simp | cons a s _ ih =>
    rw [Finset.prod_cons, Finset.prod_cons, Real.mul_rpow (hf a (Finset.mem_cons_self a s)) (Finset.prod_nonneg fun i hi => hf i (Finset.mem_cons_of_mem hi)), ih (fun i hi => hf i (Finset.mem_cons_of_mem hi))]

/-- **Theorem 2.1(1) (`L = 2` Algebraic Separation Lower Bound)**:
For every discrete step sequence `Δ` and `u0 > 0`, `u₁ T₀ ≥ Γ^θ * u0^(1 - θ)`. -/
theorem discrete_stage_sharpening_L2_lower (Δ u₀ u₁ : ℕ → ℝ) {u0 Γ θ : ℝ} (T₀ : ℕ)
    (hu0 : 0 < u0) (hΓ : 0 ≤ Γ) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hΔ : ∀ t < T₀, 0 ≤ Δ t)
    (h0_init : u₀ 0 = u0) (h1_init : u₁ 0 = u0) (h0_step : ∀ t < T₀, u₀ (t + 1) ≤ u₀ t + Δ t * u₀ t)
    (h1_step : ∀ t < T₀, u₁ t + θ * Δ t * u₁ t ≤ u₁ (t + 1)) (hhit : Γ ≤ u₀ T₀) :
    Γ ^ θ * u0 ^ (1 - θ) ≤ u₁ T₀ ∧ Γ ^ (2 * θ) * u0 ^ (2 * (1 - θ)) ≤ u₁ T₀ ^ 2 := by
  have hprod0 : ∀ k ≤ T₀, u₀ k ≤ u0 * ∏ t ∈ Finset.range k, (1 + Δ t) := fun k hk => by
    induction k with | zero => simp [h0_init] | succ k ih =>
      rw [Finset.prod_range_succ]; have hk_lt : k < T₀ := hk
      calc u₀ (k + 1) ≤ u₀ k + Δ k * u₀ k := h0_step k hk_lt
        _ = u₀ k * (1 + Δ k) := by ring
        _ ≤ (u0 * ∏ t ∈ Finset.range k, (1 + Δ t)) * (1 + Δ k) := mul_le_mul_of_nonneg_right (ih hk_lt.le) (by linarith [hΔ k hk_lt])
        _ = u0 * ((∏ t ∈ Finset.range k, (1 + Δ t)) * (1 + Δ k)) := by ring
  have hprod1 : ∀ k ≤ T₀, u0 * ∏ t ∈ Finset.range k, (1 + θ * Δ t) ≤ u₁ k := fun k hk => by
    induction k with | zero => simp [h1_init] | succ k ih =>
      rw [Finset.prod_range_succ]; have hk_lt : k < T₀ := hk; have hΔk : 0 ≤ 1 + θ * Δ k := by have := hΔ k hk_lt; positivity
      calc u0 * ((∏ t ∈ Finset.range k, (1 + θ * Δ t)) * (1 + θ * Δ k))
          = (u0 * ∏ t ∈ Finset.range k, (1 + θ * Δ t)) * (1 + θ * Δ k) := by ring
        _ ≤ u₁ k * (1 + θ * Δ k) := mul_le_mul_of_nonneg_right (ih hk_lt.le) hΔk
        _ = u₁ k + θ * Δ k * u₁ k := by ring
        _ ≤ u₁ (k + 1) := h1_step k hk_lt
  have hprod_nn : ∀ t ∈ Finset.range T₀, 0 ≤ 1 + Δ t := fun t ht => by linarith [hΔ t (Finset.mem_range.mp ht)]
  have hΓ_rpow : Γ ^ θ ≤ u0 ^ θ * ∏ t ∈ Finset.range T₀, (1 + Δ t) ^ θ := by
    have h : Γ ^ θ ≤ (u0 * ∏ t ∈ Finset.range T₀, (1 + Δ t)) ^ θ := Real.rpow_le_rpow hΓ (hhit.trans (hprod0 T₀ le_rfl)) hθ0
    rwa [Real.mul_rpow hu0.le (Finset.prod_nonneg hprod_nn), prod_rpow_eq _ _ hprod_nn θ] at h
  have hprod_rpow : ∏ t ∈ Finset.range T₀, (1 + Δ t) ^ θ ≤ ∏ t ∈ Finset.range T₀, (1 + θ * Δ t) :=
    prod_le_prod_of_nonneg (Finset.range T₀) (fun t ht => Real.rpow_nonneg (hprod_nn t ht) θ) (fun t ht => rpow_one_add_mul_le (hΔ t (Finset.mem_range.mp ht)) hθ0 hθ1)
  have hmain : Γ ^ θ * u0 ^ (1 - θ) ≤ u₁ T₀ :=
    (mul_le_mul_of_nonneg_right (hΓ_rpow.trans (mul_le_mul_of_nonneg_left hprod_rpow (Real.rpow_nonneg hu0.le θ))) (Real.rpow_nonneg hu0.le (1 - θ))).trans
      ((le_of_eq (by rw [mul_assoc, mul_comm (u0 ^ θ), mul_assoc, ← Real.rpow_add hu0, show (1 - θ) + θ = (1 : ℝ) by ring, Real.rpow_one, mul_comm _ u0])).trans (hprod1 T₀ le_rfl))
  have hmain_sq : (Γ ^ θ * u0 ^ (1 - θ)) ^ 2 ≤ u₁ T₀ ^ 2 := pow_le_pow_left₀ (mul_nonneg (Real.rpow_nonneg hΓ θ) (Real.rpow_nonneg hu0.le (1 - θ))) hmain 2
  rw [mul_pow, ← Real.rpow_natCast (Γ ^ θ) 2, ← Real.rpow_mul hΓ, ← Real.rpow_natCast (u0 ^ (1 - θ)) 2, ← Real.rpow_mul hu0.le] at hmain_sq
  simp only [Nat.cast_ofNat] at hmain_sq; rw [mul_comm θ 2, mul_comm (1 - θ) 2] at hmain_sq
  exact ⟨hmain, hmain_sq⟩

private def modeMajorant (θ : ℝ) (p : ℕ) (Δ : ℕ → ℝ) (u0 : ℝ) : ℕ → ℝ
  | 0 => u0 | t + 1 => modeMajorant θ p Δ u0 t * (1 + θ * Δ t * modeMajorant θ p Δ u0 t ^ p)

private lemma sum_range_sub_eq (f : ℕ → ℝ) (a : ℕ) : ∀ d, ∑ k ∈ Finset.range d, (f (a + k) - f (a + k + 1)) = f a - f (a + d)
  | 0 => by simp | d + 1 => by rw [Finset.sum_range_succ, sum_range_sub_eq f a d]; simp only [Nat.add_assoc]; ring

private lemma mode_ge_init {p : ℕ} {Δ u₀ : ℕ → ℝ} {u0 : ℝ} {T₀ : ℕ} (hu0 : 0 < u0) (hΔ : ∀ t < T₀, 0 ≤ Δ t)
    (h0_init : u₀ 0 = u0) (h0_step : ∀ t < T₀, u₀ (t + 1) = u₀ t + Δ t * u₀ t ^ (p + 1)) : ∀ t ≤ T₀, u0 ≤ u₀ t := fun t ht => by
  induction t with | zero => simp [h0_init] | succ t ih => have hlt : t < T₀ := ht; linarith [ih hlt.le, h0_step t hlt, mul_nonneg (hΔ t hlt) (pow_nonneg (hu0.le.trans (ih hlt.le)) (p + 1))]

private lemma modeMajorant_bounds {θ : ℝ} {p : ℕ} {Δ u₁ : ℕ → ℝ} {u0 : ℝ} {T₀ : ℕ} (hu0 : 0 < u0) (hθ : 0 ≤ θ) (hΔ : ∀ t < T₀, 0 ≤ Δ t)
    (h1_init : u₁ 0 = u0) (h1_step : ∀ t < T₀, 0 ≤ u₁ (t + 1) ∧ u₁ (t + 1) ≤ u₁ t + θ * Δ t * u₁ t ^ (p + 1)) :
    ∀ t ≤ T₀, u0 ≤ modeMajorant θ p Δ u0 t ∧ 0 ≤ u₁ t ∧ u₁ t ≤ modeMajorant θ p Δ u0 t := fun t ht => by
  induction t with | zero => simp [modeMajorant, h1_init, hu0.le] | succ t ih =>
    have hlt : t < T₀ := ht; obtain ⟨hm_ge, hu1_nn, hu1_le⟩ := ih hlt.le; set v := modeMajorant θ p Δ u0 t; have hv_nn : 0 ≤ v := hu0.le.trans hm_ge
    refine ⟨by dsimp [modeMajorant]; linarith [mul_nonneg hv_nn (mul_nonneg (mul_nonneg hθ (hΔ t hlt)) (pow_nonneg hv_nn p))], (h1_step t hlt).1, ?_⟩
    dsimp [modeMajorant]; rw [show v * (1 + θ * Δ t * v ^ p) = v + θ * Δ t * v ^ (p + 1) by rw [pow_succ]; ring]
    linarith [(h1_step t hlt).2, mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hu1_nn hu1_le (p + 1)) (mul_nonneg hθ (hΔ t hlt))]

private lemma mode_recip_segment {p : ℕ} (hp : 1 ≤ p) {θ u0 : ℝ} (hθ : 0 ≤ θ) (hu0 : 0 < u0) {Δ u₀ u₁ : ℕ → ℝ} {T₀ : ℕ}
    (hΔ : ∀ t < T₀, 0 ≤ Δ t) (h0_init : u₀ 0 = u0) (h0_step : ∀ t < T₀, u₀ (t + 1) = u₀ t + Δ t * u₀ t ^ (p + 1))
    (h1_init : u₁ 0 = u0) (h1_step : ∀ t < T₀, 0 ≤ u₁ (t + 1) ∧ u₁ (t + 1) ≤ u₁ t + θ * Δ t * u₁ t ^ (p + 1))
    {a d : ℕ} (had : a + d ≤ T₀) {δ_cap : ℝ} (hδ_nn : 0 ≤ δ_cap) (hδ_cap : ∀ k < d, Δ (a + k) * u₀ (a + k) ^ p ≤ δ_cap) :
    ∑ k ∈ Finset.range d, Δ (a + k) ≤ ((1 + (p : ℝ) * δ_cap) / (p : ℝ)) * ((u₀ a ^ p)⁻¹ - (u₀ (a + d) ^ p)⁻¹) ∧
    ((modeMajorant θ p Δ u0 a ^ p)⁻¹ - (modeMajorant θ p Δ u0 (a + d) ^ p)⁻¹) ≤ (p : ℝ) * θ * ∑ k ∈ Finset.range d, Δ (a + k) := by
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr (by omega)
  have hlower_pt : ∀ k < d, ((p : ℝ) / (1 + (p : ℝ) * δ_cap)) * Δ (a + k) ≤ (u₀ (a + k) ^ p)⁻¹ - (u₀ (a + k + 1) ^ p)⁻¹ := fun k hk => by
    have hlt : a + k < T₀ := (by omega); have hup_pos : 0 < u₀ (a + k) ^ p := pow_pos (lt_of_lt_of_le hu0 (mode_ge_init hu0 hΔ h0_init h0_step (a + k) hlt.le)) p
    set x : ℝ := Δ (a + k) * u₀ (a + k) ^ p; have hx_nn : 0 ≤ x := mul_nonneg (hΔ (a + k) hlt) hup_pos.le
    have hinv : ((1 + x) ^ p)⁻¹ ≤ (1 + (p : ℝ) * x)⁻¹ := inv_anti₀ (by positivity) (one_add_mul_le_pow (by linarith : (-2 : ℝ) ≤ x) p)
    have h1 : (p : ℝ) * x / (1 + (p : ℝ) * δ_cap) ≤ (p : ℝ) * x / (1 + (p : ℝ) * x) := div_le_div_of_nonneg_left (mul_nonneg hp_pos.le hx_nn) (by positivity) (by linarith [mul_le_mul_of_nonneg_left (hδ_cap k hk) hp_pos.le])
    have h2 : (p : ℝ) * x / (1 + (p : ℝ) * x) = 1 - (1 + (p : ℝ) * x)⁻¹ := by field_simp [(by positivity : 1 + (p : ℝ) * x ≠ 0)]; ring
    have hmul : (u₀ (a + k) ^ p)⁻¹ * ((p : ℝ) * x / (1 + (p : ℝ) * δ_cap)) ≤ (u₀ (a + k) ^ p)⁻¹ * (1 - ((1 + x) ^ p)⁻¹) := mul_le_mul_of_nonneg_left (by linarith) (inv_pos.mpr hup_pos).le
    rw [show u₀ (a + k + 1) = u₀ (a + k) * (1 + x) by rw [h0_step (a + k) hlt, pow_succ]; dsimp [x]; ring, mul_pow, mul_inv]
    have hlhs : (u₀ (a + k) ^ p)⁻¹ * ((p : ℝ) * x / (1 + (p : ℝ) * δ_cap)) = ((p : ℝ) / (1 + (p : ℝ) * δ_cap)) * Δ (a + k) := by dsimp [x]; field_simp [hup_pos.ne']
    have hrhs : (u₀ (a + k) ^ p)⁻¹ * (1 - ((1 + x) ^ p)⁻¹) = (u₀ (a + k) ^ p)⁻¹ - (u₀ (a + k) ^ p * (1 + x) ^ p)⁻¹ := by rw [mul_sub, mul_one, mul_inv]
    linarith
  have hupper_pt : ∀ k < d, (modeMajorant θ p Δ u0 (a + k) ^ p)⁻¹ - (modeMajorant θ p Δ u0 (a + k + 1) ^ p)⁻¹ ≤ (p : ℝ) * θ * Δ (a + k) := fun k hk => by
    have hlt : a + k < T₀ := (by omega); set v := modeMajorant θ p Δ u0 (a + k); have hvp_pos : 0 < v ^ p := pow_pos (lt_of_lt_of_le hu0 (modeMajorant_bounds hu0 hθ hΔ h1_init h1_step (a + k) hlt.le).1) p
    set y : ℝ := θ * Δ (a + k) * v ^ p
    have hmul : (v ^ p)⁻¹ * (1 - (p : ℝ) * y) ≤ (v ^ p)⁻¹ * ((1 + y) ^ p)⁻¹ := mul_le_mul_of_nonneg_left (one_sub_mul_le_one_add_pow_inv hp (mul_nonneg (mul_nonneg hθ (hΔ (a + k) hlt)) hvp_pos.le)) (inv_pos.mpr hvp_pos).le
    change _ - ((v * (1 + y)) ^ p)⁻¹ ≤ _; rw [mul_pow, mul_inv]
    have hlhs : (v ^ p)⁻¹ * (1 - (p : ℝ) * y) = (v ^ p)⁻¹ - (p : ℝ) * θ * Δ (a + k) := by dsimp [y]; field_simp [hvp_pos.ne']
    linarith
  have hmul := mul_le_mul_of_nonneg_left ((Finset.mul_sum _ _ _).trans_le ((Finset.sum_le_sum fun k hk => hlower_pt k (Finset.mem_range.mp hk)).trans_eq (sum_range_sub_eq (fun t => (u₀ t ^ p)⁻¹) a d))) (div_nonneg (by positivity : 0 ≤ 1 + (p : ℝ) * δ_cap) hp_pos.le)
  rw [← mul_assoc, show (1 + (p : ℝ) * δ_cap) / (p : ℝ) * ((p : ℝ) / (1 + (p : ℝ) * δ_cap)) = 1 by field_simp [hp_pos.ne', (by positivity : 1 + (p : ℝ) * δ_cap ≠ 0)], one_mul] at hmul
  exact ⟨hmul, (sum_range_sub_eq (fun t => (modeMajorant θ p Δ u0 t ^ p)⁻¹) a d).symm.trans_le ((Finset.sum_le_sum fun k hk => hupper_pt k (Finset.mem_range.mp hk)).trans_eq (Finset.mul_sum _ _ _).symm)⟩

private lemma lockdown_finish {L p : ℕ} (hp : 1 ≤ p) (hpL : p = L - 2) {u0 θ C_num : ℝ} (hu0 : 0 < u0) (hθ1 : θ < 1) (hC : 0 < C_num)
    {u₁_T v₁_T : ℝ} (hu1_nn : 0 ≤ u₁_T) (hu1_le : u₁_T ≤ v₁_T) (_hv1_pos : 0 < v₁_T) (hinv : ((1 - θ) / C_num) * (u0 ^ p)⁻¹ ≤ (v₁_T ^ p)⁻¹) :
    u₁_T ^ (L - 2) * (1 - θ) ≤ C_num * u0 ^ (L - 2) ∧ u₁_T ≤ (C_num / (1 - θ)) ^ (((L - 2 : ℕ) : ℝ)⁻¹) * u0 ∧ u₁_T ^ L ≤ (C_num / (1 - θ)) ^ ((L : ℝ) / ((L - 2 : ℕ) : ℝ)) * u0 ^ L := by
  rw [← hpL]; have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr (by omega); have h1θ_pos : 0 < 1 - θ := sub_pos.mpr hθ1
  have hv₁_pow : v₁_T ^ p ≤ (C_num / (1 - θ)) * u0 ^ p := by have hanti := inv_anti₀ (mul_pos (div_pos h1θ_pos hC) (inv_pos.mpr (pow_pos hu0 p))) hinv; rwa [inv_inv, mul_inv, inv_div, inv_inv] at hanti
  have hu1_pow : u₁_T ^ p ≤ (C_num / (1 - θ)) * u0 ^ p := (pow_le_pow_left₀ hu1_nn hu1_le p).trans hv₁_pow
  have hu1_mul : u₁_T ^ p * (1 - θ) ≤ C_num * u0 ^ p := by have h := mul_le_mul_of_nonneg_right hu1_pow h1θ_pos.le; rwa [mul_comm (C_num / (1 - θ)) _, mul_assoc, div_mul_cancel₀ _ h1θ_pos.ne', mul_comm (u0 ^ p) C_num] at h
  have hr1 : u₁_T ≤ (C_num / (1 - θ)) ^ ((p : ℝ)⁻¹) * u0 := by
    have h := Real.rpow_le_rpow (pow_nonneg hu1_nn p) hu1_pow (inv_nonneg.mpr hp_pos.le)
    rwa [← Real.rpow_natCast u₁_T p, ← Real.rpow_mul hu1_nn, mul_inv_cancel₀ hp_pos.ne', Real.rpow_one, Real.mul_rpow (div_pos hC h1θ_pos).le (pow_nonneg hu0.le p), ← Real.rpow_natCast u0 p, ← Real.rpow_mul hu0.le, mul_inv_cancel₀ hp_pos.ne', Real.rpow_one] at h
  exact ⟨hu1_mul, hr1, (pow_le_pow_left₀ hu1_nn hr1 L).trans_eq (by rw [mul_pow, ← Real.rpow_natCast ((C_num / (1 - θ)) ^ ((p : ℝ)⁻¹)) L, ← Real.rpow_mul (div_pos hC h1θ_pos).le, inv_mul_eq_div])⟩

private lemma segment_theta_inv_lower {p : ℕ} (hp : 1 ≤ p) {θ u0 Δ_max U : ℝ} (hθ0 : 0 ≤ θ) (hθ1 : θ < 1) (hu0 : 0 < u0) (hΔ_max : 0 ≤ Δ_max) (hU : 0 ≤ U)
    {Δ u₀ u₁ : ℕ → ℝ} {T₀ d : ℕ} (hd : d ≤ T₀) (hΔ : ∀ t < T₀, 0 ≤ Δ t ∧ Δ t ≤ Δ_max) (hsub : ∀ t < d, u₀ t ≤ U)
    (h0_init : u₀ 0 = u0) (h0_step : ∀ t < T₀, u₀ (t + 1) = u₀ t + Δ t * u₀ t ^ (p + 1)) (h1_init : u₁ 0 = u0)
    (h1_step : ∀ t < T₀, 0 ≤ u₁ (t + 1) ∧ u₁ (t + 1) ≤ u₁ t + θ * Δ t * u₁ t ^ (p + 1)) (hmild : Δ_max * U ^ p ≤ (1 - θ) / (2 * (p : ℝ) * θ)) :
    ((1 - θ) / 2) * (u0 ^ p)⁻¹ ≤ (modeMajorant θ p Δ u0 d ^ p)⁻¹ := by
  have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr (by omega); have hΔ_nn : ∀ t < T₀, 0 ≤ Δ t := fun t ht => (hΔ t ht).1
  have hcap : ∀ k < d, Δ (0 + k) * u₀ (0 + k) ^ p ≤ Δ_max * U ^ p := fun k hk => by
    have hu_nn : 0 ≤ u₀ k := hu0.le.trans (mode_ge_init hu0 hΔ_nn h0_init h0_step k (hk.le.trans hd))
    rw [Nat.zero_add]; exact mul_le_mul (hΔ k (lt_of_lt_of_le hk hd)).2 (pow_le_pow_left₀ hu_nn (hsub k hk) p) (pow_nonneg hu_nn p) hΔ_max
  obtain ⟨hseg0, hseg1⟩ := mode_recip_segment hp hθ0 hu0 hΔ_nn h0_init h0_step h1_init h1_step (a := 0) (d := d) (by omega) (mul_nonneg hΔ_max (pow_nonneg hU p)) hcap
  simp only [Nat.zero_add] at hseg0 hseg1; rw [h0_init] at hseg0
  have hsum_le : ∑ k ∈ Finset.range d, Δ k ≤ ((1 + (p : ℝ) * (Δ_max * U ^ p)) / (p : ℝ)) * (u0 ^ p)⁻¹ :=
    hseg0.trans (mul_le_mul_of_nonneg_left (by linarith [inv_pos.mpr (pow_pos (lt_of_lt_of_le hu0 (mode_ge_init hu0 hΔ_nn h0_init h0_step d hd)) p)]) (div_nonneg (by positivity) hp_pos.le))
  have hθ_bnd : θ * (1 + (p : ℝ) * (Δ_max * U ^ p)) ≤ (1 + θ) / 2 := by
    rcases eq_or_lt_of_le hθ0 with rfl | hθ_pos; linarith
    have heq : 2 * (p : ℝ) * θ * ((1 - θ) / (2 * (p : ℝ) * θ)) = 1 - θ := by field_simp [hp_pos.ne', hθ_pos.ne']
    linarith [mul_le_mul_of_nonneg_left hmild (mul_pos (by norm_num : (0 : ℝ) < 2) (mul_pos hp_pos hθ_pos)).le]
  have hpθ_le : (p : ℝ) * θ * ∑ k ∈ Finset.range d, Δ k ≤ ((1 + θ) / 2) * (u0 ^ p)⁻¹ :=
    (mul_le_mul_of_nonneg_left hsum_le (mul_nonneg hp_pos.le hθ0)).trans ((le_of_eq (by field_simp [hp_pos.ne'])).trans (mul_le_mul_of_nonneg_right hθ_bnd (inv_nonneg.mpr (pow_nonneg hu0.le p))))
  change (modeMajorant θ p Δ u0 0 ^ p)⁻¹ - (modeMajorant θ p Δ u0 d ^ p)⁻¹ ≤ _ at hseg1; rw [show modeMajorant θ p Δ u0 0 = u0 from rfl] at hseg1; linarith

/-- **Theorem 2.1(2a) (`L ≥ 3` Mild-Step Winner-Take-All Lockdown)**:
Under `Δ_max * Γ^(L-2) ≤ (1 - θ) / (2 * (L - 2) * θ)`, `u₁ T₀ ≤ (2 / (1 - θ))^(1/(L - 2)) * u0`. -/
theorem discrete_stage_sharpening_Lge3_mild_step {L : ℕ} (hL : 3 ≤ L) (Δ u₀ u₁ : ℕ → ℝ)
    {u0 Γ Δ_max θ : ℝ} (T₀ : ℕ) (hu0 : 0 < u0) (hΓ : 0 ≤ Γ) (hΔ_max : 0 ≤ Δ_max) (hθ0 : 0 ≤ θ) (hθ1 : θ < 1)
    (hΔ : ∀ t < T₀, 0 ≤ Δ t ∧ Δ t ≤ Δ_max) (hsub : ∀ t < T₀, u₀ t ≤ Γ) (h0_init : u₀ 0 = u0)
    (h0_step : ∀ t < T₀, u₀ (t + 1) = u₀ t + Δ t * u₀ t ^ (L - 1)) (h1_init : u₁ 0 = u0)
    (h1_step : ∀ t < T₀, 0 ≤ u₁ (t + 1) ∧ u₁ (t + 1) ≤ u₁ t + θ * Δ t * u₁ t ^ (L - 1)) (hmild : Δ_max * Γ ^ (L - 2) ≤ (1 - θ) / (2 * ((L - 2 : ℕ) : ℝ) * θ)) :
    u₁ T₀ ^ (L - 2) * (1 - θ) ≤ 2 * u0 ^ (L - 2) ∧ u₁ T₀ ≤ (2 / (1 - θ)) ^ (((L - 2 : ℕ) : ℝ)⁻¹) * u0 ∧ u₁ T₀ ^ L ≤ (2 / (1 - θ)) ^ ((L : ℝ) / ((L - 2 : ℕ) : ℝ)) * u0 ^ L := by
  set p : ℕ := L - 2; have hp : 1 ≤ p := (by omega); have hL1 : L - 1 = p + 1 := (by omega); rw [hL1] at h0_step h1_step
  have hb := modeMajorant_bounds hu0 hθ0 (fun t ht => (hΔ t ht).1) h1_init h1_step T₀ le_rfl
  exact lockdown_finish hp rfl hu0 hθ1 (by norm_num) hb.2.1 hb.2.2 (lt_of_lt_of_le hu0 hb.1) (segment_theta_inv_lower hp hθ0 hθ1 hu0 hΔ_max hΓ le_rfl hΔ hsub h0_init h0_step h1_init h1_step hmild)

/-- **Theorem 2.1(2b) (`L ≥ 3` Arbitrary-Finite-Step Two-Phase Lockdown)**:
Even without `Δ_max * Γ^(L-2) ≤ (1 - θ)/(2(L-2)θ)`, for `u0 ≤ u_crit` we have `u₁ T₀ ≤ (4/(1-θ))^(1/(L-2)) * u0`. -/
theorem discrete_stage_sharpening_Lge3_two_phase {L : ℕ} (hL : 3 ≤ L) (Δ u₀ u₁ : ℕ → ℝ)
    {u0 Γ Δ_max θ : ℝ} (T₀ : ℕ) (hu0 : 0 < u0) (hΔ_max : 0 < Δ_max) (hθ0 : 0 < θ) (hθ1 : θ < 1)
    (hΔ : ∀ t < T₀, 0 ≤ Δ t ∧ Δ t ≤ Δ_max) (hsub : ∀ t < T₀, u₀ t ≤ Γ) (hhit : Γ ≤ u₀ T₀)
    (h0_init : u₀ 0 = u0) (h0_step : ∀ t < T₀, u₀ (t + 1) = u₀ t + Δ t * u₀ t ^ (L - 1)) (h1_init : u₁ 0 = u0)
    (h1_step : ∀ t < T₀, 0 ≤ u₁ (t + 1) ∧ u₁ (t + 1) ≤ u₁ t + θ * Δ t * u₁ t ^ (L - 1))
    (hu0_star : u0 ≤ min Γ (((1 - θ) / (2 * ((L - 2 : ℕ) : ℝ) * θ * Δ_max)) ^ (((L - 2 : ℕ) : ℝ)⁻¹)))
    (hu0_crit : ((L - 2 : ℕ) : ℝ) * θ * (((1 + ((L - 2 : ℕ) : ℝ) * Δ_max * Γ ^ (L - 2)) / ((L - 2 : ℕ) : ℝ)) *
        (((min Γ (((1 - θ) / (2 * ((L - 2 : ℕ) : ℝ) * θ * Δ_max)) ^ (((L - 2 : ℕ) : ℝ)⁻¹))) ^ (L - 2))⁻¹ - (Γ ^ (L - 2))⁻¹)) * u0 ^ (L - 2) ≤ (1 - θ) / 4) :
    u₁ T₀ ^ (L - 2) * (1 - θ) ≤ 4 * u0 ^ (L - 2) ∧ u₁ T₀ ≤ (4 / (1 - θ)) ^ (((L - 2 : ℕ) : ℝ)⁻¹) * u0 ∧ u₁ T₀ ^ L ≤ (4 / (1 - θ)) ^ ((L : ℝ) / ((L - 2 : ℕ) : ℝ)) * u0 ^ L := by
  set p : ℕ := L - 2; have hp : 1 ≤ p := (by omega); have hp_pos : (0 : ℝ) < (p : ℝ) := Nat.cast_pos.mpr (by omega); have hL1 : L - 1 = p + 1 := (by omega); rw [hL1] at h0_step h1_step
  set R_cap : ℝ := (1 - θ) / (2 * (p : ℝ) * θ * Δ_max); set u_star : ℝ := min Γ (R_cap ^ ((p : ℝ)⁻¹))
  have hR_nn : 0 ≤ R_cap := div_nonneg (sub_pos.mpr hθ1).le (by positivity); have hu_star_pos : 0 < u_star := lt_of_lt_of_le hu0 hu0_star; have hΓ_pos : 0 < Γ := lt_of_lt_of_le hu_star_pos (min_le_left _ _)
  have hΔ_nn : ∀ t < T₀, 0 ≤ Δ t := fun t ht => (hΔ t ht).1
  have hinv : ((1 - θ) / 4) * (u0 ^ p)⁻¹ ≤ (modeMajorant θ p Δ u0 T₀ ^ p)⁻¹ := by
    rcases le_or_gt Γ (R_cap ^ ((p : ℝ)⁻¹)) with hΓ_mild | hu_star_lt
    · have hmild : Δ_max * Γ ^ p ≤ (1 - θ) / (2 * (p : ℝ) * θ) := by
        have h := pow_le_pow_left₀ hΓ_pos.le hΓ_mild p; rw [← Real.rpow_natCast (R_cap ^ ((p : ℝ)⁻¹)) p, ← Real.rpow_mul hR_nn, inv_mul_cancel₀ hp_pos.ne', Real.rpow_one] at h
        exact (mul_le_mul_of_nonneg_left h hΔ_max.le).trans_eq (by dsimp [R_cap]; field_simp [hΔ_max.ne', hp_pos.ne', hθ0.ne'])
      have hhalf := segment_theta_inv_lower hp hθ0.le hθ1 hu0 hΔ_max.le hΓ_pos.le le_rfl hΔ hsub h0_init h0_step h1_init h1_step hmild
      have hnn : 0 ≤ (1 - θ) * (u0 ^ p)⁻¹ := mul_nonneg (sub_pos.mpr hθ1).le (inv_pos.mpr (pow_pos hu0 p)).le; linarith
    · have hu_star_eq : u_star = R_cap ^ ((p : ℝ)⁻¹) := min_eq_right hu_star_lt.le; have hu_star_pow : u_star ^ p = R_cap := by rw [hu_star_eq, ← Real.rpow_natCast, ← Real.rpow_mul hR_nn, inv_mul_cancel₀ hp_pos.ne', Real.rpow_one]
      have hpθΔ_ustar : (p : ℝ) * θ * Δ_max = ((1 - θ) / 2) * (u_star ^ p)⁻¹ := by rw [hu_star_pow]; dsimp [R_cap]; field_simp [(sub_pos.mpr hθ1).ne', hp_pos.ne', hθ0.ne', hΔ_max.ne']
      have hθ_ustar : θ * (1 + (p : ℝ) * (Δ_max * u_star ^ p)) = (1 + θ) / 2 := by rw [hu_star_pow]; dsimp [R_cap]; field_simp [hp_pos.ne', hθ0.ne', hΔ_max.ne']; ring
      rcases Nat.eq_zero_or_pos T₀ with rfl | hT₀_pos
      · change ((1 - θ) / 4) * (u0 ^ p)⁻¹ ≤ (u0 ^ p)⁻¹; exact mul_le_of_le_one_left (inv_pos.mpr (pow_pos hu0 p)).le (by linarith)
      · have hseg_bnd : ∀ a d U, a + d ≤ T₀ → 0 ≤ U → (∀ k < d, u₀ (a + k) ≤ U) → ∑ k ∈ Finset.range d, Δ (a + k) ≤ ((1 + (p : ℝ) * (Δ_max * U ^ p)) / (p : ℝ)) * ((u₀ a ^ p)⁻¹ - (u₀ (a + d) ^ p)⁻¹) := fun a d U had hU hs =>
          (mode_recip_segment hp hθ0.le hu0 hΔ_nn h0_init h0_step h1_init h1_step had (mul_nonneg hΔ_max.le (pow_nonneg hU p)) fun k hk => by
            have hu_nn : 0 ≤ u₀ (a + k) := hu0.le.trans (mode_ge_init hu0 hΔ_nn h0_init h0_step (a + k) (by omega))
            exact mul_le_mul (hΔ (a + k) (by omega)).2 (pow_le_pow_left₀ hu_nn (hs k hk) p) (pow_nonneg hu_nn p) hΔ_max.le).1
        have hseg_u : ∀ d ≤ T₀, (∀ t < d, u₀ t ≤ u_star) → (p : ℝ) * θ * ∑ k ∈ Finset.range d, Δ k ≤ ((1 + θ) / 2) * ((u0 ^ p)⁻¹ - (u₀ d ^ p)⁻¹) := fun d hd hs => by
          have h := hseg_bnd 0 d u_star (by omega) hu_star_pos.le fun k hk => by simpa using hs k hk
          simp only [Nat.zero_add, h0_init] at h
          exact (mul_le_mul_of_nonneg_left h (mul_nonneg hp_pos.le hθ0.le)).trans_eq (by rw [← mul_assoc, show (p : ℝ) * θ * ((1 + (p : ℝ) * (Δ_max * u_star ^ p)) / (p : ℝ)) = θ * (1 + (p : ℝ) * (Δ_max * u_star ^ p)) by field_simp [hp_pos.ne'], hθ_ustar])
        have hlast_step : (p : ℝ) * θ * Δ (T₀ - 1) ≤ ((1 - θ) / 2) * (u_star ^ p)⁻¹ := (mul_le_mul_of_nonneg_left (hΔ (T₀ - 1) (by omega)).2 (by positivity)).trans_eq hpθΔ_ustar
        have hrange_split : ∑ t ∈ Finset.range T₀, Δ t = ∑ t ∈ Finset.range (T₀ - 1), Δ t + Δ (T₀ - 1) := by conv_lhs => rw [← Nat.sub_add_cancel hT₀_pos, Finset.sum_range_succ]
        have hex : ∃ t : ℕ, t ≤ T₀ ∧ u_star ≤ u₀ t := ⟨T₀, le_rfl, (min_le_left _ _).trans hhit⟩; let T_star := Nat.find hex; obtain ⟨hTs_le, hTs_ge⟩ := Nat.find_spec hex
        have hTs_lt : ∀ t < T_star, u₀ t ≤ u_star := fun t ht => (lt_of_not_ge fun hge => Nat.find_min hex ht ⟨ht.le.trans hTs_le, hge⟩).le
        have hTm1_pos : 0 < u₀ (T₀ - 1) := lt_of_lt_of_le hu0 (mode_ge_init hu0 hΔ_nn h0_init h0_step (T₀ - 1) (by omega)); have hθB : 0 ≤ θ * (u_star ^ p)⁻¹ := mul_nonneg hθ0.le (inv_pos.mpr (pow_pos hu_star_pos p)).le
        have hpθ_sum : (p : ℝ) * θ * ∑ t ∈ Finset.range T₀, Δ t ≤ (1 - (1 - θ) / 4) * (u0 ^ p)⁻¹ := by
          rcases eq_or_lt_of_le hTs_le with hTs_eq | hTs_lt_T₀
          · have h1 : (p : ℝ) * θ * ∑ t ∈ Finset.range (T₀ - 1), Δ t ≤ ((1 + θ) / 2) * ((u0 ^ p)⁻¹ - (u_star ^ p)⁻¹) := (hseg_u (T₀ - 1) (Nat.sub_le T₀ 1) fun t ht => hTs_lt t (by omega)).trans (mul_le_mul_of_nonneg_left (sub_le_sub_left (inv_anti₀ (pow_pos hTm1_pos p) (pow_le_pow_left₀ hTm1_pos.le (hTs_lt (T₀ - 1) (by omega)) p)) _) (by positivity))
            have hθA : 0 ≤ ((1 - θ) / 4) * (u0 ^ p)⁻¹ := mul_nonneg (div_nonneg (sub_pos.mpr hθ1).le (by norm_num)) (inv_pos.mpr (pow_pos hu0 p)).le; rw [hrange_split, mul_add]; linarith
          · have hseg1 := hseg_u T_star hTs_le fun t ht => hTs_lt t ht; have hseg2 := hseg_bnd T_star ((T₀ - 1) - T_star) Γ (by omega) hΓ_pos.le fun k hk => hsub (T_star + k) (by omega); rw [Nat.add_sub_of_le (by omega : T_star ≤ T₀ - 1)] at hseg2
            set c₂ : ℝ := (p : ℝ) * θ * ((1 + (p : ℝ) * (Δ_max * Γ ^ p)) / (p : ℝ))
            have hseg2' : (p : ℝ) * θ * ∑ k ∈ Finset.range ((T₀ - 1) - T_star), Δ (T_star + k) ≤ c₂ * ((u₀ T_star ^ p)⁻¹ - (Γ ^ p)⁻¹) := (mul_le_mul_of_nonneg_left (hseg2.trans (mul_le_mul_of_nonneg_left (sub_le_sub_left (inv_anti₀ (pow_pos hTm1_pos p) (pow_le_pow_left₀ hTm1_pos.le (hsub (T₀ - 1) (by omega)) p)) _) (div_nonneg (by positivity) hp_pos.le))) (by positivity)).trans_eq (by dsimp [c₂]; ring)
            have hsum_split : ∑ t ∈ Finset.range (T₀ - 1), Δ t = ∑ t ∈ Finset.range T_star, Δ t + ∑ k ∈ Finset.range ((T₀ - 1) - T_star), Δ (T_star + k) := by conv_lhs => rw [← Nat.add_sub_of_le (by omega : T_star ≤ T₀ - 1), Finset.sum_range_add]
            have hc12 : (1 + θ) / 2 ≤ c₂ := by have hlt1 : (p : ℝ) * (Δ_max * u_star ^ p) < (p : ℝ) * (Δ_max * Γ ^ p) := mul_lt_mul_of_pos_left (mul_lt_mul_of_pos_left (pow_lt_pow_left₀ (by rw [← hu_star_eq] at hu_star_lt; exact hu_star_lt) hu_star_pos.le (by omega)) hΔ_max) hp_pos; rw [show c₂ = θ * (1 + (p : ℝ) * (Δ_max * Γ ^ p)) by dsimp [c₂]; field_simp [hp_pos.ne'], ← hθ_ustar]; exact mul_le_mul_of_nonneg_left (by linarith) hθ0.le
            have hcrit : c₂ * ((u_star ^ p)⁻¹ - (Γ ^ p)⁻¹) ≤ ((1 - θ) / 4) * (u0 ^ p)⁻¹ := by have hdiv := div_le_div_of_nonneg_right hu0_crit (pow_pos hu0 p).le; rw [mul_div_cancel_right₀ _ (pow_pos hu0 p).ne', div_eq_mul_inv ((1 - θ) / 4)] at hdiv; exact le_trans (le_of_eq (by dsimp [c₂]; ring)) hdiv
            have hdrop : 0 ≤ c₂ * (u_star ^ p)⁻¹ - c₂ * (u₀ T_star ^ p)⁻¹ - ((1 + θ) / 2) * (u_star ^ p)⁻¹ + ((1 + θ) / 2) * (u₀ T_star ^ p)⁻¹ := by have h := mul_nonneg (sub_nonneg.mpr hc12) (sub_nonneg.mpr (inv_anti₀ (pow_pos hu_star_pos p) (pow_le_pow_left₀ hu_star_pos.le hTs_ge p))); linarith [show (c₂ - (1 + θ) / 2) * ((u_star ^ p)⁻¹ - (u₀ T_star ^ p)⁻¹) = c₂ * (u_star ^ p)⁻¹ - c₂ * (u₀ T_star ^ p)⁻¹ - ((1 + θ) / 2) * (u_star ^ p)⁻¹ + ((1 + θ) / 2) * (u₀ T_star ^ p)⁻¹ by ring]
            rw [hrange_split, hsum_split, mul_add, mul_add]; linarith
        have hmaj := (mode_recip_segment hp hθ0.le hu0 hΔ_nn h0_init h0_step h1_init h1_step (a := 0) (d := T₀) (Nat.zero_add T₀).le (mul_nonneg hΔ_max.le (pow_nonneg hΓ_pos.le p)) fun k hk => by have hu_nn : 0 ≤ u₀ k := hu0.le.trans (mode_ge_init hu0 hΔ_nn h0_init h0_step k hk.le); rw [Nat.zero_add]; exact mul_le_mul (hΔ k hk).2 (pow_le_pow_left₀ hu_nn (hsub k hk) p) (pow_nonneg hu_nn p) hΔ_max.le).2
        simp only [Nat.zero_add] at hmaj; rw [show modeMajorant θ p Δ u0 0 = u0 from rfl] at hmaj; linarith
  have hb := modeMajorant_bounds hu0 hθ0.le hΔ_nn h1_init h1_step T₀ le_rfl
  exact lockdown_finish hp rfl hu0 hθ1 (by norm_num) hb.2.1 hb.2.2 (lt_of_lt_of_le hu0 hb.1) hinv

/-! ## Section 2: Unbalanced Dinh Collapse & Layerwise-LR Rescue (`Theorem 2.2`) -/

/-- **Theorem 2.2(1) (Exact Multilayer Conservation-Breaking Identity)**:
`(u_l'^2 - u_r'^2) - (u_l^2 - u_r^2) = Δ^2 * F^2 * (u_l^{-2} - u_r^{-2})`. -/
theorem multilayer_mode_conservation_breaking {u_l u_r Δ F : ℝ} (hul : u_l ≠ 0) (hur : u_r ≠ 0) :
    let u_l' := u_l + Δ * F / u_l; let u_r' := u_r + Δ * F / u_r
    (u_l' ^ 2 - u_r' ^ 2) - (u_l ^ 2 - u_r ^ 2) = Δ ^ 2 * F ^ 2 * ((u_l ^ 2)⁻¹ - (u_r ^ 2)⁻¹) := by
  intro u_l' u_r'; dsimp [u_l', u_r']; field_simp [hul, hur]; ring

/-- **Theorem 2.2(2) (Big-Layer Quenching Envelope)**:
For `Δ_max γ₀ / 2 ≤ M_min^2`, `M ≤ u_big t ≤ (1 + ε) * M` with `ε = (α_ov Γ_eff / M_min)^2`. -/
theorem unbalanced_big_layer_clamping (Δ₀ F₀ u_big v₀ : ℕ → ℝ) {M M_min Δ_max γ₀ α_ov Γ_eff : ℝ} (T₀ : ℕ)
    (hM_min : 0 < M_min) (hM_ge : M_min ≤ M) (_hαγ : 0 ≤ α_ov * Γ_eff) (hstep_cap : Δ_max * γ₀ / 2 ≤ M_min ^ 2)
    (hΔ : ∀ t < T₀, 0 ≤ Δ₀ t) (hF_nn : ∀ t < T₀, 0 ≤ F₀ t) (hF_cap : ∀ t < T₀, Δ₀ t * F₀ t ≤ Δ_max * γ₀)
    (hub_init : u_big 0 = M) (hub_step : ∀ t < T₀, u_big (t + 1) = u_big t + Δ₀ t * F₀ t / u_big t)
    (hv0_init : 0 < v₀ 0) (hv0_step : ∀ t < T₀, v₀ (t + 1) = v₀ t + Δ₀ t * F₀ t / v₀ t) (hv0_T0 : v₀ T₀ ≤ α_ov * Γ_eff) :
    let ε : ℝ := (α_ov * Γ_eff / M_min) ^ 2; ∀ t ≤ T₀, M ≤ u_big t ∧ u_big t ≤ (1 + ε) * M := by
  intro ε t ht; have hM_pos : 0 < M := lt_of_lt_of_le hM_min hM_ge
  have hub_ge : ∀ k ≤ T₀, M ≤ u_big k := fun k hk => by induction k with | zero => simp [hub_init] | succ k ih => have hlt : k < T₀ := hk; linarith [ih hlt.le, hub_step k hlt, div_nonneg (mul_nonneg (hΔ k hlt) (hF_nn k hlt)) (hM_pos.le.trans (ih hlt.le))]
  have hv0_pos : ∀ k ≤ T₀, 0 < v₀ k := fun k hk => by induction k with | zero => exact hv0_init | succ k ih => have hlt : k < T₀ := hk; linarith [ih hlt.le, hv0_step k hlt, div_nonneg (mul_nonneg (hΔ k hlt) (hF_nn k hlt)) (ih hlt.le).le]
  have hsq_le : ∀ k ≤ T₀, u_big k ^ 2 - M ^ 2 ≤ 2 * (v₀ k ^ 2 - v₀ 0 ^ 2) := fun k hk => by
    induction k with | zero => simp [hub_init] | succ k ih =>
      have hlt : k < T₀ := hk; have hub_pos : 0 < u_big k := lt_of_lt_of_le hM_pos (hub_ge k hlt.le); have hv_pos := hv0_pos k hlt.le; set q := Δ₀ k * F₀ k
      have hq_nn : 0 ≤ q := mul_nonneg (hΔ k hlt) (hF_nn k hlt); have hq_cap : q ≤ 2 * u_big k ^ 2 := (hF_cap k hlt).trans (by linarith [pow_le_pow_left₀ hM_min.le (hM_ge.trans (hub_ge k hlt.le)) 2])
      have hub_s : u_big (k + 1) ^ 2 - u_big k ^ 2 ≤ 4 * q := by
        rw [hub_step k hlt, show (u_big k + q / u_big k) ^ 2 - u_big k ^ 2 = 2 * q + q * (q / u_big k ^ 2) by field_simp [hub_pos.ne']; ring]
        have hdiv : q / u_big k ^ 2 ≤ 2 := (div_le_iff₀ (sq_pos_of_pos hub_pos)).mpr (by linarith)
        nlinarith [mul_le_mul_of_nonneg_left hdiv hq_nn]
      have hv0_s : 2 * q ≤ v₀ (k + 1) ^ 2 - v₀ k ^ 2 := by rw [hv0_step k hlt, show (v₀ k + q / v₀ k) ^ 2 - v₀ k ^ 2 = 2 * q + (q / v₀ k) ^ 2 by field_simp [hv_pos.ne']; ring]; linarith [sq_nonneg (q / v₀ k)]
      linarith [ih hlt.le]
  have hub_up : ∀ d, t + d ≤ T₀ → u_big t ≤ u_big (t + d) := fun d => by
    induction d with | zero => intro _; exact le_rfl | succ d ih => intro htd; have hlt : t + d < T₀ := (by omega); have hst := hub_step (t + d) hlt; rw [Nat.add_assoc] at hst; linarith [ih (by omega : t + d ≤ T₀), hst, div_nonneg (mul_nonneg (hΔ (t + d) hlt) (hF_nn (t + d) hlt)) (lt_of_lt_of_le hM_pos (hub_ge (t + d) hlt.le)).le]
  have hT0_sq : u_big T₀ ^ 2 ≤ ((1 + ε) * M) ^ 2 := by
    have hv_sq : v₀ T₀ ^ 2 ≤ (α_ov * Γ_eff) ^ 2 := pow_le_pow_left₀ (hv0_pos T₀ le_rfl).le hv0_T0 2
    have hα_le : (α_ov * Γ_eff) ^ 2 ≤ ε * M ^ 2 := by dsimp [ε]; rw [div_pow, div_mul_eq_mul_div, le_div_iff₀ (sq_pos_of_pos hM_min)]; exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hM_min.le hM_ge 2) (sq_nonneg _)
    nlinarith [hsq_le T₀ le_rfl, sq_nonneg (v₀ 0), sq_nonneg (ε * M)]
  have hub_t_le : u_big t ≤ u_big T₀ := by simpa only [Nat.add_sub_of_le ht] using hub_up (T₀ - t) (by omega)
  exact ⟨hub_ge t ht, hub_t_le.trans (le_of_sq_le_sq hT0_sq (by positivity))⟩

/-- **Theorem 2.2(3a) (`L_eff = 1` Unbalanced Collapse)**:
Under uniform `η` with `L - 1` clamped big layers, `F₁ T₀` stays `Ω(θ (γ₀ - F₀(0)))`. -/
theorem unbalanced_collapse_Leff1 {L_big : ℕ} (M : Fin L_big → ℝ) (u₀ u₁ : ℕ → Fin L_big → ℝ)
    (v₀ v₁ Δ₀ : ℕ → ℝ) (T₀ : ℕ) {v0 γ₀ θ ε : ℝ} (hv0 : 0 ≤ v0) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hε : 0 ≤ ε)
    (hM : ∀ ℓ, 0 ≤ M ℓ) (hΔ : ∀ t < T₀, 0 ≤ Δ₀ t) (hbig₀ : ∀ t ≤ T₀, ∀ ℓ, 0 ≤ u₀ t ℓ ∧ u₀ t ℓ ≤ (1 + ε) * M ℓ)
    (hbig₁ : ∀ t ≤ T₀, ∀ ℓ, M ℓ ≤ u₁ t ℓ) (hv0_init : v₀ 0 = v0) (hv0_T0_nn : 0 ≤ v₀ T₀) (hv1_init : v₁ 0 = v0)
    (hv0_step : ∀ t < T₀, v₀ (t + 1) ≤ v₀ t + Δ₀ t * ∏ ℓ : Fin L_big, u₀ t ℓ)
    (hv1_step : ∀ t < T₀, v₁ t + θ * Δ₀ t * ∏ ℓ : Fin L_big, u₁ t ℓ ≤ v₁ (t + 1)) (hhit : γ₀ ≤ (∏ ℓ : Fin L_big, u₀ T₀ ℓ) * v₀ T₀) :
    let M_tot := ∏ ℓ : Fin L_big, M ℓ; let A := (1 + ε) ^ L_big
    M_tot * v0 + (θ / A) * (γ₀ / A - M_tot * v0) ≤ (∏ ℓ : Fin L_big, u₁ T₀ ℓ) * v₁ T₀ ∧ (θ / (1 + ε) ^ (2 * L_big)) * (γ₀ - M_tot * v0) ≤ (∏ ℓ : Fin L_big, u₁ T₀ ℓ) * v₁ T₀ := by
  intro M_tot A; have hM_tot_nn : 0 ≤ M_tot := Finset.prod_nonneg fun ℓ _ => hM ℓ; have hA_ge1 : 1 ≤ A := one_le_pow₀ (by linarith); have hA_pos : 0 < A := by linarith
  have hprod0 : ∀ t ≤ T₀, ∏ ℓ, u₀ t ℓ ≤ A * M_tot := fun t ht => (prod_le_prod_of_nonneg Finset.univ (fun ℓ _ => (hbig₀ t ht ℓ).1) (fun ℓ _ => (hbig₀ t ht ℓ).2)).trans_eq (by simp [A, M_tot, Finset.prod_mul_distrib, Finset.prod_const])
  have hprod1 : ∀ t ≤ T₀, M_tot ≤ ∏ ℓ, u₁ t ℓ := fun t ht => prod_le_prod_of_nonneg Finset.univ (fun ℓ _ => hM ℓ) (fun ℓ _ => hbig₁ t ht ℓ)
  have hv1_ge : ∀ t ≤ T₀, v0 ≤ v₁ t := fun t ht => by induction t with | zero => simp [hv1_init] | succ t ih => have hlt : t < T₀ := ht; linarith [ih hlt.le, hv1_step t hlt, mul_nonneg (mul_nonneg hθ0 (hΔ t hlt)) (hM_tot_nn.trans (hprod1 t hlt.le))]
  have hsum0 : v₀ T₀ - v0 ≤ A * M_tot * ∑ k ∈ Finset.range T₀, Δ₀ k := by
    have htel := (sum_range_sub_eq (fun t => -v₀ t) 0 T₀).symm; simp only [Nat.zero_add, hv0_init] at htel
    have hsum : ∑ k ∈ Finset.range T₀, (-v₀ k - -v₀ (k + 1)) ≤ ∑ k ∈ Finset.range T₀, Δ₀ k * (A * M_tot) := Finset.sum_le_sum fun k hk => by have hlt := Finset.mem_range.mp hk; linarith [hv0_step k hlt, mul_le_mul_of_nonneg_left (hprod0 k hlt.le) (hΔ k hlt)]
    rw [← Finset.sum_mul] at hsum; linarith
  have hsum1 : θ * M_tot * ∑ k ∈ Finset.range T₀, Δ₀ k ≤ v₁ T₀ - v0 := by
    have htel := (sum_range_sub_eq (fun t => -v₁ t) 0 T₀).symm; simp only [Nat.zero_add, hv1_init] at htel
    have hsum : ∑ k ∈ Finset.range T₀, Δ₀ k * (θ * M_tot) ≤ ∑ k ∈ Finset.range T₀, (-v₁ k - -v₁ (k + 1)) := Finset.sum_le_sum fun k hk => by have hlt := Finset.mem_range.mp hk; linarith [hv1_step k hlt, mul_le_mul_of_nonneg_left (hprod1 k hlt.le) (mul_nonneg hθ0 (hΔ k hlt))]
    rw [← Finset.sum_mul] at hsum; linarith
  have hbridge : (θ / A) * (M_tot * v₀ T₀ - M_tot * v0) ≤ M_tot * v₁ T₀ - M_tot * v0 := by
    have h1 : θ * M_tot * ∑ k ∈ Finset.range T₀, Δ₀ k = (θ / A) * (A * M_tot * ∑ k ∈ Finset.range T₀, Δ₀ k) := by field_simp [hA_pos.ne']
    nlinarith [mul_le_mul_of_nonneg_left hsum0 (div_nonneg hθ0 hA_pos.le), hsum1]
  have hF1_ge : M_tot * v₁ T₀ ≤ (∏ ℓ, u₁ T₀ ℓ) * v₁ T₀ := mul_le_mul_of_nonneg_right (hprod1 T₀ le_rfl) (hv0.trans (hv1_ge T₀ le_rfl))
  have hγ_le : γ₀ / A ≤ M_tot * v₀ T₀ := (div_le_iff₀ hA_pos).mpr (hhit.trans ((mul_le_mul_of_nonneg_right (hprod0 T₀ le_rfl) hv0_T0_nn).trans_eq (by ring)))
  have hfirst : M_tot * v0 + (θ / A) * (γ₀ / A - M_tot * v0) ≤ (∏ ℓ, u₁ T₀ ℓ) * v₁ T₀ := by linarith [hbridge, hF1_ge, mul_le_mul_of_nonneg_left (sub_le_sub_right hγ_le (M_tot * v0)) (div_nonneg hθ0 hA_pos.le)]
  have hA2 : (1 + ε) ^ (2 * L_big) = A ^ 2 := by dsimp [A]; rw [mul_comm, pow_mul]
  have hθA_le1 : θ / A ≤ 1 := (div_le_one hA_pos).mpr (hθ1.trans hA_ge1)
  refine ⟨hfirst, ?_⟩
  calc (θ / (1 + ε) ^ (2 * L_big)) * (γ₀ - M_tot * v0) = (θ / A) * (γ₀ / A) - (θ / A ^ 2) * (M_tot * v0) := by rw [hA2]; field_simp [hA_pos.ne']
    _ ≤ (θ / A) * (γ₀ / A) + (1 - θ / A) * (M_tot * v0) := by linarith [mul_nonneg (sub_nonneg.mpr hθA_le1) (mul_nonneg hM_tot_nn hv0), mul_nonneg (div_nonneg hθ0 (sq_pos_of_pos hA_pos).le) (mul_nonneg hM_tot_nn hv0)]
    _ ≤ (∏ ℓ : Fin L_big, u₁ T₀ ℓ) * v₁ T₀ := by linarith [hfirst]

/-- **Theorem 2.2(3b) (`L_eff = 2` Unbalanced Collapse)**:
With `L - 2` big layers, `F₁ T₀ ≥ (γ₀ / (1 + ε)^{L-2})^θ̃ * F₀(0)^{1 - θ̃}` with `θ̃ = θ / (1 + ε)^{L-2}`. -/
theorem unbalanced_collapse_Leff2 {L_big : ℕ} (M : Fin L_big → ℝ) (u₀ u₁ : ℕ → Fin L_big → ℝ)
    (v₀ v₁ Δ₀ : ℕ → ℝ) (T₀ : ℕ) {v0 γ₀ θ ε : ℝ} (hv0 : 0 < v0) (hγ₀ : 0 ≤ γ₀) (hθ0 : 0 ≤ θ) (hθ1 : θ ≤ 1) (hε : 0 ≤ ε)
    (hM : ∀ ℓ, 0 < M ℓ) (hΔ : ∀ t < T₀, 0 ≤ Δ₀ t) (hbig₀ : ∀ t ≤ T₀, ∀ ℓ, 0 ≤ u₀ t ℓ ∧ u₀ t ℓ ≤ (1 + ε) * M ℓ)
    (hbig₁ : ∀ t ≤ T₀, ∀ ℓ, M ℓ ≤ u₁ t ℓ) (hv0_init : v₀ 0 = v0) (hv0_nn : ∀ t ≤ T₀, 0 ≤ v₀ t) (hv1_init : v₁ 0 = v0)
    (hv0_step : ∀ t < T₀, v₀ (t + 1) ≤ v₀ t + Δ₀ t * (∏ ℓ : Fin L_big, u₀ t ℓ) * v₀ t)
    (hv1_step : ∀ t < T₀, v₁ t + θ * Δ₀ t * (∏ ℓ : Fin L_big, u₁ t ℓ) * v₁ t ≤ v₁ (t + 1)) (hhit : γ₀ ≤ (∏ ℓ : Fin L_big, u₀ T₀ ℓ) * v₀ T₀ ^ 2) :
    let M_tot := ∏ ℓ : Fin L_big, M ℓ; let A := (1 + ε) ^ L_big; let θ_tilde := θ / A
    (γ₀ / A) ^ θ_tilde * (M_tot * v0 ^ 2) ^ (1 - θ_tilde) ≤ (∏ ℓ : Fin L_big, u₁ T₀ ℓ) * v₁ T₀ ^ 2 := by
  intro M_tot A θ_tilde; have hM_tot_pos : 0 < M_tot := Finset.prod_pos fun ℓ _ => hM ℓ; have hA_ge1 : 1 ≤ A := one_le_pow₀ (by linarith); have hA_pos : 0 < A := by linarith
  have hθ_tilde0 : 0 ≤ θ_tilde := div_nonneg hθ0 hA_pos.le; have hθ_tilde1 : θ_tilde ≤ 1 := (div_le_one hA_pos).mpr (hθ1.trans hA_ge1)
  have hprod0 : ∀ t ≤ T₀, ∏ ℓ, u₀ t ℓ ≤ A * M_tot := fun t ht => (prod_le_prod_of_nonneg Finset.univ (fun ℓ _ => (hbig₀ t ht ℓ).1) (fun ℓ _ => (hbig₀ t ht ℓ).2)).trans_eq (by simp [A, M_tot, Finset.prod_mul_distrib, Finset.prod_const])
  have hprod1 : ∀ t ≤ T₀, M_tot ≤ ∏ ℓ, u₁ t ℓ := fun t ht => prod_le_prod_of_nonneg Finset.univ (fun ℓ _ => (hM ℓ).le) (fun ℓ _ => hbig₁ t ht ℓ)
  let Δ_eff : ℕ → ℝ := fun t => A * M_tot * Δ₀ t
  have h0_eff : ∀ t < T₀, v₀ (t + 1) ≤ v₀ t + Δ_eff t * v₀ t := fun t ht => (hv0_step t ht).trans (by dsimp [Δ_eff]; linarith [mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hprod0 t ht.le) (hΔ t ht)) (hv0_nn t ht.le)])
  have hv1_nn : ∀ k ≤ T₀, 0 ≤ v₁ k := fun k hk => by
    induction k with | zero => rw [hv1_init]; exact hv0.le | succ k ih => have hlt : k < T₀ := hk; linarith [ih hlt.le, hv1_step k hlt, mul_nonneg (mul_nonneg (mul_nonneg hθ0 (hΔ k hlt)) (hM_tot_pos.le.trans (hprod1 k hlt.le))) (ih hlt.le)]
  have h1_eff : ∀ t < T₀, v₁ t + θ_tilde * Δ_eff t * v₁ t ≤ v₁ (t + 1) := fun t ht => by
    rw [show θ_tilde * Δ_eff t = θ * Δ₀ t * M_tot by dsimp [θ_tilde, Δ_eff]; field_simp [hA_pos.ne']]
    linarith [hv1_step t ht, mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (hprod1 t ht.le) (mul_nonneg hθ0 (hΔ t ht))) (hv1_nn t ht.le)]
  have hL2 := (discrete_stage_sharpening_L2_lower Δ_eff v₀ v₁ T₀ hv0 (hv0_nn T₀ le_rfl) hθ_tilde0 hθ_tilde1 (fun t ht => mul_nonneg (mul_nonneg hA_pos.le hM_tot_pos.le) (hΔ t ht)) hv0_init hv1_init h0_eff h1_eff le_rfl).2
  have hγ_le : γ₀ / A ≤ M_tot * v₀ T₀ ^ 2 := (div_le_iff₀ hA_pos).mpr (hhit.trans ((mul_le_mul_of_nonneg_right (hprod0 T₀ le_rfl) (sq_nonneg _)).trans_eq (by ring)))
  have hM_split : M_tot = M_tot ^ θ_tilde * M_tot ^ (1 - θ_tilde) := by rw [← Real.rpow_add hM_tot_pos, show θ_tilde + (1 - θ_tilde) = 1 by ring, Real.rpow_one]
  calc (γ₀ / A) ^ θ_tilde * (M_tot * v0 ^ 2) ^ (1 - θ_tilde) ≤ (M_tot * v₀ T₀ ^ 2) ^ θ_tilde * (M_tot * v0 ^ 2) ^ (1 - θ_tilde) := mul_le_mul_of_nonneg_right (Real.rpow_le_rpow (div_nonneg hγ₀ hA_pos.le) hγ_le hθ_tilde0) (Real.rpow_nonneg (mul_nonneg hM_tot_pos.le (sq_nonneg v0)) _)
    _ = (M_tot ^ θ_tilde * M_tot ^ (1 - θ_tilde)) * ((v₀ T₀ ^ 2) ^ θ_tilde * (v0 ^ 2) ^ (1 - θ_tilde)) := by rw [Real.mul_rpow hM_tot_pos.le (sq_nonneg _), Real.mul_rpow hM_tot_pos.le (sq_nonneg _)]; ring
    _ = M_tot * (v₀ T₀ ^ (2 * θ_tilde) * v0 ^ (2 * (1 - θ_tilde))) := by rw [← hM_split, ← Real.rpow_natCast (v₀ T₀) 2, ← Real.rpow_mul (hv0_nn T₀ le_rfl), ← Real.rpow_natCast v0 2, ← Real.rpow_mul hv0.le]; simp only [Nat.cast_ofNat]
    _ ≤ (∏ ℓ : Fin L_big, u₁ T₀ ℓ) * v₁ T₀ ^ 2 := (mul_le_mul_of_nonneg_left hL2 hM_tot_pos.le).trans (mul_le_mul_of_nonneg_right (hprod1 T₀ le_rfl) (sq_nonneg _))

/-- **Theorem 2.2(4) (Exact Rescue via Dinh Layerwise LRs)**:
Dinh layerwise step rates `η_rat ℓ = (u_init ℓ / u_base)^2 / C_prod` pull the `L`-layer unbalanced mode back to `c ℓ * u_bal t`. -/
theorem multilayer_layerwise_lr_rescue {L : ℕ} (u_init : Fin L → ℝ) {u_base : ℝ}
    (hu_base : u_base ≠ 0) (hu_init : ∀ ℓ, u_init ℓ ≠ 0) (Δ u_bal : ℕ → ℝ) (hbal_0 : u_bal 0 = u_base) (hbal_step : ∀ t, u_bal (t + 1) = u_bal t + Δ t * u_bal t ^ (L - 1)) :
    let c : Fin L → ℝ := fun ℓ => u_init ℓ / u_base; let C_prod : ℝ := ∏ ℓ : Fin L, c ℓ
    let u_unbal : ℕ → Fin L → ℝ := Nat.rec u_init fun t prev ℓ => prev ℓ + ((c ℓ) ^ 2 / C_prod) * Δ t * ∏ r ∈ Finset.univ.erase ℓ, prev r
    (∀ t ℓ, u_unbal t ℓ = c ℓ * u_bal t) ∧ (∀ t, ∏ ℓ : Fin L, u_unbal t ℓ = C_prod * u_bal t ^ L) := by
  intro c C_prod u_unbal
  have hC_ne : C_prod ≠ 0 := by
    change ∏ ℓ ∈ (Finset.univ : Finset (Fin L)), c ℓ ≠ 0
    induction (Finset.univ : Finset (Fin L)) using Finset.cons_induction with | empty => simp | cons a s _ ih => rw [Finset.prod_cons]; exact mul_ne_zero (div_ne_zero (hu_init a) hu_base) ih
  have hmain : ∀ t ℓ, u_unbal t ℓ = c ℓ * u_bal t := fun t => by
    induction t with | zero => intro ℓ; rw [hbal_0]; dsimp [u_unbal, c]; field_simp [hu_base] | succ t ih =>
      intro ℓ; have hprod_eq : ∏ r ∈ Finset.univ.erase ℓ, u_unbal t r = (∏ r ∈ Finset.univ.erase ℓ, c r) * u_bal t ^ (L - 1) := by
        simp_rw [ih, Finset.prod_mul_distrib, Finset.prod_const, Finset.card_erase_of_mem (Finset.mem_univ ℓ), Finset.card_univ, Fintype.card_fin]
      have hc_erase : c ℓ * ∏ r ∈ Finset.univ.erase ℓ, c r = C_prod := Finset.mul_prod_erase Finset.univ c (Finset.mem_univ ℓ)
      change u_unbal t ℓ + ((c ℓ) ^ 2 / C_prod) * Δ t * ∏ r ∈ Finset.univ.erase ℓ, u_unbal t r = _; rw [ih ℓ, hprod_eq, hbal_step t]
      calc c ℓ * u_bal t + (c ℓ) ^ 2 / C_prod * Δ t * ((∏ r ∈ Finset.univ.erase ℓ, c r) * u_bal t ^ (L - 1))
          = c ℓ * u_bal t + (c ℓ * (c ℓ * ∏ r ∈ Finset.univ.erase ℓ, c r) / C_prod) * (Δ t * u_bal t ^ (L - 1)) := by ring
        _ = c ℓ * (u_bal t + Δ t * u_bal t ^ (L - 1)) := by rw [hc_erase, mul_div_cancel_right₀ _ hC_ne]; ring
  exact ⟨hmain, fun t => by simp_rw [hmain t, Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin]; rfl⟩

/-! ## Section 3: Multilayer Tent AM–GM Floor, Kink-Exact Euler Budget & `tanh` Triangular Cascade (`Theorems 2.3–2.4`) -/

private lemma prod_exp_eq_exp_sum {ι : Type*} (S : Finset ι) (f : ι → ℝ) : ∏ i ∈ S, Real.exp (f i) = Real.exp (∑ i ∈ S, f i) := by
  induction S using Finset.cons_induction with | empty => simp | cons a s _ ih => rw [Finset.prod_cons, Finset.sum_cons, ih, Real.exp_add]

/-- **Multilayer AM–GM Inequality**: `L^L * ∏ x_ℓ ≤ (∑ x_ℓ)^L` and `L * (∏ x_ℓ)^(1/L) ≤ ∑ x_ℓ`. -/
theorem multilayer_am_gm_pow {L : ℕ} (hL : 0 < L) (x : Fin L → ℝ) (hx : ∀ ℓ, 0 ≤ x ℓ) :
    (L : ℝ) ^ L * ∏ ℓ : Fin L, x ℓ ≤ (∑ ℓ : Fin L, x ℓ) ^ L ∧ (L : ℝ) * (∏ ℓ : Fin L, x ℓ) ^ ((L : ℝ)⁻¹) ≤ ∑ ℓ : Fin L, x ℓ := by
  set S := ∑ ℓ : Fin L, x ℓ; have hL_pos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr hL; have hS_nn : 0 ≤ S := Finset.sum_nonneg fun ℓ _ => hx ℓ
  have hpow : (L : ℝ) ^ L * ∏ ℓ, x ℓ ≤ S ^ L := by
    rcases eq_or_lt_of_le hS_nn with hS0 | hS_pos
    · have hx0 : ∀ ℓ, x ℓ = 0 := fun ℓ => le_antisymm ((Finset.single_le_sum (fun r _ => hx r) (Finset.mem_univ ℓ)).trans hS0.symm.le) (hx ℓ)
      rw [Finset.prod_eq_zero (Finset.mem_univ (⟨0, hL⟩ : Fin L)) (hx0 ⟨0, hL⟩), mul_zero, ← hS0, zero_pow hL.ne']
    · set A := S / (L : ℝ); have hA_pos : 0 < A := div_pos hS_pos hL_pos
      have h1 := prod_le_prod_of_nonneg (Finset.univ : Finset (Fin L)) (fun ℓ _ => div_nonneg (hx ℓ) hA_pos.le) (fun ℓ _ => (by linarith [Real.add_one_le_exp (x ℓ / A - 1)] : x ℓ / A ≤ Real.exp (x ℓ / A - 1)))
      have hdiv_eq : ∏ ℓ : Fin L, (x ℓ / A) = (∏ ℓ : Fin L, x ℓ) / A ^ L := by simp_rw [div_eq_mul_inv]; rw [Finset.prod_mul_distrib, Finset.prod_const, Finset.card_univ, Fintype.card_fin, inv_pow, ← div_eq_mul_inv]
      have hexp0 : ∑ ℓ : Fin L, (x ℓ / A - 1) = 0 := by rw [Finset.sum_sub_distrib, ← Finset.sum_div, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]; change S / (S / (L : ℝ)) - (L : ℝ) = 0; field_simp [hS_pos.ne', hL_pos.ne']; ring
      rw [hdiv_eq, prod_exp_eq_exp_sum, hexp0, Real.exp_zero] at h1
      exact (mul_le_mul_of_nonneg_left ((div_le_one (pow_pos hA_pos L)).mp h1) (by positivity)).trans_eq (by dsimp [A]; rw [div_pow, mul_div_cancel₀ _ (pow_ne_zero L hL_pos.ne')])
  have hrpow := Real.rpow_le_rpow (mul_nonneg (pow_nonneg hL_pos.le L) (Finset.prod_nonneg fun ℓ _ => hx ℓ)) hpow (inv_nonneg.mpr hL_pos.le)
  rw [Real.mul_rpow (pow_nonneg hL_pos.le L) (Finset.prod_nonneg fun ℓ _ => hx ℓ), ← Real.rpow_natCast (L : ℝ) L, ← Real.rpow_mul hL_pos.le, mul_inv_cancel₀ hL_pos.ne', Real.rpow_one, ← Real.rpow_natCast S L, ← Real.rpow_mul hS_nn, mul_inv_cancel₀ hL_pos.ne', Real.rpow_one] at hrpow
  exact ⟨hpow, hrpow⟩

/-- **Theorem 2.3(1) (Multilayer Tent Norm-Product & AM–GM Floor — `.relu` & `.tanh`)**:
For arbitrary depth (`cfg.depth`), activation, and bias, `(Δγ / r)^2 ≤ ∏ i, ‖W_i‖_F^2`, forcing `∑ i, ‖W_i‖_F^2 ≥ L * (Δγ / r)^(2/L)`. -/
theorem vanillaLogits_lipschitz_product_and_amgm_floor (cfg : VanillaModelConfig) (θ : VanillaParams cfg)
    (x₁ x₂ : Fin (cfg.widths 0) → ℝ) {r Δγ : ℝ} (hr : 0 < r) (_hΔγ : 0 ≤ Δγ) (hx : ∑ c : Fin (cfg.widths 0), (x₁ c - x₂ c) ^ 2 ≤ r ^ 2)
    (hf : Δγ ^ 2 ≤ ∑ o : Fin (cfg.widths (Fin.last (cfg.depth + 1))), (vanillaLogits cfg θ x₁ o - vanillaLogits cfg θ x₂ o) ^ 2) :
    (Δγ / r) ^ 2 ≤ ∏ i : Fin (cfg.depth + 1), layerWeightFrobSq (θ i).W ∧
    ((cfg.depth + 1 : ℝ) ^ (cfg.depth + 1)) * (Δγ / r) ^ 2 ≤ (∑ i : Fin (cfg.depth + 1), layerWeightFrobSq (θ i).W) ^ (cfg.depth + 1) ∧
    (cfg.depth + 1 : ℝ) * ((Δγ / r) ^ 2) ^ (((cfg.depth + 1 : ℕ) : ℝ)⁻¹) ≤ ∑ i : Fin (cfg.depth + 1), layerWeightFrobSq (θ i).W := by
  have hact_sq : ∀ t : Fin (cfg.depth + 2), ∑ r_out : Fin (cfg.widths t), (vanillaActivations cfg θ x₁ t r_out - vanillaActivations cfg θ x₂ t r_out) ^ 2 ≤
      (∏ i ∈ Finset.univ.filter (fun i : Fin (cfg.depth + 1) => i.val < t.val), layerWeightFrobSq (θ i).W) * ∑ c : Fin (cfg.widths 0), (x₁ c - x₂ c) ^ 2 := fun t => by
    induction t using Fin.induction with | zero => simp [vanillaActivations] | succ i ih =>
      set h₁ := vanillaActivations cfg θ x₁ i.castSucc; set h₂ := vanillaActivations cfg θ x₂ i.castSucc
      have hrow_le : ∀ r_out : Fin (cfg.widths i.succ), (vanillaActivations cfg θ x₁ i.succ r_out - vanillaActivations cfg θ x₂ i.succ r_out) ^ 2 ≤ (∑ c : Fin (cfg.widths i.castSucc), (θ i).W r_out c * (h₁ c - h₂ c)) ^ 2 := fun r_out => by
        have haff : ((θ i).W r_out ⬝ᵥ h₁ + biasFactor cfg * (θ i).b r_out) - ((θ i).W r_out ⬝ᵥ h₂ + biasFactor cfg * (θ i).b r_out) = ∑ c, (θ i).W r_out c * (h₁ c - h₂ c) := by dsimp [dotProduct]; simp_rw [mul_sub, Finset.sum_sub_distrib]; ring
        have hpt : |vanillaActivations cfg θ x₁ i.succ r_out - vanillaActivations cfg θ x₂ i.succ r_out| ≤ |∑ c, (θ i).W r_out c * (h₁ c - h₂ c)| := by
          unfold vanillaActivations; simp only [Fin.induction_succ]; split_ifs
          · exact (vanillaActivation_eval_one_lipschitz cfg.activation _ _).trans (le_of_eq (congrArg abs haff))
          · exact le_of_eq (congrArg abs haff)
        rw [← sq_abs, ← sq_abs (∑ c, _)]; exact pow_le_pow_left₀ (abs_nonneg _) hpt 2
      have hlayer : ∑ r_out, (vanillaActivations cfg θ x₁ i.succ r_out - vanillaActivations cfg θ x₂ i.succ r_out) ^ 2 ≤ layerWeightFrobSq (θ i).W * ∑ c, (h₁ c - h₂ c) ^ 2 :=
        (Finset.sum_le_sum fun r_out _ => hrow_le r_out).trans ((Finset.sum_le_sum fun r_out _ => Finset.sum_mul_sq_le_sq_mul_sq Finset.univ ((θ i).W r_out) (fun c => h₁ c - h₂ c)).trans_eq (by rw [← Finset.sum_mul]; rfl))
      have hfilt : Finset.univ.filter (fun j : Fin (cfg.depth + 1) => j.val < i.succ.val) = insert i (Finset.univ.filter (fun j : Fin (cfg.depth + 1) => j.val < i.val)) := by ext j; simp only [Finset.mem_filter, Finset.mem_univ, Finset.mem_insert, true_and, Fin.ext_iff, Fin.val_succ]; omega
      rw [hfilt, Finset.prod_insert (by simp)]; exact (hlayer.trans (mul_le_mul_of_nonneg_left ih (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _))).trans_eq (by simp only [Fin.val_castSucc]; ring)
  have hlast := hact_sq (Fin.last (cfg.depth + 1)); rw [show Finset.univ.filter (fun i : Fin (cfg.depth + 1) => i.val < (Fin.last (cfg.depth + 1)).val) = Finset.univ by ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, iff_true, Fin.val_last]; exact i.isLt] at hlast
  have hprod_le : (Δγ / r) ^ 2 ≤ ∏ i : Fin (cfg.depth + 1), layerWeightFrobSq (θ i).W := by
    rw [div_pow, div_le_iff₀ (sq_pos_of_pos hr)]; exact hf.trans (hlast.trans (mul_le_mul_of_nonneg_left hx (Finset.prod_nonneg fun i _ => Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)))
  have h_amgm := multilayer_am_gm_pow (Nat.succ_pos cfg.depth) (fun i => layerWeightFrobSq (θ i).W) (fun i => Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
  exact ⟨hprod_le, by simpa using (mul_le_mul_of_nonneg_left hprod_le (by positivity : 0 ≤ ((cfg.depth + 1 : ℕ) : ℝ) ^ (cfg.depth + 1))).trans h_amgm.1,
    by simpa using (mul_le_mul_of_nonneg_left (Real.rpow_le_rpow (sq_nonneg _) hprod_le (by positivity)) (by positivity : 0 ≤ ((cfg.depth + 1 : ℕ) : ℝ))).trans h_amgm.2⟩

/-- **Theorem 2.3(3a) (Arbitrary-Depth Kink-Exact `.relu` All-Layer Euler Identity)**:
For every bias-free `.relu` network and every layer `i`, `⟪W_i, ∇_{W_i} L_CE⟫_F = ∑ p_c f_c - f_y`. -/
theorem multilayer_relu_kink_exact_euler (setting : VanillaSetting) (hact : setting.model.activation = .relu)
    (hbias : setting.model.useBias = false) (idx : Fin setting.data.n_samples) (θ : VanillaParams setting.model) (i : Fin (setting.model.depth + 1)) :
    let logits := vanillaLogits setting.model θ (setting.data.X idx); let p := vanillaSoftmax logits
    layerWeightFrobInner (θ i).W (vanillaSampleCEGrad setting idx θ i).W = (∑ o, p o * logits o) - logits (setting.data.Y idx) := by
  intro logits p; have hbf : biasFactor setting.model = 0 := by simp [biasFactor, hbias]
  have hlast : layerWeightFrobInner (θ (Fin.last setting.model.depth)).W (vanillaSampleCEGrad setting idx θ (Fin.last setting.model.depth)).W = (∑ o, p o * logits o) - logits (setting.data.Y idx) := by
    have hδ : ∀ o, vanillaBackpropSensitivities setting.model θ (setting.data.X idx) (vanillaCELogitGrad logits (setting.data.Y idx)) (Fin.last setting.model.depth) o = vanillaCELogitGrad logits (setting.data.Y idx) o := fun o => by unfold vanillaBackpropSensitivities; rw [Fin.reverseInduction_last]
    have hlog : ∀ o : Fin (setting.model.widths (Fin.last setting.model.depth).succ), logits o = ∑ col, (θ (Fin.last setting.model.depth)).W o col * vanillaActivations setting.model θ (setting.data.X idx) (Fin.last setting.model.depth).castSucc col := fun o => by
      change vanillaActivations setting.model θ (setting.data.X idx) (Fin.last setting.model.depth).succ o = _
      rw [vanillaActivations_succ_eq]; split_ifs with hlt; · exact absurd hlt (by simp)
      dsimp [vanillaPreactivations, dotProduct]; rw [hbf, zero_mul, add_zero]
    dsimp [layerWeightFrobInner, vanillaSampleCEGrad, vanillaBackpropGrad]; dsimp only [logits] at hδ; simp_rw [hδ]
    calc ∑ o, ∑ col, (θ (Fin.last setting.model.depth)).W o col * (vanillaCELogitGrad (vanillaLogits setting.model θ (setting.data.X idx)) (setting.data.Y idx) o * vanillaActivations setting.model θ (setting.data.X idx) (Fin.last setting.model.depth).castSucc col)
        = ∑ o, vanillaCELogitGrad logits (setting.data.Y idx) o * logits o := Finset.sum_congr rfl fun o _ => by rw [hlog o, Finset.mul_sum]; exact Finset.sum_congr rfl fun _ _ => by ring
      _ = (∑ o, p o * logits o) - logits (setting.data.Y idx) := by simp_rw [vanillaCELogitGrad, sub_mul, Finset.sum_sub_distrib]; rw [show (∑ o, (if o = setting.data.Y idx then (1 : ℝ) else 0) * logits o) = logits (setting.data.Y idx) by rw [Finset.sum_eq_single (setting.data.Y idx)] <;> simp_all]
  induction i using Fin.reverseInduction with | last => exact hlast | cast j ih =>
    have hdef : layerWeightFrobInner (θ j.castSucc).W (vanillaSampleCEGrad setting idx θ j.castSucc).W - layerWeightFrobInner (θ j.succ).W (vanillaSampleCEGrad setting idx θ j.succ).W = 0 :=
      (noBias_adjacent_sample_inner_defect setting.model hbias θ (setting.data.X idx) (vanillaCELogitGrad logits (setting.data.Y idx)) j).trans (Finset.sum_eq_zero fun r _ => by rw [hact, relu_deriv_mul_self_eq_eval, sub_self, mul_zero])
    linarith

/-- **Theorem 2.3(3a) Euler Supply Bounds (`s_i ≤ log C` unconditionally, `≤ (C-1) γ_lo exp(-γ_lo)` at high margin)**. -/
theorem relu_margin_euler_supply_le {C : ℕ} (f : Fin C → ℝ) (y : Fin C) :
    (f y - ∑ o : Fin C, vanillaSoftmax f o * f o ≤ Real.log (C : ℝ)) ∧
    ∀ {γ_lo : ℝ}, 1 ≤ γ_lo → (∀ o : Fin C, o ≠ y → γ_lo ≤ f y - f o) → f y - ∑ o : Fin C, vanillaSoftmax f o * f o ≤ ((C - 1 : ℕ) : ℝ) * γ_lo * Real.exp (-γ_lo) := by
  obtain ⟨hce_nn, ⟨hp_pos, hp_sum⟩, _⟩ := vanillaCELoss_properties f y; have hC : 0 < C := Fin.pos y; have hC_pos : (0 : ℝ) < (C : ℝ) := Nat.cast_pos.mpr hC; set Z : ℝ := ∑ k : Fin C, Real.exp (f k); have hZ_pos : 0 < Z := Finset.sum_pos (fun _ _ => Real.exp_pos _) ⟨y, Finset.mem_univ y⟩
  have hlog_uncond : f y - ∑ o, vanillaSoftmax f o * f o ≤ Real.log (C : ℝ) := by
    have hgibbs : ∀ o : Fin C, vanillaSoftmax f o * (Real.log Z - Real.log (C : ℝ) - f o) ≤ (C : ℝ)⁻¹ - vanillaSoftmax f o := fun o => by
      set u : ℝ := Z / ((C : ℝ) * Real.exp (f o)); have hden : 0 < (C : ℝ) * Real.exp (f o) := mul_pos hC_pos (Real.exp_pos _); have hsum_ne : (∑ k : Fin C, Real.exp (f k)) ≠ 0 := hZ_pos.ne'
      have hlog_u : Real.log Z - Real.log (C : ℝ) - f o ≤ u - 1 := by rw [← show Real.log u = Real.log Z - Real.log (C : ℝ) - f o by rw [Real.log_div hZ_pos.ne' hden.ne', Real.log_mul hC_pos.ne' (Real.exp_pos _).ne', Real.log_exp]; ring]; exact Real.log_le_sub_one_of_pos (div_pos hZ_pos hden)
      exact (mul_le_mul_of_nonneg_left hlog_u (hp_pos o).le).trans_eq (by dsimp [u, Z, vanillaSoftmax]; field_simp [hsum_ne, hC_pos.ne', (Real.exp_pos (f o)).ne'])
    have hlhs : ∑ o, vanillaSoftmax f o * (Real.log Z - Real.log (C : ℝ) - f o) = Real.log Z - Real.log (C : ℝ) - ∑ o, vanillaSoftmax f o * f o := by simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul]
    have hrhs : ∑ o : Fin C, ((C : ℝ)⁻¹ - vanillaSoftmax f o) = 0 := by rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_inv_cancel₀ hC_pos.ne', hp_sum, sub_self]
    have hce' : f y ≤ Real.log Z := by dsimp [vanillaCELoss] at hce_nn; linarith
    linarith [Finset.sum_le_sum fun o (_ : o ∈ Finset.univ) => hgibbs o]
  refine ⟨hlog_uncond, fun {γ_lo} hγ hmarg => ?_⟩
  have hdiff_sum : f y - ∑ o, vanillaSoftmax f o * f o = ∑ o ∈ Finset.univ.erase y, vanillaSoftmax f o * (f y - f o) := by
    rw [show f y - ∑ o, vanillaSoftmax f o * f o = ∑ o, vanillaSoftmax f o * (f y - f o) by simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp_sum, one_mul], ← Finset.add_sum_erase Finset.univ (fun o => vanillaSoftmax f o * (f y - f o)) (Finset.mem_univ y), sub_self, mul_zero, zero_add]
  have hanti : ∀ {u : ℝ}, γ_lo ≤ u → u * Real.exp (-u) ≤ γ_lo * Real.exp (-γ_lo) := fun {u} hu => by
    have hderiv : ∀ t : ℝ, HasDerivAt (fun s => -(s * Real.exp (-s))) ((t - 1) * Real.exp (-t)) t := fun t => (((hasDerivAt_id' t).mul (hasDerivAt_id' t).neg.exp).neg).congr_deriv (by simp only [Pi.neg_apply]; ring)
    have hmono : -(γ_lo * Real.exp (-γ_lo)) ≤ -(u * Real.exp (-u)) := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ici (1 : ℝ)) (fun t _ => (hderiv t).continuousAt.continuousWithinAt) (fun t _ => (hderiv t).hasDerivWithinAt) (fun t ht => mul_nonneg (by linarith [show (1 : ℝ) ≤ t from interior_subset ht]) (Real.exp_pos _).le) hγ (hγ.trans hu) hu
    linarith
  have hterm : ∀ o ∈ Finset.univ.erase y, vanillaSoftmax f o * (f y - f o) ≤ γ_lo * Real.exp (-γ_lo) := fun o ho => by
    have hp_le : vanillaSoftmax f o ≤ Real.exp (-(f y - f o)) := (div_le_div_of_nonneg_left (Real.exp_pos _).le (Real.exp_pos _) (Finset.single_le_sum (fun k _ => (Real.exp_pos _).le) (Finset.mem_univ y))).trans_eq (by rw [← Real.exp_sub]; congr 1; ring)
    exact ((mul_le_mul_of_nonneg_right hp_le (by linarith [hmarg o (Finset.mem_erase.mp ho).1])).trans_eq (mul_comm _ _)).trans (hanti (hmarg o (Finset.mem_erase.mp ho).1))
  exact hdiff_sum.trans_le ((Finset.sum_le_sum hterm).trans_eq (by rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ y), Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_assoc]))

def cascadeKP (L : ℕ) (A B : Fin L → ℝ) : ℕ → ℝ × ℝ
  | 0 => if h : 0 < L then let idx : Fin L := ⟨L - 1, Nat.sub_lt h zero_lt_one⟩; let K := max (B idx) (A idx); (K, K) else (1, 1)
  | k + 1 => if h : k + 1 < L then let p := cascadeKP L A B k; let idx : Fin L := ⟨L - 1 - (k + 1), by omega⟩; let K := max (B idx) (A idx * p.2); (K, K * p.2) else (1, 1)

def cascadeUpperCoeff {L : ℕ} (A B : Fin L → ℝ) (ℓ : Fin L) : ℝ := (cascadeKP L A B (L - 1 - ℓ.val)).1

private lemma cascadeKP_nn {L : ℕ} (A B : Fin L → ℝ) (hA : ∀ ℓ, 0 ≤ A ℓ) (hB : ∀ ℓ, 0 ≤ B ℓ) : ∀ k, 0 ≤ (cascadeKP L A B k).1 ∧ 0 ≤ (cascadeKP L A B k).2
  | 0 => by dsimp [cascadeKP]; split_ifs; exact ⟨le_max_of_le_left (hB _), le_max_of_le_left (hB _)⟩; exact ⟨zero_le_one, zero_le_one⟩
  | k + 1 => by dsimp [cascadeKP]; split_ifs; exact ⟨le_max_of_le_left (hB _), mul_nonneg (le_max_of_le_left (hB _)) (cascadeKP_nn A B hA hB k).2⟩; exact ⟨zero_le_one, zero_le_one⟩

private lemma cascade_filter_prod_and_sum {L : ℕ} (A B : Fin L → ℝ) : ∀ k, k < L →
    (∏ r ∈ Finset.univ.filter (fun r : Fin L => L - 1 - k < r.val), cascadeUpperCoeff A B r = if k = 0 then 1 else (cascadeKP L A B (k - 1)).2) ∧
    (∑ r ∈ Finset.univ.filter (fun r : Fin L => L - 1 - k < r.val), 2 ^ (L - 1 - r.val) = 2 ^ k - 1)
  | 0, _ => by
    have hempty : Finset.univ.filter (fun r : Fin L => L - 1 - 0 < r.val) = ∅ := by ext r; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]; omega
    rw [hempty]; simp
  | k + 1, hk => by
    obtain ⟨ih_p, ih_s⟩ := cascade_filter_prod_and_sum A B k (by omega); let r₀ : Fin L := ⟨L - 1 - k, by omega⟩
    have hfilt : Finset.univ.filter (fun r : Fin L => L - 1 - (k + 1) < r.val) = insert r₀ (Finset.univ.filter (fun r : Fin L => L - 1 - k < r.val)) := by ext r; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.ext_iff, r₀]; omega
    rw [hfilt, Finset.prod_insert (by simp [r₀]), Finset.sum_insert (by simp [r₀]), ih_p, ih_s]; have hr0_k : L - 1 - r₀.val = k := by dsimp [r₀]; omega
    refine ⟨?_, by rw [hr0_k, pow_succ']; have h2 := Nat.one_le_two_pow (n := k); omega⟩
    simp only [Nat.add_sub_cancel, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte]; rcases k with _ | k'
    · simp only [↓reduceIte, mul_one]; dsimp [cascadeUpperCoeff]; rw [hr0_k]; dsimp [cascadeKP]; split_ifs <;> rfl
    · simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte, Nat.add_sub_cancel]; dsimp [cascadeUpperCoeff]; rw [hr0_k]; change (cascadeKP L A B (k' + 1)).1 * (cascadeKP L A B k').2 = _; dsimp [cascadeKP]; split_ifs; rfl; omega

/-- **Theorem 2.4(1) (`L`-Layer `tanh` Triangular Polynomial Cascade — No `Wu–Ma–E` Required)**:
Under `S_{t+1,ℓ} ≤ S_{t,ℓ} + η ν_t A_ℓ ∏_{r > ℓ} S_{t,r}`, `∏ S_{t,ℓ} ≤ (∏ K_ℓ) * (1 + Σ_t)^(2^L - 1)`. -/
theorem tanh_triangular_cascade_growth {L : ℕ} (hL : 1 ≤ L) (A B : Fin L → ℝ)
    (hA : ∀ ℓ, 0 ≤ A ℓ) (hB : ∀ ℓ, 0 ≤ B ℓ) (ν : ℕ → ℝ) (hν : ∀ t, 0 ≤ ν t) {η : ℝ} (hη : 0 ≤ η)
    (S : ℕ → Fin L → ℝ) (hS_nn : ∀ t ℓ, 0 ≤ S t ℓ) (hS0 : ∀ ℓ, S 0 ℓ ≤ B ℓ)
    (hS_step : ∀ t ℓ, S (t + 1) ℓ ≤ S t ℓ + η * ν t * A ℓ * ∏ r ∈ Finset.univ.filter (fun r : Fin L => ℓ.val < r.val), S t r) :
    let K := cascadeUpperCoeff A B; let S_sum : ℕ → ℝ := fun t => ∑ u ∈ Finset.range t, η * ν u
    (∀ t ℓ, S t ℓ ≤ K ℓ * (1 + S_sum t) ^ (2 ^ (L - 1 - ℓ.val))) ∧ (∀ t, ∏ ℓ : Fin L, S t ℓ ≤ (∏ ℓ : Fin L, K ℓ) * (1 + S_sum t) ^ (2 ^ L - 1)) ∧
    (∀ {T : ℕ} {D_val : ℝ}, 0 ≤ D_val → 0 < ∏ ℓ : Fin L, K ℓ → D_val ≤ ∏ ℓ : Fin L, S T ℓ → (D_val / ∏ ℓ : Fin L, K ℓ) ^ (((2 ^ L - 1 : ℕ) : ℝ)⁻¹) - 1 ≤ S_sum T) := by
  intro K S_sum; have hK_nn : ∀ ℓ, 0 ≤ K ℓ := fun ℓ => (cascadeKP_nn A B hA hB _).1; have hS_sum_nn : ∀ t, 0 ≤ S_sum t := fun t => Finset.sum_nonneg fun u _ => mul_nonneg hη (hν u)
  have hlayer : ∀ t ℓ, S t ℓ ≤ K ℓ * (1 + S_sum t) ^ (2 ^ (L - 1 - ℓ.val)) := fun t => by
    induction t with
    | zero =>
      intro ℓ; simp only [S_sum, Finset.range_zero, Finset.sum_empty, add_zero, one_pow, mul_one]; refine (hS0 ℓ).trans ?_; dsimp [K, cascadeUpperCoeff]
      rcases hkeq : L - 1 - ℓ.val with _ | k'
      · have hl : ℓ = ⟨L - 1, Nat.sub_lt hL zero_lt_one⟩ := Fin.ext (by dsimp; have := ℓ.isLt; omega); dsimp [cascadeKP]; split_ifs; rw [← hl]; exact le_max_left _ _; omega
      · have hl : ℓ = ⟨L - 1 - (k' + 1), by omega⟩ := Fin.ext (by dsimp; have := ℓ.isLt; omega); dsimp [cascadeKP]; split_ifs; rw [← hl]; exact le_max_left _ _; omega
    | succ t ih =>
      intro ℓ; have hS_sum_succ : S_sum (t + 1) = S_sum t + η * ν t := by simp [S_sum, Finset.sum_range_succ]
      have hstep_t := hS_step t ℓ; rcases hkeq : L - 1 - ℓ.val with _ | k'
      · have hempty : Finset.univ.filter (fun r : Fin L => ℓ.val < r.val) = ∅ := by ext r; simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.notMem_empty, iff_false]; omega
        have hl : ℓ = ⟨L - 1, Nat.sub_lt hL zero_lt_one⟩ := Fin.ext (by dsimp; have := ℓ.isLt; omega); have hAK : A ℓ ≤ K ℓ := by dsimp [K, cascadeUpperCoeff]; rw [hkeq]; dsimp [cascadeKP]; split_ifs; rw [← hl]; exact le_max_right _ _; omega
        rw [hempty, Finset.prod_empty, mul_one] at hstep_t; have hSt := ih ℓ; rw [hkeq] at hSt; exact (hstep_t.trans (add_le_add hSt (mul_le_mul_of_nonneg_left hAK (mul_nonneg hη (hν t))))).trans_eq (by rw [hS_sum_succ]; ring)
      · have hfilt_eq : Finset.univ.filter (fun r : Fin L => ℓ.val < r.val) = Finset.univ.filter (fun r : Fin L => L - 1 - (k' + 1) < r.val) := by ext r; simp only [Finset.mem_filter, Finset.mem_univ, true_and]; omega
        obtain ⟨hKp, hsum_p⟩ := cascade_filter_prod_and_sum A B (k' + 1) (by omega); rw [← hfilt_eq] at hKp hsum_p; simp only [Nat.add_sub_cancel, Nat.add_eq_zero_iff, one_ne_zero, and_false, ↓reduceIte] at hKp
        have hprod_S : ∏ r ∈ Finset.univ.filter (fun r : Fin L => ℓ.val < r.val), S t r ≤ (cascadeKP L A B k').2 * (1 + S_sum t) ^ (2 ^ (k' + 1) - 1) :=
          (prod_le_prod_of_nonneg _ (fun r _ => hS_nn t r) (fun r _ => ih r)).trans_eq (by rw [Finset.prod_mul_distrib, Finset.prod_pow_eq_pow_sum, hKp, hsum_p])
        have hl : ℓ = ⟨L - 1 - (k' + 1), by omega⟩ := Fin.ext (by dsimp; have := ℓ.isLt; omega); have hAK : A ℓ * (cascadeKP L A B k').2 ≤ K ℓ := by dsimp [K, cascadeUpperCoeff]; rw [hkeq]; dsimp [cascadeKP]; split_ifs; rw [← hl]; exact le_max_right _ _; omega
        set d := 2 ^ (k' + 1) - 1; have hd1 : 2 ^ (k' + 1) = d + 1 := by have := Nat.one_le_two_pow (n := k' + 1); omega
        have hSt := ih ℓ; rw [hkeq, hd1] at hSt; rw [hd1]
        calc S (t + 1) ℓ ≤ S t ℓ + η * ν t * (A ℓ * ∏ r ∈ Finset.univ.filter (fun r : Fin L => ℓ.val < r.val), S t r) := by linarith
          _ ≤ K ℓ * ((1 + S_sum t + η * ν t) * (1 + S_sum t) ^ d) := (add_le_add hSt (mul_le_mul_of_nonneg_left (((mul_le_mul_of_nonneg_left hprod_S (hA ℓ)).trans_eq (mul_assoc _ _ _).symm).trans (mul_le_mul_of_nonneg_right hAK (pow_nonneg (by linarith [hS_sum_nn t]) d))) (mul_nonneg hη (hν t)))).trans_eq (by rw [pow_succ']; ring)
          _ ≤ K ℓ * (1 + S_sum (t + 1)) ^ (d + 1) := by rw [hS_sum_succ, ← add_assoc, pow_succ']; exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by linarith [hS_sum_nn t]) (by linarith [mul_nonneg hη (hν t)]) d) (by linarith [hS_sum_nn t, mul_nonneg hη (hν t)])) (hK_nn ℓ)
  have hsum_all : ∑ ℓ : Fin L, 2 ^ (L - 1 - ℓ.val) = 2 ^ L - 1 := by
    let l0 : Fin L := ⟨0, hL⟩; have huniv : (Finset.univ : Finset (Fin L)) = insert l0 (Finset.univ.filter (fun r : Fin L => L - 1 - (L - 1) < r.val)) := by ext r; simp only [Finset.mem_univ, Finset.mem_insert, Finset.mem_filter, true_and, true_iff, Fin.ext_iff, Nat.sub_self]; exact Nat.eq_zero_or_pos r.val
    rw [huniv, Finset.sum_insert (by simp [l0]), (cascade_filter_prod_and_sum A B (L - 1) (Nat.sub_lt hL zero_lt_one)).2]; have hpowL : 2 ^ L = 2 * 2 ^ (L - 1) := by rw [← pow_succ', Nat.sub_add_cancel hL]
    have := Nat.one_le_two_pow (n := L - 1); simp only [l0, Nat.sub_zero]; omega
  have hprod_all : ∀ t, ∏ ℓ : Fin L, S t ℓ ≤ (∏ ℓ : Fin L, K ℓ) * (1 + S_sum t) ^ (2 ^ L - 1) := fun t => (prod_le_prod_of_nonneg Finset.univ (fun ℓ _ => hS_nn t ℓ) (fun ℓ _ => hlayer t ℓ)).trans_eq (by rw [Finset.prod_mul_distrib, Finset.prod_pow_eq_pow_sum, hsum_all])
  refine ⟨hlayer, hprod_all, fun {T D_val} hD hK_pos hDT => ?_⟩
  have hdeg_r : (0 : ℝ) < ((2 ^ L - 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (by have : 2 ^ 1 ≤ 2 ^ L := Nat.pow_le_pow_right (by norm_num) hL; omega)
  have hrpow := Real.rpow_le_rpow (div_nonneg hD hK_pos.le) ((div_le_iff₀ hK_pos).mpr ((hDT.trans (hprod_all T)).trans_eq (mul_comm _ _))) (inv_nonneg.mpr hdeg_r.le)
  rw [← Real.rpow_natCast (1 + S_sum T) (2 ^ L - 1), ← Real.rpow_mul (by linarith [hS_sum_nn T]), mul_inv_cancel₀ hdeg_r.ne', Real.rpow_one] at hrpow; linarith

/-! ## Section 4: Stage-0 Layer-1 → Layer-2 Gram Nuisance Compression (`Theorem 2.5`) -/

/-- **Theorem 2.5 (Stage-0 Layer-1 → Layer-2 Ambient Nuisance Compression — `.relu` & `.tanh`)**:
For Layer 1 in a Stage-0 tube `W₁ = W_par + E₁` with `W_par ⊥ x_perp`, `E₁ ⊥ x_par`, and `(1/n) ∑ ⟨u, x_{i,⊥}⟩² ≤ λ_max ‖u‖²`, nuisance variance entering Layer 2 shrinks to `≤ λ_max ‖E₁‖_F^2`. -/
theorem stage0_gram_nuisance_suppression (act : VanillaActivation) {n m₁ d : ℕ} (x_par x_perp : Fin n → Fin d → ℝ) (W_par E₁ : Fin m₁ → Fin d → ℝ)
    (b₁ : Fin m₁ → ℝ) (lam_max : ℝ) (hW_perp : ∀ j i, W_par j ⬝ᵥ x_perp i = 0) (hE_par : ∀ j i, E₁ j ⬝ᵥ x_par i = 0)
    (hCov : ∀ u : Fin d → ℝ, (n : ℝ)⁻¹ * ∑ i : Fin n, (u ⬝ᵥ x_perp i) ^ 2 ≤ lam_max * ∑ k : Fin d, u k ^ 2) :
    (n : ℝ)⁻¹ * ∑ i : Fin n, ∑ j : Fin m₁, (act.eval ((W_par j + E₁ j) ⬝ᵥ (x_par i + x_perp i) + b₁ j) - act.eval (W_par j ⬝ᵥ x_par i + b₁ j)) ^ 2 ≤ lam_max * ∑ j : Fin m₁, ∑ k : Fin d, E₁ j k ^ 2 := by
  have hpt : ∀ i j, (act.eval ((W_par j + E₁ j) ⬝ᵥ (x_par i + x_perp i) + b₁ j) - act.eval (W_par j ⬝ᵥ x_par i + b₁ j)) ^ 2 ≤ (E₁ j ⬝ᵥ x_perp i) ^ 2 := fun i j => by
    have hdiff : ((W_par j + E₁ j) ⬝ᵥ (x_par i + x_perp i) + b₁ j) - (W_par j ⬝ᵥ x_par i + b₁ j) = E₁ j ⬝ᵥ x_perp i := by
      have h1 : (W_par j + E₁ j) ⬝ᵥ (x_par i + x_perp i) = W_par j ⬝ᵥ x_par i + W_par j ⬝ᵥ x_perp i + E₁ j ⬝ᵥ x_par i + E₁ j ⬝ᵥ x_perp i := by simp [dotProduct, add_mul, mul_add, Finset.sum_add_distrib]; ring
      rw [h1, hW_perp j i, hE_par j i]; ring
    rw [← sq_abs, ← sq_abs (E₁ j ⬝ᵥ x_perp i)]; exact pow_le_pow_left₀ (abs_nonneg _) ((vanillaActivation_eval_one_lipschitz act _ _).trans_eq (congrArg abs hdiff)) 2
  calc (n : ℝ)⁻¹ * ∑ i, ∑ j, (act.eval ((W_par j + E₁ j) ⬝ᵥ (x_par i + x_perp i) + b₁ j) - act.eval (W_par j ⬝ᵥ x_par i + b₁ j)) ^ 2
      ≤ (n : ℝ)⁻¹ * ∑ i, ∑ j, (E₁ j ⬝ᵥ x_perp i) ^ 2 := mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hpt i j) (inv_nonneg.mpr (Nat.cast_nonneg n))
    _ = ∑ j, (n : ℝ)⁻¹ * ∑ i, (E₁ j ⬝ᵥ x_perp i) ^ 2 := by rw [Finset.sum_comm, Finset.mul_sum]
    _ ≤ lam_max * ∑ j, ∑ k, E₁ j k ^ 2 := (Finset.sum_le_sum fun j _ => hCov (E₁ j)).trans_eq (Finset.mul_sum _ _ _).symm

end
end
end Paper.CoherentFitting
