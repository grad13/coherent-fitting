import Paper.Shared
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic

/-!
# Chapter 6 — Consequences, Applications, and Scope Boundaries

Standalone Lean 4 formalisation of the exact Chapter 6 theorems:
1. `theorem_6_1_dip_fixed_grid_u_curve`: Single-image fixed-grid coherent fitting,
   two-timescale separation `T_struct < T_noise`, U-shaped clean reconstruction error
   curve, and unstructured MLP / expander collapse converses.
2. `theorem_6_2_multistage_async_sgd_transport`: Exact multistage Async-SGD transport
   for (1) ReLU-type isometric copy chains (width-independent staleness, mixed-stage
   confluence) and (2) activation-independent compatible embeddings (`tanh` and ReLU,
   reduced effective-rate transport, staleness/commutator confinement, exact dual
   adjoint pairing).
3. `theorem_6_3_edible_staleness_and_monotonicity`: Directional survival & Binary CE
   sign persistence, finite-step SGD commutator = antisymmetrized staleness error,
   off-manifold multistage monotonicity `‖P_{M₀}(Δ)‖² ≤ ‖P_{M₁}(Δ)‖² ≤ ‖Δ‖²`,
   band-wise edible-part polarization `⟨Π_k g_stale, Π_k g_curr⟩ = ‖Π_k ḡ‖² - ¼‖Π_k Δ‖²`,
   and edible-band filtering strictly beating naive Async-SGD with automatic projection.
4. `theorem_6_4_kronecker_rlct_and_valley_ordering`: Kronecker-valley Fisher nullspace
   lower bound `dim ker G ≥ m - 1`, singular RLCT compression `λ < d / 2`, non-realizable
   coarse-valley phase transition, and static Bayesian (`n`) ↔ dynamic SGD (`t`)
   valley-ordering alignment.
-/

namespace Paper.Ch6

open scoped BigOperators Topology InnerProductSpace
open Filter MeasureTheory Paper.Shared

noncomputable section
set_option autoImplicit false

/-! ## Section 1: Deep Image Prior (Theorem 6.1) -/

/-- Spectral squared `ℓ₂` norm `‖u‖² = ∑ k, u_k²`. -/
def spectralNormSq {ι : Type*} [Fintype ι] (u : ι → ℝ) : ℝ :=
  ∑ k : ι, u k ^ 2

/-- Finite-step reconstruction SGD mode trajectory from `g₀`: `g_{t+1} = (1 - η s²) g_t + η s² y`. -/
def reconModeTraj (eta s y g0 : ℝ) : ℕ → ℝ
  | 0 => g0
  | t + 1 => (1 - eta * s ^ 2) * reconModeTraj eta s y g0 t + eta * s ^ 2 * y

/-- Clean-image squared reconstruction error `‖G_{θ_t} - y_struct‖²` from `θ₀ = 0`. -/
def dipCleanError {ι : Type*} [Fintype ι] (s yStruct xiNoise : ι → ℝ)
    (eta : ℝ) (t : ℕ) : ℝ :=
  ∑ k : ι, (reconModeTraj eta (s k) (yStruct k + xiNoise k) 0 t - yStruct k) ^ 2

/-- Structural fitting time `T_struct := ⌈ln(1 / δ) / (2 η s_low²)⌉₊`. -/
def tStruct (delta eta sLow : ℝ) : ℕ :=
  Nat.ceil (Real.log (1 / delta) / (2 * eta * sLow ^ 2))

/-- Noise fitting onset `T_noise := ⌊ε / (η s_high²)⌋₊`. -/
def tNoise (eps eta sHigh : ℝ) : ℕ :=
  Nat.floor (eps / (eta * sHigh ^ 2))

/-- Screened-Poisson resolvent filter `s_res(τ, λ) = (1 + τ λ)⁻¹`. -/
def resolventFilter (tau lam : ℝ) : ℝ :=
  1 / (1 + tau * lam)

private lemma reconModeTraj_sub_target (eta s y g0 : ℝ) (t : ℕ) :
    reconModeTraj eta s y g0 t - y = (1 - eta * s ^ 2) ^ t * (g0 - y) := by
  induction t with
  | zero => simp [reconModeTraj]
  | succ k ih =>
    simp only [reconModeTraj]
    have hstep : (1 - eta * s ^ 2) * reconModeTraj eta s y g0 k + eta * s ^ 2 * y - y =
        (1 - eta * s ^ 2) * (reconModeTraj eta s y g0 k - y) := by ring
    rw [hstep, ih, pow_succ']
    ring

private lemma one_sub_one_sub_pow_le {r : ℝ} (hr0 : 0 ≤ r) (hr1 : r ≤ 1) (t : ℕ) :
    0 ≤ 1 - (1 - r) ^ t ∧ 1 - (1 - r) ^ t ≤ (t : ℝ) * r := by
  have h1mr_nn : 0 ≤ 1 - r := sub_nonneg.mpr hr1
  have h1mr_le : 1 - r ≤ 1 := by linarith
  refine ⟨sub_nonneg.mpr (pow_le_one₀ h1mr_nn h1mr_le), ?_⟩
  induction t with
  | zero => simp
  | succ k ih =>
    have hpowk : (1 - r) ^ k ≤ 1 := pow_le_one₀ h1mr_nn h1mr_le
    have hid : 1 - (1 - r) ^ (k + 1) = (1 - (1 - r) ^ k) + (1 - r) ^ k * r := by
      rw [pow_succ]; ring
    have hcast : ((k + 1 : ℕ) : ℝ) * r = (k : ℝ) * r + r := by push_cast; ring
    nlinarith

private lemma dipCleanError_twoBand_le {ι : Type*} [Fintype ι]
    (isLow : ι → Prop) [DecidablePred isLow]
    {s yStruct xiNoise : ι → ℝ} {eta sLow sHigh : ℝ}
    (heta0 : 0 ≤ eta) (heta1 : eta ≤ 1)
    (hsLow0 : 0 ≤ sLow)
    (hsHigh0 : 0 ≤ sHigh) (hsHigh1 : sHigh ≤ 1)
    (hySupp : ∀ k, ¬ isLow k → yStruct k = 0)
    (hxiSupp : ∀ k, isLow k → xiNoise k = 0)
    (hsLow : ∀ k, isLow k → sLow ≤ s k ∧ s k ≤ 1)
    (hsHigh : ∀ k, ¬ isLow k → 0 ≤ s k ∧ s k ≤ sHigh)
    (t : ℕ) :
    dipCleanError s yStruct xiNoise eta t ≤
      (1 - eta * sLow ^ 2) ^ (2 * t) * spectralNormSq yStruct +
        (1 - (1 - eta * sHigh ^ 2) ^ t) ^ 2 * spectralNormSq xiNoise := by
  have h1mH_nn : 0 ≤ 1 - eta * sHigh ^ 2 := by nlinarith
  have hterm : ∀ k : ι,
      (reconModeTraj eta (s k) (yStruct k + xiNoise k) 0 t - yStruct k) ^ 2 ≤
        (1 - eta * sLow ^ 2) ^ (2 * t) * yStruct k ^ 2 +
          (1 - (1 - eta * sHigh ^ 2) ^ t) ^ 2 * xiNoise k ^ 2 := fun k => by
    by_cases hk : isLow k
    · have hxi0 := hxiSupp k hk
      have hsk := hsLow k hk
      have hsq_le1 : s k ^ 2 ≤ 1 := by nlinarith
      have hsq_ge : sLow ^ 2 ≤ s k ^ 2 := by nlinarith
      have h1mk_nn : 0 ≤ 1 - eta * s k ^ 2 := by nlinarith
      have hpow_le : (1 - eta * s k ^ 2) ^ (2 * t) ≤ (1 - eta * sLow ^ 2) ^ (2 * t) :=
        pow_le_pow_left₀ h1mk_nn (by nlinarith) (2 * t)
      have heq : (reconModeTraj eta (s k) (yStruct k + xiNoise k) 0 t - yStruct k) ^ 2 =
          (1 - eta * s k ^ 2) ^ (2 * t) * yStruct k ^ 2 := by
        rw [hxi0, add_zero, reconModeTraj_sub_target, zero_sub, mul_neg, neg_sq, mul_pow,
          ← pow_mul, mul_comm t 2]
      rw [heq, hxi0, sq (0 : ℝ), mul_zero, mul_zero, add_zero]
      exact mul_le_mul_of_nonneg_right hpow_le (sq_nonneg _)
    · have hy0 := hySupp k hk
      have hsk := hsHigh k hk
      have hsq_le1 : s k ^ 2 ≤ 1 := by nlinarith
      have hsq_leH : s k ^ 2 ≤ sHigh ^ 2 := by nlinarith
      have h1mk_nn : 0 ≤ 1 - eta * s k ^ 2 := by nlinarith
      have hpow_ge : (1 - eta * sHigh ^ 2) ^ t ≤ (1 - eta * s k ^ 2) ^ t :=
        pow_le_pow_left₀ h1mH_nn (by nlinarith) t
      have hpowk_le1 : (1 - eta * s k ^ 2) ^ t ≤ 1 := pow_le_one₀ h1mk_nn (by nlinarith)
      have hsq_diff : (1 - (1 - eta * s k ^ 2) ^ t) ^ 2 ≤
          (1 - (1 - eta * sHigh ^ 2) ^ t) ^ 2 :=
        sq_le_sq' (by linarith) (by linarith)
      have htr : reconModeTraj eta (s k) (0 + xiNoise k) 0 t =
          (1 - (1 - eta * s k ^ 2) ^ t) * xiNoise k := by
        have h := reconModeTraj_sub_target eta (s k) (0 + xiNoise k) 0 t
        linarith
      rw [hy0, sub_zero, htr, mul_pow, sq (0 : ℝ), mul_zero, mul_zero, zero_add]
      exact mul_le_mul_of_nonneg_right hsq_diff (sq_nonneg _)
  unfold dipCleanError spectralNormSq
  calc ∑ k : ι, (reconModeTraj eta (s k) (yStruct k + xiNoise k) 0 t - yStruct k) ^ 2
      ≤ ∑ k : ι, ((1 - eta * sLow ^ 2) ^ (2 * t) * yStruct k ^ 2 +
          (1 - (1 - eta * sHigh ^ 2) ^ t) ^ 2 * xiNoise k ^ 2) :=
        Finset.sum_le_sum fun k _ => hterm k
    _ = (1 - eta * sLow ^ 2) ^ (2 * t) * ∑ k : ι, yStruct k ^ 2 +
          (1 - (1 - eta * sHigh ^ 2) ^ t) ^ 2 * ∑ k : ι, xiNoise k ^ 2 := by
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]

/-- **Theorem 6.1 (Single-Image Fixed-Grid Coherent Fitting, DIP U-Curve, and Expander/MLP Collapse)**:
1. **Two-timescale separation & early-stopping DIP window**: Under spectral filter separation
   `log(1/δ)/(2 η s_low²) + 2 ≤ ε/(η s_high²)`, `T_struct < T_noise`, and every
   `t ∈ [T_struct, T_noise)` achieves `E_clean(t) ≤ δ ‖y_struct‖² + ε² ‖ξ_noise‖² < ‖ξ_noise‖²`.
2. **Exact U-shaped turnaround**: For every `tStar ∈ [T_struct, T_noise)` (with
   `‖ξ_noise‖² < ‖y_struct‖²` and `0 < s k ≤ 1`), `E_clean(tStar) < E_clean(0)` and
   `E_clean(t) → ‖ξ_noise‖²` as `t → ∞`, forcing `T_collapse > tStar` beyond which
   `E_clean(tStar) < E_clean(t)` for all `t ≥ T_collapse`.
3. **Counterexample exclusion**:
   - Unstructured MLP (`s ≡ 1`) obeys `(1 - η)^t + (1 - (1 - η)^t) = 1`, collapsing the
     simultaneous window to empty whenever `√δ + ε < 1`.
   - Expander / permuted-grid (`0 < λ_low ≤ λ_high`, `λ_high / λ_low ≤ κ`) bounds the resolvent
     ratio by `κ` and collapses the DIP window whenever `κ² < log(1/δ)/(2 ε)`. -/
theorem theorem_6_1_dip_fixed_grid_u_curve {ι : Type*} [Fintype ι]
    (isLow : ι → Prop) [DecidablePred isLow]
    {s yStruct xiNoise : ι → ℝ} {eta sLow sHigh delta eps tau lamLow lamHigh kappa : ℝ}
    (heta0 : 0 < eta) (heta1 : eta ≤ 1)
    (hsHigh0 : 0 < sHigh) (hs_lt : sHigh < sLow) (hsLow1 : sLow ≤ 1)
    (hdelta0 : 0 < delta) (hdelta1 : delta < 1) (heps0 : 0 < eps)
    (hySupp : ∀ k, ¬ isLow k → yStruct k = 0)
    (hxiSupp : ∀ k, isLow k → xiNoise k = 0)
    (hsLow : ∀ k, isLow k → sLow ≤ s k ∧ s k ≤ 1)
    (hsHigh : ∀ k, ¬ isLow k → 0 ≤ s k ∧ s k ≤ sHigh)
    (hsPos : ∀ k, 0 < s k ∧ s k ≤ 1)
    (hsep : Real.log (1 / delta) / (2 * eta * sLow ^ 2) + 2 ≤ eps / (eta * sHigh ^ 2))
    (hsnr : spectralNormSq xiNoise < spectralNormSq yStruct)
    (hgain : delta * spectralNormSq yStruct + eps ^ 2 * spectralNormSq xiNoise <
      spectralNormSq xiNoise)
    (htau : 0 < tau) (hlamLow : 0 < lamLow) (hlamLe : lamLow ≤ lamHigh)
    (hkappa : lamHigh / lamLow ≤ kappa) :
    (tStruct delta eta sLow < tNoise eps eta sHigh ∧
      ∀ t ∈ Set.Ico (tStruct delta eta sLow) (tNoise eps eta sHigh),
        dipCleanError s yStruct xiNoise eta t ≤
          delta * spectralNormSq yStruct + eps ^ 2 * spectralNormSq xiNoise ∧
        dipCleanError s yStruct xiNoise eta t < spectralNormSq xiNoise) ∧
    (∀ tStar ∈ Set.Ico (tStruct delta eta sLow) (tNoise eps eta sHigh),
      dipCleanError s yStruct xiNoise eta tStar < dipCleanError s yStruct xiNoise eta 0 ∧
        Tendsto (fun t : ℕ => dipCleanError s yStruct xiNoise eta t) atTop
          (nhds (spectralNormSq xiNoise)) ∧
        ∃ T_collapse : ℕ, tStar < T_collapse ∧
          ∀ t : ℕ, T_collapse ≤ t →
            dipCleanError s yStruct xiNoise eta tStar <
              dipCleanError s yStruct xiNoise eta t) ∧
    ((∀ t : ℕ, (1 - eta) ^ t + (1 - (1 - eta) ^ t) = 1) ∧
      (Real.sqrt delta + eps < 1 →
        ¬ ∃ t : ℕ, (1 - eta) ^ t ≤ Real.sqrt delta ∧ 1 - (1 - eta) ^ t ≤ eps) ∧
      resolventFilter tau lamLow / resolventFilter tau lamHigh ≤ kappa ∧
      (kappa ^ 2 < Real.log (1 / delta) / (2 * eps) →
        eps / (eta * resolventFilter tau lamHigh ^ 2) <
          Real.log (1 / delta) / (2 * eta * resolventFilter tau lamLow ^ 2))) := by
  have hsLow0 : 0 < sLow := lt_trans hsHigh0 hs_lt
  have hsHigh1 : sHigh ≤ 1 := le_trans hs_lt.le hsLow1
  have hdenL : 0 < 2 * eta * sLow ^ 2 := by positivity
  have hdenH : 0 < eta * sHigh ^ 2 := by positivity
  have hlog_pos : 0 < Real.log (1 / delta) := Real.log_pos ((one_lt_div hdelta0).mpr hdelta1)
  have hwin : tStruct delta eta sLow < tNoise eps eta sHigh := by
    have h1 : (tStruct delta eta sLow : ℝ) < Real.log (1 / delta) / (2 * eta * sLow ^ 2) + 1 :=
      Nat.ceil_lt_add_one (div_nonneg hlog_pos.le hdenL.le)
    have h2 : eps / (eta * sHigh ^ 2) < (tNoise eps eta sHigh : ℝ) + 1 :=
      Nat.lt_floor_add_one _
    have hltR : (tStruct delta eta sLow : ℝ) < (tNoise eps eta sHigh : ℝ) := by linarith
    exact Nat.cast_lt.mp hltR
  have hwindow : ∀ t ∈ Set.Ico (tStruct delta eta sLow) (tNoise eps eta sHigh),
      dipCleanError s yStruct xiNoise eta t ≤
        delta * spectralNormSq yStruct + eps ^ 2 * spectralNormSq xiNoise ∧
      dipCleanError s yStruct xiNoise eta t < spectralNormSq xiNoise := by
    intro t ht
    have hsig_le : (1 - eta * sLow ^ 2) ^ (2 * t) ≤ delta := by
      have hceil : Real.log (1 / delta) / (2 * eta * sLow ^ 2) ≤ (t : ℝ) :=
        (Nat.le_ceil _).trans (Nat.cast_le.mpr ht.1)
      have hmul : Real.log (1 / delta) ≤ (t : ℝ) * (2 * eta * sLow ^ 2) :=
        (div_le_iff₀ hdenL).mp hceil
      have hexp_arg : -(2 * (t : ℝ) * (eta * sLow ^ 2)) ≤ Real.log delta := by
        rw [one_div, Real.log_inv] at hmul; linarith
      have h1m : 1 - eta * sLow ^ 2 ≤ Real.exp (-(eta * sLow ^ 2)) := by
        linarith [Real.add_one_le_exp (-(eta * sLow ^ 2))]
      have hpow : (1 - eta * sLow ^ 2) ^ (2 * t) ≤ Real.exp (-(2 * (t : ℝ) * (eta * sLow ^ 2))) := by
        have hp := pow_le_pow_left₀ (by nlinarith) h1m (2 * t)
        have he : (Real.exp (-(eta * sLow ^ 2))) ^ (2 * t) =
            Real.exp (-(2 * (t : ℝ) * (eta * sLow ^ 2))) := by
          rw [← Real.exp_nat_mul]; congr 1; push_cast; ring
        rwa [he] at hp
      exact hpow.trans (by simpa [Real.exp_log hdelta0] using Real.exp_le_exp.mpr hexp_arg)
    have hnoise_le : (1 - (1 - eta * sHigh ^ 2) ^ t) ^ 2 ≤ eps ^ 2 := by
      have ht_le : (t : ℝ) ≤ eps / (eta * sHigh ^ 2) := by
        have hlt : (t : ℝ) + 1 ≤ (tNoise eps eta sHigh : ℝ) := by exact_mod_cast ht.2
        have hfl : (tNoise eps eta sHigh : ℝ) ≤ eps / (eta * sHigh ^ 2) :=
          Nat.floor_le (div_nonneg heps0.le hdenH.le)
        linarith
      have hbern := one_sub_one_sub_pow_le hdenH.le (by nlinarith) t
      have hlin : 1 - (1 - eta * sHigh ^ 2) ^ t ≤ eps :=
        hbern.2.trans ((le_div_iff₀ hdenH).mp ht_le)
      exact sq_le_sq' (by linarith [hbern.1]) hlin
    have hband := dipCleanError_twoBand_le isLow heta0.le heta1 hsLow0.le
      hsHigh0.le hsHigh1 hySupp hxiSupp hsLow hsHigh t
    have hnnY : 0 ≤ spectralNormSq yStruct := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hnnN : 0 ≤ spectralNormSq xiNoise := Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hle : dipCleanError s yStruct xiNoise eta t ≤
        delta * spectralNormSq yStruct + eps ^ 2 * spectralNormSq xiNoise := by
      nlinarith
    exact ⟨hle, lt_of_le_of_lt hle hgain⟩
  have htend : Tendsto (fun t : ℕ => dipCleanError s yStruct xiNoise eta t) atTop
      (nhds (spectralNormSq xiNoise)) := by
    unfold dipCleanError spectralNormSq
    refine tendsto_finsetSum Finset.univ fun k _ => ?_
    have hmode : Tendsto (fun t : ℕ => (1 - eta * s k ^ 2) ^ t) atTop (nhds 0) := by
      have hsk := hsPos k
      exact tendsto_pow_atTop_nhds_zero_of_lt_one (by nlinarith) (by nlinarith [sq_pos_of_pos hsk.1])
    have heq : (fun t : ℕ => (reconModeTraj eta (s k) (yStruct k + xiNoise k) 0 t - yStruct k) ^ 2) =
        fun t : ℕ => (xiNoise k - (1 - eta * s k ^ 2) ^ t * (yStruct k + xiNoise k)) ^ 2 := by
      ext t
      have hsub := reconModeTraj_sub_target eta (s k) (yStruct k + xiNoise k) 0 t
      congr 1; linarith
    rw [heq]
    have hlin : Tendsto (fun t : ℕ => xiNoise k - (1 - eta * s k ^ 2) ^ t * (yStruct k + xiNoise k))
        atTop (nhds (xiNoise k)) := by
      simpa using (tendsto_const_nhds.sub (hmode.mul_const (yStruct k + xiNoise k)))
    exact hlin.pow 2
  have hres_ratio : resolventFilter tau lamLow / resolventFilter tau lamHigh ≤ kappa := by
    have hdL : 0 < 1 + tau * lamLow := by nlinarith
    have hdH : 0 < 1 + tau * lamHigh := by nlinarith
    have hid : resolventFilter tau lamLow / resolventFilter tau lamHigh =
        (1 + tau * lamHigh) / (1 + tau * lamLow) := by
      unfold resolventFilter; field_simp [hdL.ne', hdH.ne']
    rw [hid, div_le_iff₀ hdL]
    have hmul : lamHigh ≤ kappa * lamLow := (div_le_iff₀ hlamLow).mp hkappa
    nlinarith
  refine ⟨⟨hwin, hwindow⟩, fun tStar htStar => ?_, fun t => by ring, ?_, hres_ratio, ?_⟩
  · have hgain_t := (hwindow tStar htStar).2
    have h0 : dipCleanError s yStruct xiNoise eta tStar <
        dipCleanError s yStruct xiNoise eta 0 := by
      have hzero : dipCleanError s yStruct xiNoise eta 0 = spectralNormSq yStruct := by
        unfold dipCleanError spectralNormSq
        refine Finset.sum_congr rfl fun k _ => by simp [reconModeTraj]
      rw [hzero]; exact lt_trans hgain_t hsnr
    obtain ⟨N, hN⟩ := Metric.tendsto_atTop.mp htend _ (sub_pos.mpr hgain_t)
    refine ⟨h0, htend, max N (tStar + 1), by omega, fun t ht => ?_⟩
    have hdist := hN t (le_trans (le_max_left _ _) ht)
    rw [Real.dist_eq, abs_lt] at hdist
    linarith
  · intro hsum ⟨t, hu1, hu2⟩
    linarith
  · intro hgap
    have hresL_pos : 0 < resolventFilter tau lamLow := div_pos one_pos (by nlinarith)
    have hresH_pos : 0 < resolventFilter tau lamHigh := div_pos one_pos (by nlinarith)
    have hsq : resolventFilter tau lamLow ^ 2 / resolventFilter tau lamHigh ^ 2 ≤ kappa ^ 2 := by
      rw [← div_pow]
      exact pow_le_pow_left₀ (div_nonneg hresL_pos.le hresH_pos.le) hres_ratio 2
    have hlt := lt_of_le_of_lt hsq hgap
    have hcross : 2 * eps * resolventFilter tau lamLow ^ 2 <
        Real.log (1 / delta) * resolventFilter tau lamHigh ^ 2 := by
      have h1 := (div_lt_div_iff₀ (sq_pos_of_pos hresH_pos) (by positivity : 0 < 2 * eps)).mp hlt
      linarith
    rw [div_lt_div_iff₀ (by positivity) (by positivity)]
    nlinarith

/-! ## Section 2: Multistage Async-SGD Transport (Theorem 6.2) -/

private lemma asyncTraj_transport_linear {F E : Type*}
    [AddCommGroup F] [Module ℝ F] [AddCommGroup E] [Module ℝ E]
    (η : ℕ → ℝ) (s : ℕ → ℕ) (M : F →ₗ[ℝ] E)
    (gn : ℕ → F → F) (gw : ℕ → E → E) (hgn : ∀ k φ, gw k (M φ) = M (gn k φ))
    (φ₀ : F) (t : ℕ) :
    asyncTraj gw η s (M φ₀) t = M (asyncTraj gn η s φ₀ t) := by
  induction t using Nat.strong_induction_on with
  | h t ih =>
    cases t with
    | zero => simp [asyncTraj]
    | succ k =>
      simp only [asyncTraj]
      rw [ih k (Nat.lt_succ_self k), ih (min (s k) k) (Nat.lt_succ_of_le (Nat.min_le_right _ _)),
        hgn, ← map_smul, ← map_sub]

/-- **Theorem 6.2 (Exact Multistage Async-SGD Transport: ReLU Isometric Chains & tanh/ReLU
Compatible Embeddings)**:
1. **ReLU-type isometric copy chains**: Under positive homogeneity (`max 0 (c * z) = c * max 0 z`
   for `c ≥ 0`) and any isometric linear copy-chain map `C : E₀ →ₗ[ℝ] E` (`∀ v, ‖C v‖ = ‖v‖`)
   with transported gradient `g_wide t (C φ) = C (g_narrow t φ)`:
   - `asyncTraj g_wide η s (C φ₀) t = C (asyncTraj g_narrow η s φ₀ t)` for all `t : ℕ`,
   - width-independent staleness norm `‖staleErr (g_wide t) (C φ_s) (C φ_t)‖ = ‖staleErr (g_narrow t) φ_s φ_t‖`,
   - mixed-stage confluence: if `θ₀ = C₁ φ₁ = C₂ φ₂`, the entire async trajectory stays in
     `Set.range C₁ ∩ Set.range C₂`.
2. **Activation-independent compatible embeddings (`tanh` and ReLU, without isometry)**: For any
   affine embedding `E(z) = L z + c₀` with coordinate-copy rate `R : E₀ →ₗ[ℝ] E₀` such that
   `g_wide t (E z) = L (R (g_narrow t z))` and dual gradient-lift pairing
   `⟪L a, g_wide t (E z)⟫ = ⟪a, g_narrow t z⟫`:
   - `asyncTraj g_wide η s (E z₀) t = E (asyncTraj (fun k z => R (g_narrow k z)) η s z₀ t)`,
   - both staleness errors and two-step SGD commutators lie strictly in `LinearMap.range L`,
   - exact dual adjoint pairing `⟪L a, staleErr (g_wide t) (E z_s) (E z_t)⟫ = ⟪a, staleErr (g_narrow t) z_s z_t⟫`. -/
theorem theorem_6_2_multistage_async_sgd_transport
    {E₀ E₁ E : Type*}
    [NormedAddCommGroup E₀] [InnerProductSpace ℝ E₀]
    [NormedAddCommGroup E₁] [InnerProductSpace ℝ E₁]
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (η : ℕ → ℝ) (s : ℕ → ℕ)
    -- Part (1): Isometric copy chains C, C₂
    (C : E₀ →ₗ[ℝ] E) (hC_iso : ∀ v : E₀, ‖C v‖ = ‖v‖)
    (g_narrow : ℕ → E₀ → E₀) (g_wide : ℕ → E → E)
    (hg_iso : ∀ k φ, g_wide k (C φ) = C (g_narrow k φ))
    (C₂ : E₁ →ₗ[ℝ] E) (g_narrow₂ : ℕ → E₁ → E₁)
    (hg_iso₂ : ∀ k φ, g_wide k (C₂ φ) = C₂ (g_narrow₂ k φ))
    -- Part (2): Activation-independent compatible embedding E(z) = L z + c₀
    (L : E₀ →ₗ[ℝ] E) (c₀ : E) (R : E₀ →ₗ[ℝ] E₀)
    (g_comp_narrow : ℕ → E₀ → E₀) (g_comp_wide : ℕ → E → E)
    (hg_comp : ∀ k z, g_comp_wide k (L z + c₀) = L (R (g_comp_narrow k z)))
    (hg_adj : ∀ k a z, @inner ℝ E _ (L a) (g_comp_wide k (L z + c₀)) =
      @inner ℝ E₀ _ a (g_comp_narrow k z)) :
    -- (1) ReLU positive homogeneity + isometric transport + width-independent staleness + confluence
    ((∀ c z : ℝ, 0 ≤ c → max 0 (c * z) = c * max 0 z) ∧
      (∀ φ₀ t, asyncTraj g_wide η s (C φ₀) t = C (asyncTraj g_narrow η s φ₀ t)) ∧
      (∀ k φ_s φ_t, ‖staleErr (g_wide k) (C φ_s) (C φ_t)‖ = ‖staleErr (g_narrow k) φ_s φ_t‖) ∧
      (∀ θ₀ φ₁ φ₂, θ₀ = C φ₁ → θ₀ = C₂ φ₂ →
        ∀ t, asyncTraj g_wide η s θ₀ t ∈ Set.range C ∧
             asyncTraj g_wide η s θ₀ t ∈ Set.range C₂)) ∧
    -- (2) Compatible embedding transport + range confinement + exact adjoint pairing
    ((∀ z₀ t, asyncTraj g_comp_wide η s (L z₀ + c₀) t =
        L (asyncTraj (fun k z => R (g_comp_narrow k z)) η s z₀ t) + c₀) ∧
      (∀ k z_s z_t, staleErr (g_comp_wide k) (L z_s + c₀) (L z_t + c₀) ∈ LinearMap.range L) ∧
      (∀ k₁ k₂ η₀ z, sgdComm (g_comp_wide k₁) (g_comp_wide k₂) η₀ (L z + c₀) ∈ LinearMap.range L) ∧
      (∀ k a z_s z_t,
        @inner ℝ E _ (L a) (staleErr (g_comp_wide k) (L z_s + c₀) (L z_t + c₀)) =
          @inner ℝ E₀ _ a (staleErr (g_comp_narrow k) z_s z_t))) := by
  have hcomp_traj : ∀ z₀ t, asyncTraj g_comp_wide η s (L z₀ + c₀) t =
      L (asyncTraj (fun k z => R (g_comp_narrow k z)) η s z₀ t) + c₀ := by
    intro z₀ t
    induction t using Nat.strong_induction_on with
    | h t ih =>
      cases t with
      | zero => simp [asyncTraj]
      | succ k =>
        simp only [asyncTraj]
        rw [ih k (Nat.lt_succ_self k), ih (min (s k) k) (Nat.lt_succ_of_le (Nat.min_le_right _ _)),
          hg_comp, map_sub, map_smul]
        abel
  refine ⟨⟨fun c z hc => by rw [mul_max_of_nonneg _ _ hc, mul_zero],
    asyncTraj_transport_linear η s C g_narrow g_wide hg_iso, ?_, ?_⟩,
    ⟨hcomp_traj, ?_, ?_, ?_⟩⟩
  · intro k φ_s φ_t
    simp only [staleErr, hg_iso, ← map_sub, hC_iso]
  · intro θ₀ φ₁ φ₂ h₁ h₂ t
    exact ⟨⟨asyncTraj g_narrow η s φ₁ t, by rw [h₁, asyncTraj_transport_linear η s C g_narrow g_wide hg_iso]⟩,
      ⟨asyncTraj g_narrow₂ η s φ₂ t, by rw [h₂, asyncTraj_transport_linear η s C₂ g_narrow₂ g_wide hg_iso₂]⟩⟩
  · intro k z_s z_t
    exact ⟨R (g_comp_narrow k z_s) - R (g_comp_narrow k z_t), by
      simp [staleErr, hg_comp, map_sub]⟩
  · intro k₁ k₂ η₀ z
    have hstep : ∀ k w, sgdStep (g_comp_wide k) η₀ (L w + c₀) =
        L (w - η₀ • R (g_comp_narrow k w)) + c₀ := fun k w => by
      simp only [sgdStep, hg_comp, map_sub, map_smul]; abel
    simp only [sgdComm, hstep]
    exact ⟨(z - η₀ • R (g_comp_narrow k₁ z) -
        η₀ • R (g_comp_narrow k₂ (z - η₀ • R (g_comp_narrow k₁ z)))) -
      (z - η₀ • R (g_comp_narrow k₂ z) -
        η₀ • R (g_comp_narrow k₁ (z - η₀ • R (g_comp_narrow k₂ z)))), by
      simp only [map_sub]; abel⟩
  · intro k a z_s z_t
    simp only [staleErr, inner_sub_right, hg_adj]

/-! ## Section 3: Directional Survival, Monotonicity, and Edible Staleness (Theorem 6.3) -/

/-- Binary Cross-Entropy scalar logit gradient `σ(z) - y`. -/
def bceGrad (y z : ℝ) : ℝ :=
  Real.sigmoid z - y

/-- Edible-band-filtered gradient keeping only bands with `0 < ⟪Π_k g_stale, Π_k g_curr⟫`. -/
def edibleGrad {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E) (g_stale g_curr : E) : E :=
  ∑ k : Fin (K + 1),
    if 0 < @inner ℝ E _ (bandProj U k g_stale) (bandProj U k g_curr) then
      bandProj U k g_stale
    else 0

private lemma starProjection_comp_of_le {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {M₀ M₁ : Submodule ℝ E} (h : M₀ ≤ M₁) (v : E) :
    M₀.starProjection (M₁.starProjection v) = M₀.starProjection v := by
  set w := v - M₁.starProjection v
  set p := M₀.starProjection w
  have horth : ∀ x ∈ M₀, @inner ℝ E _ w x = 0 :=
    fun x hx => M₁.starProjection_inner_eq_zero v x (h hx)
  have hzero : p = 0 := by
    have hmem := M₀.starProjection_apply_mem w
    have h1 := horth p hmem
    have h2 := M₀.starProjection_inner_eq_zero w p hmem
    have hself : @inner ℝ E _ p p = 0 := by
      have hid : @inner ℝ E _ p p = @inner ℝ E _ p w - @inner ℝ E _ p (w - p) := by
        rw [← inner_sub_right, sub_sub_cancel]
      rw [real_inner_comm] at h1 h2
      rw [hid, h1, h2, sub_zero]
    exact norm_eq_zero.mp (sq_eq_zero_iff.mp (by simpa [real_inner_self_eq_norm_sq] using hself))
  have hsub := map_sub M₀.starProjection v (M₁.starProjection v)
  change p = M₀.starProjection v - M₀.starProjection (M₁.starProjection v) at hsub
  rw [hzero] at hsub
  exact (sub_eq_zero.mp hsub.symm).symm

private lemma norm_starProjection_sq_le {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [FiniteDimensional ℝ E] (M : Submodule ℝ E) (v : E) :
    ‖M.starProjection v‖ ^ 2 ≤ ‖v‖ ^ 2 := by
  linarith [subspace_pythagoras M v, sq_nonneg ‖v - M.starProjection v‖]

private lemma bandProj_sum_eq {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E) (htop : U (Fin.last K) = ⊤) (v : E) :
    ∑ k : Fin (K + 1), bandProj U k v = v := by
  rw [bandProj_sum_eq_last U v, htop]
  exact Submodule.starProjection_eq_self_iff.mpr trivial

private lemma bandProj_inner_eq {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E) (hmono : Monotone U)
    (k : Fin (K + 1)) (u v : E) :
    @inner ℝ E _ (bandProj U k u) v = @inner ℝ E _ (bandProj U k u) (bandProj U k v) := by
  have hself : ∀ (M : Submodule ℝ E) (x y : E),
      @inner ℝ E _ (M.starProjection x) y = @inner ℝ E _ (M.starProjection x) (M.starProjection y) := by
    intro M x y
    have hy : y = M.starProjection y + (y - M.starProjection y) := by abel
    conv_lhs => rw [hy]
    rw [inner_add_right, ← real_inner_comm (M.starProjection x) (y - M.starProjection y),
      M.starProjection_inner_eq_zero y _ (M.starProjection_apply_mem x), add_zero]
  cases k using Fin.cases with
  | zero => exact hself (U 0) u v
  | succ m =>
    simp only [bandProj, Fin.cases_succ]
    have hle : U m.castSucc ≤ U m.succ := hmono (by change m.val ≤ m.val + 1; omega)
    have h1 := hself (U m.succ) u v
    have h2 := hself (U m.castSucc) u v
    have h3 : @inner ℝ E _ ((U m.succ).starProjection u) ((U m.castSucc).starProjection v) =
        @inner ℝ E _ ((U m.castSucc).starProjection u) ((U m.castSucc).starProjection v) := by
      rw [real_inner_comm, hself (U m.castSucc) v ((U m.succ).starProjection u),
        starProjection_comp_of_le hle, real_inner_comm]
    have h4 : @inner ℝ E _ ((U m.castSucc).starProjection u) ((U m.succ).starProjection v) =
        @inner ℝ E _ ((U m.castSucc).starProjection u) ((U m.castSucc).starProjection v) := by
      rw [hself (U m.castSucc) u ((U m.succ).starProjection v), starProjection_comp_of_le hle]
    rw [inner_sub_left, inner_sub_left, inner_sub_right, inner_sub_right, h1, h2, h3, h4]
    ring

/-- **Theorem 6.3 (Directional Survival, Commutator Identity, Multistage Monotonicity,
and Edible-Part Filtering)**:
1. **Directional survival & Binary CE sign persistence**:
   - `2 ⟪g_stale, g_curr⟫ = ‖g_curr‖² + ‖g_stale‖² - ‖g_stale - g_curr‖²`, so
     `‖g_stale - g_curr‖ < ‖g_curr‖ → 0 < ⟪g_stale, g_curr⟫`.
   - Under Binary CE, coherent labels `y ∈ {0, 1}` preserve `0 < bceGrad y z_s * bceGrad y z_t`,
     whereas balanced opposite labels collapse at `z = 0` to `(bceGrad 1 0 + bceGrad 0 0) / 2 = 0`.
2. **Finite-step SGD commutator = antisymmetrized staleness error**:
   `sgdComm g₁ g₂ η θ = η • (staleErr g₂ θ (sgdStep g₁ η θ) - staleErr g₁ θ (sgdStep g₂ η θ))`.
3. **Off-manifold multistage monotonicity**: For nested `M₀ ≤ M₁`,
   `‖P_{M₀}(Δ)‖² ≤ ‖P_{M₁}(Δ)‖² ≤ ‖Δ‖²`.
4. **Band-wise edible-part polarization & filtering**:
   - `⟪Π_k g_stale, Π_k g_curr⟫ = ‖Π_k ḡ‖² - (1/4) ‖Π_k Δ‖²`,
   - `⟪g_stale, g_curr⟫ ≤ ⟪edibleGrad U g_stale g_curr, g_curr⟫`, with strict inequality whenever
     any band is spoiled (`⟪Π_k g_stale, Π_k g_curr⟫ < 0`), and automatic projection into `U m`
     whenever all bands `j > m` satisfy `⟪Π_j g_stale, Π_j g_curr⟫ ≤ 0`. -/
theorem theorem_6_3_edible_staleness_and_monotonicity
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
    {K : ℕ} (U : Fin (K + 1) → Submodule ℝ E) (hmono : Monotone U) (htop : U (Fin.last K) = ⊤)
    (M₀ M₁ : Submodule ℝ E) (hM : M₀ ≤ M₁)
    (g_stale g_curr Δ : E) :
    -- (1) Directional survival + Binary CE sign persistence vs. shuffled collapse
    ((2 * @inner ℝ E _ g_stale g_curr =
        ‖g_curr‖ ^ 2 + ‖g_stale‖ ^ 2 - ‖g_stale - g_curr‖ ^ 2) ∧
      (‖g_stale - g_curr‖ < ‖g_curr‖ → 0 < @inner ℝ E _ g_stale g_curr) ∧
      (∀ y : ℝ, (y = 0 ∨ y = 1) → ∀ z_s z_t : ℝ, 0 < bceGrad y z_s * bceGrad y z_t) ∧
      ((bceGrad 1 0 + bceGrad 0 0) / 2 = 0)) ∧
    -- (2) Finite-step SGD commutator = antisymmetrized staleness error
    (∀ (g₁ g₂ : E → E) (η : ℝ) (θ : E),
      sgdComm g₁ g₂ η θ =
        η • (staleErr g₂ θ (sgdStep g₁ η θ) - staleErr g₁ θ (sgdStep g₂ η θ))) ∧
    -- (3) Off-manifold multistage monotonicity
    (‖M₀.starProjection Δ‖ ^ 2 ≤ ‖M₁.starProjection Δ‖ ^ 2 ∧
      ‖M₁.starProjection Δ‖ ^ 2 ≤ ‖Δ‖ ^ 2) ∧
    -- (4) Band-wise edible-part polarization & filtering
    ((∀ k : Fin (K + 1),
      @inner ℝ E _ (bandProj U k g_stale) (bandProj U k g_curr) =
        ‖bandProj U k ((1 / 2 : ℝ) • (g_stale + g_curr))‖ ^ 2 -
          (1 / 4 : ℝ) * ‖bandProj U k (g_stale - g_curr)‖ ^ 2) ∧
      (@inner ℝ E _ g_stale g_curr ≤ @inner ℝ E _ (edibleGrad U g_stale g_curr) g_curr) ∧
      ((∃ k : Fin (K + 1), @inner ℝ E _ (bandProj U k g_stale) (bandProj U k g_curr) < 0) →
        @inner ℝ E _ g_stale g_curr < @inner ℝ E _ (edibleGrad U g_stale g_curr) g_curr) ∧
      (∀ m : Fin (K + 1),
        (∀ j : Fin (K + 1), m < j →
          @inner ℝ E _ (bandProj U j g_stale) (bandProj U j g_curr) ≤ 0) →
        edibleGrad U g_stale g_curr ∈ U m)) := by
  have hpol : 2 * @inner ℝ E _ g_stale g_curr =
      ‖g_curr‖ ^ 2 + ‖g_stale‖ ^ 2 - ‖g_stale - g_curr‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq g_curr, ← real_inner_self_eq_norm_sq g_stale,
      ← real_inner_self_eq_norm_sq (g_stale - g_curr),
      inner_sub_left, inner_sub_right, inner_sub_right, real_inner_comm g_curr g_stale]
    ring
  have hmono_norm : ‖M₀.starProjection Δ‖ ^ 2 ≤ ‖M₁.starProjection Δ‖ ^ 2 ∧
      ‖M₁.starProjection Δ‖ ^ 2 ≤ ‖Δ‖ ^ 2 := by
    refine ⟨?_, norm_starProjection_sq_le M₁ Δ⟩
    rw [← starProjection_comp_of_le hM Δ]
    exact norm_starProjection_sq_le M₀ (M₁.starProjection Δ)
  have hband_pol : ∀ k : Fin (K + 1),
      @inner ℝ E _ (bandProj U k g_stale) (bandProj U k g_curr) =
        ‖bandProj U k ((1 / 2 : ℝ) • (g_stale + g_curr))‖ ^ 2 -
          (1 / 4 : ℝ) * ‖bandProj U k (g_stale - g_curr)‖ ^ 2 := by
    intro k
    have hlin : ∀ (a : ℝ) (u v : E),
        bandProj U k (a • (u + v)) = a • (bandProj U k u + bandProj U k v) ∧
        bandProj U k (u - v) = bandProj U k u - bandProj U k v := by
      intro a u v
      cases k using Fin.cases with
      | zero => simp [bandProj, map_smul, map_add, map_sub]
      | succ m =>
        simp only [bandProj, Fin.cases_succ, map_smul, map_add, map_sub]
        constructor <;> module
    rw [(hlin (1 / 2) g_stale g_curr).1, (hlin (1 / 2) g_stale g_curr).2,
      norm_smul, Real.norm_eq_abs, abs_of_nonneg (by norm_num), mul_pow,
      ← real_inner_self_eq_norm_sq, ← real_inner_self_eq_norm_sq,
      inner_add_left, inner_add_right, inner_add_right,
      inner_sub_left, inner_sub_right, inner_sub_right,
      real_inner_comm (bandProj U k g_curr) (bandProj U k g_stale)]
    ring
  have hdiff : @inner ℝ E _ (edibleGrad U g_stale g_curr) g_curr - @inner ℝ E _ g_stale g_curr =
      ∑ k : Fin (K + 1),
        if 0 < @inner ℝ E _ (bandProj U k g_stale) (bandProj U k g_curr) then 0
        else -@inner ℝ E _ (bandProj U k g_stale) (bandProj U k g_curr) := by
    have hed : @inner ℝ E _ (edibleGrad U g_stale g_curr) g_curr =
        ∑ k : Fin (K + 1),
          if 0 < @inner ℝ E _ (bandProj U k g_stale) (bandProj U k g_curr) then
            @inner ℝ E _ (bandProj U k g_stale) (bandProj U k g_curr)
          else 0 := by
      unfold edibleGrad
      rw [sum_inner]
      refine Finset.sum_congr rfl fun k _ => ?_
      split_ifs
      · exact bandProj_inner_eq U hmono k g_stale g_curr
      · exact inner_zero_left _
    have hnaive : @inner ℝ E _ g_stale g_curr =
        ∑ k : Fin (K + 1), @inner ℝ E _ (bandProj U k g_stale) (bandProj U k g_curr) := by
      conv_lhs => rw [← bandProj_sum_eq U htop g_stale]
      rw [sum_inner]
      exact Finset.sum_congr rfl fun k _ => bandProj_inner_eq U hmono k g_stale g_curr
    rw [hed, hnaive, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    split_ifs <;> ring
  have hterm_nn : ∀ k : Fin (K + 1),
      0 ≤ if 0 < @inner ℝ E _ (bandProj U k g_stale) (bandProj U k g_curr) then 0
          else -@inner ℝ E _ (bandProj U k g_stale) (bandProj U k g_curr) := by
    intro k; split_ifs <;> linarith
  refine ⟨⟨hpol, ?_, ?_, ?_⟩, ?_, hmono_norm, hband_pol, ?_, ?_, ?_⟩
  · intro hlt
    have hsq : ‖g_stale - g_curr‖ ^ 2 < ‖g_curr‖ ^ 2 :=
      pow_lt_pow_left₀ hlt (norm_nonneg _) (by decide)
    linarith [sq_nonneg ‖g_stale‖]
  · intro y hy z_s z_t
    have hpos : ∀ z : ℝ, 0 < Real.sigmoid z := fun z => Real.sigmoid_pos z
    have hlt1 : ∀ z : ℝ, Real.sigmoid z < 1 := fun z => Real.sigmoid_lt_one z
    rcases hy with rfl | rfl
    · simp only [bceGrad, sub_zero]; exact mul_pos (hpos z_s) (hpos z_t)
    · simp only [bceGrad]
      exact mul_pos_of_neg_of_neg (by linarith [hlt1 z_s]) (by linarith [hlt1 z_t])
  · simp [bceGrad, Real.sigmoid_zero]; norm_num
  · intro g₁ g₂ η θ
    simp only [sgdComm, sgdStep, staleErr]
    module
  · have hnn : 0 ≤ @inner ℝ E _ (edibleGrad U g_stale g_curr) g_curr -
        @inner ℝ E _ g_stale g_curr := by
      rw [hdiff]; exact Finset.sum_nonneg fun k _ => hterm_nn k
    linarith
  · rintro ⟨k, hk⟩
    have hnot : ¬ (0 < @inner ℝ E _ (bandProj U k g_stale) (bandProj U k g_curr)) := not_lt.mpr hk.le
    have hsingle := Finset.single_le_sum (fun j _ => hterm_nn j) (Finset.mem_univ k)
    simp only [hnot, ↓reduceIte] at hsingle
    linarith
  · intro m hm
    unfold edibleGrad
    refine Submodule.sum_mem (U m) fun k _ => ?_
    by_cases hmk : m < k
    · rw [ite_eq_right (not_lt.mpr (hm k hmk))]; exact (U m).zero_mem
    · split_ifs
      · exact hmono (le_of_not_gt hmk) (bandProj_mem U hmono k g_stale)
      · exact (U m).zero_mem

/-! ## Section 4: Kronecker-Valley RLCT and Static–Dynamic Ordering (Theorem 6.4) -/

/-- Kronecker symmetry-fixed subspace for a copy block `B : Finset (Fin N)`: vectors whose
coordinates are constant on `B`. -/
def blockFixSubmodule {N : ℕ} (B : Finset (Fin N)) :
    Submodule ℝ (EuclideanSpace ℝ (Fin N)) where
  carrier := { v | ∀ i ∈ B, ∀ j ∈ B, v i = v j }
  zero_mem' _ _ _ _ := rfl
  add_mem' {u v} hu hv i hi j hj := by simp [hu i hi j hj, hv i hi j hj]
  smul_mem' c {u} hu i hi j hj := by simp [hu i hi j hj]

/-- Empirical Fisher information operator `G = ∑_s w_s (s_s ⊗ s_s)` on `ℝ^N`. -/
def empiricalFisherOp {N K : ℕ} (w : Fin K → ℝ)
    (scores : Fin K → EuclideanSpace ℝ (Fin N)) :
    EuclideanSpace ℝ (Fin N) →ₗ[ℝ] EuclideanSpace ℝ (Fin N) where
  toFun v := ∑ s : Fin K, (w s * @inner ℝ (EuclideanSpace ℝ (Fin N)) _ (scores s) v) • scores s
  map_add' u v := by simp only [inner_add_right, mul_add, add_smul, Finset.sum_add_distrib]
  map_smul' c v := by
    simp only [RingHom.id_apply, inner_smul_right, Finset.smul_sum]
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [smul_smul]; congr 1; ring

/-- Regular `d`-dimensional local Laplace free energy `F_n^{reg}(d, R) = -log (∫_{-R}^R e^{-n t²} dt)^d`. -/
def regularQuadFreeEnergy (d : ℕ) (R n : ℝ) : ℝ :=
  -Real.log ((∫ t in (-R)..R, Real.exp (-n * t ^ 2)) ^ d)

private lemma integral_gauss_bounds {R n : ℝ} (hR : 0 < R) (hn : 0 < n) (hRn : 1 ≤ n * R ^ 2) :
    2 * Real.exp (-1) * n ^ (-(1 : ℝ) / 2) ≤ ∫ t in (-R)..R, Real.exp (-n * t ^ 2) ∧
    ∫ t in (-R)..R, Real.exp (-n * t ^ 2) ≤ 2 * (1 + Real.exp (-1)) * n ^ (-(1 : ℝ) / 2) := by
  let α : ℝ := n ^ (-(1 : ℝ) / 2)
  have hα_pos : 0 < α := Real.rpow_pos_of_pos hn _
  have hα_sq : α ^ 2 = n⁻¹ := by
    change (n ^ (-(1 : ℝ) / 2)) ^ 2 = n⁻¹
    rw [← Real.rpow_natCast, ← Real.rpow_mul hn.le]
    norm_num [Real.rpow_neg_one]
  have hα_le_R : α ≤ R := by
    have hsq : α ^ 2 ≤ R ^ 2 := by rw [hα_sq, inv_eq_one_div, div_le_iff₀ hn]; linarith
    exact le_of_pow_le_pow_left₀ (by decide) hR.le hsq
  have hn_α : n * α ^ 2 = 1 := by rw [hα_sq, mul_inv_cancel₀ hn.ne']
  have hcont : Continuous (fun t : ℝ => Real.exp (-n * t ^ 2)) :=
    Real.continuous_exp.comp (continuous_const.mul (continuous_pow 2))
  have hhalf : ∫ t in (-R)..R, Real.exp (-n * t ^ 2) =
      2 * ∫ t in (0 : ℝ)..R, Real.exp (-n * t ^ 2) := by
    have hleft : ∫ t in (-R)..(0 : ℝ), Real.exp (-n * t ^ 2) =
        ∫ t in (0 : ℝ)..R, Real.exp (-n * t ^ 2) := by
      have hcomp := intervalIntegral.integral_comp_neg (fun t : ℝ => Real.exp (-n * t ^ 2))
        (a := (-R)) (b := (0 : ℝ))
      simp only [neg_zero, neg_neg, neg_sq] at hcomp
      linarith
    have hsplit := intervalIntegral.integral_add_adjacent_intervals
      (hcont.intervalIntegrable (μ := volume) (-R) 0) (hcont.intervalIntegrable (μ := volume) 0 R)
    linarith
  have hi0 := hcont.intervalIntegrable (μ := volume) 0 α
  have hi1 := hcont.intervalIntegrable (μ := volume) α R
  have hsplit := intervalIntegral.integral_add_adjacent_intervals hi0 hi1
  have hlow0 : α * Real.exp (-1) ≤ ∫ t in (0 : ℝ)..α, Real.exp (-n * t ^ 2) := by
    have hpt : ∀ t ∈ Set.Icc (0 : ℝ) α, Real.exp (-1) ≤ Real.exp (-n * t ^ 2) := fun t ht =>
      Real.exp_le_exp.mpr (by nlinarith [pow_le_pow_left₀ ht.1 ht.2 2])
    have hm := intervalIntegral.integral_mono_on hα_pos.le intervalIntegrable_const hi0 hpt
    simpa [intervalIntegral.integral_const, smul_eq_mul, mul_comm] using hm
  have hnn1 : 0 ≤ ∫ t in α..R, Real.exp (-n * t ^ 2) :=
    intervalIntegral.integral_nonneg hα_le_R fun _ _ => (Real.exp_pos _).le
  have hup0 : ∫ t in (0 : ℝ)..α, Real.exp (-n * t ^ 2) ≤ α := by
    have hpt : ∀ t ∈ Set.Icc (0 : ℝ) α, Real.exp (-n * t ^ 2) ≤ (1 : ℝ) := fun t _ => by
      simpa using Real.exp_le_exp.mpr (by nlinarith [sq_nonneg t] : -n * t ^ 2 ≤ 0)
    have hm := intervalIntegral.integral_mono_on hα_pos.le hi0 intervalIntegrable_const hpt
    simpa [intervalIntegral.integral_const, smul_eq_mul] using hm
  have hup1 : ∫ t in α..R, Real.exp (-n * t ^ 2) ≤ α * Real.exp (-1) := by
    have hcont_e : Continuous (fun t : ℝ => Real.exp (-α⁻¹ * t)) :=
      Real.continuous_exp.comp (continuous_const.mul continuous_id)
    have hm := intervalIntegral.integral_mono_on hα_le_R hi1 (hcont_e.intervalIntegrable α R)
      fun t ht => by
        rw [Real.exp_le_exp]
        have h1 : 1 ≤ α⁻¹ * t := by
          rw [← inv_mul_cancel₀ hα_pos.ne']
          exact mul_le_mul_of_nonneg_left ht.1 (inv_nonneg.mpr hα_pos.le)
        have h2 : α⁻¹ * t ≤ (α⁻¹ * t) ^ 2 := by nlinarith
        have h3 : (α⁻¹ * t) ^ 2 = n * t ^ 2 := by rw [mul_pow, inv_pow, hα_sq, inv_inv]
        linarith
    have hderiv : ∀ t ∈ Set.uIcc α R,
        HasDerivAt (fun s : ℝ => -α * Real.exp (-α⁻¹ * s)) (Real.exp (-α⁻¹ * t)) t := by
      intro t _
      have hl : HasDerivAt (fun s : ℝ => -α⁻¹ * s) (-α⁻¹) t := by
        simpa using (hasDerivAt_id t).const_mul (-α⁻¹)
      convert (hl.exp).const_mul (-α) using 1
      field_simp [hα_pos.ne']
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv (hcont_e.intervalIntegrable α R)] at hm
    have hsimp : -α⁻¹ * α = -1 := by field_simp [hα_pos.ne']
    rw [hsimp] at hm
    linarith [mul_nonneg hα_pos.le (Real.exp_pos (-α⁻¹ * R)).le]
  rw [hhalf]
  change 2 * Real.exp (-1) * α ≤ 2 * ∫ t in (0 : ℝ)..R, Real.exp (-n * t ^ 2) ∧
    2 * ∫ t in (0 : ℝ)..R, Real.exp (-n * t ^ 2) ≤ 2 * (1 + Real.exp (-1)) * α
  exact ⟨by linarith, by linarith⟩

private lemma regularQuadFreeEnergy_bounds (d : ℕ) {R n : ℝ}
    (hR : 0 < R) (hn : 0 < n) (hRn : 1 ≤ n * R ^ 2) :
    ((d : ℝ) / 2) * Real.log n - (d : ℝ) * Real.log (2 * (1 + Real.exp (-1))) ≤
      regularQuadFreeEnergy d R n ∧
    regularQuadFreeEnergy d R n ≤
      ((d : ℝ) / 2) * Real.log n + (d : ℝ) * (1 - Real.log 2) := by
  have h1 := integral_gauss_bounds hR hn hRn
  have hI_pos : 0 < ∫ t in (-R)..R, Real.exp (-n * t ^ 2) :=
    lt_of_lt_of_le (by positivity) h1.1
  have hlog_lo : Real.log (2 * Real.exp (-1) * n ^ (-(1 : ℝ) / 2)) ≤
      Real.log (∫ t in (-R)..R, Real.exp (-n * t ^ 2)) :=
    Real.log_le_log (by positivity) h1.1
  have hlog_hi : Real.log (∫ t in (-R)..R, Real.exp (-n * t ^ 2)) ≤
      Real.log (2 * (1 + Real.exp (-1)) * n ^ (-(1 : ℝ) / 2)) :=
    Real.log_le_log hI_pos h1.2
  rw [Real.log_mul (by positivity) (Real.rpow_pos_of_pos hn _).ne',
    Real.log_mul two_pos.ne' (Real.exp_pos _).ne', Real.log_exp, Real.log_rpow hn] at hlog_lo
  rw [Real.log_mul (by positivity) (Real.rpow_pos_of_pos hn _).ne', Real.log_rpow hn] at hlog_hi
  unfold regularQuadFreeEnergy
  rw [Real.log_pow]
  have hd_nn : (0 : ℝ) ≤ d := Nat.cast_nonneg d
  constructor
  · have := mul_le_mul_of_nonneg_left hlog_hi hd_nn; linarith
  · have := mul_le_mul_of_nonneg_left hlog_lo hd_nn; linarith

private lemma blockFix_orth_finrank_ge {N : ℕ} (B : Finset (Fin N)) :
    B.card - 1 ≤ Module.finrank ℝ (blockFixSubmodule B)ᗮ := by
  let S : Submodule ℝ (EuclideanSpace ℝ (Fin N)) :=
    { carrier := { u | ∀ j, j ∉ B → u j = 0 }
      zero_mem' := fun _ _ => rfl
      add_mem' := fun {u v} hu hv j hj => by simp [hu j hj, hv j hj]
      smul_mem' := fun c {u} hu j hj => by simp [hu j hj] }
  let sumFun : S →ₗ[ℝ] ℝ :=
    { toFun := fun u => ∑ j ∈ B, u.1 j
      map_add' := fun u v => by simp [Finset.sum_add_distrib]
      map_smul' := fun c u => by simp [← Finset.mul_sum] }
  let e : (B → ℝ) ≃ₗ[ℝ] S :=
    { toFun := fun f => ⟨WithLp.toLp 2 (fun j => if hj : j ∈ B then f ⟨j, hj⟩ else 0),
        fun j hj => by simp [hj]⟩
      invFun := fun u j => u.1 j.1
      left_inv := fun f => by ext j; simp [j.2]
      right_inv := fun u => by
        ext j
        by_cases hj : j ∈ B
        · simp [hj]
        · simp [hj, u.2 j hj]
      map_add' := fun f g => by ext j; by_cases hj : j ∈ B <;> simp [hj]
      map_smul' := fun c f => by ext j; by_cases hj : j ∈ B <;> simp [hj] }
  have hS_dim : Module.finrank ℝ S = B.card := by
    rw [← e.finrank_eq, Module.finrank_fintype_fun_eq_card ℝ, Fintype.card_coe]
  have hrank := LinearMap.finrank_range_add_finrank_ker sumFun
  have hrange_le : Module.finrank ℝ (LinearMap.range sumFun) ≤ 1 := by
    simpa [Module.finrank_self] using Submodule.finrank_le (LinearMap.range sumFun)
  have hker_ge : B.card - 1 ≤ Module.finrank ℝ (LinearMap.ker sumFun) := by omega
  let emb : LinearMap.ker sumFun →ₗ[ℝ] EuclideanSpace ℝ (Fin N) :=
    S.subtype.comp (LinearMap.ker sumFun).subtype
  have hemb_inj : Function.Injective emb :=
    S.injective_subtype.comp (LinearMap.ker sumFun).injective_subtype
  have hrange_orth : LinearMap.range emb ≤ (blockFixSubmodule B)ᗮ := by
    rintro _ ⟨⟨u, hu⟩, rfl⟩
    rw [Submodule.mem_orthogonal]
    intro v hv
    rw [PiLp.inner_apply]
    change (∑ j : Fin N, @inner ℝ ℝ _ (v j) (u.1 j)) = 0
    by_cases hne : B.Nonempty
    · obtain ⟨j₀, hj₀⟩ := hne
      have hsum : (∑ j : Fin N, @inner ℝ ℝ _ (v j) (u.1 j)) =
          ∑ j ∈ B, u.1 j * v j₀ := by
        rw [← Finset.sum_subset (Finset.subset_univ B)]
        · refine Finset.sum_congr rfl fun j hj => ?_
          change u.1 j * v j = u.1 j * v j₀
          rw [hv j hj j₀ hj₀]
        · intro j _ hjB
          change u.1 j * v j = 0
          rw [u.2 j hjB, zero_mul]
      have hsum0 : ∑ j ∈ B, u.1 j = 0 := LinearMap.mem_ker.mp hu
      rw [hsum, ← Finset.sum_mul, hsum0, zero_mul]
    · rw [Finset.not_nonempty_iff_eq_empty] at hne
      subst hne
      refine Finset.sum_eq_zero fun j _ => ?_
      change u.1 j * v j = 0
      rw [u.2 j (Finset.notMem_empty j), zero_mul]
  have h1 := LinearMap.finrank_range_of_inj hemb_inj
  have h2 := Submodule.finrank_mono hrange_orth
  omega

/-- **Theorem 6.4 (Kronecker-Valley RLCT and Static–Dynamic Valley-Ordering Alignment)**:
1. **(A) Static singular-learning geometry**:
   - On an `m`-unit Kronecker copy block `B` (`|B| = m`), any empirical Fisher operator `G` whose
     scores lie in `blockFixSubmodule B` satisfies `(blockFixSubmodule B)ᗮ ≤ ker G` and
     `B.card - 1 ≤ dim (ker G)`, yielding strict singular RLCT compression `r / 2 < N / 2`
     for `r := dim (range G)` whenever `2 ≤ B.card`.
   - Non-realizable coarse valley phase transition: if `F₁(n) = -log Z₁(n)` with
     `Z₁(n) ≤ M₁ exp(-n K₀₁)` (`K₀₁ > 0`) while `F₂(n) ≤ λ₂ log n + C₂`, there exists
     `n_unlock ≥ 1` such that `F₂(n) < F₁(n)` for all `n ≥ n_unlock`.
2. **(B) Static–dynamic order alignment**: On nested Kronecker valleys `π₂ < π₁`
   (`F_{π₁} < F_{π₂}` with effective dimensions `d₁ < d₂`):
   - Static Bayesian `n`-ordering: `λ₁ = d₁ / 2 < d₂ / 2 = λ₂`, and there exists
     `n₀ ≥ max 3 (1 / R²)` such that `regularQuadFreeEnergy d₁ R n < regularQuadFreeEnergy d₂ R n`
     for all `n ≥ n₀`.
   - Dynamic finite-step SGD `t`-ordering: for `0 < g₂ < g₁`,
     `crossingTime M₀ η g₁ ≤ crossingTime M₀ η g₂`, with strict inequality whenever
     `η g₁ g₂ ≤ M₀ (g₁ - g₂)`. -/
theorem theorem_6_4_kronecker_rlct_and_valley_ordering
    {N K : ℕ} (B : Finset (Fin N)) (w : Fin K → ℝ)
    (scores : Fin K → EuclideanSpace ℝ (Fin N))
    (hscores : ∀ s, scores s ∈ blockFixSubmodule B)
    -- Non-realizable coarse-valley phase transition parameters
    {K₀₁ M₁ lam₂ C₂ : ℝ} (hK : 0 < K₀₁) (hM₁ : 0 < M₁) (hlam₂ : 0 ≤ lam₂)
    (Z₁ F₁ F₂ : ℝ → ℝ)
    (hZ₁_pos : ∀ n : ℝ, 1 ≤ n → 0 < Z₁ n)
    (hZ₁_bd : ∀ n : ℝ, 1 ≤ n → Z₁ n ≤ M₁ * Real.exp (-n * K₀₁))
    (hF₁_def : ∀ n : ℝ, F₁ n = -Real.log (Z₁ n))
    (hF₂_bd : ∀ n : ℝ, 1 ≤ n → F₂ n ≤ lam₂ * Real.log n + C₂)
    -- Nested Kronecker valleys π₂ < π₁
    {ι V : Type*} [Fintype ι] [AddCommGroup V] [Module ℝ V] [FiniteDimensional ℝ V] [Nontrivial V]
    {π₁ π₂ : Setoid ι} (hle : π₂ ≤ π₁) (hnle : ¬ π₁ ≤ π₂)
    {M₀ η g₁ g₂ R : ℝ} (hM₀ : 0 < M₀) (hη : 0 < η) (hg₂ : 0 < g₂) (hg12 : g₂ < g₁)
    (hR : 0 < R) :
    let G := empiricalFisherOp w scores
    let d₁ := Module.finrank ℝ (stratumSubmodule π₁ : Submodule ℝ (ι → V))
    let d₂ := Module.finrank ℝ (stratumSubmodule π₂ : Submodule ℝ (ι → V))
    -- (A) Fisher nullspace dim ≥ m - 1, RLCT upper bound r/2 < N/2, and phase transition
    (((blockFixSubmodule B)ᗮ ≤ LinearMap.ker G ∧
      B.card - 1 ≤ Module.finrank ℝ (LinearMap.ker G) ∧
      (2 ≤ B.card → (Module.finrank ℝ (LinearMap.range G) : ℝ) / 2 < (N : ℝ) / 2)) ∧
      (∃ n_unlock : ℝ, 1 ≤ n_unlock ∧ ∀ n : ℝ, n_unlock ≤ n → F₂ n < F₁ n)) ∧
    -- (B) Static Bayesian (n) and dynamic SGD (t) valley-ordering alignment
    ((d₁ < d₂ ∧ (d₁ : ℝ) / 2 < (d₂ : ℝ) / 2) ∧
      (∃ n₀ : ℝ, max 3 (1 / R ^ 2) ≤ n₀ ∧ ∀ n : ℝ, n₀ ≤ n →
        regularQuadFreeEnergy d₁ R n < regularQuadFreeEnergy d₂ R n) ∧
      (crossingTime M₀ η g₁ ≤ crossingTime M₀ η g₂ ∧
        (η * g₁ * g₂ ≤ M₀ * (g₁ - g₂) → crossingTime M₀ η g₁ < crossingTime M₀ η g₂))) := by
  classical
  intro G d₁ d₂
  -- Part (A1): Fisher nullspace & RLCT compression
  have horth_ker : (blockFixSubmodule B)ᗮ ≤ LinearMap.ker G := by
    intro v hv
    rw [LinearMap.mem_ker]
    change (∑ s : Fin K, (w s * @inner ℝ (EuclideanSpace ℝ (Fin N)) _ (scores s) v) • scores s) = 0
    refine Finset.sum_eq_zero fun s _ => ?_
    have hz := (Submodule.mem_orthogonal (blockFixSubmodule B) v).mp hv (scores s) (hscores s)
    rw [hz, mul_zero, zero_smul]
  have hker_ge : B.card - 1 ≤ Module.finrank ℝ (LinearMap.ker G) :=
    (blockFix_orth_finrank_ge B).trans (Submodule.finrank_mono horth_ker)
  have hrlct_lt : 2 ≤ B.card → (Module.finrank ℝ (LinearMap.range G) : ℝ) / 2 < (N : ℝ) / 2 := by
    intro hB2
    have hrank := LinearMap.finrank_range_add_finrank_ker G
    rw [finrank_euclideanSpace_fin] at hrank
    have hlt : Module.finrank ℝ (LinearMap.range G) < N := by omega
    have hltR : (Module.finrank ℝ (LinearMap.range G) : ℝ) < (N : ℝ) := Nat.cast_lt.mpr hlt
    linarith
  -- Part (A2): Non-realizable coarse valley phase transition
  have hphase : ∃ n_unlock : ℝ, 1 ≤ n_unlock ∧ ∀ n : ℝ, n_unlock ≤ n → F₂ n < F₁ n := by
    let δ : ℝ := K₀₁ / (2 * (lam₂ + 1))
    have hδ_pos : 0 < δ := by dsimp [δ]; positivity
    let K_err : ℝ := max 0 (lam₂ * (-1 - Real.log δ))
    let C_tot : ℝ := max 0 (C₂ + Real.log M₁ + K_err)
    refine ⟨max 1 (2 * (C_tot + 1) / K₀₁), le_max_left _ _, fun n hn => ?_⟩
    have hn1 : 1 ≤ n := le_trans (le_max_left _ _) hn
    have hn_pos : 0 < n := by linarith
    have hlin_ge : C_tot + 1 ≤ (K₀₁ / 2) * n := by
      have h1 := mul_le_mul_of_nonneg_left (le_trans (le_max_right _ _) hn) (by linarith : 0 ≤ K₀₁ / 2)
      have hs : (K₀₁ / 2) * (2 * (C_tot + 1) / K₀₁) = C_tot + 1 := by field_simp [hK.ne']
      linarith
    have hlog_bd : Real.log n ≤ δ * n - 1 - Real.log δ := by
      have h1 := Real.log_le_sub_one_of_pos (mul_pos hδ_pos hn_pos)
      rw [Real.log_mul hδ_pos.ne' hn_pos.ne'] at h1; linarith
    have hlam_bd : lam₂ * Real.log n ≤ (K₀₁ / 2) * n + K_err := by
      have h1 := mul_le_mul_of_nonneg_left hlog_bd hlam₂
      have h2 : lam₂ * (δ * n) ≤ (lam₂ + 1) * (δ * n) :=
        mul_le_mul_of_nonneg_right (by linarith) (mul_nonneg hδ_pos.le hn_pos.le)
      have h3 : (lam₂ + 1) * (δ * n) = (K₀₁ / 2) * n := by
        dsimp [δ]; field_simp [(by linarith : lam₂ + 1 ≠ 0)]
      have h4 : lam₂ * (-1 - Real.log δ) ≤ K_err := le_max_right _ _
      linarith [show lam₂ * (δ * n - 1 - Real.log δ) =
        lam₂ * (δ * n) + lam₂ * (-1 - Real.log δ) by ring]
    have hZ_log := Real.log_le_log (hZ₁_pos n hn1) (hZ₁_bd n hn1)
    rw [Real.log_mul hM₁.ne' (Real.exp_pos _).ne', Real.log_exp] at hZ_log
    have hF₁_low : n * K₀₁ - Real.log M₁ ≤ F₁ n := by rw [hF₁_def n]; linarith
    have hF₂_high := hF₂_bd n hn1
    have hC_le : C₂ + Real.log M₁ + K_err ≤ C_tot := le_max_right _ _
    linarith
  -- Part (B1): Strict dimension ordering d₁ < d₂
  have hsub : (stratumSubmodule π₁ : Submodule ℝ (ι → V)) < stratumSubmodule π₂ := by
    refine lt_of_le_of_ne (fun θ hθ i j hij => hθ i j (hle hij)) ?_
    intro heq
    apply hnle
    intro i j hij
    by_contra hnot
    obtain ⟨v₀, hv₀⟩ := exists_ne (0 : V)
    let θ : ι → V := fun k => if π₂.r k i then v₀ else 0
    have hθ2 : θ ∈ (stratumSubmodule π₂ : Submodule ℝ (ι → V)) := by
      intro a b hab
      dsimp [θ]
      by_cases ha : π₂.r a i
      · simp [ha, π₂.trans (π₂.symm hab) ha]
      · have hb : ¬ π₂.r b i := fun hb => ha (π₂.trans hab hb)
        simp [ha, hb]
    have hval := (heq ▸ hθ2) i j hij
    have hnj : ¬ π₂.r j i := fun hji => hnot (π₂.symm hji)
    simp [θ, hnj] at hval
    exact hv₀ hval
  have hd : d₁ < d₂ := by
    refine lt_of_le_of_ne (Submodule.finrank_mono hsub.le) fun hfin =>
      hsub.ne (Submodule.eq_of_le_of_finrank_eq hsub.le hfin)
  have hlam : (d₁ : ℝ) / 2 < (d₂ : ℝ) / 2 := by
    have : (d₁ : ℝ) < (d₂ : ℝ) := Nat.cast_lt.mpr hd
    linarith
  -- Part (B2): Static Bayesian n-ordering
  have hbayes : ∃ n₀ : ℝ, max 3 (1 / R ^ 2) ≤ n₀ ∧ ∀ n : ℝ, n₀ ≤ n →
      regularQuadFreeEnergy d₁ R n < regularQuadFreeEnergy d₂ R n := by
    let C₁ : ℝ := (d₁ : ℝ) * (1 - Real.log 2)
    let C₂' : ℝ := (d₂ : ℝ) * Real.log (2 * (1 + Real.exp (-1)))
    let A_thr : ℝ := 2 * (max 0 (C₁ + C₂') + 1) / ((d₂ : ℝ) / 2 - (d₁ : ℝ) / 2)
    refine ⟨max (max 3 (1 / R ^ 2)) (Real.exp A_thr), le_max_left _ _, fun n hn => ?_⟩
    have hn_left : max 3 (1 / R ^ 2) ≤ n := le_trans (le_max_left _ _) hn
    have hn3 : 3 ≤ n := le_trans (le_max_left _ _) hn_left
    have hRn : 1 ≤ n * R ^ 2 := (div_le_iff₀ (pow_pos hR 2)).mp (le_trans (le_max_right _ _) hn_left)
    have hn_pos : 0 < n := by linarith
    have hreg1 := regularQuadFreeEnergy_bounds d₁ hR hn_pos hRn
    have hreg2 := regularQuadFreeEnergy_bounds d₂ hR hn_pos hRn
    have hlog_ge : A_thr ≤ Real.log n := by
      have h := Real.log_le_log (Real.exp_pos A_thr) (le_trans (le_max_right _ _) hn)
      rwa [Real.log_exp] at h
    have hgap : max 0 (C₁ + C₂') + 1 ≤ ((d₂ : ℝ) / 2 - (d₁ : ℝ) / 2) * Real.log n := by
      have h1 := mul_le_mul_of_nonneg_left hlog_ge (by linarith : 0 ≤ (d₂ : ℝ) / 2 - (d₁ : ℝ) / 2)
      have hs : ((d₂ : ℝ) / 2 - (d₁ : ℝ) / 2) * A_thr = 2 * (max 0 (C₁ + C₂') + 1) := by
        dsimp [A_thr]; field_simp [(by linarith : (d₂ : ℝ) - (d₁ : ℝ) ≠ 0)]
      linarith [le_max_left (0 : ℝ) (C₁ + C₂')]
    have hC_le : C₁ + C₂' ≤ max 0 (C₁ + C₂') := le_max_right _ _
    linarith [hreg1.2, hreg2.1]
  -- Part (B3): Dynamic finite-step SGD t-ordering
  have hsgd : crossingTime M₀ η g₁ ≤ crossingTime M₀ η g₂ ∧
      (η * g₁ * g₂ ≤ M₀ * (g₁ - g₂) → crossingTime M₀ η g₁ < crossingTime M₀ η g₂) := by
    have hg₁ : 0 < g₁ := lt_trans hg₂ hg12
    have hdiv_le : M₀ / (η * g₁) ≤ M₀ / (η * g₂) :=
      div_le_div_of_nonneg_left hM₀.le (mul_pos hη hg₂) (mul_le_mul_of_nonneg_left hg12.le hη.le)
    refine ⟨Nat.ceil_mono hdiv_le, fun hsep => ?_⟩
    have hgap1 : M₀ / (η * g₁) + 1 ≤ M₀ / (η * g₂) := by
      rw [div_add_one (mul_pos hη hg₁).ne', div_le_div_iff₀ (mul_pos hη hg₁) (mul_pos hη hg₂)]
      nlinarith
    have hceil_lt : (crossingTime M₀ η g₁ : ℝ) < M₀ / (η * g₁) + 1 :=
      Nat.ceil_lt_add_one (div_nonneg hM₀.le (mul_pos hη hg₁).le)
    have hle_ceil : M₀ / (η * g₂) ≤ (crossingTime M₀ η g₂ : ℝ) := Nat.le_ceil _
    have hltR : (crossingTime M₀ η g₁ : ℝ) < (crossingTime M₀ η g₂ : ℝ) := by linarith
    exact Nat.cast_lt.mp hltR
  exact ⟨⟨⟨horth_ker, hker_ge, hrlct_lt⟩, hphase⟩, ⟨⟨hd, hlam⟩, hbayes, hsgd⟩⟩

end
end Paper.Ch6
