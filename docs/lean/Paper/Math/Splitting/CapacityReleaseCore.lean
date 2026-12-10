module

public import Paper.Math.Core.Base
public import Paper.Math.DynamicEoS.SubEoSAndSelfStabilization
public import Paper.Math.DynamicEoS.HolonomyScaling
public import Paper.Math.DynamicEoS.SubspaceTubeHolonomy
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Math.Splitting.TwoStageSplitting
import Mathlib.Tactic

/-!
# Chapter 5 (StageSplitting.2) — Dynamic `τ_k` Capacity Release and Frame Rotation

Sections 3–4 of Bridge 5C: `ce_saturation_releases_tau_ceiling`, continuous-time K-stage
coherent fitting window, multilayer 1-Lipschitz gradient envelope, and 2-subspace frame rotation.
-/

namespace Paper.Math.Splitting.Multistage

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 3: Dynamic `τ_k` Capacity-Release Lemma & Genuine `K`-Stage Coherent Fitting Separation -/

/-- **Dynamic `τ_k` Capacity-Release Lemma (`ce_saturation_releases_tau_ceiling`)**:
When Cross-Entropy margin saturation (`γ₀ > 0`) attenuates the effective curvature and
holonomy energy relative to the unattenuated (`p(1 - p) ↦ 1`) Jacobian reference envelopes
`\bar{λ}_w` (`lam_w0`) and `\bar{E}_0` (`E₀`) — i.e., `λ_w(t) ≤ exp(-γ₀) * \bar{λ}_w` and
`E₀(t) ≤ exp(-2 * γ₀) * \bar{E}_0` (or `4 * exp(-γ₀) * λ_w|_{γ=0}` relative to `γ = 0`, where
`p(0)(1 - p(0)) = 1/4`):
1. The EoS reference ceiling `2 / (η * \bar{λ}_w)` expands to `2 / (η * λ_w(t))` by at least
   factor `exp(γ₀) > 1`;
2. The discrete-holonomy cubic reference ceiling `C_max / (η⁴ * \bar{E}_0)` expands to
   `C_max / (η⁴ * E₀(t))` by at least factor `exp(2 * γ₀) > 1`;
3. Equivalently, the discrete-holonomy `τ_k` reference ceiling `(C_max / (η⁴ * \bar{E}_0))^(1/3)`
   expands to `(C_max / (η⁴ * E₀(t)))^(1/3)` by at least factor `exp(2 * γ₀ / 3) > 1`;
4. Consequently, the combined ceiling `τ_max(t) = min (2 / (η * λ_w(t))) ((C_max / (η⁴ * E₀(t)))^(1/3))`
   exceeds the unattenuated reference envelope ceiling `\bar{τ}_max` by at least factor
   `exp(2 * γ₀ / 3) > 1`, strictly enlarging the permitted excess tension
   `Δτ_k(t) = τ_max(t) - 1 / k` as coherent fitting progresses. -/
theorem ce_saturation_releases_tau_ceiling
    {η γ₀ lam_w0 lam_wt E₀ E_t C_max k : ℝ}
    (hη : 0 < η) (hγ₀ : 0 < γ₀)
    (hlam0 : 0 < lam_w0) (hlamt : 0 < lam_wt)
    (hE₀ : 0 < E₀) (hEt : 0 < E_t)
    (hC : 0 < C_max)
    (hlam_atten : lam_wt ≤ Real.exp (-γ₀) * lam_w0)
    (hE_atten : E_t ≤ Real.exp (-2 * γ₀) * E₀) :
    let eos₀ := 2 / (η * lam_w0)
    let eos_t := 2 / (η * lam_wt)
    let hol_cubic₀ := C_max / (η ^ 4 * E₀)
    let hol_cubic_t := C_max / (η ^ 4 * E_t)
    let tau_hol₀ := hol_cubic₀ ^ ((1 : ℝ) / 3)
    let tau_hol_t := hol_cubic_t ^ ((1 : ℝ) / 3)
    let tau_max₀ := min eos₀ tau_hol₀
    let tau_max_t := min eos_t tau_hol_t
    -- (1) EoS ceiling release by factor ≥ exp(γ₀) > 1
    (1 < Real.exp γ₀ ∧ Real.exp γ₀ * eos₀ ≤ eos_t ∧ eos₀ < eos_t) ∧
    -- (2) Discrete-holonomy cubic ceiling release by factor ≥ exp(2 * γ₀) > 1
    (1 < Real.exp (2 * γ₀) ∧ Real.exp (2 * γ₀) * hol_cubic₀ ≤ hol_cubic_t ∧
      hol_cubic₀ < hol_cubic_t) ∧
    -- (3) Discrete-holonomy τ_k ceiling release by factor ≥ exp(2 * γ₀ / 3) > 1
    (1 < Real.exp (2 * γ₀ / 3) ∧ Real.exp (2 * γ₀ / 3) * tau_hol₀ ≤ tau_hol_t ∧
      tau_hol₀ < tau_hol_t) ∧
    -- (4) Combined τ_max release and strict enlargement of excess tension Δτ_k(t) = τ_max(t) - 1/k
    (Real.exp (2 * γ₀ / 3) * tau_max₀ ≤ tau_max_t ∧
      tau_max₀ - 1 / k < tau_max_t - 1 / k) := by
  dsimp only
  set eos₀ := 2 / (η * lam_w0)
  set eos_t := 2 / (η * lam_wt)
  set hol_cubic₀ := C_max / (η ^ 4 * E₀)
  set hol_cubic_t := C_max / (η ^ 4 * E_t)
  set tau_hol₀ := hol_cubic₀ ^ ((1 : ℝ) / 3)
  set tau_hol_t := hol_cubic_t ^ ((1 : ℝ) / 3)
  set tau_max₀ := min eos₀ tau_hol₀
  set tau_max_t := min eos_t tau_hol_t
  -- Positivity helpers
  have heos₀_pos : 0 < eos₀ := div_pos (by norm_num) (mul_pos hη hlam0)
  have hhol₀_pos : 0 < hol_cubic₀ := div_pos hC (mul_pos (pow_pos hη 4) hE₀)
  have htau_hol₀_pos : 0 < tau_hol₀ := Real.rpow_pos_of_pos hhol₀_pos _
  have htau_max₀_pos : 0 < tau_max₀ := lt_min heos₀_pos htau_hol₀_pos
  -- (1) EoS ceiling release
  have hexp1_gt : 1 < Real.exp γ₀ := Real.one_lt_exp_iff.mpr hγ₀
  have heos_mul : Real.exp γ₀ * eos₀ ≤ eos_t := by
    have hden_le : η * lam_wt ≤ Real.exp (-γ₀) * (η * lam_w0) := by
      have := mul_le_mul_of_nonneg_left hlam_atten hη.le
      linarith
    have hprod_le : Real.exp γ₀ * (η * lam_wt) ≤ η * lam_w0 := by
      have hmul := mul_le_mul_of_nonneg_left hden_le (Real.exp_pos γ₀).le
      calc Real.exp γ₀ * (η * lam_wt)
          ≤ Real.exp γ₀ * (Real.exp (-γ₀) * (η * lam_w0)) := hmul
        _ = (Real.exp γ₀ * Real.exp (-γ₀)) * (η * lam_w0) := by ring
        _ = η * lam_w0 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul]
    rw [show Real.exp γ₀ * eos₀ = (2 * Real.exp γ₀) / (η * lam_w0) by dsimp [eos₀]; ring]
    rw [div_le_div_iff₀ (mul_pos hη hlam0) (mul_pos hη hlamt)]
    nlinarith
  have heos_lt : eos₀ < eos_t := by
    have h1 : eos₀ < Real.exp γ₀ * eos₀ := lt_mul_of_one_lt_left heos₀_pos hexp1_gt
    exact lt_of_lt_of_le h1 heos_mul
  -- (2) Discrete-holonomy cubic ceiling release
  have hexp2_gt : 1 < Real.exp (2 * γ₀) := Real.one_lt_exp_iff.mpr (by linarith)
  have hhol_mul : Real.exp (2 * γ₀) * hol_cubic₀ ≤ hol_cubic_t := by
    have hη4_pos : 0 < η ^ 4 := pow_pos hη 4
    have hden_le : η ^ 4 * E_t ≤ Real.exp (-2 * γ₀) * (η ^ 4 * E₀) := by
      have := mul_le_mul_of_nonneg_left hE_atten hη4_pos.le
      linarith
    have hprod_le : Real.exp (2 * γ₀) * (η ^ 4 * E_t) ≤ η ^ 4 * E₀ := by
      have hmul := mul_le_mul_of_nonneg_left hden_le (Real.exp_pos (2 * γ₀)).le
      calc Real.exp (2 * γ₀) * (η ^ 4 * E_t)
          ≤ Real.exp (2 * γ₀) * (Real.exp (-2 * γ₀) * (η ^ 4 * E₀)) := hmul
        _ = (Real.exp (2 * γ₀) * Real.exp (-2 * γ₀)) * (η ^ 4 * E₀) := by ring
        _ = η ^ 4 * E₀ := by
            rw [← Real.exp_add, show 2 * γ₀ + -2 * γ₀ = 0 by ring, Real.exp_zero, one_mul]
    rw [show Real.exp (2 * γ₀) * hol_cubic₀ = (C_max * Real.exp (2 * γ₀)) / (η ^ 4 * E₀) by
      dsimp [hol_cubic₀]; ring]
    rw [div_le_div_iff₀ (mul_pos hη4_pos hE₀) (mul_pos hη4_pos hEt)]
    nlinarith
  have hhol_lt : hol_cubic₀ < hol_cubic_t := by
    have h1 : hol_cubic₀ < Real.exp (2 * γ₀) * hol_cubic₀ :=
      lt_mul_of_one_lt_left hhol₀_pos hexp2_gt
    exact lt_of_lt_of_le h1 hhol_mul
  -- (3) Discrete-holonomy τ_k (cube-root) ceiling release
  have hexp3_gt : 1 < Real.exp (2 * γ₀ / 3) := Real.one_lt_exp_iff.mpr (by linarith)
  have htau_hol_mul : Real.exp (2 * γ₀ / 3) * tau_hol₀ ≤ tau_hol_t := by
    have hrpow : (Real.exp (2 * γ₀) * hol_cubic₀) ^ ((1 : ℝ) / 3) ≤
        hol_cubic_t ^ ((1 : ℝ) / 3) :=
      Real.rpow_le_rpow (mul_nonneg (Real.exp_pos _).le hhol₀_pos.le) hhol_mul (by norm_num)
    rw [Real.mul_rpow (Real.exp_pos _).le hhol₀_pos.le, ← Real.exp_mul] at hrpow
    have harg : 2 * γ₀ * ((1 : ℝ) / 3) = 2 * γ₀ / 3 := by ring
    rwa [harg] at hrpow
  have htau_hol_lt : tau_hol₀ < tau_hol_t := by
    have h1 : tau_hol₀ < Real.exp (2 * γ₀ / 3) * tau_hol₀ :=
      lt_mul_of_one_lt_left htau_hol₀_pos hexp3_gt
    exact lt_of_lt_of_le h1 htau_hol_mul
  -- (4) Combined τ_max release and strict enlargement of Δτ_k(t) = τ_max(t) - 1/k
  have hexp3_le_1 : Real.exp (2 * γ₀ / 3) ≤ Real.exp γ₀ :=
    Real.exp_le_exp.mpr (by linarith)
  have htau_max_mul : Real.exp (2 * γ₀ / 3) * tau_max₀ ≤ tau_max_t := by
    apply le_min
    · calc Real.exp (2 * γ₀ / 3) * tau_max₀
          ≤ Real.exp (2 * γ₀ / 3) * eos₀ :=
            mul_le_mul_of_nonneg_left (min_le_left _ _) (Real.exp_pos _).le
        _ ≤ Real.exp γ₀ * eos₀ := mul_le_mul_of_nonneg_right hexp3_le_1 heos₀_pos.le
        _ ≤ eos_t := heos_mul
    · calc Real.exp (2 * γ₀ / 3) * tau_max₀
          ≤ Real.exp (2 * γ₀ / 3) * tau_hol₀ :=
            mul_le_mul_of_nonneg_left (min_le_right _ _) (Real.exp_pos _).le
        _ ≤ tau_hol_t := htau_hol_mul
  have htau_max_lt : tau_max₀ < tau_max_t := by
    have h1 : tau_max₀ < Real.exp (2 * γ₀ / 3) * tau_max₀ :=
      lt_mul_of_one_lt_left htau_max₀_pos hexp3_gt
    exact lt_of_lt_of_le h1 htau_max_mul
  exact ⟨⟨hexp1_gt, heos_mul, heos_lt⟩,
    ⟨hexp2_gt, hhol_mul, hhol_lt⟩,
    ⟨hexp3_gt, htau_hol_mul, htau_hol_lt⟩,
    ⟨htau_max_mul, by linarith⟩⟩

/-- Cumulative stage bootstrap time `T_k = ∑_{j < k} ΔT_j` for `k : ℕ`. -/
def cumulativeStageTime {K : ℕ} (ΔT : Fin K → ℝ) (k : ℕ) : ℝ :=
  ∑ j ∈ Finset.univ.filter (fun j : Fin K => j.val < k), ΔT j

@[simp]
lemma cumulativeStageTime_zero {K : ℕ} (ΔT : Fin K → ℝ) :
    cumulativeStageTime ΔT 0 = 0 := by
  unfold cumulativeStageTime
  have hempty : Finset.univ.filter (fun j : Fin K => j.val < 0) = ∅ := by
    ext j; simp
  rw [hempty, Finset.sum_empty]

lemma cumulativeStageTime_succ {K : ℕ} (ΔT : Fin K → ℝ) (s : Fin K) :
    cumulativeStageTime ΔT (s.val + 1) = cumulativeStageTime ΔT s.val + ΔT s := by
  unfold cumulativeStageTime
  have hins : Finset.univ.filter (fun j : Fin K => j.val < s.val + 1) =
      insert s (Finset.univ.filter (fun j : Fin K => j.val < s.val)) := by
    ext j
    simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, Fin.ext_iff]
    omega
  have hnmem : s ∉ Finset.univ.filter (fun j : Fin K => j.val < s.val) := by
    simp
  rw [hins, Finset.sum_insert hnmem, add_comm]

lemma cumulativeStageTime_eq_sum_le {K : ℕ} (ΔT : Fin K → ℝ) (s : Fin K) :
    cumulativeStageTime ΔT (s.val + 1) =
      ∑ j ∈ Finset.univ.filter (fun j : Fin K => j.val ≤ s.val), ΔT j := by
  unfold cumulativeStageTime
  refine Finset.sum_congr ?_ (fun _ _ => rfl)
  ext j
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  omega

lemma cumulativeStageTime_full {K : ℕ} (ΔT : Fin K → ℝ) :
    cumulativeStageTime ΔT K = ∑ s : Fin K, ΔT s := by
  unfold cumulativeStageTime
  have hall : Finset.univ.filter (fun j : Fin K => j.val < K) = Finset.univ := by
    ext j
    simp
  rw [hall]

private lemma cumulativeStageTime_step_le {K : ℕ} {ΔT : Fin K → ℝ}
    (hpos : ∀ s : Fin K, 0 < ΔT s) (k : ℕ) :
    cumulativeStageTime ΔT k ≤ cumulativeStageTime ΔT (k + 1) := by
  by_cases hk : k < K
  · let s : Fin K := ⟨k, hk⟩
    have heq := cumulativeStageTime_succ ΔT s
    have hps := hpos s
    dsimp [s] at heq
    linarith
  · unfold cumulativeStageTime
    have hfilt : Finset.univ.filter (fun j : Fin K => j.val < k) =
        Finset.univ.filter (fun j : Fin K => j.val < k + 1) := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      have := j.isLt
      omega
    rw [hfilt]

private lemma cumulativeStageTime_mono {K : ℕ} {ΔT : Fin K → ℝ}
    (hpos : ∀ s : Fin K, 0 < ΔT s) {a b : ℕ} (hab : a ≤ b) :
    cumulativeStageTime ΔT a ≤ cumulativeStageTime ΔT b := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le hab
  induction d with
  | zero => simp
  | succ d ih =>
    exact le_trans (ih (Nat.le_add_right a d)) (cumulativeStageTime_step_le hpos (a + d))

/-- **Theorem 5C.7 (`k_stage_coherent_fitting_and_noisy_separation`)**:
Genuine `K`-stage inductive coherent-fitting cascade and noisy-label hitting-time separation
within the non-catapult local tubular stability step-size envelope `0 < η < η_cat` (ensuring
finite-step EoS–holonomy capacity gating operates on `(η_cross, η_cat)` rather than `η → ∞`),
with zero unused hypotheses and zero smuggled crossing times:
1. **Inductive `K`-stage fitting & CE Fisher capacity release**:
   Given step size `0 < η < η_cat`, target coherent margin `γ₀ > 0`, stage signal growth rates
   `α s > 0`, and bootstrap increments `ΔT s ≥ γ₀ / α s` (with cumulative times
   `T_k = ∑_{j < k} ΔT_j`), where stage `s` grows at rate `≥ α s` on `[T_s, T_{s+1}]` once all
   earlier stages `j < s` have attenuated their CE Fisher weights
   `sigmoid(γ_j(t))(1 - sigmoid(γ_j(t))) ≤ exp(-γ₀)` on `[T_s, ∞)`:
   by induction on `n ≤ K`, every stage `s < K` reaches `γ_stage s t ≥ γ₀` for all `t ≥ T_{s+1}`,
   attenuates its CE Fisher weight `w_s(t) ≤ exp(-γ₀)`, keeps its Fisher-weighted EoS factor
   `2 / (η * w_s(t))` strictly above the catapult-cutoff reference `(2 / η_cat) * exp(γ₀)`,
   and expands stage `(s + 1)`'s Fisher-weighted `τ_k` ceiling factor by at least `exp(γ₀ / 3) > 1`
   (and by at least `exp(2 * γ₀ / 3) > 1` under quadratic holonomy attenuation).
2. **Simultaneous noisy-label hitting-time separation**:
   For corrupted/noisy examples obeying `γ_noisy t ≤ γ_noisy 0 + t * β_noisy` (`β_noisy > 0`)
   with memorization threshold `γ_mem > γ_noisy 0`, any memorization hitting time satisfies
   `t ≥ T_mem := (γ_mem - γ_noisy 0) / β_noisy`; thus whenever
   `∑ s, (γ₀ / α s) ≤ ∑ s, ΔT s < T_mem`, `[T_K, T_mem)` is a non-empty generalization window
   on which all `K` coherent stages are fitted (`∀ s, γ_stage s t ≥ γ₀`) while noisy labels
   remain unmemorized (`γ_noisy t < γ_mem`). -/
theorem k_stage_coherent_fitting_and_noisy_separation
    {K : ℕ} {η η_cat γ₀ γ_mem β_noisy : ℝ}
    (hη : 0 < η) (hη_cat : η < η_cat)
    (hγ₀ : 0 < γ₀) (hβ_noisy : 0 < β_noisy)
    (α ΔT : Fin K → ℝ)
    (hα : ∀ s : Fin K, 0 < α s)
    (hΔT : ∀ s : Fin K, γ₀ / α s ≤ ΔT s)
    (γ_stage : Fin K → ℝ → ℝ)
    (hstage_dyn : ∀ s : Fin K,
      (∀ j : Fin K, j.val < s.val → ∀ t : ℝ, cumulativeStageTime ΔT s.val ≤ t →
        sigmoid (γ_stage j t) * (1 - sigmoid (γ_stage j t)) ≤ Real.exp (-γ₀)) →
      0 ≤ γ_stage s (cumulativeStageTime ΔT s.val) ∧
      (∀ t : ℝ, cumulativeStageTime ΔT s.val ≤ t → t ≤ cumulativeStageTime ΔT (s.val + 1) →
        γ_stage s (cumulativeStageTime ΔT s.val) +
          (t - cumulativeStageTime ΔT s.val) * α s ≤ γ_stage s t) ∧
      (γ₀ ≤ γ_stage s (cumulativeStageTime ΔT (s.val + 1)) →
        ∀ t : ℝ, cumulativeStageTime ΔT (s.val + 1) ≤ t → γ₀ ≤ γ_stage s t))
    (γ_noisy : ℝ → ℝ)
    (hγ_mem : γ_noisy 0 < γ_mem)
    (hnoisy_drift : ∀ t : ℝ, 0 ≤ t → γ_noisy t ≤ γ_noisy 0 + t * β_noisy)
    (hsep : ∑ s : Fin K, ΔT s < (γ_mem - γ_noisy 0) / β_noisy) :
    let T : ℕ → ℝ := cumulativeStageTime ΔT
    let T_mem : ℝ := (γ_mem - γ_noisy 0) / β_noisy
    -- (1) Inductive K-stage fitting, non-catapult EoS margin, and exp(γ₀/3) & exp(2γ₀/3) release
    (∀ s : Fin K,
      T s.val < T (s.val + 1) ∧
      T (s.val + 1) = ∑ j ∈ Finset.univ.filter (fun j : Fin K => j.val ≤ s.val), ΔT j ∧
      ∀ t : ℝ, T (s.val + 1) ≤ t →
        let w_s := sigmoid (γ_stage s t) * (1 - sigmoid (γ_stage s t))
        γ₀ ≤ γ_stage s t ∧
        w_s ≤ Real.exp (-γ₀) ∧
        (2 / η_cat) * Real.exp γ₀ < 2 / (η * w_s) ∧
        1 < Real.exp (γ₀ / 3) ∧
        Real.exp (γ₀ / 3) ≤ (w_s⁻¹) ^ ((1 : ℝ) / 3) ∧
        Real.exp (2 * γ₀ / 3) ≤ ((w_s ^ 2)⁻¹) ^ ((1 : ℝ) / 3)) ∧
    -- (2) Noisy-label hitting-time lower bound & non-empty generalization window [T_K, T_mem)
    (0 < T_mem ∧
      ∑ s : Fin K, (γ₀ / α s) ≤ T K ∧
      T K < T_mem ∧
      (∀ t : ℝ, 0 ≤ t → γ_mem ≤ γ_noisy t → T_mem ≤ t) ∧
      (∀ t : ℝ, T K ≤ t → t < T_mem →
        (∀ s : Fin K, γ₀ ≤ γ_stage s t) ∧ γ_noisy t < γ_mem)) := by
  intro T T_mem
  have hη_cat_pos : 0 < η_cat := lt_trans hη hη_cat
  have hΔT_pos : ∀ s : Fin K, 0 < ΔT s := fun s =>
    lt_of_lt_of_le (div_pos hγ₀ (hα s)) (hΔT s)
  -- Helper deriving CE Fisher attenuation, non-catapult EoS margin, & τ_k ceiling expansion
  have hfisher_release : ∀ γ : ℝ, γ₀ ≤ γ →
      let w := sigmoid γ * (1 - sigmoid γ)
      w ≤ Real.exp (-γ₀) ∧
      (2 / η_cat) * Real.exp γ₀ < 2 / (η * w) ∧
      1 < Real.exp (γ₀ / 3) ∧
      Real.exp (γ₀ / 3) ≤ (w⁻¹) ^ ((1 : ℝ) / 3) ∧
      Real.exp (2 * γ₀ / 3) ≤ ((w ^ 2)⁻¹) ^ ((1 : ℝ) / 3) := by
    intro γ hγ_ge
    dsimp only
    set w := sigmoid γ * (1 - sigmoid γ)
    have hγ_pos : 0 < γ := lt_of_lt_of_le hγ₀ hγ_ge
    have hw_pos : 0 < w :=
      mul_pos (ceProb_pos γ) (sub_pos.mpr (ceProb_lt_one γ))
    have hw_le : w ≤ Real.exp (-γ₀) := by
      have h1 := ce_fisher_weight_le_exp_neg γ
      rw [abs_of_pos hγ_pos] at h1
      exact le_trans h1 (Real.exp_le_exp.mpr (neg_le_neg hγ_ge))
    have heos_cat : (2 / η_cat) * Real.exp γ₀ < 2 / (η * w) := by
      rw [show (2 / η_cat) * Real.exp γ₀ = (2 * Real.exp γ₀) / η_cat by ring]
      rw [div_lt_div_iff₀ hη_cat_pos (mul_pos hη hw_pos)]
      have hexp_w : Real.exp γ₀ * w ≤ 1 := by
        calc Real.exp γ₀ * w ≤ Real.exp γ₀ * Real.exp (-γ₀) :=
              mul_le_mul_of_nonneg_left hw_le (Real.exp_pos γ₀).le
          _ = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
      have hmul_η : η * (Real.exp γ₀ * w) ≤ η := by
        simpa using mul_le_mul_of_nonneg_left hexp_w hη.le
      nlinarith
    have hexp_inv : Real.exp γ₀ ≤ w⁻¹ := by
      have hanti := inv_anti₀ hw_pos hw_le
      have hinv_exp : (Real.exp (-γ₀))⁻¹ = Real.exp γ₀ := by
        rw [← Real.exp_neg, neg_neg]
      rwa [hinv_exp] at hanti
    have h1_lt : 1 < Real.exp (γ₀ / 3) := Real.one_lt_exp_iff.mpr (by linarith)
    have hceil1 : Real.exp (γ₀ / 3) ≤ (w⁻¹) ^ ((1 : ℝ) / 3) := by
      have hrpow : (Real.exp γ₀) ^ ((1 : ℝ) / 3) ≤ (w⁻¹) ^ ((1 : ℝ) / 3) :=
        Real.rpow_le_rpow (Real.exp_pos γ₀).le hexp_inv (by norm_num)
      rw [← Real.exp_mul, show γ₀ * ((1 : ℝ) / 3) = γ₀ / 3 by ring] at hrpow
      exact hrpow
    have hceil2 : Real.exp (2 * γ₀ / 3) ≤ ((w ^ 2)⁻¹) ^ ((1 : ℝ) / 3) := by
      have hexp2 : Real.exp (2 * γ₀) ≤ (w ^ 2)⁻¹ := by
        have hsq := pow_le_pow_left₀ (Real.exp_pos γ₀).le hexp_inv 2
        have hlhs : (Real.exp γ₀) ^ 2 = Real.exp (2 * γ₀) := by
          rw [← Real.exp_nat_mul]; push_cast; ring_nf
        rw [hlhs, inv_pow] at hsq
        exact hsq
      have hrpow : (Real.exp (2 * γ₀)) ^ ((1 : ℝ) / 3) ≤ ((w ^ 2)⁻¹) ^ ((1 : ℝ) / 3) :=
        Real.rpow_le_rpow (Real.exp_pos (2 * γ₀)).le hexp2 (by norm_num)
      rw [← Real.exp_mul, show 2 * γ₀ * ((1 : ℝ) / 3) = 2 * γ₀ / 3 by ring] at hrpow
      exact hrpow
    exact ⟨hw_le, heos_cat, h1_lt, hceil1, hceil2⟩
  -- Core induction on n ≤ K: all stages s < n are fitted and retained on [T_{s+1}, ∞)
  have hind : ∀ n : ℕ, n ≤ K →
      ∀ s : Fin K, s.val < n →
        ∀ t : ℝ, T (s.val + 1) ≤ t → γ₀ ≤ γ_stage s t := by
    intro n
    induction n with
    | zero =>
      intro _ s hs
      omega
    | succ n ih =>
      intro hnK s hs t ht
      by_cases hlt : s.val < n
      · exact ih (by omega) s hlt t ht
      · have hs_eq : s.val = n := by omega
        have hprior : ∀ j : Fin K, j.val < s.val → ∀ τ : ℝ, T s.val ≤ τ →
            sigmoid (γ_stage j τ) * (1 - sigmoid (γ_stage j τ)) ≤ Real.exp (-γ₀) := by
          intro j hj τ hτ
          have hj_n : j.val < n := by omega
          have hT_le : T (j.val + 1) ≤ T s.val :=
            cumulativeStageTime_mono hΔT_pos (by omega)
          have hγj := ih (by omega) j hj_n τ (le_trans hT_le hτ)
          exact (hfisher_release (γ_stage j τ) hγj).1
        obtain ⟨hinit_s, hgrow_s, hret_s⟩ := hstage_dyn s hprior
        have hT_succ : T (s.val + 1) = T s.val + ΔT s := cumulativeStageTime_succ ΔT s
        have hT_le_succ : T s.val ≤ T (s.val + 1) := by
          have := hΔT_pos s; linarith
        have hat_succ : γ₀ ≤ γ_stage s (T (s.val + 1)) := by
          have hg := hgrow_s (T (s.val + 1)) hT_le_succ le_rfl
          have hsub : T (s.val + 1) - T s.val = ΔT s := by linarith
          rw [hsub] at hg
          have hprod : γ₀ ≤ ΔT s * α s := by
            have hmul := mul_le_mul_of_nonneg_right (hΔT s) (hα s).le
            have hcancel : (γ₀ / α s) * α s = γ₀ := div_mul_cancel₀ γ₀ (hα s).ne'
            rwa [hcancel] at hmul
          linarith
        exact hret_s hat_succ t ht
  have hall_stages : ∀ s : Fin K, ∀ t : ℝ, T (s.val + 1) ≤ t → γ₀ ≤ γ_stage s t :=
    fun s t ht => hind K le_rfl s s.isLt t ht
  refine ⟨?_, ?_⟩
  · intro s
    have hT_lt : T s.val < T (s.val + 1) := by
      have heq := cumulativeStageTime_succ ΔT s
      have hps := hΔT_pos s
      linarith
    refine ⟨hT_lt, cumulativeStageTime_eq_sum_le ΔT s, ?_⟩
    intro t ht
    have hγ_ge : γ₀ ≤ γ_stage s t := hall_stages s t ht
    obtain ⟨hw_le, heos_cat, h1_lt, hceil1, hceil2⟩ := hfisher_release (γ_stage s t) hγ_ge
    exact ⟨hγ_ge, hw_le, heos_cat, h1_lt, hceil1, hceil2⟩
  · have hT_mem_pos : 0 < T_mem := div_pos (sub_pos.mpr hγ_mem) hβ_noisy
    have hTK_eq : T K = ∑ s : Fin K, ΔT s := cumulativeStageTime_full ΔT
    have hTK_lb : ∑ s : Fin K, (γ₀ / α s) ≤ T K := by
      rw [hTK_eq]
      exact Finset.sum_le_sum fun s _ => hΔT s
    have hTK_lt : T K < T_mem := by rwa [hTK_eq]
    have hTK_nn : 0 ≤ T K := by
      rw [hTK_eq]
      exact Finset.sum_nonneg fun s _ => (hΔT_pos s).le
    have hhit_lb : ∀ t : ℝ, 0 ≤ t → γ_mem ≤ γ_noisy t → T_mem ≤ t := by
      intro t ht_nn hmem_reached
      have hdr := hnoisy_drift t ht_nn
      dsimp [T_mem]
      rw [div_le_iff₀ hβ_noisy]
      linarith
    have hwin : ∀ t : ℝ, T K ≤ t → t < T_mem →
        (∀ s : Fin K, γ₀ ≤ γ_stage s t) ∧ γ_noisy t < γ_mem := by
      intro t ht_lo ht_hi
      refine ⟨fun s => ?_, ?_⟩
      · have hTs_le : T (s.val + 1) ≤ T K :=
          cumulativeStageTime_mono hΔT_pos (Nat.succ_le_of_lt s.isLt)
        exact hall_stages s t (le_trans hTs_le ht_lo)
      · have ht_nn : 0 ≤ t := le_trans hTK_nn ht_lo
        have hdr := hnoisy_drift t ht_nn
        have hlt_mul : t * β_noisy < γ_mem - γ_noisy 0 := (lt_div_iff₀ hβ_noisy).mp ht_hi
        linarith
    exact ⟨hT_mem_pos, hTK_lb, hTK_lt, hhit_lb, hwin⟩

/-- **Corollary 5C.8 (`k_stage_coherent_fitting_canonical_window`)**:
Specialization of `k_stage_coherent_fitting_and_noisy_separation` to the tight stage increments
`ΔT s = γ₀ / α s` within the non-catapult step-size envelope `0 < η < η_cat`: whenever
`∑ s, (γ₀ / α s) < (γ_mem - γ_noisy 0) / β_noisy`, the generalization window `[T_K, T_mem)` with
`T_K = ∑ s, (γ₀ / α s)` and `T_mem = (γ_mem - γ_noisy 0) / β_noisy` is strictly non-empty
(`T_K < T_mem`), every coherent stage satisfies `γ_stage s t ≥ γ₀`, and noisy examples remain
strictly below memorization (`γ_noisy t < γ_mem`). -/
theorem k_stage_coherent_fitting_canonical_window
    {K : ℕ} {η η_cat γ₀ γ_mem β_noisy : ℝ}
    (hη : 0 < η) (hη_cat : η < η_cat)
    (hγ₀ : 0 < γ₀) (hβ_noisy : 0 < β_noisy)
    (α : Fin K → ℝ) (hα : ∀ s : Fin K, 0 < α s)
    (γ_stage : Fin K → ℝ → ℝ)
    (hstage_dyn : ∀ s : Fin K,
      (∀ j : Fin K, j.val < s.val → ∀ t : ℝ,
        cumulativeStageTime (fun r => γ₀ / α r) s.val ≤ t →
        sigmoid (γ_stage j t) * (1 - sigmoid (γ_stage j t)) ≤ Real.exp (-γ₀)) →
      0 ≤ γ_stage s (cumulativeStageTime (fun r => γ₀ / α r) s.val) ∧
      (∀ t : ℝ, cumulativeStageTime (fun r => γ₀ / α r) s.val ≤ t →
        t ≤ cumulativeStageTime (fun r => γ₀ / α r) (s.val + 1) →
        γ_stage s (cumulativeStageTime (fun r => γ₀ / α r) s.val) +
          (t - cumulativeStageTime (fun r => γ₀ / α r) s.val) * α s ≤ γ_stage s t) ∧
      (γ₀ ≤ γ_stage s (cumulativeStageTime (fun r => γ₀ / α r) (s.val + 1)) →
        ∀ t : ℝ, cumulativeStageTime (fun r => γ₀ / α r) (s.val + 1) ≤ t →
          γ₀ ≤ γ_stage s t))
    (γ_noisy : ℝ → ℝ)
    (hγ_mem : γ_noisy 0 < γ_mem)
    (hnoisy_drift : ∀ t : ℝ, 0 ≤ t → γ_noisy t ≤ γ_noisy 0 + t * β_noisy)
    (hsep : ∑ s : Fin K, (γ₀ / α s) < (γ_mem - γ_noisy 0) / β_noisy) :
    let T : ℕ → ℝ := cumulativeStageTime (fun r => γ₀ / α r)
    let T_mem : ℝ := (γ_mem - γ_noisy 0) / β_noisy
    T K = ∑ s : Fin K, (γ₀ / α s) ∧
    T K < T_mem ∧
    (∀ t : ℝ, T K ≤ t → t < T_mem →
      (∀ s : Fin K, γ₀ ≤ γ_stage s t) ∧ (2 / η_cat) * Real.exp γ₀ < 2 / (η * Real.exp (-γ₀)) ∧
        γ_noisy t < γ_mem) := by
  intro T T_mem
  have hη_cat_pos : 0 < η_cat := lt_trans hη hη_cat
  have hmain := k_stage_coherent_fitting_and_noisy_separation
    hη hη_cat hγ₀ hβ_noisy α (fun r => γ₀ / α r) hα (fun _ => le_rfl) γ_stage hstage_dyn
    γ_noisy hγ_mem hnoisy_drift hsep
  have hcat_ref : (2 / η_cat) * Real.exp γ₀ < 2 / (η * Real.exp (-γ₀)) := by
    rw [show (2 / η_cat) * Real.exp γ₀ = (2 * Real.exp γ₀) / η_cat by ring]
    rw [div_lt_div_iff₀ hη_cat_pos (mul_pos hη (Real.exp_pos (-γ₀)))]
    have hexp1 : Real.exp γ₀ * Real.exp (-γ₀) = 1 := by
      rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    nlinarith
  refine ⟨cumulativeStageTime_full _, hmain.2.2.2.1, fun t ht_lo ht_hi => ?_⟩
  obtain ⟨hst, hny⟩ := hmain.2.2.2.2.2 t ht_lo ht_hi
  exact ⟨hst, hcat_ref, hny⟩

end
end
end Paper.Math.Splitting.Multistage
