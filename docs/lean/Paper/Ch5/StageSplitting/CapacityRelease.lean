module

public import Paper.Shared
public import Paper.Ch5Bridge5B
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Ch5.StageSplitting.TwoStageSplitting
import Mathlib.Tactic

/-!
# Chapter 5 (StageSplitting.2) — Dynamic `τ_k` Capacity Release and Frame Rotation

Sections 3–4 of Bridge 5C: `ce_saturation_releases_tau_ceiling`, continuous-time K-stage
coherent fitting window, multilayer 1-Lipschitz gradient envelope, and 2-subspace frame rotation.
-/

namespace Paper.Ch5Bridge5C

open Paper.Shared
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

/-- **Theorem 5C.9 (`theorem_5C_subEoS_first_principles_coherent_fitting`)**:
Complete first-principles Sub-EoS closure combining Regime I (`Ch5Bridge5B`) and `K`-stage
CE coherent fitting (`Ch5Bridge5C`) with **zero** discrete EoS oscillation axioms
(`hH1`/`hH2`/`hH3`):
1. **Regime I Sub-EoS Invariance (`C_ov = 0`)**: For all `t ≤ T_full ≤ T_env`,
   `r t ≤ r_EoS` and `S t ≤ 2 / η`.
2. **Sub-EoS Cancellation Tension & Holonomy Pinch (`O(η⁻⁴/³)`)**: For all `t ≤ T_full`,
   tubular sharpness recovery `τ_k * lam_w ≤ S t` yields `τ_k ≤ 2 / (η * lam_w)`, and
   the step-diameter bound `η * G_max ≤ D_max` yields `τ_k^3 ≤ 16 * D_max^2 / (η^4 * E₀)`,
   strictly beating `(2 / (η * lam_w))^3` whenever `2 * D_max^2 * lam_w^3 / E₀ < η`.
3. **Canonical `K`-Stage Coherent Fitting Window**: With `T := cumulativeStageTime (fun j => γ₀ / α j)`
   and `T_mem := (γ_mem - γ_noisy 0) / β_noisy`, we have `0 = T 0 < T 1 < ... < T K < T_mem`,
   all `K` coherent stages retain margin `γ₀ ≤ γ_stage s t` on `[T K, T_mem)`, the
   non-catapult EoS margin `(2 / η_cat) * exp γ₀ < 2 / (η * exp (-γ₀))` holds, and noisy
   examples remain unmemorized (`γ_noisy t < γ_mem`). -/
theorem theorem_5C_subEoS_first_principles_coherent_fitting
    {K : ℕ} (L : ℕ)
    (η η_cat c_CE c_g R r₀ r_EoS lam_w E₀ D_max γ₀ γ_mem β_noisy : ℝ)
    (T_full : ℕ) (r S : ℕ → ℝ) (α : Fin K → ℝ)
    (γ_stage : Fin K → ℝ → ℝ) (γ_noisy : ℝ → ℝ)
    (hη : 0 < η) (hη_cat : η < η_cat)
    (hcCE : 0 < c_CE) (hcg : 0 < c_g) (hR : 0 < R)
    (hr₀_nn : 0 ≤ r₀) (hr₀_lt : r₀ < r_EoS)
    (hEoS_def : c_CE * ((L : ℝ) + 1) * R ^ 2 * r_EoS ^ (2 * L) = 2 / η)
    (hr_init : r 0 = r₀)
    (hr_step : ∀ t, 0 ≤ r t ∧ r (t + 1) ≤ r t + η * c_g * R * (r t) ^ L)
    (hS_env : ∀ t, S t ≤ c_CE * ((L : ℝ) + 1) * R ^ 2 * (r t) ^ (2 * L))
    (hT_full : T_full ≤ Nat.floor ((r_EoS - r₀) / (η * c_g * R * r_EoS ^ L)))
    (hlam : 0 < lam_w) (hE₀ : 0 < E₀) (hDmax : 0 < D_max)
    (hγ₀ : 0 < γ₀) (hβ_noisy : 0 < β_noisy)
    (hα : ∀ s : Fin K, 0 < α s)
    (hstage_dyn : ∀ s : Fin K,
      (∀ j : Fin K, j.val < s.val → ∀ t : ℝ,
        cumulativeStageTime (fun j => γ₀ / α j) s.val ≤ t →
        sigmoid (γ_stage j t) * (1 - sigmoid (γ_stage j t)) ≤ Real.exp (-γ₀)) →
      0 ≤ γ_stage s (cumulativeStageTime (fun j => γ₀ / α j) s.val) ∧
      (∀ t : ℝ, cumulativeStageTime (fun j => γ₀ / α j) s.val ≤ t →
        t ≤ cumulativeStageTime (fun j => γ₀ / α j) (s.val + 1) →
        γ_stage s (cumulativeStageTime (fun j => γ₀ / α j) s.val) +
          (t - cumulativeStageTime (fun j => γ₀ / α j) s.val) * α s ≤ γ_stage s t) ∧
      (γ₀ ≤ γ_stage s (cumulativeStageTime (fun j => γ₀ / α j) (s.val + 1)) →
        ∀ t : ℝ, cumulativeStageTime (fun j => γ₀ / α j) (s.val + 1) ≤ t →
          γ₀ ≤ γ_stage s t))
    (hγ_mem : γ_noisy 0 < γ_mem)
    (hnoisy_drift : ∀ t : ℝ, 0 ≤ t → γ_noisy t ≤ γ_noisy 0 + t * β_noisy)
    (hsep : ∑ s : Fin K, (γ₀ / α s) < (γ_mem - γ_noisy 0) / β_noisy) :
    let T : ℕ → ℝ := cumulativeStageTime (fun j => γ₀ / α j)
    let T_mem : ℝ := (γ_mem - γ_noisy 0) / β_noisy
    -- (a) Regime I sub-EoS invariance (C_ov = 0) for all t ≤ T_full
    (∀ t ≤ T_full, r t ≤ r_EoS ∧ S t ≤ 2 / η) ∧
    -- (b) Sub-EoS cancellation tension ceiling & O(η⁻⁴/³) holonomy pinch
    (∀ t ≤ T_full, ∀ τ_k, 0 < τ_k →
      (τ_k * lam_w ≤ S t → τ_k ≤ 2 / (η * lam_w)) ∧
      (η ^ 4 * τ_k ^ 3 * E₀ ≤ (2 * η ^ 2 * (2 / η) * (D_max / η)) ^ 2 →
        τ_k ^ 3 ≤ 16 * D_max ^ 2 / (η ^ 4 * E₀))) ∧
    (2 * D_max ^ 2 * lam_w ^ 3 / E₀ < η →
      16 * D_max ^ 2 / (η ^ 4 * E₀) < (2 / (η * lam_w)) ^ 3) ∧
    -- (c) Canonical K-stage coherent fitting window with margin retention
    (T 0 = 0 ∧
      (∀ s : Fin K, T s.val < T (s.val + 1)) ∧
      T K = ∑ s : Fin K, (γ₀ / α s) ∧
      T K < T_mem ∧
      (∀ t : ℝ, T K ≤ t → t < T_mem →
        (∀ s : Fin K, γ₀ ≤ γ_stage s t) ∧
        (2 / η_cat) * Real.exp γ₀ < 2 / (η * Real.exp (-γ₀)) ∧
        γ_noisy t < γ_mem)) := by
  intro T T_mem
  have hRegI_env := Ch5Bridge5B.regimeI_subEoS_invariance_up_to_T_env
    L η c_CE c_g R r₀ r_EoS r S hη hcCE hcg hR hr₀_nn hr₀_lt hEoS_def hr_init hr_step hS_env
  have hRegI : ∀ t ≤ T_full, r t ≤ r_EoS ∧ S t ≤ 2 / η :=
    fun t ht => hRegI_env t (le_trans ht hT_full)
  have hfit_sep := k_stage_coherent_fitting_and_noisy_separation
    hη hη_cat hγ₀ hβ_noisy α (fun j => γ₀ / α j) hα (fun _ => le_rfl) γ_stage hstage_dyn
    γ_noisy hγ_mem hnoisy_drift hsep
  have hfit_can := k_stage_coherent_fitting_canonical_window
    hη hη_cat hγ₀ hβ_noisy α hα γ_stage hstage_dyn γ_noisy hγ_mem hnoisy_drift hsep
  refine ⟨hRegI, ?_, ?_, ?_⟩
  · intro t ht τ_k hτ
    refine ⟨?_, ?_⟩
    · intro htub
      have hceil := Ch5Bridge5B.dynamic_cancellation_tension_ceiling hlam
        (show S t ≤ 2 / η + 0 by linarith [(hRegI t ht).2]) htub
      simpa [add_zero, div_div] using hceil
    · intro hpinch
      have htax := Ch5Bridge5B.dynamic_holonomy_eta_scaling_taxonomy
        (η := η) (S_max := 2 / η + 0) (C_ov := 0) (τ := τ_k) (E₀ := E₀) (lam_w := lam_w)
        (G_w := 1) (G_max := 1) (D_max := D_max) (δ_tube := 1)
        hη rfl le_rfl hτ hE₀ hlam one_pos one_pos hDmax
      have hres := htax.2.2.2.1 (by simpa [add_zero] using hpinch)
      simpa using hres
  · have htax := Ch5Bridge5B.dynamic_holonomy_eta_scaling_taxonomy
      (η := η) (S_max := 2 / η + 0) (C_ov := 0) (τ := 1) (E₀ := E₀) (lam_w := lam_w)
      (G_w := 1) (G_max := 1) (D_max := D_max) (δ_tube := 1)
      hη rfl le_rfl one_pos hE₀ hlam one_pos one_pos hDmax
    exact htax.2.2.2.2.1
  · refine ⟨cumulativeStageTime_zero _, fun s => (hfit_sep.1 s).1, hfit_can.1, hfit_can.2.1,
      hfit_can.2.2⟩

/-! ## Section 4: First-Principles `L`-Layer Gradient Envelope (`hr_step`) & 2-Subspace Frame-Rotation Leakage -/

/-- **Theorem 5C.10 (`multilayer_one_lipschitz_gradient_and_radius_step`)**:
First-principles discharge of the 1-step operator-norm envelope recursion `hr_step`
(`r_{t+1} ≤ r_t + η * c_g * R * r_t ^ L`) for an `L`-hidden-layer (`L + 1` weight layers)
`1`-Lipschitz `ReLU`-type or `tanh`-type network (`σ(0) = 0`, `|σ'| ≤ 1`) under Cross-Entropy SGD
(`‖∇_z ℓ_CE‖ ≤ c_g`):
1. Forward hidden-state norms unroll by upward induction on `ℓ` as `h_norm ℓ ≤ R * r_t ^ ℓ.val`,
   and backpropagated adjoint norms unroll by downward induction as
   `δ_norm ℓ ≤ c_g * r_t ^ (L - ℓ.val)`;
2. Multiplying the two bounds collapses the layer exponent `ℓ.val + (L - ℓ.val) = L` identically,
   yielding the uniform per-layer gradient bound `h_norm ℓ * δ_norm ℓ ≤ c_g * R * r_t ^ L` for
   every `ℓ : Fin (L + 1)` and full-network squared gradient bound
   `∑ ℓ, (h_norm ℓ * δ_norm ℓ) ^ 2 ≤ (L + 1) * (c_g * R * r_t ^ L) ^ 2`;
3. Consequently, whenever `w_op_next ℓ ≤ w_op ℓ + η * (h_norm ℓ * δ_norm ℓ)` (`0 ≤ η`), every
   next-step layer operator norm and the uniform envelope radius
   `r_next = sup_ℓ w_op_next ℓ` satisfy `r_next ≤ r_t + η * c_g * R * r_t ^ L`. -/
theorem multilayer_one_lipschitz_gradient_and_radius_step
    {L : ℕ} {w_op w_op_next h_norm δ_norm : Fin (L + 1) → ℝ}
    {r_t R c_g η : ℝ}
    (hr_t : 0 ≤ r_t) (hR : 0 ≤ R) (_hcg : 0 ≤ c_g) (hη : 0 ≤ η)
    (hw_op : ∀ ℓ : Fin (L + 1), 0 ≤ w_op ℓ ∧ w_op ℓ ≤ r_t)
    (hh_nn : ∀ ℓ : Fin (L + 1), 0 ≤ h_norm ℓ)
    (hh_init : h_norm 0 ≤ R)
    (hh_step : ∀ ℓ : Fin L, h_norm ℓ.succ ≤ w_op ℓ.castSucc * h_norm ℓ.castSucc)
    (hδ_nn : ∀ ℓ : Fin (L + 1), 0 ≤ δ_norm ℓ)
    (hδ_last : δ_norm (Fin.last L) ≤ c_g)
    (hδ_step : ∀ ℓ : Fin L, δ_norm ℓ.castSucc ≤ w_op ℓ.succ * δ_norm ℓ.succ)
    (hw_next : ∀ ℓ : Fin (L + 1), w_op_next ℓ ≤ w_op ℓ + η * (h_norm ℓ * δ_norm ℓ)) :
    let r_next : ℝ := Finset.univ.sup' Finset.univ_nonempty w_op_next
    (∀ ℓ : Fin (L + 1), h_norm ℓ ≤ R * r_t ^ ℓ.val ∧ δ_norm ℓ ≤ c_g * r_t ^ (L - ℓ.val)) ∧
    (∀ ℓ : Fin (L + 1), h_norm ℓ * δ_norm ℓ ≤ c_g * R * r_t ^ L) ∧
    (∑ ℓ : Fin (L + 1), (h_norm ℓ * δ_norm ℓ) ^ 2 ≤ ((L : ℝ) + 1) * (c_g * R * r_t ^ L) ^ 2) ∧
    (∀ ℓ : Fin (L + 1), w_op_next ℓ ≤ r_t + η * c_g * R * r_t ^ L) ∧
    r_next ≤ r_t + η * c_g * R * r_t ^ L := by
  dsimp only
  have hfwd_nat : ∀ n : ℕ, (hn : n < L + 1) → h_norm ⟨n, hn⟩ ≤ R * r_t ^ n := by
    intro n
    induction n with
    | zero =>
      intro hn
      have h0 : (⟨0, hn⟩ : Fin (L + 1)) = 0 := Fin.ext (by simp)
      rw [h0, pow_zero, mul_one]
      exact hh_init
    | succ n ih =>
      intro hn
      let j : Fin L := ⟨n, by omega⟩
      have hj_succ : j.succ = ⟨n + 1, hn⟩ := Fin.ext rfl
      have hj_cast : j.castSucc = ⟨n, by omega⟩ := Fin.ext rfl
      rw [← hj_succ]
      calc h_norm j.succ
          ≤ w_op j.castSucc * h_norm j.castSucc := hh_step j
        _ ≤ r_t * (R * r_t ^ n) :=
            mul_le_mul (hw_op j.castSucc).2 (by rw [hj_cast]; exact ih (by omega))
              (hh_nn j.castSucc) hr_t
        _ = R * r_t ^ (n + 1) := by rw [pow_succ]; ring
  have hbwd_nat : ∀ k : ℕ, (hk : k ≤ L) → δ_norm ⟨L - k, by omega⟩ ≤ c_g * r_t ^ k := by
    intro k
    induction k with
    | zero =>
      intro hk
      have hlast : (⟨L - 0, by omega⟩ : Fin (L + 1)) = Fin.last L := Fin.ext (by simp)
      rw [hlast, pow_zero, mul_one]
      exact hδ_last
    | succ k ih =>
      intro hk
      let j : Fin L := ⟨L - (k + 1), by omega⟩
      have hj_cast : j.castSucc = ⟨L - (k + 1), by omega⟩ := Fin.ext rfl
      have hj_succ : j.succ = ⟨L - k, by omega⟩ := Fin.ext (by dsimp [j]; omega)
      rw [← hj_cast]
      calc δ_norm j.castSucc
          ≤ w_op j.succ * δ_norm j.succ := hδ_step j
        _ ≤ r_t * (c_g * r_t ^ k) :=
            mul_le_mul (hw_op j.succ).2 (by rw [hj_succ]; exact ih (by omega))
              (hδ_nn j.succ) hr_t
        _ = c_g * r_t ^ (k + 1) := by rw [pow_succ]; ring
  have hpair : ∀ ℓ : Fin (L + 1),
      h_norm ℓ ≤ R * r_t ^ ℓ.val ∧ δ_norm ℓ ≤ c_g * r_t ^ (L - ℓ.val) := by
    intro ℓ
    have hf : h_norm ℓ ≤ R * r_t ^ ℓ.val := hfwd_nat ℓ.val ℓ.isLt
    have hk : L - ℓ.val ≤ L := Nat.sub_le L ℓ.val
    have hℓ_sub : (⟨L - (L - ℓ.val), by omega⟩ : Fin (L + 1)) = ℓ :=
      Fin.ext (by dsimp; have := ℓ.isLt; omega)
    have hb : δ_norm ℓ ≤ c_g * r_t ^ (L - ℓ.val) := by
      simpa [hℓ_sub] using hbwd_nat (L - ℓ.val) hk
    exact ⟨hf, hb⟩
  have hgrad : ∀ ℓ : Fin (L + 1), h_norm ℓ * δ_norm ℓ ≤ c_g * R * r_t ^ L := by
    intro ℓ
    have hf := (hpair ℓ).1
    have hb := (hpair ℓ).2
    have hR_pow_nn : 0 ≤ R * r_t ^ ℓ.val := mul_nonneg hR (pow_nonneg hr_t ℓ.val)
    have hexp : ℓ.val + (L - ℓ.val) = L := by omega
    calc h_norm ℓ * δ_norm ℓ
        ≤ (R * r_t ^ ℓ.val) * (c_g * r_t ^ (L - ℓ.val)) :=
          mul_le_mul hf hb (hδ_nn ℓ) hR_pow_nn
      _ = c_g * R * (r_t ^ ℓ.val * r_t ^ (L - ℓ.val)) := by ring
      _ = c_g * R * r_t ^ (ℓ.val + (L - ℓ.val)) := by rw [← pow_add]
      _ = c_g * R * r_t ^ L := by rw [hexp]
  have hsum_sq :
      ∑ ℓ : Fin (L + 1), (h_norm ℓ * δ_norm ℓ) ^ 2 ≤
        ((L : ℝ) + 1) * (c_g * R * r_t ^ L) ^ 2 := by
    calc ∑ ℓ : Fin (L + 1), (h_norm ℓ * δ_norm ℓ) ^ 2
        ≤ ∑ _ℓ : Fin (L + 1), (c_g * R * r_t ^ L) ^ 2 := by
          refine Finset.sum_le_sum fun ℓ _ => ?_
          have hprod_nn : 0 ≤ h_norm ℓ * δ_norm ℓ := mul_nonneg (hh_nn ℓ) (hδ_nn ℓ)
          exact pow_le_pow_left₀ hprod_nn (hgrad ℓ) 2
      _ = ((L : ℝ) + 1) * (c_g * R * r_t ^ L) ^ 2 := by
          simp [Finset.sum_const, Nat.cast_add, Nat.cast_one]
  have hnext_layer : ∀ ℓ : Fin (L + 1), w_op_next ℓ ≤ r_t + η * c_g * R * r_t ^ L := by
    intro ℓ
    have hw := (hw_op ℓ).2
    have hηg : η * (h_norm ℓ * δ_norm ℓ) ≤ η * (c_g * R * r_t ^ L) :=
      mul_le_mul_of_nonneg_left (hgrad ℓ) hη
    linarith [hw_next ℓ]
  have hr_next : Finset.univ.sup' Finset.univ_nonempty w_op_next ≤
      r_t + η * c_g * R * r_t ^ L :=
    Finset.sup'_le _ _ fun ℓ _ => hnext_layer ℓ
  exact ⟨hpair, hgrad, hsum_sq, hnext_layer, hr_next⟩

/-- Exact operator-norm bound `‖(a a^⊤ - b b^⊤) x‖ ≤ ‖x‖ * ‖b - a‖` for unit vectors `a, b`
in any real inner-product space (Bessel decomposition on the orthogonal pair `a + b`, `a - b`). -/
private lemma rank_one_proj_diff_norm_le
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (x a b : V) (ha : ‖a‖ = 1) (hb : ‖b‖ = 1) :
    ‖inner ℝ x a • a - inner ℝ x b • b‖ ≤ ‖x‖ * ‖b - a‖ := by
  set u : V := a + b
  set v : V := a - b
  have horth_uv : inner ℝ u v = 0 := by
    simp only [u, v, inner_add_left, inner_sub_right, real_inner_self_eq_norm_sq, ha, hb]
    linarith [real_inner_comm a b]
  have horth_vu : inner ℝ v u = 0 := by
    rw [real_inner_comm]; exact horth_uv
  have hsum_uv : ‖u‖ ^ 2 + ‖v‖ ^ 2 = 4 := by
    have h1 : ‖a + b‖ ^ 2 = ‖a‖ ^ 2 + 2 * inner ℝ a b + ‖b‖ ^ 2 := norm_add_sq_real a b
    have h2 : ‖a - b‖ ^ 2 = ‖a‖ ^ 2 - 2 * inner ℝ a b + ‖b‖ ^ 2 := norm_sub_sq_real a b
    simp only [u, v]
    rw [h1, h2, ha, hb]
    ring
  have h2diff : (2 : ℝ) • (inner ℝ x a • a - inner ℝ x b • b) =
      inner ℝ x u • v + inner ℝ x v • u := by
    simp only [u, v, inner_add_right, inner_sub_right, add_smul, sub_smul, smul_add, smul_sub,
      smul_smul]
    module
  have h4sq : 4 * ‖inner ℝ x a • a - inner ℝ x b • b‖ ^ 2 =
      (inner ℝ x u) ^ 2 * ‖v‖ ^ 2 + (inner ℝ x v) ^ 2 * ‖u‖ ^ 2 := by
    have hlhs : ‖(2 : ℝ) • (inner ℝ x a • a - inner ℝ x b • b)‖ ^ 2 =
        4 * ‖inner ℝ x a • a - inner ℝ x b • b‖ ^ 2 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      ring
    rw [← hlhs, h2diff, norm_add_sq_real, inner_smul_left, inner_smul_right, horth_vu]
    simp only [norm_smul, Real.norm_eq_abs, mul_pow, sq_abs, mul_zero]
    ring
  have hbessel :
      (inner ℝ x u) ^ 2 * ‖v‖ ^ 2 + (inner ℝ x v) ^ 2 * ‖u‖ ^ 2 ≤ 4 * ‖x‖ ^ 2 * ‖v‖ ^ 2 := by
    by_cases hu0 : u = 0
    · simp [hu0]; positivity
    · by_cases hv0 : v = 0
      · simp [hv0]
      · have hA : 0 < ‖u‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hu0)
        have hB : 0 < ‖v‖ ^ 2 := sq_pos_of_pos (norm_pos_iff.mpr hv0)
        set A : ℝ := ‖u‖ ^ 2
        set B : ℝ := ‖v‖ ^ 2
        let w : V := (A * B) • x - (B * inner ℝ x u) • u - (A * inner ℝ x v) • v
        have hw_nn : 0 ≤ inner ℝ w w := real_inner_self_nonneg
        have hw_exp : inner ℝ w w =
            A * B * (A * B * ‖x‖ ^ 2 - (inner ℝ x u) ^ 2 * B - (inner ℝ x v) ^ 2 * A) := by
          simp only [w, inner_sub_left, inner_sub_right, inner_smul_left, inner_smul_right,
            real_inner_self_eq_norm_sq, horth_uv, horth_vu, RCLike.conj_to_real]
          rw [real_inner_comm x u, real_inner_comm x v]
          dsimp only [A, B]
          ring
        rw [hw_exp] at hw_nn
        have hAB_pos : 0 < A * B := mul_pos hA hB
        have hcore : 0 ≤ A * B * ‖x‖ ^ 2 - (inner ℝ x u) ^ 2 * B - (inner ℝ x v) ^ 2 * A :=
          nonneg_of_mul_nonneg_right hw_nn hAB_pos
        have hA_le4 : A ≤ 4 := by linarith
        nlinarith [sq_nonneg ‖x‖]
  have hsq_le : ‖inner ℝ x a • a - inner ℝ x b • b‖ ^ 2 ≤ (‖x‖ * ‖b - a‖) ^ 2 := by
    have hv_norm : ‖v‖ = ‖b - a‖ := norm_sub_rev a b
    have h1 : 4 * ‖inner ℝ x a • a - inner ℝ x b • b‖ ^ 2 ≤ 4 * (‖x‖ * ‖b - a‖) ^ 2 := by
      rw [h4sq, ← hv_norm]
      linarith
    linarith
  have hrhs_nn : 0 ≤ ‖x‖ * ‖b - a‖ := mul_nonneg (norm_nonneg x) (norm_nonneg (b - a))
  nlinarith [norm_nonneg (inner ℝ x a • a - inner ℝ x b • b)]

/-- **Theorem 5C.11 (`two_subspace_frame_rotation_leakage_bound`)**:
Exact discrete-time 2-subspace frame-rotation kinematics and leakage bounds in any real
inner-product space `V` (Proposition 1 of `2026-12-09-multilayer-global-eos-reduction.md`).
Given `δθ_next = z_t + u_t • v_t - η • g_t` with `inner ℝ z_t v_t = 0` and unit top eigenvectors
`‖v_t‖ = 1`, `‖v_next‖ = 1`, define `u_next := inner ℝ δθ_next v_next` and
`z_next := δθ_next - u_next • v_next`. Then:
(a) `δθ_next = z_next + u_next • v_next` with exact orthogonality `inner ℝ z_next v_next = 0`;
(b) the fast EoS coordinate leakage satisfies
    `|u_next - (u_t - η * inner ℝ g_t v_t)| = |inner ℝ δθ_next (v_next - v_t)| ≤ ‖δθ_next‖ * ‖v_next - v_t‖`;
(c) the transverse bulk/valley leakage relative to `P_⊥(t) g_t = g_t - inner ℝ g_t v_t • v_t`
    satisfies `‖z_next - (z_t - η • (g_t - inner ℝ g_t v_t • v_t))‖ ≤ ‖δθ_next‖ * ‖v_next - v_t‖`. -/
theorem two_subspace_frame_rotation_leakage_bound
    {V : Type*} [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    {z_t v_t v_next g_t δθ_next : V} {u_t η : ℝ}
    (hδθ : δθ_next = z_t + u_t • v_t - η • g_t)
    (horth : inner ℝ z_t v_t = 0)
    (hv_t : ‖v_t‖ = 1)
    (hv_next : ‖v_next‖ = 1) :
    let u_next : ℝ := inner ℝ δθ_next v_next
    let z_next : V := δθ_next - u_next • v_next
    (δθ_next = z_next + u_next • v_next ∧ inner ℝ z_next v_next = 0) ∧
    (|u_next - (u_t - η * inner ℝ g_t v_t)| = |inner ℝ δθ_next (v_next - v_t)| ∧
      |inner ℝ δθ_next (v_next - v_t)| ≤ ‖δθ_next‖ * ‖v_next - v_t‖) ∧
    ‖z_next - (z_t - η • (g_t - inner ℝ g_t v_t • v_t))‖ ≤ ‖δθ_next‖ * ‖v_next - v_t‖ := by
  dsimp only
  have hinner_vt_self : inner ℝ v_t v_t = 1 := by
    rw [real_inner_self_eq_norm_sq, hv_t, one_pow]
  have hinner_vnext_self : inner ℝ v_next v_next = 1 := by
    rw [real_inner_self_eq_norm_sq, hv_next, one_pow]
  have hproj_t : inner ℝ δθ_next v_t = u_t - η * inner ℝ g_t v_t := by
    rw [hδθ, inner_sub_left, inner_add_left, inner_smul_left, inner_smul_left, horth,
      hinner_vt_self]
    simp only [RCLike.conj_to_real]
    ring
  have hdecomp : δθ_next = (δθ_next - inner ℝ δθ_next v_next • v_next) +
      inner ℝ δθ_next v_next • v_next := by
    abel
  have horth_next : inner ℝ (δθ_next - inner ℝ δθ_next v_next • v_next) v_next = 0 := by
    rw [inner_sub_left, inner_smul_left, hinner_vnext_self]
    simp only [RCLike.conj_to_real]
    ring
  have hu_diff :
      inner ℝ δθ_next v_next - (u_t - η * inner ℝ g_t v_t) =
        inner ℝ δθ_next (v_next - v_t) := by
    rw [← hproj_t, ← inner_sub_right]
  have hu_le : |inner ℝ δθ_next (v_next - v_t)| ≤ ‖δθ_next‖ * ‖v_next - v_t‖ :=
    abs_real_inner_le_norm δθ_next (v_next - v_t)
  have hz_diff :
      (δθ_next - inner ℝ δθ_next v_next • v_next) -
          (z_t - η • (g_t - inner ℝ g_t v_t • v_t)) =
        inner ℝ δθ_next v_t • v_t - inner ℝ δθ_next v_next • v_next := by
    rw [hproj_t, hδθ]
    module
  have hz_le :
      ‖(δθ_next - inner ℝ δθ_next v_next • v_next) -
          (z_t - η • (g_t - inner ℝ g_t v_t • v_t))‖ ≤
        ‖δθ_next‖ * ‖v_next - v_t‖ := by
    rw [hz_diff]
    exact rank_one_proj_diff_norm_le δθ_next v_t v_next hv_t hv_next
  exact ⟨⟨hdecomp, horth_next⟩, ⟨congrArg abs hu_diff, hu_le⟩, hz_le⟩

end
end
end Paper.Ch5Bridge5C
