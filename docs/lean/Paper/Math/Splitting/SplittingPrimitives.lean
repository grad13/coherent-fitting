module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Chapter 5 (StageSplitting.1) — Two-Stage and K-Stage Dynamic Splitting

Sections 1–2 of Bridge 5C: self-contained CE, squared-loss, and stratum primitives,
`ampSteps`, two-stage & K-stage dynamic splitting, and squared-loss splitting converse.
-/

namespace Paper.Math.Splitting.Multistage

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Self-Contained CE, Squared-Loss, and Stratum Primitives -/

/-- Binary Cross-Entropy predicted probability `p(γ) = (1 + e^{-γ})⁻¹`. -/
def ceProb (γ : ℝ) : ℝ :=
  (1 + Real.exp (-γ))⁻¹

/-- Standard logistic sigmoid `sigmoid(γ) = (1 + e^{-γ})⁻¹` (synonym for `ceProb`). -/
abbrev sigmoid (γ : ℝ) : ℝ :=
  ceProb γ

/-- Cross-Entropy second-derivative (Fisher) weight `p(γ)(1 - p(γ))`. -/
def ceFisherWeight (γ : ℝ) : ℝ :=
  ceProb γ * (1 - ceProb γ)

/-- Squared-loss surrogate `½ (f - y)²`. -/
def sqLoss (y f : ℝ) : ℝ :=
  (1 / 2 : ℝ) * (f - y) ^ 2

/-- A permutation `σ` preserves partition `π` if `σ i` lies in the same block as `i` for all `i`. -/
def preservesPartition {ι : Type*} (π : Setoid ι) (σ : Equiv.Perm ι) : Prop :=
  ∀ i : ι, π.r (σ i) i

/-- Unit-permutation action `(σ · θ) i = θ (σ i)`. -/
def unitPermAction {ι V : Type*} (σ : Equiv.Perm ι) (θ : ι → V) : ι → V :=
  fun i => θ (σ i)

/-- Single finite-step SGD map `θ ↦ θ - η • g θ`. -/
def sgdStepMap {V : Type*} [AddCommGroup V] [Module ℝ V] (η : ℝ) (g : V → V) (θ : V) : V :=
  Paper.Vanilla.sgdStep g η θ

lemma ceProb_pos (γ : ℝ) : 0 < ceProb γ :=
  inv_pos.mpr (by positivity)

lemma ceProb_lt_one (γ : ℝ) : ceProb γ < 1 := by
  unfold ceProb
  rw [inv_lt_one_iff₀]
  right
  linarith [Real.exp_pos (-γ)]

lemma ceProb_strictMono {a b : ℝ} (hab : a < b) : ceProb a < ceProb b := by
  unfold ceProb
  have ha : 0 < 1 + Real.exp (-a) := by positivity
  have hb : 0 < 1 + Real.exp (-b) := by positivity
  rw [inv_lt_inv₀ ha hb]
  have hexp : Real.exp (-b) < Real.exp (-a) := Real.exp_lt_exp.mpr (by linarith)
  linarith

private lemma ceProb_mono {a b : ℝ} (hab : a ≤ b) : ceProb a ≤ ceProb b := by
  rcases eq_or_lt_of_le hab with rfl | hlt
  · exact le_rfl
  · exact (ceProb_strictMono hlt).le

private lemma ce_residual_tail (γ : ℝ) : 1 - ceProb γ ≤ Real.exp (-γ) := by
  unfold ceProb
  have hpos : 0 < 1 + Real.exp (-γ) := by positivity
  have h1 : 1 - (1 + Real.exp (-γ))⁻¹ = Real.exp (-γ) / (1 + Real.exp (-γ)) := by
    field_simp [hpos.ne']
    ring
  rw [h1, div_le_iff₀ hpos]
  have hexp : 0 < Real.exp (-γ) := Real.exp_pos (-γ)
  nlinarith

lemma ceFisherWeight_lt_one (γ : ℝ) : ceFisherWeight γ < 1 := by
  unfold ceFisherWeight
  have hp : 0 < ceProb γ := ceProb_pos γ
  have h1 : ceProb γ < 1 := ceProb_lt_one γ
  nlinarith

/-- Exact value of the binary Cross-Entropy Fisher weight at zero margin:
`sigmoid 0 * (1 - sigmoid 0) = 1 / 4`. -/
lemma ce_fisher_weight_at_zero : sigmoid 0 * (1 - sigmoid 0) = 1 / 4 := by
  unfold sigmoid ceProb
  rw [neg_zero, Real.exp_zero]
  norm_num

/-- Unattenuated Fisher-envelope bound: for every margin `γ : ℝ`,
`sigmoid γ * (1 - sigmoid γ) ≤ exp(-|γ|)`, bounding Fisher-weighted curvature relative to
the unattenuated (`p(1 - p) ↦ 1`) Jacobian reference envelope `\bar{λ}_w`. -/
lemma ce_fisher_weight_le_exp_neg (γ : ℝ) :
    sigmoid γ * (1 - sigmoid γ) ≤ Real.exp (-|γ|) := by
  by_cases hγ : 0 ≤ γ
  · rw [abs_of_nonneg hγ]
    have hp_le1 : sigmoid γ ≤ 1 := (ceProb_lt_one γ).le
    have h1m_nn : 0 ≤ 1 - sigmoid γ := sub_nonneg.mpr hp_le1
    calc sigmoid γ * (1 - sigmoid γ)
        ≤ 1 * (1 - sigmoid γ) := mul_le_mul_of_nonneg_right hp_le1 h1m_nn
      _ = 1 - ceProb γ := one_mul _
      _ ≤ Real.exp (-γ) := ce_residual_tail γ
  · push Not at hγ
    rw [abs_of_neg hγ, neg_neg]
    have hden : 0 < 1 + Real.exp (-γ) := by positivity
    have hp_le_exp : sigmoid γ ≤ Real.exp γ := by
      unfold sigmoid ceProb
      rw [← one_div, div_le_iff₀ hden]
      have hprod : Real.exp γ * (1 + Real.exp (-γ)) = Real.exp γ + 1 := by
        rw [mul_add, mul_one, ← Real.exp_add, add_neg_cancel, Real.exp_zero]
      linarith [Real.exp_pos γ]
    have h1m_le1 : 1 - sigmoid γ ≤ 1 := by linarith [ceProb_pos γ]
    have h1m_nn : 0 ≤ 1 - sigmoid γ := sub_nonneg.mpr (ceProb_lt_one γ).le
    calc sigmoid γ * (1 - sigmoid γ)
        ≤ Real.exp γ * 1 :=
          mul_le_mul hp_le_exp h1m_le1 h1m_nn (Real.exp_pos γ).le
      _ = Real.exp γ := mul_one _

/-- Zero-margin-referenced Fisher bound: because `sigmoid 0 * (1 - sigmoid 0) = 1 / 4`,
`sigmoid γ * (1 - sigmoid γ) ≤ 4 * exp(-|γ|) * (sigmoid 0 * (1 - sigmoid 0))` for all `γ : ℝ`
(bounding curvature by `4 e^{-|γ|} λ_w|_{γ=0}`). -/
lemma ce_fisher_weight_le_four_exp_neg_mul_at_zero (γ : ℝ) :
    sigmoid γ * (1 - sigmoid γ) ≤
      4 * Real.exp (-|γ|) * (sigmoid 0 * (1 - sigmoid 0)) := by
  rw [ce_fisher_weight_at_zero]
  linarith [ce_fisher_weight_le_exp_neg γ]

lemma deriv_deriv_sqLoss (y f : ℝ) : deriv (deriv (sqLoss y)) f = 1 := by
  have hd1 : deriv (sqLoss y) = fun x => x - y := by
    funext x
    have h : HasDerivAt (sqLoss y) (x - y) x := by
      unfold sqLoss
      have hsub : HasDerivAt (fun t : ℝ => t - y) 1 x := (hasDerivAt_id x).sub_const y
      have hsq : HasDerivAt (fun t : ℝ => (t - y) ^ 2) (2 * (x - y) ^ (2 - 1) * 1) x :=
        hsub.pow 2
      have hmul := hsq.const_mul (1 / 2 : ℝ)
      convert hmul using 1
      ring
    exact h.deriv
  rw [hd1]
  have hd2 : HasDerivAt (fun x : ℝ => x - y) 1 f := (hasDerivAt_id f).sub_const y
  exact hd2.deriv

private lemma sgdStep_and_commutator_preserve_stratum
    {ι V : Type*} [DecidableEq ι] [AddCommGroup V] [Module ℝ V]
    (π : Setoid ι) (η : ℝ) {g₁ g₂ : (ι → V) → (ι → V)}
    (hg₁ : ∀ σ, preservesPartition π σ → ∀ θ, g₁ (unitPermAction σ θ) = unitPermAction σ (g₁ θ))
    (hg₂ : ∀ σ, preservesPartition π σ → ∀ θ, g₂ (unitPermAction σ θ) = unitPermAction σ (g₂ θ))
    {θ : ι → V} (hθ : θ ∈ stratumSubmodule π) :
    sgdStepMap η g₁ θ ∈ stratumSubmodule π ∧
      Paper.Vanilla.sgdComm g₁ g₂ η θ ∈ stratumSubmodule π := by
  have hgrad_mem : ∀ (g : (ι → V) → (ι → V)),
      (∀ σ, preservesPartition π σ → ∀ ϑ, g (unitPermAction σ ϑ) = unitPermAction σ (g ϑ)) →
      ∀ {ϑ : ι → V}, ϑ ∈ stratumSubmodule π → g ϑ ∈ stratumSubmodule π := by
    intro g hg ϑ hϑ i j hij
    let σ : Equiv.Perm ι := Equiv.swap i j
    have hσ : preservesPartition π σ := by
      intro k
      by_cases hki : k = i
      · subst hki
        simp only [σ, Equiv.swap_apply_left]
        exact π.symm hij
      · by_cases hkj : k = j
        · subst hkj
          simp only [σ, Equiv.swap_apply_right]
          exact hij
        · simp only [σ, Equiv.swap_apply_of_ne_of_ne hki hkj]
          exact π.refl k
    have hfix : unitPermAction σ ϑ = ϑ := by
      funext k
      exact hϑ (σ k) k (hσ k)
    have hge : g ϑ = unitPermAction σ (g ϑ) := by
      calc g ϑ = g (unitPermAction σ ϑ) := by rw [hfix]
        _ = unitPermAction σ (g ϑ) := hg σ hσ ϑ
    have hval := congrArg (fun f => f i) hge
    simpa [unitPermAction, σ] using hval
  have hstep_mem : ∀ (g : (ι → V) → (ι → V)),
      (∀ σ, preservesPartition π σ → ∀ ϑ, g (unitPermAction σ ϑ) = unitPermAction σ (g ϑ)) →
      ∀ {ϑ : ι → V}, ϑ ∈ stratumSubmodule π → sgdStepMap η g ϑ ∈ stratumSubmodule π := by
    intro g hg ϑ hϑ
    unfold sgdStepMap Paper.Vanilla.sgdStep
    exact sub_mem hϑ ((stratumSubmodule π).smul_mem η (hgrad_mem g hg hϑ))
  have h1 : sgdStepMap η g₁ θ ∈ stratumSubmodule π := hstep_mem g₁ hg₁ hθ
  have h2 : sgdStepMap η g₂ θ ∈ stratumSubmodule π := hstep_mem g₂ hg₂ hθ
  have h12 : sgdStepMap η g₂ (sgdStepMap η g₁ θ) ∈ stratumSubmodule π := hstep_mem g₂ hg₂ h1
  have h21 : sgdStepMap η g₁ (sgdStepMap η g₂ θ) ∈ stratumSubmodule π := hstep_mem g₁ hg₁ h2
  refine ⟨h1, ?_⟩
  unfold Paper.Vanilla.sgdComm
  exact sub_mem h12 h21

/-! ## Section 2: Bridge 5C Core Lemmas & Theorems -/

/-- **Lemma 5C.1 (Zero-Seed Converse / Exact Symmetry Obstruction)**:
If `θ 0 ∈ stratumSubmodule π` and every SGD step gradient `g t` is `S_π`-equivariant,
then `θ t ∈ stratumSubmodule π` for all `t : ℕ` (so the transverse component in
`F_{π_{k+1}} ∩ F_{π_k}⊥` remains identically `0` forever). -/
lemma trajectory_trapped_in_stratum_of_zero_seed
    {ι V : Type*} [DecidableEq ι] [AddCommGroup V] [Module ℝ V]
    (π : Setoid ι) (η : ℝ) (g : ℕ → (ι → V) → (ι → V))
    (hg_eq : ∀ t σ, preservesPartition π σ →
      ∀ θ, g t (unitPermAction σ θ) = unitPermAction σ (g t θ))
    (θ : ℕ → (ι → V))
    (hθ0 : θ 0 ∈ stratumSubmodule π)
    (hstep : ∀ t, θ (t + 1) = sgdStepMap η (g t) (θ t)) :
    ∀ t : ℕ, θ t ∈ stratumSubmodule π := by
  intro t
  induction t with
  | zero => exact hθ0
  | succ n ih =>
    rw [hstep n]
    exact (sgdStep_and_commutator_preserve_stratum π η (hg_eq n) (hg_eq n) ih).1

/-- **Lemma 5C.2a (Exact ReLU Coupled Transverse Eigenmode Identity — Level 3-3)**:
For any step size `η`, coherent alignment rate `γ`, and orthogonal leak `e_perp`,
the symmetric and antisymmetric modes `s₊ = (u_w + δ_v) / 2`, `s₋ = (u_w - δ_v) / 2`
of the exact active-cone ReLU transverse update
`u_w' = u_w + η * γ * δ_v`, `δ_v' = δ_v + η * γ * u_w + η * e_perp`
decouple identically as `s₊' = (1 + η * γ) * s₊ + (η / 2) * e_perp` and
`s₋' = (1 - η * γ) * s₋ - (η / 2) * e_perp`. -/
lemma relu_transverse_eigenmode_update (η γ u_w δ_v e_perp : ℝ) :
    let u_w' := u_w + η * γ * δ_v
    let δ_v' := δ_v + η * γ * u_w + η * e_perp
    (u_w' + δ_v') / 2 = (1 + η * γ) * ((u_w + δ_v) / 2) + (η / 2) * e_perp ∧
    (u_w' - δ_v') / 2 = (1 - η * γ) * ((u_w - δ_v) / 2) - (η / 2) * e_perp := by
  dsimp only
  constructor <;> ring

/-- **Lemma 5C.3a (Uniform Multi-Stage CE Margin-Notch Retention)**:
Generalizes `two_zone_ce_notch_retention` to any uniform total interference bound `κ ≥ 0`.
Guarantees `m (t_star + r) ≥ M_buf - η * κ > 0` and
`1 - ceProb (m (t_star + r)) ≤ exp (-(M_buf - η * κ))` for all `r : ℕ`. -/
lemma ce_notch_retention_uniform
    {m : ℕ → ℝ} {η g_self κ M₀ M_buf : ℝ} {t_star : ℕ}
    (hη : 0 < η) (hg : 0 < g_self) (hκ : 0 ≤ κ)
    (hM_buf_le : M_buf ≤ M₀)
    (hrepair : κ ≤ g_self * (1 - ceProb M_buf))
    (hbuf : η * κ < M_buf)
    (hinit : M₀ ≤ m t_star)
    (hstep : ∀ t : ℕ, t_star ≤ t →
      m t + η * (g_self * (1 - ceProb (m t)) - κ) ≤ m (t + 1)) :
    let M_floor := M_buf - η * κ
    0 < M_floor ∧
      ∀ r : ℕ, M_floor ≤ m (t_star + r) ∧
        1 - ceProb (m (t_star + r)) ≤ Real.exp (-M_floor) := by
  dsimp only
  have hfloor_pos : 0 < M_buf - η * κ := by linarith
  have hmargin : ∀ r : ℕ, M_buf - η * κ ≤ m (t_star + r) := by
    intro r
    induction r with
    | zero =>
      simp only [Nat.add_zero]
      have hηκ : 0 ≤ η * κ := mul_nonneg hη.le hκ
      linarith
    | succ r ih =>
      have hge : t_star ≤ t_star + r := Nat.le_add_right t_star r
      have hrec := hstep (t_star + r) hge
      have hidx : t_star + (r + 1) = (t_star + r) + 1 := by omega
      rw [hidx]
      by_cases hzone : M_buf ≤ m (t_star + r)
      · have hres_pos : 0 ≤ 1 - ceProb (m (t_star + r)) := by
          linarith [ceProb_lt_one (m (t_star + r))]
        have hself_nonneg : 0 ≤ g_self * (1 - ceProb (m (t_star + r))) :=
          mul_nonneg hg.le hres_pos
        nlinarith
      · push Not at hzone
        have hp_lt : ceProb (m (t_star + r)) < ceProb M_buf := ceProb_strictMono hzone
        have hres_gt : 1 - ceProb M_buf < 1 - ceProb (m (t_star + r)) := by linarith
        have hgain : κ ≤ g_self * (1 - ceProb (m (t_star + r))) := by
          have hmul : g_self * (1 - ceProb M_buf) < g_self * (1 - ceProb (m (t_star + r))) :=
            mul_lt_mul_of_pos_left hres_gt hg
          linarith
        nlinarith
  refine ⟨hfloor_pos, fun r => ⟨hmargin r, ?_⟩⟩
  calc 1 - ceProb (m (t_star + r))
      ≤ Real.exp (-m (t_star + r)) := ce_residual_tail (m (t_star + r))
    _ ≤ Real.exp (-(M_buf - η * κ)) := Real.exp_le_exp.mpr (neg_le_neg (hmargin r))

/-- **Lemma 5C.3b (Post-Saturation Transverse Gradient Dominance)**:
When `m_k ≥ M_floor` and `m_{k+1} ≤ M_pre` with `g_k * exp (-M_floor) < g_{k+1} * (1 - ceProb M_pre)`,
the stage-`(k+1)` CE gradient strictly dominates the attenuated stage-`k` CE gradient. -/
lemma ce_post_saturation_gradient_dominance
    {g_k g_next m_k m_next M_floor M_pre : ℝ}
    (hg_k : 0 < g_k) (hg_next : 0 < g_next)
    (hm_k : M_floor ≤ m_k) (hm_next : m_next ≤ M_pre)
    (hdom : g_k * Real.exp (-M_floor) < g_next * (1 - ceProb M_pre)) :
    g_k * (1 - ceProb m_k) < g_next * (1 - ceProb m_next) := by
  have hk_tail : 1 - ceProb m_k ≤ Real.exp (-M_floor) :=
    (ce_residual_tail m_k).trans (Real.exp_le_exp.mpr (neg_le_neg hm_k))
  have hk_mul : g_k * (1 - ceProb m_k) ≤ g_k * Real.exp (-M_floor) :=
    mul_le_mul_of_nonneg_left hk_tail hg_k.le
  have hnext_res : 1 - ceProb M_pre ≤ 1 - ceProb m_next := by
    linarith [ceProb_mono hm_next]
  have hnext_mul : g_next * (1 - ceProb M_pre) ≤ g_next * (1 - ceProb m_next) :=
    mul_le_mul_of_nonneg_left hnext_res hg_next.le
  linarith

/-- Amplification step count `N_amp(ε₀, r_star, η, γ_min)`. -/
def ampSteps (ε₀ r_star η γ_min : ℝ) : ℕ :=
  if r_star ≤ ε₀ then 0
  else Nat.ceil (Real.log (r_star / ε₀) / Real.log (1 + η * γ_min))

/-- Elementary bound: `(1 + η * γ_min) ^ ampSteps ε₀ r_star η γ_min * ε₀ ≥ r_star`. -/
lemma ampSteps_spec {ε₀ r_star η γ_min : ℝ}
    (hε : 0 < ε₀) (hr : 0 < r_star) (hη : 0 < η) (hγ : 0 < γ_min) :
    r_star ≤ (1 + η * γ_min) ^ ampSteps ε₀ r_star η γ_min * ε₀ := by
  unfold ampSteps
  split_ifs with hle
  · simpa using hle
  · push Not at hle
    have hηγ : 0 < η * γ_min := mul_pos hη hγ
    have hbase_gt : 1 < 1 + η * γ_min := by linarith
    have hbase_pos : 0 < 1 + η * γ_min := by linarith
    have hlog_base : 0 < Real.log (1 + η * γ_min) := Real.log_pos hbase_gt
    set N := Nat.ceil (Real.log (r_star / ε₀) / Real.log (1 + η * γ_min))
    have hceil : Real.log (r_star / ε₀) / Real.log (1 + η * γ_min) ≤ (N : ℝ) :=
      Nat.le_ceil _
    have hlog_mul : Real.log (r_star / ε₀) ≤ (N : ℝ) * Real.log (1 + η * γ_min) :=
      (div_le_iff₀ hlog_base).mp hceil
    have hlog_pow : Real.log ((1 + η * γ_min) ^ N) = (N : ℝ) * Real.log (1 + η * γ_min) :=
      Real.log_pow (1 + η * γ_min) N
    rw [← hlog_pow] at hlog_mul
    have hratio_pos : 0 < r_star / ε₀ := div_pos hr hε
    have hpow_pos : 0 < (1 + η * γ_min) ^ N := pow_pos hbase_pos N
    have hratio_le : r_star / ε₀ ≤ (1 + η * γ_min) ^ N :=
      (Real.log_le_log_iff hratio_pos hpow_pos).mp hlog_mul
    exact (div_le_iff₀ hε).mp hratio_le

/-- Elementary upper bound: for `ε₀ < r_star`,
`ampSteps ≤ ((1 + η * γ_min) / (η * γ_min)) * log (r_star / ε₀) + 1`. -/
lemma ampSteps_le {ε₀ r_star η γ_min : ℝ}
    (hε : 0 < ε₀) (hlt : ε₀ < r_star) (hη : 0 < η) (hγ : 0 < γ_min) :
    (ampSteps ε₀ r_star η γ_min : ℝ) ≤
      ((1 + η * γ_min) / (η * γ_min)) * Real.log (r_star / ε₀) + 1 := by
  unfold ampSteps
  have hnotle : ¬ r_star ≤ ε₀ := not_le.mpr hlt
  simp only [hnotle, ↓reduceIte]
  have hηγ : 0 < η * γ_min := mul_pos hη hγ
  have hbase_gt : 1 < 1 + η * γ_min := by linarith
  have hbase_pos : 0 < 1 + η * γ_min := by linarith
  have hlog_base : 0 < Real.log (1 + η * γ_min) := Real.log_pos hbase_gt
  have hratio_gt : 1 < r_star / ε₀ := (one_lt_div hε).mpr hlt
  have hlog_ratio : 0 < Real.log (r_star / ε₀) := Real.log_pos hratio_gt
  have hdiv_nonneg : 0 ≤ Real.log (r_star / ε₀) / Real.log (1 + η * γ_min) :=
    div_nonneg hlog_ratio.le hlog_base.le
  have hceil_lt : (Nat.ceil (Real.log (r_star / ε₀) / Real.log (1 + η * γ_min)) : ℝ) <
      Real.log (r_star / ε₀) / Real.log (1 + η * γ_min) + 1 :=
    Nat.ceil_lt_add_one hdiv_nonneg
  have hlog_lb : η * γ_min / (1 + η * γ_min) ≤ Real.log (1 + η * γ_min) := by
    have h1 := Real.one_sub_inv_le_log_of_pos hbase_pos
    have hEq : 1 - (1 + η * γ_min)⁻¹ = η * γ_min / (1 + η * γ_min) := by
      field_simp [hbase_pos.ne']
      ring
    linarith
  have hfrac_pos : 0 < η * γ_min / (1 + η * γ_min) := div_pos hηγ hbase_pos
  have hinv_le : (Real.log (1 + η * γ_min))⁻¹ ≤ (η * γ_min / (1 + η * γ_min))⁻¹ :=
    (inv_le_inv₀ hlog_base hfrac_pos).mpr hlog_lb
  have hdiv_le : Real.log (r_star / ε₀) / Real.log (1 + η * γ_min) ≤
      ((1 + η * γ_min) / (η * γ_min)) * Real.log (r_star / ε₀) := by
    rw [div_eq_mul_inv]
    calc Real.log (r_star / ε₀) * (Real.log (1 + η * γ_min))⁻¹
        ≤ Real.log (r_star / ε₀) * (η * γ_min / (1 + η * γ_min))⁻¹ :=
          mul_le_mul_of_nonneg_left hinv_le hlog_ratio.le
      _ = ((1 + η * γ_min) / (η * γ_min)) * Real.log (r_star / ε₀) := by
          rw [inv_div]; ring
  linarith

end
end
end Paper.Math.Splitting.Multistage
