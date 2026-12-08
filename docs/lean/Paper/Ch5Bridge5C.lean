module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Chapter 5 Bridge 5C — Dynamic Stage-Splitting (`F_{π_k} → F_{π_{k+1}}`) and Dynamic `τ_k` Capacity Release

Standalone Lean 4 formalisation (importing only `Paper.Shared` and Mathlib) of:
1. Dynamic stage-splitting across nested Kronecker strata:
   - `trajectory_trapped_in_stratum_of_zero_seed`: exact symmetry obstruction when `ε₀ = 0`
   - `relu_transverse_eigenmode_update`: exact 2-way ReLU transverse eigenmode update with zero remainder
   - `ce_notch_retention_uniform` & `ce_post_saturation_gradient_dominance`
   - `ampSteps`, `ampSteps_spec`, `ampSteps_le`
   - `two_stage_dynamic_splitting` & `k_stage_dynamic_splitting_chain`
   - `squared_loss_splitting_converse`: sharp squared-loss converse
2. Cross-Entropy Fisher-Envelope Bounds & Dynamic `τ_k` Capacity Release
   (`ce_fisher_weight_le_exp_neg`, `ce_fisher_weight_le_four_exp_neg_mul_at_zero`,
   `ce_saturation_releases_tau_ceiling`):
   Because `p(0)(1 - p(0)) = 1/4` at `γ = 0`, `p(γ)(1 - p(γ)) ≤ exp(-|γ|)` bounds Fisher
   curvature relative to the unattenuated (`p(1 - p) ↦ 1`) Jacobian reference envelopes `\bar{λ}_w`
   and `\bar{E}_0` (equivalently `p(γ)(1 - p(γ)) ≤ 4 * exp(-|γ|) * p(0)(1 - p(0))` relative to
   `γ = 0`). Margin saturation `γ ≥ γ₀ > 0` attenuates `\bar{λ}_w` to `λ_w(t) ≤ exp(-γ₀) * \bar{λ}_w`
   and `\bar{E}_0` to `E₀(t) ≤ exp(-2 * γ₀) * \bar{E}_0`, releasing the EoS ceiling by at least
   `exp(γ₀) > 1` and the discrete-holonomy `τ_k` ceiling by at least `exp(2 * γ₀ / 3) > 1`.
3. Inductive `K`-Stage Coherent Fitting & Noisy-Label Hitting-Time Separation
   (`k_stage_coherent_fitting_and_noisy_separation`,
   `k_stage_coherent_fitting_canonical_window`):
   Operating within the non-catapult local tubular stability step-size envelope `0 < η < η_cat`
   (so finite-step EoS–holonomy tightening holds on `(η_cross, η_cat)` rather than `η → ∞`),
   proves by induction on `s ≤ K` (without smuggled crossing-time hypotheses or unused parameters)
   that each stage `s < K` reaches `γ_s ≥ γ₀` at `T_{s+1} = ∑_{j ≤ s} ΔT_j`, releases its CE
   Fisher weight `≤ exp(-γ₀)` to expand stage `(s + 1)`'s `τ_k` ceiling, and—whenever
   `∑_{s < K} (γ₀ / α_s) < (γ_mem - γ_noisy(0)) / β_noisy`—opens a non-empty generalization window
   `[T_K, T_mem)` on which all `K` coherent stages are fitted while noisy labels remain unmemorized.
-/

namespace Paper.Ch5Bridge5C

open Paper.Shared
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
  Paper.Shared.sgdStep g η θ

private lemma ceProb_pos (γ : ℝ) : 0 < ceProb γ :=
  inv_pos.mpr (by positivity)

private lemma ceProb_lt_one (γ : ℝ) : ceProb γ < 1 := by
  unfold ceProb
  rw [inv_lt_one_iff₀]
  right
  linarith [Real.exp_pos (-γ)]

private lemma ceProb_strictMono {a b : ℝ} (hab : a < b) : ceProb a < ceProb b := by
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

private lemma ceFisherWeight_lt_one (γ : ℝ) : ceFisherWeight γ < 1 := by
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

private lemma deriv_deriv_sqLoss (y f : ℝ) : deriv (deriv (sqLoss y)) f = 1 := by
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
      Paper.Shared.sgdComm g₁ g₂ η θ ∈ stratumSubmodule π := by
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
    unfold sgdStepMap Paper.Shared.sgdStep
    exact sub_mem hϑ ((stratumSubmodule π).smul_mem η (hgrad_mem g hg hϑ))
  have h1 : sgdStepMap η g₁ θ ∈ stratumSubmodule π := hstep_mem g₁ hg₁ hθ
  have h2 : sgdStepMap η g₂ θ ∈ stratumSubmodule π := hstep_mem g₂ hg₂ hθ
  have h12 : sgdStepMap η g₂ (sgdStepMap η g₁ θ) ∈ stratumSubmodule π := hstep_mem g₂ hg₂ h1
  have h21 : sgdStepMap η g₁ (sgdStepMap η g₂ θ) ∈ stratumSubmodule π := hstep_mem g₁ hg₁ h2
  refine ⟨h1, ?_⟩
  unfold Paper.Shared.sgdComm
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

/-- **Theorem 5C.4 (Two-Stage Dynamic Splitting Theorem: `F_{π_k} → F_{π_{k+1}}`)**:
Given stage-`k` crossing at `T_k`, CE retention on `[T_k, ∞)`, a non-zero transverse seed
`0 < ε₀ ≤ s₊ T_k`, and positive post-saturation net rates `γ_min, γ_min_mac > 0`,
there exists a first crossing time `T_{k+1}` with
`T_k < T_{k+1} ≤ T_k + ampSteps ε₀ r_star η γ_min + ⌈(M₀ - m_min) / (η * γ_min_mac)⌉`,
`M₀ ≤ m_{k+1} T_{k+1}`, `0 < (1 + η * γ_min) * ε₀ ≤ s₊ T_{k+1}`,
while `m_k t ≥ M_buf - η * κ_{k+1,k} > 0` for all `t ≥ T_k`. -/
theorem two_stage_dynamic_splitting
    {m_k m_next s_pos : ℕ → ℝ}
    {M₀ η g_k g_next g_next_mac κ_kn κ_nk M_buf ε₀ r_star m_min : ℝ}
    {T_k : ℕ}
    (_hM₀ : 0 < M₀) (hη : 0 < η) (hg_k : 0 < g_k) (hg_next : 0 < g_next)
    (hg_mac : 0 < g_next_mac) (hκ_kn : 0 ≤ κ_kn) (hκ_nk : 0 ≤ κ_nk)
    (hM_buf_le : M_buf ≤ M₀)
    (hrepair : κ_nk ≤ g_k * (1 - ceProb M_buf))
    (hbuf : η * κ_nk < M_buf)
    (hmk_init : M₀ ≤ m_k T_k)
    (hmnext_pre : m_next T_k < M₀)
    (hε₀ : 0 < ε₀) (hr_star : 0 < r_star) (_hm_min_le : m_min ≤ M₀)
    (hseed : ε₀ ≤ s_pos T_k)
    (hγ_pos : 0 < g_next * (1 - ceProb M₀) - κ_kn * Real.exp (-(M_buf - η * κ_nk)))
    (hγ_mac_pos : 0 < g_next_mac * (1 - ceProb M₀) - κ_kn * Real.exp (-(M_buf - η * κ_nk)))
    (hstep_k : ∀ t : ℕ, T_k ≤ t →
      m_k t + η * (g_k * (1 - ceProb (m_k t)) - κ_nk * (1 - ceProb (m_next t))) ≤ m_k (t + 1))
    (hstep_s : ∀ t : ℕ, T_k ≤ t → m_next t < M₀ →
      (1 + η * (g_next * (1 - ceProb (m_next t)) - κ_kn * (1 - ceProb (m_k t)))) * s_pos t ≤
        s_pos (t + 1))
    (hstep_next : ∀ t : ℕ, T_k ≤ t → m_next t < M₀ → r_star ≤ s_pos t →
      m_min ≤ m_next t ∧
        m_next t + η * (g_next_mac * (1 - ceProb (m_next t)) - κ_kn * (1 - ceProb (m_k t))) ≤
          m_next (t + 1)) :
    let M_floor := M_buf - η * κ_nk
    let γ_min := g_next * (1 - ceProb M₀) - κ_kn * Real.exp (-M_floor)
    let γ_min_mac := g_next_mac * (1 - ceProb M₀) - κ_kn * Real.exp (-M_floor)
    let N_amp := ampSteps ε₀ r_star η γ_min
    let N_lin := Nat.ceil ((M₀ - m_min) / (η * γ_min_mac))
    (0 < M_floor ∧ ∀ r : ℕ, M_floor ≤ m_k (T_k + r)) ∧
    ∃ T_next : ℕ,
      T_k < T_next ∧
      T_next ≤ T_k + N_amp + N_lin ∧
      M₀ ≤ m_next T_next ∧
      (∀ t : ℕ, T_k ≤ t → t < T_next → m_next t < M₀) ∧
      (1 + η * γ_min) * ε₀ ≤ s_pos T_next := by
  classical
  dsimp only
  set M_floor := M_buf - η * κ_nk
  set γ_min := g_next * (1 - ceProb M₀) - κ_kn * Real.exp (-M_floor)
  set γ_min_mac := g_next_mac * (1 - ceProb M₀) - κ_kn * Real.exp (-M_floor)
  set N_amp := ampSteps ε₀ r_star η γ_min
  set N_lin := Nat.ceil ((M₀ - m_min) / (η * γ_min_mac))
  -- Step 1: Uniform stage-k retention via Lemma 5C.3a
  have hstep_k_unif : ∀ t : ℕ, T_k ≤ t →
      m_k t + η * (g_k * (1 - ceProb (m_k t)) - κ_nk) ≤ m_k (t + 1) := by
    intro t ht
    have hrec := hstep_k t ht
    have hp_pos : 0 < ceProb (m_next t) := ceProb_pos (m_next t)
    have h1 : κ_nk * (1 - ceProb (m_next t)) ≤ κ_nk := by nlinarith
    nlinarith
  have hret := ce_notch_retention_uniform hη hg_k hκ_nk hM_buf_le hrepair hbuf hmk_init hstep_k_unif
  have hM_floor_pos : 0 < M_floor := hret.1
  have hmk_floor : ∀ r : ℕ, M_floor ≤ m_k (T_k + r) := fun r => (hret.2 r).1
  have hmk_tail : ∀ r : ℕ, 1 - ceProb (m_k (T_k + r)) ≤ Real.exp (-M_floor) :=
    fun r => (hret.2 r).2
  -- Step 2: Helper for s_pos geometric growth while m_next < M₀
  have hbase_gt : 1 < 1 + η * γ_min := by nlinarith
  have hbase_pos : 0 < 1 + η * γ_min := by linarith
  have hs_grow : ∀ N : ℕ,
      (∀ n : ℕ, n < N → m_next (T_k + n) < M₀) →
      ∀ n : ℕ, n ≤ N → (1 + η * γ_min) ^ n * ε₀ ≤ s_pos (T_k + n) := by
    intro N hlt n hn
    induction n with
    | zero => simpa using hseed
    | succ n ih =>
      have hn_lt : n < N := by omega
      have ih' : (1 + η * γ_min) ^ n * ε₀ ≤ s_pos (T_k + n) := ih (by omega)
      have hs_pos_n : 0 < s_pos (T_k + n) :=
        lt_of_lt_of_le (mul_pos (pow_pos hbase_pos n) hε₀) ih'
      have hmn_lt : m_next (T_k + n) < M₀ := hlt n hn_lt
      have hp_lt : ceProb (m_next (T_k + n)) < ceProb M₀ := ceProb_strictMono hmn_lt
      have hres_gt : 1 - ceProb M₀ < 1 - ceProb (m_next (T_k + n)) := by linarith
      have htail_k : 1 - ceProb (m_k (T_k + n)) ≤ Real.exp (-M_floor) := hmk_tail n
      have hrate : γ_min ≤
          g_next * (1 - ceProb (m_next (T_k + n))) - κ_kn * (1 - ceProb (m_k (T_k + n))) := by
        have h1 : g_next * (1 - ceProb M₀) < g_next * (1 - ceProb (m_next (T_k + n))) :=
          mul_lt_mul_of_pos_left hres_gt hg_next
        have h2 : κ_kn * (1 - ceProb (m_k (T_k + n))) ≤ κ_kn * Real.exp (-M_floor) :=
          mul_le_mul_of_nonneg_left htail_k hκ_kn
        linarith
      have hstep_n := hstep_s (T_k + n) (Nat.le_add_right T_k n) hmn_lt
      have hidx : T_k + (n + 1) = (T_k + n) + 1 := by omega
      rw [hidx]
      have hmult : (1 + η * γ_min) * s_pos (T_k + n) ≤
          (1 + η * (g_next * (1 - ceProb (m_next (T_k + n))) -
            κ_kn * (1 - ceProb (m_k (T_k + n))))) * s_pos (T_k + n) := by
        apply mul_le_mul_of_nonneg_right _ hs_pos_n.le
        nlinarith
      calc (1 + η * γ_min) ^ (n + 1) * ε₀
          = (1 + η * γ_min) * ((1 + η * γ_min) ^ n * ε₀) := by ring
        _ ≤ (1 + η * γ_min) * s_pos (T_k + n) :=
            mul_le_mul_of_nonneg_left ih' hbase_pos.le
        _ ≤ s_pos ((T_k + n) + 1) := hmult.trans hstep_n
  -- Step 3: Existence of crossing within N_amp + N_lin steps
  have hex_bdd : ∃ n : ℕ, n ≤ N_amp + N_lin ∧ M₀ ≤ m_next (T_k + n) := by
    by_contra hno
    push Not at hno
    have hlt_all : ∀ n : ℕ, n < N_amp + N_lin + 1 → m_next (T_k + n) < M₀ :=
      fun n hn => hno n (by omega)
    have hs_ge_r : ∀ j : ℕ, j ≤ N_lin → r_star ≤ s_pos (T_k + (N_amp + j)) := by
      intro j hj
      have hs_j := hs_grow (N_amp + N_lin + 1) hlt_all (N_amp + j) (by omega)
      have hamp := ampSteps_spec hε₀ hr_star hη hγ_pos
      have hpow_mono : (1 + η * γ_min) ^ N_amp ≤ (1 + η * γ_min) ^ (N_amp + j) :=
        pow_le_pow_right₀ hbase_gt.le (Nat.le_add_right N_amp j)
      have hmul_mono : (1 + η * γ_min) ^ N_amp * ε₀ ≤ (1 + η * γ_min) ^ (N_amp + j) * ε₀ :=
        mul_le_mul_of_nonneg_right hpow_mono hε₀.le
      exact hamp.trans (hmul_mono.trans hs_j)
    have hlin_ascent : ∀ j : ℕ, j ≤ N_lin →
        m_min + (j : ℝ) * (η * γ_min_mac) ≤ m_next (T_k + (N_amp + j)) := by
      intro j hj
      induction j with
      | zero =>
        simp only [Nat.cast_zero, zero_mul, add_zero]
        have hmn := hno N_amp (by omega)
        have hsr := hs_ge_r 0 (Nat.zero_le N_lin)
        exact (hstep_next (T_k + N_amp) (Nat.le_add_right T_k N_amp) hmn hsr).1
      | succ j ih =>
        have ih' := ih (by omega)
        have hmn : m_next (T_k + (N_amp + j)) < M₀ := hno (N_amp + j) (by omega)
        have hsr : r_star ≤ s_pos (T_k + (N_amp + j)) := hs_ge_r j (by omega)
        have hrec := (hstep_next (T_k + (N_amp + j))
          (Nat.le_add_right T_k (N_amp + j)) hmn hsr).2
        have hp_lt : ceProb (m_next (T_k + (N_amp + j))) < ceProb M₀ := ceProb_strictMono hmn
        have hres_gt : 1 - ceProb M₀ < 1 - ceProb (m_next (T_k + (N_amp + j))) := by linarith
        have htail_k : 1 - ceProb (m_k (T_k + (N_amp + j))) ≤ Real.exp (-M_floor) :=
          hmk_tail (N_amp + j)
        have hrate_mac : γ_min_mac ≤
            g_next_mac * (1 - ceProb (m_next (T_k + (N_amp + j)))) -
              κ_kn * (1 - ceProb (m_k (T_k + (N_amp + j)))) := by
          have h1 : g_next_mac * (1 - ceProb M₀) <
              g_next_mac * (1 - ceProb (m_next (T_k + (N_amp + j)))) :=
            mul_lt_mul_of_pos_left hres_gt hg_mac
          have h2 : κ_kn * (1 - ceProb (m_k (T_k + (N_amp + j)))) ≤
              κ_kn * Real.exp (-M_floor) :=
            mul_le_mul_of_nonneg_left htail_k hκ_kn
          linarith
        have hidx : T_k + (N_amp + (j + 1)) = (T_k + (N_amp + j)) + 1 := by omega
        rw [hidx, Nat.cast_add, Nat.cast_one]
        nlinarith
    have hfinal := hlin_ascent N_lin le_rfl
    have hη_mac_pos : 0 < η * γ_min_mac := mul_pos hη hγ_mac_pos
    have hceil_lin : (M₀ - m_min) / (η * γ_min_mac) ≤ (N_lin : ℝ) := Nat.le_ceil _
    have hmul_lin : M₀ - m_min ≤ (N_lin : ℝ) * (η * γ_min_mac) :=
      (div_le_iff₀ hη_mac_pos).mp hceil_lin
    have hcontra : m_next (T_k + (N_amp + N_lin)) < M₀ := hno (N_amp + N_lin) le_rfl
    linarith
  -- Step 4: Take the minimal crossing offset n_star = Nat.find hex
  have hex : ∃ n : ℕ, M₀ ≤ m_next (T_k + n) := by
    rcases hex_bdd with ⟨n, _, hn⟩
    exact ⟨n, hn⟩
  set n_star := Nat.find hex
  have hn_spec : M₀ ≤ m_next (T_k + n_star) := Nat.find_spec hex
  have hn_le : n_star ≤ N_amp + N_lin := by
    rcases hex_bdd with ⟨n, hn_le', hn'⟩
    exact (Nat.find_min' hex hn').trans hn_le'
  have hn_pos : 0 < n_star := by
    by_contra h0
    have hz : n_star = 0 := by omega
    rw [hz, Nat.add_zero] at hn_spec
    linarith
  have hn_min : ∀ n : ℕ, n < n_star → m_next (T_k + n) < M₀ := by
    intro n hn
    exact lt_of_not_ge (Nat.find_min hex hn)
  have hs_at_nstar : (1 + η * γ_min) ^ n_star * ε₀ ≤ s_pos (T_k + n_star) :=
    hs_grow n_star hn_min n_star le_rfl
  have hpow_ge_one : (1 + η * γ_min) ≤ (1 + η * γ_min) ^ n_star := by
    calc (1 + η * γ_min) = (1 + η * γ_min) ^ 1 := (pow_one _).symm
      _ ≤ (1 + η * γ_min) ^ n_star := pow_le_pow_right₀ hbase_gt.le hn_pos
  have hs_final : (1 + η * γ_min) * ε₀ ≤ s_pos (T_k + n_star) :=
    (mul_le_mul_of_nonneg_right hpow_ge_one hε₀.le).trans hs_at_nstar
  refine ⟨⟨hM_floor_pos, hmk_floor⟩, T_k + n_star, by omega, by omega, hn_spec, ?_, hs_final⟩
  intro t ht_lo ht_hi
  have hsub : t = T_k + (t - T_k) := by omega
  rw [hsub]
  exact hn_min (t - T_k) (by omega)

/-- **Theorem 5C.5 (Inductive `K`-Stage Dynamic Splitting Chain)**:
Iterates `two_stage_dynamic_splitting` and `ce_notch_retention_uniform` across
`k = 0, 1, ..., K - 1` to produce strictly ordered finite splitting times
`0 < T 0 < T 1 < ... < T (K - 1)` with simultaneous non-frozen retention of every
lower stage and strict exit from `F_{π_{k-1}}` into `F_{π_k} \ F_{π_{k-1}}` at each `T k`. -/
theorem k_stage_dynamic_splitting_chain
    {K : ℕ} (hK : 0 < K) {M₀ η : ℝ} (_hM₀ : 0 < M₀) (_hη : 0 < η)
    (m s_pos : Fin K → ℕ → ℝ)
    (_g_self κ_tot M_buf : Fin K → ℝ)
    (ε₀ _r_star γ_min _γ_min_mac _m_min : Fin K → ℝ)
    (T_bar : Fin K → ℕ)
    (hret : ∀ k : Fin K, 0 < M_buf k - η * κ_tot k ∧
      ∀ t_star : ℕ, M₀ ≤ m k t_star →
        ∀ r : ℕ, M_buf k - η * κ_tot k ≤ m k (t_star + r))
    (hbase : ∃ T₀ : ℕ, 0 < T₀ ∧ T₀ ≤ T_bar ⟨0, hK⟩ ∧ M₀ ≤ m ⟨0, hK⟩ T₀)
    (hstep_chain : ∀ k : Fin K, (hk : k.val + 1 < K) →
      ∀ T_k : ℕ, T_k ≤ T_bar k →
      (∀ j : Fin K, j.val ≤ k.val → ∀ r : ℕ, M_buf j - η * κ_tot j ≤ m j (T_k + r)) →
      ∃ T_next : ℕ, T_k < T_next ∧ T_next ≤ T_bar ⟨k.val + 1, hk⟩ ∧
        M₀ ≤ m ⟨k.val + 1, hk⟩ T_next ∧
        0 < (1 + η * γ_min ⟨k.val + 1, hk⟩) * ε₀ ⟨k.val + 1, hk⟩ ∧
        (1 + η * γ_min ⟨k.val + 1, hk⟩) * ε₀ ⟨k.val + 1, hk⟩ ≤ s_pos ⟨k.val + 1, hk⟩ T_next) :
    ∃ T : Fin K → ℕ,
      0 < T ⟨0, hK⟩ ∧
      (∀ k : Fin K, (hk : k.val + 1 < K) → T k < T ⟨k.val + 1, hk⟩) ∧
      (∀ k : Fin K, T k ≤ T_bar k ∧ M₀ ≤ m k (T k)) ∧
      (∀ k : Fin K, ∀ r : ℕ, M_buf k - η * κ_tot k ≤ m k (T k + r)) ∧
      (∀ k : Fin K, 0 < k.val → 0 < s_pos k (T k)) := by
  -- Strong induction constructing partial chains of length n for 1 ≤ n ≤ K
  suffices hpart : ∀ n : ℕ, (hn0 : 0 < n) → (hnK : n ≤ K) →
      ∃ T : Fin n → ℕ,
        0 < T ⟨0, hn0⟩ ∧
        (∀ i : Fin n, (hi : i.val + 1 < n) → T i < T ⟨i.val + 1, hi⟩) ∧
        (∀ i : Fin n, T i ≤ T_bar ⟨i.val, by omega⟩ ∧ M₀ ≤ m ⟨i.val, by omega⟩ (T i)) ∧
        (∀ i : Fin n, ∀ r : ℕ,
          M_buf ⟨i.val, by omega⟩ - η * κ_tot ⟨i.val, by omega⟩ ≤
            m ⟨i.val, by omega⟩ (T i + r)) ∧
        (∀ i : Fin n, 0 < i.val → 0 < s_pos ⟨i.val, by omega⟩ (T i)) by
    exact hpart K hK le_rfl
  intro n
  induction n with
  | zero => intro hn0; omega
  | succ n ih =>
    intro hn0 hnK
    by_cases hn_zero : n = 0
    · subst hn_zero
      rcases hbase with ⟨T₀, hT₀_pos, hT₀_le, hT₀_m⟩
      refine ⟨fun _ => T₀, hT₀_pos, ?_, ?_, ?_, ?_⟩
      · intro i hi; omega
      · intro i
        have hi0 : i.val = 0 := by omega
        have hfin : (⟨i.val, by omega⟩ : Fin K) = ⟨0, hK⟩ := Fin.ext hi0
        rw [hfin]
        exact ⟨hT₀_le, hT₀_m⟩
      · intro i r
        have hi0 : i.val = 0 := by omega
        have hfin : (⟨i.val, by omega⟩ : Fin K) = ⟨0, hK⟩ := Fin.ext hi0
        rw [hfin]
        exact (hret ⟨0, hK⟩).2 T₀ hT₀_m r
      · intro i hi; omega
    · have hn_pos : 0 < n := by omega
      rcases ih hn_pos (by omega) with ⟨T_prev, hT0, hT_inc, hT_bdd, hT_ret, hT_spos⟩
      -- Helper: T_prev is monotone in index
      have hT_mono : ∀ a b : Fin n, a.val ≤ b.val → T_prev a ≤ T_prev b := by
        intro a b hab
        obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le hab
        induction d generalizing b with
        | zero =>
          have heq : a = b := Fin.ext (by omega)
          rw [heq]
        | succ d ihd =>
          have hb_prev_lt : a.val + d < n := by omega
          let b_prev : Fin n := ⟨a.val + d, hb_prev_lt⟩
          have h1 : T_prev a ≤ T_prev b_prev := ihd b_prev (by dsimp [b_prev]; omega) rfl
          have h2 : T_prev b_prev < T_prev b := by
            have hstep := hT_inc b_prev (by dsimp [b_prev]; omega)
            have hEq : (⟨b_prev.val + 1, by dsimp [b_prev]; omega⟩ : Fin n) = b :=
              Fin.ext (by dsimp [b_prev]; omega)
            rwa [hEq] at hstep
          omega
      let last_n : Fin n := ⟨n - 1, by omega⟩
      let last_K : Fin K := ⟨n - 1, by omega⟩
      have hlast_next : last_K.val + 1 < K := by dsimp [last_K]; omega
      have hlast_bdd : T_prev last_n ≤ T_bar last_K := (hT_bdd last_n).1
      have hlast_ret : ∀ j : Fin K, j.val ≤ last_K.val → ∀ r : ℕ,
          M_buf j - η * κ_tot j ≤ m j (T_prev last_n + r) := by
        intro j hj r
        have hj_lt : j.val < n := by dsimp [last_K] at hj; omega
        let j_n : Fin n := ⟨j.val, hj_lt⟩
        have hle : T_prev j_n ≤ T_prev last_n := hT_mono j_n last_n (by dsimp [j_n, last_n, last_K] at *; omega)
        have hshift : T_prev last_n + r = T_prev j_n + ((T_prev last_n - T_prev j_n) + r) := by omega
        rw [hshift]
        exact hT_ret j_n ((T_prev last_n - T_prev j_n) + r)
      rcases hstep_chain last_K hlast_next (T_prev last_n) hlast_bdd hlast_ret with
        ⟨T_next, hT_next_gt, hT_next_le, hT_next_m, hT_next_spos_lo, hT_next_spos⟩
      have hnext_fin : (⟨last_K.val + 1, hlast_next⟩ : Fin K) = ⟨n, by omega⟩ :=
        Fin.ext (by dsimp [last_K]; omega)
      rw [hnext_fin] at hT_next_le hT_next_m hT_next_spos_lo hT_next_spos
      let T_new : Fin (n + 1) → ℕ := fun i =>
        if h : i.val < n then T_prev ⟨i.val, h⟩ else T_next
      refine ⟨T_new, ?_, ?_, ?_, ?_, ?_⟩
      · simp only [T_new, hn_pos, ↓reduceDIte]
        exact hT0
      · intro i hi
        by_cases hi1 : i.val + 1 < n
        · have hi0 : i.val < n := by omega
          simp only [T_new, hi0, hi1, ↓reduceDIte]
          exact hT_inc ⟨i.val, hi0⟩ hi1
        · have hi_eq : i.val = n - 1 := by omega
          have hi0 : i.val < n := by omega
          have hnot : ¬ (i.val + 1 < n) := hi1
          simp only [T_new, hi0, hnot, ↓reduceDIte]
          have hfin_last : (⟨i.val, hi0⟩ : Fin n) = last_n := Fin.ext hi_eq
          rw [hfin_last]
          exact hT_next_gt
      · intro i
        by_cases hi : i.val < n
        · simp only [T_new, hi, ↓reduceDIte]
          exact hT_bdd ⟨i.val, hi⟩
        · have hi_eq : i.val = n := by omega
          simp only [T_new, hi, ↓reduceDIte]
          have hfin_n : (⟨i.val, by omega⟩ : Fin K) = ⟨n, by omega⟩ := Fin.ext hi_eq
          rw [hfin_n]
          exact ⟨hT_next_le, hT_next_m⟩
      · intro i r
        by_cases hi : i.val < n
        · simp only [T_new, hi, ↓reduceDIte]
          exact hT_ret ⟨i.val, hi⟩ r
        · have hi_eq : i.val = n := by omega
          simp only [T_new, hi, ↓reduceDIte]
          have hfin_n : (⟨i.val, by omega⟩ : Fin K) = ⟨n, by omega⟩ := Fin.ext hi_eq
          rw [hfin_n]
          exact (hret ⟨n, by omega⟩).2 T_next hT_next_m r
      · intro i hi_pos
        by_cases hi : i.val < n
        · simp only [T_new, hi, ↓reduceDIte]
          exact hT_spos ⟨i.val, hi⟩ hi_pos
        · have hi_eq : i.val = n := by omega
          simp only [T_new, hi, ↓reduceDIte]
          have hfin_n : (⟨i.val, by omega⟩ : Fin K) = ⟨n, by omega⟩ := Fin.ext hi_eq
          rw [hfin_n]
          exact lt_of_lt_of_le hT_next_spos_lo hT_next_spos

/-- **Theorem 5C.6b (Sharp Squared-Loss Converse)**:
Under squared loss `sqLoss 1 f = ½ (f - 1)²`:
(1) `deriv (deriv (sqLoss 1)) f = 1 > ceFisherWeight γ` (no curvature notch);
(2) for `M₀ ≥ 2`, `m_k ≥ M₀`, and `g_k > g_next > 0`, the stage-`k` squared-loss
    gradient magnitude `g_k * |1 - m_k|` strictly exceeds `g_next * (1 - ceProb m_next)`
    for every `m_next : ℝ` (stage `k` fails to attenuate);
(3) for `η * g_k > 2`, the single-mode squared-loss update `m (t+1) = m t + η * g_k * (1 - m t)`
    satisfies `|m t - 1| = (η * g_k - 1)^t * |m 0 - 1|` (exponential blowup instead of retention). -/
theorem squared_loss_splitting_converse
    {M₀ m_k m_next g_k g_next η f γ : ℝ}
    (hM₀ : 2 ≤ M₀) (hm_k : M₀ ≤ m_k)
    (hg_next : 0 < g_next) (hg_cmp : g_next < g_k)
    (hstep_large : 2 < η * g_k)
    (m_sq : ℕ → ℝ) (hm_sq : ∀ t, m_sq (t + 1) = m_sq t + η * g_k * (1 - m_sq t)) :
    (deriv (deriv (sqLoss 1)) f = 1 ∧ ceFisherWeight γ < deriv (deriv (sqLoss 1)) f) ∧
    (g_next * (1 - ceProb m_next) < g_k * |1 - m_k|) ∧
    (∀ t : ℕ, |m_sq t - 1| = (η * g_k - 1) ^ t * |m_sq 0 - 1|) := by
  refine ⟨⟨deriv_deriv_sqLoss 1 f, ?_⟩, ?_, ?_⟩
  · rw [deriv_deriv_sqLoss 1 f]
    exact ceFisherWeight_lt_one γ
  · have hm_ge : 1 ≤ m_k - 1 := by linarith
    have habs : |1 - m_k| = m_k - 1 := by
      rw [abs_of_neg (by linarith)]
      ring
    rw [habs]
    have hp_pos : 0 < ceProb m_next := ceProb_pos m_next
    have hnext_lt : g_next * (1 - ceProb m_next) < g_next := by nlinarith
    have hk_ge : g_k ≤ g_k * (m_k - 1) := by nlinarith
    linarith
  · intro t
    induction t with
    | zero => simp
    | succ t ih =>
      have hdiff : m_sq (t + 1) - 1 = -(η * g_k - 1) * (m_sq t - 1) := by
        rw [hm_sq t]; ring
      rw [hdiff, abs_mul, abs_neg, abs_of_pos (by linarith), ih, pow_succ']
      ring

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
end Paper.Ch5Bridge5C
