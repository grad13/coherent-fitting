module

public import Paper.Math.Splitting.TanhCoarseInterference
import Mathlib.Tactic

/-!
# Chapter 5 — Concrete `ReLU` Kink-Slab Dichotomy & Cross-Stage Retention Discharge
-/

namespace Paper.Math.Splitting.Multistage

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ### Part 3B: Concrete `ReLU` Exact Kink-Slab Dichotomy & Zero-Outside-Slab Interference Bound -/

/-- **Exact Closed-Form `ReLU` Symmetric-Split Formula (`relu_second_diff_exact_formula`)**:
For all `z_bar, δz : ℝ`,
`(relu(z_bar + δz) + relu(z_bar - δz)) / 2 - relu(z_bar) = (1 / 2) * relu(|δz| - |z_bar|)`:
- **Identically `0`** whenever `|δz| ≤ |z_bar|` (outside the kink slab);
- **Exactly `(|δz| - |z_bar|) / 2 ∈ (0, |δz| / 2]`** whenever `|z_bar| < |δz|` (inside the kink slab). -/
theorem relu_second_diff_exact_formula (z_bar δz : ℝ) :
    ((relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar =
      (1 / 2 : ℝ) * relu (|δz| - |z_bar|)) ∧
    (|δz| ≤ |z_bar| →
      (relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar = 0) ∧
    (|z_bar| < |δz| →
      (relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar =
        (|δz| - |z_bar|) / 2) ∧
    |(relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar| ≤
      (1 / 2 : ℝ) * |δz| * (if |z_bar| < |δz| then 1 else 0) := by
  have hexact :
      (relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar =
        (1 / 2 : ℝ) * relu (|δz| - |z_bar|) := by
    unfold relu
    rcases le_or_gt 0 z_bar with hz | hz <;> rcases le_or_gt 0 δz with hd | hd
    · rw [abs_of_nonneg hd, abs_of_nonneg hz, max_eq_left (by linarith : 0 ≤ z_bar + δz),
        max_eq_left hz]
      by_cases hcmp : δz ≤ z_bar
      · rw [max_eq_left (by linarith : 0 ≤ z_bar - δz),
          max_eq_right (by linarith : δz - z_bar ≤ 0)]
        ring
      · rw [max_eq_right (by linarith : z_bar - δz ≤ 0),
          max_eq_left (by linarith : 0 ≤ δz - z_bar)]
        ring
    · rw [abs_of_neg hd, abs_of_nonneg hz, max_eq_left (by linarith : 0 ≤ z_bar - δz),
        max_eq_left hz]
      by_cases hcmp : -δz ≤ z_bar
      · rw [max_eq_left (by linarith : 0 ≤ z_bar + δz),
          max_eq_right (by linarith : -δz - z_bar ≤ 0)]
        ring
      · rw [max_eq_right (by linarith : z_bar + δz ≤ 0),
          max_eq_left (by linarith : 0 ≤ -δz - z_bar)]
        ring
    · rw [abs_of_nonneg hd, abs_of_neg hz, max_eq_right (by linarith : z_bar - δz ≤ 0),
        max_eq_right hz.le]
      by_cases hcmp : δz ≤ -z_bar
      · rw [max_eq_right (by linarith : z_bar + δz ≤ 0),
          max_eq_right (by linarith : δz - -z_bar ≤ 0)]
        ring
      · rw [max_eq_left (by linarith : 0 ≤ z_bar + δz),
          max_eq_left (by linarith : 0 ≤ δz - -z_bar)]
        ring
    · rw [abs_of_neg hd, abs_of_neg hz, max_eq_right (by linarith : z_bar + δz ≤ 0),
        max_eq_right hz.le]
      by_cases hcmp : -δz ≤ -z_bar
      · rw [max_eq_right (by linarith : z_bar - δz ≤ 0),
          max_eq_right (by linarith : -δz - -z_bar ≤ 0)]
        ring
      · rw [max_eq_left (by linarith : 0 ≤ z_bar - δz),
          max_eq_left (by linarith : 0 ≤ -δz - -z_bar)]
        ring
  have hout : |δz| ≤ |z_bar| →
      (relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar = 0 := by
    intro hle
    rw [hexact]
    unfold relu
    rw [max_eq_right (by linarith : |δz| - |z_bar| ≤ 0), mul_zero]
  have hin : |z_bar| < |δz| →
      (relu (z_bar + δz) + relu (z_bar - δz)) / 2 - relu z_bar = (|δz| - |z_bar|) / 2 := by
    intro hlt
    rw [hexact]
    unfold relu
    rw [max_eq_left (by linarith : 0 ≤ |δz| - |z_bar|)]
    ring
  refine ⟨hexact, hout, hin, ?_⟩
  by_cases hlt : |z_bar| < |δz|
  · simp only [hlt, ↓reduceIte, mul_one]
    rw [hin hlt, abs_of_nonneg (by linarith)]
    have hz_nn : 0 ≤ |z_bar| := abs_nonneg z_bar
    linarith
  · simp only [hlt, ↓reduceIte, mul_zero]
    rw [hout (not_lt.mp hlt), abs_zero]

lemma relu_one_lipschitz (a b : ℝ) : |relu a - relu b| ≤ |a - b| := by
  unfold relu
  rcases le_or_gt 0 a with ha | ha <;> rcases le_or_gt 0 b with hb | hb
  · rw [max_eq_left ha, max_eq_left hb]
  · rw [max_eq_left ha, max_eq_right hb.le, sub_zero, abs_of_nonneg ha,
      abs_of_nonneg (by linarith)]
    linarith
  · rw [max_eq_right ha.le, max_eq_left hb, zero_sub, abs_neg, abs_of_nonneg hb,
      abs_of_nonpos (by linarith)]
    linarith
  · rw [max_eq_right ha.le, max_eq_right hb.le, sub_self, abs_zero]
    exact abs_nonneg _

lemma relu_second_diff_step_slab_bound (z_bar δ₁ δ₂ r_max : ℝ)
    (hδ₁ : |δ₁| ≤ r_max) (hδ₂ : |δ₂| ≤ r_max) :
    |((relu (z_bar + δ₁) + relu (z_bar - δ₁)) / 2 - relu z_bar) -
        ((relu (z_bar + δ₂) + relu (z_bar - δ₂)) / 2 - relu z_bar)| ≤
      (1 / 2 : ℝ) * |δ₁ - δ₂| * (if |z_bar| < r_max then 1 else 0) := by
  by_cases hslab : |z_bar| < r_max
  · simp only [hslab, ↓reduceIte, mul_one]
    rw [(relu_second_diff_exact_formula z_bar δ₁).1,
      (relu_second_diff_exact_formula z_bar δ₂).1, ← mul_sub, abs_mul,
      abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
    apply mul_le_mul_of_nonneg_left _ (by norm_num)
    calc |relu (|δ₁| - |z_bar|) - relu (|δ₂| - |z_bar|)|
        ≤ |(|δ₁| - |z_bar|) - (|δ₂| - |z_bar|)| := relu_one_lipschitz _ _
      _ = |(|δ₁| - |δ₂|)| := by ring_nf
      _ ≤ |δ₁ - δ₂| := abs_abs_sub_abs_le_abs_sub δ₁ δ₂
  · simp only [hslab, ↓reduceIte, mul_zero]
    have hge : r_max ≤ |z_bar| := not_lt.mp hslab
    rw [(relu_second_diff_exact_formula z_bar δ₁).2.1 (hδ₁.trans hge),
      (relu_second_diff_exact_formula z_bar δ₂).2.1 (hδ₂.trans hge), sub_self, abs_zero]

/-- **Theorem G3-B2 (`relu_symmetric_split_coarse_interference_bound`)**:
Complete nonlinear cross-stage non-interference theorem for `ReLU` under symmetric 2-copy stage
splitting `w₁ = w_bar + Δw`, `w₂ = w_bar - Δw`, `v₁ = (1/2) • v₀ + Δv`, `v₂ = (1/2) • v₀ - Δv`
with `⟨u_coarse, Δv⟩ = 0`:
1. **Identically zero outside the kink slab**: whenever `|⟨Δw, x⟩| ≤ |⟨w_bar, x⟩|`,
   `Δf_coarse(Δw, x) = 0`;
2. **Exact inside-slab bound**: for all `x`,
   `|Δf_coarse(Δw, x)| ≤ (1 / 2) * |⟨u_coarse, v₀⟩| * ‖Δw‖ * ‖x‖ * 1{|⟨w_bar, x⟩| < |⟨Δw, x⟩|}`;
3. **1-step SGD split-update slab bound**: for `Δw' = Δw - η • g_Δw` (`0 ≤ η`,
   `‖Δw‖, ‖Δw'‖ ≤ r_split`, `‖g_Δw‖ ≤ G_Δ`, `‖x‖ ≤ R_x`),
   `|Δf_coarse(Δw', x) - Δf_coarse(Δw, x)| ≤ η * ((1 / 2) * |⟨u_coarse, v₀⟩| * G_Δ * R_x * 1{|⟨w_bar, x⟩| < r_split * R_x})`
   (which vanishes identically whenever `r_split * R_x ≤ |⟨w_bar, x⟩|`). -/
theorem relu_symmetric_split_coarse_interference_bound
    {W V : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (w_bar Δw x : W) (u_coarse v₀ Δv : V)
    (horth : inner ℝ u_coarse Δv = 0) :
    let v₁ := (1 / 2 : ℝ) • v₀ + Δv
    let v₂ := (1 / 2 : ℝ) • v₀ - Δv
    let Δf_coarse := fun dw : W =>
      inner ℝ u_coarse
        (relu (inner ℝ (w_bar + dw) x) • v₁ +
          relu (inner ℝ (w_bar - dw) x) • v₂ -
          relu (inner ℝ w_bar x) • v₀)
    (|inner ℝ Δw x| ≤ |inner ℝ w_bar x| → Δf_coarse Δw = 0) ∧
    (|Δf_coarse Δw| ≤
      (1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * ‖Δw‖ * ‖x‖ *
        (if |inner ℝ w_bar x| < |inner ℝ Δw x| then 1 else 0)) ∧
    (∀ (g_Δw : W) {η r_split G_Δ R_x : ℝ},
      0 ≤ η → 0 ≤ r_split → 0 ≤ R_x →
      ‖Δw‖ ≤ r_split → ‖Δw - η • g_Δw‖ ≤ r_split →
      ‖g_Δw‖ ≤ G_Δ → ‖x‖ ≤ R_x →
      |Δf_coarse (Δw - η • g_Δw) - Δf_coarse Δw| ≤
        η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x *
          (if |inner ℝ w_bar x| < r_split * R_x then 1 else 0))) := by
  intro v₁ v₂ Δf_coarse
  have hid : ∀ dw : W,
      Δf_coarse dw =
        inner ℝ u_coarse v₀ *
          ((relu (inner ℝ w_bar x + inner ℝ dw x) +
              relu (inner ℝ w_bar x - inner ℝ dw x)) / 2 -
            relu (inner ℝ w_bar x)) :=
    fun dw => symmetric_split_coarse_projection_perturbation_eq relu w_bar dw x
      u_coarse v₀ Δv horth
  obtain ⟨_, hout, _, hind_le⟩ :=
    relu_second_diff_exact_formula (inner ℝ w_bar x) (inner ℝ Δw x)
  refine ⟨fun hle => by rw [hid Δw, hout hle, mul_zero], ?_, ?_⟩
  · rw [hid Δw, abs_mul]
    have hcs : |inner ℝ Δw x| ≤ ‖Δw‖ * ‖x‖ := abs_real_inner_le_norm Δw x
    have hind_nn : (0 : ℝ) ≤ if |inner ℝ w_bar x| < |inner ℝ Δw x| then 1 else 0 := by
      split_ifs <;> norm_num
    calc |inner ℝ u_coarse v₀| *
          |(relu (inner ℝ w_bar x + inner ℝ Δw x) +
              relu (inner ℝ w_bar x - inner ℝ Δw x)) / 2 -
            relu (inner ℝ w_bar x)|
        ≤ |inner ℝ u_coarse v₀| *
            ((1 / 2 : ℝ) * |inner ℝ Δw x| *
              (if |inner ℝ w_bar x| < |inner ℝ Δw x| then 1 else 0)) :=
          mul_le_mul_of_nonneg_left hind_le (abs_nonneg _)
      _ ≤ |inner ℝ u_coarse v₀| *
            ((1 / 2 : ℝ) * (‖Δw‖ * ‖x‖) *
              (if |inner ℝ w_bar x| < |inner ℝ Δw x| then 1 else 0)) := by
          apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
          exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hcs (by norm_num)) hind_nn
      _ = (1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * ‖Δw‖ * ‖x‖ *
            (if |inner ℝ w_bar x| < |inner ℝ Δw x| then 1 else 0) := by ring
  · intro g_Δw η r_split G_Δ R_x hη hr_split _hR_x hdw1 hdw2 hg hx
    have hG_nn : 0 ≤ G_Δ := le_trans (norm_nonneg g_Δw) hg
    rw [hid (Δw - η • g_Δw), hid Δw, ← mul_sub, abs_mul]
    set r_max : ℝ := r_split * R_x
    have hδ1 : |inner ℝ (Δw - η • g_Δw) x| ≤ r_max :=
      (abs_real_inner_le_norm _ x).trans (mul_le_mul hdw2 hx (norm_nonneg x) hr_split)
    have hδ2 : |inner ℝ Δw x| ≤ r_max :=
      (abs_real_inner_le_norm _ x).trans (mul_le_mul hdw1 hx (norm_nonneg x) hr_split)
    have hstep_slab := relu_second_diff_step_slab_bound (inner ℝ w_bar x)
      (inner ℝ (Δw - η • g_Δw) x) (inner ℝ Δw x) r_max hδ1 hδ2
    have hdiff_inner :
        |inner ℝ (Δw - η • g_Δw) x - inner ℝ Δw x| ≤ η * (G_Δ * R_x) := by
      have heq : inner ℝ (Δw - η • g_Δw) x - inner ℝ Δw x = -(η * inner ℝ g_Δw x) := by
        rw [inner_sub_left, real_inner_smul_left]; ring
      rw [heq, abs_neg, abs_mul, abs_of_nonneg hη]
      exact mul_le_mul_of_nonneg_left
        ((abs_real_inner_le_norm g_Δw x).trans (mul_le_mul hg hx (norm_nonneg x) hG_nn)) hη
    have hind_nn : (0 : ℝ) ≤ if |inner ℝ w_bar x| < r_max then 1 else 0 := by
      split_ifs <;> norm_num
    calc |inner ℝ u_coarse v₀| *
          |((relu (inner ℝ w_bar x + inner ℝ (Δw - η • g_Δw) x) +
              relu (inner ℝ w_bar x - inner ℝ (Δw - η • g_Δw) x)) / 2 -
            relu (inner ℝ w_bar x)) -
            ((relu (inner ℝ w_bar x + inner ℝ Δw x) +
              relu (inner ℝ w_bar x - inner ℝ Δw x)) / 2 -
            relu (inner ℝ w_bar x))|
        ≤ |inner ℝ u_coarse v₀| *
            ((1 / 2 : ℝ) * |inner ℝ (Δw - η • g_Δw) x - inner ℝ Δw x| *
              (if |inner ℝ w_bar x| < r_max then 1 else 0)) :=
          mul_le_mul_of_nonneg_left hstep_slab (abs_nonneg _)
      _ ≤ |inner ℝ u_coarse v₀| *
            ((1 / 2 : ℝ) * (η * (G_Δ * R_x)) *
              (if |inner ℝ w_bar x| < r_max then 1 else 0)) := by
          apply mul_le_mul_of_nonneg_left _ (abs_nonneg _)
          exact mul_le_mul_of_nonneg_right
            (mul_le_mul_of_nonneg_left hdiff_inner (by norm_num)) hind_nn
      _ = η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x *
            (if |inner ℝ w_bar x| < r_split * R_x then 1 else 0)) := by
          dsimp [r_max]; ring

/-! ### Part 3C: Direct Connection to `κ_ret`, `hrepair`, `hm_ret`, & `ce_notch_retention_uniform` -/

/-- Concrete microscopic cross-stage interference rate `κ_ret` for `VanillaActivation` (`relu` or `tanh`)
over an `n_pool`-point evaluation pool `{X u}` (`‖X u‖ ≤ R_x`) under symmetric 2-copy splitting
inside split tube `‖Δw t‖ ≤ r_split` with split gradient bound `‖g_Δw t‖ ≤ G_Δ`. -/
def concreteCrossStageKappaRet
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    {n_pool : ℕ} (act : VanillaActivation)
    (w_bar : W) (X : Fin n_pool → W)
    (c_uv r_split G_Δ R_x : ℝ) : ℝ :=
  match act with
  | .tanh => |c_uv| * r_split * G_Δ * R_x ^ 2
  | .relu =>
      (1 / 2 : ℝ) * |c_uv| * G_Δ * R_x *
        (((Finset.univ.filter (fun u : Fin n_pool =>
            |inner ℝ w_bar (X u)| < r_split * R_x)).card : ℝ) / (n_pool : ℝ))

/-- **Theorem G3-B3 (`nonlinear_cross_stage_retention_discharge`, Discharging `κ_ret`, `hrepair`, & `hm_ret`)**:
Connects the exact nonlinear symmetric-split cross-stage interference bounds for `VanillaActivation`
(`.tanh` and `.relu`) directly to 1-step coarse margin evolution and `ce_notch_retention_uniform`:
for any finite evaluation pool `X : Fin n_pool → W` (`1 ≤ n_pool`, `‖X u‖ ≤ R_x`), symmetric split
trajectory `Δw : ℕ → W` (`Δw (t + 1) = Δw t - η • g_Δw t`, `‖Δw t‖ ≤ r_split`, `‖g_Δw t‖ ≤ G_Δ`),
and coarse margin trajectory `m_coarse t = m_self t + (1 / n_pool) * ∑ u, Δf_coarse (Δw t, X u)`
whose unperturbed coarse mode satisfies self-repair
`m_self t + η * g_self * (1 - ceProb (m_coarse t)) ≤ m_self (t + 1)`:
1. `0 ≤ concreteCrossStageKappaRet act w_bar X ⟨u_coarse, v₀⟩ r_split G_Δ R_x`;
2. Every step `t ≥ t_star` satisfies `hm_ret`:
   `m_coarse t + η * (g_self * (1 - ceProb (m_coarse t)) - κ_ret) ≤ m_coarse (t + 1)`;
3. Whenever `κ_ret ≤ g_self * (1 - ceProb M_buf)` (`hrepair`) and `η * κ_ret < M_buf ≤ M₀ ≤ m_coarse t_star`,
   `ce_notch_retention_uniform` guarantees `0 < M_buf - η * κ_ret` and
   `M_buf - η * κ_ret ≤ m_coarse (t_star + r)` with
   `1 - ceProb (m_coarse (t_star + r)) ≤ exp (-(M_buf - η * κ_ret))` for all `r : ℕ`. -/
theorem nonlinear_cross_stage_retention_discharge
    {W V : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    {n_pool t_star : ℕ} (hn_pool : 1 ≤ n_pool)
    (act : VanillaActivation)
    (w_bar : W) (X : Fin n_pool → W)
    (u_coarse v₀ Δv : V) (horth : inner ℝ u_coarse Δv = 0)
    (Δw g_Δw : ℕ → W) (m_self : ℕ → ℝ)
    {η r_split G_Δ R_x g_self M₀ M_buf : ℝ}
    (hη : 0 < η) (hr_split : 0 ≤ r_split) (hG_Δ : 0 ≤ G_Δ) (hR_x : 0 ≤ R_x)
    (hg_self : 0 < g_self)
    (hX : ∀ u : Fin n_pool, ‖X u‖ ≤ R_x)
    (hΔw_step : ∀ t : ℕ, t_star ≤ t → Δw (t + 1) = Δw t - η • g_Δw t)
    (hΔw_tube : ∀ t : ℕ, t_star ≤ t → ‖Δw t‖ ≤ r_split)
    (hg_bdd : ∀ t : ℕ, t_star ≤ t → ‖g_Δw t‖ ≤ G_Δ)
    (hM_buf_le : M_buf ≤ M₀)
    (hrepair :
      concreteCrossStageKappaRet act w_bar X (inner ℝ u_coarse v₀) r_split G_Δ R_x ≤
        g_self * (1 - ceProb M_buf))
    (hbuf :
      η * concreteCrossStageKappaRet act w_bar X (inner ℝ u_coarse v₀) r_split G_Δ R_x < M_buf) :
    let v₁ := (1 / 2 : ℝ) • v₀ + Δv
    let v₂ := (1 / 2 : ℝ) • v₀ - Δv
    let Δf_coarse : W → W → ℝ := fun dw x =>
      inner ℝ u_coarse
        (act.eval (inner ℝ (w_bar + dw) x) • v₁ +
          act.eval (inner ℝ (w_bar - dw) x) • v₂ -
          act.eval (inner ℝ w_bar x) • v₀)
    let m_coarse : ℕ → ℝ := fun t =>
      m_self t + (∑ u : Fin n_pool, Δf_coarse (Δw t) (X u)) / (n_pool : ℝ)
    let κ_ret : ℝ :=
      concreteCrossStageKappaRet act w_bar X (inner ℝ u_coarse v₀) r_split G_Δ R_x
    (M₀ ≤ m_coarse t_star →
      (∀ t : ℕ, t_star ≤ t →
        m_self t + η * (g_self * (1 - ceProb (m_coarse t))) ≤ m_self (t + 1)) →
      0 ≤ κ_ret ∧
      (∀ t : ℕ, t_star ≤ t →
        m_coarse t + η * (g_self * (1 - ceProb (m_coarse t)) - κ_ret) ≤ m_coarse (t + 1)) ∧
      0 < M_buf - η * κ_ret ∧
      (∀ r : ℕ,
        M_buf - η * κ_ret ≤ m_coarse (t_star + r) ∧
        1 - ceProb (m_coarse (t_star + r)) ≤ Real.exp (-(M_buf - η * κ_ret)))) := by
  intro v₁ v₂ Δf_coarse m_coarse κ_ret hinit hself_step
  have hn_pos : (0 : ℝ) < (n_pool : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hn_pool)
  have hκ_nn : 0 ≤ κ_ret := by
    dsimp [κ_ret, concreteCrossStageKappaRet]
    cases act with
    | tanh => positivity
    | relu => positivity
  have hinterf_avg : ∀ t : ℕ, t_star ≤ t →
      |((∑ u : Fin n_pool, Δf_coarse (Δw (t + 1)) (X u)) / (n_pool : ℝ)) -
          ((∑ u : Fin n_pool, Δf_coarse (Δw t) (X u)) / (n_pool : ℝ))| ≤
        η * κ_ret := by
    intro t ht
    rw [← sub_div, ← Finset.sum_sub_distrib, abs_div, abs_of_pos hn_pos]
    have htri :
        |∑ u : Fin n_pool, (Δf_coarse (Δw (t + 1)) (X u) - Δf_coarse (Δw t) (X u))| ≤
          ∑ u : Fin n_pool, |Δf_coarse (Δw (t + 1)) (X u) - Δf_coarse (Δw t) (X u)| :=
      Finset.abs_sum_le_sum_abs _ _
    have hdw_eq := hΔw_step t ht
    have hdw_curr := hΔw_tube t ht
    have hdw_next : ‖Δw t - η • g_Δw t‖ ≤ r_split := by
      rw [← hdw_eq]
      exact hΔw_tube (t + 1) (Nat.le_succ_of_le ht)
    rw [div_le_iff₀ hn_pos]
    refine (div_le_iff₀ hn_pos).mp ?_
    rw [div_le_iff₀ hn_pos]
    refine htri.trans ?_
    cases act with
    | tanh =>
      dsimp [κ_ret, concreteCrossStageKappaRet, Δf_coarse, VanillaActivation.eval]
      calc ∑ u : Fin n_pool,
            |inner ℝ u_coarse
                (Real.tanh (inner ℝ (w_bar + Δw (t + 1)) (X u)) • v₁ +
                  Real.tanh (inner ℝ (w_bar - Δw (t + 1)) (X u)) • v₂ -
                  Real.tanh (inner ℝ w_bar (X u)) • v₀) -
              inner ℝ u_coarse
                (Real.tanh (inner ℝ (w_bar + Δw t) (X u)) • v₁ +
                  Real.tanh (inner ℝ (w_bar - Δw t) (X u)) • v₂ -
                  Real.tanh (inner ℝ w_bar (X u)) • v₀)|
          ≤ ∑ _u : Fin n_pool, η * (|inner ℝ u_coarse v₀| * r_split * G_Δ * R_x ^ 2) := by
            refine Finset.sum_le_sum fun u _ => ?_
            rw [hdw_eq]
            exact (tanh_symmetric_split_coarse_interference_bound
              w_bar (Δw t) (X u) u_coarse v₀ Δv horth).2
              (g_Δw t) hη.le hr_split hR_x hdw_curr hdw_next (hg_bdd t ht) (hX u)
        _ = η * (|inner ℝ u_coarse v₀| * r_split * G_Δ * R_x ^ 2) * (n_pool : ℝ) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            ring
    | relu =>
      dsimp [κ_ret, concreteCrossStageKappaRet, Δf_coarse, VanillaActivation.eval]
      have hsum_ind :
          (∑ u : Fin n_pool,
            (if |inner ℝ w_bar (X u)| < r_split * R_x then (1 : ℝ) else 0)) =
            ((Finset.univ.filter (fun u : Fin n_pool =>
              |inner ℝ w_bar (X u)| < r_split * R_x)).card : ℝ) := by
        simp [Finset.sum_boole]
      calc ∑ u : Fin n_pool,
            |inner ℝ u_coarse
                (relu (inner ℝ (w_bar + Δw (t + 1)) (X u)) • v₁ +
                  relu (inner ℝ (w_bar - Δw (t + 1)) (X u)) • v₂ -
                  relu (inner ℝ w_bar (X u)) • v₀) -
              inner ℝ u_coarse
                (relu (inner ℝ (w_bar + Δw t) (X u)) • v₁ +
                  relu (inner ℝ (w_bar - Δw t) (X u)) • v₂ -
                  relu (inner ℝ w_bar (X u)) • v₀)|
          ≤ ∑ u : Fin n_pool,
              η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x *
                (if |inner ℝ w_bar (X u)| < r_split * R_x then 1 else 0)) := by
            refine Finset.sum_le_sum fun u _ => ?_
            rw [hdw_eq]
            exact (relu_symmetric_split_coarse_interference_bound
              w_bar (Δw t) (X u) u_coarse v₀ Δv horth).2.2
              (g_Δw t) hη.le hr_split hR_x hdw_curr hdw_next (hg_bdd t ht) (hX u)
        _ = η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x) *
              ∑ u : Fin n_pool,
                (if |inner ℝ w_bar (X u)| < r_split * R_x then (1 : ℝ) else 0) := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun u _ => by ring
        _ = η * ((1 / 2 : ℝ) * |inner ℝ u_coarse v₀| * G_Δ * R_x *
              (((Finset.univ.filter (fun u : Fin n_pool =>
                |inner ℝ w_bar (X u)| < r_split * R_x)).card : ℝ) / (n_pool : ℝ))) *
              (n_pool : ℝ) := by
            rw [hsum_ind]
            field_simp [hn_pos.ne']
  have hm_step : ∀ t : ℕ, t_star ≤ t →
      m_coarse t + η * (g_self * (1 - ceProb (m_coarse t)) - κ_ret) ≤ m_coarse (t + 1) := by
    intro t ht
    have hself := hself_step t ht
    have hinterf := (abs_le.mp (hinterf_avg t ht)).1
    dsimp [m_coarse] at hself ⊢
    linarith
  have hret := ce_notch_retention_uniform hη hg_self hκ_nn hM_buf_le hrepair hbuf hinit hm_step
  exact ⟨hκ_nn, hm_step, hret.1, hret.2⟩

end
end
end Paper.Math.Splitting.Multistage
