module

public import Paper.Assumptions.A3.SmallFullRankInit
public import Paper.Math.VanillaBounds.CorridorSupDefs
public import Paper.Math.Splitting.MinibatchDoubleSuppression

/-!
# Paper.Assumptions.A4.CorridorAlignment — Stochastic Cone First-Exit & Affine Drift Bounds (A4d)

Ultra-slim stochastic corridor alignment interface (`CorridorAlignment`, 20 fields):
- Segment kink-avoidance `hseg_smooth` (automatic for `.tanh`, kink-free segments for `.relu`)
- Transverse ratio boundedness `hL_trans_bdd` (discharged via `L_trans_sup_bddAbove_tanh` or
  `L_trans_sup_bddAbove_of_bound`)
- First-exit cone specification (`M_cone`, `coneCoord`, `coneThresh`, `c_drift`, `Δ_cone`,
  `Δ_cone_eff`, `G_cone`, `hcone_eq`, `hcone_init`, `hcone_step_bd`, `hcone_affine_lb`)
- Stage entry margin floor (`m_entry`, `hm_entry`)
- Affine sample-average lower bounds for stage progress `hm_dir_affine_lb` and barrier retention
  drift `hm_self_affine_lb` enabling `1 / √m_b` minibatch MGF compression

All corridor norm caps (`G_corridor := arch.G_corridor_sup`, `L_noisy_ball := max 1 arch.L_noisy_sup`)
and segment margin gradients (`stepSegmentPoint`, `corridorStageMarginGrad`,
`corridorSubsetMarginGrad`) live in Layer-0 `CorridorSupDefs`. Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **A4d: Stochastic Cone First-Exit & Affine Drift Bounds (`CorridorAlignment`, 20 fields)**. -/
structure CorridorAlignment
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ₀ : VanillaParams setting.model)
    (u_dir : Fin K → VanillaParams setting.model → EuclideanSpace ℝ (Fin arch.d_feat))
    (M_buf μ_ret : Fin K → ℝ) where
  /-- Kink-free smoothness along 1-step segments (automatic for `.tanh`). -/
  hseg_smooth : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) (t : ℝ),
    arch.StageCorridor s θ → 0 ≤ t → t ≤ 1 →
    (∀ u : Fin setting.data.n_samples,
      VanillaSmoothAt setting.model (stepSegmentPoint setting θ B t) (setting.data.X u)) ∧
    (∀ u : Fin setting.data.n_samples,
      setting.model.activation = .tanh ∨
        (inner ℝ (arch.w_bar s + arch.Δw_of s (stepSegmentPoint setting θ B t))
            (vanillaDatasetInputEuclid setting u) ≠ 0 ∧
          inner ℝ (arch.w_bar s - arch.Δw_of s (stepSegmentPoint setting θ B t))
            (vanillaDatasetInputEuclid setting u) ≠ 0))
  /-- Boundedness of the stage-`s` transverse gradient ratio set for `L_trans_sup`. -/
  hL_trans_bdd : ∀ s : Fin K, BddAbove {x : ℝ | x = 0 ∨ ∃ θ B,
    arch.StageCorridor s θ ∧ 0 < arch.s_pos_of s θ ∧
    x = ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
      (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ / arch.s_pos_of s θ}
  /-- First-exit forward cone coordinate representation and affine sample-average drift bounds. -/
  M_cone : ℕ
  coneCoord : Fin M_cone → VanillaParams setting.model → ℝ
  coneThresh : Fin M_cone → ℝ
  c_drift : Fin M_cone → ℝ
  hc_drift_nn : ∀ r : Fin M_cone, 0 ≤ c_drift r
  Δ_cone : Fin M_cone → ℝ
  Δ_cone_eff : ℝ
  hΔ_cone_eff_pos : 0 < Δ_cone_eff
  G_cone : ℝ
  hG_cone_pos : 0 < G_cone
  hcone_eq : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    arch.InForwardCone s θ ↔ ∀ r : Fin M_cone, coneThresh r ≤ coneCoord r θ
  hcone_init : ∀ r : Fin M_cone, coneThresh r + Δ_cone r ≤ coneCoord r θ₀
  hcone_step_bd : ∀ (r : Fin M_cone) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InAllCorridors θ →
    |coneCoord r (vanillaCESGDStep setting B θ) - coneCoord r θ| ≤ setting.opt.η * G_cone
  hcone_affine_lb : ∀ (r : Fin M_cone) (θ : VanillaParams setting.model),
    arch.InAllCorridors θ →
    ∃ (X : Fin setting.data.n_samples → ℝ) (c_curv : ℝ),
      (∀ u : Fin setting.data.n_samples, |X u| ≤ setting.opt.η * G_cone) ∧
      -(setting.opt.η * c_drift r) ≤
        ((setting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin setting.data.n_samples, X u) - c_curv ∧
      ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
        ((setting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin setting.opt.batchSize, X (B i)) - c_curv ≤
          coneCoord r (vanillaCESGDStep setting B θ) - coneCoord r θ
  /-- Stage entry margin floor `m_entry s` holding across `arch.StageCorridor s`. -/
  m_entry : Fin K → ℝ
  hm_entry : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    arch.StageCorridor s θ → m_entry s ≤ arch.stageMarginObs s θ
  /-- Affine sample-average lower bound for clean stage progress under uniform mini-batch sampling. -/
  hm_dir_affine_lb : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    arch.StageCorridor s θ →
    0 < arch.s_pos_of s θ →
    arch.stageMarginObs s θ < arch.γ₀ →
    ∃ (X : Fin setting.data.n_samples → ℝ) (c_curv : ℝ),
      (∀ u : Fin setting.data.n_samples, |X u| ≤ setting.opt.η * max 1 (arch.κ_hit_sup s)) ∧
      setting.opt.η *
        inner ℝ (u_dir s θ)
          (vecMean (uniformPoolProb setting.data.n_samples) (arch.g_pool_of s θ)) ≤
        ((setting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin setting.data.n_samples, X u) - c_curv ∧
      ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
        ((setting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin setting.opt.batchSize, X (B i)) - c_curv ≤
          arch.stageMarginObs s (vanillaCESGDStep setting B θ) - arch.stageMarginObs s θ
  /-- Affine sample-average lower bound for barrier retention drift below `M_buf s`. -/
  hm_self_affine_lb : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    arch.StageCorridor s θ →
    arch.stageMarginObs s θ < M_buf s →
    ∃ (X : Fin setting.data.n_samples → ℝ) (c_curv : ℝ),
      (∀ u : Fin setting.data.n_samples, |X u| ≤ setting.opt.η * max 1 (arch.κ_hit_sup s)) ∧
      setting.opt.η * μ_ret s ≤
        ((setting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin setting.data.n_samples, X u) - c_curv ∧
      ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
        ((setting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin setting.opt.batchSize, X (B i)) - c_curv ≤
          arch.stageMarginObs s (vanillaCESGDStep setting B θ) - arch.stageMarginObs s θ

/-- Tight corridor Euclidean mini-batch gradient norm supremum on `arch.InAllCorridors` (pure `def`). -/
def CorridorAlignment.G_corridor
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {θ₀ : VanillaParams setting.model}
    {u_dir : Fin K → VanillaParams setting.model → EuclideanSpace ℝ (Fin arch.d_feat)}
    {M_buf μ_ret : Fin K → ℝ}
    (_ca : CorridorAlignment setting arch θ₀ u_dir M_buf μ_ret) : ℝ :=
  arch.G_corridor_sup

/-- Clamped segment noisy-margin directional-derivative supremum on `arch.InAllCorridors` (pure `def`). -/
def CorridorAlignment.L_noisy_ball
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {θ₀ : VanillaParams setting.model}
    {u_dir : Fin K → VanillaParams setting.model → EuclideanSpace ℝ (Fin arch.d_feat)}
    {M_buf μ_ret : Fin K → ℝ}
    (_ca : CorridorAlignment setting arch θ₀ u_dir M_buf μ_ret) : ℝ :=
  max 1 arch.L_noisy_sup

/-- Clamped stage-`s` pre-saturation segment drift supremum `max 1 (arch.κ_hit_sup s)` (pure `def`). -/
def CorridorAlignment.κ_hit
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {θ₀ : VanillaParams setting.model}
    {u_dir : Fin K → VanillaParams setting.model → EuclideanSpace ℝ (Fin arch.d_feat)}
    {M_buf μ_ret : Fin K → ℝ}
    (_ca : CorridorAlignment setting arch θ₀ u_dir M_buf μ_ret) (s : Fin K) : ℝ :=
  max 1 (arch.κ_hit_sup s)

end
end
end Paper.CoherentFitting
