module

public import Paper.Assumptions.A4.CorridorAlignment
public import Paper.Derived.ModelRegularity
public import Paper.Witnesses.Common.Holonomy.CommutatorDecomposition
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.TwoLayer.LinearConeDrift — Shared Linear Box-Cone Step & Drift Builder

Reusable builder for linear first-exit cone coordinates
`coneCoord r θ = ⟪w_cone r, vanillaParamsToEuclid θ⟫` (`M_cone : ℕ`,
`w_cone : Fin M_cone → VanillaParamSpace setting.model`):
- `vanillaEuclidSampleCEGrad`: Euclidean lift of per-sample `vanillaSampleCEGrad`;
- `linearConeCoord`: canonical linear cone coordinate `⟪w_cone r, θ_E⟫`;
- `vanillaEuclidMiniBatchCEGrad_eq_avg_sample`: exact mini-batch average decomposition;
- `linear_cone_step_diff`: exact 1-step increment with identically zero curvature (`c_curv = 0`);
- `linear_cone_hcone_step_bd` / `linear_cone_hcone_affine_lb`: automatic `CorridorAlignment`
  `hcone_step_bd` and `hcone_affine_lb` dischargers from per-sample directional bounds and
  full-pool drift lower bounds (plus `_of_eq` variants for propositionally equal coordinates).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Single-sample cross-entropy gradient lifted to Euclidean parameter space `VanillaParamSpace`. -/
def vanillaEuclidSampleCEGrad (setting : VanillaSetting)
    (u : Fin setting.data.n_samples)
    (v : VanillaParamSpace setting.model) : VanillaParamSpace setting.model :=
  vanillaParamsToEuclid (vanillaSampleCEGrad setting u (euclidToVanillaParams v))

/-- Linear cone coordinate `⟪w_cone r, vanillaParamsToEuclid θ⟫` induced by `w_cone`. -/
def linearConeCoord {setting : VanillaSetting} {M_cone : ℕ}
    (w_cone : Fin M_cone → VanillaParamSpace setting.model)
    (r : Fin M_cone) (θ : VanillaParams setting.model) : ℝ :=
  inner ℝ (w_cone r) (vanillaParamsToEuclid θ)

/-- Exact mini-batch average representation of `vanillaEuclidMiniBatchCEGrad` in terms of
`vanillaEuclidSampleCEGrad`. -/
lemma vanillaEuclidMiniBatchCEGrad_eq_avg_sample (setting : VanillaSetting)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (v : VanillaParamSpace setting.model) :
    vanillaEuclidMiniBatchCEGrad setting B v =
      (setting.opt.batchSize : ℝ)⁻¹ •
        ∑ i : Fin setting.opt.batchSize, vanillaEuclidSampleCEGrad setting (B i) v := by
  ext ⟨l, s⟩
  cases s with
  | inl rc =>
    change (vanillaMiniBatchCEGrad setting B (euclidToVanillaParams v) l).W rc.1 rc.2 =
      (setting.opt.batchSize : ℝ)⁻¹ *
        (∑ i : Fin setting.opt.batchSize, vanillaEuclidSampleCEGrad setting (B i) v)
          ⟨l, Sum.inl rc⟩
    rw [euclid_sum_apply]
    rfl
  | inr r =>
    change (vanillaMiniBatchCEGrad setting B (euclidToVanillaParams v) l).b r =
      (setting.opt.batchSize : ℝ)⁻¹ *
        (∑ i : Fin setting.opt.batchSize, vanillaEuclidSampleCEGrad setting (B i) v)
          ⟨l, Sum.inr r⟩
    rw [euclid_sum_apply]
    rfl

/-- Exact 1-step increment of any linear cone coordinate `⟪w, θ_E⟫` under `vanillaCESGDStep`,
showing identically zero curvature (`c_curv = 0`). -/
lemma linear_cone_step_diff
    (setting : VanillaSetting)
    (w : VanillaParamSpace setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) :
    inner ℝ w (vanillaParamsToEuclid (vanillaCESGDStep setting B θ)) -
      inner ℝ w (vanillaParamsToEuclid θ) =
      (setting.opt.batchSize : ℝ)⁻¹ *
        ∑ i : Fin setting.opt.batchSize,
          (-setting.opt.η *
            inner ℝ w (vanillaEuclidSampleCEGrad setting (B i) (vanillaParamsToEuclid θ))) := by
  rw [witness_euclid_step_eq, inner_sub_right, real_inner_smul_right,
    vanillaEuclidMiniBatchCEGrad_eq_avg_sample, real_inner_smul_right, inner_sum]
  have hsum :
      ∑ i : Fin setting.opt.batchSize,
          (-setting.opt.η *
            inner ℝ w (vanillaEuclidSampleCEGrad setting (B i) (vanillaParamsToEuclid θ))) =
        -setting.opt.η *
          ∑ i : Fin setting.opt.batchSize,
            inner ℝ w (vanillaEuclidSampleCEGrad setting (B i) (vanillaParamsToEuclid θ)) :=
    (Finset.mul_sum _ _ _).symm
  rw [hsum]
  ring

/-- Automatic `CorridorAlignment.hcone_step_bd` discharger for linear cone coordinates
`⟪w_cone r, θ_E⟫` from per-sample directional gradient bounds. -/
lemma linear_cone_hcone_step_bd
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {M_cone : ℕ}
    (w_cone : Fin M_cone → VanillaParamSpace setting.model)
    {G_cone : ℝ}
    (hη : 0 ≤ setting.opt.η)
    (hgrad : ∀ (r : Fin M_cone) (θ : VanillaParams setting.model)
        (u : Fin setting.data.n_samples),
      arch.InAllCorridors θ →
      |inner ℝ (w_cone r) (vanillaEuclidSampleCEGrad setting u (vanillaParamsToEuclid θ))| ≤
        G_cone) :
    ∀ (r : Fin M_cone) (θ : VanillaParams setting.model)
        (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
      arch.InAllCorridors θ →
      |inner ℝ (w_cone r) (vanillaParamsToEuclid (vanillaCESGDStep setting B θ)) -
        inner ℝ (w_cone r) (vanillaParamsToEuclid θ)| ≤ setting.opt.η * G_cone := by
  intro r θ B hcorr
  rw [linear_cone_step_diff]
  have hm_pos : (0 : ℝ) < (setting.opt.batchSize : ℝ) := by
    exact_mod_cast lt_of_lt_of_le Nat.zero_lt_one setting.opt.hbatchSize
  have hm_ne : (setting.opt.batchSize : ℝ) ≠ 0 := hm_pos.ne'
  have hinv_nn : (0 : ℝ) ≤ (setting.opt.batchSize : ℝ)⁻¹ := inv_nonneg.mpr hm_pos.le
  rw [abs_mul, abs_of_nonneg hinv_nn]
  have hsum_abs :
      |∑ i : Fin setting.opt.batchSize,
          (-setting.opt.η *
            inner ℝ (w_cone r)
              (vanillaEuclidSampleCEGrad setting (B i) (vanillaParamsToEuclid θ)))| ≤
        ∑ _i : Fin setting.opt.batchSize, (setting.opt.η * G_cone) := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    rw [abs_mul, abs_neg, abs_of_nonneg hη]
    exact mul_le_mul_of_nonneg_left (hgrad r θ (B i) hcorr) hη
  calc (setting.opt.batchSize : ℝ)⁻¹ *
          |∑ i : Fin setting.opt.batchSize,
            (-setting.opt.η *
              inner ℝ (w_cone r)
                (vanillaEuclidSampleCEGrad setting (B i) (vanillaParamsToEuclid θ)))|
      ≤ (setting.opt.batchSize : ℝ)⁻¹ *
          ∑ _i : Fin setting.opt.batchSize, (setting.opt.η * G_cone) :=
        mul_le_mul_of_nonneg_left hsum_abs hinv_nn
    _ = (setting.opt.batchSize : ℝ)⁻¹ *
          ((setting.opt.batchSize : ℝ) * (setting.opt.η * G_cone)) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    _ = setting.opt.η * G_cone := by
        rw [← mul_assoc, inv_mul_cancel₀ hm_ne, one_mul]

/-- Automatic `CorridorAlignment.hcone_affine_lb` discharger (`c_curv = 0` identically) for linear
cone coordinates `⟪w_cone r, θ_E⟫` from per-sample gradient bounds and full-pool drift bounds. -/
lemma linear_cone_hcone_affine_lb
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {M_cone : ℕ}
    (w_cone : Fin M_cone → VanillaParamSpace setting.model)
    {c_drift : Fin M_cone → ℝ} {G_cone : ℝ}
    (hη : 0 ≤ setting.opt.η)
    (hgrad : ∀ (r : Fin M_cone) (θ : VanillaParams setting.model)
        (u : Fin setting.data.n_samples),
      arch.InAllCorridors θ →
      |inner ℝ (w_cone r) (vanillaEuclidSampleCEGrad setting u (vanillaParamsToEuclid θ))| ≤
        G_cone)
    (hdrift : ∀ (r : Fin M_cone) (θ : VanillaParams setting.model),
      arch.InAllCorridors θ →
      -(c_drift r) ≤
        -((setting.data.n_samples : ℝ)⁻¹ *
          ∑ u : Fin setting.data.n_samples,
            inner ℝ (w_cone r)
              (vanillaEuclidSampleCEGrad setting u (vanillaParamsToEuclid θ)))) :
    ∀ (r : Fin M_cone) (θ : VanillaParams setting.model),
      arch.InAllCorridors θ →
      ∃ (X : Fin setting.data.n_samples → ℝ) (c_curv : ℝ),
        (∀ u : Fin setting.data.n_samples, |X u| ≤ setting.opt.η * G_cone) ∧
        -(setting.opt.η * c_drift r) ≤
          ((setting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin setting.data.n_samples, X u) - c_curv ∧
        ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
          ((setting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin setting.opt.batchSize, X (B i)) - c_curv ≤
            inner ℝ (w_cone r) (vanillaParamsToEuclid (vanillaCESGDStep setting B θ)) -
              inner ℝ (w_cone r) (vanillaParamsToEuclid θ) := by
  intro r θ hcorr
  refine ⟨fun u =>
      -setting.opt.η *
        inner ℝ (w_cone r) (vanillaEuclidSampleCEGrad setting u (vanillaParamsToEuclid θ)),
    0, ?_, ?_, ?_⟩
  · intro u
    rw [abs_mul, abs_neg, abs_of_nonneg hη]
    exact mul_le_mul_of_nonneg_left (hgrad r θ u hcorr) hη
  · have hmean :
        ((setting.data.n_samples : ℝ)⁻¹ *
            ∑ u : Fin setting.data.n_samples,
              (-setting.opt.η *
                inner ℝ (w_cone r)
                  (vanillaEuclidSampleCEGrad setting u (vanillaParamsToEuclid θ)))) - 0 =
          setting.opt.η *
            (-((setting.data.n_samples : ℝ)⁻¹ *
              ∑ u : Fin setting.data.n_samples,
                inner ℝ (w_cone r)
                  (vanillaEuclidSampleCEGrad setting u (vanillaParamsToEuclid θ)))) := by
      have hsum :
          ∑ u : Fin setting.data.n_samples,
              (-setting.opt.η *
                inner ℝ (w_cone r)
                  (vanillaEuclidSampleCEGrad setting u (vanillaParamsToEuclid θ))) =
            -setting.opt.η *
              ∑ u : Fin setting.data.n_samples,
                inner ℝ (w_cone r)
                  (vanillaEuclidSampleCEGrad setting u (vanillaParamsToEuclid θ)) :=
        (Finset.mul_sum _ _ _).symm
      rw [hsum]
      ring
    rw [hmean, show -(setting.opt.η * c_drift r) = setting.opt.η * -(c_drift r) by ring]
    exact mul_le_mul_of_nonneg_left (hdrift r θ hcorr) hη
  · intro B
    rw [linear_cone_step_diff, sub_zero]

/-- Variant of `linear_cone_hcone_step_bd` for any `coneCoord` proved equal to `⟪w_cone r, θ_E⟫`. -/
lemma linear_cone_hcone_step_bd_of_eq
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {M_cone : ℕ}
    (coneCoord : Fin M_cone → VanillaParams setting.model → ℝ)
    (w_cone : Fin M_cone → VanillaParamSpace setting.model)
    (hcoord : ∀ (r : Fin M_cone) (θ : VanillaParams setting.model),
      coneCoord r θ = inner ℝ (w_cone r) (vanillaParamsToEuclid θ))
    {G_cone : ℝ}
    (hη : 0 ≤ setting.opt.η)
    (hgrad : ∀ (r : Fin M_cone) (θ : VanillaParams setting.model)
        (u : Fin setting.data.n_samples),
      arch.InAllCorridors θ →
      |inner ℝ (w_cone r) (vanillaEuclidSampleCEGrad setting u (vanillaParamsToEuclid θ))| ≤
        G_cone) :
    ∀ (r : Fin M_cone) (θ : VanillaParams setting.model)
        (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
      arch.InAllCorridors θ →
      |coneCoord r (vanillaCESGDStep setting B θ) - coneCoord r θ| ≤ setting.opt.η * G_cone := by
  intro r θ B hcorr
  rw [hcoord r (vanillaCESGDStep setting B θ), hcoord r θ]
  exact linear_cone_hcone_step_bd arch w_cone hη hgrad r θ B hcorr

/-- Variant of `linear_cone_hcone_affine_lb` for any `coneCoord` proved equal to `⟪w_cone r, θ_E⟫`. -/
lemma linear_cone_hcone_affine_lb_of_eq
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {M_cone : ℕ}
    (coneCoord : Fin M_cone → VanillaParams setting.model → ℝ)
    (w_cone : Fin M_cone → VanillaParamSpace setting.model)
    (hcoord : ∀ (r : Fin M_cone) (θ : VanillaParams setting.model),
      coneCoord r θ = inner ℝ (w_cone r) (vanillaParamsToEuclid θ))
    {c_drift : Fin M_cone → ℝ} {G_cone : ℝ}
    (hη : 0 ≤ setting.opt.η)
    (hgrad : ∀ (r : Fin M_cone) (θ : VanillaParams setting.model)
        (u : Fin setting.data.n_samples),
      arch.InAllCorridors θ →
      |inner ℝ (w_cone r) (vanillaEuclidSampleCEGrad setting u (vanillaParamsToEuclid θ))| ≤
        G_cone)
    (hdrift : ∀ (r : Fin M_cone) (θ : VanillaParams setting.model),
      arch.InAllCorridors θ →
      -(c_drift r) ≤
        -((setting.data.n_samples : ℝ)⁻¹ *
          ∑ u : Fin setting.data.n_samples,
            inner ℝ (w_cone r)
              (vanillaEuclidSampleCEGrad setting u (vanillaParamsToEuclid θ)))) :
    ∀ (r : Fin M_cone) (θ : VanillaParams setting.model),
      arch.InAllCorridors θ →
      ∃ (X : Fin setting.data.n_samples → ℝ) (c_curv : ℝ),
        (∀ u : Fin setting.data.n_samples, |X u| ≤ setting.opt.η * G_cone) ∧
        -(setting.opt.η * c_drift r) ≤
          ((setting.data.n_samples : ℝ)⁻¹ * ∑ u : Fin setting.data.n_samples, X u) - c_curv ∧
        ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
          ((setting.opt.batchSize : ℝ)⁻¹ * ∑ i : Fin setting.opt.batchSize, X (B i)) - c_curv ≤
            coneCoord r (vanillaCESGDStep setting B θ) - coneCoord r θ := by
  intro r θ hcorr
  obtain ⟨X, c_curv, hX, hmean, hstep⟩ :=
    linear_cone_hcone_affine_lb arch w_cone hη hgrad hdrift r θ hcorr
  exact ⟨X, c_curv, hX, hmean, fun B => by
    rw [hcoord r (vanillaCESGDStep setting B θ), hcoord r θ]
    exact hstep B⟩

end
end
end Paper.CoherentFitting
