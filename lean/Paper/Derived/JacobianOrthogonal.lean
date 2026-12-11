module

public import Paper.Math.VanillaBounds.PermEquivariance
public import Paper.Math.VanillaBounds.SubspaceGeometry
public import Paper.Derived.BackpropLipschitz
import Mathlib.Tactic

/-!
# Paper.Derived.JacobianOrthogonal — Layer-2 Derivation of `hv_M_lip` from Symmetry & Lipschitzness

Promotes the orthogonal-complement Jacobian projection bound
`‖v_M(θ) - P_{U_m} v_M(θ)‖ ≤ L_M * ‖P_{U_m^⊥} θ‖` (used in `CrossStageRetention` / `Ch2`) from an
opaque assumption into a Layer-2 theorem derived strictly from:
1. Standard Lipschitz continuity of `v_M` in Euclidean parameter space (`‖v_M(θ) - v_M(θ')‖ ≤ L_M ‖θ - θ'‖`), and
2. Unconditional permutation-equivariant subspace invariance of `v_M` on `U_m` (`arch.arch_hv_M_sym_inv`),
via `starProjection_nearest_mem` and `vanillaLogitJacobianCol_lip_on_ball`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Layer-2 Derived Orthogonal Jacobian Bound (`v_M_orth_le_of_lip_and_subspace_inv`)**:
If `v_M : VanillaParams cfg → VanillaParamSpace cfg` is `L_M`-Lipschitz on Euclidean parameter space
between `θ` and its orthogonal projection `θ_sym := euclidToVanillaParams (U.starProjection (vanillaParamsToEuclid θ))`,
and preserves the symmetric subspace `U` (`v_M θ_sym ∈ U`), then
`‖v_M θ - (U.starProjection (v_M θ) : VanillaParamSpace cfg)‖ ≤ L_M * ‖P_{U^⊥} (vanillaParamsToEuclid θ)‖`. -/
theorem v_M_orth_le_of_lip_and_subspace_inv
    {cfg : VanillaModelConfig}
    (U : Submodule ℝ (VanillaParamSpace cfg)) [U.HasOrthogonalProjection]
    (v_M : VanillaParams cfg → VanillaParamSpace cfg)
    (L_M : ℝ) (θ : VanillaParams cfg)
    (hlip : ‖v_M θ - v_M (euclidToVanillaParams (U.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace cfg))‖ ≤
      L_M * ‖vanillaParamsToEuclid θ - (U.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace cfg)‖)
    (hinv : v_M (euclidToVanillaParams (U.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace cfg)) ∈ U) :
    ‖v_M θ - (U.starProjection (v_M θ) : VanillaParamSpace cfg)‖ ≤
      L_M * ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid θ)‖ := by
  have hnear := starProjection_nearest_mem U (v_M θ)
    (v_M (euclidToVanillaParams (U.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace cfg)))
    hinv
  have horth_eq :
      ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid θ)‖ =
        ‖vanillaParamsToEuclid θ - (U.starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace cfg)‖ := by
    rfl
  rw [horth_eq]
  exact hnear.trans hlip

/-- **Layer-2 Derived Orthogonal Logit-Jacobian Bound (`v_M_orthComplProj_le_of_pairSmooth`)**:
Combines unconditional Layer-0 permutation equivariance (`arch.arch_hv_M_sym_inv`) with
`vanillaLogitJacobianCol_lip_on_ball` on `arch.InParamBall θ` under `VanillaPairSmooth`
between `θ` and `P_{U_m} θ`. -/
theorem v_M_orthComplProj_le_of_pairSmooth
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (m : Fin (K + 1))
    (θ : VanillaParams setting.model)
    (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (hball : arch.InParamBall θ)
    (hs : ∀ u : Fin setting.data.n_samples,
      VanillaPairSmooth setting.model θ
        (euclidToVanillaParams ((arch.U m).starProjection (vanillaParamsToEuclid θ)))
        (setting.data.X u)) :
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (arch.v_M_of θ j)‖ ≤
      derivedLogitJacobianLip setting.model arch.R_par setting.R_x *
        ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ := by
  let v := vanillaParamsToEuclid θ
  let v_sym : VanillaParamSpace setting.model :=
    ((arch.U m).starProjection v : VanillaParamSpace setting.model)
  have hv_sym_ball : ‖vanillaParamsToEuclid (euclidToVanillaParams v_sym)‖ ≤ arch.R_par := by
    rw [toEuclid_ofEuclid]
    have hpyth := (Paper.Math.DynamicEoS.orthComplProj_properties (arch.U m)).2.1 v
    have hsq : ‖v_sym‖ ^ 2 ≤ ‖v‖ ^ 2 := by
      linarith [sq_nonneg ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) v‖]
    have hnorm : ‖v_sym‖ ≤ ‖v‖ := by nlinarith [norm_nonneg v_sym, norm_nonneg v]
    exact hnorm.trans hball
  have hlip :
      ‖arch.v_M_of θ j - arch.v_M_of (euclidToVanillaParams v_sym) j‖ ≤
        derivedLogitJacobianLip setting.model arch.R_par setting.R_x * ‖v - v_sym‖ := by
    have h := vanillaLogitJacobianCol_lip_on_ball setting setting.dataset_input_norm_le_R_x
      θ (euclidToVanillaParams v_sym) hball hv_sym_ball hs j
    rwa [toEuclid_ofEuclid] at h
  exact v_M_orth_le_of_lip_and_subspace_inv (arch.U m) (fun θ' => arch.v_M_of θ' j)
    (derivedLogitJacobianLip setting.model arch.R_par setting.R_x) θ hlip
    (arch.arch_hv_M_sym_inv m v j)

/-- Segment-smooth specialization of `v_M_orthComplProj_le_of_pairSmooth`. -/
theorem v_M_orthComplProj_le_of_segment_smooth
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (m : Fin (K + 1))
    (θ : VanillaParams setting.model)
    (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (hball : arch.InParamBall θ)
    (hseg : ∀ (u : Fin setting.data.n_samples), ∀ t ∈ Set.Icc (0 : ℝ) 1,
      VanillaSmoothAt setting.model
        (euclidToVanillaParams ((1 - t) • vanillaParamsToEuclid θ +
          t • ((arch.U m).starProjection (vanillaParamsToEuclid θ) :
            VanillaParamSpace setting.model)))
        (setting.data.X u)) :
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (arch.v_M_of θ j)‖ ≤
      derivedLogitJacobianLip setting.model arch.R_par setting.R_x *
        ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ :=
  v_M_orthComplProj_le_of_pairSmooth arch m θ j hball fun u => by
    have hps := vanillaPairSmooth_of_segment_smooth (vanillaParamsToEuclid θ)
      ((arch.U m).starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace setting.model)
      (setting.data.X u) (hseg u)
    have hrt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by
      funext i
      cases hθ : θ i with
      | mk W b =>
        dsimp [euclidToVanillaParams, vanillaParamsToEuclid]
        congr 1
        · ext r c; simp [hθ]
        · ext r; simp [hθ]
    rwa [hrt] at hps

/-- Unconditional `.tanh` specialization of `v_M_orthComplProj_le_of_pairSmooth`. -/
theorem v_M_orthComplProj_le_tanh
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (htanh : setting.model.activation = .tanh)
    (m : Fin (K + 1))
    (θ : VanillaParams setting.model)
    (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (hball : arch.InParamBall θ) :
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (arch.v_M_of θ j)‖ ≤
      derivedLogitJacobianLip setting.model arch.R_par setting.R_x *
        ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ :=
  v_M_orthComplProj_le_of_pairSmooth arch m θ j hball
    (fun _ => vanillaPairSmooth_tanh setting.model htanh _ _ _)

end
end
end Paper.CoherentFitting
