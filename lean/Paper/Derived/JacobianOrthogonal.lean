module

public import Paper.Math.VanillaBounds.PermEquivariance
public import Paper.Math.VanillaBounds.SubspaceGeometry
import Mathlib.Tactic

/-!
# Paper.Derived.JacobianOrthogonal — Layer-2 Derivation of `hv_M_lip` from Symmetry & Lipschitzness

Promotes the orthogonal-complement Jacobian projection bound
`‖v_M(θ) - P_{U_m} v_M(θ)‖ ≤ L_M * ‖P_{U_m^⊥} θ‖` (used in `CrossStageRetention` / `Ch2`) from an
opaque assumption into a Layer-2 theorem derived strictly from:
1. Standard Lipschitz continuity of `v_M` in Euclidean parameter space (`‖v_M(θ) - v_M(θ')‖ ≤ L_M ‖θ - θ'‖`), and
2. Subspace invariance of `v_M` on the symmetric Kronecker subspace `U_m` (`θ_sym ∈ U_m → v_M(θ_sym) ∈ U_m`),
via `starProjection_nearest_mem`.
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

end
end
end Paper.CoherentFitting
