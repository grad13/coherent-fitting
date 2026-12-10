module

public import Paper.Math.VanillaBounds.LipschitzBounds
public import Paper.Math.VanillaBounds.SubspaceGeometry
public import Paper.Math.Bootstrap.TimeIntegratedAndGridNet
import Mathlib.Tactic

/-!
# Paper.Derived.TubeGeneralization — Width-Independent Tube Effective-Dimension Generalization Bound

Connects low-dimensional Kronecker tube confinement (`‖P_{U^⊥} θ‖ ≤ δ_tube`, proved along the SGD
trajectory in `Ch5_CoherentFitting.lean`) with the arbitrary-depth parameter-ball logit Lipschitz
bound (`vanillaLogits_lip_on_ball`) and the explicit `p_s`-dimensional Euclidean grid cover
(`euclidean_subspace_explicit_grid_eps_net`) to establish a **width-independent / `P`-independent**
population margin generalization bound controlled solely by the stage subspace dimension
`p_s = finrank(U)` and tube radius `δ_tube`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open Paper.Math.Bootstrap
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Lift a coordinate vector `g : Fin p_s → ℝ` in an orthonormal basis `b` of a subspace
`U ≤ VanillaParamSpace cfg` back to `VanillaParams cfg`. -/
def tubeNetParam {cfg : VanillaModelConfig} {U : Submodule ℝ (VanillaParamSpace cfg)}
    {p_s : ℕ} (b : OrthonormalBasis (Fin p_s) ℝ U) (g : Fin p_s → ℝ) : VanillaParams cfg :=
  euclidToVanillaParams (∑ i : Fin p_s, g i • (b i : VanillaParamSpace cfg))

lemma vanillaParamsToEuclid_euclidToVanillaParams {cfg : VanillaModelConfig}
    (v : VanillaParamSpace cfg) :
    vanillaParamsToEuclid (euclidToVanillaParams v) = v := by
  ext ⟨i, s⟩
  cases s with
  | inl rc => rfl
  | inr r => rfl

/-- Orthonormal-basis coordinate norm identity for `v ∈ U`: `‖v‖² = ∑ i, (b.repr v i)²`. -/
lemma orthonormalBasis_coord_sq_sum {cfg : VanillaModelConfig}
    {U : Submodule ℝ (VanillaParamSpace cfg)} {p_s : ℕ}
    (b : OrthonormalBasis (Fin p_s) ℝ U) (u : U) :
    ∑ i : Fin p_s, (b.repr u i) ^ 2 = ‖u‖ ^ 2 := by
  have h1 : ‖b.repr u‖ = ‖u‖ := b.repr.norm_map u
  have h2 : ‖b.repr u‖ ^ 2 = ∑ i : Fin p_s, (b.repr u i) ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Real.norm_eq_abs, sq_abs]
  rw [← h2, h1]

/-- Distance between a subspace vector `u : U` and a grid point `∑ i, g i • (b i : E)` equals
`√(∑ i, (b.repr u i - g i)²)`. -/
lemma orthonormalBasis_grid_dist_sq {cfg : VanillaModelConfig}
    {U : Submodule ℝ (VanillaParamSpace cfg)} {p_s : ℕ}
    (b : OrthonormalBasis (Fin p_s) ℝ U) (u : U) (g : Fin p_s → ℝ) :
    ‖(u : VanillaParamSpace cfg) - ∑ i : Fin p_s, g i • (b i : VanillaParamSpace cfg)‖ ^ 2 =
      ∑ i : Fin p_s, (b.repr u i - g i) ^ 2 := by
  let w : U := b.repr.symm (WithLp.toLp 2 g)
  have hw_coe : (w : VanillaParamSpace cfg) = ∑ i : Fin p_s, g i • (b i : VanillaParamSpace cfg) := by
    have hsum := b.sum_repr w
    have hcoe : (w : VanillaParamSpace cfg) =
        ∑ i : Fin p_s, (b.repr w i) • (b i : VanillaParamSpace cfg) := by
      have := congrArg (fun x : U => (x : VanillaParamSpace cfg)) hsum.symm
      simpa using this
    rw [hcoe]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [w]
  rw [← hw_coe]
  have hnorm : ‖(u - w : U)‖ = ‖(u : VanillaParamSpace cfg) - (w : VanillaParamSpace cfg)‖ := rfl
  rw [← hnorm, ← orthonormalBasis_coord_sq_sum b (u - w)]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp [w, map_sub]

/-- **Tube Covering Approximation (`tube_net_parameter_and_logit_approx`)**:
For any `p_s`-dimensional subspace `U ≤ VanillaParamSpace cfg` (`1 ≤ p_s`, orthonormal basis `b`),
radius `R_par > 0`, tube width `δ_tube ≥ 0`, and net granularity `ε_net > 0`, the explicit
finite grid `GridNet := explicitEuclideanGridNet p_s R_par ε_net` satisfies:
1. `GridNet.card ≤ (2 * √p_s * R_par / ε_net + 1) ^ p_s` (**completely independent of ambient
   network width / parameter count `P`**),
2. every `θ` in the tube `‖vanillaParamsToEuclid θ‖ ≤ R_par ∧ ‖P_{U^⊥} θ‖ ≤ δ_tube` is within
   Euclidean distance `δ_tube + ε_net` of some lifted net point `θ_g := tubeNetParam b g` (`g ∈ GridNet`),
3. uniformly over all inputs `x` with `‖x‖ ≤ R_x` and all classes `c`,
   `|vanillaLogits cfg θ x c - vanillaLogits cfg θ_g x c| ≤ L_lip * (δ_tube + ε_net)` where
   `L_lip := vanillaLogitLipBound cfg (R_par + ε_net) R_x`. -/
theorem tube_net_parameter_and_logit_approx
    (cfg : VanillaModelConfig)
    (U : Submodule ℝ (VanillaParamSpace cfg)) [U.HasOrthogonalProjection]
    {p_s : ℕ} (hp : 1 ≤ p_s) (b : OrthonormalBasis (Fin p_s) ℝ U)
    {R_par δ_tube ε_net R_x : ℝ} (hR : 0 < R_par) (_hδ : 0 ≤ δ_tube) (hε : 0 < ε_net) :
    let GridNet := explicitEuclideanGridNet p_s R_par ε_net
    let L_lip : ℝ := vanillaLogitLipBound cfg (R_par + ε_net) R_x
    (1 ≤ GridNet.card ∧
      (GridNet.card : ℝ) ≤ (2 * Real.sqrt (p_s : ℝ) * R_par / ε_net + 1) ^ p_s) ∧
    (∀ θ : VanillaParams cfg,
      ‖vanillaParamsToEuclid θ‖ ≤ R_par →
      ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid θ)‖ ≤ δ_tube →
      ∃ g ∈ GridNet,
        ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid (tubeNetParam b g)‖ ≤ δ_tube + ε_net ∧
        ∀ (x : Fin (cfg.widths 0) → ℝ),
          ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Fin (cfg.widths 0)))‖ ≤ R_x →
          ∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
            |vanillaLogits cfg θ x c - vanillaLogits cfg (tubeNetParam b g) x c| ≤
              L_lip * (δ_tube + ε_net)) := by
  intro GridNet L_lip
  obtain ⟨hcard1, _, hcard_ub, hcover⟩ := euclidean_subspace_explicit_grid_eps_net hp hR hε
  refine ⟨⟨hcard1, hcard_ub⟩, ?_⟩
  intro θ hball htube
  let v := vanillaParamsToEuclid θ
  let u : U := ⟨U.starProjection v, U.starProjection_apply_mem v⟩
  have hu_norm : ‖(u : VanillaParamSpace cfg)‖ ≤ R_par :=
    (U.norm_starProjection_apply_le v).trans hball
  have hcoord_sq : ∑ i : Fin p_s, (b.repr u i) ^ 2 ≤ R_par ^ 2 := by
    rw [orthonormalBasis_coord_sq_sum b u]
    exact pow_le_pow_left₀ (norm_nonneg _) hu_norm 2
  obtain ⟨g, hg_mem, hg_dist_sq⟩ := hcover (fun i => b.repr u i) hcoord_sq
  refine ⟨g, hg_mem, ?_, ?_⟩
  · have hu_g_dist : ‖(u : VanillaParamSpace cfg) - vanillaParamsToEuclid (tubeNetParam b g)‖ ≤ ε_net := by
      have hsq : ‖(u : VanillaParamSpace cfg) - vanillaParamsToEuclid (tubeNetParam b g)‖ ^ 2 ≤ ε_net ^ 2 := by
        dsimp [tubeNetParam]
        rw [vanillaParamsToEuclid_euclidToVanillaParams, orthonormalBasis_grid_dist_sq b u g]
        exact hg_dist_sq
      nlinarith [norm_nonneg ((u : VanillaParamSpace cfg) - vanillaParamsToEuclid (tubeNetParam b g)), hε]
    have hsplit : v - vanillaParamsToEuclid (tubeNetParam b g) =
        (v - (u : VanillaParamSpace cfg)) +
          ((u : VanillaParamSpace cfg) - vanillaParamsToEuclid (tubeNetParam b g)) := by
      abel
    have htri := norm_add_le (v - (u : VanillaParamSpace cfg))
      ((u : VanillaParamSpace cfg) - vanillaParamsToEuclid (tubeNetParam b g))
    rw [← hsplit] at htri
    have horth : ‖v - (u : VanillaParamSpace cfg)‖ ≤ δ_tube := htube
    linarith
  · intro x hx c
    have hu_g_dist : ‖(u : VanillaParamSpace cfg) - vanillaParamsToEuclid (tubeNetParam b g)‖ ≤ ε_net := by
      have hsq : ‖(u : VanillaParamSpace cfg) - vanillaParamsToEuclid (tubeNetParam b g)‖ ^ 2 ≤ ε_net ^ 2 := by
        dsimp [tubeNetParam]
        rw [vanillaParamsToEuclid_euclidToVanillaParams, orthonormalBasis_grid_dist_sq b u g]
        exact hg_dist_sq
      nlinarith [norm_nonneg ((u : VanillaParamSpace cfg) - vanillaParamsToEuclid (tubeNetParam b g)), hε]
    have hvg_norm : ‖vanillaParamsToEuclid (tubeNetParam b g)‖ ≤ R_par + ε_net := by
      have htri := norm_add_le (u : VanillaParamSpace cfg)
        (vanillaParamsToEuclid (tubeNetParam b g) - (u : VanillaParamSpace cfg))
      have hsub : (u : VanillaParamSpace cfg) +
          (vanillaParamsToEuclid (tubeNetParam b g) - (u : VanillaParamSpace cfg)) =
          vanillaParamsToEuclid (tubeNetParam b g) := by abel
      rw [hsub, norm_sub_rev] at htri
      linarith
    have hθ_dist : ‖v - vanillaParamsToEuclid (tubeNetParam b g)‖ ≤ δ_tube + ε_net := by
      have hsplit : v - vanillaParamsToEuclid (tubeNetParam b g) =
          (v - (u : VanillaParamSpace cfg)) +
            ((u : VanillaParamSpace cfg) - vanillaParamsToEuclid (tubeNetParam b g)) := by abel
      have htri := norm_add_le (v - (u : VanillaParamSpace cfg))
        ((u : VanillaParamSpace cfg) - vanillaParamsToEuclid (tubeNetParam b g))
      rw [← hsplit] at htri
      have horth : ‖v - (u : VanillaParamSpace cfg)‖ ≤ δ_tube := htube
      linarith
    let θ_zero : VanillaParams cfg := euclidToVanillaParams 0
    have hzero_norm : vanillaParamsToEuclid θ_zero = 0 :=
      vanillaParamsToEuclid_euclidToVanillaParams 0
    have hlip := vanillaLogits_lip_on_ball cfg θ_zero (R_horizon := R_par + ε_net) (R_x := R_x)
      x hx θ (tubeNetParam b g)
      (by rw [hzero_norm, sub_zero]; linarith)
      (by rw [hzero_norm, sub_zero]; exact hvg_norm) c
    rw [hzero_norm, norm_zero, zero_add] at hlip
    have hL_nn : 0 ≤ L_lip := vanillaLogitLipBound_nonneg cfg (by linarith)
    exact hlip.trans (mul_le_mul_of_nonneg_left hθ_dist hL_nn)

/-- **Width-Independent Tube Population Margin Generalization Bound
(`tube_effective_dim_population_margin_generalization`)**:
Suppose `R_pop, R_emp : VanillaParams cfg → ℝ` are population and empirical margin-risk
functionals whose sensitivity to uniform logit perturbation is `L_risk ≥ 0` (e.g., `2 / γ` for
the `γ`-margin ramp loss), and suppose uniform concentration `|R_pop(θ_g) - R_emp(θ_g)| ≤ ε_conc`
holds over the finite `p_s`-dimensional grid `GridNet` of cardinality
`≤ (2 * √p_s * R_par / ε_net + 1) ^ p_s` (independent of total network width / parameter count `P`).
Then for **every** network `θ` confined to the low-dimensional Kronecker tube
`‖vanillaParamsToEuclid θ‖ ≤ R_par ∧ ‖P_{U^⊥} θ‖ ≤ δ_tube`:
`R_pop θ ≤ R_emp θ + ε_conc + 2 * L_risk * L_lip * (δ_tube + ε_net)`. -/
theorem tube_effective_dim_population_margin_generalization
    (cfg : VanillaModelConfig)
    (U : Submodule ℝ (VanillaParamSpace cfg)) [U.HasOrthogonalProjection]
    {p_s : ℕ} (hp : 1 ≤ p_s) (b : OrthonormalBasis (Fin p_s) ℝ U)
    {R_par δ_tube ε_net R_x L_risk ε_conc : ℝ}
    (hR : 0 < R_par) (hδ : 0 ≤ δ_tube) (hε : 0 < ε_net) (hL_risk : 0 ≤ L_risk)
    (R_pop R_emp : VanillaParams cfg → ℝ)
    (hpop_lip : ∀ θ₁ θ₂ : VanillaParams cfg, ∀ Δ : ℝ,
      (∀ (x : Fin (cfg.widths 0) → ℝ),
        ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Fin (cfg.widths 0)))‖ ≤ R_x →
        ∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
          |vanillaLogits cfg θ₁ x c - vanillaLogits cfg θ₂ x c| ≤ Δ) →
      |R_pop θ₁ - R_pop θ₂| ≤ L_risk * Δ)
    (hemp_lip : ∀ θ₁ θ₂ : VanillaParams cfg, ∀ Δ : ℝ,
      (∀ (x : Fin (cfg.widths 0) → ℝ),
        ‖(WithLp.toLp 2 x : EuclideanSpace ℝ (Fin (cfg.widths 0)))‖ ≤ R_x →
        ∀ c : Fin (cfg.widths (Fin.last (cfg.depth + 1))),
          |vanillaLogits cfg θ₁ x c - vanillaLogits cfg θ₂ x c| ≤ Δ) →
      |R_emp θ₁ - R_emp θ₂| ≤ L_risk * Δ)
    (hnet_conc : ∀ g ∈ explicitEuclideanGridNet p_s R_par ε_net,
      |R_pop (tubeNetParam b g) - R_emp (tubeNetParam b g)| ≤ ε_conc) :
    let L_lip : ℝ := vanillaLogitLipBound cfg (R_par + ε_net) R_x
    ((explicitEuclideanGridNet p_s R_par ε_net).card : ℝ) ≤
      (2 * Real.sqrt (p_s : ℝ) * R_par / ε_net + 1) ^ p_s ∧
    ∀ θ : VanillaParams cfg,
      ‖vanillaParamsToEuclid θ‖ ≤ R_par →
      ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid θ)‖ ≤ δ_tube →
      R_pop θ ≤ R_emp θ + ε_conc + 2 * L_risk * L_lip * (δ_tube + ε_net) := by
  intro L_lip
  obtain ⟨⟨_, hcard_ub⟩, happrox⟩ :=
    tube_net_parameter_and_logit_approx cfg U hp b (R_x := R_x) hR hδ hε
  refine ⟨hcard_ub, fun θ hball htube => ?_⟩
  obtain ⟨g, hg_mem, _, hlogit_diff⟩ := happrox θ hball htube
  have h1 := (abs_le.mp (hpop_lip θ (tubeNetParam b g) (L_lip * (δ_tube + ε_net)) hlogit_diff)).2
  have h2 := (abs_le.mp (hnet_conc g hg_mem)).2
  have h3 := (abs_le.mp (hemp_lip θ (tubeNetParam b g) (L_lip * (δ_tube + ε_net)) hlogit_diff)).1
  have _ := hL_risk
  linarith

end
end
end Paper.CoherentFitting
