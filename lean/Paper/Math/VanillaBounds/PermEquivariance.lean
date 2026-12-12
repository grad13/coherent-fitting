module

public import Paper.Math.VanillaBounds.BallGradBounds
import Mathlib.Tactic

/-!
# Paper.Math.VanillaBounds.PermEquivariance — Logit-Jacobian Columns & Hidden-Unit Permutation Equivariance

Provides `vanillaLogitJacobianCol`, `starProjection_nearest_mem`, `hiddenLayerPerm`,
`paramPermIdxEquiv`, `paramPermEquiv`, arbitrary-depth `vanillaLogitJacobianCol_perm_equivariant`,
and `vanillaLogitJacobianCol_lipschitz_depth1_active_relu`.
-/

namespace Paper.Vanilla

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Concrete Logit-Jacobian Column `vanillaLogitJacobianCol` & Hidden-Unit Permutation Equivariance -/

/-- Concrete Cross-Hessian / parameter-to-logit-`c` Jacobian column in `VanillaParamSpace`:
`(1 / n_samples) ∑_u ∇_θ (vanillaLogits θ (X u) c)`. -/
def vanillaLogitJacobianCol (setting : VanillaSetting)
    (θ : VanillaParams setting.model)
    (c : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))) :
    VanillaParamSpace setting.model :=
  (setting.data.n_samples : ℝ)⁻¹ •
    ∑ u : Fin setting.data.n_samples,
      vanillaParamsToEuclid
        (vanillaBackpropGrad setting.model θ (setting.data.X u) (Pi.single c 1))

lemma starProjection_nearest_mem {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Submodule ℝ E) [U.HasOrthogonalProjection] (x y : E) (hy : y ∈ U) :
    ‖x - (U.starProjection x : E)‖ ≤ ‖x - y‖ := by
  have hmem : (U.starProjection x : E) - y ∈ U := U.sub_mem (U.starProjection_apply_mem x) hy
  have horth : inner ℝ (x - (U.starProjection x : E)) ((U.starProjection x : E) - y) = 0 :=
    U.starProjection_inner_eq_zero x ((U.starProjection x : E) - y) hmem
  have hpyth :
      ‖x - y‖ ^ 2 = ‖x - (U.starProjection x : E)‖ ^ 2 + ‖(U.starProjection x : E) - y‖ ^ 2 := by
    have hsplit : x - y = (x - (U.starProjection x : E)) + ((U.starProjection x : E) - y) := by
      module
    have horth2 : inner ℝ ((U.starProjection x : E) - y) (x - (U.starProjection x : E)) = 0 := by
      rw [real_inner_comm]; exact horth
    rw [hsplit, ← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, inner_add_right,
      real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, horth, horth2]
    ring
  have hsq : ‖x - (U.starProjection x : E)‖ ^ 2 ≤ ‖x - y‖ ^ 2 := by
    linarith [sq_nonneg ‖(U.starProjection x : E) - y‖]
  exact le_of_sq_le_sq hsq (norm_nonneg _)

/-- Permutation of coordinates `Fin (cfg.widths t)` induced by a hidden-layer permutation family
`σ_perm : (m : Fin cfg.depth) → Equiv.Perm (Fin (cfg.widths m.succ))` (identity at `t = 0` and
output layer `t = Fin.last (cfg.depth + 1)`). -/
def hiddenLayerPerm {cfg : VanillaModelConfig}
    (σ_perm : (m : Fin cfg.depth) → Equiv.Perm (Fin (cfg.widths m.succ.castSucc)))
    (t : Fin (cfg.depth + 2)) : Equiv.Perm (Fin (cfg.widths t)) :=
  if ht0 : t.val = 0 then Equiv.refl _
  else if htl : t.val < cfg.depth + 1 then
    Equiv.cast (by
      have hidx : (⟨t.val - 1, by omega⟩ : Fin cfg.depth).succ.castSucc = t := by
        ext; simp; omega
      rw [hidx]) |>.trans ((σ_perm ⟨t.val - 1, by omega⟩).trans
      (Equiv.cast (by
        have hidx : (⟨t.val - 1, by omega⟩ : Fin cfg.depth).succ.castSucc = t := by
          ext; simp; omega
        rw [hidx])))
  else Equiv.refl _

lemma hiddenLayerPerm_zero {cfg : VanillaModelConfig}
    (σ_perm : (m : Fin cfg.depth) → Equiv.Perm (Fin (cfg.widths m.succ.castSucc))) :
    hiddenLayerPerm σ_perm 0 = Equiv.refl _ := by
  unfold hiddenLayerPerm
  simp

lemma hiddenLayerPerm_last {cfg : VanillaModelConfig}
    (σ_perm : (m : Fin cfg.depth) → Equiv.Perm (Fin (cfg.widths m.succ.castSucc))) :
    hiddenLayerPerm σ_perm (Fin.last (cfg.depth + 1)) = Equiv.refl _ := by
  unfold hiddenLayerPerm
  have hne : (Fin.last (cfg.depth + 1)).val ≠ 0 := by simp
  have hnl : ¬ (Fin.last (cfg.depth + 1)).val < cfg.depth + 1 := by simp
  simp only [hne, ↓reduceDIte, hnl]

/-- Coordinate index bijection on `VanillaParamIdx cfg` induced by hidden-layer permutations
`σ_perm`. -/
def paramPermIdxEquiv {cfg : VanillaModelConfig}
    (σ_perm : (m : Fin cfg.depth) → Equiv.Perm (Fin (cfg.widths m.succ.castSucc))) :
    VanillaParamIdx cfg ≃ VanillaParamIdx cfg where
  toFun idx :=
    match idx with
    | ⟨i, Sum.inl (r, c)⟩ =>
        ⟨i, Sum.inl (hiddenLayerPerm σ_perm i.succ r, hiddenLayerPerm σ_perm i.castSucc c)⟩
    | ⟨i, Sum.inr r⟩ => ⟨i, Sum.inr (hiddenLayerPerm σ_perm i.succ r)⟩
  invFun idx :=
    match idx with
    | ⟨i, Sum.inl (r, c)⟩ =>
        ⟨i, Sum.inl ((hiddenLayerPerm σ_perm i.succ).symm r,
          (hiddenLayerPerm σ_perm i.castSucc).symm c)⟩
    | ⟨i, Sum.inr r⟩ => ⟨i, Sum.inr ((hiddenLayerPerm σ_perm i.succ).symm r)⟩
  left_inv idx := by rcases idx with ⟨i, ⟨r, c⟩ | r⟩ <;> simp
  right_inv idx := by rcases idx with ⟨i, ⟨r, c⟩ | r⟩ <;> simp

/-- Isometric linear equivalence `VanillaParamSpace cfg ≃ₗᵢ[ℝ] VanillaParamSpace cfg`
implementing hidden-layer neuron permutations `σ_perm` via
`(paramPermEquiv σ_perm v) idx = v ((paramPermIdxEquiv σ_perm).symm idx)`. -/
def paramPermEquiv {cfg : VanillaModelConfig}
    (σ_perm : (m : Fin cfg.depth) → Equiv.Perm (Fin (cfg.widths m.succ.castSucc))) :
    VanillaParamSpace cfg ≃ₗᵢ[ℝ] VanillaParamSpace cfg where
  toFun v := WithLp.toLp 2 (fun idx => v ((paramPermIdxEquiv σ_perm).symm idx))
  invFun v := WithLp.toLp 2 (fun idx => v (paramPermIdxEquiv σ_perm idx))
  left_inv v := by
    ext idx
    change v ((paramPermIdxEquiv σ_perm).symm (paramPermIdxEquiv σ_perm idx)) = v idx
    simp
  right_inv v := by
    ext idx
    change v (paramPermIdxEquiv σ_perm ((paramPermIdxEquiv σ_perm).symm idx)) = v idx
    simp
  map_add' u v := by ext idx; rfl
  map_smul' r v := by ext idx; rfl
  norm_map' v := by
    rw [← Real.sqrt_sq (norm_nonneg _), ← Real.sqrt_sq (norm_nonneg v)]
    congr 1
    rw [euclidSpace_norm_sq_eq_sum, euclidSpace_norm_sq_eq_sum]
    exact Fintype.sum_equiv (paramPermIdxEquiv σ_perm).symm _ _ fun idx => rfl

lemma vanillaActivations_perm_equivariant {cfg : VanillaModelConfig}
    (σ_perm : (m : Fin cfg.depth) → Equiv.Perm (Fin (cfg.widths m.succ.castSucc)))
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (t : Fin (cfg.depth + 2)) (r : Fin (cfg.widths t)) :
    vanillaActivations cfg
        (euclidToVanillaParams (paramPermEquiv σ_perm (vanillaParamsToEuclid θ))) x t r =
      vanillaActivations cfg θ x t ((hiddenLayerPerm σ_perm t).symm r) := by
  let θ' := euclidToVanillaParams (paramPermEquiv σ_perm (vanillaParamsToEuclid θ))
  induction t using Fin.induction with
  | zero =>
    simp only [vanillaActivations, Fin.induction_zero, hiddenLayerPerm_zero, Equiv.refl_symm,
      Equiv.refl_apply]
  | succ i ih =>
    have hsucc : ∀ (ϑ : VanillaParams cfg) (k : Fin (cfg.widths i.succ)),
        vanillaActivations cfg ϑ x i.succ k =
          if i.val < cfg.depth then
            cfg.activation.eval (dotProduct ((ϑ i).W k) (vanillaActivations cfg ϑ x i.castSucc) + biasFactor cfg * (ϑ i).b k)
          else
            dotProduct ((ϑ i).W k) (vanillaActivations cfg ϑ x i.castSucc) + biasFactor cfg * (ϑ i).b k := by
      intro ϑ k; unfold vanillaActivations; rw [Fin.induction_succ]; split_ifs <;> rfl
    rw [hsucc θ' r, hsucc θ ((hiddenLayerPerm σ_perm i.succ).symm r)]
    have haff :
        dotProduct ((θ' i).W r) (vanillaActivations cfg θ' x i.castSucc) + biasFactor cfg * (θ' i).b r =
          dotProduct ((θ i).W ((hiddenLayerPerm σ_perm i.succ).symm r))
              (vanillaActivations cfg θ x i.castSucc) +
            biasFactor cfg * (θ i).b ((hiddenLayerPerm σ_perm i.succ).symm r) := by
      have hdot :
          dotProduct ((θ' i).W r) (vanillaActivations cfg θ' x i.castSucc) =
            dotProduct ((θ i).W ((hiddenLayerPerm σ_perm i.succ).symm r))
              (vanillaActivations cfg θ x i.castSucc) := by
        simp only [dotProduct]
        have hterm : ∀ c : Fin (cfg.widths i.castSucc),
            (θ' i).W r c * vanillaActivations cfg θ' x i.castSucc c =
              (θ i).W ((hiddenLayerPerm σ_perm i.succ).symm r)
                  ((hiddenLayerPerm σ_perm i.castSucc).symm c) *
                vanillaActivations cfg θ x i.castSucc
                  ((hiddenLayerPerm σ_perm i.castSucc).symm c) := fun c => by
          rw [ih c]
          rfl
        simp_rw [hterm]
        exact Fintype.sum_equiv (hiddenLayerPerm σ_perm i.castSucc).symm _ _ fun c => rfl
      have hb : (θ' i).b r = (θ i).b ((hiddenLayerPerm σ_perm i.succ).symm r) := rfl
      rw [hdot, hb]
    split_ifs
    · exact congrArg cfg.activation.eval haff
    · exact haff

lemma vanillaPreactivations_perm_equivariant {cfg : VanillaModelConfig}
    (σ_perm : (m : Fin cfg.depth) → Equiv.Perm (Fin (cfg.widths m.succ.castSucc)))
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ)) :
    vanillaPreactivations cfg
        (euclidToVanillaParams (paramPermEquiv σ_perm (vanillaParamsToEuclid θ))) x i r =
      vanillaPreactivations cfg θ x i ((hiddenLayerPerm σ_perm i.succ).symm r) := by
  let θ' := euclidToVanillaParams (paramPermEquiv σ_perm (vanillaParamsToEuclid θ))
  change ((θ' i).W r ⬝ᵥ vanillaActivations cfg θ' x i.castSucc) + biasFactor cfg * (θ' i).b r =
    ((θ i).W ((hiddenLayerPerm σ_perm i.succ).symm r) ⬝ᵥ
        vanillaActivations cfg θ x i.castSucc) +
      biasFactor cfg * (θ i).b ((hiddenLayerPerm σ_perm i.succ).symm r)
  have hdot :
      ((θ' i).W r ⬝ᵥ vanillaActivations cfg θ' x i.castSucc) =
        ((θ i).W ((hiddenLayerPerm σ_perm i.succ).symm r) ⬝ᵥ
          vanillaActivations cfg θ x i.castSucc) := by
    simp only [dotProduct]
    have hterm : ∀ c : Fin (cfg.widths i.castSucc),
        (θ' i).W r c * vanillaActivations cfg θ' x i.castSucc c =
          (θ i).W ((hiddenLayerPerm σ_perm i.succ).symm r)
              ((hiddenLayerPerm σ_perm i.castSucc).symm c) *
            vanillaActivations cfg θ x i.castSucc
              ((hiddenLayerPerm σ_perm i.castSucc).symm c) := fun c => by
      rw [vanillaActivations_perm_equivariant]
      rfl
    simp_rw [hterm]
    exact Fintype.sum_equiv (hiddenLayerPerm σ_perm i.castSucc).symm _ _ fun c => rfl
  have hb : (θ' i).b r = (θ i).b ((hiddenLayerPerm σ_perm i.succ).symm r) := rfl
  rw [hdot, hb]

lemma vanillaBackpropSensitivities_perm_equivariant {cfg : VanillaModelConfig}
    (σ_perm : (m : Fin cfg.depth) → Equiv.Perm (Fin (cfg.widths m.succ.castSucc)))
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (i : Fin (cfg.depth + 1)) (r : Fin (cfg.widths i.succ)) :
    vanillaBackpropSensitivities cfg
        (euclidToVanillaParams (paramPermEquiv σ_perm (vanillaParamsToEuclid θ))) x δ_out i r =
      vanillaBackpropSensitivities cfg θ x δ_out i ((hiddenLayerPerm σ_perm i.succ).symm r) := by
  let θ' := euclidToVanillaParams (paramPermEquiv σ_perm (vanillaParamsToEuclid θ))
  induction i using Fin.reverseInduction with
  | last =>
    have hperm_last : hiddenLayerPerm σ_perm (Fin.last cfg.depth).succ = Equiv.refl _ := by
      unfold hiddenLayerPerm
      have hne : (Fin.last cfg.depth).succ.val ≠ 0 := by simp
      have hnl : ¬ (Fin.last cfg.depth).succ.val < cfg.depth + 1 := by simp
      simp only [hne, ↓reduceDIte, hnl]
    simp only [vanillaBackpropSensitivities, Fin.reverseInduction_last, hperm_last,
      Equiv.refl_symm, Equiv.refl_apply]
  | cast i ih =>
    have hstep : ∀ (ϑ : VanillaParams cfg) (r₀ : Fin (cfg.widths i.castSucc.succ)),
        vanillaBackpropSensitivities cfg ϑ x δ_out i.castSucc r₀ =
          cfg.activation.deriv (vanillaPreactivations cfg ϑ x i.castSucc r₀) *
            Matrix.mulVec (Matrix.transpose (ϑ i.succ).W)
              (vanillaBackpropSensitivities cfg ϑ x δ_out i.succ) r₀ := fun ϑ r₀ => by
      unfold vanillaBackpropSensitivities
      rw [Fin.reverseInduction_castSucc]
    rw [hstep θ' r, hstep θ ((hiddenLayerPerm σ_perm i.castSucc.succ).symm r),
      vanillaPreactivations_perm_equivariant]
    congr 1
    simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
    have hterm : ∀ k : Fin (cfg.widths i.succ.succ),
        (θ' i.succ).W k r * vanillaBackpropSensitivities cfg θ' x δ_out i.succ k =
          (θ i.succ).W ((hiddenLayerPerm σ_perm i.succ.succ).symm k)
              ((hiddenLayerPerm σ_perm i.castSucc.succ).symm r) *
            vanillaBackpropSensitivities cfg θ x δ_out i.succ
              ((hiddenLayerPerm σ_perm i.succ.succ).symm k) := fun k => by
      rw [ih k]
      rfl
    simp_rw [hterm]
    exact Fintype.sum_equiv (hiddenLayerPerm σ_perm i.succ.succ).symm _ _ fun k => rfl

/-- Arbitrary-depth reverse-mode backprop gradient equivariance under hidden-layer neuron
permutations `σ_perm` (for both `.relu` and `.tanh`). -/
theorem vanillaBackpropGrad_perm_equivariant (cfg : VanillaModelConfig)
    (σ_perm : (m : Fin cfg.depth) → Equiv.Perm (Fin (cfg.widths m.succ.castSucc)))
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (δ_out : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ) :
    vanillaParamsToEuclid
        (vanillaBackpropGrad cfg
          (euclidToVanillaParams (paramPermEquiv σ_perm (vanillaParamsToEuclid θ))) x δ_out) =
      paramPermEquiv σ_perm (vanillaParamsToEuclid (vanillaBackpropGrad cfg θ x δ_out)) := by
  ext ⟨i, s⟩
  cases s with
  | inl rc =>
    rcases rc with ⟨r, c⟩
    change vanillaBackpropSensitivities cfg
          (euclidToVanillaParams (paramPermEquiv σ_perm (vanillaParamsToEuclid θ))) x δ_out i r *
        vanillaActivations cfg
          (euclidToVanillaParams (paramPermEquiv σ_perm (vanillaParamsToEuclid θ))) x i.castSucc c =
      vanillaBackpropSensitivities cfg θ x δ_out i ((hiddenLayerPerm σ_perm i.succ).symm r) *
        vanillaActivations cfg θ x i.castSucc ((hiddenLayerPerm σ_perm i.castSucc).symm c)
    rw [vanillaBackpropSensitivities_perm_equivariant, vanillaActivations_perm_equivariant]
  | inr r =>
    change biasFactor cfg * vanillaBackpropSensitivities cfg
        (euclidToVanillaParams (paramPermEquiv σ_perm (vanillaParamsToEuclid θ))) x δ_out i r =
      biasFactor cfg * vanillaBackpropSensitivities cfg θ x δ_out i ((hiddenLayerPerm σ_perm i.succ).symm r)
    rw [vanillaBackpropSensitivities_perm_equivariant]

/-- Arbitrary-depth permutation equivariance of `vanillaLogitJacobianCol` (implying
`θ_E ∈ U m → vanillaLogitJacobianCol setting θ c ∈ U m` whenever `U m = Fix(Π_m)`). -/
theorem vanillaLogitJacobianCol_perm_equivariant (setting : VanillaSetting)
    (σ_perm : (m : Fin setting.model.depth) →
      Equiv.Perm (Fin (setting.model.widths m.succ.castSucc)))
    (θ : VanillaParams setting.model)
    (c : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))) :
    vanillaLogitJacobianCol setting
        (euclidToVanillaParams (paramPermEquiv σ_perm (vanillaParamsToEuclid θ))) c =
      paramPermEquiv σ_perm (vanillaLogitJacobianCol setting θ c) := by
  unfold vanillaLogitJacobianCol
  rw [map_smul, map_sum]
  congr 1
  refine Finset.sum_congr rfl fun u _ => ?_
  exact vanillaBackpropGrad_perm_equivariant setting.model σ_perm θ (setting.data.X u) (Pi.single c 1)

private theorem vanillaLogitJacobianCol_lipschitz_depth1_active_relu_aux
    (widths : Fin 3 → ℕ) (hd_in : 0 < widths 0) (hd_out : 0 < widths (Fin.last 2)) (useBias : Bool)
    (data : VanillaDataset (widths 0) (widths (Fin.last 2))) (opt : VanillaOptimizerConfig data.n_samples)
    {R_x : ℝ} (hX : ∀ u : Fin data.n_samples, ‖(WithLp.toLp 2 (data.X u) : EuclideanSpace ℝ (Fin (widths 0)))‖ ≤ R_x)
    (θ₁ θ₂ : VanillaParams ⟨1, widths, .relu, hd_in, hd_out, useBias⟩)
    (hz1 : ∀ (u : Fin data.n_samples) (j : Fin (widths 1)),
      0 < vanillaPreactivations ⟨1, widths, .relu, hd_in, hd_out, useBias⟩ θ₁ (data.X u) 0 j)
    (hz2 : ∀ (u : Fin data.n_samples) (j : Fin (widths 1)),
      0 < vanillaPreactivations ⟨1, widths, .relu, hd_in, hd_out, useBias⟩ θ₂ (data.X u) 0 j)
    (c : Fin (widths (Fin.last 2))) :
    let setting : VanillaSetting := ⟨⟨1, widths, .relu, hd_in, hd_out, useBias⟩, data, opt⟩
    ‖vanillaLogitJacobianCol setting θ₁ c - vanillaLogitJacobianCol setting θ₂ c‖ ≤
      Real.sqrt (1 + R_x ^ 2) * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ := by
  intro setting
  let cfg : VanillaModelConfig := ⟨1, widths, .relu, hd_in, hd_out, useBias⟩
  have hn_pos : (0 : ℝ) < (data.n_samples : ℝ) :=
    Nat.cast_pos.mpr (lt_of_lt_of_le (by decide : 0 < 2) data.hn_samples)
  have hsample : ∀ u : Fin data.n_samples,
      ‖vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₁ (data.X u) (Pi.single c 1)) -
        vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₂ (data.X u) (Pi.single c 1))‖ ≤
        Real.sqrt (1 + R_x ^ 2) * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ := by
    intro u
    let x := data.X u
    let δ_out : Fin (widths (Fin.last 2)) → ℝ := Pi.single c 1
    have hx_sq : ∑ col : Fin (widths 0), x col ^ 2 ≤ R_x ^ 2 := by
      have hsq := pow_le_pow_left₀ (norm_nonneg _) (hX u) 2
      rwa [euclidSpace_norm_sq_eq_sum] at hsq
    have hact0 : ∀ (ϑ : VanillaParams cfg), vanillaActivations cfg ϑ x 0 = x := fun ϑ => by
      simp [vanillaActivations]
    have hact1 : ∀ (ϑ : VanillaParams cfg) (hz : ∀ j, 0 < vanillaPreactivations cfg ϑ x 0 j)
        (j : Fin (widths 1)),
        vanillaActivations cfg ϑ x 1 j = ((ϑ 0).W j ⬝ᵥ x) + biasFactor cfg * (ϑ 0).b j := by
      intro ϑ hz j
      have hsucc0 : vanillaActivations cfg ϑ x 1 j =
          cfg.activation.eval (((ϑ 0).W j ⬝ᵥ vanillaActivations cfg ϑ x 0) + biasFactor cfg * (ϑ 0).b j) := by
        change vanillaActivations cfg ϑ x (0 : Fin 2).succ j = _
        unfold vanillaActivations
        rw [Fin.induction_succ]
        rfl
      rw [hsucc0, hact0 ϑ]
      exact max_eq_left (hz j).le
    have hsens1 : ∀ (ϑ : VanillaParams cfg) (r : Fin (widths (Fin.last 2))),
        vanillaBackpropSensitivities cfg ϑ x δ_out 1 r = δ_out r := fun ϑ r => by
      change vanillaBackpropSensitivities cfg ϑ x δ_out (Fin.last 1) r = δ_out r
      unfold vanillaBackpropSensitivities
      rw [Fin.reverseInduction_last]
    have hsens0 : ∀ (ϑ : VanillaParams cfg) (hz : ∀ j, 0 < vanillaPreactivations cfg ϑ x 0 j)
        (j : Fin (widths 1)),
        vanillaBackpropSensitivities cfg ϑ x δ_out 0 j = (ϑ 1).W c j := by
      intro ϑ hz j
      have hstep0 :
          vanillaBackpropSensitivities cfg ϑ x δ_out (0 : Fin 1).castSucc j =
            cfg.activation.deriv (vanillaPreactivations cfg ϑ x (0 : Fin 1).castSucc j) *
              Matrix.mulVec (Matrix.transpose (ϑ (0 : Fin 1).succ).W)
                (vanillaBackpropSensitivities cfg ϑ x δ_out (0 : Fin 1).succ) j := by
        unfold vanillaBackpropSensitivities
        rw [Fin.reverseInduction_castSucc]
      change vanillaBackpropSensitivities cfg ϑ x δ_out (0 : Fin 1).castSucc j = (ϑ 1).W c j
      rw [hstep0]
      have hderiv : cfg.activation.deriv (vanillaPreactivations cfg ϑ x (0 : Fin 1).castSucc j) = 1 := by
        change (if 0 < vanillaPreactivations cfg ϑ x 0 j then (1 : ℝ) else 0) = 1
        simp [hz j]
      have hvec : vanillaBackpropSensitivities cfg ϑ x δ_out (0 : Fin 1).succ = δ_out :=
        funext fun k => hsens1 ϑ k
      rw [hderiv, one_mul, hvec, Matrix.mulVec_apply]
      have hdot : dotProduct (fun k => (Matrix.transpose (ϑ (0 : Fin 1).succ).W) j k) δ_out =
          (ϑ 1).W c j := by
        simp only [dotProduct, Matrix.transpose_apply, δ_out, Pi.single_apply, mul_ite, mul_one,
          mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
        rfl
      exact hdot
    rw [← Real.sqrt_sq (norm_nonneg _), ← Real.sqrt_sq
      (by positivity : 0 ≤ Real.sqrt (1 + R_x ^ 2) * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖)]
    refine Real.sqrt_le_sqrt ?_
    rw [euclidSpace_norm_sq_eq_sum, Fintype.sum_sigma, Fin.sum_univ_two]
    have hl0 :
        (∑ s : (Fin (widths 1) × Fin (widths 0)) ⊕ Fin (widths 1),
            ((vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₁ x δ_out) -
              vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₂ x δ_out)) ⟨0, s⟩) ^ 2) ≤
          (1 + R_x ^ 2) * ∑ j : Fin (widths 1), ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2 := by
      rw [Fintype.sum_sum_type, Fintype.sum_prod_type]
      have hW0 :
          (∑ j, ∑ col, ((vanillaBackpropGrad cfg θ₁ x δ_out 0).W j col -
              (vanillaBackpropGrad cfg θ₂ x δ_out 0).W j col) ^ 2) =
            (∑ j, ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2) * ∑ col, x col ^ 2 := by
        have hpt : ∀ j,
            (∑ col, ((vanillaBackpropGrad cfg θ₁ x δ_out 0).W j col -
              (vanillaBackpropGrad cfg θ₂ x δ_out 0).W j col) ^ 2) =
              ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2 * ∑ col, x col ^ 2 := fun j => by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun col _ => ?_
          change (vanillaBackpropSensitivities cfg θ₁ x δ_out 0 j * vanillaActivations cfg θ₁ x 0 col -
            vanillaBackpropSensitivities cfg θ₂ x δ_out 0 j * vanillaActivations cfg θ₂ x 0 col) ^ 2 = _
          rw [hsens0 θ₁ (hz1 u) j, hsens0 θ₂ (hz2 u) j, hact0 θ₁, hact0 θ₂]
          ring
        simp_rw [hpt, ← Finset.sum_mul]
        rfl
      have hb0 :
          (∑ j, ((vanillaBackpropGrad cfg θ₁ x δ_out 0).b j -
              (vanillaBackpropGrad cfg θ₂ x δ_out 0).b j) ^ 2) ≤
            ∑ j, ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2 := by
        refine Finset.sum_le_sum fun j _ => ?_
        change (biasFactor cfg * vanillaBackpropSensitivities cfg θ₁ x δ_out 0 j -
          biasFactor cfg * vanillaBackpropSensitivities cfg θ₂ x δ_out 0 j) ^ 2 ≤ _
        rw [hsens0 θ₁ (hz1 u) j, hsens0 θ₂ (hz2 u) j, ← mul_sub, mul_pow]
        exact mul_le_of_le_one_left (sq_nonneg _) (biasFactor_sq_le_one cfg)
      change (∑ j, ∑ col, ((vanillaBackpropGrad cfg θ₁ x δ_out 0).W j col -
              (vanillaBackpropGrad cfg θ₂ x δ_out 0).W j col) ^ 2) +
            (∑ j, ((vanillaBackpropGrad cfg θ₁ x δ_out 0).b j -
              (vanillaBackpropGrad cfg θ₂ x δ_out 0).b j) ^ 2) ≤ _
      rw [hW0]
      refine (add_le_add le_rfl hb0).trans ?_
      have hs_nn : 0 ≤ ∑ j : Fin (widths 1), ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2 :=
        Finset.sum_nonneg fun _ _ => sq_nonneg _
      calc (∑ j : Fin (widths 1), ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2) * (∑ col : Fin (widths 0), x col ^ 2) +
            ∑ j : Fin (widths 1), ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2
          ≤ (∑ j : Fin (widths 1), ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2) * R_x ^ 2 +
              ∑ j : Fin (widths 1), ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2 :=
            add_le_add (mul_le_mul_of_nonneg_left hx_sq hs_nn) le_rfl
        _ = (1 + R_x ^ 2) * ∑ j : Fin (widths 1), ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2 := by ring
    have hl1 :
        (∑ s : (Fin (widths 2) × Fin (widths 1)) ⊕ Fin (widths 2),
            ((vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₁ x δ_out) -
              vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₂ x δ_out)) ⟨1, s⟩) ^ 2) ≤
          (1 + R_x ^ 2) *
            ((∑ j, ∑ col, ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) +
              ∑ j, ((θ₁ 0).b j - (θ₂ 0).b j) ^ 2) := by
      rw [Fintype.sum_sum_type, Fintype.sum_prod_type]
      have hb1_zero :
          (∑ r, ((vanillaBackpropGrad cfg θ₁ x δ_out 1).b r -
              (vanillaBackpropGrad cfg θ₂ x δ_out 1).b r) ^ 2) = 0 := by
        refine Finset.sum_eq_zero fun r _ => ?_
        change (biasFactor cfg * vanillaBackpropSensitivities cfg θ₁ x δ_out 1 r -
          biasFactor cfg * vanillaBackpropSensitivities cfg θ₂ x δ_out 1 r) ^ 2 = 0
        rw [hsens1 θ₁ r, hsens1 θ₂ r, sub_self, zero_pow (by norm_num)]
      have hW1 :
          (∑ r, ∑ j, ((vanillaBackpropGrad cfg θ₁ x δ_out 1).W r j -
              (vanillaBackpropGrad cfg θ₂ x δ_out 1).W r j) ^ 2) =
            ∑ j, (vanillaActivations cfg θ₁ x 1 j - vanillaActivations cfg θ₂ x 1 j) ^ 2 := by
        have hpt : ∀ r : Fin (widths (Fin.last 2)),
            (∑ j : Fin (widths 1), ((vanillaBackpropGrad cfg θ₁ x δ_out 1).W r j -
                (vanillaBackpropGrad cfg θ₂ x δ_out 1).W r j) ^ 2) =
              (if r = c then (1 : ℝ) else 0) *
                ∑ j : Fin (widths 1),
                  (vanillaActivations cfg θ₁ x 1 j - vanillaActivations cfg θ₂ x 1 j) ^ 2 := by
          intro r
          by_cases hr : r = c
          · subst hr
            simp only [↓reduceIte, one_mul]
            refine Finset.sum_congr rfl fun j _ => ?_
            change (vanillaBackpropSensitivities cfg θ₁ x δ_out 1 r * vanillaActivations cfg θ₁ x 1 j -
              vanillaBackpropSensitivities cfg θ₂ x δ_out 1 r * vanillaActivations cfg θ₂ x 1 j) ^ 2 = _
            rw [hsens1 θ₁ r, hsens1 θ₂ r]
            simp [δ_out]
          · simp only [hr, ↓reduceIte, zero_mul]
            refine Finset.sum_eq_zero fun j _ => ?_
            change (vanillaBackpropSensitivities cfg θ₁ x δ_out 1 r * vanillaActivations cfg θ₁ x 1 j -
              vanillaBackpropSensitivities cfg θ₂ x δ_out 1 r * vanillaActivations cfg θ₂ x 1 j) ^ 2 = 0
            rw [hsens1 θ₁ r, hsens1 θ₂ r]
            simp [δ_out, hr]
        change (∑ r : Fin (widths (Fin.last 2)), ∑ j : Fin (widths 1),
            ((vanillaBackpropGrad cfg θ₁ x δ_out 1).W r j -
              (vanillaBackpropGrad cfg θ₂ x δ_out 1).W r j) ^ 2) = _
        simp_rw [hpt, ← Finset.sum_mul]
        rw [Finset.sum_ite_eq']
        simp only [Finset.mem_univ, ↓reduceIte]
        exact one_mul _
      change (∑ r, ∑ j, ((vanillaBackpropGrad cfg θ₁ x δ_out 1).W r j -
              (vanillaBackpropGrad cfg θ₂ x δ_out 1).W r j) ^ 2) +
            (∑ r, ((vanillaBackpropGrad cfg θ₁ x δ_out 1).b r -
              (vanillaBackpropGrad cfg θ₂ x δ_out 1).b r) ^ 2) ≤ _
      rw [hW1, hb1_zero, add_zero]
      have hact_diff : ∀ j : Fin (widths 1),
          (vanillaActivations cfg θ₁ x 1 j - vanillaActivations cfg θ₂ x 1 j) ^ 2 ≤
            (1 + R_x ^ 2) *
              ((∑ col, ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) + ((θ₁ 0).b j - (θ₂ 0).b j) ^ 2) := by
        intro j
        rw [hact1 θ₁ (hz1 u) j, hact1 θ₂ (hz2 u) j]
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Option (Fin (widths 0))))
          (fun o => match o with | some col => (θ₁ 0).W j col - (θ₂ 0).W j col | none => biasFactor cfg * ((θ₁ 0).b j - (θ₂ 0).b j))
          (fun o => match o with | some col => x col | none => 1)
        simp only [Fintype.sum_option, one_pow, mul_one] at hcs
        have hdot_eq : (((θ₁ 0).W j ⬝ᵥ x + biasFactor cfg * (θ₁ 0).b j) -
            ((θ₂ 0).W j ⬝ᵥ x + biasFactor cfg * (θ₂ 0).b j)) =
            biasFactor cfg * ((θ₁ 0).b j - (θ₂ 0).b j) + ∑ col, ((θ₁ 0).W j col - (θ₂ 0).W j col) * x col := by
          simp only [dotProduct, Finset.sum_sub_distrib, sub_mul]; ring
        rw [hdot_eq]
        have hle1 : 1 + ∑ col, x col ^ 2 ≤ 1 + R_x ^ 2 := by linarith [hx_sq]
        have hb_sq : (biasFactor cfg * ((θ₁ 0).b j - (θ₂ 0).b j)) ^ 2 ≤ ((θ₁ 0).b j - (θ₂ 0).b j) ^ 2 := by
          rw [mul_pow]; exact mul_le_of_le_one_left (sq_nonneg _) (biasFactor_sq_le_one cfg)
        calc (biasFactor cfg * ((θ₁ 0).b j - (θ₂ 0).b j) + ∑ col, ((θ₁ 0).W j col - (θ₂ 0).W j col) * x col) ^ 2
            ≤ ((biasFactor cfg * ((θ₁ 0).b j - (θ₂ 0).b j)) ^ 2 + ∑ col, ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) *
                (1 + ∑ col, x col ^ 2) := hcs
          _ ≤ ((biasFactor cfg * ((θ₁ 0).b j - (θ₂ 0).b j)) ^ 2 + ∑ col, ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) *
                (1 + R_x ^ 2) := mul_le_mul_of_nonneg_left hle1 (by positivity)
          _ ≤ (((θ₁ 0).b j - (θ₂ 0).b j) ^ 2 + ∑ col, ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) *
                (1 + R_x ^ 2) := mul_le_mul_of_nonneg_right (add_le_add hb_sq le_rfl) (by positivity)
          _ = (1 + R_x ^ 2) * ((∑ col, ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) + ((θ₁ 0).b j - (θ₂ 0).b j) ^ 2) := by ring
      calc ∑ j, (vanillaActivations cfg θ₁ x 1 j - vanillaActivations cfg θ₂ x 1 j) ^ 2
          ≤ ∑ j, (1 + R_x ^ 2) *
              ((∑ col, ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) + ((θ₁ 0).b j - (θ₂ 0).b j) ^ 2) :=
            Finset.sum_le_sum fun j _ => hact_diff j
        _ = (1 + R_x ^ 2) *
              ((∑ j, ∑ col, ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) +
                ∑ j, ((θ₁ 0).b j - (θ₂ 0).b j) ^ 2) := by
            rw [← Finset.mul_sum, Finset.sum_add_distrib]
    have hnorm_sum_le :
        (∑ j : Fin (widths 1), ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2) +
          ((∑ j, ∑ col, ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) +
            ∑ j, ((θ₁ 0).b j - (θ₂ 0).b j) ^ 2) ≤
          ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ ^ 2 := by
      rw [euclidSpace_norm_sq_eq_sum, Fintype.sum_sigma, Fin.sum_univ_two]
      dsimp only
      simp only [Fintype.sum_sum_type, Fintype.sum_prod_type]
      have hW1_c :
          (∑ j : Fin (widths 1), ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2) ≤
            ∑ r : Fin (widths 2), ∑ j : Fin (widths 1), ((θ₁ 1).W r j - (θ₂ 1).W r j) ^ 2 :=
        Finset.single_le_sum
          (f := fun r => ∑ j, ((θ₁ 1).W r j - (θ₂ 1).W r j) ^ 2)
          (fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _)
          (Finset.mem_univ c)
      have hb1_nn : 0 ≤ ∑ r : Fin (widths 2), ((θ₁ 1).b r - (θ₂ 1).b r) ^ 2 :=
        Finset.sum_nonneg fun _ _ => sq_nonneg _
      change (∑ j : Fin (widths 1), ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2) +
          ((∑ j : Fin (widths 1), ∑ col : Fin (widths 0), ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) +
            ∑ j : Fin (widths 1), ((θ₁ 0).b j - (θ₂ 0).b j) ^ 2) ≤
        ((∑ j : Fin (widths 1), ∑ col : Fin (widths 0), ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) +
          ∑ j : Fin (widths 1), ((θ₁ 0).b j - (θ₂ 0).b j) ^ 2) +
          ((∑ r : Fin (widths 2), ∑ j : Fin (widths 1), ((θ₁ 1).W r j - (θ₂ 1).W r j) ^ 2) +
            ∑ r : Fin (widths 2), ((θ₁ 1).b r - (θ₂ 1).b r) ^ 2)
      linarith
    have hsum_hl :
        (∑ s : (Fin (widths 1) × Fin (widths 0)) ⊕ Fin (widths 1),
            ((vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₁ x δ_out) -
              vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₂ x δ_out)) ⟨0, s⟩) ^ 2) +
          (∑ s : (Fin (widths 2) × Fin (widths 1)) ⊕ Fin (widths 2),
            ((vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₁ x δ_out) -
              vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₂ x δ_out)) ⟨1, s⟩) ^ 2) ≤
          (1 + R_x ^ 2) *
            ((∑ j : Fin (widths 1), ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2) +
              ((∑ j : Fin (widths 1), ∑ col : Fin (widths 0), ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) +
                ∑ j : Fin (widths 1), ((θ₁ 0).b j - (θ₂ 0).b j) ^ 2)) := by
      exact (add_le_add hl0 hl1).trans_eq (mul_add (1 + R_x ^ 2) _ _).symm
    calc _ ≤ (1 + R_x ^ 2) *
            ((∑ j : Fin (widths 1), ((θ₁ 1).W c j - (θ₂ 1).W c j) ^ 2) +
              ((∑ j : Fin (widths 1), ∑ col : Fin (widths 0), ((θ₁ 0).W j col - (θ₂ 0).W j col) ^ 2) +
                ∑ j : Fin (widths 1), ((θ₁ 0).b j - (θ₂ 0).b j) ^ 2)) := hsum_hl
      _ ≤ (1 + R_x ^ 2) * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ ^ 2 :=
          mul_le_mul_of_nonneg_left hnorm_sum_le (by positivity)
      _ = (Real.sqrt (1 + R_x ^ 2) * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖) ^ 2 := by
          rw [mul_pow, Real.sq_sqrt (by positivity)]
  unfold vanillaLogitJacobianCol
  rw [← smul_sub, ← Finset.sum_sub_distrib, norm_smul, Real.norm_eq_abs,
    abs_of_pos (inv_pos.mpr hn_pos)]
  calc (data.n_samples : ℝ)⁻¹ *
        ‖∑ u : Fin data.n_samples,
          (vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₁ (data.X u) (Pi.single c 1)) -
            vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₂ (data.X u) (Pi.single c 1)))‖
      ≤ (data.n_samples : ℝ)⁻¹ *
          ∑ u : Fin data.n_samples,
            ‖vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₁ (data.X u) (Pi.single c 1)) -
              vanillaParamsToEuclid (vanillaBackpropGrad cfg θ₂ (data.X u) (Pi.single c 1))‖ :=
        mul_le_mul_of_nonneg_left (norm_sum_le _ _) (inv_nonneg.mpr hn_pos.le)
    _ ≤ (data.n_samples : ℝ)⁻¹ *
          ∑ _u : Fin data.n_samples,
            Real.sqrt (1 + R_x ^ 2) * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ :=
        mul_le_mul_of_nonneg_left
          (Finset.sum_le_sum fun u _ => hsample u) (inv_nonneg.mpr hn_pos.le)
    _ = Real.sqrt (1 + R_x ^ 2) * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
          inv_mul_cancel_left₀ hn_pos.ne']

/-- Concrete Lipschitz bound on `vanillaLogitJacobianCol` between any two parameters `θ₁, θ₂` of
a `depth = 1`, `.relu` network whose hidden preactivations are all strictly positive (`0 < z₀`). -/
theorem vanillaLogitJacobianCol_lipschitz_depth1_active_relu
    (setting : VanillaSetting)
    (hdepth : setting.model.depth = 1)
    (hact : setting.model.activation = .relu)
    {R_x : ℝ} (_hRx : 0 ≤ R_x)
    (hX : ∀ u : Fin setting.data.n_samples,
      ‖(WithLp.toLp 2 (setting.data.X u) : EuclideanSpace ℝ (Fin (setting.model.widths 0)))‖ ≤ R_x)
    (θ₁ θ₂ : VanillaParams setting.model)
    (hz1 : ∀ (u : Fin setting.data.n_samples)
      (j : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).succ)),
      0 < vanillaPreactivations setting.model θ₁ (setting.data.X u) 0 j)
    (hz2 : ∀ (u : Fin setting.data.n_samples)
      (j : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).succ)),
      0 < vanillaPreactivations setting.model θ₂ (setting.data.X u) 0 j)
    (c : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))) :
    ‖vanillaLogitJacobianCol setting θ₁ c - vanillaLogitJacobianCol setting θ₂ c‖ ≤
      Real.sqrt (1 + R_x ^ 2) * ‖vanillaParamsToEuclid θ₁ - vanillaParamsToEuclid θ₂‖ := by
  rcases setting with ⟨⟨d, widths, act, hd_in, hd_out, useBias⟩, data, opt⟩
  dsimp only at hdepth hact
  subst hdepth hact
  exact vanillaLogitJacobianCol_lipschitz_depth1_active_relu_aux widths hd_in hd_out useBias
    data opt hX θ₁ θ₂ hz1 hz2 c
end
end
end Paper.Vanilla
