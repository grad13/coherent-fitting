module

public import Paper.Math.VanillaBounds.SubspaceGeometry
public import Paper.Math.Ratchet.StochasticMarginHitting
public import Paper.Derived.BackpropLipschitz
public import Paper.Derived.JacobianOrthogonal
import Mathlib.Tactic

/-!
# Paper.Derived.EquivariantTube — Assumption-Free Equivariant Transverse Grönwall & Jacobian Bounds

Connects Batch 1's unconditional permutation-equivariance theorems
(`arch_orthComplProj_grad_proj_eq_zero`, `arch_hv_M_sym_inv`) with `BackpropLipschitz`
(`vanillaEuclidMiniBatchCEGrad_lip_on_ball`, `vanillaLogitJacobianCol_lip_on_ball`) to prove
assumption-free transverse dynamics bounds (no artificial transverse contraction `μ > 0`):
1. `derived_orthComplProj_grad_le`: `‖P_{U_s^⊥} g_B(θ)‖ ≤ L_trans * s_pos_of s θ`.
2. `derived_homogeneous_tube_one_step`: 1-step upper homogeneous Grönwall bound
   `s_pos(step B θ) ≤ (1 + η * L_trans) * s_pos(θ)` and lower seed survival bound
   `(1 - η * L_trans) * s_pos(θ) ≤ s_pos(step B θ)`.
3. `derived_homogeneous_tube_stay_induction`: multi-step induction along `prefixStochTraj`
   yielding `‖P_{U_s^⊥} θ_t‖ ≤ (1 + η * L_trans)^t * ‖P_{U_s^⊥} θ₀‖ ≤ δ_tube s.castSucc`.
4. `derived_hv_M_lip_and_sym_inv`: combines `arch_hv_M_sym_inv` with
   `vanillaLogitJacobianCol_lip_on_ball` via `v_M_orth_le_of_lip_and_subspace_inv`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma starProjection_norm_le {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Submodule ℝ E) [U.HasOrthogonalProjection] (v : E) :
    ‖(U.starProjection v : E)‖ ≤ ‖v‖ := by
  have hpyth := (Paper.Math.DynamicEoS.orthComplProj_properties U).2.1 v
  have hsq : ‖(U.starProjection v : E)‖ ^ 2 ≤ ‖v‖ ^ 2 := by
    linarith [sq_nonneg ‖Paper.Math.DynamicEoS.orthComplProj U v‖]
  nlinarith [norm_nonneg (U.starProjection v : E), norm_nonneg v]

private lemma orthComplProj_smul {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (U : Submodule ℝ E) [U.HasOrthogonalProjection] (c : ℝ) (v : E) :
    Paper.Math.DynamicEoS.orthComplProj U (c • v) = c • Paper.Math.DynamicEoS.orthComplProj U v := by
  unfold Paper.Math.DynamicEoS.orthComplProj
  rw [map_smul, smul_sub]

private lemma euclidToVanillaParams_vanillaParamsToEuclid {cfg : VanillaModelConfig}
    (θ : VanillaParams cfg) :
    euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by
  funext i
  cases h : θ i
  dsimp [euclidToVanillaParams, vanillaParamsToEuclid]
  congr 1
  · ext r c; simp [h]
  · ext r; simp [h]

private lemma vanillaParamsToEuclid_vanillaCESGDStep (setting : VanillaSetting)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model) :
    vanillaParamsToEuclid (vanillaCESGDStep setting B θ) =
      vanillaParamsToEuclid θ -
        setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) := by
  ext ⟨i, s⟩
  cases s with
  | inl rc => rfl
  | inr r => rfl

/-- **Assumption-Free Transverse Gradient Bound (`derived_orthComplProj_grad_le`)**:
On `arch.InParamBall θ`, whenever the pair `(θ, P_{U_s} θ)` satisfies `VanillaPairSmooth` on the
mini-batch `B` (unconditional for `.tanh`, or from segment-wise `VanillaSmoothAt` for `.relu`),
the orthogonal-complement projection of the mini-batch CE gradient vanishes linearly in
`arch.s_pos_of s θ = ‖P_{U_s^⊥} θ‖` with constant `derivedGradLip setting.model arch.R_par setting.R_x`. -/
theorem derived_orthComplProj_grad_le
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (hball : arch.InParamBall θ)
    (hs : ∀ m, VanillaPairSmooth setting.model θ
      (euclidToVanillaParams ((arch.U s.castSucc).starProjection (vanillaParamsToEuclid θ)))
      (setting.data.X (B m))) :
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
        (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ ≤
      derivedGradLip setting.model arch.R_par setting.R_x * arch.s_pos_of s θ := by
  let U := arch.U s.castSucc
  let v := vanillaParamsToEuclid θ
  let v_sym : VanillaParamSpace setting.model := (U.starProjection v : VanillaParamSpace setting.model)
  have hv_sym_ball : ‖v_sym‖ ≤ arch.R_par := (starProjection_norm_le U v).trans hball
  have hzero : Paper.Math.DynamicEoS.orthComplProj U (vanillaEuclidMiniBatchCEGrad setting B v_sym) = 0 :=
    arch.arch_orthComplProj_grad_proj_eq_zero s.castSucc B v
  have hsub : Paper.Math.DynamicEoS.orthComplProj U (vanillaEuclidMiniBatchCEGrad setting B v) =
      Paper.Math.DynamicEoS.orthComplProj U
        (vanillaEuclidMiniBatchCEGrad setting B v - vanillaEuclidMiniBatchCEGrad setting B v_sym) := by
    rw [(Paper.Math.DynamicEoS.orthComplProj_properties U).1, hzero, sub_zero]
  have hnonexp : ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaEuclidMiniBatchCEGrad setting B v)‖ ≤
      ‖vanillaEuclidMiniBatchCEGrad setting B v - vanillaEuclidMiniBatchCEGrad setting B v_sym‖ := by
    rw [hsub]
    exact (Paper.Math.DynamicEoS.orthComplProj_properties U).2.2 _
  have hlip := vanillaEuclidMiniBatchCEGrad_lip_on_ball setting setting.dataset_input_norm_le_R_x
    B v v_sym hball hv_sym_ball (fun m => by
      simpa [v, euclidToVanillaParams_vanillaParamsToEuclid] using hs m)
  exact hnonexp.trans (by simpa [VanillaStageArchitecture.s_pos_of, Paper.Math.DynamicEoS.orthComplProj, v, v_sym] using hlip)

/-- Unconditional `.tanh` specialization of `derived_orthComplProj_grad_le`. -/
theorem derived_orthComplProj_grad_le_tanh
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (htanh : setting.model.activation = .tanh)
    (s : Fin K)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (hball : arch.InParamBall θ) :
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
        (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ ≤
      derivedGradLip setting.model arch.R_par setting.R_x * arch.s_pos_of s θ :=
  derived_orthComplProj_grad_le arch s B θ hball
    (fun _ => vanillaPairSmooth_tanh setting.model htanh _ _ _)

/-- Segment-smooth `.relu`/`.tanh` specialization of `derived_orthComplProj_grad_le`. -/
theorem derived_orthComplProj_grad_le_of_segment_smooth
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (hball : arch.InParamBall θ)
    (hseg : ∀ m, ∀ t ∈ Set.Icc (0 : ℝ) 1,
      VanillaSmoothAt setting.model
        (euclidToVanillaParams ((1 - t) • vanillaParamsToEuclid θ +
          t • ((arch.U s.castSucc).starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace setting.model)))
        (setting.data.X (B m))) :
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
        (vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ ≤
      derivedGradLip setting.model arch.R_par setting.R_x * arch.s_pos_of s θ :=
  derived_orthComplProj_grad_le arch s B θ hball fun m => by
    have hps := vanillaPairSmooth_of_segment_smooth (vanillaParamsToEuclid θ)
      ((arch.U s.castSucc).starProjection (vanillaParamsToEuclid θ) : VanillaParamSpace setting.model)
      (setting.data.X (B m)) (hseg m)
    rwa [euclidToVanillaParams_vanillaParamsToEuclid] at hps

/-- **Assumption-Free 1-Step Homogeneous Grönwall & Seed Survival Bounds (`derived_homogeneous_tube_one_step`)**:
Under `0 ≤ η`, on `arch.InParamBall θ` with `VanillaPairSmooth` between `θ` and `P_{U_s} θ`,
1. Upper Grönwall bound: `s_pos(step B θ) ≤ (1 + η * L_trans) * s_pos(θ)`,
2. Lower seed survival bound: `(1 - η * L_trans) * s_pos(θ) ≤ s_pos(step B θ)`,
where `L_trans = derivedGradLip setting.model arch.R_par setting.R_x`. -/
theorem derived_homogeneous_tube_one_step
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (θ : VanillaParams setting.model)
    (hη : 0 ≤ setting.opt.η)
    (hball : arch.InParamBall θ)
    (hs : ∀ m, VanillaPairSmooth setting.model θ
      (euclidToVanillaParams ((arch.U s.castSucc).starProjection (vanillaParamsToEuclid θ)))
      (setting.data.X (B m))) :
    let L_trans := derivedGradLip setting.model arch.R_par setting.R_x
    arch.s_pos_of s (vanillaCESGDStep setting B θ) ≤
        (1 + setting.opt.η * L_trans) * arch.s_pos_of s θ ∧
      (1 - setting.opt.η * L_trans) * arch.s_pos_of s θ ≤
        arch.s_pos_of s (vanillaCESGDStep setting B θ) := by
  intro L_trans
  let U := arch.U s.castSucc
  let v := vanillaParamsToEuclid θ
  let g := vanillaEuclidMiniBatchCEGrad setting B v
  have hstep : Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid (vanillaCESGDStep setting B θ)) =
      Paper.Math.DynamicEoS.orthComplProj U v - setting.opt.η • Paper.Math.DynamicEoS.orthComplProj U g := by
    rw [vanillaParamsToEuclid_vanillaCESGDStep, (Paper.Math.DynamicEoS.orthComplProj_properties U).1,
      orthComplProj_smul]
  have hgrad := derived_orthComplProj_grad_le arch s B θ hball hs
  have hηg : ‖setting.opt.η • Paper.Math.DynamicEoS.orthComplProj U g‖ ≤
      setting.opt.η * (L_trans * arch.s_pos_of s θ) := by
    rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]
    exact mul_le_mul_of_nonneg_left hgrad hη
  constructor
  · have htri : ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid (vanillaCESGDStep setting B θ))‖ ≤
        ‖Paper.Math.DynamicEoS.orthComplProj U v‖ + ‖setting.opt.η • Paper.Math.DynamicEoS.orthComplProj U g‖ := by
      rw [hstep]; exact norm_sub_le _ _
    change ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid (vanillaCESGDStep setting B θ))‖ ≤ _
    linarith [show arch.s_pos_of s θ = ‖Paper.Math.DynamicEoS.orthComplProj U v‖ from rfl]
  · have hrev : ‖Paper.Math.DynamicEoS.orthComplProj U v‖ ≤
        ‖Paper.Math.DynamicEoS.orthComplProj U v - setting.opt.η • Paper.Math.DynamicEoS.orthComplProj U g‖ +
          ‖setting.opt.η • Paper.Math.DynamicEoS.orthComplProj U g‖ := by
      simpa [sub_add_cancel] using norm_add_le
        (Paper.Math.DynamicEoS.orthComplProj U v - setting.opt.η • Paper.Math.DynamicEoS.orthComplProj U g)
        (setting.opt.η • Paper.Math.DynamicEoS.orthComplProj U g)
    rw [← hstep] at hrev
    change _ ≤ ‖Paper.Math.DynamicEoS.orthComplProj U (vanillaParamsToEuclid (vanillaCESGDStep setting B θ))‖
    linarith [show arch.s_pos_of s θ = ‖Paper.Math.DynamicEoS.orthComplProj U v‖ from rfl]

/-- **Multi-Step Homogeneous Grönwall Tube-Stay Induction (`derived_homogeneous_tube_stay_induction`)**:
Along any `T`-step stochastic mini-batch trajectory `prefixStochTraj (vanillaStochStep setting) θ₀ ω`,
if every visited iterate `k < T` lies in `arch.InParamBall` and satisfies `VanillaPairSmooth` to its
`arch.U s.castSucc` projection, then for all `t ≤ T`:
`‖P_{U_s^⊥} θ_t‖ ≤ (1 + η * L_trans)^t * ‖P_{U_s^⊥} θ₀‖ ≤ δ_tube s.castSucc`
whenever `(1 + η * L_trans)^T * ‖P_{U_s^⊥} θ₀‖ ≤ δ_tube s.castSucc` (no `μ > 0` needed). -/
theorem derived_homogeneous_tube_stay_induction
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K)
    (θ₀ : VanillaParams setting.model)
    {T : ℕ}
    (ω : Fin T → (Fin setting.opt.batchSize → Fin setting.data.n_samples))
    (hη : 0 ≤ setting.opt.η)
    (hball : ∀ (k : ℕ) (hk : k < T),
      arch.InParamBall (prefixStochTraj (vanillaStochStep setting) θ₀ ω k (Nat.le_of_lt hk)))
    (hs : ∀ (k : ℕ) (hk : k < T) (m : Fin setting.opt.batchSize),
      let θ_k := prefixStochTraj (vanillaStochStep setting) θ₀ ω k (Nat.le_of_lt hk)
      VanillaPairSmooth setting.model θ_k
        (euclidToVanillaParams ((arch.U s.castSucc).starProjection (vanillaParamsToEuclid θ_k)))
        (setting.data.X (ω ⟨k, hk⟩ m)))
    (hbudget : (1 + setting.opt.η * derivedGradLip setting.model arch.R_par setting.R_x) ^ T *
      arch.s_pos_of s θ₀ ≤ arch.δ_tube s.castSucc) :
    let L_trans := derivedGradLip setting.model arch.R_par setting.R_x
    ∀ (t : ℕ) (ht : t ≤ T),
      arch.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) ≤
          (1 + setting.opt.η * L_trans) ^ t * arch.s_pos_of s θ₀ ∧
        arch.InStageTube s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) := by
  intro L_trans
  have hL_nn : 0 ≤ L_trans := Real.sqrt_nonneg _
  have hfac_ge_one : 1 ≤ 1 + setting.opt.η * L_trans := by
    linarith [mul_nonneg hη hL_nn]
  have hgrow : ∀ (t : ℕ) (ht : t ≤ T),
      arch.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) ≤
        (1 + setting.opt.η * L_trans) ^ t * arch.s_pos_of s θ₀ := by
    intro t
    induction t with
    | zero =>
      intro _
      simp [prefixStochTraj]
    | succ t ih =>
      intro ht
      have hlt : t < T := Nat.lt_of_succ_le ht
      have h1 := (derived_homogeneous_tube_one_step arch s (ω ⟨t, hlt⟩)
        (prefixStochTraj (vanillaStochStep setting) θ₀ ω t (Nat.le_of_lt hlt))
        hη (hball t hlt) (hs t hlt)).1
      have hih := ih (Nat.le_of_lt hlt)
      change arch.s_pos_of s
        (vanillaCESGDStep setting (ω ⟨t, hlt⟩)
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω t (Nat.le_of_lt hlt))) ≤ _
      calc arch.s_pos_of s
            (vanillaCESGDStep setting (ω ⟨t, hlt⟩)
              (prefixStochTraj (vanillaStochStep setting) θ₀ ω t (Nat.le_of_lt hlt)))
          ≤ (1 + setting.opt.η * L_trans) *
              arch.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t (Nat.le_of_lt hlt)) := h1
        _ ≤ (1 + setting.opt.η * L_trans) *
              ((1 + setting.opt.η * L_trans) ^ t * arch.s_pos_of s θ₀) :=
            mul_le_mul_of_nonneg_left hih (by linarith)
        _ = (1 + setting.opt.η * L_trans) ^ (t + 1) * arch.s_pos_of s θ₀ := by ring
  intro t ht
  refine ⟨hgrow t ht, ?_⟩
  have hpow : (1 + setting.opt.η * L_trans) ^ t ≤ (1 + setting.opt.η * L_trans) ^ T :=
    pow_le_pow_right₀ hfac_ge_one ht
  have hs0_nn : 0 ≤ arch.s_pos_of s θ₀ := norm_nonneg _
  exact (hgrow t ht).trans ((mul_le_mul_of_nonneg_right hpow hs0_nn).trans hbudget)

/-- Unconditional `.tanh` specialization of `derived_homogeneous_tube_stay_induction`. -/
theorem derived_homogeneous_tube_stay_induction_tanh
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (htanh : setting.model.activation = .tanh)
    (s : Fin K)
    (θ₀ : VanillaParams setting.model)
    {T : ℕ}
    (ω : Fin T → (Fin setting.opt.batchSize → Fin setting.data.n_samples))
    (hη : 0 ≤ setting.opt.η)
    (hball : ∀ (k : ℕ) (hk : k < T),
      arch.InParamBall (prefixStochTraj (vanillaStochStep setting) θ₀ ω k (Nat.le_of_lt hk)))
    (hbudget : (1 + setting.opt.η * derivedGradLip setting.model arch.R_par setting.R_x) ^ T *
      arch.s_pos_of s θ₀ ≤ arch.δ_tube s.castSucc) :
    let L_trans := derivedGradLip setting.model arch.R_par setting.R_x
    ∀ (t : ℕ) (ht : t ≤ T),
      arch.s_pos_of s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) ≤
          (1 + setting.opt.η * L_trans) ^ t * arch.s_pos_of s θ₀ ∧
        arch.InStageTube s (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) :=
  derived_homogeneous_tube_stay_induction arch s θ₀ ω hη hball
    (fun _ _ _ => vanillaPairSmooth_tanh setting.model htanh _ _ _) hbudget

/-- **Assumption-Free Orthogonal Jacobian Bound (`derived_hv_M_lip_and_sym_inv`)**:
Combines unconditional `arch_hv_M_sym_inv` with `vanillaLogitJacobianCol_lip_on_ball` via
`v_M_orth_le_of_lip_and_subspace_inv` on `arch.InParamBall θ` (unconditional for `.tanh`,
and under `VanillaPairSmooth` between `θ` and `P_{U_m} θ` for `.relu`). -/
theorem derived_hv_M_lip_and_sym_inv
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (m : Fin (K + 1))
    (θ : VanillaParams setting.model)
    (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (hball : arch.InParamBall θ)
    (hs : ∀ u, VanillaPairSmooth setting.model θ
      (euclidToVanillaParams ((arch.U m).starProjection (vanillaParamsToEuclid θ)))
      (setting.data.X u)) :
    ‖arch.v_M_of θ j -
        ((arch.U m).starProjection (arch.v_M_of θ j) : VanillaParamSpace setting.model)‖ ≤
      derivedLogitJacobianLip setting.model arch.R_par setting.R_x *
        ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ := by
  let v := vanillaParamsToEuclid θ
  let v_sym : VanillaParamSpace setting.model := ((arch.U m).starProjection v : VanillaParamSpace setting.model)
  have htoEuclid : vanillaParamsToEuclid (euclidToVanillaParams v_sym) = v_sym := by
    ext ⟨i, s⟩; cases s <;> rfl
  have hv_sym_ball : ‖vanillaParamsToEuclid (euclidToVanillaParams v_sym)‖ ≤ arch.R_par := by
    rw [htoEuclid]; exact (starProjection_norm_le (arch.U m) v).trans hball
  have hlip : ‖arch.v_M_of θ j - arch.v_M_of (euclidToVanillaParams v_sym) j‖ ≤
      derivedLogitJacobianLip setting.model arch.R_par setting.R_x * ‖v - v_sym‖ := by
    have h := vanillaLogitJacobianCol_lip_on_ball setting setting.dataset_input_norm_le_R_x
      θ (euclidToVanillaParams v_sym) hball hv_sym_ball hs j
    rwa [htoEuclid] at h
  exact v_M_orth_le_of_lip_and_subspace_inv (arch.U m) (fun θ' => arch.v_M_of θ' j)
    (derivedLogitJacobianLip setting.model arch.R_par setting.R_x) θ hlip
    (arch.arch_hv_M_sym_inv m v j)

/-- Unconditional `.tanh` specialization of `derived_hv_M_lip_and_sym_inv`. -/
theorem derived_hv_M_lip_and_sym_inv_tanh
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (htanh : setting.model.activation = .tanh)
    (m : Fin (K + 1))
    (θ : VanillaParams setting.model)
    (j : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (hball : arch.InParamBall θ) :
    ‖arch.v_M_of θ j -
        ((arch.U m).starProjection (arch.v_M_of θ j) : VanillaParamSpace setting.model)‖ ≤
      derivedLogitJacobianLip setting.model arch.R_par setting.R_x *
        ‖Paper.Math.DynamicEoS.orthComplProj (arch.U m) (vanillaParamsToEuclid θ)‖ :=
  derived_hv_M_lip_and_sym_inv arch m θ j hball
    (fun _ => vanillaPairSmooth_tanh setting.model htanh _ _ _)

end
end
end Paper.CoherentFitting
