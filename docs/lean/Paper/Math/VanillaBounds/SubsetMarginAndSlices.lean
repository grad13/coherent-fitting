module

public import Paper.Math.VanillaBounds.BallGradBounds
import Mathlib.Tactic

/-!
# Paper.Math.VanillaBounds.SubsetMarginAndSlices — Subset Margins, Layer Slices & Unit-Drift Observables

Provides:
1. `vanillaSubsetMargin` and `vanillaSubsetMargin_abs_le_on_ball`: concrete subset-averaged
   multiclass logit margin and its arbitrary-depth parameter-ball ceiling;
2. `StageCopyLayout`, `vanillaWeightSubFrobNorm`, `euclidLayerRowSlice`,
   `vanillaBallGradBound_pos`, and `vanillaWeightSubFrobNorm_step_le_on_ball`;
3. `vanillaWUnit`, `vanillaAGainLoc`, `vanillaXiLoc`, and `vanillaWUnit_step_eq`.
-/

namespace Paper.Vanilla

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Concrete subset-averaged multiclass logit margin
`(∑ u ∈ S, (z_{c_pos}(x_u) - z_{c_neg}(x_u))) / S.card` directly evaluated on `VanillaParams`. -/
def vanillaSubsetMargin (setting : VanillaSetting)
    (S : Finset (Fin setting.data.n_samples))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (θ : VanillaParams setting.model) : ℝ :=
  (∑ u ∈ S,
    (vanillaLogits setting.model θ (setting.data.X u) c_pos -
      vanillaLogits setting.model θ (setting.data.X u) c_neg)) / (S.card : ℝ)

theorem vanillaSubsetMargin_abs_le_on_ball
    (setting : VanillaSetting)
    (S : Finset (Fin setting.data.n_samples))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (θ_ref : VanillaParams setting.model) {R_horizon R_x : ℝ}
    (hX : ∀ u : Fin setting.data.n_samples,
      ‖(WithLp.toLp 2 (setting.data.X u) : EuclideanSpace ℝ (Fin (setting.model.widths 0)))‖ ≤ R_x)
    (θ : VanillaParams setting.model)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon) :
    |vanillaSubsetMargin setting S c_pos c_neg θ| ≤
      2 * Real.sqrt (vanillaFwdSqBound (‖vanillaParamsToEuclid θ_ref‖ + R_horizon) R_x
        (setting.model.depth + 1)) := by
  by_cases hS : S = ∅
  · subst hS
    simp [vanillaSubsetMargin]
  · have hS_ne : S.Nonempty := Finset.nonempty_iff_ne_empty.mpr hS
    have hcard_pos : (0 : ℝ) < (S.card : ℝ) := Nat.cast_pos.mpr (Finset.card_pos.mpr hS_ne)
    let R_par : ℝ := ‖vanillaParamsToEuclid θ_ref‖ + R_horizon
    have hθ_par : ‖vanillaParamsToEuclid θ‖ ≤ R_par := by
      have htri := norm_add_le (vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref)
        (vanillaParamsToEuclid θ_ref)
      rw [sub_add_cancel] at htri
      dsimp [R_par]
      linarith [hball, htri]
    have hlogit : ∀ (u : Fin setting.data.n_samples)
        (c : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))),
        |vanillaLogits setting.model θ (setting.data.X u) c| ≤
          Real.sqrt (vanillaFwdSqBound R_par R_x (setting.model.depth + 1)) := by
      intro u c
      have hx_sq : ∑ i : Fin (setting.model.widths 0), (setting.data.X u) i ^ 2 ≤ R_x ^ 2 := by
        have hx_norm := hX u
        have hsq :
            ‖(WithLp.toLp 2 (setting.data.X u) :
                EuclideanSpace ℝ (Fin (setting.model.widths 0)))‖ ^ 2 ≤ R_x ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) hx_norm 2
        rwa [euclidSpace_norm_sq_eq_sum] at hsq
      have hact_sum := vanillaActivations_sq_sum_le θ hθ_par (setting.data.X u) hx_sq
        (Fin.last (setting.model.depth + 1))
      have hsingle :
          (vanillaLogits setting.model θ (setting.data.X u) c) ^ 2 ≤
            vanillaFwdSqBound R_par R_x (setting.model.depth + 1) := by
        unfold vanillaLogits
        exact (Finset.single_le_sum
          (fun c' _ => sq_nonneg (vanillaActivations setting.model θ (setting.data.X u)
            (Fin.last (setting.model.depth + 1)) c'))
          (Finset.mem_univ c)).trans hact_sum
      have hsqrt := Real.sqrt_le_sqrt hsingle
      rwa [Real.sqrt_sq_eq_abs] at hsqrt
    have hdiff : ∀ u ∈ S,
        |vanillaLogits setting.model θ (setting.data.X u) c_pos -
          vanillaLogits setting.model θ (setting.data.X u) c_neg| ≤
          2 * Real.sqrt (vanillaFwdSqBound R_par R_x (setting.model.depth + 1)) := fun u _ =>
      (abs_sub _ _).trans (by linarith [hlogit u c_pos, hlogit u c_neg])
    unfold vanillaSubsetMargin
    rw [abs_div, abs_of_pos hcard_pos, div_le_iff₀ hcard_pos]
    calc |∑ u ∈ S, (vanillaLogits setting.model θ (setting.data.X u) c_pos -
            vanillaLogits setting.model θ (setting.data.X u) c_neg)|
        ≤ ∑ u ∈ S, |vanillaLogits setting.model θ (setting.data.X u) c_pos -
            vanillaLogits setting.model θ (setting.data.X u) c_neg| :=
          Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _u ∈ S, (2 * Real.sqrt (vanillaFwdSqBound R_par R_x (setting.model.depth + 1))) :=
          Finset.sum_le_sum hdiff
      _ = 2 * Real.sqrt (vanillaFwdSqBound R_par R_x (setting.model.depth + 1)) * (S.card : ℝ) := by
          rw [Finset.sum_const, nsmul_eq_mul, mul_comm]

/-! ## Arbitrary-Depth Layer Slices, Frobenius Norms & `r_loc` Step Bounds -/

/-- Stage-to-layer placement record specifying which computational hidden layer `ℓ s : Fin cfg.depth`
and which `p_blk × k_copy` disjoint hidden neuron indices stage `s` expands. -/
structure StageCopyLayout (cfg : VanillaModelConfig) (K p_blk k_copy : ℕ) where
  ℓ : Fin K → Fin cfg.depth
  copyIdx : (s : Fin K) → Fin p_blk → Fin k_copy → Fin (cfg.widths (ℓ s).succ.castSucc)
  hinj : ∀ s : Fin K, Function.Injective (fun p : Fin p_blk × Fin k_copy => copyIdx s p.1 p.2)

/-- Layer-`0` copy index extraction from a `StageCopyLayout` whose stages all sit at hidden
layer `0`. -/
def StageCopyLayout.layer0CopyIdx {cfg : VanillaModelConfig} {K p_blk k_copy : ℕ}
    (layout : StageCopyLayout cfg K p_blk k_copy)
    (hℓ0 : ∀ s : Fin K, (layout.ℓ s).val = 0)
    (s : Fin K) (r : Fin p_blk) (j : Fin k_copy) : Fin (cfg.widths 1) :=
  (layout.copyIdx s r j).cast (by
    have h1 : (layout.ℓ s).succ.castSucc = (1 : Fin (cfg.depth + 2)) := by
      ext
      simp [hℓ0 s, Nat.mod_eq_of_lt (by omega : 1 < cfg.depth + 2)]
    rw [h1])

lemma StageCopyLayout.layer0CopyIdx_inj {cfg : VanillaModelConfig} {K p_blk k_copy : ℕ}
    (layout : StageCopyLayout cfg K p_blk k_copy)
    (hℓ0 : ∀ s : Fin K, (layout.ℓ s).val = 0)
    (s : Fin K) :
    Function.Injective (fun p : Fin p_blk × Fin k_copy => layout.layer0CopyIdx hℓ0 s p.1 p.2) := by
  intro p q hpq
  have hval : (layout.layer0CopyIdx hℓ0 s p.1 p.2).val =
      (layout.layer0CopyIdx hℓ0 s q.1 q.2).val := congrArg Fin.val hpq
  exact layout.hinj s (Fin.ext hval)

/-- Subset-layer weight Frobenius norm `√(∑ i ∈ layers, ‖(θ i).W‖_F^2)` for `VanillaParams cfg`. -/
def vanillaWeightSubFrobNorm (cfg : VanillaModelConfig)
    (layers : Finset (Fin (cfg.depth + 1))) (θ : VanillaParams cfg) : ℝ :=
  Real.sqrt (∑ i ∈ layers,
    ∑ r : Fin (cfg.widths i.succ), ∑ c : Fin (cfg.widths i.castSucc), (θ i).W r c ^ 2)

/-- Arbitrary-layer incoming weight vector: row `j` of `(θ i).W` in `EuclideanSpace`. -/
def vanillaLayerUnitWeight (cfg : VanillaModelConfig) (i : Fin (cfg.depth + 1))
    (j : Fin (cfg.widths i.succ)) (θ : VanillaParams cfg) :
    EuclideanSpace ℝ (Fin (cfg.widths i.castSucc)) :=
  WithLp.toLp 2 (fun c => (θ i).W j c)

/-- Arbitrary-layer outgoing weight vector: column `j` of `(θ i).W` in `EuclideanSpace`. -/
def vanillaLayerOutCol (cfg : VanillaModelConfig) (i : Fin (cfg.depth + 1))
    (j : Fin (cfg.widths i.castSucc)) (θ : VanillaParams cfg) :
    EuclideanSpace ℝ (Fin (cfg.widths i.succ)) :=
  WithLp.toLp 2 (fun r => (θ i).W r j)

/-- Arbitrary-layer row slice extracted from any `v : VanillaParamSpace cfg`. -/
def euclidLayerRowSlice (cfg : VanillaModelConfig) (i : Fin (cfg.depth + 1))
    (j : Fin (cfg.widths i.succ)) (v : VanillaParamSpace cfg) :
    EuclideanSpace ℝ (Fin (cfg.widths i.castSucc)) :=
  WithLp.toLp 2 (fun c => v ⟨i, Sum.inl (j, c)⟩)

lemma vanillaWeightSubFrobNorm_nonneg (cfg : VanillaModelConfig)
    (layers : Finset (Fin (cfg.depth + 1))) (θ : VanillaParams cfg) :
    0 ≤ vanillaWeightSubFrobNorm cfg layers θ :=
  Real.sqrt_nonneg _

lemma vanillaWeightSubFrobNorm_le_euclid (cfg : VanillaModelConfig)
    (layers : Finset (Fin (cfg.depth + 1))) (θ : VanillaParams cfg) :
    vanillaWeightSubFrobNorm cfg layers θ ≤ ‖vanillaParamsToEuclid θ‖ := by
  unfold vanillaWeightSubFrobNorm
  rw [← Real.sqrt_sq (norm_nonneg _)]
  refine Real.sqrt_le_sqrt ?_
  rw [euclidSpace_norm_sq_eq_sum, Fintype.sum_sigma]
  refine (Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ layers) ?_).trans ?_
  · intro i _ _
    exact Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _
  · refine Finset.sum_le_sum fun i _ => ?_
    rw [Fintype.sum_sum_type, Fintype.sum_prod_type]
    have hb_nn : 0 ≤ ∑ r : Fin (cfg.widths i.succ),
        ((vanillaParamsToEuclid θ) ⟨i, Sum.inr r⟩) ^ 2 :=
      Finset.sum_nonneg fun _ _ => sq_nonneg _
    have hW_eq :
        (∑ r : Fin (cfg.widths i.succ), ∑ c : Fin (cfg.widths i.castSucc), (θ i).W r c ^ 2) =
          ∑ r : Fin (cfg.widths i.succ), ∑ c : Fin (cfg.widths i.castSucc),
            ((vanillaParamsToEuclid θ) ⟨i, Sum.inl (r, c)⟩) ^ 2 := rfl
    linarith

lemma vanillaFirstLayerUnitWeight_norm_le_subFrobNorm
    (setting : VanillaSetting)
    (layers : Finset (Fin (setting.model.depth + 1)))
    (h0 : (0 : Fin (setting.model.depth + 1)) ∈ layers)
    (j : Fin (setting.model.widths 1)) (θ : VanillaParams setting.model) :
    ‖vanillaFirstLayerUnitWeight setting j θ‖ ≤
      vanillaWeightSubFrobNorm setting.model layers θ := by
  rw [← Real.sqrt_sq (norm_nonneg _)]
  refine Real.sqrt_le_sqrt ?_
  rw [euclidSpace_norm_sq_eq_sum]
  have hrow :
      (∑ c : Fin (setting.model.widths 0), (vanillaFirstLayerUnitWeight setting j θ c) ^ 2) ≤
        ∑ r : Fin (setting.model.widths 1),
          ∑ c : Fin (setting.model.widths 0), (θ 0).W r c ^ 2 :=
    Finset.single_le_sum
      (f := fun r : Fin (setting.model.widths 1) =>
        ∑ c : Fin (setting.model.widths 0), (θ 0).W r c ^ 2)
      (fun r _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (Finset.mem_univ j)
  have hlayer :
      (∑ r : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).succ),
          ∑ c : Fin (setting.model.widths (0 : Fin (setting.model.depth + 1)).castSucc),
            (θ 0).W r c ^ 2) ≤
        ∑ i ∈ layers,
          ∑ r : Fin (setting.model.widths i.succ),
            ∑ c : Fin (setting.model.widths i.castSucc), (θ i).W r c ^ 2 :=
    Finset.single_le_sum
      (f := fun i : Fin (setting.model.depth + 1) =>
        ∑ r : Fin (setting.model.widths i.succ),
          ∑ c : Fin (setting.model.widths i.castSucc), (θ i).W r c ^ 2)
      (fun i _ => Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) h0
  exact hrow.trans hlayer

lemma vanillaBallGradBound_pos (setting : VanillaSetting)
    (θ_ref : VanillaParams setting.model) (R_horizon R_x : ℝ) :
    0 < vanillaBallGradBound setting θ_ref R_horizon R_x := by
  unfold vanillaBallGradBound
  refine Real.sqrt_pos.mpr ?_
  let R_par : ℝ := ‖vanillaParamsToEuclid θ_ref‖ + R_horizon
  have hlast :
      (2 : ℝ) ≤
        vanillaBwdSqBound R_par (setting.model.depth - (Fin.last setting.model.depth).val) *
          (vanillaFwdSqBound R_par R_x (Fin.last setting.model.depth).val + 1) := by
    have hval : setting.model.depth - (Fin.last setting.model.depth).val = 0 := by simp
    rw [hval]
    have hfwd_nn := vanillaFwdSqBound_nonneg R_par R_x (Fin.last setting.model.depth).val
    change 2 * (vanillaFwdSqBound R_par R_x (Fin.last setting.model.depth).val + 1) ≥ 2
    linarith
  have hmem :
      vanillaBwdSqBound R_par (setting.model.depth - (Fin.last setting.model.depth).val) *
          (vanillaFwdSqBound R_par R_x (Fin.last setting.model.depth).val + 1) ≤
        ∑ i : Fin (setting.model.depth + 1),
          vanillaBwdSqBound R_par (setting.model.depth - i.val) *
            (vanillaFwdSqBound R_par R_x i.val + 1) :=
    Finset.single_le_sum
      (f := fun i : Fin (setting.model.depth + 1) =>
        vanillaBwdSqBound R_par (setting.model.depth - i.val) *
          (vanillaFwdSqBound R_par R_x i.val + 1))
      (fun i _ => mul_nonneg (vanillaBwdSqBound_nonneg _ _)
        (add_nonneg (vanillaFwdSqBound_nonneg _ _ _) zero_le_one))
      (Finset.mem_univ (Fin.last setting.model.depth))
  linarith

/-- Arbitrary-depth 1-step CE-SGD bound on the weight-subblock Frobenius norm `r_loc`,
discharged unconditionally on `InHorizonBall` via `vanillaEuclidMiniBatchCEGrad_norm_le_on_ball`. -/
theorem vanillaWeightSubFrobNorm_step_le_on_ball
    (setting : VanillaSetting)
    (layers : Finset (Fin (setting.model.depth + 1)))
    (θ_ref : VanillaParams setting.model) {R_horizon R_x : ℝ}
    (hX : ∀ u : Fin setting.data.n_samples,
      ‖(WithLp.toLp 2 (setting.data.X u) : EuclideanSpace ℝ (Fin (setting.model.widths 0)))‖ ≤ R_x)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hη : 0 ≤ setting.opt.η)
    (hball : ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid θ_ref‖ ≤ R_horizon) :
    vanillaWeightSubFrobNorm setting.model layers (vanillaCESGDStep setting B θ) ≤
      vanillaWeightSubFrobNorm setting.model layers θ +
        setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x := by
  let g_E := vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)
  have hg_bd : ‖g_E‖ ≤ vanillaBallGradBound setting θ_ref R_horizon R_x :=
    vanillaEuclidMiniBatchCEGrad_norm_le_on_ball setting θ_ref hX θ B hball
  -- Project onto the `(layers, W)` coordinates in `VanillaParamSpace`.
  let projW : VanillaParams setting.model → VanillaParamSpace setting.model := fun ϑ =>
    (WithLp.linearEquiv 2 ℝ (VanillaParamIdx setting.model → ℝ)).symm fun idx =>
      match idx with
      | ⟨i, Sum.inl (r, c)⟩ => if i ∈ layers then (ϑ i).W r c else 0
      | ⟨_, Sum.inr _⟩ => 0
  have hnorm_projW : ∀ ϑ : VanillaParams setting.model,
      ‖projW ϑ‖ = vanillaWeightSubFrobNorm setting.model layers ϑ := by
    intro ϑ
    rw [← Real.sqrt_sq (norm_nonneg _), euclidSpace_norm_sq_eq_sum, Fintype.sum_sigma]
    unfold vanillaWeightSubFrobNorm
    congr 1
    have hpt : ∀ i : Fin (setting.model.depth + 1),
        (∑ s : (Fin (setting.model.widths i.succ) × Fin (setting.model.widths i.castSucc)) ⊕
            Fin (setting.model.widths i.succ),
          (projW ϑ ⟨i, s⟩) ^ 2) =
        if i ∈ layers then
          ∑ r : Fin (setting.model.widths i.succ),
            ∑ c : Fin (setting.model.widths i.castSucc), (ϑ i).W r c ^ 2
        else 0 := by
      intro i
      rw [Fintype.sum_sum_type, Fintype.sum_prod_type]
      have hb0 : ∑ r : Fin (setting.model.widths i.succ), (projW ϑ ⟨i, Sum.inr r⟩) ^ 2 = 0 := by
        refine Finset.sum_eq_zero fun r _ => ?_
        change (0 : ℝ) ^ 2 = 0; norm_num
      rw [hb0, add_zero]
      by_cases hi : i ∈ layers
      · simp only [hi, ↓reduceIte]
        refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun c _ => ?_
        change (if i ∈ layers then (ϑ i).W r c else 0) ^ 2 = (ϑ i).W r c ^ 2
        simp [hi]
      · simp only [hi, ↓reduceIte]
        refine Finset.sum_eq_zero fun r _ => Finset.sum_eq_zero fun c _ => ?_
        change (if i ∈ layers then (ϑ i).W r c else 0) ^ 2 = 0
        simp [hi]
    simp_rw [hpt]
    rw [Finset.sum_ite_mem, Finset.univ_inter]
  have hθ_rt : euclidToVanillaParams (vanillaParamsToEuclid θ) = θ := by ext i; rfl
  let gW : VanillaParamSpace setting.model :=
    (WithLp.linearEquiv 2 ℝ (VanillaParamIdx setting.model → ℝ)).symm fun idx =>
      match idx with
      | ⟨i, Sum.inl (r, c)⟩ => if i ∈ layers then g_E ⟨i, Sum.inl (r, c)⟩ else 0
      | ⟨_, Sum.inr _⟩ => 0
  have hstep_proj :
      projW (vanillaCESGDStep setting B θ) = projW θ - setting.opt.η • gW := by
    ext ⟨i, s⟩
    cases s with
    | inl rc =>
      rcases rc with ⟨r, c⟩
      change (if i ∈ layers then (θ i).W r c - setting.opt.η * (vanillaMiniBatchCEGrad setting B θ i).W r c else 0) =
        (if i ∈ layers then (θ i).W r c else 0) -
          setting.opt.η * (if i ∈ layers then g_E ⟨i, Sum.inl (r, c)⟩ else 0)
      have hg_rc : g_E ⟨i, Sum.inl (r, c)⟩ = (vanillaMiniBatchCEGrad setting B θ i).W r c := by
        change (vanillaMiniBatchCEGrad setting B (euclidToVanillaParams (vanillaParamsToEuclid θ)) i).W r c = _
        rw [hθ_rt]
      rw [hg_rc]
      split_ifs <;> ring
    | inr r =>
      change (0 : ℝ) = 0 - setting.opt.η * 0
      ring
  have hgW_le : ‖gW‖ ≤ ‖g_E‖ := by
    rw [← Real.sqrt_sq (norm_nonneg gW), ← Real.sqrt_sq (norm_nonneg g_E)]
    refine Real.sqrt_le_sqrt ?_
    rw [euclidSpace_norm_sq_eq_sum, euclidSpace_norm_sq_eq_sum]
    refine Finset.sum_le_sum fun idx _ => ?_
    rcases idx with ⟨i, s⟩
    cases s with
    | inl rc =>
      rcases rc with ⟨r, c⟩
      change (if i ∈ layers then g_E ⟨i, Sum.inl (r, c)⟩ else 0) ^ 2 ≤ (g_E ⟨i, Sum.inl (r, c)⟩) ^ 2
      split_ifs
      · exact le_rfl
      · simpa using sq_nonneg (g_E ⟨i, Sum.inl (r, c)⟩)
    | inr r =>
      change (0 : ℝ) ^ 2 ≤ (g_E ⟨i, Sum.inr r⟩) ^ 2
      simpa using sq_nonneg (g_E ⟨i, Sum.inr r⟩)
  rw [← hnorm_projW, ← hnorm_projW, hstep_proj]
  calc ‖projW θ - setting.opt.η • gW‖
      ≤ ‖projW θ‖ + ‖setting.opt.η • gW‖ := norm_sub_le _ _
    _ = ‖projW θ‖ + setting.opt.η * ‖gW‖ := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]
    _ ≤ ‖projW θ‖ + setting.opt.η * vanillaBallGradBound setting θ_ref R_horizon R_x :=
        add_le_add le_rfl (mul_le_mul_of_nonneg_left (hgW_le.trans hg_bd) hη)

/-! ## Concrete First-Layer Unit Drift Observables (`w_unit`, `a_gain_loc`, `ξ_loc`) -/

/-- Concrete first-layer unit weight slice `w_unit`. -/
def vanillaWUnit (setting : VanillaSetting) {k_copy : ℕ}
    (copy0 : Fin k_copy → Fin (setting.model.widths 1))
    (j : Fin k_copy) (θ : VanillaParams setting.model) :
    EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
  vanillaFirstLayerUnitWeight setting (copy0 j) θ

/-- Concrete orthogonal-projection scalar coherent gain `a_gain_loc`. -/
def vanillaAGainLoc (setting : VanillaSetting) {k_copy : ℕ}
    (copy0 : Fin k_copy → Fin (setting.model.widths 1))
    (b_coh : EuclideanSpace ℝ (Fin (setting.model.widths 0)))
    (j : Fin k_copy) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) : ℝ :=
  inner ℝ (-vanillaFirstLayerUnitGrad setting (copy0 j) B θ) b_coh / ‖b_coh‖ ^ 2

/-- Concrete orthogonal-projection drift residual `ξ_loc`. -/
def vanillaXiLoc (setting : VanillaSetting) {k_copy : ℕ}
    (copy0 : Fin k_copy → Fin (setting.model.widths 1))
    (b_coh : EuclideanSpace ℝ (Fin (setting.model.widths 0)))
    (j : Fin k_copy) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) :
    EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
  -vanillaFirstLayerUnitGrad setting (copy0 j) B θ -
    vanillaAGainLoc setting copy0 b_coh j θ B • b_coh

theorem vanillaWUnit_step_eq (setting : VanillaSetting) {k_copy : ℕ}
    (copy0 : Fin k_copy → Fin (setting.model.widths 1))
    (b_coh : EuclideanSpace ℝ (Fin (setting.model.widths 0)))
    (j : Fin k_copy) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples) :
    vanillaWUnit setting copy0 j (vanillaCESGDStep setting B θ) =
      vanillaWUnit setting copy0 j θ +
        setting.opt.η •
          (vanillaAGainLoc setting copy0 b_coh j θ B • b_coh +
            vanillaXiLoc setting copy0 b_coh j θ B) := by
  unfold vanillaWUnit vanillaXiLoc
  rw [vanillaFirstLayerUnitWeight_step_eq]
  module

end
end
end Paper.Vanilla
