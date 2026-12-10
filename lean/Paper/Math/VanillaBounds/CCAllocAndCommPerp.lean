module

public import Paper.Math.VanillaBounds.SubsetMarginAndSlices
import Mathlib.Tactic

/-!
# Paper.Math.VanillaBounds.CCAllocAndCommPerp — Cancellation-Copy Allocation & Centered Commutator Slices

Provides `vanillaStageBlockOutSum`, `vanillaCCAlloc`, `vanillaCommPerp`, `vanillaUHol`,
`vanillaErrTaylor`, and the unconditional normal-complement energy bounds
`vanillaCommPerp_sq_sum_le_starProj` and `vanillaCommPerp_sq_sum_le_starProj_multi`.
-/

namespace Paper.Vanilla

open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Concrete Cancellation-Copy Allocation `vanillaCCAlloc` -/

/-- Sum of outgoing readout vectors across the `k_copy` copies of block `(s, r)` at hidden layer
`layout.ℓ s`. -/
def vanillaStageBlockOutSum (setting : VanillaSetting) {K p_blk k_copy : ℕ}
    (layout : StageCopyLayout setting.model K p_blk k_copy)
    (s : Fin K) (θ : VanillaParams setting.model) (r : Fin p_blk) :
    EuclideanSpace ℝ (Fin (setting.model.widths (layout.ℓ s).succ.succ)) :=
  ∑ j : Fin k_copy,
    vanillaLayerOutCol setting.model (layout.ℓ s).succ (layout.copyIdx s r j) θ

/-- Canonical orthogonal-projection CC allocation `a_of s θ r` onto the block sum `v_sum`
(with uniform fallback `1 / k_copy` when `v_sum = 0`), defined for all depths and activations. -/
def vanillaCCAlloc (setting : VanillaSetting) {K p_blk k_copy : ℕ}
    (layout : StageCopyLayout setting.model K p_blk k_copy)
    (s : Fin K) (θ : VanillaParams setting.model) (r : Fin p_blk) :
    Fin k_copy → ℝ :=
  let v_sum := vanillaStageBlockOutSum setting layout s θ r
  if ‖v_sum‖ = 0 then fun _ => (1 : ℝ) / (k_copy : ℝ)
  else fun j =>
    inner ℝ (vanillaLayerOutCol setting.model (layout.ℓ s).succ (layout.copyIdx s r j) θ) v_sum /
      ‖v_sum‖ ^ 2

/-- `vanillaCCAlloc` unconditionally sums to `1` (`IsCCAlloc`) for every `θ : VanillaParams`,
every depth `L ≥ 1`, and both `.relu` and `.tanh`. -/
theorem vanillaCCAlloc_sum_eq_one (setting : VanillaSetting) {K p_blk k_copy : ℕ}
    (hk : 1 ≤ k_copy) (layout : StageCopyLayout setting.model K p_blk k_copy)
    (s : Fin K) (θ : VanillaParams setting.model) (r : Fin p_blk) :
    ∑ j : Fin k_copy, vanillaCCAlloc setting layout s θ r j = 1 := by
  unfold vanillaCCAlloc
  split_ifs with h0
  · have hk_pos : (0 : ℝ) < (k_copy : ℝ) := Nat.cast_pos.mpr hk
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      mul_one_div, div_self hk_pos.ne']
  · rw [← Finset.sum_div, ← sum_inner]
    change inner ℝ (vanillaStageBlockOutSum setting layout s θ r)
        (vanillaStageBlockOutSum setting layout s θ r) /
      ‖vanillaStageBlockOutSum setting layout s θ r‖ ^ 2 = 1
    rw [real_inner_self_eq_norm_sq, div_self (pow_ne_zero 2 h0)]

/-- Scalar tension of `vanillaCCAlloc` is bounded above by the vector-valued readout tension. -/
theorem vanillaCCAlloc_tension_le (setting : VanillaSetting) {K p_blk k_copy : ℕ}
    (layout : StageCopyLayout setting.model K p_blk k_copy)
    (s : Fin K) (θ : VanillaParams setting.model) (r : Fin p_blk)
    (hne : vanillaStageBlockOutSum setting layout s θ r ≠ 0) :
    ∑ j : Fin k_copy, (vanillaCCAlloc setting layout s θ r j) ^ 2 ≤
      (∑ j : Fin k_copy,
        ‖vanillaLayerOutCol setting.model (layout.ℓ s).succ (layout.copyIdx s r j) θ‖ ^ 2) /
      ‖vanillaStageBlockOutSum setting layout s θ r‖ ^ 2 := by
  set v_sum := vanillaStageBlockOutSum setting layout s θ r
  have hnorm_ne : ‖v_sum‖ ≠ 0 := norm_ne_zero_iff.mpr hne
  have hnorm_pos : 0 < ‖v_sum‖ ^ 2 := sq_pos_of_ne_zero hnorm_ne
  have hcc : ∀ j : Fin k_copy,
      vanillaCCAlloc setting layout s θ r j =
        inner ℝ (vanillaLayerOutCol setting.model (layout.ℓ s).succ (layout.copyIdx s r j) θ)
          v_sum / ‖v_sum‖ ^ 2 := fun j => by
    unfold vanillaCCAlloc
    split_ifs with h0
    · exact absurd h0 hnorm_ne
    · rfl
  simp_rw [hcc, Finset.sum_div]
  refine Finset.sum_le_sum fun j _ => ?_
  have hcs := abs_real_inner_le_norm
    (vanillaLayerOutCol setting.model (layout.ℓ s).succ (layout.copyIdx s r j) θ) v_sum
  have hsq :
      (inner ℝ (vanillaLayerOutCol setting.model (layout.ℓ s).succ (layout.copyIdx s r j) θ) v_sum) ^ 2 ≤
        ‖vanillaLayerOutCol setting.model (layout.ℓ s).succ (layout.copyIdx s r j) θ‖ ^ 2 * ‖v_sum‖ ^ 2 := by
    simpa [sq_abs, mul_pow] using pow_le_pow_left₀ (abs_nonneg _) hcs 2
  rw [div_pow, div_le_div_iff₀ (sq_pos_of_ne_zero (pow_ne_zero 2 hnorm_ne)) hnorm_pos]
  calc (inner ℝ _ v_sum) ^ 2 * ‖v_sum‖ ^ 2
      ≤ (‖vanillaLayerOutCol setting.model (layout.ℓ s).succ (layout.copyIdx s r j) θ‖ ^ 2 *
          ‖v_sum‖ ^ 2) * ‖v_sum‖ ^ 2 :=
        mul_le_mul_of_nonneg_right hsq (sq_nonneg _)
    _ = ‖vanillaLayerOutCol setting.model (layout.ℓ s).succ (layout.copyIdx s r j) θ‖ ^ 2 *
          (‖v_sum‖ ^ 2) ^ 2 := by ring

/-! ## Concrete Centered Commutator Slice `vanillaCommPerp`, `vanillaUHol` & `vanillaErrTaylor` -/

/-- Concrete centered commutator row slice `comm_perp_of`: extracts layer-0 rows `copyIdx s r j`
of `sgdComm g₁ g₂ η θ_E` and subtracts their block mean. -/
def vanillaCommPerp (setting : VanillaSetting) {K p_blk k_copy : ℕ}
    (copyIdx : Fin K → Fin p_blk → Fin k_copy → Fin (setting.model.widths 1))
    (s : Fin K) (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (r : Fin p_blk) (j : Fin k_copy) :
    EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
  let g₁ := vanillaEuclidMiniBatchCEGrad setting B₁
  let g₂ := vanillaEuclidMiniBatchCEGrad setting B₂
  let comm := sgdComm g₁ g₂ setting.opt.η (vanillaParamsToEuclid θ)
  let raw : Fin k_copy → EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
    fun i => euclidLayerRowSlice setting.model 0 (copyIdx s r i) comm
  raw j - (1 / (k_copy : ℝ)) • ∑ i : Fin k_copy, raw i

/-- Normalized holonomy direction `u_hol` on the sphere of radius `√(E₀ s r)`. -/
def vanillaUHol (setting : VanillaSetting) {K p_blk : ℕ}
    (u_raw : Fin K → VanillaParams setting.model → Fin p_blk →
      EuclideanSpace ℝ (Fin (setting.model.widths 0)))
    (E₀ : Fin K → Fin p_blk → ℝ)
    (s : Fin K) (θ : VanillaParams setting.model) (r : Fin p_blk)
    (e_fallback : EuclideanSpace ℝ (Fin (setting.model.widths 0))) :
    EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
  let raw := u_raw s θ r
  if ‖raw‖ = 0 then Real.sqrt (E₀ s r) • e_fallback
  else (Real.sqrt (E₀ s r) / ‖raw‖) • raw

/-- Exact Taylor remainder `err_taylor = comm_perp - (c_gn - c_bar)`. -/
def vanillaErrTaylor (setting : VanillaSetting) {K p_blk k_copy : ℕ}
    (a_of : Fin K → VanillaParams setting.model → Fin p_blk → Fin k_copy → ℝ)
    (u_hol_of : Fin K → VanillaParams setting.model → Fin p_blk →
      EuclideanSpace ℝ (Fin (setting.model.widths 0)))
    (comm_perp_of : Fin K → VanillaParams setting.model →
      (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
      (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
      Fin p_blk → Fin k_copy → EuclideanSpace ℝ (Fin (setting.model.widths 0)))
    (s : Fin K) (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (r : Fin p_blk) (j : Fin k_copy) :
    EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
  let a := a_of s θ r
  let τ := ∑ i : Fin k_copy, (a i) ^ 2
  let u_hol := u_hol_of s θ r
  let c_gn : Fin k_copy → EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
    fun i => (setting.opt.η ^ 2 * τ * a i) • u_hol
  let c_bar : EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
    (1 / (k_copy : ℝ)) • ∑ i : Fin k_copy, c_gn i
  comm_perp_of s θ B₁ B₂ r j - (c_gn j - c_bar)

lemma vanillaUHol_norm_eq (setting : VanillaSetting) {K p_blk : ℕ}
    (u_raw : Fin K → VanillaParams setting.model → Fin p_blk →
      EuclideanSpace ℝ (Fin (setting.model.widths 0)))
    (E₀ : Fin K → Fin p_blk → ℝ)
    (s : Fin K) (θ : VanillaParams setting.model) (r : Fin p_blk)
    (e_fallback : EuclideanSpace ℝ (Fin (setting.model.widths 0)))
    (he : ‖e_fallback‖ = 1) (_hE0 : 0 ≤ E₀ s r) :
    ‖vanillaUHol setting u_raw E₀ s θ r e_fallback‖ = Real.sqrt (E₀ s r) := by
  unfold vanillaUHol
  dsimp only
  split_ifs with h0
  · rw [norm_smul, he, mul_one, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)]
  · rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (div_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)),
      div_mul_cancel₀ _ h0]

/-- Unconditional normal-complement energy bound for `vanillaCommPerp` across all depths `L ≥ 1`
and both `.relu` and `.tanh`, whenever `U s.castSucc` equates the copy rows `copyIdx s r j`. -/
theorem vanillaCommPerp_sq_sum_le_starProj
    (setting : VanillaSetting) {K p_blk k_copy : ℕ}
    (copyIdx : Fin K → Fin p_blk → Fin k_copy → Fin (setting.model.widths 1))
    (hinj : ∀ s r, Function.Injective (copyIdx s r))
    (U : Submodule ℝ (VanillaParamSpace setting.model))
    [U.HasOrthogonalProjection]
    (s : Fin K) (r : Fin p_blk)
    (hU_sym : ∀ v ∈ U, ∀ j₁ j₂ : Fin k_copy,
      euclidLayerRowSlice setting.model 0 (copyIdx s r j₁) v =
        euclidLayerRowSlice setting.model 0 (copyIdx s r j₂) v)
    (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples) :
    ∑ j : Fin k_copy, ‖vanillaCommPerp setting copyIdx s θ B₁ B₂ r j‖ ^ 2 ≤
      ‖sgdComm (vanillaEuclidMiniBatchCEGrad setting B₁)
          (vanillaEuclidMiniBatchCEGrad setting B₂)
          setting.opt.η (vanillaParamsToEuclid θ) -
        (U.starProjection (sgdComm (vanillaEuclidMiniBatchCEGrad setting B₁)
          (vanillaEuclidMiniBatchCEGrad setting B₂)
          setting.opt.η (vanillaParamsToEuclid θ)) : VanillaParamSpace setting.model)‖ ^ 2 := by
  by_cases hk0 : k_copy = 0
  · subst hk0
    simp
  · have hk_pos : (0 : ℝ) < (k_copy : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hk0)
    let comm := sgdComm (vanillaEuclidMiniBatchCEGrad setting B₁)
      (vanillaEuclidMiniBatchCEGrad setting B₂)
      setting.opt.η (vanillaParamsToEuclid θ)
    let p : VanillaParamSpace setting.model := (U.starProjection comm : VanillaParamSpace setting.model)
    let raw : Fin k_copy → EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
      fun i => euclidLayerRowSlice setting.model 0 (copyIdx s r i) comm
    let mean_raw : EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
      (1 / (k_copy : ℝ)) • ∑ i : Fin k_copy, raw i
    let j₀ : Fin k_copy := ⟨0, Nat.pos_of_ne_zero hk0⟩
    let p₀ : EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
      euclidLayerRowSlice setting.model 0 (copyIdx s r j₀) p
    have hp_const : ∀ j : Fin k_copy,
        euclidLayerRowSlice setting.model 0 (copyIdx s r j) p = p₀ := fun j =>
      hU_sym p (U.starProjection_apply_mem comm) j j₀
    -- Mean-minimizing variance identity: ∑ ‖raw j - mean_raw‖^2 ≤ ∑ ‖raw j - p₀‖^2.
    have hmean_sum : ∑ j : Fin k_copy, (raw j - mean_raw) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
      dsimp [mean_raw]
      rw [← Nat.cast_smul_eq_nsmul ℝ k_copy, smul_smul, mul_one_div, div_self hk_pos.ne',
        one_smul, sub_self]
    have horth_cross :
        ∑ j : Fin k_copy, inner ℝ (raw j - mean_raw) (mean_raw - p₀) = 0 := by
      rw [← sum_inner, hmean_sum, inner_zero_left]
    have hvar_le :
        ∑ j : Fin k_copy, ‖raw j - mean_raw‖ ^ 2 ≤ ∑ j : Fin k_copy, ‖raw j - p₀‖ ^ 2 := by
      have hsplit : ∀ j : Fin k_copy,
          ‖raw j - p₀‖ ^ 2 =
            ‖raw j - mean_raw‖ ^ 2 + 2 * inner ℝ (raw j - mean_raw) (mean_raw - p₀) +
              ‖mean_raw - p₀‖ ^ 2 := fun j => by
        have hid : raw j - p₀ = (raw j - mean_raw) + (mean_raw - p₀) := by module
        rw [hid, ← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, inner_add_right,
          real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, real_inner_comm (mean_raw - p₀)]
        ring
      simp_rw [hsplit, Finset.sum_add_distrib, ← Finset.mul_sum, horth_cross, mul_zero, add_zero]
      have hnn : 0 ≤ ∑ _j : Fin k_copy, ‖mean_raw - p₀‖ ^ 2 :=
        Finset.sum_nonneg fun _ _ => sq_nonneg _
      linarith
    -- Now bound ∑ j, ‖raw j - p₀‖^2 ≤ ‖comm - p‖^2 using disjointness of (copyIdx s r j, c).
    have hdiff_eq : ∀ j : Fin k_copy,
        ‖raw j - p₀‖ ^ 2 =
          ∑ c : Fin (setting.model.widths 0), (comm ⟨0, Sum.inl (copyIdx s r j, c)⟩ -
            p ⟨0, Sum.inl (copyIdx s r j, c)⟩) ^ 2 := fun j => by
      rw [← hp_const j, euclidSpace_norm_sq_eq_sum]
      refine Finset.sum_congr rfl fun c _ => rfl
    let emb : Fin k_copy × Fin (setting.model.widths 0) ↪ VanillaParamIdx setting.model :=
      ⟨fun jc => ⟨0, Sum.inl (copyIdx s r jc.1, jc.2)⟩, by
        intro a b hab
        have h1 := Sigma.mk.inj hab
        have h2 := Sum.inl.inj (eq_of_heq h1.2)
        have h3 := Prod.mk.inj h2
        exact Prod.ext (hinj s r h3.1) h3.2⟩
    have hcoord_le :
        ∑ j : Fin k_copy, ‖raw j - p₀‖ ^ 2 ≤ ‖comm - p‖ ^ 2 := by
      simp_rw [hdiff_eq]
      rw [← Fintype.sum_prod_type', euclidSpace_norm_sq_eq_sum]
      have hmap :
          (∑ jc : Fin k_copy × Fin (setting.model.widths 0),
              (comm ⟨0, Sum.inl (copyIdx s r jc.1, jc.2)⟩ -
                p ⟨0, Sum.inl (copyIdx s r jc.1, jc.2)⟩) ^ 2) =
            ∑ idx ∈ Finset.univ.map emb, ((comm - p) idx) ^ 2 := by
        rw [Finset.sum_map]
        refine Finset.sum_congr rfl fun jc _ => ?_
        rfl
      rw [hmap]
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
        (fun _ _ _ => sq_nonneg _)
    exact hvar_le.trans hcoord_le

theorem vanillaCommPerp_sq_sum_le_starProj_multi
    (setting : VanillaSetting) {K p_blk k_copy : ℕ}
    (copyIdx : Fin K → Fin p_blk → Fin k_copy → Fin (setting.model.widths 1))
    (hinj : ∀ s, Function.Injective (fun p : Fin p_blk × Fin k_copy => copyIdx s p.1 p.2))
    (U : Submodule ℝ (VanillaParamSpace setting.model))
    [U.HasOrthogonalProjection]
    (s : Fin K)
    (hU_sym : ∀ v ∈ U, ∀ (r : Fin p_blk) (j₁ j₂ : Fin k_copy),
      euclidLayerRowSlice setting.model 0 (copyIdx s r j₁) v =
        euclidLayerRowSlice setting.model 0 (copyIdx s r j₂) v)
    (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples) :
    ∑ r : Fin p_blk, ∑ j : Fin k_copy, ‖vanillaCommPerp setting copyIdx s θ B₁ B₂ r j‖ ^ 2 ≤
      ‖sgdComm (vanillaEuclidMiniBatchCEGrad setting B₁)
          (vanillaEuclidMiniBatchCEGrad setting B₂)
          setting.opt.η (vanillaParamsToEuclid θ) -
        (U.starProjection (sgdComm (vanillaEuclidMiniBatchCEGrad setting B₁)
          (vanillaEuclidMiniBatchCEGrad setting B₂)
          setting.opt.η (vanillaParamsToEuclid θ)) : VanillaParamSpace setting.model)‖ ^ 2 := by
  by_cases hk0 : k_copy = 0
  · subst hk0
    simp
  · have hk_pos : (0 : ℝ) < (k_copy : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hk0)
    let comm := sgdComm (vanillaEuclidMiniBatchCEGrad setting B₁)
      (vanillaEuclidMiniBatchCEGrad setting B₂)
      setting.opt.η (vanillaParamsToEuclid θ)
    let p : VanillaParamSpace setting.model := (U.starProjection comm : VanillaParamSpace setting.model)
    let raw : Fin p_blk → Fin k_copy → EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
      fun r i => euclidLayerRowSlice setting.model 0 (copyIdx s r i) comm
    let mean_raw : Fin p_blk → EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
      fun r => (1 / (k_copy : ℝ)) • ∑ i : Fin k_copy, raw r i
    let j₀ : Fin k_copy := ⟨0, Nat.pos_of_ne_zero hk0⟩
    let p₀ : Fin p_blk → EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
      fun r => euclidLayerRowSlice setting.model 0 (copyIdx s r j₀) p
    have hp_const : ∀ (r : Fin p_blk) (j : Fin k_copy),
        euclidLayerRowSlice setting.model 0 (copyIdx s r j) p = p₀ r := fun r j =>
      hU_sym p (U.starProjection_apply_mem comm) r j j₀
    have hvar_le : ∀ r : Fin p_blk,
        ∑ j : Fin k_copy, ‖raw r j - mean_raw r‖ ^ 2 ≤
          ∑ j : Fin k_copy, ‖raw r j - p₀ r‖ ^ 2 := by
      intro r
      have hmean_sum : ∑ j : Fin k_copy, (raw r j - mean_raw r) = 0 := by
        rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin]
        dsimp [mean_raw]
        rw [← Nat.cast_smul_eq_nsmul ℝ k_copy, smul_smul, mul_one_div, div_self hk_pos.ne',
          one_smul, sub_self]
      have horth_cross :
          ∑ j : Fin k_copy, inner ℝ (raw r j - mean_raw r) (mean_raw r - p₀ r) = 0 := by
        rw [← sum_inner, hmean_sum, inner_zero_left]
      have hsplit : ∀ j : Fin k_copy,
          ‖raw r j - p₀ r‖ ^ 2 =
            ‖raw r j - mean_raw r‖ ^ 2 + 2 * inner ℝ (raw r j - mean_raw r) (mean_raw r - p₀ r) +
              ‖mean_raw r - p₀ r‖ ^ 2 := fun j => by
        have hid : raw r j - p₀ r = (raw r j - mean_raw r) + (mean_raw r - p₀ r) := by module
        rw [hid, ← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, inner_add_right,
          real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, real_inner_comm (mean_raw r - p₀ r)]
        ring
      simp_rw [hsplit, Finset.sum_add_distrib, ← Finset.mul_sum, horth_cross, mul_zero, add_zero]
      have hnn : 0 ≤ ∑ _j : Fin k_copy, ‖mean_raw r - p₀ r‖ ^ 2 :=
        Finset.sum_nonneg fun _ _ => sq_nonneg _
      linarith
    have hdiff_eq : ∀ (r : Fin p_blk) (j : Fin k_copy),
        ‖raw r j - p₀ r‖ ^ 2 =
          ∑ c : Fin (setting.model.widths 0), (comm ⟨0, Sum.inl (copyIdx s r j, c)⟩ -
            p ⟨0, Sum.inl (copyIdx s r j, c)⟩) ^ 2 := fun r j => by
      rw [← hp_const r j, euclidSpace_norm_sq_eq_sum]
      refine Finset.sum_congr rfl fun c _ => rfl
    let emb : (Fin p_blk × Fin k_copy) × Fin (setting.model.widths 0) ↪
        VanillaParamIdx setting.model :=
      ⟨fun rjc => ⟨0, Sum.inl (copyIdx s rjc.1.1 rjc.1.2, rjc.2)⟩, by
        intro a b hab
        have h1 := Sigma.mk.inj hab
        have h2 := Sum.inl.inj (eq_of_heq h1.2)
        have h3 := Prod.mk.inj h2
        exact Prod.ext (hinj s h3.1) h3.2⟩
    have hcoord_le :
        ∑ r : Fin p_blk, ∑ j : Fin k_copy, ‖raw r j - p₀ r‖ ^ 2 ≤ ‖comm - p‖ ^ 2 := by
      simp_rw [hdiff_eq]
      rw [← Fintype.sum_prod_type', ← Fintype.sum_prod_type', euclidSpace_norm_sq_eq_sum]
      have hmap :
          (∑ rjc : (Fin p_blk × Fin k_copy) × Fin (setting.model.widths 0),
              (comm ⟨0, Sum.inl (copyIdx s rjc.1.1 rjc.1.2, rjc.2)⟩ -
                p ⟨0, Sum.inl (copyIdx s rjc.1.1 rjc.1.2, rjc.2)⟩) ^ 2) =
            ∑ idx ∈ Finset.univ.map emb, ((comm - p) idx) ^ 2 := by
        rw [Finset.sum_map]
        refine Finset.sum_congr rfl fun rjc _ => ?_
        rfl
      rw [hmap]
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
        (fun _ _ _ => sq_nonneg _)
    exact (Finset.sum_le_sum fun r _ => hvar_le r).trans hcoord_le
end
end
end Paper.Vanilla
