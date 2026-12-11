module

public import Paper.Witnesses.Common.Algebra.EuclideanNorms
public import Paper.Witnesses.Common.TwoLayer.BackpropIdentities
public import Paper.Chapters.Ch5_CoherentFitting
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.Smoothness.LogitDerivatives — Generic 2-Layer Smoothness & Projection Template

Reusable linear `featProj` constructors, generic 2-layer (`cfg.depth = 1`) single-sample
linear-combination-of-logits `HasFDerivAt` (valid both unconditionally for `.tanh` and on the
active region `∀ j, 0 < z_j` for `.relu`), and logit-difference `HasFDerivAt` corollaries shared
across all 4 constructive witnesses.
-/

namespace Paper.CoherentFitting

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Linear Feature-Projection Constructors -/

/-- Static linear readout-bias difference projection `v ↦ (v₁.b_{c₀} - v₁.b_{c₁}) e₀`. -/
def witness_featProj_readoutBiasDiff (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1)
    (c₀ c₁ : Fin (cfg.widths ⟨2, by omega⟩)) :
    VanillaParamSpace cfg →ₗ[ℝ] EuclideanSpace ℝ (Fin 1) where
  toFun v := EuclideanSpace.single (0 : Fin 1)
    (v ⟨⟨1, by omega⟩, Sum.inr c₀⟩ - v ⟨⟨1, by omega⟩, Sum.inr c₁⟩)
  map_add' x y := by ext r; rcases Fin.eq_zero r with rfl; simp only [PiLp.add_apply, witness_single_apply_ofLp]; ring
  map_smul' c x := by ext r; rcases Fin.eq_zero r with rfl; simp only [PiLp.smul_apply, smul_eq_mul, RingHom.id_apply, witness_single_apply_ofLp]; ring

@[simp] lemma witness_featProj_readoutBiasDiff_apply (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (c₀ c₁ : Fin (cfg.widths ⟨2, by omega⟩)) (v : VanillaParamSpace cfg) :
    witness_featProj_readoutBiasDiff cfg hdepth c₀ c₁ v =
      EuclideanSpace.single (0 : Fin 1) (v ⟨⟨1, by omega⟩, Sum.inr c₀⟩ - v ⟨⟨1, by omega⟩, Sum.inr c₁⟩) := rfl

/-- Static 1D linear inner-product projection `v ↦ (α * ⟪u, v⟫) e₀`. -/
def witness_featProj_inner (cfg : VanillaModelConfig) (α : ℝ) (u : VanillaParamSpace cfg) :
    VanillaParamSpace cfg →ₗ[ℝ] EuclideanSpace ℝ (Fin 1) where
  toFun v := EuclideanSpace.single (0 : Fin 1) (α * inner ℝ u v)
  map_add' x y := by ext r; rcases Fin.eq_zero r with rfl; simp only [PiLp.add_apply, witness_single_apply_ofLp, inner_add_right]; ring
  map_smul' c x := by ext r; rcases Fin.eq_zero r with rfl; simp only [PiLp.smul_apply, smul_eq_mul, RingHom.id_apply, witness_single_apply_ofLp, real_inner_smul_right]; ring

@[simp] lemma witness_featProj_inner_apply (cfg : VanillaModelConfig) (α : ℝ) (u v : VanillaParamSpace cfg) :
    witness_featProj_inner cfg α u v = EuclideanSpace.single (0 : Fin 1) (α * inner ℝ u v) := rfl

/-! ## Section 2: Generic 2-Layer Linear-Logit Gradient & `HasFDerivAt` -/

lemma vanillaEuclid_hasFDerivAt_coord (cfg : VanillaModelConfig)
    (idx : VanillaParamIdx cfg) (v : VanillaParamSpace cfg) :
    HasFDerivAt (fun w : VanillaParamSpace cfg => w idx) (innerSL ℝ (EuclideanSpace.single idx (1 : ℝ))) v := by
  have hfun : (fun w : VanillaParamSpace cfg => w idx) = fun w => innerSL ℝ (EuclideanSpace.single idx (1 : ℝ)) w := by
    funext w; change w idx = inner ℝ (EuclideanSpace.single idx (1 : ℝ)) w; rw [real_inner_comm, witness_inner_single_right]
  rw [hfun]; exact (innerSL ℝ (EuclideanSpace.single idx (1 : ℝ))).hasFDerivAt

lemma twoLayer_finset_sum_hasFDerivAt {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {ι : Type*} (s : Finset ι) (f : ι → E → ℝ) (g : ι → E) (v : E)
    (hf : ∀ i ∈ s, HasFDerivAt (f i) (innerSL ℝ (g i)) v) :
    HasFDerivAt (fun w => ∑ i ∈ s, f i w) (innerSL ℝ (∑ i ∈ s, g i)) v := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    refine (hasFDerivAt_const (0 : ℝ) v).congr_fderiv ?_
    ext h; simp only [innerSL_apply_apply, inner_zero_left]; rfl
  | @insert a s ha ih =>
    simp only [Finset.sum_insert ha]
    refine ((hf a (Finset.mem_insert_self a s)).add (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))).congr_fderiv ?_
    ext h; simp only [_root_.add_apply, innerSL_apply_apply, inner_add_left]

lemma twoLayer_avg_hasFDerivAt {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {ι : Type*} [Fintype ι] (n : ℝ) (f : ι → E → ℝ) (g : ι → E) (v : E)
    (hf : ∀ u : ι, HasFDerivAt (f u) (innerSL ℝ (g u)) v) :
    HasFDerivAt (fun w => (1 / n) • ∑ u : ι, f u w) (innerSL ℝ ((1 / n) • ∑ u : ι, g u)) v := by
  have hsum := twoLayer_finset_sum_hasFDerivAt Finset.univ f g v fun u _ => hf u
  refine (hsum.const_smul (1 / n)).congr_fderiv ?_
  ext h; simp only [_root_.smul_apply, smul_eq_mul, innerSL_apply_apply, real_inner_smul_left]

lemma twoLayer_castSucc_eq_succ {cfg : VanillaModelConfig} (hdepth : cfg.depth = 1) :
    (Fin.last cfg.depth).castSucc = (0 : Fin (cfg.depth + 1)).succ := Fin.ext (by simp [hdepth])

/-- Transport a `Fin (cfg.widths t₁)` index across a layer-index equality `t₁ = t₂`. -/
abbrev twoLayerWidthCast {cfg : VanillaModelConfig} {t₁ t₂ : Fin (cfg.depth + 2)}
    (ht : t₁ = t₂) (a : Fin (cfg.widths t₁)) : Fin (cfg.widths t₂) :=
  ⟨a.val, Nat.lt_of_lt_of_eq a.isLt (congrArg cfg.widths ht)⟩

/-- Exact Euclidean gradient of `w ↦ ∑ c, α c * vanillaLogits cfg (euclidToVanillaParams w) x c`
at `v : VanillaParamSpace cfg` for any 2-layer (`cfg.depth = 1`) model. -/
def twoLayerLinearLogitGrad (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1)
    (x : Fin (cfg.widths 0) → ℝ) (α : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (v : VanillaParamSpace cfg) : VanillaParamSpace cfg :=
  let θ := euclidToVanillaParams v
  let z0 : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ) → ℝ := fun j => ((θ 0).W j ⬝ᵥ x) + (θ 0).b j
  WithLp.toLp 2 fun ⟨i, s⟩ =>
    if hi0 : i.val = 0 then
      match s with
      | Sum.inl (j, k) =>
          let j0 := twoLayerWidthCast (Fin.ext (by simp [hi0]) : i.succ = (0 : Fin (cfg.depth + 1)).succ) j
          let j1 := twoLayerWidthCast (Fin.ext (by simp [hi0, hdepth]) : i.succ = (Fin.last cfg.depth).castSucc) j
          let k0 := twoLayerWidthCast (Fin.ext hi0 : i.castSucc = 0) k
          (∑ c, α c * (θ (Fin.last cfg.depth)).W c j1) * cfg.activation.deriv (z0 j0) * x k0
      | Sum.inr j =>
          let j0 := twoLayerWidthCast (Fin.ext (by simp [hi0]) : i.succ = (0 : Fin (cfg.depth + 1)).succ) j
          let j1 := twoLayerWidthCast (Fin.ext (by simp [hi0, hdepth]) : i.succ = (Fin.last cfg.depth).castSucc) j
          (∑ c, α c * (θ (Fin.last cfg.depth)).W c j1) * cfg.activation.deriv (z0 j0)
    else
      match s with
      | Sum.inl (c, j) =>
          have hi1 : i.val = 1 := by omega
          let c1 := twoLayerWidthCast (Fin.ext (by simp [hi1, hdepth]) : i.succ = Fin.last (cfg.depth + 1)) c
          let j0 := twoLayerWidthCast (Fin.ext (by simp [hi1]) : i.castSucc = (0 : Fin (cfg.depth + 1)).succ) j
          α c1 * cfg.activation.eval (z0 j0)
      | Sum.inr c =>
          have hi1 : i.val = 1 := by omega
          α (twoLayerWidthCast (Fin.ext (by simp [hi1, hdepth]) : i.succ = Fin.last (cfg.depth + 1)) c)

@[simp] lemma twoLayerLinearLogitGrad_apply_0W (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (x : Fin (cfg.widths 0) → ℝ)
    (α : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ) (v : VanillaParamSpace cfg)
    (j : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ))
    (k : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).castSucc)) :
    twoLayerLinearLogitGrad cfg hdepth x α v ⟨0, Sum.inl (j, k)⟩ =
      (∑ c, α c * (euclidToVanillaParams v (Fin.last cfg.depth)).W c
        (twoLayerWidthCast (twoLayer_castSucc_eq_succ hdepth).symm j)) *
        cfg.activation.deriv (((euclidToVanillaParams v 0).W j ⬝ᵥ x) + (euclidToVanillaParams v 0).b j) *
        x (twoLayerWidthCast (Fin.ext (by simp) : (0 : Fin (cfg.depth + 1)).castSucc = 0) k) := by
  dsimp [twoLayerLinearLogitGrad]; rfl

@[simp] lemma twoLayerLinearLogitGrad_apply_0b (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (x : Fin (cfg.widths 0) → ℝ)
    (α : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ) (v : VanillaParamSpace cfg)
    (j : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ)) :
    twoLayerLinearLogitGrad cfg hdepth x α v ⟨0, Sum.inr j⟩ =
      (∑ c, α c * (euclidToVanillaParams v (Fin.last cfg.depth)).W c
        (twoLayerWidthCast (twoLayer_castSucc_eq_succ hdepth).symm j)) *
        cfg.activation.deriv (((euclidToVanillaParams v 0).W j ⬝ᵥ x) + (euclidToVanillaParams v 0).b j) := by
  dsimp [twoLayerLinearLogitGrad]

@[simp] lemma twoLayerLinearLogitGrad_apply_1W (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (x : Fin (cfg.widths 0) → ℝ)
    (α : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ) (v : VanillaParamSpace cfg)
    (c : Fin (cfg.widths (Fin.last cfg.depth).succ))
    (j : Fin (cfg.widths (Fin.last cfg.depth).castSucc)) :
    twoLayerLinearLogitGrad cfg hdepth x α v ⟨Fin.last cfg.depth, Sum.inl (c, j)⟩ =
      α (twoLayerWidthCast (Fin.ext (by simp) : (Fin.last cfg.depth).succ = Fin.last (cfg.depth + 1)) c) *
        cfg.activation.eval
          (((euclidToVanillaParams v 0).W (twoLayerWidthCast (twoLayer_castSucc_eq_succ hdepth) j) ⬝ᵥ x) +
            (euclidToVanillaParams v 0).b (twoLayerWidthCast (twoLayer_castSucc_eq_succ hdepth) j)) := by
  dsimp [twoLayerLinearLogitGrad]; split_ifs with h0
  · exfalso; simp [hdepth] at h0
  · rfl

@[simp] lemma twoLayerLinearLogitGrad_apply_1b (cfg : VanillaModelConfig)
    (hdepth : cfg.depth = 1) (x : Fin (cfg.widths 0) → ℝ)
    (α : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ) (v : VanillaParamSpace cfg)
    (c : Fin (cfg.widths (Fin.last cfg.depth).succ)) :
    twoLayerLinearLogitGrad cfg hdepth x α v ⟨Fin.last cfg.depth, Sum.inr c⟩ =
      α (twoLayerWidthCast (Fin.ext (by simp) : (Fin.last cfg.depth).succ = Fin.last (cfg.depth + 1)) c) := by
  dsimp [twoLayerLinearLogitGrad]; split_ifs with h0
  · exfalso; simp [hdepth] at h0
  · rfl

private lemma twoLayer_logit_eq (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1)
    (θ : VanillaParams cfg) (x : Fin (cfg.widths 0) → ℝ)
    (c : Fin (cfg.widths (Fin.last (cfg.depth + 1)))) :
    vanillaLogits cfg θ x c =
      (∑ j : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ),
        (θ (Fin.last cfg.depth)).W c (twoLayerWidthCast (twoLayer_castSucc_eq_succ hdepth).symm j) *
          cfg.activation.eval (((θ 0).W j ⬝ᵥ x) + (θ 0).b j)) + (θ (Fin.last cfg.depth)).b c := by
  have hcast := twoLayer_castSucc_eq_succ hdepth
  have hact_eq : ∀ {t₁ t₂ : Fin (cfg.depth + 2)} (ht : t₁ = t₂)
      (a₁ : Fin (cfg.widths t₁)) (a₂ : Fin (cfg.widths t₂)),
      a₁.val = a₂.val → vanillaActivations cfg θ x t₁ a₁ = vanillaActivations cfg θ x t₂ a₂ := by
    intro t₁ t₂ ht a₁ a₂ ha; subst ht; congr 1; exact Fin.ext ha
  rw [twoLayer_activations_2 cfg θ x c]; congr 1; dsimp [dotProduct]
  rw [← Equiv.sum_comp (finCongr (congrArg cfg.widths hcast.symm))]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [hact_eq hcast _ j rfl, twoLayer_activations_1 cfg (by omega) θ x j]; rfl

private lemma idx_eq_inl_iff {cfg : VanillaModelConfig} {i : Fin (cfg.depth + 1)}
    {a₀ a : Fin (cfg.widths i.succ)} {b₀ b : Fin (cfg.widths i.castSucc)} :
    (⟨i, Sum.inl (a₀, b₀)⟩ : VanillaParamIdx cfg) = ⟨i, Sum.inl (a, b)⟩ ↔ a₀ = a ∧ b₀ = b :=
  ⟨fun h => by have h2 := eq_of_heq (Sigma.mk.inj_iff.mp h).2; simp only [Sum.inl.injEq, Prod.mk.injEq] at h2; exact h2,
   fun ⟨ha, hb⟩ => by subst ha; subst hb; rfl⟩

private lemma idx_eq_inr_iff {cfg : VanillaModelConfig} {i : Fin (cfg.depth + 1)}
    {a₀ a : Fin (cfg.widths i.succ)} :
    (⟨i, Sum.inr a₀⟩ : VanillaParamIdx cfg) = ⟨i, Sum.inr a⟩ ↔ a₀ = a :=
  ⟨fun h => by have h2 := eq_of_heq (Sigma.mk.inj_iff.mp h).2; simp only [Sum.inr.injEq] at h2; exact h2,
   fun ha => by subst ha; rfl⟩

private lemma idx_ne_layer {cfg : VanillaModelConfig} {i₀ i₁ : Fin (cfg.depth + 1)}
    (hne : i₀.val ≠ i₁.val) {s₀ s₁} : (⟨i₀, s₀⟩ : VanillaParamIdx cfg) ≠ ⟨i₁, s₁⟩ :=
  fun h => hne (congrArg (fun q : VanillaParamIdx cfg => q.1.val) h)

private lemma idx_inl_ne_inr {cfg : VanillaModelConfig} {i : Fin (cfg.depth + 1)} {a b} :
    (⟨i, Sum.inl a⟩ : VanillaParamIdx cfg) ≠ ⟨i, Sum.inr b⟩ :=
  fun h => by cases eq_of_heq (Sigma.mk.inj_iff.mp h).2

private lemma idx_inr_ne_inl {cfg : VanillaModelConfig} {i : Fin (cfg.depth + 1)} {a b} :
    (⟨i, Sum.inr a⟩ : VanillaParamIdx cfg) ≠ ⟨i, Sum.inl b⟩ :=
  fun h => by cases eq_of_heq (Sigma.mk.inj_iff.mp h).2

/-- Exact `HasFDerivAt` for any 2-layer (`cfg.depth = 1`) single-sample linear combination of logits,
valid unconditionally for `.tanh` and on the positive-preactivation region `∀ j, 0 < z_j` for `.relu`. -/
lemma twoLayer_linearLogit_hasFDerivAt
    (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1)
    (x : Fin (cfg.widths 0) → ℝ)
    (α : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ)
    (v : VanillaParamSpace cfg)
    (hact : cfg.activation = .tanh ∨
      (cfg.activation = .relu ∧
        ∀ j : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ),
          0 < ((euclidToVanillaParams v 0).W j ⬝ᵥ x) + (euclidToVanillaParams v 0).b j)) :
    HasFDerivAt
      (fun w => ∑ c, α c * vanillaLogits cfg (euclidToVanillaParams w) x c)
      (innerSL ℝ (twoLayerLinearLogitGrad cfg hdepth x α v)) v := by
  have hcast := twoLayer_castSucc_eq_succ hdepth
  have h0cast : (0 : Fin (cfg.depth + 1)).castSucc = 0 := Fin.ext (by simp)
  have hlast_succ : (Fin.last cfg.depth).succ = Fin.last (cfg.depth + 1) := Fin.ext (by simp)
  have hlast_ne0 : (Fin.last cfg.depth).val ≠ (0 : Fin (cfg.depth + 1)).val := by simp [hdepth]
  let j_last := twoLayerWidthCast hcast.symm
  let x' : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).castSucc) → ℝ := fun k => x (twoLayerWidthCast h0cast k)
  let z0 : VanillaParamSpace cfg → Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ) → ℝ :=
    fun w j => ((euclidToVanillaParams w 0).W j ⬝ᵥ x) + (euclidToVanillaParams w 0).b j
  let g_z0 : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ) → VanillaParamSpace cfg :=
    fun j => (∑ k, x' k • EuclideanSpace.single ⟨0, Sum.inl (j, k)⟩ (1 : ℝ)) +
      EuclideanSpace.single ⟨0, Sum.inr j⟩ (1 : ℝ)
  have hh1 : ∀ j, HasFDerivAt (fun w => cfg.activation.eval (z0 w j))
      (innerSL ℝ (cfg.activation.deriv (z0 v j) • g_z0 j)) v := fun j => by
    have hz_dot : HasFDerivAt (fun w : VanillaParamSpace cfg => ∑ k, w ⟨0, Sum.inl (j, k)⟩ * x' k)
        (innerSL ℝ (∑ k, x' k • EuclideanSpace.single ⟨0, Sum.inl (j, k)⟩ (1 : ℝ))) v := by
      refine twoLayer_finset_sum_hasFDerivAt Finset.univ _ _ v fun k _ => ?_
      refine ((vanillaEuclid_hasFDerivAt_coord cfg ⟨0, Sum.inl (j, k)⟩ v).mul_const (x' k)).congr_fderiv ?_
      ext h; simp only [_root_.smul_apply, smul_eq_mul, innerSL_apply_apply, real_inner_smul_left]
    have hz0 : HasFDerivAt (fun w => z0 w j) (innerSL ℝ (g_z0 j)) v := by
      have hfun : (fun w => z0 w j) = fun w => (∑ k, w ⟨0, Sum.inl (j, k)⟩ * x' k) + w ⟨0, Sum.inr j⟩ :=
        funext fun w => by dsimp [z0, dotProduct, euclidToVanillaParams, x']; congr 1
      rw [hfun]
      refine (hz_dot.add (vanillaEuclid_hasFDerivAt_coord cfg ⟨0, Sum.inr j⟩ v)).congr_fderiv ?_
      ext h; simp only [_root_.add_apply, innerSL_apply_apply, inner_add_left, g_z0]
    have ht : HasDerivAt cfg.activation.eval (cfg.activation.deriv (z0 v j)) (z0 v j) := by
      rcases hact with htanh | ⟨hrelu, hz_pos⟩
      · rw [htanh]; exact vanillaActivation_deriv_spec.1 (z0 v j)
      · rw [hrelu]; exact vanillaActivation_deriv_spec.2 (z0 v j) (ne_of_gt (hz_pos j))
    refine (ht.comp_hasFDerivAt v hz0).congr_fderiv ?_
    ext h; simp only [_root_.smul_apply, smul_eq_mul, innerSL_apply_apply, real_inner_smul_left]
  let g_cj : Fin (cfg.widths (Fin.last (cfg.depth + 1))) →
      Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ) → VanillaParamSpace cfg := fun c j =>
    v ⟨Fin.last cfg.depth, Sum.inl (twoLayerWidthCast hlast_succ.symm c, j_last j)⟩ •
        (cfg.activation.deriv (z0 v j) • g_z0 j) +
      cfg.activation.eval (z0 v j) •
        EuclideanSpace.single ⟨Fin.last cfg.depth, Sum.inl (twoLayerWidthCast hlast_succ.symm c, j_last j)⟩ (1 : ℝ)
  let g_logit : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → VanillaParamSpace cfg := fun c =>
    (∑ j, g_cj c j) + EuclideanSpace.single ⟨Fin.last cfg.depth, Sum.inr (twoLayerWidthCast hlast_succ.symm c)⟩ (1 : ℝ)
  have hlogit : ∀ c, HasFDerivAt (fun w => vanillaLogits cfg (euclidToVanillaParams w) x c)
      (innerSL ℝ (g_logit c)) v := fun c => by
    let c' := twoLayerWidthCast hlast_succ.symm c
    have hfun : (fun w : VanillaParamSpace cfg => vanillaLogits cfg (euclidToVanillaParams w) x c) =
        fun w => (∑ j, w ⟨Fin.last cfg.depth, Sum.inl (c', j_last j)⟩ * cfg.activation.eval (z0 w j)) +
          w ⟨Fin.last cfg.depth, Sum.inr c'⟩ := funext fun w =>
      twoLayer_logit_eq cfg hdepth (euclidToVanillaParams w) x c
    rw [hfun]
    have hsum_j : HasFDerivAt
        (fun w : VanillaParamSpace cfg => ∑ j, w ⟨Fin.last cfg.depth, Sum.inl (c', j_last j)⟩ * cfg.activation.eval (z0 w j))
        (innerSL ℝ (∑ j, g_cj c j)) v := by
      refine twoLayer_finset_sum_hasFDerivAt Finset.univ _ _ v fun j _ => ?_
      refine ((vanillaEuclid_hasFDerivAt_coord cfg ⟨Fin.last cfg.depth, Sum.inl (c', j_last j)⟩ v).mul (hh1 j)).congr_fderiv ?_
      ext h; simp only [_root_.add_apply, _root_.smul_apply, smul_eq_mul, innerSL_apply_apply,
        inner_add_left, real_inner_smul_left, g_cj, c']
    refine (hsum_j.add (vanillaEuclid_hasFDerivAt_coord cfg ⟨Fin.last cfg.depth, Sum.inr c'⟩ v)).congr_fderiv ?_
    ext h; simp only [_root_.add_apply, innerSL_apply_apply, inner_add_left, g_logit, c']
  let G_sum : VanillaParamSpace cfg := ∑ c, α c • g_logit c
  have hall : HasFDerivAt (fun w => ∑ c, α c * vanillaLogits cfg (euclidToVanillaParams w) x c)
      (innerSL ℝ G_sum) v := by
    refine twoLayer_finset_sum_hasFDerivAt Finset.univ _ _ v fun c _ => ?_
    refine ((hlogit c).const_mul (α c)).congr_fderiv ?_
    ext h; simp only [_root_.smul_apply, smul_eq_mul, innerSL_apply_apply, real_inner_smul_left]
  have hg_z0_at : ∀ j,
      (∀ (j₀ : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ))
        (k₀ : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).castSucc)),
        g_z0 j ⟨0, Sum.inl (j₀, k₀)⟩ = if j = j₀ then x' k₀ else 0) ∧
      (∀ (j₀ : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ)),
        g_z0 j ⟨0, Sum.inr j₀⟩ = if j = j₀ then (1 : ℝ) else 0) ∧
      (∀ s', g_z0 j ⟨Fin.last cfg.depth, s'⟩ = 0) := fun j => by
    refine ⟨fun j₀ k₀ => ?_, fun j₀ => ?_, fun s' => ?_⟩
    · dsimp only [g_z0]; rw [PiLp.add_apply, euclid_sum_apply, witness_single_coord_apply, ite_eq_right idx_inl_ne_inr, add_zero]
      by_cases hj : j = j₀
      · subst hj; rw [ite_eq_left rfl, Finset.sum_eq_single k₀]
        · rw [PiLp.smul_apply, smul_eq_mul, witness_single_coord_apply, ite_eq_left (idx_eq_inl_iff.mpr ⟨rfl, rfl⟩), mul_one]
        · intro k _ hk; rw [PiLp.smul_apply, smul_eq_mul, witness_single_coord_apply,
            ite_eq_right (fun h => hk (idx_eq_inl_iff.mp h).2.symm), mul_zero]
        · intro hk; exact absurd (Finset.mem_univ k₀) hk
      · rw [ite_eq_right hj, Finset.sum_eq_zero]; intro k _
        rw [PiLp.smul_apply, smul_eq_mul, witness_single_coord_apply,
          ite_eq_right (fun h => hj (idx_eq_inl_iff.mp h).1.symm), mul_zero]
    · dsimp only [g_z0]; rw [PiLp.add_apply, euclid_sum_apply, Finset.sum_eq_zero]
      · rw [zero_add, witness_single_coord_apply]
        by_cases hj : j = j₀
        · subst hj; rw [ite_eq_left rfl, ite_eq_left rfl]
        · rw [ite_eq_right hj, ite_eq_right (fun h => hj (idx_eq_inr_iff.mp h).symm)]
      · intro k _; rw [PiLp.smul_apply, smul_eq_mul, witness_single_coord_apply, ite_eq_right idx_inr_ne_inl, mul_zero]
    · dsimp only [g_z0]; rw [PiLp.add_apply, euclid_sum_apply, Finset.sum_eq_zero, zero_add,
        witness_single_coord_apply, ite_eq_right (idx_ne_layer hlast_ne0)]
      intro k _; rw [PiLp.smul_apply, smul_eq_mul, witness_single_coord_apply, ite_eq_right (idx_ne_layer hlast_ne0), mul_zero]
  have hG_eq : G_sum = twoLayerLinearLogitGrad cfg hdepth x α v := by
    ext ⟨i, s⟩
    rcases (by have := i.isLt; omega : i.val = 0 ∨ i.val = 1) with hi0 | hi1
    · obtain rfl : i = 0 := Fin.ext hi0
      rcases s with ⟨j₀, k₀⟩ | j₀
      · dsimp only [G_sum]; rw [euclid_sum_apply, twoLayerLinearLogitGrad_apply_0W]
        simp only [g_logit, g_cj, PiLp.smul_apply, smul_eq_mul, PiLp.add_apply, euclid_sum_apply,
          witness_single_coord_apply, ite_eq_right (idx_ne_layer hlast_ne0.symm), mul_zero, add_zero,
          fun j => (hg_z0_at j).1 j₀ k₀]
        have hj_sum : ∀ c, (∑ j, v ⟨Fin.last cfg.depth, Sum.inl (twoLayerWidthCast hlast_succ.symm c, j_last j)⟩ *
            (cfg.activation.deriv (z0 v j) * (if j = j₀ then x' k₀ else 0))) =
            v ⟨Fin.last cfg.depth, Sum.inl (twoLayerWidthCast hlast_succ.symm c, j_last j₀)⟩ *
              (cfg.activation.deriv (z0 v j₀) * x' k₀) := fun c => by
          rw [Finset.sum_eq_single j₀, ite_eq_left rfl]
          · intro j _ hj; rw [ite_eq_right hj, mul_zero, mul_zero]
          · intro hj; exact absurd (Finset.mem_univ j₀) hj
        simp_rw [hj_sum]; simp only [Finset.sum_mul, mul_assoc]; rfl
      · dsimp only [G_sum]; rw [euclid_sum_apply, twoLayerLinearLogitGrad_apply_0b]
        simp only [g_logit, g_cj, PiLp.smul_apply, smul_eq_mul, PiLp.add_apply, euclid_sum_apply,
          witness_single_coord_apply, ite_eq_right (idx_ne_layer hlast_ne0.symm), mul_zero, add_zero,
          fun j => (hg_z0_at j).2.1 j₀]
        have hj_sum : ∀ c, (∑ j, v ⟨Fin.last cfg.depth, Sum.inl (twoLayerWidthCast hlast_succ.symm c, j_last j)⟩ *
            (cfg.activation.deriv (z0 v j) * (if j = j₀ then (1 : ℝ) else 0))) =
            v ⟨Fin.last cfg.depth, Sum.inl (twoLayerWidthCast hlast_succ.symm c, j_last j₀)⟩ *
              cfg.activation.deriv (z0 v j₀) := fun c => by
          rw [Finset.sum_eq_single j₀, ite_eq_left rfl, mul_one]
          · intro j _ hj; rw [ite_eq_right hj, mul_zero, mul_zero]
          · intro hj; exact absurd (Finset.mem_univ j₀) hj
        simp_rw [hj_sum]; simp only [Finset.sum_mul, mul_assoc]; rfl
    · obtain rfl : i = Fin.last cfg.depth := Fin.ext (by simp [hdepth, hi1])
      rcases s with ⟨c₀, j₀⟩ | c₀
      · let c₀' := twoLayerWidthCast hlast_succ c₀
        let j₀' := twoLayerWidthCast hcast j₀
        dsimp only [G_sum]; rw [euclid_sum_apply, twoLayerLinearLogitGrad_apply_1W]
        simp only [g_logit, g_cj, PiLp.smul_apply, smul_eq_mul, PiLp.add_apply, euclid_sum_apply,
          fun j s' => (hg_z0_at j).2.2 s', mul_zero, zero_add,
          witness_single_coord_apply, ite_eq_right idx_inl_ne_inr, add_zero]
        rw [Finset.sum_eq_single c₀']
        · rw [Finset.sum_eq_single j₀']
          · have hcl : twoLayerWidthCast hlast_succ.symm c₀' = c₀ := Fin.ext rfl
            have hjl : j_last j₀' = j₀ := Fin.ext rfl
            rw [ite_eq_left (idx_eq_inl_iff.mpr ⟨hcl.symm, hjl.symm⟩), mul_one]
          · intro j _ hj
            rw [ite_eq_right (fun h => by have hval : (j_last j).val = j₀.val := congrArg Fin.val (idx_eq_inl_iff.mp h).2.symm; exact hj (Fin.ext hval)), mul_zero]
          · intro hj; exact absurd (Finset.mem_univ j₀') hj
        · intro c _ hc; rw [Finset.sum_eq_zero, mul_zero]; intro j _
          rw [ite_eq_right (fun h => by have hval : (twoLayerWidthCast hlast_succ.symm c).val = c₀.val := congrArg Fin.val (idx_eq_inl_iff.mp h).1.symm; exact hc (Fin.ext hval)), mul_zero]
        · intro hc; exact absurd (Finset.mem_univ c₀') hc
      · let c₀' := twoLayerWidthCast hlast_succ c₀
        dsimp only [G_sum]; rw [euclid_sum_apply, twoLayerLinearLogitGrad_apply_1b]
        simp only [g_logit, g_cj, PiLp.smul_apply, smul_eq_mul, PiLp.add_apply, euclid_sum_apply,
          fun j s' => (hg_z0_at j).2.2 s', mul_zero, zero_add,
          witness_single_coord_apply, ite_eq_right idx_inr_ne_inl, Finset.sum_const_zero, zero_add]
        rw [Finset.sum_eq_single c₀']
        · have hcl : twoLayerWidthCast hlast_succ.symm c₀' = c₀ := Fin.ext rfl
          rw [ite_eq_left (idx_eq_inr_iff.mpr hcl.symm), mul_one]
        · intro c _ hc
          rw [ite_eq_right (fun h => by have hval : (twoLayerWidthCast hlast_succ.symm c).val = c₀.val := congrArg Fin.val (idx_eq_inr_iff.mp h).symm; exact hc (Fin.ext hval)), mul_zero]
        · intro hc; exact absurd (Finset.mem_univ c₀') hc
  exact hall.congr_fderiv (by rw [hG_eq])

/-- Exact `HasFDerivAt` for the single-sample logit difference `z_{c₀}(x) - z_{c₁}(x)`. -/
lemma twoLayer_logitDiff_hasFDerivAt (cfg : VanillaModelConfig) (hdepth : cfg.depth = 1)
    (x : Fin (cfg.widths 0) → ℝ) (c₀ c₁ : Fin (cfg.widths (Fin.last (cfg.depth + 1))))
    (v : VanillaParamSpace cfg)
    (hact : cfg.activation = .tanh ∨ (cfg.activation = .relu ∧
        ∀ j : Fin (cfg.widths (0 : Fin (cfg.depth + 1)).succ),
          0 < ((euclidToVanillaParams v 0).W j ⬝ᵥ x) + (euclidToVanillaParams v 0).b j)) :
    HasFDerivAt (fun w => vanillaLogits cfg (euclidToVanillaParams w) x c₀ -
        vanillaLogits cfg (euclidToVanillaParams w) x c₁)
      (innerSL ℝ (twoLayerLinearLogitGrad cfg hdepth x
        (fun c => (if c = c₀ then (1 : ℝ) else 0) - (if c = c₁ then (1 : ℝ) else 0)) v)) v := by
  let α : Fin (cfg.widths (Fin.last (cfg.depth + 1))) → ℝ :=
    fun c => (if c = c₀ then (1 : ℝ) else 0) - (if c = c₁ then (1 : ℝ) else 0)
  have hfun : (fun w : VanillaParamSpace cfg => vanillaLogits cfg (euclidToVanillaParams w) x c₀ -
        vanillaLogits cfg (euclidToVanillaParams w) x c₁) =
      fun w => ∑ c, α c * vanillaLogits cfg (euclidToVanillaParams w) x c := by
    funext w
    have hsum_ite : ∀ c', (∑ c, (if c = c' then (1 : ℝ) else 0) *
        vanillaLogits cfg (euclidToVanillaParams w) x c) = vanillaLogits cfg (euclidToVanillaParams w) x c' := fun c' => by
      rw [Finset.sum_eq_single c', ite_eq_left rfl, one_mul]
      · intro c _ hc; rw [ite_eq_right hc, zero_mul]
      · intro hc; exact absurd (Finset.mem_univ c') hc
    dsimp only [α]; simp_rw [sub_mul, Finset.sum_sub_distrib]; rw [hsum_ite c₀, hsum_ite c₁]
  rw [hfun]; exact twoLayer_linearLogit_hasFDerivAt cfg hdepth x α v hact

end
end
end Paper.CoherentFitting
