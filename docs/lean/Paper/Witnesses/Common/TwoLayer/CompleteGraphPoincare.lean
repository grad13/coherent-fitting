module

public import Paper.Assumptions.A4.DataGraphPoincare
public import Paper.Witnesses.Common.Algebra.ClusterPoolSums
public import Paper.Derived.CorridorSupBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.TwoLayer.CompleteGraphPoincare — Complete-Graph `DataGraphPoincare` Builder

Shared Layer-0 builder (`CompleteGraphPoincareSpec`, `witness_mkDataGraphPoincare_completeGraph`)
for instantiating `DataGraphPoincare setting arch` on the unweighted complete data graph
`W_graph := completeGraphMatrix setting.data.n_samples` (`lam_in = n_samples ^ 2` via
`complete_graph_spectral_gap`), together with `M_frob_sq_sup` upper-bound helpers from uniform
gradient norms, pairwise gradient differences, and prototype-cluster gradient differences via
`VanillaStageArchitecture.M_frob_sq_sup_le`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Reusable specification bundle for instantiating `DataGraphPoincare setting arch` on the
complete data graph `completeGraphMatrix setting.data.n_samples` (`lam_in = n_samples ^ 2`). -/
structure CompleteGraphPoincareSpec
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K) where
  u_dir : Fin K → VanillaParams setting.model → EuclideanSpace ℝ (Fin arch.d_feat)
  hu_dir_bd : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    arch.StageCorridor s θ → ‖u_dir s θ‖ ≤ 1
  β_s : Fin K → ℝ
  hβ_s_pos : ∀ s : Fin K, 0 < β_s s
  hcoh_sig : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    arch.StageCorridor s θ →
    0 < arch.s_pos_of s θ →
    arch.stageMarginObs s θ < arch.γ₀ →
    β_s s ≤
      inner ℝ (u_dir s θ)
        (vecMean (uniformPoolProb setting.data.n_samples) (arch.g_pool_of s θ))
  M_cap : Fin K → ℝ
  hM_frob_le : ∀ s : Fin K,
    arch.M_frob_sq_sup (completeGraphMatrix setting.data.n_samples) s ≤ M_cap s
  hdouble_supp_cap : ∀ s : Fin K,
    2 * Real.sqrt
        (M_cap s / ((setting.data.n_samples : ℝ) ^ 2 * (setting.opt.batchSize : ℝ))) ≤
      β_s s

/-- Automatic builder for `DataGraphPoincare setting arch` using the unweighted complete graph
`completeGraphMatrix setting.data.n_samples` and its exact Poincaré spectral gap
`lam_in = n_samples ^ 2` (`complete_graph_spectral_gap`). -/
def witness_mkDataGraphPoincare_completeGraph
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (spec : CompleteGraphPoincareSpec setting arch) :
    DataGraphPoincare setting arch where
  W_graph := completeGraphMatrix setting.data.n_samples
  hW_sym := completeGraphMatrix_sym setting.data.n_samples
  lam_in := (setting.data.n_samples : ℝ) ^ 2
  hlam_in_pos :=
    sq_pos_of_pos (Nat.cast_pos.mpr (lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples))
  hpoincare_gap :=
    complete_graph_spectral_gap (lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples)
  u_dir := spec.u_dir
  hu_dir_bd := spec.hu_dir_bd
  β_s := spec.β_s
  hβ_s_pos := spec.hβ_s_pos
  hcoh_sig := spec.hcoh_sig
  hdouble_supp_snr s := by
    have hden : 0 ≤ (setting.data.n_samples : ℝ) ^ 2 * (setting.opt.batchSize : ℝ) :=
      mul_nonneg (sq_nonneg _) (Nat.cast_nonneg _)
    have hdiv :
        arch.M_frob_sq_sup (completeGraphMatrix setting.data.n_samples) s /
            ((setting.data.n_samples : ℝ) ^ 2 * (setting.opt.batchSize : ℝ)) ≤
          spec.M_cap s /
            ((setting.data.n_samples : ℝ) ^ 2 * (setting.opt.batchSize : ℝ)) :=
      div_le_div_of_nonneg_right (spec.hM_frob_le s) hden
    have hsqrt :
        2 * Real.sqrt
            (arch.M_frob_sq_sup (completeGraphMatrix setting.data.n_samples) s /
              ((setting.data.n_samples : ℝ) ^ 2 * (setting.opt.batchSize : ℝ))) ≤
          2 * Real.sqrt
            (spec.M_cap s /
              ((setting.data.n_samples : ℝ) ^ 2 * (setting.opt.batchSize : ℝ))) :=
      mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hdiv) (by norm_num)
    exact hsqrt.trans (spec.hdouble_supp_cap s)

/-- Pairwise-difference bound for `weightedVecDirichlet (completeGraphMatrix n) g`:
if `1 ≤ n` and `‖g i - g j‖ ≤ D` for all `i ≠ j`, then
`weightedVecDirichlet (completeGraphMatrix n) g ≤ (1 / 2 : ℝ) * (n : ℝ) * ((n : ℝ) - 1) * D ^ 2`. -/
lemma witness_weightedVecDirichlet_completeGraph_le_of_diff
    {E : Type*} [NormedAddCommGroup E] {n : ℕ} (hn : 1 ≤ n)
    (g : Fin n → E) {D : ℝ}
    (hdiff : ∀ i j : Fin n, i ≠ j → ‖g i - g j‖ ≤ D) :
    Paper.Ch4.weightedVecDirichlet (completeGraphMatrix n) g ≤
      (1 / 2 : ℝ) * (n : ℝ) * ((n : ℝ) - 1) * D ^ 2 := by
  unfold Paper.Ch4.weightedVecDirichlet
  have hsum :
      ∑ i : Fin n, ∑ j : Fin n, completeGraphMatrix n i j * ‖g i - g j‖ ^ 2 ≤
        (n : ℝ) * ((n : ℝ) - 1) * D ^ 2 := by
    have hrow : ∀ i : Fin n,
        ∑ j : Fin n, completeGraphMatrix n i j * ‖g i - g j‖ ^ 2 ≤ ((n : ℝ) - 1) * D ^ 2 := by
      intro i
      rw [← Finset.add_sum_erase Finset.univ
        (fun j => completeGraphMatrix n i j * ‖g i - g j‖ ^ 2) (Finset.mem_univ i)]
      have hdiag : completeGraphMatrix n i i * ‖g i - g i‖ ^ 2 = 0 := by
        simp [completeGraphMatrix]
      have hoff :
          ∑ j ∈ Finset.univ.erase i, completeGraphMatrix n i j * ‖g i - g j‖ ^ 2 ≤
            ∑ _j ∈ Finset.univ.erase i, D ^ 2 := by
        refine Finset.sum_le_sum fun j hj => ?_
        have hij : i ≠ j := (Finset.mem_erase.mp hj).1.symm
        have hW : completeGraphMatrix n i j = 1 := by
          simp [completeGraphMatrix, hij]
        rw [hW, one_mul]
        exact pow_le_pow_left₀ (norm_nonneg _) (hdiff i j hij) 2
      have hconst : ∑ _j ∈ Finset.univ.erase i, D ^ 2 = ((n : ℝ) - 1) * D ^ 2 := by
        rw [Finset.sum_const, nsmul_eq_mul, Finset.card_erase_of_mem (Finset.mem_univ i),
          Finset.card_univ, Fintype.card_fin, Nat.cast_sub hn, Nat.cast_one]
      linarith
    calc ∑ i : Fin n, ∑ j : Fin n, completeGraphMatrix n i j * ‖g i - g j‖ ^ 2
        ≤ ∑ _i : Fin n, ((n : ℝ) - 1) * D ^ 2 := Finset.sum_le_sum fun i _ => hrow i
      _ = (n : ℝ) * ((n : ℝ) - 1) * D ^ 2 := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_assoc]
  calc (1 / 2 : ℝ) * ∑ i : Fin n, ∑ j : Fin n, completeGraphMatrix n i j * ‖g i - g j‖ ^ 2
      ≤ (1 / 2 : ℝ) * ((n : ℝ) * ((n : ℝ) - 1) * D ^ 2) :=
        mul_le_mul_of_nonneg_left hsum (by norm_num)
    _ = (1 / 2 : ℝ) * (n : ℝ) * ((n : ℝ) - 1) * D ^ 2 := by ring

/-- Bound `arch.M_frob_sq_sup (completeGraphMatrix n) s` from a corridor-uniform pairwise
difference bound `‖arch.g_pool_of s θ i - arch.g_pool_of s θ j‖ ≤ D` (`i ≠ j`). -/
lemma witness_M_frob_sq_sup_completeGraph_le_of_diff
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K)
    {D : ℝ}
    (hdiff : ∀ θ (i j : Fin setting.data.n_samples),
      arch.StageCorridor s θ → i ≠ j →
      ‖arch.g_pool_of s θ i - arch.g_pool_of s θ j‖ ≤ D) :
    arch.M_frob_sq_sup (completeGraphMatrix setting.data.n_samples) s ≤
      (1 / 2 : ℝ) * (setting.data.n_samples : ℝ) *
        ((setting.data.n_samples : ℝ) - 1) * D ^ 2 := by
  have hn1 : 1 ≤ setting.data.n_samples :=
    le_trans (by decide : 1 ≤ 2) setting.data.hn_samples
  have hn_ge1 : (1 : ℝ) ≤ (setting.data.n_samples : ℝ) := by exact_mod_cast hn1
  have hC : 0 ≤ (1 / 2 : ℝ) * (setting.data.n_samples : ℝ) *
      ((setting.data.n_samples : ℝ) - 1) * D ^ 2 :=
    mul_nonneg
      (mul_nonneg (mul_nonneg (by norm_num) (Nat.cast_nonneg _)) (sub_nonneg.mpr hn_ge1))
      (sq_nonneg _)
  refine arch.M_frob_sq_sup_le (completeGraphMatrix setting.data.n_samples) s hC ?_
  intro θ hcorr
  exact witness_weightedVecDirichlet_completeGraph_le_of_diff hn1
    (arch.g_pool_of s θ) (fun i j hij => hdiff θ i j hcorr hij)

/-- Bound `arch.M_frob_sq_sup (completeGraphMatrix n) s` from a corridor-uniform gradient norm
bound `‖arch.g_pool_of s θ u‖ ≤ G` via `M_frob_sq_sup_le`. -/
lemma witness_M_frob_sq_sup_completeGraph_le_of_norm
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K)
    {G : ℝ}
    (hnorm : ∀ θ (u : Fin setting.data.n_samples),
      arch.StageCorridor s θ → ‖arch.g_pool_of s θ u‖ ≤ G) :
    arch.M_frob_sq_sup (completeGraphMatrix setting.data.n_samples) s ≤
      2 * (setting.data.n_samples : ℝ) *
        ((setting.data.n_samples : ℝ) - 1) * G ^ 2 := by
  have hle := witness_M_frob_sq_sup_completeGraph_le_of_diff arch s (D := 2 * G)
    (fun θ i j hcorr _ =>
      (norm_sub_le (arch.g_pool_of s θ i) (arch.g_pool_of s θ j)).trans
        (by linarith [hnorm θ i hcorr, hnorm θ j hcorr]))
  exact hle.trans_eq (by ring)

/-- Bound `arch.M_frob_sq_sup (completeGraphMatrix n) s` when `arch.g_pool_of s θ` factors
through prototype clusters `proto : Fin n_samples → Fin m` with pairwise cluster-difference
bounds `‖g_proto θ p - g_proto θ q‖ ≤ D p q` (`p ≠ q`). -/
lemma witness_M_frob_sq_sup_completeGraph_le_of_proto_diff
    {setting : VanillaSetting} {K m : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K)
    (proto : Fin setting.data.n_samples → Fin m)
    (g_proto : VanillaParams setting.model → Fin m → EuclideanSpace ℝ (Fin arch.d_feat))
    (hg_eq : ∀ θ (u : Fin setting.data.n_samples),
      arch.StageCorridor s θ → arch.g_pool_of s θ u = g_proto θ (proto u))
    (D : Fin m → Fin m → ℝ)
    (hdiff : ∀ θ (p q : Fin m),
      arch.StageCorridor s θ → p ≠ q → ‖g_proto θ p - g_proto θ q‖ ≤ D p q) :
    arch.M_frob_sq_sup (completeGraphMatrix setting.data.n_samples) s ≤
      (1 / 2 : ℝ) * ∑ p : Fin m, ∑ q : Fin m,
        (clusterCount proto p : ℝ) * (clusterCount proto q : ℝ) *
          (if p = q then 0 else D p q ^ 2) := by
  have hC : 0 ≤ (1 / 2 : ℝ) * ∑ p : Fin m, ∑ q : Fin m,
      (clusterCount proto p : ℝ) * (clusterCount proto q : ℝ) *
        (if p = q then 0 else D p q ^ 2) := by
    refine mul_nonneg (by norm_num) (Finset.sum_nonneg fun p _ => Finset.sum_nonneg fun q _ => ?_)
    refine mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)) ?_
    split_ifs
    · exact le_rfl
    · exact sq_nonneg _
  refine arch.M_frob_sq_sup_le (completeGraphMatrix setting.data.n_samples) s hC ?_
  intro θ hcorr
  have hfun : arch.g_pool_of s θ = fun u => g_proto θ (proto u) :=
    funext fun u => hg_eq θ u hcorr
  rw [hfun, weightedVecDirichlet_completeGraph_comp_proto proto (g_proto θ)]
  refine mul_le_mul_of_nonneg_left
    (Finset.sum_le_sum fun p _ => Finset.sum_le_sum fun q _ => ?_) (by norm_num)
  dsimp only [clusterCount]
  refine mul_le_mul_of_nonneg_left ?_ (mul_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
  split_ifs with hpq
  · subst hpq; simp
  · exact pow_le_pow_left₀ (norm_nonneg _) (hdiff θ p q hcorr hpq) 2

end
end
end Paper.CoherentFitting
