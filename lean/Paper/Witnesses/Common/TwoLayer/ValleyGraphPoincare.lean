module

public import Paper.Assumptions.A4.DataGraphPoincare
public import Paper.Witnesses.Common.Algebra.ClusterPoolSums
public import Paper.Witnesses.Common.TwoLayer.CompleteGraphPoincare
public import Paper.Derived.CorridorSupBounds
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.TwoLayer.ValleyGraphPoincare — Input-Metric Valley-Graph `DataGraphPoincare` Builder

Label-free input-metric two-scale valley affinity matrix `valleyAffinityMatrix X r_val ε_br`
(depending strictly on input features `X`, with zero dependency on labels `Y`), its symmetry,
nonnegativity, complete-graph sandwich (`ε_br * completeGraphMatrix n ≤ W ≤ completeGraphMatrix n`),
Poincaré spectral gap `lam_in = ε_br * n²` (`valleyAffinityMatrix_spectral_gap`), `M_frob_sq_sup`
norm cap (`witness_M_frob_sq_sup_valleyGraph_le_of_norm`), and reusable `DataGraphPoincare` builder
(`ValleyGraphPoincareSpec`, `witness_mkDataGraphPoincare_valleyGraph`).
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Label-free input-metric two-scale valley affinity matrix:
`W_{ij} = 0` on the diagonal `i = j`, `1` on intra-valley pairs `‖X i - X j‖ ≤ r_val`, and
`ε_br` on cross-valley bridge pairs `‖X i - X j‖ > r_val`. Depends ONLY on `X` (zero label dependency). -/
def valleyAffinityMatrix {n : ℕ} {E_X : Type*} [NormedAddCommGroup E_X]
    (X : Fin n → E_X) (r_val ε_br : ℝ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j =>
    if i = j then 0
    else if ‖X i - X j‖ ≤ r_val then 1
    else ε_br

lemma valleyAffinityMatrix_sym {n : ℕ} {E_X : Type*} [NormedAddCommGroup E_X]
    (X : Fin n → E_X) (r_val ε_br : ℝ) :
    (valleyAffinityMatrix X r_val ε_br)ᵀ = valleyAffinityMatrix X r_val ε_br := by
  ext i j
  dsimp [valleyAffinityMatrix]
  simp only [eq_comm, norm_sub_rev]

lemma valleyAffinityMatrix_nonneg {n : ℕ} {E_X : Type*} [NormedAddCommGroup E_X]
    (X : Fin n → E_X) (r_val : ℝ) {ε_br : ℝ} (hε : 0 ≤ ε_br) (i j : Fin n) :
    0 ≤ valleyAffinityMatrix X r_val ε_br i j := by
  dsimp [valleyAffinityMatrix]
  split_ifs <;> linarith

lemma valleyAffinityMatrix_ge_mul_complete {n : ℕ} {E_X : Type*} [NormedAddCommGroup E_X]
    (X : Fin n → E_X) (r_val : ℝ) {ε_br : ℝ} (hε : ε_br ≤ 1) (i j : Fin n) :
    ε_br * completeGraphMatrix n i j ≤ valleyAffinityMatrix X r_val ε_br i j := by
  dsimp [valleyAffinityMatrix, completeGraphMatrix]
  split_ifs <;> linarith

lemma valleyAffinityMatrix_le_complete {n : ℕ} {E_X : Type*} [NormedAddCommGroup E_X]
    (X : Fin n → E_X) (r_val : ℝ) {ε_br : ℝ} (hε : ε_br ≤ 1) (i j : Fin n) :
    valleyAffinityMatrix X r_val ε_br i j ≤ completeGraphMatrix n i j := by
  dsimp [valleyAffinityMatrix, completeGraphMatrix]
  split_ifs <;> linarith

/-- **Valley-Graph Poincaré Spectral Gap (`lam_in = ε_br * n²`)**:
For `uniformPoolProb n` (`p_i = 1 / n`), `0 < n`, and `0 < ε_br ≤ 1`, the label-free two-scale
valley affinity matrix satisfies `MeanZeroSpectralGap` with constant `ε_br * n²`. -/
theorem valleyAffinityMatrix_spectral_gap {n : ℕ} {E_X : Type*} [NormedAddCommGroup E_X]
    (X : Fin n → E_X) (r_val : ℝ) {ε_br : ℝ}
    (hn : 0 < n) (hε_pos : 0 < ε_br) (hε_le : ε_br ≤ 1) :
    Paper.Ch4.MeanZeroSpectralGap
      (uniformPoolProb n)
      (Paper.Ch4.reversibleLaplacianLin (uniformPoolProb n) (valleyAffinityMatrix X r_val ε_br))
      (ε_br * (n : ℝ) ^ 2) := by
  intro v hv
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hp_pos : ∀ i : Fin n, 0 < uniformPoolProb n i := fun _ => inv_pos.mpr hn_pos
  have hquad_val := (Paper.Ch4.reversibleLaplacian_dirichlet_identity
    (uniformPoolProb n) hp_pos (valleyAffinityMatrix X r_val ε_br)
    (valleyAffinityMatrix_sym X r_val ε_br)).2.2.2 v
  have hquad_cmp := (Paper.Ch4.reversibleLaplacian_dirichlet_identity
    (uniformPoolProb n) hp_pos (completeGraphMatrix n) (completeGraphMatrix_sym n)).2.2.2 v
  have hdir_le : ε_br * Paper.Ch4.weightedDirichletForm (completeGraphMatrix n) v ≤
      Paper.Ch4.weightedDirichletForm (valleyAffinityMatrix X r_val ε_br) v := by
    unfold Paper.Ch4.weightedDirichletForm
    rw [← mul_assoc, mul_comm ε_br (1 / 2 : ℝ), mul_assoc]
    refine mul_le_mul_of_nonneg_left ?_ (by norm_num)
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [← mul_assoc]
    exact mul_le_mul_of_nonneg_right
      (valleyAffinityMatrix_ge_mul_complete X r_val hε_le i j) (sq_nonneg _)
  have hgap_cmp := complete_graph_spectral_gap hn v hv
  rw [hquad_cmp] at hgap_cmp
  rw [hquad_val]
  calc (ε_br * (n : ℝ) ^ 2) * Paper.Ch4.l2NormSq (uniformPoolProb n) v
      = ε_br * ((n : ℝ) ^ 2 * Paper.Ch4.l2NormSq (uniformPoolProb n) v) := by ring
    _ ≤ ε_br * Paper.Ch4.weightedDirichletForm (completeGraphMatrix n) v :=
        mul_le_mul_of_nonneg_left hgap_cmp hε_pos.le
    _ ≤ Paper.Ch4.weightedDirichletForm (valleyAffinityMatrix X r_val ε_br) v := hdir_le

/-- Pointwise comparison `weightedVecDirichlet (valleyAffinityMatrix X r_val ε_br) g ≤
weightedVecDirichlet (completeGraphMatrix n) g` when `ε_br ≤ 1`. -/
lemma weightedVecDirichlet_valleyGraph_le_completeGraph
    {E E_X : Type*} [NormedAddCommGroup E] [NormedAddCommGroup E_X] {n : ℕ}
    (X : Fin n → E_X) (r_val : ℝ) {ε_br : ℝ} (hε : ε_br ≤ 1) (g : Fin n → E) :
    Paper.Ch4.weightedVecDirichlet (valleyAffinityMatrix X r_val ε_br) g ≤
      Paper.Ch4.weightedVecDirichlet (completeGraphMatrix n) g := by
  unfold Paper.Ch4.weightedVecDirichlet
  refine mul_le_mul_of_nonneg_left
    (Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => ?_) (by norm_num)
  exact mul_le_mul_of_nonneg_right (valleyAffinityMatrix_le_complete X r_val hε i j) (sq_nonneg _)

/-- Bound `arch.M_frob_sq_sup (valleyAffinityMatrix setting.data.X r_val ε_br) s` from a
corridor-uniform gradient norm cap `‖arch.g_pool_of s θ u‖ ≤ G` when `ε_br ≤ 1`. -/
lemma witness_M_frob_sq_sup_valleyGraph_le_of_norm
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K)
    (r_val : ℝ) {ε_br G : ℝ} (hε : ε_br ≤ 1)
    (hnorm : ∀ θ (u : Fin setting.data.n_samples),
      arch.StageCorridor s θ → ‖arch.g_pool_of s θ u‖ ≤ G) :
    arch.M_frob_sq_sup (valleyAffinityMatrix setting.data.X r_val ε_br) s ≤
      2 * (setting.data.n_samples : ℝ) * ((setting.data.n_samples : ℝ) - 1) * G ^ 2 := by
  have hn1 : 1 ≤ setting.data.n_samples :=
    le_trans (by decide : 1 ≤ 2) setting.data.hn_samples
  have hn_ge1 : (1 : ℝ) ≤ (setting.data.n_samples : ℝ) := by exact_mod_cast hn1
  have hC : 0 ≤ 2 * (setting.data.n_samples : ℝ) *
      ((setting.data.n_samples : ℝ) - 1) * G ^ 2 :=
    mul_nonneg
      (mul_nonneg (mul_nonneg (by norm_num) (Nat.cast_nonneg _)) (sub_nonneg.mpr hn_ge1))
      (sq_nonneg _)
  refine arch.M_frob_sq_sup_le (valleyAffinityMatrix setting.data.X r_val ε_br) s hC ?_
  intro θ hcorr
  have hcmp := witness_weightedVecDirichlet_completeGraph_le_of_diff hn1
    (arch.g_pool_of s θ) (D := 2 * G) fun i j _ =>
      (norm_sub_le (arch.g_pool_of s θ i) (arch.g_pool_of s θ j)).trans
        (by linarith [hnorm θ i hcorr, hnorm θ j hcorr])
  exact (weightedVecDirichlet_valleyGraph_le_completeGraph setting.data.X r_val hε
    (arch.g_pool_of s θ)).trans (hcmp.trans_eq (by ring))

/-- Reusable specification bundle for instantiating `DataGraphPoincare setting arch` on the
label-free input-metric two-scale valley graph `valleyAffinityMatrix setting.data.X r_val ε_br`
(`lam_in = ε_br * n_samples ^ 2`). -/
structure ValleyGraphPoincareSpec
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K) where
  r_val : ℝ
  ε_br : ℝ
  hε_pos : 0 < ε_br
  hε_le : ε_br ≤ 1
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
    arch.M_frob_sq_sup (valleyAffinityMatrix setting.data.X r_val ε_br) s ≤ M_cap s
  hdouble_supp_cap : ∀ s : Fin K,
    2 * Real.sqrt
        (M_cap s / ((ε_br * (setting.data.n_samples : ℝ) ^ 2) * (setting.opt.batchSize : ℝ))) ≤
      β_s s

/-- Automatic builder for `DataGraphPoincare setting arch` using the label-free input-metric
two-scale valley graph `valleyAffinityMatrix setting.data.X spec.r_val spec.ε_br` and its
Poincaré spectral gap `lam_in = spec.ε_br * n_samples ^ 2` (`valleyAffinityMatrix_spectral_gap`). -/
def witness_mkDataGraphPoincare_valleyGraph
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (spec : ValleyGraphPoincareSpec setting arch) :
    DataGraphPoincare setting arch where
  W_graph := valleyAffinityMatrix setting.data.X spec.r_val spec.ε_br
  hW_sym := valleyAffinityMatrix_sym setting.data.X spec.r_val spec.ε_br
  lam_in := spec.ε_br * (setting.data.n_samples : ℝ) ^ 2
  hlam_in_pos := mul_pos spec.hε_pos
    (sq_pos_of_pos (Nat.cast_pos.mpr (lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples)))
  hpoincare_gap := valleyAffinityMatrix_spectral_gap setting.data.X spec.r_val
    (lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples) spec.hε_pos spec.hε_le
  u_dir := spec.u_dir
  hu_dir_bd := spec.hu_dir_bd
  β_s := spec.β_s
  hβ_s_pos := spec.hβ_s_pos
  hcoh_sig := spec.hcoh_sig
  hdouble_supp_snr s := by
    have hden : 0 ≤ (spec.ε_br * (setting.data.n_samples : ℝ) ^ 2) * (setting.opt.batchSize : ℝ) :=
      mul_nonneg (mul_nonneg spec.hε_pos.le (sq_nonneg _)) (Nat.cast_nonneg _)
    have hdiv :
        arch.M_frob_sq_sup (valleyAffinityMatrix setting.data.X spec.r_val spec.ε_br) s /
            ((spec.ε_br * (setting.data.n_samples : ℝ) ^ 2) * (setting.opt.batchSize : ℝ)) ≤
          spec.M_cap s /
            ((spec.ε_br * (setting.data.n_samples : ℝ) ^ 2) * (setting.opt.batchSize : ℝ)) :=
      div_le_div_of_nonneg_right (spec.hM_frob_le s) hden
    have hsqrt :
        2 * Real.sqrt
            (arch.M_frob_sq_sup (valleyAffinityMatrix setting.data.X spec.r_val spec.ε_br) s /
              ((spec.ε_br * (setting.data.n_samples : ℝ) ^ 2) * (setting.opt.batchSize : ℝ))) ≤
          2 * Real.sqrt
            (spec.M_cap s /
              ((spec.ε_br * (setting.data.n_samples : ℝ) ^ 2) * (setting.opt.batchSize : ℝ))) :=
      mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt hdiv) (by norm_num)
    exact hsqrt.trans (spec.hdouble_supp_cap s)

end
end
end Paper.CoherentFitting
