module

public import Paper.Witnesses.FlagshipTwoStageReLU.Setting.PrototypeGeometry
public import Paper.Witnesses.Common.TwoLayer.ValleyGraphPoincare
public import Paper.Math.Poincare.GraphDirichletPoincare
import Mathlib.Tactic

/-!
# Paper.Witnesses.FlagshipTwoStageReLU.Validate.ValleyDirichletSeparation — Label-Free Valley Graph & Dirichlet Separation

Constructs the label-free input-metric two-scale valley graph `flagshipValleyMatrix` on the
`n = 256` Flagship dataset `flagshipX` (`r_val = 1 / 256`, `ε_br = 1 / 64`, ZERO dependency on
`flagshipY`), proves exact cluster-edge equivalence (`flagshipValleyMatrix_cluster_eq`),
establishes the Poincaré spectral gap `lam_in = (1 / 64) * 256²`
(`flagship_valleyGraph_poincare_spectral_gap`), and proves normalized Dirichlet energy separation
between the natural labels `flagshipNaturalOneHotY` (`< 1 / 8`) and balanced cross-valley shuffled
labels `flagshipShuffledOneHotY` (`> 1 / 2`).
-/

namespace Paper.Witnesses.FlagshipTwoStageReLU

open scoped BigOperators
open Matrix Paper.CoherentFitting Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Label-Free Input-Metric Valley Graph & Poincaré Spectral Gap -/

/-- Label-free input-metric two-scale valley affinity matrix on the `256`-sample Flagship dataset
`flagshipX` with intra-valley radius `r_val = 1 / 256` and cross-valley bridge weight `ε_br = 1 / 64`. -/
def flagshipValleyMatrix : Matrix (Fin 256) (Fin 256) ℝ :=
  valleyAffinityMatrix flagshipX (1 / 256) (1 / 64)

lemma flagshipValleyMatrix_sym : flagshipValleyMatrixᵀ = flagshipValleyMatrix :=
  valleyAffinityMatrix_sym flagshipX (1 / 256) (1 / 64)

lemma flagshipValleyMatrix_nonneg (i j : Fin 256) : 0 ≤ flagshipValleyMatrix i j :=
  valleyAffinityMatrix_nonneg flagshipX (1 / 256) (by norm_num) i j

private lemma flagshipBasis_apply' (k j : Fin 4) :
    flagshipBasis k j = if j = k then (1 : ℝ) else 0 := by
  change (Pi.single k (1 : ℝ) : Fin 4 → ℝ) j = if j = k then 1 else 0
  simp only [Pi.single_apply]

private lemma norm_sq_eq_sum_coords' (v : EuclideanSpace ℝ (Fin 4)) :
    ‖v‖ ^ 2 = v 0 ^ 2 + v 1 ^ 2 + v 2 ^ 2 + v 3 ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply, Fin.sum_univ_four]
  simp only [RCLike.inner_apply, conj_trivial]
  ring

private lemma flagshipX_norm_diff_iff (i j : Fin 256) :
    ‖flagshipX i - flagshipX j‖ ≤ (1 / 256 : ℝ) ↔ flagshipPart i = flagshipPart j := by
  constructor
  · intro hle
    by_contra hne
    have hsq : (1 / 256 : ℝ) ^ 2 < ‖flagshipX i - flagshipX j‖ ^ 2 := by
      unfold flagshipX
      rw [norm_sq_eq_sum_coords']
      generalize flagshipPart i = k₁ at hne ⊢
      generalize flagshipPart j = k₂ at hne ⊢
      fin_cases k₁ <;> fin_cases k₂ <;>
        first
        | exact absurd rfl hne
        | (dsimp [hierarchyPrototype]; simp [flagshipBasis_apply']; norm_num)
    have hle_sq : ‖flagshipX i - flagshipX j‖ ^ 2 ≤ (1 / 256 : ℝ) ^ 2 :=
      pow_le_pow_left₀ (norm_nonneg _) hle 2
    linarith
  · intro h
    rw [flagshipX, flagshipX, h, sub_self, norm_zero]
    norm_num

/-- **Exact Cluster-Edge Characterization**:
For every pair `i, j : Fin 256`, `flagshipValleyMatrix i j` equals `0` on the diagonal `i = j`,
`1` on intra-stratum edges `flagshipPart i = flagshipPart j`, and `1 / 64` across strata. -/
theorem flagshipValleyMatrix_cluster_eq (i j : Fin 256) :
    flagshipValleyMatrix i j =
      if i = j then 0
      else if flagshipPart i = flagshipPart j then 1
      else (1 / 64 : ℝ) := by
  unfold flagshipValleyMatrix valleyAffinityMatrix
  rw [Matrix.of_apply]
  by_cases hij : i = j
  · rw [ite_eq_left hij, ite_eq_left hij]
  · rw [ite_eq_right hij, ite_eq_right hij]
    by_cases hp : flagshipPart i = flagshipPart j
    · rw [ite_eq_left ((flagshipX_norm_diff_iff i j).mpr hp), ite_eq_left hp]
    · rw [ite_eq_right (mt (flagshipX_norm_diff_iff i j).mp hp), ite_eq_right hp]

/-- **Positive Valley-Graph Poincaré Spectral Gap (`lam_in = (1 / 64) * 256² > 0`)**:
Instantiates `MeanZeroSpectralGap` on the `256`-sample pool for the label-free valley graph
`flagshipValleyMatrix`. -/
theorem flagship_valleyGraph_poincare_spectral_gap :
    (0 : ℝ) < (1 / 64 : ℝ) * (256 : ℝ) ^ 2 ∧
    Paper.Ch4.MeanZeroSpectralGap
      (uniformPoolProb 256)
      (Paper.Ch4.reversibleLaplacianLin (uniformPoolProb 256) flagshipValleyMatrix)
      ((1 / 64 : ℝ) * (256 : ℝ) ^ 2) :=
  ⟨by norm_num,
   valleyAffinityMatrix_spectral_gap flagshipX (1 / 256)
     (by decide : 0 < 256) (by norm_num) (by norm_num)⟩

/-! ## Section 2: Natural vs. Balanced Shuffled One-Hot Labels & Normalized Dirichlet Separation -/

/-- Natural one-hot label matrix `Y_nat ∈ ℝ^{256 × 3}` induced by `flagshipY`. -/
def flagshipNaturalOneHotY : Matrix (Fin 256) (Fin 3) ℝ :=
  Matrix.of fun i c => if flagshipY i = c then 1 else 0

/-- Balanced cross-valley shuffled one-hot label matrix `Y_shuf ∈ ℝ^{256 × 3}` assigning
`i.val % 3` uniformly across every clean stratum. -/
def flagshipShuffledOneHotY : Matrix (Fin 256) (Fin 3) ℝ :=
  Matrix.of fun i c => if i.val % 3 = c.val then 1 else 0

private def oneHotMat (y : Fin 256 → Fin 3) : Matrix (Fin 256) (Fin 3) ℝ :=
  Matrix.of fun i c => if y i = c then 1 else 0

private lemma trace_degree_oneHot (W : Matrix (Fin 256) (Fin 256) ℝ) (y : Fin 256 → Fin 3) :
    Matrix.trace ((oneHotMat y)ᵀ * Paper.Ch4.graphDegreeMatrix W * oneHotMat y) =
      ∑ i : Fin 256, ∑ j : Fin 256, W i j := by
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply,
    Paper.Ch4.graphDegreeMatrix, Matrix.diagonal_apply, Paper.Ch4.graphDegree]
  have hrow : ∀ c : Fin 3, ∀ i : Fin 256,
      (∑ k : Fin 256, oneHotMat y k c * (if k = i then ∑ j : Fin 256, W k j else 0)) *
          oneHotMat y i c =
        (oneHotMat y i c * oneHotMat y i c) * ∑ j : Fin 256, W i j := fun c i => by
    have hinner : (∑ k : Fin 256, oneHotMat y k c * (if k = i then ∑ j : Fin 256, W k j else 0)) =
        oneHotMat y i c * ∑ j : Fin 256, W i j := by
      rw [Finset.sum_eq_single i]
      · simp
      · intro k _ hki; simp [hki]
      · intro hi; exact absurd (Finset.mem_univ i) hi
    rw [hinner]; ring
  simp_rw [hrow]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_mul]
  have hsq : ∑ c : Fin 3, oneHotMat y i c * oneHotMat y i c = 1 := by
    rw [Finset.sum_eq_single (y i)]
    · simp [oneHotMat]
    · intro c _ hci; simp [oneHotMat, hci.symm]
    · intro hi; exact absurd (Finset.mem_univ (y i)) hi
  rw [hsq, one_mul]

private lemma trace_laplacian_oneHot (W : Matrix (Fin 256) (Fin 256) ℝ) (y : Fin 256 → Fin 3) :
    Matrix.trace ((oneHotMat y)ᵀ * Paper.Ch4.graphLaplacian W * oneHotMat y) =
      ∑ i : Fin 256, ∑ j : Fin 256, if y i = y j then 0 else W i j := by
  have hsub : Matrix.trace ((oneHotMat y)ᵀ * Paper.Ch4.graphLaplacian W * oneHotMat y) =
      Matrix.trace ((oneHotMat y)ᵀ * Paper.Ch4.graphDegreeMatrix W * oneHotMat y) -
        Matrix.trace ((oneHotMat y)ᵀ * W * oneHotMat y) := by
    unfold Paper.Ch4.graphLaplacian
    rw [Matrix.mul_sub, Matrix.sub_mul, Matrix.trace_sub]
  have hW : Matrix.trace ((oneHotMat y)ᵀ * W * oneHotMat y) =
      ∑ i : Fin 256, ∑ j : Fin 256, if y i = y j then W i j else 0 := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, Matrix.transpose_apply]
    have hswap : (∑ c : Fin 3, ∑ j : Fin 256,
          (∑ i : Fin 256, oneHotMat y i c * W i j) * oneHotMat y j c) =
        ∑ i : Fin 256, ∑ j : Fin 256, W i j * ∑ c : Fin 3, oneHotMat y i c * oneHotMat y j c := by
      calc (∑ c : Fin 3, ∑ j : Fin 256, (∑ i : Fin 256, oneHotMat y i c * W i j) * oneHotMat y j c)
          = ∑ c : Fin 3, ∑ j : Fin 256, ∑ i : Fin 256, W i j * (oneHotMat y i c * oneHotMat y j c) := by
              refine Finset.sum_congr rfl fun c _ => Finset.sum_congr rfl fun j _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun i _ => by ring
        _ = ∑ c : Fin 3, ∑ i : Fin 256, ∑ j : Fin 256, W i j * (oneHotMat y i c * oneHotMat y j c) := by
              refine Finset.sum_congr rfl fun c _ => Finset.sum_comm
        _ = ∑ i : Fin 256, ∑ c : Fin 3, ∑ j : Fin 256, W i j * (oneHotMat y i c * oneHotMat y j c) :=
              Finset.sum_comm
        _ = ∑ i : Fin 256, ∑ j : Fin 256, ∑ c : Fin 3, W i j * (oneHotMat y i c * oneHotMat y j c) := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_comm
        _ = ∑ i : Fin 256, ∑ j : Fin 256, W i j * ∑ c : Fin 3, oneHotMat y i c * oneHotMat y j c := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
                (Finset.mul_sum _ _ _).symm
    rw [hswap]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    have hdot : ∑ c : Fin 3, oneHotMat y i c * oneHotMat y j c = if y i = y j then 1 else 0 := by
      rw [Finset.sum_eq_single (y i)]
      · dsimp [oneHotMat]; by_cases hij : y i = y j <;> simp [hij, eq_comm]
      · intro c _ hci; simp [oneHotMat, hci.symm]
      · intro hi; exact absurd (Finset.mem_univ (y i)) hi
    rw [hdot]; split_ifs <;> ring
  rw [hsub, trace_degree_oneHot, hW, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  split_ifs <;> ring

private def blkIdx (b : Fin 3) (q : Fin 84) : Fin 256 := ⟨84 * b.val + q.val, by omega⟩

private lemma blkIdx_inj : Function.Injective (fun p : Fin 3 × Fin 84 => blkIdx p.1 p.2) := by
  intro p₁ p₂ h
  have hv := congrArg Fin.val h
  dsimp [blkIdx] at hv
  exact Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega))

private lemma flagshipPart_blkIdx (b : Fin 3) (q : Fin 84) :
    flagshipPart (blkIdx b q) = b.castSucc := by
  have hq := q.isLt
  unfold flagshipPart blkIdx
  fin_cases b
  · change (if 84 * 0 + q.val < 84 then (0 : Fin 4) else _) = 0
    rw [ite_eq_left (by omega)]
  · change (if 84 * 1 + q.val < 84 then (0 : Fin 4) else if 84 * 1 + q.val < 168 then 1 else _) = 1
    rw [ite_eq_right (by omega), ite_eq_left (by omega)]
  · change (if 84 * 2 + q.val < 84 then (0 : Fin 4) else if 84 * 2 + q.val < 168 then 1 else if 84 * 2 + q.val < 252 then 2 else 3) = 2
    rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]

private lemma flagship_valley_degree_trace_ge :
    (20916 : ℝ) ≤ ∑ i : Fin 256, ∑ j : Fin 256, flagshipValleyMatrix i j := by
  have hi_sub : ∑ p₁ : Fin 3 × Fin 84, ∑ j : Fin 256, flagshipValleyMatrix (blkIdx p₁.1 p₁.2) j ≤
      ∑ i : Fin 256, ∑ j : Fin 256, flagshipValleyMatrix i j := by
    rw [← Finset.sum_image (f := fun i => ∑ j : Fin 256, flagshipValleyMatrix i j)
      (fun _ _ _ _ h => blkIdx_inj h)]
    exact Finset.sum_le_univ_sum_of_nonneg fun i =>
      Finset.sum_nonneg fun j _ => flagshipValleyMatrix_nonneg i j
  have hblk : (20916 : ℝ) ≤
      ∑ p₁ : Fin 3 × Fin 84, ∑ j : Fin 256, flagshipValleyMatrix (blkIdx p₁.1 p₁.2) j := by
    rw [Fintype.sum_prod_type]
    have hterm : ∀ b : Fin 3, ∀ q₁ : Fin 84,
        (83 : ℝ) ≤ ∑ j : Fin 256, flagshipValleyMatrix (blkIdx b q₁) j := fun b q₁ => by
      have hj_sub : ∑ q₂ ∈ Finset.univ.erase q₁, flagshipValleyMatrix (blkIdx b q₁) (blkIdx b q₂) ≤
          ∑ j : Fin 256, flagshipValleyMatrix (blkIdx b q₁) j := by
        have hinj : ∀ x ∈ Finset.univ.erase q₁, ∀ y ∈ Finset.univ.erase q₁,
            blkIdx b x = blkIdx b y → x = y := fun x _ y _ h =>
          (Prod.ext_iff.mp (@blkIdx_inj (b, x) (b, y) h)).2
        rw [← Finset.sum_image (f := fun j => flagshipValleyMatrix (blkIdx b q₁) j) hinj]
        exact Finset.sum_le_univ_sum_of_nonneg fun j => flagshipValleyMatrix_nonneg _ j
      have h1 : ∑ q₂ ∈ Finset.univ.erase q₁, flagshipValleyMatrix (blkIdx b q₁) (blkIdx b q₂) = 83 := by
        have hpt : ∀ q₂ ∈ Finset.univ.erase q₁,
            flagshipValleyMatrix (blkIdx b q₁) (blkIdx b q₂) = 1 := fun q₂ hq₂ => by
          have hq_ne : q₁ ≠ q₂ := (Finset.mem_erase.mp hq₂).1.symm
          have hne : blkIdx b q₁ ≠ blkIdx b q₂ := fun h =>
            hq_ne (Prod.ext_iff.mp (@blkIdx_inj (b, q₁) (b, q₂) h)).2
          rw [flagshipValleyMatrix_cluster_eq, ite_eq_right hne,
            ite_eq_left ((flagshipPart_blkIdx b q₁).trans (flagshipPart_blkIdx b q₂).symm)]
        rw [Finset.sum_congr rfl hpt, Finset.sum_const,
          Finset.card_erase_of_mem (Finset.mem_univ q₁), Finset.card_univ, Fintype.card_fin]
        norm_num
      linarith
    calc (20916 : ℝ) = ∑ _b : Fin 3, ∑ _q₁ : Fin 84, (83 : ℝ) := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; norm_num
      _ ≤ ∑ b : Fin 3, ∑ q₁ : Fin 84, ∑ j : Fin 256, flagshipValleyMatrix (blkIdx b q₁) j :=
          Finset.sum_le_sum fun b _ => Finset.sum_le_sum fun q₁ _ => hterm b q₁
  exact hblk.trans hi_sub

private lemma flagshipPart_filter_card_le (k : Fin 4) :
    (Finset.univ.filter fun j : Fin 256 => flagshipPart j = k).card ≤ 84 := by
  have hsub : ∀ a b : ℕ, b ≤ 256 → b - a ≤ 84 →
      (Finset.univ.filter fun j : Fin 256 => a ≤ j.val ∧ j.val < b).card ≤ 84 := fun a b hb hba => by
    rw [show (Finset.univ.filter fun j : Fin 256 => a ≤ j.val ∧ j.val < b).card =
        (Finset.Ico a b).card from Finset.card_bij (fun j _ => j.val)
          (fun j hj => Finset.mem_Ico.mpr (Finset.mem_filter.mp hj).2) (fun _ _ _ _ h => Fin.ext h)
          (fun m hm => ⟨⟨m, lt_of_lt_of_le (Finset.mem_Ico.mp hm).2 hb⟩,
            Finset.mem_filter.mpr ⟨Finset.mem_univ _, Finset.mem_Ico.mp hm⟩, rfl⟩), Nat.card_Ico]
    exact hba
  fin_cases k
  · refine (le_of_eq (congrArg Finset.card ?_)).trans (hsub 0 84 (by omega) (by omega))
    ext j; have := j.isLt; simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    unfold flagshipPart; split_ifs <;> simp <;> omega
  · refine (le_of_eq (congrArg Finset.card ?_)).trans (hsub 84 168 (by omega) (by omega))
    ext j; have := j.isLt; simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    unfold flagshipPart; split_ifs <;> simp <;> omega
  · refine (le_of_eq (congrArg Finset.card ?_)).trans (hsub 168 252 (by omega) (by omega))
    ext j; have := j.isLt; simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    unfold flagshipPart; split_ifs <;> simp <;> omega
  · refine (le_of_eq (congrArg Finset.card ?_)).trans (hsub 252 256 (by omega) (by omega))
    ext j; have := j.isLt; simp only [Finset.mem_filter, Finset.mem_univ, true_and]
    unfold flagshipPart; split_ifs <;> simp <;> omega

private lemma flagship_valley_degree_trace_le :
    ∑ i : Fin 256, ∑ j : Fin 256, flagshipValleyMatrix i j ≤ (22528 : ℝ) := by
  have hpt : ∀ i j : Fin 256,
      flagshipValleyMatrix i j ≤ (if flagshipPart j = flagshipPart i then (1 : ℝ) else 0) + 1 / 64 :=
    fun i j => by
      rw [flagshipValleyMatrix_cluster_eq]
      by_cases hij : i = j
      · subst hij; simp; norm_num
      · by_cases hp : flagshipPart i = flagshipPart j
        · rw [ite_eq_right hij, ite_eq_left hp, ite_eq_left hp.symm]; norm_num
        · have hp' : flagshipPart j ≠ flagshipPart i := fun h => hp h.symm
          rw [ite_eq_right hij, ite_eq_right hp, ite_eq_right hp']; norm_num
  have hrow : ∀ i : Fin 256, ∑ j : Fin 256, flagshipValleyMatrix i j ≤ 88 := fun i => by
    calc ∑ j : Fin 256, flagshipValleyMatrix i j
        ≤ ∑ j : Fin 256, ((if flagshipPart j = flagshipPart i then (1 : ℝ) else 0) + 1 / 64) :=
          Finset.sum_le_sum fun j _ => hpt i j
      _ = ((Finset.univ.filter fun j : Fin 256 => flagshipPart j = flagshipPart i).card : ℝ) + 4 := by
          rw [Finset.sum_add_distrib, ← Finset.sum_filter, Finset.sum_const, Finset.sum_const,
            Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, nsmul_eq_mul]
          norm_num
      _ ≤ 84 + 4 := by
          have hcard : ((Finset.univ.filter fun j : Fin 256 => flagshipPart j = flagshipPart i).card : ℝ) ≤ 84 := by
            exact_mod_cast flagshipPart_filter_card_le (flagshipPart i)
          linarith
      _ = 88 := by norm_num
  calc ∑ i : Fin 256, ∑ j : Fin 256, flagshipValleyMatrix i j
      ≤ ∑ _i : Fin 256, (88 : ℝ) := Finset.sum_le_sum fun i _ => hrow i
    _ = 22528 := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; norm_num

private lemma flagship_natural_lap_trace_le :
    ∑ i : Fin 256, ∑ j : Fin 256,
        (if flagshipY i = flagshipY j then 0 else flagshipValleyMatrix i j) ≤ (1024 : ℝ) := by
  have hpt : ∀ i j : Fin 256,
      (if flagshipY i = flagshipY j then 0 else flagshipValleyMatrix i j) ≤ (1 / 64 : ℝ) := by
    intro i j
    by_cases hp : flagshipPart i = flagshipPart j
    · have hy : flagshipY i = flagshipY j := by unfold flagshipY; rw [hp]
      rw [ite_eq_left hy]; norm_num
    · have hne : i ≠ j := fun h => hp (by rw [h])
      rw [flagshipValleyMatrix_cluster_eq, ite_eq_right hne, ite_eq_right hp]
      split_ifs <;> norm_num
  calc ∑ i : Fin 256, ∑ j : Fin 256,
          (if flagshipY i = flagshipY j then 0 else flagshipValleyMatrix i j)
      ≤ ∑ _i : Fin 256, ∑ _j : Fin 256, (1 / 64 : ℝ) :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hpt i j
    _ = 1024 := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; norm_num

private def shufCellIdx (b : Fin 3) (k : Fin 28) (r : Fin 3) : Fin 256 :=
  ⟨84 * b.val + 3 * k.val + r.val, by omega⟩

private lemma shufCellIdx_inj :
    Function.Injective (fun p : Fin 3 × Fin 28 × Fin 3 => shufCellIdx p.1 p.2.1 p.2.2) := by
  intro p₁ p₂ h
  have hv := congrArg Fin.val h
  dsimp [shufCellIdx] at hv
  exact Prod.ext (Fin.ext (by omega)) (Prod.ext (Fin.ext (by omega)) (Fin.ext (by omega)))

private lemma flagshipPart_shufCellIdx (b : Fin 3) (k : Fin 28) (r : Fin 3) :
    flagshipPart (shufCellIdx b k r) = b.castSucc := by
  have hk := k.isLt; have hr := r.isLt
  have heq : shufCellIdx b k r = blkIdx b ⟨3 * k.val + r.val, by omega⟩ :=
    Fin.ext (by dsimp [shufCellIdx, blkIdx]; ring)
  rw [heq]
  exact flagshipPart_blkIdx b _

private lemma mod3_shufCellIdx (b : Fin 3) (k : Fin 28) (r : Fin 3) :
    (shufCellIdx b k r).val % 3 = r.val := by
  dsimp [shufCellIdx]
  have h1 : 84 * b.val + 3 * k.val + r.val = r.val + 3 * (28 * b.val + k.val) := by ring
  rw [h1, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt r.isLt]

private lemma flagship_shuffled_lap_trace_ge :
    (14112 : ℝ) ≤ ∑ i : Fin 256, ∑ j : Fin 256,
      (if i.val % 3 = j.val % 3 then 0 else flagshipValleyMatrix i j) := by
  let f : Fin 3 × Fin 28 × Fin 3 → Fin 256 := fun p => shufCellIdx p.1 p.2.1 p.2.2
  have hf_nn : ∀ i j : Fin 256,
      0 ≤ if i.val % 3 = j.val % 3 then 0 else flagshipValleyMatrix i j := fun i j => by
    split_ifs <;> [exact le_rfl; exact flagshipValleyMatrix_nonneg i j]
  have hi_sub :
      ∑ p₁ : Fin 3 × Fin 28 × Fin 3, ∑ j : Fin 256,
          (if (f p₁).val % 3 = j.val % 3 then 0 else flagshipValleyMatrix (f p₁) j) ≤
        ∑ i : Fin 256, ∑ j : Fin 256,
          (if i.val % 3 = j.val % 3 then 0 else flagshipValleyMatrix i j) := by
    rw [← Finset.sum_image (f := fun i => ∑ j : Fin 256,
          if i.val % 3 = j.val % 3 then 0 else flagshipValleyMatrix i j)
      (fun _ _ _ _ h => shufCellIdx_inj h)]
    exact Finset.sum_le_univ_sum_of_nonneg fun i => Finset.sum_nonneg fun j _ => hf_nn i j
  have hblk : (14112 : ℝ) ≤
      ∑ p₁ : Fin 3 × Fin 28 × Fin 3, ∑ j : Fin 256,
        (if (f p₁).val % 3 = j.val % 3 then 0 else flagshipValleyMatrix (f p₁) j) := by
    rw [Fintype.sum_prod_type]
    simp_rw [Fintype.sum_prod_type]
    have hterm : ∀ b : Fin 3, ∀ k₁ : Fin 28, ∀ r₁ : Fin 3,
        (56 : ℝ) ≤ ∑ j : Fin 256,
          (if (shufCellIdx b k₁ r₁).val % 3 = j.val % 3 then 0
           else flagshipValleyMatrix (shufCellIdx b k₁ r₁) j) := fun b k₁ r₁ => by
      let g : Fin 28 × Fin 3 → Fin 256 := fun p => shufCellIdx b p.1 p.2
      have hg_inj : Function.Injective g := fun x y h =>
        (Prod.ext_iff.mp (@shufCellIdx_inj (b, x) (b, y) h)).2
      have hj_sub :
          ∑ p₂ : Fin 28 × Fin 3,
              (if (shufCellIdx b k₁ r₁).val % 3 = (g p₂).val % 3 then 0
               else flagshipValleyMatrix (shufCellIdx b k₁ r₁) (g p₂)) ≤
            ∑ j : Fin 256,
              (if (shufCellIdx b k₁ r₁).val % 3 = j.val % 3 then 0
               else flagshipValleyMatrix (shufCellIdx b k₁ r₁) j) := by
        rw [← Finset.sum_image (f := fun j =>
              if (shufCellIdx b k₁ r₁).val % 3 = j.val % 3 then 0
              else flagshipValleyMatrix (shufCellIdx b k₁ r₁) j)
          (fun _ _ _ _ h => hg_inj h)]
        exact Finset.sum_le_univ_sum_of_nonneg fun j => hf_nn _ j
      have hsub2 : (56 : ℝ) ≤ ∑ p₂ : Fin 28 × Fin 3,
          (if (shufCellIdx b k₁ r₁).val % 3 = (g p₂).val % 3 then 0
           else flagshipValleyMatrix (shufCellIdx b k₁ r₁) (g p₂)) := by
        rw [Fintype.sum_prod_type]
        have hk2 : ∀ k₂ : Fin 28, (2 : ℝ) ≤ ∑ r₂ : Fin 3,
            (if (shufCellIdx b k₁ r₁).val % 3 = (shufCellIdx b k₂ r₂).val % 3 then 0
             else flagshipValleyMatrix (shufCellIdx b k₁ r₁) (shufCellIdx b k₂ r₂)) := fun k₂ => by
          have hr_sub : ∑ r₂ ∈ Finset.univ.erase r₁,
              (if (shufCellIdx b k₁ r₁).val % 3 = (shufCellIdx b k₂ r₂).val % 3 then 0
               else flagshipValleyMatrix (shufCellIdx b k₁ r₁) (shufCellIdx b k₂ r₂)) ≤
              ∑ r₂ : Fin 3,
                (if (shufCellIdx b k₁ r₁).val % 3 = (shufCellIdx b k₂ r₂).val % 3 then 0
                 else flagshipValleyMatrix (shufCellIdx b k₁ r₁) (shufCellIdx b k₂ r₂)) :=
            Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun r₂ _ _ => hf_nn _ _
          have hr_eq : ∑ r₂ ∈ Finset.univ.erase r₁,
              (if (shufCellIdx b k₁ r₁).val % 3 = (shufCellIdx b k₂ r₂).val % 3 then 0
               else flagshipValleyMatrix (shufCellIdx b k₁ r₁) (shufCellIdx b k₂ r₂)) = 2 := by
            have hpt : ∀ r₂ ∈ Finset.univ.erase r₁,
                (if (shufCellIdx b k₁ r₁).val % 3 = (shufCellIdx b k₂ r₂).val % 3 then 0
                 else flagshipValleyMatrix (shufCellIdx b k₁ r₁) (shufCellIdx b k₂ r₂)) = 1 :=
              fun r₂ hr₂ => by
                have hr_ne : r₁ ≠ r₂ := (Finset.mem_erase.mp hr₂).1.symm
                have hmod_ne : (shufCellIdx b k₁ r₁).val % 3 ≠ (shufCellIdx b k₂ r₂).val % 3 := by
                  rw [mod3_shufCellIdx, mod3_shufCellIdx]
                  exact fun h => hr_ne (Fin.ext h)
                have hidx_ne : shufCellIdx b k₁ r₁ ≠ shufCellIdx b k₂ r₂ := fun h => by
                  rw [h] at hmod_ne; exact hmod_ne rfl
                rw [ite_eq_right hmod_ne, flagshipValleyMatrix_cluster_eq, ite_eq_right hidx_ne,
                  ite_eq_left ((flagshipPart_shufCellIdx b k₁ r₁).trans
                    (flagshipPart_shufCellIdx b k₂ r₂).symm)]
            rw [Finset.sum_congr rfl hpt, Finset.sum_const,
              Finset.card_erase_of_mem (Finset.mem_univ r₁), Finset.card_univ, Fintype.card_fin]
            norm_num
          linarith
        calc (56 : ℝ) = ∑ _k₂ : Fin 28, (2 : ℝ) := by
              simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; norm_num
          _ ≤ ∑ k₂ : Fin 28, ∑ r₂ : Fin 3, _ := Finset.sum_le_sum fun k₂ _ => hk2 k₂
      exact hsub2.trans hj_sub
    calc (14112 : ℝ) = ∑ _b : Fin 3, ∑ _k₁ : Fin 28, ∑ _r₁ : Fin 3, (56 : ℝ) := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; norm_num
      _ ≤ ∑ b : Fin 3, ∑ k₁ : Fin 28, ∑ r₁ : Fin 3, ∑ j : Fin 256,
            (if (shufCellIdx b k₁ r₁).val % 3 = j.val % 3 then 0
             else flagshipValleyMatrix (shufCellIdx b k₁ r₁) j) :=
          Finset.sum_le_sum fun b _ => Finset.sum_le_sum fun k₁ _ =>
            Finset.sum_le_sum fun r₁ _ => hterm b k₁ r₁
  exact hblk.trans hi_sub

/-- **Normalized Dirichlet Energy Separation on the Label-Free Valley Graph**:
For the purely input-metric matrix `flagshipValleyMatrix`:
1. Natural hierarchical labels have small energy `E_hat(Y_nat) < 1 / 8` (`≤ 1024 / 20916`),
2. Balanced cross-valley shuffled labels have high energy `1 / 2 < E_hat(Y_shuf)` (`14112 / 22528 ≤`),
3. Strictly `E_hat(Y_nat) < E_hat(Y_shuf)`. -/
theorem flagship_valleyGraph_dirichlet_energy_separation :
    Paper.Ch4.normalizedDirichletEnergy flagshipValleyMatrix flagshipNaturalOneHotY < 1 / 8 ∧
    (1 / 2 : ℝ) < Paper.Ch4.normalizedDirichletEnergy flagshipValleyMatrix flagshipShuffledOneHotY ∧
    Paper.Ch4.normalizedDirichletEnergy flagshipValleyMatrix flagshipNaturalOneHotY <
      Paper.Ch4.normalizedDirichletEnergy flagshipValleyMatrix flagshipShuffledOneHotY := by
  let yShuf : Fin 256 → Fin 3 := fun i => ⟨i.val % 3, Nat.mod_lt _ (by decide)⟩
  have hnat_eq : flagshipNaturalOneHotY = oneHotMat flagshipY := rfl
  have hshuf_eq : flagshipShuffledOneHotY = oneHotMat yShuf := by
    ext i c
    dsimp [flagshipShuffledOneHotY, oneHotMat, yShuf]
    simp only [Fin.ext_iff]
  have hdeg_pos : 0 < ∑ i : Fin 256, ∑ j : Fin 256, flagshipValleyMatrix i j :=
    lt_of_lt_of_le (by norm_num) flagship_valley_degree_trace_ge
  have hnat_lt :
      Paper.Ch4.normalizedDirichletEnergy flagshipValleyMatrix flagshipNaturalOneHotY < 1 / 8 := by
    unfold Paper.Ch4.normalizedDirichletEnergy
    rw [hnat_eq, trace_laplacian_oneHot, trace_degree_oneHot, div_lt_iff₀ hdeg_pos]
    linarith [flagship_natural_lap_trace_le, flagship_valley_degree_trace_ge]
  have hshuf_gt :
      (1 / 2 : ℝ) < Paper.Ch4.normalizedDirichletEnergy flagshipValleyMatrix flagshipShuffledOneHotY := by
    unfold Paper.Ch4.normalizedDirichletEnergy
    rw [hshuf_eq, trace_laplacian_oneHot, trace_degree_oneHot, lt_div_iff₀ hdeg_pos]
    have hmod : ∀ i j : Fin 256,
        (if yShuf i = yShuf j then 0 else flagshipValleyMatrix i j) =
          if i.val % 3 = j.val % 3 then 0 else flagshipValleyMatrix i j := fun i j => by
      have hiff : yShuf i = yShuf j ↔ i.val % 3 = j.val % 3 := by
        dsimp [yShuf]; exact Fin.ext_iff
      simp only [hiff]
    simp_rw [hmod]
    linarith [flagship_shuffled_lap_trace_ge, flagship_valley_degree_trace_le]
  exact ⟨hnat_lt, hshuf_gt, lt_trans hnat_lt (lt_trans (by norm_num) hshuf_gt)⟩

end
end
end Paper.Witnesses.FlagshipTwoStageReLU
