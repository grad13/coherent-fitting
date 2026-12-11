module

public import Paper.Math.Core.Primitives
public import Paper.Math.Poincare.GraphDirichletPoincare
public import Paper.Math.VanillaBounds.SubsetMarginAndSlices
public import Paper.Math.VanillaBounds.SubspaceGeometry
public import Paper.Math.Splitting.MinibatchDoubleSuppression
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.Algebra.ClusterPoolSums — Prototype-Cluster Reductions & Complete-Graph Poincaré

Reusable algebra and spectral-gap helpers for prototype-replicated finite datasets (e.g. `n = 64`
partitioned into `m` clusters via `proto : Fin n → Fin m`), reducing sums over `Fin n`, `vecMean`,
`weightedVecDirichlet`, `vanillaSubsetMargin`, and `finitePoolBatchProb` directly to sums over
`Fin m` without `fin_cases` on `Fin n`. Also defines `NonDegenerateWitnessGate` and
`NonDegenerateTwoStageSplitGate` encoding the quantitative macro witness gates.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 1: Prototype-Cluster Sum Reductions (Zero `fin_cases` on `Fin n`) -/

/-- Exact cluster cardinality `|{u : Fin n | proto u = p}|` for prototype `p : Fin m`. -/
def clusterCount {n m : ℕ} (proto : Fin n → Fin m) (p : Fin m) : ℕ :=
  (Finset.univ.filter (fun u : Fin n => proto u = p)).card

/-- Subset sum reduction along a prototype map `proto : Fin n → Fin m` in any `AddCommMonoid`. -/
lemma sum_comp_proto_on {n m : ℕ} {M : Type*} [AddCommMonoid M]
    (S : Finset (Fin n)) (proto : Fin n → Fin m) (f : Fin m → M) :
    ∑ u ∈ S, f (proto u) =
      ∑ p : Fin m, (S.filter (fun u => proto u = p)).card • f p := by
  have h1 : ∀ u ∈ S, f (proto u) = ∑ p : Fin m, if proto u = p then f p else 0 := fun u _ => by
    rw [Finset.sum_ite_eq]
    simp
  rw [Finset.sum_congr rfl h1, Finset.sum_comm]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [← Finset.sum_filter, Finset.sum_const]

/-- Real-valued full-pool sum reduction `∑ u : Fin n, f (proto u) = ∑ p : Fin m, c_p * f p`. -/
lemma sum_comp_proto {n m : ℕ} (proto : Fin n → Fin m) (f : Fin m → ℝ) :
    ∑ u : Fin n, f (proto u) =
      ∑ p : Fin m, ((Finset.univ.filter (fun u : Fin n => proto u = p)).card : ℝ) * f p := by
  rw [sum_comp_proto_on Finset.univ proto f]
  refine Finset.sum_congr rfl fun p _ => nsmul_eq_mul _ _

/-- Vector-valued full-pool sum reduction in any `ℝ`-module. -/
lemma sum_comp_proto_smul {n m : ℕ} {E : Type*} [AddCommMonoid E] [Module ℝ E]
    (proto : Fin n → Fin m) (f : Fin m → E) :
    ∑ u : Fin n, f (proto u) =
      ∑ p : Fin m, ((Finset.univ.filter (fun u : Fin n => proto u = p)).card : ℝ) • f p := by
  rw [sum_comp_proto_on Finset.univ proto f]
  refine Finset.sum_congr rfl fun p _ => (Nat.cast_smul_eq_nsmul ℝ _ _).symm

/-- Uniform-pool `vecMean` reduction along `proto : Fin n → Fin m`. -/
lemma vecMean_uniform_comp_proto {n m P : ℕ}
    (proto : Fin n → Fin m) (g : Fin m → EuclideanSpace ℝ (Fin P)) :
    vecMean (uniformPoolProb n) (fun u => g (proto u)) =
      (n : ℝ)⁻¹ •
        ∑ p : Fin m, ((Finset.univ.filter (fun u : Fin n => proto u = p)).card : ℝ) • g p := by
  unfold vecMean uniformPoolProb
  rw [← Finset.smul_sum, sum_comp_proto_smul proto g]

/-- Subset-averaged multiclass logit margin reduction along `proto : Fin n → Fin m`. -/
lemma vanillaSubsetMargin_comp_proto (setting : VanillaSetting) {m : ℕ}
    (S : Finset (Fin setting.data.n_samples))
    (proto : Fin setting.data.n_samples → Fin m)
    (X_proto : Fin m → Fin (setting.model.widths 0) → ℝ)
    (hX : ∀ u ∈ S, setting.data.X u = X_proto (proto u))
    (c_pos c_neg : Fin (setting.model.widths (Fin.last (setting.model.depth + 1))))
    (θ : VanillaParams setting.model) :
    vanillaSubsetMargin setting S c_pos c_neg θ =
      (∑ p : Fin m,
        ((S.filter (fun u => proto u = p)).card : ℝ) *
          (vanillaLogits setting.model θ (X_proto p) c_pos -
            vanillaLogits setting.model θ (X_proto p) c_neg)) / (S.card : ℝ) := by
  unfold vanillaSubsetMargin
  have hcongr :
      ∑ u ∈ S,
          (vanillaLogits setting.model θ (setting.data.X u) c_pos -
            vanillaLogits setting.model θ (setting.data.X u) c_neg) =
        ∑ u ∈ S,
          (vanillaLogits setting.model θ (X_proto (proto u)) c_pos -
            vanillaLogits setting.model θ (X_proto (proto u)) c_neg) :=
    Finset.sum_congr rfl fun u hu => by rw [hX u hu]
  rw [hcongr, sum_comp_proto_on S proto
    (fun p =>
      vanillaLogits setting.model θ (X_proto p) c_pos -
        vanillaLogits setting.model θ (X_proto p) c_neg)]
  refine congrArg (· / (S.card : ℝ)) ?_
  refine Finset.sum_congr rfl fun p _ => nsmul_eq_mul _ _

/-- Double-sum reduction along `proto : Fin n → Fin m` for pairwise kernels `F (proto i) (proto j)`. -/
lemma sum_pair_comp_proto {n m : ℕ}
    (proto : Fin n → Fin m) (F : Fin m → Fin m → ℝ) :
    ∑ i : Fin n, ∑ j : Fin n, F (proto i) (proto j) =
      ∑ p : Fin m, ∑ q : Fin m,
        ((Finset.univ.filter (fun u : Fin n => proto u = p)).card : ℝ) *
        ((Finset.univ.filter (fun u : Fin n => proto u = q)).card : ℝ) * F p q := by
  have hinner : ∀ i : Fin n,
      ∑ j : Fin n, F (proto i) (proto j) =
        ∑ q : Fin m,
          ((Finset.univ.filter (fun u : Fin n => proto u = q)).card : ℝ) * F (proto i) q :=
    fun i => sum_comp_proto proto (fun q => F (proto i) q)
  simp_rw [hinner]
  rw [sum_comp_proto proto (fun p =>
    ∑ q : Fin m,
      ((Finset.univ.filter (fun u : Fin n => proto u = q)).card : ℝ) * F p q)]
  refine Finset.sum_congr rfl fun p _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun q _ => by ring

/-- Vector Dirichlet energy reduction for cluster-constant weights `W i j = W_proto (proto i) (proto j)`. -/
lemma weightedVecDirichlet_comp_proto {E : Type*} [NormedAddCommGroup E]
    {n m : ℕ} (proto : Fin n → Fin m)
    (W_proto : Fin m → Fin m → ℝ) (g_proto : Fin m → E) :
    Paper.Ch4.weightedVecDirichlet
        (Matrix.of fun i j : Fin n => W_proto (proto i) (proto j))
        (fun u => g_proto (proto u)) =
      (1 / 2 : ℝ) * ∑ p : Fin m, ∑ q : Fin m,
        ((Finset.univ.filter (fun u : Fin n => proto u = p)).card : ℝ) *
        ((Finset.univ.filter (fun u : Fin n => proto u = q)).card : ℝ) *
          (W_proto p q * ‖g_proto p - g_proto q‖ ^ 2) := by
  unfold Paper.Ch4.weightedVecDirichlet
  refine congrArg ((1 / 2 : ℝ) * ·) ?_
  exact sum_pair_comp_proto proto (fun p q => W_proto p q * ‖g_proto p - g_proto q‖ ^ 2)

/-! ## Section 2: Complete-Graph Affinity Matrix, Dirichlet Reduction & Exact Spectral Gap `n²` -/

/-- Unweighted complete-graph affinity matrix `W i j = if i = j then 0 else 1` on `Fin n`. -/
def completeGraphMatrix (n : ℕ) : Matrix (Fin n) (Fin n) ℝ :=
  Matrix.of fun i j => if i = j then 0 else 1

lemma completeGraphMatrix_sym (n : ℕ) :
    (completeGraphMatrix n)ᵀ = completeGraphMatrix n := by
  ext i j
  simp [completeGraphMatrix, eq_comm]

/-- Complete-graph vector Dirichlet energy reduces cleanly to an `m × m` prototype sum
(since diagonal terms `i = j` satisfy `‖g_i - g_i‖² = 0`). -/
lemma weightedVecDirichlet_completeGraph_comp_proto {E : Type*} [NormedAddCommGroup E]
    {n m : ℕ} (proto : Fin n → Fin m) (g_proto : Fin m → E) :
    Paper.Ch4.weightedVecDirichlet (completeGraphMatrix n) (fun u => g_proto (proto u)) =
      (1 / 2 : ℝ) * ∑ p : Fin m, ∑ q : Fin m,
        ((Finset.univ.filter (fun u : Fin n => proto u = p)).card : ℝ) *
        ((Finset.univ.filter (fun u : Fin n => proto u = q)).card : ℝ) *
          ‖g_proto p - g_proto q‖ ^ 2 := by
  unfold Paper.Ch4.weightedVecDirichlet
  refine congrArg ((1 / 2 : ℝ) * ·) ?_
  have hdrop : ∀ i j : Fin n,
      completeGraphMatrix n i j * ‖g_proto (proto i) - g_proto (proto j)‖ ^ 2 =
        ‖g_proto (proto i) - g_proto (proto j)‖ ^ 2 := fun i j => by
    dsimp only [completeGraphMatrix, Matrix.of_apply]
    split_ifs with h
    · subst h; simp
    · rw [one_mul]
  simp_rw [hdrop]
  exact sum_pair_comp_proto proto (fun p q => ‖g_proto p - g_proto q‖ ^ 2)

/-- **Exact Complete-Graph Poincaré Spectral Gap (`lam_in = n²`)**:
For `uniformPoolProb n` (`p_i = 1 / n`) and `completeGraphMatrix n` (`W i j = 1_{i ≠ j}`),
`⟨v, ℒ_U v⟩_{L²(p)} = n * ∑ v_i² - (∑ v_i)²`, so on the mean-zero subspace `E_p[v] = 0`,
`n² * ‖v‖_{L²(p)}² = n * ∑ v_i² = ⟨v, ℒ_U v⟩_{L²(p)}` (exact equality!). -/
lemma complete_graph_spectral_gap {n : ℕ} (hn : 0 < n) :
    Paper.Ch4.MeanZeroSpectralGap
      (uniformPoolProb n)
      (Paper.Ch4.reversibleLaplacianLin (uniformPoolProb n) (completeGraphMatrix n))
      ((n : ℝ) ^ 2) := by
  intro v hv
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hn_ne : (n : ℝ) ≠ 0 := hn_pos.ne'
  have hp_pos : ∀ i : Fin n, 0 < uniformPoolProb n i := fun _ => by
    dsimp [uniformPoolProb]; exact inv_pos.mpr hn_pos
  have hquad := (Paper.Ch4.reversibleLaplacian_dirichlet_identity
    (uniformPoolProb n) hp_pos (completeGraphMatrix n) (completeGraphMatrix_sym n)).2.2.2 v
  rw [hquad]
  have hsum_v : ∑ i : Fin n, v i = 0 := by
    unfold expect uniformPoolProb at hv
    rw [← Finset.mul_sum] at hv
    exact (mul_eq_zero.mp hv).resolve_left (inv_ne_zero hn_ne)
  have hdir : Paper.Ch4.weightedDirichletForm (completeGraphMatrix n) v =
      (n : ℝ) * ∑ i : Fin n, v i ^ 2 := by
    unfold Paper.Ch4.weightedDirichletForm
    have hdrop : ∀ i j : Fin n,
        completeGraphMatrix n i j * (v i - v j) ^ 2 =
          v i ^ 2 - 2 * (v i * v j) + v j ^ 2 := fun i j => by
      dsimp only [completeGraphMatrix, Matrix.of_apply]
      split_ifs with h
      · subst h; ring
      · ring
    simp_rw [hdrop, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    have h1 : ∑ i : Fin n, ∑ _j : Fin n, v i ^ 2 = (n : ℝ) * ∑ i : Fin n, v i ^ 2 := by
      simp_rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      rw [← Finset.mul_sum]
    have h3 : ∑ _i : Fin n, ∑ j : Fin n, v j ^ 2 = (n : ℝ) * ∑ j : Fin n, v j ^ 2 := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [h1, hsum_v, h3]
    simp only [mul_zero, Finset.sum_const_zero, sub_zero]
    ring
  have hl2 : Paper.Ch4.l2NormSq (uniformPoolProb n) v = (n : ℝ)⁻¹ * ∑ i : Fin n, v i ^ 2 := by
    unfold Paper.Ch4.l2NormSq Paper.Ch4.l2Inner uniformPoolProb
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring
  rw [hdir, hl2]
  have heq : (n : ℝ) ^ 2 * ((n : ℝ)⁻¹ * ∑ i : Fin n, v i ^ 2) =
      (n : ℝ) * ∑ i : Fin n, v i ^ 2 := by
    field_simp [hn_ne]
  exact heq.le

/-! ## Section 3: Finite-Pool Mini-Batch Probability Helpers -/

lemma finitePoolBatchProb_nonneg (n m : ℕ) (B : Fin m → Fin n) :
    0 ≤ Paper.Ch5.finitePoolBatchProb n m B := by
  unfold Paper.Ch5.finitePoolBatchProb
  positivity

lemma finitePoolBatchProb_sum_univ {n m : ℕ} (hn : 0 < n) :
    ∑ B : Fin m → Fin n, Paper.Ch5.finitePoolBatchProb n m B = 1 := by
  unfold Paper.Ch5.finitePoolBatchProb
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin,
    nsmul_eq_mul, Nat.cast_pow]
  have hn_ne : (n : ℝ) ≠ 0 := (Nat.cast_pos.mpr hn).ne'
  exact mul_inv_cancel₀ (pow_ne_zero m hn_ne)

/-! ## Section 4: Quantitative Macro Non-Degenerate Witness Gates (§4) -/

/-- **Quantitative Non-Degenerate Witness Gate (`NonDegenerateWitnessGate`)**:
Machine-checked quantitative bounds ruling out microscopic step sizes (`η < 10⁻³`),
vanishing margin progress (`Δγ < 1/10`), inflated tubes (`10 * δ_tube > R_par`),
single-sample batches (`batchSize < 2`), empty noisy pools, and tiny datasets (`n < 16`). -/
structure NonDegenerateWitnessGate {K : ℕ}
    (η R_par γ₀ : ℝ) (batchSize n_samples : ℕ)
    (δ_tube : Fin (K + 1) → ℝ)
    (initStageMargin : Fin K → ℝ)
    (noisyPool : Finset (Fin n_samples)) : Prop where
  hη_macro : (1 / 1000 : ℝ) ≤ η
  hΔγ_macro : ∀ s : Fin K, (1 / 10 : ℝ) ≤ γ₀ - initStageMargin s
  hδ_tube_thin : ∀ s : Fin (K + 1), 0 < δ_tube s ∧ 10 * δ_tube s ≤ R_par
  hbatch_ge2 : 2 ≤ batchSize
  hnoisy_nonempty : noisyPool.Nonempty
  hn_samples_ge16 : 16 ≤ n_samples

/-- **Two-Stage Coarse/Fine Orthogonal Split Gate (`NonDegenerateTwoStageSplitGate`)**:
For `K = 2` witnesses, verifies nontrivial orthogonal coarse readout `u_coarse 0 ≠ 0`
and fine sibling split direction `Δv 0 ≠ 0` with `⟪u_coarse 0, Δv 0⟫ = 0`. -/
structure NonDegenerateTwoStageSplitGate {V : Type*}
    [NormedAddCommGroup V] [InnerProductSpace ℝ V]
    (u_coarse Δv : Fin 2 → V) : Prop where
  hu_coarse_ne : u_coarse 0 ≠ 0
  hΔv_ne : Δv 0 ≠ 0
  horth : inner ℝ (u_coarse 0) (Δv 0) = 0

end
end
end Paper.CoherentFitting
