module

public import Paper.Math.Splitting.MinibatchDoubleSuppression
public import Paper.Math.VanillaBounds.CorridorSupDefs
import Mathlib.Tactic

/-!
# Paper.Derived.PoolMeanExpectation — Exact Finite-Pool Mini-Batch Expectations

Proves exact finite-pool expectation identities on `Ω = Fin batchSize → Fin n_samples` under
`Paper.Ch5.finitePoolBatchProb`:
1. `vanillaEuclidPoolCEGrad` and `expect_vanillaEuclidMiniBatchCEGrad_eq_pool`;
2. `expect_inner_neg_miniBatchGrad_eq_pool` (linearized directional expectation);
3. `vanillaFirstLayerUnitPoolGrad` and `expect_firstLayerUnitGrad_eq_pool`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open Paper.Ch5
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

private lemma piLp_sum_apply {ι κ : Type*} [Fintype ι] (s : Finset κ)
    (f : κ → EuclideanSpace ℝ ι) (i : ι) :
    (∑ k ∈ s, f k) i = ∑ k ∈ s, f k i := by
  induction s using Finset.cons_induction with
  | empty => simp
  | cons a s _ ih => rw [Finset.sum_cons, PiLp.add_apply, ih, Finset.sum_cons]

/-- General finite-pool coordinate expectation identity for uniform i.i.d. mini-batch averages:
`E_{B ~ Unif((Fin n)^m)}[(1 / m) • ∑ r, f (B r)] = (1 / n) • ∑ u, f u` for all `n > 0`, `m ≥ 1`. -/
lemma expect_finitePool_batch_avg {n m : ℕ} (hn : 0 < n) (hm : 1 ≤ m)
    {F : Type*} [AddCommGroup F] [Module ℝ F] (f : Fin n → F) :
    ∑ B : (Fin m → Fin n),
      finitePoolBatchProb n m B • ((m : ℝ)⁻¹ • ∑ r : Fin m, f (B r)) =
      (n : ℝ)⁻¹ • ∑ u : Fin n, f u := by
  have hslot : ∀ r : Fin m,
      ∑ B : (Fin m → Fin n), f (B r) = ((n : ℝ) ^ (m - 1)) • ∑ u : Fin n, f u := by
    intro r
    let e : (Fin m → Fin n) ≃ Fin n × ({j : Fin m // j ≠ r} → Fin n) :=
      { toFun := fun B => (B r, fun j => B j.val)
        invFun := fun p j => if h : j = r then p.1 else p.2 ⟨j, h⟩
        left_inv := fun B => by
          funext j
          by_cases h : j = r
          · subst h; simp
          · simp [h]
        right_inv := fun p => by
          ext
          · simp
          · rename_i j
            simp [j.property] }
    rw [← Equiv.sum_comp e.symm (fun B => f (B r))]
    have hcongr : (∑ p : Fin n × ({j : Fin m // j ≠ r} → Fin n), f (e.symm p r)) =
        ∑ p : Fin n × ({j : Fin m // j ≠ r} → Fin n), f p.1 := by
      refine Finset.sum_congr rfl fun p _ => ?_
      simp [e]
    rw [hcongr, Fintype.sum_prod_type]
    have hinner : ∀ u : Fin n,
        (∑ _q : ({j : Fin m // j ≠ r} → Fin n), f u) = ((n : ℝ) ^ (m - 1)) • f u := by
      intro u
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fun, Fintype.card_subtype_compl,
        Fintype.card_fin, Fintype.card_fin, Fintype.card_unique,
        ← Nat.cast_smul_eq_nsmul ℝ, Nat.cast_pow]
    simp_rw [hinner, ← Finset.smul_sum]
  calc ∑ B : (Fin m → Fin n),
        finitePoolBatchProb n m B • ((m : ℝ)⁻¹ • ∑ r : Fin m, f (B r))
      = ∑ B : (Fin m → Fin n),
          (((n : ℝ) ^ m)⁻¹ * (m : ℝ)⁻¹) • ∑ r : Fin m, f (B r) := by
        refine Finset.sum_congr rfl fun B _ => ?_
        dsimp [finitePoolBatchProb]
        rw [smul_smul]
    _ = (((n : ℝ) ^ m)⁻¹ * (m : ℝ)⁻¹) •
          ∑ B : (Fin m → Fin n), ∑ r : Fin m, f (B r) := by
        rw [← Finset.smul_sum]
    _ = (((n : ℝ) ^ m)⁻¹ * (m : ℝ)⁻¹) •
          ∑ r : Fin m, ∑ B : (Fin m → Fin n), f (B r) := by
        rw [Finset.sum_comm]
    _ = (((n : ℝ) ^ m)⁻¹ * (m : ℝ)⁻¹) •
          ∑ _r : Fin m, ((n : ℝ) ^ (m - 1)) • ∑ u : Fin n, f u := by
        congr 1
        exact Finset.sum_congr rfl fun r _ => hslot r
    _ = (((n : ℝ) ^ m)⁻¹ * (m : ℝ)⁻¹) •
          ((m : ℝ) • (((n : ℝ) ^ (m - 1)) • ∑ u : Fin n, f u)) := by
        rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, ← Nat.cast_smul_eq_nsmul ℝ]
    _ = ((((n : ℝ) ^ m)⁻¹ * (m : ℝ)⁻¹) * (m : ℝ) * (n : ℝ) ^ (m - 1)) •
          ∑ u : Fin n, f u := by
        rw [smul_smul, smul_smul]
    _ = (n : ℝ)⁻¹ • ∑ u : Fin n, f u := by
        congr 1
        have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
        have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hm)
        have hpow : (n : ℝ) ^ m = (n : ℝ) * (n : ℝ) ^ (m - 1) := by
          cases m with
          | zero => omega
          | succ m' => simp [pow_succ, mul_comm]
        have hnm1 : (n : ℝ) ^ (m - 1) ≠ 0 := (pow_pos hn_pos _).ne'
        rw [hpow]
        field_simp [hn_pos.ne', hm_pos.ne', hnm1]

/-- Exact finite-pool expectation of the mini-batch Euclidean CE gradient equals the full-pool
gradient `vanillaEuclidPoolCEGrad` for arbitrary `setting : VanillaSetting`. -/
theorem expect_vanillaEuclidMiniBatchCEGrad_eq_pool
    (setting : VanillaSetting) (v : VanillaParamSpace setting.model) :
    ∑ B : (Fin setting.opt.batchSize → Fin setting.data.n_samples),
      Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B •
        vanillaEuclidMiniBatchCEGrad setting B v =
      vanillaEuclidPoolCEGrad setting v := by
  have hn : 0 < setting.data.n_samples :=
    lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have havg : ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      vanillaEuclidMiniBatchCEGrad setting B v =
        (setting.opt.batchSize : ℝ)⁻¹ • ∑ r : Fin setting.opt.batchSize,
          vanillaParamsToEuclid
            (vanillaSampleCEGrad setting (B r) (euclidToVanillaParams v)) := by
    intro B
    ext ⟨i, s⟩
    cases s with
    | inl rc =>
      change (vanillaMiniBatchCEGrad setting B (euclidToVanillaParams v) i).W rc.1 rc.2 =
        (setting.opt.batchSize : ℝ)⁻¹ *
          (∑ r : Fin setting.opt.batchSize,
            vanillaParamsToEuclid
              (vanillaSampleCEGrad setting (B r) (euclidToVanillaParams v))) ⟨i, Sum.inl rc⟩
      rw [piLp_sum_apply]
      rfl
    | inr r =>
      change (vanillaMiniBatchCEGrad setting B (euclidToVanillaParams v) i).b r =
        (setting.opt.batchSize : ℝ)⁻¹ *
          (∑ r' : Fin setting.opt.batchSize,
            vanillaParamsToEuclid
              (vanillaSampleCEGrad setting (B r') (euclidToVanillaParams v))) ⟨i, Sum.inr r⟩
      rw [piLp_sum_apply]
      rfl
  simp_rw [havg]
  exact expect_finitePool_batch_avg hn setting.opt.hbatchSize
    (fun u => vanillaParamsToEuclid (vanillaSampleCEGrad setting u (euclidToVanillaParams v)))

/-- Exact finite-pool expectation of the directional inner product `⟨w, -g_B(v)⟩` equals
`⟨w, -g_pool(v)⟩`. -/
theorem expect_inner_neg_miniBatchGrad_eq_pool
    (setting : VanillaSetting) (w v : VanillaParamSpace setting.model) :
    ∑ B : (Fin setting.opt.batchSize → Fin setting.data.n_samples),
      Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B *
        inner ℝ w (-vanillaEuclidMiniBatchCEGrad setting B v) =
      inner ℝ w (-vanillaEuclidPoolCEGrad setting v) := by
  calc ∑ B : (Fin setting.opt.batchSize → Fin setting.data.n_samples),
        Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B *
          inner ℝ w (-vanillaEuclidMiniBatchCEGrad setting B v)
      = -∑ B : (Fin setting.opt.batchSize → Fin setting.data.n_samples),
          inner ℝ w
            (Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B •
              vanillaEuclidMiniBatchCEGrad setting B v) := by
        rw [← Finset.sum_neg_distrib]
        refine Finset.sum_congr rfl fun B _ => ?_
        rw [inner_neg_right, mul_neg, real_inner_smul_right]
    _ = -inner ℝ w
          (∑ B : (Fin setting.opt.batchSize → Fin setting.data.n_samples),
            Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B •
              vanillaEuclidMiniBatchCEGrad setting B v) := by
        rw [inner_sum]
    _ = inner ℝ w (-vanillaEuclidPoolCEGrad setting v) := by
        rw [expect_vanillaEuclidMiniBatchCEGrad_eq_pool, inner_neg_right]

/-- Exact finite-pool expectation of the first-layer unit mini-batch gradient equals the full-pool
first-layer unit gradient `vanillaFirstLayerUnitPoolGrad`. -/
theorem expect_firstLayerUnitGrad_eq_pool
    (setting : VanillaSetting) (j : Fin (setting.model.widths 1))
    (θ : VanillaParams setting.model) :
    ∑ B : (Fin setting.opt.batchSize → Fin setting.data.n_samples),
      Paper.Ch5.finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B •
        vanillaFirstLayerUnitGrad setting j B θ =
      vanillaFirstLayerUnitPoolGrad setting j θ := by
  have hn : 0 < setting.data.n_samples :=
    lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have havg : ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      vanillaFirstLayerUnitGrad setting j B θ =
        (setting.opt.batchSize : ℝ)⁻¹ • ∑ r : Fin setting.opt.batchSize,
          (WithLp.toLp 2 (fun c => (vanillaSampleCEGrad setting (B r) θ 0).W j c) :
            VanillaInputEuclid setting) := by
    intro B
    ext c
    change (vanillaMiniBatchCEGrad setting B θ 0).W j c =
      (setting.opt.batchSize : ℝ)⁻¹ *
        (∑ r : Fin setting.opt.batchSize,
          (WithLp.toLp 2 (fun c' => (vanillaSampleCEGrad setting (B r) θ 0).W j c') :
            VanillaInputEuclid setting)) c
    rw [piLp_sum_apply]
    rfl
  simp_rw [havg]
  exact expect_finitePool_batch_avg hn setting.opt.hbatchSize
    (fun u => (WithLp.toLp 2 (fun c => (vanillaSampleCEGrad setting u θ 0).W j c) :
      VanillaInputEuclid setting))

end
end
end Paper.CoherentFitting
