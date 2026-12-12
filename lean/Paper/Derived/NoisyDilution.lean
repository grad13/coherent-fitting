module

public import Paper.Math.Splitting.MinibatchDoubleSuppression
public import Paper.Math.VanillaBounds.SubspaceGeometry
public import Paper.Math.Ratchet.HoeffdingProductMeasure
import Mathlib.Tactic

/-!
# Paper.Derived.NoisyDilution — Layer-2 Derivation of `1 / n` Noisy-Label Dilution & MGF Draw-Count Tails

Promotes the `1 / n_samples` noisy-margin expected drift dilution from an assumption into a
machine-checked Layer-2 theorem derived strictly from uniform i.i.d. mini-batch sampling
(`finitePoolBatchProb`) and clean-batch non-resonance (any batch disjoint from the noisy subset
`S` yields non-positive noisy-margin increment `≤ 0`), together with finite-horizon sample draw
count MGF tail bounds (`single_batch_slot_mgf_le_exp`, `sample_draw_count_mgf_tail`,
`sample_draw_count_tail_le`) and the post-memorization Lipschitz slope dichotomy
(`post_memorization_lipschitz_slope_lower_bound`).
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open Paper.Ch5
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Cardinality of batches `B : Fin m → Fin n` hitting a subset `S : Finset (Fin n)` is bounded by
`m * S.card * n ^ (m - 1)` (union bound over the `m` batch slots). -/
lemma card_batches_hitting_subset_le {n m : ℕ} (_hm : 1 ≤ m) (S : Finset (Fin n)) :
    ((Finset.univ.filter fun B : Fin m → Fin n => ∃ i : Fin m, B i ∈ S).card : ℝ) ≤
      (m : ℝ) * (S.card : ℝ) * (n : ℝ) ^ (m - 1) := by
  have hsub :
      (Finset.univ.filter fun B : Fin m → Fin n => ∃ i : Fin m, B i ∈ S) ⊆
        Finset.univ.biUnion fun i : Fin m =>
          Finset.univ.filter fun B : Fin m → Fin n => B i ∈ S := by
    intro B hB
    rw [Finset.mem_filter] at hB
    rcases hB.2 with ⟨i, hi⟩
    exact Finset.mem_biUnion.mpr ⟨i, Finset.mem_univ i, Finset.mem_filter.mpr ⟨Finset.mem_univ B, hi⟩⟩
  have hcard_slot : ∀ i : Fin m,
      (Finset.univ.filter fun B : Fin m → Fin n => B i ∈ S).card = S.card * n ^ (m - 1) := by
    intro i
    let e : (Fin m → Fin n) ≃ Fin n × ({j : Fin m // j ≠ i} → Fin n) :=
      { toFun := fun B => (B i, fun j => B j.val)
        invFun := fun p j => if h : j = i then p.1 else p.2 ⟨j, h⟩
        left_inv := fun B => by
          funext j
          by_cases h : j = i
          · subst h; simp
          · simp [h]
        right_inv := fun p => by
          ext
          · simp
          · rename_i j
            simp [j.property] }
    have hcard_eq :
        (Finset.univ.filter fun B : Fin m → Fin n => B i ∈ S).card =
          (S ×ˢ (Finset.univ : Finset ({j : Fin m // j ≠ i} → Fin n))).card := by
      refine Finset.card_bij (fun B _ => e B) ?_ ?_ ?_
      · intro B hB
        rw [Finset.mem_filter] at hB
        exact Finset.mem_product.mpr ⟨hB.2, Finset.mem_univ _⟩
      · intro B₁ _ B₂ _ h
        exact e.injective h
      · intro p hp
        rw [Finset.mem_product] at hp
        refine ⟨e.symm p, ?_, e.apply_symm_apply p⟩
        rw [Finset.mem_filter]
        refine ⟨Finset.mem_univ _, ?_⟩
        simpa [e] using hp.1
    rw [hcard_eq, Finset.card_product, Finset.card_univ, Fintype.card_fun, Fintype.card_fin]
    have hcard_sub : Fintype.card {j : Fin m // j ≠ i} = m - 1 := by
      rw [Fintype.card_subtype_compl, Fintype.card_fin, Fintype.card_unique]
    rw [hcard_sub]
  have hnat :
      (Finset.univ.filter fun B : Fin m → Fin n => ∃ i : Fin m, B i ∈ S).card ≤
        m * (S.card * n ^ (m - 1)) := by
    calc (Finset.univ.filter fun B : Fin m → Fin n => ∃ i : Fin m, B i ∈ S).card
        ≤ (Finset.univ.biUnion fun i : Fin m =>
            Finset.univ.filter fun B : Fin m → Fin n => B i ∈ S).card :=
          Finset.card_le_card hsub
      _ ≤ ∑ i : Fin m, (Finset.univ.filter fun B : Fin m → Fin n => B i ∈ S).card :=
          Finset.card_biUnion_le
      _ = ∑ _i : Fin m, (S.card * n ^ (m - 1)) :=
          Finset.sum_congr rfl fun i _ => hcard_slot i
      _ = m * (S.card * n ^ (m - 1)) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, smul_eq_mul]
  have hcast : ((Finset.univ.filter fun B : Fin m → Fin n => ∃ i : Fin m, B i ∈ S).card : ℝ) ≤
      ((m * (S.card * n ^ (m - 1)) : ℕ) : ℝ) := by exact_mod_cast hnat
  push_cast at hcast
  linarith

/-- **Layer-2 Derived `1 / n` Noisy-Margin Expected Dilution (`noisy_exp_dilution_of_nonresonance`)**:
Under uniform i.i.d. mini-batch sampling (`finitePoolBatchProb`), if any mini-batch `B` disjoint
from a noisy subset `S : Finset (Fin n_samples)` produces a non-positive noisy-margin increment
(`≤ 0`) and any mini-batch hitting `S` has increment at most `C ≥ 0`, then the expected 1-step
noisy-margin drift is diluted by `(batchSize * S.card) / n_samples`:
`∑ B, finitePoolBatchProb n m B * Δm(B) ≤ ((m * S.card) / n) * C`. -/
theorem noisy_exp_dilution_of_nonresonance
    {n m : ℕ} (hn : 0 < n) (hm : 1 ≤ m)
    (S : Finset (Fin n)) (Δm : (Fin m → Fin n) → ℝ) (C : ℝ) (hC : 0 ≤ C)
    (hclean : ∀ B : Fin m → Fin n, (∀ i : Fin m, B i ∉ S) → Δm B ≤ 0)
    (hnoisy : ∀ B : Fin m → Fin n, (∃ i : Fin m, B i ∈ S) → Δm B ≤ C) :
    ∑ B : Fin m → Fin n, finitePoolBatchProb n m B * Δm B ≤
      ((m : ℝ) * (S.card : ℝ) / (n : ℝ)) * C := by
  let hit : Finset (Fin m → Fin n) :=
    Finset.univ.filter fun B : Fin m → Fin n => ∃ i : Fin m, B i ∈ S
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hprob_nn : ∀ B, 0 ≤ finitePoolBatchProb n m B := by
    intro B; dsimp [finitePoolBatchProb]; positivity
  have hterm : ∀ B : Fin m → Fin n,
      finitePoolBatchProb n m B * Δm B ≤
        if B ∈ hit then ((n : ℝ) ^ m)⁻¹ * C else 0 := by
    intro B
    by_cases hB : B ∈ hit
    · simp only [hB, ↓reduceIte]
      have hhit : ∃ i : Fin m, B i ∈ S := (Finset.mem_filter.mp hB).2
      exact mul_le_mul_of_nonneg_left (hnoisy B hhit) (hprob_nn B)
    · simp only [hB, ↓reduceIte]
      have hdisj : ∀ i : Fin m, B i ∉ S := by
        intro i hi
        exact hB (Finset.mem_filter.mpr ⟨Finset.mem_univ B, ⟨i, hi⟩⟩)
      exact mul_nonpos_of_nonneg_of_nonpos (hprob_nn B) (hclean B hdisj)
  have hsum_le :
      ∑ B : Fin m → Fin n, finitePoolBatchProb n m B * Δm B ≤
        (hit.card : ℝ) * (((n : ℝ) ^ m)⁻¹ * C) := by
    calc ∑ B : Fin m → Fin n, finitePoolBatchProb n m B * Δm B
        ≤ ∑ B : Fin m → Fin n, (if B ∈ hit then ((n : ℝ) ^ m)⁻¹ * C else 0) :=
          Finset.sum_le_sum fun B _ => hterm B
      _ = ∑ _B ∈ hit, (((n : ℝ) ^ m)⁻¹ * C) := by
          rw [Finset.sum_ite_mem, Finset.univ_inter]
      _ = (hit.card : ℝ) * (((n : ℝ) ^ m)⁻¹ * C) := by
          rw [Finset.sum_const, nsmul_eq_mul]
  have hcard := card_batches_hitting_subset_le hm S
  have hfac_nn : 0 ≤ ((n : ℝ) ^ m)⁻¹ * C := by positivity
  have hpow : (n : ℝ) ^ m = (n : ℝ) * (n : ℝ) ^ (m - 1) := by
    cases m with
    | zero => omega
    | succ m' => simp [pow_succ, mul_comm]
  calc ∑ B : Fin m → Fin n, finitePoolBatchProb n m B * Δm B
      ≤ (hit.card : ℝ) * (((n : ℝ) ^ m)⁻¹ * C) := hsum_le
    _ ≤ ((m : ℝ) * (S.card : ℝ) * (n : ℝ) ^ (m - 1)) * (((n : ℝ) ^ m)⁻¹ * C) :=
        mul_le_mul_of_nonneg_right hcard hfac_nn
    _ = ((m : ℝ) * (S.card : ℝ) / (n : ℝ)) * C := by
        rw [hpow]
        have hnm1 : (n : ℝ) ^ (m - 1) ≠ 0 := (pow_pos hn_pos _).ne'
        field_simp [hn_pos.ne', hnm1]

/-- Specialization of `noisy_exp_dilution_of_nonresonance` to a single noisy sample (`S = {u_noisy}`)
and batch size `m = 1`, directly discharging the `η * L_noisy_ball / n_samples` bound of
`StandingAssumption4_DataLaplacian.hnoisy_exp_dilution`. -/
theorem noisy_exp_dilution_singleton_batch1
    {setting : VanillaSetting} {K : ℕ} (arch : VanillaStageArchitecture setting K)
    (hm1 : setting.opt.batchSize = 1) (θ : VanillaParams setting.model)
    (u_noisy : Fin setting.data.n_samples) (L_noisy : ℝ) (hηL : 0 ≤ setting.opt.η * L_noisy)
    (hclean : ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      (∀ i, B i ≠ u_noisy) → arch.noisyMarginStepDiff θ B ≤ 0)
    (hnoisy : ∀ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      (∃ i, B i = u_noisy) → arch.noisyMarginStepDiff θ B ≤ setting.opt.η * L_noisy) :
    ∑ B : Fin setting.opt.batchSize → Fin setting.data.n_samples,
      finitePoolBatchProb setting.data.n_samples setting.opt.batchSize B *
        arch.noisyMarginStepDiff θ B ≤
      setting.opt.η * L_noisy / (setting.data.n_samples : ℝ) := by
  have hn : 0 < setting.data.n_samples :=
    lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples
  have h := noisy_exp_dilution_of_nonresonance hn setting.opt.hbatchSize
    ({u_noisy} : Finset (Fin setting.data.n_samples))
    (fun B => arch.noisyMarginStepDiff θ B) (setting.opt.η * L_noisy) hηL
    (fun B hB => hclean B fun i => by simpa using hB i)
    (fun B ⟨i, hi⟩ => hnoisy B ⟨i, by simpa using hi⟩)
  refine h.trans_eq ?_
  rw [hm1]; simp only [Nat.cast_one, Finset.card_singleton, mul_one]; ring

/-! ## Section 2: Finite-Horizon Sample Draw Count MGF Tail Bounds -/

/-- Number of slots in a mini-batch `B : Fin m → Fin n` that draw sample `i : Fin n`. -/
def batchDrawCount {n m : ℕ} (i : Fin n) (B : Fin m → Fin n) : ℕ :=
  (Finset.univ.filter fun s : Fin m => B s = i).card

/-- Total number of draws of sample `i : Fin n` across an `N`-step mini-batch trajectory
`ω : Fin N → (Fin m → Fin n)`. -/
def trajDrawCount {n m N : ℕ} (i : Fin n) (ω : Fin N → (Fin m → Fin n)) : ℕ :=
  ∑ t : Fin N, batchDrawCount i (ω t)

/-- **Exact Single-Batch Sample Draw Count MGF**:
Under `finitePoolBatchProb n m` with `0 < n`, the MGF of `batchDrawCount i B` at `u : ℝ`
equals `(1 + (exp u - 1) / n) ^ m`. -/
theorem single_batch_slot_mgf_eq {n m : ℕ} (hn : 0 < n) (i : Fin n) (u : ℝ) :
    ∑ B : Fin m → Fin n,
        finitePoolBatchProb n m B * Real.exp (u * (batchDrawCount i B : ℝ)) =
      (1 + (Real.exp u - 1) / (n : ℝ)) ^ m := by
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hcnt : ∀ B : Fin m → Fin n,
      (batchDrawCount i B : ℝ) = ∑ s : Fin m, if B s = i then (1 : ℝ) else 0 := by
    intro B
    dsimp [batchDrawCount]
    rw [Finset.card_filter, Nat.cast_sum]
    refine Finset.sum_congr rfl fun s _ => ?_
    split_ifs <;> simp
  have hterm : ∀ B : Fin m → Fin n,
      finitePoolBatchProb n m B * Real.exp (u * (batchDrawCount i B : ℝ)) =
        ∏ s : Fin m, ((n : ℝ)⁻¹ * Real.exp (if B s = i then u else 0)) := by
    intro B
    have hprob : finitePoolBatchProb n m B = ∏ _s : Fin m, (n : ℝ)⁻¹ := by
      dsimp [finitePoolBatchProb]
      rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin, inv_pow]
    have hexp : Real.exp (u * (batchDrawCount i B : ℝ)) =
        ∏ s : Fin m, Real.exp (if B s = i then u else 0) := by
      rw [hcnt B, Finset.mul_sum, Real.exp_sum]
      refine Finset.prod_congr rfl fun s _ => ?_
      by_cases hs : B s = i <;> simp [hs]
    rw [hprob, hexp, ← Finset.prod_mul_distrib]
  simp_rw [hterm]
  rw [← Fintype.prod_sum (fun (_ : Fin m) (x : Fin n) =>
    (n : ℝ)⁻¹ * Real.exp (if x = i then u else 0))]
  rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  have hslot : ∑ x : Fin n, (n : ℝ)⁻¹ * Real.exp (if x = i then u else 0) =
      1 + (Real.exp u - 1) / (n : ℝ) := by
    rw [← Finset.mul_sum]
    have hpt : ∀ x : Fin n,
        Real.exp (if x = i then u else 0) = 1 + if x = i then (Real.exp u - 1) else 0 := by
      intro x
      by_cases hx : x = i
      · rw [ite_eq_left hx, ite_eq_left hx]; ring
      · rw [ite_eq_right hx, ite_eq_right hx, Real.exp_zero, add_zero]
    simp_rw [hpt]
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, mul_one, Finset.sum_ite_eq', ite_eq_left (Finset.mem_univ i)]
    rw [mul_add, inv_mul_cancel₀ hn_pos.ne', div_eq_inv_mul]
  rw [hslot]

/-- **Single-Batch Sample Draw Count Exponential MGF Bound (`single_batch_slot_mgf_le_exp`)**:
Using `1 + x ≤ exp x`, the 1-step draw count MGF is bounded by `exp (((exp u - 1) * m) / n)`. -/
theorem single_batch_slot_mgf_le_exp {n m : ℕ} (hn : 0 < n) (i : Fin n) (u : ℝ) :
    ∑ B : Fin m → Fin n,
        finitePoolBatchProb n m B * Real.exp (u * (batchDrawCount i B : ℝ)) ≤
      Real.exp (((Real.exp u - 1) * (m : ℝ)) / (n : ℝ)) := by
  rw [single_batch_slot_mgf_eq hn i u]
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hbase_nn : 0 ≤ 1 + (Real.exp u - 1) / (n : ℝ) := by
    have hn_ge1 : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    have h1 : (0 : ℝ) ≤ ((n : ℝ) - 1 + Real.exp u) / (n : ℝ) :=
      div_nonneg (add_nonneg (sub_nonneg.mpr hn_ge1) (Real.exp_pos u).le) hn_pos.le
    refine h1.trans_eq ?_
    field_simp [hn_pos.ne']
    ring
  have hbase_le : 1 + (Real.exp u - 1) / (n : ℝ) ≤ Real.exp ((Real.exp u - 1) / (n : ℝ)) := by
    linarith [Real.add_one_le_exp ((Real.exp u - 1) / (n : ℝ))]
  refine (pow_le_pow_left₀ hbase_nn hbase_le m).trans_eq ?_
  rw [← Real.exp_nat_mul]
  congr 1
  ring

/-- **Horizon-Wide Sample Draw Count MGF Bound (`sample_draw_count_mgf_tail`)**:
By induction on `N` over `prodProb (finitePoolBatchProb n m) N`, the MGF of `trajDrawCount i ω`
at `u : ℝ` satisfies `𝔼[exp (u * trajDrawCount i ω)] ≤ exp (((exp u - 1) * N * m) / n)`. -/
theorem sample_draw_count_mgf_tail {n m N : ℕ} (hn : 0 < n) (i : Fin n) (u : ℝ) :
    ∑ ω : Fin N → (Fin m → Fin n),
        prodProb (finitePoolBatchProb n m) N ω * Real.exp (u * (trajDrawCount i ω : ℝ)) ≤
      Real.exp (((Real.exp u - 1) * (N : ℝ) * (m : ℝ)) / (n : ℝ)) := by
  let Ω := Fin m → Fin n
  let p : Ω → ℝ := finitePoolBatchProb n m
  have hp_nn : ∀ B : Ω, 0 ≤ p B := fun _ =>
    inv_nonneg.mpr (pow_pos (Nat.cast_pos.mpr hn) m).le
  have hp_sum : ∑ B : Ω, p B = 1 := by
    have hnm : (0 : ℝ) < (n : ℝ) ^ m := pow_pos (Nat.cast_pos.mpr hn) m
    dsimp [p, finitePoolBatchProb]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp [Nat.cast_pow, mul_inv_cancel₀ hnm.ne']
  induction N with
  | zero =>
    have htraj0 : ∀ ω : Fin 0 → Ω, trajDrawCount i ω = 0 := fun ω => by
      dsimp [trajDrawCount]
      simp
    simp_rw [htraj0, Nat.cast_zero, mul_zero, Real.exp_zero, mul_one]
    rw [prodProb_sum_eq_one hp_sum 0]
    simp
  | succ M ih =>
    rw [← Equiv.sum_comp (snocEquiv M Ω), Fintype.sum_prod_type]
    have hfactor : ∀ ω_init : Fin M → Ω,
        (∑ B : Ω, prodProb p (M + 1) (snocEquiv M Ω (ω_init, B)) *
            Real.exp (u * (trajDrawCount i (snocEquiv M Ω (ω_init, B)) : ℝ))) =
          (prodProb p M ω_init * Real.exp (u * (trajDrawCount i ω_init : ℝ))) *
            (∑ B : Ω, p B * Real.exp (u * (batchDrawCount i B : ℝ))) := by
      intro ω_init
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun B _ => ?_
      change prodProb p (M + 1) (snocSeq ω_init B) *
          Real.exp (u * (trajDrawCount i (snocSeq ω_init B) : ℝ)) = _
      have hcnt : trajDrawCount i (snocSeq ω_init B) =
          trajDrawCount i ω_init + batchDrawCount i B := by
        dsimp [trajDrawCount]
        rw [Fin.sum_univ_castSucc]
        simp
      rw [prodProb_snocSeq, hcnt, Nat.cast_add, mul_add, Real.exp_add]
      ring
    rw [Finset.sum_congr rfl fun ω_init _ => hfactor ω_init]
    have h1 := single_batch_slot_mgf_le_exp (m := m) hn i u
    have hstep : ∑ ω_init : Fin M → Ω,
          (prodProb p M ω_init * Real.exp (u * (trajDrawCount i ω_init : ℝ))) *
            (∑ B : Ω, p B * Real.exp (u * (batchDrawCount i B : ℝ))) ≤
        (∑ ω_init : Fin M → Ω,
            prodProb p M ω_init * Real.exp (u * (trajDrawCount i ω_init : ℝ))) *
          Real.exp (((Real.exp u - 1) * (m : ℝ)) / (n : ℝ)) := by
      rw [Finset.sum_mul]
      exact Finset.sum_le_sum fun ω_init _ =>
        mul_le_mul_of_nonneg_left h1
          (mul_nonneg (prodProb_nonneg hp_nn M ω_init) (Real.exp_pos _).le)
    refine hstep.trans ((mul_le_mul_of_nonneg_right ih (Real.exp_pos _).le).trans_eq ?_)
    rw [← Real.exp_add]
    congr 1
    push_cast
    ring

/-- **Markov MGF Upper-Tail Bound for Sample Draw Count (`sample_draw_count_tail_le`)**:
For `0 < n`, `0 < u`, and any threshold `K_hit : ℝ`,
`P[trajDrawCount i ω ≥ K_hit] ≤ exp (((exp u - 1) * N * m) / n - u * K_hit)`. -/
theorem sample_draw_count_tail_le {n m N : ℕ} (hn : 0 < n) (i : Fin n)
    {u K_hit : ℝ} (hu : 0 < u) :
    ∑ ω ∈ Finset.univ.filter
        (fun ω : Fin N → (Fin m → Fin n) => K_hit ≤ (trajDrawCount i ω : ℝ)),
        prodProb (finitePoolBatchProb n m) N ω ≤
      Real.exp (((Real.exp u - 1) * (N : ℝ) * (m : ℝ)) / (n : ℝ) - u * K_hit) := by
  let E : Finset (Fin N → (Fin m → Fin n)) :=
    Finset.univ.filter (fun ω : Fin N → (Fin m → Fin n) => K_hit ≤ (trajDrawCount i ω : ℝ))
  have hp_nn : ∀ B : Fin m → Fin n, 0 ≤ finitePoolBatchProb n m B := fun _ =>
    inv_nonneg.mpr (pow_pos (Nat.cast_pos.mpr hn) m).le
  have hpt : ∀ ω ∈ E,
      prodProb (finitePoolBatchProb n m) N ω * Real.exp (u * K_hit) ≤
        prodProb (finitePoolBatchProb n m) N ω * Real.exp (u * (trajDrawCount i ω : ℝ)) := by
    intro ω hω
    have hK : K_hit ≤ (trajDrawCount i ω : ℝ) := (Finset.mem_filter.mp hω).2
    exact mul_le_mul_of_nonneg_left
      (Real.exp_le_exp.mpr (mul_le_mul_of_nonneg_left hK hu.le))
      (prodProb_nonneg hp_nn N ω)
  have hmarkov :
      (∑ ω ∈ E, prodProb (finitePoolBatchProb n m) N ω) * Real.exp (u * K_hit) ≤
        Real.exp (((Real.exp u - 1) * (N : ℝ) * (m : ℝ)) / (n : ℝ)) := by
    rw [Finset.sum_mul]
    exact (Finset.sum_le_sum hpt).trans
      ((Finset.sum_le_univ_sum_of_nonneg fun ω =>
          mul_nonneg (prodProb_nonneg hp_nn N ω) (Real.exp_pos _).le).trans
        (sample_draw_count_mgf_tail hn i u))
  have hshift := mul_le_mul_of_nonneg_right hmarkov (Real.exp_pos (-(u * K_hit))).le
  rw [mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one] at hshift
  refine hshift.trans_eq ?_
  rw [← Real.exp_add, ← sub_eq_add_neg]

/-! ## Section 3: Post-`T_mem` Orthogonal Benign-vs-Spiky Slope Dichotomy -/

/-- **Post-`T_mem` Lipschitz Slope Lower Bound (`post_memorization_lipschitz_slope_lower_bound`)**:
If a clean point `x_cl` has margin `f x_cl c_true - f x_cl y_noisy ≥ γ_clean` and a noisy point
`x_0` at distance `‖x_0 - x_cl‖ = r_id > 0` has memorized margin
`f x_0 y_noisy - f x_0 c_true ≥ γ_mem`, then the logit-difference secant slope is at least
`(γ_clean + γ_mem) / r_id` and at least one of the two class logits has secant slope at least
`(γ_clean + γ_mem) / (2 * r_id)`. -/
theorem post_memorization_lipschitz_slope_lower_bound
    {E : Type*} [NormedAddCommGroup E] {C : ℕ}
    (x_cl x_0 : E) {r_id : ℝ} (hr_id : 0 < r_id) (hdist : ‖x_0 - x_cl‖ = r_id)
    (f : E → Fin C → ℝ) (c_true y_noisy : Fin C)
    {γ_clean γ_mem : ℝ}
    (hclean : γ_clean ≤ f x_cl c_true - f x_cl y_noisy)
    (hmem : γ_mem ≤ f x_0 y_noisy - f x_0 c_true) :
    ((γ_clean + γ_mem) / r_id ≤
      |(f x_0 y_noisy - f x_0 c_true) - (f x_cl y_noisy - f x_cl c_true)| / ‖x_0 - x_cl‖) ∧
    ((γ_clean + γ_mem) / (2 * r_id) ≤
      max |f x_0 y_noisy - f x_cl y_noisy| |f x_0 c_true - f x_cl c_true| / ‖x_0 - x_cl‖) := by
  have hdiff : γ_clean + γ_mem ≤
      (f x_0 y_noisy - f x_0 c_true) - (f x_cl y_noisy - f x_cl c_true) := by
    linarith
  have habs : γ_clean + γ_mem ≤
      |(f x_0 y_noisy - f x_0 c_true) - (f x_cl y_noisy - f x_cl c_true)| :=
    hdiff.trans (le_abs_self _)
  have h1 : (γ_clean + γ_mem) / r_id ≤
      |(f x_0 y_noisy - f x_0 c_true) - (f x_cl y_noisy - f x_cl c_true)| / ‖x_0 - x_cl‖ := by
    rw [hdist]
    exact div_le_div_of_nonneg_right habs hr_id.le
  have htri : |(f x_0 y_noisy - f x_0 c_true) - (f x_cl y_noisy - f x_cl c_true)| ≤
      2 * max |f x_0 y_noisy - f x_cl y_noisy| |f x_0 c_true - f x_cl c_true| := by
    have heq : (f x_0 y_noisy - f x_0 c_true) - (f x_cl y_noisy - f x_cl c_true) =
        (f x_0 y_noisy - f x_cl y_noisy) - (f x_0 c_true - f x_cl c_true) := by ring
    rw [heq]
    have hsub := abs_sub (f x_0 y_noisy - f x_cl y_noisy) (f x_0 c_true - f x_cl c_true)
    linarith [le_max_left |f x_0 y_noisy - f x_cl y_noisy| |f x_0 c_true - f x_cl c_true|,
      le_max_right |f x_0 y_noisy - f x_cl y_noisy| |f x_0 c_true - f x_cl c_true|]
  have h2 : (γ_clean + γ_mem) / (2 * r_id) ≤
      max |f x_0 y_noisy - f x_cl y_noisy| |f x_0 c_true - f x_cl c_true| / ‖x_0 - x_cl‖ := by
    rw [hdist]
    have hhalf : (γ_clean + γ_mem) / 2 ≤
        max |f x_0 y_noisy - f x_cl y_noisy| |f x_0 c_true - f x_cl c_true| := by
      linarith [habs, htri]
    have hdiv := div_le_div_of_nonneg_right hhalf hr_id.le
    rw [div_div] at hdiv
    exact hdiv
  exact ⟨h1, h2⟩

end
end
end Paper.CoherentFitting
