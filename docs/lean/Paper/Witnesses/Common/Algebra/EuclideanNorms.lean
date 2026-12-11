module

public import Paper.Chapters.Ch5_CoherentFitting
public import Paper.Witnesses.Common.TwoLayer.BackpropIdentities
public import Paper.Witnesses.Common.TwoLayer.SwapSubspaceGeometry
import Mathlib.Tactic

/-!
# Paper.Witnesses.Common.Algebra.EuclideanNorms — Shared Euclidean Norm, Projection & Joint-Success Helpers

Shared Euclidean norm, coordinate-projection, `k_copy = 2` commutator/Taylor, exponential error,
and polymorphic single-stage (`K = 1`) joint-success probability helper lemmas used by
`TwoClassReLU`, `ThreeClassNoisyReLU`, `TwoClassTanh`, and `TwoStageTanh`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma witnessEuclid_norm_sq {ι : Type*} [Fintype ι] (u : EuclideanSpace ℝ ι) :
    ‖u‖ ^ 2 = ∑ i : ι, (u i) ^ 2 := by
  rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]
  refine Finset.sum_congr rfl fun i _ => ?_
  change u i * u i = (u i) ^ 2
  exact (sq (u i)).symm


lemma witness_fin2_cases (j : Fin 2) : j = 0 ∨ j = 1 := by
  fin_cases j <;> [left; right] <;> rfl

lemma witness_single_apply_ofLp (a : ℝ) :
    (EuclideanSpace.single (0 : Fin 1) a : EuclideanSpace ℝ (Fin 1)).ofLp 0 = a := by
  change (Pi.single (0 : Fin 1) a : Fin 1 → ℝ) 0 = a
  simp only [Pi.single_apply, ↓reduceIte]

lemma witness_single_apply (a : ℝ) :
    (EuclideanSpace.single (0 : Fin 1) a : EuclideanSpace ℝ (Fin 1)) 0 = a :=
  witness_single_apply_ofLp a

lemma witness_single_coord_apply {ι : Type*} [Fintype ι] [DecidableEq ι]
    (i j : ι) (a : ℝ) :
    (EuclideanSpace.single i a : EuclideanSpace ℝ ι) j = if j = i then a else 0 := by
  change (Pi.single i a : ι → ℝ) j = if j = i then a else 0
  simp only [Pi.single_apply]

lemma witness_inner_single_right {ι : Type*} [Fintype ι] [DecidableEq ι]
    (x : EuclideanSpace ℝ ι) (i : ι) :
    inner ℝ x (EuclideanSpace.single i (1 : ℝ)) = x i := by
  rw [PiLp.inner_apply, Finset.sum_eq_single i]
  · rw [witness_single_coord_apply, ite_eq_left rfl]
    simp only [RCLike.inner_apply, conj_trivial, one_mul]
  · intro j _ hj
    rw [witness_single_coord_apply, ite_eq_right hj]
    simp only [RCLike.inner_apply, conj_trivial, zero_mul]
  · intro hi; exact absurd (Finset.mem_univ i) hi

private lemma witness_euclid_k2_perp_sym {ι : Type*} (x₀ x₁ : EuclideanSpace ℝ ι) (c : ι) :
    (x₀ - (1 / ((2 : ℕ) : ℝ)) • (x₀ + x₁)) c =
      -((x₁ - (1 / ((2 : ℕ) : ℝ)) • (x₀ + x₁)) c) := by
  have h : x₀ - (1 / ((2 : ℕ) : ℝ)) • (x₀ + x₁) = -(x₁ - (1 / ((2 : ℕ) : ℝ)) • (x₀ + x₁)) := by
    norm_num
    module
  rw [h]
  rfl

lemma witness_commPerp_k2_sum_zero (setting : VanillaSetting)
    (copyIdx : Fin 1 → Fin 1 → Fin 2 → Fin (setting.model.widths 1))
    (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (c : Fin (setting.model.widths 0)) :
    vanillaCommPerp setting copyIdx 0 θ B₁ B₂ 0 0 c =
      -vanillaCommPerp setting copyIdx 0 θ B₁ B₂ 0 1 c := by
  dsimp only [vanillaCommPerp]
  erw [Fin.sum_univ_two]
  exact witness_euclid_k2_perp_sym _ _ c

lemma witness_errTaylor_k2_coord (setting : VanillaSetting)
    (a_of : Fin 1 → VanillaParams setting.model → Fin 1 → Fin 2 → ℝ)
    (u_hol_of : Fin 1 → VanillaParams setting.model → Fin 1 →
      EuclideanSpace ℝ (Fin (setting.model.widths 0)))
    (comm_perp_of : Fin 1 → VanillaParams setting.model →
      (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
      (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
      Fin 1 → Fin 2 → EuclideanSpace ℝ (Fin (setting.model.widths 0)))
    (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (c : Fin (setting.model.widths 0))
    (ha_sum : a_of 0 θ 0 0 + a_of 0 θ 0 1 = 1) :
    let a := a_of 0 θ 0
    let τ := a 0 ^ 2 + a 1 ^ 2
    vanillaErrTaylor setting a_of u_hol_of comm_perp_of 0 θ B₁ B₂ 0 0 c =
      comm_perp_of 0 θ B₁ B₂ 0 0 c -
        setting.opt.η ^ 2 * τ * (a 0 - 1 / 2) * (u_hol_of 0 θ 0 c) ∧
    vanillaErrTaylor setting a_of u_hol_of comm_perp_of 0 θ B₁ B₂ 0 1 c =
      comm_perp_of 0 θ B₁ B₂ 0 1 c +
        setting.opt.η ^ 2 * τ * (a 0 - 1 / 2) * (u_hol_of 0 θ 0 c) := by
  have ha1 : a_of 0 θ 0 1 = 1 - a_of 0 θ 0 0 := by linarith
  dsimp only [vanillaErrTaylor]
  erw [Fin.sum_univ_two, Fin.sum_univ_two]
  rw [ha1]
  constructor <;>
  · erw [PiLp.sub_apply, PiLp.sub_apply, PiLp.smul_apply, PiLp.smul_apply, PiLp.add_apply,
      PiLp.smul_apply, PiLp.smul_apply]
    simp only [smul_eq_mul]
    rw [show (1 / ((2 : ℕ) : ℝ)) = 1 / 2 by norm_num]
    ring

lemma witness_fin4_cases (j : Fin 4) : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by
  fin_cases j <;> simp

lemma witness_single_norm_general {ι : Type*} [Fintype ι] [DecidableEq ι] (c : ι) (a : ℝ) :
    ‖(EuclideanSpace.single c a : EuclideanSpace ℝ ι)‖ = |a| := by
  have hsq : ‖(EuclideanSpace.single c a : EuclideanSpace ℝ ι)‖ ^ 2 = a ^ 2 := by
    rw [witnessEuclid_norm_sq]
    rw [Finset.sum_eq_single c]
    · rw [witness_single_coord_apply]; simp
    · intro b _ hbc; rw [witness_single_coord_apply]; simp [hbc]
    · intro hc; exact absurd (Finset.mem_univ c) hc
  have h2 := congrArg Real.sqrt hsq
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq_eq_abs] at h2

lemma witness_single_norm (a : ℝ) :
    ‖(EuclideanSpace.single (0 : Fin 1) a : EuclideanSpace ℝ (Fin 1))‖ = |a| :=
  witness_single_norm_general (0 : Fin 1) a


lemma witness_abs_mul_le {a b A B : ℝ} (ha : |a| ≤ A) (hb : |b| ≤ B) (hA : 0 ≤ A) :
    |a * b| ≤ A * B := by
  rw [abs_mul]
  exact mul_le_mul ha hb (abs_nonneg b) hA

lemma witness_sq_le_nine {x : ℝ} (h : |x| ≤ 3) : x ^ 2 ≤ 9 := by
  simpa only [sq_abs] using (pow_le_pow_left₀ (abs_nonneg x) h 2).trans_eq (by norm_num)

lemma witnessEuclid_abs_apply_le {ι : Type*} [Fintype ι] (u : EuclideanSpace ℝ ι) (i : ι) :
    |u i| ≤ ‖u‖ := by
  have hsq : (u i) ^ 2 ≤ ‖u‖ ^ 2 := by
    rw [witnessEuclid_norm_sq]
    exact Finset.single_le_sum (f := fun j => (u j) ^ 2)
      (fun j _ => sq_nonneg _) (Finset.mem_univ i)
  exact abs_le.mpr (abs_le_of_sq_le_sq' hsq (norm_nonneg u))


lemma witness_exp_linear_error {δ : ℝ} (hδ : |δ| ≤ 1 / 2) :
    |Real.exp δ - (1 + δ)| ≤ 2 * δ ^ 2 := by
  have hlo : 1 + δ ≤ Real.exp δ := by linarith [Real.add_one_le_exp δ]
  have hneg : 1 - δ ≤ Real.exp (-δ) := by linarith [Real.add_one_le_exp (-δ)]
  have h1m_pos : 0 < 1 - δ := by linarith [(abs_le.mp hδ).2]
  have hhi : Real.exp δ ≤ (1 - δ)⁻¹ := by
    rw [show Real.exp δ = (Real.exp (-δ))⁻¹ by rw [Real.exp_neg, inv_inv]]
    exact inv_anti₀ h1m_pos hneg
  have hdiff : Real.exp δ - (1 + δ) ≤ 2 * δ ^ 2 := by
    calc Real.exp δ - (1 + δ) ≤ (1 - δ)⁻¹ - (1 + δ) := sub_le_sub_right hhi _
      _ = δ ^ 2 / (1 - δ) := by field_simp [h1m_pos.ne']; ring
      _ ≤ δ ^ 2 / (1 / 2) := div_le_div_of_nonneg_left (sq_nonneg δ) (by norm_num) (by linarith [(abs_le.mp hδ).2])
      _ = 2 * δ ^ 2 := by ring
  rw [abs_le]
  constructor <;> linarith [sq_nonneg δ]


open Classical

/-- Polymorphic single-stage `(K = 1)` joint trajectory tube + hitting + non-memorization lower
bound extracted over an abstract `totalSteps` horizon (preventing `Fin.fintype 30000000` WHNF
reduction on concrete witnesses). -/
lemma single_stage_joint_good_prob_ge
    (setting : VanillaSetting)
    (θ₀ : VanillaParams setting.model)
    (arch : VanillaStageArchitecture setting 1)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀)
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    let P_tot := prodProb (Paper.Ch5.finitePoolBatchProb setting.data.n_samples
        setting.opt.batchSize) A4.totalSteps
    let jointGood := Finset.univ.filter (fun ω =>
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
        arch.InStageActive 0 (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
      (∃ (k : ℕ) (hk : k ≤ A4.totalSteps),
        arch.γ₀ ≤ arch.stageMarginObs 0
          (prefixStochTraj (vanillaStochStep setting) θ₀ ω k hk)) ∧
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
        arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem))
    1 - (A4.δ_corridor + (1 : ℝ) * A4.δ_stage + (∑ s : Fin 1, A4.δ_ret s) + A4.δ_noisy) ≤
      ∑ ω ∈ jointGood, P_tot ω := by
  intro P_tot jointGood
  let jointGoodFull : Finset (Fin A4.totalSteps →
      Fin setting.opt.batchSize → Fin setting.data.n_samples) :=
    Finset.univ.filter (fun ω =>
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
        arch.InAllCorridors (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht)) ∧
      (∀ s : Fin 1,
        (∃ (t_hit : ℕ) (ht : t_hit ≤ A4.totalSteps),
          A4.cumSteps s.val ≤ t_hit ∧
          t_hit ≤ A4.cumSteps (s.val + 1) ∧
          arch.γ₀ ≤ arch.stageMarginObs s
            (prefixStochTraj (vanillaStochStep setting) θ₀ ω t_hit ht)) ∧
        (∀ (t : ℕ), A4.cumSteps (s.val + 1) ≤ t →
          ∀ (ht_end : t ≤ A4.totalSteps),
            A4.M_buf s / 2 <
              arch.stageMarginObs s
                (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht_end))) ∧
      (∀ (t : ℕ) (ht : t ≤ A4.totalSteps),
        arch.m_noisy_of (prefixStochTraj (vanillaStochStep setting) θ₀ ω t ht) < arch.γ_mem))
  have hmaster_joint :
      1 - (A4.δ_corridor + ((1 : ℕ) : ℝ) * A4.δ_stage + (∑ s : Fin 1, A4.δ_ret s) + A4.δ_noisy) ≤
        ∑ ω ∈ jointGoodFull, P_tot ω :=
    (vanilla_coherent_fitting_strict_four_assumptions
      setting θ₀ arch A2 A1 A3 A4).jointSuccessEventGuarantee.2.2.2.1
  have hP_nn : ∀ ω, 0 ≤ P_tot ω := fun ω =>
    prodProb_nonneg (fun B => by dsimp [Paper.Ch5.finitePoolBatchProb]; positivity)
      A4.totalSteps ω
  have hsub : jointGoodFull ⊆ jointGood := by
    intro ω hω
    dsimp only [jointGoodFull] at hω
    dsimp only [jointGood]
    rw [Finset.mem_filter] at hω ⊢
    refine ⟨Finset.mem_univ ω, ?_⟩
    obtain ⟨hcorr, hstages, hnoisy⟩ := hω.2
    obtain ⟨⟨k_hit, hk_hit, _, _, hhit_ge⟩, _⟩ := hstages 0
    exact ⟨fun t ht => hcorr t ht 0, ⟨k_hit, hk_hit, hhit_ge⟩, hnoisy⟩
  calc 1 - (A4.δ_corridor + (1 : ℝ) * A4.δ_stage + (∑ s : Fin 1, A4.δ_ret s) + A4.δ_noisy)
      = 1 - (A4.δ_corridor + ((1 : ℕ) : ℝ) * A4.δ_stage + (∑ s : Fin 1, A4.δ_ret s) +
          A4.δ_noisy) := by norm_num
    _ ≤ ∑ ω ∈ jointGoodFull, P_tot ω := hmaster_joint
    _ ≤ ∑ ω ∈ jointGood, P_tot ω :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub fun ω _ _ => hP_nn ω


lemma witness_prod_lip {r : ℝ} (hr_nn : 0 ≤ r)
    (a' a b' b Ma Mb Ca Cb : ℝ)
    (hCa : 0 ≤ Ca) (ha : |a| ≤ Ma) (hb' : |b'| ≤ Mb)
    (hda : |a' - a| ≤ Ca * r) (hdb : |b' - b| ≤ Cb * r) :
    |a' * b' - a * b| ≤ (Ma * Cb + Mb * Ca) * r := by
  calc |a' * b' - a * b|
      = |(a' - a) * b' + a * (b' - b)| := by ring_nf
    _ ≤ |(a' - a) * b'| + |a * (b' - b)| := abs_add_le _ _
    _ = |a' - a| * |b'| + |a| * |b' - b| := by rw [abs_mul, abs_mul]
    _ ≤ (Ca * r) * Mb + Ma * (Cb * r) :=
        add_le_add
          (mul_le_mul hda hb' (abs_nonneg b') (mul_nonneg hCa hr_nn))
          (mul_le_mul ha hdb (abs_nonneg (b' - b)) (ha.trans' (abs_nonneg a)))
    _ = (Ma * Cb + Mb * Ca) * r := by ring


end
end
end Paper.CoherentFitting
