module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Nat.Prime.Basic
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Paper.Math.Splitting.KronDoubleSuppression
import Mathlib.Tactic

/-!
# Chapter 5 (Core.2) — Two-Timescale Separation, Main Theorem 5.3, and Theorem 5.4

Sections 3–5.3.2 of Chapter 5: two-timescale separation and Cross-Hessian rank blowup
(Theorem 5.2), Formal Coherent Fitting Main Theorem (Theorem 5.3), and large-step-size
reinforcement (Theorem 5.4).
-/

namespace Paper.Ch5

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 3: Two-Timescale Separation and Cross-Hessian Rank Blowup (Theorem 5.2) -/

/-- Net coarse Binary-CE residual under label-flip noise fraction `ρ`:
`(1 - ρ) * (1 - p(m_c)) - ρ * p(m_c - m_mem)`. -/
def noisyCoarseResidual (rho m_c m_mem : ℝ) : ℝ :=
  (1 - rho) * (1 - ceProb m_c) - rho * ceProb (m_c - m_mem)

/-- Coarse coherent-fitting crossing time `T_fit = ⌈M₀ / (η * c_c * (1 - 2 * ρ) * s_c²)⌉₊`. -/
def tFit (M₀ η c_c rho s_c : ℝ) : ℕ :=
  crossingTime M₀ η (c_c * (1 - 2 * rho) * s_c ^ 2)

/-- Label-noise memorisation hitting time `T_mem = ⌈M₀ / (η * c_m * ρ * s_mem²)⌉₊`. -/
def tMem (M₀ η c_m rho s_mem : ℝ) : ℕ :=
  crossingTime M₀ η (c_m * rho * s_mem ^ 2)

/-- Column-indexed linear operator `α ↦ ∑ k, α k • v k` from `EuclideanSpace ℝ (Fin n)` to `E`. -/
def colLinMap {n : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (v : Fin n → E) : EuclideanSpace ℝ (Fin n) →L[ℝ] E :=
  LinearMap.toContinuousLinearMap
    { toFun := fun α => ∑ k : Fin n, α k • v k
      map_add' := fun α β => by
        simp only [PiLp.add_apply, add_smul, Finset.sum_add_distrib]
      map_smul' := fun c α => by
        simp only [RingHom.id_apply, PiLp.smul_apply, smul_eq_mul, smul_smul, Finset.smul_sum] }

/-- Frobenius norm squared `∑ k, ‖v k‖²` of a column family `v : Fin n → E`. -/
def colFrobNormSq {n : ℕ} {E : Type*} [NormedAddCommGroup E] (v : Fin n → E) : ℝ :=
  ∑ k : Fin n, ‖v k‖ ^ 2

/-- Stable (effective) rank `‖A‖_F² / ‖A‖_op²` (`0` when `‖A‖_op = 0`). -/
def stableRank {n : ℕ} {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (v : Fin n → E) : ℝ :=
  if ‖colLinMap v‖ = 0 then 0 else colFrobNormSq v / ‖colLinMap v‖ ^ 2

lemma stableRank_le_finrank {n : ℕ} {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (v : Fin n → E) (S : Submodule ℝ E) [FiniteDimensional ℝ S]
    (hv : ∀ k : Fin n, v k ∈ S) :
    Module.finrank ℝ (Submodule.span ℝ (Set.range v)) ≤ Module.finrank ℝ S ∧
      stableRank v ≤ (Module.finrank ℝ S : ℝ) := by
  have hle_sub : Submodule.span ℝ (Set.range v) ≤ S := by
    rw [Submodule.span_le]
    rintro _ ⟨k, rfl⟩
    exact hv k
  have hrank : Module.finrank ℝ (Submodule.span ℝ (Set.range v)) ≤ Module.finrank ℝ S :=
    Submodule.finrank_mono hle_sub
  let b := stdOrthonormalBasis ℝ S
  have hb_orth : ∀ t₁ t₂ : Fin (Module.finrank ℝ S),
      @inner ℝ S _ (b t₁) (b t₂) = if t₁ = t₂ then 1 else 0 :=
    fun t₁ t₂ => (orthonormal_iff_ite.mp b.orthonormal) t₁ t₂
  have hb_norm_one : ∀ t : Fin (Module.finrank ℝ S), ‖(b t : E)‖ = 1 := fun t => by
    have h1 : ‖(b t : E)‖ ^ 2 = 1 ^ 2 := by
      rw [← real_inner_self_eq_norm_sq]
      change @inner ℝ S _ (b t) (b t) = 1 ^ 2
      rw [hb_orth t t]; simp
    exact (sq_eq_sq₀ (norm_nonneg _) zero_le_one).mp h1
  have hcol_parseval : ∀ k : Fin n,
      ‖v k‖ ^ 2 = ∑ t : Fin (Module.finrank ℝ S), (@inner ℝ E _ (b t : E) (v k)) ^ 2 := fun k => by
    let vkS : S := ⟨v k, hv k⟩
    have hsum_repr : (∑ t : Fin (Module.finrank ℝ S), (@inner ℝ S _ (b t) vkS) • b t) = vkS :=
      b.sum_repr' vkS
    have hnorm_sum : @inner ℝ S _ vkS vkS =
        ∑ t : Fin (Module.finrank ℝ S), (@inner ℝ S _ (b t) vkS) ^ 2 := by
      conv_lhs => rw [← hsum_repr]
      simp only [inner_sum, sum_inner]
      refine Finset.sum_congr rfl fun t _ => ?_
      have hrow : ∀ t' : Fin (Module.finrank ℝ S),
          @inner ℝ S _ (@inner ℝ S _ (b t') vkS • b t') (@inner ℝ S _ (b t) vkS • b t) =
            if t' = t then (@inner ℝ S _ (b t) vkS) ^ 2 else 0 := fun t' => by
        rw [real_inner_smul_left, real_inner_smul_right, hb_orth t' t]
        by_cases h : t' = t
        · subst h; simp [sq]
        · simp [h]
      rw [Finset.sum_congr rfl fun t' _ => hrow t', Finset.sum_ite_eq']
      simp
    calc ‖v k‖ ^ 2 = ‖vkS‖ ^ 2 := rfl
      _ = @inner ℝ S _ vkS vkS := (real_inner_self_eq_norm_sq vkS).symm
      _ = ∑ t : Fin (Module.finrank ℝ S), (@inner ℝ S _ (b t) vkS) ^ 2 := hnorm_sum
      _ = ∑ t : Fin (Module.finrank ℝ S), (@inner ℝ E _ (b t : E) (v k)) ^ 2 := rfl
  have hrow_le : ∀ t : Fin (Module.finrank ℝ S),
      ∑ k : Fin n, (@inner ℝ E _ (b t : E) (v k)) ^ 2 ≤ ‖colLinMap v‖ ^ 2 := fun t => by
    let α : EuclideanSpace ℝ (Fin n) :=
      (WithLp.linearEquiv 2 ℝ (Fin n → ℝ)).symm (fun k => @inner ℝ E _ (b t : E) (v k))
    have hα_sq : ‖α‖ ^ 2 = ∑ k : Fin n, (@inner ℝ E _ (b t : E) (v k)) ^ 2 := by
      rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]
      refine Finset.sum_congr rfl fun k _ => ?_
      change (@inner ℝ E _ (b t : E) (v k)) * (@inner ℝ E _ (b t : E) (v k)) = _
      exact (sq _).symm
    have hdot : @inner ℝ E _ (b t : E) (colLinMap v α) = ‖α‖ ^ 2 := by
      change @inner ℝ E _ (b t : E) (∑ k : Fin n, α k • v k) = _
      rw [inner_sum, hα_sq]
      refine Finset.sum_congr rfl fun k _ => ?_
      rw [real_inner_smul_right]
      change (@inner ℝ E _ (b t : E) (v k)) * (@inner ℝ E _ (b t : E) (v k)) = _
      exact (sq _).symm
    have hcs : ‖α‖ ^ 2 ≤ ‖colLinMap v‖ * ‖α‖ := by
      calc ‖α‖ ^ 2 = @inner ℝ E _ (b t : E) (colLinMap v α) := hdot.symm
        _ ≤ ‖(b t : E)‖ * ‖colLinMap v α‖ := real_inner_le_norm _ _
        _ = ‖colLinMap v α‖ := by rw [hb_norm_one t, one_mul]
        _ ≤ ‖colLinMap v‖ * ‖α‖ := (colLinMap v).le_opNorm α
    rw [← hα_sq]
    rcases eq_or_lt_of_le (norm_nonneg α) with h0 | hpos
    · rw [← h0]; nlinarith [norm_nonneg (colLinMap v)]
    · have hnorm_le : ‖α‖ ≤ ‖colLinMap v‖ := by nlinarith
      exact pow_le_pow_left₀ (norm_nonneg α) hnorm_le 2
  have hfrob : colFrobNormSq v ≤ (Module.finrank ℝ S : ℝ) * ‖colLinMap v‖ ^ 2 := by
    unfold colFrobNormSq
    simp_rw [hcol_parseval]
    rw [Finset.sum_comm]
    calc ∑ t : Fin (Module.finrank ℝ S), ∑ k : Fin n, (@inner ℝ E _ (b t : E) (v k)) ^ 2
        ≤ ∑ _t : Fin (Module.finrank ℝ S), ‖colLinMap v‖ ^ 2 :=
          Finset.sum_le_sum fun t _ => hrow_le t
      _ = (Module.finrank ℝ S : ℝ) * ‖colLinMap v‖ ^ 2 := by
          simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
  refine ⟨hrank, ?_⟩
  unfold stableRank
  split_ifs with h0
  · exact Nat.cast_nonneg _
  · have hpos : 0 < ‖colLinMap v‖ ^ 2 := sq_pos_of_pos (lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0))
    rw [div_le_iff₀ hpos]
    simpa [mul_comm] using hfrob

/-- Rank and stable-rank blowup of the `P × n` sample-indexed memorisation gradient matrix
`V_mem` (`v : Fin n → E`, one parameter-gradient column in `E` per training sample):
when each sample column decomposes into mutually orthogonal private memorisation directions
`p k` plus bounded shared overlap `s k` with `D_max + n * B_s² ≤ (3/2) * D_min`, `V_mem`
has full column rank `n` and `stableRank(V_mem) ≥ (2/3) * n` whenever `dim E = P ≥ n`
(even if `n` exceeds input dimension `d_in`). -/
private lemma sample_grad_matrix_rank_and_stableRank_blowup {n : ℕ} (hn : 0 < n) {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (v p s : Fin n → E) (hdecomp : ∀ k, v k = p k + s k)
    (hpriv_orth : ∀ k l, k ≠ l → @inner ℝ E _ (p k) (p l) = 0)
    (hpriv_shared : ∀ k l, @inner ℝ E _ (p k) (s l) = 0)
    {D_min D_max B_s : ℝ} (hD_pos : 0 < D_min)
    (hpriv_lb : ∀ k, D_min ≤ ‖p k‖ ^ 2)
    (hpriv_ub : ∀ k, ‖p k‖ ^ 2 ≤ D_max)
    (hshared_ub : ∀ k, ‖s k‖ ≤ B_s)
    (hdom : D_max + (n : ℝ) * B_s ^ 2 ≤ (3 / 2 : ℝ) * D_min) :
    Module.finrank ℝ (Submodule.span ℝ (Set.range v)) = n ∧
      (2 / 3 : ℝ) * (n : ℝ) ≤ stableRank v := by
  have hm_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr hn
  have hpriv_nz : ∀ k, p k ≠ 0 := fun k h0 => by
    have := hpriv_lb k; rw [h0, norm_zero] at this; linarith
  have hli : LinearIndependent ℝ v := by
    rw [Fintype.linearIndependent_iff]
    intro c hc j
    have hin : @inner ℝ E _ (p j) (∑ k : Fin n, c k • v k) = 0 := by rw [hc, inner_zero_right]
    rw [inner_sum] at hin
    have hterm : ∀ k : Fin n,
        @inner ℝ E _ (p j) (c k • v k) = if k = j then c j * ‖p j‖ ^ 2 else 0 := fun k => by
      rw [real_inner_smul_right, hdecomp k, inner_add_right, hpriv_shared j k, add_zero]
      by_cases hkj : k = j
      · subst hkj; simp
      · simp [hkj, hpriv_orth j k (Ne.symm hkj)]
    rw [Finset.sum_congr rfl fun k _ => hterm k, Finset.sum_ite_eq'] at hin
    simp only [Finset.mem_univ, ↓reduceIte] at hin
    have hpnz : ‖p j‖ ^ 2 ≠ 0 := (sq_pos_of_pos (norm_pos_iff.mpr (hpriv_nz j))).ne'
    exact (mul_eq_zero.mp hin).resolve_right hpnz
  have hfinrank : Module.finrank ℝ (Submodule.span ℝ (Set.range v)) = n := by
    rw [finrank_span_eq_card hli, Fintype.card_fin]
  have hDmax_pos : 0 < D_max := lt_of_lt_of_le hD_pos ((hpriv_lb ⟨0, hn⟩).trans (hpriv_ub ⟨0, hn⟩))
  have hden_pos : 0 < D_max + (n : ℝ) * B_s ^ 2 := by positivity
  have hfrob : (n : ℝ) * D_min ≤ colFrobNormSq v := by
    unfold colFrobNormSq
    have hpt : ∀ k : Fin n, D_min ≤ ‖v k‖ ^ 2 := fun k => by
      rw [hdecomp k, norm_add_sq_real, hpriv_shared k k]
      linarith [hpriv_lb k, sq_nonneg ‖s k‖]
    calc (n : ℝ) * D_min = ∑ _k : Fin n, D_min := by
          simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin]
      _ ≤ ∑ k : Fin n, ‖v k‖ ^ 2 := Finset.sum_le_sum fun k _ => hpt k
  have hop_sq : ‖colLinMap v‖ ^ 2 ≤ D_max + (n : ℝ) * B_s ^ 2 := by
    have hop_le : ‖colLinMap v‖ ≤ Real.sqrt (D_max + (n : ℝ) * B_s ^ 2) := by
      refine ContinuousLinearMap.opNorm_le_bound _ (Real.sqrt_nonneg _) fun α => ?_
      have hα_sq : ‖α‖ ^ 2 = ∑ k : Fin n, α k ^ 2 := by
        rw [← real_inner_self_eq_norm_sq, PiLp.inner_apply]
        refine Finset.sum_congr rfl fun k _ => ?_
        change α k * α k = α k ^ 2; exact (sq (α k)).symm
      have hsplit : colLinMap v α = (∑ k : Fin n, α k • p k) + ∑ k : Fin n, α k • s k := by
        change ∑ k : Fin n, α k • v k = _
        simp_rw [hdecomp, smul_add, Finset.sum_add_distrib]
      have horth_ps : @inner ℝ E _ (∑ k : Fin n, α k • p k) (∑ l : Fin n, α l • s l) = 0 := by
        rw [sum_inner]
        refine Finset.sum_eq_zero fun k _ => ?_
        rw [inner_sum]
        refine Finset.sum_eq_zero fun l _ => ?_
        rw [real_inner_smul_left, real_inner_smul_right, hpriv_shared k l, mul_zero, mul_zero]
      have hp_sq : ‖∑ k : Fin n, α k • p k‖ ^ 2 ≤ D_max * ‖α‖ ^ 2 := by
        rw [← real_inner_self_eq_norm_sq, sum_inner]
        have hterm : ∀ k : Fin n,
            @inner ℝ E _ (α k • p k) (∑ l : Fin n, α l • p l) = α k ^ 2 * ‖p k‖ ^ 2 := fun k => by
          rw [inner_sum]
          have hrow : ∀ l : Fin n,
              @inner ℝ E _ (α k • p k) (α l • p l) =
                if l = k then α k ^ 2 * ‖p k‖ ^ 2 else 0 := fun l => by
            rw [real_inner_smul_left, real_inner_smul_right]
            by_cases hlk : l = k
            · subst hlk; simp; ring
            · simp [hlk, hpriv_orth k l (Ne.symm hlk)]
          rw [Finset.sum_congr rfl fun l _ => hrow l, Finset.sum_ite_eq']
          simp
        rw [Finset.sum_congr rfl fun k _ => hterm k, hα_sq, Finset.mul_sum]
        exact Finset.sum_le_sum fun k _ => by
          simpa [mul_comm] using mul_le_mul_of_nonneg_left (hpriv_ub k) (sq_nonneg (α k))
      have hs_sq : ‖∑ k : Fin n, α k • s k‖ ^ 2 ≤ (n : ℝ) * B_s ^ 2 * ‖α‖ ^ 2 := by
        have hnorm_sum : ‖∑ k : Fin n, α k • s k‖ ≤ B_s * ∑ k : Fin n, |α k| := by
          calc ‖∑ k : Fin n, α k • s k‖
              ≤ ∑ k : Fin n, ‖α k • s k‖ := norm_sum_le _ _
            _ = ∑ k : Fin n, |α k| * ‖s k‖ := Finset.sum_congr rfl fun k _ => by
                  rw [norm_smul, Real.norm_eq_abs]
            _ ≤ ∑ k : Fin n, |α k| * B_s :=
                Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (hshared_ub k) (abs_nonneg _)
            _ = B_s * ∑ k : Fin n, |α k| := by rw [← Finset.sum_mul, mul_comm]
        have hsq1 : ‖∑ k : Fin n, α k • s k‖ ^ 2 ≤ (B_s * ∑ k : Fin n, |α k|) ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) hnorm_sum 2
        have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin n))
          (fun _ => (1 : ℝ)) (fun k => |α k|)
        have hcs' : (∑ k : Fin n, |α k|) ^ 2 ≤ (n : ℝ) * ‖α‖ ^ 2 := by
          simpa [hα_sq, Finset.sum_const, Finset.card_univ, Fintype.card_fin, sq_abs] using hcs
        calc ‖∑ k : Fin n, α k • s k‖ ^ 2
            ≤ B_s ^ 2 * (∑ k : Fin n, |α k|) ^ 2 := by nlinarith
          _ ≤ B_s ^ 2 * ((n : ℝ) * ‖α‖ ^ 2) := mul_le_mul_of_nonneg_left hcs' (sq_nonneg B_s)
          _ = (n : ℝ) * B_s ^ 2 * ‖α‖ ^ 2 := by ring
      have htot_sq : ‖colLinMap v α‖ ^ 2 ≤ (D_max + (n : ℝ) * B_s ^ 2) * ‖α‖ ^ 2 := by
        rw [hsplit, norm_add_sq_real, horth_ps]; linarith
      have hsq_rhs : (D_max + (n : ℝ) * B_s ^ 2) * ‖α‖ ^ 2 =
          (Real.sqrt (D_max + (n : ℝ) * B_s ^ 2) * ‖α‖) ^ 2 := by
        rw [mul_pow, Real.sq_sqrt hden_pos.le]
      rw [hsq_rhs] at htot_sq
      have hrhs_nn : 0 ≤ Real.sqrt (D_max + (n : ℝ) * B_s ^ 2) * ‖α‖ :=
        mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg α)
      nlinarith [norm_nonneg (colLinMap v α)]
    calc ‖colLinMap v‖ ^ 2 ≤ (Real.sqrt (D_max + (n : ℝ) * B_s ^ 2)) ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) hop_le 2
      _ = D_max + (n : ℝ) * B_s ^ 2 := Real.sq_sqrt hden_pos.le
  have hop_pos : 0 < ‖colLinMap v‖ := by
    by_contra h0
    have hze : ‖colLinMap v‖ = 0 := le_antisymm (not_lt.mp h0) (norm_nonneg _)
    have hv0 : colLinMap v = 0 := norm_eq_zero.mp hze
    have hcol0 : v ⟨0, hn⟩ = 0 := by
      have h := congrArg (fun T => T (EuclideanSpace.single ⟨0, hn⟩ (1 : ℝ))) hv0
      change ∑ k : Fin n, (EuclideanSpace.single ⟨0, hn⟩ (1 : ℝ) : EuclideanSpace ℝ (Fin n)) k • v k = 0 at h
      have hterm : ∀ k : Fin n,
          (EuclideanSpace.single ⟨0, hn⟩ (1 : ℝ) : EuclideanSpace ℝ (Fin n)) k • v k =
            if k = ⟨0, hn⟩ then v ⟨0, hn⟩ else 0 := fun k => by
        change (Pi.single ⟨0, hn⟩ (1 : ℝ) : Fin n → ℝ) k • v k = _
        by_cases hk : k = ⟨0, hn⟩
        · subst hk; simp
        · simp [hk]
      rw [Finset.sum_congr rfl fun k _ => hterm k, Finset.sum_ite_eq'] at h
      simpa using h
    have hlt := hpriv_lb ⟨0, hn⟩
    have hnorm0 : ‖v ⟨0, hn⟩‖ ^ 2 = 0 := by rw [hcol0, norm_zero]; norm_num
    rw [hdecomp ⟨0, hn⟩, norm_add_sq_real, hpriv_shared ⟨0, hn⟩ ⟨0, hn⟩] at hnorm0
    linarith [sq_nonneg ‖s ⟨0, hn⟩‖]
  have hsr : (2 / 3 : ℝ) * (n : ℝ) ≤ stableRank v := by
    unfold stableRank
    rw [ite_eq_right hop_pos.ne']
    have h1 : ((n : ℝ) * D_min) / (D_max + (n : ℝ) * B_s ^ 2) ≤ colFrobNormSq v / ‖colLinMap v‖ ^ 2 :=
      div_le_div₀ (le_trans (mul_nonneg hm_pos.le hD_pos.le) hfrob) hfrob (sq_pos_of_pos hop_pos) hop_sq
    have h2 : (2 / 3 : ℝ) * (n : ℝ) ≤ ((n : ℝ) * D_min) / (D_max + (n : ℝ) * B_s ^ 2) := by
      rw [le_div_iff₀ hden_pos]
      nlinarith
    exact h2.trans h1
  exact ⟨hfinrank, hsr⟩

/-- **Theorem 5.2 (Two-Timescale Separation, Coherent Stratum Cap, and `V_mem` Rank Blowup)**:
1. **Two-timescale separation (`T_fit < T_mem`)**: under label-flip noise `ρ ∈ (0, 1/2)` with
   scale separation `g_m < g_c` and step resolution `η * g_c * g_m ≤ M₀ * (g_c - g_m)`,
   plain finite-step CE-SGD satisfies `T_fit < T_mem` and opens a non-empty generalization window
   `[T_fit, T_mem)` on which `m_c t ≥ M₀`, `m_mem t < M₀`, `m_c t - m_mem t > 0`,
   `ceFisherWeight (m_c t) ≤ exp (-M₀)`, and `1/2 < ceProb (m_c t - m_mem t)`.
   At pure random labels `ρ = 1/2`, net clean drift vanishes (`noisyCoarseResidual (1/2) 0 0 = 0`).
2. **Coherent Cross-Hessian cap vs. `P × n` sample-gradient memorisation blowup**:
   on a `p_k`-dimensional coherent stratum `S`, both algebraic rank and stable rank of `v_coh`
   remain `≤ p_k` independently of `n` and width `W`; upon entering memorisation, the `P × n`
   sample-indexed memorisation gradient matrix `V_mem` (`v_mem : Fin n → E`, with `n` per-sample
   columns in parameter space `E` of dimension `P ≥ n`, even when `n > d_in`) with almost-orthogonal
   private/shared columns (`D_max + n * B_s² ≤ (3/2) D_min`) achieves full algebraic rank `n`
   and `stableRank(V_mem) ≥ (2/3) * n`. -/
theorem theorem_5_2_two_timescale_separation_and_rank_blowup
    -- (1) Two-timescale separation
    {m_c m_mem : ℕ → ℝ} {M₀ η c_c c_m rho s_c s_mem : ℝ}
    (hM₀ : 0 < M₀) (hη : 0 < η) (hcc : 0 < c_c) (hcm : 0 < c_m)
    (hrho0 : 0 < rho) (hrho1 : rho < 1 / 2) (hsc : 0 < s_c) (hsm : 0 < s_mem)
    (hmc0 : 0 ≤ m_c 0) (hmm0 : m_mem 0 ≤ 0)
    (hc_drift : ∀ t : ℕ, m_c t < M₀ →
      m_c t + η * (c_c * (1 - 2 * rho) * s_c ^ 2) ≤ m_c (t + 1))
    (hc_inv : ∀ t : ℕ, M₀ ≤ m_c t → M₀ ≤ m_c (t + 1))
    (hm_ub : ∀ t : ℕ, m_mem (t + 1) ≤ m_mem t + η * (c_m * rho * s_mem ^ 2))
    (hcmp : c_m * rho * s_mem ^ 2 < c_c * (1 - 2 * rho) * s_c ^ 2)
    (hsep : η * (c_c * (1 - 2 * rho) * s_c ^ 2) * (c_m * rho * s_mem ^ 2) ≤
      M₀ * (c_c * (1 - 2 * rho) * s_c ^ 2 - c_m * rho * s_mem ^ 2))
    -- (2) Coherent Cross-Hessian cap vs. P × n sample-indexed memorisation matrix V_mem (v_mem)
    {n : ℕ} (hn : 0 < n) {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (S : Submodule ℝ E) [FiniteDimensional ℝ S]
    (v_coh : Fin n → E) (hv_coh : ∀ k : Fin n, v_coh k ∈ S)
    (v_mem p_priv s_sh : Fin n → E) (hdecomp : ∀ k, v_mem k = p_priv k + s_sh k)
    (hpriv_orth : ∀ k l, k ≠ l → @inner ℝ E _ (p_priv k) (p_priv l) = 0)
    (hpriv_shared : ∀ k l, @inner ℝ E _ (p_priv k) (s_sh l) = 0)
    {D_min D_max B_s : ℝ} (hD_pos : 0 < D_min)
    (hpriv_lb : ∀ k, D_min ≤ ‖p_priv k‖ ^ 2) (hpriv_ub : ∀ k, ‖p_priv k‖ ^ 2 ≤ D_max)
    (hshared_ub : ∀ k, ‖s_sh k‖ ≤ B_s)
    (hdom : D_max + (n : ℝ) * B_s ^ 2 ≤ (3 / 2 : ℝ) * D_min) :
    -- (1) Two-timescale separation + ρ = 1/2 collapse
    (let T_fit := tFit M₀ η c_c rho s_c
     let T_mem := tMem M₀ η c_m rho s_mem
     T_fit < T_mem ∧
       (∀ t : ℕ, T_fit ≤ t → t < T_mem →
         M₀ ≤ m_c t ∧ m_mem t < M₀ ∧ 0 < m_c t - m_mem t ∧
           ceFisherWeight (m_c t) ≤ Real.exp (-M₀) ∧
           1 / 2 < ceProb (m_c t - m_mem t)) ∧
       noisyCoarseResidual (1 / 2) 0 0 = 0) ∧
    -- (2) Coherent rank cap (≤ p_k) vs. P × n sample-gradient matrix V_mem blowup (= n, ≥ (2/3) n)
    ((Module.finrank ℝ (Submodule.span ℝ (Set.range v_coh)) ≤ Module.finrank ℝ S ∧
        stableRank v_coh ≤ (Module.finrank ℝ S : ℝ)) ∧
      (Module.finrank ℝ (Submodule.span ℝ (Set.range v_mem)) = n ∧
        (2 / 3 : ℝ) * (n : ℝ) ≤ stableRank v_mem)) := by
  let g_c := c_c * (1 - 2 * rho) * s_c ^ 2
  let g_m := c_m * rho * s_mem ^ 2
  have hg_c_pos : 0 < g_c := mul_pos (mul_pos hcc (by linarith)) (sq_pos_of_pos hsc)
  have hg_m_pos : 0 < g_m := mul_pos (mul_pos hcm hrho0) (sq_pos_of_pos hsm)
  have hstrict : tFit M₀ η c_c rho s_c < tMem M₀ η c_m rho s_mem :=
    coarse_crosses_before_fine hM₀ hη hg_m_pos hcmp hsep
  have hfit_reached : M₀ ≤ m_c (tFit M₀ η c_c rho s_c) := by
    by_contra hlt
    push Not at hlt
    have hbelow : ∀ t : ℕ, t ≤ tFit M₀ η c_c rho s_c → m_c t < M₀ := by
      intro t ht
      induction hrem : tFit M₀ η c_c rho s_c - t generalizing t with
      | zero =>
        have heq : t = tFit M₀ η c_c rho s_c := by omega
        subst heq; exact hlt
      | succ k ih =>
        have hrec := ih (t + 1) (by omega) (by omega)
        by_contra hge
        push Not at hge
        linarith [hc_inv t hge]
    have hlin : ∀ t : ℕ, t ≤ tFit M₀ η c_c rho s_c → m_c 0 + (t : ℝ) * (η * g_c) ≤ m_c t := by
      intro t ht
      induction t with
      | zero => simp
      | succ k ih =>
        have hk : k ≤ tFit M₀ η c_c rho s_c := by omega
        have hstep := hc_drift k (hbelow k hk)
        have hcast : ((k + 1 : ℕ) : ℝ) * (η * g_c) = (k : ℝ) * (η * g_c) + (η * g_c) := by
          push_cast; ring
        linarith [ih hk]
    have hgeM : M₀ ≤ (tFit M₀ η c_c rho s_c : ℝ) * (η * g_c) :=
      (crossingTime_spec (M₀ := M₀) hη hg_c_pos).1
    linarith [hlin (tFit M₀ η c_c rho s_c) le_rfl]
  have hfit_all : ∀ t : ℕ, tFit M₀ η c_c rho s_c ≤ t → M₀ ≤ m_c t := by
    intro t ht
    obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le ht
    induction k with
    | zero => simpa using hfit_reached
    | succ k ih =>
      simpa [Nat.add_assoc] using hc_inv (tFit M₀ η c_c rho s_c + k) (ih (by omega))
  have hmm_lin : ∀ t : ℕ, m_mem t ≤ (t : ℝ) * (η * g_m) := by
    intro t
    induction t with
    | zero => simpa using hmm0
    | succ k ih =>
      have hcast : ((k + 1 : ℕ) : ℝ) * (η * g_m) = (k : ℝ) * (η * g_m) + (η * g_m) := by
        push_cast; ring
      linarith [hm_ub k]
  have hwindow : ∀ t : ℕ, tFit M₀ η c_c rho s_c ≤ t → t < tMem M₀ η c_m rho s_mem →
      M₀ ≤ m_c t ∧ m_mem t < M₀ ∧ 0 < m_c t - m_mem t ∧
        ceFisherWeight (m_c t) ≤ Real.exp (-M₀) ∧
        1 / 2 < ceProb (m_c t - m_mem t) := by
    intro t ht1 ht2
    have hmc_ge : M₀ ≤ m_c t := hfit_all t ht1
    have hmm_lt : m_mem t < M₀ :=
      lt_of_le_of_lt (hmm_lin t) ((crossingTime_spec (M₀ := M₀) hη hg_m_pos).2 t ht2)
    have hcorr_pos : 0 < m_c t - m_mem t := by linarith
    have hnotch : ceFisherWeight (m_c t) ≤ Real.exp (-M₀) :=
      (ceFisherWeight_le_exp_neg (m_c t)).trans (Real.exp_le_exp.mpr (by linarith))
    exact ⟨hmc_ge, hmm_lt, hcorr_pos, hnotch, ceProb_gt_half_of_pos hcorr_pos⟩
  have hrand : noisyCoarseResidual (1 / 2) 0 0 = 0 := by
    unfold noisyCoarseResidual
    rw [sub_zero, ceProb_zero]
    norm_num
  have hcap := stableRank_le_finrank v_coh S hv_coh
  have hblow := sample_grad_matrix_rank_and_stableRank_blowup hn v_mem p_priv s_sh
    hdecomp hpriv_orth hpriv_shared hD_pos hpriv_lb hpriv_ub hshared_ub hdom
  exact ⟨⟨hstrict, hwindow, hrand⟩, ⟨hcap, hblow⟩⟩

end
end
end Paper.Ch5
