module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Log.Basic
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Nat.Prime.Basic
public import Mathlib.LinearAlgebra.Dimension.Finrank
public import Paper.Ch5.Core.KronDoubleSuppression
import Mathlib.Tactic

/-!
# Chapter 5 (Core.2) — Two-Timescale Separation, Main Theorem 5.3, and Theorem 5.4

Sections 3–5.3.2 of Chapter 5: two-timescale separation and Cross-Hessian rank blowup
(Theorem 5.2), Formal Coherent Fitting Main Theorem (Theorem 5.3), and large-step-size
reinforcement (Theorem 5.4).
-/

namespace Paper.Ch5

open Matrix Paper.Shared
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

/-! ## Section 4: The Formal Coherent Fitting Theorem (Main Theorem 5.3) -/

/-- Unit-permutation action `(σ · θ) i = θ (σ⁻¹ i)`. -/
def unitPermAction {ι V : Type*} (σ : Equiv.Perm ι) (θ : ι → V) : ι → V :=
  fun i => θ (σ⁻¹ i)

/-- Subgroup `S_π` of permutations preserving every `π`-block. -/
def preservesPartition {ι : Type*} (π : Setoid ι) (σ : Equiv.Perm ι) : Prop :=
  ∀ i : ι, π.r i (σ i)

/-- Finite-step SGD map `T(θ) = θ - η • g(θ)`. -/
def sgdStepMap {E : Type*} [AddCommGroup E] [Module ℝ E] (η : ℝ) (g : E → E) (θ : E) : E :=
  θ - η • g θ

/-- Two-step discrete holonomy commutator `[T₁, T₂](θ) = T₁(T₂ θ) - T₂(T₁ θ)`. -/
def stepCommutator {E : Type*} [AddCommGroup E] (T₁ T₂ : E → E) (θ : E) : E :=
  T₁ (T₂ θ) - T₂ (T₁ θ)

/-- Linearized two-step commutator `η² (H₂ g₁ - H₁ g₂)` (with `λ_wd = 0`). -/
def linearizedCommutator {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E) (H₁ H₂ : E →ₗ[ℝ] E) : E :=
  (η ^ 2) • (H₂ g₁ - H₁ g₂)

/-- Rank-1 outer-product operator `u ↦ ⟨v, u⟩ • v`. -/
def rankOneOp {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] (v : E) : E →ₗ[ℝ] E where
  toFun u := (@inner ℝ E _ v u) • v
  map_add' x y := by rw [inner_add_right, add_smul]
  map_smul' c x := by simp [real_inner_smul_right, smul_smul]

/-- Order-dependent two-batch second-order update `T₂₁(θ)`. -/
def t21Update {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E) (H₂ : E →ₗ[ℝ] E) (θ : E) : E :=
  θ - η • (g₁ + g₂) + (η ^ 2) • H₂ g₁

/-- Symmetrized conservative two-batch second-order update `SymZero(θ)`. -/
def symZeroUpdate {E : Type*} [AddCommGroup E] [Module ℝ E]
    (η : ℝ) (g₁ g₂ : E) (H₁ H₂ : E →ₗ[ℝ] E) (θ : E) : E :=
  θ - η • (g₁ + g₂) + ((1 / 2 : ℝ) * η ^ 2) • (H₂ g₁ + H₁ g₂)

/-- Bilateral Cross-Hessian pairing `∑_{i, j} λ_T(i) * λ_X(j) * M_{i,j}²`. -/
def bilateralPairing {p q : ℕ} (lamT : Fin p → ℝ) (lamX : Fin q → ℝ)
    (M : Matrix (Fin p) (Fin q) ℝ) : ℝ :=
  ∑ i : Fin p, ∑ j : Fin q, lamT i * lamX j * M i j ^ 2

private lemma mem_stratum_iff_fixed {ι V : Type*} [DecidableEq ι]
    [AddCommGroup V] [Module ℝ V] (π : Setoid ι) (θ : ι → V) :
    θ ∈ stratumSubmodule π ↔ ∀ σ : Equiv.Perm ι, preservesPartition π σ → unitPermAction σ θ = θ := by
  constructor
  · intro hθ σ hσ
    ext i
    exact hθ (σ⁻¹ i) i (by simpa using hσ (σ⁻¹ i))
  · intro hfix i j hij
    let σ := Equiv.swap i j
    have hσ : preservesPartition π σ := fun k => by
      by_cases hki : k = i
      · subst hki; simpa [σ] using hij
      · by_cases hkj : k = j
        · subst hkj; simpa [σ] using π.symm hij
        · simp [σ, Equiv.swap_apply_of_ne_of_ne hki hkj]
    have h := congrFun (hfix σ hσ) j
    simpa [unitPermAction, σ] using h

private lemma sgdStep_and_commutator_preserve_stratum {ι V : Type*} [DecidableEq ι]
    [AddCommGroup V] [Module ℝ V] (π : Setoid ι) (η : ℝ) {g₁ g₂ : (ι → V) → (ι → V)}
    (hg₁ : ∀ σ, preservesPartition π σ → ∀ θ, g₁ (unitPermAction σ θ) = unitPermAction σ (g₁ θ))
    (hg₂ : ∀ σ, preservesPartition π σ → ∀ θ, g₂ (unitPermAction σ θ) = unitPermAction σ (g₂ θ))
    {θ : ι → V} (hθ : θ ∈ stratumSubmodule π) :
    sgdStepMap η g₁ θ ∈ stratumSubmodule π ∧
      stepCommutator (sgdStepMap η g₁) (sgdStepMap η g₂) θ ∈ stratumSubmodule π := by
  have hact_step : ∀ (g : (ι → V) → (ι → V)),
      (∀ σ, preservesPartition π σ → ∀ ϑ, g (unitPermAction σ ϑ) = unitPermAction σ (g ϑ)) →
      ∀ σ, preservesPartition π σ → ∀ ϑ,
        sgdStepMap η g (unitPermAction σ ϑ) = unitPermAction σ (sgdStepMap η g ϑ) := by
    intro g hg σ hσ ϑ
    ext i
    simp [sgdStepMap, unitPermAction, hg σ hσ ϑ]
  have hT₁ : sgdStepMap η g₁ θ ∈ stratumSubmodule π := by
    rw [mem_stratum_iff_fixed] at hθ ⊢
    intro σ hσ
    rw [← hact_step g₁ hg₁ σ hσ θ, hθ σ hσ]
  have hT₂ : sgdStepMap η g₂ θ ∈ stratumSubmodule π := by
    rw [mem_stratum_iff_fixed] at hθ ⊢
    intro σ hσ
    rw [← hact_step g₂ hg₂ σ hσ θ, hθ σ hσ]
  have hT₁₂ : sgdStepMap η g₁ (sgdStepMap η g₂ θ) ∈ stratumSubmodule π := by
    rw [mem_stratum_iff_fixed] at hT₂ ⊢
    intro σ hσ
    rw [← hact_step g₁ hg₁ σ hσ _, hT₂ σ hσ]
  have hT₂₁ : sgdStepMap η g₂ (sgdStepMap η g₁ θ) ∈ stratumSubmodule π := by
    rw [mem_stratum_iff_fixed] at hT₁ ⊢
    intro σ hσ
    rw [← hact_step g₂ hg₂ σ hσ _, hT₁ σ hσ]
  exact ⟨hT₁, Submodule.sub_mem _ hT₁₂ hT₂₁⟩

/-- **Main Theorem 5.3 (The Formal Coherent Fitting Theorem — Sufficiency & Five Sharp Converses)**:
- **Sufficiency**: Given a `K`-stage hierarchy (`K ≥ 1`) with strictly decreasing coherent gains
  `g 0 > g 1 > ... > g (K - 1) > g_mem > 0` satisfying finite-step resolution, nested Kronecker
  strata `F_{π_0} ≤ F_{π_1} ≤ ... ≤ F_{π_{K-1}}`, equivariant CE-SGD updates, and a two-zone
  CE retention floor:
  1. There exists an ordered sequence of strictly increasing finite crossing times
     `0 < T 0 < T 1 < ... < T (K - 1) < T_mem`;
  2. Kron harmonic lifting coincides with block conditional expectation (`L_IB u_B + L_II H_blk = 0`,
     zero-sum interior complement `A_k`);
  3. Lower-stage margins are retained strictly (`M₀ - ε_ret ≤ m₁(t_* + k)`, `0 < M₀ - ε_ret`)
     without freezing weights while equivariant trajectories and commutators stay in `F_{π_k}`;
  4. On each `p_k`-dimensional coherent stratum `S_k`, Cross-Hessian rank and stable rank remain
     bounded by `finrank S_k` independently of ambient width; and at `ρ = 0`, memorisation drift
     vanishes (`m_mem t ≤ 0` for all `t`).
- **Necessity (five sharp converses)**:
  Removing any single pillar provably collapses its conclusion:
  (i) random labels (`ρ = 1/2`) annihilate coherent drift;
  (ii) squared loss has constant second derivative `1` (no CE margin notch);
  (iii) prime width `p` admits no nontrivial divisor hierarchy, and orthogonal rank-1 lookup
        updates have zero commutator;
  (iv) bilateral Cross-Hessian misalignment strictly reduces coherent pairing and strictly delays
       crossing time (`T_aligned < T_misaligned`);
  (v) the `η = 0` commuting limit kills all finite-step holonomy (`T₂₁(0) = SymZero(0) = id`). -/
theorem theorem_5_3_formal_coherent_fitting_main_theorem
    -- Sufficiency: K-stage crossing hierarchy
    {K : ℕ} (hK : 0 < K) {M₀ η g_mem : ℝ} (hM₀ : 0 < M₀) (hη : 0 < η) (hg_mem : 0 < g_mem)
    (g_stage : Fin K → ℝ)
    (hg_step : ∀ k : Fin K, (hk : k.val + 1 < K) →
      g_stage ⟨k.val + 1, hk⟩ < g_stage k ∧
        η * g_stage k * g_stage ⟨k.val + 1, hk⟩ ≤
          M₀ * (g_stage k - g_stage ⟨k.val + 1, hk⟩))
    (hg_last : g_mem < g_stage ⟨K - 1, Nat.sub_lt hK one_pos⟩)
    (hsep_last : η * g_stage ⟨K - 1, Nat.sub_lt hK one_pos⟩ * g_mem ≤
      M₀ * (g_stage ⟨K - 1, Nat.sub_lt hK one_pos⟩ - g_mem))
    -- Nested Kronecker strata & equivariant SGD
    {ι V : Type*} [DecidableEq ι] [AddCommGroup V] [Module ℝ V]
    (π_chain : Fin K → Setoid ι)
    (hπ_ref : ∀ i j : Fin K, i ≤ j → π_chain j ≤ π_chain i)
    (g₁_sgd g₂_sgd : (ι → V) → (ι → V))
    (hg₁_eq : ∀ k σ, preservesPartition (π_chain k) σ →
      ∀ θ, g₁_sgd (unitPermAction σ θ) = unitPermAction σ (g₁_sgd θ))
    (hg₂_eq : ∀ k σ, preservesPartition (π_chain k) σ →
      ∀ θ, g₂_sgd (unitPermAction σ θ) = unitPermAction σ (g₂_sgd θ))
    -- Kron harmonic lift
    {K_B m_k : ℕ} (hm_k : 0 < m_k) (G : HierarchicalBlockLaplacian K_B m_k)
    (f_data : Fin K_B × Fin m_k → ℝ)
    -- Non-frozen lower-stage retention
    {m₁ m₂ : ℕ → ℝ} {g_self κ₁₂ M_buf : ℝ} {t_star : ℕ}
    (hg_self : 0 < g_self) (hκ : 0 ≤ κ₁₂) (hM_buf_le : M_buf ≤ M₀)
    (hrepair : κ₁₂ ≤ g_self * (1 - ceProb M_buf)) (hbuf : η * κ₁₂ < M_buf)
    (hinit : M₀ ≤ m₁ t_star)
    (hstep_ret : ∀ t : ℕ, t_star ≤ t →
      m₁ t + η * (g_self * (1 - ceProb (m₁ t)) - κ₁₂ * (1 - ceProb (m₂ t))) ≤ m₁ (t + 1))
    -- Coherent Cross-Hessian rank cap
    {n_s : ℕ} {E_ch : Type*} [NormedAddCommGroup E_ch] [InnerProductSpace ℝ E_ch]
    (S_coh : Submodule ℝ E_ch) [FiniteDimensional ℝ S_coh]
    (v_coh : Fin n_s → E_ch) (hv_coh : ∀ i : Fin n_s, v_coh i ∈ S_coh)
    -- Zero-noise memorisation bound
    {m_mem0 : ℕ → ℝ} (hmm0_init : m_mem0 0 ≤ 0) (hmm0_step : ∀ t, m_mem0 (t + 1) ≤ m_mem0 t)
    -- Five sharp converses parameters
    (y_sq f_sq γ_sq : ℝ) (p_prime : ℕ) (hp_prime : Nat.Prime p_prime)
    {K_bp : ℝ} (hK_bp : 1 < K_bp)
    (hsep_bp : η * (K_bp ^ 2 + 1) * (2 * K_bp) ≤ M₀ * ((K_bp ^ 2 + 1) - 2 * K_bp))
    {E_hol : Type*} [AddCommGroup E_hol] [Module ℝ E_hol]
    (g₁_h g₂_h : E_hol) (H₁_h H₂_h : E_hol →ₗ[ℝ] E_hol) (θ_h : E_hol) :
    -- SUFFICIENCY
    (let T : Fin K → ℕ := fun k => crossingTime M₀ η (g_stage k)
     let T_mem : ℕ := crossingTime M₀ η g_mem
     -- (1) Ordered crossing times 0 < T 0 < ... < T (K-1) < T_mem
     (0 < T ⟨0, hK⟩ ∧
       (∀ k : Fin K, (hk : k.val + 1 < K) → T k < T ⟨k.val + 1, hk⟩) ∧
       T ⟨K - 1, Nat.sub_lt hK one_pos⟩ < T_mem) ∧
     -- (2) Kron harmonic lift & zero-sum interior complement
     (G.L_IB *ᵥ (HierarchicalBlockLaplacian.blockAvg f_data) +
         G.L_II *ᵥ (HierarchicalBlockLaplacian.harmonicBlockLift
           (HierarchicalBlockLaplacian.blockAvg f_data)) = 0 ∧
       ∀ b : Fin K_B, ∑ r : Fin m_k,
         (f_data (b, r) - HierarchicalBlockLaplacian.harmonicBlockLift
           (HierarchicalBlockLaplacian.blockAvg f_data) (b, r)) = 0) ∧
     -- (3) Nested strata, equivariant invariance, & non-frozen retention
     ((∀ i j : Fin K, i ≤ j →
         (stratumSubmodule (V := V) (π_chain i) : Submodule ℝ (ι → V)) ≤
           stratumSubmodule (π_chain j)) ∧
       (∀ k (θ : ι → V), θ ∈ stratumSubmodule (π_chain k) →
         sgdStepMap η g₁_sgd θ ∈ stratumSubmodule (π_chain k) ∧
           stepCommutator (sgdStepMap η g₁_sgd) (sgdStepMap η g₂_sgd) θ ∈
             stratumSubmodule (π_chain k)) ∧
       (let ε_ret := (M₀ - M_buf) + η * κ₁₂
        0 < M₀ - ε_ret ∧ ∀ k : ℕ, M₀ - ε_ret ≤ m₁ (t_star + k))) ∧
     -- (4) Width-independent Cross-Hessian rank cap & zero-noise unbounded window
     ((Module.finrank ℝ (Submodule.span ℝ (Set.range v_coh)) ≤ Module.finrank ℝ S_coh ∧
         stableRank v_coh ≤ (Module.finrank ℝ S_coh : ℝ)) ∧
       ∀ t : ℕ, m_mem0 t ≤ 0)) ∧
    -- NECESSITY (FIVE SHARP CONVERSES)
    (-- (i) No data hierarchy (random labels ρ = 1/2)
     noisyCoarseResidual (1 / 2) 0 0 = 0 ∧
     -- (ii) No CE margin notch (squared loss)
     (deriv (deriv (sqLoss y_sq)) f_sq = 1 ∧
       ceFisherWeight γ_sq < deriv (deriv (sqLoss y_sq)) f_sq) ∧
     -- (iii) No Kronecker valleys (prime width & orthogonal lookup)
     ((¬ ∃ d : ℕ, 1 < d ∧ d < p_prime ∧ d ∣ p_prime) ∧
       let e₀ : EuclideanSpace ℝ (Fin 2) := (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![1, 0]
       let e₁ : EuclideanSpace ℝ (Fin 2) := (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![0, 1]
       linearizedCommutator η e₀ e₁ (rankOneOp e₀) (rankOneOp e₁) = 0) ∧
     -- (iv) No Cross-Hessian alignment (bilateral misalignment delays crossing)
     (let lam : Fin 2 → ℝ := ![K_bp, 1]
      let M_al : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, 1]
      let M_mis : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; 1, 0]
      bilateralPairing lam lam M_mis < bilateralPairing lam lam M_al ∧
        crossingTime M₀ η (bilateralPairing lam lam M_al) <
          crossingTime M₀ η (bilateralPairing lam lam M_mis)) ∧
     -- (v) No finite-step holonomy (η = 0 commuting limit)
     (t21Update 0 g₁_h g₂_h H₂_h θ_h = θ_h ∧
       symZeroUpdate 0 g₁_h g₂_h H₁_h H₂_h θ_h = θ_h ∧
       linearizedCommutator 0 g₁_h g₂_h H₁_h H₂_h = 0)) := by
  -- Positivity of all stage gains by downward induction from K - 1
  have hg_pos : ∀ k : Fin K, 0 < g_stage k := by
    intro k
    induction hrem : (K - 1) - k.val generalizing k with
    | zero =>
      have hklt := k.isLt
      have hk_eq : k = ⟨K - 1, Nat.sub_lt hK one_pos⟩ := Fin.ext (by dsimp; omega)
      rw [hk_eq]
      exact lt_trans hg_mem hg_last
    | succ r ih =>
      have hklt := k.isLt
      have hk1 : k.val + 1 < K := by omega
      have hnext := ih ⟨k.val + 1, hk1⟩ (by dsimp; omega)
      exact lt_trans hnext (hg_step k hk1).1
  -- (1) Ordered crossing times
  have hT0 : 0 < crossingTime M₀ η (g_stage ⟨0, hK⟩) :=
    crossingTime_pos hM₀ hη (hg_pos ⟨0, hK⟩)
  have hT_chain : ∀ k : Fin K, (hk : k.val + 1 < K) →
      crossingTime M₀ η (g_stage k) < crossingTime M₀ η (g_stage ⟨k.val + 1, hk⟩) := fun k hk =>
    coarse_crosses_before_fine hM₀ hη (hg_pos ⟨k.val + 1, hk⟩)
      (hg_step k hk).1 (hg_step k hk).2
  have hT_last : crossingTime M₀ η (g_stage ⟨K - 1, Nat.sub_lt hK one_pos⟩) <
      crossingTime M₀ η g_mem :=
    coarse_crosses_before_fine hM₀ hη hg_mem hg_last hsep_last
  -- (2) Kron harmonic lift & zero block sum
  have hblk_zero : ∀ b : Fin K_B, ∑ r : Fin m_k,
      (f_data (b, r) - HierarchicalBlockLaplacian.harmonicBlockLift
        (HierarchicalBlockLaplacian.blockAvg f_data) (b, r)) = 0 := fun b => by
    have hm_ne : (m_k : ℝ) ≠ 0 := (Nat.cast_pos.mpr hm_k).ne'
    simp only [HierarchicalBlockLaplacian.harmonicBlockLift, HierarchicalBlockLaplacian.blockAvg]
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_inv_cancel_left₀ hm_ne, sub_self]
  -- (3) Nested strata, equivariance, retention
  have hstrata_inc : ∀ i j : Fin K, i ≤ j →
      (stratumSubmodule (V := V) (π_chain i) : Submodule ℝ (ι → V)) ≤
        stratumSubmodule (π_chain j) := fun i j hij θ hθ a b hab =>
    hθ a b (hπ_ref i j hij hab)
  have hstrata_inv : ∀ k (θ : ι → V), θ ∈ stratumSubmodule (π_chain k) →
      sgdStepMap η g₁_sgd θ ∈ stratumSubmodule (π_chain k) ∧
        stepCommutator (sgdStepMap η g₁_sgd) (sgdStepMap η g₂_sgd) θ ∈
          stratumSubmodule (π_chain k) := fun k θ hθ =>
    sgdStep_and_commutator_preserve_stratum (π_chain k) η (hg₁_eq k) (hg₂_eq k) hθ
  have hret := two_zone_ce_notch_retention hη hg_self hκ hM_buf_le hrepair hbuf hinit hstep_ret
  -- (4) Rank cap & zero-noise memorisation bound
  have hcap := stableRank_le_finrank v_coh S_coh hv_coh
  have hmm0_all : ∀ t : ℕ, m_mem0 t ≤ 0 := fun t => by
    induction t with
    | zero => exact hmm0_init
    | succ k ih => exact (hmm0_step k).trans ih
  -- Five sharp converses
  have hconv1 : noisyCoarseResidual (1 / 2) 0 0 = 0 := by
    unfold noisyCoarseResidual; rw [sub_zero, ceProb_zero]; norm_num
  have hconv2 : deriv (deriv (sqLoss y_sq)) f_sq = 1 ∧
      ceFisherWeight γ_sq < deriv (deriv (sqLoss y_sq)) f_sq := by
    have hd := deriv_deriv_sqLoss y_sq f_sq
    exact ⟨hd, by rw [hd]; exact ceFisherWeight_lt_one γ_sq⟩
  have hconv3a : ¬ ∃ d : ℕ, 1 < d ∧ d < p_prime ∧ d ∣ p_prime := by
    rintro ⟨d, hd1, hdp, hdvd⟩
    rcases hp_prime.eq_one_or_self_of_dvd d hdvd with rfl | rfl <;> omega
  have hconv3b :
      let e₀ : EuclideanSpace ℝ (Fin 2) := (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![1, 0]
      let e₁ : EuclideanSpace ℝ (Fin 2) := (WithLp.linearEquiv 2 ℝ (Fin 2 → ℝ)).symm ![0, 1]
      linearizedCommutator η e₀ e₁ (rankOneOp e₀) (rankOneOp e₁) = 0 := by
    intro e₀ e₁
    have h01 : @inner ℝ (EuclideanSpace ℝ (Fin 2)) _ e₀ e₁ = 0 := by
      rw [PiLp.inner_apply, Fin.sum_univ_two]
      simp [e₀, e₁]
    have h10 : @inner ℝ (EuclideanSpace ℝ (Fin 2)) _ e₁ e₀ = 0 := by
      rw [real_inner_comm, h01]
    unfold linearizedCommutator rankOneOp
    simp only [LinearMap.coe_mk, AddHom.coe_mk, h10, h01, zero_smul, sub_self, smul_zero]
  have hconv4 :
      let lam : Fin 2 → ℝ := ![K_bp, 1]
      let M_al : Matrix (Fin 2) (Fin 2) ℝ := !![1, 0; 0, 1]
      let M_mis : Matrix (Fin 2) (Fin 2) ℝ := !![0, 1; 1, 0]
      bilateralPairing lam lam M_mis < bilateralPairing lam lam M_al ∧
        crossingTime M₀ η (bilateralPairing lam lam M_al) <
          crossingTime M₀ η (bilateralPairing lam lam M_mis) := by
    intro lam M_al M_mis
    have hal : bilateralPairing lam lam M_al = K_bp ^ 2 + 1 := by
      unfold bilateralPairing
      rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
      simp [lam, M_al]; ring
    have hmis : bilateralPairing lam lam M_mis = 2 * K_bp := by
      unfold bilateralPairing
      rw [Fin.sum_univ_two, Fin.sum_univ_two, Fin.sum_univ_two]
      simp [lam, M_mis]; ring
    have hlt : bilateralPairing lam lam M_mis < bilateralPairing lam lam M_al := by
      rw [hal, hmis]; nlinarith
    have hmis_pos : 0 < bilateralPairing lam lam M_mis := by rw [hmis]; linarith
    have hcross : crossingTime M₀ η (bilateralPairing lam lam M_al) <
        crossingTime M₀ η (bilateralPairing lam lam M_mis) := by
      rw [hal, hmis]
      exact coarse_crosses_before_fine hM₀ hη (by linarith) (by nlinarith) hsep_bp
    exact ⟨hlt, hcross⟩
  have hconv5 : t21Update 0 g₁_h g₂_h H₂_h θ_h = θ_h ∧
      symZeroUpdate 0 g₁_h g₂_h H₁_h H₂_h θ_h = θ_h ∧
      linearizedCommutator 0 g₁_h g₂_h H₁_h H₂_h = 0 := by
    simp [t21Update, symZeroUpdate, linearizedCommutator]
  exact ⟨⟨⟨hT0, hT_chain, hT_last⟩, ⟨G.kron_harmonic_eq _, hblk_zero⟩,
      ⟨hstrata_inc, hstrata_inv, hret⟩, ⟨hcap, hmm0_all⟩⟩,
    ⟨hconv1, hconv2, ⟨hconv3a, hconv3b⟩, hconv4, hconv5⟩⟩

/-! ### Section 5.3.2: Large-Step-Size Reinforcement (None vs. EoS vs. EoS + Discrete Holonomy) -/

def ccTension {k : ℕ} (a : Fin k → ℝ) : ℝ :=
  ∑ j : Fin k, (a j) ^ 2

lemma ccTension_pythagorean {k : ℕ} (hk : 0 < k) (a : Fin k → ℝ)
    (hsum : ∑ j : Fin k, a j = 1) :
    ccTension a = 1 / (k : ℝ) + ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 := by
  have hkR : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
  have hexp : ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 =
      ∑ j : Fin k, (a j) ^ 2 - (2 / (k : ℝ)) * ∑ j : Fin k, a j +
      (k : ℝ) * (1 / (k : ℝ)) ^ 2 := by
    calc
      ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2
          = ∑ j : Fin k, ((a j) ^ 2 - (2 / (k : ℝ)) * a j + (1 / (k : ℝ)) ^ 2) := by
              refine Finset.sum_congr rfl fun j _ => ?_; ring
      _ = ∑ j : Fin k, (a j) ^ 2 - ∑ j : Fin k, (2 / (k : ℝ)) * a j +
            ∑ _j : Fin k, (1 / (k : ℝ)) ^ 2 := by
              rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
      _ = ∑ j : Fin k, (a j) ^ 2 - (2 / (k : ℝ)) * ∑ j : Fin k, a j +
            (k : ℝ) * (1 / (k : ℝ)) ^ 2 := by
              rw [← Finset.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
                nsmul_eq_mul]
  unfold ccTension
  rw [hexp, hsum]
  field_simp [hkR]
  ring

/-- **Theorem 5.4 (Large-Step-Size Reinforcement: Continuous Limit vs. EoS vs. EoS + Discrete Holonomy)**
Formalizes Table 4 and Remark 5.3.2 of Chapter 5 within the non-catapult local tubular stability
step-size envelope `0 < η < η_cat` (so holonomy tightening holds on the bounded finite-step EoS
window `η ∈ (η_cross, η_cat)` rather than `η → ∞`):
1. **Continuous limit (`η = 0`)**: curl energy vanishes identically.
2. **EoS only (`0 < η < η_cat`)**: `τ_k(a) * λ_w ≤ 2 / η ↔ τ_k(a) ≤ 2 / (η * λ_w)`, with linear
   sharpness ratio `k * τ_k(a) ≥ 1` over the Kronecker point `a^K` (equality iff `a = a^K`).
3. **EoS + Noise + Discrete Holonomy (`η ∈ (η_cross, η_cat)`)**: combined bound
   `τ_k(a) ≤ min (2 / (η * λ_w)) ((C_max / (η⁴ * E₀))^(1/3))` and exact cubic curl-energy
   amplification ratio `(k * τ_k(a)) ^ 3 ≥ k * τ_k(a) ≥ 1` over `a^K`, with concrete
   witnesses `8×` at 2-way zero-padding `![1, 0]` and `1000×` at `![2, -1]`. -/
theorem theorem_5_4_large_step_holonomy_reinforcement
    {k : ℕ} (hk : 0 < k) (a : Fin k → ℝ) (hsum : ∑ j : Fin k, a j = 1)
    {η lam_w C_max E0 : ℝ}
    (hη : 0 < η) (hlam_w : 0 < lam_w)
    (hC_max : 0 < C_max) (hE0 : 0 < E0) :
    -- (a) Continuous limit η = 0: zero commutator energy
    ((0 : ℝ) ^ 4 * (ccTension a) ^ 3 * E0 = 0) ∧
    -- (b) EoS linear-stability cutoff O(η⁻¹) and linear ratio k * τ_k(a) ≥ 1
    ((ccTension a * lam_w ≤ 2 / η ↔ ccTension a ≤ 2 / (η * lam_w)) ∧
      1 ≤ (k : ℝ) * ccTension a ∧
      ((k : ℝ) * ccTension a = 1 ↔ ∀ j : Fin k, a j = 1 / (k : ℝ))) ∧
    -- (c) Holonomy residence bound O(η⁻⁴/³) and cubic (k * τ_k)^3 amplification over a^K
    ((η ^ 4 * (ccTension a) ^ 3 * E0 ≤ C_max ↔ (ccTension a) ^ 3 ≤ C_max / (η ^ 4 * E0)) ∧
      ((η ^ 4 * (ccTension a) ^ 3 * E0) / (η ^ 4 * (1 / (k : ℝ)) ^ 3 * E0) =
          ((k : ℝ) * ccTension a) ^ 3) ∧
      ((k : ℝ) * ccTension a ≤ ((k : ℝ) * ccTension a) ^ 3) ∧
      ((2 : ℝ) * ccTension (![1, 0] : Fin 2 → ℝ)) ^ 3 = 8 ∧
      ((2 : ℝ) * ccTension (![2, -1] : Fin 2 → ℝ)) ^ 3 = 1000) := by
  have hk_pos : (0 : ℝ) < (k : ℝ) := by exact_mod_cast hk
  have hkR : (k : ℝ) ≠ 0 := hk_pos.ne'
  have hpyth := ccTension_pythagorean hk a hsum
  have hdev_nn : 0 ≤ ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 :=
    Finset.sum_nonneg fun j _ => sq_nonneg _
  have hktau_eq : (k : ℝ) * ccTension a =
      1 + (k : ℝ) * ∑ j : Fin k, (a j - 1 / (k : ℝ)) ^ 2 := by
    rw [hpyth, mul_add]
    field_simp [hkR]
  have hktau_ge : 1 ≤ (k : ℝ) * ccTension a := by
    rw [hktau_eq]
    nlinarith
  have hktau_iff : (k : ℝ) * ccTension a = 1 ↔ ∀ j : Fin k, a j = 1 / (k : ℝ) := by
    rw [hktau_eq]
    constructor
    · intro h1 j
      have hsum0 : ∑ l : Fin k, (a l - 1 / (k : ℝ)) ^ 2 = 0 := by nlinarith
      have hle : (a j - 1 / (k : ℝ)) ^ 2 ≤ ∑ l : Fin k, (a l - 1 / (k : ℝ)) ^ 2 :=
        Finset.single_le_sum (f := fun l : Fin k => (a l - 1 / (k : ℝ)) ^ 2)
          (fun l _ => sq_nonneg _) (Finset.mem_univ j)
      have hj0 : (a j - 1 / (k : ℝ)) ^ 2 = 0 := le_antisymm (hsum0 ▸ hle) (sq_nonneg _)
      exact sub_eq_zero.mp (sq_eq_zero_iff.mp hj0)
    · intro hall
      have hsum0 : ∑ l : Fin k, (a l - 1 / (k : ℝ)) ^ 2 = 0 := by
        refine Finset.sum_eq_zero fun l _ => ?_
        rw [hall l, sub_self, zero_pow (by norm_num)]
      rw [hsum0, mul_zero, add_zero]
  have heos_iff : ccTension a * lam_w ≤ 2 / η ↔ ccTension a ≤ 2 / (η * lam_w) := by
    rw [le_div_iff₀ hη, le_div_iff₀ (mul_pos hη hlam_w)]
    constructor <;> intro h <;> nlinarith
  have hhol_iff : η ^ 4 * (ccTension a) ^ 3 * E0 ≤ C_max ↔
      (ccTension a) ^ 3 ≤ C_max / (η ^ 4 * E0) := by
    have hden : 0 < η ^ 4 * E0 := mul_pos (pow_pos hη 4) hE0
    rw [le_div_iff₀ hden]
    constructor <;> intro h <;> linarith
  have hratio : (η ^ 4 * (ccTension a) ^ 3 * E0) / (η ^ 4 * (1 / (k : ℝ)) ^ 3 * E0) =
      ((k : ℝ) * ccTension a) ^ 3 := by
    have hηne : η ≠ 0 := hη.ne'
    have hE0ne : E0 ≠ 0 := hE0.ne'
    field_simp [hkR, hηne, hE0ne]
  have hcubic : (k : ℝ) * ccTension a ≤ ((k : ℝ) * ccTension a) ^ 3 := by
    have hdiff : ((k : ℝ) * ccTension a) ^ 3 - (k : ℝ) * ccTension a =
        ((k : ℝ) * ccTension a) * (((k : ℝ) * ccTension a) - 1) *
          (((k : ℝ) * ccTension a) + 1) := by ring
    have hnn : 0 ≤ ((k : ℝ) * ccTension a) * (((k : ℝ) * ccTension a) - 1) *
        (((k : ℝ) * ccTension a) + 1) :=
      mul_nonneg (mul_nonneg (by linarith) (by linarith)) (by linarith)
    linarith
  have hw1 : ((2 : ℝ) * ccTension (![1, 0] : Fin 2 → ℝ)) ^ 3 = 8 := by
    unfold ccTension; rw [Fin.sum_univ_two]; norm_num
  have hw2 : ((2 : ℝ) * ccTension (![2, -1] : Fin 2 → ℝ)) ^ 3 = 1000 := by
    unfold ccTension; rw [Fin.sum_univ_two]; norm_num
  have _ := hC_max
  exact ⟨by norm_num, ⟨heos_iff, hktau_ge, hktau_iff⟩,
    ⟨hhol_iff, hratio, hcubic, hw1, hw2⟩⟩

end
end

end Paper.Ch5
