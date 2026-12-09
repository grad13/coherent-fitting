module

public import Paper.Shared
public import Paper.Ch1
public import Paper.Ch5
import Mathlib.Tactic

/-!
# Paper.Ch5.Ratchet.SnrAndMultiBlockTension — Hilbert-Space SNR Drift, MLP Bridge, Multi-Block `cancellationTension` & 1/N Sample Dilution
-/

namespace Paper.Ch5Bridge5D

open Paper.Shared
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 3: Direct SNR-to-Stage-Margin-Rate Wiring (Eliminating Abstract `α_s`) -/

/-- **Direct SNR-to-Stage-Margin-Rate Wiring (`stochastic_snr_implies_stage_margin_growth`)**:
Connects **A4** (coherent signal `β_s > 0` and intra-valley Poincaré gap `lam_in > 0`) and **A2**
(finite-pool mini-batch sampling `Ω = Fin m_s → Fin n_pool` of size `m_s ≥ 1`) directly to the
stage-`s` expected 1-step margin drift `α_s := β_s / 2 > 0` via
`Paper.Ch5.stochastic_finite_pool_minibatch_double_suppression`:
for `g_batch ω = B_coh + A_bar ω` (`A_bar ω = (1 / m_s) • ∑ r, a_pool (ω r)`), `‖u_dir‖ ≤ C_dir`,
`β_s ≤ inner ℝ u_dir B_coh`, and `2 * C_dir * √(M_frob_sq / (lam_in * m_s)) ≤ β_s`, the expected
1-step margin gain over `Ω` satisfies
`∑ ω, finitePoolBatchProb n_pool m_s ω * Δm ω ≥ η * (β_s / 2)`. -/
theorem stochastic_snr_implies_stage_margin_growth
    {n_pool m_s : ℕ} (hn_pool : 0 < n_pool) (hm_s : 0 < m_s)
    {F : Type*} [NormedAddCommGroup F] [InnerProductSpace ℝ F]
    (a_pool : Fin n_pool → F) (ha_zero : ∑ u : Fin n_pool, a_pool u = 0)
    {lam_in M_frob_sq β_s C_dir η : ℝ}
    (hη : 0 < η) (hlam_in : 0 < lam_in) (_hM_nn : 0 ≤ M_frob_sq)
    (hβ_s : 0 < β_s) (hC_dir : 0 < C_dir)
    (hpoinc_pool : (∑ u : Fin n_pool, ‖a_pool u‖ ^ 2) / (n_pool : ℝ) ≤ M_frob_sq / lam_in)
    (B_coh u_dir : F) (hu_dir : ‖u_dir‖ ≤ C_dir)
    (hcoh_sig : β_s ≤ inner ℝ u_dir B_coh)
    (hsnr : 2 * C_dir * Real.sqrt (M_frob_sq / (lam_in * (m_s : ℝ))) ≤ β_s)
    (Δm : (Fin m_s → Fin n_pool) → ℝ)
    (hΔm : ∀ ω : Fin m_s → Fin n_pool,
      let A_bar : F := (1 / (m_s : ℝ)) • ∑ r : Fin m_s, a_pool (ω r)
      η * (inner ℝ u_dir B_coh - ‖u_dir‖ * ‖A_bar‖) ≤ Δm ω) :
    let prob := Paper.Ch5.finitePoolBatchProb n_pool m_s
    let A_bar : (Fin m_s → Fin n_pool) → F :=
      fun ω => (1 / (m_s : ℝ)) • ∑ r : Fin m_s, a_pool (ω r)
    let g_batch : (Fin m_s → Fin n_pool) → F := fun ω => B_coh + A_bar ω
    (∀ ω : Fin m_s → Fin n_pool,
      inner ℝ u_dir B_coh - ‖u_dir‖ * ‖A_bar ω‖ ≤ inner ℝ u_dir (g_batch ω)) ∧
    (∑ ω : Fin m_s → Fin n_pool, prob ω * ‖A_bar ω‖ ≤
      Real.sqrt (M_frob_sq / (lam_in * (m_s : ℝ)))) ∧
    (0 < β_s / 2 ∧ 0 < η * (β_s / 2)) ∧
    (η * (β_s / 2) ≤ ∑ ω : Fin m_s → Fin n_pool, prob ω * Δm ω) := by
  intro prob A_bar g_batch
  have : NeZero n_pool := ⟨hn_pool.ne'⟩
  have hn_pos : (0 : ℝ) < (n_pool : ℝ) := Nat.cast_pos.mpr hn_pool
  have hm_pos : (0 : ℝ) < (m_s : ℝ) := Nat.cast_pos.mpr hm_s
  have hnm_pos : (0 : ℝ) < (n_pool : ℝ) ^ m_s := pow_pos hn_pos m_s
  -- (1) Cauchy-Schwarz lower bound on directional gradient g_batch ω = B_coh + A_bar ω
  have hdir_decomp : ∀ ω : Fin m_s → Fin n_pool,
      inner ℝ u_dir B_coh - ‖u_dir‖ * ‖A_bar ω‖ ≤ inner ℝ u_dir (g_batch ω) := by
    intro ω
    dsimp [g_batch]
    rw [inner_add_right]
    have hcs : -inner ℝ u_dir (A_bar ω) ≤ ‖u_dir‖ * ‖A_bar ω‖ := by
      have h1 := real_inner_le_norm u_dir (-A_bar ω)
      simpa [inner_neg_right, norm_neg] using h1
    linarith
  -- (2) Direct finite-pool Hilbert-space variance compression on Ω = Fin m_s → Fin n_pool
  have hprob_pos : ∀ ω : Fin m_s → Fin n_pool, 0 < prob ω := fun _ => inv_pos.mpr hnm_pos
  have hprob_sum : ∑ ω : Fin m_s → Fin n_pool, prob ω = 1 := by
    dsimp [prob, Paper.Ch5.finitePoolBatchProb]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
      Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    simp [Nat.cast_pow, mul_inv_cancel₀ hnm_pos.ne']
  let shiftCoord (r : Fin m_s) (u : Fin n_pool) : Equiv.Perm (Fin m_s → Fin n_pool) :=
    { toFun := fun ω k => if k = r then ω k + u else ω k
      invFun := fun ω k => if k = r then ω k - u else ω k
      left_inv := fun ω => by funext k; by_cases hk : k = r <;> simp [hk]
      right_inv := fun ω => by funext k; by_cases hk : k = r <;> simp [hk] }
  have huncorr : ∀ r q : Fin m_s, r ≠ q →
      ∑ ω : Fin m_s → Fin n_pool,
        prob ω * @inner ℝ F _ (a_pool (ω r)) (a_pool (ω q)) = 0 := by
    intro r q hrq
    have hqr : q ≠ r := hrq.symm
    set S_off := ∑ ω : Fin m_s → Fin n_pool, @inner ℝ F _ (a_pool (ω r)) (a_pool (ω q))
    have hshift : ∀ u : Fin n_pool,
        S_off = ∑ ω : Fin m_s → Fin n_pool,
          @inner ℝ F _ (a_pool (ω r + u)) (a_pool (ω q)) := by
      intro u
      dsimp [S_off]
      rw [← Equiv.sum_comp (shiftCoord r u)]
      refine Finset.sum_congr rfl fun ω _ => ?_
      simp [shiftCoord, hqr]
    have hnS : (n_pool : ℝ) * S_off = 0 := by
      calc (n_pool : ℝ) * S_off
          = ∑ _u : Fin n_pool, S_off := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        _ = ∑ u : Fin n_pool, ∑ ω : Fin m_s → Fin n_pool,
              @inner ℝ F _ (a_pool (ω r + u)) (a_pool (ω q)) :=
              Finset.sum_congr rfl fun u _ => hshift u
        _ = ∑ ω : Fin m_s → Fin n_pool, ∑ u : Fin n_pool,
              @inner ℝ F _ (a_pool (ω r + u)) (a_pool (ω q)) := Finset.sum_comm
        _ = ∑ ω : Fin m_s → Fin n_pool,
              @inner ℝ F _ (∑ u : Fin n_pool, a_pool (ω r + u)) (a_pool (ω q)) := by
              refine Finset.sum_congr rfl fun ω _ => (sum_inner _ _ _).symm
        _ = 0 := by
              refine Finset.sum_eq_zero fun ω _ => ?_
              have hsum_tr : ∑ u : Fin n_pool, a_pool (ω r + u) = ∑ u : Fin n_pool, a_pool u :=
                Equiv.sum_comp (Equiv.addLeft (ω r)) a_pool
              rw [hsum_tr, ha_zero, inner_zero_left]
    have hS0 : S_off = 0 := (mul_eq_zero.mp hnS).resolve_left hn_pos.ne'
    dsimp [prob, Paper.Ch5.finitePoolBatchProb]
    rw [← Finset.mul_sum]
    change ((n_pool : ℝ) ^ m_s)⁻¹ * S_off = 0
    rw [hS0, mul_zero]
  have hmarg : ∀ r : Fin m_s,
      ∑ ω : Fin m_s → Fin n_pool, prob ω * ‖a_pool (ω r)‖ ^ 2 =
        (n_pool : ℝ)⁻¹ * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2 := by
    intro r
    set T_r := ∑ ω : Fin m_s → Fin n_pool, ‖a_pool (ω r)‖ ^ 2
    have hshift : ∀ u : Fin n_pool,
        T_r = ∑ ω : Fin m_s → Fin n_pool, ‖a_pool (ω r + u)‖ ^ 2 := by
      intro u
      dsimp [T_r]
      rw [← Equiv.sum_comp (shiftCoord r u)]
      refine Finset.sum_congr rfl fun ω _ => by simp [shiftCoord]
    have hnT : (n_pool : ℝ) * T_r = ((n_pool : ℝ) ^ m_s) * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2 := by
      calc (n_pool : ℝ) * T_r
          = ∑ _u : Fin n_pool, T_r := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        _ = ∑ u : Fin n_pool, ∑ ω : Fin m_s → Fin n_pool, ‖a_pool (ω r + u)‖ ^ 2 :=
              Finset.sum_congr rfl fun u _ => hshift u
        _ = ∑ ω : Fin m_s → Fin n_pool, ∑ u : Fin n_pool, ‖a_pool (ω r + u)‖ ^ 2 :=
              Finset.sum_comm
        _ = ∑ _ω : Fin m_s → Fin n_pool, ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2 := by
              refine Finset.sum_congr rfl fun ω _ =>
                Equiv.sum_comp (Equiv.addLeft (ω r)) (fun v => ‖a_pool v‖ ^ 2)
        _ = ((n_pool : ℝ) ^ m_s) * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2 := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_pi, Finset.prod_const,
                Finset.card_univ, Fintype.card_fin, Fintype.card_fin, nsmul_eq_mul, Nat.cast_pow]
    dsimp [prob, Paper.Ch5.finitePoolBatchProb]
    rw [← Finset.mul_sum]
    have hTr_eq : T_r = ((n_pool : ℝ) ^ m_s) * ((n_pool : ℝ)⁻¹ * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2) := by
      apply mul_left_cancel₀ hn_pos.ne'
      rw [hnT]
      symm
      calc (n_pool : ℝ) *
            (((n_pool : ℝ) ^ m_s) * ((n_pool : ℝ)⁻¹ * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2))
          = ((n_pool : ℝ) * (n_pool : ℝ)⁻¹) *
              (((n_pool : ℝ) ^ m_s) * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2) := by ring
        _ = ((n_pool : ℝ) ^ m_s) * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2 := by
            rw [mul_inv_cancel₀ hn_pos.ne', one_mul]
    change ((n_pool : ℝ) ^ m_s)⁻¹ * T_r = _
    rw [hTr_eq, inv_mul_cancel_left₀ hnm_pos.ne']
  have hvar_red :
      ∑ ω : Fin m_s → Fin n_pool, prob ω * ‖A_bar ω‖ ^ 2 =
        ((m_s : ℝ) * (n_pool : ℝ))⁻¹ * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2 := by
    have hpt : ∀ ω : Fin m_s → Fin n_pool,
        prob ω * ‖A_bar ω‖ ^ 2 =
          ((m_s : ℝ)⁻¹) ^ 2 *
            ∑ r : Fin m_s, ∑ q : Fin m_s,
              prob ω * @inner ℝ F _ (a_pool (ω r)) (a_pool (ω q)) := by
      intro ω
      dsimp [A_bar]
      rw [one_div, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hm_pos), mul_pow]
      have hinner : ‖∑ r : Fin m_s, a_pool (ω r)‖ ^ 2 =
          ∑ r : Fin m_s, ∑ q : Fin m_s, @inner ℝ F _ (a_pool (ω r)) (a_pool (ω q)) := by
        rw [← real_inner_self_eq_norm_sq, sum_inner]
        exact Finset.sum_congr rfl fun r _ => inner_sum _ _ _
      rw [hinner]
      calc prob ω * (((m_s : ℝ)⁻¹) ^ 2 *
              ∑ r : Fin m_s, ∑ q : Fin m_s, @inner ℝ F _ (a_pool (ω r)) (a_pool (ω q)))
          = ((m_s : ℝ)⁻¹) ^ 2 *
              (prob ω * ∑ r : Fin m_s, ∑ q : Fin m_s,
                @inner ℝ F _ (a_pool (ω r)) (a_pool (ω q))) := by ring
        _ = ((m_s : ℝ)⁻¹) ^ 2 *
              ∑ r : Fin m_s, ∑ q : Fin m_s, prob ω * @inner ℝ F _ (a_pool (ω r)) (a_pool (ω q)) := by
            congr 1
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun r _ => Finset.mul_sum _ _ _
    simp_rw [hpt]
    rw [← Finset.mul_sum, Finset.sum_comm]
    have hdiag :
        (∑ r : Fin m_s, ∑ ω : Fin m_s → Fin n_pool, ∑ q : Fin m_s,
            prob ω * @inner ℝ F _ (a_pool (ω r)) (a_pool (ω q))) =
          (m_s : ℝ) * ((n_pool : ℝ)⁻¹ * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2) := by
      have hrow : ∀ r : Fin m_s,
          (∑ ω : Fin m_s → Fin n_pool, ∑ q : Fin m_s,
              prob ω * @inner ℝ F _ (a_pool (ω r)) (a_pool (ω q))) =
            (n_pool : ℝ)⁻¹ * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2 := by
        intro r
        rw [Finset.sum_comm, Finset.sum_eq_single r]
        · simpa [real_inner_self_eq_norm_sq] using hmarg r
        · intro q _ hqr
          exact huncorr r q hqr.symm
        · intro hr
          exact absurd (Finset.mem_univ r) hr
      simp_rw [hrow, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [hdiag, _root_.mul_inv_rev, mul_comm (n_pool : ℝ)⁻¹ (m_s : ℝ)⁻¹]
    field_simp [hm_pos.ne']
  have hvar_bound :
      ∑ ω : Fin m_s → Fin n_pool, prob ω * ‖A_bar ω‖ ^ 2 ≤ M_frob_sq / (lam_in * (m_s : ℝ)) := by
    rw [hvar_red]
    have hpoinc' : (n_pool : ℝ)⁻¹ * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2 ≤ M_frob_sq / lam_in := by
      simpa [div_eq_inv_mul] using hpoinc_pool
    calc ((m_s : ℝ) * (n_pool : ℝ))⁻¹ * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2
        = (m_s : ℝ)⁻¹ * ((n_pool : ℝ)⁻¹ * ∑ u : Fin n_pool, ‖a_pool u‖ ^ 2) := by
            rw [_root_.mul_inv_rev, mul_comm (n_pool : ℝ)⁻¹ (m_s : ℝ)⁻¹, mul_assoc]
      _ ≤ (m_s : ℝ)⁻¹ * (M_frob_sq / lam_in) :=
            mul_le_mul_of_nonneg_left hpoinc' (inv_nonneg.mpr hm_pos.le)
      _ = M_frob_sq / (lam_in * (m_s : ℝ)) := by
            field_simp [hm_pos.ne', hlam_in.ne']
  set μ : ℝ := ∑ ω : Fin m_s → Fin n_pool, prob ω * ‖A_bar ω‖
  have hμ_nn : 0 ≤ μ :=
    Finset.sum_nonneg fun ω _ => mul_nonneg (hprob_pos ω).le (norm_nonneg _)
  have hvar_nn : 0 ≤ ∑ ω : Fin m_s → Fin n_pool, prob ω * (‖A_bar ω‖ - μ) ^ 2 :=
    Finset.sum_nonneg fun ω _ => mul_nonneg (hprob_pos ω).le (sq_nonneg _)
  have hvar_exp :
      ∑ ω : Fin m_s → Fin n_pool, prob ω * (‖A_bar ω‖ - μ) ^ 2 =
        (∑ ω : Fin m_s → Fin n_pool, prob ω * ‖A_bar ω‖ ^ 2) - μ ^ 2 := by
    have hpt : ∀ ω : Fin m_s → Fin n_pool,
        prob ω * (‖A_bar ω‖ - μ) ^ 2 =
          prob ω * ‖A_bar ω‖ ^ 2 - 2 * μ * (prob ω * ‖A_bar ω‖) + μ ^ 2 * prob ω := fun ω => by
      ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hprob_sum,
      mul_one]
    have hμ_def : (∑ ω : Fin m_s → Fin n_pool, prob ω * ‖A_bar ω‖) = μ := rfl
    rw [hμ_def]
    ring
  have hμ_sq : μ ^ 2 ≤ M_frob_sq / (lam_in * (m_s : ℝ)) := by linarith
  have hds_l1 : μ ≤ Real.sqrt (M_frob_sq / (lam_in * (m_s : ℝ))) := by
    have hsqrt := Real.sqrt_le_sqrt hμ_sq
    rwa [Real.sqrt_sq hμ_nn] at hsqrt
  -- (3) Derive E_Ω[Δm] ≥ η * (β_s / 2) > 0 from the SNR condition
  have hpt_drift : ∀ ω : Fin m_s → Fin n_pool,
      η * (prob ω * β_s - C_dir * (prob ω * ‖A_bar ω‖)) ≤ prob ω * Δm ω := by
    intro ω
    have hp_nn : 0 ≤ prob ω := (hprob_pos ω).le
    have hnoise_le : ‖u_dir‖ * ‖A_bar ω‖ ≤ C_dir * ‖A_bar ω‖ :=
      mul_le_mul_of_nonneg_right hu_dir (norm_nonneg _)
    have hinner_ge : β_s - C_dir * ‖A_bar ω‖ ≤ inner ℝ u_dir B_coh - ‖u_dir‖ * ‖A_bar ω‖ := by
      linarith
    have h1 : η * (β_s - C_dir * ‖A_bar ω‖) ≤ Δm ω :=
      (mul_le_mul_of_nonneg_left hinner_ge hη.le).trans (hΔm ω)
    have h2 := mul_le_mul_of_nonneg_left h1 hp_nn
    linarith
  have hsum_drift :
      η * (β_s - C_dir * (∑ ω : Fin m_s → Fin n_pool, prob ω * ‖A_bar ω‖)) ≤
        ∑ ω : Fin m_s → Fin n_pool, prob ω * Δm ω := by
    have hsum1 := Finset.sum_le_sum fun (ω : Fin m_s → Fin n_pool) (_ : ω ∈ Finset.univ) =>
      hpt_drift ω
    have hlhs_eq :
        ∑ ω : Fin m_s → Fin n_pool, η * (prob ω * β_s - C_dir * (prob ω * ‖A_bar ω‖)) =
          η * (β_s - C_dir * (∑ ω : Fin m_s → Fin n_pool, prob ω * ‖A_bar ω‖)) := by
      rw [← Finset.mul_sum, Finset.sum_sub_distrib, ← Finset.sum_mul, ← Finset.mul_sum,
        hprob_sum, one_mul]
    rwa [hlhs_eq] at hsum1
  have hnoise_half :
      C_dir * (∑ ω : Fin m_s → Fin n_pool, prob ω * ‖A_bar ω‖) ≤ β_s / 2 := by
    have h1 : C_dir * (∑ ω : Fin m_s → Fin n_pool, prob ω * ‖A_bar ω‖) ≤
        C_dir * Real.sqrt (M_frob_sq / (lam_in * (m_s : ℝ))) :=
      mul_le_mul_of_nonneg_left hds_l1 hC_dir.le
    linarith
  have hexp_ge : η * (β_s / 2) ≤ ∑ ω : Fin m_s → Fin n_pool, prob ω * Δm ω := by
    have h1 : η * (β_s / 2) ≤
        η * (β_s - C_dir * (∑ ω : Fin m_s → Fin n_pool, prob ω * ‖A_bar ω‖)) :=
      mul_le_mul_of_nonneg_left (by linarith) hη.le
    exact h1.trans hsum_drift
  exact ⟨hdir_decomp, hds_l1, ⟨by linarith, by positivity⟩, hexp_ge⟩

/-! ## Section 3B: Concrete MLP Bridge, Multi-Block `cancellationTension` Governance, and 1/N Sample Dilution -/

/-- **Concrete Arbitrary-Depth MLP SGD Step Bridge (`mlpSgdStep_euclid_eq_sgdStep`)**:
Under the canonical parameter-space isometry `Paper.Ch1.paramsToEuclid`, one concrete
reverse-mode backprop step `Paper.Ch1.mlpSgdStep σ σ' θ x δ_out η` on any arbitrary-depth
`Paper.Ch1.Params n` (`L : ℕ`, `n : Fin (L + 2) → ℕ`, any `σ σ' : ℝ → ℝ` including `relu` and
`Real.tanh`) is literally `sgdStep` in `EuclideanSpace ℝ (Paper.Ch1.ParamIdx n)`. -/
theorem mlpSgdStep_euclid_eq_sgdStep
    {L : ℕ} {n : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : Paper.Ch1.Params n) (x : Fin (n 0) → ℝ)
    (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) (η : ℝ) :
    Paper.Ch1.paramsToEuclid (Paper.Ch1.mlpSgdStep σ σ' θ x δ_out η) =
      sgdStep
        (fun v =>
          Paper.Ch1.paramsToEuclid
            (Paper.Ch1.backpropGrad σ σ' (Paper.Ch1.euclidToParams v) x δ_out))
        η (Paper.Ch1.paramsToEuclid θ) := by
  ext ⟨i, s⟩
  cases s with
  | inl rc => rfl
  | inr r => rfl

/-- **Concrete Arbitrary-Depth MLP SGD Trajectory Bridge (`mlpSgdTraj_euclid_satisfies_sgd`)**:
Embeds the full discrete trajectory `Paper.Ch1.mlpSgdTraj σ σ' x_seq δ_seq (fun _ => η) θ₀` into
`EuclideanSpace ℝ (Paper.Ch1.ParamIdx n)` satisfying `θ_euclid (t + 1) = sgdStep (grad_euclid t) η (θ_euclid t)`. -/
theorem mlpSgdTraj_euclid_satisfies_sgd
    {L : ℕ} {n : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (x_seq : ℕ → Fin (n 0) → ℝ)
    (δ_seq : ℕ → Fin (n (Fin.last (L + 1))) → ℝ) (η : ℝ)
    (θ₀ : Paper.Ch1.Params n) :
    let θ_euclid : ℕ → EuclideanSpace ℝ (Paper.Ch1.ParamIdx n) :=
      fun t => Paper.Ch1.paramsToEuclid (Paper.Ch1.mlpSgdTraj σ σ' x_seq δ_seq (fun _ => η) θ₀ t)
    let grad_euclid : ℕ → EuclideanSpace ℝ (Paper.Ch1.ParamIdx n) →
        EuclideanSpace ℝ (Paper.Ch1.ParamIdx n) :=
      fun t v =>
        Paper.Ch1.paramsToEuclid
          (Paper.Ch1.backpropGrad σ σ' (Paper.Ch1.euclidToParams v) (x_seq t) (δ_seq t))
    θ_euclid 0 = Paper.Ch1.paramsToEuclid θ₀ ∧
    ∀ t : ℕ, θ_euclid (t + 1) = sgdStep (grad_euclid t) η (θ_euclid t) := by
  intro θ_euclid grad_euclid
  refine ⟨rfl, fun t => ?_⟩
  exact mlpSgdStep_euclid_eq_sgdStep σ σ'
    (Paper.Ch1.mlpSgdTraj σ σ' x_seq δ_seq (fun _ => η) θ₀ t) (x_seq t) (δ_seq t) η

lemma multi_block_cancellationTension_holonomy_bound
    {p_blk k_copy : ℕ} (a : Fin p_blk → Fin k_copy → ℝ)
    {E : Type*} [NormedAddCommGroup E] [Module ℝ E]
    (g₁ g₂ : E → E) (θ : E) {η E_min C_max : ℝ} (E₀ : Fin p_blk → ℝ)
    (hη : 0 < η) (hE_min : 0 < E_min)
    (hE_le : ∀ r : Fin p_blk, E_min ≤ E₀ r)
    (hhol_sum :
      ∑ r : Fin p_blk, η ^ 4 * (Paper.Ch1.cancellationTension (a r)) ^ 3 * E₀ r ≤
        ‖sgdComm g₁ g₂ η θ‖ ^ 2)
    (hcomm_le : ‖sgdComm g₁ g₂ η θ‖ ^ 2 ≤ C_max) :
    ∀ r : Fin p_blk,
      (Paper.Ch1.cancellationTension (a r)) ^ 3 ≤ C_max / (η ^ 4 * E_min) := by
  have hτ_nn : ∀ q : Fin p_blk, 0 ≤ Paper.Ch1.cancellationTension (a q) := fun q => by
    unfold Paper.Ch1.cancellationTension Paper.Ch1.sqNorm
    exact Finset.sum_nonneg fun j _ => sq_nonneg (a q j)
  intro r
  have hden_pos : 0 < η ^ 4 * E_min := mul_pos (pow_pos hη 4) hE_min
  rw [le_div_iff₀ hden_pos]
  have hterm_nn : ∀ q : Fin p_blk,
      0 ≤ η ^ 4 * (Paper.Ch1.cancellationTension (a q)) ^ 3 * E₀ q := fun q =>
    mul_nonneg (mul_nonneg (pow_nonneg hη.le 4) (pow_nonneg (hτ_nn q) 3))
      (le_trans hE_min.le (hE_le q))
  have hsingle :
      η ^ 4 * (Paper.Ch1.cancellationTension (a r)) ^ 3 * E₀ r ≤
        ∑ q : Fin p_blk, η ^ 4 * (Paper.Ch1.cancellationTension (a q)) ^ 3 * E₀ q :=
    Finset.single_le_sum
      (f := fun q : Fin p_blk => η ^ 4 * (Paper.Ch1.cancellationTension (a q)) ^ 3 * E₀ q)
      (fun q _ => hterm_nn q) (Finset.mem_univ r)
  have hE_mul :
      (Paper.Ch1.cancellationTension (a r)) ^ 3 * (η ^ 4 * E_min) ≤
        η ^ 4 * (Paper.Ch1.cancellationTension (a r)) ^ 3 * E₀ r := by
    have h1 :
        η ^ 4 * (Paper.Ch1.cancellationTension (a r)) ^ 3 * E_min ≤
          η ^ 4 * (Paper.Ch1.cancellationTension (a r)) ^ 3 * E₀ r :=
      mul_le_mul_of_nonneg_left (hE_le r)
        (mul_nonneg (pow_nonneg hη.le 4) (pow_nonneg (hτ_nn r) 3))
    linarith
  exact hE_mul.trans (hsingle.trans (hhol_sum.trans hcomm_le))

/-- **Simultaneous Multi-Block `cancellationTension` Governance
(`multi_block_cancellationTension_governance`)**:
For any collection of `p_blk` parallel `k_copy`-way Cancellation-Copy blocks
`a : Fin p_blk → Fin k_copy → ℝ`:
1. **EoS simultaneous governance**: if `0 < lam_min ≤ lam_w r` and
   `Paper.Ch1.cancellationTension (a r) * lam_w r ≤ B_eos` for every `r`, then
   `Paper.Ch1.cancellationTension (a r) ≤ B_eos / lam_min` simultaneously for all `r : Fin p_blk`;
2. **Orthogonal-block holonomy simultaneous governance**: if `0 < η`, `0 < E_min ≤ E₀ r`, and
   `∑ r : Fin p_blk, η ^ 4 * (Paper.Ch1.cancellationTension (a r)) ^ 3 * E₀ r ≤ ‖sgdComm g₁ g₂ η θ‖ ^ 2 ≤ C_max`,
   then `(Paper.Ch1.cancellationTension (a r)) ^ 3 ≤ C_max / (η ^ 4 * E_min)` simultaneously for
   every `r : Fin p_blk`. -/
theorem multi_block_cancellationTension_governance
    {p_blk k_copy : ℕ} (a : Fin p_blk → Fin k_copy → ℝ)
    {lam_min B_eos : ℝ} (lam_w : Fin p_blk → ℝ)
    (hlam_min : 0 < lam_min) (hlam_le : ∀ r : Fin p_blk, lam_min ≤ lam_w r)
    (_hB_eos : 0 ≤ B_eos)
    (heos : ∀ r : Fin p_blk, Paper.Ch1.cancellationTension (a r) * lam_w r ≤ B_eos)
    {E : Type*} [NormedAddCommGroup E] [Module ℝ E]
    (g₁ g₂ : E → E) (θ : E) {η E_min C_max : ℝ} (E₀ : Fin p_blk → ℝ)
    (hη : 0 < η) (hE_min : 0 < E_min)
    (hE_le : ∀ r : Fin p_blk, E_min ≤ E₀ r) (_hE_pos : ∀ r : Fin p_blk, 0 < E₀ r)
    (hhol_sum :
      ∑ r : Fin p_blk, η ^ 4 * (Paper.Ch1.cancellationTension (a r)) ^ 3 * E₀ r ≤
        ‖sgdComm g₁ g₂ η θ‖ ^ 2)
    (hcomm_le : ‖sgdComm g₁ g₂ η θ‖ ^ 2 ≤ C_max) :
    (∀ r : Fin p_blk, Paper.Ch1.cancellationTension (a r) ≤ B_eos / lam_min) ∧
    (∀ r : Fin p_blk,
      (Paper.Ch1.cancellationTension (a r)) ^ 3 ≤ C_max / (η ^ 4 * E_min)) := by
  have hτ_nn : ∀ r : Fin p_blk, 0 ≤ Paper.Ch1.cancellationTension (a r) := fun r => by
    unfold Paper.Ch1.cancellationTension Paper.Ch1.sqNorm
    exact Finset.sum_nonneg fun j _ => sq_nonneg (a r j)
  refine ⟨fun r => ?_, multi_block_cancellationTension_holonomy_bound a g₁ g₂ θ E₀ hη hE_min hE_le
    hhol_sum hcomm_le⟩
  rw [le_div_iff₀ hlam_min]
  have hmul : Paper.Ch1.cancellationTension (a r) * lam_min ≤
      Paper.Ch1.cancellationTension (a r) * lam_w r :=
    mul_le_mul_of_nonneg_left (hlam_le r) (hτ_nn r)
  exact hmul.trans (heos r)

/-- **Width-Independent Multi-Block 1-Step Normal-Distance Control
(`multi_block_normal_step_from_cancellationTension`)**:
Applies `Paper.Ch5.microscopic_multi_unit_normal_distance_step` (using the definitional identity
`Paper.Ch1.cancellationTension = Paper.Ch5.ccTension`) across `p_blk` blocks of arbitrary copy
width `k_copy ≥ 1`, bounding normal departure by `η * √Δ_τ * ‖g_bar r‖` independently of `k_copy`. -/
theorem multi_block_normal_step_from_cancellationTension
    {p_blk k_copy : ℕ} (hk : 1 ≤ k_copy)
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    (w g_w e : Fin p_blk → Fin k_copy → W) (g_bar : Fin p_blk → W)
    (a : Fin p_blk → Fin k_copy → ℝ)
    (hcc : ∀ r : Fin p_blk, Paper.Ch1.IsCCAlloc (a r))
    {η L_lip Δ_τ : ℝ} (hη : 0 ≤ η) (hL : 0 ≤ L_lip) (_hΔ_τ : 0 ≤ Δ_τ)
    (hg_w : ∀ (r : Fin p_blk) (j : Fin k_copy), g_w r j = a r j • g_bar r + e r j)
    (he_lip : ∀ (r : Fin p_blk) (j : Fin k_copy),
      ‖e r j‖ ≤ L_lip * ‖w r j - (1 / (k_copy : ℝ)) • ∑ i : Fin k_copy, w r i‖)
    (hτ_bound : ∀ r : Fin p_blk,
      Paper.Ch1.cancellationTension (a r) - 1 / (k_copy : ℝ) ≤ Δ_τ) :
    ∀ r : Fin p_blk,
      let w_next : Fin k_copy → W := fun j => w r j - η • g_w r j
      Real.sqrt (Paper.Ch5.normalDistSq w_next) ≤
        (1 + η * L_lip) * Real.sqrt (Paper.Ch5.normalDistSq (w r)) +
          η * Real.sqrt Δ_τ * ‖g_bar r‖ ∧
      (L_lip = 0 →
        Real.sqrt (Paper.Ch5.normalDistSq w_next) ≤
          Real.sqrt (Paper.Ch5.normalDistSq (w r)) +
            η * Real.sqrt Δ_τ * ‖g_bar r‖) := by
  have hk_pos : 0 < k_copy := Nat.lt_of_lt_of_le Nat.zero_lt_one hk
  intro r w_next
  have hstep := Paper.Ch5.microscopic_multi_unit_normal_distance_step
    hk_pos (w r) (g_w r) (e r) (g_bar r) (a r) (hcc r) hη hL (hg_w r) (he_lip r)
  have hsqrt_le :
      Real.sqrt (Paper.Ch5.ccTension (a r) - 1 / (k_copy : ℝ)) ≤ Real.sqrt Δ_τ :=
    Real.sqrt_le_sqrt (hτ_bound r)
  have hdrift_le :
      η * Real.sqrt (Paper.Ch5.ccTension (a r) - 1 / (k_copy : ℝ)) * ‖g_bar r‖ ≤
        η * Real.sqrt Δ_τ * ‖g_bar r‖ :=
    mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hsqrt_le hη) (norm_nonneg _)
  exact ⟨hstep.1.trans (by linarith), fun hL0 => (hstep.2 hL0).trans (by linarith)⟩

/-- **1/N Sample-Dilution Derivation of Generalization Window (`sample_dilution_derives_T_lt_T_mem`)**:
Single-example `1 / n_pool` noisy-gradient dilution `β_noisy ≤ G_priv / n_pool` together with the
minimum pool size `(T_K : ℝ) * (η * G_priv) < n_pool * (γ_mem - m_noisy0)` directly derives
`T_K < Nat.ceil ((γ_mem - m_noisy0) / (η * β_noisy))`. -/
theorem sample_dilution_derives_T_lt_T_mem
    {T_K n_pool : ℕ} {η γ_mem m_noisy0 β_noisy G_priv : ℝ}
    (hη : 0 < η) (hβ_noisy : 0 < β_noisy) (hG_priv : 0 < G_priv)
    (_hm_noisy0 : m_noisy0 < γ_mem)
    (hnoisy_dil : β_noisy ≤ G_priv / (n_pool : ℝ))
    (hpool_size : (T_K : ℝ) * (η * G_priv) < (n_pool : ℝ) * (γ_mem - m_noisy0)) :
    T_K < Nat.ceil ((γ_mem - m_noisy0) / (η * β_noisy)) := by
  have hn_pos : (0 : ℝ) < (n_pool : ℝ) := by
    by_contra hle
    have hn0 : (n_pool : ℝ) = 0 :=
      le_antisymm (not_lt.mp hle) (Nat.cast_nonneg n_pool)
    rw [hn0, zero_mul] at hpool_size
    have hnn : 0 ≤ (T_K : ℝ) * (η * G_priv) :=
      mul_nonneg (Nat.cast_nonneg T_K) (mul_nonneg hη.le hG_priv.le)
    linarith
  have hβ_mul : (n_pool : ℝ) * β_noisy ≤ G_priv := by
    have h1 : β_noisy * (n_pool : ℝ) ≤ G_priv := (le_div_iff₀ hn_pos).mp hnoisy_dil
    linarith
  have hT_dil :
      (n_pool : ℝ) * ((T_K : ℝ) * (η * β_noisy)) ≤ (T_K : ℝ) * (η * G_priv) := by
    have hmul := mul_le_mul_of_nonneg_left hβ_mul
      (mul_nonneg (Nat.cast_nonneg T_K) hη.le)
    linarith
  have hprod_lt :
      (n_pool : ℝ) * ((T_K : ℝ) * (η * β_noisy)) < (n_pool : ℝ) * (γ_mem - m_noisy0) :=
    lt_of_le_of_lt hT_dil hpool_size
  have hstep_lt : (T_K : ℝ) * (η * β_noisy) < γ_mem - m_noisy0 :=
    lt_of_mul_lt_mul_left hprod_lt hn_pos.le
  have hdiv_lt : (T_K : ℝ) < (γ_mem - m_noisy0) / (η * β_noisy) :=
    (lt_div_iff₀ (mul_pos hη hβ_noisy)).mpr hstep_lt
  exact Nat.lt_ceil.mpr hdiv_lt

end
end
end Paper.Ch5Bridge5D
