module

public import Paper.Math.Kronecker.TensionRecovery
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 5b: EoS Compactification & Deriving `K`-Expansion from Cancellation Tension -/

/-- **Theorem 1.5 (EoS Compactification of Dinh et al. 2017, Generic Alignment-Free Lower Bounds, and Tubular Recovery)**:
1. **Activation-independent CC sharpness inflation (`tanh` & `relu`)**: Along `a ∈ 𝒜_k`, the
   aligned Gauss–Newton quadratic form scales identically by `τ_k(a) = ‖a‖₂²`.
2. **Finite-step EoS compactification**:
   - ReLU `(α, 1/α)` fiber: `reluScaleSharpness lam_v lam_w α ≤ 2 / η ↔ √(η λ_w / 2) ≤ α ≤ √(2 / (η λ_v))`.
   - Universal `tanh`/ReLU CC hyperplane `𝒜_k`: `τ_k(a) λ_w ≤ 2 / η ↔ ‖a - a^K‖₂² ≤ 2/(η λ_w) - 1/k`.
3. **Alignment-free generic lower bounds (arbitrary unaligned `w₁, …, w_k`)**:
   - Principal-submatrix bound with `τ_k(V) / k`.
   - Global trace / mini-batch noise bound without any `1/k` factor.
4. **Bridge 4 tubular sharpness recovery**: closes `1/k → 1` (CC rank-1) and `1/k → 1/r` (rank-`r`). -/
theorem theorem_1_5_eos_compactification_and_generic_bounds :
    -- 1. Activation-independent CC sharpness scaling τ_k(a) * λ_w
    (∀ {k m d_out d_in : ℕ}
      (H_z : Fin m → Matrix (Fin d_out) (Fin d_out) ℝ)
      (X : Fin m → Fin d_in → ℝ)
      (a : Fin k → ℝ) (_ha_ne : a ≠ 0) (v : Fin d_out → ℝ)
      (σ'_star : Fin m → ℝ) (u : Fin d_in → ℝ) (_hu : sqNorm u = 1),
      ∃ U : Fin k × Fin d_in → ℝ, sqNormProd U = 1 ∧
        gnQuadForm H_z X (fun j => a j • v) (fun _ s => σ'_star s) U =
          cancellationTension a * narrowGNQuadForm H_z X v σ'_star u) ∧
    -- 2. Finite-step EoS compactification (ReLU rescaling fiber & universal CC hyperplane)
    (∀ {lam_v lam_w η α : ℝ}, 0 < lam_v → 0 < lam_w → 0 < η → 0 < α →
      (reluScaleSharpness lam_v lam_w α ≤ 2 / η ↔
        Real.sqrt (η * lam_w / 2) ≤ α ∧ α ≤ Real.sqrt (2 / (η * lam_v)))) ∧
    (∀ {k : ℕ} (_hk : 0 < k) {a : Fin k → ℝ} (_ha : IsCCAlloc a) {η lam_w : ℝ},
      0 < η → 0 < lam_w →
      (cancellationTension a * lam_w ≤ 2 / η ↔
        sqNorm (allocDev a) ≤ 2 / (η * lam_w) - (1 : ℝ) / (k : ℝ))) ∧
    -- 3. Generic alignment-free principal-submatrix (τ_k(V)/k) and trace/noise (no 1/k) bounds
    (∀ {k d_out d_in : ℕ} (_hk : 0 < k) (V : Fin k → Fin d_out → ℝ) (_hsum : vecSum V ≠ 0)
      (H : Matrix (Fin k × Fin d_in) (Fin k × Fin d_in) ℝ)
      (u : Fin k → Fin d_in → ℝ) (_hu : ∀ j, sqNorm (u j) = 1)
      {c_min : ℝ} (_hc : 0 ≤ c_min)
      (_hblock : ∀ j, sqNorm (V j) * c_min ≤ (embedUnit j (u j)) ⬝ᵥ (H *ᵥ embedUnit j (u j))),
      ∃ U : Fin k × Fin d_in → ℝ, sqNormProd U = 1 ∧
        (vecTension V / (k : ℝ)) * sqNorm (vecSum V) * c_min ≤ U ⬝ᵥ (H *ᵥ U)) ∧
    (∀ {k d_out : ℕ} (V : Fin k → Fin d_out → ℝ) (_hsum : vecSum V ≠ 0)
      (t : Fin k → ℝ) {t_min : ℝ} (_ht : ∀ j, t_min ≤ t j),
      vecTension V * sqNorm (vecSum V) * t_min ≤ ∑ j : Fin k, sqNorm (V j) * t j) ∧
    -- 4. Bridge 4 tubular sharpness recovery (1/k → 1 for CC, 1/k → 1/r for rank-r)
    (∀ {k m d_out d_in : ℕ}
      (H_z : Fin m → Matrix (Fin d_out) (Fin d_out) ℝ)
      (_hHz_psd : ∀ s z, 0 ≤ z ⬝ᵥ (H_z s *ᵥ z))
      (X : Fin m → Fin d_in → ℝ)
      (a : Fin k → ℝ) (_ha : IsCCAlloc a) (_ha_ne : a ≠ 0)
      (v : Fin d_out → ℝ) (_hv : v ≠ 0)
      (σ' : Fin k → Fin m → ℝ) (σ'_star ε : Fin m → ℝ)
      (_hσ'_nn : ∀ s, 0 ≤ σ'_star s)
      (_hε : ∀ j s, |σ' j s - σ'_star s| ≤ ε s)
      (u : Fin d_in → ℝ) (_hu : sqNorm u = 1),
      ∃ U : Fin k × Fin d_in → ℝ, sqNormProd U = 1 ∧
        vecTension (fun j => a j • v) *
          ((1 / (m : ℝ)) * ∑ s : Fin m, (v ⬝ᵥ (H_z s *ᵥ v)) * (u ⬝ᵥ X s) ^ 2 *
            ((σ'_star s) ^ 2 - 2 * σ'_star s * ε s))
        ≤ gnQuadForm H_z X (fun j => a j • v) σ' U) ∧
    (∀ {k m d_out d_in : ℕ}
      (H_z : Fin m → Matrix (Fin d_out) (Fin d_out) ℝ)
      (_hHz_symm : ∀ s, (H_z s).IsSymm)
      (_hHz_psd : ∀ s z, 0 ≤ z ⬝ᵥ (H_z s *ᵥ z))
      (lam_Hz : Fin m → ℝ) (_hlam_nn : ∀ s, 0 ≤ lam_Hz s)
      (_hHz_ub : ∀ s z, z ⬝ᵥ (H_z s *ᵥ z) ≤ lam_Hz s * sqNorm z)
      (X : Fin m → Fin d_in → ℝ)
      (V : Fin k → Fin d_out → ℝ) (_hsum : vecSum V ≠ 0)
      (a_star : Fin k → ℝ) (_ha_star : sqNorm a_star = 1)
      (q_star : Fin d_out → ℝ) (_hq_star : sqNorm q_star = 1)
      {σ1 r : ℝ} (_hσ1 : 0 ≤ σ1) (_hr : 0 < r)
      (_hsvd : ∀ c, ∑ j : Fin k, a_star j * V j c = σ1 * q_star c)
      (_hrank : ∑ j : Fin k, sqNorm (V j) ≤ r * σ1 ^ 2)
      (σ' : Fin k → Fin m → ℝ) (σ'_star ε : Fin m → ℝ)
      (_hσ'_nn : ∀ s, 0 ≤ σ'_star s)
      (_hε : ∀ j s, |σ' j s - σ'_star s| ≤ ε s)
      (u : Fin d_in → ℝ) (_hu : sqNorm u = 1),
      ∃ U : Fin k × Fin d_in → ℝ, sqNormProd U = 1 ∧
        (vecTension V / r) * sqNorm (vecSum V) *
          ((1 / (m : ℝ)) * ∑ s : Fin m, (q_star ⬝ᵥ (H_z s *ᵥ q_star)) * (u ⬝ᵥ X s) ^ 2 * (σ'_star s) ^ 2 -
            2 * Real.sqrt r * ((1 / (m : ℝ)) * ∑ s : Fin m,
              lam_Hz s * σ'_star s * (u ⬝ᵥ X s) ^ 2 * ε s))
        ≤ gnQuadForm H_z X V σ' U) := by
  refine ⟨?_, ?_, ?_, ?_, ?_,
    fun H_z hpsd X a ha hane v hv σ' σ'_star ε hσ' hε u hu =>
      tubular_cc_recovery H_z hpsd X a ha hane v hv σ' σ'_star ε hσ' hε u hu,
    fun H_z hsymm hpsd lam_Hz hlam hHz_ub X V hsum a_star ha_star q_star hq_star _ _ hσ1 hr hsvd hrank σ' σ'_star ε hσ' hε u hu =>
      tubular_rank_r_recovery H_z hsymm hpsd lam_Hz hlam hHz_ub X V hsum a_star ha_star q_star hq_star hσ1 hr hsvd hrank σ' σ'_star ε hσ' hε u hu⟩
  · -- 1. Exact CC sharpness scaling τ_k(a) * narrowGNQuadForm
    intro k m d_out d_in H_z X a ha_ne v σ'_star u hu
    have ha_pos : 0 < sqNorm a := (sqNorm_pos_iff a).mpr ha_ne
    set na : ℝ := Real.sqrt (sqNorm a)
    have hna_pos : 0 < na := Real.sqrt_pos.mpr ha_pos
    set U : Fin k × Fin d_in → ℝ := fun p => (na⁻¹ * a p.1) * u p.2
    refine ⟨U, ?_, ?_⟩
    · have hah : sqNorm (na⁻¹ • a) = 1 := by
        rw [sqNorm_smul, inv_pow, Real.sq_sqrt ha_pos.le, inv_mul_cancel₀ ha_pos.ne']
      simpa [U, Pi.smul_apply, smul_eq_mul] using
        (sqNormProd_kron (na⁻¹ • a) u).trans (by rw [hah, hu, mul_one])
    · unfold gnQuadForm narrowGNQuadForm cancellationTension
      rw [show sqNorm a * ((1 / (m : ℝ)) * ∑ s : Fin m,
          (v ⬝ᵥ (H_z s *ᵥ v)) * (u ⬝ᵥ X s) ^ 2 * (σ'_star s) ^ 2) =
        (1 / (m : ℝ)) * ∑ s : Fin m,
          sqNorm a * ((v ⬝ᵥ (H_z s *ᵥ v)) * (u ⬝ᵥ X s) ^ 2 * (σ'_star s) ^ 2) by
        rw [← Finset.mul_sum]; ring]
      congr 1
      refine Finset.sum_congr rfl fun s _ => ?_
      set c_s : ℝ := na * σ'_star s * (u ⬝ᵥ X s)
      have hz_eq : (fun c : Fin d_out => ∑ j : Fin k, (a j • v) c * σ'_star s *
          ((fun i => U (j, i)) ⬝ᵥ X s)) = c_s • v := by
        ext c
        simp only [U, Pi.smul_apply, smul_eq_mul, c_s]
        have hdot : ∀ j : Fin k, (fun i => na⁻¹ * a j * u i) ⬝ᵥ X s = na⁻¹ * a j * (u ⬝ᵥ X s) := by
          intro j; unfold dotProduct; rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun i _ => by ring
        calc ∑ j : Fin k, a j * v c * σ'_star s * ((fun i => na⁻¹ * a j * u i) ⬝ᵥ X s)
            = (∑ j : Fin k, (a j) ^ 2) * (na⁻¹ * σ'_star s * (u ⬝ᵥ X s) * v c) := by
              rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun j _ => by rw [hdot j]; ring
          _ = sqNorm a * (na⁻¹ * σ'_star s * (u ⬝ᵥ X s) * v c) := rfl
          _ = na * σ'_star s * (u ⬝ᵥ X s) * v c := by
              have hna_sq : na ^ 2 = sqNorm a := Real.sq_sqrt ha_pos.le
              rw [← hna_sq]; field_simp [hna_pos.ne']
      dsimp only
      rw [hz_eq, Matrix.mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul]
      have hna_sq : na ^ 2 = sqNorm a := Real.sq_sqrt ha_pos.le
      simp only [c_s]; rw [← hna_sq]; ring
  · -- 2a. ReLU (α, 1/α) EoS compact interval
    intro lam_v lam_w η α hv hw hη hα
    unfold reluScaleSharpness
    rw [max_le_iff]
    have h1 : α ^ 2 * lam_v ≤ 2 / η ↔ α ≤ Real.sqrt (2 / (η * lam_v)) := by
      have hrhs_nn : 0 ≤ 2 / (η * lam_v) := by positivity
      constructor
      · intro h
        have hα2 : α ^ 2 ≤ 2 / (η * lam_v) := by
          rw [le_div_iff₀ (mul_pos hη hv)]
          have := (le_div_iff₀ hη).mp h; nlinarith
        calc α = Real.sqrt (α ^ 2) := (Real.sqrt_sq hα.le).symm
          _ ≤ Real.sqrt (2 / (η * lam_v)) := Real.sqrt_le_sqrt hα2
      · intro h
        have hα2 : α ^ 2 ≤ 2 / (η * lam_v) := by
          have hsq := mul_self_le_mul_self hα.le h
          rwa [Real.mul_self_sqrt hrhs_nn, ← sq] at hsq
        rw [le_div_iff₀ hη]
        have := (le_div_iff₀ (mul_pos hη hv)).mp hα2; nlinarith
    have h2 : α⁻¹ ^ 2 * lam_w ≤ 2 / η ↔ Real.sqrt (η * lam_w / 2) ≤ α := by
      have hlhs_nn : 0 ≤ η * lam_w / 2 := by positivity
      have hα2_pos : 0 < α ^ 2 := sq_pos_of_pos hα
      constructor
      · intro h
        have hα2 : η * lam_w / 2 ≤ α ^ 2 := by
          have hmul : η * (α⁻¹ ^ 2 * lam_w) ≤ 2 := by linarith [(le_div_iff₀ hη).mp h]
          have hmul2 := mul_le_mul_of_nonneg_left hmul hα2_pos.le
          have hsimp : α ^ 2 * (η * (α⁻¹ ^ 2 * lam_w)) = η * lam_w := by field_simp [hα.ne']
          linarith
        calc Real.sqrt (η * lam_w / 2) ≤ Real.sqrt (α ^ 2) := Real.sqrt_le_sqrt hα2
          _ = α := Real.sqrt_sq hα.le
      · intro h
        have hα2 : η * lam_w / 2 ≤ α ^ 2 := by
          have hsq := mul_self_le_mul_self (Real.sqrt_nonneg _) h
          rwa [Real.mul_self_sqrt hlhs_nn, ← sq] at hsq
        rw [le_div_iff₀ hη]
        have hmul := mul_le_mul_of_nonneg_left (show η * lam_w ≤ 2 * α ^ 2 by linarith)
          (by positivity : (0 : ℝ) ≤ α⁻¹ ^ 2)
        have hsimp : α⁻¹ ^ 2 * (2 * α ^ 2) = 2 := by field_simp [hα.ne']
        linarith
    exact (and_congr h1 h2).trans and_comm
  · -- 2b. Universal CC EoS compact ball
    intro k hk a ha η lam_w hη hlam
    rw [cc_pythagorean hk ha]
    have hηlam : 0 < η * lam_w := mul_pos hη hlam
    constructor
    · intro h
      have h1 : (1 : ℝ) / (k : ℝ) + sqNorm (allocDev a) ≤ 2 / (η * lam_w) := by
        rw [le_div_iff₀ hηlam]
        have := (le_div_iff₀ hη).mp h; nlinarith
      linarith
    · intro h
      have h1 : (1 : ℝ) / (k : ℝ) + sqNorm (allocDev a) ≤ 2 / (η * lam_w) := by linarith
      have := (le_div_iff₀ hηlam).mp h1
      rw [le_div_iff₀ hη]; nlinarith
  · -- 3a. Generic alignment-free principal-submatrix lower bound
    intro k d_out d_in hk V hsum H u hu c_min hc hblock
    have hv_pos : 0 < sqNorm (vecSum V) := (sqNorm_pos_iff (vecSum V)).mpr hsum
    have hne : (Finset.univ : Finset (Fin k)).Nonempty := ⟨⟨0, hk⟩, Finset.mem_univ _⟩
    rcases Finset.exists_max_image Finset.univ (fun j => sqNorm (V j)) hne with ⟨j, _, hjmax⟩
    have hj : (∑ l : Fin k, sqNorm (V l)) / (k : ℝ) ≤ sqNorm (V j) := by
      have hk_pos : (0 : ℝ) < (k : ℝ) := by exact_mod_cast hk
      rw [div_le_iff₀ hk_pos]
      calc ∑ l : Fin k, sqNorm (V l) ≤ ∑ _l : Fin k, sqNorm (V j) :=
            Finset.sum_le_sum fun l _ => hjmax l (Finset.mem_univ l)
        _ = sqNorm (V j) * (k : ℝ) := by simp [Finset.sum_const, nsmul_eq_mul, mul_comm]
    refine ⟨embedUnit j (u j), by rw [sqNormProd_embedUnit, hu j], ?_⟩
    have havg : (vecTension V / (k : ℝ)) * sqNorm (vecSum V) =
        (∑ l : Fin k, sqNorm (V l)) / (k : ℝ) := by
      unfold vecTension; field_simp [hv_pos.ne']
    rw [havg]
    exact le_trans (mul_le_mul_of_nonneg_right hj hc) (hblock j)
  · -- 3b. Generic alignment-free trace / mini-batch noise lower bound (no 1/k)
    intro k d_out V hsum t t_min ht
    have hv_pos : 0 < sqNorm (vecSum V) := (sqNorm_pos_iff (vecSum V)).mpr hsum
    have hcancel : vecTension V * sqNorm (vecSum V) = ∑ j : Fin k, sqNorm (V j) := by
      unfold vecTension; exact div_mul_cancel₀ _ hv_pos.ne'
    rw [hcancel, Finset.sum_mul]
    exact Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (ht j) (sqNorm_nonneg (V j))

/-! ## Section 6: Deriving K-Expansion from Cancellation Tension (Theorem 1.6) -/

/-- **Theorem 1.6 (Variational and Dynamical Derivation of K-Expansion from Cancellation Tension)**:
For any `k ≥ 1`, any `a ∈ 𝒜_k` (`IsCCAlloc a`), any `η ≠ 0`, `g_w ≠ 0`, `lam_w > 0`,
and any `v, Δ_w, M_w`:
1. `τ_k(a) = 1/k + ‖a - a^K‖₂² ≥ 1/k`, with `τ_k(a) = 1/k ↔ a = a^K`.
2. **1-step plain-SGD invariance iff `a = a^K`**:
   `(∀ j l, w - (η * a j) • g_w = w - (η * a l) • g_w) ↔ a = a^K`.
3. **Unique EoS pinch survivor**: at the pinch `2 / (η_pinch * lam_w) = 1 / k`,
   `τ_k(a) * lam_w ≤ 2 / η_pinch ↔ a = a^K`.
4. **Simultaneous dynamical energy scaling & unique minimum**: outgoing weight energy,
   incoming gradient energy, Cross-Hessian Frobenius energy, and incoming staleness energy
   all scale identically by `τ_k(a)` and are uniquely minimized at `a = a^K`. -/
theorem theorem_1_6_deriving_k_from_cancellation_tension
    {k d_out d_in : ℕ} (hk : 0 < k) {a : Fin k → ℝ} (ha : IsCCAlloc a)
    (w g_w Δ_w : Fin d_in → ℝ) (v : Fin d_out → ℝ)
    (M_w : Matrix (Fin d_in) (Fin d_in) ℝ)
    {η η_pinch lam_w : ℝ} (hη : η ≠ 0) (hgw : g_w ≠ 0)
    (hηp : 0 < η_pinch) (hlam : 0 < lam_w)
    (hpinch : 2 / (η_pinch * lam_w) = (1 : ℝ) / (k : ℝ)) :
    -- 1. Pythagorean decomposition and unique minimum τ_k(a) = 1/k ↔ a = a^K
    (cancellationTension a = (1 : ℝ) / (k : ℝ) + sqNorm (allocDev a) ∧
      (1 : ℝ) / (k : ℝ) ≤ cancellationTension a ∧
      (cancellationTension a = (1 : ℝ) / (k : ℝ) ↔ a = kroneckerAlloc k)) ∧
    -- 2. 1-step plain-SGD invariance iff a = a^K
    ((∀ j l : Fin k, w - (η * a j) • g_w = w - (η * a l) • g_w) ↔ a = kroneckerAlloc k) ∧
    -- 3. Unique EoS pinch survivor
    (cancellationTension a * lam_w ≤ 2 / η_pinch ↔ a = kroneckerAlloc k) ∧
    -- 4. Simultaneous dynamical energy scaling by τ_k(a)
    ((∑ j : Fin k, sqNorm (a j • v) = cancellationTension a * sqNorm v) ∧
     (∑ j : Fin k, sqNorm (a j • g_w) = cancellationTension a * sqNorm g_w) ∧
     (∑ j : Fin k, frobSq (a j • M_w) = cancellationTension a * frobSq M_w) ∧
     (∑ j : Fin k, sqNorm (a j • Δ_w) = cancellationTension a * sqNorm Δ_w)) := by
  have hpyth : cancellationTension a = (1 : ℝ) / (k : ℝ) + sqNorm (allocDev a) :=
    cc_pythagorean hk ha
  have hdev_eq : allocDev a = 0 ↔ a = kroneckerAlloc k := by
    constructor
    · intro h; ext j
      have hj : a j - (1 : ℝ) / (k : ℝ) = 0 := congrFun h j
      unfold kroneckerAlloc; linarith
    · rintro rfl; ext j; simp [allocDev, kroneckerAlloc]
  have hmin_iff : cancellationTension a = (1 : ℝ) / (k : ℝ) ↔ a = kroneckerAlloc k := by
    rw [hpyth, add_eq_left, sqNorm_eq_zero_iff, hdev_eq]
  refine ⟨⟨hpyth, by linarith [sqNorm_nonneg (allocDev a)], hmin_iff⟩, ?_, ?_, ?_⟩
  · -- 2. 1-step plain-SGD invariance iff a = a^K
    constructor
    · intro hinv
      have hconst : ∀ j l : Fin k, a j = a l := by
        intro j l
        have heq := hinv j l
        have hsmul : (η * (a j - a l)) • g_w = 0 := by
          have h1 : (η * a j) • g_w = (η * a l) • g_w := by
            have := congrArg (fun z => w - z) heq
            simpa [sub_sub_cancel] using this
          rw [mul_sub, sub_smul, h1, sub_self]
        have hzero : η * (a j - a l) = 0 := (smul_eq_zero.mp hsmul).resolve_right hgw
        have hsub : a j - a l = 0 := (mul_eq_zero.mp hzero).resolve_left hη
        linarith
      ext j
      have hkR : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hk.ne'
      have hsum_eq : (k : ℝ) * a j = 1 := by
        calc (k : ℝ) * a j = ∑ _l : Fin k, a j := by
              simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          _ = ∑ l : Fin k, a l := Finset.sum_congr rfl fun l _ => hconst j l
          _ = 1 := ha
      unfold kroneckerAlloc
      field_simp [hkR]; linarith
    · rintro rfl j l
      simp [kroneckerAlloc]
  · -- 3. Unique EoS pinch survivor
    have hball := (theorem_1_5_eos_compactification_and_generic_bounds.2.2.1 hk ha hηp hlam)
    rw [hball, hpinch, sub_self]
    constructor
    · intro hle
      exact hdev_eq.mp ((sqNorm_eq_zero_iff _).mp (le_antisymm hle (sqNorm_nonneg _)))
    · rintro rfl
      rw [hdev_eq.mpr rfl, sqNorm_zero]
  · -- 4. Simultaneous dynamical energy scaling
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp_rw [sqNorm_smul, ← Finset.sum_mul]; rfl
    · simp_rw [sqNorm_smul, ← Finset.sum_mul]; rfl
    · simp_rw [frobSq_smul, ← Finset.sum_mul]; rfl
    · simp_rw [sqNorm_smul, ← Finset.sum_mul]; rfl

end
end
end Paper.Ch1
