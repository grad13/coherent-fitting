module

public import Paper.Math.Kronecker.KFACInvariance
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 9c: Multi-Stage K-FAC Invariance Theorem & Isotropic Damping Converses -/

/-- **Proposition 1.10 (`proposition_1_10_multistage_kfac_invariance` — Multi-Stage K-FAC Invariance)**:
Consider a `k`-copy Kronecker-lifted 2-layer block `(Ṽ(a), W̃(a)) = (kfacLiftV a V, kfacLiftW k W)`
with mixing vector `a ∈ 𝒜_k` (`IsCCAlloc a`, `∑ j, a j = 1`, `τ_k(a) = cancellationTension a = ‖a‖₂²`):
- **(a) Exact Kronecker Block Factorization & Copy-Factor Pseudoinverses**:
  - Replicated activations `h^{(k)}_s(j, r) = h_s(r)`, scaled sensitivities `δ^{(k)}_s(j, r) = a_j δ_s(r)`,
    and lifted batch gradients `∇_{W̃_j} L = a_j ∇_W L`, `∇_{Ṽ_j} L = ∇_V L`.
  - Unchanged `A_in` and `G_out`, while `A_V^{(k)} = J_k ⊗ A_h` (`J_k 1_k = k 1_k`) and
    `G_W^{(k)} = (a aᵀ) ⊗ G_δ` (`(a aᵀ) a = ‖a‖₂² a`), with exact 4-axiom Moore–Penrose
    pseudoinverses `J_k⁺ = k⁻² J_k`, `(a aᵀ)⁺ = ‖a‖₂⁻⁴ (a aᵀ)`, `(A_V^{(k)})⁺ = J_k⁺ ⊗ A_h⁺`,
    and `(G_W^{(k)})⁺ = (a aᵀ)⁺ ⊗ G_δ⁺`.
- **(b) Exact K-FAC Preconditioned Step Invariance (Pseudoinverse & Stage-Covariant Damping)**:
  - Undamped block-pseudoinverse K-FAC updates `W̃_j` by `ΔW̃_j = -η (a_j / ‖a‖₂²) (G_δ⁺ ∇_W L A_in⁺)`
    and `Ṽ_j` by `ΔṼ_j = -η (1 / k) (G_out⁺ ∇_V L A_h⁺)`. At uniform `a = a^K` (`a_j = 1/k`,
    `a_j / ‖a‖₂² = 1`), `ΔW̃_j = -η (G_δ⁺ ∇_W L A_in⁺)` identically for all `j`, preserving exact
    row synchronization `W̃'_j = W̃'_l = W'` and exact 1-step functional evaluation equality
    `f_{(Ṽ', W̃')}(x) = f_{(V', W')}(x)` for all `x` and `η`.
  - Stage-covariantly damped K-FAC (`γ_G^{(k)} = ‖a‖₂² γ_G`, `γ_A^{(k)} = k γ_A`) likewise preserves
    exact row synchronization and exact 1-step functional evaluation equality at `a = a^K` for all
    `x` and `η`.
- **(c) Honest Converse (Non-Uniform Allocation & Unscaled Isotropic Euclidean Damping Escape)**:
  - Whenever `k ≥ 2` and `a_{j₁} ≠ a_{j₂}` (`a ≠ 0`, `η ≠ 0`, nonzero base update), K-FAC breaks
    copy row synchronization on step 1 (`W̃'_{j₁} ≠ W̃'_{j₂}`).
  - Whenever `k ≥ 2`, `γ > 0` is unscaled isotropic Euclidean damping, and `η ≠ 0`,
    `(a^K (a^K)ᵀ + γ I_k)⁻¹ a^K ≠ (1 + γ)⁻¹ a^K`, `(J_k + γ I_k)⁻¹ 1_k ≠ (k (1 + γ))⁻¹ 1_k`,
    and 1-step unscaled isotropically damped K-FAC on the uniform `k`-copy lift strictly breaks
    functional evaluation equality for every `σ` with `σ 1 ≠ 0` (including both `Real.tanh` and `relu`). -/
theorem proposition_1_10_multistage_kfac_invariance
    {k m d_out d_h d_in : ℕ} (hk : 0 < k) :
    -- (a) Exact forward/backward lifting, Kronecker Fisher factorization, and MP pseudoinverses
    ((∀ {a : Fin k → ℝ}, IsCCAlloc a → ∀ (σ σ' : ℝ → ℝ)
        (V : Matrix (Fin d_out) (Fin d_h) ℝ) (W : Matrix (Fin d_h) (Fin d_in) ℝ)
        (p : Fin m → ℝ) (X : Fin m → Fin d_in → ℝ) (δ_out : Fin m → Fin d_out → ℝ),
        let W_lift := kfacLiftW k W
        let V_lift := kfacLiftV a V
        let h_base := fun s => layerAct σ W (X s)
        let h_lift := fun s => layerAct σ W_lift (X s)
        let δ_base := fun s => layerSens σ' V W (X s) (δ_out s)
        let δ_lift := fun s => layerSens σ' V_lift W_lift (X s) (δ_out s)
        (∀ x, twoLayerEval σ V_lift W_lift x = twoLayerEval σ V W x) ∧
        (∀ s j r, h_lift s (j, r) = h_base s r) ∧
        (∀ s j r, δ_lift s (j, r) = a j * δ_base s r) ∧
        (∀ j r i, batchGradW p δ_lift X (j, r) i = a j * batchGradW p δ_base X r i) ∧
        (∀ o j r, batchGradV p δ_out h_lift o (j, r) = batchGradV p δ_out h_base o r) ∧
        batchCov p h_lift = kronMat (onesMat k) (batchCov p h_base) ∧
        batchCov p δ_lift = kronMat (outerAllocMat a) (batchCov p δ_base)) ∧
     onesMat k *ᵥ (fun _ : Fin k => (1 : ℝ)) = (k : ℝ) • (fun _ : Fin k => (1 : ℝ)) ∧
     IsMoorePenroseMat (onesMat k) (onesMatPseudoinv k) ∧
     (∀ {a : Fin k → ℝ}, a ≠ 0 →
        outerAllocMat a *ᵥ a = cancellationTension a • a ∧
        IsMoorePenroseMat (outerAllocMat a) (outerAllocPseudoinv a)) ∧
     (∀ {a : Fin k → ℝ} (_ha : a ≠ 0)
        {A_h A_h_pinv G_δ G_δ_pinv : Matrix (Fin d_h) (Fin d_h) ℝ},
        IsMoorePenroseMat A_h A_h_pinv → IsMoorePenroseMat G_δ G_δ_pinv →
        IsMoorePenroseMat (kronMat (onesMat k) A_h) (kronMat (onesMatPseudoinv k) A_h_pinv) ∧
        IsMoorePenroseMat (kronMat (outerAllocMat a) G_δ)
          (kronMat (outerAllocPseudoinv a) G_δ_pinv))) ∧
    -- (b1) Undamped block-pseudoinverse K-FAC step formula & exact invariance at uniform a = a^K
    (∀ {a : Fin k → ℝ} (_ha_cc : IsCCAlloc a) (_ha_ne : a ≠ 0)
      (σ : ℝ → ℝ) (V : Matrix (Fin d_out) (Fin d_h) ℝ) (W : Matrix (Fin d_h) (Fin d_in) ℝ)
      (gradV : Matrix (Fin d_out) (Fin d_h) ℝ) (gradW : Matrix (Fin d_h) (Fin d_in) ℝ)
      (G_δ_pinv A_h_pinv : Matrix (Fin d_h) (Fin d_h) ℝ)
      (A_in_pinv : Matrix (Fin d_in) (Fin d_in) ℝ)
      (G_out_pinv : Matrix (Fin d_out) (Fin d_out) ℝ) (η : ℝ),
      let gradW_lift : Matrix (Fin k × Fin d_h) (Fin d_in) ℝ := fun p i => a p.1 * gradW p.2 i
      let gradV_lift : Matrix (Fin d_out) (Fin k × Fin d_h) ℝ := fun o p => gradV o p.2
      let W'_lift := kfacStepW (kfacLiftW k W)
        (kronMat (outerAllocPseudoinv a) G_δ_pinv) gradW_lift A_in_pinv η
      let V'_lift := kfacStepV (kfacLiftV a V)
        G_out_pinv gradV_lift (kronMat (onesMatPseudoinv k) A_h_pinv) η
      let W'_base := kfacStepW W G_δ_pinv gradW A_in_pinv η
      let V'_base := kfacStepV V G_out_pinv gradV A_h_pinv η
      (∀ j r i, W'_lift (j, r) i - W r i =
          -(η * (a j / cancellationTension a)) * ((G_δ_pinv * gradW * A_in_pinv) r i)) ∧
      (∀ o j r, V'_lift o (j, r) - a j * V o r =
          -(η / (k : ℝ)) * ((G_out_pinv * gradV * A_h_pinv) o r)) ∧
      (a = kroneckerAlloc k →
        (∀ j l r i, W'_lift (j, r) i = W'_lift (l, r) i ∧ W'_lift (j, r) i = W'_base r i) ∧
        V'_lift = kfacLiftV (kroneckerAlloc k) V'_base ∧
        ∀ x, twoLayerEval σ V'_lift W'_lift x = twoLayerEval σ V'_base W'_base x)) ∧
    -- (b2) Stage-covariant damped K-FAC (γ_G^(k) = ‖a‖₂² γ_G, γ_A^(k) = k γ_A) exact step invariance
    (∀ (σ : ℝ → ℝ) (V : Matrix (Fin d_out) (Fin d_h) ℝ) (W : Matrix (Fin d_h) (Fin d_in) ℝ)
      (gradV : Matrix (Fin d_out) (Fin d_h) ℝ) (gradW : Matrix (Fin d_h) (Fin d_in) ℝ)
      (G_δ A_h G_δ_inv A_h_inv : Matrix (Fin d_h) (Fin d_h) ℝ)
      (A_in_inv : Matrix (Fin d_in) (Fin d_in) ℝ)
      (G_out_inv : Matrix (Fin d_out) (Fin d_out) ℝ)
      (G_W_lift_inv A_V_lift_inv : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)
      {γ_G γ_A : ℝ} (_hγG : 0 < γ_G) (_hγA : 0 < γ_A) (η : ℝ),
      let aK := kroneckerAlloc k
      (G_δ + γ_G • (1 : Matrix (Fin d_h) (Fin d_h) ℝ)) * G_δ_inv = 1 →
      A_h_inv * (A_h + γ_A • (1 : Matrix (Fin d_h) (Fin d_h) ℝ)) = 1 →
      G_W_lift_inv * (kronMat (outerAllocMat aK) G_δ +
        (cancellationTension aK * γ_G) • (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)) = 1 →
      (kronMat (onesMat k) A_h +
        ((k : ℝ) * γ_A) • (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)) * A_V_lift_inv = 1 →
      let gradW_lift : Matrix (Fin k × Fin d_h) (Fin d_in) ℝ := fun p i => aK p.1 * gradW p.2 i
      let gradV_lift : Matrix (Fin d_out) (Fin k × Fin d_h) ℝ := fun o p => gradV o p.2
      let W'_lift := kfacStepW (kfacLiftW k W) G_W_lift_inv gradW_lift A_in_inv η
      let V'_lift := kfacStepV (kfacLiftV aK V) G_out_inv gradV_lift A_V_lift_inv η
      let W'_base := kfacStepW W G_δ_inv gradW A_in_inv η
      let V'_base := kfacStepV V G_out_inv gradV A_h_inv η
      (∀ j l r i, W'_lift (j, r) i = W'_lift (l, r) i ∧ W'_lift (j, r) i = W'_base r i) ∧
      V'_lift = kfacLiftV aK V'_base ∧
      ∀ x, twoLayerEval σ V'_lift W'_lift x = twoLayerEval σ V'_base W'_base x) ∧
    -- (c) Honest Converses: non-uniform allocation escape & unscaled isotropic damping escape
    ((∀ {a : Fin k → ℝ} (_ha : a ≠ 0) {j₁ j₂ : Fin k} (_hne : a j₁ ≠ a j₂)
        (W : Matrix (Fin d_h) (Fin d_in) ℝ)
        (gradW : Matrix (Fin d_h) (Fin d_in) ℝ)
        (G_δ_pinv : Matrix (Fin d_h) (Fin d_h) ℝ)
        (A_in_pinv : Matrix (Fin d_in) (Fin d_in) ℝ) {η : ℝ} (_hη : η ≠ 0),
        G_δ_pinv * gradW * A_in_pinv ≠ 0 →
        let gradW_lift : Matrix (Fin k × Fin d_h) (Fin d_in) ℝ := fun p i => a p.1 * gradW p.2 i
        let W'_lift := kfacStepW (kfacLiftW k W)
          (kronMat (outerAllocPseudoinv a) G_δ_pinv) gradW_lift A_in_pinv η
        (fun r i => W'_lift (j₁, r) i) ≠ (fun r i => W'_lift (j₂, r) i)) ∧
     (2 ≤ k → ∀ {γ : ℝ} (_hγ : 0 < γ),
        (outerAllocMat (kroneckerAlloc k) + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) *
          dampedAllocInv (kroneckerAlloc k) γ = 1 ∧
        (onesMat k + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) * dampedOnesInv k γ = 1 ∧
        dampedAllocInv (kroneckerAlloc k) γ *ᵥ kroneckerAlloc k ≠
          (1 + γ)⁻¹ • kroneckerAlloc k ∧
        dampedOnesInv k γ *ᵥ (fun _ : Fin k => (1 : ℝ)) ≠
          ((k : ℝ) * (1 + γ))⁻¹ • (fun _ : Fin k => (1 : ℝ)) ∧
        Real.tanh 1 ≠ 0 ∧ relu 1 ≠ 0 ∧
        ∀ (σ : ℝ → ℝ), σ 1 ≠ 0 → ∀ {η : ℝ}, η ≠ 0 →
          let W1 : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => 1
          let V0 : Matrix (Fin 1) (Fin 1) ℝ := 0
          let x1 : Fin 1 → ℝ := fun _ => 1
          let δ1 : Fin 1 → ℝ := fun _ => 1
          let h1 := layerAct σ W1 x1
          let h1_lift := layerAct σ (kfacLiftW k W1) x1
          let gradV_b := batchGradV (fun _ : Fin 1 => (1 : ℝ)) (fun _ => δ1) (fun _ => h1)
          let gradV_l := batchGradV (fun _ : Fin 1 => (1 : ℝ)) (fun _ => δ1) (fun _ => h1_lift)
          let G_out_inv : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => (1 + γ)⁻¹
          let A_b_inv : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => ((σ 1) ^ 2 + γ)⁻¹
          let A_l_iso_inv : Matrix (Fin k × Fin 1) (Fin k × Fin 1) ℝ :=
            kronMat (γ⁻¹ • (1 : Matrix (Fin k) (Fin k) ℝ) -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) • onesMat k)
              (1 : Matrix (Fin 1) (Fin 1) ℝ)
          (batchCov (fun _ : Fin 1 => (1 : ℝ)) (fun _ => h1_lift) +
            γ • (1 : Matrix (Fin k × Fin 1) (Fin k × Fin 1) ℝ)) * A_l_iso_inv = 1 ∧
          twoLayerEval σ (kfacStepV (kfacLiftV (kroneckerAlloc k) V0)
              G_out_inv gradV_l A_l_iso_inv η) (kfacLiftW k W1) x1 ≠
            twoLayerEval σ (kfacStepV V0 G_out_inv gradV_b A_b_inv η) W1 x1)) := by
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hk_ne : (k : ℝ) ≠ 0 := hk_pos.ne'
  have hK_alloc : IsCCAlloc (kroneckerAlloc k) := by
    unfold IsCCAlloc kroneckerAlloc
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [hk_ne]
  have hτK : cancellationTension (kroneckerAlloc k) = (1 : ℝ) / (k : ℝ) := by
    rw [cc_pythagorean hk hK_alloc]
    have h0 : allocDev (kroneckerAlloc k) = 0 := by ext j; simp [allocDev, kroneckerAlloc]
    rw [h0, sqNorm_zero, add_zero]
  have hinv := kfac_multistage_invariance_parts hk (m := m) (d_out := d_out) (d_h := d_h) (d_in := d_in)
  refine ⟨hinv.1, hinv.2.1, hinv.2.2, ⟨?_, ?_⟩⟩
  · -- (c1) Honest converse 1: non-uniform a breaks copy row synchronization on step 1
    intro a ha j₁ j₂ hne W gradW G_δ_pinv A_in_pinv η hη hU_ne gradW_lift W'_lift heq
    have hs_pos : 0 < sqNorm a := (sqNorm_pos_iff a).mpr ha
    have hs_ne : sqNorm a ≠ 0 := hs_pos.ne'
    apply hU_ne
    ext r i
    have hrow : W'_lift (j₁, r) i = W'_lift (j₂, r) i := congrFun (congrFun heq r) i
    let gP : Fin d_h → Fin d_h → ℝ := G_δ_pinv
    let gW : Fin d_h → Fin d_in → ℝ := gradW
    let aP : Fin d_in → Fin d_in → ℝ := A_in_pinv
    have hstep : ∀ j : Fin k,
        W'_lift (j, r) i = W r i -
          (η * (a j / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i) := by
      intro j
      change W r i - η * (∑ m' : Fin d_in,
          (∑ p : Fin k × Fin d_h,
            ((sqNorm a ^ 2)⁻¹ * (a j * a p.1) * gP r p.2) * (a p.1 * gW p.2 m')) *
          aP m' i) =
        W r i - (η * (a j / sqNorm a)) *
          (∑ m' : Fin d_in, (∑ q : Fin d_h, gP r q * gW q m') * aP m' i)
      congr 1
      calc η * ∑ m' : Fin d_in,
              (∑ p : Fin k × Fin d_h,
                ((sqNorm a ^ 2)⁻¹ * (a j * a p.1) * gP r p.2) * (a p.1 * gW p.2 m')) *
              aP m' i
          = η * ∑ m' : Fin d_in,
              ((a j / sqNorm a) * ∑ q : Fin d_h, gP r q * gW q m') * aP m' i := by
            congr 1; refine Finset.sum_congr rfl fun m' _ => ?_
            congr 1
            rw [Fintype.sum_prod_type]
            calc ∑ l : Fin k, ∑ q : Fin d_h,
                    ((sqNorm a ^ 2)⁻¹ * (a j * a l) * gP r q) * (a l * gW q m')
                = (∑ l : Fin k, ((sqNorm a ^ 2)⁻¹ * a j * (a l) ^ 2)) *
                    ∑ q : Fin d_h, gP r q * gW q m' := by
                  rw [Finset.sum_mul]
                  refine Finset.sum_congr rfl fun l _ => ?_
                  rw [Finset.mul_sum]
                  exact Finset.sum_congr rfl fun q _ => by ring
              _ = ((sqNorm a ^ 2)⁻¹ * a j * sqNorm a) *
                    ∑ q : Fin d_h, gP r q * gW q m' := by
                  unfold sqNorm
                  rw [← Finset.mul_sum]
              _ = (a j / sqNorm a) * ∑ q : Fin d_h, gP r q * gW q m' := by
                  congr 1; field_simp [hs_ne]
        _ = (η * (a j / sqNorm a)) * ∑ m' : Fin d_in,
              (∑ q : Fin d_h, gP r q * gW q m') * aP m' i := by
            rw [Finset.mul_sum, Finset.mul_sum]
            exact Finset.sum_congr rfl fun m' _ => by ring
    rw [hstep j₁, hstep j₂] at hrow
    have hcoeff_ne : η * ((a j₁ - a j₂) / sqNorm a) ≠ 0 :=
      mul_ne_zero hη (div_ne_zero (sub_ne_zero.mpr hne) hs_ne)
    have hprod0 : (η * ((a j₁ - a j₂) / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i) = 0 := by
      have hring : (η * ((a j₁ - a j₂) / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i) =
          (W r i - (η * (a j₂ / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i)) -
          (W r i - (η * (a j₁ / sqNorm a)) * ((G_δ_pinv * gradW * A_in_pinv) r i)) := by ring
      rw [hring, hrow, sub_self]
    exact (mul_eq_zero.mp hprod0).resolve_left hcoeff_ne
  · -- (c2) Honest converse 2: unscaled isotropic Euclidean damping escape (k ≥ 2, γ > 0)
    intro hk2 γ hγ
    have hk_gt1 : (1 : ℝ) < (k : ℝ) := by exact_mod_cast (show 1 < k by omega)
    have hd1 := dampedAllocInv_mul (kroneckerAlloc k) hγ
    have hd2 := dampedAllocInv_mul (fun _ : Fin k => (1 : ℝ)) hγ
    have htanh1 : Real.tanh 1 ≠ 0 := by
      rw [Real.tanh_eq_sinh_div_cosh]
      have hs : 0 < Real.sinh 1 := by
        rw [Real.sinh_eq]
        have : Real.exp (-1) < Real.exp 1 := Real.exp_lt_exp.mpr (by norm_num)
        linarith
      exact (div_pos hs (Real.cosh_pos 1)).ne'
    have hrelu1 : relu 1 ≠ 0 := by simp [relu]
    refine ⟨hd1.1, ?_, ?_, ?_, htanh1, hrelu1, ?_⟩
    · simpa only [dampedOnesInv, onesMat_eq_outer] using hd2.1
    · intro heq
      rw [hd1.2.2] at heq
      have h0 := congrFun heq ⟨0, hk⟩
      simp only [Pi.smul_apply, smul_eq_mul, kroneckerAlloc] at h0
      have hsK : sqNorm (kroneckerAlloc k) = (1 : ℝ) / (k : ℝ) := hτK
      rw [hsK] at h0
      have h1k_ne : (1 : ℝ) / (k : ℝ) ≠ 0 := div_ne_zero one_ne_zero hk_ne
      have hinv_eq : ((1 : ℝ) / (k : ℝ) + γ)⁻¹ = (1 + γ)⁻¹ := mul_right_cancel₀ h1k_ne h0
      have hdenom_eq : (1 : ℝ) / (k : ℝ) + γ = 1 + γ := inv_injective hinv_eq
      have h1k_eq1 : (1 : ℝ) / (k : ℝ) = 1 := by linarith
      have hk_eq1 : (k : ℝ) = 1 := by field_simp [hk_ne] at h1k_eq1; linarith
      linarith
    · intro heq
      change dampedAllocInv (fun _ : Fin k => (1 : ℝ)) γ *ᵥ (fun _ : Fin k => (1 : ℝ)) = _ at heq
      rw [hd2.2.2, sqNorm_ones] at heq
      have h0 := congrFun heq ⟨0, hk⟩
      simp only [Pi.smul_apply, smul_eq_mul, mul_one] at h0
      have hdenom_eq : (k : ℝ) + γ = (k : ℝ) * (1 + γ) := inv_injective h0
      have hmul0 : ((k : ℝ) - 1) * γ = 0 := by linarith
      have : (k : ℝ) - 1 = 0 := (mul_eq_zero.mp hmul0).resolve_right hγ.ne'
      linarith
    · intro σ hσ1 η hη W1 V0 x1 δ1 h1 h1_lift gradV_b gradV_l G_out_inv A_b_inv A_l_iso_inv
      have hσ_sq_pos : 0 < (σ 1) ^ 2 := sq_pos_of_ne_zero hσ1
      have hγ_ne : γ ≠ 0 := hγ.ne'
      have hden1_pos : 0 < (σ 1) ^ 2 + γ := add_pos hσ_sq_pos hγ
      have hdenk_pos : 0 < (k : ℝ) * (σ 1) ^ 2 + γ :=
        add_pos (mul_pos hk_pos hσ_sq_pos) hγ
      have hG_pos : 0 < 1 + γ := by linarith
      have hh1_val : ∀ r : Fin 1, h1 r = σ 1 := by
        intro r; fin_cases r; simp [h1, layerAct, W1, x1, Matrix.mulVec, dotProduct]
      have hh1_lift_val : ∀ p : Fin k × Fin 1, h1_lift p = σ 1 := by
        intro ⟨j, r⟩; fin_cases r; simp [h1_lift, layerAct, kfacLiftW, W1, x1, Matrix.mulVec, dotProduct]
      have hcov_eq : batchCov (fun _ : Fin 1 => (1 : ℝ)) (fun _ => h1_lift) +
            γ • (1 : Matrix (Fin k × Fin 1) (Fin k × Fin 1) ℝ) =
          kronMat ((σ 1) ^ 2 • onesMat k + γ • (1 : Matrix (Fin k) (Fin k) ℝ))
            (1 : Matrix (Fin 1) (Fin 1) ℝ) := by
        ext ⟨j₁, r₁⟩ ⟨j₂, r₂⟩
        fin_cases r₁; fin_cases r₂
        simp only [Matrix.add_apply, batchCov, Fin.sum_univ_one, one_mul, hh1_lift_val,
          Matrix.smul_apply, smul_eq_mul, kronMat, onesMat, mul_one]
        by_cases hj : j₁ = j₂
        · subst hj; simp [sq]
        · simp [Prod.ext_iff, hj, sq]
      have hinv_ok : (batchCov (fun _ : Fin 1 => (1 : ℝ)) (fun _ => h1_lift) +
            γ • (1 : Matrix (Fin k × Fin 1) (Fin k × Fin 1) ℝ)) * A_l_iso_inv = 1 := by
        dsimp only [A_l_iso_inv]
        rw [hcov_eq, kronMat_mul, Matrix.mul_one]
        have hJ2 : onesMat k * onesMat k = (k : ℝ) • onesMat k := by
          rw [onesMat_eq_outer, outerAllocMat_mul_self, sqNorm_ones]
        have hk_inv : ((σ 1) ^ 2 • onesMat k + γ • (1 : Matrix (Fin k) (Fin k) ℝ)) *
            (γ⁻¹ • (1 : Matrix (Fin k) (Fin k) ℝ) -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) • onesMat k) = 1 := by
          rw [Matrix.add_mul, Matrix.mul_sub, Matrix.mul_sub, Matrix.mul_smul, Matrix.mul_one,
            Matrix.mul_smul, Matrix.smul_mul, hJ2, Matrix.smul_mul, Matrix.one_mul,
            Matrix.smul_mul, Matrix.one_mul, smul_smul, smul_smul, smul_smul, smul_smul,
            mul_inv_cancel₀ hγ_ne, one_smul]
          ext j₁ j₂
          let oM : Fin k → Fin k → ℝ := onesMat k
          let iM : Fin k → Fin k → ℝ := (1 : Matrix (Fin k) (Fin k) ℝ)
          change (γ⁻¹ * (σ 1) ^ 2) * oM j₁ j₂ -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹ * (σ 1) ^ 2 * (k : ℝ)) * oM j₁ j₂ +
              (iM j₁ j₂ -
                γ * (((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) * oM j₁ j₂)) =
            iM j₁ j₂
          have hc0 : γ⁻¹ * (σ 1) ^ 2 -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹ * (σ 1) ^ 2 * (k : ℝ)) -
              γ * ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) = 0 := by
            field_simp [hγ_ne, hdenk_pos.ne']; ring
          have hid : (γ⁻¹ * (σ 1) ^ 2) * oM j₁ j₂ -
              ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹ * (σ 1) ^ 2 * (k : ℝ)) * oM j₁ j₂ +
              (iM j₁ j₂ -
                γ * (((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) * oM j₁ j₂)) =
            iM j₁ j₂ +
              (γ⁻¹ * (σ 1) ^ 2 -
                ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹ * (σ 1) ^ 2 * (k : ℝ)) -
                γ * ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹)) * oM j₁ j₂ := by ring
          rw [hid, hc0, zero_mul, add_zero]
        rw [hk_inv]
        ext ⟨j₁, r₁⟩ ⟨j₂, r₂⟩
        fin_cases r₁; fin_cases r₂
        simp [kronMat, Matrix.one_apply, Prod.ext_iff]
      refine ⟨hinv_ok, ?_⟩
      intro heval
      have heval0 := congrFun heval 0
      have hbase_val : twoLayerEval σ (kfacStepV V0 G_out_inv gradV_b A_b_inv η) W1 x1 0 =
          -η * (1 + γ)⁻¹ * ((σ 1) ^ 2 + γ)⁻¹ * (σ 1) ^ 2 := by
        change ∑ r : Fin 1,
            (0 - η * (∑ u : Fin 1, (∑ v : Fin 1, G_out_inv 0 v * gradV_b v u) * A_b_inv u r)) *
              h1 r = _
        simp only [Fin.sum_univ_one, hh1_val 0, G_out_inv, A_b_inv, gradV_b, batchGradV, δ1]
        ring
      have hlift_entry : ∀ j : Fin k,
          (kfacStepV (kfacLiftV (kroneckerAlloc k) V0) G_out_inv gradV_l A_l_iso_inv η) 0 (j, 0) =
            -η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * σ 1 := by
        intro j
        have hgl : ∀ l : Fin k, (G_out_inv * gradV_l) 0 (l, 0) = (1 + γ)⁻¹ * σ 1 := by
          intro l
          change ∑ u : Fin 1, G_out_inv 0 u * gradV_l u (l, 0) = _
          simp only [Fin.sum_univ_one, G_out_inv, gradV_l, batchGradV, δ1]
          rw [hh1_lift_val (l, 0)]
          ring
        change kroneckerAlloc k j * 0 - η * (∑ p : Fin k × Fin 1,
            (G_out_inv * gradV_l) 0 p * A_l_iso_inv p (j, 0)) = _
        rw [Fintype.sum_prod_type]
        simp only [Fin.sum_univ_one]
        have hterm_l : ∀ l : Fin k,
            (G_out_inv * gradV_l) 0 (l, 0) * A_l_iso_inv (l, 0) (j, 0) =
              (1 + γ)⁻¹ * σ 1 *
                (γ⁻¹ * (1 : Matrix (Fin k) (Fin k) ℝ) l j -
                  (σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) := by
          intro l
          rw [hgl l]
          change (1 + γ)⁻¹ * σ 1 *
              ((γ⁻¹ * (1 : Matrix (Fin k) (Fin k) ℝ) l j -
                ((σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) * 1) * 1) = _
          ring
        simp_rw [hterm_l]
        have hsum_j : ∑ l : Fin k,
            (1 + γ)⁻¹ * σ 1 *
              (γ⁻¹ * (1 : Matrix (Fin k) (Fin k) ℝ) l j -
                (σ 1) ^ 2 * (γ * ((k : ℝ) * (σ 1) ^ 2 + γ))⁻¹) =
            (1 + γ)⁻¹ * σ 1 * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ := by
          rw [← Finset.mul_sum, Finset.sum_sub_distrib]
          have h1s : ∑ l : Fin k, γ⁻¹ * (1 : Matrix (Fin k) (Fin k) ℝ) l j = γ⁻¹ := by
            rw [Finset.sum_eq_single j]
            · simp
            · intro l _ hlj; simp [hlj]
            · intro hj; exact absurd (Finset.mem_univ j) hj
          rw [h1s, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          congr 1
          field_simp [hγ_ne, hdenk_pos.ne']; ring
        rw [hsum_j]; ring
      have hlift_val : twoLayerEval σ (kfacStepV (kfacLiftV (kroneckerAlloc k) V0)
            G_out_inv gradV_l A_l_iso_inv η) (kfacLiftW k W1) x1 0 =
          -η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2) := by
        simp only [twoLayerEval, Matrix.mulVec, dotProduct]
        rw [Fintype.sum_prod_type]
        simp only [Fin.sum_univ_one]
        have hterm : ∀ j : Fin k,
            (kfacStepV (kfacLiftV (kroneckerAlloc k) V0) G_out_inv gradV_l A_l_iso_inv η) 0 (j, 0) *
              layerAct σ (kfacLiftW k W1) x1 (j, 0) =
            (-η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * σ 1) * σ 1 := by
          intro j; rw [hlift_entry j]; exact congrArg _ (hh1_lift_val (j, 0))
        simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        ring
      rw [hlift_val, hbase_val] at heval0
      have hdiff0 : (-η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2)) -
          (-η * (1 + γ)⁻¹ * ((σ 1) ^ 2 + γ)⁻¹ * (σ 1) ^ 2) = 0 := sub_eq_zero.mpr heval0
      have hfac : (-η * (1 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ * ((k : ℝ) * (σ 1) ^ 2)) -
          (-η * (1 + γ)⁻¹ * ((σ 1) ^ 2 + γ)⁻¹ * (σ 1) ^ 2) =
          -η * (1 + γ)⁻¹ * (σ 1) ^ 2 *
            (((k : ℝ) * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹) - ((σ 1) ^ 2 + γ)⁻¹) := by ring
      rw [hfac] at hdiff0
      have hpre_ne : -η * (1 + γ)⁻¹ * (σ 1) ^ 2 ≠ 0 :=
        mul_ne_zero (mul_ne_zero (neg_ne_zero.mpr hη) (inv_ne_zero hG_pos.ne')) hσ_sq_pos.ne'
      have hfrac0 : (k : ℝ) * ((k : ℝ) * (σ 1) ^ 2 + γ)⁻¹ - ((σ 1) ^ 2 + γ)⁻¹ = 0 :=
        (mul_eq_zero.mp hdiff0).resolve_left hpre_ne
      have hnum : (k : ℝ) * ((σ 1) ^ 2 + γ) = (k : ℝ) * (σ 1) ^ 2 + γ := by
        have h1 : (k : ℝ) / ((k : ℝ) * (σ 1) ^ 2 + γ) = 1 / ((σ 1) ^ 2 + γ) := by
          simpa [div_eq_mul_inv] using sub_eq_zero.mp hfrac0
        have := (div_eq_div_iff hdenk_pos.ne' hden1_pos.ne').mp h1
        linarith
      have hkm1 : ((k : ℝ) - 1) * γ = 0 := by linarith
      have : (k : ℝ) - 1 = 0 := (mul_eq_zero.mp hkm1).resolve_right hγ_ne
      linarith

end
end
end Paper.Ch1
