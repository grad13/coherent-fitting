module

public import Paper.Math.Kronecker.KFACHelpers
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 9b: Multi-Stage K-FAC Forward/Backward Factorization & Exact Step Invariance -/

/-- Parts `(a)` and `(b1)`–`(b2)` of `proposition_1_10_multistage_kfac_invariance`: exact forward/backward
lifting, Kronecker Fisher factorization, Moore–Penrose pseudoinverses, undamped K-FAC invariance at
`a = a^K`, and stage-covariantly damped K-FAC step invariance. -/
lemma kfac_multistage_invariance_parts
    {k m d_out d_h d_in : ℕ} (hk : 0 < k) :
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
      ∀ x, twoLayerEval σ V'_lift W'_lift x = twoLayerEval σ V'_base W'_base x) := by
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
  refine ⟨⟨?_, ?_, onesMat_moorePenrose hk, ?_, ?_⟩, ?_, ?_⟩
  · -- (a1) Forward, activation, sensitivity, gradient, and Kronecker Fisher block identities
    intro a ha σ σ' V W p X δ_out W_lift V_lift h_base h_lift δ_base δ_lift
    have hh : ∀ s j r, h_lift s (j, r) = h_base s r := fun _ _ _ => rfl
    have hδ : ∀ s j r, δ_lift s (j, r) = a j * δ_base s r := by
      intro s j r
      dsimp only [δ_lift, δ_base, layerSens, W_lift, V_lift, kfacLiftW, kfacLiftV,
        Matrix.mulVec, dotProduct, Matrix.transpose_apply]
      have hpull : ∑ o : Fin d_out, a j * V o r * δ_out s o =
          a j * ∑ o : Fin d_out, V o r * δ_out s o := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun o _ => by ring
      rw [hpull]; ring
    refine ⟨fun x => twoLayerEval_lift_eq ha σ V W x, hh, hδ, ?_, ?_, ?_, ?_⟩
    · intro j r i
      simp only [batchGradW, hδ]
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun s _ => by ring
    · intro o j r
      simp only [batchGradV, hh]
    · ext ⟨j₁, r₁⟩ ⟨j₂, r₂⟩
      simp [batchCov, kronMat, onesMat, hh]
    · ext ⟨j₁, r₁⟩ ⟨j₂, r₂⟩
      simp only [batchCov, kronMat, outerAllocMat, hδ]
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun s _ => by ring
  · -- (a2) J_k * 1_k = k * 1_k
    ext j
    simp [Matrix.mulVec, dotProduct, onesMat]
  · -- (a3) (a aᵀ) a = τ_k(a) a & Moore–Penrose of a aᵀ
    intro a ha
    refine ⟨?_, outerAllocMat_moorePenrose ha⟩
    ext j
    simp only [Matrix.mulVec, dotProduct, outerAllocMat, Pi.smul_apply, smul_eq_mul,
      cancellationTension, sqNorm]
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun l _ => by ring
  · -- (a4) Kronecker block Moore–Penrose pseudoinverses
    intro a ha A_h A_h_pinv G_δ G_δ_pinv hAh hGδ
    exact ⟨kronMat_moorePenrose (onesMat_moorePenrose hk) hAh,
      kronMat_moorePenrose (outerAllocMat_moorePenrose ha) hGδ⟩
  · -- (b1) Undamped block-pseudoinverse K-FAC step & invariance at a = a^K
    intro a ha_cc ha_ne σ V W gradV gradW G_δ_pinv A_h_pinv A_in_pinv G_out_pinv η
      gradW_lift gradV_lift W'_lift V'_lift W'_base V'_base
    have hs_pos : 0 < sqNorm a := (sqNorm_pos_iff a).mpr ha_ne
    have hs_ne : sqNorm a ≠ 0 := hs_pos.ne'
    have hGW_prod : ∀ j r i,
        ((kronMat (outerAllocPseudoinv a) G_δ_pinv * gradW_lift * A_in_pinv) (j, r) i) =
          (a j / cancellationTension a) * ((G_δ_pinv * gradW * A_in_pinv) r i) := by
      intro j r i
      let gP : Fin d_h → Fin d_h → ℝ := G_δ_pinv
      let gW : Fin d_h → Fin d_in → ℝ := gradW
      let aP : Fin d_in → Fin d_in → ℝ := A_in_pinv
      have h1 : ∀ j' r' m',
          (kronMat (outerAllocPseudoinv a) G_δ_pinv * gradW_lift) (j', r') m' =
            (a j' / cancellationTension a) * ((G_δ_pinv * gradW) r' m') := by
        intro j' r' m'
        change (∑ p : Fin k × Fin d_h,
            ((sqNorm a ^ 2)⁻¹ * (a j' * a p.1) * gP r' p.2) * (a p.1 * gW p.2 m')) =
          (a j' / sqNorm a) * ∑ q : Fin d_h, gP r' q * gW q m'
        rw [Fintype.sum_prod_type]
        calc ∑ l : Fin k, ∑ q : Fin d_h,
                ((sqNorm a ^ 2)⁻¹ * (a j' * a l) * gP r' q) * (a l * gW q m')
            = (∑ l : Fin k, ((sqNorm a ^ 2)⁻¹ * a j' * (a l) ^ 2)) *
                ∑ q : Fin d_h, gP r' q * gW q m' := by
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun l _ => ?_
              rw [Finset.mul_sum]
              exact Finset.sum_congr rfl fun q _ => by ring
          _ = ((sqNorm a ^ 2)⁻¹ * a j' * ∑ l : Fin k, (a l) ^ 2) *
                ∑ q : Fin d_h, gP r' q * gW q m' := by
              rw [← Finset.mul_sum]
          _ = (a j' / sqNorm a) * ∑ q : Fin d_h, gP r' q * gW q m' := by
              change ((sqNorm a ^ 2)⁻¹ * a j' * sqNorm a) * _ = _
              congr 1; field_simp [hs_ne]
      let m1 : Fin k × Fin d_h → Fin d_in → ℝ :=
        kronMat (outerAllocPseudoinv a) G_δ_pinv * gradW_lift
      let m2 : Fin d_h → Fin d_in → ℝ := G_δ_pinv * gradW
      change (∑ m' : Fin d_in, m1 (j, r) m' * aP m' i) =
        (a j / cancellationTension a) * ∑ m' : Fin d_in, m2 r m' * aP m' i
      calc ∑ m' : Fin d_in, m1 (j, r) m' * aP m' i
          = ∑ m' : Fin d_in,
              (a j / cancellationTension a) * m2 r m' * aP m' i :=
            Finset.sum_congr rfl fun m' _ => by
              have hm' : m1 (j, r) m' = (a j / cancellationTension a) * m2 r m' := h1 j r m'
              rw [hm']
        _ = (a j / cancellationTension a) *
              ∑ m' : Fin d_in, m2 r m' * aP m' i := by
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun m' _ => by ring
    have hAV_prod : ∀ o j r,
        ((G_out_pinv * gradV_lift * kronMat (onesMatPseudoinv k) A_h_pinv) o (j, r)) =
          (1 / (k : ℝ)) * ((G_out_pinv * gradV * A_h_pinv) o r) := by
      intro o j r
      let N1 := G_out_pinv * gradV_lift
      let N2 := G_out_pinv * gradV
      have h1 : ∀ l q, N1 o (l, q) = N2 o q := fun _ _ => rfl
      change (∑ p : Fin k × Fin d_h, N1 o p * ((((k : ℝ) ^ 2)⁻¹ * 1) * A_h_pinv p.2 r)) =
        (1 / (k : ℝ)) * ∑ q : Fin d_h, N2 o q * A_h_pinv q r
      rw [Fintype.sum_prod_type]
      calc ∑ l : Fin k, ∑ q : Fin d_h,
              N1 o (l, q) * ((((k : ℝ) ^ 2)⁻¹ * 1) * A_h_pinv q r)
          = ∑ _l : Fin k, (((k : ℝ) ^ 2)⁻¹ * ∑ q : Fin d_h, N2 o q * A_h_pinv q r) := by
            refine Finset.sum_congr rfl fun l _ => ?_
            rw [Finset.mul_sum]
            exact Finset.sum_congr rfl fun q _ => by rw [h1 l q]; ring
        _ = (1 / (k : ℝ)) * ∑ q : Fin d_h, N2 o q * A_h_pinv q r := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            field_simp [hk_ne]
    refine ⟨?_, ?_, ?_⟩
    · intro j r i
      change (W r i - η * ((kronMat (outerAllocPseudoinv a) G_δ_pinv * gradW_lift * A_in_pinv) (j, r) i)) -
          W r i = _
      rw [hGW_prod j r i]; ring
    · intro o j r
      change (a j * V o r - η * ((G_out_pinv * gradV_lift * kronMat (onesMatPseudoinv k) A_h_pinv) o (j, r))) -
          a j * V o r = _
      rw [hAV_prod o j r]; ring
    · intro haK
      subst haK
      have hratio : ∀ j : Fin k, kroneckerAlloc k j / cancellationTension (kroneckerAlloc k) = 1 := by
        intro j; rw [hτK]; unfold kroneckerAlloc; exact div_self (div_ne_zero one_ne_zero hk_ne)
      have hW_eq : W'_lift = kfacLiftW k W'_base := by
        ext ⟨j, r⟩ i
        change W r i - η * ((kronMat (outerAllocPseudoinv (kroneckerAlloc k)) G_δ_pinv * gradW_lift * A_in_pinv) (j, r) i) =
          W r i - η * ((G_δ_pinv * gradW * A_in_pinv) r i)
        rw [hGW_prod j r i, hratio j, one_mul]
      have hV_eq : V'_lift = kfacLiftV (kroneckerAlloc k) V'_base := by
        ext o ⟨j, r⟩
        change kroneckerAlloc k j * V o r -
            η * ((G_out_pinv * gradV_lift * kronMat (onesMatPseudoinv k) A_h_pinv) o (j, r)) =
          kroneckerAlloc k j * (V o r - η * ((G_out_pinv * gradV * A_h_pinv) o r))
        rw [hAV_prod o j r]; unfold kroneckerAlloc; ring
      refine ⟨?_, hV_eq, ?_⟩
      · intro j l r i
        rw [hW_eq]; exact ⟨rfl, rfl⟩
      · intro x
        rw [hW_eq, hV_eq]
        exact twoLayerEval_lift_eq hK_alloc σ V'_base W'_base x
  · -- (b2) Stage-covariant damped K-FAC exact step invariance
    intro σ V W gradV gradW G_δ A_h G_δ_inv A_h_inv A_in_inv G_out_inv
      G_W_lift_inv A_V_lift_inv γ_G γ_A _ _ η aK hGδ_inv hAh_inv hGW_inv hAV_inv
      gradW_lift gradV_lift W'_lift V'_lift W'_base V'_base
    have hGW_solve : G_W_lift_inv * gradW_lift = kfacLiftW k (G_δ_inv * gradW) := by
      have hfwd : (kronMat (outerAllocMat aK) G_δ +
            (cancellationTension aK * γ_G) • (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)) *
          kfacLiftW k (G_δ_inv * gradW) = gradW_lift := by
        ext ⟨j, r⟩ i
        let U_G := G_δ_inv * gradW
        change (∑ p : Fin k × Fin d_h,
            (aK j * aK p.1 * G_δ r p.2 +
              cancellationTension aK * γ_G *
                (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (j, r) p) *
              U_G p.2 i) = aK j * gradW r i
        rw [Fintype.sum_prod_type]
        have h1 : ∑ l : Fin k, ∑ q : Fin d_h,
            (aK j * aK l * G_δ r q +
              cancellationTension aK * γ_G *
                (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (j, r) (l, q)) *
              U_G q i =
            (∑ l : Fin k, aK j * aK l) * (∑ q : Fin d_h, G_δ r q * U_G q i) +
              cancellationTension aK * γ_G * U_G r i := by
          have hsplit : ∀ l : Fin k, ∀ q : Fin d_h,
              (aK j * aK l * G_δ r q +
                cancellationTension aK * γ_G *
                  (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (j, r) (l, q)) *
                U_G q i =
              (aK j * aK l) * (G_δ r q * U_G q i) +
                (if j = l ∧ r = q then cancellationTension aK * γ_G * U_G r i else 0) := by
            intro l q
            by_cases hl : j = l <;> by_cases hq : r = q
            · subst hl; subst hq; simp; ring
            · simp [Prod.ext_iff, hl, hq]; ring
            · simp [Prod.ext_iff, hl, hq]; ring
            · simp [Prod.ext_iff, hl, hq]; ring
          simp_rw [hsplit, Finset.sum_add_distrib]
          congr 1
          · rw [Finset.sum_mul]
            exact Finset.sum_congr rfl fun l _ => (Finset.mul_sum _ _ _).symm
          · rw [Finset.sum_eq_single j]
            · rw [Finset.sum_eq_single r]
              · simp
              · intro q _ hqr; simp [Ne.symm hqr]
              · intro hr; exact absurd (Finset.mem_univ r) hr
            · intro l _ hlj
              exact Finset.sum_eq_zero fun q _ => by simp [Ne.symm hlj]
            · intro hj; exact absurd (Finset.mem_univ j) hj
        rw [h1]
        have hsum_aK : ∑ l : Fin k, aK j * aK l = aK j := by
          rw [← Finset.mul_sum]; change aK j * ∑ l, kroneckerAlloc k l = _
          have ha1 : ∑ l : Fin k, kroneckerAlloc k l = 1 := hK_alloc
          rw [ha1, mul_one]
        have hτ_aK : cancellationTension aK = aK j := by
          change cancellationTension (kroneckerAlloc k) = kroneckerAlloc k j
          rw [hτK]; rfl
        rw [hsum_aK, hτ_aK]
        have hbase_row : (∑ q : Fin d_h, G_δ r q * (G_δ_inv * gradW) q i) +
            γ_G * (G_δ_inv * gradW) r i = gradW r i := by
          have hmul : ((G_δ + γ_G • (1 : Matrix (Fin d_h) (Fin d_h) ℝ)) * (G_δ_inv * gradW)) r i =
              gradW r i := by
            rw [← Matrix.mul_assoc, hGδ_inv, Matrix.one_mul]
          rw [Matrix.add_mul, Matrix.smul_mul, Matrix.one_mul] at hmul
          simpa [Matrix.add_apply, Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul] using hmul
        calc aK j * ∑ q : Fin d_h, G_δ r q * (G_δ_inv * gradW) q i +
              aK j * γ_G * (G_δ_inv * gradW) r i
            = aK j * ((∑ q : Fin d_h, G_δ r q * (G_δ_inv * gradW) q i) +
                γ_G * (G_δ_inv * gradW) r i) := by ring
          _ = aK j * gradW r i := by rw [hbase_row]
      calc G_W_lift_inv * gradW_lift
          = G_W_lift_inv * ((kronMat (outerAllocMat aK) G_δ +
              (cancellationTension aK * γ_G) • 1) * kfacLiftW k (G_δ_inv * gradW)) := by
            rw [hfwd]
        _ = (G_W_lift_inv * (kronMat (outerAllocMat aK) G_δ +
              (cancellationTension aK * γ_G) • 1)) * kfacLiftW k (G_δ_inv * gradW) := by
            rw [Matrix.mul_assoc]
        _ = kfacLiftW k (G_δ_inv * gradW) := by rw [hGW_inv, Matrix.one_mul]
    have hAV_solve : gradV_lift * A_V_lift_inv = kfacLiftV aK (gradV * A_h_inv) := by
      have hfwd : kfacLiftV aK (gradV * A_h_inv) *
          (kronMat (onesMat k) A_h +
            ((k : ℝ) * γ_A) • (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ)) =
          gradV_lift := by
        ext o ⟨j, r⟩
        let U_A := gradV * A_h_inv
        change (∑ p : Fin k × Fin d_h,
            (aK p.1 * U_A o p.2) *
              (1 * A_h p.2 r + (k : ℝ) * γ_A *
                (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) p (j, r))) = gradV o r
        rw [Fintype.sum_prod_type]
        have h1 : ∑ l : Fin k, ∑ q : Fin d_h,
            (aK l * U_A o q) *
              (1 * A_h q r + (k : ℝ) * γ_A *
                (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (l, q) (j, r)) =
            (∑ l : Fin k, aK l) * (∑ q : Fin d_h, U_A o q * A_h q r) +
              aK j * (k : ℝ) * γ_A * U_A o r := by
          have hsplit : ∀ l : Fin k, ∀ q : Fin d_h,
              (aK l * U_A o q) *
                (1 * A_h q r + (k : ℝ) * γ_A *
                  (1 : Matrix (Fin k × Fin d_h) (Fin k × Fin d_h) ℝ) (l, q) (j, r)) =
              aK l * (U_A o q * A_h q r) +
                (if l = j ∧ q = r then aK j * (k : ℝ) * γ_A * U_A o r else 0) := by
            intro l q
            by_cases hl : l = j <;> by_cases hq : q = r
            · subst hl; subst hq; simp; ring
            · simp [Prod.ext_iff, hl, hq]; ring
            · simp [Prod.ext_iff, hl, hq]; ring
            · simp [Prod.ext_iff, hl, hq]; ring
          simp_rw [hsplit, Finset.sum_add_distrib]
          congr 1
          · rw [Finset.sum_mul]
            exact Finset.sum_congr rfl fun l _ => (Finset.mul_sum _ _ _).symm
          · rw [Finset.sum_eq_single j]
            · rw [Finset.sum_eq_single r]
              · simp
              · intro q _ hqr; simp [hqr]
              · intro hr; exact absurd (Finset.mem_univ r) hr
            · intro l _ hlj
              exact Finset.sum_eq_zero fun q _ => by simp [hlj]
            · intro hj; exact absurd (Finset.mem_univ j) hj
        rw [h1]
        have ha1 : ∑ l : Fin k, aK l = 1 := hK_alloc
        have haK_k : aK j * (k : ℝ) = 1 := by
          change ((1 : ℝ) / (k : ℝ)) * (k : ℝ) = 1; exact div_mul_cancel₀ 1 hk_ne
        rw [ha1, one_mul, haK_k, one_mul]
        have hbase_col : (∑ q : Fin d_h, (gradV * A_h_inv) o q * A_h q r) +
            γ_A * (gradV * A_h_inv) o r = gradV o r := by
          have hmul : ((gradV * A_h_inv) * (A_h + γ_A • (1 : Matrix (Fin d_h) (Fin d_h) ℝ))) o r =
              gradV o r := by
            rw [Matrix.mul_assoc, hAh_inv, Matrix.mul_one]
          rw [Matrix.mul_add, Matrix.mul_smul, Matrix.mul_one] at hmul
          simpa [Matrix.add_apply, Matrix.mul_apply, Matrix.smul_apply, smul_eq_mul] using hmul
        exact hbase_col
      calc gradV_lift * A_V_lift_inv
          = (kfacLiftV aK (gradV * A_h_inv) *
              (kronMat (onesMat k) A_h + ((k : ℝ) * γ_A) • 1)) * A_V_lift_inv := by
            rw [hfwd]
        _ = kfacLiftV aK (gradV * A_h_inv) *
              ((kronMat (onesMat k) A_h + ((k : ℝ) * γ_A) • 1) * A_V_lift_inv) := by
            rw [Matrix.mul_assoc]
        _ = kfacLiftV aK (gradV * A_h_inv) := by rw [hAV_inv, Matrix.mul_one]
    have hW_eq : W'_lift = kfacLiftW k W'_base := by
      ext ⟨j, r⟩ i
      dsimp only [W'_lift, W'_base, kfacStepW]
      rw [hGW_solve]
      simp [kfacLiftW, Matrix.mul_apply]
    have hV_eq : V'_lift = kfacLiftV aK V'_base := by
      ext o ⟨j, r⟩
      dsimp only [V'_lift, V'_base, kfacStepV]
      have hassoc1 : G_out_inv * gradV_lift * A_V_lift_inv =
          G_out_inv * (gradV_lift * A_V_lift_inv) := Matrix.mul_assoc _ _ _
      have hassoc2 : G_out_inv * gradV * A_h_inv =
          G_out_inv * (gradV * A_h_inv) := Matrix.mul_assoc _ _ _
      rw [hassoc1, hAV_solve, hassoc2]
      let U_A := gradV * A_h_inv
      change aK j * V o r - η * (∑ o' : Fin d_out, G_out_inv o o' * (aK j * U_A o' r)) =
        aK j * (V o r - η * (∑ o' : Fin d_out, G_out_inv o o' * U_A o' r))
      have hpull : ∑ o' : Fin d_out, G_out_inv o o' * (aK j * U_A o' r) =
          aK j * ∑ o' : Fin d_out, G_out_inv o o' * U_A o' r := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun o' _ => by ring
      rw [hpull]; ring
    refine ⟨?_, hV_eq, ?_⟩
    · intro j l r i; rw [hW_eq]; exact ⟨rfl, rfl⟩
    · intro x; rw [hW_eq, hV_eq]; exact twoLayerEval_lift_eq hK_alloc σ V'_base W'_base x

end
end
end Paper.Ch1
