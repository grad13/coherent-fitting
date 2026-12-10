module

public import Paper.Math.Kronecker.BackpropDefs
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 7b: Stage-Lifted Gradient Norms and Multi-Step SGD Rate Trajectory -/

lemma mixedKroneckerEmbed_grad {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (hcL : c (Fin.last (L + 1)) = 1)
    (a : (t : Fin (L + 2)) → Fin (c t) → ℝ)
    (ha : ∀ t, ∑ q : Fin (c t), a t q = 1)
    (σ σ' : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ)
    (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) (i : Fin (L + 1)) :
    (∀ (r : Fin (c i.succ * n i.succ)) (col : Fin (c i.castSucc * n i.castSucc)),
      (backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
        (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
        (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).W r col =
      a i.succ ⟨r.val % c i.succ, Nat.mod_lt r.val (hc i.succ)⟩ *
        (backpropGrad σ σ' θ x δ_out i).W
          ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
          ⟨col.val / c i.castSucc, Nat.div_lt_of_lt_mul col.isLt⟩) ∧
    (∀ (r : Fin (c i.succ * n i.succ)),
      (backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
        (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
        (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).b r =
      a i.succ ⟨r.val % c i.succ, Nat.mod_lt r.val (hc i.succ)⟩ *
        (backpropGrad σ σ' θ x δ_out i).b
          ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩) := by
  constructor
  · intro r col
    simp only [backpropGrad]
    rw [mixedKroneckerEmbed_sensitivities c hc hc0 hcL a ha σ σ' θ x δ_out i r,
      mixedKroneckerEmbed_activations c hc hc0 a ha σ θ x i.castSucc col]
    ring
  · intro r
    simp only [backpropGrad]
    exact mixedKroneckerEmbed_sensitivities c hc hc0 hcL a ha σ σ' θ x δ_out i r

lemma mixedKroneckerEmbed_grad_norms {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (hcL : c (Fin.last (L + 1)) = 1)
    (a : (t : Fin (L + 2)) → Fin (c t) → ℝ)
    (ha : ∀ t, ∑ q : Fin (c t), a t q = 1)
    (σ σ' : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ)
    (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) (i : Fin (L + 1)) :
    frobSq (backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
      (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
      (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).W =
      (c i.castSucc : ℝ) * sqNorm (a i.succ) * frobSq (backpropGrad σ σ' θ x δ_out i).W ∧
    sqNorm (backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
      (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
      (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).b =
      sqNorm (a i.succ) * sqNorm (backpropGrad σ σ' θ x δ_out i).b := by
  obtain ⟨hW, hb⟩ := mixedKroneckerEmbed_grad c hc hc0 hcL a ha σ σ' θ x δ_out i
  constructor
  · unfold frobSq frobNormSq sqNorm
    rw [← (kronEquiv (c i.succ) (n i.succ) (hc i.succ)).sum_comp, Fintype.sum_prod_type]
    simp_rw [← (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc)).sum_comp,
      Fintype.sum_prod_type]
    have hterm : ∀ (u : Fin (n i.succ)) (qr : Fin (c i.succ))
        (v : Fin (n i.castSucc)) (qc : Fin (c i.castSucc)),
        ((backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
          (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
          (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).W
          (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (u, qr))
          (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (v, qc))) ^ 2 =
        (a i.succ qr) ^ 2 * ((backpropGrad σ σ' θ x δ_out i).W u v) ^ 2 := by
      intro u qr v qc
      rw [hW]
      have hdr : (c i.succ * u.val + qr.val) / c i.succ = u.val := by
        rw [Nat.mul_add_div (hc i.succ), Nat.div_eq_of_lt qr.isLt, add_zero]
      have hmr : (c i.succ * u.val + qr.val) % c i.succ = qr.val := by
        rw [Nat.mul_add_mod, Nat.mod_eq_of_lt qr.isLt]
      have hdc : (c i.castSucc * v.val + qc.val) / c i.castSucc = v.val := by
        rw [Nat.mul_add_div (hc i.castSucc), Nat.div_eq_of_lt qc.isLt, add_zero]
      have hu : (⟨(c i.succ * u.val + qr.val) / c i.succ,
          Nat.div_lt_of_lt_mul (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (u, qr)).isLt⟩ :
          Fin (n i.succ)) = u := Fin.ext hdr
      have hqr : (⟨(c i.succ * u.val + qr.val) % c i.succ,
          Nat.mod_lt (c i.succ * u.val + qr.val) (hc i.succ)⟩ : Fin (c i.succ)) = qr := Fin.ext hmr
      have hv : (⟨(c i.castSucc * v.val + qc.val) / c i.castSucc,
          Nat.div_lt_of_lt_mul (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (v, qc)).isLt⟩ :
          Fin (n i.castSucc)) = v := Fin.ext hdc
      simp only [kronEquiv, Equiv.coe_fn_mk]
      rw [hu, hqr, hv, mul_pow]
    simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    calc ∑ u : Fin (n i.succ), ∑ qr : Fin (c i.succ),
            ∑ v : Fin (n i.castSucc), (c i.castSucc : ℝ) *
              ((a i.succ qr) ^ 2 * ((backpropGrad σ σ' θ x δ_out i).W u v) ^ 2)
        = ∑ u : Fin (n i.succ), ∑ qr : Fin (c i.succ),
            (c i.castSucc : ℝ) * (a i.succ qr) ^ 2 *
              ∑ v : Fin (n i.castSucc), ((backpropGrad σ σ' θ x δ_out i).W u v) ^ 2 := by
          refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun qr _ => ?_
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun v _ => by ring
      _ = ∑ u : Fin (n i.succ),
            ((c i.castSucc : ℝ) * (∑ qr : Fin (c i.succ), (a i.succ qr) ^ 2)) *
              ∑ v : Fin (n i.castSucc), ((backpropGrad σ σ' θ x δ_out i).W u v) ^ 2 := by
          refine Finset.sum_congr rfl fun u _ => ?_
          rw [← Finset.sum_mul, ← Finset.mul_sum]
      _ = (c i.castSucc : ℝ) * (∑ qr : Fin (c i.succ), (a i.succ qr) ^ 2) *
            ∑ u : Fin (n i.succ), ∑ v : Fin (n i.castSucc),
              ((backpropGrad σ σ' θ x δ_out i).W u v) ^ 2 := by
          rw [← Finset.mul_sum]
  · unfold sqNorm
    rw [← (kronEquiv (c i.succ) (n i.succ) (hc i.succ)).sum_comp, Fintype.sum_prod_type]
    have hterm : ∀ (u : Fin (n i.succ)) (qr : Fin (c i.succ)),
        ((backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
          (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
          (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).b
          (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (u, qr))) ^ 2 =
        (a i.succ qr) ^ 2 * ((backpropGrad σ σ' θ x δ_out i).b u) ^ 2 := by
      intro u qr
      rw [hb]
      have hdr : (c i.succ * u.val + qr.val) / c i.succ = u.val := by
        rw [Nat.mul_add_div (hc i.succ), Nat.div_eq_of_lt qr.isLt, add_zero]
      have hmr : (c i.succ * u.val + qr.val) % c i.succ = qr.val := by
        rw [Nat.mul_add_mod, Nat.mod_eq_of_lt qr.isLt]
      have hu : (⟨(c i.succ * u.val + qr.val) / c i.succ,
          Nat.div_lt_of_lt_mul (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (u, qr)).isLt⟩ :
          Fin (n i.succ)) = u := Fin.ext hdr
      have hqr : (⟨(c i.succ * u.val + qr.val) % c i.succ,
          Nat.mod_lt (c i.succ * u.val + qr.val) (hc i.succ)⟩ : Fin (c i.succ)) = qr := Fin.ext hmr
      simp only [kronEquiv, Equiv.coe_fn_mk]
      rw [hu, hqr, mul_pow]
    calc ∑ u : Fin (n i.succ), ∑ qr : Fin (c i.succ),
            ((backpropGrad σ σ' (mixedKroneckerEmbed c hc a θ)
              (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
              (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).b
              (kronEquiv (c i.succ) (n i.succ) (hc i.succ) (u, qr))) ^ 2
        = ∑ u : Fin (n i.succ), ∑ qr : Fin (c i.succ),
            (a i.succ qr) ^ 2 * ((backpropGrad σ σ' θ x δ_out i).b u) ^ 2 := by
          simp_rw [hterm]
      _ = (∑ qr : Fin (c i.succ), (a i.succ qr) ^ 2) *
            ∑ u : Fin (n i.succ), ((backpropGrad σ σ' θ x δ_out i).b u) ^ 2 := by
          simp_rw [← Finset.sum_mul, ← Finset.mul_sum]

lemma stageAlloc_sum {L : ℕ} (ℓ : Fin L) {k : ℕ} (_hk : 0 < k)
    {a : Fin k → ℝ} (ha : IsCCAlloc a) (t : Fin (L + 2)) :
    ∑ q : Fin (stageMult ℓ k t), stageAlloc ℓ a t q = 1 := by
  by_cases ht : t = ℓ.castSucc.succ
  · subst ht
    let e : Fin (stageMult ℓ k ℓ.castSucc.succ) ≃ Fin k :=
      { toFun := fun q => ⟨q.val, by have hq := q.isLt; simp [stageMult] at hq; exact hq⟩
        invFun := fun j => ⟨j.val, by simp [stageMult, j.isLt]⟩
        left_inv := fun _ => by ext; rfl
        right_inv := fun _ => by ext; rfl }
    rw [← e.symm.sum_comp]
    have hsum : ∑ j : Fin k, stageAlloc ℓ a ℓ.castSucc.succ (e.symm j) = ∑ j : Fin k, a j := by
      refine Finset.sum_congr rfl fun j _ => ?_
      simp [stageAlloc, e]
    rw [hsum]
    exact ha
  · have hcard : stageMult ℓ k t = 1 := by simp [stageMult, ht]
    let q0 : Fin (stageMult ℓ k t) := ⟨0, by rw [hcard]; exact Nat.zero_lt_one⟩
    rw [Finset.sum_eq_single q0]
    · simp [stageAlloc, ht]
    · intro q _ hq
      exfalso; apply hq; ext
      have hq1 : q.val < 1 := by simpa [hcard] using q.isLt
      change q.val = 0; omega
    · intro h; exact absurd (Finset.mem_univ q0) h

lemma stageAlloc_sqNorm_eq {L : ℕ} (ℓ : Fin L) {k : ℕ}
    (a : Fin k → ℝ) :
    sqNorm (stageAlloc ℓ a ℓ.castSucc.succ) = cancellationTension a := by
  unfold sqNorm cancellationTension
  let e : Fin (stageMult ℓ k ℓ.castSucc.succ) ≃ Fin k :=
    { toFun := fun q => ⟨q.val, by have hq := q.isLt; simp [stageMult] at hq; exact hq⟩
      invFun := fun j => ⟨j.val, by simp [stageMult, j.isLt]⟩
      left_inv := fun _ => by ext; rfl
      right_inv := fun _ => by ext; rfl }
  rw [← e.symm.sum_comp]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp [stageAlloc, e]

lemma stageAlloc_sqNorm_ne {L : ℕ} (ℓ : Fin L) {k : ℕ}
    (a : Fin k → ℝ) {t : Fin (L + 2)} (ht : t ≠ ℓ.castSucc.succ) :
    sqNorm (stageAlloc ℓ a t) = 1 := by
  unfold sqNorm
  have hcard : stageMult ℓ k t = 1 := by simp [stageMult, ht]
  let q0 : Fin (stageMult ℓ k t) := ⟨0, by rw [hcard]; exact Nat.zero_lt_one⟩
  rw [Finset.sum_eq_single q0]
  · simp [stageAlloc, ht]
  · intro q _ hq
    exfalso; apply hq; ext
    have hq1 : q.val < 1 := by simpa [hcard] using q.isLt
    change q.val = 0; omega
  · intro h; exact absurd (Finset.mem_univ q0) h

lemma kroneckerEmbed_eq_mixed {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (θ : Params n) :
    kroneckerEmbed c hc θ =
      mixedKroneckerEmbed c hc (fun t _ => (c t : ℝ)⁻¹) θ := rfl

lemma liftStage_kroneckerAlloc_eq {L : ℕ} {n : Fin (L + 2) → ℕ}
    (θ : Params n) (ℓ : Fin L) {k : ℕ} (hk : 0 < k) :
    liftStage θ ℓ hk (kroneckerAlloc k) =
      kroneckerEmbed (stageMult ℓ k)
        (fun t => by unfold stageMult; split_ifs; exact hk; exact Nat.zero_lt_one) θ := by
  funext i; apply Layer.ext
  · ext r col
    simp only [liftStage, mixedKroneckerEmbed, kroneckerEmbed, stageAlloc, kroneckerAlloc, one_div]
    by_cases h : i.castSucc = ℓ.castSucc.succ
    · simp [stageMult, h]
    · simp [stageMult, h]
  · rfl

lemma kroneckerEmbed_mlpSgdStep {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (hcL : c (Fin.last (L + 1)) = 1)
    (σ σ' : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ)
    (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) (η : ℝ) :
    mlpSgdStep σ σ' (kroneckerEmbed c hc θ)
      (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
      (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) η =
    kroneckerEmbed c hc
      (mlpRateSgdStep (kroneckerWeightRate c) (kroneckerBiasRate c) σ σ' θ x δ_out η) := by
  have ha : ∀ t, ∑ _q : Fin (c t), (c t : ℝ)⁻¹ = 1 := by
    intro t
    have hne : (c t : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc t).ne'
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_inv_cancel₀ hne]
  funext i; apply Layer.ext
  · ext r col
    have hW := (mixedKroneckerEmbed_grad c hc hc0 hcL (fun t _ => (c t : ℝ)⁻¹) ha
      σ σ' θ x δ_out i).1 r col
    rw [← kroneckerEmbed_eq_mixed] at hW
    have hci : (c i.castSucc : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.castSucc).ne'
    have hcs : (c i.succ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.succ).ne'
    change (c i.castSucc : ℝ)⁻¹ *
          (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
            ⟨col.val / c i.castSucc, Nat.div_lt_of_lt_mul col.isLt⟩ -
        η * (backpropGrad σ σ' (kroneckerEmbed c hc θ)
          (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
          (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i).W r col =
      (c i.castSucc : ℝ)⁻¹ *
        ((θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
            ⟨col.val / c i.castSucc, Nat.div_lt_of_lt_mul col.isLt⟩ -
          ((c i.castSucc : ℝ) / (c i.succ : ℝ) * η) *
            (backpropGrad σ σ' θ x δ_out i).W
              ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
              ⟨col.val / c i.castSucc, Nat.div_lt_of_lt_mul col.isLt⟩)
    rw [hW]
    field_simp [hci, hcs]
  · ext r
    have hb := (mixedKroneckerEmbed_grad c hc hc0 hcL (fun t _ => (c t : ℝ)⁻¹) ha
      σ σ' θ x δ_out i).2 r
    rw [← kroneckerEmbed_eq_mixed] at hb
    have hcs : (c i.succ : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (hc i.succ).ne'
    simp only [mlpSgdStep, mlpRateSgdStep, kroneckerEmbed, kroneckerBiasRate,
      Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    rw [hb]
    field_simp [hcs]

lemma kroneckerEmbed_mlpSgdTraj {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (hcL : c (Fin.last (L + 1)) = 1)
    (σ σ' : ℝ → ℝ) (x_seq : ℕ → Fin (n 0) → ℝ)
    (δ_seq : ℕ → Fin (n (Fin.last (L + 1))) → ℝ) (η_seq : ℕ → ℝ)
    (θ₀ : Params n) (t : ℕ) :
    mlpSgdTraj σ σ'
      (fun s j => x_seq s ⟨j.val, by simpa [hc0] using j.isLt⟩)
      (fun s o => δ_seq s ⟨o.val, by simpa [hcL] using o.isLt⟩)
      η_seq (kroneckerEmbed c hc θ₀) t =
    kroneckerEmbed c hc
      (mlpRateSgdTraj (kroneckerWeightRate c) (kroneckerBiasRate c)
        σ σ' x_seq δ_seq η_seq θ₀ t) := by
  induction t with
  | zero => rfl
  | succ t ih =>
    simp only [mlpSgdTraj, mlpRateSgdTraj, ih]
    exact kroneckerEmbed_mlpSgdStep c hc hc0 hcL σ σ' _ (x_seq t) (δ_seq t) (η_seq t)

end
end
end Paper.Ch1
