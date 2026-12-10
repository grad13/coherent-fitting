module

public import Paper.Math.Kronecker.BackpropStageLift
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 7c: Theorem 1.4 Arbitrary-Depth Backpropagation and SGD Rates -/

/-- **Theorem 1.4 Upgrade (`theorem_1_4_arbitrary_depth_backprop_and_sgd_rates`)**:
Genuine reverse-mode backpropagation and induced finite-step SGD effective-rate scaling across an
arbitrary-depth network `θ : ArbitraryDepthNet n` (`Params n`) lifted at any internal stage
`ℓ : Fin L` by `k` copies with mixing vector `a ∈ 𝒜_k` (`IsCCAlloc a`, `∑ j, a j = 1`,
`τ_k(a) = cancellationTension a = ∑ j, (a j)²`):
1. **Exact forward evaluation preservation** for any forward activation `σ` and input `x` (while backward sensitivities use an explicit derivative map `σ'`, which coincides with the true derivative everywhere for `Real.tanh` and off kinks `z ≠ 0` for `relu`).
2. **Prefix layers `m < ℓ` (`m.val < ℓ.val`)**: identical forward activations, identical backward
   sensitivities, and identical parameter gradients `(∇_{W̃_m} L, ∇_{b̃_m} L) = (∇_{W_m} L, ∇_{b_m} L)`
   with `‖∇_{W̃_m} L‖_F² = ‖∇_{W_m} L‖_F²` and `‖∇_{b̃_m} L‖₂² = ‖∇_{b_m} L‖₂²`.
3. **Stage `ℓ` incoming block (`m = ℓ.castSucc`)**: scaled gradients
   `∇_{W̃_ℓ^{(j)}} L = a_j ∇_{W_ℓ} L` and `∇_{b̃_ℓ^{(j)}} L = a_j ∇_{b_ℓ} L`, yielding squared
   gradient norms `τ_k(a) ‖∇_{W_ℓ} L‖_F²` and `τ_k(a) ‖∇_{b_ℓ} L‖₂²` (equal to `(1/k) ‖·‖²` at
   uniform `a = a^K`).
4. **Stage `ℓ + 1` outgoing block (`m = ℓ.succ`)**: replicated column gradients
   `∇_{W̃_{ℓ+1}^{(:, j)}} L = ∇_{W_{ℓ+1}} L` and identical bias gradient `∇_{b̃_{ℓ+1}} L = ∇_{b_{ℓ+1}} L`,
   yielding `‖∇_{W̃_{ℓ+1}} L‖_F² = k ‖∇_{W_{ℓ+1}} L‖_F²` and `‖∇_{b̃_{ℓ+1}} L‖₂² = ‖∇_{b_{ℓ+1}} L‖₂²`.
5. **Suffix layers `m > ℓ + 1` (`ℓ.val + 1 < m.val`)**: identical forward activations, identical
   backward sensitivities, and identical parameter gradients.
6. **Induced effective SGD step-size multipliers & multi-step uniform Kronecker invariance**:
   `η_eff(W_ℓ) = τ_k(a) η` (`= (1/k) η` at `a = a^K`), `η_eff(W_{ℓ+1, cols}) = k η`,
   `η_eff(Θ_m) = η` for all `m ∉ {ℓ, ℓ+1}`, and exact all-step (`∀ t : ℕ`) preservation of the
   uniform Kronecker fiber (`a_j = 1/k ⇒` replicated rows stay identically equal at every step). -/
theorem theorem_1_4_arbitrary_depth_backprop_and_sgd_rates
    {L : ℕ} {n : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : ArbitraryDepthNet n) (ℓ : Fin L)
    {k : ℕ} (hk : 0 < k) {a : Fin k → ℝ} (ha : IsCCAlloc a)
    (x : Fin (n 0) → ℝ) (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) (η : ℝ) :
    let θ_lift := liftStage θ ℓ hk a
    let x_lift := stageInputLift ℓ k x
    let δ_lift := stageOutputLift ℓ k δ_out
    let g_base := backpropGrad σ σ' θ x δ_out
    let g_lift := backpropGrad σ σ' θ_lift x_lift δ_lift
    let θ'_lift := mlpSgdStep σ σ' θ_lift x_lift δ_lift η
    have hL_ne : Fin.last (L + 1) ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp [Fin.last] at hv; omega
    have hℓ_in_ne : ℓ.castSucc.castSucc ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv
    have hℓ_out_ne : ℓ.succ.succ ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv
    -- 1. Forward output preservation
    (∀ o : Fin (n (Fin.last (L + 1))),
      eval σ θ_lift x_lift (unliftedIdx hL_ne o) = eval σ θ x o) ∧
    -- 2. Every layer m < ℓ: identical forward activations, sensitivities, and parameter gradients
    (∀ (m : Fin (L + 1)) (hm : m.val < ℓ.val),
      have hm_in : m.castSucc ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      have hm_out : m.succ ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      (∀ v, activations σ θ_lift x_lift m.castSucc (unliftedIdx hm_in v) =
          activations σ θ x m.castSucc v) ∧
      (∀ u, activations σ θ_lift x_lift m.succ (unliftedIdx hm_out u) =
          activations σ θ x m.succ u) ∧
      (∀ u, backpropSensitivities σ σ' θ_lift x_lift δ_lift m (unliftedIdx hm_out u) =
          backpropSensitivities σ σ' θ x δ_out m u) ∧
      (∀ u v, (g_lift m).W (unliftedIdx hm_out u) (unliftedIdx hm_in v) = (g_base m).W u v) ∧
      (∀ u, (g_lift m).b (unliftedIdx hm_out u) = (g_base m).b u) ∧
      frobSq (g_lift m).W = frobSq (g_base m).W ∧
      sqNorm (g_lift m).b = sqNorm (g_base m).b) ∧
    -- 3. Stage ℓ incoming weights and biases: a_j-scaled gradients and τ_k(a) norm scaling
    ((∀ (u : Fin (n ℓ.castSucc.succ)) (j : Fin k) (v : Fin (n ℓ.castSucc.castSucc)),
        (g_lift ℓ.castSucc).W (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v) =
          a j * (g_base ℓ.castSucc).W u v) ∧
     (∀ (u : Fin (n ℓ.castSucc.succ)) (j : Fin k),
        (g_lift ℓ.castSucc).b (liftedCopyIdx ℓ u j) = a j * (g_base ℓ.castSucc).b u) ∧
     frobSq (g_lift ℓ.castSucc).W = cancellationTension a * frobSq (g_base ℓ.castSucc).W ∧
     sqNorm (g_lift ℓ.castSucc).b = cancellationTension a * sqNorm (g_base ℓ.castSucc).b) ∧
    -- 4. Stage ℓ + 1 outgoing weights and biases: replicated column gradients and k norm scaling
    ((∀ (u : Fin (n ℓ.succ.succ)) (v : Fin (n ℓ.castSucc.succ)) (j : Fin k),
        (g_lift ℓ.succ).W (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j) =
          (g_base ℓ.succ).W u v) ∧
     (∀ (u : Fin (n ℓ.succ.succ)),
        (g_lift ℓ.succ).b (unliftedIdx hℓ_out_ne u) = (g_base ℓ.succ).b u) ∧
     frobSq (g_lift ℓ.succ).W = (k : ℝ) * frobSq (g_base ℓ.succ).W ∧
     sqNorm (g_lift ℓ.succ).b = sqNorm (g_base ℓ.succ).b) ∧
    -- 5. Every layer m > ℓ + 1: identical forward activations, sensitivities, and parameter gradients
    (∀ (m : Fin (L + 1)) (hm : ℓ.val + 1 < m.val),
      have hm_in : m.castSucc ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      have hm_out : m.succ ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      (∀ v, activations σ θ_lift x_lift m.castSucc (unliftedIdx hm_in v) =
          activations σ θ x m.castSucc v) ∧
      (∀ u, activations σ θ_lift x_lift m.succ (unliftedIdx hm_out u) =
          activations σ θ x m.succ u) ∧
      (∀ u, backpropSensitivities σ σ' θ_lift x_lift δ_lift m (unliftedIdx hm_out u) =
          backpropSensitivities σ σ' θ x δ_out m u) ∧
      (∀ u v, (g_lift m).W (unliftedIdx hm_out u) (unliftedIdx hm_in v) = (g_base m).W u v) ∧
      (∀ u, (g_lift m).b (unliftedIdx hm_out u) = (g_base m).b u) ∧
      frobSq (g_lift m).W = frobSq (g_base m).W ∧
      sqNorm (g_lift m).b = sqNorm (g_base m).b) ∧
    -- 6. Induced effective SGD step-size multipliers & all-step uniform Kronecker fiber invariance
    ((∀ (u : Fin (n ℓ.castSucc.succ)) (v : Fin (n ℓ.castSucc.castSucc)),
        ∑ j : Fin k, a j * (θ'_lift ℓ.castSucc).W (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v) =
          (θ ℓ.castSucc).W u v - (cancellationTension a * η) * (g_base ℓ.castSucc).W u v) ∧
     (∀ (u : Fin (n ℓ.succ.succ)) (v : Fin (n ℓ.castSucc.succ)),
        ∑ j : Fin k, (θ'_lift ℓ.succ).W (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j) =
          (θ ℓ.succ).W u v - ((k : ℝ) * η) * (g_base ℓ.succ).W u v) ∧
     (∀ (m : Fin (L + 1)) (hm : m.val < ℓ.val ∨ ℓ.val + 1 < m.val),
        have hm_in : m.castSucc ≠ ℓ.castSucc.succ := by
          intro h; have hv := congrArg Fin.val h; simp at hv; omega
        have hm_out : m.succ ≠ ℓ.castSucc.succ := by
          intro h; have hv := congrArg Fin.val h; simp at hv; omega
        (∀ u v, (θ'_lift m).W (unliftedIdx hm_out u) (unliftedIdx hm_in v) =
            (θ m).W u v - η * (g_base m).W u v) ∧
        (∀ u, (θ'_lift m).b (unliftedIdx hm_out u) = (θ m).b u - η * (g_base m).b u)) ∧
     (∀ (x_seq : ℕ → Fin (n 0) → ℝ) (δ_seq : ℕ → Fin (n (Fin.last (L + 1))) → ℝ)
        (η_seq : ℕ → ℝ) (t : ℕ),
        let traj := mlpSgdTraj σ σ' (fun s => stageInputLift ℓ k (x_seq s))
          (fun s => stageOutputLift ℓ k (δ_seq s)) η_seq
          (liftStage θ ℓ hk (kroneckerAlloc k)) t
        traj = liftStage (mlpRateSgdTraj (kroneckerWeightRate (stageMult ℓ k))
            (kroneckerBiasRate (stageMult ℓ k)) σ σ' x_seq δ_seq η_seq θ t)
          ℓ hk (kroneckerAlloc k) ∧
        ∀ (u : Fin (n ℓ.castSucc.succ)) (j₁ j₂ : Fin k) (v : Fin (n ℓ.castSucc.castSucc)),
          (traj ℓ.castSucc).W (liftedCopyIdx ℓ u j₁) (unliftedIdx hℓ_in_ne v) =
            (traj ℓ.castSucc).W (liftedCopyIdx ℓ u j₂) (unliftedIdx hℓ_in_ne v) ∧
          (traj ℓ.castSucc).b (liftedCopyIdx ℓ u j₁) =
            (traj ℓ.castSucc).b (liftedCopyIdx ℓ u j₂))) := by
  intro θ_lift x_lift δ_lift g_base g_lift θ'_lift hL_ne hℓ_in_ne hℓ_out_ne
  let c := stageMult ℓ k
  have hc : ∀ t, 0 < c t := fun t => by unfold c stageMult; split_ifs; exact hk; exact Nat.zero_lt_one
  have hc0 : c 0 = 1 := by
    have h0 : (0 : Fin (L + 2)) ≠ ℓ.castSucc.succ := (Fin.succ_ne_zero _).symm
    simp [c, stageMult, h0]
  have hcL : c (Fin.last (L + 1)) = 1 := by simp [c, stageMult, hL_ne]
  have ha_all : ∀ t, ∑ q : Fin (c t), stageAlloc ℓ a t q = 1 := stageAlloc_sum ℓ hk ha
  have hθ_def : mixedKroneckerEmbed c hc (stageAlloc ℓ a) θ = θ_lift := rfl
  have hx_def : (fun j : Fin (c 0 * n 0) => x ⟨j.val, by simpa [hc0] using j.isLt⟩) = x_lift := rfl
  have hδ_def : (fun o : Fin (c (Fin.last (L + 1)) * n (Fin.last (L + 1))) =>
      δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) = δ_lift := rfl
  have hact := mixedKroneckerEmbed_activations c hc hc0 (stageAlloc ℓ a) ha_all σ θ x
  rw [hθ_def, hx_def] at hact
  have hsens := mixedKroneckerEmbed_sensitivities c hc hc0 hcL (stageAlloc ℓ a) ha_all σ σ' θ x δ_out
  rw [hθ_def, hx_def, hδ_def] at hsens
  have hgrad := mixedKroneckerEmbed_grad c hc hc0 hcL (stageAlloc ℓ a) ha_all σ σ' θ x δ_out
  have hnorms := mixedKroneckerEmbed_grad_norms c hc hc0 hcL (stageAlloc ℓ a) ha_all σ σ' θ x δ_out
  have hunlifted_act : ∀ {t : Fin (L + 2)} (ht : t ≠ ℓ.castSucc.succ) (u : Fin (n t)),
      activations σ θ_lift x_lift t (unliftedIdx ht u) = activations σ θ x t u := by
    intro t ht u
    have h1 := hact t (unliftedIdx ht u)
    have hct : c t = 1 := by simp [c, stageMult, ht]
    have hidx : (⟨(unliftedIdx (n := n) (k := k) ht u).val / c t,
        Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) ht u).isLt⟩ : Fin (n t)) = u := by
      ext; simp [unliftedIdx, hct]
    rw [hidx] at h1
    exact h1
  have hunlifted_sens : ∀ {m : Fin (L + 1)} (hm_out : m.succ ≠ ℓ.castSucc.succ)
      (u : Fin (n m.succ)),
      backpropSensitivities σ σ' θ_lift x_lift δ_lift m (unliftedIdx hm_out u) =
        backpropSensitivities σ σ' θ x δ_out m u := by
    intro m hm_out u
    have h1 := hsens m (unliftedIdx hm_out u)
    have hcm : c m.succ = 1 := by simp [c, stageMult, hm_out]
    have hidx : (⟨(unliftedIdx (n := n) (k := k) hm_out u).val / c m.succ,
        Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hm_out u).isLt⟩ : Fin (n m.succ)) = u := by
      ext; simp [unliftedIdx, hcm]
    have ha1 : stageAlloc ℓ a m.succ ⟨(unliftedIdx (n := n) (k := k) hm_out u).val % c m.succ,
        Nat.mod_lt _ (hc m.succ)⟩ = 1 := by simp [stageAlloc, hm_out]
    rw [hidx, ha1, one_mul] at h1
    exact h1
  have hunlifted_layer : ∀ (m : Fin (L + 1))
      (hm_in : m.castSucc ≠ ℓ.castSucc.succ) (hm_out : m.succ ≠ ℓ.castSucc.succ),
      (∀ v, activations σ θ_lift x_lift m.castSucc (unliftedIdx hm_in v) =
          activations σ θ x m.castSucc v) ∧
      (∀ u, activations σ θ_lift x_lift m.succ (unliftedIdx hm_out u) =
          activations σ θ x m.succ u) ∧
      (∀ u, backpropSensitivities σ σ' θ_lift x_lift δ_lift m (unliftedIdx hm_out u) =
          backpropSensitivities σ σ' θ x δ_out m u) ∧
      (∀ u v, (g_lift m).W (unliftedIdx hm_out u) (unliftedIdx hm_in v) = (g_base m).W u v) ∧
      (∀ u, (g_lift m).b (unliftedIdx hm_out u) = (g_base m).b u) ∧
      frobSq (g_lift m).W = frobSq (g_base m).W ∧
      sqNorm (g_lift m).b = sqNorm (g_base m).b := by
    intro m hm_in hm_out
    refine ⟨hunlifted_act hm_in, hunlifted_act hm_out, hunlifted_sens hm_out, ?_, ?_, ?_, ?_⟩
    · intro u v
      dsimp only [g_lift, g_base, backpropGrad]
      rw [hunlifted_sens hm_out u, hunlifted_act hm_in v]
    · intro u
      dsimp only [g_lift, g_base, backpropGrad]
      exact hunlifted_sens hm_out u
    · have hnW := (hnorms m).1
      have hcin : c m.castSucc = 1 := by simp [c, stageMult, hm_in]
      have hsq1 : sqNorm (stageAlloc ℓ a m.succ) = 1 := stageAlloc_sqNorm_ne ℓ a hm_out
      exact hnW.trans (by rw [hcin, Nat.cast_one, one_mul, hsq1, one_mul])
    · have hnb := (hnorms m).2
      have hsq1 : sqNorm (stageAlloc ℓ a m.succ) = 1 := stageAlloc_sqNorm_ne ℓ a hm_out
      exact hnb.trans (by rw [hsq1, one_mul])
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- 1. Forward eval preservation
    intro o
    exact hunlifted_act hL_ne o
  · -- 2. Prefix layers m < ℓ
    intro m hm
    have hm_in : m.castSucc ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv; omega
    have hm_out : m.succ ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv; omega
    exact hunlifted_layer m hm_in hm_out
  · -- 3. Stage ℓ incoming block
    have hck : c ℓ.castSucc.succ = k := by simp [c, stageMult]
    have hcin : c ℓ.castSucc.castSucc = 1 := by simp [c, stageMult, hℓ_in_ne]
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro u j v
      have hW := (hgrad ℓ.castSucc).1 (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v)
      rw [hθ_def, hx_def, hδ_def] at hW
      have hdr : (liftedCopyIdx (n := n) ℓ u j).val / c ℓ.castSucc.succ = u.val := by
        simp only [liftedCopyIdx, hck]
        rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt, add_zero]
      have hmr : (liftedCopyIdx (n := n) ℓ u j).val % c ℓ.castSucc.succ = j.val := by
        simp only [liftedCopyIdx, hck]
        rw [Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
      have hu' : (⟨(liftedCopyIdx (n := n) ℓ u j).val / c ℓ.castSucc.succ, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ u j).isLt⟩ :
          Fin (n ℓ.castSucc.succ)) = u := Fin.ext hdr
      have hv' : (⟨(unliftedIdx (n := n) (k := k) hℓ_in_ne v).val / c ℓ.castSucc.castSucc, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hℓ_in_ne v).isLt⟩ :
          Fin (n ℓ.castSucc.castSucc)) = v := by ext; simp [unliftedIdx, hcin]
      have ha_j : stageAlloc ℓ a ℓ.castSucc.succ
          ⟨(liftedCopyIdx (n := n) ℓ u j).val % c ℓ.castSucc.succ, Nat.mod_lt _ (hc _)⟩ = a j := by
        simp only [stageAlloc, ↓reduceDIte]
        exact congrArg a (Fin.ext hmr)
      rw [hu', hv', ha_j] at hW
      exact hW
    · intro u j
      have hb := (hgrad ℓ.castSucc).2 (liftedCopyIdx ℓ u j)
      rw [hθ_def, hx_def, hδ_def] at hb
      have hdr : (liftedCopyIdx (n := n) ℓ u j).val / c ℓ.castSucc.succ = u.val := by
        simp only [liftedCopyIdx, hck]
        rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt, add_zero]
      have hmr : (liftedCopyIdx (n := n) ℓ u j).val % c ℓ.castSucc.succ = j.val := by
        simp only [liftedCopyIdx, hck]
        rw [Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
      have hu' : (⟨(liftedCopyIdx (n := n) ℓ u j).val / c ℓ.castSucc.succ, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ u j).isLt⟩ :
          Fin (n ℓ.castSucc.succ)) = u := Fin.ext hdr
      have ha_j : stageAlloc ℓ a ℓ.castSucc.succ
          ⟨(liftedCopyIdx (n := n) ℓ u j).val % c ℓ.castSucc.succ, Nat.mod_lt _ (hc _)⟩ = a j := by
        simp only [stageAlloc, ↓reduceDIte]
        exact congrArg a (Fin.ext hmr)
      rw [hu', ha_j] at hb
      exact hb
    · have hnW := (hnorms ℓ.castSucc).1
      have hsq : sqNorm (stageAlloc ℓ a ℓ.castSucc.succ) = cancellationTension a :=
        stageAlloc_sqNorm_eq ℓ a
      exact hnW.trans (by rw [hcin, Nat.cast_one, one_mul, hsq])
    · have hnb := (hnorms ℓ.castSucc).2
      have hsq : sqNorm (stageAlloc ℓ a ℓ.castSucc.succ) = cancellationTension a :=
        stageAlloc_sqNorm_eq ℓ a
      exact hnb.trans (by rw [hsq])
  · -- 4. Stage ℓ + 1 outgoing block
    have hck : c ℓ.succ.castSucc = k := by
      change c ℓ.castSucc.succ = k; simp [c, stageMult]
    have hcout : c ℓ.succ.succ = 1 := by simp [c, stageMult, hℓ_out_ne]
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro u v j
      have hW := (hgrad ℓ.succ).1 (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j)
      rw [hθ_def, hx_def, hδ_def] at hW
      have hu' : (⟨(unliftedIdx (n := n) (k := k) hℓ_out_ne u).val / c ℓ.succ.succ, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hℓ_out_ne u).isLt⟩ :
          Fin (n ℓ.succ.succ)) = u := by ext; simp [unliftedIdx, hcout]
      have hdc : (liftedCopyIdx (n := n) ℓ v j).val / c ℓ.succ.castSucc = v.val := by
        simp only [liftedCopyIdx, hck]
        rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt, add_zero]
      have hv' : (⟨(liftedCopyIdx (n := n) ℓ v j).val / c ℓ.succ.castSucc, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ v j).isLt⟩ :
          Fin (n ℓ.succ.castSucc)) = v := Fin.ext hdc
      have ha1 : stageAlloc ℓ a ℓ.succ.succ
          ⟨(unliftedIdx (n := n) (k := k) hℓ_out_ne u).val % c ℓ.succ.succ, Nat.mod_lt _ (hc _)⟩ = 1 := by
        simp [stageAlloc, hℓ_out_ne]
      rw [hu', hv', ha1, one_mul] at hW
      exact hW
    · intro u
      dsimp only [g_lift, g_base, backpropGrad]
      exact hunlifted_sens hℓ_out_ne u
    · have hnW := (hnorms ℓ.succ).1
      have hsq1 : sqNorm (stageAlloc ℓ a ℓ.succ.succ) = 1 := stageAlloc_sqNorm_ne ℓ a hℓ_out_ne
      exact hnW.trans (by rw [hck, hsq1, mul_one])
    · have hnb := (hnorms ℓ.succ).2
      have hsq1 : sqNorm (stageAlloc ℓ a ℓ.succ.succ) = 1 := stageAlloc_sqNorm_ne ℓ a hℓ_out_ne
      exact hnb.trans (by rw [hsq1, one_mul])
  · -- 5. Suffix layers m > ℓ + 1
    intro m hm
    have hm_in : m.castSucc ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv; omega
    have hm_out : m.succ ≠ ℓ.castSucc.succ := by
      intro h; have hv := congrArg Fin.val h; simp at hv; omega
    exact hunlifted_layer m hm_in hm_out
  · -- 6. Effective SGD step-size multipliers & all-step uniform Kronecker invariance
    have hck : c ℓ.castSucc.succ = k := by simp [c, stageMult]
    have hcin : c ℓ.castSucc.castSucc = 1 := by simp [c, stageMult, hℓ_in_ne]
    have hcout : c ℓ.succ.succ = 1 := by simp [c, stageMult, hℓ_out_ne]
    refine ⟨?_, ?_, ?_, ?_⟩
    · intro u v
      have hterm : ∀ j : Fin k,
          a j * (θ'_lift ℓ.castSucc).W (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v) =
            a j * (θ ℓ.castSucc).W u v -
              (a j) ^ 2 * (η * (g_base ℓ.castSucc).W u v) := by
        intro j
        have hW_grad := (hgrad ℓ.castSucc).1 (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v)
        rw [hθ_def, hx_def, hδ_def] at hW_grad
        have hdr : (liftedCopyIdx (n := n) ℓ u j).val / c ℓ.castSucc.succ = u.val := by
          simp only [liftedCopyIdx, hck]
          rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt, add_zero]
        have hmr : (liftedCopyIdx (n := n) ℓ u j).val % c ℓ.castSucc.succ = j.val := by
          simp only [liftedCopyIdx, hck]
          rw [Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
        have hu' : (⟨(liftedCopyIdx (n := n) ℓ u j).val / c ℓ.castSucc.succ, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ u j).isLt⟩ :
            Fin (n ℓ.castSucc.succ)) = u := Fin.ext hdr
        have hv' : (⟨(unliftedIdx (n := n) (k := k) hℓ_in_ne v).val / c ℓ.castSucc.castSucc, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hℓ_in_ne v).isLt⟩ :
            Fin (n ℓ.castSucc.castSucc)) = v := by ext; simp [unliftedIdx, hcin]
        have ha_j : stageAlloc ℓ a ℓ.castSucc.succ
            ⟨(liftedCopyIdx (n := n) ℓ u j).val % c ℓ.castSucc.succ, Nat.mod_lt _ (hc _)⟩ = a j := by
          simp only [stageAlloc, ↓reduceDIte]; exact congrArg a (Fin.ext hmr)
        have ha_in : stageAlloc ℓ a ℓ.castSucc.castSucc
            ⟨(unliftedIdx (n := n) (k := k) hℓ_in_ne v).val % c ℓ.castSucc.castSucc,
              Nat.mod_lt _ (hc _)⟩ = 1 := by simp [stageAlloc, hℓ_in_ne]
        have hg_eq : (g_lift ℓ.castSucc).W (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v) =
            a j * (g_base ℓ.castSucc).W u v := by
          rw [hu', hv', ha_j] at hW_grad
          exact hW_grad
        have hθ_eq : (θ_lift ℓ.castSucc).W (liftedCopyIdx ℓ u j) (unliftedIdx hℓ_in_ne v) =
            (θ ℓ.castSucc).W u v := by
          simp [θ_lift, liftStage, mixedKroneckerEmbed, c, hu', hv', ha_in]
        dsimp only [θ'_lift, mlpSgdStep]
        change a j * ((θ_lift ℓ.castSucc).W _ _ - η * (g_lift ℓ.castSucc).W _ _) = _
        rw [hθ_eq, hg_eq]; ring
      simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul]
      have ha1 : ∑ j : Fin k, a j = 1 := ha
      rw [ha1, one_mul]; unfold cancellationTension sqNorm; ring
    · intro u v
      have hck' : c ℓ.succ.castSucc = k := hck
      have hterm : ∀ j : Fin k,
          (θ'_lift ℓ.succ).W (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j) =
            a j * (θ ℓ.succ).W u v - η * (g_base ℓ.succ).W u v := by
        intro j
        have hW_grad := (hgrad ℓ.succ).1 (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j)
        rw [hθ_def, hx_def, hδ_def] at hW_grad
        have hu' : (⟨(unliftedIdx (n := n) (k := k) hℓ_out_ne u).val / c ℓ.succ.succ, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hℓ_out_ne u).isLt⟩ :
            Fin (n ℓ.succ.succ)) = u := by ext; simp [unliftedIdx, hcout]
        have hdc : (liftedCopyIdx (n := n) ℓ v j).val / c ℓ.succ.castSucc = v.val := by
          simp only [liftedCopyIdx, hck']
          rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j.isLt, add_zero]
        have hmc : (liftedCopyIdx (n := n) ℓ v j).val % c ℓ.succ.castSucc = j.val := by
          simp only [liftedCopyIdx, hck']
          rw [Nat.mul_add_mod, Nat.mod_eq_of_lt j.isLt]
        have hv' : (⟨(liftedCopyIdx (n := n) ℓ v j).val / c ℓ.succ.castSucc, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ v j).isLt⟩ :
            Fin (n ℓ.succ.castSucc)) = v := Fin.ext hdc
        have ha1 : stageAlloc ℓ a ℓ.succ.succ
            ⟨(unliftedIdx (n := n) (k := k) hℓ_out_ne u).val % c ℓ.succ.succ, Nat.mod_lt _ (hc _)⟩ = 1 := by
          simp [stageAlloc, hℓ_out_ne]
        have ha_j : stageAlloc ℓ a ℓ.succ.castSucc
            ⟨(liftedCopyIdx (n := n) ℓ v j).val % c ℓ.succ.castSucc, Nat.mod_lt _ (hc _)⟩ = a j := by
          change stageAlloc ℓ a ℓ.castSucc.succ _ = a j
          simp only [stageAlloc, ↓reduceDIte]; exact congrArg a (Fin.ext hmc)
        have hg_eq : (g_lift ℓ.succ).W (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j) =
            (g_base ℓ.succ).W u v := by
          rw [hu', hv', ha1, one_mul] at hW_grad
          exact hW_grad
        have hθ_eq : (θ_lift ℓ.succ).W (unliftedIdx hℓ_out_ne u) (liftedCopyIdx ℓ v j) =
            a j * (θ ℓ.succ).W u v := by
          change stageAlloc ℓ a ℓ.succ.castSucc
              ⟨(liftedCopyIdx (n := n) ℓ v j).val % c ℓ.succ.castSucc, Nat.mod_lt _ (hc _)⟩ *
            (θ ℓ.succ).W
              ⟨(unliftedIdx (n := n) (k := k) hℓ_out_ne u).val / c ℓ.succ.succ,
                Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hℓ_out_ne u).isLt⟩
              ⟨(liftedCopyIdx (n := n) ℓ v j).val / c ℓ.succ.castSucc,
                Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ v j).isLt⟩ = _
          rw [ha_j, hu', hv']
        dsimp only [θ'_lift, mlpSgdStep]
        change (θ_lift ℓ.succ).W _ _ - η * (g_lift ℓ.succ).W _ _ = _
        rw [hθ_eq, hg_eq]
      simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul, Finset.sum_const,
        Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have ha1 : ∑ j : Fin k, a j = 1 := ha
      rw [ha1, one_mul]
    · intro m hm
      have hm_in : m.castSucc ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      have hm_out : m.succ ≠ ℓ.castSucc.succ := by
        intro h; have hv := congrArg Fin.val h; simp at hv; omega
      have hlay := hunlifted_layer m hm_in hm_out
      have hcm_in : c m.castSucc = 1 := by simp [c, stageMult, hm_in]
      have hcm_out : c m.succ = 1 := by simp [c, stageMult, hm_out]
      constructor
      · intro u v
        have hu' : (⟨(unliftedIdx (n := n) (k := k) hm_out u).val / c m.succ, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hm_out u).isLt⟩ :
            Fin (n m.succ)) = u := by ext; simp [unliftedIdx, hcm_out]
        have hv' : (⟨(unliftedIdx (n := n) (k := k) hm_in v).val / c m.castSucc, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hm_in v).isLt⟩ :
            Fin (n m.castSucc)) = v := by ext; simp [unliftedIdx, hcm_in]
        have ha_in : stageAlloc ℓ a m.castSucc
            ⟨(unliftedIdx (n := n) (k := k) hm_in v).val % c m.castSucc, Nat.mod_lt _ (hc _)⟩ = 1 := by
          simp [stageAlloc, hm_in]
        have hθ_eq : (θ_lift m).W (unliftedIdx hm_out u) (unliftedIdx hm_in v) = (θ m).W u v := by
          simp [θ_lift, liftStage, mixedKroneckerEmbed, c, hu', hv', ha_in]
        change (θ_lift m).W _ _ - η * (g_lift m).W _ _ = _
        rw [hθ_eq, hlay.2.2.2.1 u v]
      · intro u
        have hu' : (⟨(unliftedIdx (n := n) (k := k) hm_out u).val / c m.succ, Nat.div_lt_of_lt_mul (unliftedIdx (n := n) (k := k) hm_out u).isLt⟩ :
            Fin (n m.succ)) = u := by ext; simp [unliftedIdx, hcm_out]
        have hθ_eq : (θ_lift m).b (unliftedIdx hm_out u) = (θ m).b u := by
          simp [θ_lift, liftStage, mixedKroneckerEmbed, c, hu']
        change (θ_lift m).b _ - η * (g_lift m).b _ = _
        rw [hθ_eq, hlay.2.2.2.2.1 u]
    · intro x_seq δ_seq η_seq t
      have htraj : mlpSgdTraj σ σ' (fun s => stageInputLift ℓ k (x_seq s))
            (fun s => stageOutputLift ℓ k (δ_seq s)) η_seq
            (liftStage θ ℓ hk (kroneckerAlloc k)) t =
          liftStage (mlpRateSgdTraj (kroneckerWeightRate c) (kroneckerBiasRate c)
              σ σ' x_seq δ_seq η_seq θ t) ℓ hk (kroneckerAlloc k) := by
        rw [liftStage_kroneckerAlloc_eq, liftStage_kroneckerAlloc_eq]
        exact kroneckerEmbed_mlpSgdTraj c hc hc0 hcL σ σ' x_seq δ_seq η_seq θ t
      refine ⟨htraj, ?_⟩
      intro u j₁ j₂ v
      rw [htraj]
      have hd1 : (liftedCopyIdx (n := n) ℓ u j₁).val / c ℓ.castSucc.succ = u.val := by
        simp only [liftedCopyIdx, hck]; rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j₁.isLt, add_zero]
      have hd2 : (liftedCopyIdx (n := n) ℓ u j₂).val / c ℓ.castSucc.succ = u.val := by
        simp only [liftedCopyIdx, hck]; rw [Nat.mul_add_div hk, Nat.div_eq_of_lt j₂.isLt, add_zero]
      have hu1 : (⟨(liftedCopyIdx (n := n) ℓ u j₁).val / c ℓ.castSucc.succ, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ u j₁).isLt⟩ :
          Fin (n ℓ.castSucc.succ)) = u := Fin.ext hd1
      have hu2 : (⟨(liftedCopyIdx (n := n) ℓ u j₂).val / c ℓ.castSucc.succ, Nat.div_lt_of_lt_mul (liftedCopyIdx (n := n) ℓ u j₂).isLt⟩ :
          Fin (n ℓ.castSucc.succ)) = u := Fin.ext hd2
      constructor
      · simp only [liftStage, mixedKroneckerEmbed]; rw [hu1, hu2]
      · simp only [liftStage, mixedKroneckerEmbed]; rw [hu1, hu2]

end
end
end Paper.Ch1
