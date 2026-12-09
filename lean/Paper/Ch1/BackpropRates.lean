module

public import Paper.Shared
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Paper.Ch1.TensionEoS
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Shared
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 7: Genuine Arbitrary-Depth Backpropagation and Stage-Lifted SGD Rates (Theorem 1.4 Upgrade) -/

/-- Alias for arbitrary-depth `L` sequential neural network parameter tuples `Params n`. -/
abbrev ArbitraryDepthNet {L : ℕ} (n : Fin (L + 2) → ℕ) := Params n

@[ext]
lemma Layer.ext {d_in d_out : ℕ} {L₁ L₂ : Layer d_in d_out}
    (hW : L₁.W = L₂.W) (hb : L₁.b = L₂.b) : L₁ = L₂ := by
  cases L₁; cases L₂; subst hW; subst hb; rfl

/-- Layer-`i` affine pre-activation `z_i(x) = W_i h_i(x) + b_i` of an arbitrary-depth MLP. -/
def preactivations {L : ℕ} {m : Fin (L + 2) → ℕ} (σ : ℝ → ℝ) (θ : Params m)
    (x : Fin (m 0) → ℝ) (i : Fin (L + 1)) : Fin (m i.succ) → ℝ :=
  fun r => ((θ i).W r ⬝ᵥ activations σ θ x i.castSucc) + (θ i).b r

/-- Explicit reverse-mode backpropagated pre-activation sensitivities `δ_i = ∂L / ∂z_i`
across all layers `i : Fin (L + 1)` of an arbitrary-depth network (`δ_L = δ_out`, and
`δ_i = σ'(z_i) ⊙ (W_{i+1}ᵀ δ_{i+1})` for `i < L`). -/
def backpropSensitivities {L : ℕ} {m : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : Params m) (x : Fin (m 0) → ℝ)
    (δ_out : Fin (m (Fin.last (L + 1))) → ℝ) :
    (i : Fin (L + 1)) → Fin (m i.succ) → ℝ :=
  Fin.reverseInduction δ_out fun i δ_next r =>
    σ' (preactivations σ θ x i.castSucc r) * (((θ i.succ).Wᵀ *ᵥ δ_next) r)

lemma backpropSensitivities_last {L : ℕ} {m : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : Params m) (x : Fin (m 0) → ℝ)
    (δ_out : Fin (m (Fin.last (L + 1))) → ℝ) :
    backpropSensitivities σ σ' θ x δ_out (Fin.last L) = δ_out := by
  unfold backpropSensitivities; exact Fin.reverseInduction_last

lemma backpropSensitivities_castSucc {L : ℕ} {m : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : Params m) (x : Fin (m 0) → ℝ)
    (δ_out : Fin (m (Fin.last (L + 1))) → ℝ) (i : Fin L) (r : Fin (m i.castSucc.succ)) :
    backpropSensitivities σ σ' θ x δ_out i.castSucc r =
      σ' (preactivations σ θ x i.castSucc r) *
        (((θ i.succ).Wᵀ *ᵥ backpropSensitivities σ σ' θ x δ_out i.succ) r) := by
  unfold backpropSensitivities; rw [Fin.reverseInduction_castSucc]

/-- Explicit reverse-mode parameter gradients `(∇_{W_i} L, ∇_{b_i} L)` at every layer
`i : Fin (L + 1)` of an arbitrary-depth network (`∇_{W_i} L = δ_i h_iᵀ`, `∇_{b_i} L = δ_i`). -/
def backpropGrad {L : ℕ} {m : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : Params m) (x : Fin (m 0) → ℝ)
    (δ_out : Fin (m (Fin.last (L + 1))) → ℝ) : Params m :=
  let δ := backpropSensitivities σ σ' θ x δ_out
  let h := activations σ θ x
  fun i =>
    { W := fun r col => δ i r * h i.castSucc col
      b := fun r => δ i r }

/-- One finite-`η` plain SGD step on an arbitrary-depth network using `backpropGrad`. -/
def mlpSgdStep {L : ℕ} {m : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (θ : Params m) (x : Fin (m 0) → ℝ)
    (δ_out : Fin (m (Fin.last (L + 1))) → ℝ) (η : ℝ) : Params m :=
  let g := backpropGrad σ σ' θ x δ_out
  fun i =>
    { W := (θ i).W - η • (g i).W
      b := (θ i).b - η • (g i).b }

/-- One finite-`η` layerwise rate-scaled SGD step on an arbitrary-depth network. -/
def mlpRateSgdStep {L : ℕ} {m : Fin (L + 2) → ℕ}
    (rateW rateB : Fin (L + 1) → ℝ)
    (σ σ' : ℝ → ℝ) (θ : Params m) (x : Fin (m 0) → ℝ)
    (δ_out : Fin (m (Fin.last (L + 1))) → ℝ) (η : ℝ) : Params m :=
  let g := backpropGrad σ σ' θ x δ_out
  fun i =>
    { W := (θ i).W - (rateW i * η) • (g i).W
      b := (θ i).b - (rateB i * η) • (g i).b }

/-- Multi-step finite-`η` plain SGD trajectory on an arbitrary-depth network. -/
def mlpSgdTraj {L : ℕ} {m : Fin (L + 2) → ℕ}
    (σ σ' : ℝ → ℝ) (x_seq : ℕ → Fin (m 0) → ℝ)
    (δ_seq : ℕ → Fin (m (Fin.last (L + 1))) → ℝ) (η_seq : ℕ → ℝ)
    (θ₀ : Params m) : ℕ → Params m
  | 0 => θ₀
  | t + 1 => mlpSgdStep σ σ' (mlpSgdTraj σ σ' x_seq δ_seq η_seq θ₀ t)
      (x_seq t) (δ_seq t) (η_seq t)

/-- Multi-step finite-`η` layerwise rate-scaled SGD trajectory on an arbitrary-depth network. -/
def mlpRateSgdTraj {L : ℕ} {m : Fin (L + 2) → ℕ}
    (rateW rateB : Fin (L + 1) → ℝ)
    (σ σ' : ℝ → ℝ) (x_seq : ℕ → Fin (m 0) → ℝ)
    (δ_seq : ℕ → Fin (m (Fin.last (L + 1))) → ℝ) (η_seq : ℕ → ℝ)
    (θ₀ : Params m) : ℕ → Params m
  | 0 => θ₀
  | t + 1 => mlpRateSgdStep rateW rateB σ σ'
      (mlpRateSgdTraj rateW rateB σ σ' x_seq δ_seq η_seq θ₀ t)
      (x_seq t) (δ_seq t) (η_seq t)

/-- General arbitrary-depth mixed-allocation copy embedding with multiplicities `c`
and per-stage mixing vectors `a t : Fin (c t) → ℝ`. -/
def mixedKroneckerEmbed {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t)
    (a : (t : Fin (L + 2)) → Fin (c t) → ℝ)
    (θ : Params n) : Params (fun t => c t * n t) :=
  fun i =>
    { W := fun r col =>
        a i.castSucc ⟨col.val % c i.castSucc, Nat.mod_lt col.val (hc i.castSucc)⟩ *
          (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩
            ⟨col.val / c i.castSucc, Nat.div_lt_of_lt_mul col.isLt⟩
      b := fun r => (θ i).b ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ }

/-- Multiplicities for lifting a single internal hidden stage `ℓ : Fin L` by `k` copies
(hidden activation `ℓ.castSucc.succ` has multiplicity `k`; all other layers have multiplicity `1`). -/
def stageMult {L : ℕ} (ℓ : Fin L) (k : ℕ) : Fin (L + 2) → ℕ :=
  fun t => if t = ℓ.castSucc.succ then k else 1

/-- Width profile obtained by lifting internal hidden stage `ℓ : Fin L` by `k` copies. -/
def stageWidths {L : ℕ} (n : Fin (L + 2) → ℕ) (ℓ : Fin L) (k : ℕ) : Fin (L + 2) → ℕ :=
  fun t => stageMult ℓ k t * n t

/-- Per-layer mixing profile placing `a : Fin k → ℝ` at internal stage `ℓ` and `1` elsewhere. -/
def stageAlloc {L : ℕ} (ℓ : Fin L) {k : ℕ} (a : Fin k → ℝ)
    (t : Fin (L + 2)) (q : Fin (stageMult ℓ k t)) : ℝ :=
  if h : t = ℓ.castSucc.succ then
    a ⟨q.val, by simpa [stageMult, h] using q.isLt⟩
  else 1

/-- Lift internal hidden stage `ℓ : Fin L` of an arbitrary-depth network `θ : Params n` into
`k` synchronized incoming copies (`W̃_ℓ^{(j)} = W_ℓ`, `b̃_ℓ^{(j)} = b_ℓ`) and `a`-mixed outgoing
columns (`W̃_{ℓ+1}^{(:, j)} = a_j W_{ℓ+1}`, `b̃_{ℓ+1} = b_{ℓ+1}`). -/
def liftStage {L : ℕ} {n : Fin (L + 2) → ℕ}
    (θ : Params n) (ℓ : Fin L) {k : ℕ} (hk : 0 < k) (a : Fin k → ℝ) :
    Params (stageWidths n ℓ k) :=
  mixedKroneckerEmbed (stageMult ℓ k)
    (fun t => by unfold stageMult; split_ifs; exact hk; exact Nat.zero_lt_one)
    (stageAlloc ℓ a) θ

/-- Canonical coordinate index `u : Fin (n t)` at any unlifted layer `t ≠ ℓ.castSucc.succ`. -/
def unliftedIdx {L : ℕ} {n : Fin (L + 2) → ℕ} {ℓ : Fin L} {k : ℕ}
    {t : Fin (L + 2)} (ht : t ≠ ℓ.castSucc.succ) (u : Fin (n t)) :
    Fin (stageWidths n ℓ k t) :=
  ⟨u.val, by simp [stageWidths, stageMult, ht, u.isLt]⟩

/-- Canonical `(u, j)` coordinate index at the lifted hidden stage `ℓ.castSucc.succ`
for base neuron `u : Fin (n ℓ.castSucc.succ)` and copy `j : Fin k`. -/
def liftedCopyIdx {L : ℕ} {n : Fin (L + 2) → ℕ} (ℓ : Fin L) {k : ℕ}
    (u : Fin (n ℓ.castSucc.succ)) (j : Fin k) :
    Fin (stageWidths n ℓ k ℓ.castSucc.succ) :=
  ⟨k * u.val + j.val, by
    have hu : u.val + 1 ≤ n ℓ.castSucc.succ := u.isLt
    have hj : j.val < k := j.isLt
    show k * u.val + j.val < stageMult ℓ k ℓ.castSucc.succ * n ℓ.castSucc.succ
    simp only [stageMult, ↓reduceIte]
    nlinarith⟩

/-- Reindex an input vector `x : Fin (n 0) → ℝ` onto `stageWidths n ℓ k 0 = 1 * n 0`. -/
def stageInputLift {L : ℕ} {n : Fin (L + 2) → ℕ} (ℓ : Fin L) (k : ℕ)
    (x : Fin (n 0) → ℝ) : Fin (stageWidths n ℓ k 0) → ℝ :=
  fun j => x ⟨j.val, by
    have hj := j.isLt
    have h0 : (0 : Fin (L + 2)) ≠ ℓ.castSucc.succ := (Fin.succ_ne_zero _).symm
    simpa [stageWidths, stageMult, h0] using hj⟩

/-- Reindex an output vector `δ : Fin (n (Fin.last (L + 1))) → ℝ` onto
`stageWidths n ℓ k (Fin.last (L + 1)) = 1 * n (Fin.last (L + 1))`. -/
def stageOutputLift {L : ℕ} {n : Fin (L + 2) → ℕ} (ℓ : Fin L) (k : ℕ)
    (δ : Fin (n (Fin.last (L + 1))) → ℝ) :
    Fin (stageWidths n ℓ k (Fin.last (L + 1))) → ℝ :=
  fun o => δ ⟨o.val, by
    have ho := o.isLt
    have hL : Fin.last (L + 1) ≠ ℓ.castSucc.succ := by
      intro h
      have hval := congrArg Fin.val h
      simp [Fin.last] at hval
      omega
    simpa [stageWidths, stageMult, hL] using ho⟩

private lemma mixedKroneckerEmbed_activations {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (a : (t : Fin (L + 2)) → Fin (c t) → ℝ)
    (ha : ∀ t, ∑ q : Fin (c t), a t q = 1)
    (σ : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ) :
    ∀ (t : Fin (L + 2)) (r : Fin (c t * n t)),
      activations σ (mixedKroneckerEmbed c hc a θ)
        (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) t r =
      activations σ θ x t ⟨r.val / c t, Nat.div_lt_of_lt_mul r.isLt⟩ := by
  intro t
  induction t using Fin.induction with
  | zero =>
    intro r
    change x ⟨r.val, _⟩ = x ⟨r.val / c 0, _⟩
    congr 1; ext; simp [hc0]
  | succ i ih =>
    intro r
    rw [activations_succ, activations_succ]
    have hdot : (mixedKroneckerEmbed c hc a θ i).W r ⬝ᵥ
          activations σ (mixedKroneckerEmbed c hc a θ)
            (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i.castSucc =
        (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ ⬝ᵥ
          activations σ θ x i.castSucc := by
      unfold dotProduct
      rw [← (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc)).sum_comp,
        Fintype.sum_prod_type]
      calc ∑ u : Fin (n i.castSucc), ∑ q : Fin (c i.castSucc),
              (mixedKroneckerEmbed c hc a θ i).W r
                (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (u, q)) *
                activations σ (mixedKroneckerEmbed c hc a θ)
                  (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i.castSucc
                  (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (u, q))
          = ∑ u : Fin (n i.castSucc), ∑ q : Fin (c i.castSucc),
              (a i.castSucc q *
                ((θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ u *
                  activations σ θ x i.castSucc u)) := by
            refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun q _ => ?_
            rw [ih]
            have hdiv : (c i.castSucc * u.val + q.val) / c i.castSucc = u.val := by
              rw [Nat.mul_add_div (hc i.castSucc), Nat.div_eq_of_lt q.isLt, add_zero]
            have hmod : (c i.castSucc * u.val + q.val) % c i.castSucc = q.val := by
              rw [Nat.mul_add_mod, Nat.mod_eq_of_lt q.isLt]
            simp only [mixedKroneckerEmbed, kronEquiv, Equiv.coe_fn_mk]
            have hidx : (⟨(c i.castSucc * u.val + q.val) / c i.castSucc,
                Nat.div_lt_of_lt_mul (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (u, q)).isLt⟩ :
                Fin (n i.castSucc)) = u := Fin.ext hdiv
            have hq : (⟨(c i.castSucc * u.val + q.val) % c i.castSucc,
                Nat.mod_lt _ (hc i.castSucc)⟩ : Fin (c i.castSucc)) = q := Fin.ext hmod
            rw [hidx, hq]; ring
        _ = ∑ u : Fin (n i.castSucc),
              (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ u *
                activations σ θ x i.castSucc u := by
            refine Finset.sum_congr rfl fun u _ => ?_
            rw [← Finset.sum_mul, ha i.castSucc, one_mul]
    rw [hdot]; rfl

private lemma mixedKroneckerEmbed_preactivations {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (a : (t : Fin (L + 2)) → Fin (c t) → ℝ)
    (ha : ∀ t, ∑ q : Fin (c t), a t q = 1)
    (σ : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ)
    (i : Fin (L + 1)) (r : Fin (c i.succ * n i.succ)) :
    preactivations σ (mixedKroneckerEmbed c hc a θ)
      (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i r =
    preactivations σ θ x i ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ := by
  unfold preactivations
  have hdot : (mixedKroneckerEmbed c hc a θ i).W r ⬝ᵥ
        activations σ (mixedKroneckerEmbed c hc a θ)
          (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i.castSucc =
      (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ ⬝ᵥ
        activations σ θ x i.castSucc := by
    unfold dotProduct
    rw [← (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc)).sum_comp,
      Fintype.sum_prod_type]
    calc ∑ u : Fin (n i.castSucc), ∑ q : Fin (c i.castSucc),
            (mixedKroneckerEmbed c hc a θ i).W r
              (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (u, q)) *
              activations σ (mixedKroneckerEmbed c hc a θ)
                (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩) i.castSucc
                (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (u, q))
        = ∑ u : Fin (n i.castSucc), ∑ q : Fin (c i.castSucc),
            (a i.castSucc q *
              ((θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ u *
                activations σ θ x i.castSucc u)) := by
          refine Finset.sum_congr rfl fun u _ => Finset.sum_congr rfl fun q _ => ?_
          rw [mixedKroneckerEmbed_activations c hc hc0 a ha σ θ x i.castSucc]
          have hdiv : (c i.castSucc * u.val + q.val) / c i.castSucc = u.val := by
            rw [Nat.mul_add_div (hc i.castSucc), Nat.div_eq_of_lt q.isLt, add_zero]
          have hmod : (c i.castSucc * u.val + q.val) % c i.castSucc = q.val := by
            rw [Nat.mul_add_mod, Nat.mod_eq_of_lt q.isLt]
          simp only [mixedKroneckerEmbed, kronEquiv, Equiv.coe_fn_mk]
          have hidx : (⟨(c i.castSucc * u.val + q.val) / c i.castSucc,
              Nat.div_lt_of_lt_mul (kronEquiv (c i.castSucc) (n i.castSucc) (hc i.castSucc) (u, q)).isLt⟩ :
              Fin (n i.castSucc)) = u := Fin.ext hdiv
          have hq : (⟨(c i.castSucc * u.val + q.val) % c i.castSucc,
              Nat.mod_lt _ (hc i.castSucc)⟩ : Fin (c i.castSucc)) = q := Fin.ext hmod
          rw [hidx, hq]; ring
      _ = ∑ u : Fin (n i.castSucc),
            (θ i).W ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ u *
              activations σ θ x i.castSucc u := by
          refine Finset.sum_congr rfl fun u _ => ?_
          rw [← Finset.sum_mul, ha i.castSucc, one_mul]
  rw [hdot]; rfl

private lemma mixedKroneckerEmbed_sensitivities {L : ℕ} {n : Fin (L + 2) → ℕ}
    (c : Fin (L + 2) → ℕ) (hc : ∀ t, 0 < c t) (hc0 : c 0 = 1)
    (hcL : c (Fin.last (L + 1)) = 1)
    (a : (t : Fin (L + 2)) → Fin (c t) → ℝ)
    (ha : ∀ t, ∑ q : Fin (c t), a t q = 1)
    (σ σ' : ℝ → ℝ) (θ : Params n) (x : Fin (n 0) → ℝ)
    (δ_out : Fin (n (Fin.last (L + 1))) → ℝ) :
    ∀ (i : Fin (L + 1)) (r : Fin (c i.succ * n i.succ)),
      backpropSensitivities σ σ' (mixedKroneckerEmbed c hc a θ)
        (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
        (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i r =
      a i.succ ⟨r.val % c i.succ, Nat.mod_lt r.val (hc i.succ)⟩ *
        backpropSensitivities σ σ' θ x δ_out i ⟨r.val / c i.succ, Nat.div_lt_of_lt_mul r.isLt⟩ := by
  intro i
  induction i using Fin.reverseInduction with
  | last =>
    intro r
    rw [backpropSensitivities_last, backpropSensitivities_last]
    have hsucc : (Fin.last L).succ = Fin.last (L + 1) := rfl
    have ha1 : a (Fin.last L).succ
        ⟨r.val % c (Fin.last L).succ, Nat.mod_lt r.val (hc (Fin.last L).succ)⟩ = 1 := by
      have hsum := ha (Fin.last L).succ
      let q0 : Fin (c (Fin.last L).succ) :=
        ⟨r.val % c (Fin.last L).succ, Nat.mod_lt r.val (hc (Fin.last L).succ)⟩
      rw [Finset.sum_eq_single q0] at hsum
      · exact hsum
      · intro q _ hq
        exfalso; apply hq; ext
        have hq1 : q.val < 1 := by simpa [hsucc, hcL] using q.isLt
        have hq0 : q0.val < 1 := by simpa [hsucc, hcL] using q0.isLt
        omega
      · intro h; exact absurd (Finset.mem_univ q0) h
    have hdiv : ∀ m : ℕ, m / c (Fin.last L).succ = m := fun m => by
      change m / c (Fin.last (L + 1)) = m
      simp [hcL]
    have hidx : (⟨r.val, by simpa [hcL] using r.isLt⟩ : Fin (n (Fin.last (L + 1)))) =
        ⟨r.val / c (Fin.last L).succ, Nat.div_lt_of_lt_mul r.isLt⟩ :=
      Fin.ext (hdiv r.val).symm
    calc δ_out ⟨r.val, by simpa [hcL] using r.isLt⟩
        = δ_out ⟨r.val / c (Fin.last L).succ, Nat.div_lt_of_lt_mul r.isLt⟩ := congrArg δ_out hidx
      _ = 1 * δ_out ⟨r.val / c (Fin.last L).succ, Nat.div_lt_of_lt_mul r.isLt⟩ := (one_mul _).symm
      _ = a (Fin.last L).succ ⟨r.val % c (Fin.last L).succ, Nat.mod_lt r.val (hc (Fin.last L).succ)⟩ *
            δ_out ⟨r.val / c (Fin.last L).succ, Nat.div_lt_of_lt_mul r.isLt⟩ := by rw [ha1]
  | cast i ih =>
    intro r
    rw [backpropSensitivities_castSucc, backpropSensitivities_castSucc]
    rw [mixedKroneckerEmbed_preactivations c hc hc0 a ha σ θ x i.castSucc r]
    have hback : (((mixedKroneckerEmbed c hc a θ i.succ).Wᵀ *ᵥ
          backpropSensitivities σ σ' (mixedKroneckerEmbed c hc a θ)
            (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
            (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i.succ) r) =
        a i.castSucc.succ ⟨r.val % c i.castSucc.succ, Nat.mod_lt r.val (hc i.castSucc.succ)⟩ *
          (((θ i.succ).Wᵀ *ᵥ backpropSensitivities σ σ' θ x δ_out i.succ)
            ⟨r.val / c i.castSucc.succ, Nat.div_lt_of_lt_mul r.isLt⟩) := by
      simp only [Matrix.mulVec, dotProduct, Matrix.transpose_apply]
      rw [← (kronEquiv (c i.succ.succ) (n i.succ.succ) (hc i.succ.succ)).sum_comp,
        Fintype.sum_prod_type]
      calc ∑ v : Fin (n i.succ.succ), ∑ q : Fin (c i.succ.succ),
              (mixedKroneckerEmbed c hc a θ i.succ).W
                (kronEquiv (c i.succ.succ) (n i.succ.succ) (hc i.succ.succ) (v, q)) r *
              backpropSensitivities σ σ' (mixedKroneckerEmbed c hc a θ)
                (fun j => x ⟨j.val, by simpa [hc0] using j.isLt⟩)
                (fun o => δ_out ⟨o.val, by simpa [hcL] using o.isLt⟩) i.succ
                (kronEquiv (c i.succ.succ) (n i.succ.succ) (hc i.succ.succ) (v, q))
          = ∑ v : Fin (n i.succ.succ), ∑ q : Fin (c i.succ.succ),
              (a i.castSucc.succ ⟨r.val % c i.castSucc.succ, Nat.mod_lt r.val (hc i.castSucc.succ)⟩ *
                (θ i.succ).W v ⟨r.val / c i.castSucc.succ, Nat.div_lt_of_lt_mul r.isLt⟩ *
                (a i.succ.succ q * backpropSensitivities σ σ' θ x δ_out i.succ v)) := by
            refine Finset.sum_congr rfl fun v _ => Finset.sum_congr rfl fun q _ => ?_
            rw [ih]
            have hdiv : (c i.succ.succ * v.val + q.val) / c i.succ.succ = v.val := by
              rw [Nat.mul_add_div (hc i.succ.succ), Nat.div_eq_of_lt q.isLt, add_zero]
            have hmod : (c i.succ.succ * v.val + q.val) % c i.succ.succ = q.val := by
              rw [Nat.mul_add_mod, Nat.mod_eq_of_lt q.isLt]
            simp only [mixedKroneckerEmbed, kronEquiv, Equiv.coe_fn_mk]
            have hv : (⟨(c i.succ.succ * v.val + q.val) / c i.succ.succ,
                Nat.div_lt_of_lt_mul (kronEquiv (c i.succ.succ) (n i.succ.succ) (hc i.succ.succ) (v, q)).isLt⟩ :
                Fin (n i.succ.succ)) = v := Fin.ext hdiv
            have hq : (⟨(c i.succ.succ * v.val + q.val) % c i.succ.succ,
                Nat.mod_lt _ (hc i.succ.succ)⟩ : Fin (c i.succ.succ)) = q := Fin.ext hmod
            rw [hv, hq]; rfl
        _ = a i.castSucc.succ ⟨r.val % c i.castSucc.succ, Nat.mod_lt r.val (hc i.castSucc.succ)⟩ *
              ∑ v : Fin (n i.succ.succ),
                (θ i.succ).W v ⟨r.val / c i.castSucc.succ, Nat.div_lt_of_lt_mul r.isLt⟩ *
                  backpropSensitivities σ σ' θ x δ_out i.succ v := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun v _ => ?_
            have hpull : ∑ q : Fin (c i.succ.succ),
                a i.castSucc.succ ⟨r.val % c i.castSucc.succ, Nat.mod_lt r.val (hc i.castSucc.succ)⟩ *
                  (θ i.succ).W v ⟨r.val / c i.castSucc.succ, Nat.div_lt_of_lt_mul r.isLt⟩ *
                  (a i.succ.succ q * backpropSensitivities σ σ' θ x δ_out i.succ v) =
                (∑ q : Fin (c i.succ.succ), a i.succ.succ q) *
                  (a i.castSucc.succ ⟨r.val % c i.castSucc.succ, Nat.mod_lt r.val (hc i.castSucc.succ)⟩ *
                    ((θ i.succ).W v ⟨r.val / c i.castSucc.succ, Nat.div_lt_of_lt_mul r.isLt⟩ *
                      backpropSensitivities σ σ' θ x δ_out i.succ v)) := by
              rw [Finset.sum_mul]
              exact Finset.sum_congr rfl fun q _ => by ring
            rw [hpull, ha i.succ.succ, one_mul]
    rw [hback]; ring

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

private lemma mixedKroneckerEmbed_grad_norms {L : ℕ} {n : Fin (L + 2) → ℕ}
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

private lemma stageAlloc_sum {L : ℕ} (ℓ : Fin L) {k : ℕ} (_hk : 0 < k)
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

private lemma stageAlloc_sqNorm_eq {L : ℕ} (ℓ : Fin L) {k : ℕ}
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

private lemma stageAlloc_sqNorm_ne {L : ℕ} (ℓ : Fin L) {k : ℕ}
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

private lemma kroneckerEmbed_mlpSgdStep {L : ℕ} {n : Fin (L + 2) → ℕ}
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

/-- **Theorem 1.4 Upgrade (`theorem_1_4_arbitrary_depth_backprop_and_sgd_rates`)**:
Genuine reverse-mode backpropagation and induced finite-step SGD effective-rate scaling across an
arbitrary-depth network `θ : ArbitraryDepthNet n` (`Params n`) lifted at any internal stage
`ℓ : Fin L` by `k` copies with mixing vector `a ∈ 𝒜_k` (`IsCCAlloc a`, `∑ j, a j = 1`,
`τ_k(a) = cancellationTension a = ∑ j, (a j)²`):
1. **Exact forward evaluation preservation** for every activation `σ` and input `x`.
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
