module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.Calculus.MeanValue
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
public import Mathlib.LinearAlgebra.Matrix.Trace
public import Paper.Math.Kronecker.TensionEoS
import Mathlib.Tactic

namespace Paper.Ch1

open Matrix Paper.Vanilla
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

lemma mixedKroneckerEmbed_activations {L : ℕ} {n : Fin (L + 2) → ℕ}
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

lemma mixedKroneckerEmbed_preactivations {L : ℕ} {n : Fin (L + 2) → ℕ}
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

lemma mixedKroneckerEmbed_sensitivities {L : ℕ} {n : Fin (L + 2) → ℕ}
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

end
end
end Paper.Ch1
