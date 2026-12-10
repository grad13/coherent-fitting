module

public import Paper.Math.Core.Base
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Paper.Math.Bootstrap.ConcreteReLUAndBernstein
import Mathlib.Tactic

/-!
# Chapter 5 (Bridge 5A.5) — Multilayer ReLU Kink Pullback, Dead-Cone Non-Flip, and Near-Kernel Sharpness

Section 11 of Bridge 5A: inductive input-slab pullback across intermediate layers,
dead-cone `0 → 0` non-flip, Kronecker cone collapse, and near-kernel counterexample.
-/

namespace Paper.Math.Bootstrap

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-! ## Section 11: Multilayer ReLU Intermediate-Layer Kink Pullback, Dead-Cone `0 → 0` Non-Flip,
    Kronecker Cone Collapse, & Near-Kernel Sharpness (Gap ③ Closure Without Pushforward Density) -/

/-- **Exact `reluSlope` Flip Characterization & Difference Bound
(`reluSlope_flip_iff_and_abs_le_diff`)**:
Unlike the over-approximating sign-product predicate `z * z_next ≤ 0` (which misclassifies `0 → 0`
as a flip because `0 * 0 = 0 ≤ 0`), an actual gate-slope flip `reluSlope z_next ≠ reluSlope z`
satisfies:
1. `reluSlope z_next ≠ reluSlope z ↔ (0 ≤ z ∧ z_next < 0) ∨ (z < 0 ∧ 0 ≤ z_next)`, and
2. whenever `reluSlope z_next ≠ reluSlope z`, `¬ (z = 0 ∧ z_next = 0)`, `z * z_next ≤ 0`, and
   `|z| ≤ |z_next - z|`. -/
theorem reluSlope_flip_iff_and_abs_le_diff (z z_next : ℝ) :
    (reluSlope z_next ≠ reluSlope z ↔ (0 ≤ z ∧ z_next < 0) ∨ (z < 0 ∧ 0 ≤ z_next)) ∧
    (reluSlope z_next ≠ reluSlope z →
      ¬ (z = 0 ∧ z_next = 0) ∧ z * z_next ≤ 0 ∧ |z| ≤ |z_next - z|) := by
  have hiff : reluSlope z_next ≠ reluSlope z ↔ (0 ≤ z ∧ z_next < 0) ∨ (z < 0 ∧ 0 ≤ z_next) := by
    by_cases hnext : 0 ≤ z_next <;> by_cases hz : 0 ≤ z <;> simp [reluSlope, hnext, hz]
    · exact lt_of_not_ge hz
    · exact lt_of_not_ge hnext
  refine ⟨hiff, fun hflip => ?_⟩
  rcases hiff.mp hflip with ⟨hz_nn, hnext_neg⟩ | ⟨hz_neg, hnext_nn⟩
  · refine ⟨by intro h0; linarith [h0.2], mul_nonpos_of_nonneg_of_nonpos hz_nn hnext_neg.le, ?_⟩
    rw [abs_of_nonneg hz_nn, abs_of_neg (by linarith : z_next - z < 0)]
    linarith
  · refine ⟨by intro h0; linarith [h0.1], mul_nonpos_of_nonpos_of_nonneg hz_neg.le hnext_nn, ?_⟩
    rw [abs_of_neg hz_neg, abs_of_pos (by linarith : 0 < z_next - z)]
    linarith

/-- **Key Discovery A — Exact Dead-Cone `0 → 0` Non-Flip Theorem (Bias-Free, Simultaneous All-Off
Upstream Gates, & Non-Zero-Bias Cases, `dead_cone_zero_to_zero_no_gate_flip`)**:
1. **Bias-free dead / kernel cone**: Whenever `⟨w, h⟩ = 0` and `⟨w_next, h_next⟩ = 0` (in
   particular, whenever `h = 0` and `h_next = 0` on the dead cone `A_{G(x)} x = 0`, or whenever
   `A_{G(x)}ᵀ w = 0` and `A_{G(x)}ᵀ w_next = 0`), `reluSlope ⟨w_next, h_next⟩ = 1 = reluSlope ⟨w, h⟩`
   — literally **zero** gate-slope flip occurs on the dead cone!
2. **Simultaneous multi-layer update on all-off upstream gate cone**: If all layer-`(ℓ-1)` gates at
   input `x` are OFF (`∀ i, reluSlope (z_prev i) = 0`) and unchanged across the step
   (`∀ i, reluSlope (z_prev_next i) = reluSlope (z_prev i)`), then `reluVal (z_prev i) = 0` and
   `reluVal (z_prev_next i) = 0` simultaneously for all `i`, even when all upstream layers update.
3. **Biased ReLU dead cone**: With bias `b` updated to `b_next = b - η * Δb` (`0 ≤ η`), on
   `h = 0` and `h_next = 0`, whenever `η * |Δb| < |b|`, `0 < b * (b - η * Δb)` and
   `reluSlope (⟨w_next, h_next⟩ + (b - η * Δb)) = reluSlope (⟨w, h⟩ + b)` (**zero** gate flip). -/
theorem dead_cone_zero_to_zero_no_gate_flip
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W] :
    (∀ (w w_next h h_next : W),
      inner ℝ w h = 0 → inner ℝ w_next h_next = 0 →
      reluSlope (inner ℝ w_next h_next) = 1 ∧
      reluSlope (inner ℝ w h) = 1 ∧
      reluSlope (inner ℝ w_next h_next) = reluSlope (inner ℝ w h)) ∧
    (∀ {m : ℕ} (z_prev z_prev_next : Fin m → ℝ),
      (∀ i : Fin m, reluSlope (z_prev i) = 0) →
      (∀ i : Fin m, reluSlope (z_prev_next i) = reluSlope (z_prev i)) →
      ∀ i : Fin m, reluVal (z_prev i) = 0 ∧ reluVal (z_prev_next i) = 0) ∧
    (∀ (w w_next h h_next : W) (b Δb η : ℝ),
      0 ≤ η → η * |Δb| < |b| → h = 0 → h_next = 0 →
      0 < b * (b - η * Δb) ∧
      reluSlope (inner ℝ w_next h_next + (b - η * Δb)) = reluSlope (inner ℝ w h + b)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro w w_next h h_next hz0 hz_next0
    rw [hz0, hz_next0]
    unfold reluSlope
    simp
  · intro m z_prev z_prev_next hoff hsame i
    have h0 : reluSlope (z_prev i) = 0 := hoff i
    have hnext0 : reluSlope (z_prev_next i) = 0 := by rw [hsame i, h0]
    have hval_zero : ∀ u : ℝ, reluSlope u = 0 → reluVal u = 0 := by
      intro u hu
      unfold reluSlope at hu
      split_ifs at hu with hge
      · norm_num at hu
      · unfold reluVal relu
        exact max_eq_right (le_of_not_ge hge)
    exact ⟨hval_zero (z_prev i) h0, hval_zero (z_prev_next i) hnext0⟩
  · intro w w_next h h_next b Δb η hη hbias hh hh_next
    rw [hh, hh_next, inner_zero_right, inner_zero_right, zero_add, zero_add]
    have hstep_abs : |η * Δb| < |b| := by
      rwa [abs_mul, abs_of_nonneg hη]
    rcases lt_trichotomy b 0 with hb_neg | rfl | hb_pos
    · rw [abs_of_neg hb_neg] at hstep_abs
      have hbounds := abs_lt.mp hstep_abs
      have hbn_neg : b - η * Δb < 0 := by linarith
      refine ⟨mul_pos_of_neg_of_neg hb_neg hbn_neg, ?_⟩
      have hnb1 : ¬ (0 ≤ b - η * Δb) := not_le_of_gt hbn_neg
      have hnb2 : ¬ (0 ≤ b) := not_le_of_gt hb_neg
      simp [reluSlope, hnb1, hnb2]
    · simp only [abs_zero] at hstep_abs
      exact False.elim (lt_irrefl (0 : ℝ) (lt_of_le_of_lt (abs_nonneg _) hstep_abs))
    · rw [abs_of_pos hb_pos] at hstep_abs
      have hbounds := abs_lt.mp hstep_abs
      have hbn_pos : 0 < b - η * Δb := by linarith
      refine ⟨mul_pos hb_pos hbn_pos, ?_⟩
      simp [reluSlope, hbn_pos.le, hb_pos.le]

/-- **Coherent-Cone Signal Implies Input-Space Pullback Transversality
(`coherent_cone_signal_implies_pullback_transversality`, Discharges `0 < ‖A_Gᵀ w‖` from A4)**:
Connects `cellwise_coherent_signal_implies_transversality` directly to input-space boundedness
`‖x‖ ≤ R` (**A4**): for any upstream active-cone linear map `A_G : X → W` and transpose
`A_GT : W → X` (`∀ v x, ⟨v, A_G x⟩ = ⟨A_GT v, x⟩`), if cone `G` carries coherent feature alignment
`β_G ≤ |⟨w, A_G x_coh_G⟩|` (`0 < β_G`) at a witness/moment `‖x_coh_G‖ ≤ R` (`0 < R`), then
`β_G / R ≤ ‖A_GT w‖`, `0 < ‖A_GT w‖`, and `A_GT w ≠ 0` automatically! -/
theorem coherent_cone_signal_implies_pullback_transversality
    {W X : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    (A_G : X → W) (A_GT : W → X)
    (hadj : ∀ (v : W) (x : X), inner ℝ v (A_G x) = inner ℝ (A_GT v) x)
    (w : W) (x_coh_G : X) {R β_G : ℝ}
    (hx : ‖x_coh_G‖ ≤ R) (hR : 0 < R)
    (hcoh : β_G ≤ |inner ℝ w (A_G x_coh_G)|) (hβ : 0 < β_G) :
    β_G / R ≤ ‖A_GT w‖ ∧ 0 < ‖A_GT w‖ ∧ A_GT w ≠ 0 := by
  have hadj_neg : inner ℝ w (A_G x_coh_G) = -inner ℝ (A_GT w) (-x_coh_G) := by
    rw [hadj w x_coh_G, inner_neg_right, neg_neg]
  have hx_neg : ‖-x_coh_G‖ ≤ R := by simpa only [norm_neg] using hx
  exact cellwise_coherent_signal_implies_transversality
    w (A_G x_coh_G) (A_GT w) (-x_coh_G) hadj_neg hx_neg hR hcoh hβ

/-- **Weighted Backpropagated Cone Coherent-Gradient Pullback Transversality
(`cellwise_backprop_coherent_gradient_pullback_transversality`)**:
For any cone-conditioned sample weights `p : Fin N → ℝ` (`0 ≤ p s`, `∑ s, p s = 1`), downstream
scalar adjoints `|δ s| ≤ M_adj` (`0 < M_adj`), and inputs `‖x s‖ ≤ R` (`0 < R`), the backpropagated
coherent drive `b_G := -∑ s, (p s * δ s) • A_G (x s)` satisfies `⟨w, b_G⟩ = -⟨A_GT w, μ_G⟩` with
`μ_G := ∑ s, (p s * δ s) • x s` and `‖μ_G‖ ≤ M_adj * R`, so `β_G ≤ |⟨w, b_G⟩|` (`0 < β_G`) forces
`β_G / (M_adj * R) ≤ ‖A_GT w‖` and `A_GT w ≠ 0`. -/
theorem cellwise_backprop_coherent_gradient_pullback_transversality
    {W X : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    {N : ℕ} (A_G : X → W) (A_GT : W → X)
    (hadj : ∀ (v : W) (x : X), inner ℝ v (A_G x) = inner ℝ (A_GT v) x)
    (p δ : Fin N → ℝ) (x : Fin N → X) (w : W)
    {M_adj R β_G : ℝ}
    (hp_nn : ∀ s : Fin N, 0 ≤ p s) (hp_sum : ∑ s : Fin N, p s = 1)
    (hδ : ∀ s : Fin N, |δ s| ≤ M_adj) (hM : 0 < M_adj)
    (hx : ∀ s : Fin N, ‖x s‖ ≤ R) (hR : 0 < R)
    (hcoh : β_G ≤ |inner ℝ w (-∑ s : Fin N, (p s * δ s) • A_G (x s))|)
    (hβ : 0 < β_G) :
    let b_G : W := -∑ s : Fin N, (p s * δ s) • A_G (x s)
    let μ_G : X := ∑ s : Fin N, (p s * δ s) • x s
    inner ℝ w b_G = -inner ℝ (A_GT w) μ_G ∧
    ‖μ_G‖ ≤ M_adj * R ∧
    β_G / (M_adj * R) ≤ ‖A_GT w‖ ∧ 0 < ‖A_GT w‖ ∧ A_GT w ≠ 0 := by
  dsimp only
  set b_G : W := -∑ s : Fin N, (p s * δ s) • A_G (x s)
  set μ_G : X := ∑ s : Fin N, (p s * δ s) • x s
  have hadj_b : inner ℝ w b_G = -inner ℝ (A_GT w) μ_G := by
    dsimp [b_G, μ_G]
    rw [inner_neg_right, inner_sum, inner_sum]
    congr 1
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [inner_smul_right, inner_smul_right, hadj w (x s)]
  have hμ_le : ‖μ_G‖ ≤ M_adj * R := by
    calc
      ‖μ_G‖ ≤ ∑ s : Fin N, ‖(p s * δ s) • x s‖ := norm_sum_le Finset.univ _
      _ = ∑ s : Fin N, p s * (|δ s| * ‖x s‖) := by
          refine Finset.sum_congr rfl fun s _ => ?_
          rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (hp_nn s), mul_assoc]
      _ ≤ ∑ s : Fin N, p s * (M_adj * R) := by
          refine Finset.sum_le_sum fun s _ => ?_
          refine mul_le_mul_of_nonneg_left ?_ (hp_nn s)
          exact mul_le_mul (hδ s) (hx s) (norm_nonneg _) hM.le
      _ = (∑ s : Fin N, p s) * (M_adj * R) := (Finset.sum_mul _ _ _).symm
      _ = M_adj * R := by rw [hp_sum, one_mul]
  have htrans := cellwise_coherent_signal_implies_transversality
    w b_G (A_GT w) μ_G hadj_b hμ_le (mul_pos hM hR) hcoh hβ
  exact ⟨hadj_b, hμ_le, htrans.1, htrans.2.1, htrans.2.2⟩

/-- **Width-Independent Symmetric Gate-Cone Collapse on Kronecker Strata `F_{π_s}`
(`kronecker_symmetric_gate_cone_collapse`)**:
When `m_up` upstream layers of arbitrary widths `W_layer r` are partitioned on `F_{π_s}` into
`q_layer r` symmetric Kronecker blocks (`w r j = w_block r (blockOf r j)` and
`b r j = b_block r (blockOf r j)`):
1. All units in the same block have **identical** `reluSlope` indicators at every input state;
2. Across any finite input/state set `S` (of arbitrary size), layer `r` realizes at most
   `2 ^ (q_layer r)` distinct width-`W_layer r` gate patterns (**independent of width `W_layer r`**);
3. Across all `m_up` upstream layers jointly, `S` realizes at most `2 ^ (∑ r, q_layer r)` distinct
   multi-layer gate patterns (**completely independent of all ambient widths `W_layer r`**). -/
theorem kronecker_symmetric_gate_cone_collapse
    {W : Type*} [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    {m_up : ℕ}
    (W_layer q_layer : Fin m_up → ℕ)
    (blockOf : ∀ r : Fin m_up, Fin (W_layer r) → Fin (q_layer r))
    (w_block : ∀ r : Fin m_up, Fin (q_layer r) → W)
    (b_block : ∀ r : Fin m_up, Fin (q_layer r) → ℝ)
    (w : ∀ r : Fin m_up, Fin (W_layer r) → W)
    (b : ∀ r : Fin m_up, Fin (W_layer r) → ℝ)
    (hw_sym : ∀ (r : Fin m_up) (j : Fin (W_layer r)), w r j = w_block r (blockOf r j))
    (hb_sym : ∀ (r : Fin m_up) (j : Fin (W_layer r)), b r j = b_block r (blockOf r j))
    {ι : Type*} (S : Finset ι) (h_state : ι → Fin m_up → W) :
    (∀ (i : ι) (r : Fin m_up) (j j' : Fin (W_layer r)),
      blockOf r j = blockOf r j' →
      reluSlope (inner ℝ (w r j) (h_state i r) + b r j) =
        reluSlope (inner ℝ (w r j') (h_state i r) + b r j')) ∧
    (∀ r : Fin m_up,
      (S.image (fun i => fun j : Fin (W_layer r) =>
        reluSlope (inner ℝ (w r j) (h_state i r) + b r j))).card ≤ 2 ^ (q_layer r)) ∧
    (S.image (fun i => fun (r : Fin m_up) (j : Fin (W_layer r)) =>
      reluSlope (inner ℝ (w r j) (h_state i r) + b r j))).card ≤
      2 ^ (∑ r : Fin m_up, q_layer r) := by
  have hblk_eq :
      ∀ (i : ι) (r : Fin m_up) (j j' : Fin (W_layer r)),
        blockOf r j = blockOf r j' →
        reluSlope (inner ℝ (w r j) (h_state i r) + b r j) =
          reluSlope (inner ℝ (w r j') (h_state i r) + b r j') := by
    intro i r j j' hblk
    rw [hw_sym r j, hw_sym r j', hb_sym r j, hb_sym r j', hblk]
  have hsingle :
      ∀ r : Fin m_up,
        (S.image (fun i => fun j : Fin (W_layer r) =>
          reluSlope (inner ℝ (w r j) (h_state i r) + b r j))).card ≤ 2 ^ (q_layer r) := by
    intro r
    let lift_r : (Fin (q_layer r) → Bool) → (Fin (W_layer r) → ℝ) :=
      fun P j => if P (blockOf r j) then 1 else 0
    have hsub :
        S.image (fun i => fun j : Fin (W_layer r) =>
          reluSlope (inner ℝ (w r j) (h_state i r) + b r j)) ⊆
          (Finset.univ : Finset (Fin (q_layer r) → Bool)).image lift_r := by
      intro pat hpat
      rcases Finset.mem_image.mp hpat with ⟨i, _, rfl⟩
      refine Finset.mem_image.mpr ⟨fun c =>
        decide (0 ≤ inner ℝ (w_block r c) (h_state i r) + b_block r c), Finset.mem_univ _, ?_⟩
      funext j
      dsimp [lift_r]
      rw [hw_sym r j, hb_sym r j]
      unfold reluSlope
      by_cases hge : 0 ≤ inner ℝ (w_block r (blockOf r j)) (h_state i r) + b_block r (blockOf r j)
      · simp [hge]
      · simp [hge]
    calc
      (S.image (fun i => fun j : Fin (W_layer r) =>
          reluSlope (inner ℝ (w r j) (h_state i r) + b r j))).card
        ≤ ((Finset.univ : Finset (Fin (q_layer r) → Bool)).image lift_r).card :=
            Finset.card_le_card hsub
      _ ≤ (Finset.univ : Finset (Fin (q_layer r) → Bool)).card := Finset.card_image_le
      _ = 2 ^ (q_layer r) := by simp
  have hmulti :
      (S.image (fun i => fun (r : Fin m_up) (j : Fin (W_layer r)) =>
        reluSlope (inner ℝ (w r j) (h_state i r) + b r j))).card ≤
        2 ^ (∑ r : Fin m_up, q_layer r) := by
    let lift_all :
        ((r : Fin m_up) → Fin (q_layer r) → Bool) →
          ((r : Fin m_up) → Fin (W_layer r) → ℝ) :=
      fun P r j => if P r (blockOf r j) then 1 else 0
    have hsub :
        S.image (fun i => fun (r : Fin m_up) (j : Fin (W_layer r)) =>
          reluSlope (inner ℝ (w r j) (h_state i r) + b r j)) ⊆
          (Finset.univ : Finset ((r : Fin m_up) → Fin (q_layer r) → Bool)).image lift_all := by
      intro pat hpat
      rcases Finset.mem_image.mp hpat with ⟨i, _, rfl⟩
      refine Finset.mem_image.mpr ⟨fun r c =>
        decide (0 ≤ inner ℝ (w_block r c) (h_state i r) + b_block r c), Finset.mem_univ _, ?_⟩
      funext r j
      dsimp [lift_all]
      rw [hw_sym r j, hb_sym r j]
      unfold reluSlope
      by_cases hge : 0 ≤ inner ℝ (w_block r (blockOf r j)) (h_state i r) + b_block r (blockOf r j)
      · simp [hge]
      · simp [hge]
    calc
      (S.image (fun i => fun (r : Fin m_up) (j : Fin (W_layer r)) =>
          reluSlope (inner ℝ (w r j) (h_state i r) + b r j))).card
        ≤ ((Finset.univ :
            Finset ((r : Fin m_up) → Fin (q_layer r) → Bool)).image lift_all).card :=
            Finset.card_le_card hsub
      _ ≤ (Finset.univ : Finset ((r : Fin m_up) → Fin (q_layer r) → Bool)).card :=
            Finset.card_image_le
      _ = ∏ r : Fin m_up, 2 ^ (q_layer r) := by simp
      _ = 2 ^ (∑ r : Fin m_up, q_layer r) := Finset.prod_pow_eq_pow_sum Finset.univ q_layer 2
  exact ⟨hblk_eq, hsingle, hmulti⟩

/-- **Key Discovery B — Exact Multilayer Inductive Gate-Flip Input-Slab Pullback Theorem
(`multilayer_relu_inductive_input_slab_pullback`, Zero Pushforward Density Assumption)**:
Bounds the layer-`ℓ` gate-flip probability across any weighted input law `(x i, p i)` on `B_R(0)`
satisfying input-space 1D marginal anti-concentration **A4** (`slabMass u r ≤ 2 * M_dens * r`):
1. **Dead / kernel cones (`G ∉ G_active`, `A_G (x i) = 0`)**: contribute **literally zero** flips
   (`reluSlope (z_next i) = reluSlope (z i)`);
2. **Active cones (`G ∈ G_active`, `0 < ‖A_GT G w‖`)**: pull back directly to a single unit-normal
   1D slab `|⟨(‖A_GT G w‖⁻¹) • A_GT G w, x i⟩| ≤ η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖` in the
   **original input space `X`**;
3. **Total layer-`ℓ` flip probability**: bounded purely by
   `p_flip_upstream + ∑ G ∈ G_active, 2 * M_dens * η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖`
   (and by `p_flip_upstream + ∑ G ∈ G_active, 2 * M_dens * η * (opNorm_A G * ‖Δw‖ * R) / ‖A_GT G w‖`
   under `‖A_GT G Δw‖ ≤ opNorm_A G * ‖Δw‖`). -/
theorem multilayer_relu_inductive_input_slab_pullback
    {W X ι GatePat : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [Fintype ι] [DecidableEq GatePat]
    (p : ι → ℝ) (hp_nn : ∀ i : ι, 0 ≤ p i)
    (x : ι → X) {M_dens R η : ℝ}
    (hM : 0 ≤ M_dens) (hR : 0 ≤ R) (hη : 0 ≤ η)
    (hx_norm : ∀ i : ι, ‖x i‖ ≤ R)
    (hdens : ∀ (u : X) (r : ℝ), ‖u‖ = 1 → 0 ≤ r →
      (∑ i ∈ Finset.univ.filter (fun i : ι => |inner ℝ u (x i)| ≤ r), p i) ≤ 2 * M_dens * r)
    (G_curr G_next : ι → GatePat)
    (G_active : Finset GatePat)
    (A_G : GatePat → X → W) (A_GT : GatePat → W → X)
    (hadj : ∀ G ∈ G_active, ∀ (v : W) (y : X), inner ℝ v (A_G G y) = inner ℝ (A_GT G v) y)
    (w Δw : W) (z z_next : ι → ℝ)
    (hz_cone : ∀ i : ι, G_next i = G_curr i →
      z i = inner ℝ w (A_G (G_curr i) (x i)) ∧
      z_next i = inner ℝ (w - η • Δw) (A_G (G_curr i) (x i)))
    (hdead : ∀ i : ι, G_next i = G_curr i → G_curr i ∉ G_active →
      A_G (G_curr i) (x i) = 0)
    (hactive_pos : ∀ G ∈ G_active, 0 < ‖A_GT G w‖) :
    let p_flip_upstream : ℝ :=
      ∑ i ∈ Finset.univ.filter (fun i : ι => G_next i ≠ G_curr i), p i
    (∀ i : ι, G_next i = G_curr i → G_curr i ∉ G_active →
      reluSlope (z_next i) = reluSlope (z i)) ∧
    (∀ i : ι, ∀ G ∈ G_active, G_curr i = G → G_next i = G →
      reluSlope (z_next i) ≠ reluSlope (z i) →
      |inner ℝ ((‖A_GT G w‖⁻¹) • A_GT G w) (x i)| ≤
        η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖) ∧
    ((∑ i ∈ Finset.univ.filter (fun i : ι => reluSlope (z_next i) ≠ reluSlope (z i)), p i) ≤
      p_flip_upstream +
        ∑ G ∈ G_active, 2 * M_dens * η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖) ∧
    (∀ (opNorm_A : GatePat → ℝ),
      (∀ G ∈ G_active, ‖A_GT G Δw‖ ≤ opNorm_A G * ‖Δw‖) →
      (∑ i ∈ Finset.univ.filter (fun i : ι => reluSlope (z_next i) ≠ reluSlope (z i)), p i) ≤
        p_flip_upstream +
          ∑ G ∈ G_active, 2 * M_dens * η * (opNorm_A G * ‖Δw‖ * R) / ‖A_GT G w‖) := by
  dsimp only
  classical
  have hdead_no_flip :
      ∀ i : ι, G_next i = G_curr i → G_curr i ∉ G_active →
        reluSlope (z_next i) = reluSlope (z i) := by
    intro i hsame hnot_act
    obtain ⟨hz_eq, hzn_eq⟩ := hz_cone i hsame
    have hzero := hdead i hsame hnot_act
    rw [hz_eq, hzn_eq, hzero, inner_zero_right, inner_zero_right]
  have hcone_slab :
      ∀ i : ι, ∀ G ∈ G_active, G_curr i = G → G_next i = G →
        reluSlope (z_next i) ≠ reluSlope (z i) →
        |inner ℝ ((‖A_GT G w‖⁻¹) • A_GT G w) (x i)| ≤
          η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖ := by
    intro i G hG hcurr hnext hflip
    have hsame : G_next i = G_curr i := hnext.trans hcurr.symm
    obtain ⟨hz_eq, hzn_eq⟩ := hz_cone i hsame
    rw [hcurr] at hz_eq hzn_eq
    have hu_pos : 0 < ‖A_GT G w‖ := hactive_pos G hG
    have hz_in : z i = inner ℝ (A_GT G w) (x i) := by
      rw [hz_eq, hadj G hG w (x i)]
    have hdiff_in : z_next i - z i = -η * inner ℝ (A_GT G Δw) (x i) := by
      rw [hzn_eq, hz_eq, inner_sub_left, inner_smul_left, hadj G hG Δw (x i)]
      simp
    have habs_le := ((reluSlope_flip_iff_and_abs_le_diff (z i) (z_next i)).2 hflip).2.2
    rw [hdiff_in, hz_in] at habs_le
    have hstep_bd : |-η * inner ℝ (A_GT G Δw) (x i)| ≤ η * ‖A_GT G Δw‖ * R := by
      rw [abs_mul, abs_neg, abs_of_nonneg hη]
      calc
        η * |inner ℝ (A_GT G Δw) (x i)|
          ≤ η * (‖A_GT G Δw‖ * ‖x i‖) :=
            mul_le_mul_of_nonneg_left (abs_real_inner_le_norm (A_GT G Δw) (x i)) hη
        _ ≤ η * (‖A_GT G Δw‖ * R) :=
            mul_le_mul_of_nonneg_left
              (mul_le_mul_of_nonneg_left (hx_norm i) (norm_nonneg _)) hη
        _ = η * ‖A_GT G Δw‖ * R := by ring
    have hu_bd : |inner ℝ (A_GT G w) (x i)| ≤ η * ‖A_GT G Δw‖ * R := le_trans habs_le hstep_bd
    rw [inner_smul_left]
    simp only [conj_trivial]
    rw [abs_mul, abs_of_nonneg (inv_nonneg.mpr hu_pos.le), inv_mul_eq_div]
    exact div_le_div_of_nonneg_right hu_bd hu_pos.le
  let E_flip : Finset ι :=
    Finset.univ.filter (fun i : ι => reluSlope (z_next i) ≠ reluSlope (z i))
  let E_up : Finset ι :=
    Finset.univ.filter (fun i : ι => G_next i ≠ G_curr i)
  let E_cone : GatePat → Finset ι := fun G =>
    Finset.univ.filter (fun i : ι =>
      G_curr i = G ∧ G_next i = G ∧ reluSlope (z_next i) ≠ reluSlope (z i))
  have hsub_union : E_flip ⊆ E_up ∪ G_active.biUnion E_cone := by
    intro i hi
    rw [Finset.mem_filter] at hi
    by_cases hneq : G_next i ≠ G_curr i
    · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hneq⟩)
    · push Not at hneq
      have hact : G_curr i ∈ G_active := by
        by_contra hnot
        exact hi.2 (hdead_no_flip i hneq hnot)
      refine Finset.mem_union_right _ (Finset.mem_biUnion.mpr ⟨G_curr i, hact, ?_⟩)
      exact Finset.mem_filter.mpr ⟨Finset.mem_univ i, rfl, hneq, hi.2⟩
  have hdisj_up : Disjoint E_up (G_active.biUnion E_cone) := by
    rw [Finset.disjoint_left]
    intro i hup hbi
    rw [Finset.mem_filter] at hup
    rcases Finset.mem_biUnion.mp hbi with ⟨G, _, hGi⟩
    rw [Finset.mem_filter] at hGi
    exact hup.2 (hGi.2.2.1.trans hGi.2.1.symm)
  have hdisj_cones :
      Set.PairwiseDisjoint (G_active : Set GatePat) E_cone := by
    intro G₁ _ G₂ _ hne
    change Disjoint (E_cone G₁) (E_cone G₂)
    rw [Finset.disjoint_left]
    intro i h1 h2
    rw [Finset.mem_filter] at h1 h2
    exact hne (h1.2.1.symm.trans h2.2.1)
  have hcone_mass :
      ∀ G ∈ G_active,
        ∑ i ∈ E_cone G, p i ≤ 2 * M_dens * η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖ := by
    intro G hG
    have hu_pos : 0 < ‖A_GT G w‖ := hactive_pos G hG
    let u_hat : X := (‖A_GT G w‖⁻¹) • A_GT G w
    let r_G : ℝ := η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖
    have hunit : ‖u_hat‖ = 1 := by
      dsimp [u_hat]
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hu_pos.le),
        inv_mul_cancel₀ hu_pos.ne']
    have hr_nn : 0 ≤ r_G :=
      div_nonneg (mul_nonneg (mul_nonneg hη (norm_nonneg _)) hR) hu_pos.le
    have hsub_slab :
        E_cone G ⊆ Finset.univ.filter (fun i : ι => |inner ℝ u_hat (x i)| ≤ r_G) := by
      intro i hi
      rw [Finset.mem_filter] at hi ⊢
      exact ⟨Finset.mem_univ i, hcone_slab i G hG hi.2.1 hi.2.2.1 hi.2.2.2⟩
    calc
      ∑ i ∈ E_cone G, p i
        ≤ ∑ i ∈ Finset.univ.filter (fun i : ι => |inner ℝ u_hat (x i)| ≤ r_G), p i :=
          Finset.sum_le_sum_of_subset_of_nonneg hsub_slab (fun i _ _ => hp_nn i)
      _ ≤ 2 * M_dens * r_G := hdens u_hat r_G hunit hr_nn
      _ = 2 * M_dens * η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖ := by
          dsimp [r_G]
          ring
  have hmain :
      ∑ i ∈ E_flip, p i ≤
        (∑ i ∈ E_up, p i) +
          ∑ G ∈ G_active, 2 * M_dens * η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖ := by
    calc
      ∑ i ∈ E_flip, p i
        ≤ ∑ i ∈ E_up ∪ G_active.biUnion E_cone, p i :=
          Finset.sum_le_sum_of_subset_of_nonneg hsub_union (fun i _ _ => hp_nn i)
      _ = (∑ i ∈ E_up, p i) + ∑ i ∈ G_active.biUnion E_cone, p i :=
          Finset.sum_union hdisj_up
      _ = (∑ i ∈ E_up, p i) + ∑ G ∈ G_active, ∑ i ∈ E_cone G, p i := by
          rw [Finset.sum_biUnion hdisj_cones]
      _ ≤ (∑ i ∈ E_up, p i) +
            ∑ G ∈ G_active, 2 * M_dens * η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖ := by
          have hcs := Finset.sum_le_sum hcone_mass
          linarith
  refine ⟨hdead_no_flip, hcone_slab, hmain, ?_⟩
  intro opNorm_A hop
  have hop_sum :
      ∑ G ∈ G_active, 2 * M_dens * η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖ ≤
        ∑ G ∈ G_active, 2 * M_dens * η * (opNorm_A G * ‖Δw‖ * R) / ‖A_GT G w‖ := by
    refine Finset.sum_le_sum fun G hG => ?_
    have hu_pos : 0 < ‖A_GT G w‖ := hactive_pos G hG
    refine div_le_div_of_nonneg_right ?_ hu_pos.le
    have h1 : ‖A_GT G Δw‖ * R ≤ opNorm_A G * ‖Δw‖ * R :=
      mul_le_mul_of_nonneg_right (hop G hG) hR
    have h2 : (2 * M_dens * η) * (‖A_GT G Δw‖ * R) ≤
        (2 * M_dens * η) * (opNorm_A G * ‖Δw‖ * R) :=
      mul_le_mul_of_nonneg_left h1 (by positivity)
    linarith
  linarith

end
end
end Paper.Math.Bootstrap
