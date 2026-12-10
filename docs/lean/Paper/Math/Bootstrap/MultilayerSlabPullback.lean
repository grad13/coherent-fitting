module

public import Paper.Math.Bootstrap.SlabPullbackCore
import Mathlib.Tactic

/-!
# Chapter 5 — Coherent-Discharged / Simultaneous-Update Multilayer Pullback & Counterexample
-/

namespace Paper.Math.Bootstrap

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Coherent-Signal-Discharged Multilayer Inductive Input-Slab Pullback
(`multilayer_relu_coherent_discharged_input_slab_pullback`)**:
Combines `coherent_cone_signal_implies_pullback_transversality` with
`multilayer_relu_inductive_input_slab_pullback`: whenever each active cone `G ∈ G_active` carries
coherent feature alignment `β_cone G ≤ |⟨w, A_G G (x_coh G)⟩|` (`0 < β_cone G`) for
`‖x_coh G‖ ≤ R` (`0 < R`), `‖A_GT G w‖ ≥ β_cone G / R > 0` is discharged automatically from **A4**,
bounding the layer-`ℓ` gate-flip probability by
`p_flip_upstream + ∑ G ∈ G_active, 2 * M_dens * η * ‖A_GT G Δw‖ * R ^ 2 / β_cone G`. -/
theorem multilayer_relu_coherent_discharged_input_slab_pullback
    {W X ι GatePat : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [Fintype ι] [DecidableEq GatePat]
    (p : ι → ℝ) (hp_nn : ∀ i : ι, 0 ≤ p i)
    (x : ι → X) {M_dens R η : ℝ}
    (hM : 0 ≤ M_dens) (hR : 0 < R) (hη : 0 ≤ η)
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
    (x_coh : GatePat → X) (β_cone : GatePat → ℝ)
    (hx_coh : ∀ G ∈ G_active, ‖x_coh G‖ ≤ R)
    (hβ_pos : ∀ G ∈ G_active, 0 < β_cone G)
    (hcoh : ∀ G ∈ G_active, β_cone G ≤ |inner ℝ w (A_G G (x_coh G))|) :
    let p_flip_upstream : ℝ :=
      ∑ i ∈ Finset.univ.filter (fun i : ι => G_next i ≠ G_curr i), p i
    (∀ G ∈ G_active, β_cone G / R ≤ ‖A_GT G w‖ ∧ 0 < ‖A_GT G w‖) ∧
    ((∑ i ∈ Finset.univ.filter (fun i : ι => reluSlope (z_next i) ≠ reluSlope (z i)), p i) ≤
      p_flip_upstream +
        ∑ G ∈ G_active, 2 * M_dens * η * ‖A_GT G Δw‖ * R ^ 2 / β_cone G) := by
  dsimp only
  have htrans : ∀ G ∈ G_active, β_cone G / R ≤ ‖A_GT G w‖ ∧ 0 < ‖A_GT G w‖ := by
    intro G hG
    have ht := coherent_cone_signal_implies_pullback_transversality
      (A_G G) (A_GT G) (hadj G hG) w (x_coh G) (hx_coh G hG) hR (hcoh G hG) (hβ_pos G hG)
    exact ⟨ht.1, ht.2.1⟩
  have hpull := multilayer_relu_inductive_input_slab_pullback
    p hp_nn x hM hR.le hη hx_norm hdens G_curr G_next G_active A_G A_GT hadj w Δw z z_next
    hz_cone hdead (fun G hG => (htrans G hG).2)
  refine ⟨htrans, ?_⟩
  have hsum_le :
      ∑ G ∈ G_active, 2 * M_dens * η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖ ≤
        ∑ G ∈ G_active, 2 * M_dens * η * ‖A_GT G Δw‖ * R ^ 2 / β_cone G := by
    refine Finset.sum_le_sum fun G hG => ?_
    have hβG : 0 < β_cone G := hβ_pos G hG
    have hdiv_pos : 0 < β_cone G / R := div_pos hβG hR
    have hnum_nn : 0 ≤ 2 * M_dens * η * ‖A_GT G Δw‖ * R := by positivity
    calc
      2 * M_dens * η * ‖A_GT G Δw‖ * R / ‖A_GT G w‖
        ≤ (2 * M_dens * η * ‖A_GT G Δw‖ * R) / (β_cone G / R) :=
          div_le_div_of_nonneg_left hnum_nn hdiv_pos (htrans G hG).1
      _ = 2 * M_dens * η * ‖A_GT G Δw‖ * R ^ 2 / β_cone G := by
          rw [div_div_eq_mul_div]
          ring
  linarith [hpull.2.2.1]

/-- **Simultaneous Multi-Layer SGD Update Generalization of the Input-Slab Pullback
(`multilayer_relu_simultaneous_update_input_slab_pullback`)**:
When all layers `1 .. ℓ` update simultaneously (`A_G` updates to `A_G_next` on fixed-upstream gate
patterns and `w` updates to `w_next`), dead cones (`A_G G (x i) = 0 ∧ A_G_next G (x i) = 0`) still
contribute **zero** flips, and active cones pull back to the single 1D input-space slab of
half-width `‖A_GT_next G w_next - A_GT G w‖ * R / ‖A_GT G w‖`. -/
theorem multilayer_relu_simultaneous_update_input_slab_pullback
    {W X ι GatePat : Type*}
    [NormedAddCommGroup W] [InnerProductSpace ℝ W]
    [NormedAddCommGroup X] [InnerProductSpace ℝ X]
    [Fintype ι] [DecidableEq GatePat]
    (p : ι → ℝ) (hp_nn : ∀ i : ι, 0 ≤ p i)
    (x : ι → X) {M_dens R : ℝ}
    (hR : 0 ≤ R)
    (hx_norm : ∀ i : ι, ‖x i‖ ≤ R)
    (hdens : ∀ (u : X) (r : ℝ), ‖u‖ = 1 → 0 ≤ r →
      (∑ i ∈ Finset.univ.filter (fun i : ι => |inner ℝ u (x i)| ≤ r), p i) ≤ 2 * M_dens * r)
    (G_curr G_next : ι → GatePat)
    (G_active : Finset GatePat)
    (A_G A_G_next : GatePat → X → W)
    (A_GT A_GT_next : GatePat → W → X)
    (hadj : ∀ G ∈ G_active, ∀ (v : W) (y : X), inner ℝ v (A_G G y) = inner ℝ (A_GT G v) y)
    (hadj_next : ∀ G ∈ G_active, ∀ (v : W) (y : X),
      inner ℝ v (A_G_next G y) = inner ℝ (A_GT_next G v) y)
    (w w_next : W) (z z_next : ι → ℝ)
    (hz_cone : ∀ i : ι, G_next i = G_curr i →
      z i = inner ℝ w (A_G (G_curr i) (x i)) ∧
      z_next i = inner ℝ w_next (A_G_next (G_curr i) (x i)))
    (hdead : ∀ i : ι, G_next i = G_curr i → G_curr i ∉ G_active →
      A_G (G_curr i) (x i) = 0 ∧ A_G_next (G_curr i) (x i) = 0)
    (hactive_pos : ∀ G ∈ G_active, 0 < ‖A_GT G w‖) :
    let p_flip_upstream : ℝ :=
      ∑ i ∈ Finset.univ.filter (fun i : ι => G_next i ≠ G_curr i), p i
    (∀ i : ι, G_next i = G_curr i → G_curr i ∉ G_active →
      reluSlope (z_next i) = reluSlope (z i)) ∧
    ((∑ i ∈ Finset.univ.filter (fun i : ι => reluSlope (z_next i) ≠ reluSlope (z i)), p i) ≤
      p_flip_upstream +
        ∑ G ∈ G_active,
          2 * M_dens * ‖A_GT_next G w_next - A_GT G w‖ * R / ‖A_GT G w‖) := by
  dsimp only
  classical
  have hdead_no_flip :
      ∀ i : ι, G_next i = G_curr i → G_curr i ∉ G_active →
        reluSlope (z_next i) = reluSlope (z i) := by
    intro i hsame hnot_act
    obtain ⟨hz_eq, hzn_eq⟩ := hz_cone i hsame
    obtain ⟨h0, h0_next⟩ := hdead i hsame hnot_act
    rw [hz_eq, hzn_eq, h0, h0_next, inner_zero_right, inner_zero_right]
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
        ∑ i ∈ E_cone G, p i ≤
          2 * M_dens * ‖A_GT_next G w_next - A_GT G w‖ * R / ‖A_GT G w‖ := by
    intro G hG
    have hu_pos : 0 < ‖A_GT G w‖ := hactive_pos G hG
    let u_hat : X := (‖A_GT G w‖⁻¹) • A_GT G w
    let r_G : ℝ := ‖A_GT_next G w_next - A_GT G w‖ * R / ‖A_GT G w‖
    have hunit : ‖u_hat‖ = 1 := by
      dsimp [u_hat]
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (inv_nonneg.mpr hu_pos.le),
        inv_mul_cancel₀ hu_pos.ne']
    have hr_nn : 0 ≤ r_G :=
      div_nonneg (mul_nonneg (norm_nonneg _) hR) hu_pos.le
    have hsub_slab :
        E_cone G ⊆ Finset.univ.filter (fun i : ι => |inner ℝ u_hat (x i)| ≤ r_G) := by
      intro i hi
      rw [Finset.mem_filter] at hi ⊢
      refine ⟨Finset.mem_univ i, ?_⟩
      obtain ⟨hcurr, hnext, hflip⟩ := hi.2
      have hsame : G_next i = G_curr i := hnext.trans hcurr.symm
      obtain ⟨hz_eq, hzn_eq⟩ := hz_cone i hsame
      rw [hcurr] at hz_eq hzn_eq
      have hz_in : z i = inner ℝ (A_GT G w) (x i) := by
        rw [hz_eq, hadj G hG w (x i)]
      have hdiff_in : z_next i - z i = inner ℝ (A_GT_next G w_next - A_GT G w) (x i) := by
        rw [hzn_eq, hz_eq, hadj_next G hG w_next (x i), hadj G hG w (x i), ← inner_sub_left]
      have habs_le := ((reluSlope_flip_iff_and_abs_le_diff (z i) (z_next i)).2 hflip).2.2
      rw [hdiff_in, hz_in] at habs_le
      have hcs :
          |inner ℝ (A_GT_next G w_next - A_GT G w) (x i)| ≤
            ‖A_GT_next G w_next - A_GT G w‖ * R :=
        le_trans (abs_real_inner_le_norm _ _)
          (mul_le_mul_of_nonneg_left (hx_norm i) (norm_nonneg _))
      have hu_bd : |inner ℝ (A_GT G w) (x i)| ≤ ‖A_GT_next G w_next - A_GT G w‖ * R :=
        le_trans habs_le hcs
      dsimp [u_hat, r_G]
      rw [inner_smul_left]
      simp only [conj_trivial]
      rw [abs_mul, abs_of_nonneg (inv_nonneg.mpr hu_pos.le), inv_mul_eq_div]
      exact div_le_div_of_nonneg_right hu_bd hu_pos.le
    calc
      ∑ i ∈ E_cone G, p i
        ≤ ∑ i ∈ Finset.univ.filter (fun i : ι => |inner ℝ u_hat (x i)| ≤ r_G), p i :=
          Finset.sum_le_sum_of_subset_of_nonneg hsub_slab (fun i _ _ => hp_nn i)
      _ ≤ 2 * M_dens * r_G := hdens u_hat r_G hunit hr_nn
      _ = 2 * M_dens * ‖A_GT_next G w_next - A_GT G w‖ * R / ‖A_GT G w‖ := by
          dsimp [r_G]
          ring
  refine ⟨hdead_no_flip, ?_⟩
  calc
    ∑ i ∈ E_flip, p i
      ≤ ∑ i ∈ E_up ∪ G_active.biUnion E_cone, p i :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub_union (fun i _ _ => hp_nn i)
    _ = (∑ i ∈ E_up, p i) + ∑ i ∈ G_active.biUnion E_cone, p i :=
        Finset.sum_union hdisj_up
    _ = (∑ i ∈ E_up, p i) + ∑ G ∈ G_active, ∑ i ∈ E_cone G, p i := by
        rw [Finset.sum_biUnion hdisj_cones]
    _ ≤ (∑ i ∈ E_up, p i) +
          ∑ G ∈ G_active,
            2 * M_dens * ‖A_GT_next G w_next - A_GT G w‖ * R / ‖A_GT G w‖ := by
        have hcs := Finset.sum_le_sum hcone_mass
        linarith

/-- **Explicit 2-Layer Near-Kernel Active-Cone Counterexample
(`two_layer_relu_near_kernel_cone_counterexample`, Necessity of `‖A_Gᵀ w‖ ≥ σ_eff > 0`)**:
In a 2-layer bias-free `ReLU` network on `ℝ²` with layer-1 identity weights
`h1 x = (reluVal (x 0), reluVal (x 1))`, unit-norm layer-2 incoming weight
`w_ε = (-ε, √(1 - ε²))` (`‖w_ε‖ = 1`), and unit-norm update `Δw = (-1, 0)` (`‖Δw‖ = 1`),
for **every** `η > 0` and **every** `0 < ε < η` (`ε ≤ 1`):
1. On the active cone `A_G (x₀, x₁) = (x₀, 0)` (`A_Gᵀ = A_G ≠ 0`), `0 < ‖A_G w_ε‖ = ε` is strictly
   positive while `‖w_ε‖ = 1` and `‖A_G Δw‖ = 1`;
2. Every point `x` in the open quadrant `0 < x 0 ∧ x 1 < 0` has unchanged upstream gates `(1, 0)`,
   `h1 x = A_G x ≠ 0`, `z x = -ε * x 0 < 0`, and `z_next x = (η - ε) * x 0 > 0`, so
   `reluSlope (z_next x) = 1 ≠ 0 = reluSlope (z x)` across **100%** of the quadrant;
3. On every `(2 * m) × (2 * m)` uniform midpoint grid in `[-1, 1]²` (`1 ≤ m`), at least a `1 / 4`
   fraction of all grid points flip in 1 step with unchanged upstream gates (independent of how
   small `η > 0` is);
4. Coherent feature alignment on `A_G` necessarily collapses as `|⟨w_ε, A_G x⟩| ≤ ε * R` for all
   `‖x‖ ≤ R`, confirming sharpness of `coherent_cone_signal_implies_pullback_transversality`. -/
theorem two_layer_relu_near_kernel_cone_counterexample
    {η ε : ℝ} (hε_pos : 0 < ε) (hε_lt_η : ε < η) (hε_le1 : ε ≤ 1) :
    let mk2 : ℝ → ℝ → EuclideanSpace ℝ (Fin 2) :=
      fun a b => (WithLp.equiv 2 (Fin 2 → ℝ)).symm (fun i : Fin 2 => if i = 0 then a else b)
    let w_ε : EuclideanSpace ℝ (Fin 2) := mk2 (-ε) (Real.sqrt (1 - ε ^ 2))
    let Δw : EuclideanSpace ℝ (Fin 2) := mk2 (-1) 0
    let A_G : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) := fun x => mk2 (x 0) 0
    let h1 : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
      fun x => mk2 (reluVal (x 0)) (reluVal (x 1))
    let z : EuclideanSpace ℝ (Fin 2) → ℝ := fun x => inner ℝ w_ε (h1 x)
    let z_next : EuclideanSpace ℝ (Fin 2) → ℝ := fun x => inner ℝ (w_ε - η • Δw) (h1 x)
    (∀ v x : EuclideanSpace ℝ (Fin 2), inner ℝ v (A_G x) = inner ℝ (A_G v) x) ∧
    (‖w_ε‖ = 1 ∧ ‖Δw‖ = 1 ∧ ‖A_G w_ε‖ = ε ∧ 0 < ‖A_G w_ε‖ ∧ ‖A_G Δw‖ = 1) ∧
    (∀ x : EuclideanSpace ℝ (Fin 2), 0 < x 0 → x 1 < 0 →
      reluSlope (x 0) = 1 ∧ reluSlope (x 1) = 0 ∧
      h1 x = A_G x ∧ h1 x ≠ 0 ∧
      reluSlope (z x) = 0 ∧ reluSlope (z_next x) = 1 ∧
      reluSlope (z_next x) ≠ reluSlope (z x)) ∧
    (∀ {m : ℕ}, 1 ≤ m →
      let coord : Fin (2 * m) → ℝ :=
        fun k => (2 * ((k : ℕ) : ℝ) + 1 - 2 * (m : ℝ)) / (2 * (m : ℝ))
      let gridPt : Fin (2 * m) × Fin (2 * m) → EuclideanSpace ℝ (Fin 2) :=
        fun pq => mk2 (coord pq.1) (coord pq.2)
      (∀ pq : Fin (2 * m) × Fin (2 * m),
        |(gridPt pq) 0| ≤ 1 ∧ |(gridPt pq) 1| ≤ 1) ∧
      (1 / 4 : ℝ) ≤
        ((Finset.univ.filter (fun pq : Fin (2 * m) × Fin (2 * m) =>
            reluSlope ((gridPt pq) 0) = 1 ∧
            reluSlope ((gridPt pq) 1) = 0 ∧
            reluSlope (z_next (gridPt pq)) ≠ reluSlope (z (gridPt pq)))).card : ℝ) /
          (((2 * m) * (2 * m) : ℕ) : ℝ)) ∧
    (∀ {R : ℝ} (x : EuclideanSpace ℝ (Fin 2)), ‖x‖ ≤ R → |inner ℝ w_ε (A_G x)| ≤ ε * R) := by
  dsimp only
  let mk2 : ℝ → ℝ → EuclideanSpace ℝ (Fin 2) :=
    fun a b => (WithLp.equiv 2 (Fin 2 → ℝ)).symm (fun i : Fin 2 => if i = 0 then a else b)
  have hmk0 : ∀ a b : ℝ, (mk2 a b) 0 = a := fun _ _ => rfl
  have hmk1 : ∀ a b : ℝ, (mk2 a b) 1 = b := fun _ _ => rfl
  let w_ε : EuclideanSpace ℝ (Fin 2) := mk2 (-ε) (Real.sqrt (1 - ε ^ 2))
  let Δw : EuclideanSpace ℝ (Fin 2) := mk2 (-1) 0
  let A_G : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) := fun x => mk2 (x 0) 0
  let h1 : EuclideanSpace ℝ (Fin 2) → EuclideanSpace ℝ (Fin 2) :=
    fun x => mk2 (reluVal (x 0)) (reluVal (x 1))
  let z : EuclideanSpace ℝ (Fin 2) → ℝ := fun x => inner ℝ w_ε (h1 x)
  let z_next : EuclideanSpace ℝ (Fin 2) → ℝ := fun x => inner ℝ (w_ε - η • Δw) (h1 x)
  have hadj_AG : ∀ v x : EuclideanSpace ℝ (Fin 2), inner ℝ v (A_G x) = inner ℝ (A_G v) x := by
    intro v x
    rw [PiLp.inner_apply, PiLp.inner_apply, Fin.sum_univ_two, Fin.sum_univ_two]
    dsimp [A_G, mk2]
    simp
  have h1mε : 0 ≤ 1 - ε ^ 2 := by nlinarith
  have hnorm_mk2 : ∀ a b : ℝ, ‖mk2 a b‖ ^ 2 = a ^ 2 + b ^ 2 := by
    intro a b
    rw [euclid_normSq_eq_sum_sq, Fin.sum_univ_two, hmk0, hmk1]
  have hw_norm : ‖w_ε‖ = 1 := by
    have hsq : ‖w_ε‖ ^ 2 = 1 ^ 2 := by
      dsimp [w_ε]
      rw [hnorm_mk2, Real.sq_sqrt h1mε]
      ring
    nlinarith [norm_nonneg w_ε]
  have hΔ_norm : ‖Δw‖ = 1 := by
    have hsq : ‖Δw‖ ^ 2 = 1 ^ 2 := by
      dsimp [Δw]
      rw [hnorm_mk2]
      ring
    nlinarith [norm_nonneg Δw]
  have hAGw_norm : ‖A_G w_ε‖ = ε := by
    have hsq : ‖A_G w_ε‖ ^ 2 = ε ^ 2 := by
      dsimp [A_G, w_ε]
      rw [hnorm_mk2, hmk0]
      ring
    nlinarith [norm_nonneg (A_G w_ε)]
  have hAGΔ_norm : ‖A_G Δw‖ = 1 := by
    have hsq : ‖A_G Δw‖ ^ 2 = 1 ^ 2 := by
      dsimp [A_G, Δw]
      rw [hnorm_mk2, hmk0]
      ring
    nlinarith [norm_nonneg (A_G Δw)]
  have hquadrant :
      ∀ x : EuclideanSpace ℝ (Fin 2), 0 < x 0 → x 1 < 0 →
        reluSlope (x 0) = 1 ∧ reluSlope (x 1) = 0 ∧
        h1 x = A_G x ∧ h1 x ≠ 0 ∧
        reluSlope (z x) = 0 ∧ reluSlope (z_next x) = 1 ∧
        reluSlope (z_next x) ≠ reluSlope (z x) := by
    intro x hx0 hx1
    have hsl0 : reluSlope (x 0) = 1 := by
      simp [reluSlope, hx0.le]
    have hsl1 : reluSlope (x 1) = 0 := by
      have hnx1 : ¬ (0 ≤ x 1) := not_le_of_gt hx1
      simp [reluSlope, hnx1]
    have hval0 : reluVal (x 0) = x 0 := by
      unfold reluVal relu; exact max_eq_left hx0.le
    have hval1 : reluVal (x 1) = 0 := by
      unfold reluVal relu; exact max_eq_right hx1.le
    have hh1_eq : h1 x = A_G x := by
      ext i
      fin_cases i
      · change reluVal (x 0) = x 0; exact hval0
      · change reluVal (x 1) = 0; exact hval1
    have hh1_ne : h1 x ≠ 0 := by
      intro hzero
      have h0 : (h1 x) 0 = 0 := by rw [hzero]; rfl
      change reluVal (x 0) = 0 at h0
      linarith
    have hz_val : z x = -ε * x 0 := by
      dsimp [z]
      rw [hh1_eq, PiLp.inner_apply, Fin.sum_univ_two]
      dsimp [A_G, w_ε, mk2]
      simp
      ring
    have hzn_val : z_next x = (η - ε) * x 0 := by
      dsimp [z_next]
      rw [hh1_eq, inner_sub_left, inner_smul_left, PiLp.inner_apply, PiLp.inner_apply,
        Fin.sum_univ_two, Fin.sum_univ_two]
      dsimp [A_G, w_ε, Δw, mk2]
      simp
      ring
    have hz_neg : z x < 0 := by
      rw [hz_val]; nlinarith
    have hzn_pos : 0 < z_next x := by
      rw [hzn_val]; exact mul_pos (by linarith) hx0
    have hz_sl : reluSlope (z x) = 0 := by
      have hnz : ¬ (0 ≤ z x) := not_le_of_gt hz_neg
      simp [reluSlope, hnz]
    have hzn_sl : reluSlope (z_next x) = 1 := by
      simp [reluSlope, hzn_pos.le]
    refine ⟨hsl0, hsl1, hh1_eq, hh1_ne, hz_sl, hzn_sl, ?_⟩
    rw [hzn_sl, hz_sl]
    norm_num
  have hgrid :
      ∀ {m : ℕ}, 1 ≤ m →
        let coord : Fin (2 * m) → ℝ :=
          fun k => (2 * ((k : ℕ) : ℝ) + 1 - 2 * (m : ℝ)) / (2 * (m : ℝ))
        let gridPt : Fin (2 * m) × Fin (2 * m) → EuclideanSpace ℝ (Fin 2) :=
          fun pq => mk2 (coord pq.1) (coord pq.2)
        (∀ pq : Fin (2 * m) × Fin (2 * m),
          |(gridPt pq) 0| ≤ 1 ∧ |(gridPt pq) 1| ≤ 1) ∧
        (1 / 4 : ℝ) ≤
          ((Finset.univ.filter (fun pq : Fin (2 * m) × Fin (2 * m) =>
              reluSlope ((gridPt pq) 0) = 1 ∧
              reluSlope ((gridPt pq) 1) = 0 ∧
              reluSlope (z_next (gridPt pq)) ≠ reluSlope (z (gridPt pq)))).card : ℝ) /
            (((2 * m) * (2 * m) : ℕ) : ℝ) := by
    intro m hm
    dsimp only
    let coord : Fin (2 * m) → ℝ :=
      fun k => (2 * ((k : ℕ) : ℝ) + 1 - 2 * (m : ℝ)) / (2 * (m : ℝ))
    let gridPt : Fin (2 * m) × Fin (2 * m) → EuclideanSpace ℝ (Fin 2) :=
      fun pq => mk2 (coord pq.1) (coord pq.2)
    have hm_pos : (0 : ℝ) < (m : ℝ) := by
      exact_mod_cast (lt_of_lt_of_le Nat.zero_lt_one hm)
    have h2m_pos : (0 : ℝ) < 2 * (m : ℝ) := by linarith
    have hcoord_abs : ∀ k : Fin (2 * m), |coord k| ≤ 1 := by
      intro k
      have hk_lt : (k : ℕ) + 1 ≤ 2 * m := Nat.succ_le_of_lt k.isLt
      have hk_real : ((k : ℕ) : ℝ) + 1 ≤ 2 * (m : ℝ) := by exact_mod_cast hk_lt
      have hk_nn : (0 : ℝ) ≤ ((k : ℕ) : ℝ) := Nat.cast_nonneg _
      dsimp [coord]
      rw [abs_div, abs_of_pos h2m_pos, div_le_one h2m_pos, abs_le]
      constructor <;> linarith
    refine ⟨fun pq => ⟨hcoord_abs pq.1, hcoord_abs pq.2⟩, ?_⟩
    let emb : Fin m × Fin m → Fin (2 * m) × Fin (2 * m) := fun ab =>
      (⟨m + (ab.1 : ℕ), by omega⟩, ⟨(ab.2 : ℕ), by omega⟩)
    have hemb_inj : Function.Injective emb := by
      intro ab₁ ab₂ heq
      have h1 : m + (ab₁.1 : ℕ) = m + (ab₂.1 : ℕ) := congrArg (fun p => (p.1 : ℕ)) heq
      have h2 : (ab₁.2 : ℕ) = (ab₂.2 : ℕ) := congrArg (fun p => (p.2 : ℕ)) heq
      ext
      · exact Nat.add_left_cancel h1
      · exact h2
    let Q_sub : Finset (Fin (2 * m) × Fin (2 * m)) :=
      (Finset.univ : Finset (Fin m × Fin m)).image emb
    have hQ_card : Q_sub.card = m * m := by
      rw [Finset.card_image_of_injective _ hemb_inj, Finset.card_univ, Fintype.card_prod,
        Fintype.card_fin]
    have hQ_sub :
        Q_sub ⊆
          Finset.univ.filter (fun pq : Fin (2 * m) × Fin (2 * m) =>
            reluSlope ((gridPt pq) 0) = 1 ∧
            reluSlope ((gridPt pq) 1) = 0 ∧
            reluSlope (z_next (gridPt pq)) ≠ reluSlope (z (gridPt pq))) := by
      intro pq hpq
      rcases Finset.mem_image.mp hpq with ⟨ab, _, rfl⟩
      rw [Finset.mem_filter]
      have hx0_pos : 0 < (gridPt (emb ab)) 0 := by
        change 0 < coord (emb ab).1
        dsimp [coord, emb]
        apply div_pos _ h2m_pos
        have ha_nn : (0 : ℝ) ≤ ((ab.1 : ℕ) : ℝ) := Nat.cast_nonneg _
        push_cast
        linarith
      have hx1_neg : (gridPt (emb ab)) 1 < 0 := by
        change coord (emb ab).2 < 0
        dsimp [coord, emb]
        rw [div_lt_iff₀ h2m_pos, zero_mul]
        have hb_le : (ab.2 : ℕ) + 1 ≤ m := Nat.succ_le_of_lt ab.2.isLt
        have hb_real : ((ab.2 : ℕ) : ℝ) + 1 ≤ (m : ℝ) := by exact_mod_cast hb_le
        linarith
      obtain ⟨hs0, hs1, _, _, _, _, hfl⟩ := hquadrant (gridPt (emb ab)) hx0_pos hx1_neg
      exact ⟨Finset.mem_univ _, hs0, hs1, hfl⟩
    have hcard_le :
        ((m * m : ℕ) : ℝ) ≤
          ((Finset.univ.filter (fun pq : Fin (2 * m) × Fin (2 * m) =>
              reluSlope ((gridPt pq) 0) = 1 ∧
              reluSlope ((gridPt pq) 1) = 0 ∧
              reluSlope (z_next (gridPt pq)) ≠ reluSlope (z (gridPt pq)))).card : ℝ) := by
      rw [← hQ_card]
      exact_mod_cast Finset.card_le_card hQ_sub
    have hden_pos : (0 : ℝ) < (((2 * m) * (2 * m) : ℕ) : ℝ) := by
      push_cast
      nlinarith
    have hquarter : (1 / 4 : ℝ) = ((m * m : ℕ) : ℝ) / (((2 * m) * (2 * m) : ℕ) : ℝ) := by
      push_cast
      field_simp [hm_pos.ne']
      ring
    rw [hquarter]
    exact div_le_div_of_nonneg_right hcard_le hden_pos.le
  have hcoh_collapse :
      ∀ {R : ℝ} (x : EuclideanSpace ℝ (Fin 2)), ‖x‖ ≤ R → |inner ℝ w_ε (A_G x)| ≤ ε * R := by
    intro R x hxR
    rw [hadj_AG w_ε x]
    calc
      |inner ℝ (A_G w_ε) x| ≤ ‖A_G w_ε‖ * ‖x‖ := abs_real_inner_le_norm (A_G w_ε) x
      _ = ε * ‖x‖ := by rw [hAGw_norm]
      _ ≤ ε * R := mul_le_mul_of_nonneg_left hxR hε_pos.le
  exact ⟨hadj_AG, ⟨hw_norm, hΔ_norm, hAGw_norm, by linarith, hAGΔ_norm⟩,
    hquadrant, hgrid, hcoh_collapse⟩

end
end
end Paper.Math.Bootstrap
