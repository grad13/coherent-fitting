module

public import Paper.Vanilla.Loss

/-!
# Paper.Derived.TwoStageClusterSpec — Layer 2: 2-Stage Cluster-Valley Trajectory Specification

Concrete 2-layer bias-free ReLU hierarchical cluster-valley trajectory specification
(`SampleFollowsHierarchy`, `rhoCrit`, `InReadoutHeavyCone`, and the 4-field
`TwoStageClusterValleySpec` grouping `(hStepSize, hMiniBatch, hInitCone, hDataHierarchy)`
with problem-setting dimension parameters `hd : 4 ≤ d` and `hn : 16 ≤ n`), built on the pure
Layer-0 definitions in `Paper.Vanilla.Model` and `Paper.Vanilla.Loss`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Per-sample hierarchical feature geometry:
`x_i = hierarchyPrototype e α r_id (part i) + ξ_i` with `‖ξ_i‖ ≤ ε_cl`, `⟨ξ_i, e₄⟩ = 0`, and
`y_i = hierarchyLabel (part i)`. -/
def SampleFollowsHierarchy {d n : ℕ}
    (x : Fin n → EuclideanSpace ℝ (Fin d)) (y : Fin n → Fin 3)
    (part : Fin n → Fin 4) (e : Fin 4 → EuclideanSpace ℝ (Fin d))
    (α ε_cl r_id : ℝ) (i : Fin n) : Prop :=
  let ξ := x i - hierarchyPrototype e α r_id (part i)
  y i = hierarchyLabel (part i) ∧ ‖ξ‖ ≤ ε_cl ∧ inner ℝ ξ (e 3) = 0

/-- Closed-form critical mislabeling threshold `ρ_crit` with `c_clean = 1/8` and `L_noisy = r_id`. -/
def rhoCrit (p_min α r_id σ_a σ_w γ₀ : ℝ) : ℝ :=
  ((1 / 8 : ℝ) * p_min * α) / (4 * r_id * (Real.log ((σ_a * σ_w)⁻¹) + γ₀))

/-- Open Readout-Heavy Antisymmetric Cone `C_RH(σ_a, σ_w, R_x)` with positive-cone alignment. -/
def InReadoutHeavyCone (d : ℕ)
    (e : Fin 4 → EuclideanSpace ℝ (Fin d))
    (w₀ : Fin 3 → Fin 2 → EuclideanSpace ℝ (Fin d))
    (a₀ : Fin 3 → Fin 2 → ℝ)
    (R_x σ_a σ_w : ℝ) : Prop :=
  0 < σ_w ∧ σ_w ≤ σ_a / 8 ∧ σ_a * σ_w * R_x ^ 2 ≤ (1 / 32 : ℝ) ∧
  (∀ c : Fin 3, ∀ j : Fin 2,
    (1 / 2 : ℝ) * σ_w ≤ ‖w₀ c j‖ ∧ ‖w₀ c j‖ ≤ σ_w ∧
    (5 / 8 : ℝ) * σ_w ≤ inner ℝ (w₀ c j) (e 2) ∧ inner ℝ (w₀ c j) (e 2) ≤ (7 / 8 : ℝ) * σ_w ∧
    ‖w₀ c j - (inner ℝ (w₀ c j) (e 2)) • e 2‖ ≤ (1 / 4 : ℝ) * σ_w ∧
    (5 / 8 : ℝ) * σ_a ≤ |a₀ c j| ∧ |a₀ c j| ≤ σ_a) ∧
  (∀ c : Fin 3,
    0 < a₀ c 0 ∧ a₀ c 1 < 0 ∧
    (a₀ c 0 + a₀ c 1) ^ 2 ≤ (1 / 8 : ℝ) * (a₀ c 0 ^ 2 + a₀ c 1 ^ 2))

/-- **2-Stage Hierarchical Cluster-Valley Trajectory Specification (`TwoStageClusterValleySpec`)**:
Parameterized by ambient dimension `hd : 4 ≤ d` and finite pool size `hn : 16 ≤ n`, and organized
into 4 clean structural fields aligned 1:1 with `(A1, A2, A3, A4)`:
1. `hStepSize` — non-catapult finite step size (`0 < η`, `η σ_a² R_x² < 1`);
2. `hMiniBatch` — non-trivial sub-quarter mini-batch regime (`1 ≤ m_b ≤ n / 4`);
3. `hInitCone` — open readout-heavy antisymmetric cone initialization (`InReadoutHeavyCone`);
4. `hDataHierarchy` — balanced clean strata, orthonormal frame, hierarchical cluster decomposition,
   and sub-critical mislabeling rate (`0 < ρ < ρ_crit`, `ρ ≤ p_min / 8`). -/
structure TwoStageClusterValleySpec
    (d n m_b : ℕ) (_hd : 4 ≤ d) (_hn : 16 ≤ n)
    (x : Fin n → EuclideanSpace ℝ (Fin d))
    (y : Fin n → Fin 3)
    (part : Fin n → Fin 4)
    (e : Fin 4 → EuclideanSpace ℝ (Fin d))
    (w₀ : Fin 3 → Fin 2 → EuclideanSpace ℝ (Fin d))
    (a₀ : Fin 3 → Fin 2 → ℝ)
    (R_x α ε_cl r_id γ₀ σ_a σ_w η : ℝ) : Prop where
  /-- (1) Non-catapult finite step size `0 < η` with `η σ_a² R_x² < 1`. -/
  hStepSize : 0 < η ∧ η * σ_a ^ 2 * R_x ^ 2 < 1
  /-- (2) Non-trivial sub-quarter mini-batch size `1 ≤ m_b ≤ n / 4`. -/
  hMiniBatch : 1 ≤ m_b ∧ m_b ≤ n / 4
  /-- (3) Open Readout-Heavy Antisymmetric Cone initialization. -/
  hInitCone : InReadoutHeavyCone d e w₀ a₀ R_x σ_a σ_w
  /-- (4) Balanced clean classes, orthonormal feature/noise frame, hierarchical sample geometry,
  and sub-critical mislabeling fraction. -/
  hDataHierarchy :
    ((1 / 6 : ℝ) ≤ pMin n part ∧ classCount n part 1 = classCount n part 2) ∧
    IsOrthonormalFrame e ∧
    (1 ≤ R_x ∧ 0 < α ∧ α ≤ (1 / 4 : ℝ) ∧
      0 ≤ ε_cl ∧ ε_cl ≤ α / 32 ∧
      0 < r_id ∧ r_id ≤ α / 8) ∧
    (∀ i : Fin n, ‖x i‖ ≤ R_x ∧ SampleFollowsHierarchy x y part e α ε_cl r_id i) ∧
    (1 ≤ γ₀ ∧
      0 < noiseRate n part ∧
      noiseRate n part < rhoCrit (pMin n part) α r_id σ_a σ_w γ₀ ∧
      noiseRate n part ≤ pMin n part / 8)

end
end
end Paper.CoherentFitting
