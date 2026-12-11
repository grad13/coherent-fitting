# Standing Assumption (A2): Distinct Mini-Batch Holonomy & Uniform Sampling

Entrypoint: `DistinctMiniBatch.lean` (**7 fields**, **0 proofs**).

## Structure

- **Fields (7)**:
  - `E₀ : Fin K → Fin arch.p_blk → ℝ`, `hE₀_pos : ∀ s r, 0 < E₀ s r` — positive per-block discrete
    holonomy scale.
  - `ActiveHolonomyPair`, `b₁`, `b₂`, `hb_distinct : ∀ s, b₁ s ≠ b₂ s`, `hb_active` — distinct
    holonomy-active mini-batch pairs per stage (with `2 ≤ setting.data.n_samples` and
    `1 ≤ setting.opt.batchSize` already guaranteed by `VanillaSetting`).
- **Pure `def`**:
  - `A2.E_min s := Finset.univ.inf' ... (A2.E₀ s)` — per-stage block holonomy floor derived
    unconditionally from `arch.hp_blk : 0 < arch.p_blk` (no redundant `E_min` field).

## Dependencies

Depends strictly on Layer 0 (`Paper/Math/VanillaBounds/SubspaceGeometry.lean`). Root of the
acyclic Layer-1 DAG (`A2 → A1 → A3 → A4`).
