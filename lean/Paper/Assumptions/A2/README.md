# Standing Assumption (A2): Distinct Mini-Batch Holonomy & Uniform Sampling

Entrypoint: `DistinctMiniBatch.lean` (**7 fields**, **0 proofs**).

- `E₀`, `hE₀_pos`: positive per-block discrete holonomy scale.
- `ActiveHolonomyPair`, `b₁`, `b₂`, `hb_distinct`, `hb_active`: distinct holonomy-active mini-batch
  pairs per stage.
- Pure `def` `A2.E_min`: per-stage block holonomy floor across `Fin arch.p_blk`.
