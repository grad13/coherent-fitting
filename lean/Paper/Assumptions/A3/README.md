# Standing Assumption (A3): Small Full-Rank Initialization (`t = 0`)

Entrypoint: `SmallFullRankInit.lean` (`extends SmallInitEnvelope, StageSeeds`; **23 fields**,
**0 proofs**), plus standalone witness predicate `FullRankFirstLayer`.

- `SmallInitEnvelope.lean` (18 fields): `r_EoS`, `arch.r_loc θ₀ < r_EoS`, `t = 0` Sub-EoS residence,
  unpinched `t = 0` scale (`lam_w0`), Dinh-invariant initial output margin scale (`0 ≤ κ₀ < arch.γ₀`,
  `hinit_output_scale`), Phase-0 alignment targets (`r_act`, `γ_target`, `γ_warm`), and pure
  `def`s `C_S`, `S_loc`.
- `StageSeeds.lean` (5 fields): unmemorized `t = 0` noisy margin (`m_noisy_of θ₀ < γ_mem`),
  positive transverse symmetry-breaking seeds `0 < δ_init s ≤ s_pos_of s θ₀`, and initial
  `StageCorridor` residence.
