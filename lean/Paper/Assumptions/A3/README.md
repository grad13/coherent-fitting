# Standing Assumption (A3): Small Full-Rank Initialization (`t = 0`)

Entrypoint: `SmallFullRankInit.lean` (`extends SmallInitEnvelope, StageSeeds`; **22 fields**,
**0 proofs**).

## Files

| File | Fields | Role |
|---|---:|---|
| `SmallInitEnvelope.lean` | 17 | `r_EoS`, `arch.r_loc θ₀ < r_EoS`, `t = 0` Sub-EoS residence, scalar `t = 0` unpinched scales (`lam_w0`, `E0_init`), Phase-0 alignment targets (`r_act`, `γ_target`, `γ_warm`); defines `C_S` and `S_loc` as pure `def`s |
| `StageSeeds.lean` | 5 | Unmemorized `t = 0` noisy margin (`arch.m_noisy_of θ₀ < arch.γ_mem`), positive transverse symmetry-breaking seeds `0 < δ_init s ≤ arch.s_pos_of s θ₀`, and initial corridor residence `∀ s, arch.StageCorridor s θ₀` |

## Minimization Notes

- The `s_pos_of` oracle is bound directly to the Layer-0 static observable
  `arch.s_pos_of s θ := ‖orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖`.
- `hθ0_corridor : ∀ s, arch.StageCorridor s θ₀` anchors `θ₀` simultaneously in the origin-centered
  macro parameter ball `InParamBall`, every stage tube `InStageTube s`, and every forward-invariant
  cone `InForwardCone s`.
- `C_S := (2 / η) / r_EoS ^ (2 * depth)` and `S_loc θ := C_S * (arch.r_loc θ) ^ (2 * depth)` are
  pure `def`s, so `0 < C_S` and `C_S * r_EoS ^ (2 * depth) = 2 / η` are derived automatically.
