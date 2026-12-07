# `site/paper-chapters/` — 1 Chapter = 1 Page Monograph Edition

Tufte-inspired editorial web monograph for **Diptych Information Geometry: Holonomy–Valley Dynamics of Coherent Fitting**, structured as **1 chapter per page** in the canonical reading order (`1.1 → 3.1 → 3.2 → 2.1 → 1.2 → Closing`).

## Pages
- `index.html`: Monograph overview & chapter directory
- `ch1-multistage.html`: Chapter 1 (`1.1`) — Multistage Structure (`多段性`) & `exp134` specification / `exp136` baseline table
- `ch2-cross-hessian-eos.html`: Chapter 2 (`3.1`) — Cross-Hessian $M$, Edge of Stability (`exp132b`), and $H_\theta$–$M$ Subspace Alignment (`exp137`)
- `ch3-discrete-holonomy.html`: Chapter 3 (`3.2`) — Discrete Holonomy (`fsHHd`), Batch-Distance Scaling (`exp132a`), and Pure Non-Commutativity (`exp136`)
- `ch4-data-geometry.html`: Chapter 4 (`2.1`) — Data-Space Information Geometry $U(x)$ Premises & Counterexamples
- `ch5-coherent-fitting.html`: Chapter 5 (`1.2`) — Kronecker Valleys (`kvRLCT` / `sdVOA`) & Coherent Fitting → Memorization (`exp131`, including `train_acc`-aligned comparison)
- `ch6-consequences.html`: Chapter 6 (Closing) — $S_p$-LMC, DIP, Edible Staleness (`exp115` / `exp125` / `exp133`), and Honest Scope Boundaries

## Rebuild
```bash
python3 site/paper-chapters/builder/build.py
```

All charts and numeric tables are generated directly from synced files on disk (`result.json`, `results/*.jsonl`, `results/*.jsonl.gz`) using Python stdlib only (zero hardcoded experimental numbers, zero schematic data curves for unrun experiments).
