# `site/paper-chapters/` — 1 Chapter = 1 Page Monograph Edition

Tufte-inspired editorial web monograph for **Why Does Deep Learning Generalize? Coherent Fitting**, structured as **1 chapter per page** (8 HTML pages covering Chapters 1–5, the Lean 4 Proof Explorer, and the Experiments & Colab Hub across the 7 zero-WD suites `exp136`, `exp137`, `exp139`, `exp140`, `exp142`, `exp143`, `exp144`).

## Pages
- `index.html`: Monograph overview & chapter dependency DAG (`Leitfaden`)
- `ch1-multistage.html`: Chapter 1 — Kronecker Structure & Cancellation Tension (`exp139`, `exp140`)
- `ch2-cross-hessian-eos.html`: Chapter 2 — The Cross-Hessian $M$, Edge of Stability (`exp136` PlainCNN), and $H_\theta$–$M$ Subspace Lock-On (`exp137`)
- `ch3-discrete-holonomy.html`: Chapter 3 — Discrete Holonomy, Helmholtz–Hodge Curl, and 5-Rung Separation (`exp136`, `FNN`/`PlainCNN`/`ViT`)
- `ch4-data-geometry.html`: Chapter 4 — Data-Space Laplacian $\mathcal{L}_U$, Label Bundling, and Kron Hierarchy (`exp142`)
- `ch5-coherent-fitting.html`: Chapter 5 — Coherent Fitting Process (Two Laws of $\tau_k$, Five Sharp Converses, `exp143` 5-seed capacity sweep, `exp144`)
- `lean.html`: Standalone Lean 4 / Mathlib `v4.35.0` Proof Explorer (`0 sorry`)
- `experiments.html`: Master Registry, 5-color disk-backed SVG plots, and Google Colab Notebooks

## Rebuild
```bash
python3 site/paper-chapters/builder/build.py
```

All charts and numeric tables are generated directly from synced files on disk (`result.json`, `results/*.jsonl`, `results/*.jsonl.gz`) using Python stdlib only.
