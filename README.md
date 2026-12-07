# Cancellation Tension, Discrete Holonomy, and Coherent Fitting under Finite-Step SGD

[![Lean 4 Proofs Verified (0 sorry)](https://github.com/grad13/coherent-fitting/actions/workflows/lean_ci.yml/badge.svg)](https://github.com/grad13/coherent-fitting/actions/workflows/lean_ci.yml) [![Companion Site & Colab Suite Verified](https://github.com/grad13/coherent-fitting/actions/workflows/companion_ci.yml/badge.svg)](https://github.com/grad13/coherent-fitting/actions/workflows/companion_ci.yml)

**Author**: **Takuo Hamaguchi** (*Independent Researcher*, 2026 · [`takuo-hamaguchi@proof-mining.ai`](mailto:takuo-hamaguchi@proof-mining.ai) · [proof-mining.ai](https://proof-mining.ai/))

- **Paper PDF (39 pp.)**: [`paper/main.pdf`](paper/main.pdf)
- **Interactive Companion Website**: [https://grad13.github.io/coherent-fitting/](https://grad13.github.io/coherent-fitting/) (served directly from [`docs/`](docs/))
- **Standalone Lean 4 Formalization (Mathlib `v4.35.0`, `0 sorry`)**: [`lean/`](lean/) (Interactive browser explorer: [`docs/lean.html`](docs/lean.html))
- **Self-Contained Google Colab Notebooks (zero external clone required)**: [`experiments/colab/`](experiments/colab/)

---

## Abstract

A central open question in deep learning is how over-parameterized neural networks memorize $100%$ random labels yet generalize on structured data without explicit regularization. We address this question in a minimal realistic setting: finite-step mini-batch cross-entropy SGD, without weight decay, infinite-width limits, or continuous-time approximations. Our explanation centers on *Cancellation Tension* $\tau$, a scalar measuring redundant-unit cancellation along function-preserving fibers, which governs a *coherent fitting process* through two coupled laws: (i) small $\tau$ confines trajectories near symmetric Kronecker strata, capping effective capacity independently of network width; (ii) finite-step dynamics initially pin $\tau$ near its minimum and gradually permit larger $\tau$ over training, unlocking finer representations ahead of memorization. To establish this mechanism on hierarchical data densities, we couple the weighted data Laplacian to parameter updates via the Cross-Hessian $M = D_x g_\theta$ (quantifying effective capacity by $\mathrm{stableRank}(M)$) and extract an irreducibly non-conservative *curl* in two-batch SGD commutators via a Helmholtz--Hodge decomposition. Early in training, Edge-of-Stability curvature and finite-step curl tightly pinch $\tau$; as within-valley gradient alignment solves coarse tasks, cross-entropy margin saturation attenuates both curvature and curl, releasing $\tau$ stage by stage — whereas random labels cancel this alignment, leaving only high-rank memorization. As a direct application, the same $\tau$-holonomy geometry predicts maximum tolerable gradient staleness and stage-selective filtering in asynchronous SGD. All main theorems are machine-checked in Lean 4 using only standard axioms.

---

## 1. Standalone Lean 4 Verification (`0 sorry`)

All main theorems, propositions, lemmas, and corollaries in Sections 1–6 and Appendix A are formalized in [`lean/`](lean/) depending **only on Mathlib `v4.35.0`** using standard axioms (`propext`, `Classical.choice`, `Quot.sound`):

```bash
cd lean
lake exe cache get
lake --fail-fast build Paper
```

---

## 2. One-Click Google Colab Reproduction (`experiments/`)

Every notebook in [`experiments/colab/`](experiments/colab/) embeds the complete standalone experiment source code directly inside Cell 3. Open any notebook in Google Colab (select **Runtime → Change runtime type → T4 GPU** and **Runtime → Run all**):
- `RUN_MODE = "smoke"` *(default)* runs the built-in `<10s` zero-download synthetic negative-control verification (`B_1 = B_2 => C = 0`, finite gradients/curvatures, serialization checks).
- `RUN_MODE = "full"` downloads standard `torchvision` datasets (using fixed `2*x - 1` scaling with zero global dataset statistics) and reproduces the full multi-seed benchmark.

| Exp | Paper Section | Description | Colab Notebook | Standalone Script | Audited Summary |
|---|---|---|---|---|---|
| `exp115` | Section 6 / Ch.6 | Adversarial Core-Retreat S_p-LMC vs. Iso-DoF & SWA Controls | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp115_colab.ipynb) | [`exp115_full.py`](experiments/scripts/exp115_full.py) | [`result.json`](experiments/results/exp115/result.json) |
| `exp125` | Section 6 | Async-SGD Edible Staleness & Critical Step-Size Phase Boundary | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp125_colab.ipynb) | [`exp125_full.py`](experiments/scripts/exp125_full.py) | [`result.json`](experiments/results/exp125/result.json) |
| `exp132` | Sections 2–3 | Batch-Distance Discrete Holonomy & Cross-Hessian Edge of Stability | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp132_colab.ipynb) | [`run_exp132.py`](experiments/scripts/run_exp132.py) | [`result.json`](experiments/results/exp132/result.json) |
| `exp133` | Section 6 | Deterministic Critical Batch Size B_crit & Quartic Warmup Scaling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp133_colab.ipynb) | [`exp133_full.py`](experiments/scripts/exp133_full.py) | [`result.json`](experiments/results/exp133/result.json) |
| `exp134` | Section 1 | Power-of-2 vs. Adjacent Prime Width (2^n +/- 1) Null Scaling Test | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp134_colab.ipynb) | [`run_exp134.py`](experiments/scripts/run_exp134.py) | [`result.json`](experiments/results/exp134/result.json) |
| `exp136` | Sections 2–3 | Cross-Architecture / Dataset / Optimizer Baseline & Holonomy Suite (6 Shards) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp136_colab.ipynb) | [`run_exp136.py`](experiments/scripts/run_exp136.py) | [`result.json`](experiments/results/exp136/result.json) |
| `exp137` | Sections 2 & 5 | Parameter-Hessian H_theta vs. Cross-Hessian M Subspace Alignment (962 Snapshots) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp137_colab.ipynb) | [`run_exp137.py`](experiments/scripts/run_exp137.py) | [`result.json`](experiments/results/exp137/result.json) |
| `exp138` | Sections 3 & 5 | Single-Example vs. Mini-Batch Commutator Scaling & Variance | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp138_colab.ipynb) | [`exp138_diptych_single_example_commutator_vs_minibatch.py`](experiments/scripts/exp138_diptych_single_example_commutator_vs_minibatch.py) | *Running* |
| `exp139` | Sections 1 & 5 | Same-Function Cancellation Tension tau_2(a) Scaling & EoS Contraction | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp139_colab.ipynb) | [`exp139_cancellation_tension_eos_phase_transition.py`](experiments/scripts/exp139_cancellation_tension_eos_phase_transition.py) | [`result.json`](experiments/results/exp139/result.json) |
| `exp140` | Sections 1 & 5 | Emergent Cancellation Tension in Naturally Trained Networks | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp140_colab.ipynb) | [`exp140_emergent_cancellation_tension_natural_sgd.py`](experiments/scripts/exp140_emergent_cancellation_tension_natural_sgd.py) | [`result.json`](experiments/results/exp140/result.json) |
| `exp141` | Sections 1 & 6 | Async-SGD 2*tau_2(a) Drift Law & Maximum Tolerable Staleness d_max(a) (540 Runs) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp141_colab.ipynb) | [`exp141_cancellation_tension_async_staleness_margin.py`](experiments/scripts/exp141_cancellation_tension_async_staleness_margin.py) | [`result.json`](experiments/results/exp141/result.json) |
| `exp142` | Section 4 | Fixed-Laplacian Multiscale Dirichlet Energy & Natural vs. Random Label Coarsening | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp142_colab.ipynb) | [`exp142_ux_laplacian_hierarchy_label_coarsening.py`](experiments/scripts/exp142_ux_laplacian_hierarchy_label_coarsening.py) | [`result.json`](experiments/results/exp142/result.json) |
| `exp143` | Section 5 | Clean Capacity Sweep: Coherent Fitting to Memorization (5-Seed) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp143_colab.ipynb) | [`exp143_clean_capacity_coherent_to_memorisation_5seed.py`](experiments/scripts/exp143_clean_capacity_coherent_to_memorisation_5seed.py) | *Running* |
| `exp144` | Section 5 | End-to-End Two-Law Cancellation Tension & Holonomy Converse Ablations | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp144_colab.ipynb) | [`exp144_two_law_tau_holonomy_e2e.py`](experiments/scripts/exp144_two_law_tau_holonomy_e2e.py) | *Running* |

---

## 3. Repository Structure

- [`paper/main.pdf`](paper/main.pdf) — Complete compiled manuscript (39 pages).
- [`lean/`](lean/) — Standalone Lean 4 / Mathlib `v4.35.0` formalization (`Paper.lean`, `Paper/Ch1.lean`–`Paper/Ch6.lean`, `Paper/Ch5Bridge5A`–`5C.lean`, `Paper/Shared.lean`).
- [`experiments/`](experiments/) — Self-contained Colab `.ipynb` notebooks (`colab/`), standalone Python scripts (`scripts/`), and audited JSON summaries (`results/`).
- [`docs/`](docs/) — Static interactive companion website ready for GitHub Pages (`/docs` on `main`), including interactive SVG plots, Lean 4 proof explorer (`docs/lean.html`), PDF, and Colab notebooks.
- [`.github/workflows/lean_ci.yml`](.github/workflows/lean_ci.yml) — Automated GitHub Actions CI verifying `0 sorry`, building `Paper` against Mathlib `v4.35.0`, and running a kernel `Lean.collectAxioms` audit.
- [`.github/workflows/companion_ci.yml`](.github/workflows/companion_ci.yml) — Automated CI verifying internal HTML links across `docs/` and bytecode compilation of all Colab notebooks and Python scripts.
- [`LICENSE`](LICENSE) — Dual MIT License (code, Lean 4 proofs, scripts, notebooks) and CC-BY-4.0 (manuscript PDF, prose, and figures).

---

## Acknowledgments

This paper and companion archive—spanning manuscript preparation, Lean 4 formalization, and experimental software—were developed with heavy assistance from AI agents, to whom I am deeply grateful. At the same time, every core scientific idea in this work originated from, and spilled out of, my own thought.

---

## Citation

```bibtex
@article{hamaguchi2026cancellation,
  title  = {Cancellation Tension, Discrete Holonomy, and Coherent Fitting under Finite-Step SGD},
  author = {Hamaguchi, Takuo},
  year   = {2026},
  note   = {Manuscript (39 pp.), standalone Lean 4 / Mathlib v4.35.0 formalization (0 sorry), and Colab reproduction suite}
}
```

## License

Dual-licensed under [`LICENSE`](LICENSE):
- **MIT License** for all Lean 4 formalizations (`lean/`), Python experiment scripts (`experiments/`), and Colab notebooks.
- **CC-BY-4.0** for the paper manuscript (`paper/main.pdf`), figures, and companion website text (`docs/`).
