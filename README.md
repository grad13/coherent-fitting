# Why Does Deep Learning Generalize? Coherent Fitting

[![Lean 4 Proofs Verified (0 sorry)](https://github.com/grad13/coherent-fitting/actions/workflows/lean_ci.yml/badge.svg)](https://github.com/grad13/coherent-fitting/actions/workflows/lean_ci.yml) [![Companion Site & Colab Suite Verified](https://github.com/grad13/coherent-fitting/actions/workflows/companion_ci.yml/badge.svg)](https://github.com/grad13/coherent-fitting/actions/workflows/companion_ci.yml)

**Author**: **Takuo Hamaguchi** (*Independent Researcher*, 2026)

- **Compiled Paper PDF**: [`paper/main.pdf`](paper/main.pdf)
- **Companion Website**: [https://grad13.github.io/coherent-fitting/](https://grad13.github.io/coherent-fitting/) (built into [`docs/`](docs/index.html))
- **Standalone Lean 4 Formalization (Mathlib `v4.35.0`, `0 sorry`)**: [`lean/`](lean/)
- **3-Part Falsifiable Empirical Suite**: [`experiments/`](experiments/)

---

## Abstract

Why do deep learning models memorize $100\%$ random labels yet generalize on structured data? How do they avoid overfitting? We find a *ratchet mechanism* in which *Cancellation Tension* forces models to progress from simple, shared features to finer ones ahead of memorization — whereas random labels offer no shared features and jump straight to memorization. We call this process *coherent fitting*. To establish it, we begin with an inherent *Kronecker structure* that stratifies neural networks into nested *stages*, along which Cancellation Tension gates effective capacity regardless of width. To connect these stages to mild data assumptions that hold broadly in practice, we introduce two *bridges* between model and data: the *Cross-Hessian* and *discrete holonomy*. Together, they show how SGD pinches Cancellation Tension early in training and cross-entropy loss releases it stage by stage. Remarkably, none of these results rely on idealized assumptions such as infinite-width limits, continuous-time approximations, or weight decay, and all main theorems are machine-checked in Lean 4.

---

## 1. Standalone Lean 4 Verification (`0 sorry`)

```bash
cd lean
lake exe cache get
LEAN_NUM_THREADS=1 lake --fail-fast build Paper
```

---

## 2. 3-Part Falsifiable Empirical Suite (`experiments/`)

| Exp | Section | Focus | Config YAML | Colab Notebook | Script | Result |
|---|---|---|---|---|---|---|
| `exp139` | Section 2.1 | Same-Function CC-Fiber Cancellation Tension tau_2(a) Scaling & EoS Contraction | [`01-exp139-cc-fiber-tau-eos.yaml`](experiments/settings/01-exp139-cc-fiber-tau-eos.yaml) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp139_colab.ipynb) | [`exp139_cancellation_tension_eos_phase_transition.py`](experiments/scripts/exp139_cancellation_tension_eos_phase_transition.py) | [`result.json`](experiments/results/exp139/result.json) |
| `exp140` | Sections 2.1 & 2.4 | Emergent Cancellation Tension Pinching from Standard Gaussian Initialization | [`02-exp140-emergent-tau-natural-sgd.yaml`](experiments/settings/02-exp140-emergent-tau-natural-sgd.yaml) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp140_colab.ipynb) | [`exp140_emergent_cancellation_tension_natural_sgd.py`](experiments/scripts/exp140_emergent_cancellation_tension_natural_sgd.py) | [`result.json`](experiments/results/exp140/result.json) |
| `exp137` | Sections 2.2 & 2.4 | Zero-WD Parameter-Hessian H_theta vs. Cross-Hessian M Lock-On & 2D-FFT Null | [`03-exp137-hessian-cross-hessian-lockon.yaml`](experiments/settings/03-exp137-hessian-cross-hessian-lockon.yaml) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp137_colab.ipynb) | [`run_exp137.py`](experiments/scripts/run_exp137.py) | [`result.json`](experiments/results/exp137/result.json) |
| `exp136` | Section 2.2 | Zero-WD Non-ResNet Joint (H_theta, M) EoS Horizontal Glide & 5-Rung Holonomy | [`04-exp136-cross-arch-data-opt-holonomy.yaml`](experiments/settings/04-exp136-cross-arch-data-opt-holonomy.yaml) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp136_colab.ipynb) | [`run_exp136.py`](experiments/scripts/run_exp136.py) | [`result.json`](experiments/results/exp136/result.json) |
| `exp142` | Section 2.3 | Fixed-Laplacian L_U Multiscale Dirichlet Energy & Label Coarsening | [`05-exp142-fixed-laplacian-label-coarsening.yaml`](experiments/settings/05-exp142-fixed-laplacian-label-coarsening.yaml) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp142_colab.ipynb) | [`exp142_ux_laplacian_hierarchy_label_coarsening.py`](experiments/scripts/exp142_ux_laplacian_hierarchy_label_coarsening.py) | [`result.json`](experiments/results/exp142/result.json) |
| `exp143` | Section 2.4 | 5-Seed Capacity x N_train x Noise Two-Timescale Coherent Window | [`06-exp143-clean-capacity-coherent-to-memorisation.yaml`](experiments/settings/06-exp143-clean-capacity-coherent-to-memorisation.yaml) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp143_colab.ipynb) | [`exp143_clean_capacity_coherent_to_memorisation_5seed.py`](experiments/scripts/exp143_clean_capacity_coherent_to_memorisation_5seed.py) | [`result.json`](experiments/results/exp143/result.json) |
| `exp144` | Section 2.4 | 5-Seed 3-Level CIFAR-100 Wavefront + Squared-Loss & Step-Size Converses | [`07-exp144-two-law-tau-holonomy-e2e.yaml`](experiments/settings/07-exp144-two-law-tau-holonomy-e2e.yaml) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp144_colab.ipynb) | [`exp144_two_law_tau_holonomy_e2e.py`](experiments/scripts/exp144_two_law_tau_holonomy_e2e.py) | [`result.json`](experiments/results/exp144/result.json) |
| `exp147` | Section 2.2 | 5-Seed Zero-WD Single-Example (|B|=1) vs. Mini-Batch (|B|=64) Commutator Law | [`08-exp147-wd0-single-vs-minibatch-commutator.yaml`](experiments/settings/08-exp147-wd0-single-vs-minibatch-commutator.yaml) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp147_colab.ipynb) | [`exp147_wd0_pure_cnn_fnn_single_vs_minibatch_commutator.py`](experiments/scripts/exp147_wd0_pure_cnn_fnn_single_vs_minibatch_commutator.py) | *Running / Queued* |
| `exp148` | Section 2.4 | 5-Seed ReLU & tanh Sample-Size Overfit Trend (N={500..4000}) & M_stable_rank Crossover | [`09-exp148-sample-size-overfit-trend-5seed.yaml`](experiments/settings/09-exp148-sample-size-overfit-trend-5seed.yaml) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp148_colab.ipynb) | [`exp148_sample_size_overfit_trend_5seed.py`](experiments/scripts/exp148_sample_size_overfit_trend_5seed.py) | *Running / Queued* |
| `exp149` | Section 2.2 | 5-Seed Full-Dataset ReLU & tanh Large-Model Bridge (EoS Glide, Lock-On & Holonomy) | [`10-exp149-5seed-fulldata-large-bridge-eos-holonomy.yaml`](experiments/settings/10-exp149-5seed-fulldata-large-bridge-eos-holonomy.yaml) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/grad13/coherent-fitting/blob/main/experiments/colab/exp149_colab.ipynb) | [`exp149_5seed_fulldata_large_bridge_eos_holonomy.py`](experiments/scripts/exp149_5seed_fulldata_large_bridge_eos_holonomy.py) | *Running / Queued* |

---

## Acknowledgments

Written with the assistance of AI agents, whom I gratefully acknowledge; the ideas within spilled from my own thought.

---

## Citation

```bibtex
@article{hamaguchi2026coherent,
  title  = {Why Does Deep Learning Generalize? Coherent Fitting},
  author = {Hamaguchi, Takuo},
  year   = {2026},
  note   = {Manuscript, standalone Lean 4 / Mathlib v4.35.0 formalization (0 sorry), and 3-part Colab reproduction suite}
}
```

---

## License

Dual-licensed under [`LICENSE`](LICENSE): **MIT** for code, Lean 4 formalizations, scripts, and notebooks; **CC-BY-4.0** for manuscript PDF, figures, and companion website prose.
