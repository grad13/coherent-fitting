# Why Does Deep Learning Generalize? Coherent Fitting

[![Lean 4 Proofs Verified (0 sorry)](https://github.com/grad13/coherent-fitting/actions/workflows/lean_ci.yml/badge.svg)](https://github.com/grad13/coherent-fitting/actions/workflows/lean_ci.yml) [![Companion Site & Colab Suite Verified](https://github.com/grad13/coherent-fitting/actions/workflows/companion_ci.yml/badge.svg)](https://github.com/grad13/coherent-fitting/actions/workflows/companion_ci.yml)

**Author**: **Takuo Hamaguchi** (*Independent Researcher*, 2026)

> **What does this repository prove?**
> A direct proof answering *"Understanding deep learning requires rethinking generalization"* — in the practical setting.

- **arXiv Preprint**: [arXiv:2612.13660](https://arxiv.org/abs/2612.13660)
- **Compiled Paper PDF**: [`paper/main.pdf`](paper/main.pdf)
- **Companion Website**: [https://grad13.github.io/coherent-fitting/](https://grad13.github.io/coherent-fitting/) (built into [`docs/`](docs/index.html))
- **Standalone Lean 4 Formalization (Mathlib `v4.35.0`, `0 sorry`)**: [`lean/`](lean/)
- **14-Suite Empirical Archive**: [`experiments/`](experiments/)

---

## Abstract

Why do deep learning models memorize $100\%$ random labels yet generalize on structured data? How do they avoid overfitting? We find a *ratchet mechanism* in which *Cancellation Tension* forces models to progress from simple, shared features to finer ones ahead of memorization — whereas random labels offer no shared features and jump straight to memorization. We call this process *coherent fitting*. To establish it, we begin with an inherent Kronecker structure that stratifies neural networks into nested *stages*, along which Cancellation Tension gates effective capacity regardless of width. To connect these stages to mild data assumptions that hold broadly in practice, we introduce two *bridges* between model and data: the *Cross-Hessian* and *discrete holonomy*. Together, they show how SGD pinches Cancellation Tension early in training and cross-entropy loss releases it stage by stage. Focusing on vanilla mini-batch cross-entropy SGD for simplicity, this resolves the rethinking-generalization puzzle directly in a practical setting — without infinite-width limits, continuous-time or SDE approximations, full-batch assumptions, linear or squared-loss surrogates, or synthetic data generators. Beyond this finite setup, the theory is machine-checked in Lean 4 under a point-local stage interface and four standing assumptions.

---

## 1. Standalone Lean 4 Verification (`0 sorry`)

```bash
cd lean
lake exe cache get
LEAN_NUM_THREADS=1 lake --fail-fast build Paper
```

---

## 2. Empirical Verification (`experiments/`)

All 14 reproducible empirical suites (YAML configs, self-contained Google Colab notebooks, standalone scripts, and archived results) are indexed in [`experiments/README.md`](experiments/README.md).

---

## Acknowledgments

The author acknowledges the assistance of AI agents in drafting, experimental implementation, and Lean 4 formalization; all mathematical ideas, theorems, and final verification are the sole responsibility of the author.

---

## Citation

```bibtex
@article{hamaguchi2026coherent,
  title         = {Why Does Deep Learning Generalize? Coherent Fitting},
  author        = {Hamaguchi, Takuo},
  year          = {2026},
  eprint        = {2612.13660},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  note          = {Manuscript, standalone Lean 4 / Mathlib v4.35.0 formalization (0 sorry), and 14-suite Colab reproduction archive}
}
```

---

## License

Dual-licensed under [`LICENSE`](LICENSE): **MIT** for code, Lean 4 formalizations, scripts, and notebooks; **CC-BY-4.0** for manuscript PDF, figures, and companion website prose.
