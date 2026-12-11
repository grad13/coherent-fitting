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

Why do deep learning models memorize $100\%$ random labels yet generalize on structured data without overfitting? Progress on this question has been obstructed by a methodological habit: passing to tractable limits — infinite width ($m \to \infty$), infinitesimal step size ($\eta \to 0$), or infinite training time ($t \to \infty$) — mathematically erases the exact discrete terms that drive generalization. Analyzing ordinary finite-step mini-batch cross-entropy SGD directly at finite $(\eta, m, n, T)$ without taking limits, we uncover a *ratchet mechanism* in which *Cancellation Tension* forces networks to fit simple, shared structure before finer details ahead of memorization, whereas random labels lack shared signal and jump straight to high-rank memorization. We call this finite-time process *coherent fitting*. An inherent Kronecker symmetry stratifies finite-width networks into nested *stages*, around whose $\delta$-tubular neighborhoods (*stage tubes*) Cancellation Tension gates effective capacity and population generalization independently of width. Two analytical *bridges* couple these model stages to label-free data geometry: the *Cross-Hessian* (the instantaneous data--parameter hinge) and *discrete holonomy* (the finite-$\eta$ non-commuting batch engine). Together, they prove how mini-batch SGD pinches Cancellation Tension near $1/k$ early in training and how cross-entropy saturation ($e^{-\gamma_0}$) releases it notch by notch ahead of $1/n$-diluted noise memorization. The entire discrete framework — from exact backpropagation and kink-free discrete secants to finite-horizon concentration and width-independent tube generalization — is machine-checked in Lean 4 with zero `sorry` under four standing assumptions.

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
