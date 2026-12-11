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

Why do deep learning models memorize $100\%$ random labels yet generalize on structured data? How do they avoid overfitting? We find a ratchet mechanism that forces models to progress from simple, shared features to finer ones ahead of memorization — whereas random labels offer no shared features and jump straight to memorization. We call this process *coherent fitting*. Progress on this question has been obstructed by three methodological approaches that pass to tractable asymptotic limits, removing the exact discrete dynamics that drive this ratchet. Because those dynamics interlock, taking even one limit collapses the chain — width $m \to \infty$ dissolves discrete unit-copy stages, step size $\eta \to 0$ traps hidden-unit cancellation inside gradient-flow conservation laws, and training time $t \to \infty$ destroys the pre-memorization window by eventually fitting noise. Removing all three limits at once, we begin with an inherent Kronecker structure that stratifies networks into nested *stages*, where *Cancellation Tension* measures hidden-unit cancellation. Coupling these stages to structured data through the *Cross-Hessian* and *discrete holonomy* shows how discrete SGD updates compress excess tension while cross-entropy saturation unlocks stages one by one and locks in learned margins ahead of memorization. The paper develops this framework in two coupled parts: Part I establishes stage geometry, tension relaxation, and data-coupled holonomy, while Part II proves single-trajectory multistage learning with non-degenerate witnesses. All main theorems are machine-checked in Lean 4 with zero `sorry` under four practical assumptions.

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
