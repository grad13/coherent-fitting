# Why Does Deep Learning Generalize? Coherent Fitting

[![Lean 4 Proofs Verified (0 sorry)](https://github.com/grad13/coherent-fitting/actions/workflows/lean_ci.yml/badge.svg)](https://github.com/grad13/coherent-fitting/actions/workflows/lean_ci.yml) [![Experiment & Colab Suite Verified](https://github.com/grad13/coherent-fitting/actions/workflows/companion_ci.yml/badge.svg)](https://github.com/grad13/coherent-fitting/actions/workflows/companion_ci.yml)

**Author**: **Takuo Hamaguchi** (*Independent Researcher*, 2026)

> **What does this repository prove?**
> A direct proof answering *"Understanding deep learning requires rethinking generalization"* — in the practical setting.

- **arXiv Preprint**: [arXiv:2612.13660](https://arxiv.org/abs/2612.13660)
- **Compiled Paper PDF**: [`paper/main.pdf`](paper/main.pdf)
- **Direct Browser PDF & X Share Link**: [`grad13.github.io/coherent-fitting/paper.pdf`](https://grad13.github.io/coherent-fitting/paper.pdf) *(X preview card URL: [`grad13.github.io/coherent-fitting/`](https://grad13.github.io/coherent-fitting/))*
- **Standalone Lean 4 Formalization (Mathlib `v4.35.0`, `0 sorry`)**: [`lean/`](lean/)
- **14-Suite Empirical Archive**: [`experiments/`](experiments/)

<p align="center">
  <a href="paper/main.pdf"><img src="paper/preview/page-01.png" width="24%" alt="Paper page 1"/></a>
  <a href="paper/main.pdf"><img src="paper/preview/page-02.png" width="24%" alt="Paper page 2"/></a>
  <a href="paper/main.pdf"><img src="paper/preview/page-03.png" width="24%" alt="Paper page 3"/></a>
  <a href="paper/main.pdf"><img src="paper/preview/page-04.png" width="24%" alt="Paper page 4"/></a>
</p>
<p align="center"><sub>Click any page preview above to open the full manuscript PDF (<a href="paper/main.pdf"><code>paper/main.pdf</code></a>).</sub></p>

---

## Abstract

Why do deep learning models memorize $100\%$ random labels yet generalize on structured data? How do they avoid overfitting? We find a *ratchet* mechanism that drives models from simple, shared features to finer ones ahead of memorization, paired with *tension cancellation* across redundant units. Progress on this question has been obstructed by three methodological approaches that pass to tractable asymptotic limits, each erasing one side of this finite-regime picture: width $m \to \infty$ either freezes features (NTK) or dissolves discrete unit-copy stages (mean-field), step size $\eta \to 0$ traps redundant parameterizations inside gradient-flow conservation laws, and training time $t \to \infty$ erases the pre-memorization window by eventually fitting noise. Working directly at finite $(\eta, m, n, T)$, we develop a theory of *coherent fitting*: we identify an inherent Kronecker structure that stratifies networks of arbitrary depth into nested *stages*, where *Redundancy Tension* measures excess share dispersion across redundant units. Coupling these stages to structured data through the *Cross-Hessian* and *discrete holonomy* shows how finite-step SGD cancels excess tension while cross-entropy saturation locks in coarse margins and sustains finer-stage learning ahead of memorization. Along a single training trajectory, the network thus fits shared class structure before noise is memorized and transfers positive classification margin to unseen test inputs from the same structure. All main theorems are machine-checked in Lean 4 with zero sorry under four practical and reasonable assumptions only.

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

Dual-licensed under [`LICENSE`](LICENSE): **MIT** for code, Lean 4 formalizations, scripts, and notebooks; **CC-BY-4.0** for manuscript PDF, figures, and documentation.
