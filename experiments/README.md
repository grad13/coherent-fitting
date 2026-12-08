# `publish/00-coherent/experiments/` — Zero-Weight-Decay 3-Part Empirical Suite

Every experiment in Series Paper 00 (`publish/00-coherent/manifest.json`) strictly satisfies the **Mandatory 3-Part Experiment Standard**:

1. **Configuration YAML (`settings/{dd}-{expID}-{slug}.yaml`)**: Cleanly separates model architectures, depths/widths, activations (`ReLU` / `tanh`), datasets (`2*x - 1`, zero global statistics), optimizer/LR/batch size (`wd = 0.0, momentum = 0.0`), random seeds, and Google Drive natural resume policy.
2. **Self-Contained Colab Runner Notebook (`colab/{expID}_colab.ipynb`)**: Bundles the YAML config and standalone metric-tracking code with one-click execution (`RUN_MODE = "smoke"` or `"full"`), automatic Google Drive pre-hydration, natural resume without overwriting existing data, and 60s periodic + final Drive sync.
3. **Inescapable Experiment Intent & Falsifiability Specification (`intent:`)**: Explicitly states the experiment's **Positioning**, **Null Hypothesis ($H_0$)**, **Falsifiable Prediction ($H_1$)**, and **Explicit Rejection Criterion** in both the YAML and Cell 1 of the Colab Notebook.

| # | Config YAML (`settings/`) | Colab Notebook (`colab/`) | Section | Focus & Falsifiable Test (`wd=0`, zero ResNet/BN/GN/RMSNorm) |
|---|---|---|---|---|
| `01` | `01-exp139-cc-fiber-tau-eos.yaml` | `exp139_colab.ipynb` | Sec. 2.1 | Same-function CC-fiber $\tau_2(a)$ slope-1 curvature scaling & EoS contraction vs. invariance null $H_0$ |
| `02` | `02-exp140-emergent-tau-natural-sgd.yaml` | `exp140_colab.ipynb` | Sec. 2.1 | Emergent $\tau_2 \to 1/2$ pinching from Gaussian init vs. isotropic $\tau_2 \approx 1.0$ null $H_0$ |
| `03` | `03-exp137-hessian-cross-hessian-lockon.yaml` | `exp137_colab.ipynb` | Sec. 2.2 | Zero-WD $v_1(H_\theta)$–$u_1(M)$ principal-subspace lock-on & 2D-FFT isotropic null |
| `04` | `04-exp136-cross-arch-data-opt-holonomy.yaml` | `exp136_colab.ipynb` | Sec. 2.2 | Zero-WD non-ResNet (`FNN`, `PlainCNN`, `ViT`) $(H_\theta, M)$ EoS horizontal glide & 5-rung holonomy ($S_2 \ge S_3$) |
| `05` | `05-exp142-fixed-laplacian-label-coarsening.yaml` | `exp142_colab.ipynb` | Sec. 2.3 | Fixed-$L_U$ multiscale normalized Dirichlet energy $\widehat{\mathcal{E}}_U(Y)$ vs. cardinality-only null $H_0$ |
| `06` | `06-exp143-clean-capacity-coherent-to-memorisation.yaml` | `exp143_colab.ipynb` | Sec. 2.4 | 5-seed capacity $\times N_{\mathrm{train}} \times$ label-noise two-timescale window & width-invariant $\sigma_1(M)$ |
| `07` | `07-exp144-two-law-tau-holonomy-e2e.yaml` | `exp144_colab.ipynb` | Sec. 2.4 | 5-seed 3-level CIFAR-100 coarse-to-fine wavefront + norm-matched squared-loss & small-$\eta$ converses |
| `08` | `08-exp147-wd0-single-vs-minibatch-commutator.yaml` | `exp147_colab.ipynb` | Sec. 2.2 | 5-seed zero-WD single-example ($|B|=1$) vs. mini-batch ($|B|=64$) commutator variance-cancellation law |
| `09` | `09-exp148-sample-size-overfit-trend-5seed.yaml` | `exp148_colab.ipynb` | Sec. 2.4 | 5-seed `ReLU` & `tanh` sample-size sweep $N_{\mathrm{train}} \in \{500,1000,2000,4000\}$ overfit trend & `M_stable_rank` width crossover |
| `10` | `10-exp151-unbiased-hutchinson-stablerank-and-power-w1-bridge.yaml` | `exp151_colab.ipynb` | Secs. 2.1–2.4 | Unbiased Hutchinson $\mathrm{stableRank}(M)$, exact sample-Gram $V_{\mathrm{sample}}$, 14-step power $w_1(M)$ & top-5% $\tau_2$ bridge |
| `11` | `11-exp149-5seed-fulldata-large-bridge-eos-holonomy.yaml` | `exp149_colab.ipynb` | Secs. 2.2 & 2.4 | 5-seed full-dataset `ReLU` & `tanh` large-model Bridge upgrade (125 active runs: joint EoS glide, lock-on, & 5-rung holonomy) |
| `12` | `12-exp150-5seed-fulldata-plaincnn6-relu-subeos-bridge.yaml` | `exp150_colab.ipynb` | Secs. 2.2 & 2.4 | 5-seed full-dataset sub-EoS `PlainCNN6_relu` companion ($\eta = 0.01$, $0/20$ diverged, lock-on & 5-rung holonomy) |

*(Single-stream gradient staleness and asynchronous swarm experiments live in Series Paper 01 under `publish/01-asgd/experiments/`.)*

## Rebuild & Audit Commands

```bash
python3 publish/00-coherent/scripts/sync.py
python3 publish/00-coherent/scripts/build_colab.py --github-repo grad13/coherent-fitting
python3 publish/00-coherent/scripts/build.py --build-only
python3 publish/00-coherent/scripts/verify.py --write-checklist
```
