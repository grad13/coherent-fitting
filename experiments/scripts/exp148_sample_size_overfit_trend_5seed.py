#!/usr/bin/env python3
"""exp148: Sample-Size Overfit Trend & Coherent-to-Memorisation Width-Expansion Crossover (5-Seed, Shardable).

Implements `publish/00-coherent/experiments/settings/09-exp148-sample-size-overfit-trend-5seed.yaml`:
- Matrix (600 runs = 1 dataset x 4 sample sizes x 10 pure models x 3 regimes x 5 seeds):
  * Dataset: `CIFAR10` (`N_TEST = 10000`, fixed `2*x - 1` scaling, ZERO global dataset mean/std/covariance).
  * Sample-size sweep: nested class-balanced `N_TRAINS = [500, 1000, 2000, 4000]`
    (`50/class < 100/class < 200/class < 400/class`).
  * Pure normalization-free, skip-free architectures (runtime-asserted 0 norm layers, 0 residual skips):
    - `PlainCNN3` (`3_conv_plus_linear`): `CNN_relu`, `CNN_tanh` x `widths = [32, 128, 256]` (6 models)
    - `PlainMLP3` (`3_hidden_plus_linear`): `MLP_relu`, `MLP_tanh` x `widths = [256, 512]` (4 models)
  * Regimes: `pure_clean`, `clean_plus_15pct_noise`, `full_random_control`.
  * Horizon & Optimization: `SEEDS = [0, 1, 2, 3, 4]`, `EPOCHS = 160`,
    `PROBE_EPOCHS = [0, 1, 2, 5, 10, 20, 40, 60, 80, 100, 120, 140, 160]`,
    constant-LR plain `SGD(lr=0.06, momentum=0.0, weight_decay=0.0)`, `BATCH_SIZE = 64`.

Falsifiable Hypotheses & Rejection Criteria:
- `H_0` (Null): `M_stable_rank` increases monotonically with model width `W` right from early training,
  OR its width dependence does not change between the coherent fitting phase
  (`clean_subset_acc - noisy_subset_acc >= 0.25`) and the memorization/overfitting phase.
- `H_1` (Prediction & Rejection Rule): During coherent fitting (`clean_subset_acc - noisy_subset_acc >= 0.25`),
  `M_stable_rank` is nearly invariant across width `W`, whereas upon crossing into memorization at small
  `N_train in {500, 1000}` (and along the `(clean_subset_ce, noisy_subset_ce)` phase-plane trajectory
  connecting `N_train in {500, 1000, 2000, 4000}`), `M_stable_rank` expands strongly with width `W`
  while `test_ce` degrades/U-turns. `H_1` is rejected if this regime-dependent width-expansion crossover
  is not observed in BOTH `ReLU` and `tanh`.

Persistence & Natural Resume:
- Self-contained Google Drive pre-hydration (`--drive-results-dir` / `DRIVE_RESULTS_DIR` /
  `/content/drive/MyDrive/10-chamber-results/exp148-sample-size-overfit-trend-5seed`) BEFORE opening streams,
  plus two-level zero-duplicate resume (`checkpoints_exp148*.jsonl` run-level ledger + atomic 10-epoch
  `resume/{safe_key}.pt` with startup crash-orphan JSONL truncation, >=60s & checkpoint-boundary Drive sync,
  and automatic per-run `.pt` deletion upon completion), verified unconditionally inside `run_smoke()`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from npz_store import StructuredNPZStore

# ==============================================================================
# Fixed Experiment Matrix & Hyperparameters (600 runs = 1 x 4 x 10 x 3 x 5)
# ==============================================================================
EXP_ID = "exp148"
EXP_SLUG = "exp148-sample-size-overfit-trend-5seed"
SETTING_ID = "09-exp148-sample-size-overfit-trend-5seed"

DATASETS: list[str] = ["CIFAR10"]
NUM_CLASSES = 10
N_TRAINS: list[int] = [500, 1000, 2000, 4000]
N_TEST = 10000
TRAIN_SUBSET_SEED = 14800
NOISE_FRACTION = 0.15

MODEL_WIDTHS: list[tuple[str, int]] = [
    ("CNN_relu", 32),
    ("CNN_relu", 128),
    ("CNN_relu", 256),
    ("CNN_tanh", 32),
    ("CNN_tanh", 128),
    ("CNN_tanh", 256),
    ("MLP_relu", 256),
    ("MLP_relu", 512),
    ("MLP_tanh", 256),
    ("MLP_tanh", 512),
]
MODEL_WIDTH_TAGS: list[str] = [f"{arch}_w{w}" for arch, w in MODEL_WIDTHS]

REGIMES: list[str] = [
    "pure_clean",
    "clean_plus_15pct_noise",
    "full_random_control",
]
SEEDS: list[int] = [0, 1, 2, 3, 4]

EPOCHS = 160
PROBE_EPOCHS: list[int] = [0, 1, 2, 5, 10, 20, 40, 60, 80, 100, 120, 140, 160]

BATCH_SIZE = 64
LR = 0.06
STRICT_MOMENTUM = 0.0
STRICT_WD = 0.0

CH_BATCH_SIZE = 32
CH_LANCZOS_STEPS = 10
HESSIAN_BATCH_SIZE = 128
HESSIAN_POWER_ITERS = 12
PROBE_BATCH_SIZE = 64
N_COMM_PAIRS = 4
ETA_PROBE = 0.01

RESUME_EVERY = 10
DRIVE_SYNC_INTERVAL_SEC = 60.0
COHERENT_GAP_THRESHOLD = 0.25

H0_STATEMENT = (
    "M_stable_rank increases monotonically with model width W right from early training, "
    "OR its width dependence does not change between the coherent fitting phase "
    "(clean_subset_acc - noisy_subset_acc >= 0.25) and the memorization/overfitting phase."
)
H1_STATEMENT = (
    "During coherent fitting (clean_subset_acc - noisy_subset_acc >= 0.25), M_stable_rank is nearly "
    "invariant across width W, whereas upon crossing into memorization at small N_train in {500, 1000} "
    "(and along the (clean_subset_ce, noisy_subset_ce) phase-plane trajectory connecting "
    "N_train in {500, 1000, 2000, 4000}), M_stable_rank expands strongly with width W while test_ce "
    "degrades/U-turns."
)
REJECTION_CRITERION = (
    "H_1 is rejected if this regime-dependent width-expansion crossover (memorization-phase width ratio "
    "M_stable_rank(W_max)/M_stable_rank(W_min) strictly exceeding coherent-phase width ratio alongside "
    "test_ce U-turn/degradation at N_train in {500, 1000}) is not observed in BOTH ReLU and tanh."
)

CURVE_METRICS: list[str] = [
    "train_ce",
    "test_ce",
    "train_acc",
    "test_acc",
    "clean_subset_ce",
    "noisy_subset_ce",
    "clean_subset_acc",
    "noisy_subset_acc",
    "clean_noisy_acc_gap",
    "memorized_reached",
    "margin_p10",
    "weight_norm",
    "grad_norm",
    "rel_step_norm",
    "diverged",
]

PROBE_ONLY_METRICS: list[str] = [
    "M_sigma1",
    "M_frob_sq",
    "M_stable_rank",
    "M_eff_rank",
    "hessian_lambda_max",
    "eos_ratio",
    "equal_batch_commutator_S0",
    "C_param_norm",
    "C_param_raw",
]

ALL_PROBE_METRICS: list[str] = CURVE_METRICS + PROBE_ONLY_METRICS

DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_DATA_DIR = Path(
    os.environ.get("DATA_DIR", os.environ.get("DATA_ROOT", str(SCRIPT_DIR / "data")))
)
DEFAULT_MYDRIVE_ROOT = Path("/content/drive/MyDrive")

FORBIDDEN_NORM_TYPES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.GroupNorm,
    nn.LayerNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    return obj


# ==============================================================================
# Strictly Sample-Additive Models (Zero Normalization Layers, Zero Residual Skips)
# ==============================================================================
def make_act(act_name: str) -> nn.Module:
    if act_name == "relu":
        return nn.ReLU(inplace=False)
    if act_name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {act_name} (only 'relu' and 'tanh' accepted)")


class PlainCNN3(nn.Module):
    """3-conv + GAP + linear classifier (`3_conv_plus_linear`), zero norm, zero skip."""

    has_residual_skip: bool = False

    def __init__(self, width: int, act: str = "relu", in_ch: int = 3, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.width = width
        self.act_name = act
        self.conv1 = nn.Conv2d(in_ch, width, kernel_size=3, padding=1)
        self.act1 = make_act(act)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(width, 2 * width, kernel_size=3, padding=1)
        self.act2 = make_act(act)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(2 * width, 2 * width, kernel_size=3, padding=1)
        self.act3 = make_act(act)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(2 * width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool1(self.act1(self.conv1(x)))
        h = self.pool2(self.act2(self.conv2(h)))
        h = self.gap(self.act3(self.conv3(h))).flatten(1)
        return self.head(h)


class PlainMLP3(nn.Module):
    """3-hidden-layer + linear classifier (`3_hidden_plus_linear`), zero norm, zero skip."""

    has_residual_skip: bool = False

    def __init__(self, width: int, act: str = "relu", in_dim: int = 3 * 32 * 32, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.width = width
        self.act_name = act
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_dim, width)
        self.act1 = make_act(act)
        self.fc2 = nn.Linear(width, width)
        self.act2 = make_act(act)
        self.fc3 = nn.Linear(width, width)
        self.act3 = make_act(act)
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.flatten(x)
        h = self.act1(self.fc1(h))
        h = self.act2(self.fc2(h))
        h = self.act3(self.fc3(h))
        return self.head(h)


def assert_zero_norm_zero_skip(model: nn.Module) -> None:
    """Enforce zero normalization layers and zero residual skip connections at runtime."""
    assert isinstance(model, (PlainCNN3, PlainMLP3)), f"Unexpected model class: {type(model)}"
    assert getattr(model, "has_residual_skip", True) is False, "Residual skip connections are forbidden"
    rms_cls = getattr(nn, "RMSNorm", None)
    for mod in model.modules():
        assert not isinstance(mod, FORBIDDEN_NORM_TYPES), f"Forbidden normalization module: {type(mod)}"
        if rms_cls is not None:
            assert not isinstance(mod, rms_cls), f"Forbidden RMSNorm module: {type(mod)}"
        cls_lower = type(mod).__name__.lower()
        assert "norm" not in cls_lower, f"Forbidden norm-like module detected: {type(mod).__name__}"


def build_model(
    arch: str,
    width: int,
    in_ch: int = 3,
    img_h: int = 32,
    img_w: int = 32,
    num_classes: int = NUM_CLASSES,
) -> PlainCNN3 | PlainMLP3:
    if arch == "CNN_relu":
        model: PlainCNN3 | PlainMLP3 = PlainCNN3(width=width, act="relu", in_ch=in_ch, num_classes=num_classes)
    elif arch == "CNN_tanh":
        model = PlainCNN3(width=width, act="tanh", in_ch=in_ch, num_classes=num_classes)
    elif arch == "MLP_relu":
        model = PlainMLP3(width=width, act="relu", in_dim=in_ch * img_h * img_w, num_classes=num_classes)
    elif arch == "MLP_tanh":
        model = PlainMLP3(width=width, act="tanh", in_dim=in_ch * img_h * img_w, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}")
    assert_zero_norm_zero_skip(model)
    return model


def build_strict_sgd(params: Any, lr: float = LR) -> torch.optim.SGD:
    opt = torch.optim.SGD(params, lr=lr, momentum=STRICT_MOMENTUM, weight_decay=STRICT_WD)
    for pg in opt.param_groups:
        assert pg["weight_decay"] == 0.0 and pg["momentum"] == 0.0
    return opt


# ==============================================================================
# Nested Class-Balanced CIFAR-10 Loader (N_TRAINS=[500,1000,2000,4000], 2*x - 1)
# ==============================================================================
def build_nested_balanced_order(
    targets: list[int] | np.ndarray,
    n_train_grid: list[int],
    num_classes: int = NUM_CLASSES,
    subset_seed: int = TRAIN_SUBSET_SEED,
) -> list[int]:
    """Build deterministic index order of length `max(n_train_grid)` such that for every
    `n_tr` in `sorted(n_train_grid)`, `order[:n_tr]` has exact `n_tr // num_classes` examples
    per class and is strictly nested (`50/cls < 100/cls < 200/cls < 400/cls`).
    """
    sorted_grid = sorted(n_train_grid)
    rng = random.Random(subset_seed)
    by_class: list[list[int]] = [[] for _ in range(num_classes)]
    for idx, lbl in enumerate(targets):
        by_class[int(lbl)].append(idx)
    for c in range(num_classes):
        rng.shuffle(by_class[c])

    order: list[int] = []
    prev_per_cls = 0
    for n_tr in sorted_grid:
        per_cls = n_tr // num_classes
        assert per_cls * num_classes == n_tr, f"n_tr={n_tr} must be divisible by {num_classes}"
        assert per_cls > prev_per_cls, f"Duplicate or non-increasing n_train tier: {n_tr}"
        tier: list[int] = []
        for c in range(num_classes):
            assert len(by_class[c]) >= per_cls, f"Class {c} has {len(by_class[c])} < {per_cls} examples"
            tier.extend(by_class[c][prev_per_cls:per_cls])
        rng.shuffle(tier)
        order.extend(tier)
        prev_per_cls = per_cls
    assert len(order) == sorted_grid[-1]
    return order


def load_cifar10_nested_pool(
    ds_name: str,
    data_dir: Path,
    device: torch.device,
    n_train_grid: list[int] = N_TRAINS,
    n_test: int = N_TEST,
    subset_seed: int = TRAIN_SUBSET_SEED,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    from torchvision.datasets import CIFAR10

    if ds_name != "CIFAR10":
        raise ValueError(f"exp148 uses CIFAR10 only, got {ds_name}")

    data_dir.mkdir(parents=True, exist_ok=True)
    ds_tr = CIFAR10(root=str(data_dir), train=True, download=True)
    ds_te = CIFAR10(root=str(data_dir), train=False, download=True)

    y_tr_all = np.asarray(ds_tr.targets, dtype=np.int64)
    y_te_all = np.asarray(ds_te.targets, dtype=np.int64)

    nested_idx = np.asarray(
        build_nested_balanced_order(
            targets=y_tr_all,
            n_train_grid=n_train_grid,
            num_classes=NUM_CLASSES,
            subset_seed=subset_seed,
        ),
        dtype=np.int64,
    )
    te_idx = np.arange(min(n_test, len(y_te_all)), dtype=np.int64)

    # Fixed 2*x - 1 scaling on [0, 255] -> [-1, 1] (ZERO global dataset mean/std/covariance)
    x_tr_np = np.asarray(ds_tr.data[nested_idx], dtype=np.float32)
    x_tr_pool = (2.0 * (torch.from_numpy(x_tr_np).permute(0, 3, 1, 2).contiguous() / 255.0) - 1.0).to(device)
    y_tr_pool = torch.from_numpy(y_tr_all[nested_idx]).to(device=device, dtype=torch.long)

    x_te_np = np.asarray(ds_te.data[te_idx], dtype=np.float32)
    x_te = (2.0 * (torch.from_numpy(x_te_np).permute(0, 3, 1, 2).contiguous() / 255.0) - 1.0).to(device)
    y_te = torch.from_numpy(y_te_all[te_idx]).to(device=device, dtype=torch.long)

    return x_tr_pool, y_tr_pool, x_te, y_te, NUM_CLASSES


def make_regime_labels(
    y_clean: torch.Tensor,
    regime: str,
    seed: int,
    num_classes: int = NUM_CLASSES,
    noise_fraction: float = NOISE_FRACTION,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return deterministic `(y_train, is_noisy_mask)` for a specific `(n_train, regime, seed)`."""
    n = int(y_clean.numel())
    y_cpu = y_clean.detach().cpu().numpy().copy()

    if regime == "pure_clean":
        is_noisy = np.zeros(n, dtype=bool)
        return torch.from_numpy(y_cpu).to(y_clean.device), torch.from_numpy(is_noisy).to(y_clean.device)

    if regime == "clean_plus_15pct_noise":
        n_flip = max(1, int(round(noise_fraction * n)))
        rng = np.random.default_rng(148100 + seed * 101 + n * 7)
        flip_idx = rng.choice(n, size=n_flip, replace=False)
        offsets = rng.integers(1, num_classes, size=n_flip, dtype=np.int64)
        y_noisy = y_cpu.copy()
        y_noisy[flip_idx] = (y_cpu[flip_idx] + offsets) % num_classes
        is_noisy = np.zeros(n, dtype=bool)
        is_noisy[flip_idx] = True
        return torch.from_numpy(y_noisy).to(y_clean.device), torch.from_numpy(is_noisy).to(y_clean.device)

    if regime == "full_random_control":
        rng = np.random.default_rng(148500 + seed * 101 + n * 7)
        y_rand = rng.integers(0, num_classes, size=n, dtype=np.int64)
        is_noisy = y_rand != y_cpu
        return torch.from_numpy(y_rand).to(y_clean.device), torch.from_numpy(is_noisy).to(y_clean.device)

    raise ValueError(f"Unknown regime: {regime}")


def check_memorized_now(regime: str, train_acc: float, noisy_subset_acc: float) -> bool:
    """Dynamic memorisation gate: `noisy_subset_acc >= 0.95` on noise15; `train_acc >= 0.99` on clean/random."""
    if regime == "clean_plus_15pct_noise":
        return bool(math.isfinite(noisy_subset_acc) and noisy_subset_acc >= 0.95)
    return bool(math.isfinite(train_acc) and train_acc >= 0.99)


# ==============================================================================
# Phase-Plane Evaluation, Cross-Hessian Lanczos, Exact HVP, and Commutator Probes
# ==============================================================================
def _flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def _set_flat_params(model: nn.Module, vec: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[offset : offset + n].view_as(p))
            offset += n


def _grad_vec(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor | None:
    model.zero_grad(set_to_none=True)
    logits = model(x)
    if not torch.isfinite(logits).all():
        return None
    loss = F.cross_entropy(logits, y)
    if not torch.isfinite(loss):
        return None
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, create_graph=False, allow_unused=True)
    flat = torch.cat(
        [g.detach().reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for g, p in zip(grads, params)]
    )
    if not torch.isfinite(flat).all():
        return None
    return flat


@torch.no_grad()
def eval_split(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    is_noisy: torch.Tensor | None = None,
    regime: str | None = None,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Evaluate full split plus `(clean_subset_ce, noisy_subset_ce)` & `clean_noisy_acc_gap` in one pass."""
    model.eval()
    n = int(x.size(0))
    total_ce = 0.0
    total_ok = 0
    clean_ce_sum, clean_ok, clean_n = 0.0, 0, 0
    noisy_ce_sum, noisy_ok, noisy_n = 0.0, 0, 0
    margins: list[torch.Tensor] = []

    nan_out = {
        "ce": float("nan"),
        "acc": float("nan"),
        "margin_p10": float("nan"),
        "clean_subset_ce": float("nan"),
        "noisy_subset_ce": float("nan"),
        "clean_subset_acc": float("nan"),
        "noisy_subset_acc": float("nan"),
        "clean_noisy_acc_gap": float("nan"),
        "nonfinite": True,
    }

    for i in range(0, n, batch_size):
        xb = x[i : i + batch_size]
        yb = y[i : i + batch_size]
        logits = model(xb)
        if not torch.isfinite(logits).all():
            return nan_out
        per_ce = F.cross_entropy(logits, yb, reduction="none")
        if not torch.isfinite(per_ce).all():
            return nan_out

        total_ce += float(per_ce.sum().item())
        preds = logits.argmax(dim=1)
        correct = preds == yb
        total_ok += int(correct.sum().item())

        if is_noisy is not None:
            nm = is_noisy[i : i + batch_size]
            cm = ~nm
            if cm.any():
                clean_n += int(cm.sum().item())
                clean_ok += int(correct[cm].sum().item())
                clean_ce_sum += float(per_ce[cm].sum().item())
            if nm.any():
                noisy_n += int(nm.sum().item())
                noisy_ok += int(correct[nm].sum().item())
                noisy_ce_sum += float(per_ce[nm].sum().item())

        z_y = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, yb.unsqueeze(1), -1e9)
        margins.append((z_y - masked.max(dim=1).values).cpu())

    all_m = torch.cat(margins)
    p10 = float(torch.quantile(all_m, 0.10).item()) if torch.isfinite(all_m).all() else float("nan")
    acc = total_ok / max(n, 1)
    ce = total_ce / max(n, 1)

    if regime == "pure_clean":
        clean_ce = ce
        noisy_ce = float("nan")
        clean_acc = acc
        noisy_acc = float("nan")
        acc_gap = float("nan")
    elif is_noisy is not None:
        clean_ce = (clean_ce_sum / clean_n) if clean_n > 0 else float("nan")
        noisy_ce = (noisy_ce_sum / noisy_n) if noisy_n > 0 else float("nan")
        clean_acc = (clean_ok / clean_n) if clean_n > 0 else float("nan")
        noisy_acc = (noisy_ok / noisy_n) if noisy_n > 0 else float("nan")
        acc_gap = (clean_acc - noisy_acc) if (math.isfinite(clean_acc) and math.isfinite(noisy_acc)) else float("nan")
    else:
        clean_ce = float("nan")
        noisy_ce = float("nan")
        clean_acc = float("nan")
        noisy_acc = float("nan")
        acc_gap = float("nan")

    return {
        "ce": ce,
        "acc": acc,
        "margin_p10": p10,
        "clean_subset_ce": clean_ce,
        "noisy_subset_ce": noisy_ce,
        "clean_subset_acc": clean_acc,
        "noisy_subset_acc": noisy_acc,
        "clean_noisy_acc_gap": acc_gap,
        "nonfinite": not math.isfinite(ce),
    }


def estimate_cross_hessian_spectrum(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    n_steps: int = CH_LANCZOS_STEPS,
    seed: int = 0,
) -> dict[str, float]:
    """Lanczos on `M^T M` (batch 32, 10 steps) borrowed from `exp144` with dead-ReLU / NaN guards."""
    nan_out = {
        "M_sigma1": float("nan"),
        "M_frob_sq": float("nan"),
        "M_stable_rank": float("nan"),
        "M_eff_rank": float("nan"),
    }
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    x_req = x.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        logits = model(x_req)
        if not torch.isfinite(logits).all():
            model.zero_grad(set_to_none=True)
            return nan_out
        loss = F.cross_entropy(logits, y)
        if not torch.isfinite(loss):
            model.zero_grad(set_to_none=True)
            return nan_out
        g_theta = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
        g_parts = [g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for g, p in zip(g_theta, params)]
        g_flat = torch.cat(g_parts)
        if not torch.isfinite(g_flat).all():
            model.zero_grad(set_to_none=True)
            return nan_out
        if not g_flat.requires_grad:
            model.zero_grad(set_to_none=True)
            return {"M_sigma1": 0.0, "M_frob_sq": 0.0, "M_stable_rank": 1.0, "M_eff_rank": 1.0}

        def apply_mtm(v_x: torch.Tensor) -> torch.Tensor | None:
            u_th = torch.zeros_like(g_flat, requires_grad=True)
            mt_u_tup = torch.autograd.grad(g_flat, x_req, grad_outputs=u_th, create_graph=True, allow_unused=True)
            mt_u = mt_u_tup[0]
            if mt_u is None or not mt_u.requires_grad:
                return torch.zeros_like(x_req)
            dot_vx = (mt_u * v_x).sum()
            m_vx_tup = torch.autograd.grad(dot_vx, u_th, retain_graph=True, allow_unused=True)
            if m_vx_tup[0] is None:
                return torch.zeros_like(x_req)
            m_vx = m_vx_tup[0].detach()
            if not torch.isfinite(m_vx).all():
                return None
            mt_m_tup = torch.autograd.grad(g_flat, x_req, grad_outputs=m_vx, retain_graph=True, allow_unused=True)
            if mt_m_tup[0] is None:
                return torch.zeros_like(x_req)
            out_w = mt_m_tup[0].detach()
            return out_w if torch.isfinite(out_w).all() else None

        gen_cpu = torch.Generator(device="cpu").manual_seed(seed)
        q_prev = torch.zeros_like(x_req)
        q = torch.randn(x_req.shape, generator=gen_cpu, dtype=x_req.dtype).to(x_req.device)
        q = q / (q.norm() + 1e-12)
        alphas: list[float] = []
        betas: list[float] = []
        basis: list[torch.Tensor] = []

        for step in range(n_steps):
            basis.append(q)
            w = apply_mtm(q)
            if w is None:
                model.zero_grad(set_to_none=True)
                return nan_out
            alpha = float((q * w).sum().item())
            if not math.isfinite(alpha):
                model.zero_grad(set_to_none=True)
                return nan_out
            alphas.append(alpha)
            w = w - alpha * q
            if step > 0:
                w = w - betas[-1] * q_prev
            for b in basis:
                w = w - float((w * b).sum().item()) * b
            beta = float(w.norm().item())
            if not math.isfinite(beta) or beta < 1e-12:
                break
            if step < n_steps - 1:
                betas.append(beta)
                q_prev = q
                q = w / beta

    model.zero_grad(set_to_none=True)
    k = len(alphas)
    if k == 0:
        return {"M_sigma1": 0.0, "M_frob_sq": 0.0, "M_stable_rank": 1.0, "M_eff_rank": 1.0}
    t_mat = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        t_mat[i, i] = alphas[i]
        if i < len(betas):
            t_mat[i, i + 1] = betas[i]
            t_mat[i + 1, i] = betas[i]
    eigs = np.maximum(np.linalg.eigvalsh(t_mat), 0.0)
    lam_max = float(np.max(eigs))
    frob_sq = float(np.sum(eigs))
    if lam_max <= 1e-24 or frob_sq <= 1e-24:
        return {"M_sigma1": 0.0, "M_frob_sq": 0.0, "M_stable_rank": 1.0, "M_eff_rank": 1.0}
    sigma1 = math.sqrt(lam_max)
    stable_rank = frob_sq / lam_max
    probs = eigs / frob_sq
    probs = probs[probs > 1e-15]
    eff_rank = float(math.exp(-float(np.sum(probs * np.log(probs)))))
    return {
        "M_sigma1": sigma1,
        "M_frob_sq": frob_sq,
        "M_stable_rank": stable_rank,
        "M_eff_rank": eff_rank,
    }


def estimate_hessian_lambda_max(
    model: nn.Module,
    x_sub: torch.Tensor,
    y_sub: torch.Tensor,
    n_iters: int = HESSIAN_POWER_ITERS,
    seed: int = 0,
) -> float:
    """Exact HVP power iteration for top Hessian eigenvalue of CE loss (batch 128, 12 steps)."""
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v_flat = torch.randn(n_params, generator=gen, dtype=torch.float32).to(x_sub.device)
    v_flat = v_flat / torch.clamp(v_flat.norm(), min=1e-12)

    lam = 0.0
    with torch.enable_grad():
        logits = model(x_sub)
        if not torch.isfinite(logits).all():
            model.zero_grad(set_to_none=True)
            return float("nan")
        loss = F.cross_entropy(logits, y_sub)
        if not torch.isfinite(loss):
            model.zero_grad(set_to_none=True)
            return float("nan")
        grads = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
        if not any(g is not None and g.requires_grad for g in grads):
            model.zero_grad(set_to_none=True)
            return 0.0

        for _ in range(n_iters):
            v_list: list[torch.Tensor] = []
            offset = 0
            for p in params:
                n_el = p.numel()
                v_list.append(v_flat[offset : offset + n_el].view_as(p))
                offset += n_el
            active_terms = [(g * v).sum() for g, v in zip(grads, v_list) if g is not None and g.requires_grad]
            if not active_terms:
                model.zero_grad(set_to_none=True)
                return 0.0
            gv = sum(active_terms)
            hv_tup = torch.autograd.grad(gv, params, retain_graph=True, allow_unused=True)
            hv_flat = torch.cat(
                [h.detach().reshape(-1) if h is not None else torch.zeros_like(p).reshape(-1) for h, p in zip(hv_tup, params)]
            )
            if not torch.isfinite(hv_flat).all():
                model.zero_grad(set_to_none=True)
                return float("nan")
            rayleigh = float(torch.dot(v_flat, hv_flat).item())
            hv_norm = float(hv_flat.norm().item())
            if not math.isfinite(hv_norm) or hv_norm < 1e-12:
                model.zero_grad(set_to_none=True)
                return max(0.0, rayleigh) if math.isfinite(rayleigh) else float("nan")
            v_flat = hv_flat / hv_norm
            lam = rayleigh

    model.zero_grad(set_to_none=True)
    return lam


def probe_commutator_pair(
    model: nn.Module,
    b1: tuple[torch.Tensor, torch.Tensor],
    b2: tuple[torch.Tensor, torch.Tensor],
    eta: float = ETA_PROBE,
) -> dict[str, float]:
    """Exact 2-step CE-SGD commutator `[T_{B1}, T_{B2}]` with guaranteed parameter restoration."""
    model.eval()
    theta0 = _flat_params(model).clone()
    try:
        g1 = _grad_vec(model, b1[0], b1[1])
        g2 = _grad_vec(model, b2[0], b2[1])
        if g1 is None or g2 is None:
            return {"C_param_norm": float("nan"), "C_param_raw": float("nan")}
        g1_n = float(g1.norm().item())
        g2_n = float(g2.norm().item())

        _set_flat_params(model, theta0 - eta * g1)
        g2_at_1 = _grad_vec(model, b2[0], b2[1])
        if g2_at_1 is None:
            return {"C_param_norm": float("nan"), "C_param_raw": float("nan")}
        d12 = -eta * (g1 + g2_at_1)

        _set_flat_params(model, theta0 - eta * g2)
        g1_at_2 = _grad_vec(model, b1[0], b1[1])
        if g1_at_2 is None:
            return {"C_param_norm": float("nan"), "C_param_raw": float("nan")}
        d21 = -eta * (g2 + g1_at_2)
    finally:
        _set_flat_params(model, theta0)
        model.zero_grad(set_to_none=True)

    c_raw = float((d12 - d21).norm().item())
    denom = max(eta * (g1_n + g2_n), 1e-12)
    c_norm = c_raw / denom
    return {"C_param_norm": c_norm, "C_param_raw": c_raw}


# ==============================================================================
# Falsifiable H_0 / H_1 Hypothesis Audit Builder (`result{suffix}.json`)
# ==============================================================================
def build_hypothesis_audit(store: StructuredNPZStore) -> dict[str, Any]:
    """Summarize coherent-phase vs memorization-phase width scaling of `M_stable_rank` and `test_ce` U-turn."""
    rg_map = store.axis_index["regime"]
    mw_map = store.axis_index["model_width"]
    nt_map = store.axis_index["n_train"]

    p_m_idx = store.metric_index["probes"]
    c_m_idx = store.metric_index["curves"]

    sr_col = p_m_idx["M_stable_rank"]
    gap_col = p_m_idx["clean_noisy_acc_gap"]
    mem_col = p_m_idx["memorized_reached"]
    noisy_acc_col = p_m_idx["noisy_subset_acc"]
    te_ce_col = c_m_idx["test_ce"]

    family_report: dict[str, Any] = {}
    act_verdicts: dict[str, list[bool]] = {"relu": [], "tanh": []}

    if "clean_plus_15pct_noise" in rg_map:
        r_i = rg_map["clean_plus_15pct_noise"]
        # Group available model_widths in this store by architecture family (e.g. CNN_relu, CNN_tanh, MLP_relu, MLP_tanh)
        by_arch: dict[str, list[tuple[int, str]]] = {}
        for mw_tag in store.axes["model_width"]:
            arch_part, w_part = mw_tag.rsplit("_w", 1)
            by_arch.setdefault(arch_part, []).append((int(w_part), mw_tag))

        for arch_name, w_list in sorted(by_arch.items()):
            w_sorted = sorted(w_list, key=lambda t: t[0])
            if len(w_sorted) < 2:
                family_report[arch_name] = {"status": "single_width_only"}
                continue
            w_min_val, mw_min_tag = w_sorted[0]
            w_max_val, mw_max_tag = w_sorted[-1]
            i_min = mw_map[mw_min_tag]
            i_max = mw_map[mw_max_tag]

            # Coherent phase across available n_train & seeds: clean_noisy_acc_gap >= 0.25 and not memorized
            p_min = store.arrays["probes"][0, :, i_min, r_i, :, :, :]
            p_max = store.arrays["probes"][0, :, i_max, r_i, :, :, :]

            coh_mask_min = (p_min[..., gap_col] >= COHERENT_GAP_THRESHOLD) & (p_min[..., mem_col] < 0.5) & np.isfinite(p_min[..., sr_col])
            coh_mask_max = (p_max[..., gap_col] >= COHERENT_GAP_THRESHOLD) & (p_max[..., mem_col] < 0.5) & np.isfinite(p_max[..., sr_col])

            coh_sr_min = float(np.mean(p_min[..., sr_col][coh_mask_min])) if np.any(coh_mask_min) else float("nan")
            coh_sr_max = float(np.mean(p_max[..., sr_col][coh_mask_max])) if np.any(coh_mask_max) else float("nan")
            coh_ratio = (coh_sr_max / coh_sr_min) if (math.isfinite(coh_sr_min) and coh_sr_min > 1e-12 and math.isfinite(coh_sr_max)) else float("nan")

            # Small-N memorization phase (n_train in {500, 1000} if present, else smallest available tier)
            small_nt_indices = [nt_map[nt] for nt in store.axes["n_train"] if nt <= 1000]
            if not small_nt_indices:
                small_nt_indices = [0]

            p_min_sm = store.arrays["probes"][0, :, i_min, r_i, :, :, :][small_nt_indices]
            p_max_sm = store.arrays["probes"][0, :, i_max, r_i, :, :, :][small_nt_indices]
            mem_mask_min = ((p_min_sm[..., mem_col] >= 0.5) | (p_min_sm[..., noisy_acc_col] >= 0.60)) & np.isfinite(p_min_sm[..., sr_col])
            mem_mask_max = ((p_max_sm[..., mem_col] >= 0.5) | (p_max_sm[..., noisy_acc_col] >= 0.60)) & np.isfinite(p_max_sm[..., sr_col])

            mem_sr_min = float(np.mean(p_min_sm[..., sr_col][mem_mask_min])) if np.any(mem_mask_min) else float("nan")
            mem_sr_max = float(np.mean(p_max_sm[..., sr_col][mem_mask_max])) if np.any(mem_mask_max) else float("nan")
            mem_ratio = (mem_sr_max / mem_sr_min) if (math.isfinite(mem_sr_min) and mem_sr_min > 1e-12 and math.isfinite(mem_sr_max)) else float("nan")

            # Check test_ce U-turn/degradation on W_max at small N_train
            c_max_sm = store.arrays["curves"][0, :, i_max, r_i, :, :, te_ce_col][small_nt_indices]
            uturn_deltas: list[float] = []
            for nt_pos in range(c_max_sm.shape[0]):
                for s_pos in range(c_max_sm.shape[1]):
                    traj = c_max_sm[nt_pos, s_pos, :]
                    fin_idx = np.flatnonzero(np.isfinite(traj))
                    if fin_idx.size >= 3:
                        min_ce = float(np.min(traj[fin_idx]))
                        last_ce = float(traj[fin_idx[-1]])
                        uturn_deltas.append(last_ce - min_ce)
            mean_test_ce_uturn = float(np.mean(uturn_deltas)) if uturn_deltas else float("nan")

            evaluated = math.isfinite(coh_ratio) and math.isfinite(mem_ratio) and math.isfinite(mean_test_ce_uturn)
            crossover_ok = bool(evaluated and (mem_ratio > coh_ratio) and (mean_test_ce_uturn > 0.0))
            act_kind = "relu" if arch_name.endswith("relu") else "tanh"
            if evaluated:
                act_verdicts[act_kind].append(crossover_ok)

            family_report[arch_name] = {
                "w_min": w_min_val,
                "w_max": w_max_val,
                "coherent_M_stable_rank_w_min": coh_sr_min,
                "coherent_M_stable_rank_w_max": coh_sr_max,
                "coherent_width_ratio": coh_ratio,
                "memorization_M_stable_rank_w_min": mem_sr_min,
                "memorization_M_stable_rank_w_max": mem_sr_max,
                "memorization_width_ratio": mem_ratio,
                "small_n_w_max_mean_test_ce_uturn": mean_test_ce_uturn,
                "evaluated": evaluated,
                "crossover_observed": crossover_ok if evaluated else None,
            }

    both_evaluated = bool(act_verdicts["relu"] and act_verdicts["tanh"])
    if not both_evaluated:
        verdict = "PENDING_FULL_SHARD_MERGE"
    else:
        relu_ok = any(act_verdicts["relu"])
        tanh_ok = any(act_verdicts["tanh"])
        verdict = "H1_SUPPORTED_BOTH_RELU_AND_TANH" if (relu_ok and tanh_ok) else "H1_REJECTED"

    return {
        "H_0": H0_STATEMENT,
        "H_1": H1_STATEMENT,
        "rejection_criterion": REJECTION_CRITERION,
        "coherent_gap_threshold": COHERENT_GAP_THRESHOLD,
        "verdict": verdict,
        "families": family_report,
    }


# ==============================================================================
# Drive Pre-Hydration, Periodic/Checkpoint Sync, and 2-Level Zero-Duplicate Resume
# ==============================================================================
def resolve_drive_results_dir(raw_arg: str) -> Path | None:
    cleaned = raw_arg.strip()
    if cleaned:
        return Path(cleaned).expanduser().resolve()
    if DEFAULT_MYDRIVE_ROOT.exists():
        return (DEFAULT_MYDRIVE_ROOT / "10-chamber-results" / EXP_SLUG).resolve()
    return None


def _atomic_copy2(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _should_pull_from_drive(src: Path, dst: Path) -> bool:
    if not dst.exists():
        return True
    s_st = src.stat()
    d_st = dst.stat()
    if src.suffix == ".jsonl" and s_st.st_size > d_st.st_size:
        return True
    return s_st.st_mtime > d_st.st_mtime + 1e-3


def hydrate_from_drive(out_dir: Path, drive_dir: Path | None) -> int:
    """Pull existing checkpoints/JSONLs/NPZs and `resume/*.pt` from Drive BEFORE opening streams."""
    if drive_dir is None or not drive_dir.exists():
        return 0
    if drive_dir.resolve() == out_dir.resolve():
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    copied = 0

    for item in sorted(drive_dir.iterdir()):
        if not item.is_file() or item.name.startswith("."):
            continue
        name = item.name
        if name.endswith(".jsonl.gz"):
            plain_name = name[:-3]
            if not (drive_dir / plain_name).is_file():
                dst_plain = out_dir / plain_name
                if not dst_plain.exists() or item.stat().st_mtime > dst_plain.stat().st_mtime + 1e-3:
                    tmp = out_dir / f".{plain_name}.tmp.{os.getpid()}"
                    with gzip.open(item, "rb") as gz_in, tmp.open("wb") as f_out:
                        shutil.copyfileobj(gz_in, f_out)
                    os.replace(tmp, dst_plain)
                    copied += 1
            continue
        if name.endswith((".jsonl", ".npz", ".json")):
            dst = out_dir / name
            if _should_pull_from_drive(item, dst):
                _atomic_copy2(item, dst)
                copied += 1

    drive_resume = drive_dir / "resume"
    if drive_resume.is_dir():
        local_resume = out_dir / "resume"
        local_resume.mkdir(parents=True, exist_ok=True)
        for pt in sorted(drive_resume.glob("*.pt")):
            if pt.name.startswith("."):
                continue
            dst_pt = local_resume / pt.name
            if _should_pull_from_drive(pt, dst_pt):
                _atomic_copy2(pt, dst_pt)
                copied += 1

    return copied


class DriveSyncManager:
    """Syncs local results & mid-run `resume/*.pt` to Drive on >=60s timer & checkpoint boundaries."""

    def __init__(
        self,
        out_dir: Path,
        drive_dir: Path | None,
        min_interval_sec: float = DRIVE_SYNC_INTERVAL_SEC,
    ) -> None:
        self.out_dir = out_dir
        self.drive_dir = drive_dir
        self.min_interval_sec = min_interval_sec
        self.last_sync_time = 0.0
        self._last_sig: dict[Path, tuple[int, int]] = {}

    @property
    def active(self) -> bool:
        return self.drive_dir is not None and self.drive_dir.resolve() != self.out_dir.resolve()

    def sync(self, force: bool = False, extra_paths: list[Path] | None = None) -> None:
        if not self.active or self.drive_dir is None:
            return
        now = time.time()
        if not force and (now - self.last_sync_time) < self.min_interval_sec:
            return

        self.drive_dir.mkdir(parents=True, exist_ok=True)
        candidates: list[tuple[Path, Path]] = []
        if self.out_dir.exists():
            for item in sorted(self.out_dir.iterdir()):
                if item.is_file() and not item.name.startswith(".") and item.name.endswith((".jsonl", ".npz", ".json")):
                    candidates.append((item, self.drive_dir / item.name))

        if extra_paths:
            for src in extra_paths:
                if src.is_file():
                    rel = src.relative_to(self.out_dir)
                    candidates.append((src, self.drive_dir / rel))

        for src, dst in candidates:
            st = src.stat()
            sig = (st.st_mtime_ns, st.st_size)
            if dst.exists() and self._last_sig.get(src) == sig:
                continue
            _atomic_copy2(src, dst)
            self._last_sig[src] = sig

        self.last_sync_time = time.time()

    def delete_resume_pt(self, safe_key: str) -> None:
        local_pt = self.out_dir / "resume" / f"{safe_key}.pt"
        local_pt.unlink(missing_ok=True)
        self._last_sig.pop(local_pt, None)
        if self.active and self.drive_dir is not None:
            drive_pt = self.drive_dir / "resume" / f"{safe_key}.pt"
            drive_pt.unlink(missing_ok=True)


def load_completed_ledger(out_dir: Path, max_epochs: int) -> dict[str, dict[str, Any]]:
    """Read ALL `checkpoints_exp148*.jsonl` files in `out_dir` to collect completed runs."""
    completed: dict[str, dict[str, Any]] = {}
    if not out_dir.exists():
        return completed
    for cp in sorted(out_dir.glob(f"checkpoints_{EXP_ID}*.jsonl")):
        with cp.open("r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rk = rec.get("run_key")
                if not isinstance(rk, str):
                    continue
                target_ep = int(rec.get("target_epochs", max_epochs))
                is_div = bool(rec.get("diverged", False))
                if rec.get("status") == "completed" and (target_ep >= max_epochs or is_div):
                    completed[rk] = rec
    return completed


def discover_resume_checkpoints(
    resume_dir: Path,
    completed_keys: set[str],
    max_epochs: int,
    sync_mgr: DriveSyncManager,
) -> dict[str, int]:
    """Inspect `resume/*.pt`, purge stale files for already-completed runs, and return `run_key -> epoch`."""
    resume_epochs: dict[str, int] = {}
    if not resume_dir.is_dir():
        return resume_epochs
    for pt_path in sorted(resume_dir.glob("*.pt")):
        if pt_path.name.startswith("."):
            continue
        try:
            ck = torch.load(pt_path, map_location="cpu", weights_only=False)
        except Exception:
            pt_path.unlink(missing_ok=True)
            continue
        rk = ck.get("run_key")
        sk = ck.get("safe_key", pt_path.stem)
        ep = int(ck.get("epoch", -1))
        if not isinstance(rk, str):
            continue
        if rk in completed_keys:
            sync_mgr.delete_resume_pt(str(sk))
            continue
        if 0 <= ep < max_epochs:
            resume_epochs[rk] = ep
    return resume_epochs


def sanitize_jsonl_for_resume(
    jsonl_path: Path,
    completed_keys: set[str],
    resume_epochs: dict[str, int],
) -> list[dict[str, Any]]:
    """Deduplicate `(run_key, epoch)` and truncate crash-orphan rows (`epoch > resume_epoch`) in-place."""
    if not jsonl_path.is_file():
        return []

    kept_rows: list[dict[str, Any]] = []
    kept_lines: list[str] = []
    seen_pairs: set[tuple[str, int]] = set()
    modified = False

    with jsonl_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped:
                modified = True
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError:
                modified = True
                continue
            rk = row.get("run_key")
            ep_raw = row.get("epoch")
            if not isinstance(rk, str) or ep_raw is None:
                modified = True
                continue
            ep = int(ep_raw)
            pair = (rk, ep)
            if pair in seen_pairs:
                modified = True
                continue
            if rk not in completed_keys:
                allowed_ep = resume_epochs.get(rk, -1)
                if ep > allowed_ep:
                    modified = True
                    continue
            seen_pairs.add(pair)
            kept_rows.append(row)
            kept_lines.append(json.dumps(sanitize_json(row)) + "\n")

    if modified:
        tmp = jsonl_path.parent / f".{jsonl_path.name}.tmp.{os.getpid()}"
        with tmp.open("w", encoding="utf-8") as out_f:
            out_f.writelines(kept_lines)
            out_f.flush()
            os.fsync(out_f.fileno())
        os.replace(tmp, jsonl_path)

    return kept_rows


# ==============================================================================
# Deterministic Run Matrix & Orchestrator (600 Runs)
# ==============================================================================
def build_all_specs(
    datasets: list[str] = DATASETS,
    n_trains: list[int] = N_TRAINS,
    model_widths: list[tuple[str, int]] = MODEL_WIDTHS,
    regimes: list[str] = REGIMES,
    seeds: list[int] = SEEDS,
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    for ds_name in datasets:
        for n_tr in n_trains:
            for arch, width in model_widths:
                mw_tag = f"{arch}_w{width}"
                for regime in regimes:
                    for seed in seeds:
                        run_key = f"{ds_name}|n{n_tr}|{mw_tag}|{regime}|s{seed}"
                        specs.append(
                            {
                                "run_key": run_key,
                                "safe_key": run_key.replace("|", "_"),
                                "dataset": ds_name,
                                "n_train": n_tr,
                                "arch": arch,
                                "width": width,
                                "model_width": mw_tag,
                                "regime": regime,
                                "seed": seed,
                            }
                        )
    return specs


def _backfill_store_from_rows(
    store: StructuredNPZStore,
    curve_rows: list[dict[str, Any]],
    probe_rows: list[dict[str, Any]],
) -> None:
    ds_map = store.axis_index["dataset"]
    nt_map = store.axis_index["n_train"]
    mw_map = store.axis_index["model_width"]
    rg_map = store.axis_index["regime"]
    sd_map = store.axis_index["seed"]
    ep_map = store.axis_index["epoch"]
    pe_map = store.axis_index["probe_epoch"]

    for row in curve_rows:
        ds, nt, mw, rg, sd, ep = (
            row.get("dataset"),
            row.get("n_train"),
            row.get("model_width"),
            row.get("regime"),
            row.get("seed"),
            row.get("epoch"),
        )
        if ds in ds_map and nt in nt_map and mw in mw_map and rg in rg_map and sd in sd_map and ep in ep_map:
            vals = {m: (float(bool(row[m])) if isinstance(row.get(m), bool) else row.get(m)) for m in CURVE_METRICS}
            store.set_metrics(
                "curves",
                {"dataset": ds, "n_train": nt, "model_width": mw, "regime": rg, "seed": sd, "epoch": ep},
                vals,
            )

    for row in probe_rows:
        ds, nt, mw, rg, sd, ep = (
            row.get("dataset"),
            row.get("n_train"),
            row.get("model_width"),
            row.get("regime"),
            row.get("seed"),
            row.get("epoch"),
        )
        if ds in ds_map and nt in nt_map and mw in mw_map and rg in rg_map and sd in sd_map and ep in pe_map:
            vals = {m: (float(bool(row[m])) if isinstance(row.get(m), bool) else row.get(m)) for m in ALL_PROBE_METRICS}
            store.set_metrics(
                "probes",
                {"dataset": ds, "n_train": nt, "model_width": mw, "regime": rg, "seed": sd, "probe_epoch": ep},
                vals,
            )


def run_suite(
    device: torch.device,
    out_dir: Path,
    drive_dir: Path | None,
    specs: list[dict[str, Any]],
    dataset_pool_loader: Callable[[str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]],
    axes_datasets: list[str] = DATASETS,
    axes_n_trains: list[int] = N_TRAINS,
    axes_model_widths: list[str] = MODEL_WIDTH_TAGS,
    axes_regimes: list[str] = REGIMES,
    axes_seeds: list[int] = SEEDS,
    max_epochs: int = EPOCHS,
    probe_epochs_base: list[int] = PROBE_EPOCHS,
    resume: bool = True,
    resume_every: int = RESUME_EVERY,
    num_shards: int = 1,
    shard_id: int = 0,
    batch_size: int = BATCH_SIZE,
    lr: float = LR,
    ch_batch_size: int = CH_BATCH_SIZE,
    ch_steps: int = CH_LANCZOS_STEPS,
    hess_batch_size: int = HESSIAN_BATCH_SIZE,
    hess_iters: int = HESSIAN_POWER_ITERS,
    probe_batch_size: int = PROBE_BATCH_SIZE,
    n_comm_pairs: int = N_COMM_PAIRS,
    stop_after_epoch_for_test: int | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = out_dir / "resume"
    resume_dir.mkdir(parents=True, exist_ok=True)

    # 1. Pre-hydrate from Drive BEFORE opening any JSONL or StructuredNPZStore
    if resume:
        n_hydrated = hydrate_from_drive(out_dir=out_dir, drive_dir=drive_dir)
        if n_hydrated > 0 and not quiet:
            print(f"[HYDRATE] Pulled {n_hydrated} file(s) from Drive {drive_dir} -> {out_dir}", flush=True)

    sync_mgr = DriveSyncManager(out_dir=out_dir, drive_dir=drive_dir)
    suffix = f"_shard{shard_id}of{num_shards}" if num_shards > 1 else ""
    prefix = f"{EXP_ID}{suffix}"

    checkpoints_path = out_dir / f"checkpoints_{prefix}.jsonl"
    curves_path = out_dir / f"learning_curves_{prefix}.jsonl"
    metrics_path = out_dir / f"metrics_{prefix}.jsonl"
    result_path = out_dir / f"result{suffix}.json"

    # 2. Level-1 & Level-2 resume discovery + zero-duplicate JSONL sanitization
    completed_map = load_completed_ledger(out_dir=out_dir, max_epochs=max_epochs) if resume else {}
    completed_keys = set(completed_map.keys())
    resume_epochs = (
        discover_resume_checkpoints(resume_dir, completed_keys, max_epochs=max_epochs, sync_mgr=sync_mgr)
        if resume
        else {}
    )

    if resume:
        kept_curves = sanitize_jsonl_for_resume(curves_path, completed_keys, resume_epochs)
        kept_probes = sanitize_jsonl_for_resume(metrics_path, completed_keys, resume_epochs)
    else:
        for p in (checkpoints_path, curves_path, metrics_path):
            p.unlink(missing_ok=True)
        for pt in resume_dir.glob("*.pt"):
            pt.unlink(missing_ok=True)
        kept_curves, kept_probes = [], []

    probe_epochs = sorted(set(e for e in probe_epochs_base if 0 <= e <= max_epochs) | {0, max_epochs})
    probe_epoch_set = set(probe_epochs)

    store = StructuredNPZStore(
        out_dir=out_dir,
        prefix=prefix,
        axes={
            "dataset": axes_datasets,
            "n_train": axes_n_trains,
            "model_width": axes_model_widths,
            "regime": axes_regimes,
            "seed": axes_seeds,
            "epoch": list(range(max_epochs + 1)),
            "probe_epoch": probe_epochs,
        },
        arrays_spec={
            "curves": (
                ["dataset", "n_train", "model_width", "regime", "seed", "epoch"],
                CURVE_METRICS,
                "float32",
            ),
            "probes": (
                ["dataset", "n_train", "model_width", "regime", "seed", "probe_epoch"],
                ALL_PROBE_METRICS,
                "float32",
            ),
        },
        extra_meta={
            "exp_id": EXP_ID,
            "setting_id": SETTING_ID,
            "lr": lr,
            "batch_size": batch_size,
            "momentum": STRICT_MOMENTUM,
            "weight_decay": STRICT_WD,
            "max_epochs": max_epochs,
            "probe_epochs": probe_epochs,
            "num_shards": num_shards,
            "shard_id": shard_id,
            "H_0": H0_STATEMENT,
            "H_1": H1_STATEMENT,
            "rejection_criterion": REJECTION_CRITERION,
        },
    )
    if resume:
        _backfill_store_from_rows(store, kept_curves, kept_probes)
        for rk in completed_keys:
            store.mark_done(rk)

    my_specs = [sp for idx, sp in enumerate(specs) if idx % num_shards == shard_id]
    ds_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}
    result_runs: list[dict[str, Any]] = []
    max_equal_ctrl = 0.0
    zero_norm_zero_skip_verified = True

    for arch_chk, w_chk in [("CNN_relu", 8), ("CNN_tanh", 8), ("MLP_relu", 16), ("MLP_tanh", 16)]:
        m_chk = build_model(arch_chk, w_chk, in_ch=3, img_h=11, img_w=13, num_classes=5)
        assert_zero_norm_zero_skip(m_chk)
        del m_chk

    for idx_s, sp in enumerate(my_specs, 1):
        run_key = str(sp["run_key"])
        safe_key = str(sp["safe_key"])
        ds_name = str(sp["dataset"])
        n_train = int(sp["n_train"])
        arch = str(sp["arch"])
        width = int(sp["width"])
        mw_tag = str(sp["model_width"])
        regime = str(sp["regime"])
        seed = int(sp["seed"])

        # Level-1 run-level skip
        if resume and run_key in completed_map:
            saved_rec = completed_map[run_key]
            run_sum = saved_rec["run_summary"]
            result_runs.append(run_sum)
            eq_val = float(saved_rec.get("max_equal_ctrl", run_sum.get("max_equal_ctrl_S0", 0.0)))
            if math.isfinite(eq_val):
                max_equal_ctrl = max(max_equal_ctrl, eq_val)
            store.mark_done(run_key)
            sync_mgr.delete_resume_pt(safe_key)
            if not quiet:
                print(f"[SKIP-DONE {idx_s}/{len(my_specs)}] {run_key}", flush=True)
            continue

        if ds_name not in ds_cache:
            ds_cache.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            ds_cache[ds_name] = dataset_pool_loader(ds_name)
        x_tr_pool, y_clean_pool, x_te, y_te, num_classes = ds_cache[ds_name]
        assert int(x_tr_pool.size(0)) >= n_train, f"Pool size {x_tr_pool.size(0)} < n_train {n_train}"
        x_tr = x_tr_pool[:n_train]
        y_clean = y_clean_pool[:n_train]
        in_ch, img_h, img_w = int(x_tr.size(1)), int(x_tr.size(2)), int(x_tr.size(3))

        ds_idx = store.axis_index["dataset"][ds_name]
        nt_idx = store.axis_index["n_train"][n_train]
        mw_idx = store.axis_index["model_width"][mw_tag]
        rg_idx = store.axis_index["regime"][regime]
        sd_idx = store.axis_index["seed"][seed]

        y_tr, is_noisy = make_regime_labels(y_clean, regime=regime, seed=seed, num_classes=num_classes)

        # Deterministic fixed probe subsets per (n_train, regime, seed)
        p_rng = np.random.default_rng(148300 + seed * 97 + nt_idx * 19 + rg_idx * 7)
        ch_bsz = min(ch_batch_size, n_train)
        ch_idx = torch.from_numpy(p_rng.choice(n_train, size=ch_bsz, replace=False)).to(device)
        x_ch, y_ch = x_tr[ch_idx], y_tr[ch_idx]

        hess_bsz = min(hess_batch_size, n_train)
        hess_idx = torch.from_numpy(p_rng.choice(n_train, size=hess_bsz, replace=False)).to(device)
        x_hess, y_hess = x_tr[hess_idx], y_tr[hess_idx]

        comm_bsz = min(probe_batch_size, max(1, n_train // 2))
        eq_idx_arr = torch.from_numpy(p_rng.choice(n_train, size=comm_bsz, replace=False)).to(device)
        b_equal = (x_tr[eq_idx_arr], y_tr[eq_idx_arr])
        disjoint_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(n_comm_pairs):
            perm_idx = p_rng.permutation(n_train)
            ia = torch.from_numpy(perm_idx[:comm_bsz]).to(device)
            ib = torch.from_numpy(perm_idx[comm_bsz : 2 * comm_bsz]).to(device)
            disjoint_pairs.append((ia, ib))

        # Identical initialization across N_train / regime for fixed (arch, width, seed)
        set_seed(148000 + seed * 53 + mw_idx * 3)
        model = build_model(arch=arch, width=width, in_ch=in_ch, img_h=img_h, img_w=img_w, num_classes=num_classes).to(device)
        assert_zero_norm_zero_skip(model)
        opt = build_strict_sgd(model.parameters(), lr=lr)

        g_loader = torch.Generator(device="cpu").manual_seed(148700 + seed * 101 + nt_idx * 13 + mw_idx)
        train_loader = DataLoader(
            TensorDataset(x_tr, y_tr),
            batch_size=min(batch_size, n_train),
            shuffle=True,
            drop_last=False,
            generator=g_loader,
        )

        resume_pt_path = resume_dir / f"{safe_key}.pt"
        start_ep = 0
        memorized_reached = False
        memorized_epoch: int | None = None
        best_test_acc = -1.0
        best_test_epoch = 0
        min_test_ce = float("inf")
        min_test_ce_epoch = 0
        diverged = False
        run_max_eq = 0.0
        elapsed_prev = 0.0
        run_curves: list[dict[str, Any]] = []
        run_probes: list[dict[str, Any]] = []

        # Level-2 mid-run 10-epoch checkpoint restore
        if resume and run_key in resume_epochs and resume_pt_path.is_file():
            ck = torch.load(resume_pt_path, map_location=device, weights_only=False)
            ck_ep = int(ck["epoch"])
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            for pg in opt.param_groups:
                assert pg["weight_decay"] == 0.0 and pg["momentum"] == 0.0
            rng_st = ck.get("rng_states", {})
            if "loader_gen" in rng_st and rng_st["loader_gen"] is not None:
                g_loader.set_state(rng_st["loader_gen"].cpu())
            start_ep = ck_ep + 1
            memorized_reached = bool(ck.get("memorized_reached", False))
            memorized_epoch = ck.get("memorized_epoch")
            best_test_acc = float(ck.get("best_test_acc", -1.0))
            best_test_epoch = int(ck.get("best_test_epoch", 0))
            min_test_ce = float(ck.get("min_test_ce", float("inf")))
            min_test_ce_epoch = int(ck.get("min_test_ce_epoch", 0))
            diverged = bool(ck.get("diverged", False))
            run_max_eq = float(ck.get("run_max_eq", 0.0))
            elapsed_prev = float(ck.get("elapsed_sec", 0.0))
            run_curves = [r for r in ck.get("run_curves", []) if int(r["epoch"]) <= ck_ep]
            run_probes = [r for r in ck.get("run_probes", []) if int(r["epoch"]) <= ck_ep]
            _backfill_store_from_rows(store, run_curves, run_probes)
            if not quiet:
                print(
                    f"[RESUME {idx_s}/{len(my_specs)}] {run_key} from epoch {start_ep}/{max_epochs}",
                    flush=True,
                )
        else:
            if not quiet:
                print(
                    f"[START  {idx_s}/{len(my_specs)} shard {shard_id}/{num_shards}] {run_key} (lr={lr}, wd=0.0, ep={max_epochs})",
                    flush=True,
                )

        t_run = time.time()
        aborted_early_for_test = False

        for ep in range(start_ep, max_epochs + 1):
            grad_norm_val = 0.0
            rel_step_val = 0.0

            if ep > 0 and not diverged:
                model.train()
                g_norms: list[float] = []
                rel_steps: list[float] = []
                for xb, yb in train_loader:
                    opt.zero_grad(set_to_none=True)
                    logits = model(xb)
                    if not torch.isfinite(logits).all():
                        diverged = True
                        break
                    loss = F.cross_entropy(logits, yb)
                    if not torch.isfinite(loss):
                        diverged = True
                        break
                    loss.backward()

                    g_sq = 0.0
                    grad_ok = True
                    for p in model.parameters():
                        if p.grad is not None:
                            g_term = float(torch.sum(p.grad.detach() * p.grad.detach()).item())
                            if not math.isfinite(g_term):
                                grad_ok = False
                                break
                            g_sq += g_term
                    if not grad_ok:
                        diverged = True
                        opt.zero_grad(set_to_none=True)
                        break

                    w_nrm_step = float(_flat_params(model).norm().item())
                    if not math.isfinite(w_nrm_step):
                        diverged = True
                        opt.zero_grad(set_to_none=True)
                        break

                    opt.step()
                    g_nrm = math.sqrt(max(0.0, g_sq))
                    g_norms.append(g_nrm)
                    rel_steps.append((lr * g_nrm) / max(w_nrm_step, 1e-12))

                if g_norms:
                    grad_norm_val = float(np.mean(g_norms))
                    rel_step_val = float(np.mean(rel_steps))

            w_norm = float(_flat_params(model).norm().item())
            if not math.isfinite(w_norm):
                diverged = True

            if not diverged:
                ev_tr = eval_split(model, x_tr, y_tr, is_noisy=is_noisy, regime=regime)
                ev_te = eval_split(model, x_te, y_te)
                if ev_tr["nonfinite"] or ev_te["nonfinite"]:
                    diverged = True
            else:
                ev_tr = {
                    "ce": float("nan"),
                    "acc": float("nan"),
                    "margin_p10": float("nan"),
                    "clean_subset_ce": float("nan"),
                    "noisy_subset_ce": float("nan"),
                    "clean_subset_acc": float("nan"),
                    "noisy_subset_acc": float("nan"),
                    "clean_noisy_acc_gap": float("nan"),
                }
                ev_te = {"ce": float("nan"), "acc": float("nan")}

            if not diverged:
                if math.isfinite(ev_te["acc"]) and ev_te["acc"] > best_test_acc:
                    best_test_acc = float(ev_te["acc"])
                    best_test_epoch = ep
                if math.isfinite(ev_te["ce"]) and ev_te["ce"] < min_test_ce:
                    min_test_ce = float(ev_te["ce"])
                    min_test_ce_epoch = ep
                if not memorized_reached and check_memorized_now(regime, ev_tr["acc"], ev_tr["noisy_subset_acc"]):
                    memorized_reached = True
                    memorized_epoch = ep

            c_rec: dict[str, Any] = {
                "exp_id": EXP_ID,
                "run_key": run_key,
                "dataset": ds_name,
                "n_train": n_train,
                "arch": arch,
                "width": width,
                "model_width": mw_tag,
                "regime": regime,
                "seed": seed,
                "lr": lr,
                "batch_size": batch_size,
                "momentum": STRICT_MOMENTUM,
                "weight_decay": STRICT_WD,
                "epoch": ep,
                "train_ce": ev_tr["ce"],
                "test_ce": ev_te["ce"],
                "train_acc": ev_tr["acc"],
                "test_acc": ev_te["acc"],
                "clean_subset_ce": ev_tr["clean_subset_ce"],
                "noisy_subset_ce": ev_tr["noisy_subset_ce"],
                "clean_subset_acc": ev_tr["clean_subset_acc"],
                "noisy_subset_acc": ev_tr["noisy_subset_acc"],
                "clean_noisy_acc_gap": ev_tr["clean_noisy_acc_gap"],
                "memorized_reached": bool(memorized_reached),
                "margin_p10": ev_tr["margin_p10"],
                "weight_norm": w_norm if math.isfinite(w_norm) else float("nan"),
                "grad_norm": grad_norm_val,
                "rel_step_norm": rel_step_val,
                "diverged": bool(diverged),
            }
            run_curves.append(c_rec)
            with curves_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(sanitize_json(c_rec)) + "\n")

            store.arrays["curves"][ds_idx, nt_idx, mw_idx, rg_idx, sd_idx, ep, :] = [
                ev_tr["ce"],
                ev_te["ce"],
                ev_tr["acc"],
                ev_te["acc"],
                ev_tr["clean_subset_ce"],
                ev_tr["noisy_subset_ce"],
                ev_tr["clean_subset_acc"],
                ev_tr["noisy_subset_acc"],
                ev_tr["clean_noisy_acc_gap"],
                1.0 if memorized_reached else 0.0,
                ev_tr["margin_p10"],
                w_norm if math.isfinite(w_norm) else float("nan"),
                grad_norm_val,
                rel_step_val,
                1.0 if diverged else 0.0,
            ]

            if ep in probe_epoch_set:
                pe_idx = store.axis_index["probe_epoch"][ep]
                if not diverged:
                    ch_res = estimate_cross_hessian_spectrum(
                        model, x_ch, y_ch, n_steps=ch_steps, seed=1480 + seed * 31 + ep
                    )
                    lam_max = estimate_hessian_lambda_max(
                        model, x_hess, y_hess, n_iters=hess_iters, seed=1481 + seed * 31 + ep
                    )
                    eos_ratio = (lam_max / (2.0 / lr)) if math.isfinite(lam_max) else float("nan")

                    eq_pr = probe_commutator_pair(model, b_equal, b_equal, eta=ETA_PROBE)
                    s0_val = eq_pr["C_param_norm"]
                    if math.isfinite(s0_val):
                        run_max_eq = max(run_max_eq, s0_val)

                    c_norms, c_raws = [], []
                    for ia, ib in disjoint_pairs:
                        ba = (x_tr[ia], y_tr[ia])
                        bb = (x_tr[ib], y_tr[ib])
                        pr = probe_commutator_pair(model, ba, bb, eta=ETA_PROBE)
                        if math.isfinite(pr["C_param_norm"]):
                            c_norms.append(pr["C_param_norm"])
                            c_raws.append(pr["C_param_raw"])
                    c_norm_mean = float(np.mean(c_norms)) if c_norms else float("nan")
                    c_raw_mean = float(np.mean(c_raws)) if c_raws else float("nan")

                    probe_extra = {
                        **ch_res,
                        "hessian_lambda_max": lam_max,
                        "eos_ratio": eos_ratio,
                        "equal_batch_commutator_S0": s0_val,
                        "C_param_norm": c_norm_mean,
                        "C_param_raw": c_raw_mean,
                    }
                else:
                    probe_extra = {m: float("nan") for m in PROBE_ONLY_METRICS}

                p_rec = {**c_rec, **probe_extra}
                run_probes.append(p_rec)
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(sanitize_json(p_rec)) + "\n")

                store.arrays["probes"][ds_idx, nt_idx, mw_idx, rg_idx, sd_idx, pe_idx, :] = [
                    float(bool(p_rec[m])) if isinstance(p_rec[m], bool) else float(p_rec[m])
                    for m in ALL_PROBE_METRICS
                ]

            # Atomic mid-run checkpoint every `resume_every` (10) epochs + Drive sync
            if ep > 0 and (ep % resume_every == 0) and ep < max_epochs and not diverged:
                ckpt_payload = {
                    "run_key": run_key,
                    "safe_key": safe_key,
                    "epoch": ep,
                    "target_epochs": max_epochs,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng_states": {
                        "loader_gen": g_loader.get_state(),
                    },
                    "memorized_reached": memorized_reached,
                    "memorized_epoch": memorized_epoch,
                    "best_test_acc": best_test_acc,
                    "best_test_epoch": best_test_epoch,
                    "min_test_ce": min_test_ce,
                    "min_test_ce_epoch": min_test_ce_epoch,
                    "diverged": diverged,
                    "run_max_eq": run_max_eq,
                    "run_curves": run_curves,
                    "run_probes": run_probes,
                    "elapsed_sec": elapsed_prev + (time.time() - t_run),
                }
                tmp_pt = resume_pt_path.with_suffix(".tmp")
                torch.save(ckpt_payload, tmp_pt)
                os.replace(tmp_pt, resume_pt_path)
                store.save()
                sync_mgr.sync(force=True, extra_paths=[resume_pt_path])
            else:
                sync_mgr.sync(force=False)

            if stop_after_epoch_for_test is not None and ep == stop_after_epoch_for_test:
                aborted_early_for_test = True
                break

            if diverged:
                break

        if aborted_early_for_test:
            return {"aborted_for_test_at_epoch": stop_after_epoch_for_test, "safe_key": safe_key, "run_key": run_key}

        total_wall = elapsed_prev + (time.time() - t_run)
        max_equal_ctrl = max(max_equal_ctrl, run_max_eq)
        fin_curve = run_curves[-1]
        fin_probe = run_probes[-1] if run_probes else {}
        fin_te_ce = fin_curve["test_ce"]
        te_ce_uturn = (
            (fin_te_ce - min_test_ce)
            if (math.isfinite(fin_te_ce) and math.isfinite(min_test_ce))
            else float("nan")
        )

        run_summary: dict[str, Any] = {
            "run_key": run_key,
            "dataset": ds_name,
            "n_train": n_train,
            "arch": arch,
            "width": width,
            "model_width": mw_tag,
            "regime": regime,
            "seed": seed,
            "lr": lr,
            "batch_size": batch_size,
            "momentum": STRICT_MOMENTUM,
            "weight_decay": STRICT_WD,
            "final_epoch": int(fin_curve["epoch"]),
            "final_train_ce": fin_curve["train_ce"],
            "final_test_ce": fin_te_ce,
            "min_test_ce": min_test_ce if math.isfinite(min_test_ce) else None,
            "min_test_ce_epoch": min_test_ce_epoch,
            "test_ce_uturn_delta": te_ce_uturn,
            "final_train_acc": fin_curve["train_acc"],
            "final_test_acc": fin_curve["test_acc"],
            "final_clean_subset_ce": fin_curve["clean_subset_ce"],
            "final_noisy_subset_ce": fin_curve["noisy_subset_ce"],
            "final_clean_subset_acc": fin_curve["clean_subset_acc"],
            "final_noisy_subset_acc": fin_curve["noisy_subset_acc"],
            "final_clean_noisy_acc_gap": fin_curve["clean_noisy_acc_gap"],
            "memorized_reached": bool(memorized_reached),
            "memorized_epoch": memorized_epoch,
            "best_test_acc": best_test_acc if best_test_acc >= 0.0 else None,
            "best_test_epoch": best_test_epoch,
            "diverged": bool(diverged),
            "max_equal_ctrl_S0": run_max_eq,
            "final_M_stable_rank": fin_probe.get("M_stable_rank", float("nan")),
            "final_hessian_lambda_max": fin_probe.get("hessian_lambda_max", float("nan")),
            "wall_time_sec": round(total_wall, 2),
            "learning_curves": [
                {
                    "epoch": r["epoch"],
                    "train_ce": r["train_ce"],
                    "test_ce": r["test_ce"],
                    "train_acc": r["train_acc"],
                    "test_acc": r["test_acc"],
                    "clean_subset_ce": r["clean_subset_ce"],
                    "noisy_subset_ce": r["noisy_subset_ce"],
                    "clean_subset_acc": r["clean_subset_acc"],
                    "noisy_subset_acc": r["noisy_subset_acc"],
                    "clean_noisy_acc_gap": r["clean_noisy_acc_gap"],
                    "memorized_reached": r["memorized_reached"],
                    "diverged": r["diverged"],
                }
                for r in run_curves
            ],
        }

        ledger_rec = {
            "exp_id": EXP_ID,
            "run_key": run_key,
            "safe_key": safe_key,
            "status": "completed",
            "target_epochs": max_epochs,
            "final_epoch": int(fin_curve["epoch"]),
            "diverged": bool(diverged),
            "max_equal_ctrl": run_max_eq,
            "completed_at_unix": time.time(),
            "run_summary": run_summary,
        }
        with checkpoints_path.open("a", encoding="utf-8") as cf:
            cf.write(json.dumps(sanitize_json(ledger_rec)) + "\n")
            cf.flush()
            os.fsync(cf.fileno())

        completed_map[run_key] = ledger_rec
        result_runs.append(run_summary)
        store.mark_done(run_key)
        store.save()
        sync_mgr.sync(force=True)
        sync_mgr.delete_resume_pt(safe_key)

        if not quiet:
            tr_s = f"{fin_curve['train_acc']:.3f}" if math.isfinite(fin_curve["train_acc"]) else "NaN"
            te_s = f"{fin_curve['test_acc']:.3f}" if math.isfinite(fin_curve["test_acc"]) else "NaN"
            sr_val = fin_probe.get("M_stable_rank", float("nan"))
            sr_s = f"{sr_val:.2f}" if math.isfinite(sr_val) else "NaN"
            print(
                f"[DONE   {idx_s}/{len(my_specs)}] {run_key} ep={fin_curve['epoch']} "
                f"train={tr_s} test={te_s} mem={memorized_reached} div={diverged} "
                f"M_sr={sr_s} S0={run_max_eq:.2e} ({total_wall:.1f}s)",
                flush=True,
            )

    controls = [
        {
            "name": "identical_batch_commutator_zero",
            "passed": bool(max_equal_ctrl < 1e-6),
            "value": f"{max_equal_ctrl:.2e}",
            "threshold": "< 1e-6",
        },
        {
            "name": "strict_wd0_momentum0",
            "passed": bool(
                STRICT_WD == 0.0
                and STRICT_MOMENTUM == 0.0
                and all(
                    float(r.get("weight_decay", 1.0)) == 0.0 and float(r.get("momentum", 1.0)) == 0.0
                    for r in result_runs
                )
            ),
            "value": f"weight_decay={STRICT_WD}, momentum={STRICT_MOMENTUM}",
            "threshold": "weight_decay == 0.0 and momentum == 0.0",
        },
        {
            "name": "zero_norm_zero_skip_layers",
            "passed": bool(zero_norm_zero_skip_verified),
            "value": ",".join(axes_model_widths),
            "threshold": "0 BatchNorm/GroupNorm/LayerNorm/InstanceNorm/RMSNorm and 0 residual skips",
        },
    ]

    hypothesis_audit = build_hypothesis_audit(store)

    summary: dict[str, Any] = {
        "exp_id": EXP_ID,
        "setting_id": SETTING_ID,
        "datasets": axes_datasets,
        "n_trains": axes_n_trains,
        "n_test": N_TEST,
        "model_widths": axes_model_widths,
        "regimes": axes_regimes,
        "seeds": axes_seeds,
        "max_epochs": max_epochs,
        "probe_epochs": probe_epochs,
        "lr": lr,
        "batch_size": batch_size,
        "momentum": STRICT_MOMENTUM,
        "weight_decay": STRICT_WD,
        "num_shards": num_shards,
        "shard_id": shard_id,
        "n_runs_total": len(specs),
        "n_runs_shard": len(result_runs),
        "n_diverged": sum(1 for r in result_runs if r.get("diverged")),
        "max_equal_batch_commutator_S0": max_equal_ctrl,
        "controls": controls,
        "hypothesis_audit": hypothesis_audit,
        "elapsed_sec": round(time.time() - t_all, 2),
        "runs": result_runs,
    }
    tmp_res = result_path.with_suffix(".json.tmp")
    tmp_res.write_text(json.dumps(sanitize_json(summary), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_res, result_path)
    sync_mgr.sync(force=True)

    if not quiet:
        print(
            f"[COMPLETE] {EXP_ID} shard {shard_id}/{num_shards}: {len(result_runs)} runs, "
            f"max_S0={max_equal_ctrl:.2e}, verdict={hypothesis_audit['verdict']}, elapsed={time.time() - t_all:.1f}s",
            flush=True,
        )
    return summary


# ==============================================================================
# Unconditional <2s Coprime-Prime Self-Test & Automated 2-Node Failover Test
# ==============================================================================
def run_smoke(device: torch.device) -> None:
    t0 = time.time()
    set_seed(148)
    assert len(build_all_specs()) == 600, "Full matrix must contain 600 runs (1 x 4 x 10 x 3 x 5)"

    # Coprime-prime dimensions: C=3, H=11, W=13, nested N_trains=[15, 25], N_te=7, b_probe=5, num_classes=5
    c_in, h_img, w_img, n_te, b_probe, n_cls = 3, 11, 13, 7, 5, 5
    smoke_n_grid = [15, 25]
    n_pool = 35
    x_raw = 2.0 * torch.rand(n_pool, c_in, h_img, w_img, device=device) - 1.0
    y_raw = torch.arange(n_pool, device=device, dtype=torch.long) % n_cls
    nested_order = build_nested_balanced_order(
        targets=y_raw.cpu().tolist(),
        n_train_grid=smoke_n_grid,
        num_classes=n_cls,
        subset_seed=TRAIN_SUBSET_SEED,
    )
    x_pool = x_raw[nested_order]
    y_pool = y_raw[nested_order]
    for n_tr in smoke_n_grid:
        counts = [(y_pool[:n_tr] == c).sum().item() for c in range(n_cls)]
        assert all(cnt == n_tr // n_cls for cnt in counts), f"Imbalanced nested subset n={n_tr}: {counts}"

    x_te = 2.0 * torch.rand(n_te, c_in, h_img, w_img, device=device) - 1.0
    y_te = torch.arange(n_te, device=device, dtype=torch.long) % n_cls

    # 1. Verify all 4 pure ReLU/tanh CNN3/MLP3 families, strict wd=0/mom=0, phase-plane metrics & controls
    for reg in REGIMES:
        y_reg, mask = make_regime_labels(y_pool[:25], reg, seed=0, num_classes=n_cls)
        if reg == "pure_clean":
            assert int(mask.sum().item()) == 0 and torch.equal(y_reg, y_pool[:25])
            assert check_memorized_now(reg, 0.99, float("nan")) and not check_memorized_now(reg, 0.98, float("nan"))
        elif reg == "clean_plus_15pct_noise":
            assert int(mask.sum().item()) == max(1, int(round(NOISE_FRACTION * 25)))
            assert (y_reg[mask] != y_pool[:25][mask]).all()
            assert check_memorized_now(reg, 0.80, 0.95) and not check_memorized_now(reg, 0.99, 0.94)
        elif reg == "full_random_control":
            assert check_memorized_now(reg, 0.99, 0.50) and not check_memorized_now(reg, 0.98, 1.00)

    for arch, w_prime in [("CNN_relu", 7), ("CNN_tanh", 7), ("MLP_relu", 11), ("MLP_tanh", 11)]:
        m = build_model(arch, w_prime, in_ch=c_in, img_h=h_img, img_w=w_img, num_classes=n_cls).to(device)
        opt = build_strict_sgd(m.parameters(), lr=LR)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(x_pool[:b_probe]), y_pool[:b_probe])
        loss.backward()
        opt.step()

        y_n15, mask_n15 = make_regime_labels(y_pool[:15], "clean_plus_15pct_noise", seed=0, num_classes=n_cls)
        ev = eval_split(m, x_pool[:15], y_n15, is_noisy=mask_n15, regime="clean_plus_15pct_noise")
        assert math.isfinite(ev["clean_subset_ce"]) and math.isfinite(ev["noisy_subset_ce"])
        assert abs(ev["clean_noisy_acc_gap"] - (ev["clean_subset_acc"] - ev["noisy_subset_acc"])) < 1e-6

        eq_pr = probe_commutator_pair(m, (x_pool[:b_probe], y_pool[:b_probe]), (x_pool[:b_probe], y_pool[:b_probe]))
        assert eq_pr["C_param_norm"] < 1e-6, f"Smoke equal commutator failed on {arch}: {eq_pr}"

    ch_m = build_model("CNN_relu", 7, in_ch=c_in, img_h=h_img, img_w=w_img, num_classes=n_cls).to(device)
    ch_spec = estimate_cross_hessian_spectrum(ch_m, x_pool[:b_probe], y_pool[:b_probe], n_steps=3, seed=148)
    lam_h = estimate_hessian_lambda_max(ch_m, x_pool[:7], y_pool[:7], n_iters=3, seed=148)
    assert math.isfinite(ch_spec["M_sigma1"]) and ch_spec["M_stable_rank"] >= 1.0 - 1e-6
    assert math.isfinite(lam_h)

    # 2. Automated 2-node Drive preemption/failover test (node1 crash + orphan ep=3 -> node2 clean resume)
    smoke_specs = build_all_specs(
        datasets=["CIFAR10"],
        n_trains=[15],
        model_widths=[("CNN_relu", 7)],
        regimes=["clean_plus_15pct_noise"],
        seeds=[0],
    )
    safe_key = smoke_specs[0]["safe_key"]
    run_key = smoke_specs[0]["run_key"]

    def _synthetic_pool_loader(_ds: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        return x_pool, y_pool, x_te, y_te, n_cls

    with tempfile.TemporaryDirectory() as tmp_root:
        root_p = Path(tmp_root)
        node1_out = root_p / "node1_out"
        fake_drive = root_p / "fake_drive"
        node2_out = root_p / "node2_out"
        node3_out = root_p / "node3_out"

        # (a) node1 runs epochs 0..2, writes resume/{safe_key}.pt at ep=2 & syncs to fake_drive
        run_suite(
            device=device,
            out_dir=node1_out,
            drive_dir=fake_drive,
            specs=smoke_specs,
            dataset_pool_loader=_synthetic_pool_loader,
            axes_datasets=["CIFAR10"],
            axes_n_trains=smoke_n_grid,
            axes_model_widths=["CNN_relu_w7"],
            axes_regimes=["clean_plus_15pct_noise"],
            axes_seeds=[0],
            max_epochs=4,
            probe_epochs_base=[0, 2, 3, 4],
            resume=True,
            resume_every=2,
            batch_size=11,
            ch_batch_size=5,
            ch_steps=2,
            hess_batch_size=7,
            hess_iters=2,
            probe_batch_size=5,
            n_comm_pairs=1,
            stop_after_epoch_for_test=2,
            quiet=True,
        )
        assert (fake_drive / "resume" / f"{safe_key}.pt").is_file(), "Drive mid-run resume .pt missing after ep=2"

        # Simulate crash-orphan ep=3 rows flushed to Drive right before preemption
        orphan_row = json.dumps({"exp_id": EXP_ID, "run_key": run_key, "epoch": 3, "train_acc": 0.123}) + "\n"
        with (fake_drive / f"learning_curves_{EXP_ID}.jsonl").open("a", encoding="utf-8") as f_c:
            f_c.write(orphan_row)
            f_c.write("{truncated_crash_line")
        with (fake_drive / f"metrics_{EXP_ID}.jsonl").open("a", encoding="utf-8") as f_m:
            f_m.write(orphan_row)

        # (b) node2 starts with empty node2_out, hydrates from fake_drive, truncates orphan ep=3, finishes ep=3..4
        sum2 = run_suite(
            device=device,
            out_dir=node2_out,
            drive_dir=fake_drive,
            specs=smoke_specs,
            dataset_pool_loader=_synthetic_pool_loader,
            axes_datasets=["CIFAR10"],
            axes_n_trains=smoke_n_grid,
            axes_model_widths=["CNN_relu_w7"],
            axes_regimes=["clean_plus_15pct_noise"],
            axes_seeds=[0],
            max_epochs=4,
            probe_epochs_base=[0, 2, 3, 4],
            resume=True,
            resume_every=2,
            batch_size=11,
            ch_batch_size=5,
            ch_steps=2,
            hess_batch_size=7,
            hess_iters=2,
            probe_batch_size=5,
            n_comm_pairs=1,
            quiet=True,
        )
        assert not (node2_out / "resume" / f"{safe_key}.pt").exists(), "Local resume .pt not cleaned up on completion"
        assert not (fake_drive / "resume" / f"{safe_key}.pt").exists(), "Drive resume .pt not cleaned up on completion"
        assert (fake_drive / f"checkpoints_{EXP_ID}.jsonl").is_file(), "Drive checkpoints ledger missing"
        assert all(c["passed"] for c in sum2["controls"]), f"Smoke controls failed: {sum2['controls']}"
        assert "hypothesis_audit" in sum2 and "H_0" in sum2["hypothesis_audit"] and "H_1" in sum2["hypothesis_audit"]

        curve_rows = [
            json.loads(ln)
            for ln in (fake_drive / f"learning_curves_{EXP_ID}.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        probe_rows = [
            json.loads(ln)
            for ln in (fake_drive / f"metrics_{EXP_ID}.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert [r["epoch"] for r in curve_rows if r["run_key"] == run_key] == [0, 1, 2, 3, 4], (
            f"Expected exact epochs [0,1,2,3,4] without duplicates, got {[r['epoch'] for r in curve_rows]}"
        )
        assert [r["epoch"] for r in probe_rows if r["run_key"] == run_key] == [0, 2, 3, 4], (
            f"Expected exact probe epochs [0,2,3,4] without duplicates, got {[r['epoch'] for r in probe_rows]}"
        )

        # (c) node3 verifies Level-1 completion skip from Drive emits 0 duplicate rows
        sum3 = run_suite(
            device=device,
            out_dir=node3_out,
            drive_dir=fake_drive,
            specs=smoke_specs,
            dataset_pool_loader=_synthetic_pool_loader,
            axes_datasets=["CIFAR10"],
            axes_n_trains=smoke_n_grid,
            axes_model_widths=["CNN_relu_w7"],
            axes_regimes=["clean_plus_15pct_noise"],
            axes_seeds=[0],
            max_epochs=4,
            probe_epochs_base=[0, 2, 3, 4],
            resume=True,
            resume_every=2,
            batch_size=11,
            ch_batch_size=5,
            ch_steps=2,
            hess_batch_size=7,
            hess_iters=2,
            probe_batch_size=5,
            n_comm_pairs=1,
            quiet=True,
        )
        assert sum3["n_runs_shard"] == 1
        curve_rows_after = [
            json.loads(ln)
            for ln in (node3_out / f"learning_curves_{EXP_ID}.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        assert [r["epoch"] for r in curve_rows_after if r["run_key"] == run_key] == [0, 1, 2, 3, 4]

    print(
        f"[SMOKE PASS] {EXP_ID} nested N_train phase-plane, 4 pure archs (CNN3/MLP3 ReLU & tanh), "
        f"S0 < 1e-6, H0/H1 audit, and 2-node Drive failover verified in {time.time() - t0:.2f}s (device={device})",
        flush=True,
    )


def run_full(
    device: torch.device,
    out_dir: Path,
    data_dir: Path,
    drive_dir: Path | None,
    max_epochs: int = EPOCHS,
    lr: float = LR,
    resume: bool = True,
    num_shards: int = 1,
    shard_id: int = 0,
) -> None:
    specs = build_all_specs()
    assert len(specs) == 600

    def _pool_loader(ds_name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        return load_cifar10_nested_pool(
            ds_name=ds_name,
            data_dir=data_dir,
            device=device,
            n_train_grid=N_TRAINS,
            n_test=N_TEST,
            subset_seed=TRAIN_SUBSET_SEED,
        )

    run_suite(
        device=device,
        out_dir=out_dir,
        drive_dir=drive_dir,
        specs=specs,
        dataset_pool_loader=_pool_loader,
        axes_datasets=DATASETS,
        axes_n_trains=N_TRAINS,
        axes_model_widths=MODEL_WIDTH_TAGS,
        axes_regimes=REGIMES,
        axes_seeds=SEEDS,
        max_epochs=max_epochs,
        probe_epochs_base=PROBE_EPOCHS,
        resume=resume,
        resume_every=RESUME_EVERY,
        num_shards=num_shards,
        shard_id=shard_id,
        lr=lr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="exp148: Sample-Size Overfit Trend & Coherent-to-Memorisation Width-Expansion Crossover (5-Seed)"
    )
    parser.add_argument("--smoke-only", action="store_true", help="Run zero-download coprime-prime self-test and exit.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Local output directory.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Dataset cache directory.")
    parser.add_argument(
        "--drive-results-dir",
        type=str,
        default=os.environ.get("DRIVE_RESULTS_DIR", "").strip(),
        help="Google Drive backup/hydration directory (auto-detects /content/drive/MyDrive/10-chamber-results/<slug> if mounted).",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Total training epochs (default: 160).")
    parser.add_argument("--lr", type=float, default=LR, help="Constant plain-SGD learning rate (default: 0.06).")
    parser.add_argument("--resume", action="store_true", default=True, help="Hydrate from Drive and resume (default: True).")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Disable resume and start fresh.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel shards across GPUs.")
    parser.add_argument("--shard-id", type=int, default=0, help="Zero-based shard index.")
    args = parser.parse_args()

    if args.num_shards < 1 or not (0 <= args.shard_id < args.num_shards):
        raise ValueError(f"Invalid shard_id={args.shard_id} for num_shards={args.num_shards}")
    if args.epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {args.epochs}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_smoke(device)
    if args.smoke_only:
        return

    drive_dir = resolve_drive_results_dir(args.drive_results_dir)
    run_full(
        device=device,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        drive_dir=drive_dir,
        max_epochs=args.epochs,
        lr=args.lr,
        resume=args.resume,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
    )


if __name__ == "__main__":
    main()
