#!/usr/bin/env python3
"""exp151: 5-Seed Unbiased Hutchinson Cross-Hessian Stable-Rank, Power-Iterated w_1(M) Spectrum & Fixed-Quantile tau_2 Bridge.

Corrective append-only confirmatory suite (`151-unbiased-hutchinson-stablerank-and-power-w1-bridge`, 300 runs, shardable):
1. Replaces 10-step Lanczos tridiagonal trace `tr(T_10)/lam_max(T_10)` (structurally capped <= 10) with:
   - Unbiased Rademacher Hutchinson `M_stable_rank_hutch = ((1/m) sum_r ||M z_r||_2^2) / sigma_1(M)^2` (`m = 16`),
   - Exact `32 x 32` Gram SVD `V_sample_stable_rank` of per-sample gradients `V_sample = [g(x_1), ..., g(x_32)]`,
   - Side-by-side legacy `M_stable_rank_lanczos10` for direct metrological calibration.
2. Replaces 0-iteration random Gaussian `w_1(M)` projection with 14-step alternating `M^T M` power iteration,
   measuring untruncated `w1_fft_low_frac` and pure plain-SGD (`mom=0, wd=0`) `(H_theta, M)` lock-on
   (`top1_abs_cos_v1H_u1M`, `u1_rayleigh_vs_lam1`).
3. Replaces fixed top-10-pair `tau_2` selection with constant top-5% quantile selection on bias-augmented,
   incoming-norm-scaled penultimate units (`tau2_top5pct_eff`, `tau2_top5pct_raw`, `tau2_unaligned_ctrl`)
   across `pure_clean`, `clean_plus_15pct_noise`, and `full_random_control`.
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
for _cand_dir in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent.parent / "fleet"):
    if _cand_dir.is_dir() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

from npz_store import StructuredNPZStore  # noqa: E402

# ==============================================================================
# Fixed Experiment Matrix & Hyperparameters (300 runs = 1 x 2 x 10 x 3 x 5)
# ==============================================================================
EXP_ID = "exp151"
EXP_SLUG = "exp151-unbiased-hutchinson-stablerank-and-power-w1-bridge"
SETTING_ID = "151-unbiased-hutchinson-stablerank-and-power-w1-bridge"

DATASETS: list[str] = ["CIFAR10"]
NUM_CLASSES = 10
N_TRAINS: list[int] = [1000, 4000]
N_TEST = 10000
TRAIN_SUBSET_SEED = 15100
NOISE_FRACTION = 0.15

MODEL_WIDTHS: list[tuple[str, int]] = [
    ("CNN_relu", 32),
    ("CNN_relu", 128),
    ("CNN_relu", 256),
    ("CNN_tanh", 32),
    ("CNN_tanh", 128),
    ("CNN_tanh", 256),
    ("MLP_relu", 128),
    ("MLP_relu", 512),
    ("MLP_tanh", 128),
    ("MLP_tanh", 512),
]
MODEL_WIDTH_TAGS: list[str] = [f"{arch}_w{w}" for arch, w in MODEL_WIDTHS]

REGIMES: list[str] = [
    "pure_clean",
    "clean_plus_15pct_noise",
    "full_random_control",
]
SEEDS: list[int] = [0, 1, 2, 3, 4]

EPOCHS = 120
PROBE_EPOCHS: list[int] = [0, 2, 5, 10, 20, 40, 60, 90, 120]

BATCH_SIZE = 64
LR = 0.05
STRICT_MOMENTUM = 0.0
STRICT_WD = 0.0

CH_BATCH_SIZE = 32
CH_POWER_ITERS = 14
CH_HUTCH_SAMPLES = 16
CH_LANCZOS_STEPS = 10
FFT_LOW_RADIUS = 0.35
TAU_TOP_QUANTILE = 0.05

HESSIAN_BATCH_SIZE = 128
HESSIAN_POWER_ITERS = 12
PROBE_BATCH_SIZE = 64
N_COMM_PAIRS = 4
ETA_PROBE = 0.01

RESUME_EVERY = 10
DRIVE_SYNC_INTERVAL_SEC = 60.0
COHERENT_GAP_THRESHOLD = 0.25

H0_STATEMENT = (
    "When measured with uncapped unbiased Rademacher Hutchinson stableRank(M) = ||M||_F^2 / sigma_1(M)^2 "
    "and exact sample-Gram stableRank(V_sample) under plain zero-WD CE-SGD (mom=0, wd=0), Cross-Hessian "
    "stable rank scales proportionally with width W (> 1.50x) already during the pre-memorization coherent "
    "phase (clean_subset_acc - noisy_subset_acc >= 0.25) rather than remaining width-compressed relative to "
    "active memorization, OR 14-step power-iterated principal vectors fail to lock u_1(M) onto v_1(H_theta) "
    "under plain SGD, OR fixed top-5% effective tau_2 fails to contract below unaligned controls."
)
H1_STATEMENT = (
    "Across 5 seeds, nested class-balanced CIFAR-10 subsets N_train in {1000, 4000}, and both ReLU and tanh "
    "normalization-free skip-free architectures (PlainCNN3 W in {32, 128, 256}; PlainMLP3 W in {128, 512}) "
    "under plain CE-SGD (lr=0.05, mom=0.0, wd=0.0, 120 epochs): (i) exact sample-Gram stableRank(V_sample) "
    "and unbiased Hutchinson stableRank(M) remain compressed and nearly width-invariant (<= 1.50x) during "
    "coherent fitting while expanding during active noisy-label memorization; (ii) 14-step power-iterated "
    "u_1(M) locks onto v_1(H_theta) under plain SGD while providing an untruncated w_1(M) 2D-FFT spectrum; "
    "and (iii) constant top-5% bias-and-norm-aware tau_2 contracts below unaligned controls."
)
REJECTION_CRITERION = (
    "Falsified if synthetic ground-truth estimator controls fail (rank-1 low-frequency w_1(M) FFT <= 0.90 "
    "or full-rank identity Hutchinson control <= 0.65 * D), if max(S0_identical_control) >= 1e-6, if "
    "coherent-phase width ratio W_max/W_min exceeds 1.50x on both ReLU and tanh without active-memorization "
    "expansion at N_train=1000, or if plain-SGD |<v_1(H_theta), u_1(M)>| fails to exceed random baseline."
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
    "M_sigma1_power",
    "M_frob_sq_hutch",
    "M_stable_rank_hutch",
    "M_stable_rank_lanczos10",
    "V_sample_sigma1",
    "V_sample_stable_rank",
    "w1_fft_low_frac",
    "hessian_lambda_max",
    "eos_ratio",
    "top1_abs_cos_v1H_u1M",
    "u1_rayleigh_vs_lam1",
    "cos_p95_in",
    "tau2_top5pct_raw",
    "tau2_top5pct_eff",
    "tau2_unaligned_ctrl",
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
    """3-conv + GAP + linear classifier, zero normalization, zero residual skip."""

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

    def penultimate_augmented_pairs(self) -> tuple[torch.Tensor, torch.Tensor]:
        w_in = self.conv3.weight.detach().reshape(self.conv3.out_channels, -1)
        b_in = self.conv3.bias.detach().unsqueeze(1) if self.conv3.bias is not None else torch.zeros((w_in.size(0), 1), device=w_in.device)
        w_aug = torch.cat([w_in, b_in], dim=1)
        v_out = self.head.weight.detach().t().contiguous()
        return w_aug, v_out


class PlainMLP3(nn.Module):
    """3-hidden-layer + linear classifier, zero normalization, zero residual skip."""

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

    def penultimate_augmented_pairs(self) -> tuple[torch.Tensor, torch.Tensor]:
        w_in = self.fc3.weight.detach()
        b_in = self.fc3.bias.detach().unsqueeze(1) if self.fc3.bias is not None else torch.zeros((w_in.size(0), 1), device=w_in.device)
        w_aug = torch.cat([w_in, b_in], dim=1)
        v_out = self.head.weight.detach().t().contiguous()
        return w_aug, v_out


def assert_zero_norm_zero_skip(model: nn.Module) -> None:
    assert isinstance(model, (PlainCNN3, PlainMLP3)), f"Unexpected model class: {type(model)}"
    assert getattr(model, "has_residual_skip", True) is False, "Residual skip connections are forbidden"
    rms_cls = getattr(nn, "RMSNorm", None)
    for mod in model.modules():
        assert not isinstance(mod, FORBIDDEN_NORM_TYPES), f"Forbidden normalization module: {type(mod)}"
        if rms_cls is not None:
            assert not isinstance(mod, rms_cls), f"Forbidden RMSNorm module: {type(mod)}"
        cls_lower = type(mod).__name__.lower()
        assert "norm" not in cls_lower, f"Forbidden norm-like module detected: {type(mod).__name__}"
        if isinstance(mod, nn.ReLU):
            assert mod.inplace is False, "ReLU must use inplace=False"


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
# Nested Class-Balanced CIFAR-10 Loader (Fixed 2*x - 1 Scaling)
# ==============================================================================
def build_nested_balanced_order(
    targets: list[int] | np.ndarray,
    n_train_grid: list[int],
    num_classes: int = NUM_CLASSES,
    subset_seed: int = TRAIN_SUBSET_SEED,
) -> list[int]:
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
        assert per_cls > prev_per_cls, f"Non-increasing tier: {n_tr}"
        tier: list[int] = []
        for c in range(num_classes):
            assert len(by_class[c]) >= per_cls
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
        raise ValueError(f"exp151 uses CIFAR10 only, got {ds_name}")

    data_dir.mkdir(parents=True, exist_ok=True)
    ds_tr = CIFAR10(root=str(data_dir), train=True, download=True)
    ds_te = CIFAR10(root=str(data_dir), train=False, download=True)

    y_tr_all = np.asarray(ds_tr.targets, dtype=np.int64)
    y_te_all = np.asarray(ds_te.targets, dtype=np.int64)

    nested_idx = np.asarray(
        build_nested_balanced_order(y_tr_all, n_train_grid=n_train_grid, num_classes=NUM_CLASSES, subset_seed=subset_seed),
        dtype=np.int64,
    )
    te_idx = np.arange(min(n_test, len(y_te_all)), dtype=np.int64)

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
    n = int(y_clean.numel())
    y_cpu = y_clean.detach().cpu().numpy().copy()

    if regime == "pure_clean":
        is_noisy = np.zeros(n, dtype=bool)
        return torch.from_numpy(y_cpu).to(y_clean.device), torch.from_numpy(is_noisy).to(y_clean.device)

    if regime == "clean_plus_15pct_noise":
        n_flip = max(1, int(round(noise_fraction * n)))
        rng = np.random.default_rng(151100 + seed * 101 + n * 7)
        flip_idx = rng.choice(n, size=n_flip, replace=False)
        offsets = rng.integers(1, num_classes, size=n_flip, dtype=np.int64)
        y_noisy = y_cpu.copy()
        y_noisy[flip_idx] = (y_cpu[flip_idx] + offsets) % num_classes
        is_noisy = np.zeros(n, dtype=bool)
        is_noisy[flip_idx] = True
        return torch.from_numpy(y_noisy).to(y_clean.device), torch.from_numpy(is_noisy).to(y_clean.device)

    if regime == "full_random_control":
        rng = np.random.default_rng(151500 + seed * 101 + n * 7)
        y_rand = rng.integers(0, num_classes, size=n, dtype=np.int64)
        is_noisy = y_rand != y_cpu
        return torch.from_numpy(y_rand).to(y_clean.device), torch.from_numpy(is_noisy).to(y_clean.device)

    raise ValueError(f"Unknown regime: {regime}")


def check_memorized_now(regime: str, train_acc: float, noisy_subset_acc: float) -> bool:
    if regime == "clean_plus_15pct_noise":
        return bool(math.isfinite(noisy_subset_acc) and noisy_subset_acc >= 0.95)
    if regime == "full_random_control":
        return bool(math.isfinite(train_acc) and train_acc >= 0.95)
    return bool(math.isfinite(train_acc) and train_acc >= 0.99)


# ==============================================================================
# Core Probes: Unbiased Hutchinson Cross-Hessian, Power-Iterated w_1(M) 2D-FFT,
# Exact Sample-Gram Rank, HVP Lock-On, Fixed-Quantile tau_2, and Commutator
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
        clean_ce, noisy_ce, clean_acc, noisy_acc, acc_gap = ce, float("nan"), acc, float("nan"), float("nan")
    elif is_noisy is not None:
        clean_ce = (clean_ce_sum / clean_n) if clean_n > 0 else float("nan")
        noisy_ce = (noisy_ce_sum / noisy_n) if noisy_n > 0 else float("nan")
        clean_acc = (clean_ok / clean_n) if clean_n > 0 else float("nan")
        noisy_acc = (noisy_ok / noisy_n) if noisy_n > 0 else float("nan")
        acc_gap = (clean_acc - noisy_acc) if (math.isfinite(clean_acc) and math.isfinite(noisy_acc)) else float("nan")
    else:
        clean_ce = noisy_ce = clean_acc = noisy_acc = acc_gap = float("nan")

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


def compute_w1_fft_low_frac(w_img: torch.Tensor, radius_cutoff: float = FFT_LOW_RADIUS) -> float:
    """Compute fraction of 2D spatial Fourier energy inside radial frequency disk `r <= radius_cutoff`."""
    if w_img.ndim != 4:
        return float("nan")
    _, _, h, w = w_img.shape
    f2 = torch.fft.fftshift(torch.fft.fft2(w_img.detach().to(torch.float32), norm="ortho"), dim=(-2, -1))
    power = f2.real * f2.real + f2.imag * f2.imag
    tot = float(power.sum().item())
    if not math.isfinite(tot) or tot <= 1e-24:
        return float("nan")
    fy = torch.fft.fftshift(torch.fft.fftfreq(h, device=w_img.device))
    fx = torch.fft.fftshift(torch.fft.fftfreq(w, device=w_img.device))
    gy, gx = torch.meshgrid(fy, fx, indexing="ij")
    mask = (gx * gx + gy * gy) <= (radius_cutoff * radius_cutoff)
    low = float(power[:, :, mask].sum().item())
    return low / tot


def run_linear_operator_power_and_hutchinson(
    apply_m: Callable[[torch.Tensor], torch.Tensor | None],
    apply_mt: Callable[[torch.Tensor], torch.Tensor | None],
    x_shape: torch.Size,
    device: torch.device,
    dtype: torch.dtype,
    power_iters: int = CH_POWER_ITERS,
    hutch_samples: int = CH_HUTCH_SAMPLES,
    lanczos_steps: int = CH_LANCZOS_STEPS,
    seed: int = 0,
) -> dict[str, Any] | None:
    """Generic unbiased power-iteration + Rademacher Hutchinson + legacy Lanczos-10 routine on linear `M`."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # 1. Alternating M / M^T power iteration -> true (sigma_1, u_1, w_1)
    w_vec = torch.randn(x_shape, generator=gen, dtype=dtype).to(device)
    w_vec = w_vec / (w_vec.norm() + 1e-12)
    u_vec: torch.Tensor | None = None
    sigma1 = 0.0

    for _ in range(power_iters):
        u_raw = apply_m(w_vec)
        if u_raw is None:
            return None
        u_nrm = float(u_raw.norm().item())
        if not math.isfinite(u_nrm):
            return None
        if u_nrm < 1e-16:
            return {
                "sigma1_power": 0.0,
                "frob_sq_hutch": 0.0,
                "stable_rank_hutch": 1.0,
                "stable_rank_lanczos10": 1.0,
                "u1": torch.zeros_like(u_raw),
                "w1": w_vec,
                "w1_fft_low_frac": compute_w1_fft_low_frac(w_vec),
            }
        u_vec = u_raw / u_nrm
        w_raw = apply_mt(u_vec)
        if w_raw is None:
            return None
        w_nrm = float(w_raw.norm().item())
        if not math.isfinite(w_nrm) or w_nrm < 1e-16:
            sigma1 = u_nrm
            break
        w_vec = w_raw / w_nrm

    u_fin = apply_m(w_vec)
    if u_fin is None:
        return None
    sigma1 = float(u_fin.norm().item())
    if not math.isfinite(sigma1):
        return None
    u_vec = u_fin / max(sigma1, 1e-16)

    # 2. Unbiased Rademacher Hutchinson trace E[||M z||_2^2] = ||M||_F^2
    hutch_acc = 0.0
    for _ in range(hutch_samples):
        z_bits = torch.randint(0, 2, x_shape, generator=gen, dtype=torch.int8)
        z = (z_bits.to(dtype=dtype) * 2.0 - 1.0).to(device)
        mz = apply_m(z)
        if mz is None:
            return None
        sq = float(torch.sum(mz * mz).item())
        if not math.isfinite(sq):
            return None
        hutch_acc += sq
    frob_sq_hutch = hutch_acc / max(hutch_samples, 1)
    sr_hutch = (frob_sq_hutch / (sigma1 * sigma1)) if sigma1 > 1e-14 else 1.0

    # 3. Side-by-side legacy 10-step Lanczos tridiagonal trace tr(T_k)/lam_max(T_k)
    q_prev = torch.zeros(x_shape, device=device, dtype=dtype)
    q = torch.randn(x_shape, generator=gen, dtype=dtype).to(device)
    q = q / (q.norm() + 1e-12)
    alphas: list[float] = []
    betas: list[float] = []
    basis: list[torch.Tensor] = []
    for step in range(lanczos_steps):
        basis.append(q)
        mq = apply_m(q)
        if mq is None:
            return None
        wq = apply_mt(mq)
        if wq is None:
            return None
        alpha = float((q * wq).sum().item())
        if not math.isfinite(alpha):
            return None
        alphas.append(alpha)
        wq = wq - alpha * q
        if step > 0:
            wq = wq - betas[-1] * q_prev
        for b in basis:
            wq = wq - float((wq * b).sum().item()) * b
        beta = float(wq.norm().item())
        if not math.isfinite(beta) or beta < 1e-12:
            break
        if step < lanczos_steps - 1:
            betas.append(beta)
            q_prev = q
            q = wq / beta

    if alphas:
        k = len(alphas)
        t_mat = np.zeros((k, k), dtype=np.float64)
        for i in range(k):
            t_mat[i, i] = alphas[i]
            if i < len(betas):
                t_mat[i, i + 1] = betas[i]
                t_mat[i + 1, i] = betas[i]
        eigs = np.maximum(np.linalg.eigvalsh(t_mat), 0.0)
        lmax = float(np.max(eigs))
        lsum = float(np.sum(eigs))
        sr_lanczos = (lsum / lmax) if lmax > 1e-24 else 1.0
    else:
        sr_lanczos = 1.0

    return {
        "sigma1_power": sigma1,
        "frob_sq_hutch": frob_sq_hutch,
        "stable_rank_hutch": sr_hutch,
        "stable_rank_lanczos10": sr_lanczos,
        "u1": u_vec.detach(),
        "w1": w_vec.detach(),
        "w1_fft_low_frac": compute_w1_fft_low_frac(w_vec),
    }


def probe_cross_hessian_and_sample_gram(
    model: nn.Module,
    x_ch: torch.Tensor,
    y_ch: torch.Tensor,
    power_iters: int = CH_POWER_ITERS,
    hutch_samples: int = CH_HUTCH_SAMPLES,
    lanczos_steps: int = CH_LANCZOS_STEPS,
    seed: int = 0,
) -> tuple[dict[str, float], torch.Tensor | None]:
    """Compute unbiased Cross-Hessian metrics + exact per-sample gradient Gram stableRank + left vector `u_1(M)`."""
    nan_out = {
        "M_sigma1_power": float("nan"),
        "M_frob_sq_hutch": float("nan"),
        "M_stable_rank_hutch": float("nan"),
        "M_stable_rank_lanczos10": float("nan"),
        "V_sample_sigma1": float("nan"),
        "V_sample_stable_rank": float("nan"),
        "w1_fft_low_frac": float("nan"),
    }
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]

    # Part A: Exact per-sample gradient Gram matrix G = V V^T in R^(B x B) (zero truncation, zero MC variance)
    bsz = int(x_ch.size(0))
    per_sample_grads: list[torch.Tensor] = []
    for i in range(bsz):
        gi = _grad_vec(model, x_ch[i : i + 1], y_ch[i : i + 1])
        if gi is None:
            model.zero_grad(set_to_none=True)
            return nan_out, None
        per_sample_grads.append(gi)
    v_mat = torch.stack(per_sample_grads, dim=0)  # [B, P]
    gram = (v_mat @ v_mat.t()).detach().cpu().numpy().astype(np.float64)
    g_eigs = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    g_max = float(np.max(g_eigs)) if g_eigs.size > 0 else 0.0
    g_sum = float(np.sum(g_eigs)) if g_eigs.size > 0 else 0.0
    v_sigma1 = math.sqrt(g_max / max(bsz, 1)) if g_max > 0.0 else 0.0
    v_sr = (g_sum / g_max) if g_max > 1e-24 else 1.0
    del per_sample_grads, v_mat

    # Part B: Input-parameter Cross-Hessian M = D_x g_theta(x_B) via exact Pearlmutter JVP & reverse VJP
    x_req = x_ch.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        logits = model(x_req)
        if not torch.isfinite(logits).all():
            model.zero_grad(set_to_none=True)
            return nan_out, None
        loss = F.cross_entropy(logits, y_ch)
        if not torch.isfinite(loss):
            model.zero_grad(set_to_none=True)
            return nan_out, None
        g_theta = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
        g_parts = [g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for g, p in zip(g_theta, params)]
        g_flat = torch.cat(g_parts)
        if not torch.isfinite(g_flat).all():
            model.zero_grad(set_to_none=True)
            return nan_out, None
        if not g_flat.requires_grad:
            model.zero_grad(set_to_none=True)
            return {
                "M_sigma1_power": 0.0,
                "M_frob_sq_hutch": 0.0,
                "M_stable_rank_hutch": 1.0,
                "M_stable_rank_lanczos10": 1.0,
                "V_sample_sigma1": v_sigma1,
                "V_sample_stable_rank": v_sr,
                "w1_fft_low_frac": float("nan"),
            }, torch.zeros_like(g_flat.detach())

        u_aux = torch.zeros_like(g_flat, requires_grad=True)
        mt_u_aux_tup = torch.autograd.grad(g_flat, x_req, grad_outputs=u_aux, create_graph=True, allow_unused=True)
        mt_u_aux = mt_u_aux_tup[0]
        if mt_u_aux is None or not mt_u_aux.requires_grad:
            model.zero_grad(set_to_none=True)
            return {
                "M_sigma1_power": 0.0,
                "M_frob_sq_hutch": 0.0,
                "M_stable_rank_hutch": 1.0,
                "M_stable_rank_lanczos10": 1.0,
                "V_sample_sigma1": v_sigma1,
                "V_sample_stable_rank": v_sr,
                "w1_fft_low_frac": float("nan"),
            }, torch.zeros_like(g_flat.detach())

        def _apply_m(v_x: torch.Tensor) -> torch.Tensor | None:
            dot_vx = (mt_u_aux * v_x).sum()
            mv_tup = torch.autograd.grad(dot_vx, u_aux, retain_graph=True, allow_unused=True)
            if mv_tup[0] is None:
                return torch.zeros_like(g_flat.detach())
            out = mv_tup[0].detach()
            return out if torch.isfinite(out).all() else None

        def _apply_mt(u_th: torch.Tensor) -> torch.Tensor | None:
            mtu_tup = torch.autograd.grad(g_flat, x_req, grad_outputs=u_th, retain_graph=True, allow_unused=True)
            if mtu_tup[0] is None:
                return torch.zeros_like(x_req.detach())
            out = mtu_tup[0].detach()
            return out if torch.isfinite(out).all() else None

        op_res = run_linear_operator_power_and_hutchinson(
            apply_m=_apply_m,
            apply_mt=_apply_mt,
            x_shape=x_req.shape,
            device=x_req.device,
            dtype=x_req.dtype,
            power_iters=power_iters,
            hutch_samples=hutch_samples,
            lanczos_steps=lanczos_steps,
            seed=seed,
        )

    model.zero_grad(set_to_none=True)
    if op_res is None:
        return nan_out, None

    return {
        "M_sigma1_power": float(op_res["sigma1_power"]),
        "M_frob_sq_hutch": float(op_res["frob_sq_hutch"]),
        "M_stable_rank_hutch": float(op_res["stable_rank_hutch"]),
        "M_stable_rank_lanczos10": float(op_res["stable_rank_lanczos10"]),
        "V_sample_sigma1": v_sigma1,
        "V_sample_stable_rank": v_sr,
        "w1_fft_low_frac": float(op_res["w1_fft_low_frac"]),
    }, op_res["u1"]


def estimate_hessian_and_lockon(
    model: nn.Module,
    x_sub: torch.Tensor,
    y_sub: torch.Tensor,
    u1_m: torch.Tensor | None,
    n_iters: int = HESSIAN_POWER_ITERS,
    seed: int = 0,
) -> dict[str, float]:
    """Exact HVP top Hessian eigenpair `(lambda_max, v_1(H_theta))` + alignment & Rayleigh ratio of `u_1(M)`."""
    nan_out = {
        "hessian_lambda_max": float("nan"),
        "top1_abs_cos_v1H_u1M": float("nan"),
        "u1_rayleigh_vs_lam1": float("nan"),
    }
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
            return nan_out
        loss = F.cross_entropy(logits, y_sub)
        if not torch.isfinite(loss):
            model.zero_grad(set_to_none=True)
            return nan_out
        grads = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
        if not any(g is not None and g.requires_grad for g in grads):
            model.zero_grad(set_to_none=True)
            return {"hessian_lambda_max": 0.0, "top1_abs_cos_v1H_u1M": 0.0, "u1_rayleigh_vs_lam1": 0.0}

        def _hvp(vec_flat: torch.Tensor) -> torch.Tensor | None:
            v_list: list[torch.Tensor] = []
            offset = 0
            for p in params:
                n_el = p.numel()
                v_list.append(vec_flat[offset : offset + n_el].view_as(p))
                offset += n_el
            active_terms = [(g * v).sum() for g, v in zip(grads, v_list) if g is not None and g.requires_grad]
            if not active_terms:
                return torch.zeros_like(vec_flat)
            gv = sum(active_terms)
            hv_tup = torch.autograd.grad(gv, params, retain_graph=True, allow_unused=True)
            hv_flat = torch.cat(
                [h.detach().reshape(-1) if h is not None else torch.zeros_like(p).reshape(-1) for h, p in zip(hv_tup, params)]
            )
            return hv_flat if torch.isfinite(hv_flat).all() else None

        for _ in range(n_iters):
            hv_flat = _hvp(v_flat)
            if hv_flat is None:
                model.zero_grad(set_to_none=True)
                return nan_out
            rayleigh = float(torch.dot(v_flat, hv_flat).item())
            hv_norm = float(hv_flat.norm().item())
            if not math.isfinite(hv_norm) or hv_norm < 1e-12:
                lam = max(0.0, rayleigh) if math.isfinite(rayleigh) else float("nan")
                break
            v_flat = hv_flat / hv_norm
            lam = rayleigh

        abs_cos = float("nan")
        u1_rayleigh_ratio = float("nan")
        if u1_m is not None and u1_m.numel() == n_params:
            u_nrm = float(u1_m.norm().item())
            if u_nrm > 1e-12 and math.isfinite(lam) and abs(lam) > 1e-12:
                u_unit = u1_m / u_nrm
                abs_cos = abs(float(torch.dot(v_flat, u_unit).item()))
                hu = _hvp(u_unit)
                if hu is not None:
                    u_ray = float(torch.dot(u_unit, hu).item())
                    u1_rayleigh_ratio = u_ray / lam

    model.zero_grad(set_to_none=True)
    return {
        "hessian_lambda_max": lam,
        "top1_abs_cos_v1H_u1M": abs_cos,
        "u1_rayleigh_vs_lam1": u1_rayleigh_ratio,
    }


@torch.no_grad()
def probe_fixed_quantile_tau2(
    model: PlainCNN3 | PlainMLP3,
    top_quantile: float = TAU_TOP_QUANTILE,
) -> dict[str, float]:
    """Constant top-5% quantile emergent `tau_2` on bias-augmented, incoming-norm-weighted penultimate units."""
    w_aug, v_out = model.penultimate_augmented_pairs()
    u_cnt = int(w_aug.size(0))
    if u_cnt < 4:
        return {
            "cos_p95_in": float("nan"),
            "tau2_top5pct_raw": float("nan"),
            "tau2_top5pct_eff": float("nan"),
            "tau2_unaligned_ctrl": float("nan"),
        }

    w_norms = w_aug.norm(dim=1, keepdim=True).clamp(min=1e-12)
    w_unit = w_aug / w_norms
    cos_mat = w_unit @ w_unit.t()
    idx_i, idx_j = torch.triu_indices(u_cnt, u_cnt, offset=1, device=w_aug.device)
    pair_cos = cos_mat[idx_i, idx_j]
    n_pairs = int(pair_cos.numel())

    v_eff = v_out * w_norms  # scale-invariant effective outgoing weight ||[w_j, b_j]|| v_j

    def _pairwise_tau2(vecs: torch.Tensor, sel: torch.Tensor) -> float:
        va = vecs[idx_i[sel]]
        vb = vecs[idx_j[sel]]
        num = (va * va).sum(dim=1) + (vb * vb).sum(dim=1)
        den = ((va + vb) ** 2).sum(dim=1).clamp(min=1e-20)
        vals = num / den
        return float(vals.median().item()) if vals.numel() > 0 else float("nan")

    k_top = max(1, int(round(top_quantile * n_pairs)))
    top_order = torch.argsort(pair_cos, descending=True)
    top_sel = top_order[:k_top]
    cos_p95 = float(pair_cos[top_sel[-1]].item())

    unaligned_mask = pair_cos.abs() <= 0.05
    if int(unaligned_mask.sum().item()) >= 1:
        unaligned_sel = torch.nonzero(unaligned_mask, as_tuple=False).squeeze(1)
    else:
        abs_order = torch.argsort(pair_cos.abs())
        unaligned_sel = abs_order[: max(1, int(round(0.10 * n_pairs)))]

    return {
        "cos_p95_in": cos_p95,
        "tau2_top5pct_raw": _pairwise_tau2(v_out, top_sel),
        "tau2_top5pct_eff": _pairwise_tau2(v_eff, top_sel),
        "tau2_unaligned_ctrl": _pairwise_tau2(v_eff, unaligned_sel),
    }


def probe_commutator_pair(
    model: nn.Module,
    b1: tuple[torch.Tensor, torch.Tensor],
    b2: tuple[torch.Tensor, torch.Tensor],
    eta: float = ETA_PROBE,
) -> dict[str, float]:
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
    return {"C_param_norm": c_raw / denom, "C_param_raw": c_raw}


# ==============================================================================
# Falsifiable H_0 / H_1 Hypothesis Audit Builder
# ==============================================================================
def build_hypothesis_audit(store: StructuredNPZStore) -> dict[str, Any]:
    rg_map = store.axis_index["regime"]
    mw_map = store.axis_index["model_width"]
    nt_map = store.axis_index["n_train"]

    p_m = store.metric_index["probes"]
    sr_hutch_col = p_m["M_stable_rank_hutch"]
    sr_v_col = p_m["V_sample_stable_rank"]
    sr_l10_col = p_m["M_stable_rank_lanczos10"]
    gap_col = p_m["clean_noisy_acc_gap"]
    mem_col = p_m["memorized_reached"]
    noisy_col = p_m["noisy_subset_acc"]
    cos_lock_col = p_m["top1_abs_cos_v1H_u1M"]
    fft_col = p_m["w1_fft_low_frac"]
    tau_eff_col = p_m["tau2_top5pct_eff"]
    tau_ctrl_col = p_m["tau2_unaligned_ctrl"]

    family_report: dict[str, Any] = {}
    act_verdicts: dict[str, list[bool]] = {"relu": [], "tanh": []}

    if "clean_plus_15pct_noise" in rg_map:
        r_n15 = rg_map["clean_plus_15pct_noise"]
        by_arch: dict[str, list[tuple[int, str]]] = {}
        for mw_tag in store.axes["model_width"]:
            arch_part, w_part = mw_tag.rsplit("_w", 1)
            by_arch.setdefault(arch_part, []).append((int(w_part), mw_tag))

        small_nt = [nt_map[nt] for nt in store.axes["n_train"] if nt <= 1000] or [0]

        for arch_name, w_list in sorted(by_arch.items()):
            w_sorted = sorted(w_list, key=lambda t: t[0])
            if len(w_sorted) < 2:
                family_report[arch_name] = {"status": "single_width_only"}
                continue
            w_min_val, mw_min = w_sorted[0]
            w_max_val, mw_max = w_sorted[-1]
            i_min, i_max = mw_map[mw_min], mw_map[mw_max]

            p_min = store.arrays["probes"][0, :, i_min, r_n15, :, :, :]
            p_max = store.arrays["probes"][0, :, i_max, r_n15, :, :, :]

            coh_min = (p_min[..., gap_col] >= COHERENT_GAP_THRESHOLD) & (p_min[..., mem_col] < 0.5)
            coh_max = (p_max[..., gap_col] >= COHERENT_GAP_THRESHOLD) & (p_max[..., mem_col] < 0.5)

            def _mean_masked(arr: np.ndarray, mask: np.ndarray, col: int) -> float:
                m_fin = mask & np.isfinite(arr[..., col])
                return float(np.mean(arr[..., col][m_fin])) if np.any(m_fin) else float("nan")

            coh_hutch_min = _mean_masked(p_min, coh_min, sr_hutch_col)
            coh_hutch_max = _mean_masked(p_max, coh_max, sr_hutch_col)
            coh_hutch_ratio = (coh_hutch_max / coh_hutch_min) if (math.isfinite(coh_hutch_min) and coh_hutch_min > 1e-12 and math.isfinite(coh_hutch_max)) else float("nan")

            coh_v_min = _mean_masked(p_min, coh_min, sr_v_col)
            coh_v_max = _mean_masked(p_max, coh_max, sr_v_col)
            coh_v_ratio = (coh_v_max / coh_v_min) if (math.isfinite(coh_v_min) and coh_v_min > 1e-12 and math.isfinite(coh_v_max)) else float("nan")

            # Active memorization window (0.35 <= noisy_subset_acc < 0.95) vs post-interpolation (noisy_subset_acc >= 0.95)
            p_max_sm = p_max[small_nt]
            act_mem_max = (p_max_sm[..., noisy_col] >= 0.35) & (p_max_sm[..., noisy_col] < 0.95)
            post_mem_max = p_max_sm[..., mem_col] >= 0.5

            act_hutch_max = _mean_masked(p_max_sm, act_mem_max, sr_hutch_col)
            act_v_max = _mean_masked(p_max_sm, act_mem_max, sr_v_col)
            post_hutch_max = _mean_masked(p_max_sm, post_mem_max, sr_hutch_col)
            post_v_max = _mean_masked(p_max_sm, post_mem_max, sr_v_col)

            all_fin = np.isfinite(p_max[..., cos_lock_col])
            mean_lockon = float(np.mean(p_max[..., cos_lock_col][all_fin])) if np.any(all_fin) else float("nan")
            fft_fin = np.isfinite(p_max[..., fft_col])
            mean_fft = float(np.mean(p_max[..., fft_col][fft_fin])) if np.any(fft_fin) else float("nan")

            tau_fin = np.isfinite(p_max[..., tau_eff_col]) & np.isfinite(p_max[..., tau_ctrl_col])
            mean_tau_eff = float(np.mean(p_max[..., tau_eff_col][tau_fin])) if np.any(tau_fin) else float("nan")
            mean_tau_ctrl = float(np.mean(p_max[..., tau_ctrl_col][tau_fin])) if np.any(tau_fin) else float("nan")

            evaluated = math.isfinite(coh_v_ratio) and math.isfinite(mean_lockon)
            fam_ok = bool(
                evaluated
                and (coh_v_ratio <= 1.50 or (math.isfinite(coh_hutch_ratio) and coh_hutch_ratio <= 1.50))
                and mean_lockon > 0.15
                and (not math.isfinite(mean_tau_eff) or mean_tau_eff < mean_tau_ctrl)
            )
            act_kind = "relu" if arch_name.endswith("relu") else "tanh"
            if evaluated:
                act_verdicts[act_kind].append(fam_ok)

            family_report[arch_name] = {
                "w_min": w_min_val,
                "w_max": w_max_val,
                "coherent_M_stable_rank_hutch_w_min": coh_hutch_min,
                "coherent_M_stable_rank_hutch_w_max": coh_hutch_max,
                "coherent_M_stable_rank_hutch_width_ratio": coh_hutch_ratio,
                "coherent_V_sample_stable_rank_w_min": coh_v_min,
                "coherent_V_sample_stable_rank_w_max": coh_v_max,
                "coherent_V_sample_width_ratio": coh_v_ratio,
                "coherent_M_stable_rank_lanczos10_w_max": _mean_masked(p_max, coh_max, sr_l10_col),
                "active_mem_M_stable_rank_hutch_w_max": act_hutch_max,
                "active_mem_V_sample_stable_rank_w_max": act_v_max,
                "post_interp_M_stable_rank_hutch_w_max": post_hutch_max,
                "post_interp_V_sample_stable_rank_w_max": post_v_max,
                "mean_plain_sgd_lockon_cos": mean_lockon,
                "mean_power_w1_fft_low_frac": mean_fft,
                "mean_tau2_top5pct_eff": mean_tau_eff,
                "mean_tau2_unaligned_ctrl": mean_tau_ctrl,
                "evaluated": evaluated,
                "passed_family_gate": fam_ok if evaluated else None,
            }

    both_eval = bool(act_verdicts["relu"] and act_verdicts["tanh"])
    if not both_eval:
        verdict = "PENDING_FULL_SHARD_MERGE"
    else:
        verdict = (
            "H1_SUPPORTED_BOTH_RELU_AND_TANH"
            if (any(act_verdicts["relu"]) and any(act_verdicts["tanh"]))
            else "H1_REJECTED"
        )

    return {
        "H_0": H0_STATEMENT,
        "H_1": H1_STATEMENT,
        "rejection_criterion": REJECTION_CRITERION,
        "coherent_gap_threshold": COHERENT_GAP_THRESHOLD,
        "verdict": verdict,
        "families": family_report,
    }


# ==============================================================================
# Drive Pre-Hydration, Periodic Sync, and 2-Level Zero-Duplicate Resume
# ==============================================================================
def resolve_drive_results_dir(raw_arg: str) -> Path | None:
    cleaned = raw_arg.strip()
    if cleaned:
        return Path(cleaned).expanduser().resolve()
    if DEFAULT_MYDRIVE_ROOT.exists():
        return (DEFAULT_MYDRIVE_ROOT / "coherent-fitting-results" / EXP_SLUG).resolve()
    return None


def _atomic_copy2(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _should_pull_from_drive(src: Path, dst: Path) -> bool:
    if not dst.exists():
        return True
    s_st, d_st = src.stat(), dst.stat()
    if src.suffix == ".jsonl" and s_st.st_size > d_st.st_size:
        return True
    return s_st.st_mtime > d_st.st_mtime + 1e-3


def hydrate_from_drive(out_dir: Path, drive_dir: Path | None) -> int:
    if drive_dir is None or not drive_dir.exists() or drive_dir.resolve() == out_dir.resolve():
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
            if not pt.name.startswith("."):
                dst_pt = local_resume / pt.name
                if _should_pull_from_drive(pt, dst_pt):
                    _atomic_copy2(pt, dst_pt)
                    copied += 1
    return copied


class DriveSyncManager:
    def __init__(self, out_dir: Path, drive_dir: Path | None, min_interval_sec: float = DRIVE_SYNC_INTERVAL_SEC) -> None:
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
            (self.drive_dir / "resume" / f"{safe_key}.pt").unlink(missing_ok=True)


def load_completed_ledger(out_dir: Path, max_epochs: int) -> dict[str, dict[str, Any]]:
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
            rk, ep_raw = row.get("run_key"), row.get("epoch")
            if not isinstance(rk, str) or ep_raw is None:
                modified = True
                continue
            ep = int(ep_raw)
            pair = (rk, ep)
            if pair in seen_pairs:
                modified = True
                continue
            if rk not in completed_keys and ep > resume_epochs.get(rk, -1):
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
# Deterministic Run Matrix & Orchestrator (300 Runs)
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
            store.set_metrics("curves", {"dataset": ds, "n_train": nt, "model_width": mw, "regime": rg, "seed": sd, "epoch": ep}, vals)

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
            store.set_metrics("probes", {"dataset": ds, "n_train": nt, "model_width": mw, "regime": rg, "seed": sd, "probe_epoch": ep}, vals)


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
    ch_power_iters: int = CH_POWER_ITERS,
    ch_hutch_samples: int = CH_HUTCH_SAMPLES,
    ch_lanczos_steps: int = CH_LANCZOS_STEPS,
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
            "ch_power_iters": ch_power_iters,
            "ch_hutch_samples": ch_hutch_samples,
            "tau_top_quantile": TAU_TOP_QUANTILE,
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
        assert int(x_tr_pool.size(0)) >= n_train
        x_tr = x_tr_pool[:n_train]
        y_clean = y_clean_pool[:n_train]
        in_ch, img_h, img_w = int(x_tr.size(1)), int(x_tr.size(2)), int(x_tr.size(3))

        ds_idx = store.axis_index["dataset"][ds_name]
        nt_idx = store.axis_index["n_train"][n_train]
        mw_idx = store.axis_index["model_width"][mw_tag]
        rg_idx = store.axis_index["regime"][regime]
        sd_idx = store.axis_index["seed"][seed]

        y_tr, is_noisy = make_regime_labels(y_clean, regime=regime, seed=seed, num_classes=num_classes)

        p_rng = np.random.default_rng(151300 + seed * 97 + nt_idx * 19 + rg_idx * 7)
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

        set_seed(151000 + seed * 53 + mw_idx * 3)
        model = build_model(arch=arch, width=width, in_ch=in_ch, img_h=img_h, img_w=img_w, num_classes=num_classes).to(device)
        assert_zero_norm_zero_skip(model)
        opt = build_strict_sgd(model.parameters(), lr=lr)

        g_loader = torch.Generator(device="cpu").manual_seed(151700 + seed * 101 + nt_idx * 13 + mw_idx)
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
                print(f"[RESUME {idx_s}/{len(my_specs)}] {run_key} from epoch {start_ep}/{max_epochs}", flush=True)
        else:
            if not quiet:
                print(f"[START  {idx_s}/{len(my_specs)} shard {shard_id}/{num_shards}] {run_key} (lr={lr}, ep={max_epochs})", flush=True)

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
                    ch_res, u1_m = probe_cross_hessian_and_sample_gram(
                        model,
                        x_ch,
                        y_ch,
                        power_iters=ch_power_iters,
                        hutch_samples=ch_hutch_samples,
                        lanczos_steps=ch_lanczos_steps,
                        seed=1510 + seed * 31 + ep,
                    )
                    h_res = estimate_hessian_and_lockon(
                        model,
                        x_hess,
                        y_hess,
                        u1_m=u1_m,
                        n_iters=hess_iters,
                        seed=1511 + seed * 31 + ep,
                    )
                    lam_max = h_res["hessian_lambda_max"]
                    eos_ratio = (lam_max / (2.0 / lr)) if math.isfinite(lam_max) else float("nan")
                    tau_res = probe_fixed_quantile_tau2(model, top_quantile=TAU_TOP_QUANTILE)

                    eq_pr = probe_commutator_pair(model, b_equal, b_equal, eta=ETA_PROBE)
                    s0_val = eq_pr["C_param_norm"]
                    if math.isfinite(s0_val):
                        run_max_eq = max(run_max_eq, s0_val)

                    c_norms, c_raws = [], []
                    for ia, ib in disjoint_pairs:
                        pr = probe_commutator_pair(model, (x_tr[ia], y_tr[ia]), (x_tr[ib], y_tr[ib]), eta=ETA_PROBE)
                        if math.isfinite(pr["C_param_norm"]):
                            c_norms.append(pr["C_param_norm"])
                            c_raws.append(pr["C_param_raw"])

                    probe_extra = {
                        **ch_res,
                        "hessian_lambda_max": lam_max,
                        "eos_ratio": eos_ratio,
                        "top1_abs_cos_v1H_u1M": h_res["top1_abs_cos_v1H_u1M"],
                        "u1_rayleigh_vs_lam1": h_res["u1_rayleigh_vs_lam1"],
                        **tau_res,
                        "equal_batch_commutator_S0": s0_val,
                        "C_param_norm": float(np.mean(c_norms)) if c_norms else float("nan"),
                        "C_param_raw": float(np.mean(c_raws)) if c_raws else float("nan"),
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

            if ep > 0 and (ep % resume_every == 0) and ep < max_epochs and not diverged:
                ckpt_payload = {
                    "run_key": run_key,
                    "safe_key": safe_key,
                    "epoch": ep,
                    "target_epochs": max_epochs,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "rng_states": {"loader_gen": g_loader.get_state()},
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
        te_ce_uturn = (fin_te_ce - min_test_ce) if (math.isfinite(fin_te_ce) and math.isfinite(min_test_ce)) else float("nan")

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
            "final_M_stable_rank_hutch": fin_probe.get("M_stable_rank_hutch", float("nan")),
            "final_V_sample_stable_rank": fin_probe.get("V_sample_stable_rank", float("nan")),
            "final_M_stable_rank_lanczos10": fin_probe.get("M_stable_rank_lanczos10", float("nan")),
            "final_top1_abs_cos_v1H_u1M": fin_probe.get("top1_abs_cos_v1H_u1M", float("nan")),
            "final_w1_fft_low_frac": fin_probe.get("w1_fft_low_frac", float("nan")),
            "final_tau2_top5pct_eff": fin_probe.get("tau2_top5pct_eff", float("nan")),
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
            srh = fin_probe.get("M_stable_rank_hutch", float("nan"))
            srv = fin_probe.get("V_sample_stable_rank", float("nan"))
            print(
                f"[DONE   {idx_s}/{len(my_specs)}] {run_key} ep={fin_curve['epoch']} "
                f"train={tr_s} test={te_s} mem={memorized_reached} div={diverged} "
                f"M_sr_hutch={srh:.2f} V_sr={srv:.2f} S0={run_max_eq:.2e} ({total_wall:.1f}s)",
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
                and all(float(r.get("weight_decay", 1.0)) == 0.0 and float(r.get("momentum", 1.0)) == 0.0 for r in result_runs)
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
        "ch_power_iters": ch_power_iters,
        "ch_hutch_samples": ch_hutch_samples,
        "tau_top_quantile": TAU_TOP_QUANTILE,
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
# Unconditional <2s Coprime-Prime Self-Test + Ground-Truth Spectral Controls
# ==============================================================================
def run_smoke(device: torch.device) -> None:
    t0 = time.time()
    set_seed(151)
    assert len(build_all_specs()) == 300, "Full matrix must contain 300 runs (1 x 2 x 10 x 3 x 5)"

    # 1. Ground-truth spectral calibration controls:
    # (a) Synthetic low-frequency rank-1 + noise operator M_synth: verify 14-step power iteration
    #     recovers true low-frequency w_1(M) (`w1_fft_low_frac > 0.90`), proving 0 white-noise trap.
    b_syn, c_syn, h_syn, w_syn = 2, 3, 11, 13
    d_syn = b_syn * c_syn * h_syn * w_syn
    p_syn = 29
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 2.0 * math.pi, h_syn, device=device),
        torch.linspace(0.0, 2.0 * math.pi, w_syn, device=device),
        indexing="ij",
    )
    low_img = (1.0 + 0.4 * torch.cos(xx) + 0.4 * torch.cos(yy)).expand(b_syn, c_syn, h_syn, w_syn).clone()
    w_true = low_img / low_img.norm()
    u_true = torch.randn(p_syn, device=device)
    u_true = u_true / u_true.norm()
    g_noise = torch.randn(p_syn, d_syn, device=device) / math.sqrt(float(d_syn))
    m_synth = 6.0 * torch.outer(u_true, w_true.reshape(-1)) + 0.15 * g_noise

    syn_res = run_linear_operator_power_and_hutchinson(
        apply_m=lambda vx: m_synth @ vx.reshape(-1),
        apply_mt=lambda uth: (m_synth.t() @ uth).reshape(b_syn, c_syn, h_syn, w_syn),
        x_shape=torch.Size([b_syn, c_syn, h_syn, w_syn]),
        device=device,
        dtype=torch.float32,
        power_iters=14,
        hutch_samples=16,
        lanczos_steps=10,
        seed=151,
    )
    assert syn_res is not None
    w_align = abs(float(torch.dot(syn_res["w1"].reshape(-1), w_true.reshape(-1)).item()))
    assert w_align > 0.98 and syn_res["w1_fft_low_frac"] > 0.90, (
        f"Synthetic low-freq power-SVD control failed: align={w_align}, fft={syn_res['w1_fft_low_frac']}"
    )

    # (b) Synthetic full-rank identity operator I_D: Hutchinson must recover high rank (> 0.65 * D)
    #     while 10-step Lanczos terminates at rank ~ 1.0.
    id_shape = torch.Size([2, 1, 8, 8])  # D = 128
    id_res = run_linear_operator_power_and_hutchinson(
        apply_m=lambda vx: vx.reshape(-1),
        apply_mt=lambda uth: uth.reshape(id_shape),
        x_shape=id_shape,
        device=device,
        dtype=torch.float32,
        power_iters=6,
        hutch_samples=24,
        lanczos_steps=10,
        seed=152,
    )
    assert id_res is not None
    assert id_res["stable_rank_hutch"] > 0.65 * 128 and id_res["stable_rank_lanczos10"] < 2.0, (
        f"Identity Hutchinson vs Lanczos-10 calibration failed: {id_res}"
    )

    # 2. Coprime-prime model + 2-node Drive failover self-test
    c_in, h_img, w_img, n_te, b_probe, n_cls = 3, 11, 13, 7, 5, 5
    smoke_n_grid = [15, 25]
    n_pool = 35
    x_raw = 2.0 * torch.rand(n_pool, c_in, h_img, w_img, device=device) - 1.0
    y_raw = torch.arange(n_pool, device=device, dtype=torch.long) % n_cls
    nested_order = build_nested_balanced_order(y_raw.cpu().tolist(), smoke_n_grid, num_classes=n_cls, subset_seed=TRAIN_SUBSET_SEED)
    x_pool, y_pool = x_raw[nested_order], y_raw[nested_order]
    x_te = 2.0 * torch.rand(n_te, c_in, h_img, w_img, device=device) - 1.0
    y_te = torch.arange(n_te, device=device, dtype=torch.long) % n_cls

    for arch, w_prime in [("CNN_relu", 7), ("CNN_tanh", 7), ("MLP_relu", 11), ("MLP_tanh", 11)]:
        m = build_model(arch, w_prime, in_ch=c_in, img_h=h_img, img_w=w_img, num_classes=n_cls).to(device)
        opt = build_strict_sgd(m.parameters(), lr=LR)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(m(x_pool[:b_probe]), y_pool[:b_probe])
        loss.backward()
        opt.step()
        eq_pr = probe_commutator_pair(m, (x_pool[:b_probe], y_pool[:b_probe]), (x_pool[:b_probe], y_pool[:b_probe]))
        assert eq_pr["C_param_norm"] < 1e-6, f"Smoke equal commutator failed on {arch}: {eq_pr}"
        tau_chk = probe_fixed_quantile_tau2(m)
        assert math.isfinite(tau_chk["tau2_top5pct_eff"])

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
        node1_out, fake_drive, node2_out = root_p / "node1_out", root_p / "fake_drive", root_p / "node2_out"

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
            probe_epochs_base=[0, 2, 4],
            resume=True,
            resume_every=2,
            batch_size=11,
            ch_batch_size=5,
            ch_power_iters=3,
            ch_hutch_samples=4,
            ch_lanczos_steps=3,
            hess_batch_size=7,
            hess_iters=3,
            probe_batch_size=5,
            n_comm_pairs=1,
            stop_after_epoch_for_test=2,
            quiet=True,
        )
        assert (fake_drive / "resume" / f"{safe_key}.pt").is_file()

        orphan_row = json.dumps({"exp_id": EXP_ID, "run_key": run_key, "epoch": 3, "train_acc": 0.123}) + "\n"
        with (fake_drive / f"learning_curves_{EXP_ID}.jsonl").open("a", encoding="utf-8") as f_c:
            f_c.write(orphan_row + "{truncated_crash_line")
        with (fake_drive / f"metrics_{EXP_ID}.jsonl").open("a", encoding="utf-8") as f_m:
            f_m.write(orphan_row)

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
            probe_epochs_base=[0, 2, 4],
            resume=True,
            resume_every=2,
            batch_size=11,
            ch_batch_size=5,
            ch_power_iters=3,
            ch_hutch_samples=4,
            ch_lanczos_steps=3,
            hess_batch_size=7,
            hess_iters=3,
            probe_batch_size=5,
            n_comm_pairs=1,
            quiet=True,
        )
        assert not (node2_out / "resume" / f"{safe_key}.pt").exists()
        assert not (fake_drive / "resume" / f"{safe_key}.pt").exists()
        assert all(c["passed"] for c in sum2["controls"]), f"Smoke controls failed: {sum2['controls']}"

    print(
        f"[SMOKE PASS] {EXP_ID} synthetic low-freq power-SVD, identity Hutchinson rank, "
        f"S0 < 1e-6, fixed-5% tau_2, and 2-node failover verified in {time.time() - t0:.2f}s (device={device})",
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
    assert len(specs) == 300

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
        description="exp151: 5-Seed Unbiased Hutchinson Cross-Hessian Stable-Rank, Power-Iterated w_1(M) & Fixed-Quantile tau_2"
    )
    parser.add_argument("--smoke-only", action="store_true", help="Run zero-download coprime-prime self-test and exit.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Local output directory.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Dataset cache directory.")
    parser.add_argument(
        "--drive-results-dir",
        type=str,
        default=os.environ.get("DRIVE_RESULTS_DIR", "").strip(),
        help="Google Drive backup/hydration directory.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Total training epochs (default: 120).")
    parser.add_argument("--lr", type=float, default=LR, help="Constant plain-SGD learning rate (default: 0.05).")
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
