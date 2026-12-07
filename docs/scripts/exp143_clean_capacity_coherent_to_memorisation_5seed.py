#!/usr/bin/env python3
"""exp143: Clean Capacity Coherent-to-Memorisation Trajectory (5-Seed Zero-Confound Successor to exp131).

Investigates how training set size (N_train in {2000, 4000, 6000}, nested balanced subsets),
model width (w in {8, 32, 128}), and label-noise regime (pure_clean, clean_plus_15pct_noise,
full_random_control) shape the coherent-fitting to memorisation transition under plain fixed-LR
finite-step CE-SGD on CIFAR-10.

Design & protocol compliance:
- Strictly sample-additive 3-conv CNN_relu (NO BatchNorm, NO GroupNorm, NO LayerNorm, NO residual skips).
- Fixed 2*x - 1 input scaling (ZERO global dataset mean/std statistics), nested balanced CIFAR-10
  subsets N_TRAIN_GRID = [2000, 4000, 6000] (200/class ⊂ 400/class ⊂ 600/class, deterministic fixed
  order) + full 10,000 CIFAR-10 test set.
- Plain fixed-LR CE-SGD (lr=0.05, momentum=0.0, weight_decay=0.0, TRAIN_BATCH_SIZE=64, no cosine schedule, no warmup).
- Full 3 N_train x 3 regimes x 3 widths x 5 seeds = 135 runs x 60 epochs.
- Probe epochs: EVERY epoch 0..60 (all 61 epochs) for smooth phase-plane trajectories:
  * 2-step commutator probes (B_probe=64, N_pairs=8, eta_probe=0.01):
    - equal (exact negative control: B1 = B2 => C_param_norm = 0, C_fisher_norm = 0)
    - random_pair (two disjoint mini-batches from training set)
  * Cross-Hessian M_sigma1 (8-iter power iteration on nabla_x nabla_theta ell, fixed 64-sample batch)
  * Top Hessian eigenvalue hessian_lambda_max (10-iter power iteration) & eos_ratio = lr * lambda_max / 2
- Unconditionally runs built-in <3s coprime-prime run_smoke() self-test before full execution.
- Saves StructuredNPZStore (exp143_data.npz + exp143_meta.json), JSONL logs
  (metrics_exp143.jsonl, learning_curves_exp143.jsonl), result.json, and resumable checkpoints.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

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
# Experiment Matrix & Fixed Hyperparameters (135 runs: 3 N_train x 3 regimes x 3 widths x 5 seeds)
# ==============================================================================
EXP_ID = "exp143"
DATASET = "CIFAR10"
NUM_CLASSES = 10
N_TRAIN_GRID = [2000, 4000, 6000]
TRAIN_SUBSET_SEED = 14300
WIDTHS = [8, 32, 128]
REGIMES = ["pure_clean", "clean_plus_15pct_noise", "full_random_control"]
SEEDS = [0, 1, 2, 3, 4]
NOISE_FRACTION = 0.15

EPOCHS = 60
TRAIN_BATCH_SIZE = 64
LR = 0.05
MOMENTUM = 0.0
WEIGHT_DECAY = 0.0

PROBE_EPOCHS = list(range(0, EPOCHS + 1))
SNAPSHOT_EPOCHS = {0, 1, 2, 5, 10, 20, 30, 45, 60}
CHECKPOINT_EVERY = 10
PROBE_BATCH_SIZE = 64
N_PROBE_PAIRS = 8
ETA_PROBE = 0.01
PROBE_KINDS = ["equal", "random_pair"]

FISHER_EVAL_SIZE = 128
HESSIAN_SUBSET_SIZE = 256
HESSIAN_POWER_ITERS = 10
CROSS_HESSIAN_BATCH_SIZE = 64
CROSS_HESSIAN_POWER_ITERS = 8

CURVE_METRICS = [
    "train_ce",
    "train_acc",
    "test_ce",
    "test_acc",
    "clean_subset_acc",
    "noisy_subset_acc",
    "margin_p10",
    "weight_norm",
    "grad_norm",
    "rel_step_norm",
    "diverged",
]

PROBE_METRICS = [
    "C_param_norm",
    "C_param_raw",
    "C_fisher_norm",
    "C_fisher_raw",
    "disp_cos_d12_d21",
    "grad_cos_g1_g2",
    "fisher_disp_cos",
    "fsHHd_curl_norm",
    "g1_norm",
    "g2_norm",
]

CURVATURE_METRICS = [
    "M_sigma1",
    "hessian_lambda_max",
    "eos_ratio",
]

DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_DATA_DIR = Path(os.environ.get("DATA_ROOT", str(SCRIPT_DIR / "data")))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


# ==============================================================================
# Strictly Sample-Additive 3-Conv CNN_relu (No BN / GN / LN / Residual Skips)
# ==============================================================================
class PlainCNN3(nn.Module):
    def __init__(self, width: int, in_ch: int = 3, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.width = width
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(2 * width, 2 * width, kernel_size=3, padding=1),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(2 * width, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(width: int, in_ch: int = 3, num_classes: int = NUM_CLASSES) -> nn.Module:
    return PlainCNN3(width=width, in_ch=in_ch, num_classes=num_classes)


# ==============================================================================
# Data Loading & Deterministic Per-Seed Label Regimes (Fixed 2*x - 1 Scaling)
# ==============================================================================
def build_nested_balanced_order(
    targets: list[int],
    n_train_grid: list[int],
    num_classes: int = NUM_CLASSES,
    subset_seed: int = TRAIN_SUBSET_SEED,
) -> list[int]:
    """Return a single deterministic index list of length max(n_train_grid) such that for every
    n_tr in sorted(n_train_grid), order[:n_tr] is strictly class-balanced (n_tr // num_classes
    per class) and strictly nested (tier_0 ⊂ tier_1 ⊂ ...), shuffled within each tier.
    """
    sorted_grid = sorted(n_train_grid)
    rng = random.Random(subset_seed)
    by_class: list[list[int]] = [[] for _ in range(num_classes)]
    for idx, lbl in enumerate(targets):
        by_class[int(lbl)].append(idx)
    for c in range(num_classes):
        rng.shuffle(by_class[c])

    order: list[int] = []
    prev_per_class = 0
    for n_tr in sorted_grid:
        per_class = n_tr // num_classes
        assert per_class * num_classes == n_tr, f"n_tr={n_tr} must be divisible by {num_classes}"
        assert per_class > prev_per_class
        tier: list[int] = []
        for c in range(num_classes):
            assert len(by_class[c]) >= per_class, f"Class {c} has only {len(by_class[c])} < {per_class} samples"
            tier.extend(by_class[c][prev_per_class:per_class])
        rng.shuffle(tier)
        order.extend(tier)
        prev_per_class = per_class
    assert len(order) == sorted_grid[-1]
    return order


def load_cifar10_tensors(
    data_dir: Path,
    device: torch.device,
    n_train_grid: list[int] = N_TRAIN_GRID,
    subset_seed: int = TRAIN_SUBSET_SEED,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load deterministic nested balanced CIFAR-10 training tensor of size max(n_train_grid)
    (so [:2000] ⊂ [:4000] ⊂ [:6000] are exact 200/400/600 per class) and full 10,000 test set
    in fixed 2*x - 1 space (zero global stats).
    """
    import torchvision
    import torchvision.transforms as T

    data_dir.mkdir(parents=True, exist_ok=True)
    tf = T.Compose([T.ToTensor(), T.Lambda(lambda t: 2.0 * t - 1.0)])
    ds_tr = torchvision.datasets.CIFAR10(root=str(data_dir), train=True, download=True, transform=tf)
    ds_te = torchvision.datasets.CIFAR10(root=str(data_dir), train=False, download=True, transform=tf)

    selected_idx = build_nested_balanced_order(
        targets=[int(t) for t in ds_tr.targets],
        n_train_grid=n_train_grid,
        num_classes=NUM_CLASSES,
        subset_seed=subset_seed,
    )

    x_tr = torch.stack([ds_tr[i][0] for i in selected_idx]).to(device)
    y_tr = torch.tensor([int(ds_tr.targets[i]) for i in selected_idx], dtype=torch.long, device=device)
    x_te = torch.stack([ds_te[i][0] for i in range(len(ds_te))]).to(device)
    y_te = torch.tensor(ds_te.targets, dtype=torch.long, device=device)
    return x_tr, y_tr, x_te, y_te


def make_regime_labels(
    y_clean: torch.Tensor,
    regime: str,
    seed: int,
    num_classes: int = NUM_CLASSES,
    noise_fraction: float = NOISE_FRACTION,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (y_train, noisy_mask) deterministically per (regime, seed).

    - pure_clean: exact clean labels, noisy_mask all False.
    - clean_plus_15pct_noise: exact deterministic round(noise_fraction * N) indices corrupted
      to a uniformly random *different* class so noisy_mask marks true label flips.
    - full_random_control: uniform random labels in [0, num_classes), noisy_mask all True.
    """
    n = int(y_clean.numel())
    y_cpu = y_clean.detach().cpu().clone()

    if regime == "pure_clean":
        noisy_mask = torch.zeros(n, dtype=torch.bool)
        return y_cpu.to(y_clean.device), noisy_mask.to(y_clean.device)

    if regime == "clean_plus_15pct_noise":
        n_noisy = max(1, int(round(noise_fraction * n)))
        gen = torch.Generator(device="cpu").manual_seed(143000 + seed * 101)
        perm = torch.randperm(n, generator=gen)
        noisy_idx = perm[:n_noisy]
        offsets = torch.randint(1, num_classes, (n_noisy,), generator=gen, dtype=torch.long)
        y_noisy = y_cpu.clone()
        y_noisy[noisy_idx] = (y_cpu[noisy_idx] + offsets) % num_classes
        noisy_mask = torch.zeros(n, dtype=torch.bool)
        noisy_mask[noisy_idx] = True
        return y_noisy.to(y_clean.device), noisy_mask.to(y_clean.device)

    if regime == "full_random_control":
        gen = torch.Generator(device="cpu").manual_seed(143500 + seed * 101)
        y_rand = torch.randint(0, num_classes, (n,), generator=gen, dtype=torch.long)
        noisy_mask = torch.ones(n, dtype=torch.bool)
        return y_rand.to(y_clean.device), noisy_mask.to(y_clean.device)

    raise ValueError(f"Unknown regime: {regime}")


def build_probe_pairs(
    n_train: int,
    b_probe: int,
    n_pairs: int,
    seed: int,
) -> dict[str, list[tuple[list[int], list[int]]]]:
    """Build deterministic index pairs for 'equal' (B1 = B2) and 'random_pair' (disjoint B1, B2)."""
    if n_train < 2 * b_probe:
        raise ValueError(f"n_train={n_train} must be >= 2 * b_probe={2 * b_probe} for disjoint random_pair probes.")
    rng = random.Random(143200 + seed * 97 + b_probe * 13)
    all_indices = list(range(n_train))
    equal_pairs: list[tuple[list[int], list[int]]] = []
    random_pairs: list[tuple[list[int], list[int]]] = []
    for _ in range(n_pairs):
        eq_idx = rng.sample(all_indices, b_probe)
        equal_pairs.append((eq_idx, eq_idx))
        pair_idx = rng.sample(all_indices, 2 * b_probe)
        random_pairs.append((pair_idx[:b_probe], pair_idx[b_probe:]))
    return {"equal": equal_pairs, "random_pair": random_pairs}


# ==============================================================================
# Exact Two-Step Commutator, Curvature & Cross-Hessian Probes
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


def _grad_vec(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    grads = torch.autograd.grad(loss, list(model.parameters()), create_graph=False)
    return torch.cat([g.detach().reshape(-1) for g in grads])


def _flatten_grads(grads: tuple[torch.Tensor | None, ...], params: list[nn.Parameter]) -> torch.Tensor:
    parts = [g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for g, p in zip(grads, params)]
    return torch.cat(parts)


def _jeffreys_dist(logits_a: torch.Tensor, logits_b: torch.Tensor) -> float:
    la = F.log_softmax(logits_a, dim=1)
    lb = F.log_softmax(logits_b, dim=1)
    pa = la.exp()
    pb = lb.exp()
    kl_ab = (pa * (la - lb)).sum(dim=1).mean()
    kl_ba = (pb * (lb - la)).sum(dim=1).mean()
    return float(torch.sqrt(torch.clamp(0.5 * (kl_ab + kl_ba), min=0.0)).item())


def _fisher_inner(p0: torch.Tensor, da: torch.Tensor, db: torch.Tensor) -> float:
    ea = (p0 * da).sum(dim=1)
    eb = (p0 * db).sum(dim=1)
    val = ((p0 * da * db).sum(dim=1) - ea * eb).mean()
    return float(val.item())


def probe_pair(
    model: nn.Module,
    b1: tuple[torch.Tensor, torch.Tensor],
    b2: tuple[torch.Tensor, torch.Tensor],
    eta: float,
    x_eval: torch.Tensor,
) -> dict[str, float]:
    theta0 = _flat_params(model).clone()
    with torch.no_grad():
        z0 = model(x_eval)
        p0 = F.softmax(z0, dim=1)

    g1 = _grad_vec(model, b1[0], b1[1])
    g2 = _grad_vec(model, b2[0], b2[1])
    g1_n = float(g1.norm().item())
    g2_n = float(g2.norm().item())
    grad_cos = (
        max(-1.0, min(1.0, float(F.cosine_similarity(g1.unsqueeze(0), g2.unsqueeze(0)).item())))
        if (g1_n > 1e-12 and g2_n > 1e-12)
        else 1.0
    )

    # Path 1 -> 2
    _set_flat_params(model, theta0 - eta * g1)
    with torch.no_grad():
        z1 = model(x_eval)
    g2_at_1 = _grad_vec(model, b2[0], b2[1])
    d12 = -eta * (g1 + g2_at_1)
    _set_flat_params(model, theta0 + d12)
    with torch.no_grad():
        z12 = model(x_eval)

    # Path 2 -> 1
    _set_flat_params(model, theta0 - eta * g2)
    with torch.no_grad():
        z2 = model(x_eval)
    g1_at_2 = _grad_vec(model, b1[0], b1[1])
    d21 = -eta * (g2 + g1_at_2)
    _set_flat_params(model, theta0 + d21)
    with torch.no_grad():
        z21 = model(x_eval)

    # Restore exact weights
    _set_flat_params(model, theta0)

    c_vec = d12 - d21
    c_raw = float(c_vec.norm().item())
    denom = max(eta * (g1_n + g2_n), 1e-12)
    c_norm = c_raw / denom
    d12_n = float(d12.norm().item())
    d21_n = float(d21.norm().item())
    disp_cos = (
        max(-1.0, min(1.0, float(F.cosine_similarity(d12.unsqueeze(0), d21.unsqueeze(0)).item())))
        if (d12_n > 1e-12 and d21_n > 1e-12)
        else 1.0
    )
    curl_norm = float(((g2_at_1 - g2) - (g1_at_2 - g1)).norm().item())

    # Information-geometric Fisher / Jeffreys KL commutator distance & Fisher displacement cosine
    c_fisher_raw = _jeffreys_dist(z12, z21)
    f_step_denom = max(_jeffreys_dist(z1, z0) + _jeffreys_dist(z2, z0), 1e-12)
    c_fisher_norm = c_fisher_raw / f_step_denom
    dz12, dz21 = z12 - z0, z21 - z0
    f_n12 = max(_fisher_inner(p0, dz12, dz12), 0.0)
    f_n21 = max(_fisher_inner(p0, dz21, dz21), 0.0)
    fisher_disp_cos = (
        max(-1.0, min(1.0, _fisher_inner(p0, dz12, dz21) / math.sqrt(f_n12 * f_n21)))
        if (f_n12 > 1e-15 and f_n21 > 1e-15)
        else 1.0
    )

    return {
        "C_param_norm": c_norm,
        "C_param_raw": c_raw,
        "C_fisher_norm": c_fisher_norm,
        "C_fisher_raw": c_fisher_raw,
        "disp_cos_d12_d21": disp_cos,
        "grad_cos_g1_g2": grad_cos,
        "fisher_disp_cos": fisher_disp_cos,
        "fsHHd_curl_norm": curl_norm,
        "g1_norm": g1_n,
        "g2_norm": g2_n,
    }


def estimate_hessian_lambda_max(
    model: nn.Module,
    x_sub: torch.Tensor,
    y_sub: torch.Tensor,
    n_iters: int = HESSIAN_POWER_ITERS,
    seed: int = 143,
) -> float:
    """Power iteration for top Hessian eigenvalue of CE loss on (x_sub, y_sub)."""
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v_flat = torch.randn(n_params, generator=gen, dtype=torch.float32).to(x_sub.device)
    v_flat = v_flat / torch.clamp(v_flat.norm(), min=1e-12)

    lam = float("nan")
    with torch.enable_grad():
        loss = F.cross_entropy(model(x_sub), y_sub)
        if not torch.isfinite(loss):
            return float("nan")
        grads = torch.autograd.grad(loss, params, create_graph=True)
        for _ in range(n_iters):
            v_list = []
            offset = 0
            for p in params:
                n = p.numel()
                v_list.append(v_flat[offset : offset + n].view_as(p))
                offset += n
            gv = sum((g * v).sum() for g, v in zip(grads, v_list))
            hv = torch.autograd.grad(gv, params, retain_graph=True)
            hv_flat = torch.cat([h.detach().reshape(-1) for h in hv])
            rayleigh = float(torch.dot(v_flat, hv_flat).item())
            hv_norm = float(hv_flat.norm().item())
            if not math.isfinite(hv_norm) or hv_norm < 1e-12:
                model.zero_grad(set_to_none=True)
                return max(0.0, rayleigh) if math.isfinite(rayleigh) else float("nan")
            v_flat = hv_flat / hv_norm
            lam = rayleigh
    model.zero_grad(set_to_none=True)
    return lam


def estimate_cross_hessian_sigma1(
    model: nn.Module,
    x_probe: torch.Tensor,
    y_probe: torch.Tensor,
    n_iters: int = CROSS_HESSIAN_POWER_ITERS,
    seed: int = 143,
) -> float:
    """Estimate top singular value M_sigma1 of Cross-Hessian M = nabla_x nabla_theta ell
    via matrix-free power iteration on M^T M (alternating M and M^T) on a fixed mini-batch.
    """
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    x_req = x_probe.detach().clone().requires_grad_(True)
    sigma = 0.0

    with torch.enable_grad():
        loss = F.cross_entropy(model(x_req), y_probe)
        if not torch.isfinite(loss):
            return float("nan")
        gx = torch.autograd.grad(loss, x_req, create_graph=True)[0].reshape(-1)
        g_theta = _flatten_grads(torch.autograd.grad(loss, params, create_graph=True, allow_unused=True), params)
        if not gx.requires_grad or not g_theta.requires_grad:
            model.zero_grad(set_to_none=True)
            return 0.0

        dim_x = int(x_req.numel())
        gen = torch.Generator(device="cpu").manual_seed(seed)
        v = torch.randn(dim_x, generator=gen, dtype=x_req.dtype).to(x_req.device)
        v = v / torch.clamp(v.norm(), min=1e-12)

        for _ in range(n_iters):
            u = _flatten_grads(
                torch.autograd.grad((gx * v).sum(), params, retain_graph=True, allow_unused=True), params
            ).detach()
            u_norm = float(u.norm().item())
            if not math.isfinite(u_norm):
                model.zero_grad(set_to_none=True)
                return float("nan")
            if u_norm < 1e-12:
                sigma = 0.0
                break
            u = u / u_norm

            v_new = torch.autograd.grad((g_theta * u).sum(), x_req, retain_graph=True)[0].reshape(-1).detach()
            v_norm = float(v_new.norm().item())
            if not math.isfinite(v_norm):
                model.zero_grad(set_to_none=True)
                return float("nan")
            sigma = v_norm
            if v_norm < 1e-12:
                break
            v = v_new / v_norm

    model.zero_grad(set_to_none=True)
    return float(sigma)


# ==============================================================================
# Evaluation & Snapshot Helpers
# ==============================================================================
@torch.no_grad()
def eval_split(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    noisy_mask: torch.Tensor | None = None,
    regime: str | None = None,
    batch_size: int = 512,
) -> dict[str, float]:
    model.eval()
    total_ce, total_ok, n = 0.0, 0, int(x.size(0))
    clean_ok, clean_n = 0, 0
    noisy_ok, noisy_n = 0, 0
    margins: list[torch.Tensor] = []

    for i in range(0, n, batch_size):
        xb = x[i : i + batch_size]
        yb = y[i : i + batch_size]
        logits = model(xb)
        total_ce += float(F.cross_entropy(logits, yb, reduction="sum").item())
        preds = logits.argmax(dim=1)
        correct = preds == yb
        total_ok += int(correct.sum().item())

        if noisy_mask is not None:
            nm = noisy_mask[i : i + batch_size]
            cm = ~nm
            clean_n += int(cm.sum().item())
            noisy_n += int(nm.sum().item())
            if cm.any():
                clean_ok += int(correct[cm].sum().item())
            if nm.any():
                noisy_ok += int(correct[nm].sum().item())

        correct_l = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, yb.unsqueeze(1), -1e9)
        margins.append((correct_l - masked.max(dim=1).values).cpu())

    all_m = torch.cat(margins)
    p10 = float(torch.quantile(all_m, 0.10).item()) if torch.isfinite(all_m).all() else float("nan")
    acc = total_ok / max(n, 1)
    ce = total_ce / max(n, 1)

    if regime == "pure_clean":
        clean_acc = acc
        noisy_acc = float("nan")
    elif regime == "clean_plus_15pct_noise":
        clean_acc = (clean_ok / clean_n) if clean_n > 0 else float("nan")
        noisy_acc = (noisy_ok / noisy_n) if noisy_n > 0 else float("nan")
    elif regime == "full_random_control":
        clean_acc = float("nan")
        noisy_acc = float("nan")
    else:
        clean_acc = (clean_ok / clean_n) if clean_n > 0 else float("nan")
        noisy_acc = (noisy_ok / noisy_n) if noisy_n > 0 else float("nan")

    return {
        "ce": ce,
        "acc": acc,
        "margin_p10": p10,
        "clean_subset_acc": clean_acc,
        "noisy_subset_acc": noisy_acc,
    }


def _save_fp16_snapshot(model: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd16 = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save(sd16, tmp)
    os.replace(tmp, path)


# ==============================================================================
# Mandatory Coprime-Prime Built-In Self-Test (<3s, runs unconditionally before full)
# ==============================================================================
def run_smoke(device: torch.device) -> None:
    t0 = time.time()
    set_seed(143)
    # Coprime prime dimensions: C=3, H=7, W=11, N_te=7, b_probe=5, num_classes=5
    # Nested balanced smoke N_train grid: [15, 25, 35] (3/class ⊂ 5/class ⊂ 7/class)
    c_in, h, w_img, n_te, b_probe, n_cls = 3, 7, 11, 7, 5, 5
    smoke_n_grid = [15, 25, 35]
    n_pool = 45
    x_pool = 2.0 * torch.rand(n_pool, c_in, h, w_img, device=device) - 1.0
    y_pool = torch.arange(n_pool, device=device) % n_cls
    x_te = 2.0 * torch.rand(n_te, c_in, h, w_img, device=device) - 1.0
    y_te = torch.arange(n_te, device=device) % n_cls

    # Verify nested balanced subset ordering: 3/class ⊂ 5/class ⊂ 7/class
    nested_order = build_nested_balanced_order(
        targets=y_pool.cpu().tolist(),
        n_train_grid=smoke_n_grid,
        num_classes=n_cls,
        subset_seed=TRAIN_SUBSET_SEED,
    )
    assert len(nested_order) == max(smoke_n_grid) and len(set(nested_order)) == max(smoke_n_grid)
    x_nested = x_pool[nested_order]
    y_nested = y_pool[nested_order]
    for n_tr in smoke_n_grid:
        counts = [(y_nested[:n_tr] == c).sum().item() for c in range(n_cls)]
        assert all(cnt == n_tr // n_cls for cnt in counts), f"Imbalanced nested subset n={n_tr}: {counts}"

    with tempfile.TemporaryDirectory() as tmpdir:
        st = StructuredNPZStore(
            out_dir=tmpdir,
            prefix="smoke_exp143",
            axes={"n_train": smoke_n_grid, "regime": REGIMES, "width": WIDTHS, "epoch": [0, 1]},
            arrays_spec={"curves": (["n_train", "regime", "width", "epoch"], ["train_acc", "test_acc"], "float32")},
        )

        max_eq_param = 0.0
        max_eq_fisher = 0.0
        min_m_sig1 = float("inf")

        for n_idx, n_tr in enumerate(smoke_n_grid):
            x_tr = x_nested[:n_tr]
            y_clean = y_nested[:n_tr]
            probe_idx = build_probe_pairs(n_tr, b_probe=b_probe, n_pairs=1, seed=0)

            for r_idx, regime in enumerate(REGIMES):
                y_tr_reg, noisy_mask = make_regime_labels(y_clean, regime, seed=0, num_classes=n_cls)
                if regime == "pure_clean":
                    assert int(noisy_mask.sum().item()) == 0
                    assert torch.equal(y_tr_reg, y_clean)
                elif regime == "clean_plus_15pct_noise":
                    n_noisy = int(noisy_mask.sum().item())
                    assert n_noisy == max(1, int(round(NOISE_FRACTION * n_tr)))
                    assert (y_tr_reg[noisy_mask] != y_clean[noisy_mask]).all()
                    assert torch.equal(y_tr_reg[~noisy_mask], y_clean[~noisy_mask])
                elif regime == "full_random_control":
                    assert bool(noisy_mask.all().item())

                for w_idx, width in enumerate(WIDTHS):
                    # Run full heavy checks on first n_train (all 3 widths x 3 regimes) and
                    # lightweight step/eval on remaining n_train tiers to stay <2s on CPU
                    m = build_model(width=width, in_ch=c_in, num_classes=n_cls).to(device)
                    for mod in m.modules():
                        assert not isinstance(mod, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm))

                    opt = torch.optim.SGD(m.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(m(x_tr[:b_probe]), y_tr_reg[:b_probe])
                    loss.backward()
                    opt.step()

                    if n_idx == 0 or (r_idx == 0 and w_idx == 0):
                        ia_eq, _ = probe_idx["equal"][0]
                        b_eq = (x_tr[ia_eq], y_tr_reg[ia_eq])
                        eq_res = probe_pair(m, b_eq, b_eq, eta=ETA_PROBE, x_eval=x_te[:5])
                        max_eq_param = max(max_eq_param, eq_res["C_param_norm"])
                        max_eq_fisher = max(max_eq_fisher, eq_res["C_fisher_norm"])
                        assert eq_res["C_param_norm"] < 1e-10, f"Smoke equal C_param_norm failed: {eq_res}"
                        assert eq_res["C_fisher_norm"] < 1e-10, f"Smoke equal C_fisher_norm failed: {eq_res}"
                        assert abs(eq_res["disp_cos_d12_d21"] - 1.0) < 1e-6, f"Smoke equal disp_cos failed: {eq_res}"

                        ia_rp, ib_rp = probe_idx["random_pair"][0]
                        assert len(set(ia_rp) & set(ib_rp)) == 0, "random_pair batches must be disjoint"
                        rp_res = probe_pair(
                            m,
                            (x_tr[ia_rp], y_tr_reg[ia_rp]),
                            (x_tr[ib_rp], y_tr_reg[ib_rp]),
                            eta=ETA_PROBE,
                            x_eval=x_te[:5],
                        )
                        assert math.isfinite(rp_res["C_param_norm"]) and math.isfinite(rp_res["C_fisher_norm"])

                        m_sig1 = estimate_cross_hessian_sigma1(m, x_tr[:b_probe], y_tr_reg[:b_probe], n_iters=3, seed=143)
                        lam_max = estimate_hessian_lambda_max(m, x_tr[:7], y_tr_reg[:7], n_iters=3, seed=143)
                        eos_ratio = LR * lam_max / 2.0
                        min_m_sig1 = min(min_m_sig1, m_sig1)
                        assert math.isfinite(m_sig1) and m_sig1 > 0.0, f"Smoke M_sigma1 <= 0: {m_sig1}"
                        assert math.isfinite(lam_max) and math.isfinite(eos_ratio), f"Smoke Hessian non-finite: {lam_max}"

                    ev_tr = eval_split(m, x_tr, y_tr_reg, noisy_mask=noisy_mask, regime=regime)
                    ev_te = eval_split(m, x_te, y_te)
                    assert math.isfinite(ev_tr["ce"]) and 0.0 <= ev_tr["acc"] <= 1.0 and math.isfinite(ev_tr["margin_p10"])
                    assert math.isfinite(ev_te["ce"]) and 0.0 <= ev_te["acc"] <= 1.0
                    if regime == "clean_plus_15pct_noise":
                        assert 0.0 <= ev_tr["clean_subset_acc"] <= 1.0
                        assert 0.0 <= ev_tr["noisy_subset_acc"] <= 1.0

                    st.arrays["curves"][n_idx, r_idx, w_idx, 0, :] = [ev_tr["acc"], ev_te["acc"]]

        st.save()
        st_reload = StructuredNPZStore(
            out_dir=tmpdir,
            prefix="smoke_exp143",
            axes={"n_train": smoke_n_grid, "regime": REGIMES, "width": WIDTHS, "epoch": [0, 1]},
            arrays_spec={"curves": (["n_train", "regime", "width", "epoch"], ["train_acc", "test_acc"], "float32")},
        )
        assert (Path(tmpdir) / "smoke_exp143_data.npz").is_file()
        assert (Path(tmpdir) / "smoke_exp143_meta.json").is_file()
        assert np.isfinite(st_reload.arrays["curves"][:, :, :, 0, :]).all()

    print(
        f"[SMOKE PASS] {EXP_ID}: 3 nested N_train {smoke_n_grid} x 3 widths {WIDTHS} x 3 regimes, "
        f"max_equal_param={max_eq_param:.2e} (<1e-10), max_equal_fisher={max_eq_fisher:.2e} (<1e-10), "
        f"min_M_sigma1={min_m_sig1:.3e} (>0), Hessian & NPZ save/reload verified in {time.time() - t0:.2f}s"
    )


# ==============================================================================
# Full Execution (Resumable per-run & per-probe-epoch checkpointing)
# ==============================================================================
def run_full(
    device: torch.device,
    out_dir: Path,
    data_dir: Path,
    max_epochs: int = EPOCHS,
    resume: bool = True,
    num_shards: int = 1,
    shard_id: int = 0,
) -> None:
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"Invalid shard_id={shard_id} for num_shards={num_shards}")

    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    prefix = EXP_ID if num_shards == 1 else f"{EXP_ID}_s{shard_id}"
    metrics_path = out_dir / f"metrics_{prefix}.jsonl"
    curves_path = out_dir / f"learning_curves_{prefix}.jsonl"
    result_name = "result.json" if num_shards == 1 else f"result_s{shard_id}.json"

    probe_epochs = list(range(0, max_epochs + 1))

    x_tr_nested, y_clean_nested, x_te, y_te = load_cifar10_tensors(data_dir=data_dir, device=device)
    x_fisher_eval = x_te[:FISHER_EVAL_SIZE]

    store = StructuredNPZStore(
        out_dir=out_dir,
        prefix=prefix,
        axes={
            "n_train": N_TRAIN_GRID,
            "regime": REGIMES,
            "width": WIDTHS,
            "seed": SEEDS,
            "epoch": list(range(max_epochs + 1)),
            "probe_epoch": probe_epochs,
            "probe_kind": PROBE_KINDS,
            "pair_idx": list(range(N_PROBE_PAIRS)),
        },
        arrays_spec={
            "curves": (["n_train", "regime", "width", "seed", "epoch"], CURVE_METRICS, "float32"),
            "probes": (["n_train", "regime", "width", "seed", "probe_epoch", "probe_kind", "pair_idx"], PROBE_METRICS, "float32"),
            "curvature": (["n_train", "regime", "width", "seed", "probe_epoch"], CURVATURE_METRICS, "float32"),
        },
        extra_meta={
            "exp_id": EXP_ID,
            "dataset": DATASET,
            "n_train_grid": N_TRAIN_GRID,
            "train_subset_seed": TRAIN_SUBSET_SEED,
            "widths": WIDTHS,
            "regimes": REGIMES,
            "seeds": SEEDS,
            "noise_fraction": NOISE_FRACTION,
            "lr": LR,
            "momentum": MOMENTUM,
            "weight_decay": WEIGHT_DECAY,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "probe_batch_size": PROBE_BATCH_SIZE,
            "n_probe_pairs": N_PROBE_PAIRS,
            "eta_probe": ETA_PROBE,
            "hessian_subset_size": HESSIAN_SUBSET_SIZE,
            "hessian_power_iters": HESSIAN_POWER_ITERS,
            "cross_hessian_batch_size": CROSS_HESSIAN_BATCH_SIZE,
            "cross_hessian_power_iters": CROSS_HESSIAN_POWER_ITERS,
            "max_epochs": max_epochs,
            "num_shards": num_shards,
            "shard_id": shard_id,
        },
    )

    all_jobs: list[tuple[int, str, int, int]] = [
        (n_train, regime, width, seed)
        for n_train in N_TRAIN_GRID
        for regime in REGIMES
        for width in WIDTHS
        for seed in SEEDS
    ]
    my_jobs = [job for idx, job in enumerate(all_jobs) if idx % num_shards == shard_id]
    print(f"[PLAN] {EXP_ID} shard {shard_id}/{num_shards}: {len(my_jobs)}/{len(all_jobs)} runs (epochs={max_epochs}, device={device})")

    result_runs: list[dict[str, Any]] = []
    max_equal_param = 0.0
    max_equal_fisher = 0.0

    for n_train, regime, width, seed in my_jobs:
        run_key = f"n{n_train}|{regime}|w{width}|s{seed}"
        safe_key = run_key.replace("|", "_")

        n_idx = store.axis_index["n_train"][n_train]
        r_idx = store.axis_index["regime"][regime]
        w_idx = store.axis_index["width"][width]
        s_idx = store.axis_index["seed"][seed]

        resume_path = out_dir / f"resume_last_{safe_key}.pt"

        if resume and store.is_done(run_key):
            # Reconstruct summary entry from persisted NPZ store
            c_arr = store.arrays["curves"][n_idx, r_idx, w_idx, s_idx]
            fin_ep = max_epochs
            fin_tr_acc = float(c_arr[fin_ep, CURVE_METRICS.index("train_acc")])
            fin_te_acc = float(c_arr[fin_ep, CURVE_METRICS.index("test_acc")])
            fin_clean_acc = float(c_arr[fin_ep, CURVE_METRICS.index("clean_subset_acc")])
            fin_noisy_acc = float(c_arr[fin_ep, CURVE_METRICS.index("noisy_subset_acc")])
            eq_idx = store.axis_index["probe_kind"]["equal"]
            eq_param_slice = store.arrays["probes"][n_idx, r_idx, w_idx, s_idx, :, eq_idx, :, PROBE_METRICS.index("C_param_norm")]
            eq_fisher_slice = store.arrays["probes"][n_idx, r_idx, w_idx, s_idx, :, eq_idx, :, PROBE_METRICS.index("C_fisher_norm")]
            if np.isfinite(eq_param_slice).any():
                max_equal_param = max(max_equal_param, float(np.nanmax(eq_param_slice)))
            if np.isfinite(eq_fisher_slice).any():
                max_equal_fisher = max(max_equal_fisher, float(np.nanmax(eq_fisher_slice)))
            result_runs.append(
                {
                    "run_key": run_key,
                    "n_train": n_train,
                    "regime": regime,
                    "width": width,
                    "seed": seed,
                    "final_epoch": fin_ep,
                    "final_train_acc": fin_tr_acc,
                    "final_test_acc": fin_te_acc,
                    "final_clean_subset_acc": fin_clean_acc,
                    "final_noisy_subset_acc": fin_noisy_acc,
                    "resumed_done": True,
                }
            )
            print(f"[SKIP-DONE] {run_key} train_acc={fin_tr_acc:.3f} test_acc={fin_te_acc:.3f}")
            continue

        x_tr = x_tr_nested[:n_train]
        y_clean = y_clean_nested[:n_train]
        y_tr, noisy_mask = make_regime_labels(y_clean, regime=regime, seed=seed, num_classes=NUM_CLASSES)

        # Deterministic fixed probe batches for Hessian, Cross-Hessian, and commutator
        sub_gen = torch.Generator(device="cpu").manual_seed(143700 + seed * 37)
        sub_perm = torch.randperm(n_train, generator=sub_gen)
        hess_idx = sub_perm[:HESSIAN_SUBSET_SIZE].to(device)
        ch_idx = sub_perm[:CROSS_HESSIAN_BATCH_SIZE].to(device)
        x_hess_sub, y_hess_sub = x_tr[hess_idx], y_tr[hess_idx]
        x_ch_sub, y_ch_sub = x_tr[ch_idx], y_tr[ch_idx]

        probe_idx_pairs = build_probe_pairs(n_train=n_train, b_probe=PROBE_BATCH_SIZE, n_pairs=N_PROBE_PAIRS, seed=seed)

        set_seed(seed)
        model = build_model(width=width, in_ch=3, num_classes=NUM_CLASSES).to(device)
        opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)

        start_ep = 0
        if resume and resume_path.is_file():
            ckpt = torch.load(resume_path, map_location=device)
            model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            start_ep = int(ckpt["epoch"]) + 1
            print(f"[RESUME] {run_key} from epoch {start_ep} (target {max_epochs})")

        dl_gen = torch.Generator(device="cpu").manual_seed(143900 + seed * 17)
        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=TRAIN_BATCH_SIZE, shuffle=True, generator=dl_gen)

        run_curves: list[dict[str, Any]] = []
        last_good_state: dict[str, Any] | None = None
        t_run = time.time()

        for ep in range(start_ep, max_epochs + 1):
            step_norm_val, grad_norm_val = 0.0, 0.0
            if ep > 0:
                model.train()
                w_before = _flat_params(model)
                g_norms: list[float] = []
                for xb, yb in loader:
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(xb), yb)
                    loss.backward()
                    g_norms.append(
                        float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item())
                    )
                    opt.step()
                w_after = _flat_params(model)
                step_norm_val = float((w_after - w_before).norm().item())
                grad_norm_val = float(np.mean(g_norms)) if g_norms else 0.0

            w_norm = float(_flat_params(model).norm().item())
            rel_step = step_norm_val / max(w_norm, 1e-12)
            ev_tr = eval_split(model, x_tr, y_tr, noisy_mask=noisy_mask, regime=regime)
            ev_te = eval_split(model, x_te, y_te)
            diverged = not (math.isfinite(ev_tr["ce"]) and math.isfinite(ev_te["ce"]))

            if not diverged:
                last_good_state = {
                    "epoch": ep,
                    "model": copy.deepcopy(model.state_dict()),
                    "optimizer": copy.deepcopy(opt.state_dict()),
                }

            c_rec = {
                "exp_id": EXP_ID,
                "run_key": run_key,
                "dataset": DATASET,
                "n_train": n_train,
                "regime": regime,
                "width": width,
                "seed": seed,
                "lr": LR,
                "momentum": MOMENTUM,
                "weight_decay": WEIGHT_DECAY,
                "epoch": ep,
                "train_ce": ev_tr["ce"],
                "train_acc": ev_tr["acc"],
                "test_ce": ev_te["ce"],
                "test_acc": ev_te["acc"],
                "clean_subset_acc": ev_tr["clean_subset_acc"],
                "noisy_subset_acc": ev_tr["noisy_subset_acc"],
                "margin_p10": ev_tr["margin_p10"],
                "weight_norm": w_norm,
                "grad_norm": grad_norm_val,
                "rel_step_norm": rel_step,
                "diverged": diverged,
            }
            run_curves.append(c_rec)
            with curves_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(_sanitize_for_json(c_rec)) + "\n")

            store.arrays["curves"][n_idx, r_idx, w_idx, s_idx, ep, :] = [
                ev_tr["ce"],
                ev_tr["acc"],
                ev_te["ce"],
                ev_te["acc"],
                ev_tr["clean_subset_acc"],
                ev_tr["noisy_subset_acc"],
                ev_tr["margin_p10"],
                w_norm,
                grad_norm_val,
                rel_step,
                1.0 if diverged else 0.0,
            ]

            if ep in probe_epochs and not diverged:
                if ep in SNAPSHOT_EPOCHS or ep == max_epochs:
                    _save_fp16_snapshot(model, snap_dir / f"{safe_key}_ep{ep:05d}.pt")
                pe_idx = store.axis_index["probe_epoch"][ep]
                model.eval()

                # Cross-Hessian M_sigma1 & Top Hessian eigenvalue
                m_sig1 = estimate_cross_hessian_sigma1(
                    model, x_ch_sub, y_ch_sub, n_iters=CROSS_HESSIAN_POWER_ITERS, seed=143 + seed
                )
                lam_max = estimate_hessian_lambda_max(
                    model, x_hess_sub, y_hess_sub, n_iters=HESSIAN_POWER_ITERS, seed=143 + seed
                )
                eos_ratio = (LR * lam_max / 2.0) if math.isfinite(lam_max) else float("nan")
                store.arrays["curvature"][n_idx, r_idx, w_idx, s_idx, pe_idx, :] = [m_sig1, lam_max, eos_ratio]

                # 2-step commutator probes (equal negative control & disjoint random_pair)
                kind_means: dict[str, dict[str, float]] = {}
                for pk in PROBE_KINDS:
                    pk_idx = store.axis_index["probe_kind"][pk]
                    accum: dict[str, list[float]] = {k: [] for k in PROBE_METRICS}
                    for pidx, (idx_a, idx_b) in enumerate(probe_idx_pairs[pk]):
                        b1 = (x_tr[idx_a], y_tr[idx_a])
                        b2 = (x_tr[idx_b], y_tr[idx_b])
                        pr = probe_pair(model, b1, b2, eta=ETA_PROBE, x_eval=x_fisher_eval)
                        if pk == "equal":
                            max_equal_param = max(max_equal_param, pr["C_param_norm"])
                            max_equal_fisher = max(max_equal_fisher, pr["C_fisher_norm"])
                        store.arrays["probes"][n_idx, r_idx, w_idx, s_idx, pe_idx, pk_idx, pidx, :] = [
                            pr[k] for k in PROBE_METRICS
                        ]
                        for k in PROBE_METRICS:
                            accum[k].append(pr[k])
                    kind_means[pk] = {k: float(np.nanmean(v)) for k, v in accum.items()}

                m_rec = {
                    "exp_id": EXP_ID,
                    "run_key": run_key,
                    "dataset": DATASET,
                    "n_train": n_train,
                    "regime": regime,
                    "width": width,
                    "seed": seed,
                    "lr": LR,
                    "epoch": ep,
                    "eta_probe": ETA_PROBE,
                    "probe_batch_size": PROBE_BATCH_SIZE,
                    "n_probe_pairs": N_PROBE_PAIRS,
                    "train_ce": ev_tr["ce"],
                    "train_acc": ev_tr["acc"],
                    "test_ce": ev_te["ce"],
                    "test_acc": ev_te["acc"],
                    "clean_subset_acc": ev_tr["clean_subset_acc"],
                    "noisy_subset_acc": ev_tr["noisy_subset_acc"],
                    "margin_p10": ev_tr["margin_p10"],
                    "weight_norm": w_norm,
                    "grad_norm": grad_norm_val,
                    "rel_step_norm": rel_step,
                    "diverged": diverged,
                    "M_sigma1": m_sig1,
                    "hessian_lambda_max": lam_max,
                    "eos_ratio": eos_ratio,
                    "commutator_means": kind_means,
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(_sanitize_for_json(m_rec)) + "\n")

                # Persist resumable checkpoint periodically for seamless Colab recovery without per-epoch I/O bloat
                if last_good_state is not None and (ep % CHECKPOINT_EVERY == 0 or ep == max_epochs):
                    tmp_res = resume_path.with_suffix(".tmp")
                    torch.save(last_good_state, tmp_res)
                    os.replace(tmp_res, resume_path)
                    store.save()

        if last_good_state is not None:
            tmp_res = resume_path.with_suffix(".tmp")
            torch.save(last_good_state, tmp_res)
            os.replace(tmp_res, resume_path)

        store.mark_done(run_key)
        store.save()

        if run_curves:
            fin = run_curves[-1]
            result_runs.append(
                {
                    "run_key": run_key,
                    "n_train": n_train,
                    "regime": regime,
                    "width": width,
                    "seed": seed,
                    "final_epoch": fin["epoch"],
                    "final_train_acc": fin["train_acc"],
                    "final_test_acc": fin["test_acc"],
                    "final_clean_subset_acc": fin["clean_subset_acc"],
                    "final_noisy_subset_acc": fin["noisy_subset_acc"],
                    "elapsed_sec": round(time.time() - t_run, 2),
                    "learning_curves": [
                        {
                            "epoch": r["epoch"],
                            "train_ce": r["train_ce"],
                            "test_ce": r["test_ce"],
                            "train_acc": r["train_acc"],
                            "test_acc": r["test_acc"],
                            "clean_subset_acc": r["clean_subset_acc"],
                            "noisy_subset_acc": r["noisy_subset_acc"],
                        }
                        for r in run_curves
                    ],
                }
            )
            noisy_s = f"{fin['noisy_subset_acc']:.3f}" if math.isfinite(fin["noisy_subset_acc"]) else "NaN"
            print(
                f"[DONE] {run_key} ep={fin['epoch']} train={fin['train_acc']:.3f} "
                f"test={fin['test_acc']:.3f} noisy={noisy_s} ({time.time() - t_run:.1f}s)"
            )

    summary = {
        "exp_id": EXP_ID,
        "dataset": DATASET,
        "max_epochs": max_epochs,
        "num_shards": num_shards,
        "shard_id": shard_id,
        "n_runs": len(result_runs),
        "max_equal_ctrl_C_param_norm": max_equal_param,
        "max_equal_ctrl_C_fisher_norm": max_equal_fisher,
        "equal_control_pass": (max_equal_param < 1e-10) and (max_equal_fisher < 1e-10),
        "runs": result_runs,
    }
    (out_dir / result_name).write_text(json.dumps(_sanitize_for_json(summary), indent=2), encoding="utf-8")
    print(
        f"[COMPLETE] {EXP_ID} (shard {shard_id}/{num_shards}): {len(result_runs)} runs, "
        f"max_equal_param={max_equal_param:.2e}, max_equal_fisher={max_equal_fisher:.2e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="exp143: Clean Capacity Coherent-to-Memorisation Trajectory (5-Seed Zero-Confound Successor to exp131)"
    )
    parser.add_argument("--smoke-only", action="store_true", help="Run built-in coprime-prime self-test only and exit.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Output directory for results/checkpoints.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Dataset cache directory (CIFAR-10).")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from existing per-run checkpoints (default: enabled).")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Disable auto-resume and start fresh.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Target total epochs (default: 60).")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel shards across GPUs.")
    parser.add_argument("--shard-id", type=int, default=0, help="Zero-based shard index.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_smoke(device)
    if not args.smoke_only:
        run_full(
            device=device,
            out_dir=args.out_dir,
            data_dir=args.data_dir,
            max_epochs=args.epochs,
            resume=args.resume,
            num_shards=args.num_shards,
            shard_id=args.shard_id,
        )


if __name__ == "__main__":
    main()
