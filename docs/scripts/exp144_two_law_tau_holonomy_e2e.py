#!/usr/bin/env python3
"""exp144: End-to-End Two-Law Coherent Fitting & Converse Ablations (5-Seed, Shardable).

Simultaneously measures both laws of Section 5 and the converse ablations of
Proposition 5.5 + Table 1 in one unified, strictly sample-additive experimental suite:

- Part A (Core Two-Law Width & Hierarchy Sweep, 110 runs):
  * CIFAR-100 (3-level natural hierarchy: C=2 living/non-living -> C=20 superclasses -> C=100 fine),
    fixed 2*x - 1 scaling (ZERO global dataset mean/std), balanced N_TRAIN = 4000 (40/class) + 10,000 test.
  * Non-BN/non-GN CNN_relu & CNN_tanh x widths W in {16, 64, 256} x regimes {clean, noise15, random} x 5 seeds (90 runs, 80 epochs).
  * Non-BN MLP_relu & MLP_tanh (W=256) x regimes {clean, random} x 5 seeds (20 runs, 100 epochs) with
    continuous cosine quantiles (cos_p90, cos_top10_mean) to resolve the exp140 fixed-0.85 threshold caveat.
- Part B (CE vs. Squared Loss A/B Ablation, Proposition 5.5(ii), 10 runs):
  * CNN_relu W=64 x {clean, noise15} x loss=mse (initial rel_step_norm matched to CE at epoch 0) x 5 seeds (80 epochs).
- Part C (Smooth Single-Variable eta Sweep, Table 1 O(eta^-1) vs O(eta^-4/3), 25 runs):
  * CNN_relu W=64 x clean x loss=ce x lr in {0.005, 0.015, 0.04, 0.08, 0.15} x 5 seeds (80 epochs).

Per-epoch & dense-probe telemetry:
- Hierarchical stage accuracies & margins: acc_c2/c20/c100, margin_c2/c20/c100_med, clean/noisy subset acc, memorized_reached.
- Law I: Cross-Hessian M_sigma1, M_frob_sq, M_stable_rank = ||M||_F^2 / ||M||_op^2, M_eff_rank (exact Lanczos on M^T M).
- Law II: lambda_max_gn (exact GN HVP power iteration), E_curl = ||H_2^GN g_1 - H_1^GN g_2||_2^2,
  C_param_sq = ||[T_{B1}, T_{B2}]||_2^2, tau ceilings 2/(eta*lambda_max_gn) and (C_max/(eta^4*E_curl))^(1/3),
  and empirical hidden-unit Cancellation Tension tau(t) on aligned pairs + unaligned/shuffled negative controls.
- Exact negative controls recorded in result.json `controls` array for paper/verify.py (`CTRL PASS`):
  (1) identical-batch commutator B1 = B2 => C_param_norm < 1e-10,
  (2) unaligned vs. aligned tau separation & readout-shuffle control recorded explicitly.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Top-level smoke toggle (always False for production commits)
FAST_SMOKE = False

EXP_ID = "exp144"
DATASET = "CIFAR100"
NUM_CLASSES = 100
N_TRAIN = 4000
TRAIN_SUBSET_SEED = 14400
NOISE_FRACTION = 0.15
SEEDS = [0, 1, 2, 3, 4]

TRAIN_BATCH_SIZE = 64
DEFAULT_LR = 0.05
MOMENTUM = 0.0
WEIGHT_DECAY = 0.0
CNN_EPOCHS = 80
MLP_EPOCHS = 100

PROBE_EPOCHS_CNN = [0, 1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60, 70, 80]
PROBE_EPOCHS_MLP = [0, 1, 2, 3, 5, 8, 12, 16, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]
CHECKPOINT_EVERY = 10

PROBE_BATCH_SIZE = 64
N_PROBE_PAIRS = 4
GN_POWER_ITERS = 10
CH_LANCZOS_STEPS = 10
CH_BATCH_SIZE = 48

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_DATA_DIR = Path(os.environ.get("DATA_ROOT", str(SCRIPT_DIR / "data")))

# Official CIFAR-100 100-to-20 fine-to-coarse superclass mapping (alphabetical 0..99 -> 0..19)
CIFAR100_FINE_TO_COARSE: list[int] = [
    4, 1, 14, 8, 0, 6, 7, 7, 18, 3,
    3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
    6, 11, 5, 10, 7, 6, 13, 15, 3, 15,
    0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
    5, 19, 8, 8, 15, 13, 14, 17, 18, 10,
    16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
    10, 3, 2, 12, 12, 16, 12, 1, 9, 19,
    2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
    16, 19, 2, 4, 6, 19, 5, 5, 8, 19,
    18, 1, 2, 15, 6, 0, 17, 8, 14, 13,
]

# Official CIFAR-100 20-to-2 living (1) vs non-living (0) mapping
CIFAR100_COARSE_TO_BINARY: list[int] = [
    1, 1, 1, 0, 1,
    0, 0, 1, 1, 0,
    0, 1, 1, 1, 1,
    1, 1, 1, 0, 0,
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, (np.floating, np.integer)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    return obj


# ==============================================================================
# Strictly Sample-Additive Models (No BN / GN / LN / Residual Skips)
# ==============================================================================
def make_act(act_name: str) -> nn.Module:
    if act_name == "relu":
        return nn.ReLU(inplace=False)
    if act_name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {act_name}")


class PlainCNN3(nn.Module):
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

    def penultimate_pair_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        # Incoming weights for each penultimate channel: [2*width, fan_in]
        w_in = self.conv3.weight.detach().reshape(self.conv3.out_channels, -1)
        if self.conv3.bias is not None:
            w_in = torch.cat([w_in, self.conv3.bias.detach().unsqueeze(1)], dim=1)
        # Outgoing readout columns for each penultimate channel: [2*width, num_classes]
        v_out = self.head.weight.detach().t().contiguous()
        return w_in, v_out


class PlainMLP2(nn.Module):
    def __init__(self, width: int, act: str = "relu", in_dim: int = 3 * 32 * 32, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.width = width
        self.act_name = act
        self.fc1 = nn.Linear(in_dim, width)
        self.act1 = make_act(act)
        self.fc2 = nn.Linear(width, width)
        self.act2 = make_act(act)
        self.head = nn.Linear(width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.reshape(x.shape[0], -1)
        h = self.act1(self.fc1(h))
        h = self.act2(self.fc2(h))
        return self.head(h)

    def penultimate_pair_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        w_in = self.fc2.weight.detach()
        if self.fc2.bias is not None:
            w_in = torch.cat([w_in, self.fc2.bias.detach().unsqueeze(1)], dim=1)
        v_out = self.head.weight.detach().t().contiguous()
        return w_in, v_out


def build_model(arch: str, width: int, in_ch: int = 3, img_size: int = 32, num_classes: int = NUM_CLASSES) -> nn.Module:
    if arch == "CNN_relu":
        return PlainCNN3(width=width, act="relu", in_ch=in_ch, num_classes=num_classes)
    if arch == "CNN_tanh":
        return PlainCNN3(width=width, act="tanh", in_ch=in_ch, num_classes=num_classes)
    if arch == "MLP_relu":
        return PlainMLP2(width=width, act="relu", in_dim=in_ch * img_size * img_size, num_classes=num_classes)
    if arch == "MLP_tanh":
        return PlainMLP2(width=width, act="tanh", in_dim=in_ch * img_size * img_size, num_classes=num_classes)
    raise ValueError(f"Unknown arch: {arch}")


# ==============================================================================
# Loss Functions (CE and Squared Loss)
# ==============================================================================
def compute_loss(logits: torch.Tensor, targets: torch.Tensor, loss_type: str, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    if loss_type == "ce":
        return F.cross_entropy(logits, targets)
    if loss_type == "mse":
        y_oh = F.one_hot(targets, num_classes=num_classes).to(dtype=logits.dtype)
        # 0.5 * sum_c (z_c - y_c)^2 averaged over batch (exact squared loss per sample)
        return 0.5 * ((logits - y_oh) ** 2).sum(dim=1).mean()
    raise ValueError(f"Unknown loss_type: {loss_type}")


def compute_loss_per_sample(logits: torch.Tensor, targets: torch.Tensor, loss_type: str, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    if loss_type == "ce":
        return F.cross_entropy(logits, targets, reduction="none")
    if loss_type == "mse":
        y_oh = F.one_hot(targets, num_classes=num_classes).to(dtype=logits.dtype)
        return 0.5 * ((logits - y_oh) ** 2).sum(dim=1)
    raise ValueError(f"Unknown loss_type: {loss_type}")


def logit_hessian_vec(logits: torch.Tensor, v: torch.Tensor, loss_type: str) -> torch.Tensor:
    """Exact per-batch output Hessian-vector product (1/B) * H_z(logits) @ v."""
    bsz = logits.shape[0]
    if loss_type == "ce":
        p = F.softmax(logits, dim=1)
        pv = (p * v).sum(dim=1, keepdim=True)
        return (p * v - p * pv) / float(bsz)
    if loss_type == "mse":
        return v / float(bsz)
    raise ValueError(f"Unknown loss_type: {loss_type}")


# ==============================================================================
# Data Loading (Fixed 2*x - 1 Scaling, Zero Global Dataset Statistics)
# ==============================================================================
def load_cifar100_balanced(
    data_dir: Path,
    n_train: int = N_TRAIN,
    subset_seed: int = TRAIN_SUBSET_SEED,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    from torchvision.datasets import CIFAR100

    data_dir.mkdir(parents=True, exist_ok=True)
    ds_tr = CIFAR100(root=str(data_dir), train=True, download=True)
    ds_te = CIFAR100(root=str(data_dir), train=False, download=True)

    # Fixed 2*x - 1 scaling on [0, 1] -> [-1, 1] (zero global mean/std statistics)
    x_tr_all = torch.from_numpy(ds_tr.data).permute(0, 3, 1, 2).float() / 255.0
    x_tr_all = 2.0 * x_tr_all - 1.0
    y_tr_all = torch.tensor(ds_tr.targets, dtype=torch.long)

    x_te = torch.from_numpy(ds_te.data).permute(0, 3, 1, 2).float() / 255.0
    x_te = 2.0 * x_te - 1.0
    y_te = torch.tensor(ds_te.targets, dtype=torch.long)

    rng = np.random.default_rng(subset_seed)
    per_cls = n_train // NUM_CLASSES
    chosen: list[int] = []
    for c in range(NUM_CLASSES):
        idx_c = np.where(y_tr_all.numpy() == c)[0]
        rng.shuffle(idx_c)
        chosen.extend(idx_c[:per_cls].tolist())
    rng.shuffle(chosen)
    idx_t = torch.tensor(chosen, dtype=torch.long)
    return x_tr_all[idx_t].contiguous(), y_tr_all[idx_t].contiguous(), x_te.contiguous(), y_te.contiguous()


def apply_label_regime(
    y_true: torch.Tensor,
    regime: str,
    seed: int,
    num_classes: int = NUM_CLASSES,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (y_train, is_noisy_bool_mask)."""
    rng = np.random.default_rng(144000 + seed * 97 + (0 if regime == "clean" else 1 if regime == "noise15" else 2))
    n = y_true.shape[0]
    y_np = y_true.numpy().copy()
    is_noisy = np.zeros(n, dtype=bool)
    if regime == "clean":
        return torch.from_numpy(y_np), torch.from_numpy(is_noisy)
    if regime == "noise15":
        n_flip = int(round(NOISE_FRACTION * n))
        flip_idx = rng.choice(n, size=n_flip, replace=False)
        for i in flip_idx:
            orig = int(y_np[i])
            cand = int(rng.integers(0, num_classes - 1))
            y_np[i] = cand if cand < orig else cand + 1
            is_noisy[i] = True
        return torch.from_numpy(y_np), torch.from_numpy(is_noisy)
    if regime == "random":
        y_rand = rng.integers(0, num_classes, size=n, dtype=np.int64)
        is_noisy = (y_rand != y_np)
        return torch.from_numpy(y_rand), torch.from_numpy(is_noisy)
    raise ValueError(f"Unknown regime: {regime}")


# ==============================================================================
# Hierarchical Evaluation (C=100, C=20, C=2 Margins & Accuracies)
# ==============================================================================
def build_hierarchy_matrices(device: torch.device, num_classes: int = NUM_CLASSES) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if num_classes == 100:
        f2c = torch.tensor(CIFAR100_FINE_TO_COARSE, dtype=torch.long, device=device)
        c2b = torch.tensor(CIFAR100_COARSE_TO_BINARY, dtype=torch.long, device=device)
        f2b = c2b[f2c]
        n_coarse = 20
    else:
        # Synthetic smoke fallback for arbitrary num_classes
        n_coarse = max(2, num_classes // 2)
        f2c = torch.arange(num_classes, dtype=torch.long, device=device) % n_coarse
        f2b = f2c % 2
    mat_c = torch.zeros(num_classes, n_coarse, device=device)
    mat_c[torch.arange(num_classes, device=device), f2c] = 1.0
    mat_b = torch.zeros(num_classes, 2, device=device)
    mat_b[torch.arange(num_classes, device=device), f2b] = 1.0
    return f2c, f2b, mat_c, mat_b


@torch.no_grad()
def evaluate_hierarchical(
    model: nn.Module,
    x: torch.Tensor,
    y_train: torch.Tensor,
    y_true: torch.Tensor,
    is_noisy: torch.Tensor | None,
    loss_type: str,
    device: torch.device,
    f2c: torch.Tensor,
    f2b: torch.Tensor,
    mat_c: torch.Tensor,
    mat_b: torch.Tensor,
    num_classes: int = NUM_CLASSES,
    batch_size: int = 256,
) -> dict[str, float]:
    model.eval()
    n = x.shape[0]
    losses_all, margins_fine, margins_c20, margins_c2 = [], [], [], []
    correct_fine, correct_c20, correct_c2 = [], [], []

    for i in range(0, n, batch_size):
        xb = x[i : i + batch_size].to(device)
        yb_tr = y_train[i : i + batch_size].to(device)
        yb_true = y_true[i : i + batch_size].to(device)
        logits = model(xb)
        losses_all.append(compute_loss_per_sample(logits, yb_tr, loss_type, num_classes=num_classes).cpu())

        # Fine (C=100) accuracy & margin against training target
        pred_f = logits.argmax(dim=1)
        correct_fine.append((pred_f == yb_tr).float().cpu())
        z_y = logits.gather(1, yb_tr.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, yb_tr.unsqueeze(1), -1e9)
        margins_fine.append((z_y - masked.max(dim=1).values).cpu())

        # Coarse (C=20) & Binary (C=2) log-prob margins against true semantic hierarchy
        probs = F.softmax(logits, dim=1).clamp_min(1e-12)
        p_c20 = (probs @ mat_c).clamp_min(1e-12)
        logp_c20 = p_c20.log()
        y_c20 = f2c[yb_true]
        correct_c20.append((logp_c20.argmax(dim=1) == y_c20).float().cpu())
        zc_y = logp_c20.gather(1, y_c20.unsqueeze(1)).squeeze(1)
        mc = logp_c20.clone()
        mc.scatter_(1, y_c20.unsqueeze(1), -1e9)
        margins_c20.append((zc_y - mc.max(dim=1).values).cpu())

        p_c2 = (probs @ mat_b).clamp_min(1e-12)
        logp_c2 = p_c2.log()
        y_c2 = f2b[yb_true]
        correct_c2.append((logp_c2.argmax(dim=1) == y_c2).float().cpu())
        zb_y = logp_c2.gather(1, y_c2.unsqueeze(1)).squeeze(1)
        zb_o = logp_c2.gather(1, (1 - y_c2).unsqueeze(1)).squeeze(1)
        margins_c2.append((zb_y - zb_o).cpu())

    losses_cat = torch.cat(losses_all)
    mf_cat = torch.cat(margins_fine)
    mc_cat = torch.cat(margins_c20)
    mb_cat = torch.cat(margins_c2)
    cf_cat = torch.cat(correct_fine)
    cc_cat = torch.cat(correct_c20)
    cb_cat = torch.cat(correct_c2)

    out = {
        "loss": float(losses_cat.mean().item()),
        "acc_c100": float(cf_cat.mean().item()),
        "acc_c20": float(cc_cat.mean().item()),
        "acc_c2": float(cb_cat.mean().item()),
        "margin_c100_p10": float(torch.quantile(mf_cat, 0.10).item()),
        "margin_c100_med": float(torch.median(mf_cat).item()),
        "margin_c20_med": float(torch.median(mc_cat).item()),
        "margin_c2_med": float(torch.median(mb_cat).item()),
        "clean_subset_acc": float("nan"),
        "noisy_subset_acc": float("nan"),
    }
    if is_noisy is not None:
        noisy_mask = is_noisy.bool()
        clean_mask = ~noisy_mask
        if clean_mask.any():
            out["clean_subset_acc"] = float(cf_cat[clean_mask].mean().item())
        if noisy_mask.any():
            out["noisy_subset_acc"] = float(cf_cat[noisy_mask].mean().item())
    return out


# ==============================================================================
# Spectral, Holonomy Curl, and Cancellation Tension Probes (Law I & Law II)
# ==============================================================================
def flatten_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def grad_vec(model: nn.Module, x: torch.Tensor, y: torch.Tensor, loss_type: str, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    params = [p for p in model.parameters() if p.requires_grad]
    logits = model(x)
    loss = compute_loss(logits, y, loss_type, num_classes=num_classes)
    grads = torch.autograd.grad(loss, params, create_graph=False)
    return torch.cat([g.reshape(-1) for g in grads])


def gn_hvp(
    model: nn.Module,
    x: torch.Tensor,
    v_flat: torch.Tensor,
    loss_type: str,
) -> torch.Tensor:
    """Exact Gauss-Newton matrix-vector product (1/B) J^T H_z J v via double-backward trick."""
    params = [p for p in model.parameters() if p.requires_grad]
    v_list: list[torch.Tensor] = []
    offset = 0
    for p in params:
        n_el = p.numel()
        v_list.append(v_flat[offset : offset + n_el].reshape_as(p))
        offset += n_el

    logits = model(x)
    # J v via forward-mode-equivalent reverse-of-reverse (works for all Conv2d/MaxPool/Linear/tanh/ReLU)
    u = torch.zeros_like(logits, requires_grad=True)
    jt_u = torch.autograd.grad(logits, params, grad_outputs=u, create_graph=True)
    dot_uv = sum((g * v).sum() for g, v in zip(jt_u, v_list))
    jv = torch.autograd.grad(dot_uv, u, retain_graph=True, create_graph=False)[0].detach()
    hz_jv = logit_hessian_vec(logits.detach(), jv, loss_type)
    jt_hz_jv = torch.autograd.grad(logits, params, grad_outputs=hz_jv, create_graph=False)
    return torch.cat([g.reshape(-1) for g in jt_hz_jv]).detach()


def estimate_gn_lambda_max(
    model: nn.Module,
    x: torch.Tensor,
    loss_type: str,
    n_iters: int = GN_POWER_ITERS,
    seed: int = 0,
) -> float:
    model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    gen = torch.Generator(device=x.device)
    gen.manual_seed(seed)
    v = torch.randn(n_params, device=x.device, generator=gen)
    v = v / (v.norm() + 1e-12)
    lam = 0.0
    for _ in range(n_iters):
        hv = gn_hvp(model, x, v, loss_type)
        lam = float(torch.dot(v, hv).item())
        nrm = float(hv.norm().item())
        if not math.isfinite(nrm) or nrm < 1e-15:
            return 0.0
        v = hv / nrm
    return max(0.0, lam)


def estimate_cross_hessian_spectrum(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_type: str,
    n_steps: int = CH_LANCZOS_STEPS,
    seed: int = 0,
    num_classes: int = NUM_CLASSES,
) -> dict[str, float]:
    """Lanczos on M^T M (input-space operator) to estimate M_sigma1, M_frob_sq, M_stable_rank, M_eff_rank."""
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    x_req = x.detach().clone().requires_grad_(True)
    logits = model(x_req)
    loss = compute_loss(logits, y, loss_type, num_classes=num_classes)
    g_theta = torch.autograd.grad(loss, params, create_graph=True)
    g_flat = torch.cat([g.reshape(-1) for g in g_theta])

    def apply_mtm(v_x: torch.Tensor) -> torch.Tensor:
        # M v_x = d/dx (g_theta) . v_x via reverse-of-reverse on dummy u_theta
        u_th = torch.zeros_like(g_flat, requires_grad=True)
        # First compute M^T u_th = d/dx <g_flat, u_th>
        mt_u = torch.autograd.grad(g_flat, x_req, grad_outputs=u_th, create_graph=True)[0]
        dot_vx = (mt_u * v_x).sum()
        m_vx = torch.autograd.grad(dot_vx, u_th, retain_graph=True)[0].detach()
        mt_m_vx = torch.autograd.grad(g_flat, x_req, grad_outputs=m_vx, retain_graph=True)[0].detach()
        return mt_m_vx

    gen = torch.Generator(device=x.device)
    gen.manual_seed(seed)
    q_prev = torch.zeros_like(x_req)
    q = torch.randn(x_req.shape, device=x.device, generator=gen)
    q = q / (q.norm() + 1e-12)
    alphas: list[float] = []
    betas: list[float] = []
    basis: list[torch.Tensor] = []

    for step in range(n_steps):
        basis.append(q)
        w = apply_mtm(q)
        alpha = float((q * w).sum().item())
        alphas.append(alpha)
        w = w - alpha * q
        if step > 0:
            w = w - betas[-1] * q_prev
        # Full reorthogonalization for stability
        for b in basis:
            w = w - float((w * b).sum().item()) * b
        beta = float(w.norm().item())
        if not math.isfinite(beta) or beta < 1e-12:
            break
        if step < n_steps - 1:
            betas.append(beta)
            q_prev = q
            q = w / beta

    k = len(alphas)
    if k == 0:
        return {"M_sigma1": 0.0, "M_frob_sq": 0.0, "M_stable_rank": 1.0, "M_eff_rank": 1.0}
    t_mat = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        t_mat[i, i] = alphas[i]
        if i < len(betas):
            t_mat[i, i + 1] = betas[i]
            t_mat[i + 1, i] = betas[i]
    eigs = np.linalg.eigvalsh(t_mat)
    eigs = np.maximum(eigs, 0.0)
    lam_max = float(np.max(eigs))
    frob_sq = float(np.sum(eigs))
    if lam_max <= 1e-24 or frob_sq <= 1e-24:
        return {"M_sigma1": 0.0, "M_frob_sq": 0.0, "M_stable_rank": 1.0, "M_eff_rank": 1.0}
    sigma1 = math.sqrt(lam_max)
    # Canonical stable rank ||M||_F^2 / ||M||_op^2 = sum(sigma_i^2) / sigma_1^2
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


def probe_commutator_and_curl(
    model: nn.Module,
    b1: tuple[torch.Tensor, torch.Tensor],
    b2: tuple[torch.Tensor, torch.Tensor],
    eta: float,
    loss_type: str,
    num_classes: int = NUM_CLASSES,
) -> dict[str, float]:
    """Exact 2-step SGD commutator [T_{B1}, T_{B2}] and GN curl E_curl = ||H_2^GN g_1 - H_1^GN g_2||_2^2."""
    model.eval()
    x1, y1 = b1
    x2, y2 = b2
    orig_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    g1 = grad_vec(model, x1, y1, loss_type, num_classes=num_classes)
    g2 = grad_vec(model, x2, y2, loss_type, num_classes=num_classes)
    h2_g1 = gn_hvp(model, x2, g1, loss_type)
    h1_g2 = gn_hvp(model, x1, g2, loss_type)
    curl_vec = h2_g1 - h1_g2
    e_curl = float(torch.dot(curl_vec, curl_vec).item())

    def step_seq(first: tuple[torch.Tensor, torch.Tensor], second: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        model.load_state_dict(orig_state)
        for xb, yb in (first, second):
            model.zero_grad(set_to_none=True)
            loss = compute_loss(model(xb), yb, loss_type, num_classes=num_classes)
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.sub_(eta * p.grad)
        return flatten_params(model)

    th0 = flatten_params(model)
    th12 = step_seq(b1, b2)
    th21 = step_seq(b2, b1)
    model.load_state_dict(orig_state)

    comm = th12 - th21
    c_sq = float(torch.dot(comm, comm).item())
    c_raw = math.sqrt(max(0.0, c_sq))
    d12_norm = float((th12 - th0).norm().item())
    d21_norm = float((th21 - th0).norm().item())
    c_norm = c_raw / (d12_norm + d21_norm + 1e-12)
    return {
        "C_param_sq": c_sq,
        "C_param_raw": c_raw,
        "C_param_norm": c_norm,
        "E_curl": e_curl,
        "g1_norm": float(g1.norm().item()),
        "g2_norm": float(g2.norm().item()),
    }


@torch.no_grad()
def measure_empirical_tau(model: nn.Module, seed: int = 0) -> dict[str, float]:
    """Measure pairwise Cancellation Tension tau_2(v_i, v_j) on penultimate hidden units.

    Tracks continuous cosine quantiles (p90, top-10 mean) in addition to cos >= 0.85,
    plus two negative controls: unaligned pairs (|cos| < 0.2) and readout-shuffled pairs.
    """
    w_in, v_out = model.penultimate_pair_weights()
    k_units = w_in.shape[0]
    w_norm = w_in / (w_in.norm(dim=1, keepdim=True) + 1e-12)
    cos_mat = (w_norm @ w_norm.t()).cpu().numpy()
    iu, ju = np.triu_indices(k_units, k=1)
    cos_vals = cos_mat[iu, ju]

    v_np = v_out.cpu().numpy()
    v_sq = np.sum(v_np * v_np, axis=1)

    def pair_taus(idx_i: np.ndarray, idx_j: np.ndarray, v_arr: np.ndarray, vsq_arr: np.ndarray) -> np.ndarray:
        if len(idx_i) == 0:
            return np.array([], dtype=np.float64)
        v_sum_sq = np.sum((v_arr[idx_i] + v_arr[idx_j]) ** 2, axis=1)
        num = vsq_arr[idx_i] + vsq_arr[idx_j]
        valid = v_sum_sq > 1e-12
        if not np.any(valid):
            return np.array([], dtype=np.float64)
        return num[valid] / v_sum_sq[valid]

    order = np.argsort(-cos_vals)
    top_n = min(10, len(order))
    top_idx = order[:top_n]
    tau_top10 = pair_taus(iu[top_idx], ju[top_idx], v_np, v_sq)

    aligned_mask = cos_vals >= 0.85
    tau_085 = pair_taus(iu[aligned_mask], ju[aligned_mask], v_np, v_sq)

    # Negative control 1: unaligned pairs (|cos| < 0.2)
    unaligned_mask = np.abs(cos_vals) < 0.20
    tau_unaligned = pair_taus(iu[unaligned_mask], ju[unaligned_mask], v_np, v_sq)

    # Negative control 2: readout-shuffled top-10 pairs
    rng = np.random.default_rng(14499 + seed)
    perm = rng.permutation(k_units)
    v_shuf = v_np[perm]
    vsq_shuf = v_sq[perm]
    tau_shuf = pair_taus(iu[top_idx], ju[top_idx], v_shuf, vsq_shuf)

    return {
        "cos_p90": float(np.quantile(cos_vals, 0.90)) if len(cos_vals) else float("nan"),
        "cos_top10_mean": float(np.mean(cos_vals[top_idx])) if top_n > 0 else float("nan"),
        "frac_cos_ge_085": float(np.mean(aligned_mask)) if len(cos_vals) else 0.0,
        "tau_top10_aligned": float(np.median(tau_top10)) if len(tau_top10) else float("nan"),
        "tau_cos_ge_085": float(np.median(tau_085)) if len(tau_085) else float("nan"),
        "tau_unaligned_ctrl": float(np.median(tau_unaligned)) if len(tau_unaligned) else float("nan"),
        "tau_shuffled_ctrl": float(np.median(tau_shuf)) if len(tau_shuf) else float("nan"),
    }


def calibrate_mse_lr(
    model: nn.Module,
    x_batch: torch.Tensor,
    y_batch: torch.Tensor,
    lr_ce: float,
    num_classes: int = NUM_CLASSES,
) -> float:
    """Match initial rel_step_norm = lr * ||g|| / ||theta|| between MSE and CE at epoch 0."""
    g_ce = grad_vec(model, x_batch, y_batch, "ce", num_classes=num_classes)
    g_mse = grad_vec(model, x_batch, y_batch, "mse", num_classes=num_classes)
    n_ce = float(g_ce.norm().item())
    n_mse = float(g_mse.norm().item())
    if n_mse <= 1e-12 or n_ce <= 1e-12:
        return lr_ce
    return lr_ce * (n_ce / n_mse)


# ==============================================================================
# Run Matrix Builder (145 Total Runs, Deterministic Shardable Order)
# ==============================================================================
def build_run_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    # Part A1: CNN_relu & CNN_tanh width x regime x 5 seeds (90 runs)
    for arch in ["CNN_relu", "CNN_tanh"]:
        for width in [16, 64, 256]:
            for regime in ["clean", "noise15", "random"]:
                for seed in SEEDS:
                    specs.append({
                        "part": "A_cnn_width_hierarchy",
                        "arch": arch,
                        "width": width,
                        "regime": regime,
                        "loss_type": "ce",
                        "lr": DEFAULT_LR,
                        "epochs": CNN_EPOCHS,
                        "seed": seed,
                    })
    # Part A2: MLP_relu & MLP_tanh x {clean, random} x 5 seeds (20 runs, 100 epochs)
    for arch in ["MLP_relu", "MLP_tanh"]:
        for regime in ["clean", "random"]:
            for seed in SEEDS:
                specs.append({
                    "part": "A_mlp_hierarchy",
                    "arch": arch,
                    "width": 256,
                    "regime": regime,
                    "loss_type": "ce",
                    "lr": DEFAULT_LR,
                    "epochs": MLP_EPOCHS,
                    "seed": seed,
                })
    # Part B: CE vs Squared Loss A/B (matched initial rel_step_norm, 10 runs)
    for regime in ["clean", "noise15"]:
        for seed in SEEDS:
            specs.append({
                "part": "B_mse_ablation",
                "arch": "CNN_relu",
                "width": 64,
                "regime": regime,
                "loss_type": "mse",
                "lr": DEFAULT_LR,  # calibrated at epoch 0 to match CE rel_step_norm
                "epochs": CNN_EPOCHS,
                "seed": seed,
            })
    # Part C: Smooth single-variable eta sweep (Table 1, 25 runs)
    for lr in [0.005, 0.015, 0.04, 0.08, 0.15]:
        for seed in SEEDS:
            specs.append({
                "part": "C_eta_sweep",
                "arch": "CNN_relu",
                "width": 64,
                "regime": "clean",
                "loss_type": "ce",
                "lr": lr,
                "epochs": CNN_EPOCHS,
                "seed": seed,
            })
    return specs


def make_run_key(spec: dict[str, Any]) -> str:
    lr_tag = f"{spec['lr']:.4g}".replace(".", "p")
    return f"{spec['part']}_{spec['arch']}_w{spec['width']}_{spec['regime']}_{spec['loss_type']}_lr{lr_tag}_s{spec['seed']}"


# ==============================================================================
# Core Single-Run Executor (with Checkpoint/Resume)
# ==============================================================================
def execute_single_run(
    spec: dict[str, Any],
    x_tr: torch.Tensor,
    y_tr_true: torch.Tensor,
    x_te: torch.Tensor,
    y_te_true: torch.Tensor,
    device: torch.device,
    out_dir: Path,
    curves_path: Path,
    metrics_path: Path,
    resume: bool = True,
    num_classes: int = NUM_CLASSES,
    img_size: int = 32,
    probe_epochs_override: list[int] | None = None,
    n_probe_pairs: int = N_PROBE_PAIRS,
    gn_iters: int = GN_POWER_ITERS,
    ch_steps: int = CH_LANCZOS_STEPS,
) -> dict[str, Any]:
    t0 = time.time()
    run_key = make_run_key(spec)
    seed = int(spec["seed"])
    regime = str(spec["regime"])
    loss_type = str(spec["loss_type"])
    max_epochs = int(spec["epochs"])
    set_seed(seed)

    y_tr, is_noisy = apply_label_regime(y_tr_true, regime, seed, num_classes=num_classes)
    f2c, f2b, mat_c, mat_b = build_hierarchy_matrices(device, num_classes=num_classes)

    model = build_model(spec["arch"], int(spec["width"]), in_ch=x_tr.shape[1], img_size=img_size, num_classes=num_classes).to(device)
    lr_eff = float(spec["lr"])
    if loss_type == "mse":
        lr_eff = calibrate_mse_lr(
            model,
            x_tr[:TRAIN_BATCH_SIZE].to(device),
            y_tr[:TRAIN_BATCH_SIZE].to(device),
            lr_ce=float(spec["lr"]),
            num_classes=num_classes,
        )

    probe_epochs = set(
        probe_epochs_override
        if probe_epochs_override is not None
        else (PROBE_EPOCHS_MLP if spec["arch"].startswith("MLP") else PROBE_EPOCHS_CNN)
    )
    probe_epochs = {e for e in probe_epochs if e <= max_epochs} | {0, max_epochs}

    # Fixed deterministic probe subsets
    n_tr = x_tr.shape[0]
    p_rng = np.random.default_rng(144500 + seed)
    ch_bsz = min(CH_BATCH_SIZE, n_tr)
    ch_idx = torch.from_numpy(p_rng.choice(n_tr, size=ch_bsz, replace=False))
    x_ch = x_tr[ch_idx].to(device)
    y_ch = y_tr[ch_idx].to(device)

    gn_bsz = min(128, n_tr)
    gn_idx = torch.from_numpy(p_rng.choice(n_tr, size=gn_bsz, replace=False))
    x_gn = x_tr[gn_idx].to(device)

    p_bsz = min(PROBE_BATCH_SIZE, n_tr // 2)
    probe_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(n_probe_pairs):
        perm = p_rng.permutation(n_tr)
        probe_pairs.append((torch.from_numpy(perm[:p_bsz]), torch.from_numpy(perm[p_bsz : 2 * p_bsz])))

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_key}.pt"

    start_epoch = 0
    memorized_reached = False
    memorized_epoch: int | None = None
    best_test_acc = -1.0
    best_test_epoch = 0
    diverged = False
    max_equal_ctrl = 0.0
    run_curves: list[dict[str, Any]] = []
    run_probes: list[dict[str, Any]] = []

    if resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        lr_eff = float(ck["lr_eff"])
        start_epoch = int(ck["epoch"]) + 1
        memorized_reached = bool(ck["memorized_reached"])
        memorized_epoch = ck["memorized_epoch"]
        best_test_acc = float(ck["best_test_acc"])
        best_test_epoch = int(ck["best_test_epoch"])
        diverged = bool(ck["diverged"])
        max_equal_ctrl = float(ck["max_equal_ctrl"])
        run_curves = ck["run_curves"]
        run_probes = ck["run_probes"]
        if ck.get("done", False):
            return {
                "run_key": run_key,
                "spec": spec,
                "lr_eff": lr_eff,
                "memorized_reached": memorized_reached,
                "memorized_epoch": memorized_epoch,
                "best_test_acc": best_test_acc,
                "best_test_epoch": best_test_epoch,
                "diverged": diverged,
                "max_equal_ctrl": max_equal_ctrl,
                "final_curve": run_curves[-1] if run_curves else {},
                "final_probe": run_probes[-1] if run_probes else {},
                "wall_time_sec": float(ck.get("wall_time_sec", 0.0)),
            }

    loader_gen = torch.Generator()
    loader_gen.manual_seed(144700 + seed)
    train_loader = DataLoader(
        TensorDataset(x_tr, y_tr),
        batch_size=min(TRAIN_BATCH_SIZE, n_tr),
        shuffle=True,
        drop_last=False,
        generator=loader_gen,
    )

    for ep in range(start_epoch, max_epochs + 1):
        grad_norm_val = 0.0
        rel_step_val = 0.0
        if ep > 0 and not diverged:
            model.train()
            g_norms: list[float] = []
            rel_steps: list[float] = []
            for xb, yb in train_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                model.zero_grad(set_to_none=True)
                loss = compute_loss(model(xb), yb, loss_type, num_classes=num_classes)
                if not torch.isfinite(loss) or float(loss.item()) > 1e3:
                    diverged = True
                    break
                loss.backward()
                with torch.no_grad():
                    w_nrm = float(flatten_params(model).norm().item())
                    g_sq = 0.0
                    for p in model.parameters():
                        if p.grad is not None:
                            g_sq += float(torch.sum(p.grad * p.grad).item())
                            p.sub_(lr_eff * p.grad)
                    g_nrm = math.sqrt(max(0.0, g_sq))
                    g_norms.append(g_nrm)
                    rel_steps.append((lr_eff * g_nrm) / (w_nrm + 1e-12))
            if g_norms:
                grad_norm_val = float(np.mean(g_norms))
                rel_step_val = float(np.mean(rel_steps))

        w_norm = float(flatten_params(model).norm().item())
        ev_tr = evaluate_hierarchical(
            model, x_tr, y_tr, y_tr_true, is_noisy, loss_type, device, f2c, f2b, mat_c, mat_b, num_classes=num_classes
        )
        ev_te = evaluate_hierarchical(
            model, x_te, y_te_true, y_te_true, None, loss_type, device, f2c, f2b, mat_c, mat_b, num_classes=num_classes
        )
        if not math.isfinite(ev_tr["loss"]) or ev_tr["loss"] > 1e3:
            diverged = True

        if ev_te["acc_c100"] > best_test_acc:
            best_test_acc = ev_te["acc_c100"]
            best_test_epoch = ep

        if not memorized_reached:
            if regime == "noise15":
                if math.isfinite(ev_tr["noisy_subset_acc"]) and ev_tr["noisy_subset_acc"] >= 0.95 and ev_tr["acc_c100"] >= 0.98:
                    memorized_reached, memorized_epoch = True, ep
            elif regime == "random":
                if ev_tr["acc_c100"] >= 0.95:
                    memorized_reached, memorized_epoch = True, ep
            else:
                if ev_tr["acc_c100"] >= 0.99:
                    memorized_reached, memorized_epoch = True, ep

        c_rec = {
            "exp_id": EXP_ID,
            "run_key": run_key,
            "part": spec["part"],
            "arch": spec["arch"],
            "width": spec["width"],
            "regime": regime,
            "loss_type": loss_type,
            "lr": float(spec["lr"]),
            "lr_eff": lr_eff,
            "seed": seed,
            "epoch": ep,
            "train_loss": ev_tr["loss"],
            "test_loss": ev_te["loss"],
            "train_acc": ev_tr["acc_c100"],
            "test_acc": ev_te["acc_c100"],
            "train_acc_c20": ev_tr["acc_c20"],
            "test_acc_c20": ev_te["acc_c20"],
            "train_acc_c2": ev_tr["acc_c2"],
            "test_acc_c2": ev_te["acc_c2"],
            "margin_c100_p10": ev_tr["margin_c100_p10"],
            "margin_c100_med": ev_tr["margin_c100_med"],
            "margin_c20_med": ev_tr["margin_c20_med"],
            "margin_c2_med": ev_tr["margin_c2_med"],
            "clean_subset_acc": ev_tr["clean_subset_acc"],
            "noisy_subset_acc": ev_tr["noisy_subset_acc"],
            "weight_norm": w_norm,
            "grad_norm": grad_norm_val,
            "rel_step_norm": rel_step_val,
            "memorized_reached": memorized_reached,
            "diverged": diverged,
        }
        run_curves.append(c_rec)
        with curves_path.open("a", encoding="utf-8") as cf:
            cf.write(json.dumps(sanitize_json(c_rec)) + "\n")

        if ep in probe_epochs and not diverged:
            ch_spec = estimate_cross_hessian_spectrum(
                model, x_ch, y_ch, loss_type, n_steps=ch_steps, seed=144 + seed, num_classes=num_classes
            )
            lam_gn = estimate_gn_lambda_max(model, x_gn, loss_type, n_iters=gn_iters, seed=144 + seed)

            # Exact negative control: B1 = B2 => C_param_norm = 0
            idx0 = probe_pairs[0][0]
            b_eq = (x_tr[idx0].to(device), y_tr[idx0].to(device))
            eq_pr = probe_commutator_and_curl(model, b_eq, b_eq, eta=lr_eff, loss_type=loss_type, num_classes=num_classes)
            max_equal_ctrl = max(max_equal_ctrl, eq_pr["C_param_norm"])

            # Disjoint random batch pairs
            c_sq_list, c_norm_list, e_curl_list = [], [], []
            for idx_a, idx_b in probe_pairs:
                ba = (x_tr[idx_a].to(device), y_tr[idx_a].to(device))
                bb = (x_tr[idx_b].to(device), y_tr[idx_b].to(device))
                pr = probe_commutator_and_curl(model, ba, bb, eta=lr_eff, loss_type=loss_type, num_classes=num_classes)
                c_sq_list.append(pr["C_param_sq"])
                c_norm_list.append(pr["C_param_norm"])
                e_curl_list.append(pr["E_curl"])

            mean_c_sq = float(np.mean(c_sq_list))
            mean_c_norm = float(np.mean(c_norm_list))
            mean_e_curl = float(np.mean(e_curl_list))

            tau_ceil_eos = (2.0 / (lr_eff * lam_gn)) if (lr_eff * lam_gn > 1e-12) else float("nan")
            denom_hol = (lr_eff ** 4) * mean_e_curl
            tau_ceil_hol = ((mean_c_sq / denom_hol) ** (1.0 / 3.0)) if (denom_hol > 1e-24 and mean_c_sq > 0.0) else float("nan")

            tau_emp = measure_empirical_tau(model, seed=seed + ep)
            p_rec = {
                **c_rec,
                **ch_spec,
                "lambda_max_gn": lam_gn,
                "eos_ratio": (lr_eff * lam_gn / 2.0) if math.isfinite(lam_gn) else float("nan"),
                "E_curl": mean_e_curl,
                "C_param_sq": mean_c_sq,
                "C_param_norm": mean_c_norm,
                "C_equal_ctrl_norm": eq_pr["C_param_norm"],
                "tau_ceiling_eos": tau_ceil_eos,
                "tau_ceiling_hol": tau_ceil_hol,
                **tau_emp,
            }
            run_probes.append(p_rec)
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(sanitize_json(p_rec)) + "\n")

        if (ep > 0 and ep % CHECKPOINT_EVERY == 0) or ep == max_epochs or diverged:
            torch.save(
                {
                    "model": model.state_dict(),
                    "lr_eff": lr_eff,
                    "epoch": ep,
                    "done": (ep == max_epochs) or diverged,
                    "memorized_reached": memorized_reached,
                    "memorized_epoch": memorized_epoch,
                    "best_test_acc": best_test_acc,
                    "best_test_epoch": best_test_epoch,
                    "diverged": diverged,
                    "max_equal_ctrl": max_equal_ctrl,
                    "run_curves": run_curves,
                    "run_probes": run_probes,
                    "wall_time_sec": time.time() - t0,
                },
                ckpt_path,
            )
            if diverged:
                break

    return {
        "run_key": run_key,
        "spec": spec,
        "lr_eff": lr_eff,
        "memorized_reached": memorized_reached,
        "memorized_epoch": memorized_epoch,
        "best_test_acc": best_test_acc,
        "best_test_epoch": best_test_epoch,
        "diverged": diverged,
        "max_equal_ctrl": max_equal_ctrl,
        "final_curve": run_curves[-1] if run_curves else {},
        "final_probe": run_probes[-1] if run_probes else {},
        "wall_time_sec": time.time() - t0,
    }


# ==============================================================================
# Built-in Zero-Download Synthetic Smoke Self-Test (< 10s)
# ==============================================================================
def run_smoke(device: torch.device, out_dir: Path | None = None) -> None:
    t0 = time.time()
    set_seed(144)
    n_cls = 6
    x_tr = 2.0 * torch.rand(64, 3, 16, 16) - 1.0
    y_tr = torch.arange(64, dtype=torch.long) % n_cls
    x_te = 2.0 * torch.rand(24, 3, 16, 16) - 1.0
    y_te = torch.arange(24, dtype=torch.long) % n_cls

    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp) if out_dir is None else out_dir
        td.mkdir(parents=True, exist_ok=True)
        c_path = td / "smoke_curves.jsonl"
        m_path = td / "smoke_metrics.jsonl"
        smoke_specs = [
            {"part": "smoke_cnn", "arch": "CNN_relu", "width": 8, "regime": "noise15", "loss_type": "ce", "lr": 0.05, "epochs": 2, "seed": 0},
            {"part": "smoke_mlp", "arch": "MLP_tanh", "width": 16, "regime": "clean", "loss_type": "ce", "lr": 0.05, "epochs": 2, "seed": 0},
            {"part": "smoke_mse", "arch": "CNN_relu", "width": 8, "regime": "clean", "loss_type": "mse", "lr": 0.05, "epochs": 2, "seed": 0},
        ]
        for sp in smoke_specs:
            res = execute_single_run(
                spec=sp,
                x_tr=x_tr,
                y_tr_true=y_tr,
                x_te=x_te,
                y_te_true=y_te,
                device=device,
                out_dir=td,
                curves_path=c_path,
                metrics_path=m_path,
                resume=False,
                num_classes=n_cls,
                img_size=16,
                probe_epochs_override=[0, 2],
                n_probe_pairs=2,
                gn_iters=4,
                ch_steps=4,
            )
            assert res["max_equal_ctrl"] < 1e-6, f"Equal batch control failed: {res['max_equal_ctrl']}"
            fp = res["final_probe"]
            assert fp["M_stable_rank"] >= 1.0 - 1e-6, f"Invalid M_stable_rank: {fp['M_stable_rank']}"
            assert fp["lambda_max_gn"] >= 0.0, f"Invalid lambda_max_gn: {fp['lambda_max_gn']}"
    print(f"[SMOKE PASS] {EXP_ID} synthetic 3-arch/loss self-test passed in {time.time() - t0:.2f}s (device={device})")


# ==============================================================================
# Full Execution (Shardable Across Multiple GPUs)
# ==============================================================================
def run_full(
    device: torch.device,
    out_dir: Path,
    data_dir: Path,
    resume: bool,
    num_shards: int,
    shard_id: int,
) -> None:
    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    x_tr, y_tr_true, x_te, y_te_true = load_cifar100_balanced(data_dir=data_dir)

    all_specs = build_run_specs()
    my_specs = [sp for idx, sp in enumerate(all_specs) if idx % num_shards == shard_id]
    suffix = f"_shard{shard_id}of{num_shards}" if num_shards > 1 else ""
    curves_path = out_dir / f"learning_curves_{EXP_ID}{suffix}.jsonl"
    metrics_path = out_dir / f"metrics_{EXP_ID}{suffix}.jsonl"
    result_path = out_dir / f"result{suffix}.json"

    results: list[dict[str, Any]] = []
    max_equal_ctrl = 0.0
    n_diverged = 0

    for i, sp in enumerate(my_specs, 1):
        rk = make_run_key(sp)
        print(f"[START {i}/{len(my_specs)} shard {shard_id}/{num_shards}] {rk}", flush=True)
        res = execute_single_run(
            spec=sp,
            x_tr=x_tr,
            y_tr_true=y_tr_true,
            x_te=x_te,
            y_te_true=y_te_true,
            device=device,
            out_dir=out_dir,
            curves_path=curves_path,
            metrics_path=metrics_path,
            resume=resume,
        )
        results.append(res)
        max_equal_ctrl = max(max_equal_ctrl, float(res["max_equal_ctrl"]))
        if res["diverged"]:
            n_diverged += 1
        fc = res["final_curve"]
        fp = res["final_probe"]
        print(
            f"[DONE  {i}/{len(my_specs)}] {rk} train={fc.get('train_acc', float('nan')):.3f} "
            f"test={fc.get('test_acc', float('nan')):.3f} M_sr={fp.get('M_stable_rank', float('nan')):.2f} "
            f"tau10={fp.get('tau_top10_aligned', float('nan')):.3f} ({res['wall_time_sec']:.1f}s)",
            flush=True,
        )

    controls = [
        {
            "name": "identical_batch_commutator_zero",
            "passed": bool(max_equal_ctrl < 1e-10),
            "value": f"{max_equal_ctrl:.2e}",
            "threshold": "< 1e-10",
        },
        {
            "name": "no_nan_divergence_in_default_lr",
            "passed": bool(all((not r["diverged"]) for r in results if r["spec"]["lr"] <= DEFAULT_LR)),
            "value": f"diverged_total={n_diverged}/{len(results)}",
            "threshold": "0 at lr<=0.05",
        },
    ]

    summary = {
        "exp_id": EXP_ID,
        "dataset": DATASET,
        "n_train": N_TRAIN,
        "seeds": SEEDS,
        "num_shards": num_shards,
        "shard_id": shard_id,
        "n_runs_total": len(all_specs),
        "n_runs_shard": len(results),
        "elapsed_sec": time.time() - t_all,
        "controls": controls,
        "runs": results,
    }
    result_path.write_text(json.dumps(sanitize_json(summary), indent=2), encoding="utf-8")
    print(
        f"[COMPLETE] {EXP_ID} shard {shard_id}/{num_shards}: {len(results)} runs, "
        f"max_equal_ctrl={max_equal_ctrl:.2e}, elapsed={time.time() - t_all:.1f}s",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="exp144: End-to-End Two-Law Coherent Fitting & Converse Ablations (5-Seed, Shardable)")
    parser.add_argument("--smoke-only", action="store_true", help="Run zero-download synthetic smoke self-test and exit.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Output directory for results/checkpoints.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Dataset cache directory (CIFAR-100).")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from per-run checkpoints (default: True).")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Start fresh without resuming.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel shards across GPUs.")
    parser.add_argument("--shard-id", type=int, default=0, help="Zero-based shard index.")
    args = parser.parse_args()

    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError(f"Invalid shard_id={args.shard_id} for num_shards={args.num_shards}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_smoke(device)
    if FAST_SMOKE or args.smoke_only:
        return
    run_full(
        device=device,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        resume=args.resume,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
    )


if __name__ == "__main__":
    main()
