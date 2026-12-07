#!/usr/bin/env python3
"""exp141: Prediction 3 — Same-Function Cancellation Tension & Async-SGD Staleness Margin.

Tests how same-function k=2 coordinate-copy expansion with signed cancellation weights
(a, 1 - a) and cancellation tension tau(a) = a^2 + (1 - a)^2 governs:
  1. Exact 1-step stale discrepancy on the expanded hidden layer:
       sum_j ||w_j^{async} - w_j^{sync}||^2  propto  tau(a)  (ratio to a=0.5 is exact 2*tau(a))
  2. Two-step commutator C_param_norm at t=0 across equal / intra / inter / rand pairs.
  3. Maximum stable staleness delay d_max(a) under delayed finite-step CE-SGD
     (momentum=0.0, weight_decay=0.0) across DELAYS = [0, 1, 2, 4, 8, 16], directly
     testing the theoretical scaling prediction d_max(a) propto 1 / tau(a).

Protocol compliance (2026-12-06):
- Unconditionally runs built-in coprime-prime <2s run_smoke(device) self-test before
  run_full() (NO FAST_SMOKE flag; smoke artifacts are discarded in a temp directory).
- Fixed 2*x - 1 input scaling (zero global dataset mean/std statistics).
- Plain finite-step CE-SGD (momentum=0.0, weight_decay=0.0 — NO weight decay).
- Strictly sample-additive (non-BN) architectures across both tanh & ReLU:
  MLP_tanh, MLP_relu, CNN_relu.
- Saves StructuredNPZStore (exp141_data.npz + exp141_meta.json), JSONL logs
  (metrics_exp141.jsonl, learning_curves_exp141.jsonl), result.json (with embedded
  per-epoch learning curves and max_stable_delay table), and resume_last_*.pt.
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
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

from npz_store import StructuredNPZStore

# ==============================================================================
# Experiment Configuration
# ==============================================================================
EXP_ID = "exp141"
DATASETS = ["CIFAR10", "FashionMNIST"]
ARCHS = ["MLP_tanh", "MLP_relu", "CNN_relu"]
SEEDS = [0, 1, 2]

A_GRID = [0.5, 1.0, 1.5, 2.0, 3.0]
DELAYS = [0, 1, 2, 4, 8, 16]

WARMSTART_EPOCHS = 5
WARMSTART_LR = 0.05
ASYNC_EPOCHS = 15
ASYNC_LR = 0.05
WEIGHT_DECAY = 0.0
TRAIN_BATCH_SIZE = 128

REGIMES = ["equal", "intra", "inter", "rand"]
PROBE_BATCH_SIZE = 64
N_PROBE_PAIRS = 12
ETA_PROBE = 0.01

DIVERGE_LOSS_THRESHOLD = 1e6

RESULTS_DIR = SCRIPT_DIR / "results"
DATA_DIR = Path(os.environ.get("DATA_ROOT", str(SCRIPT_DIR / "data")))


def tau_of_a(a: float) -> float:
    """Cancellation tension tau(a) = a^2 + (1 - a)^2."""
    return float(a * a + (1.0 - a) * (1.0 - a))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==============================================================================
# Strictly Sample-Additive (Non-BN) Architectures & Exact k=2 Expansion
# ==============================================================================
class ExpandableMLP(nn.Module):
    """2-hidden-layer sample-additive MLP (tanh or ReLU) with exact k=2 expansion."""

    def __init__(
        self,
        in_ch: int,
        h: int,
        w: int,
        num_classes: int,
        act: str,
        hidden1: int = 128,
        hidden2: int = 128,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.h = h
        self.w = w
        self.num_classes = num_classes
        self.act_name = act
        self.hidden1 = hidden1
        self.hidden2 = hidden2

        self.fc1 = nn.Linear(in_ch * h * w, hidden1)
        self.fc2 = nn.Linear(hidden1, hidden2)
        self.head = nn.Linear(hidden2, num_classes)
        self.act = nn.Tanh() if act == "tanh" else nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.flatten(1)
        z = self.act(self.fc1(z))
        z = self.act(self.fc2(z))
        return self.head(z)

    def expanded_layer(self) -> nn.Module:
        return self.fc2


class ExpandableCNN(nn.Module):
    """3-conv sample-additive ReLU CNN (no BN) with exact k=2 channel expansion."""

    def __init__(
        self,
        in_ch: int,
        h: int,
        w: int,
        num_classes: int,
        width: int = 32,
        last_width: int | None = None,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.h = h
        self.w = w
        self.num_classes = num_classes
        self.width = width
        self.last_width = width * 2 if last_width is None else last_width

        self.conv1 = nn.Conv2d(in_ch, width, 3, padding=1)
        self.conv2 = nn.Conv2d(width, width * 2, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(width * 2, self.last_width, 3, stride=2, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(self.last_width, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.relu(self.conv1(x), inplace=False)
        z = F.relu(self.conv2(z), inplace=False)
        z = F.relu(self.conv3(z), inplace=False)
        z = self.pool(z).flatten(1)
        return self.head(z)

    def expanded_layer(self) -> nn.Module:
        return self.conv3


def build_narrow_model(
    arch: str,
    in_ch: int,
    h: int,
    w: int,
    num_classes: int,
    smoke: bool = False,
) -> nn.Module:
    if arch == "MLP_tanh":
        hid = 13 if smoke else 128
        return ExpandableMLP(in_ch, h, w, num_classes, act="tanh", hidden1=hid, hidden2=hid)
    if arch == "MLP_relu":
        hid = 13 if smoke else 128
        return ExpandableMLP(in_ch, h, w, num_classes, act="relu", hidden1=hid, hidden2=hid)
    if arch == "CNN_relu":
        width = 7 if smoke else 32
        return ExpandableCNN(in_ch, h, w, num_classes, width=width, last_width=width * 2)
    raise ValueError(f"Unknown arch: {arch}")


@torch.no_grad()
def expand_k2_cc(narrow_model: nn.Module, a: float) -> nn.Module:
    """Exact same-function k=2 coordinate-copy expansion with cancellation weights (a, 1 - a).

    Duplicates every penultimate hidden unit/channel j into two identical copies:
      w_{j,1} = w_j,  w_{j,2} = w_j,  b_{j,1} = b_j,  b_{j,2} = b_j
    and splits readout weights across the two copies with weights (a, 1 - a):
      v_{:, j, 1} = a * v_{:, j},  v_{:, j, 2} = (1 - a) * v_{:, j}.

    Holds identically for both tanh and ReLU (zero positive-homogeneity assumption):
      f_wide(x) = a * V h(x) + (1 - a) * V h(x) + b_out = f_narrow(x).
    """
    device = next(narrow_model.parameters()).device
    b_coeff = 1.0 - float(a)
    a_coeff = float(a)

    if isinstance(narrow_model, ExpandableMLP):
        wide = ExpandableMLP(
            narrow_model.in_ch,
            narrow_model.h,
            narrow_model.w,
            narrow_model.num_classes,
            act=narrow_model.act_name,
            hidden1=narrow_model.hidden1,
            hidden2=narrow_model.hidden2 * 2,
        ).to(device)
        wide.fc1.weight.copy_(narrow_model.fc1.weight)
        wide.fc1.bias.copy_(narrow_model.fc1.bias)
        wide.fc2.weight.copy_(torch.cat([narrow_model.fc2.weight, narrow_model.fc2.weight], dim=0))
        wide.fc2.bias.copy_(torch.cat([narrow_model.fc2.bias, narrow_model.fc2.bias], dim=0))
        wide.head.weight.copy_(
            torch.cat([a_coeff * narrow_model.head.weight, b_coeff * narrow_model.head.weight], dim=1)
        )
        wide.head.bias.copy_(narrow_model.head.bias)
        return wide

    if isinstance(narrow_model, ExpandableCNN):
        wide = ExpandableCNN(
            narrow_model.in_ch,
            narrow_model.h,
            narrow_model.w,
            narrow_model.num_classes,
            width=narrow_model.width,
            last_width=narrow_model.last_width * 2,
        ).to(device)
        wide.conv1.weight.copy_(narrow_model.conv1.weight)
        wide.conv1.bias.copy_(narrow_model.conv1.bias)
        wide.conv2.weight.copy_(narrow_model.conv2.weight)
        wide.conv2.bias.copy_(narrow_model.conv2.bias)
        wide.conv3.weight.copy_(torch.cat([narrow_model.conv3.weight, narrow_model.conv3.weight], dim=0))
        wide.conv3.bias.copy_(torch.cat([narrow_model.conv3.bias, narrow_model.conv3.bias], dim=0))
        wide.head.weight.copy_(
            torch.cat([a_coeff * narrow_model.head.weight, b_coeff * narrow_model.head.weight], dim=1)
        )
        wide.head.bias.copy_(narrow_model.head.bias)
        return wide

    raise TypeError(f"Unsupported model type for expand_k2_cc: {type(narrow_model)}")


# ==============================================================================
# Data Loading (Fixed 2*x - 1 Scaling, Zero Global Statistics)
# ==============================================================================
def load_dataset_tensors(
    ds_name: str, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    import torchvision
    import torchvision.transforms as T

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tf = T.Compose([T.ToTensor(), T.Lambda(lambda t: 2.0 * t - 1.0)])
    ds_map = {
        "CIFAR10": (torchvision.datasets.CIFAR10, 10),
        "FashionMNIST": (torchvision.datasets.FashionMNIST, 10),
    }
    if ds_name not in ds_map:
        raise ValueError(f"Unknown dataset: {ds_name}")
    cls, num_classes = ds_map[ds_name]
    ds_tr = cls(root=str(DATA_DIR), train=True, download=True, transform=tf)
    ds_te = cls(root=str(DATA_DIR), train=False, download=True, transform=tf)
    x_tr = torch.stack([ds_tr[i][0] for i in range(len(ds_tr))]).to(device)
    y_tr = torch.tensor([ds_tr[i][1] for i in range(len(ds_tr))], dtype=torch.long, device=device)
    x_te = torch.stack([ds_te[i][0] for i in range(len(ds_te))]).to(device)
    y_te = torch.tensor([ds_te[i][1] for i in range(len(ds_te))], dtype=torch.long, device=device)
    return x_tr, y_tr, x_te, y_te, num_classes


def build_probe_pairs(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    num_classes: int,
    b_probe: int,
    n_pairs: int,
    seed: int,
) -> dict[str, list[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]]]:
    rng = random.Random(14100 + seed * 97 + b_probe * 13)
    by_class = {c: (y_tr == c).nonzero(as_tuple=False).reshape(-1).tolist() for c in range(num_classes)}
    valid = [c for c, idxs in by_class.items() if len(idxs) >= max(2, b_probe)]
    if len(valid) < 2:
        valid = [c for c, idxs in by_class.items() if len(idxs) >= 1]

    def _draw(c: int, k: int) -> list[int]:
        pool = by_class[c]
        return rng.sample(pool, k) if len(pool) >= k else [rng.choice(pool) for _ in range(k)]

    out: dict[str, list[Any]] = {r: [] for r in REGIMES}
    for k in range(n_pairs):
        # equal: B1 = B2 (exact negative control)
        c0 = rng.choice(valid)
        i0 = _draw(c0, b_probe)
        b_eq = (x_tr[i0], y_tr[i0])
        out["equal"].append((b_eq, b_eq))

        # intra: same class, disjoint samples where possible
        c1 = rng.choice(valid)
        pool1 = by_class[c1]
        if len(pool1) >= 2 * b_probe:
            i1 = rng.sample(pool1, 2 * b_probe)
            out["intra"].append(
                ((x_tr[i1[:b_probe]], y_tr[i1[:b_probe]]), (x_tr[i1[b_probe:]], y_tr[i1[b_probe:]]))
            )
        else:
            out["intra"].append(
                ((x_tr[_draw(c1, b_probe)], y_tr[_draw(c1, b_probe)]), (x_tr[_draw(c1, b_probe)], y_tr[_draw(c1, b_probe)]))
            )

        # inter: two distinct classes
        ca, cb = rng.sample(valid, 2)
        ia, ib = _draw(ca, b_probe), _draw(cb, b_probe)
        ba, bb = (x_tr[ia], y_tr[ia]), (x_tr[ib], y_tr[ib])
        out["inter"].append((ba, bb))

        # rand: same images as inter, uniform random labels
        g_rand = torch.Generator(device="cpu").manual_seed(14199 + seed * 1000 + b_probe * 31 + k)
        yr1 = torch.randint(0, num_classes, (b_probe,), generator=g_rand, dtype=torch.long).to(x_tr.device)
        yr2 = torch.randint(0, num_classes, (b_probe,), generator=g_rand, dtype=torch.long).to(x_tr.device)
        out["rand"].append(((ba[0], yr1), (bb[0], yr2)))

    return out


# ==============================================================================
# Flat-Parameter Utilities, 1-Step Stale Discrepancy, & 2-Step Commutator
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


def _expanded_layer_grad_vec(model: nn.Module, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Gradient vector restricted to the expanded hidden layer parameters w_j (weight + bias)."""
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    target_params = list(model.expanded_layer().parameters())
    grads = torch.autograd.grad(loss, target_params, create_graph=False)
    return torch.cat([g.detach().reshape(-1) for g in grads])


def measure_1step_stale_w_sq_err(
    model_curr: nn.Module,
    model_stale: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor],
    lr: float,
) -> float:
    """Compute exact 1-step stale discrepancy sum_j ||w_j^{async} - w_j^{sync}||^2 on expanded layer.

    Given current expanded state theta_0 = expand_k2_cc(narrow_curr, a) and 1-step stale
    expanded state theta_stale = expand_k2_cc(narrow_prev, a):
      w_j^{sync}  = w_j^{(0)} - lr * grad_{w_j} L_B(theta_0)
      w_j^{async} = w_j^{(0)} - lr * grad_{w_j} L_B(theta_stale)
      sum_j ||w_j^{async} - w_j^{sync}||^2 = lr^2 * ||g_w(theta_stale) - g_w(theta_0)||^2.

    Because grad_{w_{j,1}} = a * grad_{w_j} and grad_{w_{j,2}} = (1 - a) * grad_{w_j}
    identically at both states, this equals tau(a) * lr^2 * ||g_narrow(prev) - g_narrow(curr)||^2
    with exact ratio 2 * tau(a) relative to a = 0.5, and exact 0 for d_delay = 0 (stale == curr).
    """
    xb, yb = batch
    g_sync = _expanded_layer_grad_vec(model_curr, xb, yb)
    g_stale = _expanded_layer_grad_vec(model_stale, xb, yb)
    diff = (-lr) * (g_stale - g_sync)
    return float((diff * diff).sum().item())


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
        float(F.cosine_similarity(g1.unsqueeze(0), g2.unsqueeze(0)).item())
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
        float(F.cosine_similarity(d12.unsqueeze(0), d21.unsqueeze(0)).item())
        if (d12_n > 1e-12 and d21_n > 1e-12)
        else 1.0
    )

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
        "disp_cos_d12_d21": disp_cos,
        "grad_cos_g1_g2": grad_cos,
        "fisher_disp_cos": fisher_disp_cos,
        "C_param_raw": c_raw,
        "C_param_norm": c_norm,
        "C_fisher_raw": c_fisher_raw,
        "C_fisher_norm": c_fisher_norm,
        "g1_norm": g1_n,
        "g2_norm": g2_n,
    }


@torch.no_grad()
def eval_split(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 512
) -> tuple[float, float, float]:
    model.eval()
    total_ce, total_ok, n = 0.0, 0, x.size(0)
    margins = []
    for i in range(0, n, batch_size):
        xb, yb = x[i : i + batch_size], y[i : i + batch_size]
        logits = model(xb)
        if not torch.isfinite(logits).all():
            return float("nan"), 0.0, float("nan")
        total_ce += float(F.cross_entropy(logits, yb, reduction="sum").item())
        total_ok += int((logits.argmax(dim=1) == yb).sum().item())
        correct_l = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, yb.unsqueeze(1), -1e9)
        margins.append((correct_l - masked.max(dim=1).values).cpu())
    all_m = torch.cat(margins)
    p10 = float(torch.quantile(all_m, 0.10).item())
    return total_ce / n, total_ok / n, p10


# ==============================================================================
# Warm-Start & Ring-Buffer Delayed Async-SGD Engine (Plain CE-SGD, wd=0.0)
# ==============================================================================
def train_warmstart_narrow(
    model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
) -> tuple[nn.Module, nn.Module]:
    """Warm-start narrow base model with plain CE-SGD (momentum=0.0, wd=0.0).

    Returns (narrow_prev, narrow_curr) where narrow_prev is the exact state 1 mini-batch
    step before narrow_curr.
    """
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0, weight_decay=WEIGHT_DECAY)
    n_tr = x_tr.size(0)
    narrow_prev = copy.deepcopy(model)

    for ep in range(epochs):
        g_ep = torch.Generator(device="cpu").manual_seed(141000 + seed * 100 + ep)
        perm = torch.randperm(n_tr, generator=g_ep).to(x_tr.device)
        model.train()
        n_steps = (n_tr + batch_size - 1) // batch_size
        for step_idx in range(n_steps):
            if ep == epochs - 1 and step_idx == n_steps - 1:
                narrow_prev = copy.deepcopy(model)
            idx = perm[step_idx * batch_size : (step_idx + 1) * batch_size]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()

    return narrow_prev, model


def run_delayed_async_sgd(
    init_model: nn.Module,
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    x_te: torch.Tensor,
    y_te: torch.Tensor,
    d_delay: int,
    epochs: int,
    lr: float,
    batch_size: int,
    seed: int,
    resume_state: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None, bool]:
    """Run delayed finite-step CE-SGD (momentum=0.0, wd=0.0) via a parameter ring buffer.

    At step t, applies grad L_{B_t}(theta_{t - d_delay}) to theta_t:
      theta_{t+1} = theta_t - lr * grad L_{B_t}(theta_{max(0, t - d_delay)}).
    For d_delay = 0, this is identically standard synchronous CE-SGD.
    """
    model = copy.deepcopy(init_model)
    n_tr = x_tr.size(0)
    ring_buf: deque[torch.Tensor] = deque(maxlen=d_delay + 1)

    start_ep = 0
    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
        for vec in resume_state["ring_buf"]:
            ring_buf.append(vec.to(x_tr.device))
        start_ep = int(resume_state["epoch"]) + 1
    else:
        ring_buf.append(_flat_params(model).clone())

    curves: list[dict[str, Any]] = []
    last_good_state: dict[str, Any] | None = None
    diverged_flag = False

    for ep in range(start_ep, epochs + 1):
        step_norm_val, grad_norm_val = 0.0, 0.0
        if ep > 0 and not diverged_flag:
            model.train()
            w_before = _flat_params(model).clone()
            g_norms: list[float] = []
            # Deterministic mini-batch order shared across all (a, d_delay) for same (dataset, arch, seed)
            g_ep = torch.Generator(device="cpu").manual_seed(241000 + seed * 100 + ep)
            perm = torch.randperm(n_tr, generator=g_ep).to(x_tr.device)

            for i in range(0, n_tr, batch_size):
                idx = perm[i : i + batch_size]
                xb, yb = x_tr[idx], y_tr[idx]
                theta_t = _flat_params(model).clone()

                if d_delay == 0:
                    g_vec = _grad_vec(model, xb, yb)
                else:
                    theta_stale = ring_buf[0]
                    _set_flat_params(model, theta_stale)
                    g_vec = _grad_vec(model, xb, yb)

                if not torch.isfinite(g_vec).all():
                    diverged_flag = True
                    _set_flat_params(model, theta_t)
                    break

                g_norms.append(float(g_vec.norm().item()))
                theta_next = theta_t - lr * g_vec
                if not torch.isfinite(theta_next).all():
                    diverged_flag = True
                    _set_flat_params(model, theta_t)
                    break

                _set_flat_params(model, theta_next)
                ring_buf.append(theta_next.clone())

            if not diverged_flag:
                w_after = _flat_params(model)
                step_norm_val = float((w_after - w_before).norm().item())
                grad_norm_val = float(np.mean(g_norms)) if g_norms else 0.0

        if diverged_flag:
            tr_ce, tr_acc, tr_p10 = float("nan"), 0.0, float("nan")
            te_ce, te_acc = float("nan"), 0.0
            w_norm, rel_step = float("nan"), float("nan")
        else:
            w_norm = float(_flat_params(model).norm().item())
            rel_step = step_norm_val / max(w_norm, 1e-12)
            tr_ce, tr_acc, tr_p10 = eval_split(model, x_tr, y_tr)
            te_ce, te_acc, _ = eval_split(model, x_te, y_te)
            if (
                not (math.isfinite(tr_ce) and math.isfinite(te_ce))
                or tr_ce > DIVERGE_LOSS_THRESHOLD
                or te_ce > DIVERGE_LOSS_THRESHOLD
            ):
                diverged_flag = True
            else:
                last_good_state = {
                    "epoch": ep,
                    "model": copy.deepcopy(model.state_dict()),
                    "ring_buf": [v.detach().cpu().clone() for v in ring_buf],
                }

        curves.append(
            {
                "epoch": ep,
                "train_ce": tr_ce,
                "train_acc": tr_acc,
                "test_ce": te_ce,
                "test_acc": te_acc,
                "margin_p10": tr_p10,
                "rel_step_norm": rel_step,
                "weight_norm": w_norm,
                "grad_norm": grad_norm_val,
                "diverged": diverged_flag,
            }
        )

    return curves, last_good_state, diverged_flag


# ==============================================================================
# Mandatory Coprime-Prime Built-In Self-Test (runs unconditionally before full)
# ==============================================================================
def run_smoke(device: torch.device) -> None:
    t0 = time.time()
    set_seed(141)
    # Coprime prime dimensions: C=3, H=7, W=11, N_tr=13, N_te=7, batch=5, num_classes=5
    c_in, h, w, n_tr, n_te, n_cls, bs = 3, 7, 11, 13, 7, 5, 5
    x_tr = 2.0 * torch.rand(n_tr, c_in, h, w, device=device) - 1.0
    y_tr = torch.arange(n_tr, device=device) % n_cls
    x_te = 2.0 * torch.rand(n_te, c_in, h, w, device=device) - 1.0
    y_te = torch.arange(n_te, device=device) % n_cls
    probe_batch = (x_tr[:bs], y_tr[:bs])

    with tempfile.TemporaryDirectory() as tmpdir:
        for arch in ARCHS:
            narrow = build_narrow_model(arch, c_in, h, w, n_cls, smoke=True).to(device)
            narrow_prev, narrow_curr = train_warmstart_narrow(
                narrow, x_tr, y_tr, epochs=1, lr=WARMSTART_LR, batch_size=bs, seed=0
            )
            with torch.no_grad():
                f_narrow_te = narrow_curr(x_te)

            err_at_05: float | None = None
            for a in A_GRID:
                wide_curr = expand_k2_cc(narrow_curr, a)
                wide_prev = expand_k2_cc(narrow_prev, a)

                # 1. Exact same-function preservation across tanh and ReLU
                with torch.no_grad():
                    f_wide_te = wide_curr(x_te)
                    f_diff = float((f_wide_te - f_narrow_te).abs().max().item())
                assert f_diff < 1e-5, f"Smoke same-function failed on {arch} a={a}: max_diff={f_diff:.2e}"

                # 2. Exact d_delay = 0 synchronous control (< 1e-10)
                d0_err = measure_1step_stale_w_sq_err(wide_curr, wide_curr, probe_batch, lr=ASYNC_LR)
                assert d0_err < 1e-10, f"Smoke d_delay=0 control failed on {arch} a={a}: {d0_err:.2e}"

                # 3. Exact 2*tau(a) ratio on 1-step stale discrepancy
                err_a = measure_1step_stale_w_sq_err(wide_curr, wide_prev, probe_batch, lr=ASYNC_LR)
                assert err_a > 0.0 and math.isfinite(err_a), f"Smoke stale err degenerate on {arch} a={a}: {err_a}"
                if a == 0.5:
                    err_at_05 = err_a
                else:
                    assert err_at_05 is not None
                    ratio = err_a / err_at_05
                    expected = 2.0 * tau_of_a(a)
                    rel_err = abs(ratio - expected) / expected
                    assert rel_err < 1e-4, (
                        f"Smoke tau(a) ratio failed on {arch} a={a}: "
                        f"got {ratio:.6f}, expected {expected:.6f} (rel_err={rel_err:.2e})"
                    )

            # 4. Exact equal-batch commutator control (< 1e-6)
            wide_probe = expand_k2_cc(narrow_curr, 1.5)
            pairs = build_probe_pairs(x_tr, y_tr, n_cls, b_probe=bs, n_pairs=2, seed=0)
            eq_res = probe_pair(wide_probe, pairs["equal"][0][0], pairs["equal"][0][1], eta=ETA_PROBE, x_eval=x_te[:5])
            assert eq_res["C_param_norm"] < 1e-6, f"Smoke equal commutator failed on {arch}: {eq_res}"
            assert eq_res["C_fisher_norm"] < 1e-6, f"Smoke Fisher equal commutator failed on {arch}: {eq_res}"
            assert abs(eq_res["disp_cos_d12_d21"] - 1.0) < 1e-5, f"Smoke equal disp_cos failed on {arch}: {eq_res}"
            _ = probe_pair(wide_probe, pairs["inter"][0][0], pairs["inter"][0][1], eta=ETA_PROBE, x_eval=x_te[:5])

            # 5. Verify ring-buffer Async-SGD d_delay=0 matches exact torch.optim.SGD & d_delay=2 runs cleanly
            ref_model = copy.deepcopy(wide_probe)
            ref_opt = torch.optim.SGD(ref_model.parameters(), lr=ASYNC_LR, momentum=0.0, weight_decay=0.0)
            g_ep = torch.Generator(device="cpu").manual_seed(241000 + 0 * 100 + 1)
            perm = torch.randperm(n_tr, generator=g_ep).to(device)
            for i in range(0, n_tr, bs):
                idx = perm[i : i + bs]
                ref_opt.zero_grad(set_to_none=True)
                F.cross_entropy(ref_model(x_tr[idx]), y_tr[idx]).backward()
                ref_opt.step()

            c_d0, st_d0, div_d0 = run_delayed_async_sgd(
                wide_probe, x_tr, y_tr, x_te, y_te, d_delay=0, epochs=1, lr=ASYNC_LR, batch_size=bs, seed=0
            )
            assert not div_d0 and st_d0 is not None
            sync_model_check = copy.deepcopy(wide_probe)
            sync_model_check.load_state_dict(st_d0["model"])
            sync_sq_err = float(((_flat_params(sync_model_check) - _flat_params(ref_model)) ** 2).sum().item())
            assert sync_sq_err < 1e-10, f"Smoke d_delay=0 vs torch.optim.SGD mismatch on {arch}: {sync_sq_err:.2e}"

            c_d2, _, _ = run_delayed_async_sgd(
                wide_probe, x_tr, y_tr, x_te, y_te, d_delay=2, epochs=1, lr=ASYNC_LR, batch_size=bs, seed=0
            )
            assert len(c_d0) == 2 and len(c_d2) == 2 and math.isfinite(c_d0[-1]["train_ce"])

        # 6. Verify StructuredNPZStore write/read in temp dir
        st = StructuredNPZStore(
            out_dir=tmpdir,
            prefix="smoke_exp141",
            axes={"arch": ARCHS, "a": A_GRID, "delay": DELAYS, "epoch": [0, 1]},
            arrays_spec={"curves": (["arch", "a", "delay", "epoch"], ["train_ce", "test_ce"], "float32")},
        )
        st.arrays["curves"][0, 0, 0, 0, :] = [1.6, 1.6]
        st.save()
        assert (Path(tmpdir) / "smoke_exp141_data.npz").is_file()

    print(
        f"[SMOKE PASS] All {len(ARCHS)} archs (MLP_tanh, MLP_relu, CNN_relu), "
        f"same-function <1e-5, d_delay=0 ctrl <1e-10, exact 2*tau(a) ratio <1e-4, "
        f"equal commutator <1e-6, NPZ store verified in {time.time() - t0:.2f}s"
    )


# ==============================================================================
# Full Execution
# ==============================================================================
def run_full(
    device: torch.device,
    datasets: list[str],
    archs: list[str],
    seeds: list[int],
    async_epochs: int = ASYNC_EPOCHS,
    async_lr: float = ASYNC_LR,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / f"metrics_{EXP_ID}.jsonl"
    curves_path = RESULTS_DIR / f"learning_curves_{EXP_ID}.jsonl"

    curve_metrics = [
        "train_ce",
        "train_acc",
        "test_ce",
        "test_acc",
        "margin_p10",
        "rel_step_norm",
        "weight_norm",
        "grad_norm",
        "diverged",
    ]
    probe_metrics = [
        "disp_cos_d12_d21",
        "grad_cos_g1_g2",
        "fisher_disp_cos",
        "C_param_raw",
        "C_param_norm",
        "C_fisher_raw",
        "C_fisher_norm",
        "g1_norm",
        "g2_norm",
    ]
    stale_metrics = [
        "tau_a",
        "max_func_diff",
        "init_train_ce",
        "d0_sync_ctrl_sq_err",
        "async_sync_w_sq_err",
        "async_sync_w_sq_err_ratio",
        "expected_2tau_ratio",
        "max_stable_delay",
    ]

    store = StructuredNPZStore(
        out_dir=RESULTS_DIR,
        prefix=EXP_ID,
        axes={
            "dataset": datasets,
            "arch": archs,
            "seed": seeds,
            "a": A_GRID,
            "delay": DELAYS,
            "epoch": list(range(async_epochs + 1)),
            "regime": REGIMES,
            "pair_idx": list(range(N_PROBE_PAIRS)),
        },
        arrays_spec={
            "curves": (["dataset", "arch", "seed", "a", "delay", "epoch"], curve_metrics, "float32"),
            "probes": (["dataset", "arch", "seed", "a", "regime", "pair_idx"], probe_metrics, "float32"),
            "stale": (["dataset", "arch", "seed", "a"], stale_metrics, "float32"),
        },
        extra_meta={
            "exp_id": EXP_ID,
            "warmstart_epochs": WARMSTART_EPOCHS,
            "warmstart_lr": WARMSTART_LR,
            "async_epochs": async_epochs,
            "async_lr": async_lr,
            "weight_decay": WEIGHT_DECAY,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "probe_batch_size": PROBE_BATCH_SIZE,
            "eta_probe": ETA_PROBE,
            "a_grid": A_GRID,
            "tau_grid": [tau_of_a(a) for a in A_GRID],
            "delays": DELAYS,
        },
    )

    result_runs: list[dict[str, Any]] = []
    max_stable_table: list[dict[str, Any]] = []
    max_equal_ctrl = 0.0
    max_d0_ctrl = 0.0
    max_tau_ratio_rel_err = 0.0

    for ds_name in datasets:
        x_tr, y_tr, x_te, y_te, num_classes = load_dataset_tensors(ds_name, device)
        in_ch, h, w = x_tr.shape[1], x_tr.shape[2], x_tr.shape[3]
        ds_idx = store.axis_index["dataset"][ds_name]

        for arch in archs:
            arch_idx = store.axis_index["arch"][arch]
            for seed in seeds:
                seed_idx = store.axis_index["seed"][seed]
                base_key = f"{ds_name}|{arch}|s{seed}"
                set_seed(seed)

                # 1. Warm-start train narrow base model (5 epochs, lr=0.05, wd=0.0)
                narrow_model = build_narrow_model(arch, in_ch, h, w, num_classes, smoke=False).to(device)
                narrow_prev, narrow_curr = train_warmstart_narrow(
                    narrow_model,
                    x_tr,
                    y_tr,
                    epochs=WARMSTART_EPOCHS,
                    lr=WARMSTART_LR,
                    batch_size=TRAIN_BATCH_SIZE,
                    seed=seed,
                )
                with torch.no_grad():
                    f_narrow_eval = narrow_curr(x_te[:128])
                narrow_tr_ce, narrow_tr_acc, _ = eval_split(narrow_curr, x_tr, y_tr)
                narrow_te_ce, narrow_te_acc, _ = eval_split(narrow_curr, x_te, y_te)
                print(
                    f"[WARMSTART] {base_key} ep={WARMSTART_EPOCHS} "
                    f"train_ce={narrow_tr_ce:.4f} train_acc={narrow_tr_acc:.3f} "
                    f"test_ce={narrow_te_ce:.4f} test_acc={narrow_te_acc:.3f}"
                )

                # Fixed probe pairs & stale-discrepancy probe batch for this (dataset, arch, seed)
                probe_pairs = build_probe_pairs(x_tr, y_tr, num_classes, PROBE_BATCH_SIZE, N_PROBE_PAIRS, seed)
                stale_probe_batch = (x_tr[:TRAIN_BATCH_SIZE], y_tr[:TRAIN_BATCH_SIZE])
                x_fisher_eval = x_te[:128]

                err_at_05: float | None = None

                # 2. Expand to k=2 at each a in A_GRID
                for a in A_GRID:
                    a_idx = store.axis_index["a"][a]
                    t_a = tau_of_a(a)
                    wide_curr = expand_k2_cc(narrow_curr, a)
                    wide_prev = expand_k2_cc(narrow_prev, a)

                    with torch.no_grad():
                        f_diff = float((wide_curr(x_te[:128]) - f_narrow_eval).abs().max().item())

                    # 3a. Exact 1-step stale discrepancy & d_delay=0 control at t=0
                    d0_ctrl = measure_1step_stale_w_sq_err(wide_curr, wide_curr, stale_probe_batch, lr=async_lr)
                    err_a = measure_1step_stale_w_sq_err(wide_curr, wide_prev, stale_probe_batch, lr=async_lr)
                    max_d0_ctrl = max(max_d0_ctrl, d0_ctrl)
                    if a == 0.5:
                        err_at_05 = err_a
                    ratio = err_a / max(err_at_05 or 1e-30, 1e-30)
                    expected_ratio = 2.0 * t_a
                    rel_err = abs(ratio - expected_ratio) / expected_ratio
                    max_tau_ratio_rel_err = max(max_tau_ratio_rel_err, rel_err)

                    # 3b. Exact 2-step commutator probe at t=0
                    wide_curr.eval()
                    c_param_means: dict[str, float] = {}
                    for reg in REGIMES:
                        reg_idx = store.axis_index["regime"][reg]
                        reg_c_vals: list[float] = []
                        for pidx, (b1, b2) in enumerate(probe_pairs[reg]):
                            pr = probe_pair(wide_curr, b1, b2, eta=ETA_PROBE, x_eval=x_fisher_eval)
                            reg_c_vals.append(pr["C_param_norm"])
                            if reg == "equal":
                                max_equal_ctrl = max(max_equal_ctrl, pr["C_param_norm"])
                            m_rec = {
                                "exp_id": EXP_ID,
                                "kind": "commutator_t0",
                                "dataset": ds_name,
                                "arch": arch,
                                "seed": seed,
                                "a": a,
                                "tau_a": t_a,
                                "regime": reg,
                                "pair_idx": pidx,
                                "eta_probe": ETA_PROBE,
                                **pr,
                            }
                            with metrics_path.open("a", encoding="utf-8") as mf:
                                mf.write(json.dumps(m_rec) + "\n")
                            store.arrays["probes"][ds_idx, arch_idx, seed_idx, a_idx, reg_idx, pidx, :] = [
                                pr[k] for k in probe_metrics
                            ]
                        c_param_means[reg] = float(np.mean(reg_c_vals))

                    # 4. Delayed Async-SGD sweep across DELAYS
                    stable_delays: list[int] = []
                    init_tr_ce_ref = narrow_tr_ce

                    for d_delay in DELAYS:
                        d_idx = store.axis_index["delay"][d_delay]
                        run_key = f"{ds_name}|{arch}|s{seed}|a{a:g}|d{d_delay}"
                        safe_key = run_key.replace("|", "_").replace(".", "p")
                        resume_path = RESULTS_DIR / f"resume_last_{safe_key}.pt"

                        resume_state = None
                        if resume_path.is_file():
                            ckpt = torch.load(resume_path, map_location=device)
                            if int(ckpt["epoch"]) < async_epochs:
                                resume_state = ckpt
                                print(f"[RESUME] {run_key} from epoch {int(ckpt['epoch']) + 1}")

                        curves, last_good_state, diverged = run_delayed_async_sgd(
                            init_model=wide_curr,
                            x_tr=x_tr,
                            y_tr=y_tr,
                            x_te=x_te,
                            y_te=y_te,
                            d_delay=d_delay,
                            epochs=async_epochs,
                            lr=async_lr,
                            batch_size=TRAIN_BATCH_SIZE,
                            seed=seed,
                            resume_state=resume_state,
                        )

                        for c in curves:
                            ep = int(c["epoch"])
                            c_rec = {
                                "exp_id": EXP_ID,
                                "run_key": run_key,
                                "dataset": ds_name,
                                "arch": arch,
                                "seed": seed,
                                "a": a,
                                "tau_a": t_a,
                                "d_delay": d_delay,
                                "lr": async_lr,
                                "wd": WEIGHT_DECAY,
                                **c,
                            }
                            with curves_path.open("a", encoding="utf-8") as cf:
                                cf.write(json.dumps(c_rec) + "\n")
                            store.arrays["curves"][ds_idx, arch_idx, seed_idx, a_idx, d_idx, ep, :] = [
                                c["train_ce"],
                                c["train_acc"],
                                c["test_ce"],
                                c["test_acc"],
                                c["margin_p10"],
                                c["rel_step_norm"],
                                c["weight_norm"],
                                c["grad_norm"],
                                1.0 if c["diverged"] else 0.0,
                            ]

                        if last_good_state is not None:
                            tmp_res = resume_path.with_suffix(".tmp")
                            torch.save(last_good_state, tmp_res)
                            os.replace(tmp_res, resume_path)

                        init_tr_ce = (
                            curves[0]["train_ce"]
                            if (curves and int(curves[0]["epoch"]) == 0)
                            else narrow_tr_ce
                        )
                        init_tr_ce_ref = init_tr_ce
                        final_c = curves[-1]
                        stable_reached = (
                            (not diverged)
                            and math.isfinite(final_c["train_ce"])
                            and (final_c["train_ce"] < init_tr_ce)
                        )
                        if stable_reached:
                            stable_delays.append(d_delay)

                        store.mark_done(run_key)
                        result_runs.append(
                            {
                                "run_key": run_key,
                                "dataset": ds_name,
                                "arch": arch,
                                "seed": seed,
                                "a": a,
                                "tau_a": t_a,
                                "d_delay": d_delay,
                                "lr": async_lr,
                                "init_train_ce": init_tr_ce,
                                "final_train_ce": final_c["train_ce"],
                                "final_test_ce": final_c["test_ce"],
                                "final_train_acc": final_c["train_acc"],
                                "final_test_acc": final_c["test_acc"],
                                "diverged": diverged,
                                "stable_reached": stable_reached,
                                "learning_curves": [
                                    {
                                        "epoch": r["epoch"],
                                        "train_ce": r["train_ce"],
                                        "test_ce": r["test_ce"],
                                        "train_acc": r["train_acc"],
                                        "test_acc": r["test_acc"],
                                        "diverged": r["diverged"],
                                    }
                                    for r in curves
                                ],
                            }
                        )

                    max_stable_d = max(stable_delays) if stable_delays else -1
                    store.arrays["stale"][ds_idx, arch_idx, seed_idx, a_idx, :] = [
                        t_a,
                        f_diff,
                        init_tr_ce_ref,
                        d0_ctrl,
                        err_a,
                        ratio,
                        expected_ratio,
                        float(max_stable_d),
                    ]
                    stale_rec = {
                        "exp_id": EXP_ID,
                        "kind": "stale_and_margin",
                        "dataset": ds_name,
                        "arch": arch,
                        "seed": seed,
                        "a": a,
                        "tau_a": t_a,
                        "inv_tau_a": 1.0 / t_a,
                        "max_func_diff": f_diff,
                        "init_train_ce": init_tr_ce_ref,
                        "d0_sync_ctrl_sq_err": d0_ctrl,
                        "async_sync_w_sq_err": err_a,
                        "async_sync_w_sq_err_ratio": ratio,
                        "expected_2tau_ratio": expected_ratio,
                        "tau_ratio_rel_err": rel_err,
                        "C_param_norm_t0_mean": c_param_means,
                        "max_stable_delay": max_stable_d,
                        "stable_delays": stable_delays,
                    }
                    max_stable_table.append(stale_rec)
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(stale_rec) + "\n")

                    store.save()
                    print(
                        f"[CELL] {base_key} a={a:g} tau={t_a:g} "
                        f"ratio={ratio:.4f} (exp {expected_ratio:g}) "
                        f"C_inter={c_param_means['inter']:.4f} "
                        f"max_stable_delay={max_stable_d}"
                    )

    summary = {
        "exp_id": EXP_ID,
        "warmstart_epochs": WARMSTART_EPOCHS,
        "warmstart_lr": WARMSTART_LR,
        "async_epochs": async_epochs,
        "async_lr": async_lr,
        "weight_decay": WEIGHT_DECAY,
        "a_grid": A_GRID,
        "tau_grid": [tau_of_a(a) for a in A_GRID],
        "delays": DELAYS,
        "n_runs": len(result_runs),
        "max_equal_ctrl_C_param_norm": max_equal_ctrl,
        "equal_control_pass": max_equal_ctrl < 1e-6,
        "max_d0_sync_ctrl_sq_err": max_d0_ctrl,
        "d0_control_pass": max_d0_ctrl < 1e-10,
        "max_tau_ratio_rel_err": max_tau_ratio_rel_err,
        "tau_ratio_pass": max_tau_ratio_rel_err < 1e-4,
        "max_stable_delay_table": max_stable_table,
        "runs": result_runs,
    }
    (RESULTS_DIR / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[COMPLETE] {EXP_ID}: {len(result_runs)} delayed runs, "
        f"max_d0_ctrl={max_d0_ctrl:.2e}, max_tau_rel_err={max_tau_ratio_rel_err:.2e}, "
        f"max_equal_ctrl={max_equal_ctrl:.2e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="exp141: Same-Function Cancellation Tension & Async-SGD Staleness Margin"
    )
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Run built-in coprime-prime self-test only and exit.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=ASYNC_EPOCHS,
        help="Target Async-SGD epochs per (a, d_delay) run.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=ASYNC_LR,
        help="Fixed learning rate for delayed Async-SGD sweep (wd=0.0).",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=DATASETS,
        choices=DATASETS,
        help="Subset of datasets to run.",
    )
    parser.add_argument(
        "--archs",
        nargs="+",
        default=ARCHS,
        choices=ARCHS,
        help="Subset of architectures to run.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=SEEDS,
        help="Subset of seeds to run.",
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_smoke(device)
    if not args.smoke_only:
        run_full(
            device=device,
            datasets=args.datasets,
            archs=args.archs,
            seeds=args.seeds,
            async_epochs=args.epochs,
            async_lr=args.lr,
        )


if __name__ == "__main__":
    main()
