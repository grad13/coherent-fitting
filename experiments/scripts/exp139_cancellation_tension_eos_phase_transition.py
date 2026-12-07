#!/usr/bin/env python3
"""exp139: Prediction 1 — Same-Function Cancellation Tension EoS Phase Transition & Dinh et al. (2017) Verification.

Tests the exact Cancellation-Copy (CC) vs. Kronecker (K) expansion theory under plain
finite-step Cross-Entropy SGD (momentum=0.0, weight_decay=0.0) across both tanh and ReLU
(MLP_tanh, MLP_relu, CNN_tanh, CNN_relu) on CIFAR10 and FashionMNIST:

1. Exact functional fiber: expanding a warm-started narrow hidden layer into k=2 copies
   (a*v, w) and ((1-a)*v, w) preserves f(x) identically across all a in A_GRID and for
   full_zero_pad (a=1.0, w_2=0, v_2=0).
2. Exact static t=0 Cancellation Tension tau(a) = a^2 + (1-a)^2 slope-1 scaling of:
   - incoming-weight gradient norm^2: ||g_W||^2 / ||g_w||^2 = tau(a)
   - incoming-weight Gauss-Newton sharpness: lambda_max(H_W^GN) / lambda_max(H_w^GN) = tau(a)
   - incoming-weight Cross-Hessian energy: ||M_W||_F^2 / ||M_w||_F^2 = tau(a)
   establishing activation-independent (both tanh and ReLU) Dinh et al. (2017) sharpness
   inflation without requiring positive homogeneity.
3. Dynamic plain-SGD rollout (20 epochs, fixed lr near EoS, wd=0.0):
   - K-expansion (a=0.5, tau=0.5): exact K-confinement ||w_1 - w_2|| = 0 and maximal EoS margin.
   - Output-only 0-padding (a=1.0, tau=1.0): dormant output copy wakes up on step 1.
   - Full 0-padding (a=1.0, w_2=0, v_2=0): exact dormancy ||v_2|| + ||w_2|| = 0 for all t.
   - High-tension opposite-sign CC (a in {1.5, 2.5, 5.0, 10.0}, tau up to 181.0): crosses
     the Edge-of-Stability boundary tau(a) > 2 / (eta * lambda_max(H_w^GN)), triggering
     step-1 loss spikes, EoS oscillation, or divergence.

Protocol compliance (2026-12-06):
- Unconditionally runs built-in coprime-prime <2s run_smoke() self-test before run_full()
  (no FAST_SMOKE flag; smoke artifacts are discarded in a temporary directory).
- Fixed 2*x - 1 input scaling (no global dataset mean/std statistics).
- Plain finite-step CE-SGD (momentum=0.0, weight_decay=0.0) with identical fixed lr and
  identical mini-batch order across all 8 conditions per (dataset, arch, seed).
- Saves StructuredNPZStore (exp139_data.npz + exp139_meta.json), JSONL logs
  (metrics_exp139.jsonl, learning_curves_exp139.jsonl), result.json (with embedded
  per-epoch learning curves), and resume_last_*.pt.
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
# Experiment Configuration
# ==============================================================================
EXP_ID = "exp139"
ARCHS = ["MLP_tanh", "MLP_relu", "CNN_tanh", "CNN_relu"]
DATASETS = ["CIFAR10", "FashionMNIST"]
SEEDS = [0, 1, 2]

WARMUP_EPOCHS = 5
WARMUP_LR = 0.05
ROLLOUT_EPOCHS = 20
ROLLOUT_LR = 0.05
TRAIN_BATCH_SIZE = 128
PROBE_BATCH_SIZE = 128
GN_POWER_ITERS = 30
CROSS_HESSIAN_PROBES = 16

A_GRID = [0.5, 0.7, 1.0, 1.5, 2.5, 5.0, 10.0]
CONDITIONS: list[str] = [f"a{a:.1f}" for a in A_GRID] + ["full_zero_pad"]
CONDITION_SPEC: dict[str, tuple[float, bool]] = {
    **{f"a{a:.1f}": (float(a), False) for a in A_GRID},
    "full_zero_pad": (1.0, True),
}


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    return obj

RESULTS_DIR = SCRIPT_DIR / "results"
DATA_DIR = Path(os.environ.get("DATA_ROOT", str(SCRIPT_DIR / "data")))


def tau_theory(a: float) -> float:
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
# Strictly Sample-Additive (Non-BN) Architectures (tanh & ReLU) + k=2 CC Expand
# ==============================================================================
def _make_activation(act_name: str) -> nn.Module:
    if act_name == "tanh":
        return nn.Tanh()
    if act_name == "relu":
        return nn.ReLU(inplace=False)
    raise ValueError(f"Unsupported activation (only tanh/relu allowed): {act_name}")


class ExpandableMLP(nn.Module):
    """Single-hidden-layer MLP with explicit incoming (fc1) and outgoing (fc2) layers."""

    def __init__(
        self,
        in_ch: int,
        h: int,
        w: int,
        num_classes: int,
        hidden: int,
        act_name: str,
        narrow_hidden: int | None = None,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.h = h
        self.w = w
        self.num_classes = num_classes
        self.hidden = hidden
        self.act_name = act_name
        self.narrow_hidden = hidden if narrow_hidden is None else narrow_hidden

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(in_ch * h * w, hidden)
        self.act = _make_activation(act_name)
        self.fc2 = nn.Linear(hidden, num_classes)

    @property
    def in_layer(self) -> nn.Module:
        return self.fc1

    @property
    def out_layer(self) -> nn.Module:
        return self.fc2

    def incoming_params(self) -> list[nn.Parameter]:
        return [self.fc1.weight, self.fc1.bias]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(self.flatten(x))))


class ExpandableCNN(nn.Module):
    """Two-conv strictly sample-additive CNN; conv2 -> act -> GAP -> fc is expanded."""

    def __init__(
        self,
        in_ch: int,
        h: int,
        w: int,
        num_classes: int,
        c1: int,
        hidden: int,
        act_name: str,
        narrow_hidden: int | None = None,
    ) -> None:
        super().__init__()
        self.in_ch = in_ch
        self.h = h
        self.w = w
        self.num_classes = num_classes
        self.c1 = c1
        self.hidden = hidden
        self.act_name = act_name
        self.narrow_hidden = hidden if narrow_hidden is None else narrow_hidden

        self.conv1 = nn.Conv2d(in_ch, c1, kernel_size=3, stride=2, padding=1)
        self.act1 = _make_activation(act_name)
        self.conv2 = nn.Conv2d(c1, hidden, kernel_size=3, stride=2, padding=1)
        self.act2 = _make_activation(act_name)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(hidden, num_classes)

    @property
    def in_layer(self) -> nn.Module:
        return self.conv2

    @property
    def out_layer(self) -> nn.Module:
        return self.fc

    def incoming_params(self) -> list[nn.Parameter]:
        return [self.conv2.weight, self.conv2.bias]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.conv1(x))
        h = self.act2(self.conv2(h))
        h = self.flatten(self.pool(h))
        return self.fc(h)


def build_narrow_model(
    arch: str,
    in_ch: int,
    h: int,
    w: int,
    num_classes: int,
    smoke: bool = False,
) -> ExpandableMLP | ExpandableCNN:
    if arch == "MLP_tanh":
        return ExpandableMLP(in_ch, h, w, num_classes, hidden=7 if smoke else 64, act_name="tanh")
    if arch == "MLP_relu":
        return ExpandableMLP(in_ch, h, w, num_classes, hidden=7 if smoke else 64, act_name="relu")
    if arch == "CNN_tanh":
        return ExpandableCNN(
            in_ch, h, w, num_classes, c1=5 if smoke else 32, hidden=7 if smoke else 32, act_name="tanh"
        )
    if arch == "CNN_relu":
        return ExpandableCNN(
            in_ch, h, w, num_classes, c1=5 if smoke else 32, hidden=7 if smoke else 32, act_name="relu"
        )
    raise ValueError(f"Unknown arch: {arch}")


def expand_k2_cc(
    narrow_model: ExpandableMLP | ExpandableCNN,
    a: float,
    full_zero_pad: bool = False,
) -> ExpandableMLP | ExpandableCNN:
    """Expand a narrow model's hidden layer into k=2 copies preserving f(x) identically.

    - Standard CC (full_zero_pad=False): copy 1 is (a*v, w), copy 2 is ((1-a)*v, w).
    - Full 0-padding (full_zero_pad=True): copy 1 is (v, w), copy 2 is (0, 0).
    """
    m = narrow_model.hidden
    device = next(narrow_model.parameters()).device

    if isinstance(narrow_model, ExpandableMLP):
        exp_model: ExpandableMLP | ExpandableCNN = ExpandableMLP(
            narrow_model.in_ch,
            narrow_model.h,
            narrow_model.w,
            narrow_model.num_classes,
            hidden=2 * m,
            act_name=narrow_model.act_name,
            narrow_hidden=m,
        ).to(device)
    elif isinstance(narrow_model, ExpandableCNN):
        exp_model = ExpandableCNN(
            narrow_model.in_ch,
            narrow_model.h,
            narrow_model.w,
            narrow_model.num_classes,
            c1=narrow_model.c1,
            hidden=2 * m,
            act_name=narrow_model.act_name,
            narrow_hidden=m,
        ).to(device)
        with torch.no_grad():
            exp_model.conv1.weight.copy_(narrow_model.conv1.weight)
            exp_model.conv1.bias.copy_(narrow_model.conv1.bias)
    else:
        raise TypeError(f"Unsupported model type: {type(narrow_model)}")

    with torch.no_grad():
        w_in = narrow_model.in_layer.weight.detach()
        b_in = narrow_model.in_layer.bias.detach()
        v_out = narrow_model.out_layer.weight.detach()
        b_out = narrow_model.out_layer.bias.detach()

        if full_zero_pad:
            w2 = torch.zeros_like(w_in)
            b2 = torch.zeros_like(b_in)
            v1 = v_out.clone()
            v2 = torch.zeros_like(v_out)
        else:
            w2 = w_in.clone()
            b2 = b_in.clone()
            v1 = float(a) * v_out
            v2 = float(1.0 - a) * v_out

        exp_model.in_layer.weight.copy_(torch.cat([w_in, w2], dim=0))
        exp_model.in_layer.bias.copy_(torch.cat([b_in, b2], dim=0))
        exp_model.out_layer.weight.copy_(torch.cat([v1, v2], dim=1))
        exp_model.out_layer.bias.copy_(b_out)

    return exp_model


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


# ==============================================================================
# Static t=0 Diagnostics & Dynamic Copy Observables
# ==============================================================================
def _flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def compute_grad_w_sqnorm(
    model: ExpandableMLP | ExpandableCNN,
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:
    model.eval()
    in_params = model.incoming_params()
    loss = F.cross_entropy(model(x), y)
    grads = torch.autograd.grad(loss, in_params, create_graph=False)
    return float(sum((g.detach() ** 2).sum().item() for g in grads))


def compute_lambda_max_gn(
    model: ExpandableMLP | ExpandableCNN,
    x: torch.Tensor,
    n_iters: int = GN_POWER_ITERS,
    seed: int = 139,
) -> float:
    """Top eigenvalue of incoming-weight Gauss-Newton Hessian H_W^GN via matrix-free power iteration."""
    model.eval()
    in_params = model.incoming_params()
    n = float(x.size(0))
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v = [torch.randn(p.shape, generator=gen, dtype=p.dtype).to(p.device) for p in in_params]
    v_norm = math.sqrt(sum(float((t ** 2).sum().item()) for t in v))
    if v_norm < 1e-12:
        return 0.0
    v = [t / v_norm for t in v]

    lam = 0.0
    for _ in range(n_iters):
        z = model(x)
        p = F.softmax(z.detach(), dim=1)
        u_dummy = torch.zeros_like(z, requires_grad=True)
        g_dummy = torch.autograd.grad((z * u_dummy).sum(), in_params, create_graph=True, retain_graph=True)
        dot = sum((g * vi).sum() for g, vi in zip(g_dummy, v))
        jv = torch.autograd.grad(dot, u_dummy, retain_graph=True)[0]
        hz_jv = (p * jv - p * (p * jv).sum(dim=1, keepdim=True)) / n
        gn_v = torch.autograd.grad(z, in_params, grad_outputs=hz_jv.detach(), retain_graph=False)
        gn_v_det = [t.detach() for t in gn_v]
        lam = sum(float((vi * gi).sum().item()) for vi, gi in zip(v, gn_v_det))
        gn_norm = math.sqrt(sum(float((gi ** 2).sum().item()) for gi in gn_v_det))
        if gn_norm < 1e-15:
            return 0.0
        v = [gi / gn_norm for gi in gn_v_det]
    return max(0.0, float(lam))


def make_rademacher_probes(
    shape: torch.Size,
    n_probes: int,
    device: torch.device,
    seed: int,
) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    probes: list[torch.Tensor] = []
    for _ in range(n_probes):
        r = torch.randint(0, 2, shape, generator=gen, dtype=torch.int8).to(torch.float32) * 2.0 - 1.0
        probes.append(r.to(device))
    return probes


def compute_cross_hessian_frob_sq(
    model: ExpandableMLP | ExpandableCNN,
    x: torch.Tensor,
    y: torch.Tensor,
    probes: list[torch.Tensor],
) -> float:
    """Hutchinson estimator of ||M_W||_F^2 = ||d^2 L / (dW dx)||_F^2 using shared Rademacher probes.

    Because M_W = u kron M_w on the CC fiber, sharing probes between the narrow and expanded
    models gives zero Monte Carlo variance in the ratio ||M_W||_F^2 / ||M_w||_F^2 = tau(a).
    """
    model.eval()
    in_params = model.incoming_params()
    x_req = x.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(x_req), y)
    g_x = torch.autograd.grad(loss, x_req, create_graph=True)[0]

    total = 0.0
    n_probes = len(probes)
    for idx, r in enumerate(probes):
        m_r = torch.autograd.grad(
            (g_x * r).sum(),
            in_params,
            retain_graph=(idx < n_probes - 1),
            allow_unused=True,
        )
        total += sum(float((t.detach() ** 2).sum().item()) for t in m_r if t is not None)
    return total / float(n_probes)


@torch.no_grad()
def compute_copy_diagnostics(model: ExpandableMLP | ExpandableCNN) -> dict[str, float]:
    """Compute copy_w_split_norm, empirical_tau, dormant_unit_norm, and v2_norm for a k=2 model."""
    m = model.narrow_hidden
    w = model.in_layer.weight.detach()
    b = model.in_layer.bias.detach()
    v = model.out_layer.weight.detach()

    w1, w2 = w[:m], w[m:]
    b1, b2 = b[:m], b[m:]
    v1, v2 = v[:, :m], v[:, m:]

    w_split_sq = float(((w1 - w2) ** 2).sum().item() + ((b1 - b2) ** 2).sum().item())
    copy_w_split_norm = math.sqrt(max(w_split_sq, 0.0))

    v1_sq = float((v1 ** 2).sum().item())
    v2_sq = float((v2 ** 2).sum().item())
    v_sum_sq = float(((v1 + v2) ** 2).sum().item())
    empirical_tau = (v1_sq + v2_sq) / max(v_sum_sq, 1e-12)

    w2_norm = math.sqrt(max(float((w2 ** 2).sum().item() + (b2 ** 2).sum().item()), 0.0))
    v2_norm = math.sqrt(max(v2_sq, 0.0))
    dormant_unit_norm = v2_norm + w2_norm

    return {
        "copy_w_split_norm": copy_w_split_norm,
        "empirical_tau": empirical_tau,
        "dormant_unit_norm": dormant_unit_norm,
        "v2_norm": v2_norm,
    }


@torch.no_grad()
def eval_split(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 512
) -> tuple[float, float, float]:
    model.eval()
    total_ce, total_ok, n = 0.0, 0, x.size(0)
    margins: list[torch.Tensor] = []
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


def _make_epoch_batch_indices(n_train: int, batch_size: int, seed: int, epoch: int) -> list[torch.Tensor]:
    """Deterministic epoch permutation shared across all 8 conditions for exact A/B comparability."""
    gen = torch.Generator(device="cpu").manual_seed(139000 + seed * 1009 + epoch * 37)
    perm = torch.randperm(n_train, generator=gen)
    return [perm[i : i + batch_size] for i in range(0, n_train, batch_size)]


# ==============================================================================
# Mandatory Coprime-Prime Built-In Self-Test (runs unconditionally before full)
# ==============================================================================
def run_smoke(device: torch.device) -> None:
    t0 = time.time()
    set_seed(139)
    # Coprime prime dimensions: C=3, H=7, W=11, N_tr=13, N_te=7, batch=5, num_classes=5
    c_in, h, w, n_tr, n_te, batch_sz, n_cls = 3, 7, 11, 13, 7, 5, 5
    x_tr = 2.0 * torch.rand(n_tr, c_in, h, w, device=device) - 1.0
    y_tr = torch.arange(n_tr, device=device) % n_cls
    x_te = 2.0 * torch.rand(n_te, c_in, h, w, device=device) - 1.0
    y_te = torch.arange(n_te, device=device) % n_cls
    probes = make_rademacher_probes(x_tr.shape, n_probes=4, device=device, seed=1391)

    with tempfile.TemporaryDirectory() as tmpdir:
        for arch in ARCHS:
            set_seed(139)
            narrow = build_narrow_model(arch, c_in, h, w, n_cls, smoke=True).to(device)
            opt_w = torch.optim.SGD(narrow.parameters(), lr=0.05, momentum=0.0, weight_decay=0.0)
            for _ in range(2):
                opt_w.zero_grad(set_to_none=True)
                loss = F.cross_entropy(narrow(x_tr[:batch_sz]), y_tr[:batch_sz])
                loss.backward()
                opt_w.step()

            with torch.no_grad():
                narrow_logits = narrow(x_tr)
            n_grad_sq = compute_grad_w_sqnorm(narrow, x_tr, y_tr)
            n_gn = compute_lambda_max_gn(narrow, x_tr, n_iters=25, seed=139)
            n_ch = compute_cross_hessian_frob_sq(narrow, x_tr, y_tr, probes)
            assert n_grad_sq > 1e-10, f"Smoke narrow grad_w_sqnorm collapsed on {arch}: {n_grad_sq}"
            assert n_gn > 1e-10, f"Smoke narrow lambda_max_GN collapsed on {arch}: {n_gn}"
            assert n_ch > 1e-10, f"Smoke narrow cross_hessian collapsed on {arch}: {n_ch}"

            for cond in CONDITIONS:
                a_val, is_zpad = CONDITION_SPEC[cond]
                tau_t = tau_theory(a_val)
                exp_m = expand_k2_cc(narrow, a=a_val, full_zero_pad=is_zpad)

                with torch.no_grad():
                    logit_diff = float((exp_m(x_tr) - narrow_logits).abs().max().item())
                assert logit_diff < 1e-5, f"Smoke function equality failed on {arch} {cond}: {logit_diff}"

                e_grad_sq = compute_grad_w_sqnorm(exp_m, x_tr, y_tr)
                e_gn = compute_lambda_max_gn(exp_m, x_tr, n_iters=25, seed=139)
                e_ch = compute_cross_hessian_frob_sq(exp_m, x_tr, y_tr, probes)

                grad_rel_err = abs((e_grad_sq / n_grad_sq) - tau_t) / tau_t
                gn_rel_err = abs((e_gn / n_gn) - tau_t) / tau_t
                ch_rel_err = abs((e_ch / n_ch) - tau_t) / tau_t
                assert grad_rel_err < 1e-3, f"Smoke grad_w tau scaling failed on {arch} {cond}: ratio={e_grad_sq / n_grad_sq:.4f} vs {tau_t}"
                assert gn_rel_err < 2e-2, f"Smoke GN tau scaling failed on {arch} {cond}: ratio={e_gn / n_gn:.4f} vs {tau_t}"
                assert ch_rel_err < 2e-3, f"Smoke Cross-Hessian tau scaling failed on {arch} {cond}: ratio={e_ch / n_ch:.4f} vs {tau_t}"

                # Dynamic plain-SGD check on key controls
                if cond in ("a0.5", "full_zero_pad", "a10.0"):
                    opt_e = torch.optim.SGD(exp_m.parameters(), lr=0.05, momentum=0.0, weight_decay=0.0)
                    for _ in range(2):
                        opt_e.zero_grad(set_to_none=True)
                        F.cross_entropy(exp_m(x_tr[:batch_sz]), y_tr[:batch_sz]).backward()
                        opt_e.step()
                    diag = compute_copy_diagnostics(exp_m)
                    if cond == "a0.5":
                        assert diag["copy_w_split_norm"] < 1e-6, f"Smoke K-confinement failed on {arch}: {diag}"
                    if cond == "full_zero_pad":
                        assert diag["dormant_unit_norm"] < 1e-6, f"Smoke full_zero_pad dormancy failed on {arch}: {diag}"

            ce, acc, p10 = eval_split(narrow, x_te, y_te)
            assert math.isfinite(ce) and 0.0 <= acc <= 1.0 and math.isfinite(p10)

        # Verify StructuredNPZStore write/read in temp dir
        st = StructuredNPZStore(
            out_dir=tmpdir,
            prefix="smoke_exp139",
            axes={"arch": ARCHS, "condition": CONDITIONS, "epoch": [0, 1]},
            arrays_spec={"curves": (["arch", "condition", "epoch"], ["train_ce", "test_ce"], "float32")},
        )
        st.arrays["curves"][0, 0, 0, :] = [1.5, 1.6]
        st.save()
        assert (Path(tmpdir) / "smoke_exp139_data.npz").is_file()

    print(
        f"[SMOKE PASS] All {len(ARCHS)} architectures x {len(CONDITIONS)} conditions: "
        f"exact f(x) equality <1e-5, tau(a) GN/grad/Cross-Hessian scaling, "
        f"a=0.5 K-confinement <1e-6, full_zero_pad dormancy <1e-6 verified in {time.time() - t0:.2f}s"
    )


# ==============================================================================
# Full Execution (with automatic resume_last reload)
# ==============================================================================
def run_full(
    device: torch.device,
    warmup_epochs: int = WARMUP_EPOCHS,
    max_epochs: int = ROLLOUT_EPOCHS,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / f"metrics_{EXP_ID}.jsonl"
    curves_path = RESULTS_DIR / f"learning_curves_{EXP_ID}.jsonl"

    static_metrics = [
        "a",
        "tau_theory",
        "full_zero_pad",
        "max_logit_diff",
        "grad_w_sqnorm",
        "grad_w_sqnorm_ratio",
        "lambda_max_GN_W",
        "lambda_max_GN_ratio",
        "cross_hessian_frob_W",
        "cross_hessian_frob_ratio",
        "narrow_grad_w_sqnorm",
        "narrow_lambda_max_GN_w",
        "narrow_cross_hessian_frob_w",
        "eos_ratio_t0",
        "loss_spike_step1",
        "loss_spike_step1_ratio",
    ]
    curve_metrics = [
        "train_ce",
        "train_acc",
        "test_ce",
        "test_acc",
        "margin_p10",
        "copy_w_split_norm",
        "empirical_tau",
        "dormant_unit_norm",
        "v2_norm",
        "rel_step_norm",
        "weight_norm",
        "grad_norm",
        "diverged",
    ]

    store = StructuredNPZStore(
        out_dir=RESULTS_DIR,
        prefix=EXP_ID,
        axes={
            "dataset": DATASETS,
            "arch": ARCHS,
            "seed": SEEDS,
            "condition": CONDITIONS,
            "epoch": list(range(max_epochs + 1)),
        },
        arrays_spec={
            "static_t0": (["dataset", "arch", "seed", "condition"], static_metrics, "float32"),
            "curves": (["dataset", "arch", "seed", "condition", "epoch"], curve_metrics, "float32"),
        },
        extra_meta={
            "exp_id": EXP_ID,
            "warmup_epochs": warmup_epochs,
            "warmup_lr": WARMUP_LR,
            "rollout_epochs": max_epochs,
            "rollout_lr": ROLLOUT_LR,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "probe_batch_size": PROBE_BATCH_SIZE,
            "a_grid": A_GRID,
            "condition_spec": {k: {"a": v[0], "full_zero_pad": v[1], "tau_theory": tau_theory(v[0])} for k, v in CONDITION_SPEC.items()},
        },
    )

    result_runs: list[dict[str, Any]] = []
    max_logit_diff_all = 0.0
    max_k_split_a05 = 0.0
    max_dormant_full_zpad = 0.0
    max_gn_tau_rel_err = 0.0
    max_grad_tau_rel_err = 0.0
    max_ch_tau_rel_err = 0.0

    for ds_name in DATASETS:
        x_tr, y_tr, x_te, y_te, num_classes = load_dataset_tensors(ds_name, device)
        in_ch, h, w = x_tr.shape[1], x_tr.shape[2], x_tr.shape[3]
        n_train = x_tr.size(0)
        ds_idx = store.axis_index["dataset"][ds_name]

        for arch in ARCHS:
            arch_idx = store.axis_index["arch"][arch]

            for seed in SEEDS:
                seed_idx = store.axis_index["seed"][seed]
                base_key = f"{ds_name}_{arch}_s{seed}"
                warm_ckpt_path = RESULTS_DIR / f"narrow_warm_{base_key}.pt"

                # 1. Warm-start narrow base model (plain SGD, lr=0.05, momentum=0.0, wd=0.0)
                set_seed(seed)
                narrow = build_narrow_model(arch, in_ch, h, w, num_classes, smoke=False).to(device)
                if warm_ckpt_path.is_file():
                    narrow.load_state_dict(torch.load(warm_ckpt_path, map_location=device))
                else:
                    opt_warm = torch.optim.SGD(narrow.parameters(), lr=WARMUP_LR, momentum=0.0, weight_decay=0.0)
                    warm_loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=TRAIN_BATCH_SIZE, shuffle=True)
                    narrow.train()
                    for _ in range(warmup_epochs):
                        for xb, yb in warm_loader:
                            opt_warm.zero_grad(set_to_none=True)
                            F.cross_entropy(narrow(xb), yb).backward()
                            opt_warm.step()
                    tmp_w = warm_ckpt_path.with_suffix(".tmp")
                    torch.save(narrow.state_dict(), tmp_w)
                    os.replace(tmp_w, warm_ckpt_path)

                narrow_tr_ce, narrow_tr_acc, _ = eval_split(narrow, x_tr, y_tr)
                narrow_te_ce, narrow_te_acc, _ = eval_split(narrow, x_te, y_te)
                print(
                    f"[WARMUP] {base_key} ({warmup_epochs} ep): "
                    f"train_ce={narrow_tr_ce:.3f} train_acc={narrow_tr_acc:.3f} "
                    f"test_ce={narrow_te_ce:.3f} test_acc={narrow_te_acc:.3f}"
                )

                # Fixed probe batch and shared Rademacher probes for exact t=0 static ratios
                gen_p = torch.Generator(device="cpu").manual_seed(13950 + seed * 73)
                p_idx = torch.randperm(n_train, generator=gen_p)[:PROBE_BATCH_SIZE]
                x_probe, y_probe = x_tr[p_idx], y_tr[p_idx]
                rad_probes = make_rademacher_probes(x_probe.shape, CROSS_HESSIAN_PROBES, device, seed=13970 + seed)

                with torch.no_grad():
                    narrow_probe_logits = narrow(x_probe)
                narrow_grad_w_sq = compute_grad_w_sqnorm(narrow, x_probe, y_probe)
                narrow_gn_w = compute_lambda_max_gn(narrow, x_probe, n_iters=GN_POWER_ITERS, seed=139 + seed)
                narrow_ch_w = compute_cross_hessian_frob_sq(narrow, x_probe, y_probe, rad_probes)

                # Precompute epoch mini-batch index lists so all 8 conditions see identical batches
                epoch_batches = {
                    ep: _make_epoch_batch_indices(n_train, TRAIN_BATCH_SIZE, seed, ep)
                    for ep in range(1, max_epochs + 1)
                }

                # 2. Expand and run all 8 conditions
                for cond in CONDITIONS:
                    cond_idx = store.axis_index["condition"][cond]
                    a_val, is_zpad = CONDITION_SPEC[cond]
                    tau_t = tau_theory(a_val)
                    run_key = f"{ds_name}|{arch}|s{seed}|{cond}"
                    safe_key = run_key.replace("|", "_")
                    resume_path = RESULTS_DIR / f"resume_last_{safe_key}.pt"

                    model = expand_k2_cc(narrow, a=a_val, full_zero_pad=is_zpad)
                    opt = torch.optim.SGD(model.parameters(), lr=ROLLOUT_LR, momentum=0.0, weight_decay=0.0)

                    # Exact t=0 static measurements (always computed on fresh expansion before resume load)
                    with torch.no_grad():
                        logit_diff = float((model(x_probe) - narrow_probe_logits).abs().max().item())
                    grad_w_sq = compute_grad_w_sqnorm(model, x_probe, y_probe)
                    gn_w = compute_lambda_max_gn(model, x_probe, n_iters=GN_POWER_ITERS, seed=139 + seed)
                    ch_w = compute_cross_hessian_frob_sq(model, x_probe, y_probe, rad_probes)

                    grad_ratio = grad_w_sq / max(narrow_grad_w_sq, 1e-15)
                    gn_ratio = gn_w / max(narrow_gn_w, 1e-15)
                    ch_ratio = ch_w / max(narrow_ch_w, 1e-15)
                    eos_ratio_t0 = (ROLLOUT_LR * gn_w) / 2.0

                    max_logit_diff_all = max(max_logit_diff_all, logit_diff)
                    max_grad_tau_rel_err = max(max_grad_tau_rel_err, abs(grad_ratio - tau_t) / tau_t)
                    max_gn_tau_rel_err = max(max_gn_tau_rel_err, abs(gn_ratio - tau_t) / tau_t)
                    max_ch_tau_rel_err = max(max_ch_tau_rel_err, abs(ch_ratio - tau_t) / tau_t)

                    start_ep = 0
                    loss_spike_step1 = float("nan")
                    loss_spike_step1_ratio = float("nan")
                    if resume_path.is_file():
                        ckpt = torch.load(resume_path, map_location=device)
                        model.load_state_dict(ckpt["model"])
                        opt.load_state_dict(ckpt["optimizer"])
                        start_ep = int(ckpt["epoch"]) + 1
                        loss_spike_step1 = float(ckpt.get("loss_spike_step1", float("nan")))
                        loss_spike_step1_ratio = float(ckpt.get("loss_spike_step1_ratio", float("nan")))
                        if store.is_done(run_key) and start_ep > max_epochs:
                            print(f"[SKIP] {run_key} already complete through epoch {max_epochs}")
                            continue
                        print(f"[RESUME] {run_key} from epoch {start_ep} (target {max_epochs})")

                    run_curves: list[dict[str, Any]] = []
                    last_good_state: dict[str, Any] | None = None
                    is_diverged = False

                    for ep in range(start_ep, max_epochs + 1):
                        step_norm_val, grad_norm_val = 0.0, 0.0
                        if ep > 0 and not is_diverged:
                            model.train()
                            w_before = _flat_params(model)
                            g_norms: list[float] = []
                            for b_i, idx_b in enumerate(epoch_batches[ep]):
                                xb, yb = x_tr[idx_b], y_tr[idx_b]
                                opt.zero_grad(set_to_none=True)
                                loss = F.cross_entropy(model(xb), yb)
                                loss_before_step = float(loss.item())
                                if not math.isfinite(loss_before_step) or loss_before_step > 1e3:
                                    is_diverged = True
                                    break
                                loss.backward()
                                g_sq = sum(
                                    float((p.grad.detach() ** 2).sum().item())
                                    for p in model.parameters()
                                    if p.grad is not None
                                )
                                g_norms.append(math.sqrt(max(g_sq, 0.0)))
                                opt.step()

                                # Measure exact step-1 loss spike on the very first mini-batch
                                if ep == 1 and b_i == 0:
                                    with torch.no_grad():
                                        loss_after_step1 = float(F.cross_entropy(model(xb), yb).item())
                                    loss_spike_step1 = loss_after_step1 - loss_before_step
                                    loss_spike_step1_ratio = loss_after_step1 / max(loss_before_step, 1e-12)

                            w_after = _flat_params(model)
                            step_norm_val = float((w_after - w_before).norm().item())
                            grad_norm_val = float(np.mean(g_norms)) if g_norms else 0.0

                        w_norm = float(_flat_params(model).norm().item())
                        rel_step = step_norm_val / max(w_norm, 1e-12)
                        diag = compute_copy_diagnostics(model)
                        tr_ce, tr_acc, tr_p10 = eval_split(model, x_tr, y_tr)
                        te_ce, te_acc, _ = eval_split(model, x_te, y_te)
                        diverged_now = (
                            is_diverged
                            or (not math.isfinite(tr_ce))
                            or (not math.isfinite(te_ce))
                            or (tr_ce > 1e3)
                        )
                        is_diverged = diverged_now

                        if cond == "a0.5" and not diverged_now:
                            max_k_split_a05 = max(max_k_split_a05, diag["copy_w_split_norm"])
                        if cond == "full_zero_pad" and not diverged_now:
                            max_dormant_full_zpad = max(max_dormant_full_zpad, diag["dormant_unit_norm"])

                        if not diverged_now:
                            last_good_state = {
                                "epoch": ep,
                                "model": copy.deepcopy(model.state_dict()),
                                "optimizer": copy.deepcopy(opt.state_dict()),
                                "loss_spike_step1": loss_spike_step1,
                                "loss_spike_step1_ratio": loss_spike_step1_ratio,
                            }

                        c_rec = {
                            "exp_id": EXP_ID,
                            "run_key": run_key,
                            "dataset": ds_name,
                            "arch": arch,
                            "seed": seed,
                            "condition": cond,
                            "a": a_val,
                            "tau_theory": tau_t,
                            "full_zero_pad": is_zpad,
                            "lr": ROLLOUT_LR,
                            "wd": 0.0,
                            "epoch": ep,
                            "train_ce": tr_ce,
                            "train_acc": tr_acc,
                            "test_ce": te_ce,
                            "test_acc": te_acc,
                            "margin_p10": tr_p10,
                            "copy_w_split_norm": diag["copy_w_split_norm"],
                            "empirical_tau": diag["empirical_tau"],
                            "dormant_unit_norm": diag["dormant_unit_norm"],
                            "v2_norm": diag["v2_norm"],
                            "rel_step_norm": rel_step,
                            "weight_norm": w_norm,
                            "grad_norm": grad_norm_val,
                            "diverged": diverged_now,
                        }
                        run_curves.append(c_rec)
                        with curves_path.open("a", encoding="utf-8") as cf:
                            cf.write(json.dumps(_sanitize_json(c_rec), allow_nan=False) + "\n")

                        store.arrays["curves"][ds_idx, arch_idx, seed_idx, cond_idx, ep, :] = [
                            tr_ce,
                            tr_acc,
                            te_ce,
                            te_acc,
                            tr_p10,
                            diag["copy_w_split_norm"],
                            diag["empirical_tau"],
                            diag["dormant_unit_norm"],
                            diag["v2_norm"],
                            rel_step,
                            w_norm,
                            grad_norm_val,
                            1.0 if diverged_now else 0.0,
                        ]

                    # Save static_t0 + step-1 spike record
                    static_rec = {
                        "exp_id": EXP_ID,
                        "run_key": run_key,
                        "dataset": ds_name,
                        "arch": arch,
                        "seed": seed,
                        "condition": cond,
                        "a": a_val,
                        "tau_theory": tau_t,
                        "full_zero_pad": is_zpad,
                        "lr": ROLLOUT_LR,
                        "wd": 0.0,
                        "max_logit_diff": logit_diff,
                        "grad_w_sqnorm": grad_w_sq,
                        "grad_w_sqnorm_ratio": grad_ratio,
                        "lambda_max_GN_W": gn_w,
                        "lambda_max_GN_ratio": gn_ratio,
                        "cross_hessian_frob_W": ch_w,
                        "cross_hessian_frob_ratio": ch_ratio,
                        "narrow_grad_w_sqnorm": narrow_grad_w_sq,
                        "narrow_lambda_max_GN_w": narrow_gn_w,
                        "narrow_cross_hessian_frob_w": narrow_ch_w,
                        "eos_ratio_t0": eos_ratio_t0,
                        "loss_spike_step1": loss_spike_step1,
                        "loss_spike_step1_ratio": loss_spike_step1_ratio,
                        "final_diverged": bool(run_curves[-1]["diverged"]) if run_curves else False,
                        "final_train_ce": run_curves[-1]["train_ce"] if run_curves else float("nan"),
                        "final_test_ce": run_curves[-1]["test_ce"] if run_curves else float("nan"),
                        "final_train_acc": run_curves[-1]["train_acc"] if run_curves else float("nan"),
                        "final_test_acc": run_curves[-1]["test_acc"] if run_curves else float("nan"),
                        "final_copy_w_split_norm": run_curves[-1]["copy_w_split_norm"] if run_curves else float("nan"),
                        "final_empirical_tau": run_curves[-1]["empirical_tau"] if run_curves else float("nan"),
                        "final_dormant_unit_norm": run_curves[-1]["dormant_unit_norm"] if run_curves else float("nan"),
                    }
                    with metrics_path.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(_sanitize_json(static_rec), allow_nan=False) + "\n")

                    store.arrays["static_t0"][ds_idx, arch_idx, seed_idx, cond_idx, :] = [
                        a_val,
                        tau_t,
                        1.0 if is_zpad else 0.0,
                        logit_diff,
                        grad_w_sq,
                        grad_ratio,
                        gn_w,
                        gn_ratio,
                        ch_w,
                        ch_ratio,
                        narrow_grad_w_sq,
                        narrow_gn_w,
                        narrow_ch_w,
                        eos_ratio_t0,
                        loss_spike_step1,
                        loss_spike_step1_ratio,
                    ]
                    store.mark_done(run_key)

                    if last_good_state is not None:
                        tmp_res = resume_path.with_suffix(".tmp")
                        torch.save(last_good_state, tmp_res)
                        os.replace(tmp_res, resume_path)
                    store.save()

                    if run_curves:
                        result_runs.append(
                            {
                                "run_key": run_key,
                                "dataset": ds_name,
                                "arch": arch,
                                "seed": seed,
                                "condition": cond,
                                "a": a_val,
                                "tau_theory": tau_t,
                                "full_zero_pad": is_zpad,
                                "lr": ROLLOUT_LR,
                                "max_logit_diff": logit_diff,
                                "lambda_max_GN_ratio": gn_ratio,
                                "cross_hessian_frob_ratio": ch_ratio,
                                "grad_w_sqnorm_ratio": grad_ratio,
                                "eos_ratio_t0": eos_ratio_t0,
                                "loss_spike_step1": loss_spike_step1,
                                "final_epoch": run_curves[-1]["epoch"],
                                "final_diverged": run_curves[-1]["diverged"],
                                "final_train_ce": run_curves[-1]["train_ce"],
                                "final_test_ce": run_curves[-1]["test_ce"],
                                "final_train_acc": run_curves[-1]["train_acc"],
                                "final_test_acc": run_curves[-1]["test_acc"],
                                "final_copy_w_split_norm": run_curves[-1]["copy_w_split_norm"],
                                "final_empirical_tau": run_curves[-1]["empirical_tau"],
                                "final_dormant_unit_norm": run_curves[-1]["dormant_unit_norm"],
                                "learning_curves": [
                                    {
                                        "epoch": r["epoch"],
                                        "train_ce": r["train_ce"],
                                        "test_ce": r["test_ce"],
                                        "train_acc": r["train_acc"],
                                        "test_acc": r["test_acc"],
                                        "copy_w_split_norm": r["copy_w_split_norm"],
                                        "empirical_tau": r["empirical_tau"],
                                        "dormant_unit_norm": r["dormant_unit_norm"],
                                        "diverged": r["diverged"],
                                    }
                                    for r in run_curves
                                ],
                            }
                        )
                        print(
                            f"[DONE] {run_key} tau={tau_t:.2f} GN_rat={gn_ratio:.2f} "
                            f"eos={eos_ratio_t0:.2f} spike1={loss_spike_step1:+.3f} "
                            f"train_acc={run_curves[-1]['train_acc']:.3f} test_acc={run_curves[-1]['test_acc']:.3f} "
                            f"split={run_curves[-1]['copy_w_split_norm']:.2e} div={run_curves[-1]['diverged']}"
                        )

    summary = {
        "exp_id": EXP_ID,
        "warmup_epochs": warmup_epochs,
        "rollout_epochs": max_epochs,
        "rollout_lr": ROLLOUT_LR,
        "n_runs": len(result_runs),
        "controls": {
            "max_logit_diff_all": max_logit_diff_all,
            "function_equality_pass": max_logit_diff_all < 1e-5,
            "max_k_split_a05": max_k_split_a05,
            "k_confinement_pass": max_k_split_a05 < 1e-6,
            "max_dormant_full_zpad": max_dormant_full_zpad,
            "full_zero_pad_dormancy_pass": max_dormant_full_zpad < 1e-6,
            "max_gn_tau_rel_err": max_gn_tau_rel_err,
            "max_grad_tau_rel_err": max_grad_tau_rel_err,
            "max_cross_hessian_tau_rel_err": max_ch_tau_rel_err,
        },
        "runs": result_runs,
    }
    (RESULTS_DIR / "result.json").write_text(
        json.dumps(_sanitize_json(summary), indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        f"[COMPLETE] {EXP_ID}: {len(result_runs)} runs, "
        f"max_logit_diff={max_logit_diff_all:.2e}, "
        f"max_k_split_a05={max_k_split_a05:.2e}, "
        f"max_dormant_zpad={max_dormant_full_zpad:.2e}, "
        f"max_gn_tau_rel_err={max_gn_tau_rel_err:.2e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-only",
        action="store_true",
        help="Run built-in coprime-prime self-test only and exit.",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=WARMUP_EPOCHS,
        help="Warm-start plain-SGD epochs for the narrow base model.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=ROLLOUT_EPOCHS,
        help="Target rollout epochs after k=2 CC expansion (auto-resumes from resume_last_*.pt if present).",
    )
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_smoke(device)
    if not args.smoke_only:
        run_full(device, warmup_epochs=args.warmup_epochs, max_epochs=args.epochs)


if __name__ == "__main__":
    main()
