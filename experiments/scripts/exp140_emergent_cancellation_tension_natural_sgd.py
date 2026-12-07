#!/usr/bin/env python3
"""exp140: Emergent Cancellation Tension Pinching in Naturally Trained Networks + Post-Hoc Snapshot Mode.

Tests Prediction 2 without any manual cancellation-cancellation (CC) initialization:
whether plain finite-step cross-entropy SGD (momentum=0.0, weight_decay=0.0) on
naturally initialized non-BN networks spontaneously produces aligned hidden-unit pairs
(cos(w_j, w_l) > threshold) whose outgoing vectors exhibit elevated or pinched
Cancellation Tension tau(v_j, v_l) = (||v_j||^2 + ||v_l||^2) / (||v_j + v_l||^2 + 1e-12),
tracked across a smooth sub-EoS to EoS learning-rate sweep and compared against exact
negative controls (unaligned pairs |cos| < 0.2 and column-shuffled outgoing weights).

Also supports --snapshot-roots post-hoc mode to measure empirical tau(v_j, v_l) directly
on saved exp136/exp138 fp16 state_dict snapshots without retraining.

Protocol compliance (2026-12-06):
- Unconditionally runs built-in coprime-prime <2s run_smoke(device) self-test before
  full execution (no FAST_SMOKE flag; smoke artifacts are discarded in a temp dir).
- Fixed 2*x - 1 input scaling (no global dataset mean/std statistics).
- Plain finite-step CE-SGD (momentum=0.0, weight_decay=0.0).
- Saves StructuredNPZStore (exp140_data.npz + exp140_meta.json), JSONL logs
  (metrics_exp140.jsonl, learning_curves_exp140.jsonl), result.json (with embedded
  per-epoch learning curves), fp16 milestone snapshots, and resume_last_*.pt.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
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
# Experiment Configuration (108 runs: 3 datasets x 3 archs x 4 LRs x 3 seeds)
# ==============================================================================
EXP_ID = "exp140"
ARCHS = ["MLP_tanh", "MLP_relu", "CNN_relu"]
DATASETS = ["CIFAR10", "FashionMNIST", "CIFAR10_random_ctrl"]
LRS = [0.005, 0.02, 0.06, 0.15]
SEEDS = [0, 1, 2]
EPOCHS = 60
TRAIN_BATCH_SIZE = 128
PROBE_EPOCHS = [0, 1, 2, 5, 10, 20, 40, 60]

COS_THRESHOLDS = [0.75, 0.85, 0.90]
PRIMARY_COS_THRESHOLD = 0.85
UNALIGNED_ABS_COS_MAX = 0.20
N_SHUFFLE_REPS = 5
TAU_EPS = 1e-12
HIGH_TENSION_THRESHOLD = 1.0
NEAR_K_THRESHOLD = 0.6

HESSIAN_SUBSET_SIZE = 512
HESSIAN_POWER_ITERS = 20

LAYER_SLOTS = ["all", "layer0", "layer1", "layer2"]
CONTROL_KINDS = ["aligned", "unaligned_ctrl", "shuffled_ctrl"]

CURVE_METRICS = [
    "train_ce",
    "train_acc",
    "test_ce",
    "test_acc",
    "margin_p10",
    "rel_step_norm",
    "weight_norm",
    "grad_norm",
]
HESSIAN_METRICS = ["hessian_lambda_max", "eos_ratio"]
CT_METRICS = [
    "n_pairs",
    "frac_pairs",
    "tau_median",
    "tau_p75",
    "tau_p90",
    "tau_p95",
    "frac_high_tension",
    "frac_near_K",
    "cos_max",
    "cos_p99",
]

RESULTS_DIR = SCRIPT_DIR / "results"
DATA_DIR = Path(os.environ.get("DATA_ROOT", str(SCRIPT_DIR / "data")))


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
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


# ==============================================================================
# Non-BN Architectures (Naturally Initialized — Zero Manual CC Init)
# ==============================================================================
class PlainMLP(nn.Module):
    def __init__(self, in_ch: int, h: int, w: int, num_classes: int, activation: str, hidden: int = 256) -> None:
        super().__init__()
        act_cls = nn.Tanh if activation == "tanh" else (lambda: nn.ReLU(inplace=False))
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch * h * w, hidden),
            act_cls(),
            nn.Linear(hidden, hidden),
            act_cls(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PlainCNN(nn.Module):
    def __init__(self, in_ch: int, h: int, w: int, num_classes: int, width: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(width * 2, width * 2, 3, stride=2, padding=1),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(width * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(arch: str, in_ch: int, h: int, w: int, num_classes: int, smoke: bool = False) -> nn.Module:
    if arch == "MLP_tanh":
        return PlainMLP(in_ch, h, w, num_classes, activation="tanh", hidden=13 if smoke else 256)
    if arch == "MLP_relu":
        return PlainMLP(in_ch, h, w, num_classes, activation="relu", hidden=13 if smoke else 256)
    if arch == "CNN_relu":
        return PlainCNN(in_ch, h, w, num_classes, width=13 if smoke else 48)
    raise ValueError(f"Unknown arch: {arch}")


# ==============================================================================
# Data Loading (Fixed 2*x - 1 Scaling, Zero Global Statistics)
# ==============================================================================
def load_dataset_tensors(
    ds_name: str, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    import torchvision
    import torchvision.transforms as T

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tf = T.Compose([T.ToTensor(), T.Lambda(lambda t: 2.0 * t - 1.0)])

    if ds_name in ("CIFAR10", "CIFAR10_random_ctrl"):
        cls, num_classes = torchvision.datasets.CIFAR10, 10
    elif ds_name == "FashionMNIST":
        cls, num_classes = torchvision.datasets.FashionMNIST, 10
    else:
        raise ValueError(f"Unknown dataset: {ds_name}")

    ds_tr = cls(root=str(DATA_DIR), train=True, download=True, transform=tf)
    ds_te = cls(root=str(DATA_DIR), train=False, download=True, transform=tf)
    x_tr = torch.stack([ds_tr[i][0] for i in range(len(ds_tr))]).to(device)
    y_tr = torch.tensor([ds_tr[i][1] for i in range(len(ds_tr))], dtype=torch.long, device=device)
    x_te = torch.stack([ds_te[i][0] for i in range(len(ds_te))]).to(device)
    y_te = torch.tensor([ds_te[i][1] for i in range(len(ds_te))], dtype=torch.long, device=device)

    if ds_name == "CIFAR10_random_ctrl":
        gen = torch.Generator(device="cpu").manual_seed(14099)
        y_tr = torch.randint(0, num_classes, (len(ds_tr),), generator=gen, dtype=torch.long).to(device)

    return x_tr, y_tr, x_te, y_te, num_classes


# ==============================================================================
# Exact Cancellation Tension Observable & Layer Pairing
# ==============================================================================
def cancellation_tension_pair(v_j: torch.Tensor, v_l: torch.Tensor, eps: float = TAU_EPS) -> torch.Tensor:
    """Exact general-dimension Cancellation Tension:
    tau(v_j, v_l) = (||v_j||^2 + ||v_l||^2) / (||v_j + v_l||^2 + eps).
    Works on 1D vectors (d,) or batched (N, d).
    """
    vj = v_j.to(torch.float64)
    vl = v_l.to(torch.float64)
    num = (vj * vj).sum(dim=-1) + (vl * vl).sum(dim=-1)
    den = ((vj + vl) ** 2).sum(dim=-1) + eps
    return num / den


def _extract_in_out_matrices(w_in: torch.Tensor, w_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert incoming weight (m, ...) and outgoing weight (d_out, m, ...) into
    row-aligned 2D float64 matrices W (m, d_in) and V (m, d_out_flat).
    """
    m = w_in.shape[0]
    assert w_out.shape[1] == m, f"Hidden dim mismatch: w_in={tuple(w_in.shape)}, w_out={tuple(w_out.shape)}"
    w_mat = w_in.detach().to(dtype=torch.float64, device="cpu").reshape(m, -1)
    # Outgoing slice for hidden unit j is w_out[:, j, ...] -> transpose(0, 1) puts m first
    v_mat = w_out.detach().to(dtype=torch.float64, device="cpu").transpose(0, 1).contiguous().reshape(m, -1)
    return w_mat, v_mat


def extract_hidden_layer_pairs(state_dict: dict[str, torch.Tensor]) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    """Extract all valid adjacent (incoming, outgoing) hidden-layer weight pairs from a state_dict.

    Supports:
    - Sequential MLP / CNN (exp140 PlainMLP/PlainCNN, exp136/exp138 PlainFNN/PlainCNN)
    - Transformer FFN blocks (encoder.layers.<k>.linear1.weight -> linear2.weight)
    - ResNet basic blocks (<prefix>.conv1.weight -> <prefix>.conv2.weight)
    """
    keys = [k for k, v in state_dict.items() if isinstance(v, torch.Tensor) and k.endswith(".weight") and v.ndim in (2, 4)]
    pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    used_pairs: set[tuple[str, str]] = set()

    # 1. Explicit Transformer FFN pairs (linear1 -> linear2)
    key_set = set(keys)
    for k in keys:
        if k.endswith(".linear1.weight"):
            k2 = k[:-len(".linear1.weight")] + ".linear2.weight"
            if k2 in key_set and state_dict[k].shape[0] == state_dict[k2].shape[1]:
                w_m, v_m = _extract_in_out_matrices(state_dict[k], state_dict[k2])
                pairs.append((f"{k}->{k2}", w_m, v_m))
                used_pairs.add((k, k2))

    # 2. Explicit ResNet block conv1 -> conv2 pairs
    for k in keys:
        if k.endswith(".conv1.weight"):
            k2 = k[:-len(".conv1.weight")] + ".conv2.weight"
            if k2 in key_set and state_dict[k].shape[0] == state_dict[k2].shape[1]:
                w_m, v_m = _extract_in_out_matrices(state_dict[k], state_dict[k2])
                pairs.append((f"{k}->{k2}", w_m, v_m))
                used_pairs.add((k, k2))

    if pairs:
        return pairs

    # 3. Sequential MLP / CNN layers (excluding norm/skip/attention projections)
    skip_tokens = ("norm", "bn", "gn", "short", "downsample", "in_proj", "out_proj", "pos")
    seq_keys = [k for k in keys if not any(tok in k.lower() for tok in skip_tokens)]
    for ka, kb in zip(seq_keys[:-1], seq_keys[1:]):
        wa, wb = state_dict[ka], state_dict[kb]
        if wa.shape[0] >= 2 and wa.shape[0] == wb.shape[1] and (ka, kb) not in used_pairs:
            w_m, v_m = _extract_in_out_matrices(wa, wb)
            pairs.append((f"{ka}->{kb}", w_m, v_m))
            used_pairs.add((ka, kb))

    return pairs


def _summarize_tau(tau_vals: torch.Tensor, n_total_pairs: int, cos_max: float, cos_p99: float) -> dict[str, float]:
    n_sel = int(tau_vals.numel())
    frac_sel = float(n_sel) / max(n_total_pairs, 1)
    if n_sel == 0:
        return {
            "n_pairs": 0.0,
            "frac_pairs": 0.0,
            "tau_median": float("nan"),
            "tau_p75": float("nan"),
            "tau_p90": float("nan"),
            "tau_p95": float("nan"),
            "frac_high_tension": float("nan"),
            "frac_near_K": float("nan"),
            "cos_max": cos_max,
            "cos_p99": cos_p99,
        }
    q = torch.quantile(tau_vals, torch.tensor([0.50, 0.75, 0.90, 0.95], dtype=torch.float64))
    return {
        "n_pairs": float(n_sel),
        "frac_pairs": frac_sel,
        "tau_median": float(q[0].item()),
        "tau_p75": float(q[1].item()),
        "tau_p90": float(q[2].item()),
        "tau_p95": float(q[3].item()),
        "frac_high_tension": float((tau_vals > HIGH_TENSION_THRESHOLD).to(torch.float64).mean().item()),
        "frac_near_K": float((tau_vals < NEAR_K_THRESHOLD).to(torch.float64).mean().item()),
        "cos_max": cos_max,
        "cos_p99": cos_p99,
    }


def compute_layer_ct_stats(
    w_mat: torch.Tensor,
    v_mat: torch.Tensor,
    thresholds: list[float],
    ctrl_seed: int,
) -> dict[str, Any]:
    """Compute pairwise incoming cosines and exact Cancellation Tension stats + negative controls."""
    m = w_mat.shape[0]
    triu_i, triu_j = torch.triu_indices(m, m, offset=1)
    n_total = int(triu_i.numel())

    w_norms = w_mat.norm(dim=1, keepdim=True)
    w_unit = w_mat / torch.clamp(w_norms, min=1e-12)
    cos_mat = w_unit @ w_unit.T
    cos_pairs = cos_mat[triu_i, triu_j].clamp(-1.0, 1.0)

    cos_max = float(cos_pairs.max().item()) if n_total > 0 else float("nan")
    cos_p99 = float(torch.quantile(cos_pairs, 0.99).item()) if n_total > 0 else float("nan")

    # Exact negative control 1: unaligned pairs (|cos(w_j, w_l)| < 0.20)
    unaligned_mask = cos_pairs.abs() < UNALIGNED_ABS_COS_MAX
    un_i, un_j = triu_i[unaligned_mask], triu_j[unaligned_mask]
    unaligned_tau = cancellation_tension_pair(v_mat[un_i], v_mat[un_j]) if un_i.numel() > 0 else torch.empty(0, dtype=torch.float64)
    unaligned_summary = _summarize_tau(unaligned_tau, n_total, cos_max, cos_p99)

    per_threshold: dict[float, dict[str, Any]] = {}
    gen = torch.Generator(device="cpu").manual_seed(ctrl_seed)

    for thr in thresholds:
        aligned_mask = cos_pairs > thr
        al_i, al_j = triu_i[aligned_mask], triu_j[aligned_mask]
        if al_i.numel() > 0:
            aligned_tau = cancellation_tension_pair(v_mat[al_i], v_mat[al_j])
            # Exact negative control 2: column-shuffled outgoing weights destroying (w, v) pairing
            shuf_taus = []
            for _ in range(N_SHUFFLE_REPS):
                perm = torch.randperm(m, generator=gen)
                shuf_taus.append(cancellation_tension_pair(v_mat[perm[al_i]], v_mat[perm[al_j]]))
            shuffled_tau = torch.cat(shuf_taus, dim=0)
        else:
            aligned_tau = torch.empty(0, dtype=torch.float64)
            shuffled_tau = torch.empty(0, dtype=torch.float64)

        per_threshold[thr] = {
            "aligned": _summarize_tau(aligned_tau, n_total, cos_max, cos_p99),
            "unaligned_ctrl": dict(unaligned_summary),
            "shuffled_ctrl": _summarize_tau(shuffled_tau, n_total * N_SHUFFLE_REPS, cos_max, cos_p99),
            "_raw_aligned_tau": aligned_tau,
            "_raw_unaligned_tau": unaligned_tau,
            "_raw_shuffled_tau": shuffled_tau,
            "_n_total": n_total,
            "_cos_pairs": cos_pairs,
        }

    return {"per_threshold": per_threshold, "n_total": n_total, "cos_pairs": cos_pairs}


def probe_model_ct(
    state_dict: dict[str, torch.Tensor],
    thresholds: list[float],
    ctrl_seed: int,
) -> dict[str, dict[float, dict[str, dict[str, float]]]]:
    """Compute per-layer and aggregated ('all') CT statistics for all hidden layers."""
    layer_pairs = extract_hidden_layer_pairs(state_dict)
    out: dict[str, dict[float, dict[str, dict[str, float]]]] = {}

    agg_aligned: dict[float, list[torch.Tensor]] = {t: [] for t in thresholds}
    agg_unaligned: list[torch.Tensor] = []
    agg_shuffled: dict[float, list[torch.Tensor]] = {t: [] for t in thresholds}
    agg_cos: list[torch.Tensor] = []
    agg_total = 0

    for idx, (_name, w_m, v_m) in enumerate(layer_pairs):
        slot = f"layer{idx}"
        res = compute_layer_ct_stats(w_m, v_m, thresholds, ctrl_seed=ctrl_seed + idx * 37)
        agg_total += res["n_total"]
        agg_cos.append(res["cos_pairs"])
        out[slot] = {}
        for thr in thresholds:
            td = res["per_threshold"][thr]
            out[slot][thr] = {
                "aligned": td["aligned"],
                "unaligned_ctrl": td["unaligned_ctrl"],
                "shuffled_ctrl": td["shuffled_ctrl"],
            }
            if td["_raw_aligned_tau"].numel() > 0:
                agg_aligned[thr].append(td["_raw_aligned_tau"])
            if td["_raw_shuffled_tau"].numel() > 0:
                agg_shuffled[thr].append(td["_raw_shuffled_tau"])
        # unaligned is threshold-independent; take from first threshold
        first_un = res["per_threshold"][thresholds[0]]["_raw_unaligned_tau"]
        if first_un.numel() > 0:
            agg_unaligned.append(first_un)

    all_cos = torch.cat(agg_cos, dim=0) if agg_cos else torch.empty(0, dtype=torch.float64)
    all_cos_max = float(all_cos.max().item()) if all_cos.numel() > 0 else float("nan")
    all_cos_p99 = float(torch.quantile(all_cos, 0.99).item()) if all_cos.numel() > 0 else float("nan")
    all_un_tau = torch.cat(agg_unaligned, dim=0) if agg_unaligned else torch.empty(0, dtype=torch.float64)
    all_un_summary = _summarize_tau(all_un_tau, agg_total, all_cos_max, all_cos_p99)

    out["all"] = {}
    for thr in thresholds:
        al_cat = torch.cat(agg_aligned[thr], dim=0) if agg_aligned[thr] else torch.empty(0, dtype=torch.float64)
        sh_cat = torch.cat(agg_shuffled[thr], dim=0) if agg_shuffled[thr] else torch.empty(0, dtype=torch.float64)
        out["all"][thr] = {
            "aligned": _summarize_tau(al_cat, agg_total, all_cos_max, all_cos_p99),
            "unaligned_ctrl": dict(all_un_summary),
            "shuffled_ctrl": _summarize_tau(sh_cat, agg_total * N_SHUFFLE_REPS, all_cos_max, all_cos_p99),
        }

    return out


# ==============================================================================
# Hessian Top Eigenvalue (Power Iteration) & Evaluation Helpers
# ==============================================================================
def _flat_params(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def estimate_hessian_lambda_max(
    model: nn.Module,
    x_sub: torch.Tensor,
    y_sub: torch.Tensor,
    n_iters: int = HESSIAN_POWER_ITERS,
    seed: int = 140,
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
                return max(0.0, rayleigh) if math.isfinite(rayleigh) else float("nan")
            v_flat = hv_flat / hv_norm
            lam = rayleigh
    model.zero_grad(set_to_none=True)
    return lam


@torch.no_grad()
def eval_split(model: nn.Module, x: torch.Tensor, y: torch.Tensor, batch_size: int = 512) -> tuple[float, float, float]:
    model.eval()
    total_ce, total_ok, n = 0.0, 0, x.size(0)
    margins = []
    for i in range(0, n, batch_size):
        xb, yb = x[i : i + batch_size], y[i : i + batch_size]
        logits = model(xb)
        total_ce += float(F.cross_entropy(logits, yb, reduction="sum").item())
        total_ok += int((logits.argmax(dim=1) == yb).sum().item())
        correct_l = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, yb.unsqueeze(1), -1e9)
        margins.append((correct_l - masked.max(dim=1).values).cpu())
    all_m = torch.cat(margins)
    p10 = float(torch.quantile(all_m, 0.10).item()) if torch.isfinite(all_m).all() else float("nan")
    return total_ce / n, total_ok / n, p10


def _save_fp16_snapshot(model: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd16 = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save(sd16, tmp)
    os.replace(tmp, path)


# ==============================================================================
# Mandatory Coprime-Prime Built-In Self-Test (runs unconditionally before full)
# ==============================================================================
def run_smoke(device: torch.device) -> None:
    t0 = time.time()
    set_seed(140)

    # 1. Exact analytical Cancellation Tension identities
    v = torch.tensor([3.0, -4.0, 5.0, -2.0, 1.0], dtype=torch.float64)
    z = torch.zeros_like(v)
    tau_same = float(cancellation_tension_pair(v, v).item())
    tau_zero = float(cancellation_tension_pair(v, z).item())
    tau_anti = float(cancellation_tension_pair(2.0 * v, -v).item())
    assert abs(tau_same - 0.5) < 1e-10, f"Expected tau(v, v) = 0.5, got {tau_same}"
    assert abs(tau_zero - 1.0) < 1e-10, f"Expected tau(v, 0) = 1.0, got {tau_zero}"
    assert abs(tau_anti - 5.0) < 1e-10, f"Expected tau(2v, -v) = 5.0, got {tau_anti}"

    # 2. Controlled synthetic layer test: plant 1 aligned anti-parallel pair (2v, -v)
    #    among orthogonal incoming rows and verify aligned vs unaligned/shuffled controls.
    w_syn = torch.eye(13, 17, dtype=torch.float64)
    w_syn[1] = w_syn[0].clone()  # cos(w_0, w_1) = 1.0 > 0.90; all other pairs cos = 0.0
    v_syn = torch.eye(13, 11, dtype=torch.float64)
    v_syn[0] = torch.tensor([2.0] + [0.0] * 10, dtype=torch.float64)
    v_syn[1] = torch.tensor([-1.0] + [0.0] * 10, dtype=torch.float64)
    syn_res = compute_layer_ct_stats(w_syn, v_syn, COS_THRESHOLDS, ctrl_seed=140)
    al85 = syn_res["per_threshold"][0.85]["aligned"]
    un85 = syn_res["per_threshold"][0.85]["unaligned_ctrl"]
    sh85 = syn_res["per_threshold"][0.85]["shuffled_ctrl"]
    assert int(al85["n_pairs"]) == 1, f"Expected 1 aligned pair, got {al85}"
    assert abs(al85["tau_median"] - 5.0) < 1e-9, f"Expected aligned tau=5.0, got {al85}"
    assert abs(al85["frac_high_tension"] - 1.0) < 1e-9
    assert int(un85["n_pairs"]) == (13 * 12 // 2) - 1, f"Unexpected unaligned pair count: {un85}"
    assert abs(un85["tau_median"] - 1.0) < 1e-9, f"Expected orthogonal unaligned tau=1.0, got {un85}"
    assert math.isfinite(sh85["tau_median"]), f"Expected finite shuffled control tau: {sh85}"

    # 3. Coprime-prime end-to-end check on all 3 architectures + Hessian + fp16 post-hoc + NPZ store
    c_in, h, w, n_tr, n_te, n_cls = 3, 7, 11, 13, 7, 5
    x_tr = 2.0 * torch.rand(n_tr, c_in, h, w, device=device) - 1.0
    y_tr = torch.arange(n_tr, device=device) % n_cls
    x_te = 2.0 * torch.rand(n_te, c_in, h, w, device=device) - 1.0
    y_te = torch.arange(n_te, device=device) % n_cls

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        for arch in ARCHS:
            m = build_model(arch, c_in, h, w, n_cls, smoke=True).to(device)
            opt = torch.optim.SGD(m.parameters(), lr=0.02, momentum=0.0, weight_decay=0.0)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(x_tr[:5]), y_tr[:5])
            loss.backward()
            opt.step()

            ct = probe_model_ct(m.state_dict(), COS_THRESHOLDS, ctrl_seed=140)
            assert "all" in ct and "layer0" in ct and "layer1" in ct
            assert math.isfinite(ct["all"][0.85]["unaligned_ctrl"]["cos_max"])

            lam = estimate_hessian_lambda_max(m, x_tr[:7], y_tr[:7], n_iters=5, seed=140)
            assert math.isfinite(lam), f"Non-finite Hessian lambda_max on {arch}: {lam}"

            ce, acc, p10 = eval_split(m, x_te, y_te)
            assert math.isfinite(ce) and 0.0 <= acc <= 1.0 and math.isfinite(p10)

            snap_file = tmp_path / f"smoke_{arch}_ep00001.pt"
            _save_fp16_snapshot(m, snap_file)
            loaded = torch.load(snap_file, map_location="cpu", weights_only=True)
            ct_post = probe_model_ct(loaded, COS_THRESHOLDS, ctrl_seed=140)
            assert "all" in ct_post

        # Verify StructuredNPZStore write/read in temp dir
        st = StructuredNPZStore(
            out_dir=tmpdir,
            prefix="smoke_exp140",
            axes={"arch": ARCHS, "epoch": [0, 1]},
            arrays_spec={"curves": (["arch", "epoch"], ["train_acc", "test_acc"], "float32")},
        )
        st.arrays["curves"][0, 0, :] = [0.2, 0.2]
        st.save()
        assert (tmp_path / "smoke_exp140_data.npz").is_file()

    print(
        f"[SMOKE PASS] Exact CT identities (0.5 / 1.0 / 5.0), synthetic control separation, "
        f"all {len(ARCHS)} archs, Hessian power iter, fp16 snapshot reload & NPZ store verified in {time.time() - t0:.2f}s"
    )


# ==============================================================================
# Post-Hoc Snapshot Mode (exp136 / exp138 / exp140 fp16 state_dict snapshots)
# ==============================================================================
def _parse_snapshot_meta(path: Path) -> dict[str, Any]:
    stem = path.stem
    ep_match = re.search(r"ep(\d+)", stem)
    epoch = int(ep_match.group(1)) if ep_match else None
    run_id = re.sub(r"_?ep\d+$", "", stem)
    if not run_id:
        run_id = path.parent.name
    return {"snapshot_path": str(path), "run_id": run_id, "epoch": epoch}


def _load_state_dict_safe(path: Path) -> dict[str, torch.Tensor] | None:
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        if "model" in obj and isinstance(obj["model"], dict):
            return obj["model"]
        if any(isinstance(v, torch.Tensor) for v in obj.values()):
            return obj
    return None


def run_posthoc_snapshots(snapshot_roots: list[str], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "posthoc_ct_metrics.jsonl"
    summary_path = out_dir / "posthoc_ct_summary.json"

    pt_files: list[Path] = []
    for root_str in snapshot_roots:
        root = Path(root_str)
        if root.is_file() and root.suffix == ".pt":
            pt_files.append(root)
        elif root.is_dir():
            for p in sorted(root.rglob("*.pt")):
                if p.name.startswith("resume_last"):
                    continue
                pt_files.append(p)
        else:
            print(f"[WARN] Snapshot root not found: {root}")

    records_summary: list[dict[str, Any]] = []
    n_processed = 0
    n_skipped = 0

    with jsonl_path.open("w", encoding="utf-8") as jf:
        for idx, pt_path in enumerate(pt_files):
            sd = _load_state_dict_safe(pt_path)
            if sd is None:
                n_skipped += 1
                continue
            pairs = extract_hidden_layer_pairs(sd)
            if not pairs:
                n_skipped += 1
                continue
            meta = _parse_snapshot_meta(pt_path)
            ct = probe_model_ct(sd, COS_THRESHOLDS, ctrl_seed=140000 + idx * 17)
            for slot, thr_dict in ct.items():
                for thr, ctrl_dict in thr_dict.items():
                    for ctrl_name, stats in ctrl_dict.items():
                        rec = _sanitize_for_json({
                            "exp_id": EXP_ID,
                            "mode": "posthoc_snapshot",
                            **meta,
                            "n_hidden_layers": len(pairs),
                            "layer_slot": slot,
                            "cos_threshold": thr,
                            "control": ctrl_name,
                            **stats,
                        })
                        jf.write(json.dumps(rec) + "\n")
            records_summary.append(_sanitize_for_json({
                **meta,
                "n_hidden_layers": len(pairs),
                "all_thr085_aligned": ct["all"][PRIMARY_COS_THRESHOLD]["aligned"],
                "all_thr085_unaligned_ctrl": ct["all"][PRIMARY_COS_THRESHOLD]["unaligned_ctrl"],
                "all_thr085_shuffled_ctrl": ct["all"][PRIMARY_COS_THRESHOLD]["shuffled_ctrl"],
            }))
            n_processed += 1

    summary = {
        "exp_id": EXP_ID,
        "mode": "posthoc_snapshot",
        "snapshot_roots": snapshot_roots,
        "n_snapshots_found": len(pt_files),
        "n_snapshots_processed": n_processed,
        "n_snapshots_skipped": n_skipped,
        "snapshots": records_summary,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[POSTHOC COMPLETE] Processed {n_processed}/{len(pt_files)} snapshots (skipped {n_skipped}) -> {summary_path}")


# ==============================================================================
# Full Execution (Naturally Trained CE-SGD Sweep with Resume & Snapshots)
# ==============================================================================
def run_full(
    device: torch.device,
    max_epochs: int = EPOCHS,
    num_shards: int = 1,
    shard_id: int = 0,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    snap_dir = RESULTS_DIR / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    prefix = EXP_ID if num_shards == 1 else f"{EXP_ID}_s{shard_id}"
    metrics_path = RESULTS_DIR / f"metrics_{prefix}.jsonl"
    curves_path = RESULTS_DIR / f"learning_curves_{prefix}.jsonl"

    probe_epochs = sorted(set(e for e in PROBE_EPOCHS if e <= max_epochs) | {max_epochs})

    store = StructuredNPZStore(
        out_dir=RESULTS_DIR,
        prefix=prefix,
        axes={
            "dataset": DATASETS,
            "arch": ARCHS,
            "lr": LRS,
            "seed": SEEDS,
            "epoch": list(range(max_epochs + 1)),
            "probe_epoch": probe_epochs,
            "layer_slot": LAYER_SLOTS,
            "threshold": COS_THRESHOLDS,
            "control": CONTROL_KINDS,
        },
        arrays_spec={
            "curves": (["dataset", "arch", "lr", "seed", "epoch"], CURVE_METRICS, "float32"),
            "hessian": (["dataset", "arch", "lr", "seed", "probe_epoch"], HESSIAN_METRICS, "float32"),
            "ct_probes": (
                ["dataset", "arch", "lr", "seed", "probe_epoch", "layer_slot", "threshold", "control"],
                CT_METRICS,
                "float32",
            ),
        },
        extra_meta={
            "exp_id": EXP_ID,
            "optimizer": "SGD",
            "momentum": 0.0,
            "weight_decay": 0.0,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "max_epochs": max_epochs,
            "cos_thresholds": COS_THRESHOLDS,
            "unaligned_abs_cos_max": UNALIGNED_ABS_COS_MAX,
            "n_shuffle_reps": N_SHUFFLE_REPS,
            "num_shards": num_shards,
            "shard_id": shard_id,
        },
    )

    all_jobs: list[tuple[str, str, float, int]] = [
        (ds, arch, lr, seed)
        for ds in DATASETS
        for arch in ARCHS
        for lr in LRS
        for seed in SEEDS
    ]
    my_jobs = [job for idx, job in enumerate(all_jobs) if idx % num_shards == shard_id]

    dataset_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}
    result_runs: list[dict[str, Any]] = []

    for ds_name, arch, lr, seed in my_jobs:
        if ds_name not in dataset_cache:
            dataset_cache.clear()  # keep VRAM bounded to 1 dataset at a time
            dataset_cache[ds_name] = load_dataset_tensors(ds_name, device)
        x_tr, y_tr, x_te, y_te, num_classes = dataset_cache[ds_name]
        in_ch, h, w = x_tr.shape[1], x_tr.shape[2], x_tr.shape[3]

        ds_idx = store.axis_index["dataset"][ds_name]
        arch_idx = store.axis_index["arch"][arch]
        lr_idx = store.axis_index["lr"][lr]
        seed_idx = store.axis_index["seed"][seed]

        run_key = f"{ds_name}|{arch}|lr{lr:g}|s{seed}"
        safe_key = run_key.replace("|", "_").replace(".", "p")
        resume_path = RESULTS_DIR / f"resume_last_{safe_key}.pt"

        set_seed(seed)
        model = build_model(arch, in_ch, h, w, num_classes, smoke=False).to(device)
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0, weight_decay=0.0)

        start_ep = 0
        if resume_path.is_file():
            ckpt = torch.load(resume_path, map_location=device)
            model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            start_ep = int(ckpt["epoch"]) + 1
            print(f"[RESUME] {run_key} from epoch {start_ep} (target {max_epochs})")

        # Fixed deterministic subset for Hessian lambda_max
        h_gen = torch.Generator(device="cpu").manual_seed(1400 + seed * 31)
        h_idx = torch.randperm(x_tr.size(0), generator=h_gen)[: min(HESSIAN_SUBSET_SIZE, x_tr.size(0))].to(device)
        x_hess, y_hess = x_tr[h_idx], y_tr[h_idx]

        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=TRAIN_BATCH_SIZE, shuffle=True)
        run_curves: list[dict[str, Any]] = []
        last_good_state: dict[str, Any] | None = None
        last_ct_summary: dict[str, Any] | None = None

        for ep in range(start_ep, max_epochs + 1):
            step_norm_val, grad_norm_val = 0.0, 0.0
            if ep > 0:
                model.train()
                w_before = _flat_params(model)
                g_norms = []
                for xb, yb in loader:
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(xb), yb)
                    loss.backward()
                    g_sq = sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)
                    g_norms.append(float(torch.sqrt(g_sq).item()))
                    opt.step()
                w_after = _flat_params(model)
                step_norm_val = float((w_after - w_before).norm().item())
                grad_norm_val = float(np.mean(g_norms)) if g_norms else 0.0

            w_norm = float(_flat_params(model).norm().item())
            rel_step = step_norm_val / max(w_norm, 1e-12)
            tr_ce, tr_acc, tr_p10 = eval_split(model, x_tr, y_tr)
            te_ce, te_acc, _ = eval_split(model, x_te, y_te)
            diverged = not (math.isfinite(tr_ce) and math.isfinite(te_ce) and math.isfinite(w_norm))

            if not diverged:
                last_good_state = {
                    "epoch": ep,
                    "model": copy.deepcopy(model.state_dict()),
                    "optimizer": copy.deepcopy(opt.state_dict()),
                }

            c_rec = _sanitize_for_json({
                "exp_id": EXP_ID,
                "run_key": run_key,
                "dataset": ds_name,
                "arch": arch,
                "lr": lr,
                "weight_decay": 0.0,
                "momentum": 0.0,
                "seed": seed,
                "epoch": ep,
                "train_ce": tr_ce,
                "train_acc": tr_acc,
                "test_ce": te_ce,
                "test_acc": te_acc,
                "margin_p10": tr_p10,
                "rel_step_norm": rel_step,
                "weight_norm": w_norm,
                "grad_norm": grad_norm_val,
                "diverged": diverged,
            })
            run_curves.append(c_rec)
            with curves_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(c_rec) + "\n")
            store.arrays["curves"][ds_idx, arch_idx, lr_idx, seed_idx, ep, :] = [
                tr_ce, tr_acc, te_ce, te_acc, tr_p10, rel_step, w_norm, grad_norm_val,
            ]

            if ep in probe_epochs and not diverged:
                _save_fp16_snapshot(model, snap_dir / f"{safe_key}_ep{ep:05d}.pt")
                pe_idx = store.axis_index["probe_epoch"][ep]

                lam_max = estimate_hessian_lambda_max(
                    model, x_hess, y_hess, n_iters=HESSIAN_POWER_ITERS, seed=1400 + seed * 101 + ep,
                )
                eos_ratio = (lr * lam_max / 2.0) if math.isfinite(lam_max) else float("nan")
                store.arrays["hessian"][ds_idx, arch_idx, lr_idx, seed_idx, pe_idx, :] = [lam_max, eos_ratio]

                ct_res = probe_model_ct(
                    model.state_dict(), COS_THRESHOLDS, ctrl_seed=14000 + seed * 1009 + ep * 13,
                )
                last_ct_summary = _sanitize_for_json({
                    "epoch": ep,
                    "hessian_lambda_max": lam_max,
                    "eos_ratio": eos_ratio,
                    "aligned_085": ct_res["all"][PRIMARY_COS_THRESHOLD]["aligned"],
                    "unaligned_ctrl": ct_res["all"][PRIMARY_COS_THRESHOLD]["unaligned_ctrl"],
                    "shuffled_ctrl_085": ct_res["all"][PRIMARY_COS_THRESHOLD]["shuffled_ctrl"],
                })

                with metrics_path.open("a", encoding="utf-8") as mf:
                    for slot, thr_dict in ct_res.items():
                        if slot not in store.axis_index["layer_slot"]:
                            continue
                        slot_idx = store.axis_index["layer_slot"][slot]
                        for thr, ctrl_dict in thr_dict.items():
                            thr_idx = store.axis_index["threshold"][thr]
                            for ctrl_name, stats in ctrl_dict.items():
                                ctrl_idx = store.axis_index["control"][ctrl_name]
                                store.arrays["ct_probes"][
                                    ds_idx, arch_idx, lr_idx, seed_idx, pe_idx, slot_idx, thr_idx, ctrl_idx, :
                                ] = [stats[k] for k in CT_METRICS]
                                m_rec = _sanitize_for_json({
                                    "exp_id": EXP_ID,
                                    "run_key": run_key,
                                    "dataset": ds_name,
                                    "arch": arch,
                                    "lr": lr,
                                    "seed": seed,
                                    "epoch": ep,
                                    "hessian_lambda_max": lam_max,
                                    "eos_ratio": eos_ratio,
                                    "layer_slot": slot,
                                    "cos_threshold": thr,
                                    "control": ctrl_name,
                                    **stats,
                                })
                                mf.write(json.dumps(m_rec) + "\n")

            if diverged:
                print(f"[DIVERGED] {run_key} at epoch {ep}; stopping run early.")
                break

        if last_good_state is not None:
            tmp_res = resume_path.with_suffix(".tmp")
            torch.save(last_good_state, tmp_res)
            os.replace(tmp_res, resume_path)
        store.mark_done(run_key)
        store.save()

        if run_curves:
            result_runs.append(_sanitize_for_json({
                "run_key": run_key,
                "dataset": ds_name,
                "arch": arch,
                "lr": lr,
                "seed": seed,
                "final_epoch": run_curves[-1]["epoch"],
                "final_train_acc": run_curves[-1]["train_acc"],
                "final_test_acc": run_curves[-1]["test_acc"],
                "diverged": run_curves[-1]["diverged"],
                "final_probe": last_ct_summary,
                "learning_curves": [
                    {
                        "epoch": r["epoch"],
                        "train_ce": r["train_ce"],
                        "test_ce": r["test_ce"],
                        "train_acc": r["train_acc"],
                        "test_acc": r["test_acc"],
                    }
                    for r in run_curves
                ],
            }))
            print(
                f"[DONE] {run_key} ep={run_curves[-1]['epoch']} "
                f"train_acc={run_curves[-1]['train_acc']} test_acc={run_curves[-1]['test_acc']}"
            )

    result_name = "result.json" if num_shards == 1 else f"result_s{shard_id}.json"
    summary = {
        "exp_id": EXP_ID,
        "max_epochs": max_epochs,
        "num_shards": num_shards,
        "shard_id": shard_id,
        "n_runs": len(result_runs),
        "runs": result_runs,
    }
    (RESULTS_DIR / result_name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[COMPLETE] {EXP_ID} (shard {shard_id}/{num_shards}): {len(result_runs)} runs saved to {RESULTS_DIR / result_name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="exp140: Emergent Cancellation Tension in Naturally Trained Networks")
    parser.add_argument("--smoke-only", action="store_true", help="Run built-in coprime-prime self-test only and exit.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Target total epochs (auto-resumes from resume_last_*.pt).")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel shards across GPUs.")
    parser.add_argument("--shard-id", type=int, default=0, help="0-indexed shard ID.")
    parser.add_argument(
        "--snapshot-roots",
        nargs="+",
        default=None,
        help="Optional post-hoc mode: one or more directories/files of saved exp136/exp138/exp140 fp16 .pt snapshots.",
    )
    parser.add_argument(
        "--snapshot-out",
        type=str,
        default=str(RESULTS_DIR / "posthoc"),
        help="Output directory for --snapshot-roots post-hoc mode.",
    )
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_smoke(device)
    if args.smoke_only:
        return
    if args.snapshot_roots:
        run_posthoc_snapshots(args.snapshot_roots, Path(args.snapshot_out))
        return
    run_full(device, max_epochs=args.epochs, num_shards=args.num_shards, shard_id=args.shard_id)


if __name__ == "__main__":
    main()
