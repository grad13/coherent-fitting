#!/usr/bin/env python3
"""exp142: Diptych Left-to-Right Causal Continuum — Fixed U(x) Laplacian Hierarchy 1.1 <- 2 -> 1.2.

Holds the image set X (N=1000 balanced images per dataset), input geometry U(x) in fixed
2*x - 1 pixel space, and symmetric local kNN graph Laplacian L_U (k_nn=10) strictly fixed,
and varies only the label assignment Y along two branches radiating from the instance-level
origin (2: C=1000, y_i = i):
  - Aligned coarsening branch (2 -> 1.1):
      CIFAR-100: instance_C1000 -> aligned_fine_C100 -> aligned_coarse_C20 -> aligned_binary_C2
      CIFAR-10:  instance_C1000 -> aligned_fine_C10  -> aligned_binary_C2
  - Random coarsening branch (2 -> 1.2, balanced random partitions at matched C):
      CIFAR-100: random_C100, random_C20, random_C2
      CIFAR-10:  random_C10, random_C2

Measures the complete Left -> Hinge -> Right causal continuum across 3 non-BN architectures
(CNN_relu, MLP_relu, MLP_tanh), plain finite-step CE-SGD (lr=0.05, momentum=0.0, wd=0.0),
and 3 seeds (108 runs total, 80 epochs):
  - Left Panel (Model-Free U(x) Laplacian): normalized Dirichlet energy
      E_U(Y) = tr(Y^T L_U Y) / tr(Y^T D_U Y) and knn_same_label_frac.
  - Hinge (Label-Agnostic Geometric Two-Step Commutator & Curvature):
      pointwise (b_probe=1) equal / knn_near / knn_far probes (disp_cos_d12_d21,
      grad_cos_g1_g2, C_param_norm, C_fisher_norm, fisher_disp_cos), plus
      hessian_lambda_max, eos_ratio, and Cross-Hessian M_sigma1.
  - Right Panel (Redundancy Geometry):
      empirical pairwise Cancellation Tension (tau_median, tau_p90, frac_near_K,
      n_aligned_pairs) on aligned hidden units (cos > 0.85) vs unaligned control (|cos| < 0.20).

Protocol compliance (2026-12-06):
- Unconditionally runs built-in coprime-prime <2s run_smoke(device) self-test before full
  execution (no smoke-toggle flag; --smoke-only supported; smoke artifacts discarded in temp dir).
- Fixed 2*x - 1 input scaling (zero global dataset mean/std statistics).
- Plain finite-step CE-SGD (momentum=0.0, weight_decay=0.0).
- Saves StructuredNPZStore (exp142_data.npz + exp142_meta.json), JSONL logs
  (metrics_exp142.jsonl, learning_curves_exp142.jsonl), result.json (with embedded
  per-epoch learning curves), fp16 milestone snapshots, and resume_last_*.pt.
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
# Experiment Configuration (108 runs: 12 conditions x 3 archs x 3 seeds)
# ==============================================================================
EXP_ID = "exp142"
N_FIXED_IMAGES = 1000
KNN_K = 10

ARCHS = ["CNN_relu", "MLP_relu", "MLP_tanh"]
SEEDS = [0, 1, 2]
EPOCHS = 80
TRAIN_BATCH_SIZE = 64
LR = 0.05
MOMENTUM = 0.0
WEIGHT_DECAY = 0.0

PROBE_EPOCHS = [0, 1, 2, 5, 10, 20, 40, 80]
PROBE_REGIMES = ["equal", "knn_near", "knn_far"]
N_PROBE_PAIRS = 24
ETA_PROBE = 0.01
FISHER_EVAL_SIZE = 128

HESSIAN_SUBSET_SIZE = 256
HESSIAN_POWER_ITERS = 20
CROSS_HESSIAN_BATCH_SIZE = 64
CROSS_HESSIAN_LANCZOS_STEPS = 12

ALIGNED_COS_THRESHOLD = 0.85
UNALIGNED_ABS_COS_MAX = 0.20
TAU_EPS = 1e-12
HIGH_TENSION_THRESHOLD = 1.0
NEAR_K_THRESHOLD = 0.6

# Official CIFAR-100 100-to-20 fine-to-coarse superclass mapping (alphabetical 0..99 -> 0..19)
# Coarse classes (0..19):
#   0: aquatic_mammals, 1: fish, 2: flowers, 3: food_containers, 4: fruit_and_vegetables,
#   5: household_electrical_devices, 6: household_furniture, 7: insects, 8: large_carnivores,
#   9: large_man-made_outdoor_things, 10: large_natural_outdoor_scenes,
#   11: large_omnivores_and_herbivores, 12: medium_mammals, 13: non-insect_invertebrates,
#   14: people, 15: reptiles, 16: small_mammals, 17: trees, 18: vehicles_1, 19: vehicles_2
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
# Living (1): {0, 1, 2, 4, 7, 8, 11, 12, 13, 14, 15, 16, 17} (animals, people, plants/fungi)
# Non-living (0): {3, 5, 6, 9, 10, 18, 19} (containers, electronics, furniture, structures, scenes, vehicles)
CIFAR100_COARSE_TO_LIVING: list[int] = [
    1, 1, 1, 0, 1,
    0, 0, 1, 1, 0,
    0, 1, 1, 1, 1,
    1, 1, 1, 0, 0,
]

# CIFAR-10 10-to-2 vehicle (0) vs animal (1) mapping:
# vehicle = {0: airplane, 1: automobile, 8: ship, 9: truck}, animal = {2..7}
CIFAR10_FINE_TO_BINARY: list[int] = [0, 0, 1, 1, 1, 1, 1, 1, 0, 0]

# (dataset, labeling_name, num_classes, branch)
CONDITION_SPECS: list[tuple[str, str, int, str]] = [
    ("CIFAR100", "instance_C1000", 1000, "origin_2"),
    ("CIFAR100", "aligned_fine_C100", 100, "aligned_1_1"),
    ("CIFAR100", "aligned_coarse_C20", 20, "aligned_1_1"),
    ("CIFAR100", "aligned_binary_C2", 2, "aligned_1_1"),
    ("CIFAR100", "random_C100", 100, "random_1_2"),
    ("CIFAR100", "random_C20", 20, "random_1_2"),
    ("CIFAR100", "random_C2", 2, "random_1_2"),
    ("CIFAR10", "instance_C1000", 1000, "origin_2"),
    ("CIFAR10", "aligned_fine_C10", 10, "aligned_1_1"),
    ("CIFAR10", "aligned_binary_C2", 2, "aligned_1_1"),
    ("CIFAR10", "random_C10", 10, "random_1_2"),
    ("CIFAR10", "random_C2", 2, "random_1_2"),
]
CONDITION_KEYS: list[str] = [f"{ds}|{lbl}" for ds, lbl, _, _ in CONDITION_SPECS]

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
PROBE_METRICS = [
    "disp_cos_d12_d21",
    "grad_cos_g1_g2",
    "fisher_disp_cos",
    "C_param_raw",
    "C_param_norm",
    "C_fisher_raw",
    "C_fisher_norm",
    "fsHHd_curl_norm",
    "g1_norm",
    "g2_norm",
]
CURVATURE_METRICS = ["hessian_lambda_max", "eos_ratio", "M_sigma1"]
CT_CONTROL_KINDS = ["aligned", "unaligned_ctrl"]
CT_METRICS = [
    "n_aligned_pairs",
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
LAPLACIAN_METRICS = ["num_classes", "dirichlet_energy_LU", "knn_same_label_frac"]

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
# Strictly Sample-Additive (Non-BN) Architectures Supporting Batch Size = 1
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
    if arch == "CNN_relu":
        return PlainCNN(in_ch, h, w, num_classes, width=13 if smoke else 48)
    if arch == "MLP_relu":
        return PlainMLP(in_ch, h, w, num_classes, activation="relu", hidden=13 if smoke else 256)
    if arch == "MLP_tanh":
        return PlainMLP(in_ch, h, w, num_classes, activation="tanh", hidden=13 if smoke else 256)
    raise ValueError(f"Unknown arch: {arch}")


# ==============================================================================
# Left Panel: Model-Free Symmetric Local kNN Graph Laplacian L_U
# ==============================================================================
def build_knn_graph_laplacian(x: torch.Tensor, k_nn: int = KNN_K) -> dict[str, Any]:
    """Build symmetric kNN graph and Laplacian L_U = D_U - A on fixed images X in 2*x - 1 space."""
    n = x.shape[0]
    if k_nn >= n:
        raise ValueError(f"k_nn={k_nn} must be < N={n}")
    x_flat = x.detach().to(device="cpu", dtype=torch.float64).reshape(n, -1)
    # Exact pairwise Euclidean distance matrix (N x N)
    dists = torch.cdist(x_flat, x_flat, p=2.0)
    dists_no_diag = dists.clone()
    dists_no_diag.fill_diagonal_(float("inf"))

    # Directed kNN adjacency -> symmetrized union adjacency A in {0, 1}^{N x N}
    nn_idx = torch.topk(dists_no_diag, k=k_nn, dim=1, largest=False).indices  # (N, k_nn)
    adj_dir = torch.zeros((n, n), dtype=torch.float64)
    row_idx = torch.arange(n).unsqueeze(1).expand_as(nn_idx)
    adj_dir[row_idx, nn_idx] = 1.0
    adj = torch.maximum(adj_dir, adj_dir.T)
    adj.fill_diagonal_(0.0)

    deg = adj.sum(dim=1)
    d_mat = torch.diag(deg)
    l_mat = d_mat - adj

    # Collect undirected kNN edges (i < j) and farthest 10% pairs (i < j)
    triu_i, triu_j = torch.triu_indices(n, n, offset=1)
    near_mask = adj[triu_i, triu_j] > 0.5
    near_edges = list(zip(triu_i[near_mask].tolist(), triu_j[near_mask].tolist()))

    pair_dists = dists[triu_i, triu_j]
    far_thresh = float(torch.quantile(pair_dists, 0.90).item())
    far_mask = pair_dists >= far_thresh
    far_pairs = list(zip(triu_i[far_mask].tolist(), triu_j[far_mask].tolist()))
    if not far_pairs:
        max_idx = int(pair_dists.argmax().item())
        far_pairs = [(int(triu_i[max_idx].item()), int(triu_j[max_idx].item()))]

    return {
        "A": adj,
        "D_U": d_mat,
        "L_U": l_mat,
        "deg": deg,
        "near_edges": near_edges,
        "far_pairs": far_pairs,
        "k_nn": k_nn,
        "n_nodes": n,
        "n_undirected_edges": len(near_edges),
    }


def compute_dirichlet_energy_and_knn_homophily(
    graph: dict[str, Any], y: torch.Tensor, num_classes: int,
) -> tuple[float, float]:
    """Compute exact normalized Dirichlet energy E_U(Y) = tr(Y^T L_U Y) / tr(Y^T D_U Y)
    and knn_same_label_frac (fraction of symmetric kNN edges sharing the same label).
    """
    y_cpu = y.detach().to(device="cpu", dtype=torch.long)
    n = int(y_cpu.numel())
    y_oh = torch.zeros((n, num_classes), dtype=torch.float64)
    y_oh[torch.arange(n), y_cpu] = 1.0

    l_mat: torch.Tensor = graph["L_U"]
    d_mat: torch.Tensor = graph["D_U"]
    adj: torch.Tensor = graph["A"]

    # Exact trace formula: tr(Y^T L_U Y) = sum(Y * (L_U @ Y))
    num = float((y_oh * (l_mat @ y_oh)).sum().item())
    den = float((y_oh * (d_mat @ y_oh)).sum().item())
    e_u = num / max(den, 1e-12)

    # Exact fraction of symmetric kNN edges with y_i == y_j
    same_mat = (y_cpu.unsqueeze(1) == y_cpu.unsqueeze(0)).to(torch.float64)
    total_edge_weight = float(adj.sum().item())
    same_edge_weight = float((adj * same_mat).sum().item())
    knn_same = same_edge_weight / max(total_edge_weight, 1e-12)
    return e_u, knn_same


# ==============================================================================
# Fixed Image Set X (N=1000) & Exact Multi-Resolution Labelings
# ==============================================================================
def _balanced_random_partition(n: int, num_classes: int, seed: int) -> torch.Tensor:
    """Create a strictly balanced random label assignment of size n into num_classes."""
    base = torch.arange(n, dtype=torch.long) % num_classes
    gen = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(n, generator=gen)
    return base[perm]


def load_fixed_dataset_bundle(ds_name: str, device: torch.device) -> dict[str, Any]:
    """Load deterministic balanced N=1000 training images + full test set in fixed 2*x - 1 space,
    build the fixed kNN graph Laplacian L_U, and construct all labelings on the EXACT SAME X.
    """
    import torchvision
    import torchvision.transforms as T

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tf = T.Compose([T.ToTensor(), T.Lambda(lambda t: 2.0 * t - 1.0)])

    if ds_name == "CIFAR100":
        cls, n_base_classes = torchvision.datasets.CIFAR100, 100
    elif ds_name == "CIFAR10":
        cls, n_base_classes = torchvision.datasets.CIFAR10, 10
    else:
        raise ValueError(f"Unknown dataset: {ds_name}")

    ds_tr = cls(root=str(DATA_DIR), train=True, download=True, transform=tf)
    ds_te = cls(root=str(DATA_DIR), train=False, download=True, transform=tf)

    per_class = N_FIXED_IMAGES // n_base_classes
    assert per_class * n_base_classes == N_FIXED_IMAGES

    # Deterministic balanced selection: first `per_class` indices of each base class
    counts = [0] * n_base_classes
    selected_idx: list[int] = []
    targets = ds_tr.targets
    for idx, lbl in enumerate(targets):
        c = int(lbl)
        if counts[c] < per_class:
            selected_idx.append(idx)
            counts[c] += 1
            if len(selected_idx) == N_FIXED_IMAGES:
                break
    assert len(selected_idx) == N_FIXED_IMAGES and all(cnt == per_class for cnt in counts)

    # Deterministically shuffle the fixed 1,000 image order once so X[:FISHER_EVAL_SIZE] and
    # X[:HESSIAN_SUBSET_SIZE] are class-balanced across all base classes
    rng_idx = random.Random(14200 + n_base_classes)
    rng_idx.shuffle(selected_idx)

    x_tr = torch.stack([ds_tr[i][0] for i in selected_idx]).to(device)
    y_tr_fine = torch.tensor([int(targets[i]) for i in selected_idx], dtype=torch.long, device=device)
    x_te = torch.stack([ds_te[i][0] for i in range(len(ds_te))]).to(device)
    y_te_fine = torch.tensor([int(t) for t in ds_te.targets], dtype=torch.long, device=device)

    # Build fixed model-free kNN Laplacian L_U on X
    graph = build_knn_graph_laplacian(x_tr, k_nn=KNN_K)

    # Construct all labelings on the EXACT SAME X
    labelings: dict[str, dict[str, Any]] = {}
    y_tr_fine_cpu = y_tr_fine.cpu()
    y_te_fine_cpu = y_te_fine.cpu()

    if ds_name == "CIFAR100":
        f2c = torch.tensor(CIFAR100_FINE_TO_COARSE, dtype=torch.long)
        c2b = torch.tensor(CIFAR100_COARSE_TO_LIVING, dtype=torch.long)
        y_tr_coarse = f2c[y_tr_fine_cpu]
        y_te_coarse = f2c[y_te_fine_cpu]
        y_tr_bin = c2b[y_tr_coarse]
        y_te_bin = c2b[y_te_coarse]

        raw_specs = [
            ("instance_C1000", 1000, torch.arange(N_FIXED_IMAGES, dtype=torch.long), None),
            ("aligned_fine_C100", 100, y_tr_fine_cpu, y_te_fine_cpu),
            ("aligned_coarse_C20", 20, y_tr_coarse, y_te_coarse),
            ("aligned_binary_C2", 2, y_tr_bin, y_te_bin),
            ("random_C100", 100, _balanced_random_partition(N_FIXED_IMAGES, 100, 142100), _balanced_random_partition(len(ds_te), 100, 242100)),
            ("random_C20", 20, _balanced_random_partition(N_FIXED_IMAGES, 20, 142020), _balanced_random_partition(len(ds_te), 20, 242020)),
            ("random_C2", 2, _balanced_random_partition(N_FIXED_IMAGES, 2, 142002), _balanced_random_partition(len(ds_te), 2, 242002)),
        ]
    else:
        f2b = torch.tensor(CIFAR10_FINE_TO_BINARY, dtype=torch.long)
        y_tr_bin = f2b[y_tr_fine_cpu]
        y_te_bin = f2b[y_te_fine_cpu]

        raw_specs = [
            ("instance_C1000", 1000, torch.arange(N_FIXED_IMAGES, dtype=torch.long), None),
            ("aligned_fine_C10", 10, y_tr_fine_cpu, y_te_fine_cpu),
            ("aligned_binary_C2", 2, y_tr_bin, y_te_bin),
            ("random_C10", 10, _balanced_random_partition(N_FIXED_IMAGES, 10, 142010), _balanced_random_partition(len(ds_te), 10, 242010)),
            ("random_C2", 2, _balanced_random_partition(N_FIXED_IMAGES, 2, 142003), _balanced_random_partition(len(ds_te), 2, 242003)),
        ]

    for lbl_name, n_cls, y_tr_l, y_te_l in raw_specs:
        e_u, knn_same = compute_dirichlet_energy_and_knn_homophily(graph, y_tr_l, n_cls)
        labelings[lbl_name] = {
            "num_classes": n_cls,
            "y_tr": y_tr_l.to(device),
            "y_te": y_te_l.to(device) if y_te_l is not None else None,
            "dirichlet_energy_LU": e_u,
            "knn_same_label_frac": knn_same,
        }

    return {
        "dataset": ds_name,
        "x_tr": x_tr,
        "x_te": x_te,
        "selected_idx": selected_idx,
        "graph": graph,
        "labelings": labelings,
    }


def build_geometric_probe_pairs(
    graph: dict[str, Any], n_pairs: int, seed: int,
) -> dict[str, list[tuple[int, int]]]:
    """Sample label-agnostic geometric index pairs (i, j) from the fixed U(x) kNN graph.
    Works identically across all labelings including instance_C1000.
    """
    rng = random.Random(14250 + seed * 97)
    n = int(graph["n_nodes"])
    near_edges: list[tuple[int, int]] = graph["near_edges"]
    far_pairs: list[tuple[int, int]] = graph["far_pairs"]

    def _sample(pool: list[Any], k: int) -> list[Any]:
        return rng.sample(pool, k) if len(pool) >= k else [rng.choice(pool) for _ in range(k)]

    eq_indices = _sample(list(range(n)), n_pairs)
    return {
        "equal": [(i, i) for i in eq_indices],
        "knn_near": _sample(near_edges, n_pairs),
        "knn_far": _sample(far_pairs, n_pairs),
    }


# ==============================================================================
# Hinge: Exact Pointwise Two-Step Commutator, Curvature & Cross-Hessian Probes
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
    grad_cos = float(F.cosine_similarity(g1.unsqueeze(0), g2.unsqueeze(0)).item()) if (g1_n > 1e-12 and g2_n > 1e-12) else 1.0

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
    disp_cos = float(F.cosine_similarity(d12.unsqueeze(0), d21.unsqueeze(0)).item()) if (d12_n > 1e-12 and d21_n > 1e-12) else 1.0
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
        "disp_cos_d12_d21": disp_cos,
        "grad_cos_g1_g2": grad_cos,
        "fisher_disp_cos": fisher_disp_cos,
        "C_param_raw": c_raw,
        "C_param_norm": c_norm,
        "C_fisher_raw": c_fisher_raw,
        "C_fisher_norm": c_fisher_norm,
        "fsHHd_curl_norm": curl_norm,
        "g1_norm": g1_n,
        "g2_norm": g2_n,
    }


def estimate_hessian_lambda_max(
    model: nn.Module,
    x_sub: torch.Tensor,
    y_sub: torch.Tensor,
    n_iters: int = HESSIAN_POWER_ITERS,
    seed: int = 142,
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


def _flatten_grads(grads: tuple[torch.Tensor | None, ...], params: list[nn.Parameter]) -> torch.Tensor:
    parts = [g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for g, p in zip(grads, params)]
    return torch.cat(parts)


def estimate_cross_hessian_sigma1(
    model: nn.Module,
    x_probe: torch.Tensor,
    y_probe: torch.Tensor,
    lanczos_steps: int = CROSS_HESSIAN_LANCZOS_STEPS,
    seed: int = 142,
) -> float:
    """Estimate top singular value M_sigma1 of Cross-Hessian M = d^2 L / (d theta d x)
    via matrix-free Lanczos on M^T M (strictly local mini-batch).
    """
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    x_req = x_probe.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        loss = F.cross_entropy(model(x_req), y_probe)
        if not torch.isfinite(loss):
            return float("nan")
        gx = torch.autograd.grad(loss, x_req, create_graph=True)[0].reshape(-1)
        g_theta = _flatten_grads(torch.autograd.grad(loss, params, create_graph=True, allow_unused=True), params)
        if not gx.requires_grad or not g_theta.requires_grad:
            model.zero_grad(set_to_none=True)
            return 0.0

        def apply_M(v_flat: torch.Tensor) -> torch.Tensor:
            return _flatten_grads(
                torch.autograd.grad((gx * v_flat).sum(), params, retain_graph=True, allow_unused=True), params
            ).detach()

        def apply_Mt(u_flat: torch.Tensor) -> torch.Tensor:
            return torch.autograd.grad((g_theta * u_flat).sum(), x_req, retain_graph=True)[0].reshape(-1).detach()

        dim_x = int(x_req.numel())
        gen = torch.Generator(device="cpu").manual_seed(seed)
        q = torch.randn(dim_x, generator=gen, dtype=x_req.dtype).to(x_req.device)
        q = q / torch.clamp(q.norm(), min=1e-12)

        q_list: list[torch.Tensor] = []
        alphas: list[float] = []
        betas: list[float] = []
        q_prev, beta_prev = torch.zeros_like(q), 0.0

        for j in range(lanczos_steps):
            q_list.append(q)
            w = apply_Mt(apply_M(q))
            if j > 0:
                w = w - beta_prev * q_prev
            alpha = float(torch.dot(q, w).item())
            if not math.isfinite(alpha):
                model.zero_grad(set_to_none=True)
                return float("nan")
            alphas.append(alpha)
            w = w - alpha * q
            q_mat = torch.stack(q_list, dim=0)
            w = w - q_mat.T @ (q_mat @ w)
            beta = float(w.norm().item())
            if not math.isfinite(beta) or beta < 1e-10 or j == lanczos_steps - 1:
                break
            betas.append(beta)
            q_prev, q, beta_prev = q, w / beta, beta

    model.zero_grad(set_to_none=True)
    m = len(q_list)
    if m == 0:
        return 0.0
    t_mat = torch.zeros((m, m), dtype=torch.float64)
    for i in range(m):
        t_mat[i, i] = alphas[i]
        if i < len(betas):
            t_mat[i, i + 1] = t_mat[i + 1, i] = betas[i]
    evals = torch.linalg.eigvalsh(t_mat).numpy()
    top_eval = float(max(evals[-1], 0.0))
    return float(math.sqrt(top_eval))


# ==============================================================================
# Right Panel: Empirical Pairwise Cancellation Tension (Redundancy Geometry)
# ==============================================================================
def cancellation_tension_pair(v_j: torch.Tensor, v_l: torch.Tensor, eps: float = TAU_EPS) -> torch.Tensor:
    """Exact general-dimension Cancellation Tension:
    tau(v_j, v_l) = (||v_j||^2 + ||v_l||^2) / (||v_j + v_l||^2 + eps).
    """
    vj = v_j.to(torch.float64)
    vl = v_l.to(torch.float64)
    num = (vj * vj).sum(dim=-1) + (vl * vl).sum(dim=-1)
    den = ((vj + vl) ** 2).sum(dim=-1) + eps
    return num / den


def _extract_in_out_matrices(w_in: torch.Tensor, w_out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m = w_in.shape[0]
    assert w_out.shape[1] == m, f"Hidden dim mismatch: w_in={tuple(w_in.shape)}, w_out={tuple(w_out.shape)}"
    w_mat = w_in.detach().to(dtype=torch.float64, device="cpu").reshape(m, -1)
    v_mat = w_out.detach().to(dtype=torch.float64, device="cpu").transpose(0, 1).contiguous().reshape(m, -1)
    return w_mat, v_mat


def extract_hidden_layer_pairs(state_dict: dict[str, torch.Tensor]) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    keys = [k for k, v in state_dict.items() if isinstance(v, torch.Tensor) and k.endswith(".weight") and v.ndim in (2, 4)]
    pairs: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    for ka, kb in zip(keys[:-1], keys[1:]):
        wa, wb = state_dict[ka], state_dict[kb]
        if wa.shape[0] >= 2 and wa.shape[0] == wb.shape[1]:
            w_m, v_m = _extract_in_out_matrices(wa, wb)
            pairs.append((f"{ka}->{kb}", w_m, v_m))
    return pairs


def _summarize_tau(tau_vals: torch.Tensor, n_total_pairs: int, cos_max: float, cos_p99: float) -> dict[str, float]:
    n_sel = int(tau_vals.numel())
    frac_sel = float(n_sel) / max(n_total_pairs, 1)
    if n_sel == 0:
        return {
            "n_aligned_pairs": 0.0,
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
        "n_aligned_pairs": float(n_sel),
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


def probe_model_ct(state_dict: dict[str, torch.Tensor]) -> dict[str, dict[str, float]]:
    """Aggregate pairwise Cancellation Tension over aligned hidden units (cos > 0.85)
    vs unaligned control (|cos| < 0.20) across all hidden layers.
    """
    layer_pairs = extract_hidden_layer_pairs(state_dict)
    agg_aligned: list[torch.Tensor] = []
    agg_unaligned: list[torch.Tensor] = []
    agg_cos: list[torch.Tensor] = []
    agg_total = 0

    for _name, w_mat, v_mat in layer_pairs:
        m = w_mat.shape[0]
        triu_i, triu_j = torch.triu_indices(m, m, offset=1)
        agg_total += int(triu_i.numel())

        w_unit = w_mat / torch.clamp(w_mat.norm(dim=1, keepdim=True), min=1e-12)
        cos_pairs = (w_unit @ w_unit.T)[triu_i, triu_j].clamp(-1.0, 1.0)
        agg_cos.append(cos_pairs)

        al_mask = cos_pairs > ALIGNED_COS_THRESHOLD
        al_i, al_j = triu_i[al_mask], triu_j[al_mask]
        if al_i.numel() > 0:
            agg_aligned.append(cancellation_tension_pair(v_mat[al_i], v_mat[al_j]))

        un_mask = cos_pairs.abs() < UNALIGNED_ABS_COS_MAX
        un_i, un_j = triu_i[un_mask], triu_j[un_mask]
        if un_i.numel() > 0:
            agg_unaligned.append(cancellation_tension_pair(v_mat[un_i], v_mat[un_j]))

    all_cos = torch.cat(agg_cos, dim=0) if agg_cos else torch.empty(0, dtype=torch.float64)
    cos_max = float(all_cos.max().item()) if all_cos.numel() > 0 else float("nan")
    cos_p99 = float(torch.quantile(all_cos, 0.99).item()) if all_cos.numel() > 0 else float("nan")
    al_cat = torch.cat(agg_aligned, dim=0) if agg_aligned else torch.empty(0, dtype=torch.float64)
    un_cat = torch.cat(agg_unaligned, dim=0) if agg_unaligned else torch.empty(0, dtype=torch.float64)

    return {
        "aligned": _summarize_tau(al_cat, agg_total, cos_max, cos_p99),
        "unaligned_ctrl": _summarize_tau(un_cat, agg_total, cos_max, cos_p99),
    }


# ==============================================================================
# Evaluation & Snapshot Helpers
# ==============================================================================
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
# Mandatory Coprime-Prime Built-In Self-Test (<2s, runs unconditionally before full)
# ==============================================================================
def run_smoke(device: torch.device) -> None:
    t0 = time.time()
    set_seed(142)
    # Coprime prime dimensions: C=3, H=7, W=11, N_tr=13, N_te=7, batch=5, num_classes=5, k_nn=3
    c_in, h, w, n_tr, n_te, n_cls, k_nn = 3, 7, 11, 13, 7, 5, 3
    x_tr = 2.0 * torch.rand(n_tr, c_in, h, w, device=device) - 1.0
    y_tr = torch.arange(n_tr, device=device) % n_cls
    x_te = 2.0 * torch.rand(n_te, c_in, h, w, device=device) - 1.0
    y_te = torch.arange(n_te, device=device) % n_cls

    # Verify CIFAR-100 mapping table integrity
    assert len(CIFAR100_FINE_TO_COARSE) == 100 and set(CIFAR100_FINE_TO_COARSE) == set(range(20))
    for cid in range(20):
        assert CIFAR100_FINE_TO_COARSE.count(cid) == 5
    assert len(CIFAR100_COARSE_TO_LIVING) == 20 and set(CIFAR100_COARSE_TO_LIVING) == {0, 1}
    assert len(CIFAR10_FINE_TO_BINARY) == 10 and set(CIFAR10_FINE_TO_BINARY) == {0, 1}

    # Verify Left Panel kNN Laplacian & exact Dirichlet energy sanity
    graph = build_knn_graph_laplacian(x_tr, k_nn=k_nn)
    e_u, knn_same = compute_dirichlet_energy_and_knn_homophily(graph, y_tr, n_cls)
    assert 0.0 <= e_u <= 2.0, f"Smoke Dirichlet energy out of [0, 2]: {e_u}"
    assert 0.0 <= knn_same <= 1.0, f"Smoke knn_same_label_frac out of [0, 1]: {knn_same}"
    assert abs((e_u + knn_same) - 1.0) < 1e-10, f"Exact one-hot identity E_U + homophily == 1 failed: {e_u} + {knn_same}"

    y_const = torch.zeros(n_tr, dtype=torch.long, device=device)
    e_u_const, knn_same_const = compute_dirichlet_energy_and_knn_homophily(graph, y_const, n_cls)
    assert e_u_const < 1e-10, f"Smoke Dirichlet energy on constant label failed: {e_u_const}"
    assert abs(knn_same_const - 1.0) < 1e-10, f"Smoke homophily on constant label failed: {knn_same_const}"

    probe_idx = build_geometric_probe_pairs(graph, n_pairs=2, seed=0)

    with tempfile.TemporaryDirectory() as tmpdir:
        st = StructuredNPZStore(
            out_dir=tmpdir,
            prefix="smoke_exp142",
            axes={"arch": ARCHS, "epoch": [0, 1]},
            arrays_spec={"curves": (["arch", "epoch"], ["train_acc", "test_acc"], "float32")},
        )
        for i_arch, arch in enumerate(ARCHS):
            m = build_model(arch, c_in, h, w, n_cls, smoke=True).to(device)
            opt = torch.optim.SGD(m.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(x_tr[:5]), y_tr[:5])
            loss.backward()
            opt.step()

            # Exact equal negative control < 1e-6 (Euclidean & Fisher)
            i_eq, j_eq = probe_idx["equal"][0]
            b_eq = (x_tr[i_eq : i_eq + 1], y_tr[i_eq : i_eq + 1])
            eq_res = probe_pair(m, b_eq, b_eq, eta=ETA_PROBE, x_eval=x_tr[:7])
            assert eq_res["C_param_norm"] < 1e-6, f"Smoke Euclidean equal control failed on {arch}: {eq_res}"
            assert eq_res["C_fisher_norm"] < 1e-6, f"Smoke Fisher equal control failed on {arch}: {eq_res}"
            assert abs(eq_res["disp_cos_d12_d21"] - 1.0) < 1e-5, f"Smoke equal disp_cos failed on {arch}: {eq_res}"
            assert abs(eq_res["fisher_disp_cos"] - 1.0) < 1e-5, f"Smoke equal fisher_disp_cos failed on {arch}: {eq_res}"

            # Exercise knn_near and knn_far probes
            for reg in ("knn_near", "knn_far"):
                ia, ib = probe_idx[reg][0]
                pr = probe_pair(
                    m,
                    (x_tr[ia : ia + 1], y_tr[ia : ia + 1]),
                    (x_tr[ib : ib + 1], y_tr[ib : ib + 1]),
                    eta=ETA_PROBE,
                    x_eval=x_tr[:7],
                )
                assert math.isfinite(pr["C_param_norm"]) and math.isfinite(pr["C_fisher_norm"])

            # Exercise Curvature, Cross-Hessian, and Right-Panel CT
            lam_max = estimate_hessian_lambda_max(m, x_tr[:7], y_tr[:7], n_iters=4, seed=142)
            m_sig1 = estimate_cross_hessian_sigma1(m, x_tr[:5], y_tr[:5], lanczos_steps=4, seed=142)
            assert math.isfinite(lam_max) and math.isfinite(m_sig1) and m_sig1 >= 0.0

            ct_res = probe_model_ct(m.state_dict())
            assert "aligned" in ct_res and "unaligned_ctrl" in ct_res

            ce, acc, p10 = eval_split(m, x_te, y_te)
            assert math.isfinite(ce) and 0.0 <= acc <= 1.0 and math.isfinite(p10)
            st.arrays["curves"][i_arch, 0, :] = [acc, acc]

        st.save()
        st_reload = StructuredNPZStore(
            out_dir=tmpdir,
            prefix="smoke_exp142",
            axes={"arch": ARCHS, "epoch": [0, 1]},
            arrays_spec={"curves": (["arch", "epoch"], ["train_acc", "test_acc"], "float32")},
        )
        assert (Path(tmpdir) / "smoke_exp142_data.npz").is_file()
        assert (Path(tmpdir) / "smoke_exp142_meta.json").is_file()
        assert np.isfinite(st_reload.arrays["curves"][:, 0, 0]).all()

    print(
        f"[SMOKE PASS] {EXP_ID}: 3 non-BN archs, equal ctrl < 1e-6 (param & Fisher), "
        f"Dirichlet E_U={e_u:.4f} (const={e_u_const:.1e}), Hessian/M_sigma1/CT & NPZ verified in {time.time() - t0:.2f}s"
    )


# ==============================================================================
# Full Execution (with automatic resume_last reload & optional GPU sharding)
# ==============================================================================
def run_full(
    device: torch.device,
    max_epochs: int = EPOCHS,
    num_shards: int = 1,
    shard_id: int = 0,
) -> None:
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"Invalid shard_id={shard_id} for num_shards={num_shards}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    snap_dir = RESULTS_DIR / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)

    prefix = EXP_ID if num_shards == 1 else f"{EXP_ID}_s{shard_id}"
    metrics_path = RESULTS_DIR / f"metrics_{prefix}.jsonl"
    curves_path = RESULTS_DIR / f"learning_curves_{prefix}.jsonl"
    result_name = "result.json" if num_shards == 1 else f"result_s{shard_id}.json"

    probe_epochs = sorted(set(e for e in PROBE_EPOCHS if e <= max_epochs) | {max_epochs})

    # Pre-load both fixed dataset bundles (each N=1000 balanced + fixed kNN Laplacian L_U)
    bundles: dict[str, dict[str, Any]] = {}
    laplacian_summary: dict[str, dict[str, Any]] = {}
    for ds_name in ("CIFAR100", "CIFAR10"):
        bundles[ds_name] = load_fixed_dataset_bundle(ds_name, device)
        for ds_c, lbl_name, n_cls, branch in CONDITION_SPECS:
            if ds_c != ds_name:
                continue
            cond_key = f"{ds_c}|{lbl_name}"
            info = bundles[ds_name]["labelings"][lbl_name]
            laplacian_summary[cond_key] = {
                "dataset": ds_c,
                "labeling": lbl_name,
                "branch": branch,
                "num_classes": n_cls,
                "dirichlet_energy_LU": info["dirichlet_energy_LU"],
                "knn_same_label_frac": info["knn_same_label_frac"],
            }
            print(
                f"[LAPLACIAN] {cond_key:30s} C={n_cls:4d} "
                f"E_U={info['dirichlet_energy_LU']:.4f} knn_same={info['knn_same_label_frac']:.4f}"
            )

    store = StructuredNPZStore(
        out_dir=RESULTS_DIR,
        prefix=prefix,
        axes={
            "condition": CONDITION_KEYS,
            "arch": ARCHS,
            "seed": SEEDS,
            "epoch": list(range(max_epochs + 1)),
            "probe_epoch": probe_epochs,
            "regime": PROBE_REGIMES,
            "pair_idx": list(range(N_PROBE_PAIRS)),
            "control_kind": CT_CONTROL_KINDS,
        },
        arrays_spec={
            "curves": (["condition", "arch", "seed", "epoch"], CURVE_METRICS, "float32"),
            "probes": (["condition", "arch", "seed", "probe_epoch", "regime", "pair_idx"], PROBE_METRICS, "float32"),
            "curvature": (["condition", "arch", "seed", "probe_epoch"], CURVATURE_METRICS, "float32"),
            "ct": (["condition", "arch", "seed", "probe_epoch", "control_kind"], CT_METRICS, "float32"),
            "laplacian": (["condition"], LAPLACIAN_METRICS, "float32"),
        },
        extra_meta={
            "exp_id": EXP_ID,
            "n_fixed_images": N_FIXED_IMAGES,
            "knn_k": KNN_K,
            "lr": LR,
            "momentum": MOMENTUM,
            "weight_decay": WEIGHT_DECAY,
            "train_batch_size": TRAIN_BATCH_SIZE,
            "eta_probe": ETA_PROBE,
            "max_epochs": max_epochs,
            "num_shards": num_shards,
            "shard_id": shard_id,
            "laplacian_stats": laplacian_summary,
        },
    )

    # Populate model-free Laplacian array
    for cond_key, linfo in laplacian_summary.items():
        c_idx = store.axis_index["condition"][cond_key]
        store.arrays["laplacian"][c_idx, :] = [
            float(linfo["num_classes"]),
            float(linfo["dirichlet_energy_LU"]),
            float(linfo["knn_same_label_frac"]),
        ]

    all_jobs: list[tuple[str, str, int, str, str, int]] = [
        (ds_name, lbl_name, n_cls, branch, arch, seed)
        for ds_name, lbl_name, n_cls, branch in CONDITION_SPECS
        for arch in ARCHS
        for seed in SEEDS
    ]
    my_jobs = [job for idx, job in enumerate(all_jobs) if idx % num_shards == shard_id]
    print(f"[PLAN] {EXP_ID} shard {shard_id}/{num_shards}: {len(my_jobs)}/{len(all_jobs)} runs (epochs={max_epochs})")

    result_runs: list[dict[str, Any]] = []
    max_equal_param = 0.0
    max_equal_fisher = 0.0

    for ds_name, lbl_name, n_cls, branch, arch, seed in my_jobs:
        cond_key = f"{ds_name}|{lbl_name}"
        run_key = f"{cond_key}|{arch}|s{seed}"
        safe_key = run_key.replace("|", "_")

        c_idx = store.axis_index["condition"][cond_key]
        arch_idx = store.axis_index["arch"][arch]
        seed_idx = store.axis_index["seed"][seed]

        bundle = bundles[ds_name]
        x_tr: torch.Tensor = bundle["x_tr"]
        x_te: torch.Tensor = bundle["x_te"]
        graph: dict[str, Any] = bundle["graph"]
        lbl_info = bundle["labelings"][lbl_name]
        y_tr: torch.Tensor = lbl_info["y_tr"]
        y_te: torch.Tensor | None = lbl_info["y_te"]
        e_u = float(lbl_info["dirichlet_energy_LU"])
        knn_same = float(lbl_info["knn_same_label_frac"])

        in_ch, h, w = x_tr.shape[1], x_tr.shape[2], x_tr.shape[3]
        resume_path = RESULTS_DIR / f"resume_last_{safe_key}.pt"

        set_seed(seed)
        model = build_model(arch, in_ch, h, w, n_cls, smoke=False).to(device)
        opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)

        start_ep = 0
        if resume_path.is_file():
            ckpt = torch.load(resume_path, map_location=device)
            model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            start_ep = int(ckpt["epoch"]) + 1
            print(f"[RESUME] {run_key} from epoch {start_ep} (target {max_epochs})")

        # Deterministic loader & fixed label-agnostic geometric probe index pairs
        dl_gen = torch.Generator(device="cpu").manual_seed(142000 + seed)
        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=TRAIN_BATCH_SIZE, shuffle=True, generator=dl_gen)
        probe_idx_pairs = build_geometric_probe_pairs(graph, n_pairs=N_PROBE_PAIRS, seed=seed)

        x_fisher_eval = x_tr[:FISHER_EVAL_SIZE]
        x_hess_sub, y_hess_sub = x_tr[:HESSIAN_SUBSET_SIZE], y_tr[:HESSIAN_SUBSET_SIZE]
        x_ch_sub, y_ch_sub = x_tr[:CROSS_HESSIAN_BATCH_SIZE], y_tr[:CROSS_HESSIAN_BATCH_SIZE]

        run_curves: list[dict[str, Any]] = []
        last_good_state: dict[str, Any] | None = None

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
            tr_ce, tr_acc, tr_p10 = eval_split(model, x_tr, y_tr)
            if y_te is not None:
                te_ce, te_acc, _ = eval_split(model, x_te, y_te)
            else:
                te_ce, te_acc = float("nan"), float("nan")

            diverged = not math.isfinite(tr_ce) or (y_te is not None and not math.isfinite(te_ce))
            if not diverged:
                last_good_state = {
                    "epoch": ep,
                    "model": copy.deepcopy(model.state_dict()),
                    "optimizer": copy.deepcopy(opt.state_dict()),
                }

            c_rec = {
                "exp_id": EXP_ID,
                "run_key": run_key,
                "dataset": ds_name,
                "labeling": lbl_name,
                "branch": branch,
                "num_classes": n_cls,
                "dirichlet_energy_LU": e_u,
                "knn_same_label_frac": knn_same,
                "arch": arch,
                "lr": LR,
                "wd": WEIGHT_DECAY,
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
            }
            run_curves.append(c_rec)
            with curves_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(_sanitize_for_json(c_rec)) + "\n")
            store.arrays["curves"][c_idx, arch_idx, seed_idx, ep, :] = [
                tr_ce, tr_acc, te_ce, te_acc, tr_p10, rel_step, w_norm, grad_norm_val,
            ]

            if ep in probe_epochs and not diverged:
                _save_fp16_snapshot(model, snap_dir / f"{safe_key}_ep{ep:05d}.pt")
                pe_idx = store.axis_index["probe_epoch"][ep]
                model.eval()

                # Curvature & Cross-Hessian
                lam_max = estimate_hessian_lambda_max(model, x_hess_sub, y_hess_sub, n_iters=HESSIAN_POWER_ITERS, seed=142 + seed)
                eos_ratio = (LR * lam_max / 2.0) if math.isfinite(lam_max) else float("nan")
                m_sig1 = estimate_cross_hessian_sigma1(
                    model, x_ch_sub, y_ch_sub, lanczos_steps=CROSS_HESSIAN_LANCZOS_STEPS, seed=142 + seed
                )
                store.arrays["curvature"][c_idx, arch_idx, seed_idx, pe_idx, :] = [lam_max, eos_ratio, m_sig1]

                # Right Panel: Empirical Pairwise Cancellation Tension (aligned vs unaligned_ctrl)
                ct_stats = probe_model_ct(model.state_dict())
                for ck in CT_CONTROL_KINDS:
                    ck_idx = store.axis_index["control_kind"][ck]
                    store.arrays["ct"][c_idx, arch_idx, seed_idx, pe_idx, ck_idx, :] = [
                        ct_stats[ck][m_name] for m_name in CT_METRICS
                    ]

                # Hinge: Label-agnostic geometric pointwise (b_probe=1) two-step commutator probes
                reg_means: dict[str, dict[str, float]] = {}
                for reg in PROBE_REGIMES:
                    reg_idx = store.axis_index["regime"][reg]
                    reg_accum: dict[str, list[float]] = {k: [] for k in PROBE_METRICS}
                    for pidx, (ia, ib) in enumerate(probe_idx_pairs[reg]):
                        b1 = (x_tr[ia : ia + 1], y_tr[ia : ia + 1])
                        b2 = (x_tr[ib : ib + 1], y_tr[ib : ib + 1])
                        pr = probe_pair(model, b1, b2, eta=ETA_PROBE, x_eval=x_fisher_eval)
                        if reg == "equal":
                            max_equal_param = max(max_equal_param, pr["C_param_norm"])
                            max_equal_fisher = max(max_equal_fisher, pr["C_fisher_norm"])
                        store.arrays["probes"][c_idx, arch_idx, seed_idx, pe_idx, reg_idx, pidx, :] = [
                            pr[k] for k in PROBE_METRICS
                        ]
                        for k in PROBE_METRICS:
                            reg_accum[k].append(pr[k])
                    reg_means[reg] = {k: float(np.nanmean(v)) for k, v in reg_accum.items()}

                # Write concise probe-epoch summary record to metrics JSONL
                m_rec = {
                    "exp_id": EXP_ID,
                    "run_key": run_key,
                    "dataset": ds_name,
                    "labeling": lbl_name,
                    "branch": branch,
                    "num_classes": n_cls,
                    "dirichlet_energy_LU": e_u,
                    "knn_same_label_frac": knn_same,
                    "arch": arch,
                    "lr": LR,
                    "seed": seed,
                    "epoch": ep,
                    "eta_probe": ETA_PROBE,
                    "hessian_lambda_max": lam_max,
                    "eos_ratio": eos_ratio,
                    "M_sigma1": m_sig1,
                    "ct_aligned": ct_stats["aligned"],
                    "ct_unaligned_ctrl": ct_stats["unaligned_ctrl"],
                    "commutator_means": reg_means,
                }
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(_sanitize_for_json(m_rec)) + "\n")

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
                    "dataset": ds_name,
                    "labeling": lbl_name,
                    "branch": branch,
                    "num_classes": n_cls,
                    "dirichlet_energy_LU": e_u,
                    "knn_same_label_frac": knn_same,
                    "arch": arch,
                    "lr": LR,
                    "seed": seed,
                    "final_epoch": fin["epoch"],
                    "final_train_acc": fin["train_acc"],
                    "final_test_acc": fin["test_acc"],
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
                }
            )
            te_str = f"{fin['test_acc']:.3f}" if math.isfinite(fin["test_acc"]) else "NaN"
            print(
                f"[DONE] {run_key} ep={fin['epoch']} "
                f"train_acc={fin['train_acc']:.3f} test_acc={te_str} E_U={e_u:.3f}"
            )

    summary = {
        "exp_id": EXP_ID,
        "max_epochs": max_epochs,
        "num_shards": num_shards,
        "shard_id": shard_id,
        "n_runs": len(result_runs),
        "max_equal_ctrl_C_param_norm": max_equal_param,
        "max_equal_ctrl_C_fisher_norm": max_equal_fisher,
        "equal_control_pass": (max_equal_param < 1e-6) and (max_equal_fisher < 1e-6),
        "laplacian_stats": laplacian_summary,
        "runs": result_runs,
    }
    (RESULTS_DIR / result_name).write_text(json.dumps(_sanitize_for_json(summary), indent=2), encoding="utf-8")
    print(
        f"[COMPLETE] {EXP_ID} (shard {shard_id}/{num_shards}): {len(result_runs)} runs, "
        f"max_equal_param={max_equal_param:.2e}, max_equal_fisher={max_equal_fisher:.2e}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="exp142: Fixed U(x) Laplacian Hierarchy 1.1 <- 2 -> 1.2")
    parser.add_argument("--smoke-only", action="store_true", help="Run built-in coprime-prime self-test only and exit.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Target total epoch (auto-resumes from resume_last_*.pt).")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel shards across GPUs.")
    parser.add_argument("--shard-id", type=int, default=0, help="Zero-based shard index.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_smoke(device)
    if not args.smoke_only:
        run_full(device, max_epochs=args.epochs, num_shards=args.num_shards, shard_id=args.shard_id)


if __name__ == "__main__":
    main()
