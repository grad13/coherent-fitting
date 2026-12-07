#!/usr/bin/env python3
"""exp138: Single-example (|B|=1) vs. Mini-batch (|B|=64) Two-Step Commutator Probe.

Compares exact pointwise two-example commutators C(x1, x2) against standard mini-batch
commutators C(B1, B2) across 3 sample-additive (non-BN) architectures (CNN, FNN, ViT),
4 datasets (CIFAR10, CIFAR100, FashionMNIST, MNIST), and pure SGD locked to its single
exp136-optimal (lr, wd) per (dataset, arch) (60 runs x 200 epochs).

Protocol compliance (2026-12-06):
- Unconditionally runs built-in coprime-prime run_smoke() self-test before full execution
  (no FAST_SMOKE toggle; smoke artifacts are discarded in a temporary directory).
- Fixed 2*x - 1 input scaling (no global dataset mean/std statistics).
- Four clean regimes only: equal (B1 = B2 exact control), intra (same class),
  inter (different classes), rand (same image pair with uniform random labels).
- Saves StructuredNPZStore (exp138_data.npz + exp138_meta.json), JSONL logs
  (metrics_exp138.jsonl, learning_curves_exp138.jsonl), result.json (with embedded
  per-epoch learning curves), and resume_last.pt.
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
from collections import defaultdict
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
# Focused Experiment Matrix (60 runs total: 3 archs x 4 datasets x 1 opt x 5 seeds)
# ==============================================================================
EXP_ID = "exp138"
ARCHS = ["CNN", "FNN", "ViT"]
DATASETS = ["CIFAR10", "CIFAR100", "FashionMNIST", "MNIST"]
OPTIMIZERS = ["SGD"]
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 200
TRAIN_BATCH_SIZE = 128

# Exact exp136-best pure-SGD (lr, wd) per (dataset, arch)
OPT_TABLE: dict[tuple[str, str, str], tuple[float, float]] = {
    ("CIFAR10", "CNN", "SGD"): (0.1, 1e-4),
    ("CIFAR10", "FNN", "SGD"): (0.1, 1e-4),
    ("CIFAR10", "ViT", "SGD"): (0.3, 0.0),
    ("CIFAR100", "CNN", "SGD"): (0.1, 1e-4),
    ("CIFAR100", "FNN", "SGD"): (0.03, 1e-4),
    ("CIFAR100", "ViT", "SGD"): (0.03, 1e-4),
    ("FashionMNIST", "CNN", "SGD"): (0.03, 1e-4),
    ("FashionMNIST", "FNN", "SGD"): (0.01, 1e-4),
    ("FashionMNIST", "ViT", "SGD"): (0.3, 0.0),
    ("MNIST", "CNN", "SGD"): (0.1, 1e-4),
    ("MNIST", "FNN", "SGD"): (0.03, 1e-4),
    ("MNIST", "ViT", "SGD"): (0.3, 1e-4),
}


def build_optimizer(opt_name: str, params: Any, lr: float, wd: float) -> torch.optim.Optimizer:
    if opt_name == "SGD":
        return torch.optim.SGD(params, lr=lr, momentum=0.0, weight_decay=wd)
    if opt_name == "SGDM":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    if opt_name == "AdamW":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    raise ValueError(f"Unknown optimizer: {opt_name}")

PROBE_EPOCHS = [0, 1, 2, 5, 10, 20, 40, 70, 100, 150, 200]
PROBE_BATCH_SIZES = [1, 64]
REGIMES = ["equal", "intra", "inter", "rand"]
N_PROBE_PAIRS = 24
ETA_PROBE = 0.01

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


# ==============================================================================
# Strictly Sample-Additive (Non-BN) Architectures Supporting Batch Size = 1
# ==============================================================================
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


class PlainFNN(nn.Module):
    def __init__(self, in_ch: int, h: int, w: int, num_classes: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch * h * w, hidden),
            nn.ReLU(inplace=False),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=False),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleViT(nn.Module):
    def __init__(
        self, in_ch: int, h: int, w: int, num_classes: int, dim: int = 96, depth: int = 3, heads: int = 4, patch: int = 4,
    ) -> None:
        super().__init__()
        ph = min(patch, h)
        pw = min(patch, w)
        nh, nw = max(1, h // ph), max(1, w // pw)
        self.nh, self.nw = nh, nw
        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=(ph, pw), stride=(ph, pw))
        self.pos = nn.Parameter(torch.zeros(1, nh * nw, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        enc = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 2,
            dropout=0.0, activation="relu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=depth)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = self.patch_embed(x).flatten(2).transpose(1, 2)
        t = t + self.pos[:, : t.size(1), :]
        t = self.encoder(t)
        return self.head(self.norm(t.mean(dim=1)))


class GNBasicBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1, groups: int = 8) -> None:
        super().__init__()
        g = min(groups, out_c)
        while out_c % g != 0 and g > 1:
            g -= 1
        self.conv1 = nn.Conv2d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(g, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, 3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(g, out_c)
        self.short = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, stride=stride, bias=False), nn.GroupNorm(g, out_c))
            if (stride != 1 or in_c != out_c)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.gn1(self.conv1(x)), inplace=False)
        h = self.gn2(self.conv2(h))
        return F.relu(h + self.short(x), inplace=False)


class ResNet18GN(nn.Module):
    def __init__(self, in_ch: int, h: int, w: int, num_classes: int, base: int = 32) -> None:
        super().__init__()
        g0 = min(8, base)
        while base % g0 != 0 and g0 > 1:
            g0 -= 1
        self.stem = nn.Sequential(nn.Conv2d(in_ch, base, 3, padding=1, bias=False), nn.GroupNorm(g0, base), nn.ReLU(inplace=False))
        self.l1 = nn.Sequential(GNBasicBlock(base, base, 1), GNBasicBlock(base, base, 1))
        self.l2 = nn.Sequential(GNBasicBlock(base, base * 2, 2), GNBasicBlock(base * 2, base * 2, 1))
        self.l3 = nn.Sequential(GNBasicBlock(base * 2, base * 4, 2), GNBasicBlock(base * 4, base * 4, 1))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(), nn.Linear(base * 4, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.l3(self.l2(self.l1(self.stem(x)))))


def build_model(arch: str, in_ch: int, h: int, w: int, num_classes: int, smoke: bool = False) -> nn.Module:
    if arch == "CNN":
        return PlainCNN(in_ch, h, w, num_classes, width=13 if smoke else 48)
    if arch == "FNN":
        return PlainFNN(in_ch, h, w, num_classes, hidden=13 if smoke else 256)
    if arch == "ViT":
        return SimpleViT(in_ch, h, w, num_classes, dim=16 if smoke else 96, depth=1 if smoke else 3, heads=2 if smoke else 4, patch=2 if smoke else 4)
    if arch == "ResNet18_GN":
        return ResNet18GN(in_ch, h, w, num_classes, base=8 if smoke else 32)
    raise ValueError(f"Unknown arch: {arch}")


# ==============================================================================
# Data Loading (Fixed 2*x - 1 Scaling, Zero Global Statistics)
# ==============================================================================
def load_dataset_tensors(ds_name: str, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    import torchvision
    import torchvision.transforms as T

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tf = T.Compose([T.ToTensor(), T.Lambda(lambda t: 2.0 * t - 1.0)])
    ds_map = {
        "CIFAR10": (torchvision.datasets.CIFAR10, 10),
        "CIFAR100": (torchvision.datasets.CIFAR100, 100),
        "FashionMNIST": (torchvision.datasets.FashionMNIST, 10),
        "MNIST": (torchvision.datasets.MNIST, 10),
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
    x_tr: torch.Tensor, y_tr: torch.Tensor, num_classes: int, b_probe: int, n_pairs: int, seed: int,
) -> dict[str, list[tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]]]:
    rng = random.Random(13800 + seed * 97 + b_probe * 13)
    by_class = {c: (y_tr == c).nonzero(as_tuple=False).reshape(-1).tolist() for c in range(num_classes)}
    valid = [c for c, idxs in by_class.items() if len(idxs) >= 2]

    def _draw(c: int, k: int) -> list[int]:
        pool = by_class[c]
        return rng.sample(pool, k) if len(pool) >= k else [rng.choice(pool) for _ in range(k)]

    out: dict[str, list[Any]] = {r: [] for r in REGIMES}
    for k in range(n_pairs):
        # equal: B1 = B2
        c0 = rng.choice(valid)
        i0 = _draw(c0, b_probe)
        b_eq = (x_tr[i0], y_tr[i0])
        out["equal"].append((b_eq, b_eq))

        # intra: same class, disjoint samples where possible
        c1 = rng.choice(valid)
        pool1 = by_class[c1]
        if len(pool1) >= 2 * b_probe:
            i1 = rng.sample(pool1, 2 * b_probe)
            out["intra"].append(((x_tr[i1[:b_probe]], y_tr[i1[:b_probe]]), (x_tr[i1[b_probe:]], y_tr[i1[b_probe:]])))
        else:
            out["intra"].append(((x_tr[_draw(c1, b_probe)], y_tr[_draw(c1, b_probe)]), (x_tr[_draw(c1, b_probe)], y_tr[_draw(c1, b_probe)])))

        # inter: two distinct classes
        ca, cb = rng.sample(valid, 2)
        ia, ib = _draw(ca, b_probe), _draw(cb, b_probe)
        ba, bb = (x_tr[ia], y_tr[ia]), (x_tr[ib], y_tr[ib])
        out["inter"].append((ba, bb))

        # rand: same images as inter, uniform random labels
        g_rand = torch.Generator(device="cpu").manual_seed(13899 + seed * 1000 + b_probe * 31 + k)
        yr1 = torch.randint(0, num_classes, (b_probe,), generator=g_rand, dtype=torch.long).to(x_tr.device)
        yr2 = torch.randint(0, num_classes, (b_probe,), generator=g_rand, dtype=torch.long).to(x_tr.device)
        out["rand"].append(((ba[0], yr1), (bb[0], yr2)))

    return out


# ==============================================================================
# Exact Two-Step Commutator & Gradient Alignment Probe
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
    p10 = float(torch.quantile(all_m, 0.10).item())
    return total_ce / n, total_ok / n, p10


# ==============================================================================
# Mandatory Coprime-Prime Built-In Self-Test (runs unconditionally before full)
# ==============================================================================
def run_smoke(device: torch.device) -> None:
    t0 = time.time()
    set_seed(138)
    # Coprime prime dimensions: C=3, H=7, W=11, N_tr=13, N_te=7, batch=5, num_classes=5
    c_in, h, w, n_tr, n_te, n_cls = 3, 7, 11, 13, 7, 5
    x_tr = 2.0 * torch.rand(n_tr, c_in, h, w, device=device) - 1.0
    y_tr = torch.arange(n_tr, device=device) % n_cls
    x_te = 2.0 * torch.rand(n_te, c_in, h, w, device=device) - 1.0
    y_te = torch.arange(n_te, device=device) % n_cls

    with tempfile.TemporaryDirectory() as tmpdir:
        for i_arch, arch in enumerate(ARCHS):
            m = build_model(arch, c_in, h, w, n_cls, smoke=True).to(device)
            opt_name = OPTIMIZERS[i_arch % len(OPTIMIZERS)]
            opt = build_optimizer(opt_name, m.parameters(), lr=1e-3 if opt_name == "AdamW" else 0.03, wd=1e-4)
            # 1 training step
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(x_tr[:5]), y_tr[:5])
            loss.backward()
            opt.step()
            # Probe b_probe=1 and b_probe=5, verify equal control < 1e-6
            for bp in (1, 5):
                pairs = build_probe_pairs(x_tr, y_tr, n_cls, bp, n_pairs=2, seed=0)
                eq_res = probe_pair(m, pairs["equal"][0][0], pairs["equal"][0][1], eta=0.01, x_eval=x_te[:5])
                assert eq_res["C_param_norm"] < 1e-6, f"Smoke equal control failed on {arch} bp={bp}: {eq_res}"
                assert eq_res["C_fisher_norm"] < 1e-6, f"Smoke Fisher equal control failed on {arch} bp={bp}: {eq_res}"
                assert abs(eq_res["disp_cos_d12_d21"] - 1.0) < 1e-5, f"Smoke equal cos failed on {arch}: {eq_res}"
                assert abs(eq_res["fisher_disp_cos"] - 1.0) < 1e-5, f"Smoke Fisher cos failed on {arch}: {eq_res}"
                _ = probe_pair(m, pairs["inter"][0][0], pairs["inter"][0][1], eta=0.01, x_eval=x_te[:5])
            ce, acc, p10 = eval_split(m, x_te, y_te)
            assert math.isfinite(ce) and 0.0 <= acc <= 1.0 and math.isfinite(p10)
        # Verify StructuredNPZStore write/read in temp dir
        st = StructuredNPZStore(
            out_dir=tmpdir,
            prefix="smoke_exp138",
            axes={"arch": ARCHS, "epoch": [0, 1]},
            arrays_spec={"curves": (["arch", "epoch"], ["train_acc", "test_acc"], "float32")},
        )
        st.arrays["curves"][0, 0, :] = [0.2, 0.2]
        st.save()
        assert (Path(tmpdir) / "smoke_exp138_data.npz").is_file()

    print(f"[SMOKE PASS] All {len(ARCHS)} non-BN architectures (b_probe=1 & 5), equal control < 1e-6, NPZ store verified in {time.time() - t0:.2f}s")


# ==============================================================================
# Full Execution (with automatic resume_last reload & fp16 milestone snapshots)
# ==============================================================================
def _save_fp16_snapshot(model: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd16 = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save(sd16, tmp)
    os.replace(tmp, path)


def run_full(device: torch.device, max_epochs: int = EPOCHS) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    snap_dir = RESULTS_DIR / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / f"metrics_{EXP_ID}.jsonl"
    curves_path = RESULTS_DIR / f"learning_curves_{EXP_ID}.jsonl"

    probe_epochs = sorted(set(e for e in PROBE_EPOCHS if e <= max_epochs) | {max_epochs})
    curve_metrics = ["train_ce", "train_acc", "test_ce", "test_acc", "margin_p10", "rel_step_norm", "weight_norm", "grad_norm"]
    probe_metrics = [
        "disp_cos_d12_d21", "grad_cos_g1_g2", "fisher_disp_cos",
        "C_param_raw", "C_param_norm", "C_fisher_raw", "C_fisher_norm",
        "fsHHd_curl_norm", "g1_norm", "g2_norm",
    ]

    store = StructuredNPZStore(
        out_dir=RESULTS_DIR,
        prefix=EXP_ID,
        axes={
            "dataset": DATASETS,
            "arch": ARCHS,
            "optimizer": OPTIMIZERS,
            "seed": SEEDS,
            "epoch": list(range(max_epochs + 1)),
            "probe_epoch": probe_epochs,
            "b_probe": PROBE_BATCH_SIZES,
            "regime": REGIMES,
            "pair_idx": list(range(N_PROBE_PAIRS)),
        },
        arrays_spec={
            "curves": (["dataset", "arch", "optimizer", "seed", "epoch"], curve_metrics, "float32"),
            "probes": (["dataset", "arch", "optimizer", "seed", "probe_epoch", "b_probe", "regime", "pair_idx"], probe_metrics, "float32"),
        },
        extra_meta={"exp_id": EXP_ID, "eta_probe": ETA_PROBE, "max_epochs": max_epochs, "opt_table": {f"{d}|{a}|{o}": {"lr": lr, "wd": wd} for (d, a, o), (lr, wd) in OPT_TABLE.items()}},
    )

    result_runs: list[dict[str, Any]] = []
    max_equal_ctrl = 0.0

    for ds_name in DATASETS:
        x_tr, y_tr, x_te, y_te, num_classes = load_dataset_tensors(ds_name, device)
        in_ch, h, w = x_tr.shape[1], x_tr.shape[2], x_tr.shape[3]
        ds_idx = store.axis_index["dataset"][ds_name]

        for arch in ARCHS:
            arch_idx = store.axis_index["arch"][arch]
            for opt_name in OPTIMIZERS:
                opt_idx = store.axis_index["optimizer"][opt_name]
                lr, wd = OPT_TABLE[(ds_name, arch, opt_name)]
                for seed in SEEDS:
                    seed_idx = store.axis_index["seed"][seed]
                    run_key = f"{ds_name}|{arch}|{opt_name}|s{seed}"
                    safe_key = run_key.replace("|", "_")
                    resume_path = RESULTS_DIR / f"resume_last_{safe_key}.pt"
                    set_seed(seed)

                    model = build_model(arch, in_ch, h, w, num_classes, smoke=False).to(device)
                    opt = build_optimizer(opt_name, model.parameters(), lr=lr, wd=wd)
                    start_ep = 0
                    if resume_path.is_file():
                        ckpt = torch.load(resume_path, map_location=device)
                        model.load_state_dict(ckpt["model"])
                        opt.load_state_dict(ckpt["optimizer"])
                        start_ep = int(ckpt["epoch"]) + 1
                        print(f"[RESUME] {run_key} from epoch {start_ep} (target {max_epochs})")

                    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=TRAIN_BATCH_SIZE, shuffle=True)
                    probe_sets = {bp: build_probe_pairs(x_tr, y_tr, num_classes, bp, N_PROBE_PAIRS, seed) for bp in PROBE_BATCH_SIZES}
                    x_fisher_eval = x_te[:128]

                    run_curves: list[dict[str, Any]] = []
                    last_good_state: dict[str, Any] | None = None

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
                                g_norms.append(float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters() if p.grad is not None)).item()))
                                opt.step()
                            w_after = _flat_params(model)
                            step_norm_val = float((w_after - w_before).norm().item())
                            grad_norm_val = float(np.mean(g_norms)) if g_norms else 0.0

                        w_norm = float(_flat_params(model).norm().item())
                        rel_step = step_norm_val / max(w_norm, 1e-12)
                        tr_ce, tr_acc, tr_p10 = eval_split(model, x_tr, y_tr)
                        te_ce, te_acc, _ = eval_split(model, x_te, y_te)
                        diverged = not (math.isfinite(tr_ce) and math.isfinite(te_ce))
                        if not diverged:
                            last_good_state = {"epoch": ep, "model": copy.deepcopy(model.state_dict()), "optimizer": copy.deepcopy(opt.state_dict())}

                        c_rec = {
                            "exp_id": EXP_ID, "run_key": run_key, "dataset": ds_name, "arch": arch,
                            "optimizer": opt_name, "lr": lr, "wd": wd, "seed": seed, "epoch": ep,
                            "train_ce": tr_ce, "train_acc": tr_acc, "test_ce": te_ce, "test_acc": te_acc,
                            "margin_p10": tr_p10, "rel_step_norm": rel_step, "weight_norm": w_norm,
                            "grad_norm": grad_norm_val, "diverged": diverged,
                        }
                        run_curves.append(c_rec)
                        with curves_path.open("a", encoding="utf-8") as cf:
                            cf.write(json.dumps(c_rec) + "\n")
                        store.arrays["curves"][ds_idx, arch_idx, opt_idx, seed_idx, ep, :] = [
                            tr_ce, tr_acc, te_ce, te_acc, tr_p10, rel_step, w_norm, grad_norm_val,
                        ]

                        if ep in probe_epochs and not diverged:
                            _save_fp16_snapshot(model, snap_dir / f"{safe_key}_ep{ep:05d}.pt")
                            pe_idx = store.axis_index["probe_epoch"][ep]
                            model.eval()
                            for bp in PROBE_BATCH_SIZES:
                                bp_idx = store.axis_index["b_probe"][bp]
                                for reg in REGIMES:
                                    reg_idx = store.axis_index["regime"][reg]
                                    for pidx, (b1, b2) in enumerate(probe_sets[bp][reg]):
                                        pr = probe_pair(model, b1, b2, eta=ETA_PROBE, x_eval=x_fisher_eval)
                                        if reg == "equal":
                                            max_equal_ctrl = max(max_equal_ctrl, pr["C_param_norm"])
                                        m_rec = {
                                            "exp_id": EXP_ID, "run_key": run_key, "dataset": ds_name, "arch": arch,
                                            "optimizer": opt_name, "lr": lr, "seed": seed, "epoch": ep,
                                            "b_probe": bp, "regime": reg, "pair_idx": pidx, "eta_probe": ETA_PROBE,
                                            **pr,
                                        }
                                        with metrics_path.open("a", encoding="utf-8") as mf:
                                            mf.write(json.dumps(m_rec) + "\n")
                                        store.arrays["probes"][ds_idx, arch_idx, opt_idx, seed_idx, pe_idx, bp_idx, reg_idx, pidx, :] = [
                                            pr[k] for k in probe_metrics
                                        ]

                    if last_good_state is not None:
                        tmp_res = resume_path.with_suffix(".tmp")
                        torch.save(last_good_state, tmp_res)
                        os.replace(tmp_res, resume_path)
                    store.save()
                    if run_curves:
                        result_runs.append({
                            "run_key": run_key, "dataset": ds_name, "arch": arch, "optimizer": opt_name, "lr": lr, "seed": seed,
                            "final_epoch": run_curves[-1]["epoch"],
                            "final_train_acc": run_curves[-1]["train_acc"], "final_test_acc": run_curves[-1]["test_acc"],
                            "learning_curves": [{"epoch": r["epoch"], "train_ce": r["train_ce"], "test_ce": r["test_ce"], "train_acc": r["train_acc"], "test_acc": r["test_acc"]} for r in run_curves],
                        })
                        print(f"[DONE] {run_key} ep={run_curves[-1]['epoch']} train_acc={run_curves[-1]['train_acc']:.3f} test_acc={run_curves[-1]['test_acc']:.3f}")

    summary = {
        "exp_id": EXP_ID,
        "max_epochs": max_epochs,
        "n_runs": len(result_runs),
        "max_equal_ctrl_C_param_norm": max_equal_ctrl,
        "equal_control_pass": max_equal_ctrl < 1e-6,
        "runs": result_runs,
    }
    (RESULTS_DIR / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[COMPLETE] {EXP_ID}: {len(result_runs)} runs, max_equal_ctrl={max_equal_ctrl:.2e}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-only", action="store_true", help="Run built-in coprime-prime self-test only and exit.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Target total epoch (auto-resumes from resume_last_*.pt if present).")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_smoke(device)
    if not args.smoke_only:
        run_full(device, max_epochs=args.epochs)


if __name__ == "__main__":
    main()
