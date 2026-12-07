#!/usr/bin/env python3
"""exp136: Cross-Arch/Data/Opt Baseline, Snapshots, Holonomy, EoS, and Cross-Hessian (6-GPU Shardable)."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import tempfile
import time
from datetime import datetime, timezone

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T

# ==============================================================================
# exp136: Unified Cross-Experiment Baseline + Rich Diagnostics + Snapshots
#   - 4 Standard Models (NO GroupNorm, NO custom hacks):
#       FNN      : 4-hidden-layer ReLU MLP (width=512)
#       CNN      : Plain VGG-style ConvNet (NO residual connections, NO norm)
#       ResNet18 : Standard CIFAR ResNet-18 (standard BatchNorm2d)
#       ViT      : Standard CIFAR Vision Transformer (LayerNorm + ReLU FFN)
#   - 4 Datasets (fixed 2*x - 1 scaling, ZERO global dataset statistics):
#       CIFAR10, FashionMNIST, MNIST, CIFAR100
#   - 3 Optimizers x 5 LRs x 2 WDs (constant LR, zero per-run LR hacks):
#       SGD  (momentum=0.0): lr in {0.003, 0.01, 0.03, 0.1, 0.3}
#       SGDM (momentum=0.9): lr in {0.003, 0.01, 0.03, 0.1, 0.3}
#       AdamW              : lr in {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}
#       wd in {0.0, 1e-4}
#   - Snapshot & Probe Schedule: epochs {0, 1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40}
#   - Sharding: --num-shards 6 --shard-id 0..5 for balanced 6-GPU parallel execution.
#   - Unconditional pre-flight pairwise-coprime run_smoke() at start of main().
# ==============================================================================


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="exp136: Cross-Arch/Data/Opt Baseline, Snapshots & Holonomy/EoS/M")
    p.add_argument("--out-dir", type=str, default="results", help="Output directory")
    p.add_argument("--datasets", type=str, default="CIFAR10,FashionMNIST,MNIST,CIFAR100")
    p.add_argument("--archs", type=str, default="FNN,CNN,ResNet18,ViT")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--start-epoch", type=int, default=0, help="Resume start epoch when extending from saved snapshots")
    p.add_argument("--resume-snapshot-dir", type=str, default="", help="Path to snapshots/ dir containing <run_key>/epXX.pt or resume_last.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1, help="Total parallel shards (e.g. 6 for 6 Colab GPUs)")
    p.add_argument("--shard-id", type=int, default=0, help="0-indexed shard ID in [0, num_shards)")
    p.add_argument("--no-snapshots", action="store_true", help="Disable fp16 weight snapshots if disk constrained")
    return p.parse_args()


ARGS = _parse_args()
EXP_ID = "exp136"
EXP_SLUG = "exp136-diptych-cross-arch-data-opt-baseline-and-holonomy"
RESULTS_DIR = ARGS.out_dir
SNAP_DIR = os.path.join(RESULTS_DIR, "snapshots")
TRAJ_PATH = os.path.join(RESULTS_DIR, f"example_trajectories_{EXP_ID}_s{ARGS.shard_id}.npz")
CKPT_PATH = os.path.join(RESULTS_DIR, f"checkpoints_{EXP_ID}_s{ARGS.shard_id}.jsonl")
DRIVE_RESULTS_DIR = os.environ.get("DRIVE_RESULTS_DIR", "").strip()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

N_TRAIN = 16384
N_TEST = 4096
N_TRAJ_SUBSET = 2048
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 512
EPOCHS = int(ARGS.epochs)
SEED = int(ARGS.seed)
SAVE_SNAPSHOTS = not bool(ARGS.no_snapshots)

# Dense early snapshots/probes (0..5) + every 5 epochs thereafter
PROBE_EPOCHS = {0, 1, 2, 3, 4, 5} | set(range(10, EPOCHS + 1, 5)) | {EPOCHS}

B_PROBE = 32
B_EVAL = 32
B_DIAG = 16
N_PAIRS_PER_SETTING = 3
ETA_PROBE = 0.05

SELECTED_DATASETS = [s.strip() for s in ARGS.datasets.split(",") if s.strip()]
SELECTED_ARCHS = [s.strip() for s in ARGS.archs.split(",") if s.strip()]

DATASET_SPECS = {
    "CIFAR10": {"in_ch": 3, "h": 32, "w": 32, "num_classes": 10},
    "FashionMNIST": {"in_ch": 1, "h": 28, "w": 28, "num_classes": 10},
    "MNIST": {"in_ch": 1, "h": 28, "w": 28, "num_classes": 10},
    "CIFAR100": {"in_ch": 3, "h": 32, "w": 32, "num_classes": 100},
}

OPT_LR_GRID = [
    ("SGD", [0.003, 0.01, 0.03, 0.1, 0.3]),
    ("SGDM", [0.003, 0.01, 0.03, 0.1, 0.3]),
    ("AdamW", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]),
]
WD_GRID = [0.0, 1e-4]

CIFAR10_VEHICLES = [0, 1, 8, 9]
CIFAR10_ANIMALS = [2, 3, 4, 5, 6, 7]

SETTINGS = [
    "S0_identical_control",
    "S1_same_class",
    "S2_diff_class",
    "S3_cross_superclass_or_far",
    "S4_random_label_control",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _sync_tree_to_drive() -> None:
    if not DRIVE_RESULTS_DIR:
        return
    try:
        for root, _, files in os.walk(RESULTS_DIR):
            rel = os.path.relpath(root, RESULTS_DIR)
            dst_root = DRIVE_RESULTS_DIR if rel == "." else os.path.join(DRIVE_RESULTS_DIR, rel)
            os.makedirs(dst_root, exist_ok=True)
            for fname in files:
                src = os.path.join(root, fname)
                dst = os.path.join(dst_root, fname)
                if (not os.path.isfile(dst)) or os.path.getmtime(src) > os.path.getmtime(dst) + 1.0:
                    shutil.copy2(src, dst)
    except Exception as exc:
        print(f"[drive-sync warning] {exc}")


def _restore_from_drive() -> None:
    if not DRIVE_RESULTS_DIR:
        return
    ckpt_name = os.path.basename(CKPT_PATH)
    for cand_dir in (os.path.join(DRIVE_RESULTS_DIR, "results"), DRIVE_RESULTS_DIR):
        src = os.path.join(cand_dir, ckpt_name)
        if os.path.isfile(src) and (not os.path.isfile(CKPT_PATH) or os.path.getsize(src) > os.path.getsize(CKPT_PATH)):
            os.makedirs(RESULTS_DIR, exist_ok=True)
            shutil.copy2(src, CKPT_PATH)


def load_resume_checkpoint() -> tuple[list, list, set]:
    _restore_from_drive()
    metrics, curves, done_keys = [], [], set()
    if not os.path.isfile(CKPT_PATH):
        return metrics, curves, done_keys
    with open(CKPT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = rec.get("_kind")
            if kind == "metric":
                rec.pop("_kind", None)
                metrics.append(rec)
            elif kind == "curve":
                rec.pop("_kind", None)
                curves.append(rec)
            elif kind == "done":
                done_keys.add(rec["run_key"])
    return metrics, curves, done_keys


def append_checkpoint(run_key: str, run_metrics: list, run_curves: list) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(CKPT_PATH, "a", encoding="utf-8") as f:
        for r in run_metrics:
            f.write(json.dumps({"_kind": "metric", **r}) + "\n")
        for r in run_curves:
            f.write(json.dumps({"_kind": "curve", **r}) + "\n")
        f.write(json.dumps({"_kind": "done", "run_key": run_key}) + "\n")
    _sync_tree_to_drive()


# ==============================================================================
# Standard Models: FNN, Plain CNN (no residual), ResNet18 (standard BN), ViT
# ==============================================================================


class FNNReLU(nn.Module):
    def __init__(self, in_dim: int, width: int = 512, num_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, width)
        self.fc2 = nn.Linear(width, width)
        self.fc3 = nn.Linear(width, width)
        self.fc4 = nn.Linear(width, width)
        self.head = nn.Linear(width, num_classes)
        for layer in (self.fc1, self.fc2, self.fc3, self.fc4):
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=1.0 / math.sqrt(float(width)))
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.reshape(x.shape[0], -1)
        h = F.relu(self.fc1(h))
        h = F.relu(self.fc2(h))
        h = F.relu(self.fc3(h))
        h = F.relu(self.fc4(h))
        return self.head(h)


class PlainCNN(nn.Module):
    """Standard VGG-style ConvNet with NO residual connections and NO normalization."""

    def __init__(self, in_ch: int = 3, base_ch: int = 64, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(base_ch, base_ch * 2, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(base_ch * 2, base_ch * 2, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
            nn.Conv2d(base_ch * 2, base_ch * 4, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(base_ch * 4, base_ch * 4, 3, padding=1),
            nn.ReLU(inplace=False),
        )
        self.head = nn.Linear(base_ch * 4, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=1.0 / math.sqrt(float(base_ch * 4)))
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        return self.head(h.mean(dim=(-2, -1)))


class BasicBlockBN(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    """Standard CIFAR ResNet-18 with standard BatchNorm2d."""

    def __init__(self, in_ch: int = 3, base_ch: int = 64, num_classes: int = 10):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, base_ch, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
        )
        self.layer1 = nn.Sequential(BasicBlockBN(base_ch, base_ch, 1), BasicBlockBN(base_ch, base_ch, 1))
        self.layer2 = nn.Sequential(BasicBlockBN(base_ch, base_ch * 2, 2), BasicBlockBN(base_ch * 2, base_ch * 2, 1))
        self.layer3 = nn.Sequential(BasicBlockBN(base_ch * 2, base_ch * 4, 2), BasicBlockBN(base_ch * 4, base_ch * 4, 1))
        self.layer4 = nn.Sequential(BasicBlockBN(base_ch * 4, base_ch * 8, 2), BasicBlockBN(base_ch * 8, base_ch * 8, 1))
        self.head = nn.Linear(base_ch * 8, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.stem(x))
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        return self.head(h.mean(dim=(-2, -1)))


class ViTBlockReLU(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 2):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        hidden = dim * mlp_ratio
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = 1.0 / math.sqrt(float(self.head_dim))
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.proj(out)
        return x + self.fc2(F.relu(self.fc1(self.ln2(x))))


class StandardViT(nn.Module):
    def __init__(
        self, in_ch: int, img_h: int, img_w: int, patch_h: int, patch_w: int,
        dim: int = 128, depth: int = 4, num_heads: int = 4, num_classes: int = 10,
    ):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=(patch_h, patch_w), stride=(patch_h, patch_w))
        n_patches = (img_h // patch_h) * (img_w // patch_w)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)
        self.blocks = nn.ModuleList([ViTBlockReLU(dim, num_heads, mlp_ratio=2) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(h.shape[0], -1, -1)
        h = torch.cat([cls, h], dim=1) + self.pos_embed
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h[:, 0]))


def build_model(arch: str, in_ch: int, img_h: int, img_w: int, num_classes: int, smoke: bool = False) -> nn.Module:
    if arch == "FNN":
        return FNNReLU(in_dim=in_ch * img_h * img_w, width=(11 if smoke else 512), num_classes=num_classes).to(DEVICE, DTYPE)
    if arch == "CNN":
        return PlainCNN(in_ch=in_ch, base_ch=(5 if smoke else 64), num_classes=num_classes).to(DEVICE, DTYPE)
    if arch == "ResNet18":
        return ResNet18(in_ch=in_ch, base_ch=(5 if smoke else 64), num_classes=num_classes).to(DEVICE, DTYPE)
    if arch == "ViT":
        if smoke:
            return StandardViT(in_ch, img_h, img_w, 1, 1, dim=10, depth=2, num_heads=2, num_classes=num_classes).to(DEVICE, DTYPE)
        return StandardViT(in_ch, img_h, img_w, 4, 4, dim=128, depth=4, num_heads=4, num_classes=num_classes).to(DEVICE, DTYPE)
    raise ValueError(f"Unknown arch: {arch}")


def build_optimizer(opt_name: str, model: nn.Module, lr: float, wd: float) -> torch.optim.Optimizer:
    if opt_name == "SGD":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.0, weight_decay=wd)
    if opt_name == "SGDM":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    if opt_name == "AdamW":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(f"Unknown optimizer: {opt_name}")


# ==============================================================================
# Dataset Loading & Batch-Distance Pairs (Fixed 2*x - 1 Scaling)
# ==============================================================================


def load_dataset(name: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cls_map = {
        "CIFAR10": torchvision.datasets.CIFAR10,
        "FashionMNIST": torchvision.datasets.FashionMNIST,
        "MNIST": torchvision.datasets.MNIST,
        "CIFAR100": torchvision.datasets.CIFAR100,
    }
    ds_cls = cls_map[name]
    tr = ds_cls(root="./data", train=True, download=True, transform=T.ToTensor())
    te = ds_cls(root="./data", train=False, download=True, transform=T.ToTensor())
    n_tr, n_te = min(N_TRAIN, len(tr)), min(N_TEST, len(te))
    x_tr = torch.stack([tr[i][0] for i in range(n_tr)]).to(DTYPE) * 2.0 - 1.0
    y_tr = torch.tensor([tr[i][1] for i in range(n_tr)], dtype=torch.long)
    x_te = torch.stack([te[i][0] for i in range(n_te)]).to(DTYPE) * 2.0 - 1.0
    y_te = torch.tensor([te[i][1] for i in range(n_te)], dtype=torch.long)
    return x_tr.to(DEVICE), y_tr.to(DEVICE), x_te.to(DEVICE), y_te.to(DEVICE)


def build_setting_pairs(
    ds_name: str, x_tr: torch.Tensor, y_tr: torch.Tensor, num_classes: int, b_probe: int, n_pairs: int, seed: int,
) -> dict[str, list]:
    rng = random.Random(13600 + seed * 97)
    by_class = {c: (y_tr == c).nonzero(as_tuple=False).reshape(-1).tolist() for c in range(num_classes)}
    valid_classes = [c for c, idxs in by_class.items() if len(idxs) >= 2 * b_probe]
    if not valid_classes:
        valid_classes = [c for c, idxs in by_class.items() if len(idxs) >= b_probe]

    out: dict[str, list] = {s: [] for s in SETTINGS}
    for k in range(n_pairs):
        c0 = rng.choice(valid_classes)
        i0 = rng.sample(by_class[c0], b_probe)
        b_same = (x_tr[i0], y_tr[i0])
        out["S0_identical_control"].append((b_same, b_same))

        c1 = rng.choice(valid_classes)
        pool1 = by_class[c1]
        if len(pool1) >= 2 * b_probe:
            i1 = rng.sample(pool1, 2 * b_probe)
            out["S1_same_class"].append(((x_tr[i1[:b_probe]], y_tr[i1[:b_probe]]), (x_tr[i1[b_probe:]], y_tr[i1[b_probe:]])))
        else:
            i1a, i1b = rng.sample(pool1, b_probe), rng.sample(pool1, b_probe)
            out["S1_same_class"].append(((x_tr[i1a], y_tr[i1a]), (x_tr[i1b], y_tr[i1b])))

        if ds_name == "CIFAR10":
            grp = CIFAR10_VEHICLES if (k % 2 == 0) else CIFAR10_ANIMALS
            ca, cb = rng.sample(grp, 2)
            ia, ib = rng.sample(by_class[ca], b_probe), rng.sample(by_class[cb], b_probe)
            out["S2_diff_class"].append(((x_tr[ia], y_tr[ia]), (x_tr[ib], y_tr[ib])))
            cv, can = rng.choice(CIFAR10_VEHICLES), rng.choice(CIFAR10_ANIMALS)
            iv, ian = rng.sample(by_class[cv], b_probe), rng.sample(by_class[can], b_probe)
            b3a, b3b = (x_tr[iv], y_tr[iv]), (x_tr[ian], y_tr[ian])
            out["S3_cross_superclass_or_far"].append((b3a, b3b))
        else:
            ca, cb = rng.sample(valid_classes, 2)
            ia, ib = rng.sample(by_class[ca], b_probe), rng.sample(by_class[cb], b_probe)
            out["S2_diff_class"].append(((x_tr[ia], y_tr[ia]), (x_tr[ib], y_tr[ib])))
            cc, cd = rng.sample(valid_classes, 2)
            ic, id_ = rng.sample(by_class[cc], b_probe), rng.sample(by_class[cd], b_probe)
            b3a, b3b = (x_tr[ic], y_tr[ic]), (x_tr[id_], y_tr[id_])
            out["S3_cross_superclass_or_far"].append((b3a, b3b))

        g_rand = torch.Generator(device="cpu").manual_seed(13699 + seed * 100 + k)
        yr1 = torch.randint(0, num_classes, (b_probe,), generator=g_rand, dtype=torch.long).to(x_tr.device)
        yr2 = torch.randint(0, num_classes, (b_probe,), generator=g_rand, dtype=torch.long).to(x_tr.device)
        out["S4_random_label_control"].append(((b3a[0], yr1), (b3b[0], yr2)))

    return out


# ==============================================================================
# Rich Non-Destructive Diagnostics (Holonomy, Pairwise Geom, EoS, Cross-Hessian)
# ==============================================================================


def params_to_vec(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def vec_to_params(model: nn.Module, vec: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[offset : offset + n].view_as(p))
            offset += n


def compute_grad_vec(model: nn.Module, theta: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    vec_to_params(model, theta)
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(x), y).backward()
    return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])


def sgd_step_vec(model: nn.Module, theta: torch.Tensor, x: torch.Tensor, y: torch.Tensor, eta: float) -> torch.Tensor:
    return theta - eta * compute_grad_vec(model, theta, x, y)


def _vec_cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.dot(a.reshape(-1), b.reshape(-1)).item() / (float(a.norm().item()) * float(b.norm().item()) + 1e-12))


def _vec_dist(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm().item())


def probe_holonomy_curl(
    model: nn.Module, theta: torch.Tensor, b1: tuple, b2: tuple, x_eval: torch.Tensor, eta: float,
) -> dict:
    model.eval()
    x1, y1 = b1
    x2, y2 = b2
    g1 = compute_grad_vec(model, theta, x1, y1)
    g2 = compute_grad_vec(model, theta, x2, y2)
    t1 = theta - eta * g1
    t2 = theta - eta * g2
    t21 = sgd_step_vec(model, t1, x2, y2, eta)
    t12 = sgd_step_vec(model, t2, x1, y1, eta)

    d1, d2, d12, d21 = t1 - theta, t2 - theta, t12 - theta, t21 - theta
    c_raw = _vec_dist(t21, t12)
    c_norm = c_raw / (float(d1.norm().item()) + float(d2.norm().item()) + 1e-12)
    g_bar = 0.5 * (float(g1.norm().item()) + float(g2.norm().item()))
    curl_norm = c_raw / (eta * eta * g_bar + 1e-12)
    g_cos = _vec_cos(g1, g2)

    geom_stats: dict[str, float] = {}
    vecs = [("t0", theta), ("t1", t1), ("t2", t2), ("t12", t12), ("t21", t21)]
    for i in range(len(vecs)):
        ni, vi = vecs[i]
        for j in range(i + 1, len(vecs)):
            nj, vj = vecs[j]
            geom_stats[f"dist_{ni}_{nj}"] = _vec_dist(vi, vj)
            geom_stats[f"cos_{ni}_{nj}"] = _vec_cos(vi, vj)

    disps = [("d1", d1), ("d2", d2), ("d12", d12), ("d21", d21)]
    for i in range(len(disps)):
        ni, vi = disps[i]
        for j in range(i + 1, len(disps)):
            nj, vj = disps[j]
            geom_stats[f"disp_cos_{ni}_{nj}"] = _vec_cos(vi, vj)

    with torch.no_grad():
        vec_to_params(model, theta); z0 = model(x_eval)
        vec_to_params(model, t1); z1 = model(x_eval)
        vec_to_params(model, t2); z2 = model(x_eval)
        vec_to_params(model, t21); z21 = model(x_eval)
        vec_to_params(model, t12); z12 = model(x_eval)
        dz1, dz2, dz12, dz21 = z1 - z0, z2 - z0, z12 - z0, z21 - z0
        cf_raw = _vec_dist(z21, z12)
        cf_norm = cf_raw / (float(dz1.norm().item()) + float(dz2.norm().item()) + 1e-12)
        geom_stats["func_dist_z1_z2"] = _vec_dist(z1, z2)
        geom_stats["func_dist_z12_z21"] = cf_raw
        geom_stats["func_cos_z1_z2"] = _vec_cos(z1, z2)
        geom_stats["func_cos_z12_z21"] = _vec_cos(z12, z21)
        geom_stats["func_disp_cos_dz1_dz2"] = _vec_cos(dz1, dz2)
        geom_stats["func_disp_cos_dz12_dz21"] = _vec_cos(dz12, dz21)

    s_a = sgd_step_vec(model, t1, x1, y1, eta)
    s_b = sgd_step_vec(model, t1, x1, y1, eta)
    same_comm = _vec_dist(s_a, s_b)

    vec_to_params(model, theta)
    model.zero_grad(set_to_none=True)
    return {
        "C_param_raw": c_raw,
        "C_param_norm": c_norm,
        "C_func_raw": cf_raw,
        "C_func_norm": cf_norm,
        "fsHHd_curl_norm": float(curl_norm),
        "grad_cos_sim": g_cos,
        "same_batch_commutator": same_comm,
        **geom_stats,
    }


def probe_cancel_out_ratio(model: nn.Module, theta: torch.Tensor, x_b: torch.Tensor, y_b: torch.Tensor) -> dict:
    model.eval()
    vec_to_params(model, theta)
    m = x_b.shape[0]
    g_sum = torch.zeros_like(theta)
    sq_sum = 0.0
    for i in range(m):
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(x_b[i : i + 1]), y_b[i : i + 1]).backward()
        gi = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])
        g_sum.add_(gi)
        sq_sum += float(torch.dot(gi, gi).item())
    g_mean = g_sum / float(m)
    b_sig = float(torch.dot(g_mean, g_mean).item())
    ab_tot = sq_sum / float(m)
    a_can = max(0.0, ab_tot - b_sig)
    vec_to_params(model, theta)
    model.zero_grad(set_to_none=True)
    return {
        "cancel_out_ratio": float(a_can / (ab_tot + 1e-12)),
        "grad_signal_B": b_sig,
        "grad_cancel_A": a_can,
    }


def probe_hessian_eos(model: nn.Module, theta: torch.Tensor, x_b: torch.Tensor, y_b: torch.Tensor, lr: float, n_iter: int = 8) -> dict:
    """Estimate top Hessian eigenvalue lambda_max(H_theta) via HVP power iteration."""
    model.eval()
    vec_to_params(model, theta)
    params = list(model.parameters())
    v = [torch.randn_like(p) for p in params]
    vn = math.sqrt(sum(float(t.pow(2).sum().item()) for t in v) + 1e-12)
    v = [t / vn for t in v]
    lam = 0.0
    for _ in range(n_iter):
        model.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x_b), y_b)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        gv = sum((g * vi).sum() for g, vi in zip(grads, v))
        hv = torch.autograd.grad(gv, params, retain_graph=False)
        lam = sum(float((vi * hvi.detach()).sum().item()) for vi, hvi in zip(v, hv))
        hn = math.sqrt(sum(float(hvi.detach().pow(2).sum().item()) for hvi in hv) + 1e-12)
        if hn < 1e-12 or not math.isfinite(hn):
            break
        v = [hvi.detach() / hn for hvi in hv]
    vec_to_params(model, theta)
    model.zero_grad(set_to_none=True)
    return {
        "hessian_lambda_max": float(lam),
        "eos_ratio": float(lam / (2.0 / max(lr, 1e-12))),
    }


def probe_cross_hessian_and_input_grad(
    model: nn.Module, theta: torch.Tensor, x_b: torch.Tensor, y_b: torch.Tensor, k_proj: int = 6,
) -> dict:
    """Estimate Cross-Hessian M = d^2 loss / (d theta d x) spectrum & input gradient norm."""
    model.eval()
    vec_to_params(model, theta)
    params = list(model.parameters())
    x_req = x_b.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(x_req), y_b)
    gx = torch.autograd.grad(loss, x_req, create_graph=True)[0]
    in_grad_norm = float(gx.detach().reshape(x_b.shape[0], -1).norm(dim=-1).mean().item())

    # Randomized subspace projection of M: apply M^T to k random input directions u_j
    cols = []
    for j in range(k_proj):
        u = torch.randn_like(x_req)
        u = u / (u.norm() + 1e-12)
        proj = (gx * u).sum()
        mv = torch.autograd.grad(proj, params, retain_graph=(j < k_proj - 1))
        cols.append(torch.cat([t.detach().reshape(-1) for t in mv]))

    mat = torch.stack(cols, dim=1)  # [P, k]
    gram = torch.matmul(mat.T, mat).detach().cpu().double()  # [k, k] in float64 on CPU for numerical stability
    gram = 0.5 * (gram + gram.T)
    if not torch.isfinite(gram).all():
        svals = torch.zeros(k_proj, dtype=torch.float64)
    else:
        try:
            eigvals = torch.linalg.eigvalsh(gram).clamp(min=0.0)
        except torch._C._LinAlgError:
            tr = float(torch.trace(gram).item())
            jitter = max(abs(tr), 1.0) * 1e-10
            try:
                eigvals = torch.linalg.eigvalsh(gram + jitter * torch.eye(gram.shape[0], dtype=torch.float64)).clamp(min=0.0)
            except torch._C._LinAlgError:
                eigvals = torch.linalg.svdvals(gram).clamp(min=0.0)
        svals = torch.sqrt(eigvals).flip(0)
    sig1 = float(svals[0].item()) if svals.numel() > 0 else 0.0
    s2 = svals.pow(2)
    tot = float(s2.sum().item()) + 1e-12
    stable_rank = float(tot / (sig1 * sig1 + 1e-12))
    probs = (s2 / tot).clamp(min=1e-12)
    eff_rank = float(torch.exp(-(probs * torch.log(probs)).sum()).item())

    vec_to_params(model, theta)
    model.zero_grad(set_to_none=True)
    return {
        "input_grad_norm": in_grad_norm,
        "M_sigma1": sig1,
        "M_eff_rank": eff_rank,
        "M_stable_rank": stable_rank,
    }


@torch.no_grad()
def compute_mean_weight_stable_rank(model: nn.Module) -> float:
    sranks = []
    for p in model.parameters():
        if p.ndim >= 2 and min(p.shape[0], p.numel() // p.shape[0]) >= 2:
            mat = p.detach().reshape(p.shape[0], -1).float()
            if not torch.isfinite(mat).all():
                continue
            try:
                s = torch.linalg.svdvals(mat)
            except torch._C._LinAlgError:
                s = torch.linalg.svdvals(mat.cpu().double())
            if s.numel() > 0 and float(s[0].item()) > 1e-12:
                sranks.append(float((s.pow(2).sum() / (s[0].pow(2) + 1e-12)).item()))
    return float(np.mean(sranks)) if sranks else 0.0


@torch.no_grad()
def evaluate_split_rich(
    model: nn.Module, x: torch.Tensor, y: torch.Tensor, return_per_example: int = 0,
) -> dict:
    model.eval()
    loss_sum, correct, total = 0.0, 0, x.shape[0]
    all_margins = []
    ex_losses, ex_margins = [], []
    for i in range(0, total, EVAL_BATCH_SIZE):
        xb, yb = x[i : i + EVAL_BATCH_SIZE], y[i : i + EVAL_BATCH_SIZE]
        logits = model(xb)
        per_ex_ce = F.cross_entropy(logits, yb, reduction="none")
        loss_sum += float(per_ex_ce.sum().item())
        correct += int((logits.argmax(dim=-1) == yb).sum().item())

        # Logit margin: z_y - max_{c != y} z_c
        true_z = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, yb.unsqueeze(1), float("-inf"))
        max_other = masked.max(dim=1).values
        margin = true_z - max_other
        all_margins.append(margin.detach().cpu())
        if return_per_example > 0 and i < return_per_example:
            ex_losses.append(per_ex_ce.detach().cpu())
            ex_margins.append(margin.detach().cpu())

    margins_t = torch.cat(all_margins) if all_margins else torch.zeros(1)
    out = {
        "ce": loss_sum / max(1, total),
        "acc": correct / max(1, total),
        "margin_p10": float(torch.quantile(margins_t.float(), 0.10).item()),
        "margin_median": float(torch.quantile(margins_t.float(), 0.50).item()),
    }
    if return_per_example > 0 and ex_losses:
        out["ex_ce_fp16"] = torch.cat(ex_losses)[:return_per_example].to(torch.float16).numpy()
        out["ex_margin_fp16"] = torch.cat(ex_margins)[:return_per_example].to(torch.float16).numpy()
    return out


def save_fp16_snapshot(model: nn.Module, run_key: str, ep: int) -> None:
    if not SAVE_SNAPSHOTS:
        return
    safe_key = run_key.replace("|", "_").replace("/", "_")
    out_dir = os.path.join(SNAP_DIR, safe_key)
    os.makedirs(out_dir, exist_ok=True)
    sd = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    torch.save(sd, os.path.join(out_dir, f"ep{ep:02d}.pt"))


def save_resume_last(model: nn.Module, opt: torch.optim.Optimizer, run_key: str, ep: int) -> None:
    """Save exact fp32 model + optimizer state at final non-diverged epoch for seamless epoch extension."""
    if not SAVE_SNAPSHOTS:
        return
    safe_key = run_key.replace("|", "_").replace("/", "_")
    out_dir = os.path.join(SNAP_DIR, safe_key)
    os.makedirs(out_dir, exist_ok=True)
    torch.save(
        {
            "epoch": ep,
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": opt.state_dict(),
        },
        os.path.join(out_dir, "resume_last.pt"),
    )


def maybe_load_resume_snapshot(model: nn.Module, opt: torch.optim.Optimizer, run_key: str) -> int:
    """Load saved resume_last.pt (exact model+opt) or epXX.pt (weights) when --resume-snapshot-dir is set."""
    base = ARGS.resume_snapshot_dir.strip()
    if not base or ARGS.start_epoch <= 0:
        return 0
    safe_key = run_key.replace("|", "_").replace("/", "_")
    rdir = os.path.join(base, safe_key)
    exact_path = os.path.join(rdir, "resume_last.pt")
    if os.path.isfile(exact_path):
        ckpt = torch.load(exact_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            opt.load_state_dict(ckpt["optimizer_state_dict"])
        return int(ckpt.get("epoch", ARGS.start_epoch))
    snap_path = os.path.join(rdir, f"ep{ARGS.start_epoch:02d}.pt")
    if os.path.isfile(snap_path):
        sd = torch.load(snap_path, map_location=DEVICE, weights_only=True)
        sd_fp32 = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        model.load_state_dict(sd_fp32)
        return int(ARGS.start_epoch)
    return 0


def train_epoch(
    model: nn.Module, opt: torch.optim.Optimizer, x_tr: torch.Tensor, y_tr: torch.Tensor,
    shuffle_seed: int, batch_size: int = BATCH_SIZE,
) -> None:
    model.train()
    g = torch.Generator(device="cpu").manual_seed(shuffle_seed)
    perm = torch.randperm(x_tr.shape[0], generator=g).to(x_tr.device)
    for i in range(0, x_tr.shape[0], batch_size):
        idx = perm[i : i + batch_size]
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x_tr[idx]), y_tr[idx]).backward()
        opt.step()


# ==============================================================================
# Single Run, Balanced Sharding & Result Export
# ==============================================================================


def run_single(
    ds_name: str, arch: str, opt_name: str, lr: float, wd: float,
    data: tuple, setting_pairs: dict, all_metrics: list, all_curves: list, done_keys: set, traj_store: dict,
) -> None:
    run_key = f"{ds_name}|{arch}|{opt_name}|lr{lr:g}|wd{wd:g}|s{SEED}"
    if run_key in done_keys:
        return

    t0 = time.time()
    spec = DATASET_SPECS[ds_name]
    set_seed(136000 + SEED)
    x_tr, y_tr, x_te, y_te = data
    model = build_model(arch, spec["in_ch"], spec["h"], spec["w"], spec["num_classes"], smoke=False)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = build_optimizer(opt_name, model, lr, wd)
    resumed_ep = maybe_load_resume_snapshot(model, opt, run_key)
    x_eval = x_te[:B_EVAL]
    x_diag, y_diag = x_tr[:B_DIAG], y_tr[:B_DIAG]

    run_metrics, run_curves = [], []
    best_te_acc = 0.0
    prev_theta = params_to_vec(model).clone()
    traj_ce_list, traj_m_list = [], []

    start_ep = (resumed_ep + 1) if resumed_ep > 0 else 0
    for ep in range(start_ep, EPOCHS + 1):
        if ep > 0:
            train_epoch(model, opt, x_tr, y_tr, shuffle_seed=136700 + ep)

        cur_theta = params_to_vec(model).clone()
        w_norm = float(cur_theta.norm().item())
        ep_step = float((cur_theta - prev_theta).norm().item()) if ep > 0 else 0.0
        rel_ep_step = ep_step / (w_norm + 1e-12)
        prev_theta = cur_theta

        ev_tr = evaluate_split_rich(model, x_tr, y_tr, return_per_example=N_TRAJ_SUBSET)
        ev_te = evaluate_split_rich(model, x_te, y_te, return_per_example=0)
        diverged = bool((not math.isfinite(ev_tr["ce"])) or (not math.isfinite(ev_te["ce"])) or ev_tr["ce"] > 1e3)
        best_te_acc = max(best_te_acc, ev_te["acc"])

        if "ex_ce_fp16" in ev_tr:
            traj_ce_list.append(ev_tr["ex_ce_fp16"])
            traj_m_list.append(ev_tr["ex_margin_fp16"])

        curve_row = {
            "exp_id": EXP_ID,
            "dataset": ds_name,
            "arch": arch,
            "optimizer": opt_name,
            "lr": lr,
            "wd": wd,
            "seed": SEED,
            "n_params": n_params,
            "epoch": ep,
            "train_ce": ev_tr["ce"],
            "test_ce": ev_te["ce"],
            "train_acc": ev_tr["acc"],
            "test_acc": ev_te["acc"],
            "gen_gap_acc": ev_tr["acc"] - ev_te["acc"],
            "gen_gap_ce": ev_te["ce"] - ev_tr["ce"],
            "train_margin_p10": ev_tr["margin_p10"],
            "train_margin_median": ev_tr["margin_median"],
            "test_margin_p10": ev_te["margin_p10"],
            "test_margin_median": ev_te["margin_median"],
            "weight_norm": w_norm,
            "epoch_step_norm": ep_step,
            "rel_epoch_step_norm": rel_ep_step,
            "best_test_acc": best_te_acc,
            "diverged": diverged,
        }
        run_curves.append(curve_row)

        if ep in PROBE_EPOCHS and not diverged:
            save_fp16_snapshot(model, run_key, ep)
            theta = params_to_vec(model).clone()
            can_diag = probe_cancel_out_ratio(model, theta, x_diag, y_diag)
            eos_diag = probe_hessian_eos(model, theta, x_diag, y_diag, lr)
            ch_diag = probe_cross_hessian_and_input_grad(model, theta, x_diag, y_diag)
            w_srank = compute_mean_weight_stable_rank(model)
            shared_diag = {**can_diag, **eos_diag, **ch_diag, "mean_weight_stable_rank": w_srank}

            for s_idx, s_id in enumerate(SETTINGS):
                for p_idx, (b1, b2) in enumerate(setting_pairs[s_id]):
                    hol = probe_holonomy_curl(model, theta, b1, b2, x_eval, ETA_PROBE)
                    run_metrics.append({
                        **curve_row,
                        **shared_diag,
                        "setting": s_id,
                        "setting_idx": s_idx,
                        "pair_idx": p_idx,
                        "eta_probe": ETA_PROBE,
                        **hol,
                    })
            vec_to_params(model, theta)
            model.zero_grad(set_to_none=True)

        if diverged:
            break

    if run_curves and not run_curves[-1]["diverged"]:
        save_resume_last(model, opt, run_key, int(run_curves[-1]["epoch"]))

    if traj_ce_list and not run_curves[-1]["diverged"]:
        safe = run_key.replace("|", "_")
        traj_store[f"{safe}_ce"] = np.stack(traj_ce_list, axis=0)
        traj_store[f"{safe}_margin"] = np.stack(traj_m_list, axis=0)

    elapsed = time.time() - t0
    last = run_curves[-1]
    print(f"  [shard {ARGS.shard_id}/{ARGS.num_shards}] {run_key} | ep={last['epoch']:2d} tr={last['train_acc']:.3f} te={last['test_acc']:.3f} div={last['diverged']} ({elapsed:.1f}s)")
    all_metrics.extend(run_metrics)
    all_curves.extend(run_curves)
    done_keys.add(run_key)
    append_checkpoint(run_key, run_metrics, run_curves)


def write_result_json(all_metrics: list, all_curves: list, elapsed_sec: float, out_path: str) -> None:
    by_run: dict[tuple, list] = {}
    for r in all_curves:
        key = (r["dataset"], r["arch"], r["optimizer"], float(r["lr"]), float(r["wd"]))
        by_run.setdefault(key, []).append(r)

    best_by_combo: dict[tuple, dict] = {}
    lc_entries = []
    for key in sorted(by_run.keys()):
        rows = sorted(by_run[key], key=lambda x: int(x["epoch"]))
        ds, arch, opt_name, lr, wd = key
        last = rows[-1]
        div = any(r.get("diverged") for r in rows)
        lc_entries.append({
            "dataset": ds,
            "arch": arch,
            "optimizer": opt_name,
            "lr": lr,
            "wd": wd,
            "diverged": div,
            "epochs": [int(r["epoch"]) for r in rows],
            "train_ce": [round(float(r["train_ce"]), 5) if math.isfinite(r["train_ce"]) else None for r in rows],
            "test_ce": [round(float(r["test_ce"]), 5) if math.isfinite(r["test_ce"]) else None for r in rows],
            "train_acc": [round(float(r["train_acc"]), 5) for r in rows],
            "test_acc": [round(float(r["test_acc"]), 5) for r in rows],
        })
        combo = (ds, arch, opt_name, wd)
        if not div:
            prev = best_by_combo.get(combo)
            if prev is None or last["test_acc"] > prev["test_acc"]:
                best_by_combo[combo] = {
                    "lr": lr,
                    "final_epoch": int(last["epoch"]),
                    "train_acc": float(last["train_acc"]),
                    "test_acc": float(last["test_acc"]),
                    "best_test_acc": float(last["best_test_acc"]),
                    "train_ce": float(last["train_ce"]),
                    "test_ce": float(last["test_ce"]),
                }

    best_headers = ["Dataset", "Arch", "Opt", "WD", "Best LR", "Train Acc", "Test Acc", "Best Test Acc", "Train CE", "Test CE"]
    best_rows = [
        [ds, arch, opt_name, f"{wd:g}", f"{b['lr']:g}", f"{b['train_acc']:.4f}", f"{b['test_acc']:.4f}",
         f"{b['best_test_acc']:.4f}", f"{b['train_ce']:.4f}", f"{b['test_ce']:.4f}"]
        for (ds, arch, opt_name, wd), b in sorted(best_by_combo.items())
    ]

    max_same = max([m["same_batch_commutator"] for m in all_metrics] or [0.0])
    controls = [{"name": "same_batch_commutator", "value": f"{max_same:.2e}", "expected": "< 1e-6", "passed": bool(max_same < 1e-6)}]

    doc = {
        "schema_version": "1.0",
        "exp_id": EXP_ID,
        "slug": EXP_SLUG,
        "shard": f"{ARGS.shard_id}/{ARGS.num_shards}",
        "title": "Cross-Arch/Data/Opt Baseline, Snapshots, Discrete Holonomy, EoS & Cross-Hessian",
        "status": "done",
        "node": os.environ.get("COLAB_NODE", "local"),
        "elapsed_min": round(elapsed_sec / 60.0, 2),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "summary": f"Shard {ARGS.shard_id}/{ARGS.num_shards}: {len(by_run)} runs, {len(all_curves)} curve rows, {len(all_metrics)} metric rows.",
        "controls": controls,
        "tables": [{"title": "Best Non-Diverging Baseline Recipe per (Dataset, Arch, Opt, WD)", "headers": best_headers, "rows": best_rows}],
        "learning_curves": lc_entries,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")


def run_smoke() -> None:
    """Unconditional 1-2s pre-flight self-test with pairwise coprime dimensions across all 4 architectures."""
    t0 = time.time()
    set_seed(136)
    c_in, h_img, w_img, num_cls = 3, 5, 7, 11
    b_pr, b_sz, b_ev, n_te, n_tr = 13, 17, 19, 23, 29

    g = torch.Generator(device="cpu").manual_seed(13601)
    x_tr = (torch.rand(n_tr, c_in, h_img, w_img, generator=g, dtype=DTYPE) * 2.0 - 1.0).to(DEVICE)
    y_tr = torch.randint(0, num_cls, (n_tr,), generator=g).to(DEVICE)
    x_te = (torch.rand(n_te, c_in, h_img, w_img, generator=g, dtype=DTYPE) * 2.0 - 1.0).to(DEVICE)
    y_te = torch.randint(0, num_cls, (n_te,), generator=g).to(DEVICE)
    b1 = (x_tr[:b_pr], y_tr[:b_pr])
    b2 = (x_tr[b_pr : 2 * b_pr], y_tr[b_pr : 2 * b_pr])
    x_eval = x_te[:b_ev]

    max_same = 0.0
    for arch in SELECTED_ARCHS:
        model = build_model(arch, c_in, h_img, w_img, num_cls, smoke=True)
        opt = build_optimizer("SGD", model, lr=0.01, wd=0.0)
        train_epoch(model, opt, x_tr, y_tr, shuffle_seed=1361, batch_size=b_sz)
        ev_tr = evaluate_split_rich(model, x_tr, y_tr, return_per_example=11)
        assert math.isfinite(ev_tr["ce"]) and math.isfinite(ev_tr["margin_p10"]), f"Non-finite eval for {arch}"
        theta = params_to_vec(model).clone()
        hol = probe_holonomy_curl(model, theta, b1, b2, x_eval, ETA_PROBE)
        can = probe_cancel_out_ratio(model, theta, x_tr[:5], y_tr[:5])
        eos = probe_hessian_eos(model, theta, x_tr[:5], y_tr[:5], lr=0.01, n_iter=3)
        ch = probe_cross_hessian_and_input_grad(model, theta, x_tr[:5], y_tr[:5], k_proj=3)
        sr = compute_mean_weight_stable_rank(model)
        assert all(math.isfinite(v) for v in (hol["C_param_norm"], hol["dist_t12_t21"], can["cancel_out_ratio"], eos["hessian_lambda_max"], ch["M_sigma1"], sr))
        assert hol["same_batch_commutator"] < 1e-6, f"Negative control failed for {arch}: {hol['same_batch_commutator']:.2e}"
        max_same = max(max_same, hol["same_batch_commutator"])

    with tempfile.TemporaryDirectory() as tmpd:
        assert os.path.isdir(tmpd)
    print(f"[PRE-FLIGHT SMOKE PASS] {EXP_ID} in {time.time() - t0:.2f}s | archs={SELECTED_ARCHS} | max_same_batch_comm={max_same:.2e}")


def build_balanced_job_list() -> list[tuple[str, str, str, float, float]]:
    """Build deterministic job list interleaved across archs/opts so --num-shards 6 balances GPU load evenly."""
    jobs = []
    for ds_name in SELECTED_DATASETS:
        for opt_name, lr_list in OPT_LR_GRID:
            for lr in lr_list:
                for wd in WD_GRID:
                    for arch in SELECTED_ARCHS:
                        jobs.append((ds_name, arch, opt_name, lr, wd))
    return [j for idx, j in enumerate(jobs) if (idx % ARGS.num_shards) == ARGS.shard_id]


def run_exp136() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    my_jobs = build_balanced_job_list()
    print(f"Starting {EXP_ID} | shard {ARGS.shard_id}/{ARGS.num_shards} | my_jobs={len(my_jobs)} | epochs={EPOCHS} | snapshots={SAVE_SNAPSHOTS} | DEVICE={DEVICE}")
    all_metrics, all_curves, done_keys = load_resume_checkpoint()
    traj_store = dict(np.load(TRAJ_PATH)) if os.path.isfile(TRAJ_PATH) else {}

    # Group jobs by dataset to load each dataset once
    by_ds: dict[str, list] = {}
    for j in my_jobs:
        by_ds.setdefault(j[0], []).append(j)

    for ds_name in SELECTED_DATASETS:
        ds_jobs = by_ds.get(ds_name, [])
        if not ds_jobs:
            continue
        print(f"\n=== Dataset: {ds_name} ({len(ds_jobs)} runs in shard {ARGS.shard_id}) ===")
        spec = DATASET_SPECS[ds_name]
        data = load_dataset(ds_name)
        setting_pairs = build_setting_pairs(ds_name, data[0], data[1], spec["num_classes"], B_PROBE, N_PAIRS_PER_SETTING, SEED)
        for (_, arch, opt_name, lr, wd) in ds_jobs:
            run_single(ds_name, arch, opt_name, lr, wd, data, setting_pairs, all_metrics, all_curves, done_keys, traj_store)

    suffix = f"_s{ARGS.shard_id}" if ARGS.num_shards > 1 else ""
    for fname, rows in ((f"metrics_{EXP_ID}{suffix}.jsonl", all_metrics), (f"learning_curves_{EXP_ID}{suffix}.jsonl", all_curves)):
        with open(os.path.join(RESULTS_DIR, fname), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    if traj_store:
        np.savez_compressed(TRAJ_PATH, **traj_store)

    elapsed = time.time() - t0
    write_result_json(all_metrics, all_curves, elapsed, os.path.join(RESULTS_DIR, f"result{suffix}.json"))
    _sync_tree_to_drive()
    print(f"\nCompleted {EXP_ID} shard {ARGS.shard_id}/{ARGS.num_shards} in {elapsed:.1f}s | metrics={len(all_metrics)} | curves={len(all_curves)}")


def main() -> None:
    run_smoke()
    run_exp136()


if __name__ == "__main__":
    main()
