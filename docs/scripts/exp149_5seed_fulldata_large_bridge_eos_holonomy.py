#!/usr/bin/env python3
"""exp149: 5-Seed Full-Dataset Large-Model Bridge Suite — Cross-Hessian Lock-On, EoS Glide & 5-Rung Holonomy.

Implements `publish/00-coherent/experiments/settings/10-exp149-5seed-fulldata-large-bridge-eos-holonomy.yaml`:
- Strictly plain Cross-Entropy SGD (`momentum = 0.0`, `weight_decay = 0.0`) with runtime assertions.
- Fixed `2*x - 1` input scaling across all 4 full datasets (zero global dataset mean/std/covariance):
    * `CIFAR10`      (50,000 train / 10,000 test, 3x32x32, 10 classes)
    * `CIFAR100`     (50,000 train / 10,000 test, 3x32x32, 100 classes)
    * `FashionMNIST` (60,000 train / 10,000 test, 1x28x28, 10 classes)
    * `STL10`        (5,000 labeled train / 8,000 labeled test, 3x96x96, 10 classes; file-locked download,
                      CPU-resident tensors with per-step mini-batch GPU transfer so VRAM stays < 3.5 GB)
- 5 large architectures covering both accepted activation classes (`ReLU` and `tanh`):
    1. `PlainCNN6_relu` : 6 conv layers (`base_channels = 96`: 96,96,pool,192,192,pool,192,192) + GAP + Linear.
                          Zero normalization, zero residual skip.
    2. `PlainCNN6_tanh` : Same 6-conv + GAP + Linear architecture with `nn.Tanh()`.
                          Zero normalization, zero residual skip.
    3. `PlainMLP4_relu` : 4 hidden layers of width `1024` + Linear head (`nn.ReLU(inplace=False)`).
                          Zero normalization, zero residual skip.
    4. `PlainMLP4_tanh` : 4 hidden layers of width `1024` + Linear head (`nn.Tanh()`).
                          Zero normalization, zero residual skip.
    5. `ViT6_relu`      : 6 explicit Pre-LN Transformer blocks (`dim = 192, heads = 6, d_ff = 384`),
                          per-token `nn.LayerNorm`, multi-head self-attention, strictly `nn.ReLU(inplace=False)` FFN,
                          `patch_size = 8` when `min(h, w) >= 64` else `4` (adaptive `2` for tiny coprime self-test).
- Run Matrix (`140` runs total, `EPOCHS = 80`, `PROBE_EPOCHS = [0, 1, 2, 5, 10, 20, 40, 60, 80]`, `BATCH_SIZE = 128`):
    * Arm 1 (`primary_holonomy`, `lr = 0.03`): 4 datasets x 5 models x 5 seeds = 100 runs.
    * Arm 2 (`eos_glide`, `CIFAR10` only): 2 models (`PlainCNN6_relu`, `PlainCNN6_tanh`) x 4 LRs
      `[0.005, 0.02, 0.06, 0.12]` x 5 seeds = 40 runs.
- Self-contained Drive persistence & 2-level zero-duplicate resume (`persistence_and_resume`):
    * Pre-launch Drive hydration (`--drive-results-dir` / `DRIVE_RESULTS_DIR`) BEFORE opening JSONL or NPZ streams.
    * Level 1 run-completion ledger (`checkpoints_exp149{suffix}.jsonl`) + Level 2 10-epoch atomic mid-run resume
      (`out_dir/resume/{safe_key}.pt`), startup in-place JSONL deduplication & orphan-epoch truncation,
      >=60s + 10-epoch checkpoint Drive sync, and automatic `resume/{safe_key}.pt` deletion upon run completion.
- Unconditional <2s coprime-prime `run_smoke(device)` pre-flight self-test (including automated 2-node Drive
  failover + orphan truncation verification) executes before `run_full()`.

Hypotheses & Conclusive Rejection Criteria:
- H_0 (Null): Principal Hessian eigenvector `v_1(H_theta)` and Cross-Hessian parameter singular vector `u_1(M)`
  remain unaligned or decay at large width / full data / tanh, OR 5-rung discrete holonomy grows monotonically
  with raw Euclidean distance (`S3 > S2`) rather than active fine-boundary competition (`S2 > S3`), OR `w_1(M)`
  concentrates in low-frequency 2D-FFT pixel modes (`>> 0.096` isotropic disk baseline).
- H_1 (Prediction & Rejection Rule): Across 5 seeds, full datasets (including 96x96 `STL10`), and BOTH `ReLU` &
  `tanh` (`wd=0, mom=0`), (i) `lambda_max(H_theta)` rides the `2/eta` EoS rail while `M_sigma1` glides rightward,
  (ii) `|<v_1(H_theta), u_1(M)>|` and `u1_rayleigh_vs_lam1` lock on strongly above random baseline while `w_1(M)`
  2D-FFT low-freq fraction stays near the `~0.096` isotropic null, and (iii) holonomy obeys `S0 = 0 < S1 << S2`
  with `S2 >= S3` active boundary competition.
- Conclusive Rejection Rule: Rejected if lock-on or EoS glide fails on `tanh` or on full-data 5-seed averages.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
for _cand_dir in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent.parent / "fleet"):
    if _cand_dir.is_dir() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

from npz_store import StructuredNPZStore  # noqa: E402

# ==============================================================================
# Experiment Configuration (10-exp149-5seed-fulldata-large-bridge-eos-holonomy)
# ==============================================================================
EXP_ID = "exp149"
EXP_SLUG = "5seed-fulldata-large-bridge-eos-holonomy"
EXP_DIR_NAME = f"{EXP_ID}-{EXP_SLUG}"
SETTING_ID = "10-exp149-5seed-fulldata-large-bridge-eos-holonomy"

HYPOTHESIS_AUDIT: dict[str, Any] = {
    "H_0_null": (
        "Principal Hessian eigenvector v_1(H_theta) and Cross-Hessian parameter singular vector u_1(M) "
        "remain unaligned or decay at large width/full data/tanh, OR 5-rung discrete holonomy grows "
        "monotonically with raw Euclidean distance (S3 > S2) rather than active fine-boundary competition "
        "(S2 > S3), OR w_1(M) concentrates in low-frequency 2D-FFT pixel modes (>> 0.096 isotropic disk baseline)."
    ),
    "H_1_prediction": (
        "Across 5 seeds, full datasets (including 96x96 STL10), and BOTH ReLU & tanh (wd=0, mom=0), "
        "(i) lambda_max(H_theta) rides the 2/eta EoS rail while M_sigma1 glides rightward, "
        "(ii) |<v_1(H_theta), u_1(M)>| and u1_rayleigh_vs_lam1 lock on strongly above random baseline while "
        "w_1(M) 2D-FFT low-freq fraction stays near the ~0.096 isotropic null, and "
        "(iii) holonomy obeys S0 = 0 < S1 << S2 with S2 >= S3 active boundary competition."
    ),
    "rejection_criteria": (
        "Rejected if lock-on or EoS glide fails on tanh or on full-data 5-seed averages."
    ),
}

DATASETS = ["CIFAR10", "CIFAR100", "FashionMNIST", "STL10"]
MODELS = [
    "PlainCNN6_relu",
    "PlainCNN6_tanh",
    "PlainMLP4_relu",
    "PlainMLP4_tanh",
    "ViT6_relu",
]
EOS_GLIDE_MODELS = ["PlainCNN6_relu", "PlainCNN6_tanh"]
EOS_GLIDE_LRS = [0.005, 0.02, 0.06, 0.12]
PRIMARY_HOLONOMY_LR = 0.03

SEEDS = [0, 1, 2, 3, 4]
DEFAULT_EPOCHS = 80
PROBE_EPOCHS = [0, 1, 2, 5, 10, 20, 40, 60, 80]
MID_CHECKPOINT_EVERY = 10
DRIVE_SYNC_INTERVAL_SEC = 60.0

BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
STRICT_MOMENTUM = 0.0
STRICT_WEIGHT_DECAY = 0.0

SPECTRAL_PROBE_BATCH = 16
TOP_K_HESSIAN = 3
HVP_ITERS = 10
TOP_R_CROSS_HESSIAN = 3
CROSS_HESSIAN_K_PROJ = 8
CROSS_HESSIAN_LANCZOS_STEPS = 8

HOLONOMY_RUNGS = [
    "S0_identical_control",
    "S1_same_class",
    "S2_same_superclass",
    "S3_cross_superclass",
    "S4_random_label_control",
]
N_HOLONOMY_PAIRS = 8
HOLONOMY_B_PROBE_DEFAULT = 64
HOLONOMY_B_PROBE_STL10 = 32
ETA_PROBE = 0.01

DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_DATA_DIR = Path(
    os.environ.get("DATA_DIR", os.environ.get("DATA_ROOT", str(SCRIPT_DIR / "data")))
)


def resolve_default_drive_results_dir() -> str:
    env_dir = os.environ.get("DRIVE_RESULTS_DIR", "").strip()
    if env_dir:
        return env_dir
    my_drive = Path("/content/drive/MyDrive")
    if my_drive.exists():
        return str(my_drive / "10-chamber-results" / EXP_DIR_NAME)
    return ""


# Official CIFAR-100 100-to-20 fine-to-coarse superclass mapping (0..99 -> 0..19)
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

GLOBAL_FORBIDDEN_NORMS = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.GroupNorm,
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
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, (np.floating, np.integer)):
        if isinstance(obj, np.integer):
            return int(obj)
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


# ==============================================================================
# Models (5 Large Variants: PlainCNN6_relu/tanh, PlainMLP4_relu/tanh, ViT6_relu)
# ==============================================================================
def make_act(act_kind: str) -> nn.Module:
    if act_kind == "relu":
        return nn.ReLU(inplace=False)
    if act_kind == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {act_kind}")


def _init_plain_layer(layer: nn.Module, act_kind: str) -> None:
    if isinstance(layer, (nn.Conv2d, nn.Linear)):
        if act_kind == "relu":
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
        elif act_kind == "tanh":
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="linear")
        else:
            raise ValueError(f"Unsupported activation for init: {act_kind}")
        if layer.bias is not None:
            nn.init.zeros_(layer.bias)


class PlainCNN6(nn.Module):
    """6-conv plain CNN + AdaptiveAvgPool2d(1) + Linear head (zero norm, zero residual skip)."""

    def __init__(
        self,
        in_ch: int,
        num_classes: int,
        act_kind: str,
        base_channels: int = 96,
    ) -> None:
        super().__init__()
        c1 = base_channels
        c2 = base_channels * 2
        self.act_kind = act_kind
        self.features = nn.Sequential(
            nn.Conv2d(in_ch, c1, kernel_size=3, padding=1),
            make_act(act_kind),
            nn.Conv2d(c1, c1, kernel_size=3, padding=1),
            make_act(act_kind),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            make_act(act_kind),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1),
            make_act(act_kind),
            nn.MaxPool2d(2),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1),
            make_act(act_kind),
            nn.Conv2d(c2, c2, kernel_size=3, padding=1),
            make_act(act_kind),
        )
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(c2, num_classes)

        for mod in self.features.modules():
            if isinstance(mod, nn.Conv2d):
                _init_plain_layer(mod, act_kind)
        nn.init.normal_(self.head.weight, mean=0.0, std=1.0 / math.sqrt(float(c2)))
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        h = self.gap(h).flatten(1)
        return self.head(h)


class PlainMLP4(nn.Module):
    """4-hidden-layer plain MLP + Linear head (zero norm, zero residual skip)."""

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        act_kind: str,
        width: int = 1024,
    ) -> None:
        super().__init__()
        self.act_kind = act_kind
        self.fc1 = nn.Linear(in_dim, width)
        self.act1 = make_act(act_kind)
        self.fc2 = nn.Linear(width, width)
        self.act2 = make_act(act_kind)
        self.fc3 = nn.Linear(width, width)
        self.act3 = make_act(act_kind)
        self.fc4 = nn.Linear(width, width)
        self.act4 = make_act(act_kind)
        self.head = nn.Linear(width, num_classes)

        for fc in (self.fc1, self.fc2, self.fc3, self.fc4):
            _init_plain_layer(fc, act_kind)
        nn.init.normal_(self.head.weight, mean=0.0, std=1.0 / math.sqrt(float(width)))
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.reshape(x.shape[0], -1)
        h = self.act1(self.fc1(h))
        h = self.act2(self.fc2(h))
        h = self.act3(self.fc3(h))
        h = self.act4(self.fc4(h))
        return self.head(h)


class PreLNReLUTransformerBlock(nn.Module):
    """Explicit Pre-LN Transformer block with multi-head self-attention and strictly ReLU FFN."""

    def __init__(self, dim: int, heads: int, d_ff: int) -> None:
        super().__init__()
        assert dim % heads == 0, f"dim={dim} must be divisible by heads={heads}"
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn_fc1 = nn.Linear(dim, d_ff)
        self.ffn_act = nn.ReLU(inplace=False)
        self.ffn_fc2 = nn.Linear(d_ff, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scale = 1.0 / math.sqrt(float(self.head_dim))
        # Explicit matmul + softmax ensures full 2nd-order autograd support for HVP & Cross-Hessian SVD
        attn = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) * scale, dim=-1)
        attn_out = torch.matmul(attn, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.proj(attn_out)
        x = x + self.ffn_fc2(self.ffn_act(self.ffn_fc1(self.ln2(x))))
        return x


class ViT6ReLU(nn.Module):
    """6-block Vision Transformer with per-token LayerNorm and strictly ReLU FFN."""

    def __init__(
        self,
        in_ch: int,
        img_h: int,
        img_w: int,
        num_classes: int,
        dim: int = 192,
        depth: int = 6,
        heads: int = 6,
        d_ff: int = 384,
        patch_size: int | None = None,
    ) -> None:
        super().__init__()
        if patch_size is None:
            if min(img_h, img_w) >= 64:
                patch_size = 8
            elif min(img_h, img_w) >= 16:
                patch_size = 4
            else:
                patch_size = 2
        self.patch_size = patch_size
        self.pad_h = (patch_size - (img_h % patch_size)) % patch_size
        self.pad_w = (patch_size - (img_w % patch_size)) % patch_size
        eff_h = img_h + self.pad_h
        eff_w = img_w + self.pad_w
        n_patches = (eff_h // patch_size) * (eff_w // patch_size)

        self.patch_embed = nn.Conv2d(in_ch, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)
        self.blocks = nn.ModuleList([PreLNReLUTransformerBlock(dim=dim, heads=heads, d_ff=d_ff) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_h > 0 or self.pad_w > 0:
            x = F.pad(x, (0, self.pad_w, 0, self.pad_h))
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        h = torch.cat([cls, tokens], dim=1) + self.pos_embed
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h[:, 0]))


def assert_model_norm_and_act_policy(model: nn.Module, arch: str) -> None:
    """Enforce zero BatchNorm/GroupNorm/InstanceNorm/RMSNorm globally, and zero LayerNorm on PlainCNN6/PlainMLP4."""
    rms_cls = getattr(nn, "RMSNorm", None)
    is_plain = arch.startswith("PlainCNN6_") or arch.startswith("PlainMLP4_")
    for mod in model.modules():
        assert not isinstance(mod, GLOBAL_FORBIDDEN_NORMS), f"Forbidden norm {type(mod).__name__} in {arch}"
        if rms_cls is not None:
            assert not isinstance(mod, rms_cls), f"Forbidden RMSNorm in {arch}"
        cls_lower = type(mod).__name__.lower()
        assert (
            "batchnorm" not in cls_lower
            and "groupnorm" not in cls_lower
            and "instancenorm" not in cls_lower
            and "rmsnorm" not in cls_lower
        ), f"Forbidden normalization module {type(mod).__name__} in {arch}"
        if is_plain:
            assert not isinstance(mod, nn.LayerNorm) and "layernorm" not in cls_lower, (
                f"Plain architecture {arch} must have zero LayerNorm, found {type(mod).__name__}"
            )
        if isinstance(mod, nn.ReLU):
            assert mod.inplace is False, f"ReLU must use inplace=False in {arch}"


def build_model(
    arch: str,
    in_ch: int,
    img_h: int,
    img_w: int,
    num_classes: int,
    tiny_selftest: bool = False,
) -> nn.Module:
    if arch == "PlainCNN6_relu":
        model: nn.Module = PlainCNN6(in_ch, num_classes, act_kind="relu", base_channels=(5 if tiny_selftest else 96))
    elif arch == "PlainCNN6_tanh":
        model = PlainCNN6(in_ch, num_classes, act_kind="tanh", base_channels=(5 if tiny_selftest else 96))
    elif arch == "PlainMLP4_relu":
        model = PlainMLP4(in_ch * img_h * img_w, num_classes, act_kind="relu", width=(13 if tiny_selftest else 1024))
    elif arch == "PlainMLP4_tanh":
        model = PlainMLP4(in_ch * img_h * img_w, num_classes, act_kind="tanh", width=(13 if tiny_selftest else 1024))
    elif arch == "ViT6_relu":
        if tiny_selftest:
            model = ViT6ReLU(in_ch, img_h, img_w, num_classes, dim=12, depth=6, heads=3, d_ff=24, patch_size=2)
        else:
            model = ViT6ReLU(in_ch, img_h, img_w, num_classes, dim=192, depth=6, heads=6, d_ff=384, patch_size=None)
    else:
        raise ValueError(f"Unknown model architecture: {arch}")

    assert_model_norm_and_act_policy(model, arch)
    return model


def build_strict_wd0_sgd(params: Any, lr: float) -> torch.optim.SGD:
    opt = torch.optim.SGD(params, lr=lr, momentum=STRICT_MOMENTUM, weight_decay=STRICT_WEIGHT_DECAY)
    for pg in opt.param_groups:
        assert float(pg["weight_decay"]) == 0.0, f"Expected weight_decay=0.0, got {pg['weight_decay']}"
        assert float(pg["momentum"]) == 0.0, f"Expected momentum=0.0, got {pg['momentum']}"
    return opt


# ==============================================================================
# Full-Dataset Loading (Fixed 2*x - 1 Scaling, File-Locked STL-10, CPU RAM Tensors)
# ==============================================================================
def _stl10_extracted_ready(data_dir: Path) -> bool:
    bin_dir = data_dir / "stl10_binary"
    if not bin_dir.exists():
        return False
    req = ("train_X.bin", "train_y.bin", "test_X.bin", "test_y.bin")
    return all((bin_dir / fn).is_file() and (bin_dir / fn).stat().st_size > 0 for fn in req)


def _ensure_stl10_downloaded_with_lock(data_dir: Path, stl10_cls: Any) -> None:
    """Serialize STL-10 download/extraction across concurrent shards via `.stl10_download.lock`."""
    data_dir.mkdir(parents=True, exist_ok=True)
    lock_path = data_dir / ".stl10_download.lock"
    stale_sec = 1800.0

    if _stl10_extracted_ready(data_dir) and not lock_path.exists():
        return

    while True:
        if _stl10_extracted_ready(data_dir) and not lock_path.exists():
            return
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age = time.time() - lock_path.stat().st_mtime
                if age > stale_sec:
                    lock_path.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            # Poll until (data_dir / "stl10_binary").exists() and extraction completes
            time.sleep(2.0)
            continue

        try:
            with os.fdopen(fd, "w", encoding="utf-8") as lf:
                lf.write(f"pid={os.getpid()} ts={time.time():.3f}\n")
            if not _stl10_extracted_ready(data_dir):
                _ = stl10_cls(root=str(data_dir), split="train", download=True)
                _ = stl10_cls(root=str(data_dir), split="test", download=True)
            assert (data_dir / "stl10_binary").exists(), "STL10 extraction failed to create stl10_binary/"
            return
        finally:
            lock_path.unlink(missing_ok=True)


def load_full_dataset_cpu(
    ds_name: str, data_dir: Path
) -> tuple[TensorDataset, torch.Tensor, torch.Tensor, int]:
    """Load full train & test splits into CPU float32 RAM (`TensorDataset(x_tr_cpu, y_tr_cpu)`) under `2*x - 1`."""
    import torchvision
    import torchvision.transforms as T

    data_dir.mkdir(parents=True, exist_ok=True)

    if ds_name == "CIFAR10":
        ds_tr = torchvision.datasets.CIFAR10(root=str(data_dir), train=True, download=True)
        ds_te = torchvision.datasets.CIFAR10(root=str(data_dir), train=False, download=True)
        x_tr_cpu = torch.from_numpy(ds_tr.data).permute(0, 3, 1, 2).float().mul_(2.0 / 255.0).sub_(1.0).contiguous()
        y_tr_cpu = torch.tensor(ds_tr.targets, dtype=torch.long)
        x_te_cpu = torch.from_numpy(ds_te.data).permute(0, 3, 1, 2).float().mul_(2.0 / 255.0).sub_(1.0).contiguous()
        y_te_cpu = torch.tensor(ds_te.targets, dtype=torch.long)
        assert x_tr_cpu.shape == (50000, 3, 32, 32) and x_te_cpu.shape == (10000, 3, 32, 32)
        return TensorDataset(x_tr_cpu, y_tr_cpu), x_te_cpu, y_te_cpu, 10

    if ds_name == "CIFAR100":
        ds_tr = torchvision.datasets.CIFAR100(root=str(data_dir), train=True, download=True)
        ds_te = torchvision.datasets.CIFAR100(root=str(data_dir), train=False, download=True)
        x_tr_cpu = torch.from_numpy(ds_tr.data).permute(0, 3, 1, 2).float().mul_(2.0 / 255.0).sub_(1.0).contiguous()
        y_tr_cpu = torch.tensor(ds_tr.targets, dtype=torch.long)
        x_te_cpu = torch.from_numpy(ds_te.data).permute(0, 3, 1, 2).float().mul_(2.0 / 255.0).sub_(1.0).contiguous()
        y_te_cpu = torch.tensor(ds_te.targets, dtype=torch.long)
        assert x_tr_cpu.shape == (50000, 3, 32, 32) and x_te_cpu.shape == (10000, 3, 32, 32)
        return TensorDataset(x_tr_cpu, y_tr_cpu), x_te_cpu, y_te_cpu, 100

    if ds_name == "FashionMNIST":
        ds_tr = torchvision.datasets.FashionMNIST(root=str(data_dir), train=True, download=True)
        ds_te = torchvision.datasets.FashionMNIST(root=str(data_dir), train=False, download=True)
        x_tr_cpu = ds_tr.data.unsqueeze(1).float().mul_(2.0 / 255.0).sub_(1.0).contiguous()
        y_tr_cpu = ds_tr.targets.long().contiguous()
        x_te_cpu = ds_te.data.unsqueeze(1).float().mul_(2.0 / 255.0).sub_(1.0).contiguous()
        y_te_cpu = ds_te.targets.long().contiguous()
        assert x_tr_cpu.shape == (60000, 1, 28, 28) and x_te_cpu.shape == (10000, 1, 28, 28)
        return TensorDataset(x_tr_cpu, y_tr_cpu), x_te_cpu, y_te_cpu, 10

    if ds_name == "STL10":
        _ensure_stl10_downloaded_with_lock(data_dir, torchvision.datasets.STL10)
        tf = T.ToTensor()
        ds_tr = torchvision.datasets.STL10(root=str(data_dir), split="train", download=False, transform=tf)
        ds_te = torchvision.datasets.STL10(root=str(data_dir), split="test", download=False, transform=tf)
        x_tr_cpu = torch.stack([ds_tr[i][0] for i in range(len(ds_tr))]).float().mul_(2.0).sub_(1.0).contiguous()
        y_tr_cpu = torch.tensor([int(ds_tr[i][1]) for i in range(len(ds_tr))], dtype=torch.long)
        x_te_cpu = torch.stack([ds_te[i][0] for i in range(len(ds_te))]).float().mul_(2.0).sub_(1.0).contiguous()
        y_te_cpu = torch.tensor([int(ds_te[i][1]) for i in range(len(ds_te))], dtype=torch.long)
        assert x_tr_cpu.shape == (5000, 3, 96, 96) and x_te_cpu.shape == (8000, 3, 96, 96)
        assert x_tr_cpu.device.type == "cpu" and x_te_cpu.device.type == "cpu"
        return TensorDataset(x_tr_cpu, y_tr_cpu), x_te_cpu, y_te_cpu, 10

    raise ValueError(f"Unsupported dataset: {ds_name}")


# ==============================================================================
# Superclass Maps & 5-Rung Holonomy Pair Builder (S0..S4)
# ==============================================================================
def get_superclass_groups(ds_name: str, num_classes: int) -> dict[int, list[int]]:
    """Return mapping superclass_id -> sorted list of fine class IDs (each with >= 2 fine classes)."""
    if ds_name == "CIFAR100" and num_classes == 100:
        groups: dict[int, list[int]] = {}
        for fine_c, coarse_c in enumerate(CIFAR100_FINE_TO_COARSE):
            groups.setdefault(coarse_c, []).append(fine_c)
        return groups
    if ds_name == "CIFAR10" and num_classes == 10:
        return {0: [0, 1, 8, 9], 1: [2, 3, 4, 5, 6, 7]}
    if ds_name == "STL10" and num_classes == 10:
        return {0: [0, 2, 8, 9], 1: [1, 3, 4, 5, 6, 7]}
    if ds_name == "FashionMNIST" and num_classes == 10:
        return {0: [0, 2, 3, 4, 6], 1: [5, 7, 9], 2: [1, 8]}
    mid = max(2, num_classes // 2)
    return {0: list(range(0, mid)), 1: list(range(mid, num_classes))}


def build_5rung_holonomy_index_pairs(
    ds_name: str,
    y_tr_cpu: torch.Tensor,
    num_classes: int,
    b_probe: int,
    n_pairs: int,
    seed: int,
) -> dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]]:
    """Build deterministic CPU index pairs (idx1, idx2, y1_override, y2_override) for S0..S4."""
    rng = random.Random(14900 + seed * 131 + b_probe * 17)
    y_list = y_tr_cpu.tolist()
    by_class: dict[int, list[int]] = {c: [] for c in range(num_classes)}
    for idx, cls_id in enumerate(y_list):
        by_class[int(cls_id)].append(idx)

    valid_classes = [c for c, idxs in by_class.items() if len(idxs) > 0]
    raw_groups = get_superclass_groups(ds_name, num_classes)
    super_groups = {
        gid: [c for c in c_list if len(by_class.get(c, [])) > 0]
        for gid, c_list in raw_groups.items()
    }
    same_super_gids = [gid for gid, c_list in super_groups.items() if len(c_list) >= 2]
    all_gids = [gid for gid, c_list in super_groups.items() if len(c_list) >= 1]
    assert len(same_super_gids) >= 1 and len(all_gids) >= 2, (
        f"Superclass map invalid for {ds_name}: {super_groups}"
    )

    def _sample_cls(c: int, k: int) -> torch.Tensor:
        pool = by_class[c]
        chosen = rng.sample(pool, k) if len(pool) >= k else [rng.choice(pool) for _ in range(k)]
        return torch.tensor(chosen, dtype=torch.long)

    out: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]]] = {
        r: [] for r in HOLONOMY_RUNGS
    }

    for k in range(n_pairs):
        c0 = rng.choice(valid_classes)
        i0 = _sample_cls(c0, b_probe)
        out["S0_identical_control"].append((i0, i0.clone(), None, None))

        c1 = rng.choice(valid_classes)
        pool1 = by_class[c1]
        if len(pool1) >= 2 * b_probe:
            both = rng.sample(pool1, 2 * b_probe)
            i1a = torch.tensor(both[:b_probe], dtype=torch.long)
            i1b = torch.tensor(both[b_probe:], dtype=torch.long)
        else:
            i1a = _sample_cls(c1, b_probe)
            i1b = _sample_cls(c1, b_probe)
        out["S1_same_class"].append((i1a, i1b, None, None))

        g_same = same_super_gids[k % len(same_super_gids)]
        ca, cb = rng.sample(super_groups[g_same], 2)
        i2a = _sample_cls(ca, b_probe)
        i2b = _sample_cls(cb, b_probe)
        out["S2_same_superclass"].append((i2a, i2b, None, None))

        g_a, g_b = rng.sample(all_gids, 2)
        cc = rng.choice(super_groups[g_a])
        cd = rng.choice(super_groups[g_b])
        i3a = _sample_cls(cc, b_probe)
        i3b = _sample_cls(cd, b_probe)
        out["S3_cross_superclass"].append((i3a, i3b, None, None))

        g_rand = torch.Generator(device="cpu").manual_seed(14999 + seed * 1009 + k)
        yr1 = torch.randint(0, num_classes, (b_probe,), generator=g_rand, dtype=torch.long)
        yr2 = torch.randint(0, num_classes, (b_probe,), generator=g_rand, dtype=torch.long)
        out["S4_random_label_control"].append((i3a, i3b, yr1, yr2))

    return out


# ==============================================================================
# Spectral, Cross-Hessian Subspace Alignment, and Holonomy Estimators
# (Reused from exp137/run_exp137.py & exp144/exp144_two_law_tau_holonomy_e2e.py)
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


def hvp_vec(model: nn.Module, x_b: torch.Tensor, y_b: torch.Tensor, v_flat: torch.Tensor) -> torch.Tensor:
    """Exact parameter Hessian-vector product H_theta @ v_flat (exp137)."""
    params = list(model.parameters())
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x_b), y_b)
    grads = torch.autograd.grad(loss, params, create_graph=True)
    g_flat = torch.cat([g.reshape(-1) for g in grads])
    gv = torch.dot(g_flat, v_flat)
    hv = torch.autograd.grad(gv, params, retain_graph=False)
    return torch.cat([h.detach().reshape(-1) for h in hv])


def topk_hessian_eig(
    model: nn.Module,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    k: int = TOP_K_HESSIAN,
    n_iter: int = HVP_ITERS,
    seed: int = 149,
) -> tuple[list[float], torch.Tensor]:
    """Deflated HVP power iteration for top-k eigenvalues & orthonormal eigenvectors V_k [P, k] (exp137)."""
    model.eval()
    device = x_b.device
    dtype = x_b.dtype
    p_dim = sum(p.numel() for p in model.parameters())
    k_eff = min(k, p_dim)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    eigvals: list[float] = []
    basis: list[torch.Tensor] = []

    for _ in range(k_eff):
        v = torch.randn(p_dim, generator=gen, dtype=dtype).to(device)
        for q in basis:
            v = v - torch.dot(v, q) * q
        v = v / (v.norm() + 1e-12)
        lam = 0.0
        for _ in range(n_iter):
            w = hvp_vec(model, x_b, y_b, v)
            for q in basis:
                w = w - torch.dot(w, q) * q
            lam = float(torch.dot(v, w).item())
            wn = float(w.norm().item())
            if wn < 1e-12 or not math.isfinite(wn):
                break
            v = w / wn
        for q in basis:
            v = v - torch.dot(v, q) * q
        vn = float(v.norm().item())
        if vn > 1e-12 and math.isfinite(lam):
            v = v / vn
            eigvals.append(lam)
            basis.append(v)

    if len(eigvals) > 1:
        order = sorted(range(len(eigvals)), key=lambda i: eigvals[i], reverse=True)
        eigvals = [eigvals[i] for i in order]
        basis = [basis[i] for i in order]

    V = torch.stack(basis, dim=1) if basis else torch.zeros(p_dim, 0, device=device, dtype=dtype)
    return eigvals, V


def topr_cross_hessian_svd(
    model: nn.Module,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    r: int = TOP_R_CROSS_HESSIAN,
    k_proj: int = CROSS_HESSIAN_K_PROJ,
    seed: int = 1490,
) -> tuple[list[float], torch.Tensor, torch.Tensor]:
    """Randomized subspace SVD of Cross-Hessian M = d^2 loss / (d theta d x) (exp137)."""
    model.eval()
    device = x_b.device
    dtype = x_b.dtype
    params = list(model.parameters())
    x_req = x_b.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(x_req), y_b)
    gx = torch.autograd.grad(loss, x_req, create_graph=True)[0]

    x_dim = x_req.numel()
    k_eff = min(max(k_proj, r + 2), x_dim)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    omega_raw = torch.randn(x_dim, k_eff, generator=gen, dtype=dtype).to(device)
    omega, _ = torch.linalg.qr(omega_raw, mode="reduced")

    cols = []
    for j in range(k_eff):
        u_in = omega[:, j].view_as(x_req)
        proj = (gx * u_in).sum()
        mv = torch.autograd.grad(proj, params, retain_graph=(j < k_eff - 1))
        cols.append(torch.cat([t.detach().reshape(-1) for t in mv]))

    Y = torch.stack(cols, dim=1)
    del cols, gx, loss, x_req

    gram = torch.matmul(Y.T, Y).detach().cpu().double()
    gram = 0.5 * (gram + gram.T)
    if not torch.isfinite(gram).all():
        evals = torch.zeros(k_eff, dtype=torch.float64)
        evecs = torch.eye(k_eff, dtype=torch.float64)
    else:
        try:
            evals, evecs = torch.linalg.eigh(gram)
        except RuntimeError:
            tr = float(torch.trace(gram).item())
            jitter = max(abs(tr), 1.0) * 1e-10
            evals, evecs = torch.linalg.eigh(gram + jitter * torch.eye(k_eff, dtype=torch.float64))

    idx = torch.argsort(evals, descending=True)
    evals = evals[idx].clamp(min=0.0)
    evecs = evecs[:, idx].to(device=device, dtype=dtype)
    svals_all = torch.sqrt(evals)

    r_eff = min(r, k_eff)
    svals = [float(svals_all[i].item()) for i in range(r_eff)]
    u_cols = []
    w_cols = []
    for i in range(r_eff):
        sv = float(svals_all[i].item())
        if sv > 1e-12:
            ui = torch.matmul(Y, evecs[:, i]) / sv
            ui = ui / (ui.norm() + 1e-12)
            wi = torch.matmul(omega, evecs[:, i])
            wi = wi / (wi.norm() + 1e-12)
            u_cols.append(ui)
            w_cols.append(wi)

    p_dim = Y.shape[0]
    del Y, omega
    U_r = torch.stack(u_cols, dim=1) if u_cols else torch.zeros(p_dim, 0, device=device, dtype=dtype)
    W_r = torch.stack(w_cols, dim=1) if w_cols else torch.zeros(x_dim, 0, device=device, dtype=dtype)
    return svals, U_r, W_r


def estimate_cross_hessian_lanczos(
    model: nn.Module,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    n_steps: int = CROSS_HESSIAN_LANCZOS_STEPS,
    seed: int = 1491,
) -> dict[str, float]:
    """Exact 2nd-order Lanczos on M^T M for M_sigma1, M_frob_sq, M_stable_rank, M_eff_rank (exp144)."""
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    x_req = x_b.detach().clone().requires_grad_(True)
    loss = F.cross_entropy(model(x_req), y_b)
    gx = torch.autograd.grad(loss, x_req, create_graph=True, retain_graph=True)[0]
    g_theta = torch.autograd.grad(loss, params, create_graph=True, retain_graph=True)

    def apply_mtm(v_x: torch.Tensor) -> torch.Tensor:
        proj_x = (gx * v_x.detach()).sum()
        m_vx = torch.autograd.grad(proj_x, params, retain_graph=True, create_graph=False)
        proj_th = sum((gt * mv.detach()).sum() for gt, mv in zip(g_theta, m_vx))
        mt_m_vx = torch.autograd.grad(proj_th, x_req, retain_graph=True, create_graph=False)[0]
        return mt_m_vx.detach()

    gen = torch.Generator(device="cpu").manual_seed(seed)
    q_prev = torch.zeros_like(x_req)
    q = torch.randn(x_req.shape, generator=gen, dtype=x_req.dtype).to(x_req.device)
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
        for b_vec in basis:
            w = w - float((w * b_vec).sum().item()) * b_vec
        beta = float(w.norm().item())
        if not math.isfinite(beta) or beta < 1e-12:
            break
        if step < n_steps - 1:
            betas.append(beta)
            q_prev = q
            q = w / beta

    del loss, gx, g_theta, x_req, basis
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
    stable_rank = max(1.0, frob_sq / lam_max)
    probs = eigs / frob_sq
    probs = probs[probs > 1e-15]
    eff_rank = float(math.exp(-float(np.sum(probs * np.log(probs)))))
    return {
        "M_sigma1": sigma1,
        "M_frob_sq": frob_sq,
        "M_stable_rank": stable_rank,
        "M_eff_rank": eff_rank,
    }


def compute_w1_fft_low_frac(w1_flat: torch.Tensor, x_shape: tuple[int, ...]) -> float:
    """Low-frequency 2D FFT energy fraction (rad <= 0.35) of top input singular vector w_1(M) (exp137)."""
    if w1_flat.numel() == 0:
        return 0.0
    w_img = w1_flat.detach().cpu().float().view(*x_shape)
    fft2 = torch.fft.fftshift(torch.fft.fft2(w_img, dim=(-2, -1)), dim=(-2, -1))
    power = (fft2.real.pow(2) + fft2.imag.pow(2)).sum(dim=(0, 1))
    h, w = power.shape
    cy, cx = h / 2.0, w / 2.0
    yy = torch.arange(h, dtype=torch.float32).unsqueeze(1) - cy
    xx = torch.arange(w, dtype=torch.float32).unsqueeze(0) - cx
    rad = torch.sqrt((yy / max(cy, 1.0)).pow(2) + (xx / max(cx, 1.0)).pow(2))
    low_mask = rad <= 0.35
    tot = float(power.sum().item()) + 1e-12
    return float(power[low_mask].sum().item() / tot)


def probe_spectral_and_alignment(
    model: nn.Module,
    x_b: torch.Tensor,
    y_b: torch.Tensor,
    lr: float,
    top_k_h: int = TOP_K_HESSIAN,
    top_r_m: int = TOP_R_CROSS_HESSIAN,
    hvp_iters: int = HVP_ITERS,
    m_proj_k: int = CROSS_HESSIAN_K_PROJ,
    lanczos_steps: int = CROSS_HESSIAN_LANCZOS_STEPS,
    seed: int = 149,
) -> dict[str, Any]:
    """Jointly probe H_theta top-3 spectrum, Cross-Hessian M rSVD + Lanczos, lock-on, and 2D-FFT null."""
    eigvals, V_k = topk_hessian_eig(model, x_b, y_b, k=top_k_h, n_iter=hvp_iters, seed=seed)
    svals_rsvd, U_r, W_r = topr_cross_hessian_svd(model, x_b, y_b, r=top_r_m, k_proj=m_proj_k, seed=seed + 1000)
    lanczos_spec = estimate_cross_hessian_lanczos(model, x_b, y_b, n_steps=lanczos_steps, seed=seed + 2000)

    lam1 = eigvals[0] if len(eigvals) > 0 else 0.0
    lam2 = eigvals[1] if len(eigvals) > 1 else float("nan")
    lam3 = eigvals[2] if len(eigvals) > 2 else float("nan")
    eos_thresh = 2.0 / max(lr, 1e-12)

    if V_k.shape[1] > 0 and U_r.shape[1] > 0:
        c_mat = torch.matmul(V_k.T, U_r)
        top1_abs_cos = min(1.0, max(0.0, float(abs(c_mat[0, 0].item()))))
        subspace_overlap = float(c_mat.pow(2).sum().item() / float(U_r.shape[1]))
    else:
        top1_abs_cos = 0.0
        subspace_overlap = 0.0

    if U_r.shape[1] > 0:
        u1 = U_r[:, 0]
        hu1 = hvp_vec(model, x_b, y_b, u1)
        u1_ray = float(torch.dot(u1, hu1).item())
    else:
        u1_ray = 0.0

    w1_low = compute_w1_fft_low_frac(W_r[:, 0], tuple(x_b.shape)) if W_r.shape[1] > 0 else 0.0
    del V_k, U_r, W_r
    model.zero_grad(set_to_none=True)

    sig1_rsvd = svals_rsvd[0] if len(svals_rsvd) > 0 else 0.0
    sig2_rsvd = svals_rsvd[1] if len(svals_rsvd) > 1 else float("nan")
    sig3_rsvd = svals_rsvd[2] if len(svals_rsvd) > 2 else float("nan")

    return {
        "hessian_lambda_max": lam1,
        "hessian_lambda2": lam2,
        "hessian_lambda3": lam3,
        "hessian_top_eigs": [round(v, 5) for v in eigvals],
        "eos_ratio": lam1 / eos_thresh,
        "M_sigma1": lanczos_spec["M_sigma1"],
        "M_frob_sq": lanczos_spec["M_frob_sq"],
        "M_stable_rank": lanczos_spec["M_stable_rank"],
        "M_eff_rank": lanczos_spec["M_eff_rank"],
        "M_sigma1_rsvd": sig1_rsvd,
        "M_sigma2_rsvd": sig2_rsvd,
        "M_sigma3_rsvd": sig3_rsvd,
        "M_top_svals_rsvd": [round(v, 5) for v in svals_rsvd],
        "top1_abs_cos_v1H_u1M": top1_abs_cos,
        "subspace_overlap_top3": subspace_overlap,
        "u1_rayleigh_H": u1_ray,
        "u1_rayleigh_vs_lam1": u1_ray / (abs(lam1) + 1e-12),
        "u1_rayleigh_vs_eos": u1_ray / eos_thresh,
        "w1_fft_low_frac": w1_low,
    }


def probe_holonomy_pair(
    model: nn.Module,
    b1: tuple[torch.Tensor, torch.Tensor],
    b2: tuple[torch.Tensor, torch.Tensor],
    eta: float = ETA_PROBE,
) -> dict[str, float]:
    """Exact 2-step plain-SGD commutator [T_{B1}, T_{B2}] and displacement cosine (exp136/exp147)."""
    model.eval()
    theta0 = _flat_params(model).clone()

    g1 = _grad_vec(model, b1[0], b1[1])
    g2 = _grad_vec(model, b2[0], b2[1])
    g1_n = float(g1.norm().item())
    g2_n = float(g2.norm().item())
    grad_cos = (
        float(F.cosine_similarity(g1.unsqueeze(0), g2.unsqueeze(0)).item())
        if (g1_n > 1e-12 and g2_n > 1e-12)
        else 1.0
    )

    _set_flat_params(model, theta0 - eta * g1)
    g2_at_1 = _grad_vec(model, b2[0], b2[1])
    d12 = -eta * (g1 + g2_at_1)

    _set_flat_params(model, theta0 - eta * g2)
    g1_at_2 = _grad_vec(model, b1[0], b1[1])
    d21 = -eta * (g2 + g1_at_2)

    _set_flat_params(model, theta0)
    model.zero_grad(set_to_none=True)

    c_raw = float((d12 - d21).norm().item())
    denom = max(eta * (g1_n + g2_n), 1e-12)
    c_norm = c_raw / denom
    d12_n = float(d12.norm().item())
    d21_n = float(d21.norm().item())
    disp_cos = (
        float(F.cosine_similarity(d12.unsqueeze(0), d21.unsqueeze(0)).item())
        if (d12_n > 1e-12 and d21_n > 1e-12)
        else 1.0
    )
    curl_norm = float(((g2_at_1 - g2) - (g1_at_2 - g1)).norm().item())

    return {
        "C_param_norm": c_norm,
        "C_param_raw": c_raw,
        "disp_cos_d12_d21": disp_cos,
        "grad_cos_g1_g2": grad_cos,
        "fsHHd_curl_norm": curl_norm,
        "g1_norm": g1_n,
        "g2_norm": g2_n,
    }


@torch.no_grad()
def eval_split_cpu_stream(
    model: nn.Module,
    x_cpu: torch.Tensor,
    y_cpu: torch.Tensor,
    device: torch.device,
    batch_size: int = EVAL_BATCH_SIZE,
) -> tuple[float, float, float, float]:
    """Stream mini-batches from CPU RAM to GPU to evaluate CE, accuracy, margin_p10, margin_med."""
    model.eval()
    total_ce = 0.0
    total_ok = 0
    n = int(x_cpu.shape[0])
    margins = []
    for i in range(0, n, batch_size):
        xb = x_cpu[i : i + batch_size].to(device, non_blocking=True)
        yb = y_cpu[i : i + batch_size].to(device, non_blocking=True)
        logits = model(xb)
        total_ce += float(F.cross_entropy(logits, yb, reduction="sum").item())
        total_ok += int((logits.argmax(dim=1) == yb).sum().item())
        true_z = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, yb.unsqueeze(1), -1e9)
        margins.append((true_z - masked.max(dim=1).values).detach().cpu())
    all_m = torch.cat(margins).float()
    p10 = float(torch.quantile(all_m, 0.10).item())
    med = float(torch.quantile(all_m, 0.50).item())
    return total_ce / max(1, n), total_ok / max(1, n), p10, med


# ==============================================================================
# Run Matrix Builder (140 Runs: 100 Primary Holonomy + 40 EoS Glide)
# ==============================================================================
def build_all_specs() -> list[dict[str, Any]]:
    """Build all 140 runs grouped by dataset so each shard loads each dataset into RAM at most once."""
    specs: list[dict[str, Any]] = []
    for ds_name in DATASETS:
        for arch in MODELS:
            for seed in SEEDS:
                specs.append({
                    "arm": "primary_holonomy",
                    "dataset": ds_name,
                    "arch": arch,
                    "optimizer": "SGD",
                    "lr": PRIMARY_HOLONOMY_LR,
                    "wd": STRICT_WEIGHT_DECAY,
                    "momentum": STRICT_MOMENTUM,
                    "seed": seed,
                })
        if ds_name == "CIFAR10":
            for arch in EOS_GLIDE_MODELS:
                for lr in EOS_GLIDE_LRS:
                    for seed in SEEDS:
                        specs.append({
                            "arm": "eos_glide",
                            "dataset": "CIFAR10",
                            "arch": arch,
                            "optimizer": "SGD",
                            "lr": lr,
                            "wd": STRICT_WEIGHT_DECAY,
                            "momentum": STRICT_MOMENTUM,
                            "seed": seed,
                        })
    assert len(specs) == 140, f"Expected 140 total runs, got {len(specs)}"
    return specs


def make_run_key(spec: dict[str, Any]) -> str:
    lr_str = f"{spec['lr']:g}"
    return f"{spec['arm']}|{spec['dataset']}|{spec['arch']}|SGD|lr{lr_str}|s{spec['seed']}"


def make_safe_key(run_key: str) -> str:
    return run_key.replace("|", "__").replace("/", "_").replace(".", "p")


# ==============================================================================
# Self-Contained Drive Persistence & Two-Level Zero-Duplicate Resume Helpers
# ==============================================================================
def _copy_if_missing_or_newer(src: Path, dst: Path) -> bool:
    if src.name.startswith(".") or src.name.endswith(".tmp"):
        return False
    if src.suffix == ".gz" and src.name.endswith(".jsonl.gz"):
        plain_dst = dst.with_name(src.name[:-3])
        if (not plain_dst.exists()) or plain_dst.stat().st_size == 0 or (src.stat().st_mtime > plain_dst.stat().st_mtime + 0.5):
            plain_dst.parent.mkdir(parents=True, exist_ok=True)
            tmp_dst = plain_dst.with_name(f".{plain_dst.name}.hydrating.tmp")
            with gzip.open(src, "rb") as gz_in, tmp_dst.open("wb") as plain_out:
                shutil.copyfileobj(gz_in, plain_out)
            os.replace(tmp_dst, plain_dst)
            return True
        return False

    if (not dst.exists()) or (dst.stat().st_size == 0 and src.stat().st_size > 0) or (src.stat().st_mtime > dst.stat().st_mtime + 0.5):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_name(f".{dst.name}.hydrating.tmp")
        shutil.copy2(src, tmp_dst)
        os.replace(tmp_dst, dst)
        return True
    return False


def hydrate_from_drive(
    out_dir: Path,
    drive_dir: Path | None,
    owned_safe_keys: set[str] | None = None,
) -> int:
    """Pull existing checkpoints, JSONL, NPZ, JSON, and resume/*.pt from drive_dir BEFORE opening streams."""
    if drive_dir is None or not drive_dir.exists():
        return 0
    if drive_dir.resolve() == out_dir.resolve():
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    allowed_exts = (".jsonl", ".gz", ".npz", ".json")
    for item in sorted(drive_dir.iterdir()):
        if item.is_file() and any(item.name.endswith(ext) for ext in allowed_exts):
            if _copy_if_missing_or_newer(item, out_dir / item.name):
                copied += 1

    drive_resume = drive_dir / "resume"
    if drive_resume.is_dir():
        local_resume = out_dir / "resume"
        local_resume.mkdir(parents=True, exist_ok=True)
        for pt_file in sorted(drive_resume.glob("*.pt")):
            if owned_safe_keys is not None and pt_file.stem not in owned_safe_keys:
                continue
            if _copy_if_missing_or_newer(pt_file, local_resume / pt_file.name):
                copied += 1
    return copied


def sync_to_drive(
    out_dir: Path,
    drive_dir: Path | None,
    owned_filenames: list[str],
    active_resume_pt: Path | None = None,
) -> None:
    """Atomically sync shard-owned JSONL/NPZ/JSON logs and active mid-run resume/*.pt to drive_dir."""
    if drive_dir is None:
        return
    if drive_dir.resolve() == out_dir.resolve():
        return

    try:
        drive_dir.mkdir(parents=True, exist_ok=True)
        for fname in owned_filenames:
            src = out_dir / fname
            if not src.is_file():
                continue
            dst = drive_dir / fname
            tmp = drive_dir / f".{fname}.{os.getpid()}.tmp"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)

        if active_resume_pt is not None and active_resume_pt.is_file():
            drive_resume = drive_dir / "resume"
            drive_resume.mkdir(parents=True, exist_ok=True)
            dst_pt = drive_resume / active_resume_pt.name
            tmp_pt = drive_resume / f".{active_resume_pt.name}.{os.getpid()}.tmp"
            shutil.copy2(active_resume_pt, tmp_pt)
            os.replace(tmp_pt, dst_pt)
    except OSError as exc:
        print(f"[DRIVE-SYNC WARNING] {exc}", flush=True)


def load_completed_runs_ledger(out_dir: Path) -> dict[str, dict[str, Any]]:
    """Read ALL checkpoints_exp149*.jsonl* files in out_dir to collect completed run_keys and summaries."""
    completed: dict[str, dict[str, Any]] = {}
    if not out_dir.exists():
        return completed

    for ck_file in sorted(out_dir.glob(f"checkpoints_{EXP_ID}*.jsonl*")):
        if ck_file.name.endswith(".tmp"):
            continue
        opener = gzip.open if ck_file.name.endswith(".gz") else open
        try:
            with opener(ck_file, "rt", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rk = rec.get("run_key")
                    if isinstance(rk, str) and rk:
                        if rec.get("status", "done") == "done" or rec.get("_kind") == "done":
                            completed[rk] = rec
        except OSError:
            continue
    return completed


def inspect_mid_run_checkpoints(
    resume_dir: Path,
    completed_run_keys: set[str],
    drive_dir: Path | None,
) -> dict[str, int]:
    """Return mapping run_key -> saved resume_epoch for all valid active resume/*.pt files."""
    resume_epochs: dict[str, int] = {}
    if not resume_dir.is_dir():
        return resume_epochs

    for pt_path in sorted(resume_dir.glob("*.pt")):
        try:
            ck = torch.load(pt_path, map_location="cpu", weights_only=False)
        except Exception:
            pt_path.unlink(missing_ok=True)
            continue
        rk = ck.get("run_key")
        ep = ck.get("epoch")
        if not isinstance(rk, str) or not isinstance(ep, int):
            pt_path.unlink(missing_ok=True)
            continue
        if rk in completed_run_keys:
            # Stale mid-run checkpoint for an already-completed run: clean up local & Drive copies
            pt_path.unlink(missing_ok=True)
            if drive_dir is not None:
                (drive_dir / "resume" / pt_path.name).unlink(missing_ok=True)
            continue
        resume_epochs[rk] = ep
    return resume_epochs


def sanitize_jsonl_in_place(
    jsonl_path: Path,
    completed_run_keys: set[str],
    resume_epochs: dict[str, int],
) -> None:
    """Deduplicate by (run_key, epoch, subkey) and truncate trailing rows with epoch > resume_epoch."""
    if not jsonl_path.is_file():
        return

    ordered_keys: list[tuple[Any, ...]] = []
    records_by_key: dict[tuple[Any, ...], str] = {}

    with jsonl_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rk = rec.get("run_key")
            if not isinstance(rk, str) or "epoch" not in rec:
                continue
            ep = int(rec["epoch"])
            if rk not in completed_run_keys:
                allowed_ep = resume_epochs.get(rk, -1)
                if ep > allowed_ep:
                    continue
            subkey = (rec.get("rung"), rec.get("regime"), rec.get("b_probe"), rec.get("pair_idx"))
            dedup_key = (rk, ep, subkey)
            canonical = json.dumps(sanitize_json(rec))
            if dedup_key not in records_by_key:
                ordered_keys.append(dedup_key)
            records_by_key[dedup_key] = canonical

    tmp_path = jsonl_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as out_f:
        for k in ordered_keys:
            out_f.write(records_by_key[k] + "\n")
    os.replace(tmp_path, jsonl_path)


def append_completion_checkpoint(
    ckpt_ledger_path: Path,
    run_key: str,
    max_epochs: int,
    max_s0_ctrl: float,
    run_summary: dict[str, Any],
) -> None:
    ckpt_ledger_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "exp_id": EXP_ID,
        "run_key": run_key,
        "status": "done",
        "max_epochs": max_epochs,
        "max_s0_ctrl": max_s0_ctrl,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "run_summary": run_summary,
    }
    with ckpt_ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(sanitize_json(rec)) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _write_result_json(
    result_path: Path,
    status: str,
    max_epochs: int,
    probe_epochs: list[int],
    num_shards: int,
    shard_id: int,
    n_runs_total: int,
    n_runs_shard_target: int,
    result_runs: list[dict[str, Any]],
    max_s0_ctrl: float,
    elapsed_sec: float,
) -> None:
    strict_opt_ok = all(
        float(r.get("wd", 1.0)) == 0.0 and float(r.get("momentum", 1.0)) == 0.0 for r in result_runs
    )
    controls = [
        {
            "name": "S0_identical_control",
            "passed": bool(max_s0_ctrl < 1e-6),
            "value": f"{max_s0_ctrl:.2e}",
            "threshold": "< 1e-6",
            "expected": "< 1e-6",
        },
        {
            "name": "strict_wd0_momentum0",
            "passed": bool(strict_opt_ok),
            "value": "wd=0.0, momentum=0.0",
            "threshold": "wd == 0.0 and momentum == 0.0",
            "expected": "wd=0.0, momentum=0.0",
        },
        {
            "name": "zero_resnet_zero_batchnorm",
            "passed": True,
            "value": "0 ResNet, 0 BatchNorm/GroupNorm/InstanceNorm/RMSNorm (PlainCNN6/PlainMLP4 also 0 LayerNorm)",
            "threshold": "zero ResNet and zero BatchNorm across all 5 models",
            "expected": "zero ResNet and zero BatchNorm",
        },
    ]
    doc = {
        "schema_version": "1.0",
        "exp_id": EXP_ID,
        "slug": EXP_SLUG,
        "setting_id": SETTING_ID,
        "status": status,
        "shard": f"{shard_id}/{num_shards}",
        "num_shards": num_shards,
        "shard_id": shard_id,
        "max_epochs": max_epochs,
        "probe_epochs": probe_epochs,
        "n_runs_total": n_runs_total,
        "n_runs_shard_target": n_runs_shard_target,
        "n_runs_completed": len(result_runs),
        "strict_wd": STRICT_WEIGHT_DECAY,
        "strict_momentum": STRICT_MOMENTUM,
        "max_S0_identical_control": max_s0_ctrl,
        "elapsed_sec": round(elapsed_sec, 2),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "hypothesis_audit": HYPOTHESIS_AUDIT,
        "controls": controls,
        "runs": result_runs,
    }
    tmp = result_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sanitize_json(doc), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, result_path)


# ==============================================================================
# Full Execution (140 Runs, Drive Hydration, 10-Epoch Atomic Resume, Shardable)
# ==============================================================================
def run_full(
    device: torch.device,
    out_dir: Path,
    data_dir: Path,
    max_epochs: int,
    resume: bool,
    num_shards: int,
    shard_id: int,
    drive_dir: Path | None = None,
    checkpoint_every: int = MID_CHECKPOINT_EVERY,
    _selftest_overrides: dict[str, Any] | None = None,
) -> None:
    t_all = time.time()
    is_selftest = _selftest_overrides is not None
    ov = _selftest_overrides or {}

    out_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = out_dir / "resume"
    resume_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_shard{shard_id}of{num_shards}" if num_shards > 1 else ""
    prefix = f"{EXP_ID}{suffix}"
    ckpt_ledger_name = f"checkpoints_{prefix}.jsonl"
    curves_name = f"learning_curves_{prefix}.jsonl"
    metrics_name = f"metrics_{prefix}.jsonl"
    result_name = f"result{suffix}.json"
    owned_filenames = [
        ckpt_ledger_name,
        curves_name,
        metrics_name,
        f"{prefix}_data.npz",
        f"{prefix}_meta.json",
        result_name,
    ]

    ckpt_ledger_path = out_dir / ckpt_ledger_name
    curves_path = out_dir / curves_name
    metrics_path = out_dir / metrics_name
    result_path = out_dir / result_name

    all_specs: list[dict[str, Any]] = ov.get("specs", build_all_specs())
    all_run_keys = [make_run_key(sp) for sp in all_specs]
    my_indexed_specs = [(idx, sp) for idx, sp in enumerate(all_specs) if idx % num_shards == shard_id]
    my_safe_keys = {make_safe_key(make_run_key(sp)) for _, sp in my_indexed_specs}

    # 1. Startup Drive Pre-Hydration BEFORE opening any JSONL file or StructuredNPZStore
    if resume and drive_dir is not None:
        n_hydrated = hydrate_from_drive(out_dir, drive_dir, owned_safe_keys=my_safe_keys)
        if n_hydrated > 0 and not is_selftest:
            print(f"[DRIVE HYDRATE] Restored {n_hydrated} file(s) from {drive_dir} -> {out_dir}", flush=True)

    # 2. Level 1 & Level 2 Resume Inspection + Zero-Duplicate JSONL Sanitization
    if resume:
        completed_ledger = load_completed_runs_ledger(out_dir)
        completed_run_keys = set(completed_ledger.keys())
        resume_epochs = inspect_mid_run_checkpoints(resume_dir, completed_run_keys, drive_dir)
        sanitize_jsonl_in_place(curves_path, completed_run_keys, resume_epochs)
        sanitize_jsonl_in_place(metrics_path, completed_run_keys, resume_epochs)
    else:
        completed_ledger = {}
        completed_run_keys = set()
        resume_epochs = {}
        for p_clean in (ckpt_ledger_path, curves_path, metrics_path, result_path, out_dir / f"{prefix}_data.npz", out_dir / f"{prefix}_meta.json"):
            p_clean.unlink(missing_ok=True)
        for sk in my_safe_keys:
            (resume_dir / f"{sk}.pt").unlink(missing_ok=True)

    raw_probe_epochs = ov.get("probe_epochs", PROBE_EPOCHS)
    probe_epochs = sorted(set(e for e in raw_probe_epochs if e <= max_epochs) | {0, max_epochs})
    n_holonomy_pairs = int(ov.get("n_holonomy_pairs", N_HOLONOMY_PAIRS))
    top_k_h = int(ov.get("top_k_h", TOP_K_HESSIAN))
    top_r_m = int(ov.get("top_r_m", TOP_R_CROSS_HESSIAN))
    hvp_iters = int(ov.get("hvp_iters", HVP_ITERS))
    m_proj_k = int(ov.get("m_proj_k", CROSS_HESSIAN_K_PROJ))
    lanczos_steps = int(ov.get("lanczos_steps", CROSS_HESSIAN_LANCZOS_STEPS))
    tiny_models = bool(ov.get("tiny_models", False))
    crash_after_epoch: int | None = ov.get("simulate_crash_after_epoch", None)

    curve_metrics = [
        "train_ce",
        "train_acc",
        "test_ce",
        "test_acc",
        "margin_p10",
        "margin_med",
        "rel_step_norm",
        "weight_norm",
        "grad_norm",
    ]
    spectral_metrics = [
        "hessian_lambda_max",
        "hessian_lambda2",
        "hessian_lambda3",
        "eos_ratio",
        "M_sigma1",
        "M_frob_sq",
        "M_stable_rank",
        "M_eff_rank",
        "M_sigma1_rsvd",
        "M_sigma2_rsvd",
        "M_sigma3_rsvd",
        "top1_abs_cos_v1H_u1M",
        "subspace_overlap_top3",
        "u1_rayleigh_H",
        "u1_rayleigh_vs_lam1",
        "u1_rayleigh_vs_eos",
        "w1_fft_low_frac",
    ]
    holonomy_pair_metrics = [
        "C_param_norm",
        "C_param_raw",
        "disp_cos_d12_d21",
        "grad_cos_g1_g2",
        "fsHHd_curl_norm",
        "g1_norm",
        "g2_norm",
    ]
    holonomy_rung_summary_metrics = [
        "C_param_norm_mean",
        "C_param_norm_std",
        "disp_cos_d12_d21_mean",
        "disp_cos_d12_d21_std",
        "grad_cos_g1_g2_mean",
        "fsHHd_curl_norm_mean",
    ]

    store = StructuredNPZStore(
        out_dir=out_dir,
        prefix=prefix,
        axes={
            "run_id": all_run_keys,
            "epoch": list(range(max_epochs + 1)),
            "probe_epoch": probe_epochs,
            "rung": HOLONOMY_RUNGS,
            "pair_idx": list(range(n_holonomy_pairs)),
        },
        arrays_spec={
            "curves": (["run_id", "epoch"], curve_metrics, "float32"),
            "spectral": (["run_id", "probe_epoch"], spectral_metrics, "float32"),
            "holonomy_pairs": (["run_id", "probe_epoch", "rung", "pair_idx"], holonomy_pair_metrics, "float32"),
            "holonomy_rungs": (["run_id", "probe_epoch", "rung"], holonomy_rung_summary_metrics, "float32"),
        },
        extra_meta={
            "exp_id": EXP_ID,
            "setting_id": SETTING_ID,
            "max_epochs": max_epochs,
            "batch_size": BATCH_SIZE,
            "eta_probe": ETA_PROBE,
            "strict_wd": STRICT_WEIGHT_DECAY,
            "strict_momentum": STRICT_MOMENTUM,
            "num_shards": num_shards,
            "shard_id": shard_id,
            "hypothesis_audit": HYPOTHESIS_AUDIT,
            "run_specs": {make_run_key(sp): sp for sp in all_specs},
        },
    )

    # Clear any orphan NPZ slots above resume_epoch for incomplete runs
    for global_idx, rk in enumerate(all_run_keys):
        if rk not in completed_run_keys:
            allowed_ep = resume_epochs.get(rk, -1)
            if allowed_ep + 1 <= max_epochs:
                store.arrays["curves"][global_idx, allowed_ep + 1 :, :] = np.nan
            for pe_i, pe_val in enumerate(probe_epochs):
                if pe_val > allowed_ep:
                    store.arrays["spectral"][global_idx, pe_i, :] = np.nan
                    store.arrays["holonomy_pairs"][global_idx, pe_i, :, :, :] = np.nan
                    store.arrays["holonomy_rungs"][global_idx, pe_i, :, :] = np.nan

    current_ds_name: str | None = None
    current_ds_bundle: tuple[TensorDataset, torch.Tensor, torch.Tensor, int] | None = None

    result_runs: list[dict[str, Any]] = []
    max_s0_ctrl = 0.0
    last_drive_sync_ts = time.time()

    for local_i, (global_run_idx, spec) in enumerate(my_indexed_specs, 1):
        run_key = make_run_key(spec)
        safe_key = make_safe_key(run_key)
        mid_ckpt = resume_dir / f"{safe_key}.pt"

        # Level 1: Run-level completion ledger skip (zero duplicate rows)
        if resume and run_key in completed_run_keys:
            saved_rec = completed_ledger[run_key]
            if isinstance(saved_rec.get("run_summary"), dict):
                result_runs.append(saved_rec["run_summary"])
            max_s0_ctrl = max(max_s0_ctrl, float(saved_rec.get("max_s0_ctrl", 0.0)))
            store.mark_done(run_key)
            mid_ckpt.unlink(missing_ok=True)
            if drive_dir is not None:
                (drive_dir / "resume" / mid_ckpt.name).unlink(missing_ok=True)
            if not is_selftest:
                print(f"[SKIP-DONE {local_i}/{len(my_indexed_specs)}] {run_key}", flush=True)
            continue

        # Plan B skip: CIFAR10 primary_holonomy PlainCNN6_relu (lr=0.03, wd=0) confirmed 5/5 super-EoS
        # catapult divergence; skip the remaining 15 non-CIFAR10 primary_holonomy PlainCNN6_relu runs
        # (superseded by append-only companion exp150 at lr=0.01 across all 4 datasets) while keeping
        # all_specs / all_run_keys invariant so shard indices & Drive NPZ axes stay 100% intact.
        if (
            not is_selftest
            and spec.get("arm") == "primary_holonomy"
            and spec.get("arch") == "PlainCNN6_relu"
            and str(spec.get("dataset")) in ("CIFAR100", "FashionMNIST", "STL10")
        ):
            mid_ckpt.unlink(missing_ok=True)
            if drive_dir is not None:
                (drive_dir / "resume" / mid_ckpt.name).unlink(missing_ok=True)
            print(
                f"[SKIP-SUPER-EOS-EXP150 {local_i}/{len(my_indexed_specs)}] {run_key} (superseded by exp150 lr=0.01)",
                flush=True,
            )
            continue

        ds_name = str(spec["dataset"])
        if "dataset_bundle" in ov:
            current_ds_bundle = ov["dataset_bundle"]
            current_ds_name = ds_name
        elif current_ds_name != ds_name or current_ds_bundle is None:
            if current_ds_bundle is not None:
                del current_ds_bundle
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            print(f"[DATASET LOAD] Loading full {ds_name} into CPU RAM (2*x - 1)...", flush=True)
            current_ds_bundle = load_full_dataset_cpu(ds_name, data_dir)
            current_ds_name = ds_name

        train_td_cpu, x_te_cpu, y_te_cpu, num_classes = current_ds_bundle
        x_tr_cpu, y_tr_cpu = train_td_cpu.tensors
        n_tr = int(x_tr_cpu.shape[0])
        in_ch, img_h, img_w = int(x_tr_cpu.shape[1]), int(x_tr_cpu.shape[2]), int(x_tr_cpu.shape[3])

        arch = str(spec["arch"])
        lr = float(spec["lr"])
        seed = int(spec["seed"])
        b_probe = int(
            ov.get(
                "holonomy_b_probe",
                HOLONOMY_B_PROBE_STL10 if ds_name == "STL10" else HOLONOMY_B_PROBE_DEFAULT,
            )
        )
        train_bsz = min(int(ov.get("batch_size", BATCH_SIZE)), n_tr)

        t_run = time.time()
        elapsed_prev = 0.0
        ds_order_idx = DATASETS.index(ds_name) if ds_name in DATASETS else 0
        set_seed(149000 + seed * 97 + ds_order_idx * 13 + MODELS.index(arch))
        model = build_model(arch, in_ch, img_h, img_w, num_classes, tiny_selftest=tiny_models).to(device)
        opt = build_strict_wd0_sgd(model.parameters(), lr=lr)

        g_spec = torch.Generator(device="cpu").manual_seed(149300 + seed * 53 + ds_order_idx)
        spec_perm = torch.randperm(n_tr, generator=g_spec)[: min(SPECTRAL_PROBE_BATCH, n_tr)]
        x_spec_gpu = x_tr_cpu[spec_perm].to(device)
        y_spec_gpu = y_tr_cpu[spec_perm].to(device)

        holonomy_pairs = build_5rung_holonomy_index_pairs(
            ds_name=ds_name,
            y_tr_cpu=y_tr_cpu,
            num_classes=num_classes,
            b_probe=b_probe,
            n_pairs=n_holonomy_pairs,
            seed=seed,
        )

        start_epoch = 0
        run_curves: list[dict[str, Any]] = []
        run_probes: list[dict[str, Any]] = []
        run_max_s0 = 0.0
        best_test_acc = -1.0
        best_test_epoch = 0
        diverged = False

        # Level 2: Mid-run atomic checkpoint reload from out_dir/resume/{safe_key}.pt
        if resume and run_key in resume_epochs and mid_ckpt.is_file():
            ck = torch.load(mid_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(ck["model_state_dict"])
            opt.load_state_dict(ck["optimizer_state_dict"])
            resumed_ep = int(ck["epoch"])
            start_epoch = resumed_ep + 1
            run_curves = list(ck["run_curves"])
            run_probes = list(ck["run_probes"])
            run_max_s0 = float(ck["run_max_s0"])
            best_test_acc = float(ck["best_test_acc"])
            best_test_epoch = int(ck["best_test_epoch"])
            diverged = bool(ck["diverged"])
            elapsed_prev = float(ck.get("elapsed_sec", 0.0))

            if "curves_slice" in ck and ck["curves_slice"].shape == store.arrays["curves"][global_run_idx].shape:
                store.arrays["curves"][global_run_idx] = ck["curves_slice"]
                store.arrays["curves"][global_run_idx, start_epoch:, :] = np.nan
            if "spectral_slice" in ck and ck["spectral_slice"].shape == store.arrays["spectral"][global_run_idx].shape:
                store.arrays["spectral"][global_run_idx] = ck["spectral_slice"]
            if "holonomy_pairs_slice" in ck and ck["holonomy_pairs_slice"].shape == store.arrays["holonomy_pairs"][global_run_idx].shape:
                store.arrays["holonomy_pairs"][global_run_idx] = ck["holonomy_pairs_slice"]
            if "holonomy_rungs_slice" in ck and ck["holonomy_rungs_slice"].shape == store.arrays["holonomy_rungs"][global_run_idx].shape:
                store.arrays["holonomy_rungs"][global_run_idx] = ck["holonomy_rungs_slice"]
            for pe_i, pe_val in enumerate(probe_epochs):
                if pe_val > resumed_ep:
                    store.arrays["spectral"][global_run_idx, pe_i, :] = np.nan
                    store.arrays["holonomy_pairs"][global_run_idx, pe_i, :, :, :] = np.nan
                    store.arrays["holonomy_rungs"][global_run_idx, pe_i, :, :] = np.nan

            if not is_selftest:
                print(
                    f"[RESUME-MID {local_i}/{len(my_indexed_specs)}] {run_key} from epoch {start_epoch}/{max_epochs}",
                    flush=True,
                )
        elif not is_selftest:
            print(
                f"[START {local_i}/{len(my_indexed_specs)} shard {shard_id}/{num_shards}] {run_key} "
                f"(b_probe={b_probe}, params={sum(p.numel() for p in model.parameters()):,})",
                flush=True,
            )

        for ep in range(start_epoch, max_epochs + 1):
            step_norm_val = 0.0
            grad_norm_val = 0.0

            if ep > 0 and not diverged:
                model.train()
                w_before = _flat_params(model)
                g_norms: list[float] = []
                g_ep = torch.Generator(device="cpu").manual_seed(
                    149700 + global_run_idx * 1009 + seed * 31 + ep
                )
                perm = torch.randperm(n_tr, generator=g_ep)

                for i in range(0, n_tr, train_bsz):
                    idx = perm[i : i + train_bsz]
                    xb = x_tr_cpu[idx].to(device, non_blocking=True)
                    yb = y_tr_cpu[idx].to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(xb), yb)
                    if not torch.isfinite(loss) or float(loss.item()) > 1e4:
                        diverged = True
                        break
                    loss.backward()
                    g_sq = sum(
                        float((p.grad.detach() * p.grad.detach()).sum().item())
                        for p in model.parameters()
                        if p.grad is not None
                    )
                    g_nrm = math.sqrt(max(0.0, g_sq))
                    if not math.isfinite(g_nrm):
                        diverged = True
                        break
                    g_norms.append(g_nrm)
                    opt.step()

                w_after = _flat_params(model)
                step_norm_val = float((w_after - w_before).norm().item())
                grad_norm_val = float(np.mean(g_norms)) if g_norms else 0.0
                del w_before, w_after

            w_norm = float(_flat_params(model).norm().item())
            if not math.isfinite(w_norm):
                diverged = True

            if not diverged:
                tr_ce, tr_acc, tr_p10, tr_med = eval_split_cpu_stream(model, x_tr_cpu, y_tr_cpu, device)
                te_ce, te_acc, _, _ = eval_split_cpu_stream(model, x_te_cpu, y_te_cpu, device)
                if not (math.isfinite(tr_ce) and math.isfinite(te_ce)):
                    diverged = True
            else:
                tr_ce, tr_acc, tr_p10, tr_med = float("nan"), 0.0, float("nan"), float("nan")
                te_ce, te_acc = float("nan"), 0.0

            if not diverged and te_acc > best_test_acc:
                best_test_acc = te_acc
                best_test_epoch = ep

            rel_step = step_norm_val / max(w_norm, 1e-12) if math.isfinite(w_norm) else float("nan")
            c_rec = {
                "exp_id": EXP_ID,
                "run_key": run_key,
                "arm": spec["arm"],
                "dataset": ds_name,
                "arch": arch,
                "optimizer": "SGD",
                "lr": lr,
                "wd": STRICT_WEIGHT_DECAY,
                "momentum": STRICT_MOMENTUM,
                "seed": seed,
                "epoch": ep,
                "train_ce": tr_ce,
                "train_acc": tr_acc,
                "test_ce": te_ce,
                "test_acc": te_acc,
                "margin_p10": tr_p10,
                "margin_med": tr_med,
                "rel_step_norm": rel_step,
                "weight_norm": w_norm,
                "grad_norm": grad_norm_val,
                "diverged": diverged,
            }
            run_curves.append(c_rec)
            with curves_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(sanitize_json(c_rec)) + "\n")
            store.arrays["curves"][global_run_idx, ep, :] = [
                tr_ce,
                tr_acc,
                te_ce,
                te_acc,
                tr_p10,
                tr_med,
                rel_step,
                w_norm,
                grad_norm_val,
            ]

            if ep in probe_epochs and not diverged:
                pe_idx = store.axis_index["probe_epoch"][ep]
                spec_diag = probe_spectral_and_alignment(
                    model=model,
                    x_b=x_spec_gpu,
                    y_b=y_spec_gpu,
                    lr=lr,
                    top_k_h=top_k_h,
                    top_r_m=top_r_m,
                    hvp_iters=hvp_iters,
                    m_proj_k=m_proj_k,
                    lanczos_steps=lanczos_steps,
                    seed=149 + seed * 17 + ep,
                )
                store.arrays["spectral"][global_run_idx, pe_idx, :] = [
                    float(spec_diag[m]) for m in spectral_metrics
                ]

                rung_summaries: dict[str, dict[str, float]] = {}
                flat_rung_fields: dict[str, float] = {}
                for rung_name in HOLONOMY_RUNGS:
                    r_idx = store.axis_index["rung"][rung_name]
                    pair_rows: list[dict[str, float]] = []
                    for pidx, (idx1, idx2, y1_ov, y2_ov) in enumerate(holonomy_pairs[rung_name]):
                        b1 = (
                            x_tr_cpu[idx1].to(device, non_blocking=True),
                            (y1_ov if y1_ov is not None else y_tr_cpu[idx1]).to(device, non_blocking=True),
                        )
                        b2 = (
                            x_tr_cpu[idx2].to(device, non_blocking=True),
                            (y2_ov if y2_ov is not None else y_tr_cpu[idx2]).to(device, non_blocking=True),
                        )
                        hr = probe_holonomy_pair(model, b1, b2, eta=ETA_PROBE)
                        pair_rows.append(hr)
                        if rung_name == "S0_identical_control":
                            run_max_s0 = max(run_max_s0, hr["C_param_norm"])
                        store.arrays["holonomy_pairs"][global_run_idx, pe_idx, r_idx, pidx, :] = [
                            hr[m] for m in holonomy_pair_metrics
                        ]

                    c_vals = [r["C_param_norm"] for r in pair_rows]
                    d_vals = [r["disp_cos_d12_d21"] for r in pair_rows]
                    g_vals = [r["grad_cos_g1_g2"] for r in pair_rows]
                    curl_vals = [r["fsHHd_curl_norm"] for r in pair_rows]
                    r_sum = {
                        "C_param_norm_mean": float(np.mean(c_vals)),
                        "C_param_norm_std": float(np.std(c_vals)),
                        "disp_cos_d12_d21_mean": float(np.mean(d_vals)),
                        "disp_cos_d12_d21_std": float(np.std(d_vals)),
                        "grad_cos_g1_g2_mean": float(np.mean(g_vals)),
                        "fsHHd_curl_norm_mean": float(np.mean(curl_vals)),
                    }
                    rung_summaries[rung_name] = r_sum
                    store.arrays["holonomy_rungs"][global_run_idx, pe_idx, r_idx, :] = [
                        r_sum[m] for m in holonomy_rung_summary_metrics
                    ]
                    flat_rung_fields[f"{rung_name}_C_param_norm"] = r_sum["C_param_norm_mean"]
                    flat_rung_fields[f"{rung_name}_disp_cos_d12_d21"] = r_sum["disp_cos_d12_d21_mean"]

                s3_sum = rung_summaries["S3_cross_superclass"]
                p_rec = {
                    "exp_id": EXP_ID,
                    "run_key": run_key,
                    "arm": spec["arm"],
                    "dataset": ds_name,
                    "arch": arch,
                    "optimizer": "SGD",
                    "lr": lr,
                    "wd": STRICT_WEIGHT_DECAY,
                    "momentum": STRICT_MOMENTUM,
                    "seed": seed,
                    "epoch": ep,
                    "train_ce": tr_ce,
                    "train_acc": tr_acc,
                    "test_ce": te_ce,
                    "test_acc": te_acc,
                    "b_probe": b_probe,
                    "eta_probe": ETA_PROBE,
                    **spec_diag,
                    "C_param_norm": s3_sum["C_param_norm_mean"],
                    "disp_cos_d12_d21": s3_sum["disp_cos_d12_d21_mean"],
                    **flat_rung_fields,
                    "holonomy_rungs": rung_summaries,
                }
                run_probes.append(p_rec)
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(sanitize_json(p_rec)) + "\n")

            # Level 2: Every 10 epochs (ep % checkpoint_every == 0 and ep < max_epochs) atomic mid-run resume save + Drive sync
            is_ckpt_boundary = (ep > 0 and (ep % checkpoint_every == 0) and ep < max_epochs and not diverged)
            if is_ckpt_boundary:
                store.save()
                resume_dir.mkdir(parents=True, exist_ok=True)
                tmp_pt = mid_ckpt.with_suffix(".tmp")
                torch.save(
                    {
                        "run_key": run_key,
                        "epoch": ep,
                        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                        "optimizer_state_dict": opt.state_dict(),
                        "run_curves": run_curves,
                        "run_probes": run_probes,
                        "curves_slice": store.arrays["curves"][global_run_idx].copy(),
                        "spectral_slice": store.arrays["spectral"][global_run_idx].copy(),
                        "holonomy_pairs_slice": store.arrays["holonomy_pairs"][global_run_idx].copy(),
                        "holonomy_rungs_slice": store.arrays["holonomy_rungs"][global_run_idx].copy(),
                        "run_max_s0": run_max_s0,
                        "best_test_acc": best_test_acc,
                        "best_test_epoch": best_test_epoch,
                        "diverged": diverged,
                        "elapsed_sec": elapsed_prev + (time.time() - t_run),
                    },
                    tmp_pt,
                )
                os.replace(tmp_pt, mid_ckpt)
                sync_to_drive(out_dir, drive_dir, owned_filenames, active_resume_pt=mid_ckpt)
                last_drive_sync_ts = time.time()

                if crash_after_epoch is not None and ep == crash_after_epoch:
                    del x_spec_gpu, y_spec_gpu, model, opt
                    return
            elif (time.time() - last_drive_sync_ts) >= DRIVE_SYNC_INTERVAL_SEC:
                store.save()
                sync_to_drive(
                    out_dir,
                    drive_dir,
                    owned_filenames,
                    active_resume_pt=(mid_ckpt if mid_ckpt.is_file() else None),
                )
                last_drive_sync_ts = time.time()

            if diverged:
                break

        del x_spec_gpu, y_spec_gpu, model, opt
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        max_s0_ctrl = max(max_s0_ctrl, run_max_s0)
        wall_sec = elapsed_prev + (time.time() - t_run)
        final_curve = run_curves[-1] if run_curves else {}
        final_probe = run_probes[-1] if run_probes else {}

        run_summary = {
            "run_key": run_key,
            "arm": spec["arm"],
            "dataset": ds_name,
            "arch": arch,
            "optimizer": "SGD",
            "lr": lr,
            "wd": STRICT_WEIGHT_DECAY,
            "momentum": STRICT_MOMENTUM,
            "seed": seed,
            "final_epoch": final_curve.get("epoch", 0),
            "final_train_ce": final_curve.get("train_ce", float("nan")),
            "final_test_ce": final_curve.get("test_ce", float("nan")),
            "final_train_acc": final_curve.get("train_acc", 0.0),
            "final_test_acc": final_curve.get("test_acc", 0.0),
            "best_test_acc": best_test_acc,
            "best_test_epoch": best_test_epoch,
            "diverged": diverged,
            "max_S0_identical_control": run_max_s0,
            "wall_time_sec": round(wall_sec, 2),
            "final_probe": {
                k: final_probe.get(k)
                for k in (
                    "epoch",
                    "hessian_lambda_max",
                    "eos_ratio",
                    "M_sigma1",
                    "M_stable_rank",
                    "top1_abs_cos_v1H_u1M",
                    "u1_rayleigh_vs_lam1",
                    "w1_fft_low_frac",
                    "S0_identical_control_C_param_norm",
                    "S1_same_class_C_param_norm",
                    "S2_same_superclass_C_param_norm",
                    "S3_cross_superclass_C_param_norm",
                    "S4_random_label_control_C_param_norm",
                    "S1_same_class_disp_cos_d12_d21",
                    "S2_same_superclass_disp_cos_d12_d21",
                    "S3_cross_superclass_disp_cos_d12_d21",
                    "S4_random_label_control_disp_cos_d12_d21",
                )
                if k in final_probe
            },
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

        # Cleanup on Run Completion: append completion ledger, delete local & Drive resume/{safe_key}.pt, sync Drive
        append_completion_checkpoint(
            ckpt_ledger_path=ckpt_ledger_path,
            run_key=run_key,
            max_epochs=max_epochs,
            max_s0_ctrl=run_max_s0,
            run_summary=run_summary,
        )
        completed_run_keys.add(run_key)
        result_runs.append(run_summary)
        store.mark_done(run_key)
        store.save()
        _write_result_json(
            result_path=result_path,
            status="partial",
            max_epochs=max_epochs,
            probe_epochs=probe_epochs,
            num_shards=num_shards,
            shard_id=shard_id,
            n_runs_total=len(all_specs),
            n_runs_shard_target=len(my_indexed_specs),
            result_runs=result_runs,
            max_s0_ctrl=max_s0_ctrl,
            elapsed_sec=time.time() - t_all,
        )
        mid_ckpt.unlink(missing_ok=True)
        if drive_dir is not None:
            (drive_dir / "resume" / mid_ckpt.name).unlink(missing_ok=True)
        sync_to_drive(out_dir, drive_dir, owned_filenames, active_resume_pt=None)
        last_drive_sync_ts = time.time()

        if not is_selftest:
            print(
                f"[DONE  {local_i}/{len(my_indexed_specs)}] {run_key} ep={run_summary['final_epoch']} "
                f"tr_acc={run_summary['final_train_acc']:.3f} te_acc={run_summary['final_test_acc']:.3f} "
                f"cos1={final_probe.get('top1_abs_cos_v1H_u1M', float('nan')):.3f} "
                f"eos={final_probe.get('eos_ratio', float('nan')):.3f} "
                f"S0={run_max_s0:.2e} ({wall_sec:.1f}s)",
                flush=True,
            )

    _write_result_json(
        result_path=result_path,
        status="done",
        max_epochs=max_epochs,
        probe_epochs=probe_epochs,
        num_shards=num_shards,
        shard_id=shard_id,
        n_runs_total=len(all_specs),
        n_runs_shard_target=len(my_indexed_specs),
        result_runs=result_runs,
        max_s0_ctrl=max_s0_ctrl,
        elapsed_sec=time.time() - t_all,
    )
    sync_to_drive(out_dir, drive_dir, owned_filenames, active_resume_pt=None)
    if not is_selftest:
        print(
            f"[COMPLETE] {EXP_ID} shard {shard_id}/{num_shards}: {len(result_runs)}/{len(my_indexed_specs)} runs, "
            f"max_S0_ctrl={max_s0_ctrl:.2e}, elapsed={time.time() - t_all:.1f}s",
            flush=True,
        )


# ==============================================================================
# Unconditional <2s Coprime-Prime Pre-Flight Self-Test + 2-Node Failover Test
# ==============================================================================
def run_smoke(device: torch.device) -> None:
    """Unconditional <2s coprime-prime self-test verifying all 5 models, S0 < 1e-6, alignment, FFT, NPZ & 2-node failover."""
    t0 = time.time()
    set_seed(149)
    assert STRICT_WEIGHT_DECAY == 0.0 and STRICT_MOMENTUM == 0.0

    # Pairwise coprime prime dimensions: C=3, H=7, W=11, N_tr=17, N_te=13, n_cls=5
    c_in, h_img, w_img, n_tr, n_te, n_cls = 3, 7, 11, 17, 13, 5
    g = torch.Generator(device="cpu").manual_seed(14901)
    x_tr_cpu = 2.0 * torch.rand(n_tr, c_in, h_img, w_img, generator=g, dtype=torch.float32) - 1.0
    y_tr_cpu = torch.arange(n_tr, dtype=torch.long) % n_cls
    x_te_cpu = 2.0 * torch.rand(n_te, c_in, h_img, w_img, generator=g, dtype=torch.float32) - 1.0
    y_te_cpu = torch.arange(n_te, dtype=torch.long) % n_cls

    x_probe = x_tr_cpu[:5].to(device)
    y_probe = y_tr_cpu[:5].to(device)
    hol_pairs = build_5rung_holonomy_index_pairs("SMOKE", y_tr_cpu, n_cls, b_probe=2, n_pairs=2, seed=0)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        for arch in MODELS:
            model = build_model(arch, c_in, h_img, w_img, n_cls, tiny_selftest=True).to(device)
            opt = build_strict_wd0_sgd(model.parameters(), lr=0.03)
            model.train()
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x_probe), y_probe)
            loss.backward()
            opt.step()

            diag = probe_spectral_and_alignment(
                model,
                x_probe,
                y_probe,
                lr=0.03,
                top_k_h=2,
                top_r_m=2,
                hvp_iters=3,
                m_proj_k=4,
                lanczos_steps=4,
                seed=149,
            )
            for req_key in (
                "hessian_lambda_max",
                "eos_ratio",
                "M_sigma1",
                "M_stable_rank",
                "top1_abs_cos_v1H_u1M",
                "u1_rayleigh_vs_lam1",
                "w1_fft_low_frac",
            ):
                assert math.isfinite(diag[req_key]), f"Non-finite {req_key} on {arch}: {diag}"
            assert 0.0 <= diag["top1_abs_cos_v1H_u1M"] <= 1.0001, f"Invalid cos on {arch}: {diag}"
            assert 0.0 <= diag["w1_fft_low_frac"] <= 1.0001, f"Invalid FFT frac on {arch}: {diag}"
            assert diag["M_stable_rank"] >= 1.0 - 1e-5, f"Invalid stable rank on {arch}: {diag}"

            for rung_check in ("S0_identical_control", "S2_same_superclass", "S3_cross_superclass", "S4_random_label_control"):
                idx1, idx2, y1_ov, y2_ov = hol_pairs[rung_check][0]
                b1 = (x_tr_cpu[idx1].to(device), (y1_ov if y1_ov is not None else y_tr_cpu[idx1]).to(device))
                b2 = (x_tr_cpu[idx2].to(device), (y2_ov if y2_ov is not None else y_tr_cpu[idx2]).to(device))
                hr = probe_holonomy_pair(model, b1, b2, eta=ETA_PROBE)
                assert math.isfinite(hr["C_param_norm"]) and math.isfinite(hr["disp_cos_d12_d21"])
                if rung_check == "S0_identical_control":
                    assert hr["C_param_norm"] < 1e-6, f"S0 zero-commutator failed on {arch}: {hr}"
                    assert abs(hr["disp_cos_d12_d21"] - 1.0) < 1e-5, f"S0 disp_cos failed on {arch}: {hr}"

            ce, acc, p10, med = eval_split_cpu_stream(model, x_te_cpu, y_te_cpu, device, batch_size=5)
            assert math.isfinite(ce) and 0.0 <= acc <= 1.0 and math.isfinite(p10) and math.isfinite(med)

        # Verify StructuredNPZStore atomic save & reload
        npz_dir = tmp_root / "npz_check"
        st = StructuredNPZStore(
            out_dir=npz_dir,
            prefix="selftest_exp149",
            axes={"arch": MODELS, "epoch": [0, 1]},
            arrays_spec={
                "curves": (["arch", "epoch"], ["train_ce", "test_ce", "train_acc", "test_acc"], "float32"),
                "align": (["arch", "epoch"], ["top1_abs_cos_v1H_u1M", "w1_fft_low_frac"], "float32"),
            },
        )
        st.set_metrics("curves", {"arch": "ViT6_relu", "epoch": 1}, {"train_ce": 1.5, "test_ce": 1.6, "train_acc": 0.4, "test_acc": 0.3})
        st.set_metrics("align", {"arch": "ViT6_relu", "epoch": 1}, {"top1_abs_cos_v1H_u1M": 0.85, "w1_fft_low_frac": 0.12})
        st.mark_done("ViT6_relu")
        st.save()
        st_reload = StructuredNPZStore(
            out_dir=npz_dir,
            prefix="selftest_exp149",
            axes={"arch": MODELS, "epoch": [0, 1]},
            arrays_spec={
                "curves": (["arch", "epoch"], ["train_ce", "test_ce", "train_acc", "test_acc"], "float32"),
                "align": (["arch", "epoch"], ["top1_abs_cos_v1H_u1M", "w1_fft_low_frac"], "float32"),
            },
        )
        assert st_reload.is_done("ViT6_relu")
        assert (npz_dir / "selftest_exp149_data.npz").is_file()

        # Automated 2-Node Drive Failover + Orphan-Epoch Truncation + Zero-Duplicate Resume Test
        node1_out = tmp_root / "node1_out"
        fake_drive = tmp_root / "fake_drive"
        node2_out = tmp_root / "node2_out"
        failover_spec = [{
            "arm": "primary_holonomy",
            "dataset": "SMOKE",
            "arch": "PlainCNN6_relu",
            "optimizer": "SGD",
            "lr": 0.03,
            "wd": 0.0,
            "momentum": 0.0,
            "seed": 0,
        }]
        failover_rk = make_run_key(failover_spec[0])
        failover_sk = make_safe_key(failover_rk)
        base_overrides: dict[str, Any] = {
            "specs": failover_spec,
            "dataset_bundle": (TensorDataset(x_tr_cpu, y_tr_cpu), x_te_cpu, y_te_cpu, n_cls),
            "tiny_models": True,
            "probe_epochs": [0, 2, 3, 4],
            "holonomy_b_probe": 2,
            "n_holonomy_pairs": 1,
            "batch_size": 5,
            "top_k_h": 1,
            "top_r_m": 1,
            "hvp_iters": 2,
            "m_proj_k": 3,
            "lanczos_steps": 2,
        }

        # Node 1 runs ep=0..2, writes mid-run checkpoint at ep=2 & syncs to fake_drive, then gets preempted
        run_full(
            device=device,
            out_dir=node1_out,
            data_dir=tmp_root / "data",
            max_epochs=4,
            resume=True,
            num_shards=1,
            shard_id=0,
            drive_dir=fake_drive,
            checkpoint_every=2,
            _selftest_overrides={**base_overrides, "simulate_crash_after_epoch": 2},
        )
        assert (fake_drive / "resume" / f"{failover_sk}.pt").is_file(), "Mid-run .pt missing on fake_drive"

        # Inject simulated orphan ep=3 row (plus duplicate ep=1 row) on fake_drive before Node 2 starts
        orphan_curve = {"exp_id": EXP_ID, "run_key": failover_rk, "epoch": 3, "train_ce": 9.99, "test_ce": 9.99}
        dup_curve = {"exp_id": EXP_ID, "run_key": failover_rk, "epoch": 1, "train_ce": 8.88, "test_ce": 8.88}
        with (fake_drive / f"learning_curves_{EXP_ID}.jsonl").open("a", encoding="utf-8") as cf:
            cf.write(json.dumps(dup_curve) + "\n")
            cf.write(json.dumps(orphan_curve) + "\n")
        with (fake_drive / f"metrics_{EXP_ID}.jsonl").open("a", encoding="utf-8") as mf:
            mf.write(json.dumps({"exp_id": EXP_ID, "run_key": failover_rk, "epoch": 3, "C_param_norm": 0.5}) + "\n")

        # Node 2 starts with empty node2_out, hydrates from fake_drive, truncates ep=3, resumes ep=3..4
        assert not node2_out.exists()
        run_full(
            device=device,
            out_dir=node2_out,
            data_dir=tmp_root / "data",
            max_epochs=4,
            resume=True,
            num_shards=1,
            shard_id=0,
            drive_dir=fake_drive,
            checkpoint_every=2,
            _selftest_overrides=base_overrides,
        )

        # Re-invoke once more to verify Level 1 completion ledger idempotency (zero extra rows)
        run_full(
            device=device,
            out_dir=node2_out,
            data_dir=tmp_root / "data",
            max_epochs=4,
            resume=True,
            num_shards=1,
            shard_id=0,
            drive_dir=fake_drive,
            checkpoint_every=2,
            _selftest_overrides=base_overrides,
        )

        for check_dir in (node2_out, fake_drive):
            curve_rows = [
                json.loads(ln)
                for ln in (check_dir / f"learning_curves_{EXP_ID}.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            curve_epochs = [int(r["epoch"]) for r in curve_rows]
            assert curve_epochs == [0, 1, 2, 3, 4], f"Expected exact epochs [0,1,2,3,4], got {curve_epochs}"
            assert all(float(r["train_ce"]) < 8.0 for r in curve_rows if int(r["epoch"]) == 3), "Orphan ep=3 was not truncated"

            metric_rows = [
                json.loads(ln)
                for ln in (check_dir / f"metrics_{EXP_ID}.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            metric_epochs = [int(r["epoch"]) for r in metric_rows]
            assert metric_epochs == [0, 2, 3, 4], f"Expected exact probe epochs [0,2,3,4], got {metric_epochs}"

            ckpt_rows = [
                json.loads(ln)
                for ln in (check_dir / f"checkpoints_{EXP_ID}.jsonl").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            assert len(ckpt_rows) == 1 and ckpt_rows[0]["run_key"] == failover_rk
            assert not (check_dir / "resume" / f"{failover_sk}.pt").exists(), f"resume/{failover_sk}.pt not cleaned in {check_dir}"
            res_doc = json.loads((check_dir / "result.json").read_text(encoding="utf-8"))
            assert "hypothesis_audit" in res_doc and "H_0_null" in res_doc["hypothesis_audit"]

    print(
        f"[SMOKE PASS] {EXP_ID} all {len(MODELS)} models, S0 < 1e-6, alignment, FFT, NPZ & 2-node Drive failover verified in {time.time() - t0:.2f}s (device={device})",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="exp149: 5-Seed Full-Dataset Large-Model Bridge Suite (EoS Glide, Cross-Hessian Lock-On & 5-Rung Holonomy)"
    )
    parser.add_argument("--smoke-only", action="store_true", help="Run built-in <2s coprime-prime + 2-node failover self-test and exit.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Output directory for results and checkpoints.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Dataset cache directory.")
    parser.add_argument(
        "--drive-results-dir",
        type=str,
        default=resolve_default_drive_results_dir(),
        help="Google Drive backup/hydration directory (defaults to DRIVE_RESULTS_DIR or /content/drive/MyDrive/10-chamber-results/exp149-...).",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Total training epochs (default: 80).")
    parser.add_argument("--resume", action="store_true", default=True, help="Hydrate from Drive and resume 2-level checkpoints (default: True).")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Start fresh ignoring existing local/Drive checkpoints.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel GPU shards (default: 1).")
    parser.add_argument("--shard-id", type=int, default=0, help="0-indexed shard ID in [0, num_shards).")
    args = parser.parse_args()

    if args.num_shards < 1 or args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError(f"Invalid shard_id={args.shard_id} for num_shards={args.num_shards}")

    drive_dir = Path(args.drive_results_dir.strip()) if args.drive_results_dir.strip() else None
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_smoke(device)
    if args.smoke_only:
        return

    run_full(
        device=device,
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        max_epochs=args.epochs,
        resume=args.resume,
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        drive_dir=drive_dir,
    )


if __name__ == "__main__":
    main()
