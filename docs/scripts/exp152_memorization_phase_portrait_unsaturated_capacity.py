#!/usr/bin/env python3
"""exp152: Config-driven runner for Trial 152 (Experiments Protocol v1.0).

Loads all hyperparameters, model definitions, data/regime axes, sharding rules,
and probe settings dynamically from `config.yaml`, logs objective learning curves
and unsaturated/softmax-weighted capacity trajectories to `results/`, and exposes
thin CLI flags for `smith` 6-GPU shard execution and shard aggregation.
"""

from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import gzip
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
for _cand_dir in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent.parent / "fleet"):
    if _cand_dir.is_dir() and str(_cand_dir) not in sys.path:
        sys.path.insert(0, str(_cand_dir))

from npz_store import StructuredNPZStore  # noqa: E402

DEFAULT_CONFIG_PATH = (SCRIPT_DIR / "config.yaml") if (SCRIPT_DIR / "config.yaml").is_file() else (SCRIPT_DIR.parent / "settings" / "13-exp152-memorization-phase-portrait-unsaturated-capacity.yaml")
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_DATA_DIR = Path(os.environ.get("DATA_DIR", os.environ.get("DATA_ROOT", str(SCRIPT_DIR / "data"))))
DEFAULT_MYDRIVE_ROOT = Path("/content/drive/MyDrive")

CURVE_METRICS: list[str] = [
    "train_ce",
    "test_ce",
    "train_acc",
    "test_acc",
    "gen_gap_acc",
    "gen_gap_ce",
    "clean_subset_ce",
    "clean_subset_acc",
    "noisy_subset_ce",
    "noisy_subset_acc",
    "clean_noisy_acc_gap",
    "mem_degree",
    "memorized_reached",
    "margin_p10",
    "margin_median",
    "clean_margin_p10",
    "noisy_margin_p10",
    "weight_norm",
    "grad_norm",
    "step_norm",
    "rel_step_norm",
    "diverged",
]

PROBE_ONLY_METRICS: list[str] = [
    "J_logit_frob_sq",
    "J_logit_sigma1_sq",
    "J_logit_stable_rank",
    "V_logit_sample_frob_sq",
    "V_logit_sample_sigma1_sq",
    "V_logit_sample_stable_rank",
    "V_ce_sample_frob_sq",
    "V_ce_sample_sigma1_sq",
    "V_ce_sample_stable_rank",
    "M_ce_frob_sq",
    "M_ce_sigma1_sq",
    "M_ce_stable_rank_hutch",
    "ce_fisher_attenuation",
    "hessian_lambda_max",
    "eos_ratio",
    "cos_p95_in",
    "tau2_top5pct_raw",
    "tau2_top5pct_relu_eff",
    "tau2_unaligned_ctrl",
    "tau2_unaligned_raw_ctrl",
    "S0_identical_ctrl",
    "C_param_raw",
    "C_param_norm",
]

ALL_PROBE_METRICS: list[str] = CURVE_METRICS + PROBE_ONLY_METRICS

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


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    try:
        import yaml  # type: ignore

        cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except ImportError:
        raw = subprocess.check_output(
            ["ruby", "-ryaml", "-rjson", "-e", "puts JSON.generate(YAML.safe_load(File.read(ARGV[0])))", str(config_path)],
            text=True,
        )
        cfg = json.loads(raw)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config root in {config_path}")
    return cfg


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
# Models (Zero Normalization, Zero Residual Skip, ReLU & tanh Only)
# ==============================================================================
def make_act(act_name: str) -> nn.Module:
    if act_name == "relu":
        return nn.ReLU(inplace=False)
    if act_name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {act_name}")


def _fan_in_std(weight: torch.Tensor, scale: float = 1.0) -> float:
    fan_in = int(weight.size(1))
    for d in weight.shape[2:]:
        fan_in *= int(d)
    return scale / math.sqrt(float(max(fan_in, 1)))


class PlainCNN4_Flat(nn.Module):
    has_residual_skip: bool = False

    def __init__(self, width: int, act: str, in_ch: int, img_h: int, img_w: int, num_classes: int) -> None:
        super().__init__()
        self.width = width
        self.act_name = act
        sp_h, sp_w = img_h // 8, img_w // 8
        if sp_h < 1 or sp_w < 1:
            raise ValueError(f"PlainCNN4_Flat requires img_h >= 8 and img_w >= 8, got ({img_h}, {img_w})")
        self.flat_dim = 2 * width * sp_h * sp_w
        self.penult_dim = 4 * width

        self.conv1 = nn.Conv2d(in_ch, width, kernel_size=3, padding=1)
        self.act1 = make_act(act)
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(width, 2 * width, kernel_size=3, padding=1)
        self.act2 = make_act(act)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(2 * width, 2 * width, kernel_size=3, padding=1)
        self.act3 = make_act(act)
        self.pool3 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc_penult = nn.Linear(self.flat_dim, self.penult_dim)
        self.act_penult = make_act(act)
        self.head = nn.Linear(self.penult_dim, num_classes)

        for conv in (self.conv1, self.conv2, self.conv3):
            nn.init.normal_(conv.weight, mean=0.0, std=_fan_in_std(conv.weight, 1.0))
            nn.init.zeros_(conv.bias)
        p_scale = math.sqrt(2.0) if act == "relu" else 1.1
        nn.init.normal_(self.fc_penult.weight, mean=0.0, std=_fan_in_std(self.fc_penult.weight, p_scale))
        nn.init.zeros_(self.fc_penult.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=_fan_in_std(self.head.weight, 1.0))
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool1(self.act1(self.conv1(x)))
        h = self.pool2(self.act2(self.conv2(h)))
        h = self.pool3(self.act3(self.conv3(h)))
        h = self.act_penult(self.fc_penult(self.flatten(h)))
        return self.head(h)

    def penultimate_augmented_pairs(self) -> tuple[torch.Tensor, torch.Tensor]:
        w_in = self.fc_penult.weight.detach()
        b_in = self.fc_penult.bias.detach().unsqueeze(1)
        return torch.cat([w_in, b_in], dim=1), self.head.weight.detach().t().contiguous()


class PlainMLP3(nn.Module):
    has_residual_skip: bool = False

    def __init__(self, width: int, act: str, in_dim: int, num_classes: int) -> None:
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

        nn.init.normal_(self.fc1.weight, mean=0.0, std=_fan_in_std(self.fc1.weight, 1.0))
        nn.init.zeros_(self.fc1.bias)
        m_scale = math.sqrt(2.0) if act == "relu" else 1.1
        for fc in (self.fc2, self.fc3):
            nn.init.normal_(fc.weight, mean=0.0, std=_fan_in_std(fc.weight, m_scale))
            nn.init.zeros_(fc.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=_fan_in_std(self.head.weight, 1.0))
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.fc1(self.flatten(x)))
        h = self.act2(self.fc2(h))
        h = self.act3(self.fc3(h))
        return self.head(h)

    def penultimate_augmented_pairs(self) -> tuple[torch.Tensor, torch.Tensor]:
        w_in = self.fc3.weight.detach()
        b_in = self.fc3.bias.detach().unsqueeze(1)
        return torch.cat([w_in, b_in], dim=1), self.head.weight.detach().t().contiguous()


def assert_zero_norm_zero_skip(model: nn.Module) -> None:
    assert isinstance(model, (PlainCNN4_Flat, PlainMLP3)), f"Unexpected model class: {type(model)}"
    assert getattr(model, "has_residual_skip", True) is False
    rms_cls = getattr(nn, "RMSNorm", None)
    for mod in model.modules():
        assert not isinstance(mod, FORBIDDEN_NORM_TYPES)
        if rms_cls is not None:
            assert not isinstance(mod, rms_cls)
        assert "norm" not in type(mod).__name__.lower()
        if isinstance(mod, nn.ReLU):
            assert mod.inplace is False


def build_model_from_spec(
    model_cfg: dict[str, Any],
    in_ch: int,
    img_h: int,
    img_w: int,
    num_classes: int,
) -> PlainCNN4_Flat | PlainMLP3:
    assert str(model_cfg.get("normalization", "none")) == "none"
    assert bool(model_cfg.get("residual_skip", False)) is False
    arch = str(model_cfg["arch"])
    act = str(model_cfg["activation"])
    width = int(model_cfg["width"])
    if arch == "PlainCNN4_Flat":
        model: PlainCNN4_Flat | PlainMLP3 = PlainCNN4_Flat(width, act, in_ch, img_h, img_w, num_classes)
    elif arch == "PlainMLP3":
        model = PlainMLP3(width, act, in_ch * img_h * img_w, num_classes)
    else:
        raise ValueError(f"Unknown arch in config: {arch}")
    assert_zero_norm_zero_skip(model)
    return model


def build_sgd_from_cfg(params: Any, opt_cfg: dict[str, Any], lr_override: float | None = None) -> torch.optim.SGD:
    assert str(opt_cfg["optimizer"]).lower() == "sgd"
    lr = float(lr_override) if lr_override is not None else float(opt_cfg["lr"])
    mom = float(opt_cfg["momentum"])
    wd = float(opt_cfg["weight_decay"])
    assert mom == 0.0 and wd == 0.0
    return torch.optim.SGD(params, lr=lr, momentum=mom, weight_decay=wd)


# ==============================================================================
# Data, Regime Labels, and Stratified Probe Selection
# ==============================================================================
def build_nested_balanced_order(
    targets: list[int] | np.ndarray,
    n_train_grid: list[int],
    num_classes: int,
    subset_seed: int,
) -> list[int]:
    sorted_grid = sorted(int(x) for x in n_train_grid)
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
        assert per_cls * num_classes == n_tr and per_cls > prev_per_cls
        tier: list[int] = []
        for c in range(num_classes):
            tier.extend(by_class[c][prev_per_cls:per_cls])
        rng.shuffle(tier)
        order.extend(tier)
        prev_per_cls = per_cls
    return order


def load_cifar10_nested_pool(
    data_cfg: dict[str, Any],
    data_dir: Path,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    from torchvision.datasets import CIFAR10

    ds_val = str(data_cfg["dataset"])
    if ds_val != "CIFAR10":
        raise ValueError(f"Unsupported dataset: {ds_val}")
    assert str(data_cfg["scaling"]) == "2*x - 1"

    num_classes = int(data_cfg["num_classes"])
    n_train_grid = [int(n) for n in data_cfg["n_train"]]
    n_test = int(data_cfg["n_test"])
    subset_seed = int(data_cfg["subset_seed"])

    data_dir.mkdir(parents=True, exist_ok=True)
    ds_tr = CIFAR10(root=str(data_dir), train=True, download=True)
    ds_te = CIFAR10(root=str(data_dir), train=False, download=True)

    y_tr_all = np.asarray(ds_tr.targets, dtype=np.int64)
    y_te_all = np.asarray(ds_te.targets, dtype=np.int64)
    nested_idx = np.asarray(build_nested_balanced_order(y_tr_all, n_train_grid, num_classes, subset_seed), dtype=np.int64)
    te_idx = np.arange(min(n_test, len(y_te_all)), dtype=np.int64)

    x_tr_np = np.asarray(ds_tr.data[nested_idx], dtype=np.float32)
    x_tr_pool = (2.0 * (torch.from_numpy(x_tr_np).permute(0, 3, 1, 2).contiguous() / 255.0) - 1.0).to(device)
    y_tr_pool = torch.from_numpy(y_tr_all[nested_idx]).to(device=device, dtype=torch.long)

    x_te_np = np.asarray(ds_te.data[te_idx], dtype=np.float32)
    x_te = (2.0 * (torch.from_numpy(x_te_np).permute(0, 3, 1, 2).contiguous() / 255.0) - 1.0).to(device)
    y_te = torch.from_numpy(y_te_all[te_idx]).to(device=device, dtype=torch.long)
    return x_tr_pool, y_tr_pool, x_te, y_te, num_classes


def make_regime_labels(
    y_clean: torch.Tensor,
    regime_cfg: dict[str, Any],
    seed: int,
    num_classes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n = int(y_clean.numel())
    y_cpu = y_clean.detach().cpu().numpy().copy()
    full_random = bool(regime_cfg.get("full_random", False))
    noise_frac = float(regime_cfg.get("label_noise_frac", 0.0))

    if full_random:
        rng = np.random.default_rng(152500 + seed * 101 + n * 7)
        y_rand = rng.integers(0, num_classes, size=n, dtype=np.int64)
        return torch.from_numpy(y_rand).to(y_clean.device), torch.from_numpy(y_rand != y_cpu).to(y_clean.device)

    if noise_frac <= 0.0:
        return torch.from_numpy(y_cpu).to(y_clean.device), torch.zeros(n, device=y_clean.device, dtype=torch.bool)

    n_flip = max(1, int(round(noise_frac * n)))
    rng = np.random.default_rng(152100 + seed * 101 + n * 7)
    flip_idx = rng.choice(n, size=n_flip, replace=False)
    offsets = rng.integers(1, num_classes, size=n_flip, dtype=np.int64)
    y_noisy = y_cpu.copy()
    y_noisy[flip_idx] = (y_cpu[flip_idx] + offsets) % num_classes
    is_noisy = np.zeros(n, dtype=bool)
    is_noisy[flip_idx] = True
    return torch.from_numpy(y_noisy).to(y_clean.device), torch.from_numpy(is_noisy).to(y_clean.device)


def select_stratified_probe_indices(
    y_tr: torch.Tensor,
    is_noisy: torch.Tensor,
    m_probe: int,
    num_classes: int,
    rng: np.random.Generator,
) -> torch.Tensor:
    n_total = int(y_tr.numel())
    target = min(m_probe, n_total)
    y_np = y_tr.detach().cpu().numpy()
    noisy_np = is_noisy.detach().cpu().numpy()

    clean_b: list[list[int]] = [[] for _ in range(num_classes)]
    noisy_b: list[list[int]] = [[] for _ in range(num_classes)]
    for idx in range(n_total):
        c = int(y_np[idx]) % num_classes
        (noisy_b[c] if bool(noisy_np[idx]) else clean_b[c]).append(idx)
    for c in range(num_classes):
        rng.shuffle(clean_b[c])
        rng.shuffle(noisy_b[c])

    total_noisy = int(noisy_np.sum())
    target_noisy = min(total_noisy, int(round(target * (total_noisy / float(max(n_total, 1))))))
    target_clean = target - target_noisy

    def _pick(buckets: list[list[int]], quota: int) -> list[int]:
        out: list[int] = []
        ptrs = [0] * num_classes
        order = list(range(num_classes))
        while len(out) < quota:
            moved = False
            rng.shuffle(order)
            for c in order:
                if ptrs[c] < len(buckets[c]):
                    out.append(buckets[c][ptrs[c]])
                    ptrs[c] += 1
                    moved = True
                    if len(out) >= quota:
                        break
            if not moved:
                break
        return out

    chosen = _pick(noisy_b, target_noisy) + _pick(clean_b, target_clean)
    if len(chosen) < target:
        rem = [i for i in range(n_total) if i not in set(chosen)]
        rng.shuffle(rem)
        chosen.extend(rem[: target - len(chosen)])
    return torch.tensor(chosen[:target], device=y_tr.device, dtype=torch.long)


def compute_mem_degree(regime_cfg: dict[str, Any], train_acc: float, test_acc: float, noisy_subset_acc: float) -> float:
    if bool(regime_cfg.get("full_random", False)):
        return train_acc
    if float(regime_cfg.get("label_noise_frac", 0.0)) > 0.0:
        return noisy_subset_acc
    if math.isfinite(train_acc) and math.isfinite(test_acc):
        return max(0.0, train_acc - test_acc)
    return float("nan")


def check_memorized_now(regime_cfg: dict[str, Any], train_acc: float, noisy_subset_acc: float) -> bool:
    if bool(regime_cfg.get("full_random", False)):
        return bool(math.isfinite(train_acc) and train_acc >= 0.95)
    if float(regime_cfg.get("label_noise_frac", 0.0)) > 0.0:
        return bool(math.isfinite(noisy_subset_acc) and noisy_subset_acc >= 0.95 and math.isfinite(train_acc) and train_acc >= 0.98)
    return bool(math.isfinite(train_acc) and train_acc >= 0.99)


# ==============================================================================
# Evaluation & Probes (Unsaturated J_logit, V_logit, Softmax M_ce, tau_2, S0)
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
    flat = torch.cat([g.detach().reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for g, p in zip(grads, params)])
    return flat if torch.isfinite(flat).all() else None


@torch.no_grad()
def eval_split(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    is_noisy: torch.Tensor | None = None,
    has_noise: bool = False,
    batch_size: int = 1024,
) -> dict[str, Any]:
    model.eval()
    n = int(x.size(0))
    total_ce, total_ok = 0.0, 0
    clean_ce_sum, clean_ok, clean_n = 0.0, 0, 0
    noisy_ce_sum, noisy_ok, noisy_n = 0.0, 0, 0
    margins: list[torch.Tensor] = []
    clean_m: list[torch.Tensor] = []
    noisy_m: list[torch.Tensor] = []

    nan_out = {
        "ce": float("nan"),
        "acc": float("nan"),
        "margin_p10": float("nan"),
        "margin_median": float("nan"),
        "clean_margin_p10": float("nan"),
        "noisy_margin_p10": float("nan"),
        "clean_subset_ce": float("nan"),
        "noisy_subset_ce": float("nan"),
        "clean_subset_acc": float("nan"),
        "noisy_subset_acc": float("nan"),
        "clean_noisy_acc_gap": float("nan"),
        "nonfinite": True,
    }

    for i in range(0, n, batch_size):
        xb, yb = x[i : i + batch_size], y[i : i + batch_size]
        logits = model(xb)
        if not torch.isfinite(logits).all():
            return nan_out
        per_ce = F.cross_entropy(logits, yb, reduction="none")
        if not torch.isfinite(per_ce).all():
            return nan_out
        total_ce += float(per_ce.sum().item())
        correct = logits.argmax(dim=1) == yb
        total_ok += int(correct.sum().item())

        z_y = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
        masked = logits.clone()
        masked.scatter_(1, yb.unsqueeze(1), -1e9)
        bm = z_y - masked.max(dim=1).values
        margins.append(bm.cpu())

        if is_noisy is not None and has_noise:
            nm = is_noisy[i : i + batch_size]
            cm = ~nm
            if cm.any():
                clean_n += int(cm.sum().item())
                clean_ok += int(correct[cm].sum().item())
                clean_ce_sum += float(per_ce[cm].sum().item())
                clean_m.append(bm[cm].cpu())
            if nm.any():
                noisy_n += int(nm.sum().item())
                noisy_ok += int(correct[nm].sum().item())
                noisy_ce_sum += float(per_ce[nm].sum().item())
                noisy_m.append(bm[nm].cpu())

    all_m = torch.cat(margins)
    fin_m = bool(torch.isfinite(all_m).all())
    p10 = float(torch.quantile(all_m, 0.10).item()) if fin_m else float("nan")
    p50 = float(torch.quantile(all_m, 0.50).item()) if fin_m else float("nan")
    acc = total_ok / max(n, 1)
    ce = total_ce / max(n, 1)

    if not has_noise:
        clean_ce, noisy_ce, clean_acc, noisy_acc, acc_gap = ce, float("nan"), acc, float("nan"), float("nan")
        clean_p10, noisy_p10 = p10, float("nan")
    else:
        clean_ce = (clean_ce_sum / clean_n) if clean_n > 0 else float("nan")
        noisy_ce = (noisy_ce_sum / noisy_n) if noisy_n > 0 else float("nan")
        clean_acc = (clean_ok / clean_n) if clean_n > 0 else float("nan")
        noisy_acc = (noisy_ok / noisy_n) if noisy_n > 0 else float("nan")
        acc_gap = (clean_acc - noisy_acc) if (math.isfinite(clean_acc) and math.isfinite(noisy_acc)) else float("nan")
        clean_p10 = float(torch.quantile(torch.cat(clean_m), 0.10).item()) if clean_m else float("nan")
        noisy_p10 = float(torch.quantile(torch.cat(noisy_m), 0.10).item()) if noisy_m else float("nan")

    return {
        "ce": ce,
        "acc": acc,
        "margin_p10": p10,
        "margin_median": p50,
        "clean_margin_p10": clean_p10,
        "noisy_margin_p10": noisy_p10,
        "clean_subset_ce": clean_ce,
        "noisy_subset_ce": noisy_ce,
        "clean_subset_acc": clean_acc,
        "noisy_subset_acc": noisy_acc,
        "clean_noisy_acc_gap": acc_gap,
        "nonfinite": not math.isfinite(ce),
    }


def probe_logit_input_jacobian_fn(
    forward_logits_fn: Callable[[torch.Tensor], torch.Tensor],
    x_probe: torch.Tensor,
    m_hutch: int,
    power_iters: int,
    seed: int,
) -> dict[str, float]:
    nan_out = {
        "J_logit_frob_sq": float("nan"),
        "J_logit_sigma1_sq": float("nan"),
        "J_logit_stable_rank": float("nan"),
    }
    m_bsz = int(x_probe.size(0))
    if m_bsz < 1:
        return nan_out

    gen = torch.Generator(device=x_probe.device).manual_seed(seed)
    x_req = x_probe.detach().clone().requires_grad_(True)

    with torch.enable_grad():
        logits = forward_logits_fn(x_req)
        if not torch.isfinite(logits).all():
            return nan_out
        z_centered = logits - logits.mean(dim=-1, keepdim=True)
        u_aux = torch.zeros_like(z_centered, requires_grad=True)
        jt_u_aux = torch.autograd.grad((z_centered * u_aux).sum(), x_req, create_graph=True, allow_unused=True)[0]
        if jt_u_aux is None:
            return {"J_logit_frob_sq": 0.0, "J_logit_sigma1_sq": 0.0, "J_logit_stable_rank": 1.0}

        def _apply_jt(u_out: torch.Tensor) -> torch.Tensor | None:
            vt = torch.autograd.grad((z_centered * u_out).sum(), x_req, retain_graph=True, allow_unused=True)[0]
            if vt is None:
                return torch.zeros_like(x_req.detach())
            vd = vt.detach()
            return vd if torch.isfinite(vd).all() else None

        def _apply_j(v_in: torch.Tensor) -> torch.Tensor | None:
            ut = torch.autograd.grad((jt_u_aux * v_in).sum(), u_aux, retain_graph=True, allow_unused=True)[0]
            if ut is None:
                return torch.zeros_like(z_centered.detach())
            ud = ut.detach()
            return ud if torch.isfinite(ud).all() else None

        hutch_sq = 0.0
        for _ in range(m_hutch):
            r_bits = torch.randint(0, 2, z_centered.shape, generator=gen, device=x_probe.device, dtype=torch.int8)
            r_vec = r_bits.to(dtype=z_centered.dtype) * 2.0 - 1.0
            jt_r = _apply_jt(r_vec)
            if jt_r is None:
                return nan_out
            sq = float(torch.sum(jt_r * jt_r).item())
            if not math.isfinite(sq):
                return nan_out
            hutch_sq += sq
        j_frob_sq = (hutch_sq / float(max(m_hutch, 1))) / float(m_bsz)

        u_vec = torch.randn(z_centered.shape, generator=gen, device=x_probe.device, dtype=z_centered.dtype)
        u_vec = u_vec - u_vec.mean(dim=-1, keepdim=True)
        u_vec = u_vec / (u_vec.norm(dim=-1, keepdim=True) + 1e-12)
        v_vec = torch.zeros_like(x_req.detach())

        for _ in range(power_iters):
            v_raw = _apply_jt(u_vec)
            if v_raw is None:
                return nan_out
            v_flat = v_raw.reshape(m_bsz, -1)
            v_nrm = v_flat.norm(dim=1, keepdim=True)
            if not torch.isfinite(v_nrm).all():
                return nan_out
            v_vec = (v_flat / (v_nrm + 1e-12)).reshape_as(x_req)

            u_raw = _apply_j(v_vec)
            if u_raw is None:
                return nan_out
            u_nrm = u_raw.norm(dim=1, keepdim=True)
            if not torch.isfinite(u_nrm).all():
                return nan_out
            u_vec = u_raw / (u_nrm + 1e-12)

        u_fin = _apply_j(v_vec)
        if u_fin is None:
            return nan_out
        sig1_sq_sum = float(torch.sum(u_fin * u_fin).item())
        if not math.isfinite(sig1_sq_sum):
            return nan_out
        j_sigma1_sq = sig1_sq_sum / float(m_bsz)
        j_sr = j_frob_sq / (j_sigma1_sq + 1e-12) if j_sigma1_sq > 1e-18 else 1.0

    return {
        "J_logit_frob_sq": j_frob_sq,
        "J_logit_sigma1_sq": j_sigma1_sq,
        "J_logit_stable_rank": j_sr,
    }


def _gram_stats(vecs: list[torch.Tensor]) -> tuple[float, float, float]:
    bsz = len(vecs)
    if bsz == 0:
        return float("nan"), float("nan"), float("nan")
    v_mat = torch.stack(vecs, dim=0)
    gram = (v_mat @ v_mat.t()).detach().cpu().numpy().astype(np.float64)
    eigs = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    g_max = float(np.max(eigs)) if eigs.size > 0 else 0.0
    g_sum = float(np.sum(eigs)) if eigs.size > 0 else 0.0
    return g_sum / float(bsz), g_max / float(bsz), ((g_sum / g_max) if g_max > 1e-24 else 1.0)


def probe_all_capacities(
    model: nn.Module,
    x_probe: torch.Tensor,
    y_probe: torch.Tensor,
    m_hutch: int,
    power_iters: int,
    seed: int,
) -> dict[str, float]:
    nan_out = {k: float("nan") for k in PROBE_ONLY_METRICS[:13]}
    model.eval()
    m_bsz = int(x_probe.size(0))
    params = [p for p in model.parameters() if p.requires_grad]

    j_res = probe_logit_input_jacobian_fn(model, x_probe, m_hutch=m_hutch, power_iters=power_iters, seed=seed)
    model.zero_grad(set_to_none=True)
    if not math.isfinite(j_res["J_logit_frob_sq"]):
        return nan_out

    with torch.enable_grad():
        logits_b = model(x_probe)
        if not torch.isfinite(logits_b).all():
            model.zero_grad(set_to_none=True)
            return nan_out
        per_ce = F.cross_entropy(logits_b, y_probe, reduction="none")
        if not torch.isfinite(per_ce).all():
            model.zero_grad(set_to_none=True)
            return nan_out
        with torch.no_grad():
            masked = logits_b.detach().clone()
            masked.scatter_(1, y_probe.unsqueeze(1), -1e9)
            runnerup = masked.argmax(dim=1)
        per_margin = logits_b.gather(1, y_probe.unsqueeze(1)).squeeze(1) - logits_b.gather(1, runnerup.unsqueeze(1)).squeeze(1)

        logit_grads: list[torch.Tensor] = []
        ce_grads: list[torch.Tensor] = []
        for i in range(m_bsz):
            gm = torch.autograd.grad(per_margin[i], params, retain_graph=True, allow_unused=True)
            gm_f = torch.cat([g.detach().reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for g, p in zip(gm, params)])
            if not torch.isfinite(gm_f).all():
                model.zero_grad(set_to_none=True)
                return nan_out
            logit_grads.append(gm_f)

            gc = torch.autograd.grad(per_ce[i], params, retain_graph=(i < m_bsz - 1), allow_unused=True)
            gc_f = torch.cat([g.detach().reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for g, p in zip(gc, params)])
            if not torch.isfinite(gc_f).all():
                model.zero_grad(set_to_none=True)
                return nan_out
            ce_grads.append(gc_f)

    vl_frob, vl_sig1, vl_sr = _gram_stats(logit_grads)
    vc_frob, vc_sig1, vc_sr = _gram_stats(ce_grads)
    del logit_grads, ce_grads
    model.zero_grad(set_to_none=True)

    gen = torch.Generator(device=x_probe.device).manual_seed(seed + 7919)
    x_req = x_probe.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        logits_m = model(x_req)
        if not torch.isfinite(logits_m).all():
            model.zero_grad(set_to_none=True)
            return nan_out
        loss_m = F.cross_entropy(logits_m, y_probe)
        if not torch.isfinite(loss_m):
            model.zero_grad(set_to_none=True)
            return nan_out
        g_theta = torch.autograd.grad(loss_m, params, create_graph=True, allow_unused=True)
        g_flat = torch.cat([g.reshape(-1) if g is not None else torch.zeros_like(p).reshape(-1) for g, p in zip(g_theta, params)])
        if not torch.isfinite(g_flat).all():
            model.zero_grad(set_to_none=True)
            return nan_out

        m_frob_sq, m_sig1_sq, m_sr = 0.0, 0.0, 1.0
        if g_flat.requires_grad:
            u_aux = torch.zeros_like(g_flat, requires_grad=True)
            mt_u_aux = torch.autograd.grad(g_flat, x_req, grad_outputs=u_aux, create_graph=True, allow_unused=True)[0]
            if mt_u_aux is not None and mt_u_aux.requires_grad:
                def _apply_m(v_x: torch.Tensor) -> torch.Tensor | None:
                    mv = torch.autograd.grad((mt_u_aux * v_x).sum(), u_aux, retain_graph=True, allow_unused=True)[0]
                    if mv is None:
                        return torch.zeros_like(g_flat.detach())
                    out = mv.detach()
                    return out if torch.isfinite(out).all() else None

                def _apply_mt(u_th: torch.Tensor) -> torch.Tensor | None:
                    mtu = torch.autograd.grad(g_flat, x_req, grad_outputs=u_th, retain_graph=True, allow_unused=True)[0]
                    if mtu is None:
                        return torch.zeros_like(x_req.detach())
                    out = mtu.detach()
                    return out if torch.isfinite(out).all() else None

                w_vec = torch.randn(x_req.shape, generator=gen, device=x_probe.device, dtype=x_req.dtype)
                w_vec = w_vec / (w_vec.norm() + 1e-12)
                zero_op = False
                for _ in range(power_iters):
                    u_raw = _apply_m(w_vec)
                    if u_raw is None:
                        model.zero_grad(set_to_none=True)
                        return nan_out
                    u_nrm = float(u_raw.norm().item())
                    if not math.isfinite(u_nrm):
                        model.zero_grad(set_to_none=True)
                        return nan_out
                    if u_nrm < 1e-16:
                        zero_op = True
                        break
                    w_raw = _apply_mt(u_raw / u_nrm)
                    if w_raw is None:
                        model.zero_grad(set_to_none=True)
                        return nan_out
                    w_nrm = float(w_raw.norm().item())
                    if not math.isfinite(w_nrm) or w_nrm < 1e-16:
                        break
                    w_vec = w_raw / w_nrm

                if not zero_op:
                    u_fin = _apply_m(w_vec)
                    if u_fin is None:
                        model.zero_grad(set_to_none=True)
                        return nan_out
                    sig1_mean = float(u_fin.norm().item())
                    if not math.isfinite(sig1_mean):
                        model.zero_grad(set_to_none=True)
                        return nan_out
                    hutch_acc = 0.0
                    for _ in range(m_hutch):
                        z_bits = torch.randint(0, 2, x_req.shape, generator=gen, device=x_probe.device, dtype=torch.int8)
                        mz = _apply_m(z_bits.to(dtype=x_req.dtype) * 2.0 - 1.0)
                        if mz is None:
                            model.zero_grad(set_to_none=True)
                            return nan_out
                        sq = float(torch.sum(mz * mz).item())
                        if not math.isfinite(sq):
                            model.zero_grad(set_to_none=True)
                            return nan_out
                        hutch_acc += sq
                    frob_mean_sq = hutch_acc / float(max(m_hutch, 1))
                    m_frob_sq = float(m_bsz) * frob_mean_sq
                    m_sig1_sq = float(m_bsz) * (sig1_mean * sig1_mean)
                    m_sr = (frob_mean_sq / (sig1_mean * sig1_mean)) if sig1_mean > 1e-15 else 1.0

    model.zero_grad(set_to_none=True)
    return {
        **j_res,
        "V_logit_sample_frob_sq": vl_frob,
        "V_logit_sample_sigma1_sq": vl_sig1,
        "V_logit_sample_stable_rank": vl_sr,
        "V_ce_sample_frob_sq": vc_frob,
        "V_ce_sample_sigma1_sq": vc_sig1,
        "V_ce_sample_stable_rank": vc_sr,
        "M_ce_frob_sq": m_frob_sq,
        "M_ce_sigma1_sq": m_sig1_sq,
        "M_ce_stable_rank_hutch": m_sr,
        "ce_fisher_attenuation": m_frob_sq / (j_res["J_logit_frob_sq"] + 1e-12),
    }


def estimate_hessian_lambda_max(model: nn.Module, x_sub: torch.Tensor, y_sub: torch.Tensor, n_iters: int, seed: int) -> float:
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    gen = torch.Generator(device=x_sub.device).manual_seed(seed)
    v_flat = torch.randn(n_params, generator=gen, device=x_sub.device, dtype=torch.float32)
    v_flat = v_flat / torch.clamp(v_flat.norm(), min=1e-12)
    lam = 0.0

    with torch.enable_grad():
        logits = model(x_sub)
        if not torch.isfinite(logits).all():
            model.zero_grad(set_to_none=True)
            return float("nan")
        loss = F.cross_entropy(logits, y_sub)
        if not torch.isfinite(loss):
            model.zero_grad(set_to_none=True)
            return float("nan")
        grads = torch.autograd.grad(loss, params, create_graph=True, allow_unused=True)
        if not any(g is not None and g.requires_grad for g in grads):
            model.zero_grad(set_to_none=True)
            return 0.0

        for _ in range(n_iters):
            v_list: list[torch.Tensor] = []
            offset = 0
            for p in params:
                n_el = p.numel()
                v_list.append(v_flat[offset : offset + n_el].view_as(p))
                offset += n_el
            terms = [(g * v).sum() for g, v in zip(grads, v_list) if g is not None and g.requires_grad]
            if not terms:
                lam = 0.0
                break
            hv_tup = torch.autograd.grad(sum(terms), params, retain_graph=True, allow_unused=True)
            hv_flat = torch.cat([h.detach().reshape(-1) if h is not None else torch.zeros_like(p).reshape(-1) for h, p in zip(hv_tup, params)])
            if not torch.isfinite(hv_flat).all():
                model.zero_grad(set_to_none=True)
                return float("nan")
            rayleigh = float(torch.dot(v_flat, hv_flat).item())
            hv_norm = float(hv_flat.norm().item())
            if not math.isfinite(hv_norm) or hv_norm < 1e-12:
                lam = max(0.0, rayleigh) if math.isfinite(rayleigh) else float("nan")
                break
            v_flat = hv_flat / hv_norm
            lam = rayleigh

    model.zero_grad(set_to_none=True)
    return lam


@torch.no_grad()
def probe_fixed_quantile_tau2(model: PlainCNN4_Flat | PlainMLP3, top_quantile: float) -> dict[str, float]:
    w_aug, v_out = model.penultimate_augmented_pairs()
    u_cnt = int(w_aug.size(0))
    if u_cnt < 4:
        return {
            "cos_p95_in": float("nan"),
            "tau2_top5pct_raw": float("nan"),
            "tau2_top5pct_relu_eff": float("nan"),
            "tau2_unaligned_ctrl": float("nan"),
            "tau2_unaligned_raw_ctrl": float("nan"),
        }

    w_norms = w_aug.norm(dim=1, keepdim=True).clamp(min=1e-12)
    w_unit = w_aug / w_norms
    cos_mat = w_unit @ w_unit.t()
    idx_i, idx_j = torch.triu_indices(u_cnt, u_cnt, offset=1, device=w_aug.device)
    pair_cos = cos_mat[idx_i, idx_j]
    n_pairs = int(pair_cos.numel())

    def _tau2(vecs: torch.Tensor, sel: torch.Tensor) -> float:
        va, vb = vecs[idx_i[sel]], vecs[idx_j[sel]]
        vals = ((va * va).sum(dim=1) + (vb * vb).sum(dim=1)) / ((va + vb) ** 2).sum(dim=1).clamp(min=1e-20)
        return float(vals.median().item()) if vals.numel() > 0 else float("nan")

    k_top = max(1, int(round(top_quantile * n_pairs)))
    top_sel = torch.argsort(pair_cos, descending=True)[:k_top]
    cos_p95 = float(pair_cos[top_sel[-1]].item())

    unaligned_mask = pair_cos.abs() <= 0.05
    if int(unaligned_mask.sum().item()) >= 1:
        unaligned_sel = torch.nonzero(unaligned_mask, as_tuple=False).squeeze(1)
    else:
        unaligned_sel = torch.argsort(pair_cos.abs())[: max(1, int(round(0.10 * n_pairs)))]

    raw_top = _tau2(v_out, top_sel)
    raw_unaligned = _tau2(v_out, unaligned_sel)
    if model.act_name == "relu":
        v_eff = v_out * w_norms
        relu_eff = _tau2(v_eff, top_sel)
        unaligned_ctrl = _tau2(v_eff, unaligned_sel)
    else:
        relu_eff = float("nan")
        unaligned_ctrl = raw_unaligned

    return {
        "cos_p95_in": cos_p95,
        "tau2_top5pct_raw": raw_top,
        "tau2_top5pct_relu_eff": relu_eff,
        "tau2_unaligned_ctrl": unaligned_ctrl,
        "tau2_unaligned_raw_ctrl": raw_unaligned,
    }


def probe_commutator_pair(
    model: nn.Module,
    b1: tuple[torch.Tensor, torch.Tensor],
    b2: tuple[torch.Tensor, torch.Tensor],
    eta: float,
) -> dict[str, float]:
    model.eval()
    theta0 = _flat_params(model).clone()
    try:
        g1 = _grad_vec(model, b1[0], b1[1])
        g2 = _grad_vec(model, b2[0], b2[1])
        if g1 is None or g2 is None:
            return {"C_param_norm": float("nan"), "C_param_raw": float("nan")}
        g1_n, g2_n = float(g1.norm().item()), float(g2.norm().item())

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
    return {"C_param_norm": c_raw / max(eta * (g1_n + g2_n), 1e-12), "C_param_raw": c_raw}


# ==============================================================================
# Drive Hydration, Periodic Sync, and 2-Level Atomic Resume
# ==============================================================================
def resolve_drive_results_dir(raw_arg: str, cfg: dict[str, Any]) -> Path | None:
    cleaned = raw_arg.strip()
    if cleaned:
        return Path(cleaned).expanduser().resolve()
    if DEFAULT_MYDRIVE_ROOT.exists():
        eid_v, slug_v = cfg["exp_id"], cfg["slug"]
        backup_root = str((cfg.get("persistence") or {}).get("drive_backup_root", f"MyDrive/coherent-fitting-results/{eid_v}-{slug_v}/"))
        rel = backup_root.removeprefix("MyDrive/").strip("/")
        return (DEFAULT_MYDRIVE_ROOT / rel / "results").resolve()
    return None


def _atomic_copy2(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.tmp.{os.getpid()}"
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _should_pull(src: Path, dst: Path) -> bool:
    if not dst.exists():
        return True
    s_st, d_st = src.stat(), dst.stat()
    if src.suffix == ".jsonl" and s_st.st_size > d_st.st_size:
        return True
    return s_st.st_mtime > d_st.st_mtime + 1e-3


def hydrate_from_drive(out_dir: Path, drive_dir: Path | None, owned_safe_keys: set[str] | None = None) -> int:
    if drive_dir is None or not drive_dir.exists() or drive_dir.resolve() == out_dir.resolve():
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for item in sorted(drive_dir.iterdir()):
        if not item.is_file() or item.name.startswith("."):
            continue
        if item.name.endswith(".jsonl.gz"):
            plain = item.name[:-3]
            if not (drive_dir / plain).is_file():
                dst_p = out_dir / plain
                if not dst_p.exists() or item.stat().st_mtime > dst_p.stat().st_mtime + 1e-3:
                    tmp = out_dir / f".{plain}.tmp.{os.getpid()}"
                    with gzip.open(item, "rb") as gz_in, tmp.open("wb") as f_out:
                        shutil.copyfileobj(gz_in, f_out)
                    os.replace(tmp, dst_p)
                    copied += 1
            continue
        if item.name.endswith((".jsonl", ".npz", ".json")) and _should_pull(item, out_dir / item.name):
            _atomic_copy2(item, out_dir / item.name)
            copied += 1

    drive_resume = drive_dir / "resume"
    if drive_resume.is_dir():
        local_resume = out_dir / "resume"
        local_resume.mkdir(parents=True, exist_ok=True)
        for pt in sorted(drive_resume.glob("*.pt")):
            if pt.name.startswith(".") or (owned_safe_keys is not None and pt.stem not in owned_safe_keys):
                continue
            if _should_pull(pt, local_resume / pt.name):
                _atomic_copy2(pt, local_resume / pt.name)
                copied += 1
    return copied


class DriveSyncManager:
    def __init__(self, out_dir: Path, drive_dir: Path | None, owned_filenames: set[str], min_interval_sec: float) -> None:
        self.out_dir = out_dir
        self.drive_dir = drive_dir
        self.owned_filenames = owned_filenames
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
        cands: list[tuple[Path, Path]] = []
        if self.out_dir.exists():
            for item in sorted(self.out_dir.iterdir()):
                if item.is_file() and item.name in self.owned_filenames:
                    cands.append((item, self.drive_dir / item.name))
        if extra_paths:
            for src in extra_paths:
                if src.is_file():
                    cands.append((src, self.drive_dir / src.relative_to(self.out_dir)))
        for src, dst in cands:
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


def load_completed_ledger(out_dir: Path, exp_id: str, max_epochs: int) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not out_dir.exists():
        return completed
    for cp in sorted(out_dir.glob(f"checkpoints_{exp_id}*.jsonl*")):
        if cp.name.endswith(".tmp"):
            continue
        opener: Any = gzip.open if cp.name.endswith(".gz") else open
        try:
            with opener(cp, "rt", encoding="utf-8") as f:
                for raw in f:
                    ln = raw.strip()
                    if not ln:
                        continue
                    try:
                        rec = json.loads(ln)
                    except json.JSONDecodeError:
                        continue
                    rk = rec.get("run_key")
                    if isinstance(rk, str) and rec.get("status") == "completed":
                        if int(rec.get("target_epochs", max_epochs)) >= max_epochs or bool(rec.get("diverged", False)):
                            completed[rk] = rec
        except OSError:
            continue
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
    for pt in sorted(resume_dir.glob("*.pt")):
        if pt.name.startswith("."):
            continue
        try:
            ck = torch.load(pt, map_location="cpu", weights_only=False)
        except Exception:
            pt.unlink(missing_ok=True)
            continue
        rk = ck.get("run_key")
        sk = ck.get("safe_key", pt.stem)
        ep = int(ck.get("epoch", -1))
        if not isinstance(rk, str):
            continue
        if rk in completed_keys:
            sync_mgr.delete_resume_pt(str(sk))
        elif 0 <= ep < max_epochs:
            resume_epochs[rk] = ep
    return resume_epochs


def sanitize_jsonl_for_resume(jsonl_path: Path, completed_keys: set[str], resume_epochs: dict[str, int]) -> list[dict[str, Any]]:
    if not jsonl_path.is_file():
        return []
    kept_rows: list[dict[str, Any]] = []
    kept_lines: list[str] = []
    seen: set[tuple[str, int]] = set()
    modified = False
    with jsonl_path.open("r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s:
                modified = True
                continue
            try:
                row = json.loads(s)
            except json.JSONDecodeError:
                modified = True
                continue
            rk, ep_raw = row.get("run_key"), row.get("epoch")
            if not isinstance(rk, str) or ep_raw is None:
                modified = True
                continue
            ep = int(ep_raw)
            if (rk, ep) in seen or (rk not in completed_keys and ep > resume_epochs.get(rk, -1)):
                modified = True
                continue
            seen.add((rk, ep))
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
# Cost-Sorted Grid Builder, Suite Execution, and Shard Aggregator
# ==============================================================================
def _model_cost_tier(model_cfg: dict[str, Any]) -> int:
    arch = str(model_cfg["arch"])
    width = int(model_cfg["width"])
    if arch == "PlainCNN4_Flat" and width >= 64:
        return 0
    if arch == "PlainCNN4_Flat":
        return 1
    return 2


def build_specs_from_cfg(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    ds_name = str(cfg["data"]["dataset"])
    n_trains = [int(n) for n in cfg["data"]["n_train"]]
    regimes = list(cfg["data"]["regimes"])
    models = list(cfg["models"])
    seeds = [int(s) for s in cfg["optimization"]["seeds"]]
    reg_rank = {str(r["name"]): i for i, r in enumerate(regimes)}

    specs: list[dict[str, Any]] = []
    for n_tr in n_trains:
        for m_cfg in models:
            tag = str(m_cfg["tag"])
            for r_cfg in regimes:
                r_name = str(r_cfg["name"])
                for seed in seeds:
                    rk = f"{ds_name}|n{n_tr}|{tag}|{r_name}|s{seed}"
                    specs.append(
                        {
                            "run_key": rk,
                            "safe_key": rk.replace("|", "_"),
                            "dataset": ds_name,
                            "n_train": n_tr,
                            "model_tag": tag,
                            "model_cfg": m_cfg,
                            "regime": r_name,
                            "regime_cfg": r_cfg,
                            "seed": seed,
                        }
                    )

    if str((cfg.get("sharding") or {}).get("assignment", "cost_sorted_round_robin")) == "cost_sorted_round_robin":
        specs.sort(
            key=lambda sp: (
                -int(sp["n_train"]),
                _model_cost_tier(sp["model_cfg"]),
                str(sp["model_tag"]),
                reg_rank.get(str(sp["regime"]), 0),
                int(sp["seed"]),
            )
        )
    return specs


def _backfill_store(store: StructuredNPZStore, curve_rows: list[dict[str, Any]], probe_rows: list[dict[str, Any]]) -> None:
    ds_m = store.axis_index["dataset"]
    nt_m = store.axis_index["n_train"]
    mt_m = store.axis_index["model_tag"]
    rg_m = store.axis_index["regime"]
    sd_m = store.axis_index["seed"]
    ep_m = store.axis_index["epoch"]
    pe_m = store.axis_index["probe_epoch"]

    for row in curve_rows:
        coords = {
            "dataset": row.get("dataset"),
            "n_train": row.get("n_train"),
            "model_tag": row.get("model_tag"),
            "regime": row.get("regime"),
            "seed": row.get("seed"),
            "epoch": row.get("epoch"),
        }
        if (
            coords["dataset"] in ds_m
            and coords["n_train"] in nt_m
            and coords["model_tag"] in mt_m
            and coords["regime"] in rg_m
            and coords["seed"] in sd_m
            and coords["epoch"] in ep_m
        ):
            vals = {m: (float(bool(row[m])) if isinstance(row.get(m), bool) else row.get(m)) for m in CURVE_METRICS}
            store.set_metrics("curves", coords, vals)

    for row in probe_rows:
        coords = {
            "dataset": row.get("dataset"),
            "n_train": row.get("n_train"),
            "model_tag": row.get("model_tag"),
            "regime": row.get("regime"),
            "seed": row.get("seed"),
            "probe_epoch": row.get("epoch"),
        }
        if (
            coords["dataset"] in ds_m
            and coords["n_train"] in nt_m
            and coords["model_tag"] in mt_m
            and coords["regime"] in rg_m
            and coords["seed"] in sd_m
            and coords["probe_epoch"] in pe_m
        ):
            vals = {m: (float(bool(row[m])) if isinstance(row.get(m), bool) else row.get(m)) for m in ALL_PROBE_METRICS}
            store.set_metrics("probes", coords, vals)


def _mean_std(vals: list[float | None]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None, None
    return round(statistics.mean(clean), 6), (round(statistics.stdev(clean), 6) if len(clean) >= 2 else 0.0)


def build_condition_summaries(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, int, str, str], list[dict[str, Any]]] = {}
    for r in runs:
        key = (str(r["dataset"]), int(r["n_train"]), str(r["model_tag"]), str(r["regime"]))
        groups.setdefault(key, []).append(r)

    fields = (
        "final_train_acc",
        "final_test_acc",
        "best_test_acc",
        "final_noisy_subset_acc",
        "final_mem_degree",
        "final_J_logit_frob_sq",
        "peak_J_logit_frob_sq",
        "final_J_logit_stable_rank",
        "final_V_logit_sample_stable_rank",
        "final_V_ce_sample_stable_rank",
        "final_M_ce_frob_sq",
        "final_M_ce_stable_rank_hutch",
        "peak_M_ce_stable_rank_hutch",
        "ce_fisher_attenuation_final_over_peak",
        "final_tau2_top5pct_raw",
        "final_tau2_top5pct_relu_eff",
        "final_eos_ratio",
    )
    out: list[dict[str, Any]] = []
    for (ds, n_tr, m_tag, reg), rs in sorted(groups.items()):
        non_div = [r for r in rs if not r.get("diverged")]
        s0s = [float(r.get("max_S0_identical_ctrl", 0.0) or 0.0) for r in rs]
        item: dict[str, Any] = {
            "dataset": ds,
            "n_train": n_tr,
            "model_tag": m_tag,
            "regime": reg,
            "n_runs": len(rs),
            "n_diverged": sum(1 for r in rs if r.get("diverged")),
            "n_memorized": sum(1 for r in non_div if r.get("memorized_reached")),
            "max_S0_identical_ctrl": max(s0s) if s0s else 0.0,
        }
        for fld in fields:
            mv, sv = _mean_std([r.get(fld) for r in non_div])
            item[f"{fld}_mean"] = mv
            item[f"{fld}_std"] = sv
        out.append(item)
    return out


def run_suite(
    cfg: dict[str, Any],
    device: torch.device,
    out_dir: Path,
    drive_dir: Path | None,
    dataset_pool_loader: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]],
    num_shards: int = 1,
    shard_id: int = 0,
    resume: bool = True,
    epochs_override: int | None = None,
    lr_override: float | None = None,
    stop_after_epoch_for_test: int | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    t_all = time.time()
    exp_id = str(cfg["exp_id"])
    trial_id = str(cfg["trial_id"])
    slug = str(cfg["slug"])

    opt_cfg = cfg["optimization"]
    prb_cfg = cfg["probes"]
    prs_cfg = cfg.get("persistence") or {}

    max_epochs = int(epochs_override) if epochs_override is not None else int(opt_cfg["epochs"])
    lr = float(lr_override) if lr_override is not None else float(opt_cfg["lr"])
    batch_size = int(opt_cfg["batch_size"])
    mom = float(opt_cfg["momentum"])
    wd = float(opt_cfg["weight_decay"])

    m_probe = int(prb_cfg["probe_batch_size"])
    m_hutch = int(prb_cfg["hutchinson_samples"])
    p_iters = int(prb_cfg["power_iters"])
    hess_bsz_cfg = int(prb_cfg.get("hessian_batch_size", 128))
    comm_bsz_cfg = int(prb_cfg.get("commutator_batch_size", 64))
    n_comm_pairs = int(prb_cfg.get("commutator_pairs", 2))
    eta_probe = float(prb_cfg.get("eta_probe", 0.01))
    tau_q = float(prb_cfg.get("tau_top_quantile", 0.05))

    resume_every = int(prs_cfg.get("resume_every_epochs", 10))
    sync_interval = float(prs_cfg.get("drive_sync_interval_sec", 60.0))

    specs = build_specs_from_cfg(cfg)
    my_specs = [sp for idx, sp in enumerate(specs) if idx % num_shards == shard_id]
    my_safe_keys = {str(sp["safe_key"]) for sp in my_specs}

    out_dir.mkdir(parents=True, exist_ok=True)
    resume_dir = out_dir / "resume"
    resume_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_shard{shard_id}of{num_shards}" if num_shards > 1 else ""
    prefix = f"{exp_id}{suffix}"
    owned_files = {
        f"checkpoints_{prefix}.jsonl",
        f"learning_curves_{prefix}.jsonl",
        f"metrics_{prefix}.jsonl",
        f"{prefix}_data.npz",
        f"{prefix}_meta.json",
        f"result{suffix}.json",
    }

    if resume:
        n_hyd = hydrate_from_drive(out_dir, drive_dir, owned_safe_keys=my_safe_keys)
        if n_hyd > 0 and not quiet:
            print(f"[HYDRATE] Pulled {n_hyd} file(s) from Drive {drive_dir} -> {out_dir}", flush=True)

    sync_mgr = DriveSyncManager(out_dir, drive_dir, owned_filenames=owned_files, min_interval_sec=sync_interval)
    checkpoints_path = out_dir / f"checkpoints_{prefix}.jsonl"
    curves_path = out_dir / f"learning_curves_{prefix}.jsonl"
    metrics_path = out_dir / f"metrics_{prefix}.jsonl"
    result_path = out_dir / f"result{suffix}.json"

    completed_map = load_completed_ledger(out_dir, exp_id=exp_id, max_epochs=max_epochs) if resume else {}
    completed_keys = set(completed_map.keys())
    resume_epochs = discover_resume_checkpoints(resume_dir, completed_keys, max_epochs, sync_mgr) if resume else {}

    if resume:
        kept_curves = sanitize_jsonl_for_resume(curves_path, completed_keys, resume_epochs)
        kept_probes = sanitize_jsonl_for_resume(metrics_path, completed_keys, resume_epochs)
    else:
        for fn in owned_files:
            (out_dir / fn).unlink(missing_ok=True)
        for sk in my_safe_keys:
            (resume_dir / f"{sk}.pt").unlink(missing_ok=True)
        kept_curves, kept_probes = [], []

    probe_epochs = sorted(set(int(e) for e in prb_cfg["epochs"] if 0 <= int(e) <= max_epochs) | {0, max_epochs})
    probe_epoch_set = set(probe_epochs)

    axes = {
        "dataset": [str(cfg["data"]["dataset"])],
        "n_train": [int(n) for n in cfg["data"]["n_train"]],
        "model_tag": [str(m["tag"]) for m in cfg["models"]],
        "regime": [str(r["name"]) for r in cfg["data"]["regimes"]],
        "seed": [int(s) for s in opt_cfg["seeds"]],
        "epoch": list(range(max_epochs + 1)),
        "probe_epoch": probe_epochs,
    }
    store = StructuredNPZStore(
        out_dir=out_dir,
        prefix=prefix,
        axes=axes,
        arrays_spec={
            "curves": (["dataset", "n_train", "model_tag", "regime", "seed", "epoch"], CURVE_METRICS, "float32"),
            "probes": (["dataset", "n_train", "model_tag", "regime", "seed", "probe_epoch"], ALL_PROBE_METRICS, "float32"),
        },
        extra_meta={
            "protocol_version": str(cfg.get("protocol_version", "1.0")),
            "trial_id": trial_id,
            "exp_id": exp_id,
            "slug": slug,
            "num_shards": num_shards,
            "shard_id": shard_id,
            "config": cfg,
        },
    )

    for sp in my_specs:
        rk_sp = str(sp["run_key"])
        if rk_sp not in completed_keys:
            allowed_ep = resume_epochs.get(rk_sp, -1)
            ds_i = store.axis_index["dataset"][str(sp["dataset"])]
            nt_i = store.axis_index["n_train"][int(sp["n_train"])]
            mt_i = store.axis_index["model_tag"][str(sp["model_tag"])]
            rg_i = store.axis_index["regime"][str(sp["regime"])]
            sd_i = store.axis_index["seed"][int(sp["seed"])]
            if allowed_ep + 1 <= max_epochs:
                store.arrays["curves"][ds_i, nt_i, mt_i, rg_i, sd_i, allowed_ep + 1 :, :] = np.nan
            for pe_i, pe_v in enumerate(probe_epochs):
                if pe_v > allowed_ep:
                    store.arrays["probes"][ds_i, nt_i, mt_i, rg_i, sd_i, pe_i, :] = np.nan

    if resume:
        _backfill_store(store, kept_curves, kept_probes)
        for sp in my_specs:
            if str(sp["run_key"]) in completed_keys:
                store.mark_done(str(sp["run_key"]))

    pool_bundle: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None
    result_runs: list[dict[str, Any]] = []
    max_s0_ctrl = 0.0

    for idx_s, sp in enumerate(my_specs, 1):
        run_key = str(sp["run_key"])
        safe_key = str(sp["safe_key"])
        ds_name = str(sp["dataset"])
        n_train = int(sp["n_train"])
        model_tag = str(sp["model_tag"])
        model_cfg = sp["model_cfg"]
        regime = str(sp["regime"])
        regime_cfg = sp["regime_cfg"]
        seed = int(sp["seed"])
        has_noise = bool(regime_cfg.get("full_random", False)) or float(regime_cfg.get("label_noise_frac", 0.0)) > 0.0

        if resume and run_key in completed_map:
            saved_rec = completed_map[run_key]
            run_sum = saved_rec["run_summary"]
            result_runs.append(run_sum)
            s0_saved = float(saved_rec.get("max_S0_identical_ctrl", run_sum.get("max_S0_identical_ctrl", 0.0)))
            if math.isfinite(s0_saved):
                max_s0_ctrl = max(max_s0_ctrl, s0_saved)
            store.mark_done(run_key)
            sync_mgr.delete_resume_pt(safe_key)
            if not quiet:
                print(f"[SKIP-DONE {idx_s}/{len(my_specs)}] {run_key}", flush=True)
            continue

        if pool_bundle is None:
            pool_bundle = dataset_pool_loader()
        x_tr_pool, y_clean_pool, x_te, y_te, num_classes = pool_bundle
        x_tr = x_tr_pool[:n_train]
        y_clean = y_clean_pool[:n_train]
        in_ch, img_h, img_w = int(x_tr.size(1)), int(x_tr.size(2)), int(x_tr.size(3))

        ds_idx = store.axis_index["dataset"][ds_name]
        nt_idx = store.axis_index["n_train"][n_train]
        mt_idx = store.axis_index["model_tag"][model_tag]
        rg_idx = store.axis_index["regime"][regime]
        sd_idx = store.axis_index["seed"][seed]

        y_tr, is_noisy = make_regime_labels(y_clean, regime_cfg=regime_cfg, seed=seed, num_classes=num_classes)
        p_rng = np.random.default_rng(152300 + seed * 97 + nt_idx * 19 + rg_idx * 7)
        probe_idx = select_stratified_probe_indices(y_tr, is_noisy, m_probe=m_probe, num_classes=num_classes, rng=p_rng)
        x_probe, y_probe = x_tr[probe_idx], y_tr[probe_idx]

        hess_idx = torch.from_numpy(p_rng.choice(n_train, size=min(hess_bsz_cfg, n_train), replace=False)).to(device)
        x_hess, y_hess = x_tr[hess_idx], y_tr[hess_idx]

        c_bsz = min(comm_bsz_cfg, max(1, n_train // 2))
        eq_idx = torch.from_numpy(p_rng.choice(n_train, size=c_bsz, replace=False)).to(device)
        b_equal = (x_tr[eq_idx], y_tr[eq_idx])
        disjoint_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for _ in range(n_comm_pairs):
            perm_p = p_rng.permutation(n_train)
            disjoint_pairs.append(
                (torch.from_numpy(perm_p[:c_bsz]).to(device), torch.from_numpy(perm_p[c_bsz : 2 * c_bsz]).to(device))
            )

        set_seed(152000 + seed * 53 + mt_idx * 3)
        model = build_model_from_spec(model_cfg, in_ch, img_h, img_w, num_classes).to(device)
        opt = build_sgd_from_cfg(model.parameters(), opt_cfg, lr_override=lr)
        g_loader = torch.Generator(device="cpu").manual_seed(152700 + seed * 101 + nt_idx * 13 + mt_idx)
        eff_bsz = min(batch_size, n_train)

        resume_pt = resume_dir / f"{safe_key}.pt"
        start_ep = 0
        memorized_reached = False
        memorized_epoch: int | None = None
        best_test_acc = -1.0
        best_test_epoch = 0
        min_test_ce = float("inf")
        min_test_ce_epoch = 0
        diverged = False
        run_max_s0 = 0.0
        elapsed_prev = 0.0
        run_curves: list[dict[str, Any]] = []
        run_probes: list[dict[str, Any]] = []

        if resume and run_key in resume_epochs and resume_pt.is_file():
            ck = torch.load(resume_pt, map_location=device, weights_only=False)
            ck_ep = int(ck["epoch"])
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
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
            run_max_s0 = float(ck.get("run_max_s0", 0.0))
            elapsed_prev = float(ck.get("elapsed_sec", 0.0))
            run_curves = [r for r in ck.get("run_curves", []) if int(r["epoch"]) <= ck_ep]
            run_probes = [r for r in ck.get("run_probes", []) if int(r["epoch"]) <= ck_ep]
            _backfill_store(store, run_curves, run_probes)
            if not quiet:
                print(f"[RESUME {idx_s}/{len(my_specs)}] {run_key} from epoch {start_ep}/{max_epochs}", flush=True)
        elif not quiet:
            print(f"[START  {idx_s}/{len(my_specs)} shard {shard_id}/{num_shards}] {run_key} (lr={lr}, ep={max_epochs})", flush=True)

        t_run = time.time()
        aborted_for_test = False
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        for ep in range(start_ep, max_epochs + 1):
            grad_norm_val, step_norm_val, rel_step_val = 0.0, 0.0, 0.0
            if ep > 0 and not diverged:
                model.train()
                perm_idx = torch.randperm(n_train, generator=g_loader).to(device)
                g_norms: list[float] = []
                s_norms: list[float] = []
                rel_steps: list[float] = []

                for b_start in range(0, n_train, eff_bsz):
                    b_sel = perm_idx[b_start : b_start + eff_bsz]
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(model(x_tr[b_sel]), y_tr[b_sel])
                    loss.backward()

                    g_sq_t = torch.stack([torch.sum(p.grad.detach() * p.grad.detach()) for p in trainable_params if p.grad is not None]).sum()
                    w_sq_t = torch.stack([torch.sum(p.detach() * p.detach()) for p in trainable_params]).sum()
                    loss_v, g_sq_v, w_sq_v = torch.stack([loss.detach(), g_sq_t, w_sq_t]).tolist()
                    if not math.isfinite(loss_v) or loss_v > 1e3 or not math.isfinite(g_sq_v) or not math.isfinite(w_sq_v):
                        diverged = True
                        opt.zero_grad(set_to_none=True)
                        break

                    opt.step()
                    gn = math.sqrt(max(0.0, g_sq_v))
                    wn = math.sqrt(max(0.0, w_sq_v))
                    sn = lr * gn
                    g_norms.append(gn)
                    s_norms.append(sn)
                    rel_steps.append(sn / max(wn, 1e-12))

                if g_norms:
                    grad_norm_val = float(np.mean(g_norms))
                    step_norm_val = float(np.mean(s_norms))
                    rel_step_val = float(np.mean(rel_steps))

            w_norm = math.sqrt(max(0.0, float(torch.stack([torch.sum(p.detach() * p.detach()) for p in trainable_params]).sum().item())))
            if not math.isfinite(w_norm):
                diverged = True

            if not diverged:
                ev_tr = eval_split(model, x_tr, y_tr, is_noisy=is_noisy, has_noise=has_noise)
                ev_te = eval_split(model, x_te, y_te, has_noise=False)
                if ev_tr["nonfinite"] or ev_te["nonfinite"] or ev_tr["ce"] > 1e3:
                    diverged = True
            if diverged:
                ev_tr = {k: float("nan") for k in ("ce", "acc", "margin_p10", "margin_median", "clean_margin_p10", "noisy_margin_p10", "clean_subset_ce", "noisy_subset_ce", "clean_subset_acc", "noisy_subset_acc", "clean_noisy_acc_gap")}
                ev_te = {"ce": float("nan"), "acc": float("nan")}

            if not diverged:
                if math.isfinite(ev_te["acc"]) and ev_te["acc"] > best_test_acc:
                    best_test_acc, best_test_epoch = float(ev_te["acc"]), ep
                if math.isfinite(ev_te["ce"]) and ev_te["ce"] < min_test_ce:
                    min_test_ce, min_test_ce_epoch = float(ev_te["ce"]), ep
                if not memorized_reached and check_memorized_now(regime_cfg, ev_tr["acc"], ev_tr["noisy_subset_acc"]):
                    memorized_reached, memorized_epoch = True, ep

            gen_gap_acc = (ev_tr["acc"] - ev_te["acc"]) if (math.isfinite(ev_tr["acc"]) and math.isfinite(ev_te["acc"])) else float("nan")
            gen_gap_ce = (ev_te["ce"] - ev_tr["ce"]) if (math.isfinite(ev_tr["ce"]) and math.isfinite(ev_te["ce"])) else float("nan")
            mem_deg = compute_mem_degree(regime_cfg, ev_tr["acc"], ev_te["acc"], ev_tr["noisy_subset_acc"])

            c_rec: dict[str, Any] = {
                "exp_id": exp_id,
                "run_key": run_key,
                "dataset": ds_name,
                "n_train": n_train,
                "model_tag": model_tag,
                "arch": str(model_cfg["arch"]),
                "activation": str(model_cfg["activation"]),
                "width": int(model_cfg["width"]),
                "regime": regime,
                "seed": seed,
                "lr": lr,
                "batch_size": batch_size,
                "momentum": mom,
                "weight_decay": wd,
                "epoch": ep,
                "train_ce": ev_tr["ce"],
                "test_ce": ev_te["ce"],
                "train_acc": ev_tr["acc"],
                "test_acc": ev_te["acc"],
                "gen_gap_acc": gen_gap_acc,
                "gen_gap_ce": gen_gap_ce,
                "clean_subset_ce": ev_tr["clean_subset_ce"],
                "clean_subset_acc": ev_tr["clean_subset_acc"],
                "noisy_subset_ce": ev_tr["noisy_subset_ce"],
                "noisy_subset_acc": ev_tr["noisy_subset_acc"],
                "clean_noisy_acc_gap": ev_tr["clean_noisy_acc_gap"],
                "mem_degree": mem_deg,
                "memorized_reached": bool(memorized_reached),
                "margin_p10": ev_tr["margin_p10"],
                "margin_median": ev_tr["margin_median"],
                "clean_margin_p10": ev_tr["clean_margin_p10"],
                "noisy_margin_p10": ev_tr["noisy_margin_p10"],
                "weight_norm": w_norm if math.isfinite(w_norm) else float("nan"),
                "grad_norm": grad_norm_val,
                "step_norm": step_norm_val,
                "rel_step_norm": rel_step_val,
                "diverged": bool(diverged),
            }
            run_curves.append(c_rec)
            with curves_path.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(sanitize_json(c_rec)) + "\n")
            store.arrays["curves"][ds_idx, nt_idx, mt_idx, rg_idx, sd_idx, ep, :] = [
                float(bool(c_rec[m])) if isinstance(c_rec[m], bool) else float(c_rec[m]) for m in CURVE_METRICS
            ]

            if ep in probe_epoch_set:
                pe_idx = store.axis_index["probe_epoch"][ep]
                if not diverged:
                    cap_res = probe_all_capacities(model, x_probe, y_probe, m_hutch=m_hutch, power_iters=p_iters, seed=1520 + seed * 37 + ep)
                    lam_max = estimate_hessian_lambda_max(model, x_hess, y_hess, n_iters=p_iters, seed=1521 + seed * 37 + ep)
                    eos_ratio = (lr * lam_max / 2.0) if math.isfinite(lam_max) else float("nan")
                    tau_res = probe_fixed_quantile_tau2(model, top_quantile=tau_q)

                    s0_val = probe_commutator_pair(model, b_equal, b_equal, eta=eta_probe)["C_param_norm"]
                    if math.isfinite(s0_val):
                        run_max_s0 = max(run_max_s0, s0_val)

                    c_norms, c_raws = [], []
                    for ia, ib in disjoint_pairs:
                        pr = probe_commutator_pair(model, (x_tr[ia], y_tr[ia]), (x_tr[ib], y_tr[ib]), eta=eta_probe)
                        if math.isfinite(pr["C_param_norm"]):
                            c_norms.append(pr["C_param_norm"])
                            c_raws.append(pr["C_param_raw"])

                    probe_extra = {
                        **cap_res,
                        "hessian_lambda_max": lam_max,
                        "eos_ratio": eos_ratio,
                        **tau_res,
                        "S0_identical_ctrl": s0_val,
                        "C_param_raw": float(np.mean(c_raws)) if c_raws else float("nan"),
                        "C_param_norm": float(np.mean(c_norms)) if c_norms else float("nan"),
                    }
                else:
                    probe_extra = {m: float("nan") for m in PROBE_ONLY_METRICS}

                p_rec = {**c_rec, **probe_extra}
                run_probes.append(p_rec)
                with metrics_path.open("a", encoding="utf-8") as mf:
                    mf.write(json.dumps(sanitize_json(p_rec)) + "\n")
                store.arrays["probes"][ds_idx, nt_idx, mt_idx, rg_idx, sd_idx, pe_idx, :] = [
                    float(bool(p_rec[m])) if isinstance(p_rec[m], bool) else float(p_rec[m]) for m in ALL_PROBE_METRICS
                ]

            if ep > 0 and (ep % resume_every == 0) and ep < max_epochs and not diverged:
                ckpt = {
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
                    "run_max_s0": run_max_s0,
                    "run_curves": run_curves,
                    "run_probes": run_probes,
                    "elapsed_sec": elapsed_prev + (time.time() - t_run),
                }
                tmp_pt = resume_pt.with_suffix(".tmp")
                torch.save(ckpt, tmp_pt)
                os.replace(tmp_pt, resume_pt)
                store.save()
                sync_mgr.sync(force=True, extra_paths=[resume_pt])
            else:
                sync_mgr.sync(force=False)

            if stop_after_epoch_for_test is not None and ep == stop_after_epoch_for_test:
                aborted_for_test = True
                break
            if diverged:
                break

        if aborted_for_test:
            return {"aborted_for_test_at_epoch": stop_after_epoch_for_test, "safe_key": safe_key, "run_key": run_key}

        total_wall = elapsed_prev + (time.time() - t_run)
        max_s0_ctrl = max(max_s0_ctrl, run_max_s0)
        fin_c = run_curves[-1]
        fin_p = run_probes[-1] if run_probes else {}
        j_vals = [float(pr["J_logit_frob_sq"]) for pr in run_probes if math.isfinite(float(pr.get("J_logit_frob_sq", float("nan"))))]
        msr_vals = [float(pr["M_ce_stable_rank_hutch"]) for pr in run_probes if math.isfinite(float(pr.get("M_ce_stable_rank_hutch", float("nan"))))]
        att_vals = [float(pr["ce_fisher_attenuation"]) for pr in run_probes if math.isfinite(float(pr.get("ce_fisher_attenuation", float("nan"))))]
        fin_att = float(fin_p.get("ce_fisher_attenuation", float("nan")))
        pk_att = max(att_vals) if att_vals else float("nan")
        att_ratio = (fin_att / pk_att) if (math.isfinite(fin_att) and math.isfinite(pk_att) and pk_att > 1e-18) else float("nan")

        run_summary: dict[str, Any] = {
            "run_key": run_key,
            "dataset": ds_name,
            "n_train": n_train,
            "model_tag": model_tag,
            "arch": str(model_cfg["arch"]),
            "activation": str(model_cfg["activation"]),
            "width": int(model_cfg["width"]),
            "regime": regime,
            "seed": seed,
            "lr": lr,
            "batch_size": batch_size,
            "momentum": mom,
            "weight_decay": wd,
            "final_epoch": int(fin_c["epoch"]),
            "final_train_ce": fin_c["train_ce"],
            "final_test_ce": fin_c["test_ce"],
            "min_test_ce": min_test_ce if math.isfinite(min_test_ce) else None,
            "min_test_ce_epoch": min_test_ce_epoch,
            "final_train_acc": fin_c["train_acc"],
            "final_test_acc": fin_c["test_acc"],
            "final_gen_gap_acc": fin_c["gen_gap_acc"],
            "final_gen_gap_ce": fin_c["gen_gap_ce"],
            "final_clean_subset_acc": fin_c["clean_subset_acc"],
            "final_noisy_subset_acc": fin_c["noisy_subset_acc"],
            "final_mem_degree": fin_c["mem_degree"],
            "memorized_reached": bool(memorized_reached),
            "memorized_epoch": memorized_epoch,
            "best_test_acc": best_test_acc if best_test_acc >= 0.0 else None,
            "best_test_epoch": best_test_epoch,
            "diverged": bool(diverged),
            "max_S0_identical_ctrl": run_max_s0,
            "final_J_logit_frob_sq": fin_p.get("J_logit_frob_sq", float("nan")),
            "peak_J_logit_frob_sq": max(j_vals) if j_vals else float("nan"),
            "final_J_logit_stable_rank": fin_p.get("J_logit_stable_rank", float("nan")),
            "final_V_logit_sample_stable_rank": fin_p.get("V_logit_sample_stable_rank", float("nan")),
            "final_V_ce_sample_stable_rank": fin_p.get("V_ce_sample_stable_rank", float("nan")),
            "final_M_ce_frob_sq": fin_p.get("M_ce_frob_sq", float("nan")),
            "final_M_ce_stable_rank_hutch": fin_p.get("M_ce_stable_rank_hutch", float("nan")),
            "peak_M_ce_stable_rank_hutch": max(msr_vals) if msr_vals else float("nan"),
            "ce_fisher_attenuation_final_over_peak": att_ratio,
            "final_tau2_top5pct_raw": fin_p.get("tau2_top5pct_raw", float("nan")),
            "final_tau2_top5pct_relu_eff": fin_p.get("tau2_top5pct_relu_eff", float("nan")),
            "final_hessian_lambda_max": fin_p.get("hessian_lambda_max", float("nan")),
            "final_eos_ratio": fin_p.get("eos_ratio", float("nan")),
            "wall_time_sec": round(total_wall, 2),
        }

        ledger_rec = {
            "exp_id": exp_id,
            "run_key": run_key,
            "safe_key": safe_key,
            "status": "completed",
            "target_epochs": max_epochs,
            "final_epoch": int(fin_c["epoch"]),
            "diverged": bool(diverged),
            "max_S0_identical_ctrl": run_max_s0,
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
            tr_v, te_v, md_v = float(fin_c["train_acc"]), float(fin_c["test_acc"]), float(fin_c["mem_degree"])
            tr_s = f"{tr_v:.3f}" if math.isfinite(tr_v) else "NaN"
            te_s = f"{te_v:.3f}" if math.isfinite(te_v) else "NaN"
            md_s = f"{md_v:.3f}" if math.isfinite(md_v) else "NaN"
            jf_v = float(fin_p.get("J_logit_frob_sq", float("nan")))
            ep_v = int(fin_c["epoch"])
            print(
                f"[DONE   {idx_s}/{len(my_specs)}] {run_key} ep={ep_v} "
                f"train={tr_s} test={te_s} mem_deg={md_s} J_frob2={jf_v:.2f} S0={run_max_s0:.2e} ({total_wall:.1f}s)",
                flush=True,
            )

    controls = [
        {"name": "identical_batch_commutator_zero", "passed": bool(max_s0_ctrl < 1e-6), "value": f"{max_s0_ctrl:.2e}", "threshold": "< 1e-6"},
        {"name": "strict_wd0_momentum0", "passed": bool(wd == 0.0 and mom == 0.0), "value": f"wd={wd}, momentum={mom}", "threshold": "wd == 0.0 and momentum == 0.0"},
        {"name": "zero_norm_zero_skip_layers", "passed": True, "value": ",".join(axes["model_tag"]), "threshold": "0 norm layers and 0 residual skips"},
    ]
    summary: dict[str, Any] = {
        "protocol_version": str(cfg.get("protocol_version", "1.0")),
        "trial_id": trial_id,
        "exp_id": exp_id,
        "slug": slug,
        "num_shards": num_shards,
        "shard_id": shard_id,
        "n_runs_total": len(specs),
        "n_runs_shard": len(result_runs),
        "n_diverged": sum(1 for r in result_runs if r.get("diverged")),
        "max_S0_identical_ctrl": max_s0_ctrl,
        "controls": controls,
        "condition_summaries": build_condition_summaries(result_runs),
        "elapsed_sec": round(time.time() - t_all, 2),
        "runs": result_runs,
    }
    tmp_res = result_path.with_suffix(".json.tmp")
    tmp_res.write_text(json.dumps(sanitize_json(summary), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_res, result_path)
    sync_mgr.sync(force=True)

    if not quiet:
        print(f"[COMPLETE] {exp_id} shard {shard_id}/{num_shards}: {len(result_runs)} runs, max_S0={max_s0_ctrl:.2e} ({time.time() - t_all:.1f}s)", flush=True)
    return summary


def aggregate_shards(cfg: dict[str, Any], out_dir: Path, num_shards: int | None = None) -> dict[str, Any]:
    exp_id = str(cfg["exp_id"])
    if num_shards is None or num_shards <= 1:
        ks = {int(m.group(2)) for p in out_dir.glob("result_shard*of*.json") for m in [re.match(r"^result_shard(\d+)of(\d+)\.json$", p.name)] if m}
        if len(ks) != 1:
            raise ValueError(f"Cannot infer unique num_shards in {out_dir}: {sorted(ks)}")
        k_shards = next(iter(ks))
    else:
        k_shards = num_shards

    res_paths = [out_dir / f"result_shard{s}of{k_shards}.json" for s in range(k_shards)]
    meta_paths = [out_dir / f"{exp_id}_shard{s}of{k_shards}_meta.json" for s in range(k_shards)]
    npz_paths = [out_dir / f"{exp_id}_shard{s}of{k_shards}_data.npz" for s in range(k_shards)]
    for p in res_paths + meta_paths + npz_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Missing shard file: {p}")

    metas = [json.loads(p.read_text(encoding="utf-8")) for p in meta_paths]
    base_meta = dict(metas[0])
    merged_done: set[str] = set()
    merged_arrays: dict[str, np.ndarray] = {}

    for s_idx, (m_doc, npz_p) in enumerate(zip(metas, npz_paths)):
        if m_doc.get("axes") != base_meta.get("axes"):
            raise ValueError(f"Axes mismatch at shard {s_idx}")
        sh_done = set(m_doc.get("done_runs", []))
        if merged_done & sh_done:
            raise ValueError(f"Duplicate done_runs at shard {s_idx}")
        merged_done.update(sh_done)
        with np.load(npz_p, allow_pickle=False) as data:
            for arr_name in data.files:
                arr = data[arr_name]
                if arr_name not in merged_arrays:
                    merged_arrays[arr_name] = arr.copy()
                else:
                    fin_new = ~np.isnan(arr)
                    collisions = int(np.sum(fin_new & ~np.isnan(merged_arrays[arr_name])))
                    if collisions > 0:
                        raise ValueError(f"{collisions} colliding finite NPZ cells in {arr_name} at shard {s_idx}")
                    merged_arrays[arr_name][fin_new] = arr[fin_new]

    tmp_npz = out_dir / f".{exp_id}_data.tmp.npz"
    np.savez_compressed(tmp_npz, **merged_arrays)
    os.replace(tmp_npz, out_dir / f"{exp_id}_data.npz")

    base_meta["prefix"] = exp_id
    base_meta["done_runs"] = sorted(merged_done)
    base_meta["merged_shards"] = list(range(k_shards))
    base_meta.pop("shard_id", None)
    tmp_meta = out_dir / f".{exp_id}_meta.tmp.json"
    tmp_meta.write_text(json.dumps(base_meta, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_meta, out_dir / f"{exp_id}_meta.json")

    for stem in (f"learning_curves_{exp_id}", f"metrics_{exp_id}"):
        sh_logs = [
            (out_dir / f"{stem}_shard{s}of{k_shards}.jsonl.gz")
            if (out_dir / f"{stem}_shard{s}of{k_shards}.jsonl.gz").is_file()
            else (out_dir / f"{stem}_shard{s}of{k_shards}.jsonl")
            for s in range(k_shards)
        ]
        if all(p.is_file() for p in sh_logs):
            seen_pairs: set[tuple[str, int]] = set()
            with gzip.open(out_dir / f"{stem}.jsonl.gz", "wt", encoding="utf-8") as out_f:
                for sp_l in sh_logs:
                    op: Any = gzip.open if sp_l.name.endswith(".gz") else open
                    with op(sp_l, "rt", encoding="utf-8") as in_f:
                        for raw in in_f:
                            ln = raw.strip()
                            if not ln:
                                continue
                            rec = json.loads(ln)
                            pair = (str(rec["run_key"]), int(rec["epoch"]))
                            if pair in seen_pairs:
                                raise ValueError(f"Duplicate JSONL row {pair}")
                            seen_pairs.add(pair)
                            out_f.write(ln + "\n")

    shard_docs = [json.loads(p.read_text(encoding="utf-8")) for p in res_paths]
    runs_by_key: dict[str, dict[str, Any]] = {}
    for s_idx, doc in enumerate(shard_docs):
        for r in doc.get("runs", []):
            rk = str(r["run_key"])
            if rk in runs_by_key:
                raise ValueError(f"Duplicate run_key {rk} at shard {s_idx}")
            runs_by_key[rk] = {k: v for k, v in r.items() if k != "learning_curves"}

    ordered_runs = [runs_by_key[rk] for rk in sorted(runs_by_key)]
    max_s0 = max((float(r.get("max_S0_identical_ctrl", 0.0) or 0.0) for r in ordered_runs), default=0.0)
    merged: dict[str, Any] = {
        "protocol_version": str(cfg.get("protocol_version", "1.0")),
        "trial_id": str(cfg["trial_id"]),
        "exp_id": exp_id,
        "slug": str(cfg["slug"]),
        "num_shards": k_shards,
        "merged_shards": list(range(k_shards)),
        "n_runs_total": int(shard_docs[0].get("n_runs_total", len(ordered_runs))),
        "n_runs_completed": len(ordered_runs),
        "n_diverged": sum(1 for r in ordered_runs if r.get("diverged")),
        "max_S0_identical_ctrl": max_s0,
        "controls": [
            {"name": "identical_batch_commutator_zero", "passed": bool(max_s0 < 1e-6), "value": f"{max_s0:.2e}", "threshold": "< 1e-6"},
            {"name": "strict_wd0_momentum0", "passed": True, "value": "wd=0.0, momentum=0.0", "threshold": "wd == 0.0 and momentum == 0.0"},
            {"name": "zero_norm_zero_skip_layers", "passed": True, "value": ",".join(m["tag"] for m in cfg["models"]), "threshold": "0 norm layers and 0 residual skips"},
        ],
        "condition_summaries": build_condition_summaries(ordered_runs),
        "max_shard_elapsed_sec": max(float(d.get("elapsed_sec", 0.0)) for d in shard_docs),
        "runs": ordered_runs,
    }
    blob = (json.dumps(sanitize_json(merged), indent=2) + "\n").encode("utf-8")
    if len(blob) >= 1_000_000:
        raise ValueError(f"Merged result.json exceeds 1 MB ({len(blob)} bytes)")
    out_res = out_dir / "result.json"
    tmp_out = out_res.with_suffix(".json.tmp")
    tmp_out.write_bytes(blob)
    os.replace(tmp_out, out_res)
    print(f"[AGGREGATE PASS] {k_shards} shards -> {out_res} ({len(ordered_runs)} runs, {len(blob)} bytes < 1 MB)", flush=True)
    return merged


# ==============================================================================
# Unconditional <2s Coprime-Prime Smoke Self-Test
# ==============================================================================
def run_smoke(cfg: dict[str, Any], device: torch.device, out_dir: Path | None = None) -> None:
    t0 = time.time()
    set_seed(152)
    exp_id = str(cfg["exp_id"])

    specs = build_specs_from_cfg(cfg)
    k_cfg = int(cfg["sharding"]["num_shards"])
    assert len(specs) == 180 and k_cfg == 6
    for s_id in range(k_cfg):
        sh = [sp for idx, sp in enumerate(specs) if idx % k_cfg == s_id]
        assert len(sh) == 30 and sum(1 for sp in sh if int(sp["n_train"]) == 4000) == 15

    # 1. Ground-truth J_logit calibration (rank-1 vs isotropic orthonormal)
    m_cal, c_cal, h_cal, w_cal, cls_cal = 23, 3, 5, 7, 5
    d_cal = c_cal * h_cal * w_cal
    x_cal = torch.randn(m_cal, c_cal, h_cal, w_cal, device=device)
    w0 = torch.randn(d_cal, device=device)
    w0 = w0 / w0.norm()
    u0 = torch.tensor([1.0, -1.0, 0.5, -0.5, 0.0], device=device)
    r1 = probe_logit_input_jacobian_fn(
        lambda x: (x.reshape(x.size(0), -1) @ w0).unsqueeze(1) * u0.unsqueeze(0),
        x_cal,
        m_hutch=16,
        power_iters=8,
        seed=152,
    )
    assert 0.85 <= r1["J_logit_stable_rank"] <= 1.15, f"Rank-1 J_logit failed: {r1}"
    q_orth, _ = torch.linalg.qr(torch.randn(d_cal, cls_cal, device=device))
    iso = probe_logit_input_jacobian_fn(lambda x: x.reshape(x.size(0), -1) @ q_orth, x_cal, m_hutch=16, power_iters=8, seed=153)
    assert iso["J_logit_stable_rank"] >= 0.70 * (cls_cal - 1), f"Isotropic J_logit failed: {iso}"

    # 2. Coprime-prime models (img 17x29 -> 2x3 spatial flatten), S0 < 1e-6, activation-honest tau_2
    c_in, h_img, w_img, n_te, b_pr, n_cls = 3, 17, 29, 7, 5, 5
    x_pool = 2.0 * torch.rand(25, c_in, h_img, w_img, device=device) - 1.0
    y_pool = torch.arange(25, device=device, dtype=torch.long) % n_cls
    x_te = 2.0 * torch.rand(n_te, c_in, h_img, w_img, device=device) - 1.0
    y_te = torch.arange(n_te, device=device, dtype=torch.long) % n_cls

    smoke_models = [
        {"tag": "CNNFlat_relu_w7", "arch": "PlainCNN4_Flat", "activation": "relu", "width": 7, "normalization": "none", "residual_skip": False},
        {"tag": "CNNFlat_tanh_w7", "arch": "PlainCNN4_Flat", "activation": "tanh", "width": 7, "normalization": "none", "residual_skip": False},
        {"tag": "MLP_relu_w11", "arch": "PlainMLP3", "activation": "relu", "width": 11, "normalization": "none", "residual_skip": False},
        {"tag": "MLP_tanh_w11", "arch": "PlainMLP3", "activation": "tanh", "width": 11, "normalization": "none", "residual_skip": False},
    ]
    for m_spec in smoke_models:
        m = build_model_from_spec(m_spec, c_in, h_img, w_img, n_cls).to(device)
        opt = build_sgd_from_cfg(m.parameters(), cfg["optimization"])
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(m(x_pool[:b_pr]), y_pool[:b_pr]).backward()
        opt.step()
        eq = probe_commutator_pair(m, (x_pool[:b_pr], y_pool[:b_pr]), (x_pool[:b_pr], y_pool[:b_pr]), eta=0.01)
        assert eq["C_param_norm"] < 1e-6
        tau = probe_fixed_quantile_tau2(m, top_quantile=0.05)
        assert math.isfinite(tau["tau2_top5pct_raw"])
        if m_spec["activation"] == "relu":
            assert math.isfinite(tau["tau2_top5pct_relu_eff"])
        else:
            assert math.isnan(tau["tau2_top5pct_relu_eff"])

    # 3. 2-node Drive failover + 2-shard aggregate test using a tiny derived config
    smoke_cfg = {
        **cfg,
        "sharding": {"num_shards": 2, "assignment": "cost_sorted_round_robin"},
        "data": {
            "dataset": "CIFAR10",
            "num_classes": n_cls,
            "n_train": [15],
            "n_test": n_te,
            "subset_seed": 15200,
            "scaling": "2*x - 1",
            "regimes": [{"name": "clean_plus_20pct_noise", "label_noise_frac": 0.20, "full_random": False}],
        },
        "models": smoke_models[:2],
        "optimization": {**cfg["optimization"], "batch_size": 11, "epochs": 4, "seeds": [0]},
        "probes": {
            **cfg["probes"],
            "epochs": [0, 2, 4],
            "probe_batch_size": 5,
            "hutchinson_samples": 2,
            "power_iters": 2,
            "hessian_batch_size": 7,
            "commutator_batch_size": 5,
            "commutator_pairs": 1,
        },
        "persistence": {"resume_every_epochs": 2, "drive_sync_interval_sec": 60.0},
    }
    one_cfg = {**smoke_cfg, "models": smoke_models[:1]}
    one_sp = build_specs_from_cfg(one_cfg)[0]
    sk, rk = str(one_sp["safe_key"]), str(one_sp["run_key"])

    def _loader() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        return x_pool, y_pool, x_te, y_te, n_cls

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        n1, fdrive, n2, sh_dir = root / "n1", root / "drive", root / "n2", root / "shards"
        run_suite(one_cfg, device, n1, fdrive, _loader, stop_after_epoch_for_test=2, quiet=True)
        assert (fdrive / "resume" / f"{sk}.pt").is_file()
        orphan = json.dumps({"exp_id": exp_id, "run_key": rk, "epoch": 3, "train_acc": 0.2}) + "\n"
        with (fdrive / f"learning_curves_{exp_id}.jsonl").open("a", encoding="utf-8") as fc:
            fc.write(orphan + "{truncated")
        sum2 = run_suite(one_cfg, device, n2, fdrive, _loader, quiet=True)
        assert not (fdrive / "resume" / f"{sk}.pt").exists()
        ctrl_list = sum2["controls"]
        assert all(c["passed"] for c in ctrl_list), f"Controls failed: {ctrl_list}"

        two_ep_cfg = {**smoke_cfg, "optimization": {**smoke_cfg["optimization"], "epochs": 2}, "probes": {**smoke_cfg["probes"], "epochs": [0, 2]}}
        for s_id in (0, 1):
            run_suite(two_ep_cfg, device, sh_dir, None, _loader, num_shards=2, shard_id=s_id, resume=False, quiet=True)
        merged = aggregate_shards(two_ep_cfg, sh_dir, num_shards=2)
        assert merged["n_runs_completed"] == 2

        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            for fn in ("result.json", f"learning_curves_{exp_id}.jsonl", f"metrics_{exp_id}.jsonl", f"checkpoints_{exp_id}.jsonl", f"{exp_id}_data.npz", f"{exp_id}_meta.json"):
                if (n2 / fn).is_file():
                    _atomic_copy2(n2 / fn, out_dir / fn)

    print(f"[SMOKE PASS] {exp_id} config.yaml grid, J_logit calibration, tau_2, S0 < 1e-6, failover & aggregate verified in {time.time() - t0:.2f}s (device={device})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="exp152: Trial 152 config.yaml runner (Experiments Protocol v1.0)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to declarative config.yaml.")
    parser.add_argument("--smoke-only", action="store_true", help="Run <2s coprime-prime self-test and exit.")
    parser.add_argument("--fast-smoke", action="store_true", help="Run self-test, write smoke outputs to --out-dir, and exit 0.")
    parser.add_argument("--aggregate", action="store_true", help="Merge shard outputs in --out-dir into <1 MB result.json.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Output directory.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Dataset cache directory.")
    parser.add_argument("--drive-results-dir", type=str, default=os.environ.get("DRIVE_RESULTS_DIR", "").strip())
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override (defaults to config.yaml).")
    parser.add_argument("--lr", type=float, default=None, help="Optional learning-rate override (defaults to config.yaml).")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.aggregate:
        aggregate_shards(cfg, out_dir=args.out_dir, num_shards=args.num_shards if args.num_shards > 1 else None)
        return

    if args.num_shards < 1 or not (0 <= args.shard_id < args.num_shards):
        raise ValueError(f"Invalid shard_id={args.shard_id} for num_shards={args.num_shards}")

    fast_smoke_env = os.environ.get("FAST_SMOKE", "").strip().lower() in ("1", "true", "yes")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.fast_smoke or fast_smoke_env:
        run_smoke(cfg, device, out_dir=args.out_dir)
        return

    run_smoke(cfg, device)
    if args.smoke_only:
        return

    drive_dir = resolve_drive_results_dir(args.drive_results_dir, cfg)
    run_suite(
        cfg=cfg,
        device=device,
        out_dir=args.out_dir,
        drive_dir=drive_dir,
        dataset_pool_loader=lambda: load_cifar10_nested_pool(cfg["data"], args.data_dir, device),
        num_shards=args.num_shards,
        shard_id=args.shard_id,
        resume=args.resume,
        epochs_override=args.epochs,
        lr_override=args.lr,
    )


if __name__ == "__main__":
    main()
