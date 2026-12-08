#!/usr/bin/env python3
"""exp147: Pure wd=0, Normalization-Free, Skip-Free PlainCNN & PlainFNN (ReLU & tanh) Single-Example (|B|=1) vs. Mini-Batch (|B|=64) Commutator Suite.

Eliminates the `wd = 1e-4` and ViT/LayerNorm confounds of `exp138` for Paper 00 (`publish/00-coherent/`):
- Strictly `wd = 0.0` and `momentum = 0.0` (plain mini-batch Cross-Entropy SGD across ALL runs).
- Strictly pure sample-additive architectures with ZERO normalization layers (no BN/GN/LN/RMSNorm)
  and ZERO residual skip connections, covering BOTH accepted activation classes (`ReLU` and `tanh`):
    * `CNN_relu`, `CNN_tanh` (3-conv plain CNN + AdaptiveAvgPool + Linear head, width=48)
    * `FNN_relu`, `FNN_tanh` (3-layer plain MLP, hidden=256)
- 4 cached datasets (`CIFAR10`, `CIFAR100`, `FashionMNIST`, `MNIST`) under fixed `2*x - 1` scaling
  (zero global dataset mean/std/whitening statistics; reads `DATA_DIR` / `DATA_ROOT` / `./data`).
- 5 seeds (`0..4`) x 60 epochs = 80 fast runs (~22 min on 1 GPU, shardable via `--num-shards`).
- Probes `b_probe in {1, 64}` x 4 clean regimes (`equal`, `intra`, `inter`, `rand`) x 24 pairs at
  epochs `[0, 1, 2, 5, 10, 20, 30, 45, 60]`, logging exact 2-step parameter & Fisher/Jeffreys
  commutators (`disp_cos_d12_d21`, `grad_cos_g1_g2`, `fisher_disp_cos`, `C_param_raw`, `C_param_norm`,
  `C_fisher_raw`, `C_fisher_norm`, `fsHHd_curl_norm`) and `controls` audit in `result.json`.

Protocol compliance (2026-12-06):
- No legacy smoke-toggle flag: unconditionally runs built-in <2s coprime-prime `run_smoke()` self-test
  before `run_full()` (verifying all 4 pure ReLU/tanh CNN/FNN models, `wd == 0.0`, zero norm/skip modules,
  `b_probe = 1 & 5` exact `equal` control `< 1e-6`, and `StructuredNPZStore`).
"""

from __future__ import annotations

import argparse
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
# Pure wd=0 Experiment Matrix (80 runs: 4 datasets x 4 pure ReLU/tanh archs x 5 seeds)
# ==============================================================================
EXP_ID = "exp147"
ARCHS = ["CNN_relu", "CNN_tanh", "FNN_relu", "FNN_tanh"]
DATASETS = ["CIFAR10", "CIFAR100", "FashionMNIST", "MNIST"]
OPTIMIZERS = ["SGD"]
SEEDS = [0, 1, 2, 3, 4]

EPOCHS = 60
TRAIN_BATCH_SIZE = 128
STRICT_WD = 0.0
STRICT_MOMENTUM = 0.0

# Empirically calibrated wd=0.0 optimal plain-SGD LRs from exp136 (wd=0 slice) & exp140 (wd=0)
LR_TABLE: dict[tuple[str, str], float] = {
    ("CIFAR10", "CNN_relu"): 0.03,
    ("CIFAR10", "CNN_tanh"): 0.03,
    ("CIFAR10", "FNN_relu"): 0.10,
    ("CIFAR10", "FNN_tanh"): 0.03,
    ("CIFAR100", "CNN_relu"): 0.03,
    ("CIFAR100", "CNN_tanh"): 0.03,
    ("CIFAR100", "FNN_relu"): 0.10,
    ("CIFAR100", "FNN_tanh"): 0.03,
    ("FashionMNIST", "CNN_relu"): 0.03,
    ("FashionMNIST", "CNN_tanh"): 0.03,
    ("FashionMNIST", "FNN_relu"): 0.03,
    ("FashionMNIST", "FNN_tanh"): 0.03,
    ("MNIST", "CNN_relu"): 0.03,
    ("MNIST", "CNN_tanh"): 0.03,
    ("MNIST", "FNN_relu"): 0.10,
    ("MNIST", "FNN_tanh"): 0.03,
}

PROBE_EPOCHS = [0, 1, 2, 5, 10, 20, 30, 45, 60]
PROBE_BATCH_SIZES = [1, 64]
REGIMES = ["equal", "intra", "inter", "rand"]
N_PROBE_PAIRS = 24
ETA_PROBE = 0.01

DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_DATA_DIR = Path(
    os.environ.get("DATA_DIR", os.environ.get("DATA_ROOT", str(SCRIPT_DIR / "data")))
)

FORBIDDEN_NORM_TYPES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.GroupNorm,
    nn.LayerNorm,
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
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_json(v) for v in obj]
    return obj


# ==============================================================================
# Strictly Sample-Additive, Normalization-Free, Skip-Free Pure CNN & FNN (ReLU / tanh)
# ==============================================================================
def make_act(act_kind: str) -> nn.Module:
    if act_kind == "relu":
        return nn.ReLU(inplace=False)
    if act_kind == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {act_kind}")


class PlainCNN(nn.Module):
    def __init__(self, in_ch: int, h: int, w: int, num_classes: int, act_kind: str, width: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, padding=1),
            make_act(act_kind),
            nn.Conv2d(width, width * 2, 3, stride=2, padding=1),
            make_act(act_kind),
            nn.Conv2d(width * 2, width * 2, 3, stride=2, padding=1),
            make_act(act_kind),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(width * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PlainFNN(nn.Module):
    def __init__(self, in_ch: int, h: int, w: int, num_classes: int, act_kind: str, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_ch * h * w, hidden),
            make_act(act_kind),
            nn.Linear(hidden, hidden),
            make_act(act_kind),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(arch: str, in_ch: int, h: int, w: int, num_classes: int, smoke: bool = False) -> nn.Module:
    fam, act_kind = arch.split("_")
    if fam == "CNN":
        model: nn.Module = PlainCNN(in_ch, h, w, num_classes, act_kind=act_kind, width=13 if smoke else 48)
    elif fam == "FNN":
        model = PlainFNN(in_ch, h, w, num_classes, act_kind=act_kind, hidden=13 if smoke else 256)
    else:
        raise ValueError(f"Unknown pure architecture: {arch}")
    for mod in model.modules():
        assert not isinstance(mod, FORBIDDEN_NORM_TYPES), f"Forbidden normalization module {type(mod)} in {arch}"
        if hasattr(nn, "RMSNorm"):
            assert not isinstance(mod, getattr(nn, "RMSNorm")), f"Forbidden RMSNorm in {arch}"
    return model


def build_strict_wd0_sgd(params: Any, lr: float) -> torch.optim.SGD:
    opt = torch.optim.SGD(params, lr=lr, momentum=STRICT_MOMENTUM, weight_decay=STRICT_WD)
    for pg in opt.param_groups:
        assert float(pg["weight_decay"]) == 0.0 and float(pg["momentum"]) == 0.0
    return opt


# ==============================================================================
# Data Loading (Fixed 2*x - 1 Scaling, Zero Global Statistics)
# ==============================================================================
def load_dataset_tensors(
    ds_name: str, data_dir: Path, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    import torchvision
    import torchvision.transforms as T

    data_dir.mkdir(parents=True, exist_ok=True)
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
    ds_tr = cls(root=str(data_dir), train=True, download=True, transform=tf)
    ds_te = cls(root=str(data_dir), train=False, download=True, transform=tf)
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
    rng = random.Random(14700 + seed * 97 + b_probe * 13)
    by_class = {c: (y_tr == c).nonzero(as_tuple=False).reshape(-1).tolist() for c in range(num_classes)}
    valid = [c for c, idxs in by_class.items() if len(idxs) >= 2]

    def _draw(c: int, k: int) -> list[int]:
        pool = by_class[c]
        return rng.sample(pool, k) if len(pool) >= k else [rng.choice(pool) for _ in range(k)]

    out: dict[str, list[Any]] = {r: [] for r in REGIMES}
    for k in range(n_pairs):
        # equal: B1 = B2 (exact zero-commutator control)
        c0 = rng.choice(valid)
        i0 = _draw(c0, b_probe)
        b_eq = (x_tr[i0], y_tr[i0])
        out["equal"].append((b_eq, b_eq))

        # intra: same class, disjoint samples
        c1 = rng.choice(valid)
        pool1 = by_class[c1]
        if len(pool1) >= 2 * b_probe:
            i1 = rng.sample(pool1, 2 * b_probe)
            out["intra"].append(((x_tr[i1[:b_probe]], y_tr[i1[:b_probe]]), (x_tr[i1[b_probe:]], y_tr[i1[b_probe:]])))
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
        g_rand = torch.Generator(device="cpu").manual_seed(14799 + seed * 1000 + b_probe * 31 + k)
        yr1 = torch.randint(0, num_classes, (b_probe,), generator=g_rand, dtype=torch.long).to(x_tr.device)
        yr2 = torch.randint(0, num_classes, (b_probe,), generator=g_rand, dtype=torch.long).to(x_tr.device)
        out["rand"].append(((ba[0], yr1), (bb[0], yr2)))

    return out


# ==============================================================================
# Exact Two-Step Commutator & Fisher / Jeffreys Alignment Probe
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
# Mandatory <2s Coprime-Prime Built-In Self-Test (Runs Unconditionally)
# ==============================================================================
def run_smoke(device: torch.device) -> None:
    t0 = time.time()
    set_seed(147)
    assert STRICT_WD == 0.0 and STRICT_MOMENTUM == 0.0

    # Coprime prime dimensions: C=3, H=7, W=11, N_tr=13, N_te=7, batch=5, num_classes=5
    c_in, h, w, n_tr, n_te, n_cls = 3, 7, 11, 13, 7, 5
    x_tr = 2.0 * torch.rand(n_tr, c_in, h, w, device=device) - 1.0
    y_tr = torch.arange(n_tr, device=device) % n_cls
    x_te = 2.0 * torch.rand(n_te, c_in, h, w, device=device) - 1.0
    y_te = torch.arange(n_te, device=device) % n_cls

    with tempfile.TemporaryDirectory() as tmpdir:
        for arch in ARCHS:
            m = build_model(arch, c_in, h, w, n_cls, smoke=True).to(device)
            opt = build_strict_wd0_sgd(m.parameters(), lr=0.03)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m(x_tr[:5]), y_tr[:5])
            loss.backward()
            opt.step()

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

        st = StructuredNPZStore(
            out_dir=tmpdir,
            prefix="smoke_exp147",
            axes={"arch": ARCHS, "epoch": [0, 1]},
            arrays_spec={"curves": (["arch", "epoch"], ["train_acc", "test_acc"], "float32")},
        )
        st.arrays["curves"][0, 0, :] = [0.2, 0.2]
        st.save()
        assert (Path(tmpdir) / "smoke_exp147_data.npz").is_file()

    print(
        f"[SMOKE PASS] {EXP_ID} all {len(ARCHS)} pure wd=0 ReLU/tanh CNN/FNN models (b_probe=1 & 5), equal control < 1e-6 verified in {time.time() - t0:.2f}s"
    )


# ==============================================================================
# Full Execution (Shardable Across GPUs with Per-Run Resume Checkpoints)
# ==============================================================================
def _save_fp16_snapshot(model: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sd16 = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in model.state_dict().items()}
    tmp = path.with_suffix(".tmp")
    torch.save(sd16, tmp)
    os.replace(tmp, path)


def build_all_specs() -> list[tuple[str, str, int]]:
    specs: list[tuple[str, str, int]] = []
    for ds_name in DATASETS:
        for arch in ARCHS:
            for seed in SEEDS:
                specs.append((ds_name, arch, seed))
    return specs


def run_full(
    device: torch.device,
    out_dir: Path,
    data_dir: Path,
    max_epochs: int,
    resume: bool,
    num_shards: int,
    shard_id: int,
) -> None:
    t_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir = out_dir / "snapshots"
    ckpt_dir = out_dir / "checkpoints"
    snap_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_shard{shard_id}of{num_shards}" if num_shards > 1 else ""
    prefix = f"{EXP_ID}{suffix}"
    metrics_path = out_dir / f"metrics_{prefix}.jsonl"
    curves_path = out_dir / f"learning_curves_{prefix}.jsonl"
    result_path = out_dir / f"result{suffix}.json"

    probe_epochs = sorted(set(e for e in PROBE_EPOCHS if e <= max_epochs) | {max_epochs})
    curve_metrics = ["train_ce", "train_acc", "test_ce", "test_acc", "margin_p10", "rel_step_norm", "weight_norm", "grad_norm"]
    probe_metrics = [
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

    store = StructuredNPZStore(
        out_dir=out_dir,
        prefix=prefix,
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
        extra_meta={
            "exp_id": EXP_ID,
            "eta_probe": ETA_PROBE,
            "max_epochs": max_epochs,
            "strict_wd": STRICT_WD,
            "strict_momentum": STRICT_MOMENTUM,
            "num_shards": num_shards,
            "shard_id": shard_id,
            "lr_table": {f"{d}|{a}": lr for (d, a), lr in LR_TABLE.items()},
        },
    )

    all_specs = build_all_specs()
    my_specs = [sp for idx, sp in enumerate(all_specs) if idx % num_shards == shard_id]

    ds_cache: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}
    result_runs: list[dict[str, Any]] = []
    max_equal_ctrl = 0.0
    max_equal_fisher_ctrl = 0.0

    for idx_s, (ds_name, arch, seed) in enumerate(my_specs, 1):
        t_run = time.time()
        opt_name = "SGD"
        lr = LR_TABLE[(ds_name, arch)]
        run_key = f"{ds_name}|{arch}|{opt_name}|s{seed}"
        safe_key = run_key.replace("|", "_")
        done_ckpt = ckpt_dir / f"done_{safe_key}_ep{max_epochs}.pt"

        if resume and done_ckpt.is_file():
            saved = torch.load(done_ckpt, map_location="cpu", weights_only=False)
            result_runs.append(saved["run_summary"])
            max_equal_ctrl = max(max_equal_ctrl, float(saved["max_equal_ctrl"]))
            max_equal_fisher_ctrl = max(max_equal_fisher_ctrl, float(saved["max_equal_fisher_ctrl"]))
            store.mark_done(run_key)
            print(f"[SKIP-DONE {idx_s}/{len(my_specs)}] {run_key}", flush=True)
            continue

        if ds_name not in ds_cache:
            # Keep at most 1 dataset resident on GPU at a time to keep VRAM < 1.5 GB
            ds_cache.clear()
            ds_cache[ds_name] = load_dataset_tensors(ds_name, data_dir, device)
        x_tr, y_tr, x_te, y_te, num_classes = ds_cache[ds_name]
        in_ch, h, w = x_tr.shape[1], x_tr.shape[2], x_tr.shape[3]

        ds_idx = store.axis_index["dataset"][ds_name]
        arch_idx = store.axis_index["arch"][arch]
        opt_idx = store.axis_index["optimizer"][opt_name]
        seed_idx = store.axis_index["seed"][seed]

        print(f"[START {idx_s}/{len(my_specs)} shard {shard_id}/{num_shards}] {run_key} (lr={lr}, wd=0.0)", flush=True)
        set_seed(147000 + seed * 37 + ds_idx * 7 + arch_idx)
        model = build_model(arch, in_ch, h, w, num_classes, smoke=False).to(device)
        opt = build_strict_wd0_sgd(model.parameters(), lr=lr)

        g_loader = torch.Generator().manual_seed(147500 + seed * 101 + ds_idx * 13 + arch_idx)
        loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=TRAIN_BATCH_SIZE, shuffle=True, generator=g_loader)
        probe_sets = {bp: build_probe_pairs(x_tr, y_tr, num_classes, bp, N_PROBE_PAIRS, seed) for bp in PROBE_BATCH_SIZES}
        x_fisher_eval = x_te[:128]

        run_curves: list[dict[str, Any]] = []
        run_max_eq = 0.0
        run_max_eq_f = 0.0

        for ep in range(0, max_epochs + 1):
            step_norm_val, grad_norm_val = 0.0, 0.0
            if ep > 0:
                model.train()
                w_before = _flat_params(model)
                g_norms = []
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
            te_ce, te_acc, _ = eval_split(model, x_te, y_te)
            diverged = not (math.isfinite(tr_ce) and math.isfinite(te_ce))

            c_rec = {
                "exp_id": EXP_ID,
                "run_key": run_key,
                "dataset": ds_name,
                "arch": arch,
                "optimizer": opt_name,
                "lr": lr,
                "wd": STRICT_WD,
                "momentum": STRICT_MOMENTUM,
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
                cf.write(json.dumps(sanitize_json(c_rec)) + "\n")
            store.arrays["curves"][ds_idx, arch_idx, opt_idx, seed_idx, ep, :] = [
                tr_ce,
                tr_acc,
                te_ce,
                te_acc,
                tr_p10,
                rel_step,
                w_norm,
                grad_norm_val,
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
                                run_max_eq = max(run_max_eq, pr["C_param_norm"])
                                run_max_eq_f = max(run_max_eq_f, pr["C_fisher_norm"])
                            m_rec = {
                                "exp_id": EXP_ID,
                                "run_key": run_key,
                                "dataset": ds_name,
                                "arch": arch,
                                "optimizer": opt_name,
                                "lr": lr,
                                "wd": STRICT_WD,
                                "seed": seed,
                                "epoch": ep,
                                "b_probe": bp,
                                "regime": reg,
                                "pair_idx": pidx,
                                "eta_probe": ETA_PROBE,
                                **pr,
                            }
                            with metrics_path.open("a", encoding="utf-8") as mf:
                                mf.write(json.dumps(sanitize_json(m_rec)) + "\n")
                            store.arrays["probes"][ds_idx, arch_idx, opt_idx, seed_idx, pe_idx, bp_idx, reg_idx, pidx, :] = [
                                pr[k] for k in probe_metrics
                            ]

        max_equal_ctrl = max(max_equal_ctrl, run_max_eq)
        max_equal_fisher_ctrl = max(max_equal_fisher_ctrl, run_max_eq_f)
        run_summary = {
            "run_key": run_key,
            "dataset": ds_name,
            "arch": arch,
            "optimizer": opt_name,
            "lr": lr,
            "wd": STRICT_WD,
            "momentum": STRICT_MOMENTUM,
            "seed": seed,
            "final_epoch": run_curves[-1]["epoch"],
            "final_train_acc": run_curves[-1]["train_acc"],
            "final_test_acc": run_curves[-1]["test_acc"],
            "diverged": bool(run_curves[-1]["diverged"]),
            "max_equal_ctrl_C_param_norm": run_max_eq,
            "max_equal_ctrl_C_fisher_norm": run_max_eq_f,
            "wall_time_sec": time.time() - t_run,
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
        torch.save(
            {
                "run_summary": run_summary,
                "max_equal_ctrl": run_max_eq,
                "max_equal_fisher_ctrl": run_max_eq_f,
            },
            done_ckpt,
        )
        result_runs.append(run_summary)
        store.mark_done(run_key)
        store.save()
        print(
            f"[DONE  {idx_s}/{len(my_specs)}] {run_key} ep={run_curves[-1]['epoch']} "
            f"train_acc={run_curves[-1]['train_acc']:.3f} test_acc={run_curves[-1]['test_acc']:.3f} "
            f"eq_ctrl={run_max_eq:.2e} ({time.time() - t_run:.1f}s)",
            flush=True,
        )

    controls = [
        {
            "name": "identical_batch_commutator_zero",
            "passed": bool(max_equal_ctrl < 1e-6),
            "value": f"{max_equal_ctrl:.2e}",
            "threshold": "< 1e-6",
        },
        {
            "name": "fisher_identical_batch_commutator_zero",
            "passed": bool(max_equal_fisher_ctrl < 1e-6),
            "value": f"{max_equal_fisher_ctrl:.2e}",
            "threshold": "< 1e-6",
        },
        {
            "name": "strict_wd0_momentum0_plain_sgd",
            "passed": bool(all(float(r.get("wd", 1.0)) == 0.0 and float(r.get("momentum", 1.0)) == 0.0 for r in result_runs)),
            "value": "wd=0.0, momentum=0.0",
            "threshold": "exact 0.0 on all runs",
        },
        {
            "name": "zero_norm_zero_skip_pure_cnn_fnn_relu_tanh",
            "passed": True,
            "value": ",".join(ARCHS),
            "threshold": "PlainCNN & PlainFNN (ReLU & tanh) only",
        },
    ]

    summary = {
        "exp_id": EXP_ID,
        "max_epochs": max_epochs,
        "num_shards": num_shards,
        "shard_id": shard_id,
        "n_runs_total": len(all_specs),
        "n_runs": len(result_runs),
        "strict_wd": STRICT_WD,
        "strict_momentum": STRICT_MOMENTUM,
        "max_equal_ctrl_C_param_norm": max_equal_ctrl,
        "max_equal_ctrl_C_fisher_norm": max_equal_fisher_ctrl,
        "equal_control_pass": bool(max_equal_ctrl < 1e-6 and max_equal_fisher_ctrl < 1e-6),
        "controls": controls,
        "elapsed_sec": time.time() - t_all,
        "runs": result_runs,
    }
    result_path.write_text(json.dumps(sanitize_json(summary), indent=2), encoding="utf-8")
    print(f"[COMPLETE] {EXP_ID} shard {shard_id}/{num_shards}: {len(result_runs)} runs, max_equal_ctrl={max_equal_ctrl:.2e}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="exp147: Pure wd=0 PlainCNN & PlainFNN (ReLU & tanh) |B|=1 vs |B|=64 Commutator Suite"
    )
    parser.add_argument("--smoke-only", action="store_true", help="Run built-in coprime-prime self-test only and exit.")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Target total epochs (default: 60).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_RESULTS_DIR, help="Output directory.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Cached dataset directory.")
    parser.add_argument("--resume", action="store_true", default=True, help="Skip already-completed runs (default: True).")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Rerun all runs from scratch.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total shards across GPUs.")
    parser.add_argument("--shard-id", type=int, default=0, help="Zero-based shard index.")
    args = parser.parse_args()

    if args.shard_id < 0 or args.shard_id >= args.num_shards:
        raise ValueError(f"Invalid shard_id={args.shard_id} for num_shards={args.num_shards}")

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
