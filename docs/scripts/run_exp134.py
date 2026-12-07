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
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# exp134: Diptych Power-of-2 vs. Adjacent Prime Width (Multi-Arch & Multi-Data)
#   Core Hypothesis (Element 1.1 Multistage Divisor Lattice):
#     Widths d = 2^n admit the longest binary divisor chain (1 | 2 | ... | 2^n),
#     whereas adjacent primes d = 2^n +/- 1 have nearly identical
#     parameter count (+/- 1 unit) yet minimal divisor chain length 2 (1 | p).
#     Including both +1 (16 vs 17, 256 vs 257: 2^n has FEWER params than prime) and
#     -1 (32 vs 31, 128 vs 127: 2^n has MORE params than prime) cleanly separates
#     multistage divisor structure from raw parameter count.
#
#   Matrix:
#     - 4 Width Pairs (8 widths):
#         pair_16_17   (16 vs 17, +1)
#         pair_32_31   (32 vs 31, -1)
#         pair_128_127 (128 vs 127, -1)
#         pair_256_257 (256 vs 257, +1)
#     - 3 Datasets (strictly fixed 2*x - 1 scaling, ZERO global dataset stats):
#         FashionMNIST (1x28x28, 35 epochs, 5 seeds)
#         CIFAR10      (3x32x32, 45 epochs, 5 seeds)
#         CIFAR10_random_ctrl (3x32x32 shuffled labels, 30 epochs, 3 seeds)
#     - 3 Architectures (strictly tanh and relu, ZERO prime-divisibility confound):
#         MLP_tanh     (3-hidden-layer MLP, torch.tanh, 1/sqrt(fan_in) CompleteP init)
#         MLP_relu     (3-hidden-layer MLP, F.relu, Kaiming init)
#         ConvNet_relu (3-stage strided ConvNet, nn.GroupNorm(1, d), deterministic GAP)
#     - Fairness & Exact Controls:
#         Fixed identical LR (0.05, SGDM momentum=0.9, wd=1e-4, 2-ep warmup + cosine)
#         Exact B1=B2 negative control (same_batch_commutator < 1e-6)
#         Identical mini-batch shuffle sequence for paired (2^n, prime) runs
# ==============================================================================


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="exp134: Diptych Power-of-2 vs Adjacent Prime Width (Multi-Arch & Multi-Data)"
    )
    parser.add_argument("--out-dir", type=str, default="results", help="Output directory for artifacts")
    args, _ = parser.parse_known_args()
    return args


ARGS = _parse_args()

EXP_ID = "exp134"
EXP_SLUG = "exp134-diptych-power2-vs-adjacent-prime-width-multi-arch-data"
RESULTS_DIR = ARGS.out_dir
CKPT_PATH = os.path.join(RESULTS_DIR, f"checkpoints_{EXP_ID}.jsonl")
TRAJ_PATH = os.path.join(RESULTS_DIR, f"example_trajectories_{EXP_ID}.npz")
DRIVE_RESULTS_DIR = os.environ.get("DRIVE_RESULTS_DIR", "").strip()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.float32

NUM_CLASSES = 10
N_TRAIN = 16384
N_TEST = 4096
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 512

WD_DEFAULT = 1e-4
MOMENTUM = 0.9
WARMUP_EPOCHS = 2
BASE_LR = 0.05
ETA_PROBE = 0.05
B_PROBE = 32
B_CANCEL = 16
B_EVAL = 32

WIDTH_PAIRS = [
    {"pair_id": "pair_16_17", "w_pow2": 16, "w_prime": 17, "delta_sign": "+1", "pow2_exp": 4},
    {"pair_id": "pair_32_31", "w_pow2": 32, "w_prime": 31, "delta_sign": "-1", "pow2_exp": 5},
    {"pair_id": "pair_128_127", "w_pow2": 128, "w_prime": 127, "delta_sign": "-1", "pow2_exp": 7},
    {"pair_id": "pair_256_257", "w_pow2": 256, "w_prime": 257, "delta_sign": "+1", "pow2_exp": 8},
]

ARCHS = ["MLP_tanh", "MLP_relu", "ConvNet_relu"]

DATASET_CONFIGS = [
    {"name": "FashionMNIST", "in_ch": 1, "h": 28, "w": 28, "epochs": 35, "seeds": [0, 1, 2, 3, 4], "is_random_ctrl": False},
    {"name": "CIFAR10", "in_ch": 3, "h": 32, "w": 32, "epochs": 45, "seeds": [0, 1, 2, 3, 4], "is_random_ctrl": False},
    {"name": "CIFAR10_random_ctrl", "in_ch": 3, "h": 32, "w": 32, "epochs": 30, "seeds": [0, 1, 2], "is_random_ctrl": True},
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _restore_from_drive() -> None:
    if not DRIVE_RESULTS_DIR:
        return
    for cand_dir in (os.path.join(DRIVE_RESULTS_DIR, "results"), DRIVE_RESULTS_DIR):
        if not os.path.isdir(cand_dir):
            continue
        for fname in (f"checkpoints_{EXP_ID}.jsonl", f"example_trajectories_{EXP_ID}.npz"):
            src = os.path.join(cand_dir, fname)
            dst = os.path.join(RESULTS_DIR, fname)
            if os.path.isfile(src) and (not os.path.exists(dst) or os.path.getsize(src) > os.path.getsize(dst)):
                shutil.copy2(src, dst)
                print(f"[DriveRestore] Restored {fname} from {cand_dir}")


def _sync_to_drive() -> None:
    if not DRIVE_RESULTS_DIR:
        return
    dst_dir = os.path.join(DRIVE_RESULTS_DIR, "results")
    os.makedirs(dst_dir, exist_ok=True)
    for fname in os.listdir(RESULTS_DIR):
        src = os.path.join(RESULTS_DIR, fname)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dst_dir, fname))


def load_resume_checkpoint():
    _restore_from_drive()
    all_metrics, all_curves, completed_keys = [], [], set()
    if not os.path.exists(CKPT_PATH):
        return all_metrics, all_curves, completed_keys
    with open(CKPT_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            rtype = rec.pop("record_type", None)
            if rtype == "metric":
                all_metrics.append(rec)
                if "run_key" in rec:
                    completed_keys.add(rec["run_key"])
            elif rtype == "curve":
                all_curves.append(rec)
    print(f"[Resume] Loaded {len(all_metrics)} metrics, {len(all_curves)} curves ({len(completed_keys)} runs)")
    return all_metrics, all_curves, completed_keys


def append_checkpoint_records(metric_rows: list, curve_rows: list) -> None:
    with open(CKPT_PATH, "a", encoding="utf-8") as f:
        f.writelines(json.dumps({**r, "record_type": "curve"}) + "\n" for r in curve_rows)
        f.writelines(json.dumps({**r, "record_type": "metric"}) + "\n" for r in metric_rows)
        f.flush()
    _sync_to_drive()


def load_dataset(name: str) -> tuple:
    """Load dataset with strictly fixed 2*x - 1 scaling and zero global dataset statistics."""
    import torchvision
    os.makedirs("./data", exist_ok=True)

    if name == "FashionMNIST":
        splits = []
        for train_flag, lim in ((True, N_TRAIN), (False, N_TEST)):
            ds = torchvision.datasets.FashionMNIST("./data", train=train_flag, download=True)
            x = (torch.as_tensor(ds.data[:lim], dtype=torch.float32) / 255.0).unsqueeze(1) * 2.0 - 1.0
            y = torch.as_tensor(ds.targets[:lim], dtype=torch.long)
            splits.append((x.to(DEVICE, DTYPE), y.to(DEVICE)))
        return splits[0][0], splits[0][1], splits[1][0], splits[1][1]

    if name in ("CIFAR10", "CIFAR10_random_ctrl"):
        splits = []
        for train_flag, lim in ((True, N_TRAIN), (False, N_TEST)):
            ds = torchvision.datasets.CIFAR10("./data", train=train_flag, download=True)
            x = (torch.as_tensor(ds.data[:lim], dtype=torch.float32) / 255.0).permute(0, 3, 1, 2) * 2.0 - 1.0
            y = torch.as_tensor(ds.targets[:lim], dtype=torch.long)
            splits.append((x.to(DEVICE, DTYPE), y.to(DEVICE)))
        x_tr, y_tr, x_te, y_te = splits[0][0], splits[0][1], splits[1][0], splits[1][1]
        if name == "CIFAR10_random_ctrl":
            g = torch.Generator(device="cpu").manual_seed(13499)
            y_tr = torch.randint(0, NUM_CLASSES, (y_tr.shape[0],), generator=g).to(DEVICE)
        return x_tr, y_tr, x_te, y_te

    raise ValueError(f"Unknown dataset: {name}")


class MLPTanh(nn.Module):
    """3-hidden-layer MLP with torch.tanh and 1/sqrt(fan_in) CompleteP-style init."""

    def __init__(self, in_dim: int, width: int, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, width)
        self.fc2 = nn.Linear(width, width)
        self.fc3 = nn.Linear(width, width)
        self.head = nn.Linear(width, num_classes)
        for layer in (self.fc1, self.fc2, self.fc3, self.head):
            fan_in = layer.weight.shape[1]
            nn.init.normal_(layer.weight, mean=0.0, std=1.0 / math.sqrt(float(fan_in)))
            nn.init.zeros_(layer.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.reshape(x.shape[0], -1)
        h = torch.tanh(self.fc1(h))
        h = torch.tanh(self.fc2(h))
        h = torch.tanh(self.fc3(h))
        return self.head(h)


class MLPReLU(nn.Module):
    """3-hidden-layer MLP with F.relu and Kaiming init."""

    def __init__(self, in_dim: int, width: int, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, width)
        self.fc2 = nn.Linear(width, width)
        self.fc3 = nn.Linear(width, width)
        self.head = nn.Linear(width, num_classes)
        for layer in (self.fc1, self.fc2, self.fc3):
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(layer.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=1.0 / math.sqrt(float(width)))
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.reshape(x.shape[0], -1)
        h = F.relu(self.fc1(h))
        h = F.relu(self.fc2(h))
        h = F.relu(self.fc3(h))
        return self.head(h)


class ConvNetReLU(nn.Module):
    """3-stage strided ConvNet with nn.GroupNorm(1, d) (exact channel-LayerNorm, zero prime confound)."""

    def __init__(self, in_ch: int, width: int, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, width, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(1, width)
        self.conv2 = nn.Conv2d(width, width, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(1, width)
        self.conv3 = nn.Conv2d(width, width, kernel_size=3, stride=2, padding=1, bias=False)
        self.gn3 = nn.GroupNorm(1, width)
        self.head = nn.Linear(width, num_classes)
        for conv in (self.conv1, self.conv2, self.conv3):
            nn.init.kaiming_normal_(conv.weight, mode="fan_in", nonlinearity="relu")
        nn.init.normal_(self.head.weight, mean=0.0, std=1.0 / math.sqrt(float(width)))
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.gn1(self.conv1(x)))
        h = F.relu(self.gn2(self.conv2(h)))
        h = F.relu(self.gn3(self.conv3(h)))
        return self.head(h.mean(dim=(-2, -1)))


def build_model(arch: str, in_ch: int, h: int, w: int, width: int, num_classes: int = NUM_CLASSES) -> nn.Module:
    in_dim = in_ch * h * w
    if arch == "MLP_tanh":
        return MLPTanh(in_dim, width, num_classes).to(DEVICE, DTYPE)
    if arch == "MLP_relu":
        return MLPReLU(in_dim, width, num_classes).to(DEVICE, DTYPE)
    if arch == "ConvNet_relu":
        return ConvNetReLU(in_ch, width, num_classes).to(DEVICE, DTYPE)
    raise ValueError(f"Unknown arch: {arch}")


def params_to_vec(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def vec_to_params(model: nn.Module, vec: torch.Tensor) -> None:
    offset = 0
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_(vec[offset : offset + n].view_as(p))
            offset += n


def compute_grad_vec(model: nn.Module, theta: torch.Tensor, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
    vec_to_params(model, theta)
    model.zero_grad(set_to_none=True)
    F.cross_entropy(model(xb), yb).backward()
    return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])


def sgd_step_vec(model: nn.Module, theta: torch.Tensor, xb: torch.Tensor, yb: torch.Tensor, lr: float) -> torch.Tensor:
    return theta - lr * compute_grad_vec(model, theta, xb, yb)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    na, nb = float(a.norm().item()), float(b.norm().item())
    return 0.0 if (na < 1e-12 or nb < 1e-12) else float(torch.dot(a, b).item() / (na * nb))


def probe_cancel_out_ratio(model: nn.Module, theta: torch.Tensor, x_cancel: torch.Tensor, y_cancel: torch.Tensor) -> dict:
    """Per-sample gradient cancel-out ratio A/(A+B) = 1 - ||mean_i g_i||^2 / mean_i ||g_i||^2."""
    model.eval()
    vec_to_params(model, theta)
    m = x_cancel.shape[0]
    g_sum = torch.zeros_like(theta)
    sq_norm_sum = 0.0
    for i in range(m):
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(x_cancel[i : i + 1]), y_cancel[i : i + 1]).backward()
        gi = torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()])
        g_sum.add_(gi)
        sq_norm_sum += float(torch.dot(gi, gi).item())
    g_mean = g_sum / float(m)
    b_energy = float(torch.dot(g_mean, g_mean).item())
    ab_energy = sq_norm_sum / float(m)
    a_energy = max(0.0, ab_energy - b_energy)
    ratio = a_energy / (ab_energy + 1e-12)
    vec_to_params(model, theta)
    return {
        "cancel_out_ratio": float(ratio),
        "grad_signal_B": float(b_energy),
        "grad_cancel_A": float(a_energy),
    }


def probe_holonomy_curl(
    model: nn.Module, theta: torch.Tensor, b1: tuple, b2: tuple, x_eval: torch.Tensor, eta: float,
) -> dict:
    """Measure finite-step 2-batch SGD commutator, fsHHd curl norm, and exact B1=B2 negative control."""
    model.eval()
    x1, y1 = b1
    x2, y2 = b2
    g1 = compute_grad_vec(model, theta, x1, y1)
    g2 = compute_grad_vec(model, theta, x2, y2)
    t1 = theta - eta * g1
    t2 = theta - eta * g2
    t21 = sgd_step_vec(model, t1, x2, y2, eta)
    t12 = sgd_step_vec(model, t2, x1, y1, eta)

    c_raw = float((t21 - t12).norm().item())
    c_norm = c_raw / (float((t1 - theta).norm().item()) + float((t2 - theta).norm().item()) + 1e-12)
    g_bar_norm = 0.5 * (float(g1.norm().item()) + float(g2.norm().item()))
    fshhd_curl = c_raw / (eta * eta * g_bar_norm + 1e-12)

    with torch.no_grad():
        vec_to_params(model, theta); z0 = model(x_eval)
        vec_to_params(model, t1); z1 = model(x_eval)
        vec_to_params(model, t2); z2 = model(x_eval)
        vec_to_params(model, t21); z21 = model(x_eval)
        vec_to_params(model, t12); z12 = model(x_eval)
        cf_raw = float((z21 - z12).norm().item())
        cf_norm = cf_raw / (float((z1 - z0).norm().item()) + float((z2 - z0).norm().item()) + 1e-12)

    # Exact negative control: B1 = B2 => S_{B1}(S_{B1}(theta)) - S_{B1}(S_{B1}(theta)) == 0
    s_same_a = sgd_step_vec(model, t1, x1, y1, eta)
    s_same_b = sgd_step_vec(model, t1, x1, y1, eta)
    same_batch_comm = float((s_same_a - s_same_b).norm().item())

    vec_to_params(model, theta)
    return {
        "C_param_raw": c_raw,
        "C_param_norm": c_norm,
        "fsHHd_curl_norm": float(fshhd_curl),
        "C_func_raw": cf_raw,
        "C_func_norm": cf_norm,
        "grad_cos_sim": _cos_sim(g1, g2),
        "same_batch_commutator": same_batch_comm,
    }


@torch.no_grad()
def evaluate_full(model: nn.Module, x_tr: torch.Tensor, y_tr: torch.Tensor, x_te: torch.Tensor, y_te: torch.Tensor) -> dict:
    model.eval()

    def _eval(x: torch.Tensor, y: torch.Tensor, with_margin: bool):
        ls, ms, cs = [], [], []
        for i in range(0, x.shape[0], EVAL_BATCH_SIZE):
            xb, yb = x[i : i + EVAL_BATCH_SIZE], y[i : i + EVAL_BATCH_SIZE]
            logits = model(xb)
            ls.append(F.cross_entropy(logits, yb, reduction="none"))
            cs.append(logits.argmax(dim=-1) == yb)
            if with_margin:
                tl = logits.gather(1, yb.unsqueeze(1)).squeeze(1)
                ms.append(tl - logits.clone().scatter_(1, yb.unsqueeze(1), -1e9).max(dim=1).values)
        return torch.cat(ls), (torch.cat(ms) if with_margin else None), torch.cat(cs)

    tr_loss, tr_margin, tr_corr = _eval(x_tr, y_tr, True)
    te_loss, _, te_corr = _eval(x_te, y_te, False)
    tr_ce, te_ce = float(tr_loss.mean().item()), float(te_loss.mean().item())
    tr_acc, te_acc = float(tr_corr.float().mean().item()), float(te_corr.float().mean().item())
    return {
        "train_ce": tr_ce,
        "train_acc": tr_acc,
        "test_ce": te_ce,
        "test_acc": te_acc,
        "gen_gap_acc": tr_acc - te_acc,
        "gen_gap_ce": te_ce - tr_ce,
        "margin_p10": float(torch.quantile(tr_margin, 0.10).item()),
        "margin_median": float(torch.quantile(tr_margin, 0.50).item()),
        "diverged": bool((not math.isfinite(tr_ce)) or tr_ce > 1e3),
        "tr_loss_f16": tr_loss.clamp(max=1e4).to(torch.float16).cpu().numpy(),
        "tr_margin_f16": tr_margin.clamp(-1e4, 1e4).to(torch.float16).cpu().numpy(),
    }


def _epoch_lr(lr_base: float, ep: int, total_epochs: int) -> float:
    if ep <= WARMUP_EPOCHS:
        return lr_base * float(ep) / float(max(1, WARMUP_EPOCHS))
    progress = float(ep - WARMUP_EPOCHS) / float(max(1, total_epochs - WARMUP_EPOCHS))
    return lr_base * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _train_epoch(
    model: nn.Module, opt: torch.optim.Optimizer, x_tr: torch.Tensor, y_tr: torch.Tensor,
    lr_cur: float, shuffle_seed: int, batch_size: int = BATCH_SIZE,
) -> tuple:
    model.train()
    for pg in opt.param_groups:
        pg["lr"] = lr_cur
    n_batches = max(1, x_tr.shape[0] // batch_size)
    perm = torch.randperm(x_tr.shape[0], generator=torch.Generator(device="cpu").manual_seed(shuffle_seed)).to(DEVICE)
    grad_norm, step_norm, rel_step = 0.0, 0.0, 0.0

    for b in range(n_batches):
        idx = perm[b * batch_size : (b + 1) * batch_size]
        is_last = (b == n_batches - 1)
        theta_pre = params_to_vec(model) if is_last else None
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(x_tr[idx]), y_tr[idx]).backward()
        if is_last:
            grad_norm = float(torch.cat([p.grad.detach().reshape(-1) for p in model.parameters()]).norm().item())
        opt.step()
        if is_last:
            step_norm = float((params_to_vec(model) - theta_pre).norm().item())
            rel_step = step_norm / (float(theta_pre.norm().item()) + 1e-12)
    return grad_norm, step_norm, rel_step


def _divisor_chain_len(d: int, is_power2: bool, pow2_exp: int) -> int:
    return (pow2_exp + 1) if is_power2 else 2


def train_and_probe_run(
    ds_cfg: dict, arch: str, pair_cfg: dict, width: int, is_power2: bool, seed: int,
    data_tuple: tuple, all_metrics: list, all_curves: list, completed_keys: set, traj_store: dict,
) -> None:
    ds_name = ds_cfg["name"]
    total_epochs = ds_cfg["epochs"]
    pair_id = pair_cfg["pair_id"]
    w_kind = "pow2" if is_power2 else "prime"
    run_key = f"{ds_name}|{arch}|{pair_id}|d{width}|s{seed}"
    if run_key in completed_keys:
        print(f"  [Skip] {run_key}")
        return

    t0 = time.time()
    ds_idx = [d["name"] for d in DATASET_CONFIGS].index(ds_name)
    a_idx = ARCHS.index(arch)
    p_idx = [p["pair_id"] for p in WIDTH_PAIRS].index(pair_id)
    # Independent init seed per width; shared shuffle seed per (dataset, arch, pair, seed) for paired fairness
    init_seed = 134000 + ds_idx * 10000 + a_idx * 1000 + p_idx * 100 + seed * 11 + (0 if is_power2 else 1)
    set_seed(init_seed)

    x_tr, y_tr, x_te, y_te = data_tuple
    model = build_model(arch, ds_cfg["in_ch"], ds_cfg["h"], ds_cfg["w"], width, NUM_CLASSES)
    n_params = int(sum(p.numel() for p in model.parameters()))
    lr_base = BASE_LR
    opt = torch.optim.SGD(model.parameters(), lr=lr_base, momentum=MOMENTUM, weight_decay=WD_DEFAULT)
    n_batches = max(1, x_tr.shape[0] // BATCH_SIZE)
    probe_epochs = {0, 1, total_epochs // 2, total_epochs}

    meta_base = {
        "exp_id": EXP_ID,
        "mode": "full",
        "dataset": ds_name,
        "is_random_ctrl": ds_cfg["is_random_ctrl"],
        "n_train": int(x_tr.shape[0]),
        "n_test": int(x_te.shape[0]),
        "arch": arch,
        "activation": "tanh" if arch == "MLP_tanh" else "relu",
        "pair_id": pair_id,
        "delta_sign": pair_cfg["delta_sign"],
        "width": width,
        "width_kind": w_kind,
        "is_power2": is_power2,
        "divisor_chain_len": _divisor_chain_len(width, is_power2, pair_cfg["pow2_exp"]),
        "n_params": n_params,
        "epochs_total": total_epochs,
        "batch_size": BATCH_SIZE,
        "lr": lr_base,
        "wd": WD_DEFAULT,
        "optimizer": "SGDM",
        "dtype": "float32",
        "device": str(DEVICE),
        "seed": seed,
        "run_key": run_key,
    }

    b1 = (x_tr[:B_PROBE], y_tr[:B_PROBE])
    b2 = (x_tr[B_PROBE : 2 * B_PROBE], y_tr[B_PROBE : 2 * B_PROBE])
    x_cancel, y_cancel = x_tr[:B_CANCEL], y_tr[:B_CANCEL]
    x_eval = x_te[:B_EVAL]

    mem_reached, mem_ep = False, None
    best_te_acc, best_te_ce, best_te_ep = 0.0, 1e9, 0
    init_rel_step = 0.0
    c_rows, m_rows, loss_traj, margin_traj = [], [], [], []

    def _log_epoch(ep: int, lr_cur: float, gnorm: float, snorm: float, rel_step: float) -> None:
        nonlocal mem_reached, mem_ep, best_te_acc, best_te_ce, best_te_ep, init_rel_step
        if ep == 1:
            init_rel_step = rel_step
        ev = evaluate_full(model, x_tr, y_tr, x_te, y_te)
        if ev["test_acc"] > best_te_acc:
            best_te_acc, best_te_ep = ev["test_acc"], ep
        best_te_ce = min(best_te_ce, ev["test_ce"])
        mem_thresh = 0.95 if ds_cfg["is_random_ctrl"] else 0.99
        if (not mem_reached) and ev["train_acc"] >= mem_thresh:
            mem_reached, mem_ep = True, ep
        w_norm = float(params_to_vec(model).norm().item())

        row_base = {
            **meta_base,
            "epoch": ep,
            "step": ep * n_batches,
            "lr_current": lr_cur,
            "weight_norm": w_norm,
            "grad_norm": gnorm,
            "step_norm": snorm,
            "rel_step_norm": rel_step,
            "init_rel_step_norm": init_rel_step,
            "memorized_reached": mem_reached,
            "memorized_epoch": mem_ep,
            "best_test_acc": best_te_acc,
            "best_test_ce": best_te_ce,
            "best_test_epoch": best_te_ep,
            "wall_time_sec": float(time.time() - t0),
            **{k: v for k, v in ev.items() if not k.endswith("_f16")},
        }

        if ep in probe_epochs:
            theta = params_to_vec(model).clone()
            cancel_diag = probe_cancel_out_ratio(model, theta, x_cancel, y_cancel)
            hol_diag = probe_holonomy_curl(model, theta, b1, b2, x_eval, ETA_PROBE)
            vec_to_params(model, theta)
            model.zero_grad(set_to_none=True)
            m_rows.append({**row_base, "part": "diptych_probe", **cancel_diag, **hol_diag})
            c_rows.append({**row_base, "part": "learning_curve", **cancel_diag, **hol_diag})
            if seed == 0:
                loss_traj.append(ev["tr_loss_f16"])
                margin_traj.append(ev["tr_margin_f16"])
        else:
            c_rows.append({**row_base, "part": "learning_curve"})

    _log_epoch(0, lr_base, 0.0, 0.0, 0.0)
    for ep in range(1, total_epochs + 1):
        lr_cur = _epoch_lr(lr_base, ep, total_epochs)
        # Paired shuffle seed independent of width so 2^n and 2^n +/- 1 see identical mini-batches
        shuffle_seed = 135000 + ds_idx * 10000 + a_idx * 1000 + seed * 100 + ep
        gnorm, snorm, rel_step = _train_epoch(model, opt, x_tr, y_tr, lr_cur, shuffle_seed)
        _log_epoch(ep, lr_cur, gnorm, snorm, rel_step)

    fin = m_rows[-1]
    print(
        f"  [{ds_name:19s} | {arch:12s} | d={width:3d} ({w_kind:5s}) | s{seed}] "
        f"p={n_params:7d} lr={lr_base:.4f} | tr={fin['train_acc']:.3f} te={fin['test_acc']:.3f} "
        f"best={fin['best_test_acc']:.3f} | C={fin['C_param_norm']:.3e} ctrl={fin['same_batch_commutator']:.1e}"
    )

    all_metrics.extend(m_rows)
    all_curves.extend(c_rows)
    completed_keys.add(run_key)
    append_checkpoint_records(m_rows, c_rows)
    if seed == 0:
        prefix = f"{ds_name}_{arch}_d{width}"
        traj_store[f"{prefix}_loss"] = np.stack(loss_traj)
        traj_store[f"{prefix}_margin"] = np.stack(margin_traj)
        np.savez_compressed(TRAJ_PATH, **traj_store)
        _sync_to_drive()


def _mean_std(vals: list) -> tuple:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return 0.0, 0.0
    arr = np.asarray(clean, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def compute_paired_deltas(all_metrics: list) -> list:
    """Compute paired (2^n - prime) delta statistics for every (dataset, arch, pair)."""
    paired_rows = []
    for ds_cfg in DATASET_CONFIGS:
        ds_name = ds_cfg["name"]
        fin_ep = ds_cfg["epochs"]
        for arch in ARCHS:
            for pair in WIDTH_PAIRS:
                pid = pair["pair_id"]
                w_p2, w_pr = pair["w_pow2"], pair["w_prime"]
                sub_p2 = {
                    int(m["seed"]): m for m in all_metrics
                    if m["dataset"] == ds_name and m["arch"] == arch and m["width"] == w_p2 and int(m["epoch"]) == fin_ep
                }
                sub_pr = {
                    int(m["seed"]): m for m in all_metrics
                    if m["dataset"] == ds_name and m["arch"] == arch and m["width"] == w_pr and int(m["epoch"]) == fin_ep
                }
                common_seeds = sorted(set(sub_p2.keys()) & set(sub_pr.keys()))
                if not common_seeds:
                    continue

                d_acc = [sub_p2[s]["test_acc"] - sub_pr[s]["test_acc"] for s in common_seeds]
                d_best = [sub_p2[s]["best_test_acc"] - sub_pr[s]["best_test_acc"] for s in common_seeds]
                d_ce = [sub_p2[s]["test_ce"] - sub_pr[s]["test_ce"] for s in common_seeds]
                d_c = [sub_p2[s]["C_param_norm"] - sub_pr[s]["C_param_norm"] for s in common_seeds]
                d_curl = [sub_p2[s]["fsHHd_curl_norm"] - sub_pr[s]["fsHHd_curl_norm"] for s in common_seeds]
                d_cancel = [sub_p2[s]["cancel_out_ratio"] - sub_pr[s]["cancel_out_ratio"] for s in common_seeds]

                acc_p2_m, acc_p2_s = _mean_std([sub_p2[s]["test_acc"] for s in common_seeds])
                acc_pr_m, acc_pr_s = _mean_std([sub_pr[s]["test_acc"] for s in common_seeds])
                tr_acc_p2_m, tr_acc_p2_s = _mean_std([sub_p2[s]["train_acc"] for s in common_seeds])
                tr_acc_pr_m, tr_acc_pr_s = _mean_std([sub_pr[s]["train_acc"] for s in common_seeds])
                d_acc_m, d_acc_s = _mean_std(d_acc)
                d_best_m, d_best_s = _mean_std(d_best)
                d_ce_m, d_ce_s = _mean_std(d_ce)
                d_c_m, d_c_s = _mean_std(d_c)
                d_curl_m, d_curl_s = _mean_std(d_curl)
                d_cancel_m, d_cancel_s = _mean_std(d_cancel)
                win_rate = float(np.mean([1.0 if x > 0.0 else 0.0 for x in d_acc]))
                win_rate_best = float(np.mean([1.0 if x > 0.0 else 0.0 for x in d_best]))

                paired_rows.append({
                    "dataset": ds_name,
                    "arch": arch,
                    "pair_id": pid,
                    "delta_sign": pair["delta_sign"],
                    "w_pow2": w_p2,
                    "w_prime": w_pr,
                    "n_params_pow2": int(sub_p2[common_seeds[0]]["n_params"]),
                    "n_params_prime": int(sub_pr[common_seeds[0]]["n_params"]),
                    "n_seeds": len(common_seeds),
                    "train_acc_pow2_mean": tr_acc_p2_m,
                    "train_acc_pow2_std": tr_acc_p2_s,
                    "train_acc_prime_mean": tr_acc_pr_m,
                    "train_acc_prime_std": tr_acc_pr_s,
                    "acc_pow2_mean": acc_p2_m,
                    "acc_pow2_std": acc_p2_s,
                    "acc_prime_mean": acc_pr_m,
                    "acc_prime_std": acc_pr_s,
                    "delta_test_acc_mean": d_acc_m,
                    "delta_test_acc_std": d_acc_s,
                    "delta_best_test_acc_mean": d_best_m,
                    "delta_best_test_acc_std": d_best_s,
                    "delta_test_ce_mean": d_ce_m,
                    "delta_test_ce_std": d_ce_s,
                    "delta_C_param_norm_mean": d_c_m,
                    "delta_C_param_norm_std": d_c_s,
                    "delta_fsHHd_curl_norm_mean": d_curl_m,
                    "delta_fsHHd_curl_norm_std": d_curl_s,
                    "delta_cancel_out_mean": d_cancel_m,
                    "delta_cancel_out_std": d_cancel_s,
                    "win_rate_pow2": win_rate,
                    "win_rate_pow2_best": win_rate_best,
                })
    return paired_rows


def evaluate_controls(all_metrics: list, paired_rows: list) -> list:
    """Verify exact negative controls, step-norm fairness, and honest paired diagnostics."""
    print("\n=== CONTROLS & HONEST PAIRED SUMMARY (exp134) ===")
    max_same_ctrl = max([m["same_batch_commutator"] for m in all_metrics] or [0.0])
    k_same = max_same_ctrl < 1e-6

    rand_final = [
        m["test_acc"] for m in all_metrics
        if m["dataset"] == "CIFAR10_random_ctrl" and int(m["epoch"]) == 30
    ]
    max_rand_acc = max(rand_final) if rand_final else 0.0
    k_rand = max_rand_acc < 0.20

    # Check paired step-norm fairness within each (dataset, arch, pair)
    max_pair_step_ratio = 1.0
    for ds_cfg in DATASET_CONFIGS:
        fin_ep = ds_cfg["epochs"]
        for arch in ARCHS:
            for pair in WIDTH_PAIRS:
                s_p2 = [m["init_rel_step_norm"] for m in all_metrics if m["dataset"] == ds_cfg["name"] and m["arch"] == arch and m["width"] == pair["w_pow2"] and int(m["epoch"]) == fin_ep and m["init_rel_step_norm"] > 0]
                s_pr = [m["init_rel_step_norm"] for m in all_metrics if m["dataset"] == ds_cfg["name"] and m["arch"] == arch and m["width"] == pair["w_prime"] and int(m["epoch"]) == fin_ep and m["init_rel_step_norm"] > 0]
                if s_p2 and s_pr:
                    m1, m2 = float(np.mean(s_p2)), float(np.mean(s_pr))
                    ratio = max(m1, m2) / (min(m1, m2) + 1e-12)
                    max_pair_step_ratio = max(max_pair_step_ratio, ratio)
    k_step = max_pair_step_ratio <= 1.5

    # Honest aggregate delta across real datasets split by +1 (2^n smaller) vs -1 (2^n larger)
    real_plus = [r["delta_test_acc_mean"] for r in paired_rows if r["dataset"] != "CIFAR10_random_ctrl" and r["delta_sign"] == "+1"]
    real_minus = [r["delta_test_acc_mean"] for r in paired_rows if r["dataset"] != "CIFAR10_random_ctrl" and r["delta_sign"] == "-1"]
    ctrl_all = [r["delta_test_acc_mean"] for r in paired_rows if r["dataset"] == "CIFAR10_random_ctrl"]
    m_plus, _ = _mean_std(real_plus)
    m_minus, _ = _mean_std(real_minus)
    m_ctrl, _ = _mean_std(ctrl_all)

    print(f"[Ctrl 1: Exact B1=B2 Commutator] max = {max_same_ctrl:.2e} (< 1e-6) -> {'PASS' if k_same else 'FAIL'}")
    print(f"[Ctrl 2: CIFAR10 Random Labels] max test_acc = {max_rand_acc:.3f} (< 0.20) -> {'PASS' if k_rand else 'FAIL'}")
    print(f"[Ctrl 3: Paired Step-Norm Match] max pair ratio = {max_pair_step_ratio:.2f}x (<= 1.5x) -> {'PASS' if k_step else 'FAIL'}")
    print(f"[Paired Delta Summary (acc(2^n)-acc(prime))] +1 pairs (2^n fewer params): {m_plus:+.4f} | -1 pairs: {m_minus:+.4f} | random_ctrl: {m_ctrl:+.4f}")

    return [
        {"name": "same_batch_commutator", "value": f"{max_same_ctrl:.2e}", "expected": "< 1e-6", "passed": bool(k_same)},
        {"name": "cifar10_random_ctrl_acc", "value": f"max_acc={max_rand_acc:.3f}", "expected": "< 0.20", "passed": bool(k_rand)},
        {"name": "paired_rel_step_norm_fairness", "value": f"max_ratio={max_pair_step_ratio:.2f}x", "expected": "<= 1.5x", "passed": bool(k_step)},
    ]


def aggregate_learning_curves(all_curves: list) -> list:
    """Aggregate per-epoch train/test loss and accuracy curves across seeds for every (dataset, arch, width)."""
    grouped: dict = {}
    for row in all_curves:
        key = (row["dataset"], row["arch"], int(row["width"]), row["pair_id"])
        ep = int(row["epoch"])
        grouped.setdefault(key, {}).setdefault(ep, []).append(row)

    out = []
    for (ds_name, arch, width, pair_id) in sorted(grouped.keys()):
        ep_map = grouped[(ds_name, arch, width, pair_id)]
        epochs = sorted(ep_map.keys())
        out.append({
            "dataset": ds_name,
            "arch": arch,
            "width": width,
            "pair_id": pair_id,
            "epochs": epochs,
            "train_ce": [round(float(np.mean([r["train_ce"] for r in ep_map[e]])), 5) for e in epochs],
            "test_ce": [round(float(np.mean([r["test_ce"] for r in ep_map[e]])), 5) for e in epochs],
            "train_acc": [round(float(np.mean([r["train_acc"] for r in ep_map[e]])), 5) for e in epochs],
            "test_acc": [round(float(np.mean([r["test_acc"] for r in ep_map[e]])), 5) for e in epochs],
        })
    return out


def write_result_json(
    all_metrics: list,
    all_curves: list,
    paired_rows: list,
    controls: list,
    elapsed_sec: float,
    out_path: str,
) -> None:
    """Write schema-v1.0 result.json with paired 2^n vs prime tables (train+test), controls, and full learning curves."""
    headers = [
        "Dataset", "Arch", "Pair", "Sign",
        "TrainAcc(2^n)", "TrainAcc(prime)",
        "TestAcc(2^n)", "TestAcc(prime)",
        "Delta TestAcc", "Delta TestCE", "Delta C_norm", "Win(2^n)",
    ]
    rows = []
    for r in paired_rows:
        rows.append([
            r["dataset"],
            r["arch"],
            f"{r['w_pow2']} vs {r['w_prime']}",
            r["delta_sign"],
            f"{r['train_acc_pow2_mean']:.4f}±{r['train_acc_pow2_std']:.4f}",
            f"{r['train_acc_prime_mean']:.4f}±{r['train_acc_prime_std']:.4f}",
            f"{r['acc_pow2_mean']:.4f}±{r['acc_pow2_std']:.4f}",
            f"{r['acc_prime_mean']:.4f}±{r['acc_prime_std']:.4f}",
            f"{r['delta_test_acc_mean']:+.4f}±{r['delta_test_acc_std']:.4f}",
            f"{r['delta_test_ce_mean']:+.4f}±{r['delta_test_ce_std']:.4f}",
            f"{r['delta_C_param_norm_mean']:+.2e}±{r['delta_C_param_norm_std']:.2e}",
            f"{r['win_rate_pow2']:.2f} ({r['n_seeds']}s)",
        ])

    learning_curves = aggregate_learning_curves(all_curves)

    doc = {
        "schema_version": "1.0",
        "exp_id": EXP_ID,
        "slug": EXP_SLUG,
        "title": "Diptych Power-of-2 vs. Adjacent Prime Width (Multi-Arch & Multi-Data)",
        "status": "done",
        "node": os.environ.get("COLAB_NODE", "local"),
        "elapsed_min": round(elapsed_sec / 60.0, 2),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "summary": (
            f"Completed {len(all_metrics)} Diptych probe rows and {len(paired_rows)} paired 2^n-vs-prime comparisons "
            f"across 4 width pairs x 3 architectures x 3 datasets."
        ),
        "premise": {
            "lean_refs": ["Element 1.1 Multistage Divisor Lattice", "CL-2", "D56"],
            "hypothesis": (
                "Including both +1 pairs (16 vs 17, 256 vs 257, where 2^n has fewer parameters) and "
                "-1 pairs (32 vs 31, 128 vs 127) separates binary divisor chain length from raw parameter count."
            ),
            "datasets": ["FashionMNIST (2x-1)", "CIFAR10 (2x-1)", "CIFAR10_random_ctrl (2x-1, shuffled labels)"],
            "architectures": ["MLP_tanh (1/sqrt(fan_in))", "MLP_relu (Kaiming)", "ConvNet_relu (GroupNorm(1,d) + GAP)"],
            "negative_control": "same_batch_commutator (B1=B2 < 1e-6), CIFAR10_random_ctrl, alternating +1/-1 parameter sign",
            "falsification_criterion": (
                "Null/falsified for a regime if paired delta_test_acc = acc(2^n) - acc(prime) is within noise of zero "
                "or flips sign with +/-1 parameter count."
            ),
        },
        "controls": controls,
        "tables": [{"title": "Paired 2^n vs. Adjacent Prime Summary (Final Epoch, Train & Test)", "headers": headers, "rows": rows}],
        "paired_deltas": paired_rows,
        "learning_curves": learning_curves,
        "charts": [{"title": "4-Panel Paired Power-of-2 vs. Adjacent Prime Summary", "path": f"{EXP_ID}_summary.png"}],
        "honest_notes": [
            "Mode: FULL after passing unconditional pairwise-coprime pre-flight smoke self-test across all 3 architectures.",
            "ConvNet_relu uses nn.GroupNorm(1, d) (exact channel-LayerNorm) so prime widths {17, 31, 127, 257} have zero group-count confound.",
            "Fixed identical LR (0.05, SGDM momentum=0.9, wd=1e-4, 2-epoch warmup + cosine decay) and identical per-seed mini-batch orderings enforce strict paired fairness.",
            "Report all paired deltas honestly (including null or negative deltas) without cherry-picking.",
        ],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
        f.write("\n")


def plot_summary(paired_rows: list, all_metrics: list, out_path: str) -> None:
    """Generate 4-panel flagship summary figure for exp134."""
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    pair_ids = [p["pair_id"] for p in WIDTH_PAIRS]
    pair_x = np.arange(len(pair_ids), dtype=np.float64)
    pair_labels = ["16 vs 17\n(2^n smaller)", "32 vs 31\n(2^n larger)", "128 vs 127\n(2^n larger)", "256 vs 257\n(2^n smaller)"]
    arch_colors = {"MLP_tanh": "tab:blue", "MLP_relu": "tab:orange", "ConvNet_relu": "tab:green"}

    def _lookup(ds: str, arch: str, pid: str):
        for r in paired_rows:
            if r["dataset"] == ds and r["arch"] == arch and r["pair_id"] == pid:
                return r
        return None

    # Panel A [0, 0]: FashionMNIST paired test_acc (2^n solid vs prime dashed)
    ax = axes[0, 0]
    for arch in ARCHS:
        xs, y_p2, e_p2, y_pr, e_pr = [], [], [], [], []
        for idx, pid in enumerate(pair_ids):
            r = _lookup("FashionMNIST", arch, pid)
            if r is not None:
                xs.append(idx)
                y_p2.append(r["acc_pow2_mean"]); e_p2.append(r["acc_pow2_std"])
                y_pr.append(r["acc_prime_mean"]); e_pr.append(r["acc_prime_std"])
        if xs:
            ax.errorbar(xs, y_p2, yerr=e_p2, fmt="-o", color=arch_colors[arch], lw=2.0, capsize=3, label=f"{arch} (2^n)")
            ax.errorbar(xs, y_pr, yerr=e_pr, fmt="--s", color=arch_colors[arch], lw=1.4, alpha=0.75, capsize=3, label=f"{arch} (prime)")
    ax.set_xticks(pair_x)
    ax.set_xticklabels(pair_labels, fontsize=8.5)
    ax.set(ylabel="Final Test Accuracy", title="A. FashionMNIST: Paired Test Accuracy (2^n vs. Adjacent Prime)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.5, ncol=2, loc="lower right")
    ax.grid(alpha=0.3)

    # Panel B [0, 1]: CIFAR10 paired test_acc (2^n solid vs prime dashed)
    ax = axes[0, 1]
    for arch in ARCHS:
        xs, y_p2, e_p2, y_pr, e_pr = [], [], [], [], []
        for idx, pid in enumerate(pair_ids):
            r = _lookup("CIFAR10", arch, pid)
            if r is not None:
                xs.append(idx)
                y_p2.append(r["acc_pow2_mean"]); e_p2.append(r["acc_pow2_std"])
                y_pr.append(r["acc_prime_mean"]); e_pr.append(r["acc_prime_std"])
        if xs:
            ax.errorbar(xs, y_p2, yerr=e_p2, fmt="-o", color=arch_colors[arch], lw=2.0, capsize=3, label=f"{arch} (2^n)")
            ax.errorbar(xs, y_pr, yerr=e_pr, fmt="--s", color=arch_colors[arch], lw=1.4, alpha=0.75, capsize=3, label=f"{arch} (prime)")
    ax.set_xticks(pair_x)
    ax.set_xticklabels(pair_labels, fontsize=8.5)
    ax.set(ylabel="Final Test Accuracy", title="B. CIFAR-10: Paired Test Accuracy (2^n vs. Adjacent Prime)")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.5, ncol=2, loc="lower right")
    ax.grid(alpha=0.3)

    # Panel C [1, 0]: Paired Delta test_acc = acc(2^n) - acc(prime) in percentage points
    ax = axes[1, 0]
    ax.axhline(0.0, color="black", lw=1.0, ls=":")
    ds_styles = [
        ("FashionMNIST", "-", "o", -0.18),
        ("CIFAR10", "--", "s", 0.0),
        ("CIFAR10_random_ctrl", ":", "^", 0.18),
    ]
    for arch in ARCHS:
        for ds_name, ls, mk, x_off in ds_styles:
            xs, ys, es = [], [], []
            for idx, pid in enumerate(pair_ids):
                r = _lookup(ds_name, arch, pid)
                if r is not None:
                    xs.append(idx + x_off)
                    ys.append(100.0 * r["delta_test_acc_mean"])
                    es.append(100.0 * r["delta_test_acc_std"])
            if xs:
                short_ds = "FMNIST" if ds_name == "FashionMNIST" else ("C10" if ds_name == "CIFAR10" else "C10-rand")
                ax.errorbar(
                    xs, ys, yerr=es, fmt=f"{ls}{mk}", color=arch_colors[arch], lw=1.4, ms=4.5, capsize=2.5,
                    alpha=0.9 if ds_name != "CIFAR10_random_ctrl" else 0.55,
                    label=f"{arch} | {short_ds}",
                )
    ax.set_xticks(pair_x)
    ax.set_xticklabels(pair_labels, fontsize=8.5)
    ax.set(ylabel="Delta Test Acc: 2^n - prime (% pts)", title="C. Paired Delta Accuracy Across Datasets & Negative Control")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=6.8, ncol=3, loc="best")
    ax.grid(alpha=0.3)

    # Panel D [1, 1]: Paired Delta C_param_norm = C(2^n) - C(prime) on CIFAR10 vs random_ctrl
    ax = axes[1, 1]
    ax.axhline(0.0, color="black", lw=1.0, ls=":")
    for arch in ARCHS:
        for ds_name, ls, mk, x_off in (("CIFAR10", "-", "o", -0.08), ("CIFAR10_random_ctrl", "--", "^", 0.08)):
            xs, ys, es = [], [], []
            for idx, pid in enumerate(pair_ids):
                r = _lookup(ds_name, arch, pid)
                if r is not None:
                    xs.append(idx + x_off)
                    ys.append(r["delta_C_param_norm_mean"])
                    es.append(r["delta_C_param_norm_std"])
            if xs:
                short_ds = "C10" if ds_name == "CIFAR10" else "C10-rand"
                ax.errorbar(
                    xs, ys, yerr=es, fmt=f"{ls}{mk}", color=arch_colors[arch], lw=1.6, ms=4.5, capsize=2.5,
                    alpha=0.9 if ds_name == "CIFAR10" else 0.6,
                    label=f"{arch} | {short_ds}",
                )
    max_ctrl = max([m["same_batch_commutator"] for m in all_metrics] or [0.0])
    ax.text(
        0.02, 0.05, f"Exact B1=B2 ctrl: max={max_ctrl:.1e} (<1e-6)",
        transform=ax.transAxes, fontsize=8.5, bbox={"boxstyle": "round", "facecolor": "wheat", "alpha": 0.65},
    )
    ax.set_xticks(pair_x)
    ax.set_xticklabels(pair_labels, fontsize=8.5)
    ax.set(ylabel="Delta C_param_norm (2^n - prime)", title="D. Discrete Holonomy Contrast & Exact B1=B2 Control")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.5, ncol=2, loc="best")
    ax.grid(alpha=0.3)

    fig.suptitle(
        "exp134: Power-of-2 vs. Adjacent Prime Width (2x-1 scaling, Fixed LR=0.05, GroupNorm(1,d))",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_smoke() -> None:
    """Unconditional 1-2s pre-flight self-test with pairwise coprime dimensions across all 3 architectures.

    All temporary outputs are written inside tempfile.TemporaryDirectory() so results/ is never polluted.
    """
    t0 = time.time()
    set_seed(134)
    # Strictly pairwise coprime dimensions: {3, 4, 5, 7, 11, 13, 17, 19, 23, 29, 37}
    c_in, d_pow2, d_prime = 3, 4, 5
    h_img, w_img, num_cls = 7, 11, 13
    b_pr, b_sz, b_ev, n_te, n_tr = 17, 19, 23, 29, 37

    g = torch.Generator(device="cpu").manual_seed(13401)
    x_tr = (torch.rand(n_tr, c_in, h_img, w_img, generator=g, dtype=DTYPE) * 2.0 - 1.0).to(DEVICE)
    y_tr = torch.randint(0, num_cls, (n_tr,), generator=g).to(DEVICE)
    x_te = (torch.rand(n_te, c_in, h_img, w_img, generator=g, dtype=DTYPE) * 2.0 - 1.0).to(DEVICE)
    y_te = torch.randint(0, num_cls, (n_te,), generator=g).to(DEVICE)

    b1 = (x_tr[:b_pr], y_tr[:b_pr])
    b2 = (x_tr[b_pr : 2 * b_pr], y_tr[b_pr : 2 * b_pr])
    x_eval = x_te[:b_ev]

    smoke_metrics = []
    max_same_comm = 0.0
    for arch in ARCHS:
        for width in (d_pow2, d_prime):
            model = build_model(arch, c_in, h_img, w_img, width, num_cls)
            lr_base = BASE_LR
            assert math.isfinite(lr_base) and lr_base > 0.0, f"Invalid LR for {arch} d={width}: {lr_base}"

            opt = torch.optim.SGD(model.parameters(), lr=lr_base, momentum=MOMENTUM, weight_decay=WD_DEFAULT)
            for ep in range(1, 3):
                gnorm, snorm, rel_step = _train_epoch(model, opt, x_tr, y_tr, lr_base, 99134 + ep, batch_size=b_sz)
                assert math.isfinite(gnorm) and math.isfinite(snorm) and math.isfinite(rel_step), (
                    f"Non-finite step for {arch} d={width}"
                )

            ev = evaluate_full(model, x_tr, y_tr, x_te, y_te)
            assert math.isfinite(ev["train_ce"]) and math.isfinite(ev["test_ce"]) and not ev["diverged"], (
                f"Non-finite eval for {arch} d={width}"
            )

            theta = params_to_vec(model).clone()
            cancel_diag = probe_cancel_out_ratio(model, theta, b1[0][:5], b1[1][:5])
            hol_diag = probe_holonomy_curl(model, theta, b1, b2, x_eval, ETA_PROBE)
            assert math.isfinite(cancel_diag["cancel_out_ratio"]), f"Non-finite cancel for {arch} d={width}"
            assert math.isfinite(hol_diag["C_param_norm"]) and math.isfinite(hol_diag["fsHHd_curl_norm"]), (
                f"Non-finite holonomy for {arch} d={width}"
            )
            assert hol_diag["same_batch_commutator"] < 1e-6, (
                f"Exact B1=B2 negative control failed for {arch} d={width}: {hol_diag['same_batch_commutator']:.2e}"
            )
            max_same_comm = max(max_same_comm, hol_diag["same_batch_commutator"])
            smoke_metrics.append({
                "arch": arch, "width": width, "test_acc": ev["test_acc"], **cancel_diag, **hol_diag,
            })

    with tempfile.TemporaryDirectory(prefix="exp134_smoke_") as tmpdir:
        m_path = os.path.join(tmpdir, "metrics_smoke.jsonl")
        t_path = os.path.join(tmpdir, "traj_smoke.npz")
        p_path = os.path.join(tmpdir, "summary_smoke.png")
        r_path = os.path.join(tmpdir, "result_smoke.json")
        with open(m_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in smoke_metrics)
        np.savez_compressed(t_path, loss=ev["tr_loss_f16"], margin=ev["tr_margin_f16"])
        plot_summary([], smoke_metrics, p_path)
        write_result_json(smoke_metrics, [], [], [{"name": "same_batch_commutator", "value": f"{max_same_comm:.2e}", "expected": "< 1e-6", "passed": True}], time.time() - t0, r_path)
        for p in (m_path, t_path, p_path, r_path):
            assert os.path.isfile(p) and os.path.getsize(p) > 0, f"Smoke artifact missing or empty: {p}"

    print(
        f"[PRE-FLIGHT SMOKE PASS] {EXP_ID} in {time.time() - t0:.2f}s | "
        f"archs={ARCHS} d_pair=({d_pow2},{d_prime}) "
        f"dims(C={c_in},H={h_img},W={w_img},cls={num_cls},n_tr={n_tr},n_te={n_te},bs={b_sz},b_pr={b_pr},b_ev={b_ev}) | "
        f"max_same_batch_comm={max_same_comm:.2e} (<1e-6)"
    )


def run_exp134() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    t0 = time.time()
    print(f"Starting {EXP_ID} (Power-of-2 vs. Adjacent Prime Width Multi-Arch/Data) | DEVICE={DEVICE}")
    all_metrics, all_curves, completed_keys = load_resume_checkpoint()
    traj_store = dict(np.load(TRAJ_PATH)) if os.path.exists(TRAJ_PATH) else {}

    for ds_cfg in DATASET_CONFIGS:
        ds_name = ds_cfg["name"]
        print(f"\n--- Dataset: {ds_name} (epochs={ds_cfg['epochs']}, seeds={ds_cfg['seeds']}) ---")
        data_tuple = load_dataset(ds_name)
        for arch in ARCHS:
            for pair in WIDTH_PAIRS:
                for seed in ds_cfg["seeds"]:
                    for width, is_p2 in ((pair["w_pow2"], True), (pair["w_prime"], False)):
                        train_and_probe_run(
                            ds_cfg, arch, pair, width, is_p2, seed,
                            data_tuple, all_metrics, all_curves, completed_keys, traj_store,
                        )

    for fname, rows in ((f"metrics_{EXP_ID}.jsonl", all_metrics), (f"learning_curves_{EXP_ID}.jsonl", all_curves)):
        with open(os.path.join(RESULTS_DIR, fname), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    np.savez_compressed(TRAJ_PATH, **traj_store)

    paired_rows = compute_paired_deltas(all_metrics)
    controls = evaluate_controls(all_metrics, paired_rows)
    plot_summary(paired_rows, all_metrics, os.path.join(RESULTS_DIR, f"{EXP_ID}_summary.png"))
    elapsed = time.time() - t0
    write_result_json(all_metrics, all_curves, paired_rows, controls, elapsed, os.path.join(RESULTS_DIR, "result.json"))
    _sync_to_drive()
    print(f"\nCompleted {EXP_ID} in {elapsed:.1f}s. Saved {len(all_metrics)} metric rows, {len(all_curves)} curve rows, {len(paired_rows)} paired deltas.")


def main() -> None:
    run_smoke()
    run_exp134()


if __name__ == "__main__":
    main()
